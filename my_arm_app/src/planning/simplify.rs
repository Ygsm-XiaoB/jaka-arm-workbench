//! 末端弦高判据的 RDP 抽稀（带关节步长保护）。
//!
//! 判据点 = **当前工具 TCP**（`tool` = None 时是法兰点）：用户要的是工具轨迹的质量，
//! 关节空间规划（joint）也走同一套判据。两点实现约定：
//! 1. **FK 只算一次**：`eps` 减半要整棵重跑 RDP，先对全量点 FK 一次缓存，后面每轮查表；
//! 2. **投影参数用笛卡尔**：弦高是"末端点到首尾连线（笛卡尔弦）的距离"，
//!    必须用笛卡尔向量求投影参数 `t`，用关节空间向量求出来的 `t` 不对应"末端的最近点"，
//!    大姿态变化段会低估/高估弦高。

use nalgebra::Vector3;

use super::kinematics::KinematicsSolver;
use crate::tool::ToolFrame;

/// 判据点：关节角 FK 后按当前工具做正变换（工具 0 时即法兰点）。
fn chord_point(
    solver: &mut KinematicsSolver,
    q: &[f64; 6],
    tool: Option<&ToolFrame>,
) -> anyhow::Result<Vector3<f64>> {
    let flange = solver.solve_fk(q)?;
    Ok(match tool {
        Some(t) => t.to_tool(&crate::public::geom::IsoM(flange)).translation(),
        None => flange.translation.vector,
    })
}

/// 带"关节步长上限"保护的动态末端弦高抽稀。
/// 抽稀后若相邻关键点的关节差超过 `safe_max_delta`，就把弦高阈值减半重来
/// （最低到初始值的 1/16）；仍不满足则放弃抽稀、返回全量点（步长天然最小）。
///
/// 入参：`traj` 关节序列（rad）、`eps_m` 弦高阈值（**米**）、`safe_max_delta` 相邻关键点
/// 单轴关节差上限（rad）、`min_points` 关键点数下限。返回抽稀后的关节序列。
/// `tool` 只影响"弦高"的几何判据（工具点），关节步长保护与工具无关。
///
/// 短段保护：15mm 的直线被 RDP 抽到 2 个点时，关键点已经没有任何"形状信息"，
/// 下游的转角 / automode 统计全部失真（实测 5mm 段被抽成 2 点、automode 落到方案 1）。
/// 所以抽稀结果不足 `min_points` 时先继续收紧弦高，仍不足就改为"从全量点等距取 min_points 个"。
pub fn dynamic_safe_rdp_cartesian(
    solver: &mut KinematicsSolver,
    traj: &[[f64; 6]],
    eps_m: f64,
    safe_max_delta: f64,
    tool: Option<&ToolFrame>,
    min_points: usize,
) -> anyhow::Result<Vec<[f64; 6]>> {
    // 先对全量点做一次 FK（含工具正变换），后面每轮 eps 迭代查表即可。
    let points: Vec<Vector3<f64>> = traj
        .iter()
        .map(|q| chord_point(solver, q, tool))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut eps = eps_m;
    let min_eps = eps_m / 16.0;
    loop {
        let keep = rdp_keep_indices(&points, eps);
        let candidate: Vec<[f64; 6]> = keep.iter().map(|&i| traj[i]).collect();
        let mut max_delta = 0.0_f64;
        for i in 1..candidate.len() {
            for j in 0..6 {
                let delta = (candidate[i][j] - candidate[i - 1][j]).abs();
                if delta > max_delta {
                    max_delta = delta;
                }
            }
        }
        println!(
            "  尝试抽稀（末端弦高 {:.3} mm）| 点数: {:<3} | 最大关节步长: {:.4} rad",
            eps * 1000.0,
            candidate.len(),
            max_delta
        );

        if max_delta > safe_max_delta {
            if eps > min_eps {
                eps /= 2.0;
                continue;
            }
            println!(
                "弦高已降至 {:.3} mm，关节步长仍大于 {:.4} rad；已放弃抽稀，使用全量点。",
                eps * 1000.0,
                safe_max_delta
            );
            return Ok(traj.to_vec());
        }
        // 短段保护：点数不足就继续收紧弦高，到下限仍不足则等距补点
        if min_points > 3 && candidate.len() < min_points {
            if eps > min_eps {
                eps /= 2.0;
                continue;
            }
            let picked = equidistant_pick(traj, min_points);
            println!(
                "抽稀只剩 {} 点（下限 {}），已改为从全量点等距取 {} 点（弦高判据在此段失效）",
                candidate.len(),
                min_points,
                picked.len()
            );
            return Ok(picked);
        }
        println!(
            "抽稀完成：{} 点，末端弦高阈值 {:.3} mm，最大关节步长 {:.4} rad",
            candidate.len(),
            eps * 1000.0,
            max_delta
        );
        return Ok(candidate);
    }
}

/// "机械臂(工具)末端弦高" RDP：丢弃点的判据为"末端位置到首尾末端连线的距离 ≤ ε(米)"。
///
/// 返回**保留下来的下标**（调用方据此从原轨迹取点）。
/// 投影参数 `t` 由**笛卡尔**弦向量算出，与"点到线段的最近点"定义一致；
/// `points` 是已经 FK 好的缓存，本函数不再算 FK。
fn rdp_keep_indices(points: &[Vector3<f64>], eps_m: f64) -> Vec<usize> {
    let n = points.len();
    if n < 3 {
        return (0..n).collect();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack: Vec<(usize, usize)> = vec![(0, n - 1)];

    while let Some((first, last)) = stack.pop() {
        if last <= first + 1 {
            continue;
        }
        let p_first = points[first];
        let p_last = points[last];
        let chord = p_last - p_first;
        let len2 = chord.norm_squared();

        let mut max_dist = 0.0_f64;
        let mut index = first;
        for i in first + 1..last {
            let p_i = points[i];
            let dist = if len2 < 1e-12 {
                // 退化：首尾几乎重合，判据退化为"到首点距离"
                (p_i - p_first).norm()
            } else {
                let t = ((p_i - p_first).dot(&chord) / len2).clamp(0.0, 1.0);
                (p_i - (p_first + chord * t)).norm()
            };
            if dist > max_dist {
                max_dist = dist;
                index = i;
            }
        }

        if max_dist > eps_m {
            keep[index] = true;
            stack.push((first, index));
            stack.push((index, last));
        }
    }

    keep.iter()
        .enumerate()
        .filter(|(_, kept)| **kept)
        .map(|(i, _)| i)
        .collect()
}

/// 从全量轨迹里等距取 `n` 个点（含首尾），用于"抽稀结果过少"的兜底。
fn equidistant_pick(traj: &[[f64; 6]], n: usize) -> Vec<[f64; 6]> {
    if traj.len() <= n || n < 2 {
        return traj.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let idx = (((traj.len() - 1) as f64) * (k as f64) / ((n - 1) as f64)).round() as usize;
        out.push(traj[idx.min(traj.len() - 1)]);
    }
    out
}
