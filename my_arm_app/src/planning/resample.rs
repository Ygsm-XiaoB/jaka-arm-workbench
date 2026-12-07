//! 几何 / 时间重采样：位姿弧长等距、关节弧长等距、全局速度平滑、低通滤波。
//!
//! 时间律（[`TimeLaw`]）有两种，**几何不变、只改时间**：
//! - [`TimeLaw::JointArc`]：沿 6 维关节弧长做 S 曲线（过渡段默认，加速度/急动度天然受关节限约束）；
//! - [`TimeLaw::CartArc`]：沿末端笛卡尔弧长做 S 曲线（工艺段：恒定末端速度，spec 直接给 mm/s）。
//!
//! 两种律都在**同一条原始 IK 折线**上按弧长反查插值，所以输出点仍落在原折线上——
//! 换律只改变时间分布，不改变路径。纯转动段（位置弧长 ≈ 0）自动退回关节弧长。

use nalgebra as na;

use super::kinematics::KinematicsSolver;
use super::scurve::SCurve;
use crate::tool::ToolFrame;

/// 一个段内部"位移 → 时间"的映射。
#[derive(Debug, Clone, Copy)]
pub enum TimeLaw {
    /// 关节弧长 S 曲线（6 维关节弧长，单位 rad）。
    ///
    /// `v_cap` 是**关节弧长速度上限**（rad/s）：只降不升，最终还会被 `JOINT_VEL_BOUND × scale`
    /// 夹住——`global_scale` 是唯一的安全包络，速度参数不能绕过它。
    JointArc { v_cap: Option<f64> },
    /// 笛卡尔弧长 S 曲线（末端位移，单位 mm）。用于"恒定进给速度"的工艺段。
    ///
    /// 只带速度：加速度/加加速度来自 `config`（`execution.cartesian_acc_mm_s2` 与
    /// `planning.cartesian_jerk_mm_s3`，都是基准值、已乘 `global_scale`），由调用方传入
    /// [`global_velocity_smooth_resample`]。
    CartArc { v_mm_s: f64 },
}

impl TimeLaw {
    /// 是否笛卡尔时间律（打印/分支用）。
    pub fn is_cart(&self) -> bool {
        matches!(self, Self::CartArc { .. })
    }

    /// 打印用的短标签。
    pub fn label(&self) -> String {
        match self {
            Self::JointArc { v_cap } => match v_cap {
                Some(v) => format!("JointArc(v_cap={v:.4} rad/s)"),
                None => "JointArc".to_string(),
            },
            Self::CartArc { v_mm_s, .. } => format!("CartArc({v_mm_s:.1} mm/s)"),
        }
    }
}

/// 按位置弧长等距重采样位姿序列到 `target` 点。
/// 位置线性插值、姿态球面插值（slerp）。这是"设计曲线"的第一次几何等距化：
/// 抽稀的"末端弦高"判据因此有了稳定的物理含义（相邻位姿的末端距离近似相等）。
///
/// 位置弧长≈0（"位置不动"方程、纯姿态旋转）时改按姿态角弧长等距；两者都≈0 时复制首点。
/// `target < 2` 或输入少于 2 点时原样返回。
pub(crate) fn resample_poses_by_arc(
    poses: &[na::Isometry3<f64>],
    target: usize,
) -> Vec<na::Isometry3<f64>> {
    if poses.len() < 2 || target < 2 {
        return poses.to_vec();
    }
    // 累积位置弧长
    let mut s = vec![0.0_f64; poses.len()];
    for i in 1..poses.len() {
        s[i] = s[i - 1]
            + (poses[i].translation.vector - poses[i - 1].translation.vector).norm();
    }
    let total = *s.last().unwrap();
    if total < 1e-9 {
        // 位置弧长≈0（"位置不动"方程、纯姿态旋转）时，按姿态角弧长等距重采样（位置固定），
        // 姿态也不变时才退化为复制首点。
        let mut rot_s = vec![0.0_f64; poses.len()];
        for i in 1..poses.len() {
            let delta = poses[i].rotation * poses[i - 1].rotation.inverse();
            rot_s[i] = rot_s[i - 1] + delta.angle();
        }
        let rot_total = *rot_s.last().unwrap();
        if rot_total < 1e-9 {
            return vec![poses[0]; target];
        }
        let p = poses[0].translation.vector;
        let mut out = Vec::with_capacity(target);
        for k in 0..target {
            let want = rot_total * (k as f64) / ((target - 1) as f64);
            let (idx, r) = locate_arc(&rot_s, want);
            if idx == 0 {
                out.push(poses[0]);
                continue;
            }
            let rot = poses[idx - 1].rotation.slerp(&poses[idx].rotation, r);
            out.push(na::Isometry3::from_parts(na::Translation3::from(p), rot));
        }
        return out;
    }
    let mut out = Vec::with_capacity(target);
    for k in 0..target {
        let want = total * (k as f64) / ((target - 1) as f64);
        let (idx, r) = locate_arc(&s, want);
        if idx == 0 {
            out.push(poses[0]);
            continue;
        }
        let p0 = poses[idx - 1].translation.vector;
        let p1 = poses[idx].translation.vector;
        let p = p0 + (p1 - p0) * r;
        let rot = poses[idx - 1].rotation.slerp(&poses[idx].rotation, r);
        out.push(na::Isometry3::from_parts(
            na::Translation3::from(p),
            rot,
        ));
    }
    out
}

/// 在累积弧长表上定位 `want`，返回 `(后一点下标, 插值比例)`。
///
/// 表由调用方按欧氏距离累积，单调不减。`want` 超出末值时夹到最后一段；`idx == 0`
/// 表示"落在首点上"（调用方直接用首点）。两样本几乎重合（差 ≤ 1e-12，浮点噪声级）时
/// 比例取 0——之前的实现一处用 1e-12、一处用 1e-6，只在噪声段有区别，统一到 1e-12。
fn locate_arc(s: &[f64], want: f64) -> (usize, f64) {
    let idx = match s.binary_search_by(|x| x.total_cmp(&want)) {
        Ok(i) => i,
        Err(i) => i.min(s.len() - 1),
    };
    if idx == 0 {
        return (0, 0.0);
    }
    let s0 = s[idx - 1];
    let s1 = s[idx];
    let r = if s1 - s0 > 1e-12 {
        (want - s0) / (s1 - s0)
    } else {
        0.0
    };
    (idx, r)
}

/// 把关节轨迹按关节空间累积弧长等距重采样到 `target` 点。
/// 按弧长等距后，IK 残差和 RDP 抽稀的 "相邻点距离"才有稳定含义。
/// 总弧长≈0（原地不动）时返回 `target` 个首点；`target < 2` 或输入不足 2 点原样返回。
pub fn arc_resample(traj: &[[f64; 6]], target: usize) -> Vec<[f64; 6]> {
    if traj.len() < 2 || target < 2 {
        return traj.to_vec();
    }
    // 累积弧长（6 维欧氏距离）
    let mut s_arr = vec![0.0_f64; traj.len()];
    for i in 1..traj.len() {
        let mut dist_sq = 0.0;
        for j in 0..6 {
            dist_sq += (traj[i][j] - traj[i - 1][j]).powi(2);
        }
        s_arr[i] = s_arr[i - 1] + dist_sq.sqrt();
    }
    let total = *s_arr.last().unwrap();
    if total < 1e-9 {
        return vec![traj[0]; target];
    }

    let mut out = Vec::with_capacity(target);
    for k in 0..target {
        let want = total * (k as f64) / ((target - 1) as f64);
        // 找到 want 落在哪一段
        let (idx, ratio) = locate_arc(&s_arr, want);
        if idx == 0 {
            out.push(traj[0]);
            continue;
        }
        let mut q = [0.0; 6];
        for j in 0..6 {
            q[j] = traj[idx - 1][j] + ratio * (traj[idx][j] - traj[idx - 1][j]);
        }
        out.push(q);
    }
    out
}

/// 关节弧长累积（6 维欧氏距离）。
fn joint_arc_len(points: &[[f64; 6]]) -> (Vec<f64>, f64) {
    let mut s = vec![0.0_f64; points.len()];
    for i in 1..points.len() {
        let mut d2 = 0.0;
        for k in 0..6 {
            d2 += (points[i][k] - points[i - 1][k]).powi(2);
        }
        s[i] = s[i - 1] + d2.sqrt();
    }
    let total = *s.last().unwrap_or(&0.0);
    (s, total)
}

/// 末端（工具 TCP）位置弧长累积。`tool` 为 `None` 时用法兰点。
///
/// 单位是**米**（`solve_fk` / `Isometry3` 的口径），调用方按 m/s 解释速度。
fn cart_arc_len(
    solver: &mut KinematicsSolver,
    tool: Option<&ToolFrame>,
    points: &[[f64; 6]],
) -> anyhow::Result<(Vec<f64>, f64)> {
    let mut s = vec![0.0_f64; points.len()];
    let mut prev: Option<na::Vector3<f64>> = None;
    let mut acc = 0.0;
    for (i, q) in points.iter().enumerate() {
        let flange = solver.solve_fk(q)?;
        let p = match tool {
            Some(t) => t.to_tool(&crate::public::geom::IsoM(flange)).translation(),
            None => flange.translation.vector,
        };
        if let Some(pp) = prev {
            acc += (p - pp).norm();
        }
        s[i] = acc;
        prev = Some(p);
    }
    Ok((s, acc))
}

/// 全局速度平滑重采样：累积弧长 + 全局 S 曲线 + 按 `dt` 等时间取点。
///
/// 流程：累积弧长（关节或笛卡尔）→ [`SCurve`] 求总时长 → 在总时长内按 `dt` 求时刻 →
/// 用 S 曲线得到进度弧长 → 反查折线插值出关节角。S 曲线的速度/加速度/急动度按 `scale`
/// 缩放（关节律），或直接用 spec 给的笛卡尔量（笛卡尔律）。
///
/// 重采样后校验"逐帧步长预算"，超了就整体拉长时间并重来（最多 3 次），
/// 保证输出一定能被方案 3 逐点回放。
///
/// 入参：
/// - `solver` / `tool`：笛卡尔律与弦高判据要用 FK（`tool = None` 时判法兰点）；
/// - `law`：时间律（见 [`TimeLaw`]）；
/// - `dt`：伺服周期（秒）；`scale`：`global_scale`；`step_budget`：单帧单轴上限（rad）；
/// - `jerk_bound`：关节加加速度**基准**上限（rad/s³，未乘 `scale`，由 `config.planning.joint_jerk_bound` 给）；
/// - `cart_v_limit_mm_s`：笛卡尔速度的硬件上限（已乘 `scale`），spec 的 v 只会被它压低；
/// - `cart_a_mm_s2` / `cart_j_mm_s3`：笛卡尔加速度/加加速度（已乘 `scale`，来自配置）。
///
/// 返回 `(伺服点序列, 计划总时长)`；点数 = `ceil(总时长 / dt) + 1`。
#[allow(clippy::too_many_arguments)]
pub fn global_velocity_smooth_resample(
    solver: &mut KinematicsSolver,
    tool: Option<&ToolFrame>,
    key_points: &[[f64; 6]],
    law: TimeLaw,
    dt: f64,
    scale: f64,
    step_budget: f64,
    jerk_bound: f64,
    cart_v_limit_mm_s: f64,
    cart_a_mm_s2: f64,
    cart_j_mm_s3: f64,
) -> (Vec<[f64; 6]>, f64) {
    if key_points.len() < 2 {
        return (key_points.to_vec(), 0.0);
    }

    // ---- 1) 按时间律累积弧长 ----
    let mut law = law;
    let (s_arr, total_s) = match law {
        TimeLaw::CartArc { .. } => match cart_arc_len(solver, tool, key_points) {
            Ok((s, total)) if total > 1e-6 => (s, total),
            Ok(_) => {
                println!("[时间律] 笛卡尔弧长≈0（纯转动段），退回关节弧长");
                law = TimeLaw::JointArc { v_cap: None };
                joint_arc_len(key_points)
            }
            Err(err) => {
                println!("[时间律] 笛卡尔弧长计算失败（{err:#}），退回关节弧长");
                law = TimeLaw::JointArc { v_cap: None };
                joint_arc_len(key_points)
            }
        },
        TimeLaw::JointArc { .. } => joint_arc_len(key_points),
    };
    if total_s < 1e-6 {
        return (vec![key_points[0]], 0.0);
    }

    // ---- 2) 速度 / 加速度 / 加加速度上限 ----
    // 取"最受限关节"的限位（各轴上限不同，取最小者最保守；口径见 `utils::min_joint_vel_bound`）。
    let vel_bound = crate::public::utils::min_joint_vel_bound();
    let acc_bound = crate::public::utils::min_joint_acc_bound();
    // 配置里的基准值（trait 常量只作兜底）；下限 1.0 防止 0/负值把 S 曲线拉成无穷长。
    let jerk_limit = jerk_bound.max(1.0);

    let (v, a, j) = match law {
        TimeLaw::JointArc { v_cap } => {
            let mut v = vel_bound * scale;
            if let Some(cap) = v_cap.filter(|c| c.is_finite() && *c > 0.0) {
                // 只降不升：`global_scale` 是唯一安全包络。
                v = v.min(cap);
            }
            let a = acc_bound * scale;
            let j = jerk_limit * scale;
            // 必须保证 a²/j < v，否则 S 曲线的"恒加速相"时长会变成负数（旧实现就是在这里坏）。
            let a = a.min(0.8 * (j * v).sqrt());
            (v, a, j)
        }
        TimeLaw::CartArc { v_mm_s } => {
            // 三个限值全部**先换成米、再在米域钳位**：`v`/`a`/`j` 后面要进同一条 S 曲线，
            // 只要有一个还用毫米口径钳（阈值差 1000 倍），0 值配置就会被钳成完全不同量级的加速度。
            let limit_m = cart_v_limit_mm_s.max(1.0) / 1000.0;
            let v = (v_mm_s / 1000.0).clamp(1e-9, limit_m);
            let a = (cart_a_mm_s2 / 1000.0).max(1e-9);
            let j = (cart_j_mm_s3 / 1000.0).max(1e-9);
            let a = a.min(0.8 * (j * v).sqrt());
            (v, a, j)
        }
    };

    let mut stretch = 1.0_f64;
    let mut last: Vec<[f64; 6]> = Vec::new();
    let mut last_duration = 0.0;
    for attempt in 0..3 {
        // 用 S 曲线给出"弧长 → 时间"（stretch 拉长时间轴 = 同时把 v/a/j 缩小）
        let curve = SCurve::plan(total_s, v / stretch, a / stretch, j / stretch);
        // 时长必须覆盖"点数 × dt"，否则最后一帧会被截断
        let total_duration = curve.duration().max(dt);
        let total_steps = ((total_duration / dt).ceil() as usize).max(1);
        let mut final_traj: Vec<[f64; 6]> = Vec::with_capacity(total_steps + 1);
        for step in 0..=total_steps {
            // 采样时刻与落盘时间戳必须是同一个坐标轴：`points[].t` 写的是 `i × dt`
            // （`traj_file::build_points`），这里就按 `i × dt` 取点。
            // 若用 `D × i / N`，实际点间隔是 `D/N < dt`，回放按 `dt` 推进就比时间律**慢**
            // 一个 `N·dt/D` 的倍数（短段最明显），而 `check_step_velocity` 判的正是 `dt`。
            // `curve.at()` 对超出 `[0, T]` 的时刻按端点夹紧，末帧 `N·dt ≥ D` 不会越界。
            let t = step as f64 * dt;
            let current_s = curve.at(t).min(total_s);
            // 通过弧长反查原本的轨迹点，做线性插值
            let (idx, ratio) = locate_arc(&s_arr, current_s);
            if idx == 0 {
                final_traj.push(key_points[0]);
            } else {
                let mut q = [0.0; 6];
                for k in 0..6 {
                    q[k] = key_points[idx - 1][k]
                        + ratio * (key_points[idx][k] - key_points[idx - 1][k]);
                }
                final_traj.push(q);
            }
        }

        // 逐帧步长预算校验 + 闭环拉长
        let mut max_step = 0.0_f64;
        for i in 1..final_traj.len() {
            for k in 0..6 {
                max_step = max_step.max((final_traj[i][k] - final_traj[i - 1][k]).abs());
            }
        }
        if max_step <= step_budget || attempt == 2 {
            if max_step > step_budget {
                eprintln!(
                    "！！！警告：重采样后最大单步 {:.5} rad 仍超过预算 {:.5}（已迭代 3 次），\
                     实机请降速或增大 servo_dt",
                    max_step, step_budget
                );
            } else {
                println!(
                    "重采样完成：{} 点，最大单步 {:.5} rad（预算 {:.5}），计划时长 {:.3}s，时间律 {}",
                    final_traj.len(),
                    max_step,
                    step_budget,
                    total_duration,
                    law.label()
                );
            }
            return (final_traj, total_duration);
        }
        // 超预算：按比例拉长时间后重来
        stretch *= (max_step / step_budget) * 1.05;
        last = final_traj;
        last_duration = total_duration;
        println!(
            "最大单步 {:.5} 超过预算 {:.5}，把时间轴拉长 {:.2} 倍后重采样（第 {} 次）",
            max_step,
            step_budget,
            stretch,
            attempt + 1
        );
    }
    (last, last_duration)
}

/// 低通滤波，消除 IK 逆解的数值毛刺：简单的滑动平均（对称窗口）。
///
/// `window_size` 为偶数时自动加 1（保持窗口对称、无相位偏移）；边界处缩短窗口但保持对称。
/// 空轨迹或 `window_size <= 1` 时原样返回。
pub fn low_pass_filter(traj: &[[f64; 6]], window_size: usize) -> Vec<[f64; 6]> {
    // 边界保护：如果没有点，或者窗口小于等于1，直接返回原轨迹
    if traj.is_empty() || window_size <= 1 {
        return traj.to_vec();
    }

    let window_size = if window_size % 2 == 0 { window_size + 1 } else { window_size };
    let window_size_half = window_size / 2;

    let mut filtered_traj = traj.to_vec();
    for i in 0..traj.len() { // 简单的滑动平均滤波
        // 边界为"缩短窗口但保持对称"
        let start = i.saturating_sub(window_size_half);
        let end = (i + window_size_half + 1).min(traj.len());
        for j in 0..6 {
            let sum: f64 = traj[start..end].iter().map(|pt| pt[j]).sum();
            filtered_traj[i][j] = sum / (end - start) as f64;
        }
    }
    
    filtered_traj
}
