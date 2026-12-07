//! 位姿方程 → 位姿序列的生成器（按位置弧长等距，**点数自适应**）。
//!
//! 采样点数不再固定，而是由"路径长度 / 步距"决定：先粗估一遍路径长度（位置弧长；
//! 位置不动时改按姿态弧长），再按 `clamp(ceil(L / step), min, max)` 定出点数，
//! 最后采 `n×8` 稠密点按弧长等距抽 `n` 个。
//!
//! 为什么不再用固定点数：长段（例如 500mm 的过渡）按固定 200 点只有 2.5mm/点，比 RDP 的
//! 弦高阈值还粗；而 20mm 的进给段又白白算 200 个位姿（每个位姿一次 IK + 最多 3 轮位姿精修）。
//! 自适应后长段更细、短段更快。

use nalgebra as na;

use super::resample::resample_poses_by_arc;

/// 粗估路径长度用的采样点数（只影响"估长度"的精度，不影响最终点数）。
const PROBE_SAMPLES: usize = 1024;
/// 纯转动段（位置弧长 ≈ 0）的设计位姿角步距（度）。
const ROT_STEP_DEG: f64 = 0.5;

/// 通用位姿解耦生成器：位置函数独立，姿态函数可按时间 `t` 或位置 `pos` 决定。
///
/// - `step_mm`：设计位姿的弧长步距（mm），必须 > 0；
/// - `min_samples` / `max_samples`：点数上下限（短段保底、长段封顶）；
/// - `pos_fn(t)`：`t ∈ [0,1]` → 绝对位置（米），`t=0` 必须是当前起点；
/// - `rot_fn(t, pos)`：`t` 与同一点的位置 → 绝对姿态；
/// - 返回 `n` 个位姿（含两端），`n ∈ [min_samples, max_samples]`，单位米 / 弧度。
///
/// 这样"几何等距"是第一次（也是唯一一次）几何重采样；后续 IK 后的关节弧长等距只做
/// "每帧关节步长均匀化"（点数不变），再往后就只剩时间律了。
pub fn generate_trajectory<P, R>(
    step_mm: f64,
    min_samples: usize,
    max_samples: usize,
    pos_fn: P,
    rot_fn: R,
) -> Vec<na::Isometry3<f64>>
where
    P: Fn(f64) -> na::Vector3<f64>,
    R: Fn(f64, na::Vector3<f64>) -> na::UnitQuaternion<f64>,
{
    let min_samples = min_samples.max(2);
    let max_samples = max_samples.max(min_samples);
    let step_m = (step_mm.max(1e-3)) / 1000.0;

    // ---- 第 1 遍：粗估路径长度（位置弧长；纯转动时用姿态弧长）----
    let (mut pos_len, mut rot_len) = (0.0_f64, 0.0_f64);
    let mut prev: Option<(na::Vector3<f64>, na::UnitQuaternion<f64>)> = None;
    for i in 0..=PROBE_SAMPLES {
        let t = i as f64 / PROBE_SAMPLES as f64;
        let p = pos_fn(t);
        let r = rot_fn(t, p);
        if let Some((pp, pr)) = prev {
            pos_len += (p - pp).norm();
            rot_len += (r * pr.inverse()).angle();
        }
        prev = Some((p, r));
    }

    let n_target = if pos_len > 1e-9 {
        (pos_len / step_m).ceil() as usize
    } else if rot_len > 1e-9 {
        // 纯转动：按每 ROT_STEP_DEG 度一个位姿估
        (rot_len.to_degrees() / ROT_STEP_DEG).ceil() as usize
    } else {
        min_samples
    };
    let n_out = n_target.clamp(min_samples, max_samples);
    println!(
        "设计位姿：路径 {:.1} mm（姿态 {:.1}°），步距 {:.2} mm → {} 点（区间 {}..{}）",
        pos_len * 1000.0,
        rot_len.to_degrees(),
        step_mm,
        n_out,
        min_samples,
        max_samples
    );

    // ---- 第 2 遍：按最终点数 8 倍稠密采样，再按弧长等距抽出 ----
    let dense_steps = (n_out * 8).clamp(n_out + 1, 200_001);
    let mut dense = Vec::with_capacity(dense_steps + 1);
    for i in 0..=dense_steps {
        // 等参采样：t 均匀分布，不做 S 曲线映射；几何等距交给下面的弧长重采样
        let t = i as f64 / dense_steps as f64;
        let pos = pos_fn(t);
        let rot = rot_fn(t, pos);
        dense.push(na::Isometry3::from_parts(
            na::Translation3::from(pos),
            rot,
        ));
    }
    resample_poses_by_arc(&dense, n_out)
}

/// 与 [`generate_trajectory`] 相同，但**强制包含 `keys` 处的点**（顶点优先）。
///
/// 复合路径（`path_fn` / 折线）的折角若落在两个等距采样点之间，会被弦切掉最多 `step/2`；
/// 顶点对工艺是硬约束（"扫到这一点"），所以生成后把**最近的采样点替换成顶点本身**。
/// 点数不变（只换不插），所以轨迹长度与 `TimeLaw` 的弧长反查都不受影响。
pub fn generate_trajectory_keyed<P, R>(
    step_mm: f64,
    min_samples: usize,
    max_samples: usize,
    pos_fn: P,
    rot_fn: R,
    keys: &[f64],
) -> Vec<na::Isometry3<f64>>
where
    P: Fn(f64) -> na::Vector3<f64>,
    R: Fn(f64, na::Vector3<f64>) -> na::UnitQuaternion<f64>,
{
    let mut out = generate_trajectory(step_mm, min_samples, max_samples, &pos_fn, &rot_fn);
    if keys.is_empty() || out.len() < 3 {
        return out;
    }
    for &tk in keys {
        let tk = tk.clamp(0.0, 1.0);
        let p = pos_fn(tk);
        let rot = rot_fn(tk, p);
        // 找最近的采样点（两端不动）
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, q) in out.iter().enumerate() {
            if i == 0 || i + 1 == out.len() {
                continue;
            }
            let d = (q.translation.vector - p).norm();
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        if best > 0 {
            out[best] = na::Isometry3::from_parts(na::Translation3::from(p), rot);
        }
    }
    out
}
