//! 数值统计工具：鲁棒均值（MAD 定尺度 + Huber 位置）与经验分位。
//!
//! 这几个函数不认识深度、不认识像素，只处理 `&mut [f64]`——它们是"深度样本怎么合成一个值"
//! 这一层的最小工具，被 [`super::cloud`]（时域合成）、[`super::domain`]（自适应台阶）、
//! [`super::nurbs`]（残差分位）共用。
//!
//! 搬出 `mod.rs` 是因为它们与"面是什么形状"无关：改拟合算法时不该被迫读 MAD 的推导。

/// 一组样本的段内时域估计：位置、尺度与有效性计数（供质量图使用）。
#[derive(Clone, Copy, Default)]
pub(super) struct RobustEstimate {
    pub(super) mean: f64,
    pub(super) sigma: f64,
    pub(super) n_fly: u32,
}

/// 一组深度样本的**鲁棒均值**：按 MAD 剔掉离群帧，再对剩下的求平均。
///
/// `k_mad` 是 MAD 倍数（配 `vision.camera.depth.mad_k`，`<= 0` 时按 3.0）。
/// `floor` 是尺度下限（传深度量化单位），避免同类值占多数时 `MAD` 算成 0 而把样本全剔光。
///
/// 为什么不用中值：中值只留一个样本，抗离群的上限是"离群帧少于一半"。现场实测工件侧
/// 飞点率 51.6%（`_r33_depth_noise` 实测，27 帧），中值取到的那个样本本身可能就是飞点；
/// 而剔除后求平均既保住了离群免疫，又让剩下的 `n` 帧按 `√n` 压噪声——这是中值给不了的。
///
/// 样本少于 3 帧时无从估计尺度，直接平均（退化到原来的"只压随机噪声"）。
pub(super) fn robust_estimate(
    buf: &mut [f64],
    k_mad: f64,
    floor: f64,
    use_huber: bool,
) -> RobustEstimate {
    if buf.is_empty() {
        return RobustEstimate::default();
    }
    if buf.len() < 3 {
        let n = buf.len() as f64;
        let mean = buf.iter().sum::<f64>() / n;
        let var = buf.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0).max(1.0);
        return RobustEstimate { mean, sigma: var.sqrt(), n_fly: 0 };
    }
    buf.sort_by(cmp_f64);
    let med = buf[buf.len() / 2];
    let mut dev: Vec<f64> = buf.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(cmp_f64);
    let scale = (dev[dev.len() / 2] * 1.4826).max(floor);
    let lim = k_mad * scale;
    let mut n_kept = 0usize;
    let mut sum = 0.0f64;
    for &v in buf.iter() {
        if (v - med).abs() <= lim {
            sum += v;
            n_kept += 1;
        }
    }
    let n_fly = buf.iter().filter(|v| (**v - med).abs() > 5.0).count() as u32;
    let inlier_mean = if n_kept == 0 { med } else { sum / n_kept as f64 };
    let mut sum_sq = 0.0f64;
    for &v in buf.iter() {
        if (v - med).abs() <= lim {
            let d = v - inlier_mean;
            sum_sq += d * d;
        }
    }
    let sigma = if n_kept > 1 { (sum_sq / (n_kept as f64 - 1.0)).sqrt() } else { 0.0 };
    let mean = if use_huber {
        let delta = 1.5 * scale;
        let mut mu = med;
        for _ in 0..6 {
            let mut sw = 0.0f64;
            let mut sx = 0.0f64;
            for &v in buf.iter() {
                let r = (v - mu).abs();
                let w = if r <= delta { 1.0 } else { delta / r.max(1e-12) };
                sw += w;
                sx += w * v;
            }
            if sw <= 0.0 {
                break;
            }
            let next = sx / sw;
            if (next - mu).abs() < 1e-9 {
                mu = next;
                break;
            }
            mu = next;
        }
        mu
    } else {
        inlier_mean
    };
    RobustEstimate { mean, sigma, n_fly }
}

/// 已排序切片的经验分位（`q ∈ [0,1]`，取最近秩）。空切片返回 0。
pub(super) fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let i = (((v.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    v[i.min(v.len() - 1)]
}

/// `sort_by` 的浮点比较：`NaN` 归为相等，避免每处都写 `partial_cmp(..).unwrap_or(..)`。
pub(super) fn cmp_f64(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
}
