//! 相机内参标定（张正友，含交替优化）。
//!
//! # 为什么是"线性解 + 交替优化"
//!
//! 完整做法是全局 bundle adjustment（内参 + 所有外参一起调），但这里的场景是
//! **离线、一次性、数据量小（15~20 张）**，交替优化（先用线性解求内参 → 每张图
//! 单独 PnP 求外参 → 固定外参调内参 → 再来一轮）已经足够收敛到 0.1px 量级，
//! 而且每一步都有独立的物理含义，出错时能定位。
//!
//! # 只精化 6 个参数
//!
//! `[fx, fy, cx, cy, k1, k2]`。`p1/p2/k3` 固定为 0：这三项在近距离、小视场下几乎
//! 与其它参数强相关，20 张图根本约束不住，硬解只会让内参"看起来更准、实际更糟"。
//! 如果现场发现切向畸变明显（比如相机模组装配歪），再单独放开。

use anyhow::{ensure, Context};
use nalgebra as na;

use super::Iso;
use super::detect::BoardPoint;
use super::pnp;
use crate::config::CameraIntrinsics;

/// 一张标定图：检出的棋盘格点 + 图像尺寸。
#[derive(Clone)]
pub struct CalibSample {
    pub points: Vec<BoardPoint>,
    pub w: usize,
    pub h: usize,
}

/// 标定内参。返回 `(内参, 重投影 RMS 像素)`。
///
/// 流程：统一手性 → 用固定内参预剔除离群图 → 标定一次 → 按逐图残差再剔除重标一次。
/// 现场图里混着"板翻了面/转了大角度"的图，它们的世界点集与其余图不是同一个，
/// 硬塞进去会把内参带偏——实测 fy 被判到 474，真实 ~650。
pub fn calibrate_intrinsics(samples: &[CalibSample]) -> anyhow::Result<(CameraIntrinsics, f64)> {
    // 手性统一必须在**最外层**做：`calibrate_core` 只负责算，它不统一手性；
    // 下面的离群剔除也必须用"统一后"的点集，否则会拿原始镜像点集去算残差，
    // 把好图误判成离群、把坏图留下来。
    let unified = unify_chirality(samples);
    let samples: &[CalibSample] = &unified;

    // 先用**固定内参**筛一遍离群图，再标定。
    // 现场 23 张里有 7 张的编号是翻的（四角被遮挡/出画时锚点锚不住），
    // 用"标定结果"去算残差时这些图会把内参先带偏，导致判据自己也失准。
    // 固定内参（fx=fy=650、主点=图像中心）与这台相机足够接近，
    // 好图残差 <25px、坏图 100~300px，一刀切干净。
    let kept = drop_outliers(samples, 25.0);
    let dropped = samples.len().saturating_sub(kept.len());
    let samples: &[CalibSample] = if kept.len() >= 6 {
        if dropped > 0 {
            eprintln!(
                "[内参] 预剔除 {} 张残差 >25px 的图，用剩余 {} 张标定",
                dropped,
                kept.len()
            );
        }
        &kept
    } else {
        if dropped > 0 {
            eprintln!(
                "[内参] 预剔除 {} 张残差 >25px 的图后只剩 {} 张（不足 6 张），改用全部 {} 张标定",
                dropped,
                kept.len(),
                samples.len()
            );
        }
        samples
    };

    let (intr, rms) = calibrate_core(samples)?;
    if samples.len() < 6 {
        return Ok((intr, rms));
    }
    let mut errs: Vec<(usize, f64)> = Vec::new();
    for (i, s) in samples.iter().enumerate() {
        if let Ok((_, r)) = pnp::solve_pnp(&s.points, &intr, 0.0) {
            errs.push((i, r));
        }
    }
    if errs.len() != samples.len() {
        return Ok((intr, rms));
    }
    let mut vals: Vec<f64> = errs.iter().map(|(_, r)| *r).collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = vals[vals.len() / 2];
    let thr = (med * 3.0).max(5.0);
    let keep: Vec<usize> = errs.iter().filter(|(_, r)| *r <= thr).map(|(i, _)| *i).collect();
    if keep.len() == samples.len() || keep.len() < 4 {
        return Ok((intr, rms));
    }
    eprintln!(
        "[内参] 第二次剔除 {} 张（残差 > {:.2}px，中位数 {:.2}px），用剩余 {} 张重标",
        samples.len() - keep.len(),
        thr,
        med,
        keep.len()
    );
    let kept: Vec<CalibSample> = keep.iter().map(|&i| samples[i].clone()).collect();
    calibrate_core(&kept)
}

/// 用固定内参筛掉明显不对的图（不依赖可能已经发散的内参）。
fn drop_outliers(samples: &[CalibSample], thr_px: f64) -> Vec<CalibSample> {
    if samples.is_empty() {
        return Vec::new();
    }
    let w = samples[0].w as f64;
    let h = samples[0].h as f64;
    let judge = CameraIntrinsics {
        fx: 650.0,
        fy: 650.0,
        cx: w * 0.5,
        cy: h * 0.5,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    samples
        .iter()
        .filter(|s| {
            pnp::solve_pnp(&s.points, &judge, 0.0)
                .map(|(_, r)| r <= thr_px)
                .unwrap_or(false)
        })
        .cloned()
        .collect()
}

/// 一版标定（不做手性统一、不做离群剔除）。
fn calibrate_core(samples: &[CalibSample]) -> anyhow::Result<(CameraIntrinsics, f64)> {
    ensure!(samples.len() >= 3, "内参标定至少需要 3 张图（建议 15~20 张）");
    for s in samples {
        ensure!(s.points.len() >= 6, "有标定图只检出 {} 个点，至少要 6 个", s.points.len());
    }
    let w = samples[0].w as f64;
    let h = samples[0].h as f64;

    // ---- 1. 单应 + 线性内参
    let (_homs, mut intr) = homographies_and_linear(samples, w, h)?;

    // ---- 4. 交替优化（每张图打一行进度：debug 构建下这一步要到分钟级，
    // 不打印就又变成"看起来卡死"）
    for round in 0..3 {
        let ci = intr.to_config();
        let mut poses: Vec<Iso> = Vec::with_capacity(samples.len());
        for (i, s) in samples.iter().enumerate() {
            eprintln!("[内参] 第 {} 轮：外参 {}/{}（{} 点）", round + 1, i + 1, samples.len(), s.points.len());
            match pnp::solve_pnp(&s.points, &ci, 0.0) {
                Ok((iso, _)) => poses.push(iso),
                Err(e) => anyhow::bail!("第 {round} 轮求解外参失败：{e:#}"),
            }
        }
        let before = total_rms(&intr, samples, &poses);
        intr = refine_intrinsics(&intr, samples, &poses);
        let after = total_rms(&intr, samples, &poses);
        eprintln!("[内参] 第 {} 轮完成：RMS {} -> {}", round + 1, before, after);
        if (before - after).abs() < 1e-4 && round >= 1 {
            break;
        }
    }

    // ---- 4. 最终 RMS ----
    let ci = intr.to_config();
    let mut poses = Vec::with_capacity(samples.len());
    for s in samples {
        poses.push(pnp::solve_pnp(&s.points, &ci, 0.0)?.0);
    }
    let rms = total_rms(&intr, samples, &poses);
    Ok((ci, rms))
}

/// 单应 + 线性内参（含数据退化时的兜底初值）。
fn homographies_and_linear(
    samples: &[CalibSample],
    w: f64,
    h: f64,
) -> anyhow::Result<(Vec<na::Matrix3<f64>>, Intr6)> {
    let mut homs = Vec::with_capacity(samples.len());
    for s in samples {
        // 单应求解与 PnP 共用 `pnp::estimate_homography`：这里传**像素**坐标（不解畸变），
        // world 点取 `(x_mm, y_mm, 0)`——函数只用前两维，与 PnP 那条路径同一份 DLT。
        let wpts: Vec<[f64; 3]> = s.points.iter().map(|p| [p.x_mm, p.y_mm, 0.0]).collect();
        let npts: Vec<[f64; 2]> = s.points.iter().map(|p| [p.u, p.v]).collect();
        homs.push(
            pnp::estimate_homography(&wpts, &npts).with_context(|| "某张标定图求单应失败")?,
        );
    }
    let intr = match linear_intrinsics(&homs, w, h) {
        Some(i) => i,
        None => {
            // 数据退化时的兜底：合理初值，后面靠交替优化救回来。
            // 初值取 `max(w,h)` 的**一半**（1280 宽 → 640），不要取全景宽：
            // 1280 意味着 FOV≈53°，偏离真实焦距（600~800）太远，交替优化会从远端
            // 出发收敛到错误局部极小——实测 fx=1758 / cy=228 / k1=-1.01 / k2=1.2
            // （全是边界值）、RMS 8.9px。
            let f0 = w.max(h) * 0.5;
            eprintln!("[calib] 线性内参解退化，改用初值 fx=fy={f0:.1}, 主点=图像中心");
            Intr6 {
                fx: f0,
                fy: f0,
                cx: w * 0.5,
                cy: h * 0.5,
                k1: 0.0,
                k2: 0.0,
            }
        }
    };
    Ok((homs, intr))
}

/// 统一世界点集的手性。
///
/// 同一个物理棋盘格，检测出的黑格编号有可能是"镜像"的一套（世界 x 轴反了）。
/// 镜像点集不是板点集的刚体变换，PnP 只能给出几百 px 的残差；张正友看到这种残差
/// 会当成"内参没收敛"，表现为合并 RMS 340px、反复迭代不出结果。
///
/// **不用全局线性内参做判定**：18 张现场图里有 2/3 是镜像，线性解会被这批坏图带偏
/// （实测解出 fy=474，真实是 ~650），拿它判手性反而判不准。这里用一个固定的通用初值
/// （fx=fy=650、主点=图像中心），差异是"几百 px vs 几 px"量级，足够可靠。
///
/// **只试两种变换**（原样 / x 取反）：`x` 反和 `y` 反都能修镜像，但**不能交换 i/j**，
/// 交换会让这张图的世界点集与其它图不同，标定照样发散布。
/// 每张图只用 12 个点试解（判手性不需要精度）。
fn unify_chirality(samples: &[CalibSample]) -> Vec<CalibSample> {
    let w = samples[0].w as f64;
    let h = samples[0].h as f64;
    let ci = CameraIntrinsics {
        fx: 650.0,
        fy: 650.0,
        cx: w * 0.5,
        cy: h * 0.5,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    samples
        .iter()
        .map(|s| {
            let sub = subsample(&s.points, 12);
            let r0 = pnp::solve_pnp(&sub, &ci, 0.0).map(|(_, r)| r).unwrap_or(f64::INFINITY);
            let mut flipped = sub.clone();
            for p in &mut flipped {
                p.x_mm = -p.x_mm;
            }
            let r1 = pnp::solve_pnp(&flipped, &ci, 0.0).map(|(_, r)| r).unwrap_or(f64::INFINITY);
            if r1 < r0 {
                let mut pts = s.points.clone();
                for p in &mut pts {
                    p.x_mm = -p.x_mm;
                }
                CalibSample { points: pts, w: s.w, h: s.h }
            } else {
                s.clone()
            }
        })
        .collect()
}

/// 均匀取 `k` 个点（按索引步长），用于快速试解。
fn subsample(pts: &[BoardPoint], k: usize) -> Vec<BoardPoint> {
    if pts.len() <= k {
        return pts.to_vec();
    }
    let step = pts.len() as f64 / k as f64;
    (0..k).map(|i| pts[((i as f64) * step) as usize]).collect()
}

/// 棋盘格覆盖检查：四个象限、图像边缘是否有观测点。
///
/// 附录 E 要求"必须覆盖四角"，否则主点和径向畸变几乎不可分辨。
pub(crate) fn coverage_report(samples: &[CalibSample]) -> String {
    if samples.is_empty() {
        return "没有标定图".into();
    }
    let missing = coverage_missing(samples);
    if missing.is_empty() {
        format!("覆盖：九宫格全有观测（{} 张图）", samples.len())
    } else {
        format!("覆盖不足：{missing:?} 没有观测点（{} 张图）", samples.len())
    }
}

/// 覆盖不足的九宫格名字（空 = 九宫格全有观测）。
///
/// 把覆盖判定抽成结构化接口：调用方才能据此给出"补拍 / 仍然标定 / 退出"，
/// 而不是只打印一行字。
pub(crate) fn coverage_missing(samples: &[CalibSample]) -> Vec<&'static str> {
    let names = [
        ["左上", "上中", "右上"],
        ["左中", "中心", "右中"],
        ["左下", "下中", "右下"],
    ];
    if samples.is_empty() {
        return names.iter().flatten().copied().collect();
    }
    let w = samples[0].w as f64;
    let h = samples[0].h as f64;
    // 3×3 网格，统计每格是否被观测点覆盖
    let mut grid = [[0usize; 3]; 3];
    for s in samples {
        for p in &s.points {
            let gx = ((p.u / w) * 3.0).floor().clamp(0.0, 2.0) as usize;
            let gy = ((p.v / h) * 3.0).floor().clamp(0.0, 2.0) as usize;
            grid[gy][gx] += 1;
        }
    }
    let mut missing = Vec::new();
    for (gy, row) in grid.iter().enumerate() {
        for (gx, &c) in row.iter().enumerate() {
            if c == 0 {
                missing.push(names[gy][gx]);
            }
        }
    }
    missing
}

// ==========================================================================
// 内部
// ==========================================================================

#[derive(Debug, Clone, Copy)]
struct Intr6 {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
}

impl Intr6 {
    fn to_config(self) -> CameraIntrinsics {
        CameraIntrinsics {
            fx: self.fx,
            fy: self.fy,
            cx: self.cx,
            cy: self.cy,
            k1: self.k1,
            k2: self.k2,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }
}

/// `v_ij`：`h_iᵀ·B·h_j` 关于 `B` 六个独立元素 `[b11,b12,b22,b13,b23,b33]` 的系数向量。
///
/// 展开 `h_iᵀ B h_j`（`B` 对称）：
/// ```text
/// b11·h1i·h1j + b12·(h1i·h2j+h2i·h1j) + b22·h2i·h2j
/// + b13·(h1i·h3j+h3i·h1j) + b23·(h2i·h3j+h3i·h2j) + b33·h3i·h3j
/// ```
fn v_ij(h: &na::Matrix3<f64>, i: usize, j: usize) -> na::Vector6<f64> {
    let h1i = h[(0, i)];
    let h2i = h[(1, i)];
    let h3i = h[(2, i)];
    let h1j = h[(0, j)];
    let h2j = h[(1, j)];
    let h3j = h[(2, j)];
    na::Vector6::new(
        h1i * h1j,
        h1i * h2j + h2i * h1j,
        h2i * h2j,
        h3i * h1j + h1i * h3j,
        h3i * h2j + h2i * h3j,
        h3i * h3j,
    )
}

/// 张正友线性内参：解 `B = K⁻ᵀ·K⁻¹` 的 6 个元素。
///
/// **约束**：每个单应 `H = [h1 h2 h3]` 满足
/// ```text
/// h1ᵀ·B·h2 = 0        （正交）
/// h1ᵀ·B·h1 = h2ᵀ·B·h2  （等模）
/// ```
/// 把 `v_ij = coeff(h_iᵀ·B·h_j)` 堆成 `2n×6` 的 `A`，`A·b = 0` 取零空间。
/// 由 `B` 反解（取 `γ=0` 的简化）：
/// ```text
/// cy = (b12·b13 − b11·b23) / (b11·b22 − b12²)
/// λ  = b33 − (b13² + cy·(b12·b13 − b11·b23)) / b11
/// fx = √(λ/b11)   fy = √(λ·b11/(b11·b22 − b12²))
/// cx = γ·cy/fy − b13·fx²/λ
/// ```
/// 解退化或焦距/主点不物理时返回 `None`，由调用方退到初值 + 交替优化。
fn linear_intrinsics(homs: &[na::Matrix3<f64>], w: f64, h: f64) -> Option<Intr6> {
    let n = homs.len();
    let mut a = na::DMatrix::<f64>::zeros(2 * n, 6);
    for (k, hom) in homs.iter().enumerate() {
        let v12 = v_ij(hom, 0, 1);
        let v11 = v_ij(hom, 0, 0);
        let v22 = v_ij(hom, 1, 1);
        for j in 0..6 {
            a[(2 * k, j)] = v12[j];
            a[(2 * k + 1, j)] = v11[j] - v22[j];
        }
    }
    let svd = a.svd(false, true);
    let v_t = svd.v_t.as_ref()?;
    let col = v_t.row(5).transpose();
    let b11 = col[(0, 0)];
    let b12 = col[(1, 0)];
    let b22 = col[(2, 0)];
    let b13 = col[(3, 0)];
    let b23 = col[(4, 0)];
    let b33 = col[(5, 0)];

    let denom = b11 * b22 - b12 * b12;
    if denom.abs() < 1e-18 || b11.abs() < 1e-18 {
        return None;
    }
    let cy0 = (b12 * b13 - b11 * b23) / denom;
    let lambda = b33 - (b13 * b13 + cy0 * (b12 * b13 - b11 * b23)) / b11;
    if lambda / b11 <= 0.0 || (lambda * b11 / denom) <= 0.0 {
        return None;
    }
    let fx = (lambda / b11).sqrt();
    let fy = (lambda * b11 / denom).sqrt();
    let gamma = -b12 * fx * fx * fy / lambda;
    let cx = gamma * cy0 / fy - b13 * fx * fx / lambda;
    if !fx.is_finite() || !fy.is_finite() || !cx.is_finite() || !cy0.is_finite() {
        return None;
    }
    // 物理合理性：焦距应在图像尺寸的 0.1~20 倍之间，主点不该跑到图外
    if fx < w * 0.1 || fx > w * 20.0 || fy < h * 0.1 || fy > h * 20.0 {
        return None;
    }
    if cx < -w * 0.5 || cx > w * 1.5 || cy0 < -h * 0.5 || cy0 > h * 1.5 {
        return None;
    }
    Some(Intr6 {
        fx,
        fy,
        cx,
        cy: cy0,
        k1: 0.0,
        k2: 0.0,
    })
}

/// 内参交替精化：外参固定，只调 `[fx,fy,cx,cy,k1,k2]`。
///
/// **优化问题**：`min_θ Σ_ij ‖π(θ, T_i, X_j) − p_ij‖²`，`π` 为投影+畸变。
/// 每轮用**数值雅可比**（中心差分）组正规方程 `(JᵀJ + 阻尼)·Δ = −Jᵀr`，
/// 再按 `Δ ≤ 初值的 5%` 限步（`fx/fy` 5%、`cx/cy` 5px、`k1/k2` 0.05），
/// `total_rms` 比上一轮恶化 >1.5 倍就回退（防跑飞）。
fn refine_intrinsics(intr: &Intr6, samples: &[CalibSample], poses: &[Iso]) -> Intr6 {
    let mut k = *intr;
    let mut p = [k.fx, k.fy, k.cx, k.cy, k.k1, k.k2];
    let mut prev = total_rms(&k, samples, poses);

    for _ in 0..8 {
        let mut jtj = na::Matrix6::<f64>::zeros();
        let mut jtr = na::Vector6::<f64>::zeros();
        let mut cost = 0.0f64;
        // 残差缓存的列式雅可比
        let mut jac: Vec<[f64; 6]> = Vec::new();
        let mut res: Vec<f64> = Vec::new();

        for (s, pose) in samples.iter().zip(poses.iter()) {
            for p_obs in s.points.iter() {
                let w3 = na::Vector3::new(p_obs.x_mm, p_obs.y_mm, 0.0);
                let pc = pose.transform_point(&na::Point3::from(w3));
                if pc.z <= 1e-6 {
                    continue;
                }
                let uv = project_pc(&pc, &k);
                let (ru, rv) = (uv[0] - p_obs.u, uv[1] - p_obs.v);
                cost += ru * ru + rv * rv;
                res.push(ru);
                res.push(rv);

                let mut row = [[0.0f64; 6]; 2];
                let eps = 1e-6;
                for j in 0..6 {
                    let mut kp = k;
                    let mut km = k;
                    set_param(&mut kp, j, p[j] + eps);
                    set_param(&mut km, j, p[j] - eps);
                    let up = project_pc(&pc, &kp);
                    let um = project_pc(&pc, &km);
                    row[0][j] = (up[0] - um[0]) / (2.0 * eps);
                    row[1][j] = (up[1] - um[1]) / (2.0 * eps);
                }
                jac.push(row[0]);
                jac.push(row[1]);
            }
        }
        if res.len() < 12 {
            break;
        }
        let nr = res.len();
        for i in 0..nr {
            let ri = res[i];
            let ji = jac[i];
            for a in 0..6 {
                jtr[a] += ji[a] * ri;
                for b in a..6 {
                    let v = ji[a] * jac[i][b];
                    jtj[(a, b)] += v;
                    if a != b {
                        jtj[(b, a)] += v;
                    }
                }
            }
        }
        for d in 0..6 {
            jtj[(d, d)] *= 1.0 + 1e-9;
            if jtj[(d, d)].abs() < 1e-12 {
                jtj[(d, d)] = 1e-12;
            }
        }
        let Some(delta) = jtj.lu().solve(&(-jtr)) else {
            break;
        };
        // 限步：单次更新不超过初值的 5%，避免跑飞
        let lim = [k.fx * 0.05, k.fy * 0.05, 5.0, 5.0, 0.05, 0.05];
        for d in 0..6 {
            let step = delta[d].clamp(-lim[d], lim[d]);
            p[d] += step;
        }
        k = Intr6 {
            fx: p[0],
            fy: p[1],
            cx: p[2],
            cy: p[3],
            k1: p[4],
            k2: p[5],
        };
        let cur = total_rms(&k, samples, poses);
        if !cur.is_finite() || cur > prev * 1.5 {
            // 发散：回退
            k = *intr;
            break;
        }
        if (prev - cur).abs() < 1e-6 * prev.max(1e-9) {
            break;
        }
        prev = cur;
        let _ = cost;
    }
    k
}

fn set_param(k: &mut Intr6, j: usize, v: f64) {
    match j {
        0 => k.fx = v,
        1 => k.fy = v,
        2 => k.cx = v,
        3 => k.cy = v,
        4 => k.k1 = v,
        5 => k.k2 = v,
        _ => {}
    }
}

/// 相机系点 → 像素：交给 PnP 那份 Brown-Conrady 正模型（`pnp::distort_norm_scalar`）。
///
/// 切向 `p1/p2` 与 `k3` 显式传 0：本标定只精化 `[fx,fy,cx,cy,k1,k2]`（理由见模块头），
/// 两处共用同一份算式，PnP 侧带切向时口径也不会和这里分叉。
fn project_pc(pc: &na::Point3<f64>, k: &Intr6) -> [f64; 2] {
    pnp::distort_norm_scalar(
        pc.x / pc.z,
        pc.y / pc.z,
        k.fx,
        k.fy,
        k.cx,
        k.cy,
        k.k1,
        k.k2,
        0.0,
        0.0,
        0.0,
    )
}

/// 全部点的重投影 RMS（像素）：`√(Σ(du²+dv²)/N)`。
fn total_rms(intr: &Intr6, samples: &[CalibSample], poses: &[Iso]) -> f64 {
    let mut acc = 0.0;
    let mut n = 0usize;
    for (s, pose) in samples.iter().zip(poses.iter()) {
        for p in s.points.iter() {
            let w3 = na::Vector3::new(p.x_mm, p.y_mm, 0.0);
            let pc = pose.transform_point(&na::Point3::from(w3));
            if pc.z <= 1e-6 {
                continue;
            }
            let uv = project_pc(&pc, intr);
            let du = uv[0] - p.u;
            let dv = uv[1] - p.v;
            acc += du * du + dv * dv;
            n += 1;
        }
    }
    if n == 0 {
        f64::INFINITY
    } else {
        (acc / n as f64).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intrinsics_recover_from_perfect_data() {
        // 真值内参
        let truth = Intr6 {
            fx: 820.0,
            fy: 815.0,
            cx: 641.0,
            cy: 355.0,
            k1: 0.0,
            k2: 0.0,
        };
        let ci = truth.to_config();
        // 生成若干视角的观测（无畸变，所以标定结果应能贴近真值）
        let mut samples = Vec::new();
        let views = [
            (0.00, 0.00, 0.0, 0.0, 0.0),
            (0.10, -0.08, 0.12, -0.10, 0.05),
            (-0.12, 0.06, -0.15, 0.08, -0.06),
            (0.05, 0.10, 0.08, 0.12, 0.03),
            (0.14, 0.04, -0.05, -0.05, 0.10),
        ];
        for (tx, ty, rz, tx2, ty2) in views {
            let r = na::UnitQuaternion::from_euler_angles(0.35, 0.15, rz);
            let t = na::Vector3::new(300.0 + tx * 100.0, 50.0 + ty * 100.0, 520.0 + tx2 * 100.0);
            let iso = Iso::from_parts(na::Translation3::from(t), r);
            let mut pts = Vec::new();
            for i in 0..5 {
                for j in 0..4 {
                    let (x, y) = (i as f64 * 20.0, j as f64 * 20.0);
                    let _ = ty2;
                    let pc = iso.transform_point(&na::Point3::new(x, y, 0.0));
                    if pc.z <= 1.0 {
                        continue;
                    }
                    let uv = project_pc(&pc, &truth);
                    pts.push(BoardPoint {
                        u: uv[0],
                        v: uv[1],
                        x_mm: x,
                        y_mm: y,
                    });
                }
            }
            samples.push(CalibSample {
                points: pts,
                w: 1280,
                h: 720,
            });
        }
        let (got, rms) = calibrate_intrinsics(&samples).unwrap();
        assert!(rms < 0.05, "RMS 应该很小，实际 {rms}");
        assert!(
            (got.fx - 820.0).abs() < 5.0,
            "fx 结果 {} 偏离真值 820",
            got.fx
        );
        assert!(
            (got.cx - 641.0).abs() < 8.0,
            "cx 结果 {} 偏离真值 641",
            got.cx
        );
        let _ = ci;
    }
}
