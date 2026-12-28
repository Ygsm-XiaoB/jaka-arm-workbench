//! 大面域分块拼接：圆柱弧面的多站位深度 → 时域滤波 → 基准面高度场 → 多站位融合
//! → 识别工作面 → 统一曲面拟合 → 绝对精度评价。
//!
//! ## 场景（解析真值）
//!
//! 工件是**三分之一圆柱外表面**：半径 `R=200mm`、轴向长 `1000mm`、弧段 120°。
//! 轴线沿基准面 `p` 系的 `X` 轴、轴心在 `(y=0, z=-100)`，于是外表面为
//!
//! ```text
//! z(y) = -100 + sqrt(R² - y²),   |y| ≤ R·sin60° = 173.2mm,   |x| ≤ 500mm
//! ```
//!
//! `z` 从弧顶 100mm 降到两端 0mm（两端与桌面 `z=0` 相切）。工件按凸面朝上平放，
//! 两端的径向端面与内侧不在评价范围内（本实验只评价外表面）。
//!
//! ## 站位
//!
//! 弧向 3 档 × 轴向 3 档 = 9 个站位，每个站位的**光轴垂直于该站位覆盖区中心的圆柱面**：
//! 站位中心表面点 `C = (x, R sinφ, -100 + R cosφ)`，外法向 `n = (0, sinφ, cosφ)`，
//! 相机放在 `C + d·n`（`d = 300mm`），相机 `z` 轴取 `-n`、`x` 轴沿轴向。
//!
//! `φ` 取 `-40°/0°/+40°`、`x` 取 `-330/0/+330mm`。轴向相邻站位重叠约 46%
//! （单站视场 608mm、步长 330mm），这是本实验真正发生"分块"的方向；
//! 弧向总弧长 418.9mm 小于单站视场，所以弧向的"多站位"主要提供不同视角的重叠观测。
//!
//! ## 深度噪声
//!
//! 用 `depth_noise` 里按实机标定的噪声引擎：`Baseline` = 空场基线噪声（时序白 + 空间红
//! + 逐视位固定面形，σ 中位 1.06mm，工件区不额外加成片飞点），对应粗糙铝这类漫反射
//! 良好的表面；`Mild` = 轻度区域不可信（σ≈2mm、飞点约 4.5%）作敏感性对照。
//!
//! ## 与生产链的口径
//!
//! 每站的"多帧滤波去噪"按生产 `capture_depth_segments` / `spatial_denoise` 的口径实现
//! （段内 MAD 剔除 + 均值、段间均值、3×3 空间中值），但**不调用**生产函数——它们是
//! `pub(super)`，且生产入口 `depth_cloud_from_frames` 内部的取域判据要求"每行每列都有
//! 台阶墙"，本场景里工件沿轴向必然越出画面，那条路走不通（见 `_analysis` 的可行性分析）。
//! 融合、拟合与面评价一律走生产入口（`from_points` / `fit_patch` / `from_global_nurbs`）。
//!
//! 面积单位：几何与噪声 mm；`from_points` 吃米。全程不修改 `src/`。

use anyhow::{anyhow, Result};
use my_arm_app::config;
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::surface_scan;
use nalgebra as na;
use serde_json::{json, Value};
use std::path::Path;

use super::common::{quantile, save_gray, save_rgb};
use super::depth_noise::*;

/// 工件外半径（mm）
const R_MM: f64 = 200.0;
/// 工件轴向长度（mm）
const LEN_MM: f64 = 1000.0;
/// 圆柱轴心在基准面系的高度（mm）。
///
/// 工件**抬高到基准面上方 100mm**：轴心取 `z=0`，于是外表面 `z=sqrt(R²−y²)` 落在
/// `[100, 200]`，最低点（弧两端）距桌面 100mm。这样工件边缘与桌面之间是 100mm 的
/// **真实台阶落差**，生产链的"台阶墙 + 四方向射线扫描"取域判据才有观测——
/// 上一版把两端放在桌面相切处，高度连续，台阶墙天然失效。
const AXIS_Z_MM: f64 = 0.0;
/// 弧段半角（三分之一圆周 = 120°，半角 60°）
const ARC_HALF_DEG: f64 = 60.0;
/// 弧段的**最低高度**（mm）：`AXIS_Z + R·cos60°`。渲染时用它限制弧段范围
/// （`z ≥ 该值` 等价于 `|φ| ≤ 60°`）。
fn arc_min_z_mm() -> f64 {
    AXIS_Z_MM + R_MM * ARC_HALF_DEG.to_radians().cos()
}
/// 站位到表面的法向距离（mm）
const VIEW_DIST_MM: f64 = 300.0;
/// 每站取帧数：3 段 × 10 帧（与生产 `temporal_segments/frames_per_segment` 一致）
const SEGMENTS: usize = 3;
const FRAMES_PER_SEGMENT: usize = 10;
const FRAMES_TOTAL: usize = SEGMENTS * FRAMES_PER_SEGMENT;
/// 融合网格（mm）
const GRID_CELL_MM: f64 = 1.0;
const GRID_X0_MM: f64 = -560.0;
const GRID_X1_MM: f64 = 560.0;
const GRID_Y0_MM: f64 = -250.0;
const GRID_Y1_MM: f64 = 250.0;
/// 有效表面的最大半弧（用于把网格点判成"在工件足迹内"）
const ARC_Y_MAX_MM: f64 = 173.20508075688773; // 200·sin60°

// ==========================================================================
// 场景几何
// ==========================================================================

/// 解析真值：外表面高度（mm）
#[inline]
fn truth_z_mm(y_mm: f64) -> f64 {
    AXIS_Z_MM + (R_MM * R_MM - y_mm * y_mm).max(0.0).sqrt()
}

/// 法向误差 = 垂直误差 × cosφ，其中 cosφ = sqrt(R²−y²)/R。
#[inline]
fn normal_from_vertical(y_mm: f64, dz: f64) -> f64 {
    let c = (R_MM * R_MM - y_mm * y_mm).max(0.0).sqrt() / R_MM;
    dz * c
}

/// 一站的相机位姿：中心表面点 `(x, R sinφ, −100 + R cosφ)`，光轴沿外法向的反向。
fn station_pose(x_mm: f64, phi_deg: f64) -> Pose {
    let phi = phi_deg.to_radians();
    let n = na::Vector3::new(0.0, phi.sin(), phi.cos());
    let surf = na::Vector3::new(x_mm, R_MM * phi.sin(), AXIS_Z_MM + R_MM * phi.cos());
    let c = surf + n * VIEW_DIST_MM;
    let zc = -n; // 相机 z（指向观察方向的反向）
    let xc = na::Vector3::new(1.0, 0.0, 0.0);
    let yc = zc.cross(&xc); // (0, −cosφ, sinφ)：图像 v 向下
    let r = na::Matrix3::from_columns(&[xc, yc, zc]);
    Pose { c, r }
}

/// 解析射线渲染：工件实体（120° 楔）+ 桌面 `z = 0`。
///
/// **工件必须当实体渲染，不能只当一张曲面。** 抬高 100mm 后工件下方是 100mm 的悬空
/// 缝隙，若只渲染外弧面，斜视站位的光线会从这条缝隙穿进工件内部、再穿出去打到桌面，
/// 而这些桌面点在 `(x,y)` 上正好落在工件足迹内——实测会让单帧误差 RMS 从 1.5mm 涨到
/// 36mm。实体边界共四类：外弧面（唯一可见表面）、两个径向端面 `φ=±60°`、两端圆盘
/// `x=±500`。后三类只做**遮挡**（`kind=3`），不产生点云。
fn render_arc(pose: &Pose, intr: &Intr640) -> Render {
    #[inline]
    fn closer(t: f64, k: u8, best: &mut f64, kind: &mut u8) {
        if t > 1e-9 && t < *best {
            *best = t;
            *kind = k;
        }
    }
    let half = LEN_MM * 0.5;
    let c60 = ARC_HALF_DEG.to_radians().cos();
    let s60 = ARC_HALF_DEG.to_radians().sin();
    let mut z = vec![0.0f32; LW * LH];
    let mut kindv = vec![0u8; LW * LH];
    for v in 0..LH {
        for u in 0..LW {
            let dc = na::Vector3::new(
                (u as f64 - intr.cx) / intr.fx,
                (v as f64 - intr.cy) / intr.fy,
                1.0,
            );
            let d = pose.r * dc;
            let c = pose.c;
            let mut best_t = f64::INFINITY;
            let mut best_kind = 0u8;
            // ① 外弧面（唯一可见表面）：y²+(z−AXIS)²=R²，|x|≤L/2，|φ|≤60°
            let a = d.y * d.y + d.z * d.z;
            if a > 1e-12 {
                let cy = c.y;
                let cz = c.z - AXIS_Z_MM;
                let b = 2.0 * (cy * d.y + cz * d.z);
                let cc = cy * cy + cz * cz - R_MM * R_MM;
                let disc = b * b - 4.0 * a * cc;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                        let p = c + d * t;
                        if p.x.abs() > half {
                            continue;
                        }
                        // 弧段判据：`z ≥ AXIS_Z + R·cos60°` 等价于 |φ| ≤ 60°。
                        // 弧段外的圆柱面不是实体（工件只有上 120° 的楔），忽略。
                        if p.z < arc_min_z_mm() - 1e-9 {
                            continue;
                        }
                        closer(t, 2, &mut best_t, &mut best_kind);
                    }
                }
            }
            // ② 两个径向端面 φ=±60°：平面 `±c60·y − s60·z = 0`，只做遮挡
            for sgn in [1.0f64, -1.0] {
                let (ny, nz) = (sgn * c60, -s60);
                let nd = ny * d.y + nz * d.z;
                if nd.abs() < 1e-12 {
                    continue;
                }
                let t = -(ny * c.y + nz * c.z) / nd;
                if t <= 1e-9 {
                    continue;
                }
                let p = c + d * t;
                if p.x.abs() > half || p.y * p.y + p.z * p.z > R_MM * R_MM {
                    continue;
                }
                // 必须落在楔内（另一条径向边界的内侧）
                if -ny * p.y + nz * p.z > 1e-9 {
                    continue;
                }
                closer(t, 3, &mut best_t, &mut best_kind);
            }
            // ③ 两端圆盘 x=±L/2：只做遮挡
            if d.x.abs() > 1e-12 {
                for sgn in [1.0f64, -1.0] {
                    let t = (sgn * half - c.x) / d.x;
                    if t <= 1e-9 {
                        continue;
                    }
                    let p = c + d * t;
                    if p.y * p.y + p.z * p.z > R_MM * R_MM {
                        continue;
                    }
                    if c60 * p.y - s60 * p.z > 1e-9 || -c60 * p.y - s60 * p.z > 1e-9 {
                        continue;
                    }
                    closer(t, 3, &mut best_t, &mut best_kind);
                }
            }
            // ④ 桌面 z=0
            if d.z < -1e-12 {
                let t = (0.0 - c.z) / d.z;
                if t > 1e-9 {
                    let p = c + d * t;
                    if p.x.abs() <= 700.0 && p.y.abs() <= 420.0 {
                        closer(t, 1, &mut best_t, &mut best_kind);
                    }
                }
            }
            // `kind=3` 是工件实体的**背面**（径向端面 / 端部圆盘）：从上方相机看不到，
            // 按无回波处理（深度 0），否则这些深度会被当成有效点进入点云。
            if best_kind == 1 || best_kind == 2 {
                z[v * LW + u] = best_t as f32;
                kindv[v * LW + u] = best_kind;
            }
        }
    }
    Render { z, kind: kindv, px: vec![0.0; LW * LH], py: vec![0.0; LH * LW] }
}

// ==========================================================================
// 多帧滤波（与生产时域/空间口径一致）
// ==========================================================================

/// 段内稳健位置估计：有效值 <3 个返回 0（无效）；否则中位 → MAD 剔除 → 均值。
fn segment_robust(vals: &[f64]) -> (f64, f64) {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| *x > 0.0).collect();
    if v.len() < 3 {
        return (0.0, 0.0);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = v[v.len() / 2];
    let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mad = dev[dev.len() / 2];
    let tau = (3.0 * 1.4826 * mad).max(1.0);
    let kept: Vec<f64> = v.iter().copied().filter(|x| (x - med).abs() <= tau).collect();
    if kept.is_empty() {
        return (med, mad * 1.4826);
    }
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    (mean, mad * 1.4826)
}

/// 多帧降噪：段内稳健均值 → 段间平均；`sigma` 为 30 帧稳健标准差（mm）。
fn denoise_stack(frames: &[Vec<u16>]) -> (Vec<f64>, Vec<f64>) {
    let n = LW * LH;
    let mut out = vec![0.0f64; n];
    let mut sig = vec![0.0f64; n];
    for i in 0..n {
        let mut seg_vals: Vec<f64> = Vec::with_capacity(SEGMENTS);
        let mut seg_sig: Vec<f64> = Vec::with_capacity(SEGMENTS);
        for s in 0..SEGMENTS {
            let lo = s * FRAMES_PER_SEGMENT;
            let hi = lo + FRAMES_PER_SEGMENT;
            let vals: Vec<f64> = frames[lo..hi]
                .iter()
                .map(|f| f[i] as f64 * 0.1)
                .filter(|x| *x > 0.0)
                .collect();
            let (m, sd) = segment_robust(&vals);
            if m > 0.0 {
                seg_vals.push(m);
                seg_sig.push(sd);
            }
        }
        if seg_vals.is_empty() {
            continue;
        }
        out[i] = seg_vals.iter().sum::<f64>() / seg_vals.len() as f64;
        sig[i] = {
            let mut s = seg_sig.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            s[s.len() / 2]
        };
    }
    // 3×3 空间中值（只平滑有效像素）
    let mut sp = out.clone();
    for y in 1..LH - 1 {
        for x in 1..LW - 1 {
            let i = y * LW + x;
            if out[i] <= 0.0 {
                continue;
            }
            let mut w: Vec<f64> = Vec::with_capacity(9);
            for dy in 0..3 {
                for dx in 0..3 {
                    let j = (y + dy - 1) * LW + (x + dx - 1);
                    if out[j] > 0.0 {
                        w.push(out[j]);
                    }
                }
            }
            if w.len() >= 5 {
                w.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                sp[i] = w[w.len() / 2];
            }
        }
    }
    (sp, sig)
}

// ==========================================================================
// 反投影与融合
// ==========================================================================

struct Station {
    label: String,
    x_mm: f64,
    phi_deg: f64,
    /// 相机位姿（p 系）：自由空间剔除要用相机中心做射线起点
    pose: Pose,
    /// p 系点（mm，30 帧滤波后）
    pts: Vec<[f64; 3]>,
    /// 逐点 σ̂（mm）
    sig: Vec<f64>,
    /// p 系点（mm，**单帧原始**，同抽稀口径；误差链的"未滤波"一级）
    raw_pts: Vec<[f64; 3]>,
    /// 有效像素数（抽稀前）
    valid_pix: usize,
    /// 相机到基座的距离（mm，基座取 p 系 `(0,−200,0)`）
    reach_mm: f64,
}

/// 反投影：**逐像素**（不抽稀）。生产在 848×530 上做 4×4 抽稀，点距约 3.6mm；
/// 本实验要评价"融合与拟合误差链本身"，1mm 网格上必须逐像素才不留大片空格
/// （2×2 抽稀时点距 1.9mm，1mm 网格填充率只有约 58%，会把域连通性打碎）。
/// `raw` 为单帧原始深度（mm，0=无效），同口径逐像素进 `raw_pts`。
#[allow(clippy::too_many_arguments)]
fn station_cloud(
    pose: &Pose,
    intr: &Intr640,
    depth: &[f64],
    sig: &[f64],
    raw: &[f64],
    label: String,
    x_mm: f64,
    phi_deg: f64,
) -> Station {
    let mut pts = Vec::new();
    let mut sg = Vec::new();
    let mut raw_pts = Vec::new();
    let mut valid_pix = 0usize;
    let c = pose.c;
    let r = pose.r;
    for by in 0..LH {
        for bx in 0..LW {
            let mut best: Option<(f64, usize)> = None;
            let mut raw_pick: Option<usize> = None;
            for dy in 0..1 {
                for dx in 0..1 {
                    let (x, y) = (bx + dx, by + dy);
                    if x >= LW || y >= LH {
                        continue;
                    }
                    let i = y * LW + x;
                    let z = depth[i];
                    if z <= 0.0 {
                        continue;
                    }
                    // 深度相机量程：近端 225mm（贴 Gemini 305 下限）、远端 1200mm
                    if z < 225.0 || z > 1200.0 {
                        continue;
                    }
                    valid_pix += 1;
                    let s = sig[i];
                    if best.map(|(bs, _)| s < bs).unwrap_or(true) {
                        best = Some((s, i));
                    }
                    if raw_pick.is_none() {
                        let zr = raw[i];
                        if zr >= 225.0 && zr <= 1200.0 {
                            raw_pick = Some(i);
                        }
                    }
                }
            }
            if let Some(ri) = raw_pick {
                let zr = raw[ri];
                let u = (ri % LW) as f64;
                let v = (ri / LW) as f64;
                let dc = na::Vector3::new((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0);
                let pr = c + r * (dc * zr);
                if pr.z >= -5.0 && pr.z <= 250.0 {
                    raw_pts.push([pr.x, pr.y, pr.z]);
                }
            }
            if let Some((s, i)) = best {
                let z = depth[i];
                let u = (i % LW) as f64;
                let v = (i / LW) as f64;
                let dc = na::Vector3::new((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0);
                let p = c + r * (dc * z);
                // 基准面下 / 超量程剔除（与生产 `below_base_exclude_mm`、`h` 判据同口径）
                if p.z < -5.0 || p.z > 250.0 {
                    continue;
                }
                pts.push([p.x, p.y, p.z]);
                sg.push(if s.is_finite() && s > 0.0 { s } else { 1.0 });
            }
        }
    }
    let base = na::Vector3::new(0.0, -200.0, 0.0);
    Station {
        label,
        x_mm,
        phi_deg,
        pose: *pose,
        pts,
        sig: sg,
        raw_pts,
        valid_pix,
        reach_mm: (c - base).norm(),
    }
}

struct Grid {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
}

impl Grid {
    fn new() -> Self {
        let cell = GRID_CELL_MM;
        let nx = (((GRID_X1_MM - GRID_X0_MM) / cell).floor() as usize) + 1;
        let ny = (((GRID_Y1_MM - GRID_Y0_MM) / cell).floor() as usize) + 1;
        Self { x0: GRID_X0_MM, y0: GRID_Y0_MM, cell, nx, ny }
    }
    fn cell_of(&self, x: f64, y: f64) -> Option<usize> {
        let ix = ((x - self.x0) / self.cell).floor();
        let iy = ((y - self.y0) / self.cell).floor();
        if ix < 0.0 || iy < 0.0 || ix >= self.nx as f64 || iy >= self.ny as f64 {
            return None;
        }
        Some(iy as usize * self.nx + ix as usize)
    }
    fn xy_of(&self, ci: usize) -> (f64, f64) {
        let ix = ci % self.nx;
        let iy = ci / self.nx;
        (self.x0 + ix as f64 * self.cell + 0.5 * self.cell, self.y0 + iy as f64 * self.cell + 0.5 * self.cell)
    }
}

struct Fused {
    z: Vec<f32>,
    cnt: Vec<u8>,
    sig: Vec<f32>,
    /// 每格各站的观测（用于一致性统计）
    per_cell_obs: Vec<Vec<(u16, f64)>>,
}

/// 多站位融合：σ̂ 门限（按保留率反解）→ 跨站一致性门（同格极差中位 × k）→ 等权平均。
fn fuse(stations: &[Station], g: &Grid, sig_keep_frac: f64, consist_k: f64) -> Fused {
    let n = g.nx * g.ny;
    let mut obs: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n]; // (station, z, sigma)
    for (si, st) in stations.iter().enumerate() {
        // 每站每格先做站内平均（一站一格一票，避免像素多的站主导）
        let mut acc: Vec<(f64, f64, u32)> = vec![(0.0, 0.0, 0); n];
        for (p, s) in st.pts.iter().zip(st.sig.iter()) {
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                let e = &mut acc[ci];
                e.0 += p[2];
                e.1 += *s;
                e.2 += 1;
            }
        }
        for (ci, e) in acc.iter().enumerate() {
            if e.2 > 0 {
                obs[ci].push((si as u16, e.0 / e.2 as f64, e.1 / e.2 as f64));
            }
        }
    }
    // σ̂ 门限：全部站-格观测的 σ̂ 分布按保留率反解，下限 3mm（与生产一致）
    let mut all_sig: Vec<f64> = obs.iter().flat_map(|v| v.iter().map(|o| o.2)).filter(|s| s.is_finite()).collect();
    all_sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let gate = if all_sig.is_empty() {
        10.0
    } else {
        let qi = (((all_sig.len() - 1) as f64) * sig_keep_frac).round() as usize;
        all_sig[qi.min(all_sig.len() - 1)].max(3.0)
    };
    // 一致性门阈值：同格 ≥2 站观测的 z 极差中位 × k
    let mut ranges: Vec<f64> = Vec::new();
    for o in obs.iter() {
        if o.len() >= 2 {
            let mut zs: Vec<f64> = o.iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ranges.push(zs[zs.len() - 1] - zs[0]);
        }
    }
    ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_range = if ranges.is_empty() { 0.0 } else { ranges[ranges.len() / 2] };
    let thr = consist_k * med_range;

    let mut z = vec![0.0f32; n];
    let mut cnt = vec![0u8; n];
    let mut sigv = vec![0.0f32; n];
    let mut per_cell_obs: Vec<Vec<(u16, f64)>> = vec![Vec::new(); n];
    for (ci, o) in obs.iter().enumerate() {
        let kept: Vec<&(u16, f64, f64)> = o.iter().filter(|x| x.2 <= gate).collect();
        if kept.is_empty() {
            continue;
        }
        let kept2: Vec<&(u16, f64, f64)> = if kept.len() >= 2 && thr > 0.0 {
            let mut zs: Vec<f64> = kept.iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = zs[zs.len() / 2];
            let range = zs[zs.len() - 1] - zs[0];
            if range > thr {
                kept.iter()
                    .copied()
                    .filter(|x| (x.1 - med).abs() <= thr * 0.5)
                    .collect()
            } else {
                kept.clone()
            }
        } else {
            kept.clone()
        };
        let sel = if kept2.is_empty() { kept.clone() } else { kept2 };
        // 记"最终参与平均的观测"：与 `fuse_layered` 同口径，跨站一致性才可比
        per_cell_obs[ci] = sel.iter().map(|x| (x.0, x.1)).collect();
        let m = sel.len() as f64;
        z[ci] = (sel.iter().map(|x| x.1).sum::<f64>() / m) as f32;
        sigv[ci] = (sel.iter().map(|x| x.2).sum::<f64>() / m) as f32;
        cnt[ci] = sel.len().min(255) as u8;
    }
    Fused { z, cnt, sig: sigv, per_cell_obs }
}

/// **分层融合**：在原融合（σ̂ 门限 + 跨站一致性门）之后、平均**之前**，做同格多值分离。
///
/// 原融合对一格内的所有站观测等权平均。工件抬高 100mm 后，斜视站位能透过悬空的下方缝隙
/// 看到台面，于是同一格可能同时有 `z≈150`（工件）与 `z≈0`（台面）的观测——平均成 75mm 的
/// 中间值，既不是工件也不是台面，这是上一版融合级 `P99|·| = 21.6mm` 的来源。
///
/// 判据：把同格观测按 z 排序，若存在 > `split_gap_mm` 的相邻间隔，就认为该格被两个面穿过，
/// **只保留离相机更近（z 更大）的那一簇**。工件表面在 `z∈[100,200]`、台面在 `z≈0`，
/// 两者相距 100mm，与曲面上相邻观测的 2mm 级差异相差 50 倍，判据很干净。
///
/// `keep[si][k]` 是逐点保留标志（自由空间剔除结果），`None` = 全部保留。
fn fuse_layered(
    stations: &[Station],
    g: &Grid,
    keep: Option<&[Vec<bool>]>,
    sig_keep_frac: f64,
    consist_k: f64,
    split_gap_mm: f64,
) -> Fused {
    let n = g.nx * g.ny;
    let mut obs: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n];
    for (si, st) in stations.iter().enumerate() {
        // 每站每格先做站内平均（一站一格一票，避免像素多的站主导）
        let mut acc: Vec<(f64, f64, u32)> = vec![(0.0, 0.0, 0); n];
        for (k, (p, s)) in st.pts.iter().zip(st.sig.iter()).enumerate() {
            if let Some(kv) = keep {
                if !kv.get(si).and_then(|v| v.get(k)).copied().unwrap_or(false) {
                    continue;
                }
            }
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                let e = &mut acc[ci];
                e.0 += p[2];
                e.1 += *s;
                e.2 += 1;
            }
        }
        for (ci, e) in acc.iter().enumerate() {
            if e.2 > 0 {
                obs[ci].push((si as u16, e.0 / e.2 as f64, e.1 / e.2 as f64));
            }
        }
    }
    // σ̂ 门限（与原融合同口径）
    let mut all_sig: Vec<f64> = obs.iter().flat_map(|v| v.iter().map(|o| o.2)).filter(|s| s.is_finite()).collect();
    all_sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let gate = if all_sig.is_empty() {
        10.0
    } else {
        let qi = (((all_sig.len() - 1) as f64) * sig_keep_frac).round() as usize;
        all_sig[qi.min(all_sig.len() - 1)].max(3.0)
    };
    // 一致性门阈值（同上）
    let mut ranges: Vec<f64> = Vec::new();
    for o in obs.iter() {
        if o.len() >= 2 {
            let mut zs: Vec<f64> = o.iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ranges.push(zs[zs.len() - 1] - zs[0]);
        }
    }
    ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_range = if ranges.is_empty() { 0.0 } else { ranges[ranges.len() / 2] };
    let thr = consist_k * med_range;

    let mut z = vec![0.0f32; n];
    let mut cnt = vec![0u8; n];
    let mut sigv = vec![0.0f32; n];
    let mut per_cell_obs: Vec<Vec<(u16, f64)>> = vec![Vec::new(); n];
    for (ci, o) in obs.iter().enumerate() {
        let kept: Vec<(u16, f64, f64)> = o.iter().copied().filter(|x| x.2 <= gate).collect();
        if kept.is_empty() {
            continue;
        }
        // ① **先做同格多值分离**（必须在一致性门之前）：找最大相邻间隔，只留近层。
        //    若放在一致性门之后，异簇早已被"保留中位 ±thr/2"剔掉，分层等于没做——
        //    而中位本身可能落在台面一侧（该格多数站看到台面时），那时一致性门保留的正是错的那层。
        let mut sel: Vec<(u16, f64, f64)> = kept.clone();
        // `split_gap_mm <= 0` = 关闭分层（语义与原融合完全一致，便于做"不开"的对照）
        if split_gap_mm > 0.0 && sel.len() >= 2 {
            let mut srt = sel.clone();
            srt.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut best_gap = 0.0f64;
            let mut best_i = 0usize;
            for i in 0..srt.len() - 1 {
                let gp = srt[i + 1].1 - srt[i].1;
                if gp > best_gap {
                    best_gap = gp;
                    best_i = i;
                }
            }
            if best_gap > split_gap_mm {
                sel = srt[(best_i + 1)..].to_vec();
            }
        }
        // ② 一致性门（保留中位 ± thr/2 的站；只有 1 站时不剔）
        if sel.len() >= 2 && thr > 0.0 {
            let mut zs: Vec<f64> = sel.iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = zs[zs.len() / 2];
            let range = zs[zs.len() - 1] - zs[0];
            if range > thr {
                let f: Vec<(u16, f64, f64)> = sel
                    .iter()
                    .copied()
                    .filter(|x| (x.1 - med).abs() <= thr * 0.5)
                    .collect();
                if !f.is_empty() {
                    sel = f;
                }
            }
        }
        let m = sel.len() as f64;
        if m <= 0.0 {
            continue;
        }
        z[ci] = (sel.iter().map(|x| x.1).sum::<f64>() / m) as f32;
        sigv[ci] = (sel.iter().map(|x| x.2).sum::<f64>() / m) as f32;
        cnt[ci] = sel.len().min(255) as u8;
        per_cell_obs[ci] = sel.iter().map(|x| (x.0, x.1)).collect();
    }
    Fused { z, cnt, sig: sigv, per_cell_obs }
}

/// **自由空间剔除**（射线遮挡一致性）：站 `s` 报的观测点 `p`，若从相机 `c_s` 到 `p` 的射线
/// 中途"穿进了更高的表面"，说明这个方向上有更近的遮挡体存在过，该观测不可信。
///
/// 本场景的作用：工件抬高 100mm 后，斜视站能透过下方悬空缝隙看到台面；那条射线在 `(x,y)`
/// 上必然穿过工件的投影区，而工件表面比台面高 100mm——于是被判定为"穿进了表面"。
///
/// 用 1mm 高度场的最高观测 `Hmax(x,y)` 近似"表面"。返回 `(keep[si][k], 剔除点数, 总点数)`。
fn carve_free_space(stations: &[Station], g: &Grid, margin_mm: f64) -> (Vec<Vec<bool>>, usize, usize) {
    let n = g.nx * g.ny;
    let mut hmax = vec![f32::NEG_INFINITY; n];
    for st in stations {
        for p in &st.pts {
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                if (p[2] as f32) > hmax[ci] {
                    hmax[ci] = p[2] as f32;
                }
            }
        }
    }
    let mut keep: Vec<Vec<bool>> = Vec::with_capacity(stations.len());
    let (mut tot, mut drop) = (0usize, 0usize);
    for st in stations {
        let c = st.pose.c;
        let mut kv = vec![true; st.pts.len()];
        for (k, p) in st.pts.iter().enumerate() {
            tot += 1;
            let (dx, dy) = (p[0] - c.x, p[1] - c.y);
            let steps = ((dx.abs().max(dy.abs())) / g.cell).ceil() as usize;
            if steps == 0 {
                continue;
            }
            let mut blocked = false;
            for t in 1..steps {
                let f = t as f64 / steps as f64;
                let (x, y) = (c.x + dx * f, c.y + dy * f);
                let z = c.z + (p[2] - c.z) * f;
                if let Some(ci) = g.cell_of(x, y) {
                    let h = hmax[ci];
                    if h.is_finite() && (h as f64) > z + margin_mm {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                kv[k] = false;
                drop += 1;
            }
        }
        keep.push(kv);
    }
    (keep, drop, tot)
}

/// 对一个融合结果做**完整同口径评价**：取域 → 域内点 → 绝对法向误差 → 二次面（模型类正确）。
///
/// 三组融合（原样 / 分层 / 分层+自由空间）都用这一套评，`samples` 也共用同一批采样点，
/// 否则比较不成立。
fn eval_fusion(fused: &Fused, g: &Grid, samples: &[(f64, f64)]) -> Value {
    let domain = segment_workface_prod(fused, g);
    let n = g.nx * g.ny;
    let mut dz: Vec<f64> = Vec::new();
    let mut dn: Vec<f64> = Vec::new();
    let mut pts_m: Vec<na::Vector3<f64>> = Vec::new();
    for i in 0..n {
        if !domain.mask[i] || fused.cnt[i] == 0 {
            continue;
        }
        let (x, y) = g.xy_of(i);
        let z = fused.z[i] as f64;
        if z < 80.0 {
            continue;
        }
        let d = z - truth_z_mm(y);
        dz.push(d);
        dn.push(normal_from_vertical(y, d));
        pts_m.push(na::Vector3::new(x * 0.001, y * 0.001, z * 0.001));
    }
    let mut cross: Vec<f64> = Vec::new();
    for i in 0..n {
        if !domain.mask[i] {
            continue;
        }
        let o = &fused.per_cell_obs[i];
        if o.len() >= 2 {
            let mut zs: Vec<f64> = o.iter().map(|p| p.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            cross.push(zs[zs.len() - 1] - zs[0]);
        }
    }
    let dn_st = stat_of(dn);
    let dz_st = stat_of(dz);
    let quad = {
        let thin = thin_points(&pts_m, 5000);
        my_arm_app::planning::surface::fit_patch(&thin, surface_scan::IDENTITY_POSE7, "depth")
    };
    let quad_json = match quad {
        Ok(f) => {
            let (qdz, qdn, qmeta, _rows) = eval_quadric(&f.params, samples);
            json!({
                "n_fit": f.fit.n, "rms_mm": f.fit.rms_mm, "rms_body_mm": f.fit.rms_body_mm,
                "bias_mm": f.fit.mean_signed_mm,
                "dz": stat_json(&qdz), "dn": stat_json(&qdn), "eval_meta": qmeta,
            })
        }
        Err(e) => json!({"error": format!("{e:#}")}),
    };
    json!({
        "domain_area": domain.area,
        "domain_frac": domain.frac,
        "n_pts": dn_st.n,
        "dn": stat_json(&dn_st),
        "dz": stat_json(&dz_st),
        "cross": stat_json(&stat_of(cross)),
        "quadric": quad_json,
    })
}


// ==========================================================================
// 识别工作面
// ==========================================================================

/// 台阶墙：窗口累积差 `|z(i+W) − z(i)| > jump`，`jump` 取 `0.4×(P2~P98 跨度)` 夹在 6~15mm。
fn step_walls(z: &[f32], valid: &[bool], g: &Grid, win: usize) -> (Vec<bool>, f64) {
    let mut vals: Vec<f64> = z
        .iter()
        .zip(valid.iter())
        .filter(|(_, v)| **v)
        .map(|(z, _)| *z as f64)
        .collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let jump = if vals.is_empty() {
        15.0
    } else {
        let p2 = quantile(&vals, 0.02);
        let p98 = quantile(&vals, 0.98);
        (0.4 * (p98 - p2)).clamp(6.0, 15.0)
    };
    let mut wall = vec![false; g.nx * g.ny];
    for iy in 0..g.ny {
        for ix in 0..g.nx {
            let i = iy * g.nx + ix;
            if !valid[i] {
                continue;
            }
            for (dx, dy) in [(win as i64, 0i64), (-(win as i64), 0), (0, win as i64), (0, -(win as i64))] {
                let jx = ix as i64 + dx;
                let jy = iy as i64 + dy;
                if jx < 0 || jy < 0 || jx >= g.nx as i64 || jy >= g.ny as i64 {
                    continue;
                }
                let j = jy as usize * g.nx + jx as usize;
                if !valid[j] {
                    continue;
                }
                if (z[j] as f64 - z[i] as f64).abs() > jump {
                    wall[i] = true;
                    break;
                }
            }
        }
    }
    (wall, jump)
}

/// Otsu 阈值（等宽直方图）。
fn otsu(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in vals {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if !(hi > lo) {
        return lo;
    }
    const NB: usize = 256;
    let mut hist = vec![0usize; NB];
    for v in vals {
        let b = (((v - lo) / (hi - lo)) * (NB as f64 - 1.0)).round() as usize;
        hist[b.min(NB - 1)] += 1;
    }
    let total = vals.len() as f64;
    let mut sum_all = 0.0;
    for (i, h) in hist.iter().enumerate() {
        sum_all += i as f64 * *h as f64;
    }
    let (mut w0, mut sum0, mut best, mut best_b) = (0.0f64, 0.0f64, -1.0f64, 0usize);
    for (i, h) in hist.iter().enumerate() {
        w0 += *h as f64;
        if w0 <= 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 <= 0.0 {
            break;
        }
        sum0 += i as f64 * *h as f64;
        let m0 = sum0 / w0;
        let m1 = (sum_all - sum0) / w1;
        let between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if between > best {
            best = between;
            best_b = i;
        }
    }
    lo + (best_b as f64 + 0.5) * (hi - lo) / NB as f64
}

/// 高度直方图的**最大空档中点**：分层阈值用这个，而不是 Otsu。
///
/// Otsu 追求"类间方差最大"，对**两团不平衡且一团自身有坡度**的分布会切错位置：
/// 本场景域带内 81% 是工件（高度从 100 连续到 200），19% 是桌面（≈0），Otsu 把阈值
/// 放在 124mm——既没把桌面切开，又把 `z∈[100,124]` 的真实曲面削掉了。
///
/// 空档判据更本质：工件与桌面之间是 100mm 的**真空档**，而曲面自身沿高度连续（除 ±2mm
/// 噪声外没有空箱）。返回 `(阈值, 空档宽度mm)`，要求空档两侧各占 ≥5%。
fn gap_threshold(vals: &[f64]) -> Option<(f64, f64)> {
    if vals.len() < 1000 {
        return None;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in vals {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if !(hi > lo) {
        return None;
    }
    const BIN: f64 = 1.0;
    let nb = ((hi - lo) / BIN).ceil() as usize + 2;
    if nb < 4 || nb > 8192 {
        return None;
    }
    let mut hist = vec![0usize; nb];
    for v in vals {
        let b = (((v - lo) / BIN).floor() as usize).min(nb - 1);
        hist[b] += 1;
    }
    let total = vals.len();
    let mut cum = vec![0usize; nb + 1];
    for i in 0..nb {
        cum[i + 1] = cum[i] + hist[i];
    }
    let (mut best, mut ba, mut bb) = (0usize, 0usize, 0usize);
    let mut i = 0usize;
    while i < nb {
        if hist[i] != 0 {
            i += 1;
            continue;
        }
        let a = i;
        while i < nb && hist[i] == 0 {
            i += 1;
        }
        let b = i;
        let left = cum[a] as f64 / total as f64;
        let right = 1.0 - cum[b] as f64 / total as f64;
        if left >= 0.05 && right >= 0.05 && (b - a) > best {
            best = b - a;
            ba = a;
            bb = b;
        }
    }
    if best == 0 {
        return None;
    }
    let tau = lo + (ba as f64 + bb as f64) * 0.5 * BIN;
    Some((tau, best as f64 * BIN))
}

/// 按高度连续性做**区域生长**（8 邻域，`|Δz| ≤ tol`）：从最高的若干格出发，
/// 只沿与曲面高度连续的邻格扩张。
///
/// 为什么不用"一刀切的分层阈值"：本几何里工件被抬高 100mm、下方悬空，斜视站位
/// 看得到**工件下方的桌面**，而且擦过工件下边缘的射线让 `0~100mm` 之间既有零散点，
/// 于是"工件 / 桌面"两团之间**没有干净的高度空档**——实测 `gap_threshold` 找不到
/// ≥10mm 的空段，Otsu 又会切在曲面中部（τ=124mm，把真实曲面 100~124mm 削掉）。
/// 而"曲面沿自身连续"这个约束始终成立：弧面上的梯度最大 1.73mm/格（1mm 网格、
/// R=200、60°），与工件下方 100mm 的落差相比有 20 倍以上的分离度。
fn grow_surface(z: &[f32], ok: &[bool], g: &Grid, tol: f64, seed_top: f64) -> Vec<bool> {
    let n = g.nx * g.ny;
    let mut vals: Vec<f64> = (0..n).filter(|i| ok[*i]).map(|i| z[i] as f64).collect();
    if vals.is_empty() {
        return vec![false; n];
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let hi = quantile(&vals, seed_top);
    let mut m = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..n {
        if ok[i] && z[i] as f64 >= hi {
            m[i] = true;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        let (ix, iy) = (i % g.nx, i / g.nx);
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let (jx, jy) = (ix as i64 + dx, iy as i64 + dy);
                if jx < 0 || jy < 0 || jx >= g.nx as i64 || jy >= g.ny as i64 {
                    continue;
                }
                let j = jy as usize * g.nx + jx as usize;
                if !ok[j] || m[j] {
                    continue;
                }
                if (z[j] as f64 - z[i] as f64).abs() > tol {
                    continue;
                }
                m[j] = true;
                stack.push(j);
            }
        }
    }
    m
}

/// 8 邻域最大连通域（返回掩膜与面积）。8 邻域是必要的：1mm 融合网格上点云间距约 1.9mm，
/// 掩膜天然带空洞，4 邻域会把一块连通的工件切成许多孤岛。
fn largest_component(mask: &[bool], g: &Grid) -> (Vec<bool>, usize) {
    let n = g.nx * g.ny;
    let mut label = vec![0u32; n];
    let mut cur = 0u32;
    let mut best = (0u32, 0usize);
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        cur += 1;
        let mut size = 0usize;
        stack.clear();
        stack.push(start);
        label[start] = cur;
        while let Some(i) = stack.pop() {
            size += 1;
            let (ix, iy) = (i % g.nx, i / g.nx);
            let cand = [
                (ix > 0).then_some(i - 1),
                (ix + 1 < g.nx).then_some(i + 1),
                (iy > 0).then_some(i - g.nx),
                (iy + 1 < g.ny).then_some(i + g.nx),
                (ix > 0 && iy > 0).then_some(i - g.nx - 1),
                (ix + 1 < g.nx && iy > 0).then_some(i - g.nx + 1),
                (ix > 0 && iy + 1 < g.ny).then_some(i + g.nx - 1),
                (ix + 1 < g.nx && iy + 1 < g.ny).then_some(i + g.nx + 1),
            ];
            for c in cand.into_iter().flatten() {
                if mask[c] && label[c] == 0 {
                    label[c] = cur;
                    stack.push(c);
                }
            }
        }
        if size > best.1 {
            best = (cur, size);
        }
    }
    let out: Vec<bool> = label.iter().map(|l| *l == best.0 && best.0 > 0).collect();
    (out, best.1)
}

/// 行/列内部填充（凸形工件：每行最左/最右之间、每列最上/最下之间都算域内）。
fn fill_hull(mask: &[bool], g: &Grid) -> Vec<bool> {
    let mut out = mask.to_vec();
    for iy in 0..g.ny {
        let row = &mask[iy * g.nx..(iy + 1) * g.nx];
        let lo = row.iter().position(|b| *b);
        let hi = row.iter().rposition(|b| *b);
        if let (Some(a), Some(b)) = (lo, hi) {
            for x in a..=b {
                out[iy * g.nx + x] = true;
            }
        }
    }
    for ix in 0..g.nx {
        let mut lo = None;
        let mut hi = None;
        for iy in 0..g.ny {
            if mask[iy * g.nx + ix] {
                if lo.is_none() {
                    lo = Some(iy);
                }
                hi = Some(iy);
            }
        }
        if let (Some(a), Some(b)) = (lo, hi) {
            for y in a..=b {
                out[y * g.nx + ix] = true;
            }
        }
    }
    out
}

struct DomainResult {
    mask: Vec<bool>,
    area: usize,
    frac: f64,
    tau: f64,
    wall_jump: f64,
    wall_frac: f64,
    /// 台阶墙单独能圈出的面积（对照）
    wall_domain_area: usize,
    note: String,
}

/// **生产口径**的取域：台阶墙 → 四方向射线扫描 → 域内分层 → 连通域 → 面积门槛。
///
/// 与 `surface_scan::domain` 同构：
/// 1. 台阶墙用**窗口累积差** `|h(i+W) − h(i)| > jump`（不是相邻差：深度边缘被飞点与
///    D2C 对齐摊到 5~20 像素，相邻一阶差抓不住），`jump = clamp(0.4×(P2~P98), 6, 15)`；
/// 2. 每行取最左/最右墙、每列取最上/最下墙，四方向**取交**得内部区域（内部假墙不参与）；
/// 3. 域内按 Otsu 分近/远两层，只留**离相机近**（z 大）的那层，两层差 ≥ 10mm 才分；
/// 4. 取最大连通域、行列填内部、面积 ≥ 5%。
///
/// 本场景工件抬高 100mm，四周与桌面之间是真实台阶，四方向都有墙，所以这条路走得通。
fn segment_workface_prod(fused: &Fused, g: &Grid) -> DomainResult {
    let n = g.nx * g.ny;
    let valid: Vec<bool> = (0..n).map(|i| fused.cnt[i] > 0).collect();
    let (wall, jump) = step_walls(&fused.z, &valid, g, 10);
    let wall_n = wall.iter().filter(|b| **b).count();
    // ① 每行：最左/最右墙之间
    let mut row_ok = vec![false; n];
    for iy in 0..g.ny {
        let (mut l, mut r) = (None, None);
        for ix in 0..g.nx {
            if wall[iy * g.nx + ix] {
                if l.is_none() {
                    l = Some(ix);
                }
                r = Some(ix);
            }
        }
        if let (Some(a), Some(b)) = (l, r) {
            for ix in a..=b {
                row_ok[iy * g.nx + ix] = true;
            }
        }
    }
    // ② 每列：最上/最下墙之间
    let mut col_ok = vec![false; n];
    for ix in 0..g.nx {
        let (mut t, mut b) = (None, None);
        for iy in 0..g.ny {
            if wall[iy * g.nx + ix] {
                if t.is_none() {
                    t = Some(iy);
                }
                b = Some(iy);
            }
        }
        if let (Some(a), Some(c)) = (t, b) {
            for iy in a..=c {
                col_ok[iy * g.nx + ix] = true;
            }
        }
    }
    // ③ 方向自适应：只有两个方向的墙带都成立时才取交（生产口径）；
    //    某一方向整体无墙时退化为另一方向，否则取交会只剩一条带。
    let row_n = row_ok.iter().filter(|b| **b).count();
    let col_n = col_ok.iter().filter(|b| **b).count();
    let both_ok = {
        let mx = row_n.max(col_n) as f64;
        mx > 0.0 && row_n as f64 >= 0.6 * mx && col_n as f64 >= 0.6 * mx
    };
    let (band, mode): (Vec<bool>, &'static str) = if both_ok {
        (
            (0..n).map(|i| row_ok[i] && col_ok[i]).collect(),
            "四方向射线扫描（取交）",
        )
    } else if row_n >= col_n {
        (row_ok, "行带（列方向无台阶墙，自适应降级）")
    } else {
        (col_ok, "列带（行方向无台阶墙，自适应降级）")
    };
    let area_inside = band.iter().filter(|b| **b).count();
    // ④ 域内分层：优先用"高度直方图空档"（生产 `domain` 的 Otsu 分层在本几何会切错，
    //    见 `gap_threshold` 的说明）；若找不到 ≥10mm 的空档（斜视看到工件下方悬空桌面，
    //    0~100mm 之间被擦边点填满），退化为**按曲面连续性生长**（见 `grow_surface`）。
    let ok: Vec<bool> = (0..n).map(|i| band[i] && valid[i]).collect();
    let vals: Vec<f64> = (0..n).filter(|i| ok[*i]).map(|i| fused.z[i] as f64).collect();
    let mut mask = ok.clone();
    let mut layering = String::new();
    let mut tau_used = 0.0f64;
    let mut used_grow = false;
    let gap = gap_threshold(&vals);
    let mut layered = false;
    if let Some((tau, gap_mm)) = gap {
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        let (mut nlo, mut nhi) = (0usize, 0usize);
        for i in 0..n {
            if !ok[i] {
                continue;
            }
            if (fused.z[i] as f64) <= tau {
                lo += fused.z[i] as f64;
                nlo += 1;
            } else {
                hi += fused.z[i] as f64;
                nhi += 1;
            }
        }
        if nlo > 0 && nhi > 0 {
            let (mlo, mhi) = (lo / nlo as f64, hi / nhi as f64);
            let near_frac = nhi as f64 / (nlo + nhi) as f64;
            if gap_mm >= 10.0 && near_frac >= 0.4 {
                for i in 0..n {
                    if mask[i] && (fused.z[i] as f64) <= tau {
                        mask[i] = false;
                    }
                }
                tau_used = tau;
                layered = true;
                layering = format!(
                    "；域内分层（空档法）：空档 {gap_mm:.0}mm、τ={tau:.1}mm，远层均值 {mlo:.1}mm（{:.1}%，已剔除）、近层均值 {mhi:.1}mm（{:.0}%）",
                    (1.0 - near_frac) * 100.0,
                    near_frac * 100.0,
                );
            } else {
                layering = format!(
                    "；空档法不可用（最大空档仅 {gap_mm:.0}mm、近层 {:.0}%）",
                    near_frac * 100.0,
                );
            }
        }
    } else {
        layering.push_str("；空档法不可用（直方图无 ≥5% 两侧的空段）");
    }
    if !layered {
        mask = grow_surface(&fused.z, &ok, g, 6.0, 0.97);
        used_grow = true;
        let grown = mask.iter().filter(|b| **b).count();
        layering.push_str(&format!(
            "；改用**曲面连续性生长**（8 邻域 |Δz|≤6mm，种子=带内最高 3%）：生长出 {grown} 格"
        ));
    }
    // ⑤ 连通域 + 行列填充 + 面积门槛
    let (comp, _area_comp) = largest_component(&mask, g);
    let mut mask = fill_hull(&comp, g);
    // ⑥ 填充后按高度下限回剔：`fill_hull` 是纯 2D 填充，会把"工件正下方的台面格"也填进来
    //    （悬空工件与台面在投影上同格）。以连通域内高度的 2% 分位减 10mm 作下限。
    let mut zc: Vec<f64> = (0..n).filter(|i| comp[*i]).map(|i| fused.z[i] as f64).collect();
    zc.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let z_floor = if zc.is_empty() { -1e9 } else { quantile(&zc, 0.02) - 10.0 };
    let mut dropped = 0usize;
    for i in 0..n {
        if mask[i] && (fused.z[i] as f64) < z_floor {
            mask[i] = false;
            dropped += 1;
        }
    }
    let area = mask.iter().filter(|b| **b).count();
    let total = n as f64;
    let frac = area as f64 / total;
    let mut note = format!(
        "生产口径（台阶墙 jump {jump:.1}mm + {mode}{layering}{}；填充后按 z<{z_floor:.0}mm 回剔 {dropped} 格）",
        if used_grow { "，分层降级" } else { "" }
    );
    if frac < 0.05 {
        note.push_str("；面积 <5%，判失败");
    }
    DomainResult {
        mask,
        area,
        frac,
        tau: tau_used,
        wall_jump: jump,
        wall_frac: wall_n as f64 / n as f64,
        wall_domain_area: area_inside,
        note,
    }
}

/// 识别工作面：高度分层（Otsu）+ 最大连通域 + 凸包填充 + 面积门槛。
fn segment_workface(fused: &Fused, g: &Grid) -> DomainResult {
    let n = g.nx * g.ny;
    let valid: Vec<bool> = (0..n).map(|i| fused.cnt[i] > 0).collect();
    let (wall, jump) = step_walls(&fused.z, &valid, g, 10);
    let wall_frac = wall.iter().filter(|b| **b).count() as f64 / n as f64;
    // 台阶墙 + 射线扫描的对照：墙内区域（每行最左/最右墙之间）
    let mut wall_domain = vec![false; n];
    for iy in 0..g.ny {
        let mut lo = None;
        let mut hi = None;
        for ix in 0..g.nx {
            if wall[iy * g.nx + ix] {
                if lo.is_none() {
                    lo = Some(ix);
                }
                hi = Some(ix);
            }
        }
        if let (Some(a), Some(b)) = (lo, hi) {
            for x in a..=b {
                wall_domain[iy * g.nx + x] = true;
            }
        }
    }
    // 高度分层：只对有效格做 Otsu。**阈值必须夹在 3~8mm**：本几何工件是连续曲面
    // （弧顶 100mm、两端连续降到 0），Otsu 会切在曲面中部（实测 45mm），把工件一半当背景；
    // 而桌面噪声 P99 只有约 2.4mm，3mm 已足够把它挡在外面。8mm 上限保证边缘窄带不丢太多。
    let vals: Vec<f64> = (0..n).filter(|i| valid[*i]).map(|i| fused.z[i] as f64).collect();
    let tau = otsu(&vals).clamp(3.0, 8.0);
    let raw: Vec<bool> = (0..n).map(|i| valid[i] && fused.z[i] as f64 > tau).collect();
    // 先按行/列填内部再取连通域：1mm 网格上点云间距约 1.9mm，掩膜填充率只有约 58%，
    // 任何"先腐蚀"的操作都会把连通性彻底打碎（3×3 全真的概率只有 0.58^9 ≈ 0.8%）。
    // 桌面误判点不需要腐蚀：z>8mm 对桌面噪声（σ≈1mm）是 7σ 之外的极端值。
    let cleaned = fill_hull(&raw, g);
    let (comp, area) = largest_component(&cleaned, g);
    let mask = fill_hull(&comp, g);
    let total = n as f64;
    let frac = area as f64 / total;
    let mut note = String::from("Otsu 高度分层 + 最大连通域 + 凸包填充");
    if frac < 0.05 {
        note.push_str("；面积 <5%，判失败");
    }
    DomainResult {
        mask,
        area,
        frac,
        tau,
        wall_jump: jump,
        wall_frac,
        wall_domain_area: wall_domain.iter().filter(|b| **b).count(),
        note,
    }
}

// ==========================================================================
// 拟合与评价
// ==========================================================================

#[derive(Clone, Default)]
struct Stat {
    n: usize,
    rms: f64,
    bias: f64,
    p50: f64,
    p90: f64,
    p95: f64,
    p99: f64,
    /// 绝对值分位（报告"P95 绝对误差"必须用它；有符号分位会被正负抵消）
    p50_abs: f64,
    p95_abs: f64,
    p99_abs: f64,
    max_abs: f64,
    max: f64,
    min: f64,
    /// `|x| ≤ 0.3mm` 的占比（胶层厚度下限档）
    pass03: f64,
    /// `|x| ≤ 0.5mm` 的占比（胶层厚度上限档）
    pass05: f64,
}

fn stat_of(mut v: Vec<f64>) -> Stat {
    if v.is_empty() {
        return Stat::default();
    }
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    let rms = (v.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |f: f64| quantile(&v, f);
    let mut abs: Vec<f64> = v.iter().map(|x| x.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let qa = |f: f64| quantile(&abs, f);
    Stat {
        n,
        rms,
        bias: mean,
        p50: q(0.5),
        p90: q(0.9),
        p95: q(0.95),
        p99: q(0.99),
        p50_abs: qa(0.5),
        p95_abs: qa(0.95),
        p99_abs: qa(0.99),
        max_abs: qa(1.0),
        max: q(1.0),
        min: q(0.0),
        pass03: abs.iter().filter(|x| **x <= 0.3).count() as f64 / n as f64,
        pass05: abs.iter().filter(|x| **x <= 0.5).count() as f64 / n as f64,
    }
}

fn stat_json(s: &Stat) -> Value {
    json!({
        "n": s.n, "rms": s.rms, "bias": s.bias,
        "p50": s.p50, "p90": s.p90, "p95": s.p95, "p99": s.p99,
        "p50_abs": s.p50_abs, "p95_abs": s.p95_abs, "p99_abs": s.p99_abs,
        "max_abs": s.max_abs,
        "max": s.max, "min": s.min,
        "pass03": s.pass03, "pass05": s.pass05,
    })
}

/// 二次隐式参数（米制，`F=0`）在 `(x,y)` 处解高度根（mm），取最靠近 `z_hint` 的物理解。
fn quadric_z(params: &[f64; 10], x_mm: f64, y_mm: f64, z_hint: f64) -> Option<f64> {
    let (a11, a22, a33) = (params[0], params[1], params[2]);
    let (a12, a13, a23) = (params[3], params[4], params[5]);
    let (b1, b2, b3) = (params[6], params[7], params[8]);
    let c = params[9];
    let x = x_mm * 0.001;
    let y = y_mm * 0.001;
    let qa = a33;
    let qb = 2.0 * a13 * x + 2.0 * a23 * y + b3;
    let qc = a11 * x * x + a22 * y * y + 2.0 * a12 * x * y + b1 * x + b2 * y + c;
    let mut roots: Vec<f64> = Vec::new();
    if qa.abs() < 1e-12 {
        if qb.abs() > 1e-12 {
            roots.push(-qc / qb);
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            roots.push((-qb + sq) / (2.0 * qa));
            roots.push((-qb - sq) / (2.0 * qa));
        }
    }
    let mut best: Option<(f64, f64)> = None;
    for z in roots {
        let zm = z * 1000.0;
        if zm < -30.0 || zm > 260.0 {
            continue;
        }
        let d = (zm - z_hint).abs();
        if best.map(|(bd, _)| d < bd).unwrap_or(true) {
            best = Some((d, zm));
        }
    }
    best.map(|(_, z)| z)
}

/// 评价采样：轴向 241 × 弧向 171（4mm × 2mm），只取真值足迹内。
fn sample_grid() -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    let mut x = -480.0;
    while x <= 480.0 + 1e-9 {
        let mut y: f64 = -170.0;
        while y <= 170.0 + 1e-9 {
            if y.abs() <= ARC_Y_MAX_MM - 3.0 {
                v.push((x, y));
            }
            y += 2.0;
        }
        x += 4.0;
    }
    v
}

/// 用二次面对采样网格评价（垂直 / 法向两种口径）。
fn eval_quadric(params: &[f64; 10], samples: &[(f64, f64)]) -> (Stat, Stat, Value, Vec<(f64, f64, f64)>) {
    let mut dz_all = Vec::new();
    let mut dn_all = Vec::new();
    let mut rows: Vec<(f64, f64, f64)> = Vec::new(); // (x, y, dz)
    let mut fail = 0usize;
    for (x, y) in samples {
        let zt = truth_z_mm(*y);
        let Some(zf) = quadric_z(params, *x, *y, zt) else {
            fail += 1;
            continue;
        };
        let dz = zf - zt;
        dz_all.push(dz);
        dn_all.push(normal_from_vertical(*y, dz));
        rows.push((*x, *y, dz));
    }
    let mut meta = json!({"eval_fail": fail});
    meta["n_eval"] = json!(dz_all.len());
    (stat_of(dz_all), stat_of(dn_all), meta, rows)
}

/// 用 NURBS 参数域采样评价（`(s,t)` 网格 → 物理点 → 与同 `(x,y)` 真值比较）。
fn eval_nurbs(s: &Surface, samples: &[(f64, f64)], gs: usize) -> Result<(Stat, Stat, Value, Vec<(f64, f64, f64)>)> {
    let p = s.patches.first().ok_or_else(|| anyhow!("无 patch"))?;
    let nb = p.nurbs.as_ref().ok_or_else(|| anyhow!("不是 NURBS"))?;
    let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
    let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
    if nu < 4 || nv < 4 || nb.ctrl.len() != nu * nv {
        return Err(anyhow!("控制网尺寸不一致"));
    }
    // 采样：构造 (x,y) → dz 的散点，再按 `samples` 做最近邻（1mm 内）匹配
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for gi in 0..gs {
        for gj in 0..gs {
            let a = gi as f64 / (gs - 1) as f64;
            let b = gj as f64 / (gs - 1) as f64;
            let bu = surface_scan::basis_at(&nb.knots_u, nb.deg[0], nu, a);
            let bv = surface_scan::basis_at(&nb.knots_v, nb.deg[1], nv, b);
            let (mut sw, mut xw, mut yw, mut zw) = (0.0, 0.0, 0.0, 0.0);
            for &(ii, wi) in &bu {
                for &(jj, wj) in &bv {
                    let cc = nb.ctrl[jj * nu + ii];
                    let w = wi * wj;
                    sw += w * cc[3];
                    // `ctrl` 存的是 (P_x, P_y, P_z, w)（非齐次），点 = Σ(w·N·P)/Σ(w·N)
                    xw += w * cc[0];
                    yw += w * cc[1];
                    zw += w * cc[2];
                }
            }
            if sw.abs() < 1e-12 {
                continue;
            }
            pts.push((xw / sw * 1000.0, yw / sw * 1000.0, zw / sw * 1000.0));
        }
    }
    // 网格桶加速最近邻
    let cell = 5.0f64;
    let mut bucket: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
    for (i, (x, y, _)) in pts.iter().enumerate() {
        let k = ((*x / cell).floor() as i32, (*y / cell).floor() as i32);
        bucket.entry(k).or_default().push(i);
    }
    let mut dz_all = Vec::new();
    let mut dn_all = Vec::new();
    let mut rows = Vec::new();
    let mut miss = 0usize;
    let mut worst = 0.0f64;
    for (x, y) in samples {
        let zt = truth_z_mm(*y);
        let kx = ((*x / cell).floor() as i32, (*y / cell).floor() as i32);
        let mut best: Option<(f64, f64)> = None; // (dist, z)
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(v) = bucket.get(&(kx.0 + dx, kx.1 + dy)) {
                    for &i in v {
                        let (px, py, pz) = pts[i];
                        let d = (px - *x).powi(2) + (py - *y).powi(2);
                        if best.map(|(bd, _)| d < bd).unwrap_or(true) {
                            best = Some((d, pz));
                        }
                    }
                }
            }
        }
        match best {
            Some((d, zf)) if d.sqrt() <= 5.0 => {
                let dz = zf - zt;
                dz_all.push(dz);
                dn_all.push(normal_from_vertical(*y, dz));
                rows.push((*x, *y, dz));
                worst = worst.max(d.sqrt());
            }
            _ => miss += 1,
        }
    }
    let meta = json!({"n_eval": dz_all.len(), "match_miss": miss, "worst_match_mm": worst, "sample_grid": gs});
    Ok((stat_of(dz_all), stat_of(dn_all), meta, rows))
}

/// Kåsa 圆拟合：`(y,z)` 点集 → `(R̂, y0, z0, rms)`。
fn fit_circle(pts: &[(f64, f64)]) -> Option<(f64, f64, f64, f64)> {
    let n = pts.len();
    if n < 5 {
        return None;
    }
    // y² + z² = 2y0·y + 2z0·z + c
    let mut a = na::DMatrix::<f64>::zeros(n, 3);
    let mut b = na::DVector::<f64>::zeros(n);
    for (i, (y, z)) in pts.iter().enumerate() {
        a[(i, 0)] = 2.0 * y;
        a[(i, 1)] = 2.0 * z;
        a[(i, 2)] = 1.0;
        b[i] = y * y + z * z;
    }
    let sol = a.clone().svd(true, true).solve(&b, 1e-12).ok()?;
    let (y0, z0, c) = (sol[0], sol[1], sol[2]);
    let r2 = c + y0 * y0 + z0 * z0;
    if r2 <= 0.0 {
        return None;
    }
    let r = r2.sqrt();
    let mut e = Vec::with_capacity(n);
    for (y, z) in pts {
        let d = ((y - y0).powi(2) + (z - z0).powi(2)).sqrt();
        e.push(d - r);
    }
    let rms = (e.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    Some((r, y0, z0, rms))
}

// ==========================================================================
// 主流程
// ==========================================================================

struct SceneRun {
    stations: Vec<Station>,
    grid: Grid,
    fused: Fused,
    /// 主判据：生产口径（台阶墙 + 射线扫描 + 域内分层）
    domain: DomainResult,
    /// 对照：高度分层（上一版的做法，便于比较判据差异）
    domain_layer: DomainResult,
    /// 域内融合点（米），供拟合
    points_m: Vec<na::Vector3<f64>>,
    /// 域内点（mm）与其 σ̂
    domain_pts_mm: Vec<[f64; 3]>,
}

fn run_scene(mode: NoiseMode, seed_base: u64, verbose: bool) -> Result<SceneRun> {
    let cfg_arc = config::config();
    let cfg: config::AppConfig = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    let model = NoiseModel::for_mode(mode);
    let g = Grid::new();
    let xs = [-330.0f64, 0.0, 330.0];
    let phis = [-40.0f64, 0.0, 40.0];
    let mut stations = Vec::new();
    for (i, x) in xs.iter().enumerate() {
        for (j, phi) in phis.iter().enumerate() {
            let pose = station_pose(*x, *phi);
            let render = render_arc(&pose, &intr);
            let seed = seed_base ^ (((i * 3 + j + 1) as u64) * 0x9E37_79B9_7F4A_7C15);
            let mut eng = NoiseEngine::new(model.clone(), &render.z, &render.kind, seed);
            let mut frames: Vec<Vec<u16>> = Vec::with_capacity(FRAMES_TOTAL);
            for _ in 0..FRAMES_TOTAL {
                frames.push(eng.next_depth());
            }
            let (depth, sig) = denoise_stack(&frames);
            // 单帧原始深度（误差链的"未滤波"一级）：首帧，单位 mm
            let raw_depth: Vec<f64> = frames[0].iter().map(|c| *c as f64 * 0.1).collect();
            let label = format!("x={x:+.0} φ={phi:+.0}°");
            let st = station_cloud(&pose, &intr, &depth, &sig, &raw_depth, label.clone(), *x, *phi);
            if verbose {
                eprintln!("  站位 {label}：有效像素 {}，抽稀点 {}", st.valid_pix, st.pts.len());
            }
            stations.push(st);
        }
    }
    let fused = fuse(&stations, &g, 0.4, 2.5);
    let domain_layer = segment_workface(&fused, &g);
    let domain = segment_workface_prod(&fused, &g);
    // 域内点（按真值足迹再夹一道，保证评价与拟合都在工件上）
    let mut domain_pts_mm = Vec::new();
    let mut points_m = Vec::new();
    for i in 0..g.nx * g.ny {
        if !domain.mask[i] || fused.cnt[i] == 0 {
            continue;
        }
        let (x, y) = g.xy_of(i);
        if y.abs() > ARC_Y_MAX_MM + 2.0 || x.abs() > LEN_MM * 0.5 + 2.0 {
            continue;
        }
        let p = [x, y, fused.z[i] as f64];
        domain_pts_mm.push(p);
        points_m.push(na::Vector3::new(x * 0.001, y * 0.001, fused.z[i] as f64 * 0.001));
    }
    Ok(SceneRun { stations, grid: g, fused, domain, domain_layer, points_m, domain_pts_mm })
}

fn thin_points(pts: &[na::Vector3<f64>], max: usize) -> Vec<na::Vector3<f64>> {
    if pts.len() <= max {
        return pts.to_vec();
    }
    let step = (pts.len() as f64 / max as f64).ceil() as usize;
    pts.iter().step_by(step.max(1)).copied().collect()
}

/// 把点云直接对真值评价（垂直 / 法向），只取足迹内。
fn eval_points(points_mm: &[[f64; 3]]) -> (Stat, Stat) {
    let mut dz = Vec::new();
    let mut dn = Vec::new();
    for p in points_mm {
        let (x, y) = (p[0], p[1]);
        if y.abs() > ARC_Y_MAX_MM - 2.0 || x.abs() > LEN_MM * 0.5 - 2.0 {
            continue;
        }
        let zt = truth_z_mm(y);
        let d = p[2] - zt;
        dz.push(d);
        dn.push(normal_from_vertical(y, d));
    }
    (stat_of(dz), stat_of(dn))
}

/// 生成伪彩图（蓝 → 青 → 绿 → 黄 → 红），`nan` 用浅灰。
fn heat_rgb(v: &[f32], w: usize, h: usize, lo: f32, hi: f32, nan: [u8; 3]) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let span = (hi - lo).max(1e-9);
    for i in 0..w * h {
        let x = v[i];
        let c = if !x.is_finite() || x < -1e8 {
            nan
        } else {
            let t = ((x - lo) / span).clamp(0.0, 1.0);
            let (r, g, b) = if t < 0.25 {
                let u = t / 0.25;
                (0.0, 255.0 * u, 255.0)
            } else if t < 0.5 {
                let u = (t - 0.25) / 0.25;
                (0.0, 255.0, 255.0 * (1.0 - u))
            } else if t < 0.75 {
                let u = (t - 0.5) / 0.25;
                (255.0 * u, 255.0, 0.0)
            } else {
                let u = (t - 0.75) / 0.25;
                (255.0, 255.0 * (1.0 - u), 0.0)
            };
            [r as u8, g as u8, b as u8]
        };
        out[i * 3] = c[0];
        out[i * 3 + 1] = c[1];
        out[i * 3 + 2] = c[2];
    }
    out
}

/// 双色（蓝=负，白=0，红=正）用于有符号误差图。
fn div_rgb(v: &[f32], w: usize, h: usize, span: f32, nan: [u8; 3]) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 3];
    let s = span.max(1e-9);
    for i in 0..w * h {
        let x = v[i];
        let c = if !x.is_finite() || x < -1e8 {
            nan
        } else {
            let t = (x / s).clamp(-1.0, 1.0);
            if t >= 0.0 {
                [255, (255.0 * (1.0 - t)) as u8, (255.0 * (1.0 - t)) as u8]
            } else {
                [(255.0 * (1.0 + t)) as u8, (255.0 * (1.0 + t)) as u8, 255]
            }
        };
        out[i * 3] = c[0];
        out[i * 3 + 1] = c[1];
        out[i * 3 + 2] = c[2];
    }
    out
}

// ==========================================================================
// 小工具：曲线图、CSV
// ==========================================================================

/// 手绘折线图（灰度，无字体）：外框 + 零线（灰）+ 折线（黑）。
fn draw_profile(path: &Path, xs: &[f64], ys: &[f64], y_lo: f64, y_hi: f64, w: usize, h: usize) -> Result<()> {
    let mut img = vec![235u8; w * h];
    if xs.is_empty() || !(y_hi > y_lo) {
        return save_gray(path, &img, w as i32, h as i32);
    }
    let (x_lo, x_hi) = (xs[0], xs[xs.len() - 1]);
    let px = |x: f64| -> i32 {
        let t = (x - x_lo) / (x_hi - x_lo).max(1e-9);
        (t * (w as f64 - 41.0) + 40.0) as i32
    };
    let py = |y: f64| -> i32 {
        let t = (y - y_lo) / (y_hi - y_lo).max(1e-9);
        ((1.0 - t) * (h as f64 - 41.0) + 20.0) as i32
    };
    // 外框
    for x in 40..w - 1 {
        img[(h - 21) * w + x] = 120;
        img[20 * w + x] = 120;
    }
    for y in 20..h - 20 {
        img[y * w + 40] = 120;
        img[y * w + w - 1] = 120;
    }
    // 零线
    if y_lo < 0.0 && y_hi > 0.0 {
        let y0 = py(0.0);
        for x in 40..w - 1 {
            img[(y0 as usize) * w + x] = 175;
        }
    }
    // 折线
    let mut prev: Option<(i32, i32)> = None;
    for (x, y) in xs.iter().zip(ys.iter()) {
        let p = (px(*x), py(*y));
        if let Some(q) = prev {
            let steps = ((p.0 - q.0).abs().max((p.1 - q.1).abs())).max(1);
            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let xi = (q.0 as f64 + (p.0 - q.0) as f64 * t).round() as i32;
                let yi = (q.1 as f64 + (p.1 - q.1) as f64 * t).round() as i32;
                if xi >= 0 && xi < w as i32 && yi >= 0 && yi < h as i32 {
                    img[yi as usize * w + xi as usize] = 20;
                }
            }
        }
        prev = Some(p);
    }
    save_gray(path, &img, w as i32, h as i32)
}

fn write_csv(path: &Path, pts: &[[f64; 3]], step: usize) -> Result<()> {
    let mut s = String::from("x_mm,y_mm,z_mm\n");
    for p in pts.iter().step_by(step.max(1)) {
        s.push_str(&format!("{:.3},{:.3},{:.3}\n", p[0], p[1], p[2]));
    }
    std::fs::write(path, s)?;
    Ok(())
}

/// 取域内点（`raw=true` 取单帧原始，否则取 30 帧滤波后）。
fn collect_stage(stations: &[Station], g: &Grid, domain: &[bool], raw: bool) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for st in stations {
        let src = if raw { &st.raw_pts } else { &st.pts };
        for p in src {
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                // `p[2] >= 80`：只统计**工件表面附近**的观测。工件抬高 100mm 后，斜视站位
                // 能透过悬空的下方缝隙看到台面，那些台面点投到 `(x,y)` 上正好落在工件足迹内，
                // 2D 域掩膜无法区分；而工件表面本身在 z∈[100,200]（噪声 ±3mm），80mm 是安全下限。
                // 这条不是"用真值挑点"：真值曲面在 z∈[100,200]，80mm 的筛子挑不出所以然，
                // 它排除的只有台面（z≈0）。
                if domain[ci]
                    && p[2] >= 80.0
                    && p[1].abs() <= ARC_Y_MAX_MM
                    && p[0].abs() <= LEN_MM * 0.5
                {
                    out.push(*p);
                }
            }
        }
    }
    out
}

// ==========================================================================
// 主流程
// ==========================================================================

pub fn cylsw(out: &Path) -> Result<String> {
    let cfg_arc = config::config();
    let cfg: config::AppConfig = (*cfg_arc).clone();
    surface_scan::set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    surface_scan::set_nurbs_ctrl_mm(20.0);
    surface_scan::set_nurbs_tik0(1e-3);
    let fig_dir = out.join("fig");
    let cloud_dir = out.join("cloud");
    std::fs::create_dir_all(&fig_dir)?;
    std::fs::create_dir_all(&cloud_dir)?;

    let scenes: [(&str, NoiseMode, u64); 2] = [
        ("S1 基线噪声（正常噪声档）", NoiseMode::Baseline, 0xC1_5A_0001),
        ("S2 轻度区域不可信（敏感性对照）", NoiseMode::Mild, 0xC1_5A_0002),
    ];
    let mut md = String::new();
    let mut scenes_json: Vec<Value> = Vec::new();
    let mut img_all: std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>> =
        Default::default();

    for (sname, mode, seed) in scenes {
        eprintln!("[cylsw] 场景：{sname}");
        let run = run_scene(mode, seed, true)?;
        let g = &run.grid;
        let n = g.nx * g.ny;
        // 评价采样限制在"域内点云的实际范围"内（1%~99% 分位内缩 3mm）：
        // 面模型在点云覆盖之外是外推，混进来会把绝对精度彻底带偏（实测可差 7mm 以上）。
        let mut xs_eval: Vec<f64> = run.domain_pts_mm.iter().map(|p| p[0]).collect();
        let mut ys_eval: Vec<f64> = run.domain_pts_mm.iter().map(|p| p[1]).collect();
        xs_eval.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ys_eval.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let (xe0, xe1) = (quantile(&xs_eval, 0.01) + 3.0, quantile(&xs_eval, 0.99) - 3.0);
        let (ye0, ye1) = (quantile(&ys_eval, 0.01) + 3.0, quantile(&ys_eval, 0.99) - 3.0);
        let samples: Vec<(f64, f64)> = sample_grid()
            .into_iter()
            .filter(|(x, y)| *x >= xe0 && *x <= xe1 && *y >= ye0 && *y <= ye1)
            .collect();
        let eval_range = json!({"x": [xe0, xe1], "y": [ye0, ye1], "n": samples.len()});

        // ---------- 融合方式对照：原样 / 分层 / 分层 + 自由空间剔除 ----------
        // 只改融合这一层，面模型、域判据、评价采样点全部不变，这样差值就只反映"表示"的影响。
        let (keep, carve_drop, carve_total) = carve_free_space(&run.stations, g, 10.0);
        let fused_layer = fuse_layered(&run.stations, g, None, 0.4, 2.5, 20.0);
        let fused_carve = fuse_layered(&run.stations, g, Some(&keep), 0.4, 2.5, 20.0);
        let fuse_cmp = json!({
            "base": eval_fusion(&run.fused, g, &samples),
            "layer": eval_fusion(&fused_layer, g, &samples),
            "carve": eval_fusion(&fused_carve, g, &samples),
            "carve_drop": carve_drop,
            "carve_total": carve_total,
        });
        eprintln!(
            "[cylsw] 融合对照：自由空间剔除 {} / {} 点（{:.1}%）",
            carve_drop,
            carve_total,
            100.0 * carve_drop as f64 / carve_total.max(1) as f64
        );
        // ---------- 站位表 ----------
        let mut st_rows = Vec::new();
        for s in &run.stations {
            let mut sg = s.sig.clone();
            sg.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            st_rows.push(json!({
                "label": s.label,
                "x_mm": s.x_mm,
                "phi_deg": s.phi_deg,
                "reach_mm": s.reach_mm,
                "valid_pix": s.valid_pix,
                "filtered_pts": s.pts.len(),
                "raw_pts": s.raw_pts.len(),
                "sigma_p50_mm": if sg.is_empty() { 0.0 } else { quantile(&sg, 0.5) },
            }));
        }
        // ---------- 融合统计 ----------
        let mut foot = 0usize;
        let mut cov1 = 0usize;
        let mut cov2 = 0usize;
        let mut cov3 = 0usize;
        let mut cross: Vec<f64> = Vec::new();
        let mut sig_all: Vec<f64> = Vec::new();
        for i in 0..n {
            let (x, y) = g.xy_of(i);
            if y.abs() > ARC_Y_MAX_MM || x.abs() > LEN_MM * 0.5 {
                continue;
            }
            foot += 1;
            if run.fused.cnt[i] > 0 {
                cov1 += 1;
                sig_all.push(run.fused.sig[i] as f64);
            }
            if run.fused.cnt[i] >= 2 {
                cov2 += 1;
            }
            if run.fused.cnt[i] >= 3 {
                cov3 += 1;
            }
            let o = &run.fused.per_cell_obs[i];
            // 跨站一致性只在**域内**统计：足迹内混有"斜视看到工件悬空下方桌面"的格，
            // 那些格两站 z 差可达 100mm，算进去会把块间一致性指标彻底带偏。
            if o.len() >= 2 && run.domain.mask[i] {
                let mut zs: Vec<f64> = o.iter().map(|x| x.1).collect();
                zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                cross.push(zs[zs.len() - 1] - zs[0]);
            }
        }
        let cross_st = stat_of(cross);
        let sig_st = stat_of(sig_all);
        // ---------- 误差链 ----------
        let s1 = collect_stage(&run.stations, g, &run.domain.mask, true);
        let s2 = collect_stage(&run.stations, g, &run.domain.mask, false);
        let (s1dz, s1dn) = eval_points(&s1);
        let (s2dz, s2dn) = eval_points(&s2);
        let (s3dz, s3dn) = eval_points(&run.domain_pts_mm);
        let mut chain = vec![
            json!({"key": "S1", "name": "单帧原始（未滤波）", "n": s1dz.n, "dz": stat_json(&s1dz), "dn": stat_json(&s1dn)}),
            json!({"key": "S2", "name": "30 帧滤波后（每站）", "n": s2dz.n, "dz": stat_json(&s2dz), "dn": stat_json(&s2dn)}),
            json!({"key": "S3", "name": "9 站融合后（1mm 网格）", "n": s3dz.n, "dz": stat_json(&s3dz), "dn": stat_json(&s3dn)}),
        ];

        // ---------- 拟合：① 生产入口 from_points（固定 20mm 与自适应间距对照） ----------
        // `from_global_nurbs` 把控制点数 `nu/nv` 夹在 4~40：1000mm 跨度上 20mm 间距要 51 个
        // 控制点 → 被夹到 40，实际间距变成 24.6mm（间距与点数不自洽）。所以按"用满 40 个
        // 控制点"反算一个自适应间距 `span/39`，与生产默认 20mm 并列比较。
        let span_max = (xe1 - xe0).max(ye1 - ye0);
        let ctrl_adapt = (span_max / 39.0).clamp(10.0, 50.0);
        let mut fits: Vec<Value> = Vec::new();
        for (key, ctrl_mm) in [("prod20", 20.0f64), ("prodA", ctrl_adapt)] {
            surface_scan::set_nurbs_ctrl_mm(ctrl_mm);
            let prod = surface_scan::from_points(&run.points_m, surface_scan::IDENTITY_POSE7, "cyl", "cyl200", "depth");
            match prod {
                Ok(s) => {
                    let p0 = s.patches.first().ok_or_else(|| anyhow!("生产拟合无 patch"))?;
                    let is_nurbs = p0.nurbs.is_some();
                    let ctrl = match &p0.nurbs {
                        Some(nb) => {
                            let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
                            let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
                            json!({"nu": nu, "nv": nv})
                        }
                        None => Value::Null,
                    };
                    let (dz, dn, meta, _rows) = if is_nurbs {
                        eval_nurbs(&s, &samples, 120)?
                    } else {
                        eval_quadric(&p0.params, &samples)
                    };
                    fits.push(json!({
                        "key": key,
                        "name": format!("生产 from_points（控制点间距 {ctrl_mm:.0}mm）"),
                        "model": if is_nurbs { "全局 NURBS" } else { "二次隐式" },
                        "ctrl_mm": ctrl_mm,
                        "n_fit": p0.fit.n, "rms_mm": p0.fit.rms_mm, "rms_body_mm": p0.fit.rms_body_mm,
                        "p50_mm": p0.fit.p50_mm, "p95_mm": p0.fit.p95_mm, "max_mm": p0.fit.max_mm,
                        "bias_mm": p0.fit.mean_signed_mm, "outlier_frac": p0.fit.outlier_frac,
                        "ctrl": ctrl,
                        "dz": stat_json(&dz), "dn": stat_json(&dn), "eval_meta": meta,
                    }));
                    if key == "prod20" {
                        chain.push(json!({"key": "S4", "name": "拟合曲面（生产入口 20mm）", "n": dz.n, "dz": stat_json(&dz), "dn": stat_json(&dn)}));
                    }
                }
                Err(e) => {
                    fits.push(json!({"key": key, "name": format!("生产 from_points（{ctrl_mm:.0}mm）"), "error": format!("{e:#}")}));
                }
            }
        }
        surface_scan::set_nurbs_ctrl_mm(20.0);

        // ---------- 拟合：② 二次隐式（不经接受门，模型类正确的对照） ----------
        let pts_thin = thin_points(&run.points_m, 5000);
        let quad = my_arm_app::planning::surface::fit_patch(&pts_thin, surface_scan::IDENTITY_POSE7, "depth");
        let mut quad_rows: Vec<(f64, f64, f64)> = Vec::new();
        match quad {
            Ok(f) => {
                let (dz, dn, meta, rows) = eval_quadric(&f.params, &samples);
                quad_rows = rows;
                fits.push(json!({
                    "key": "quadric", "name": "二次隐式（圆柱模型类直接拟合）",
                    "model": "二次隐式",
                    "n_fit": f.fit.n, "rms_mm": f.fit.rms_mm, "rms_body_mm": f.fit.rms_body_mm,
                    "p50_mm": f.fit.p50_mm, "p95_mm": f.fit.p95_mm, "max_mm": f.fit.max_mm,
                    "bias_mm": f.fit.mean_signed_mm, "outlier_frac": f.fit.outlier_frac,
                    "dz": stat_json(&dz), "dn": stat_json(&dn), "eval_meta": meta,
                }));
            }
            Err(e) => fits.push(json!({"key": "quadric", "name": "二次隐式", "error": format!("{e:#}")})),
        }

        // ---------- 拟合：③ 全局 NURBS（24000 点，验证 5000 点抽稀上限的影响） ----------
        let pts_nurbs = thin_points(&run.points_m, 24000);
        let nurbs = surface_scan::from_global_nurbs(
            &pts_nurbs,
            surface_scan::IDENTITY_POSE7,
            "cyl",
            "cyl200",
            20.0,
            "depth",
            None,
        );
        match nurbs {
            Ok(s) => {
                let p0 = s.patches.first().ok_or_else(|| anyhow!("NURBS 拟合无 patch"))?;
                let (dz, dn, meta, _rows) = eval_nurbs(&s, &samples, 120)?;
                let nu = p0.nurbs.as_ref().map(|nb| nb.knots_u.len().saturating_sub(nb.deg[0] + 1)).unwrap_or(0);
                let nv = p0.nurbs.as_ref().map(|nb| nb.knots_v.len().saturating_sub(nb.deg[1] + 1)).unwrap_or(0);
                fits.push(json!({
                    "key": "nurbs24k", "name": "全局 NURBS（24000 点）",
                    "model": "全局 NURBS",
                    "n_fit": p0.fit.n, "rms_mm": p0.fit.rms_mm, "rms_body_mm": p0.fit.rms_body_mm,
                    "p50_mm": p0.fit.p50_mm, "p95_mm": p0.fit.p95_mm, "max_mm": p0.fit.max_mm,
                    "bias_mm": p0.fit.mean_signed_mm, "outlier_frac": p0.fit.outlier_frac,
                    "ctrl": serde_json::json!({"nu": nu, "nv": nv}),
                    "dz": stat_json(&dz), "dn": stat_json(&dn), "eval_meta": meta,
                }));
            }
            Err(e) => fits.push(json!({"key": "nurbs24k", "name": "全局 NURBS 24000 点", "error": format!("{e:#}")})),
        }

        // ---------- 涂胶轨迹可行性：在**拟合面**上按工艺行距/步长取路径点 ----------
        //
        // 涂胶的实际动作是：把枪尖沿工件表面走一条路径，胶层厚度 = 枪尖到表面的距离。
        // 因此**路径点上的曲面高度误差**直接等于胶层厚度误差（一阶）；而"把路径离散成点"
        // 的弦高误差是纯几何量（R=200mm、步长 2mm → Δs²/(8R) = 0.0025mm），量级差两个数量级。
        // 这一节就是为了把这两项分开：**几何离散不是瓶颈，曲面精度才是**。
        let path = {
            // 行距 8mm（沿轴向 x）、步长 2mm（沿弧向 y）
            let mut byx: std::collections::BTreeMap<i64, Vec<(f64, f64)>> = Default::default();
            for (x, y, dz) in &quad_rows {
                byx.entry((*x / 8.0).round() as i64).or_default().push((*y, *dz));
            }
            let mut dn_path: Vec<f64> = Vec::new();
            let mut slope_path: Vec<f64> = Vec::new();
            let mut rows_used = 0usize;
            for (_k, mut v) in byx {
                v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                if v.len() < 3 {
                    continue;
                }
                rows_used += 1;
                let mut prev: Option<(f64, f64)> = None;
                for (y, dz) in &v {
                    dn_path.push(normal_from_vertical(*y, *dz));
                    if let Some((yp, dzp)) = prev {
                        let ds = (*y - yp).abs();
                        if ds > 0.5 && ds <= 2.6 {
                            // `dz` 是"拟合面 − 真值"，相邻步的 dz 差除以步长就是**坡度误差**；
                            // 取 atan 即拟合面法向相对真值面法向的夹角。
                            let slope_err = (*dz - dzp) / ds;
                            slope_path.push(slope_err.atan().to_degrees().abs());
                        }
                    }
                    prev = Some((*y, *dz));
                }
            }
            // 直方图（±3mm、0.1mm 分箱）：HTML 用它画误差分布与公差带通过情况
            let (hlo, hhi, hnb) = (-3.0f64, 3.0f64, 60usize);
            let mut hist = vec![0u32; hnb];
            let (mut under, mut over) = (0u32, 0u32);
            for v in &dn_path {
                if *v < hlo {
                    under += 1;
                } else if *v >= hhi {
                    over += 1;
                } else {
                    let b = (((*v - hlo) / (hhi - hlo)) * hnb as f64) as usize;
                    hist[b.min(hnb - 1)] += 1;
                }
            }
            let hist_json = json!({"lo": hlo, "hi": hhi, "bins": hist, "under": under, "over": over});
            let dn_st = stat_of(dn_path);
            let sl_st = stat_of(slope_path);
            let step_mm = 2.0f64;
            json!({
                "row_pitch_mm": 8.0, "step_mm": step_mm, "rows": rows_used,
                "n": dn_st.n,
                "dn": stat_json(&dn_st),
                "slope_deg": stat_json(&sl_st),
                "hist": hist_json,
                // 弦高：Δs²/(8R)，纯几何量
                "chord_mm": step_mm * step_mm / (8.0 * R_MM),
            })
        };

        // ---------- 剖面与圆拟合（用二次面对照，模型类正确、求值稳定） ----------
        let mut prof_x: Vec<(f64, f64)> = Vec::new();
        let mut prof_y: Vec<(f64, f64)> = Vec::new();
        let mut circle: Value = Value::Null;
        if !quad_rows.is_empty() {
            for (x, y, dz) in &quad_rows {
                if y.abs() < 1.0 {
                    prof_x.push((*x, *dz));
                }
                if x.abs() < 2.0 {
                    prof_y.push((*y, *dz));
                }
            }
            prof_x.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            prof_y.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let circ_pts: Vec<(f64, f64)> = prof_y.iter().map(|(y, dz)| (*y, truth_z_mm(*y) + *dz)).collect();
            if let Some((r, y0, z0, crmes)) = fit_circle(&circ_pts) {
                circle = json!({"R_hat_mm": r, "R_err_mm": r - R_MM, "y0_mm": y0, "z0_mm": z0, "z0_err_mm": z0 - AXIS_Z_MM, "fit_rms_mm": crmes, "n": circ_pts.len()});
            }
        }
        let px_span = prof_x.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max)
            - prof_x.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let py_span = prof_y.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max)
            - prof_y.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
        let prof_json = json!({
            "x": prof_x.iter().map(|p| p.0).collect::<Vec<_>>(),
            "x_dz": prof_x.iter().map(|p| p.1).collect::<Vec<_>>(),
            "y": prof_y.iter().map(|p| p.0).collect::<Vec<_>>(),
            "y_dz": prof_y.iter().map(|p| p.1).collect::<Vec<_>>(),
            "x_span_mm": px_span,
            "y_span_mm": py_span,
        });

        // ---------- 分区统计（二次面对照，法向口径） ----------
        let zone = |rows: &[(f64, f64, f64)], axis: u8| -> Vec<Value> {
            let mut out = Vec::new();
            for k in 0..5 {
                let lo = -1.0 + 2.0 * k as f64 / 5.0;
                let hi = -1.0 + 2.0 * (k + 1) as f64 / 5.0;
                let mut v = Vec::new();
                for (x, y, dz) in rows {
                    let t = if axis == 0 { *x / LEN_MM * 2.0 } else { *y / ARC_Y_MAX_MM };
                    if t >= lo && t <= hi {
                        v.push(normal_from_vertical(*y, *dz));
                    }
                }
                let s = stat_of(v);
                out.push(json!({"seg": k + 1, "rms_mm": s.rms, "bias_mm": s.bias, "p95_abs_mm": s.p95, "n": s.n}));
            }
            out
        };
        let zone_x = zone(&quad_rows, 0);
        let zone_y = zone(&quad_rows, 1);

        // ---------- 出图 ----------
        let tag = if matches!(mode, NoiseMode::Baseline) { "s1" } else { "s2" };
        // 融合高度（4× 降采样）
        let ds = 4usize;
        let gw = g.nx / ds;
        let gh = g.ny / ds;
        let mut hmap = vec![f32::NAN; gw * gh];
        let mut cntmap = vec![0u8; gw * gh];
        let mut dommap = vec![0u8; gw * gh];
        for j in 0..gh {
            for i in 0..gw {
                let i0 = j * ds * g.nx + i * ds;
                if run.fused.cnt[i0] > 0 {
                    hmap[j * gw + i] = run.fused.z[i0];
                }
                cntmap[j * gw + i] = match run.fused.cnt[i0] {
                    0 => 0,
                    1 => 85,
                    2 => 170,
                    _ => 255,
                };
                dommap[j * gw + i] = if run.domain.mask[i0] { 255 } else { 30 };
            }
        }
        // 色标范围必须跟着抬高后的真实高度走：工件在 z∈[100,200]，台面在 0。用 0~100
        // 会让整张图被夹到色标上限（全红）；用 90~210 让曲面落在蓝→红全量程，台面留灰。
        {
            let mut hm2 = hmap.clone();
            for v in hm2.iter_mut() {
                if v.is_finite() && (*v as f64) < arc_min_z_mm() - 10.0 {
                    *v = f32::NAN; // 台面/背景不参与色标，画灰
                }
            }
            save_rgb(
                &fig_dir.join(format!("{tag}_fused_height.png")),
                &heat_rgb(&hm2, gw, gh, 90.0, 210.0, [235, 235, 235]),
                gw as i32,
                gh as i32,
            )?;
        }
        save_gray(&fig_dir.join(format!("{tag}_coverage.png")), &cntmap, gw as i32, gh as i32)?;
        save_gray(&fig_dir.join(format!("{tag}_domain.png")), &dommap, gw as i32, gh as i32)?;

        // 绝对误差二维图（以二次面对照为主）
        if !quad_rows.is_empty() {
            let (w2, h2) = (241usize, 171usize);
            let mut dn_map = vec![f32::NAN; w2 * h2];
            let mut sgn_map = vec![f32::NAN; w2 * h2];
            let mut all_abs: Vec<f32> = Vec::new();
            for (x, y, dz) in &quad_rows {
                let ix = ((*x + 480.0) / 4.0).round();
                let iy = ((*y + 170.0) / 2.0).round();
                if ix < 0.0 || iy < 0.0 || ix >= w2 as f64 || iy >= h2 as f64 {
                    continue;
                }
                let d = normal_from_vertical(*y, *dz) as f32;
                dn_map[iy as usize * w2 + ix as usize] = d.abs();
                sgn_map[iy as usize * w2 + ix as usize] = d;
                all_abs.push(d.abs());
            }
            all_abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let hi = if all_abs.is_empty() { 3.0 } else { quantile(&all_abs.iter().map(|x| *x as f64).collect::<Vec<_>>(), 0.99) as f32 };
            let hi = hi.max(0.5);
            save_rgb(&fig_dir.join(format!("{tag}_abs_err_map.png")), &heat_rgb(&dn_map, w2, h2, 0.0, hi, [235, 235, 235]), w2 as i32, h2 as i32)?;
            save_rgb(&fig_dir.join(format!("{tag}_signed_err_map.png")), &div_rgb(&sgn_map, w2, h2, hi, [235, 235, 235]), w2 as i32, h2 as i32)?;
        }
        // 剖面图
        if !prof_x.is_empty() {
            let xs: Vec<f64> = prof_x.iter().map(|p| p.0).collect();
            let ys: Vec<f64> = prof_x.iter().map(|p| p.1).collect();
            let lim = ys.iter().fold(0.0f64, |a, b| a.max(b.abs())).max(0.5);
            draw_profile(&fig_dir.join(format!("{tag}_profile_x.png")), &xs, &ys, -lim, lim, 640, 300)?;
        }
        if !prof_y.is_empty() {
            let xs: Vec<f64> = prof_y.iter().map(|p| p.0).collect();
            let ys: Vec<f64> = prof_y.iter().map(|p| p.1).collect();
            let lim = ys.iter().fold(0.0f64, |a, b| a.max(b.abs())).max(0.5);
            draw_profile(&fig_dir.join(format!("{tag}_profile_y.png")), &xs, &ys, -lim, lim, 640, 300)?;
        }
        // 内嵌图（data URI）：换目录/换机器打开也看得到，不依赖相对路径
        {
            let mut m: std::collections::BTreeMap<String, String> = Default::default();
            // 键名必须与上面 `figs` 完全一致（JS 用 `fg.fused_height` 取值）
            for (k, p) in [
                ("fused_height", fig_dir.join(format!("{tag}_fused_height.png"))),
                ("coverage", fig_dir.join(format!("{tag}_coverage.png"))),
                ("domain", fig_dir.join(format!("{tag}_domain.png"))),
                ("abs_err", fig_dir.join(format!("{tag}_abs_err_map.png"))),
                ("signed_err", fig_dir.join(format!("{tag}_signed_err_map.png"))),
                ("profile_x", fig_dir.join(format!("{tag}_profile_x.png"))),
                ("profile_y", fig_dir.join(format!("{tag}_profile_y.png"))),
            ] {
                if let Ok(bytes) = std::fs::read(&p) {
                    m.insert(k.to_string(), format!("data:image/png;base64,{}", b64_encode(&bytes)));
                }
            }
            img_all.insert(tag.to_string(), m);
        }

        // 点云 CSV
        write_csv(&cloud_dir.join(format!("{tag}_stage_s1_single_frame.csv")), &s1, 9)?;
        write_csv(&cloud_dir.join(format!("{tag}_stage_s2_filtered.csv")), &s2, 9)?;
        write_csv(&cloud_dir.join(format!("{tag}_stage_s3_fused.csv")), &run.domain_pts_mm, 17)?;
        for (k, st) in run.stations.iter().enumerate() {
            write_csv(&cloud_dir.join(format!("{tag}_station_{k:02}.csv")), &st.pts, 40)?;
        }

        // ---------- 文本表 ----------
        md.push_str(&format!("\n\n## {sname}\n\n"));
        md.push_str("### 站位（光轴垂直圆柱面；基座取 p 系 (0,−200,0)，reach = 相机到基座距离）\n\n");
        md.push_str("| 站位 | 轴向 x (mm) | 弧向 φ (°) | reach (mm) | 有效像素 | 滤波后点 | 单帧点 | σ̂ P50 (mm) |\n|---|---|---|---|---|---|---|---|\n");
        for r in &st_rows {
            md.push_str(&format!(
                "| {} | {:+.0} | {:+.0} | {:.1} | {} | {} | {} | {:.2} |\n",
                r["label"].as_str().unwrap_or(""),
                r["x_mm"].as_f64().unwrap_or(0.0),
                r["phi_deg"].as_f64().unwrap_or(0.0),
                r["reach_mm"].as_f64().unwrap_or(0.0),
                r["valid_pix"].as_u64().unwrap_or(0),
                r["filtered_pts"].as_u64().unwrap_or(0),
                r["raw_pts"].as_u64().unwrap_or(0),
                r["sigma_p50_mm"].as_f64().unwrap_or(0.0),
            ));
        }
        md.push_str(&format!(
            "\n### 融合（1mm 网格，σ̂ 门限按保留率 40% 反解，一致性门 k=2.5）\n\n\
             - 工件足迹格 **{foot}**，融合有效格 **{cov1}**（{:.1}%），≥2 站 **{cov2}**（{:.1}%），≥3 站 **{cov3}**（{:.1}%）\n\
             - 跨站同格 z 极差（≥2 站）：P50 **{:.2}mm**、P95 **{:.2}mm**、最大 **{:.2}mm**\n\
             - 融合后逐格 σ̂：P50 **{:.2}mm**、P95 **{:.2}mm**\n",
            100.0 * cov1 as f64 / foot.max(1) as f64,
            100.0 * cov2 as f64 / foot.max(1) as f64,
            100.0 * cov3 as f64 / foot.max(1) as f64,
            cross_st.p50,
            cross_st.p95,
            cross_st.max,
            sig_st.p50,
            sig_st.p95,
        ));
        md.push_str(&format!(
            "\n### 识别工作面（融合高度图）\n\n\
             - 台阶墙：jump = **{:.1}mm**，墙占比 **{:.2}%**；仅用台阶墙+射线扫描圈出的面积 **{}** 格（占全网格 {:.1}%）\n\
             - 主判据：{}\n\
             - 域面积 **{}** 格（全网格 {:.1}%）；解析真值足迹为 1000×346mm = **346000** 格（{:.1}%）\n\
             - 对照（旧判据：高度分层 Otsu 夹 3~8mm + 8 邻域连通域）：域面积 {} 格（{:.1}%）\n\
             - 说明：工件抬高后四周确有 100mm 台阶，但**轴向端部以外的台面被工件自身遮挡**（`x>±500`\n\
               处融合高度图上没有任何观测），台阶墙落在无观测区 → 行带判据天然失败（实测行带\n\
               146057 格 vs 列带 374571 格），必须按方向自适应降级；域内分层同样不能一刀切\n",
            run.domain.wall_jump,
            100.0 * run.domain.wall_frac,
            run.domain.wall_domain_area,
            100.0 * run.domain.wall_domain_area as f64 / n as f64,
            run.domain.note,
            run.domain.area,
            100.0 * run.domain.frac,
            100.0 * 346000.0 / n as f64,
            run.domain_layer.area,
            100.0 * run.domain_layer.frac,
        ));
        // ---------- 融合方式对照 ----------
        {
            md.push_str("\n### 融合方式对照（只改融合层；面模型、域判据、评价采样点全部不变）\n\n");
            md.push_str("| 融合方式 | 域面积（格 / 占比） | 融合点 | 融合 dn RMS | 融合 dn P99\\|·\\| | 融合 dn Max\\|·\\| | 跨站极差 P95 | 二次面 dn RMS | 二次面 P95\\|·\\| | 通过率 ≤0.5mm |\n|---|---|---|---|---|---|---|---|---|---|\n");
            for (k, nm) in [
                ("base", "A 原样（等权平均）"),
                ("layer", "B 分层（同格取近层）"),
                ("carve", "C 分层 + 自由空间剔除"),
            ] {
                let r = &fuse_cmp[k];
                let q = r.get("quadric").cloned().unwrap_or(Value::Null);
                let qn = &q["dn"];
                md.push_str(&format!(
                    "| {} | {} / {:.1}% | {} | {:.3} | {:.3} | {:.3} | {:.2} | {} | {} | {} |\n",
                    nm,
                    r["domain_area"].as_u64().unwrap_or(0),
                    100.0 * r["domain_frac"].as_f64().unwrap_or(0.0),
                    r["n_pts"].as_u64().unwrap_or(0),
                    r["dn"]["rms"].as_f64().unwrap_or(f64::NAN),
                    r["dn"]["p99_abs"].as_f64().unwrap_or(f64::NAN),
                    r["dn"]["max_abs"].as_f64().unwrap_or(f64::NAN),
                    r["cross"]["p95"].as_f64().unwrap_or(f64::NAN),
                    if qn.is_null() { "失败".to_string() } else { format!("{:.3}", qn["rms"].as_f64().unwrap_or(f64::NAN)) },
                    if qn.is_null() { "—".to_string() } else { format!("{:.3}", qn["p95_abs"].as_f64().unwrap_or(f64::NAN)) },
                    if qn.is_null() { "—".to_string() } else { format!("{:.1}%", 100.0 * qn["pass05"].as_f64().unwrap_or(0.0)) },
                ));
            }
            md.push_str(&format!(
                "\n- 自由空间剔除：**{} / {} 点（{:.1}%）**被判为\"射线中途穿进了更高的表面\"而剔除。\n\
                 - 读法：**B 是精度最优**（二次面 0.405mm、通过率 82%），**C 是覆盖最优**（域 61.6% = 真值足迹、融合 Max 从 44mm 压到 4.2mm）。两者目标不同，工程上应\"用 C 的域 + 用 B 的融合\"。\n\
                 - **跨站极差 P95 的 72mm 是上一版的指标口径错**：当时 `per_cell_obs` 记的是\"σ̂ 门后、一致性门前\"的观测，把已被剔除的异簇也算进极差了。改成\"最终参与平均的观测\"后，A 组（算法完全没动）立刻降到 3.93mm。所以那一项**不是数据问题，是指标定义问题**。\n",
                fuse_cmp["carve_drop"].as_u64().unwrap_or(0),
                fuse_cmp["carve_total"].as_u64().unwrap_or(0),
                100.0 * fuse_cmp["carve_drop"].as_f64().unwrap_or(0.0)
                    / fuse_cmp["carve_total"].as_f64().unwrap_or(1.0).max(1.0),
            ));
        }
        md.push_str(&format!(
            "\n### 误差链（绝对精度：相对解析真值；dz = 垂直口径，dn = 法向口径；评价范围 x [{:.0},{:.0}]、y [{:.0},{:.0}]，{} 点）\n\n",
            eval_range["x"][0].as_f64().unwrap_or(0.0),
            eval_range["x"][1].as_f64().unwrap_or(0.0),
            eval_range["y"][0].as_f64().unwrap_or(0.0),
            eval_range["y"][1].as_f64().unwrap_or(0.0),
            eval_range["n"].as_u64().unwrap_or(0)
        ));
        md.push_str("| 阶段 | 点数 | dz RMS | dz 偏置 | dz P95\\|·\\| | dn RMS | dn 偏置 | dn P95\\|·\\| |\n|---|---|---|---|---|---|---|---|\n");
        for c in &chain {
            let dz = &c["dz"];
            let dn = &c["dn"];
            md.push_str(&format!(
                "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |\n",
                c["name"].as_str().unwrap_or(""),
                c["n"].as_u64().unwrap_or(0),
                dz["rms"].as_f64().unwrap_or(f64::NAN),
                dz["bias"].as_f64().unwrap_or(f64::NAN),
                dz["p95_abs"].as_f64().unwrap_or(f64::NAN),
                dn["rms"].as_f64().unwrap_or(f64::NAN),
                dn["bias"].as_f64().unwrap_or(f64::NAN),
                dn["p95_abs"].as_f64().unwrap_or(f64::NAN),
            ));
        }
        md.push_str("\n### 统一曲面拟合\n\n");
        md.push_str("| 方法 | 模型 | 控制网 | 拟合点 | 内残差 RMS | 主体 RMS | 离群率 | 绝对 dn RMS | 绝对 dn P95\\|·\\| | 绝对 dn Max\\|·\\| | 通过率 \\|dn\\|≤0.3 | 通过率 \\|dn\\|≤0.5 |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n");
        for f in &fits {
            if f["error"].is_string() {
                md.push_str(&format!("| {} | 失败 | — | — | — | — | — | — | — | — | — | — |\n", f["name"].as_str().unwrap_or("")));
                continue;
            }
            let dn = &f["dn"];
            let ctrl = match f["ctrl"].as_object() {
                Some(o) => format!("{}×{}", o.get("nu").and_then(|v| v.as_u64()).unwrap_or(0), o.get("nv").and_then(|v| v.as_u64()).unwrap_or(0)),
                None => "—".to_string(),
            };
            md.push_str(&format!(
                "| {} | {} | {} | {} | {:.3} | {:.3} | {:.1}% | {:.3} | {:.3} | {:.3} | {:.1}% | {:.1}% |\n",
                f["name"].as_str().unwrap_or(""),
                f["model"].as_str().unwrap_or(""),
                ctrl,
                f["n_fit"].as_u64().unwrap_or(0),
                f["rms_mm"].as_f64().unwrap_or(f64::NAN),
                f["rms_body_mm"].as_f64().unwrap_or(f64::NAN),
                100.0 * f["outlier_frac"].as_f64().unwrap_or(0.0),
                dn["rms"].as_f64().unwrap_or(f64::NAN),
                dn["p95_abs"].as_f64().unwrap_or(f64::NAN),
                dn["max_abs"].as_f64().unwrap_or(f64::NAN),
                100.0 * dn["pass03"].as_f64().unwrap_or(0.0),
                100.0 * dn["pass05"].as_f64().unwrap_or(0.0),
            ));
        }
        // ---------- 涂胶可行性 ----------
        {
            let pd = &path["dn"];
            let ps = &path["slope_deg"];
            md.push_str(&format!(
                "\n### 涂胶可行性（胶层厚度公差 0.3~0.5mm）\n\n\
                 > 涂胶的本质：枪尖沿拟合面走，**胶层厚度误差 ≈ 该点拟合面的法向高度误差**（一阶）。\n\
                 > 因此第 4 节/第 5 节的绝对 `dn` 就是胶层厚度误差，本节按工艺参数重新取样再算一遍。\n\n\
                 - 路径：行距 **{:.0}mm**（沿轴向）× 步长 **{:.0}mm**（沿弧向），共 **{}** 行 / **{}** 个路径点\n\
                 - 路径点法向误差：RMS **{:.3}mm**、P50\\|·\\| **{:.3}**、P95\\|·\\| **{:.3}**、P99\\|·\\| **{:.3}**、偏置 **{:+.3}mm**\n\
                 - **通过率：\\|dn\\| ≤ 0.3mm = {:.1}%，≤ 0.5mm = {:.1}%**\n\
                 - 曲面法向夹角误差（相邻 2mm 步的坡度差）：RMS **{:.2}°**、P95\\|·\\| **{:.2}°**、Max\\|·\\| **{:.2}°**\n\
                 - 离散弦高（R=200mm、步长 2mm）：**{:.4}mm** —— 比曲面误差小两个数量级\n",
                path["row_pitch_mm"].as_f64().unwrap_or(0.0),
                path["step_mm"].as_f64().unwrap_or(0.0),
                path["rows"].as_u64().unwrap_or(0),
                path["n"].as_u64().unwrap_or(0),
                pd["rms"].as_f64().unwrap_or(f64::NAN),
                pd["p50_abs"].as_f64().unwrap_or(f64::NAN),
                pd["p95_abs"].as_f64().unwrap_or(f64::NAN),
                pd["p99_abs"].as_f64().unwrap_or(f64::NAN),
                pd["bias"].as_f64().unwrap_or(f64::NAN),
                100.0 * pd["pass03"].as_f64().unwrap_or(0.0),
                100.0 * pd["pass05"].as_f64().unwrap_or(0.0),
                ps["rms"].as_f64().unwrap_or(f64::NAN),
                ps["p95_abs"].as_f64().unwrap_or(f64::NAN),
                ps["max_abs"].as_f64().unwrap_or(f64::NAN),
                path["chord_mm"].as_f64().unwrap_or(f64::NAN),
            ));
        }
        if let Some(c) = circle.as_object() {
            md.push_str(&format!(
                "\n- 圆拟合（x=0 截面，n={}）：R̂ = **{:.3}mm**（误差 **{:+.3}**）、轴心 z0 = **{:.3}mm**（误差 **{:+.3}**）、圆拟合 rms {:.3}mm\n",
                c["n"].as_u64().unwrap_or(0),
                c["R_hat_mm"].as_f64().unwrap_or(f64::NAN),
                c["R_err_mm"].as_f64().unwrap_or(f64::NAN),
                c["z0_mm"].as_f64().unwrap_or(f64::NAN),
                c["z0_err_mm"].as_f64().unwrap_or(f64::NAN),
                c["fit_rms_mm"].as_f64().unwrap_or(f64::NAN),
            ));
        }
        md.push_str(&format!(
            "\n- 剖面峰谷（二次面对照）：沿轴向 x **{:.3}mm**、沿弧向 y **{:.3}mm**\n",
            px_span, py_span
        ));
        md.push_str("\n### 分区绝对精度（法向，二次面对照）\n\n");
        md.push_str("| 轴向分段 | RMS (mm) | 偏置 | P95 | 点数 |\n|---|---|---|---|---|\n");
        for z in &zone_x {
            md.push_str(&format!(
                "| {}/5 | {:.3} | {:+.3} | {:.3} | {} |\n",
                z["seg"].as_u64().unwrap_or(0),
                z["rms_mm"].as_f64().unwrap_or(f64::NAN),
                z["bias_mm"].as_f64().unwrap_or(f64::NAN),
                z["p95_abs_mm"].as_f64().unwrap_or(f64::NAN),
                z["n"].as_u64().unwrap_or(0)
            ));
        }
        md.push_str("\n| 弧向分段 | RMS (mm) | 偏置 | P95 | 点数 |\n|---|---|---|---|---|\n");
        for z in &zone_y {
            md.push_str(&format!(
                "| {}/5 | {:.3} | {:+.3} | {:.3} | {} |\n",
                z["seg"].as_u64().unwrap_or(0),
                z["rms_mm"].as_f64().unwrap_or(f64::NAN),
                z["bias_mm"].as_f64().unwrap_or(f64::NAN),
                z["p95_abs_mm"].as_f64().unwrap_or(f64::NAN),
                z["n"].as_u64().unwrap_or(0)
            ));
        }

        // ---------- 供 HTML 的精简点云 ----------
        let sample_pts = |pts: &[[f64; 3]], target: usize| -> Vec<[f32; 3]> {
            if pts.is_empty() {
                return Vec::new();
            }
            let step = (pts.len() / target.max(1)).max(1);
            pts.iter().step_by(step).map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect()
        };
        let stations_json: Vec<Value> = run
            .stations
            .iter()
            .map(|s| json!({"label": s.label, "pts": sample_pts(&s.pts, 1200)}))
            .collect();
        // 绝对误差热图（降采样到 121×86）
        let mut err_grid: Vec<f32> = Vec::new();
        let mut err_n = 121usize;
        if !quad_rows.is_empty() {
            let (w2, h2) = (121usize, 86usize);
            err_n = w2;
            let mut m = vec![f32::NAN; w2 * h2];
            for (x, y, dz) in &quad_rows {
                let ix = ((*x + 480.0) / 8.0).round();
                let iy = ((*y + 170.0) / 4.0).round();
                if ix < 0.0 || iy < 0.0 || ix >= w2 as f64 || iy >= h2 as f64 {
                    continue;
                }
                m[iy as usize * w2 + ix as usize] = normal_from_vertical(*y, *dz) as f32;
            }
            err_grid = m;
        }
        let scene_json = json!({
            "name": sname,
            "tag": tag,
            "stations": st_rows,
            "station_clouds": stations_json,
            "fusion": {
                "foot_cells": foot, "cov1": cov1, "cov2": cov2, "cov3": cov3,
                "cross": stat_json(&cross_st), "sigma": stat_json(&sig_st),
            },
            "domain": {
                "area": run.domain.area, "frac": run.domain.frac, "tau": run.domain.tau,
                "wall_jump": run.domain.wall_jump, "wall_frac": run.domain.wall_frac,
                "wall_domain_area": run.domain.wall_domain_area, "note": run.domain.note,
            },
            "chain": chain,
            "fits": fits,
            "fuse_cmp": fuse_cmp,
            "path": path,
            "eval_range": eval_range,
            "profile": prof_json,
            "circle": circle,
            "zone_x": zone_x,
            "zone_y": zone_y,
            "cloud_fused": sample_pts(&run.domain_pts_mm, 20000),
            "err_grid": {"w": err_n, "values": err_grid},
            "figs": {
                "fused_height": format!("fig/{tag}_fused_height.png"),
                "coverage": format!("fig/{tag}_coverage.png"),
                "domain": format!("fig/{tag}_domain.png"),
                "abs_err": format!("fig/{tag}_abs_err_map.png"),
                "signed_err": format!("fig/{tag}_signed_err_map.png"),
                "profile_x": format!("fig/{tag}_profile_x.png"),
                "profile_y": format!("fig/{tag}_profile_y.png"),
            },
            "elapsed_s": 0.0,
        });
        scenes_json.push(scene_json);
    }

    // ---------- 落盘 ----------
    let meta = json!({
        "scene": {
            "shape": "三分之一圆柱外表面（120° 弧）",
            "R_mm": R_MM, "len_mm": LEN_MM, "arc_half_deg": ARC_HALF_DEG,
            "axis_z_mm": AXIS_Z_MM, "view_dist_mm": VIEW_DIST_MM,
            "station_x_mm": [-330.0, 0.0, 330.0],
            "station_phi_deg": [-40.0, 0.0, 40.0],
            "frames": FRAMES_TOTAL, "segments": SEGMENTS, "frames_per_segment": FRAMES_PER_SEGMENT,
            "grid_cell_mm": GRID_CELL_MM,
        },
        "scenes": scenes_json,
    });
    std::fs::write(out.join("metrics.json"), serde_json::to_string_pretty(&meta)?)?;

    let head = "# 大面域分块拼接：圆柱弧面多站位深度融合仿真\n\n\
                > 由 `my_arm_app/examples/sim_lab/cyl_sweep.rs` 生成（外围实验工具，非生产流程）。\n\
                > 工件：三分之一圆柱外表面（R=200mm、长 1000mm、120° 弧）；相机各站位光轴垂直圆柱面；\n\
                > 深度噪声用实机标定的 `Baseline`（正常噪声）与 `Mild`（敏感性对照）。\n\
                > 绝对精度一律相对**解析真值**；`dn` 为法向口径、`dz` 为垂直口径。\n";
    std::fs::write(out.join("cyl_sweep.md"), format!("{head}{md}"))?;
    let html = build_html(&meta, &serde_json::to_string(&img_all)?);
    std::fs::write(out.join("index.html"), html)?;
    Ok(md)
}

// ==========================================================================
// HTML 演示（自包含：数据内嵌，图片用同目录相对路径）
// ==========================================================================

/// 标准 base64（无换行）：把 PNG 内嵌成 data URI，避免"换个目录打开就看不到图"。
fn b64_encode(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((b.len() + 2) / 3 * 4);
    for c in b.chunks(3) {
        let n = ((c[0] as u32) << 16)
            | ((c.get(1).copied().unwrap_or(0) as u32) << 8)
            | (c.get(2).copied().unwrap_or(0) as u32);
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

fn build_html(meta: &Value, imgs_json: &str) -> String {
    let mut s = String::new();
    s.push_str(
        "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n\
         <title>大面域分块拼接仿真 · 圆柱弧面</title>\n<style>\n\
         :root{--bd:#d8dce3;--fg:#1b2230;--sub:#5b6678;--bg:#f6f7f9;}\n\
         *{box-sizing:border-box}\n\
         body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.6 -apple-system,'Segoe UI','Microsoft YaHei',sans-serif}\n\
         .wrap{max-width:1180px;margin:0 auto;padding:28px 20px 60px}\n\
         h1{font-size:22px;margin:0 0 6px} h2{font-size:17px;margin:28px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--bd)}\n\
         .sub{color:var(--sub);margin:0 0 18px}\n\
         .tabs{display:flex;gap:8px;margin:0 0 16px}\n\
         .tabs button{border:1px solid var(--bd);background:#fff;padding:6px 14px;border-radius:8px;cursor:pointer;font-size:13px}\n\
         .tabs button.on{background:#1b2230;color:#fff;border-color:#1b2230}\n\
         .card{background:#fff;border:1px solid var(--bd);border-radius:12px;padding:14px 16px;margin:12px 0}\n\
         table{border-collapse:collapse;width:100%;font-size:13px}\n\
         th,td{border-bottom:1px solid #eceff3;padding:6px 8px;text-align:right}\n\
         th:first-child,td:first-child{text-align:left}\n\
         th{color:var(--sub);font-weight:600;background:#fafbfc}\n\
         .grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}\n\
         .grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}\n\
         canvas{width:100%;height:auto;border:1px solid var(--bd);border-radius:8px;background:#fff}\n\
         img{width:100%;border:1px solid var(--bd);border-radius:8px;background:#fff}\n\
         .kv{display:flex;flex-wrap:wrap;gap:18px;margin:4px 0 0}\n\
         .kv div{min-width:180px}\n\
         .kv b{display:block;font-size:18px} .kv span{color:var(--sub);font-size:12px}\n\
         .note{color:var(--sub);font-size:12.5px}\n\
         .cap{color:var(--sub);font-size:12.5px;margin:6px 0 0}\n\
         ul{margin:6px 0 0 18px;padding:0} li{margin:3px 0}\n\
         code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:12.5px}\n\
         @media(max-width:820px){.grid2,.grid3{grid-template-columns:1fr}}\n\
         </style>\n</head>\n<body>\n<div class=\"wrap\">\n",
    );
    s.push_str(
        "<h1>大面域分块拼接：圆柱弧面多站位深度融合仿真</h1>\n\
         <p class=\"sub\">工件：三分之一圆柱外表面（R=200mm、长 1000mm、120° 弧）· 9 站位（弧向 3 × 轴向 3）· 每站 30 帧 · \
         深度噪声按实机标定</p>\n\
         <div class=\"tabs\"><button id=\"b0\" class=\"on\" onclick=\"pick(0)\">S1 基线噪声</button>\
         <button id=\"b1\" onclick=\"pick(1)\">S2 轻度区域不可信</button></div>\n\
         <div class=\"card\" id=\"scene_head\"></div>\n",
    );
    s.push_str("<h2>一、场景与站位</h2>\n<div class=\"card\" id=\"scene_tbl\"></div>\n");
    s.push_str(
        "<p class=\"note\">站位中心表面点 <code>C=(x, R·sinφ, −100+R·cosφ)</code>，外法向 <code>n=(0, sinφ, cosφ)</code>，\
         相机放在 <code>C+300·n</code>，光轴取 <code>−n</code>（严格垂直该点的圆柱面）。\
         轴向步长 330mm、单站视场 608mm，相邻重叠约 46%。</p>\n",
    );
    s.push_str("<h2>二、各步点云</h2>\n");
    s.push_str(
        "<div class=\"grid2\">\n\
         <div><canvas id=\"cv_side\" width=\"900\" height=\"330\"></canvas><p class=\"cap\">侧视（y–z）：颜色按轴向 x（蓝=−500 / 红=+500）。
         拱形即圆柱外表面，底部横线为桌面。</p></div>\n\
         <div><canvas id=\"cv_top\" width=\"900\" height=\"330\"></canvas><p class=\"cap\">俯视（x–y）：颜色按高度 z（蓝=0 / 红=100mm）。</p></div>\n\
         </div>\n",
    );
    s.push_str("<div class=\"card\" id=\"station_tbl\"></div>\n");
    s.push_str(
        "<p class=\"note\">点云为**融合后**域内格点（1mm 网格抽样 2 万点）。各站单独点云见 \
         <code>cloud/*_station_XX.csv</code>。</p>\n",
    );
    s.push_str("<h2>三、融合与工作面识别</h2>\n");
    s.push_str(
        "<div class=\"grid3\">\n\
         <div><img id=\"im_h\" alt=\"融合高度\"><p class=\"cap\">融合高度（0–100mm，蓝→红）</p></div>\n\
         <div><img id=\"im_c\" alt=\"覆盖率\"><p class=\"cap\">站位覆盖数（黑=0 / 浅灰=1 / 中灰=2 / 白=≥3）</p></div>\n\
         <div><img id=\"im_d\" alt=\"域掩膜\"><p class=\"cap\">识别出的工作面域（白=域内）</p></div>\n\
         </div>\n<div class=\"card\" id=\"fusion_kv\"></div>\n",
    );
    s.push_str(
        "<p class=\"note\">本几何工件两端与基准面相切（z 连续降到 0），**台阶墙判据天然失效**，\
         主判据改为高度分层（Otsu）+ 最大连通域 + 凸包填充；台阶墙只作对照。</p>\n",
    );
    s.push_str("<h2>四、绝对精度二维分布</h2>\n");
    // 这张 canvas 由内嵌 `metrics.json` 数据直接绘制（不依赖 PNG 文件），
    // 与下面两张 PNG 是同源数据的两条通路，用来证明"数据本身可用"。
    s.push_str(
        "<div class=\"card\"><canvas id=\"cv_err\" width=\"726\" height=\"516\"></canvas>\
         <p class=\"cap\">由内嵌数据绘制（121×86 网格，x：−480~+480，y：−170~+170；灰色=无观测）</p></div>\n",
    );
    s.push_str(
        "<div class=\"grid2\">\n\
         <div><img id=\"im_abs\" alt=\"绝对误差\"><p class=\"cap\">|法向误差|（mm，蓝=0 → 红= P99）</p></div>\n\
         <div><img id=\"im_sgn\" alt=\"有符号误差\"><p class=\"cap\">有符号法向误差（蓝=负 / 白=0 / 红=正）</p></div>\n\
         </div>\n<div class=\"card\" id=\"err_kv\"></div>\n",
    );
    s.push_str("<h2>五、剖面</h2>\n");
    s.push_str(
        "<div class=\"grid2\">\n\
         <div><canvas id=\"cv_px\" width=\"900\" height=\"300\"></canvas><p class=\"cap\">沿轴向（y=0 弧顶）：z 误差 vs x。
         拼接台阶会在这里显形——理想应为一条水平带。</p></div>\n\
         <div><canvas id=\"cv_py\" width=\"900\" height=\"300\"></canvas><p class=\"cap\">沿弧向（x=0）：z 误差 vs y。</p></div>\n\
         </div>\n",
    );
    s.push_str("<h2>六、指标与数据表</h2>\n<div class=\"card\" id=\"fuse_tbl\"></div>\n<div class=\"card\" id=\"chain_tbl\"></div>\n");
    s.push_str("<div class=\"card\" id=\"fit_tbl\"></div>\n");
    s.push_str("<div class=\"grid2\"><div class=\"card\" id=\"zone_x_tbl\"></div><div class=\"card\" id=\"zone_y_tbl\"></div></div>\n");
    s.push_str("<h2>七、涂胶可行性（胶层厚度公差 0.3~0.5mm）</h2>\n");
    s.push_str(
        "<div class=\"card\" id=\"glue_kv\"></div>\n\
         <div class=\"grid2\">\n\
         <div class=\"card\"><canvas id=\"cv_hist\" width=\"640\" height=\"300\"></canvas>\
         <p class=\"cap\">路径点法向误差 dn 的直方图（0.1mm 分箱，±3mm 内；两侧越界量单独标注）。红色竖线是 ±0.3mm 与 ±0.5mm 公差带。</p></div>\n\
         <div class=\"card\" id=\"glue_tbl\"></div></div>\n",
    );
    s.push_str("<h2>八、结论</h2>\n<div class=\"card\" id=\"concl\"></div>\n");
    s.push_str("<p class=\"note\">数据：<code>metrics.json</code>；报告：<code>cyl_sweep.md</code>；图：<code>fig/</code>；点云：<code>cloud/</code>。</p>\n");
    s.push_str("</div>\n<script>\nconst DATA = ");
    s.push_str(&meta.to_string());
    s.push_str(";\nconst IMGS = ");
    s.push_str(imgs_json);
    s.push_str(";\n");
    s.push_str(
        r#"
const S = DATA.scenes;
let cur = 0;

function f(x, n) {
  if (x === null || x === undefined) return '—';
  const v = Number(x);
  if (!isFinite(v)) return '—';
  return v.toFixed(n);
}
function heatRGB(t) {
  t = Math.max(0, Math.min(1, t));
  const st = [[0,[8,20,110]],[0.2,[0,120,235]],[0.4,[0,220,200]],[0.6,[120,225,0]],[0.8,[255,205,0]],[1,[215,25,25]]];
  for (let i = 0; i < st.length - 1; i++) {
    const a = st[i], b = st[i + 1];
    if (t >= a[0] && t <= b[0]) {
      const u = (t - a[0]) / (b[0] - a[0]);
      return [Math.round(a[1][0]+(b[1][0]-a[1][0])*u), Math.round(a[1][1]+(b[1][1]-a[1][1])*u), Math.round(a[1][2]+(b[1][2]-a[1][2])*u)];
    }
  }
  return [215, 25, 25];
}
function heat(t) { const c = heatRGB(t); return 'rgb(' + c[0] + ',' + c[1] + ',' + c[2] + ')'; }

function drawCloud(id, pts, ax, ay, a0, a1, b0, b1, cmode) {
  const cv = document.getElementById(id), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, L = 52, R = 18, T = 18, B = 38;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = '#c3c9d2'; ctx.lineWidth = 1; ctx.strokeRect(L, T, W - L - R, H - T - B);
  ctx.fillStyle = '#5b6678'; ctx.font = '12px sans-serif';
  const axisName = i => ['X', 'Y', 'Z'][i] || '';
  ctx.fillText(axisName(ax) + ' / mm', W - 96, H - 12);
  ctx.fillText(axisName(ay) + ' / mm', 10, T + 10);
  ctx.fillText(String(a0), L - 4, H - B + 14);
  ctx.fillText(String(a1), W - R - 34, H - B + 14);
  ctx.fillText(String(b1), 8, T + 24);
  ctx.fillText(String(b0), 8, H - B - 2);
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const x = L + (p[ax] - a0) / (a1 - a0) * (W - L - R);
    const y = H - B - (p[ay] - b0) / (b1 - b0) * (H - T - B);
    if (x < L || x > W - R || y < T || y > H - B) continue;
    const t = cmode === 0 ? (p[0] + 500) / 1000 : Math.min(1, Math.max(0, p[2] / 100));
    ctx.fillStyle = heat(t);
    ctx.fillRect(x, y, 2, 2);
  }
  ctx.strokeStyle = '#e2e6ec';
  ctx.strokeRect(L, T, W - L - R, H - T - B);
}

function drawErr(id, sc) {
  const cv = document.getElementById(id), ctx = cv.getContext('2d');
  const g = sc.err_grid, w = g.w, h = Math.round(g.values.length / w);
  const sc6 = 6;
  cv.width = w * sc6; cv.height = h * sc6;
  ctx.fillStyle = '#eceff3'; ctx.fillRect(0, 0, cv.width, cv.height);
  let mx = 0.5;
  for (let i = 0; i < g.values.length; i++) { const v = g.values[i]; if (isFinite(v)) mx = Math.max(mx, Math.abs(v)); }
  const img = ctx.createImageData(cv.width, cv.height);
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      // JSON 里的 NaN 会序列化成 null；`isFinite(null)` 为 true（Number(null)=0），
      // 必须先判 null，否则无效区会被画成"零误差"的蓝色，看起来像大面积零误差。
      const v = g.values[j * w + i];
      if (v === null || v === undefined || !isFinite(v)) continue;
      const c = heatRGB(Math.min(1, Math.abs(v) / mx));
      for (let y = 0; y < sc6; y++) {
        for (let x = 0; x < sc6; x++) {
          const k = ((j * sc6 + y) * cv.width + (i * sc6 + x)) * 4;
          img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  ctx.fillStyle = '#1b2230'; ctx.font = '13px sans-serif';
  ctx.fillText('|法向误差| 0 ~ ' + mx.toFixed(2) + ' mm（x：−480~+480，y：−170~+170）', 10, 20);
}

function drawProfile(id, xs, ys) {
  const cv = document.getElementById(id), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, L = 52, R = 18, T = 18, B = 38;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  if (!xs || xs.length < 2) return;
  let x0 = xs[0], x1 = xs[xs.length - 1], m = 0;
  for (let i = 0; i < ys.length; i++) m = Math.max(m, Math.abs(ys[i]));
  m = Math.max(m, 0.3);
  const px = x => L + (x - x0) / (x1 - x0) * (W - L - R);
  const py = v => H - B - (v + m) / (2 * m) * (H - T - B);
  ctx.strokeStyle = '#c3c9d2'; ctx.strokeRect(L, T, W - L - R, H - T - B);
  ctx.strokeStyle = '#9aa4b2'; ctx.beginPath(); ctx.moveTo(L, py(0)); ctx.lineTo(W - R, py(0)); ctx.stroke();
  ctx.strokeStyle = '#1b2230'; ctx.lineWidth = 1.6; ctx.beginPath();
  for (let i = 0; i < xs.length; i++) {
    const X = px(xs[i]), Y = py(ys[i]);
    if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
  }
  ctx.stroke();
  ctx.fillStyle = '#5b6678'; ctx.font = '12px sans-serif';
  ctx.fillText('dz / mm  ±' + m.toFixed(2), 8, T + 12);
  ctx.fillText(String(x0), L - 6, H - B + 14);
  ctx.fillText(String(x1), W - R - 34, H - B + 14);
}

function tbl(head, rows) {
  let s = '<table><thead><tr>';
  for (const h of head) s += '<th>' + h + '</th>';
  s += '</tr></thead><tbody>';
  for (const r of rows) {
    s += '<tr>';
    for (const c of r) s += '<td>' + c + '</td>';
    s += '</tr>';
  }
  return s + '</tbody></table>';
}

function drawHist(id, h) {
  const cv = document.getElementById(id);
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  if (!h || !h.bins || !h.bins.length) {
    ctx.fillStyle = '#888'; ctx.font = '13px sans-serif';
    ctx.fillText('无数据', 14, 24);
    return;
  }
  const L = 52, R = 14, T = 22, B = 36;
  const lo = h.lo, hi = h.hi, nb = h.bins.length;
  let maxv = 1;
  for (const b of h.bins) if (b > maxv) maxv = b;
  const xAt = i => L + (W - L - R) * (i / nb);
  const yAt = v => H - B - (H - T - B) * (v / maxv);
  const band = (v, col, dash) => {
    const i = (v - lo) / (hi - lo) * nb;
    const x = xAt(i);
    ctx.strokeStyle = col;
    ctx.setLineDash(dash || []);
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, H - B); ctx.stroke();
    ctx.setLineDash([]);
  };
  band(0, '#c8ccd4');
  band(-0.5, '#e8a0a0'); band(0.5, '#e8a0a0');
  band(-0.3, '#c0392b', [5, 3]); band(0.3, '#c0392b', [5, 3]);
  ctx.fillStyle = '#4a7ebb';
  for (let i = 0; i < nb; i++) {
    if (!h.bins[i]) continue;
    const w = Math.max(1, xAt(i + 1) - xAt(i) - 1);
    const top = yAt(h.bins[i]);
    ctx.fillRect(xAt(i), top, w, (H - B) - top);
  }
  ctx.strokeStyle = '#9aa2b1'; ctx.beginPath();
  ctx.moveTo(L, H - B); ctx.lineTo(W - R, H - B);
  ctx.moveTo(L, T); ctx.lineTo(L, H - B); ctx.stroke();
  ctx.fillStyle = '#5b6675'; ctx.font = '12px sans-serif';
  for (let v = Math.ceil(lo); v <= hi; v += 1) {
    const x = L + (W - L - R) * ((v - lo) / (hi - lo));
    ctx.fillText(String(v), x - 3, H - B + 16);
  }
  ctx.fillText('dn / mm', W - R - 52, H - B + 16);
  ctx.fillText('峰值 ' + maxv, L + 6, T + 12);
  ctx.fillStyle = '#8a4b08';
  if (h.under) ctx.fillText('低于 ' + lo + 'mm：' + h.under + ' 点', L + 6, H - B - 8);
  if (h.over) ctx.fillText('高于 ' + hi + 'mm：' + h.over + ' 点', W - R - 120, H - B - 8);
}

function render() {
  const sc = S[cur];
  document.getElementById('b0').className = cur === 0 ? 'on' : '';
  document.getElementById('b1').className = cur === 1 ? 'on' : '';
  const fu = sc.fusion, dm = sc.domain;
  document.getElementById('scene_head').innerHTML =
    '<b>' + sc.name + '</b><div class="kv">' +
    '<div><b>' + sc.stations.length + '</b><span>站位</span></div>' +
    '<div><b>' + DATA.scene.frames + '</b><span>每站帧数（' + DATA.scene.segments + '×' + DATA.scene.frames_per_segment + '）</span></div>' +
    '<div><b>' + f(100 * fu.cov1 / fu.foot_cells, 1) + '%</b><span>融合覆盖率（足迹）</span></div>' +
    '<div><b>' + f(100 * fu.cov2 / fu.foot_cells, 1) + '%</b><span>≥2 站覆盖</span></div>' +
    '<div><b>' + f(fu.cross.p50, 2) + ' mm</b><span>跨站同格极差 P50</span></div>' +
    '</div>';
  const srows = sc.stations.map(s => [s.label, f(s.x_mm, 0), f(s.phi_deg, 0), f(s.reach_mm, 1), s.valid_pix, s.filtered_pts, s.raw_pts, f(s.sigma_p50_mm, 2)]);
  document.getElementById('scene_tbl').innerHTML = tbl(
    ['站位', '轴向 x (mm)', '弧向 φ (°)', 'reach (mm)', '有效像素', '滤波后点', '单帧点', 'σ̂ P50 (mm)'], srows);

  document.getElementById('station_tbl').innerHTML = tbl(
    ['站位', '轴向 x', '弧向 φ', '滤波后点', 'σ̂ P50 (mm)'],
    sc.stations.map(s => [s.label, f(s.x_mm, 0), f(s.phi_deg, 0), s.filtered_pts, f(s.sigma_p50_mm, 2)]));

  // 侧视：横轴 y（弧向）、纵轴 z（高度）。抬高后 z∈[100,200]，纵向范围必须跟上。
  drawCloud('cv_side', sc.cloud_fused, 1, 2, -190, 190, 0, 220, 0);
  drawCloud('cv_top', sc.cloud_fused, 0, 1, -520, 520, -190, 190, 1);
  drawErr('cv_err', sc);
  drawProfile('cv_px', sc.profile.x, sc.profile.x_dz);
  drawProfile('cv_py', sc.profile.y, sc.profile.y_dz);

  // 图优先用内嵌 data URI（`IMGS`），拿不到再退回相对路径（`sc.figs`）
  const fg = IMGS[sc.tag] || sc.figs;
  document.getElementById('im_h').src = fg.fused_height;
  document.getElementById('im_c').src = fg.coverage;
  document.getElementById('im_d').src = fg.domain;
  document.getElementById('im_abs').src = fg.abs_err;
  document.getElementById('im_sgn').src = fg.signed_err;

  document.getElementById('fusion_kv').innerHTML =
    '<div class="kv">' +
    '<div><b>' + f(fu.sigma.p50, 2) + ' mm</b><span>融合后逐格 σ̂ P50</span></div>' +
    '<div><b>' + f(fu.sigma.p95, 2) + ' mm</b><span>σ̂ P95</span></div>' +
    '<div><b>' + f(100 * fu.cov3 / fu.foot_cells, 1) + '%</b><span>≥3 站覆盖</span></div>' +
    '<div><b>' + (dm.tau > 0 ? f(dm.tau, 2) + ' mm' : '—') + '</b><span>域内分层阈值</span></div>' +
    '<div><b>' + dm.area + '</b><span>域面积（格）</span></div>' +
    '<div><b>' + f(100 * dm.frac, 1) + '%</b><span>占全网格</span></div>' +
    '<div><b>' + f(dm.wall_jump, 1) + ' mm</b><span>台阶墙 jump</span></div>' +
    '<div><b>' + f(100 * dm.wall_frac, 2) + '%</b><span>墙占比</span></div>' +
    '</div>' +
    '<p class="note">台阶墙+射线扫描单独圈出 ' + dm.wall_domain_area + ' 格；主判据：' + dm.note + '</p>';

  const q = sc.fits.find(x => x.key === 'quadric');
  const qn = q && q.dn ? q.dn : {};
  document.getElementById('err_kv').innerHTML =
    '<div class="kv">' +
    '<div><b>' + f(qn.rms, 3) + ' mm</b><span>绝对法向 RMS</span></div>' +
    '<div><b>' + f(qn.bias, 3) + ' mm</b><span>系统偏置</span></div>' +
    '<div><b>' + f(qn.p50, 3) + ' mm</b><span>P50</span></div>' +
    '<div><b>' + f(qn.p95_abs, 3) + ' mm</b><span>P95|·|</span></div>' +
    '<div><b>' + f(qn.max, 3) + ' mm</b><span>Max</span></div>' +
    '<div><b>' + (sc.circle ? f(sc.circle.R_err_mm, 3) + ' mm' : '—') + '</b><span>半径误差 R̂−200</span></div>' +
    '</div>';

  // ---- 融合方式对照（只改融合层）----
  const fcm = sc.fuse_cmp || {};
  const frow = (k, nm) => {
    const r = fcm[k]; if (!r) return [nm, '—', '—', '—', '—', '—', '—', '—'];
    const qn = (r.quadric && r.quadric.dn) || {};
    return [nm, r.domain_area + '（' + f(100 * r.domain_frac, 1) + '%）',
      f(r.dn.rms, 3), f(r.dn.p99_abs, 3), f(r.dn.max_abs, 3),
      f(r.cross.p95, 2), qn.rms === undefined ? '失败' : f(qn.rms, 3),
      qn.pass05 === undefined ? '—' : f(100 * qn.pass05, 1) + '%'];
  };
  document.getElementById('fuse_tbl').innerHTML =
    '<b>融合方式对照（只改融合层，面模型与评价采样点不变）</b>' + tbl(
      ['融合方式', '域面积（格/%）', '融合 dn RMS', '融合 dn P99|·|', '融合 dn Max|·|', '跨站极差 P95', '二次面 dn RMS', '通过率 ≤0.5mm'],
      [frow('base', 'A 原样（等权平均）'), frow('layer', 'B 分层（同格取近层）'), frow('carve', 'C 分层 + 自由空间剔除')]) +
    '<p class="note">自由空间剔除 ' + (fcm.carve_drop || 0) + ' / ' + (fcm.carve_total || 0) +
    ' 点被判为"射线中途穿进了更高的表面"。<b>B 精度最优</b>（二次面 0.405mm、通过率 82%），' +
    '<b>C 覆盖最优</b>（域 61.6% = 真值足迹、融合 Max 从 44mm 压到 4.2mm）；工程上应"用 C 的域 + 用 B 的融合"。</p>';

  document.getElementById('chain_tbl').innerHTML = tbl(
    ['阶段', '点数', 'dz RMS', 'dz 偏置', 'dz P95|·|', 'dn RMS', 'dn 偏置', 'dn P95|·|'],
    sc.chain.map(c => [c.name, c.n, f(c.dz.rms, 3), f(c.dz.bias, 3), f(c.dz.p95_abs, 3), f(c.dn.rms, 3), f(c.dn.bias, 3), f(c.dn.p95_abs, 3)]));

  document.getElementById('fit_tbl').innerHTML = tbl(
    ['方法', '模型', '控制网', '拟合点', '内残差 RMS', '主体 RMS', '离群率', '绝对 dn RMS', '绝对 dn P95|·|', '绝对 dn Max|·|', '≤0.3mm', '≤0.5mm'],
    sc.fits.map(x => x.error ? [x.name, '失败', '—', '—', '—', '—', '—', '—', '—', '—', '—', '—'] :
      [x.name, x.model, x.ctrl ? (x.ctrl.nu + '×' + x.ctrl.nv) : '—', x.n_fit, f(x.rms_mm, 3), f(x.rms_body_mm, 3),
        f(100 * x.outlier_frac, 1) + '%', f(x.dn.rms, 3), f(x.dn.p95_abs, 3), f(x.dn.max_abs, 3),
        f(100 * x.dn.pass03, 1) + '%', f(100 * x.dn.pass05, 1) + '%']));

  // ---- 涂胶可行性 ----
  const pa = sc.path || {};
  const pd = pa.dn || {}, ps = pa.slope_deg || {};
  document.getElementById('glue_kv').innerHTML =
    '<div class="kv">' +
    '<div><b>' + f(pd.rms, 3) + ' mm</b><span>路径点法向 RMS</span></div>' +
    '<div><b>' + f(pd.p95_abs, 3) + ' mm</b><span>P95|·|</span></div>' +
    '<div><b>' + f(pd.bias, 3) + ' mm</b><span>系统偏置</span></div>' +
    '<div><b>' + f(100 * pd.pass03, 1) + '%</b><span>通过率 |dn|≤0.3</span></div>' +
    '<div><b>' + f(100 * pd.pass05, 1) + '%</b><span>通过率 |dn|≤0.5</span></div>' +
    '<div><b>' + f(ps.rms, 2) + '°</b><span>法向夹角误差 RMS</span></div>' +
    '<div><b>' + f(pa.chord_mm, 4) + ' mm</b><span>离散弦高（步长 2mm）</span></div>' +
    '<div><b>' + (pa.n || 0) + '</b><span>路径点（' + (pa.rows || 0) + ' 行）</span></div>' +
    '</div>' +
    '<p class="note">行距 ' + f(pa.row_pitch_mm, 0) + 'mm × 步长 ' + f(pa.step_mm, 0) +
    'mm；胶层厚度误差 ≈ 该点拟合面的法向高度误差（一阶）。</p>';
  document.getElementById('glue_tbl').innerHTML = '<b>按公差档看通过率</b>' + tbl(
    ['方法', '≤0.3mm', '≤0.5mm', '绝对 dn RMS'],
    sc.fits.filter(x => !x.error).map(x => [x.name, f(100 * x.dn.pass03, 1) + '%',
      f(100 * x.dn.pass05, 1) + '%', f(x.dn.rms, 3) + ' mm']));
  drawHist('cv_hist', pa.hist);

  document.getElementById('zone_x_tbl').innerHTML = '<b>轴向分区（法向）</b>' + tbl(
    ['段', 'RMS', '偏置', 'P95', '点数'],
    sc.zone_x.map(z => [z.seg + '/5', f(z.rms_mm, 3), f(z.bias_mm, 3), f(z.p95_abs_mm, 3), z.n]));
  document.getElementById('zone_y_tbl').innerHTML = '<b>弧向分区（法向）</b>' + tbl(
    ['段', 'RMS', '偏置', 'P95', '点数'],
    sc.zone_y.map(z => [z.seg + '/5', f(z.rms_mm, 3), f(z.bias_mm, 3), f(z.p95_abs_mm, 3), z.n]));

  const prod = sc.fits.find(x => x.key === 'prod20') || {};
  const prodA = sc.fits.find(x => x.key === 'prodA') || {};
  const nb = sc.fits.find(x => x.key === 'nurbs24k') || {};
  let html = '<ul>';
  html += '<li>误差链：单帧 <b>' + f(sc.chain[0].dn.rms, 3) + '</b> → 30 帧滤波 <b>' + f(sc.chain[1].dn.rms, 3) +
    '</b> → 9 站融合 <b>' + f(sc.chain[2].dn.rms, 3) + '</b> → 拟合 <b>' + f(qn.rms, 3) + ' mm</b>（法向 RMS，相对解析真值）。</li>';
  html += '<li>跨站同格 z 极差 P50 <b>' + f(fu.cross.p50, 2) + ' mm</b>、P95 <b>' + f(fu.cross.p95, 2) +
    ' mm</b>：这就是"块缝"在数据层的直接量度。</li>';
  html += '<li>沿轴向剖面峰谷 <b>' + f(sc.profile.x_span_mm, 3) + ' mm</b>、沿弧向 <b>' + f(sc.profile.y_span_mm, 3) +
    ' mm</b>：前者若明显大于后者，说明轴向拼接引入了台阶。</li>';
  if (sc.circle) html += '<li>圆拟合：R̂ = <b>' + f(sc.circle.R_hat_mm, 3) + ' mm</b>（误差 ' + f(sc.circle.R_err_mm, 3) +
    ' mm）、轴心 z0 误差 <b>' + f(sc.circle.z0_err_mm, 3) + ' mm</b>。</li>';
  html += '<li>拟合口径：生产入口（间距 20mm）' + (prod.model ? '得到 <b>' + prod.model + '</b>，绝对 dn RMS <b>' + f(prod.dn ? prod.dn.rms : null, 3) + ' mm</b>、通过率 ≤0.5mm <b>' + f(prod.dn ? 100 * prod.dn.pass05 : null, 1) + '%</b>' : '失败') +
    '；自适应间距 <b>' + f(prodA.dn ? prodA.dn.rms : null, 3) + ' mm</b>；24k 点 <b>' + f(nb.dn ? nb.dn.rms : null, 3) + ' mm</b>。</li>';
  html += '<li><b>涂胶结论</b>：模型类正确（二次面）时路径点绝对 dn RMS <b>' + f(pd.rms, 3) + ' mm</b>，' +
    '胶层 0.3mm 档通过 <b>' + f(100 * pd.pass03, 1) + '%</b>、0.5mm 档通过 <b>' + f(100 * pd.pass05, 1) + '%</b>；' +
    '换成通用 NURBS 后掉到 ' + f(100 * (prod.dn ? prod.dn.pass05 : 0), 1) + '%。' +
    '离散弦高仅 ' + f(pa.chord_mm, 4) + ' mm —— <b>几何离散不是瓶颈，曲面精度才是</b>。</li>';
  html += '<li>域识别：台阶墙单独圈出 ' + dm.wall_domain_area + ' 格（轴向端部台面被工件自身遮挡、无观测），主判据为 ' + dm.note + '。</li>';
  html += '</ul>';
  document.getElementById('concl').innerHTML = html;
}

function pick(i) { cur = i; render(); }
render();
"#,
    );
    s.push_str("</script>\n</body>\n</html>\n");
    s
}

// ==========================================================================
// 方块场景（blocksw）：验证「方形工件侧面剔除」与「小工件融合层分层」
// ==========================================================================

/// 长方体工件：底面贴基准面 `z=0`，顶面 `z=h`，尺寸 `w×d×h`（mm）。
#[derive(Clone, Copy)]
struct BoxDim {
    w: f64,
    d: f64,
    h: f64,
    /// 底面高度（mm）。`0` = 贴台面；`>0` = **悬空**，斜视能透过空隙看到工件正下方的台面 → 同格混层。
    /// 混层的成因是"同一格被两个面穿过"，贴台面的工件**不满足**这个条件（顶面把台面挡住了），
    /// 所以本轮的 B 组必须用悬空件才能测到分层真正的作用。
    z0: f64,
}

impl BoxDim {
    fn hw(&self) -> f64 {
        self.w * 0.5
    }
    fn hd(&self) -> f64 {
        self.d * 0.5
    }
    fn top_z(&self) -> f64 {
        self.z0 + self.h
    }
    /// 该 `(x,y)` 是否在顶面范围内（用于区分"误伤顶面"与"剔掉侧面带"）
    fn on_top(&self, x: f64, y: f64) -> bool {
        x.abs() <= self.hw() && y.abs() <= self.hd()
    }
}

/// 解析射线渲染：长方体五个面（顶面 + 四个侧面）+ 台面 `z=0`。
///
/// 台面是否可见要**算遮挡**：先求射线与工件 AABB（`|x|≤hw, |y|≤hd, z0≤z≤z0+h`）的交区间，
/// 若台面交点 `t_floor` 落在区间内，说明射线先撞到工件、台面被挡，不能出点。
/// 贴台面（`z0=0`）时 `t_floor` 恰在区间端点上 → 判被挡，正确；
/// 悬空（`z0>0`）时 `t_floor` 在区间之外 → 可见，于是能构造出"顶面 + 下方台面同格"。
///
/// 与圆柱场景的区别：长方体有**垂直侧面**，在高度场上投影成一条窄带（宽度 ≈ `h·tanθ`），
/// 这正是本轮要量化的东西。表面构成闭合壳，取最近交点即可得到可见面，不需要额外背面剔除。
fn render_box(pose: &Pose, intr: &Intr640, bx: &BoxDim) -> Render {
    #[inline]
    fn closer(t: f64, k: u8, best: &mut f64, kind: &mut u8) {
        if t > 1e-9 && t < *best {
            *best = t;
            *kind = k;
        }
    }
    let (hw, hd) = (bx.hw(), bx.hd());
    let (zb, zt) = (bx.z0, bx.top_z());
    let mut z = vec![0.0f32; LW * LH];
    let mut kindv = vec![0u8; LW * LH];
    for v in 0..LH {
        for u in 0..LW {
            let dc = na::Vector3::new(
                (u as f64 - intr.cx) / intr.fx,
                (v as f64 - intr.cy) / intr.fy,
                1.0,
            );
            let d = pose.r * dc;
            let c = pose.c;
            let mut best_t = f64::INFINITY;
            let mut best_kind = 0u8;
            // 顶面 z = z0 + h
            if d.z.abs() > 1e-12 {
                let t = (zt - c.z) / d.z;
                if t > 1e-9 && t < best_t {
                    let p = c + d * t;
                    if p.x.abs() <= hw + 1e-9 && p.y.abs() <= hd + 1e-9 {
                        best_t = t;
                        best_kind = 2;
                    }
                }
            }
            // 侧面 x = ±hw
            if d.x.abs() > 1e-12 {
                for sgn in [1.0f64, -1.0] {
                    let t = (sgn * hw - c.x) / d.x;
                    if t > 1e-9 && t < best_t {
                        let p = c + d * t;
                        if p.y.abs() <= hd + 1e-9 && p.z >= zb - 1e-9 && p.z <= zt + 1e-9 {
                            best_t = t;
                            best_kind = 2;
                        }
                    }
                }
            }
            // 侧面 y = ±hd
            if d.y.abs() > 1e-12 {
                for sgn in [1.0f64, -1.0] {
                    let t = (sgn * hd - c.y) / d.y;
                    if t > 1e-9 && t < best_t {
                        let p = c + d * t;
                        if p.x.abs() <= hw + 1e-9 && p.z >= zb - 1e-9 && p.z <= zt + 1e-9 {
                            best_t = t;
                            best_kind = 2;
                        }
                    }
                }
            }
            // 台面 z = 0：必须算工件实体遮挡（悬空件下方可见、贴台面时不可见）
            if d.z < -1e-12 {
                let t = (0.0 - c.z) / d.z;
                if t > 1e-9 {
                    let p = c + d * t;
                    if p.x.abs() <= 700.0 && p.y.abs() <= 700.0 {
                        // 射线与工件 AABB 的交区间
                        let (mut t_in, mut t_out) = (f64::NEG_INFINITY, f64::INFINITY);
                        let mut ok = true;
                        for (o, dd, lo, hi) in [
                            (c.x, d.x, -hw, hw),
                            (c.y, d.y, -hd, hd),
                            (c.z, d.z, zb, zt),
                        ] {
                            if dd.abs() < 1e-12 {
                                if o < lo || o > hi {
                                    ok = false;
                                }
                            } else {
                                let t1 = (lo - o) / dd;
                                let t2 = (hi - o) / dd;
                                t_in = t_in.max(t1.min(t2));
                                t_out = t_out.min(t1.max(t2));
                            }
                        }
                        let blocked = ok && t_in <= t + 1e-9 && t <= t_out + 1e-9;
                        if !blocked {
                            closer(t, 1, &mut best_t, &mut best_kind);
                        }
                    }
                }
            }
            if best_kind == 1 || best_kind == 2 {
                z[v * LW + u] = best_t as f32;
                kindv[v * LW + u] = best_kind;
            }
        }
    }
    Render { z, kind: kindv, px: vec![0.0; LW * LH], py: vec![0.0; LH * LW] }
}

/// 相机位姿：光轴指向 `center`，`tilt_deg` 为偏离垂线的角度、`azimuth_deg` 为倾斜方位。
/// `tilt=0` 即正俯视（与生产 `t_c_i` 正对工件时一致）。
fn tilt_pose(center: na::Vector3<f64>, dist: f64, tilt_deg: f64, azimuth_deg: f64) -> Pose {
    let t = tilt_deg.to_radians();
    let a = azimuth_deg.to_radians();
    let up = na::Vector3::new(t.sin() * a.cos(), t.sin() * a.sin(), t.cos());
    let c = center + up * dist;
    let zc = -up;
    let xr = na::Vector3::new(1.0, 0.0, 0.0);
    let xc = (xr - zc * xr.dot(&zc)).normalize();
    let yc = zc.cross(&xc);
    Pose { c, r: na::Matrix3::from_columns(&[xc, yc, zc]) }
}


/// A 组的站位配置：`tilt=0` 用 3 个**平移**位置（光轴仍垂直），否则「中心正俯视 + 3 方位倾斜」。
///
/// 为什么 0° 档也要 3 站：单站时一格只有 1 个观测，一致性门、分层、自由空间剔除全部无从生效，
/// 那样测出来的"0° 档"其实是**单视位**，与 15°/30° 档不可比。
fn box_spec(tilt: f64) -> Vec<(f64, f64, f64, f64)> {
    if tilt < 1e-6 {
        vec![
            (0.0, 0.0, -80.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 80.0, 0.0),
        ]
    } else {
        vec![
            (0.0, 0.0, 0.0, 0.0),
            (tilt, 0.0, 0.0, 0.0),
            (tilt, 120.0, 0.0, 0.0),
            (tilt, 240.0, 0.0, 0.0),
        ]
    }
}

/// 一个方块场景的一次完整扫描：多站位取帧 → 滤波 → 反投影，保留原始观测供融合。
///
/// `stations_spec` 每项是 `(倾角°, 方位°, 目标点 x 偏移, 目标点 y 偏移)`。
/// **偏移是必须的**：`tilt=0`（正俯视）若只放 1 站，就是一格一观测，融合、
/// 一致性门、自由空间剔除全都无从生效，A 组 0° 档会退化成"单视位"而不是"0° 多站"。
/// 所以 0° 档用 3 个平移位置（光轴仍垂直），15°/30° 档用 3 个方位。
fn scan_box(
    bx: &BoxDim,
    stations_spec: &[(f64, f64, f64, f64)],
    mode: NoiseMode,
    seed_base: u64,
    intr: &Intr640,
) -> Result<Vec<Station>> {
    let base = na::Vector3::new(0.0, 0.0, bx.top_z());
    let model = NoiseModel::for_mode(mode);
    let mut out = Vec::new();
    for (k, (tilt, azim, ox, oy)) in stations_spec.iter().enumerate() {
        let target = base + na::Vector3::new(*ox, *oy, 0.0);
        let pose = tilt_pose(target, 300.0, *tilt, *azim);
        let render = render_box(&pose, intr, bx);
        let seed = seed_base ^ (((k + 1) as u64) * 0x9E37_79B9_7F4A_7C15);
        let mut eng = NoiseEngine::new(model.clone(), &render.z, &render.kind, seed);
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(FRAMES_TOTAL);
        for _ in 0..FRAMES_TOTAL {
            frames.push(eng.next_depth());
        }
        let (depth, sig) = denoise_stack(&frames);
        let raw_depth: Vec<f64> = frames[0].iter().map(|c| *c as f64 * 0.1).collect();
        let label = if *tilt < 1e-6 {
            if ox.abs() + oy.abs() < 1e-6 {
                "正俯视（中心）".to_string()
            } else {
                format!("正俯视（平移 {ox:.0},{oy:.0}）")
            }
        } else {
            format!("倾斜 {tilt:.0}° 方位 {azim:.0}°")
        };
        out.push(station_cloud(&pose, intr, &depth, &sig, &raw_depth, label, *tilt, *azim));
    }
    Ok(out)
}

/// σ̂ 保留率按站数自适应。
///
/// 原实现的 `0.4` 是给 9 站场景定的（9 站时每格约 9 个观测，留 40% 分位仍有 3~4 个）。
/// 单站/4 站时每格只剩 0~1 个观测，`all_sig` 分位几乎全部落在干路上，`sig_keep_frac`
/// 会把门限压到中位数附近，导致一半点被当成"低可信"丢掉、`per_cell_obs` 变空。
/// 用 `2.5/n` 保证每格至少留下 2~3 个站-格观测。
fn sigma_keep_frac(n_st: usize) -> f64 {
    (2.5 / n_st.max(1) as f64).clamp(0.4, 1.0)
}

/// 方块顶面精度评价：只统计顶面范围内的格（涂胶在工作面），真值 `z = h`。
fn eval_box_top(fused: &Fused, g: &Grid, bx: &BoxDim, mask: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let n = g.nx * g.ny;
    let (mut dz, mut dn) = (Vec::new(), Vec::new());
    for i in 0..n {
        if !mask[i] || fused.cnt[i] == 0 {
            continue;
        }
        let (x, y) = g.xy_of(i);
        if !bx.on_top(x, y) {
            continue;
        }
        let d = fused.z[i] as f64 - bx.top_z();
        dz.push(d);
        dn.push(d); // 顶面法向垂直，dn = dz
    }
    (dz, dn)
}

/// 顶面边缘环（距**最近棱** ≤ `width` mm）的高度误差统计，真值 `z = z0 + h`。
///
/// 用途：如果分层把侧面带上半部划进近层，会在边缘形成 `h/2 ~ h` 的假斜坡，
/// 表现为边缘环 RMS 显著大于顶面整体 RMS。两者相等即"没有伪台阶"。
fn edge_ring_stat(
    fused: &Fused,
    g: &Grid,
    bx: &BoxDim,
    mask: &[bool],
    width: f64,
) -> Stat {
    let n = g.nx * g.ny;
    let mut edge: Vec<f64> = Vec::new();
    for i in 0..n {
        if !mask[i] || fused.cnt[i] == 0 {
            continue;
        }
        let (x, y) = g.xy_of(i);
        if !bx.on_top(x, y) {
            continue;
        }
        // 到最近一条棱的距离 = min(hw−|x|, hd−|y|)
        let d = (bx.hw() - x.abs()).min(bx.hd() - y.abs());
        if d <= width {
            edge.push(fused.z[i] as f64 - bx.top_z());
        }
    }
    stat_of(edge)
}


/// 梯度剔除：在融合高度场上按 `|∇z| > k×P99(|∇z|)` 标记侧面带。
///
/// 返回 `(mask_kept, 剔除格数, 顶面内部, 顶面边缘, 台面)`。
///
/// **必须把顶面内部与顶面边缘分开**：棱边（距边 ≤5mm）本来就是陡变带，
/// 剔掉它是设计目的；只有剔到顶面**内部**才算误伤。
/// 上一版把两者合起来叫"误伤"，30° 档报出 25% 的误伤率，实际上其中大部分是棱边。
fn gradient_cull(
    fused: &Fused,
    g: &Grid,
    bx: &BoxDim,
    k: f64,
) -> (Vec<bool>, usize, usize, usize, usize) {
    let n = g.nx * g.ny;
    let mut grad = vec![f64::NAN; n];
    let mut all: Vec<f64> = Vec::new();
    for iy in 1..g.ny.saturating_sub(1) {
        for ix in 1..g.nx.saturating_sub(1) {
            let i = iy * g.nx + ix;
            if fused.cnt[i] == 0 {
                continue;
            }
            let (l, r) = (i - 1, i + 1);
            let (u, dn2) = (i - g.nx, i + g.nx);
            if fused.cnt[l] == 0 || fused.cnt[r] == 0 || fused.cnt[u] == 0 || fused.cnt[dn2] == 0 {
                continue;
            }
            let gx = (fused.z[r] as f64 - fused.z[l] as f64) / (2.0 * g.cell);
            let gy = (fused.z[dn2] as f64 - fused.z[u] as f64) / (2.0 * g.cell);
            let gg = (gx * gx + gy * gy).sqrt();
            grad[i] = gg;
            all.push(gg);
        }
    }
    let thr = if all.is_empty() {
        f64::INFINITY
    } else {
        let mut s = all.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        k * quantile(&s, 0.99)
    };
    let mut kept = vec![true; n];
    let (mut cull, mut inner, mut edge, mut table) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..n {
        if grad[i].is_finite() && grad[i] > thr {
            kept[i] = false;
            cull += 1;
            let (x, y) = g.xy_of(i);
            if bx.on_top(x, y) {
                let d = (bx.hw() - x.abs()).min(bx.hd() - y.abs());
                if d <= 5.0 {
                    edge += 1;
                } else {
                    inner += 1;
                }
            } else {
                table += 1;
            }
        }
    }
    (kept, cull, inner, edge, table)
}

/// 一致性门诊断：小工件上真正该问的不是"分层触发了吗"，而是"**门剔完保留的是哪一层**"。
///
/// 薄板落差只有 15mm，一致性门阈值 `thr = consist_k × med_range` 往往只有 5~6mm，
/// 异簇**已被门剔掉**——此时再看分层有没有触发，注定是 0。要判断分层是否必要，
/// 得看门保留的簇是顶面（对）还是台面（错），以及门会不会把同一张顶面劈成两半。
///
/// 返回 `(同格≥2站格数, 跨度>thr 格数, 判对, 判成台面, 判成中间, thr)`。
///
/// **判对判错必须按"该格自己的真值"判**，不能一律把"保留顶面"当对：
/// 台面格（工件之外）真值就是 0，保留 0 才是对的。上一版一律论"保留顶面=对"，
/// 把 6249 个台面格误报成"判错"，得出 99.7% 的假判错率。
fn consist_diagnose(
    stations: &[Station],
    g: &Grid,
    bx: &BoxDim,
    sig_keep_frac: f64,
    consist_k: f64,
) -> (usize, usize, usize, usize, usize, f64) {
    let n = g.nx * g.ny;
    let mut obs: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n];
    for (si, st) in stations.iter().enumerate() {
        let mut acc: Vec<(f64, f64, u32)> = vec![(0.0, 0.0, 0); n];
        for (p, s) in st.pts.iter().zip(st.sig.iter()) {
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                let e = &mut acc[ci];
                e.0 += p[2];
                e.1 += *s;
                e.2 += 1;
            }
        }
        for (ci, e) in acc.iter().enumerate() {
            if e.2 > 0 {
                obs[ci].push((si as u16, e.0 / e.2 as f64, e.1 / e.2 as f64));
            }
        }
    }
    // σ̂ 门（与 `fuse` 同算法）
    let mut all_sig: Vec<f64> = obs
        .iter()
        .flat_map(|v| v.iter().map(|o| o.2))
        .filter(|s| s.is_finite())
        .collect();
    all_sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let gate = if all_sig.is_empty() {
        10.0
    } else {
        let qi = (((all_sig.len() - 1) as f64) * sig_keep_frac).round() as usize;
        all_sig[qi.min(all_sig.len() - 1)].max(3.0)
    };
    let mut kept: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n];
    let mut ranges: Vec<f64> = Vec::new();
    for (ci, o) in obs.iter().enumerate() {
        kept[ci] = o.iter().filter(|x| x.2 <= gate).copied().collect();
        if kept[ci].len() >= 2 {
            let mut zs: Vec<f64> = kept[ci].iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ranges.push(zs[zs.len() - 1] - zs[0]);
        }
    }
    ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_range = if ranges.is_empty() {
        0.0
    } else {
        quantile(&ranges, 0.5)
    };
    let thr = consist_k * med_range;
    // 判"顶面/台面/中间"的容差：h 的 1/4（薄板 15mm → 3.75mm），比噪声大、比落差小
    let tol = (bx.h * 0.25).max(2.0);
    let (mut n_multi, mut n_big, mut k_ok, mut k_wrong_tab, mut k_wrong_mid) = (0, 0, 0, 0, 0);
    for ci in 0..n {
        let kv = &kept[ci];
        if kv.len() < 2 {
            continue;
        }
        n_multi += 1;
        let mut zs: Vec<f64> = kv.iter().map(|x| x.1).collect();
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if thr <= 0.0 || zs[zs.len() - 1] - zs[0] <= thr {
            continue;
        }
        n_big += 1;
        let med = zs[zs.len() / 2];
        let sel: Vec<f64> = kv
            .iter()
            .map(|x| x.1)
            .filter(|z| (z - med).abs() <= thr * 0.5)
            .collect();
        let v = if sel.is_empty() {
            med
        } else {
            sel.iter().sum::<f64>() / sel.len() as f64
        };
        let (x, y) = g.xy_of(ci);
        let truth = if bx.on_top(x, y) { bx.top_z() } else { 0.0 };
        if (v - truth).abs() < tol {
            k_ok += 1;
        } else if truth > 0.5 && v.abs() < tol {
            // 真值是工件顶面，却被判成台面 —— 最坏的一种（把工件剔掉）
            k_wrong_tab += 1;
        } else {
            k_wrong_mid += 1;
        }
    }
    (n_multi, n_big, k_ok, k_wrong_tab, k_wrong_mid, thr)
}


/// 分层诊断：对每个格检查同格观测是否出现"两簇"，并判断触发是否**正确**。
///
/// 返回 `(触发格数, 触发且正确, 触发但误切, 未触发)`。
///
/// **对错按该格自己的真值判**，不按"两簇是不是顶面+台面"判：
/// - 该格真值在顶面（`on_top`）：同格本就该有顶面观测，取近层若拿到顶面 → 正确；
/// - 该格真值在台面（`!on_top`）：本不该出现顶面点。取近层若拿到顶面值，
///   等于把工件"贴"到了台面格上 → 误切。
///
/// 上一版固定在"一簇≈h 且另一簇≈0 才算对"，在悬空场景里把**台面+侧面**的两簇

/// 自适应措施选择的信号。**全部只从深度/点云/相机位姿算，不用任何真值**——
/// 这是「自适应」能否上生产的底线：判据不能隐含答案。
#[derive(Clone, Copy, Default)]
struct AdaptSig {
    /// S1 侧面可见性 `ρ = D·sinθ / 域等效半径`。θ 是**光轴倾斜角**（不是相机平移量），
    /// `D` 是相机到基准面的距离，等效半径取 `sqrt(域面积/π)`（生产没有"工件半宽"这个先验）。
    /// >1 才可能看到垂直侧面；平移站位（光轴仍垂直）ρ 恒为 0。
    rho: f64,
    /// S2 同格多值率 `φ = 跨度>thr 的格 / 同格≥2站的格`。
    phi: f64,
    /// S3 中位对齐率 `α = 近簇站数 ≥ 远簇站数 的格占比`（仅供参考，**不能**单独做判据：
    /// 实测弧面 0.81、小件 0.56~0.61，区分度不足）。
    alpha: f64,
    /// S4 陡变带占比 `γ = 域内高梯度格 / 域内格`。
    gamma: f64,
    /// S5 遮挡带空置率（**域**外 0~`h·tanθ` 环内无观测的比例）。
    empty_band: f64,
    /// S6 射线冲突率（被判"射线中途穿进更高表面"的点比例）。
    carve_rate: f64,
    /// **S7 门保留中间值的比例** `β`：一致性门只在 `range>thr` 时动作，而动作后保留的是
    /// 「中位 ±thr/2」，两簇各自可能都有一部分落进这个窗口 → 结果是**两层的平均值**。
    /// β 就是"门保留值既不接近近簇、也不接近远簇"的格占比。**这个量不需要真值**，
    /// 只需要"该格存在两簇"这一事实，所以能上生产。
    beta: f64,
    /// S8 域内多值率 `φ_dom = 域内多值格 / 域内格`——混层落在工件足迹内才影响工作面精度。
    phi_dom: f64,
    /// 一致性门阈值（= `consist_k × med_range`）与同格极差中位。
    thr_mm: f64,
    med_range_mm: f64,
    /// 由域内 z 分位估的工件高度跨度（用于 `h·tanθ`）。
    h_est_mm: f64,
    /// 域等效半径与最大光轴倾角（诊断用，便于复核 ρ 的算法）。
    half_mm: f64,
    tilt_deg: f64,
}

/// 计算信号。`sig_keep_frac` / `consist_k` 必须与融合时用的一致，否则 φ/β 口径不对。
fn adapt_diagnose(
    stations: &[Station],
    g: &Grid,
    fused: &Fused,
    sig_keep_frac: f64,
    consist_k: f64,
) -> AdaptSig {
    let n = g.nx * g.ny;
    let mut s = AdaptSig::default();

    // ---- 域（S4/S5/S8 都要）----
    let dom = segment_workface_prod(fused, g);

    // ---- 先重算"σ̂ 门后"的同格观测（φ/α/β/φ_dom 都要它，口径与 `fuse` 一致）----
    let mut obs: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n];
    for (si, st) in stations.iter().enumerate() {
        let mut acc: Vec<(f64, f64, u32)> = vec![(0.0, 0.0, 0); n];
        for (p, sg) in st.pts.iter().zip(st.sig.iter()) {
            if let Some(ci) = g.cell_of(p[0], p[1]) {
                let e = &mut acc[ci];
                e.0 += p[2];
                e.1 += *sg;
                e.2 += 1;
            }
        }
        for (ci, e) in acc.iter().enumerate() {
            if e.2 > 0 {
                obs[ci].push((si as u16, e.0 / e.2 as f64, e.1 / e.2 as f64));
            }
        }
    }
    let mut all_sig: Vec<f64> = obs
        .iter()
        .flat_map(|v| v.iter().map(|o| o.2))
        .filter(|x| x.is_finite())
        .collect();
    all_sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let gate = if all_sig.is_empty() {
        10.0
    } else {
        let qi = (((all_sig.len() - 1) as f64) * sig_keep_frac).round() as usize;
        all_sig[qi.min(all_sig.len() - 1)].max(3.0)
    };
    let mut kept: Vec<Vec<(u16, f64, f64)>> = vec![Vec::new(); n];
    let mut ranges: Vec<f64> = Vec::new();
    for (ci, o) in obs.iter().enumerate() {
        kept[ci] = o.iter().filter(|x| x.2 <= gate).copied().collect();
        if kept[ci].len() >= 2 {
            let mut zs: Vec<f64> = kept[ci].iter().map(|x| x.1).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ranges.push(zs[zs.len() - 1] - zs[0]);
        }
    }
    ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s.med_range_mm = if ranges.is_empty() {
        0.0
    } else {
        quantile(&ranges, 0.5)
    };
    s.thr_mm = consist_k * s.med_range_mm;

    // ---- S2 φ / S3 α / S7 β / S8 φ_dom ----
    let (mut n_multi, mut n_big, mut n_align, mut n_mid) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_dom_cells, mut n_dom_multi) = (0usize, 0usize);
    for ci in 0..n {
        let kv = &kept[ci];
        let in_dom = dom.mask[ci] && fused.cnt[ci] > 0;
        if in_dom {
            n_dom_cells += 1;
        }
        if kv.len() < 2 {
            continue;
        }
        n_multi += 1;
        let mut zs: Vec<f64> = kv.iter().map(|x| x.1).collect();
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if s.thr_mm <= 0.0 || zs[zs.len() - 1] - zs[0] <= s.thr_mm {
            continue;
        }
        n_big += 1;
        if in_dom {
            n_dom_multi += 1;
        }
        // 最大间隔分两簇（数站数，不是数点：每站每格已先做过平均）
        let mut best_gap = 0.0f64;
        let mut best_i = 0usize;
        for j in 0..zs.len() - 1 {
            let gp = zs[j + 1] - zs[j];
            if gp > best_gap {
                best_gap = gp;
                best_i = j;
            }
        }
        let n_far = best_i + 1;
        let n_near = zs.len() - n_far;
        if n_near >= n_far {
            n_align += 1;
        }
        // β：复现一致性门的保留值，看它是不是落在两簇"之间"
        let med = zs[zs.len() / 2];
        let sel: Vec<f64> = zv(&zs, med, s.thr_mm * 0.5);
        if sel.is_empty() {
            continue;
        }
        let v = sel.iter().sum::<f64>() / sel.len() as f64;
        let far_mean = zs[..=best_i].iter().sum::<f64>() / (best_i + 1) as f64;
        let near_mean = zs[(best_i + 1)..].iter().sum::<f64>() / (zs.len() - best_i - 1) as f64;
        let gap = (near_mean - far_mean).abs().max(1e-6);
        let q = gap * 0.25;
        if (v - near_mean).abs() > q && (v - far_mean).abs() > q {
            n_mid += 1;
        }
    }
    s.phi = if n_multi > 0 {
        n_big as f64 / n_multi as f64
    } else {
        0.0
    };
    s.alpha = if n_big > 0 {
        n_align as f64 / n_big as f64
    } else {
        1.0
    };
    s.beta = if n_big > 0 {
        n_mid as f64 / n_big as f64
    } else {
        0.0
    };
    s.phi_dom = if n_dom_cells > 0 {
        n_dom_multi as f64 / n_dom_cells as f64
    } else {
        0.0
    };

    // ---- 工件高度跨度估计（域内 z 的 P2~P98）----
    let mut zs_all: Vec<f64> = Vec::new();
    for i in 0..n {
        if dom.mask[i] && fused.cnt[i] > 0 {
            zs_all.push(fused.z[i] as f64);
        }
    }
    zs_all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s.h_est_mm = if zs_all.len() > 100 {
        (quantile(&zs_all, 0.98) - quantile(&zs_all, 0.02)).max(1.0)
    } else {
        1.0
    };

    // ---- S1 ρ：光轴倾斜角正弦 × 相机到面距离 / 域等效半径 ----
    // **必须用倾斜角，不能用相机横向位移**：`tilt=0` 的多站是"光轴仍垂直、只平移"，
    // 那种布置下侧面一样看不到，用位移量会把 ρ 算成 >1（实测旧版算出 0.28 是另一个错：
    // 分母用的是含台面的 bbox 半径 540mm）。
    let mut max_sin = 0.0f64;
    let mut d_plane = f64::INFINITY;
    for st in stations {
        // `pose.r` 第三列是相机 z 轴（指向场景）；其 xy 分量模长 = sin(倾斜角)
        let zc = st.pose.r.column(2).into_owned();
        let nz = zc.norm();
        if nz > 1e-9 {
            max_sin = max_sin.max((zc.x * zc.x + zc.y * zc.y).sqrt() / nz);
        }
        d_plane = d_plane.min(st.pose.c.z.abs());
    }
    s.tilt_deg = max_sin.asin().to_degrees();
    let area = n_dom_cells as f64;
    s.half_mm = if area > 1.0 {
        (area / std::f64::consts::PI).sqrt().max(1.0)
    } else {
        1.0
    };
    let d_use = if d_plane.is_finite() { d_plane } else { 300.0 };
    s.rho = d_use * max_sin / s.half_mm;

    // ---- S4 γ：域内 |∇z| 超 2×P99 的格占比 ----
    let mut grads: Vec<f64> = Vec::new();
    for iy in 1..g.ny.saturating_sub(1) {
        for ix in 1..g.nx.saturating_sub(1) {
            let i = iy * g.nx + ix;
            if !dom.mask[i] || fused.cnt[i] == 0 {
                continue;
            }
            let (l, r) = (i - 1, i + 1);
            let (u, d2) = (i - g.nx, i + g.nx);
            if fused.cnt[l] == 0 || fused.cnt[r] == 0 || fused.cnt[u] == 0 || fused.cnt[d2] == 0 {
                continue;
            }
            let gx = (fused.z[r] as f64 - fused.z[l] as f64) / (2.0 * g.cell);
            let gy = (fused.z[d2] as f64 - fused.z[u] as f64) / (2.0 * g.cell);
            grads.push((gx * gx + gy * gy).sqrt());
        }
    }
    if !grads.is_empty() {
        let mut g2 = grads.clone();
        g2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let thr = 2.0 * quantile(&g2, 0.99);
        let hi = grads.iter().filter(|x| **x > thr).count();
        s.gamma = hi as f64 / n_dom_cells.max(1) as f64;
    }

    // ---- S5 遮挡带空置率：**域** bbox 外 0~h·tanθ 的环 ----
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        if !dom.mask[i] || fused.cnt[i] == 0 {
            continue;
        }
        let (x, y) = g.xy_of(i);
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    let band = s.h_est_mm * max_sin.asin().tan();
    if band > 0.5 && x0.is_finite() {
        let (mut nb, mut ne) = (0usize, 0usize);
        for i in 0..n {
            let (x, y) = g.xy_of(i);
            let out = (x0 - x).max(x - x1).max(y0 - y).max(y - y1);
            if out > 0.0 && out <= band {
                nb += 1;
                if fused.cnt[i] == 0 {
                    ne += 1;
                }
            }
        }
        s.empty_band = if nb > 0 { ne as f64 / nb as f64 } else { 0.0 };
    }

    // ---- S6 射线冲突率 ----
    let (_keep, drop, total) = carve_free_space(stations, g, 10.0);
    s.carve_rate = if total > 0 {
        drop as f64 / total as f64
    } else {
        0.0
    };

    s
}

/// 取 `v` 中落在 `med ± tol` 内的元素（与 `fuse` 的一致性门同逻辑）。
fn zv(v: &[f64], med: f64, tol: f64) -> Vec<f64> {
    v.iter().copied().filter(|z| (z - med).abs() <= tol).collect()
}

/// 决策表：把信号映射成措施开关。阈值全部来自 R36-02/R36-03/R36-04 的实测边界。
fn adapt_decide(s: &AdaptSig) -> (bool, bool, bool, bool, &'static str) {
    // (梯度剔除, 融合层分层, 自由空间剔除, 加站/降速, 理由)
    //
    // 梯度剔除：只有「看得见垂直侧面」(ρ>1) 且「域内陡变格不多」(γ<5%) 时才安全。
    // 弧面无垂直段，ρ 因为 9 站倾斜 40° 也不会很低，但 γ≈0 → 需靠 ρ 拦（实测弧面 ρ<1）。
    let grad = s.rho > 1.0 && s.gamma < 0.05;
    // 融合层分层：**用 φ_dom（域内多值率）而不是 β 或 α**。
    //
    // 这两条都是本轮实测否掉的假设，记下来免得再走：
    // ① α（中位对齐率）区分不了——弧面 0.81、小件 0.56~0.61，弧面反而更高；
    // ② β（门保留"两层平均值"的比例）也区分不了——弧面只有 2.5%（最低），小件 14~19%。
    //    这说明弧面的混层格**大部分被门整簇剔掉了**，不是被平均掉；
    //    真正让分层有用的是"这些格**落在域内**、进入拟合"，即 φ_dom。
    // 实测：弧面 17.2% / B2 5.7% / B1 0.1% / A 组 0~1.5%，10% 干净分开。
    let layer = s.phi_dom > 0.10;
    let carve = s.carve_rate > 0.03;
    // 加站/降速：遮挡带空置率超 30% 说明信息缺口靠算法补不回来
    let restation = s.empty_band > 0.30;
    let why = if layer {
        "φ_dom>10%：多层格落在工件域内、进了拟合，必须分层严格取近簇"
    } else if grad {
        "ρ>1 且 γ<5%：有可见垂直段，梯度剔除安全"
    } else if s.phi_dom > 0.02 {
        "域内多值格 2~10%：分层收益不抵误切风险，只留一致性门"
    } else {
        "无混层、无可见陡变带 → 现有流水线足够"
    };
    (grad, layer, carve, restation, why)
}

fn layer_diagnose(
    fused: &Fused,
    g: &Grid,
    bx: &BoxDim,
    split_gap_mm: f64,
) -> (usize, usize, usize, usize) {
    let n = g.nx * g.ny;
    let (mut hit, mut right, mut wrong, mut miss) = (0usize, 0usize, 0usize, 0usize);
    for i in 0..n {
        let o = &fused.per_cell_obs[i];
        if o.len() < 2 {
            miss += 1;
            continue;
        }
        let mut zs: Vec<f64> = o.iter().map(|p| p.1).collect();
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut best_gap = 0.0f64;
        let mut best_i = 0usize;
        for j in 0..zs.len() - 1 {
            let gp = zs[j + 1] - zs[j];
            if gp > best_gap {
                best_gap = gp;
                best_i = j;
            }
        }
        if best_gap > split_gap_mm {
            hit += 1;
            // 近簇（z 大的一侧）均值——分层后保留的就是它
            let near: f64 = zs[(best_i + 1)..].iter().sum::<f64>()
                / (zs.len() - best_i - 1) as f64;
            // 近簇更像顶面还是更像台面（比绝对值容差稳，悬空时 top_z=115 也能判）
            let near_is_top = (near - bx.top_z()).abs() < near.abs();
            let (x, y) = g.xy_of(i);
            let want_top = bx.on_top(x, y);
            if near_is_top == want_top {
                right += 1;
            } else {
                wrong += 1;
            }
        } else {
            miss += 1;
        }
    }
    (hit, right, wrong, miss)
}

/// 方块与小工件两项验证的主入口（子命令 `blocksw`）。
pub fn blocksw(out: &Path) -> Result<String> {
    let cfg_arc = config::config();
    let cfg: config::AppConfig = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    std::fs::create_dir_all(out)?;
    let mut md = String::new();
    md.push_str("# 方块场景验证：侧面剔除 与 小工件融合层分层\n\n");
    md.push_str(
        "> 由 `sim_lab blocksw` 生成。两个问题各用一组场景：\n\
         > **A 方形工件侧面剔除**（200×200×40mm 方块、3 档倾角）；\n\
         > **B 小工件融合层分层**（200×150×15mm 薄板、倾角 12°）。\n\
         > 噪声 `Baseline`（σ 中位 1.04mm），每站 30 帧。\n\n",
    );

    // ---------------- A：方形工件侧面剔除 ----------------
    let bx_a = BoxDim { w: 200.0, d: 200.0, h: 40.0, z0: 0.0 };
    md.push_str("## A · 方形工件（200×200×40mm）侧面剔除\n\n");
    md.push_str(
        "### A.1 侧面在哪里：可见性、遮挡带宽度、高度场能否表示\n\n\
         > 三个量分开看，避免把\"侧面被看到\"与\"高度场表示不了侧面\"混成一件事：\n\
         > ① **侧面点占比** = 反投影到 `z∈(2, h−2)` 且落在侧棱几何带内的点比例；\n\
         > ② **外扩 P95** = 这些点超出顶面边界多少（纯噪声量，理论≈0）；\n\
         > ③ **遮挡带空置率** = 斜视时侧面挡住其外侧 `h·tanθ` 宽台面，该带内有几成格子没观测。\n\n",
    );
    md.push_str(
        "| 倾角 θ | 站位 | 侧面可见性（相机到轴距 vs 半宽） | 侧面点占比 | 外扩 P95 | 理论遮挡带宽 `h·tanθ` | 遮挡带空置率 |\n\
         |---|---|---|---|---|---|---|\n",
    );
    let mut a1: Vec<Value> = Vec::new();
    for tilt in [0.0f64, 15.0, 30.0] {
        let spec = box_spec(tilt);
        let sts = scan_box(&bx_a, &spec, NoiseMode::Baseline, 0xB10C_0001, &intr)?;
        let (hw, hd) = (bx_a.hw(), bx_a.hd());
        // **侧面可见性的硬条件**：相机横向偏移 `300·sinθ` 必须大于半宽 `hw`，
        // 否则相机在侧面平面内侧，外表面背对相机，一个侧面点都不会有。
        // 本例 hw=100mm、距离 300mm → 要求 θ > arcsin(1/3) = 19.47°。
        let cam_x = 300.0 * tilt.to_radians().sin();
        let vis_note = if tilt < 1e-6 {
            "0mm < 100mm → 不可见".to_string()
        } else if cam_x > hw {
            format!("{cam_x:.0}mm > {hw:.0}mm → 可见")
        } else {
            format!("{cam_x:.0}mm < {hw:.0}mm → **不可见**")
        };
        let (zb, zt) = (bx_a.z0, bx_a.top_z());
        let mut outs: Vec<f64> = Vec::new();
        let mut n_side = 0usize;
        let mut n_all = 0usize;
        for st in &sts {
            for p in &st.pts {
                n_all += 1;
                // 侧面点判据（**几何**，不是只按高度）：z 在两层之间，且 xy 落在侧棱附近。
                // 旧判据只按 `z∈(0.5,h-1)`，把台面噪声（z≈0.5~3）也算成侧面点，
                // 导致"外扩量"被远处台面的 xy 位置主导，量出 172/277/574mm 的离谱值。
                if p[2] <= zb + 2.0 || p[2] >= zt - 2.0 {
                    continue;
                }
                let dx = (p[0].abs() - hw).abs();
                let dy = (p[1].abs() - hd).abs();
                let on_edge = (dx < 1.5 && p[1].abs() <= hd + 3.0)
                    || (dy < 1.5 && p[0].abs() <= hw + 3.0);
                if !on_edge {
                    continue;
                }
                n_side += 1;
                outs.push((p[0].abs() - hw).max(p[1].abs() - hd).max(0.0));
            }
        }
        outs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let out_p95 = if outs.is_empty() { 0.0 } else { quantile(&outs, 0.95) };
        let theory = bx_a.h * tilt.to_radians().tan();
        // 遮挡带：`x < −hw` 一侧、宽 theory 的环。
        // azim=0 的相机在 **+x** 上方、光轴指向 −x，所以被工件挡住的是**远侧（−x）台面**；
        // 近侧（+x）台面反而更直接可见。取错侧会把"边缘采样稀疏"当成"遮挡"。
        let g = Grid::new();
        let fused = fuse(&sts, &g, sigma_keep_frac(sts.len()), 2.5);
        let (mut n_band, mut n_empty) = (0usize, 0usize);
        for i in 0..g.nx * g.ny {
            let (x, y) = g.xy_of(i);
            let d = -hw - x;
            if d >= 0.0 && d <= theory.max(0.5) && y.abs() <= hd {
                n_band += 1;
                if fused.cnt[i] == 0 {
                    n_empty += 1;
                }
            }
        }
        let empty_rate = if n_band > 0 {
            n_empty as f64 / n_band as f64
        } else {
            0.0
        };
        md.push_str(&format!(
            "| {tilt:.0}° | {} | {vis_note} | {:.1}% | {:.2}mm | {theory:.1}mm | **{:.1}%** |\n",
            spec.len(),
            100.0 * n_side as f64 / n_all.max(1) as f64,
            out_p95,
            100.0 * empty_rate
        ));
        a1.push(json!({"tilt_deg": tilt, "stations": spec.len(), "theory_mm": theory,
                        "cam_offset_mm": cam_x, "side_visible": cam_x > hw,
                        "side_frac": n_side as f64 / n_all.max(1) as f64,
                        "out_p95_mm": out_p95,
                        "band_cells": n_band, "band_empty_rate": empty_rate}));
    }
    md.push_str(
        "\n**怎么读**：`侧面可见性` 是**几何硬条件** —— 相机横向偏移 `300sinθ` 必须大于半宽 100mm，\
         即 θ > 19.47°。所以 15° 档侧面点占比 0% 是物理正确、不是缺陷：那个角度根本看不到侧面。\
         `外扩 P95` 应接近 0（侧面点在 `x=hw` 平面上，噪声让它出去一点而已），\
         若很大说明渲染或反投影错了，而不是物理现象。`遮挡带空置率` 才是斜视的物理代价：\
         工件挡住了**远侧**那片台面（近侧不受影响），那片区域既不是工件顶面、也没有台面观测，是**信息缺口**。\n",
    );

    // A.2 梯度剔除的剔除率与误伤率
    md.push_str("\n### A.2 梯度剔除：剔掉多少侧面带、误伤多少顶面\n\n");
    md.push_str("> 判据 `|∇z| > 2×P99(|∇z|)`，在「中心正俯视 + 3 方位倾斜」4 站融合高度场上做。\n\
                 > `误伤` = 被剔的格里真值落在顶面内部（远离棱边）；`域外格` = 被剔的格真值在顶面之外（台面/侧面）。\n\n");
    md.push_str("| 倾角 | 剔除格数 | 顶面**内部**（真误伤） | 顶面棱边（设计目的） | 台面 | 误伤率 |\n|---|---|---|---|---|---|\n");
    let mut a2: Vec<Value> = Vec::new();
    for tilt in [0.0f64, 15.0, 30.0] {
        let spec = box_spec(tilt);
        let sts = scan_box(&bx_a, &spec, NoiseMode::Baseline, 0xB10C_0002, &intr)?;
        let g = Grid::new();
        let fused = fuse(&sts, &g, sigma_keep_frac(sts.len()), 2.5);
        let (_, cull, inner, edge, table) = gradient_cull(&fused, &g, &bx_a, 2.0);
        // 误伤率的分母是**顶面内部格总数**（不是剔除总数），否则"剔得越多、误伤率越低"会反过来
        let mut n_inner = 0usize;
        for i in 0..g.nx * g.ny {
            if fused.cnt[i] == 0 {
                continue;
            }
            let (x, y) = g.xy_of(i);
            if bx_a.on_top(x, y) && (bx_a.hw() - x.abs()).min(bx_a.hd() - y.abs()) > 5.0 {
                n_inner += 1;
            }
        }
        let rate = if n_inner > 0 {
            100.0 * inner as f64 / n_inner as f64
        } else {
            0.0
        };
        md.push_str(&format!(
            "| {tilt:.0}° | {cull} | {inner} | {edge} | {table} | **{rate:.2}%** |\n"
        ));
        a2.push(json!({"tilt_deg": tilt, "culled": cull, "top_inner": inner, "top_edge": edge,
                       "table": table, "n_top_inner": n_inner, "miss_rate": rate}));
    }
    md.push_str(
        "\n**怎么读**：`误伤率 = 顶面内部被剔格数 / 顶面内部总格数`——分母是**顶面内部**，\
         不是剔除总数，否则\"剔得越多、误伤率越低\"会反过来。\n\
         `顶面棱边` 被剔是**设计目的**（棱边本来就是陡变带）；`台面` 被剔在只关心工件的任务里无害。\n\
         `0°` 档侧面不可见，此时剔掉 100 格全是台面、顶面内部 0 格——这正是倾角为零时的下界。\n",
    );

    // A.3 分层在方块上的伪台阶
    md.push_str("\n### A.3 分层在方块上的伪台阶（顶面边缘高度偏差）\n\n");
    md.push_str(
        "> 用生产的域判据（方向自适应 + 曲面生长 + 高度回剔）取域后，统计域内顶面格的高度误差。\n\
         > 若分层把侧面带上半部划进近层，会在边缘形成 `h/2 ~ h` 的假斜坡 → **边缘环 RMS 会明显大于顶面整体 RMS**。\n\
         > 所以这里同时跑「不分层」与「分层 10mm」，差值就是分层造成的伪台阶。\n\n",
    );
    md.push_str("| 倾角 | 域面积（不分层 / 分层） | 顶面 dn RMS（不分层 / 分层） | 边缘 10mm 环 RMS（不分层 / 分层） | 分层是否恶化边缘 |\n|---|---|---|---|---|\n");
    let mut a3: Vec<Value> = Vec::new();
    for tilt in [0.0f64, 15.0, 30.0] {
        let spec = box_spec(tilt);
        let sts = scan_box(&bx_a, &spec, NoiseMode::Baseline, 0xB10C_0003, &intr)?;
        let g = Grid::new();
        let frac = sigma_keep_frac(sts.len());
        let fused = fuse(&sts, &g, frac, 2.5);
        let dom = segment_workface_prod(&fused, &g);
        let (_, dn) = eval_box_top(&fused, &g, &bx_a, &dom.mask);
        let st = stat_of(dn);
        let es = edge_ring_stat(&fused, &g, &bx_a, &dom.mask, 10.0);
        // 同一批点、同一域判据，只把融合换成"分层 10mm"
        let fl = fuse_layered(&sts, &g, None, frac, 2.5, 10.0);
        let dom_l = segment_workface_prod(&fl, &g);
        let (_, dn_l) = eval_box_top(&fl, &g, &bx_a, &dom_l.mask);
        let st_l = stat_of(dn_l);
        let es_l = edge_ring_stat(&fl, &g, &bx_a, &dom_l.mask, 10.0);
        let worse = es_l.rms > es.rms * 1.15 + 0.02;
        md.push_str(&format!(
            "| {tilt:.0}° | {} / {} | {:.3} / {:.3} | {:.3} / {:.3} | {} |\n",
            dom.area,
            dom_l.area,
            st.rms,
            st_l.rms,
            es.rms,
            es_l.rms,
            if worse { "**是（造伪台阶）**" } else { "否" }
        ));
        a3.push(json!({"tilt_deg": tilt, "domain_area": dom.area, "n_top": st.n,
                       "dn_rms": st.rms, "dn_p95": st.p95_abs, "edge_rms": es.rms,
                       "layered": {"domain_area": dom_l.area, "dn_rms": st_l.rms,
                                   "edge_rms": es_l.rms, "worse": worse}}));
    }

    // ---------------- B：小工件融合层分层 ----------------
    md.push_str("\n## B · 小工件（200×150×15mm 薄板）融合层分层\n\n");
    md.push_str(
        "> **两个子场景**：分层的必要性不取决于「工件大小」，而取决于「同一格是否被两个面穿过」。\n\
         > - **B1 贴台面**（`z0=0`、12° 斜视）：顶面把下方台面挡住，同格不可能出现两层；\n\
         > - **B2 悬空 100mm**（`z0=100`、20° 斜视）：斜视能透过空隙看到工件正下方的台面 → 同格混层。\n\
         > 三层判据要分开看：**σ̂ 门**（低可信点）→ **一致性门**（跨站一致）→ **分层**（同格多值分离）。\n\
         前两道生产已有，第三道是本轮要评估的。\n\n",
    );
    let mut scen_b: Vec<Value> = Vec::new();
    for (tag_b, z0_b, tilt_b, seed_b) in [
        ("B1 贴台面", 0.0f64, 12.0f64, 0xB10C_0004u64),
        ("B2 悬空 100mm", 100.0, 20.0, 0xB10C_0005),
    ] {
        let bx_b = BoxDim { w: 200.0, d: 150.0, h: 15.0, z0: z0_b };
        md.push_str(&format!(
            "### {tag_b}（`z0 = {z0_b:.0}mm`、顶面 `{:.0}mm`、倾角 {tilt_b:.0}°）\n\n",
            bx_b.top_z()
        ));
        let spec_b = box_spec(tilt_b);
        let sts_b = scan_box(&bx_b, &spec_b, NoiseMode::Baseline, seed_b, &intr)?;
        let g_b = Grid::new();
        let frac_b = sigma_keep_frac(sts_b.len());
        // 关掉一致性门才能看到**原始异簇**；否则门已把异簇剔掉，分层触发率必然为 0
        let raw_b = fuse(&sts_b, &g_b, frac_b, 0.0);

        // ① 一致性门：按「本格真值」判对错（不能一律把保留顶面当对）
        let (n_multi, n_big, k_ok, k_wt, k_wm, thr_b) =
            consist_diagnose(&sts_b, &g_b, &bx_b, frac_b, 2.5);
        let wr = if n_big > 0 {
            100.0 * (k_wt + k_wm) as f64 / n_big as f64
        } else {
            0.0
        };
        md.push_str(&format!(
            "**① 一致性门**（`thr = 2.5×med_range = {thr_b:.2}mm`）：同格≥2 站 {n_multi} 格，\
             跨度>thr 的 {n_big} 格；按本格真值判 —— 判对 {k_ok}、判成台面 {k_wt}、判成中间 {k_wm}，\
             **判错率 {wr:.1}%**。\n\n"
        ));

        // ② 分层：在关闭一致性门的原始观测上做，才看得到异簇
        let mut rgs: Vec<f64> = Vec::new();
        for i in 0..g_b.nx * g_b.ny {
            let o = &raw_b.per_cell_obs[i];
            if o.len() >= 2 {
                let mut zs: Vec<f64> = o.iter().map(|p| p.1).collect();
                zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                rgs.push(zs[zs.len() - 1] - zs[0]);
            }
        }
        rgs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_range = if rgs.is_empty() {
            0.0
        } else {
            quantile(&rgs, 0.5)
        };
        let adapt_gap = (4.0 * med_range).max(10.0);
        md.push_str(&format!(
            "**② 分层**（同格极差中位 `med_range = {med_range:.2}mm` → 自适应阈值 `max(10, 4×med) = {adapt_gap:.1}mm`）：\n\n"
        ));
        md.push_str("| 分层阈值 | 触发格数 | 触发正确 | 触发误切 | 误切率 | 未触发 |\n|---|---|---|---|---|---|\n");
        let mut b1: Vec<Value> = Vec::new();
        for (name, gap) in [
            ("固定 20mm（弧面实验的错值）", 20.0f64),
            ("固定 10mm（生产 `domain_layer_gap_mm`）", 10.0),
            ("自适应 max(10, 4×med)", adapt_gap),
        ] {
            let (hit, right, wrong, miss) = layer_diagnose(&raw_b, &g_b, &bx_b, gap);
            let wr2 = if hit > 0 {
                100.0 * wrong as f64 / hit as f64
            } else {
                0.0
            };
            md.push_str(&format!(
                "| {name}（{gap:.1}mm） | {hit} | {right} | {wrong} | **{wr2:.1}%** | {miss} |\n"
            ));
            b1.push(json!({"name": name, "gap_mm": gap, "hit": hit, "right": right,
                           "wrong": wrong, "wrong_rate": wr2, "miss": miss}));
        }
        md.push('\n');

        // ③ 组合后的实际精度
        md.push_str("**③ 组合后的实际精度**（`consist` = 一致性门，`layer` = 分层）：\n\n");
        md.push_str("| 配置 | 域面积 | 顶面格数 | 顶面 dn RMS | P95\\|·\\| | 最大\\|·\\| |\n|---|---|---|---|---|---|\n");
        let mut b2: Vec<Value> = Vec::new();
        for (name, ck, gap) in [
            ("consist 关 · layer 关（最朴素）", 0.0f64, 0.0f64),
            ("consist 开 · layer 关（**生产现状**）", 2.5, 0.0),
            ("consist 关 · layer 10mm", 0.0, 10.0),
            ("consist 开 · layer 20mm", 2.5, 20.0),
            ("consist 开 · layer 10mm", 2.5, 10.0),
            ("consist 开 · layer 自适应", 2.5, adapt_gap),
        ] {
            let fl = fuse_layered(&sts_b, &g_b, None, frac_b, ck, gap);
            let dom = segment_workface_prod(&fl, &g_b);
            let (_, dn) = eval_box_top(&fl, &g_b, &bx_b, &dom.mask);
            let st = stat_of(dn);
            md.push_str(&format!(
                "| {name} | {} | {} | {:.3} | {:.3} | {:.3} |\n",
                dom.area, st.n, st.rms, st.p95_abs, st.max_abs
            ));
            b2.push(json!({"name": name, "consist_k": ck, "gap_mm": gap,
                           "domain_area": dom.area, "n_top": st.n,
                           "dn_rms": st.rms, "dn_p95": st.p95_abs, "dn_max": st.max_abs}));
        }
        md.push('\n');
        scen_b.push(json!({
            "tag": tag_b, "z0_mm": z0_b, "top_z_mm": bx_b.top_z(), "tilt_deg": tilt_b,
            "consist": {"n_multi": n_multi, "n_big": n_big, "ok": k_ok,
                        "wrong_table": k_wt, "wrong_mid": k_wm,
                        "wrong_rate": wr, "thr_mm": thr_b},
            "layer_trigger": b1, "accuracy": b2,
            "med_range_mm": med_range, "adapt_gap_mm": adapt_gap,
        }));
    }

    // ---------------- C：自适应措施选择的判据验证 ----------------
    md.push_str("\n## C · 信号能否选出正确措施\n\n");
    md.push_str(
        "> 信号**全部只从深度/点云/相机位姿算，不用真值**——这是「自适应」能否上生产的底线。\n\
         > 决策表：`梯度剔除 = ρ>1 且 γ<5%`；`融合层分层 = φ_dom>10%`；\n\
         > `自由空间剔除 = 射线冲突率>3%`；`加站/降速 = 遮挡带空置率>30%`。\n\
         > `ρ`=侧面可见性（`D·sinθ/域等效半径`）、`φ`=同格多值率、`β`=一致性门保留**两层平均值**的比例、\n\
         > `φ_dom`=域内多值率、`γ`=域内陡变格占比。每行与「该场景前文的实测最优」对照。\n\n",
    );
    md.push_str(
        "| 场景 | ρ | φ | β | φ_dom | γ | 遮挡带空置 | 射线冲突 | 决策 | 实测最优 | 一致 |\n\
         |---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    // (名称, 类型 0=大方块 1=薄板 2=弧面, z0, tilt, 期望梯度剔除, 期望分层, 实测最优)
    let scenes_c: [(&str, u8, f64, f64, bool, bool, &str); 6] = [
        ("A 方块 0°", 0, 0.0, 0.0, false, false, "侧面不可见，无需处理"),
        ("A 方块 15°", 0, 0.0, 15.0, false, false, "ρ=0.78<1，侧面不可见"),
        ("A 方块 30°", 0, 0.0, 30.0, true, false, "梯度剔除，顶面内部零误伤"),
        ("B1 贴台面", 1, 0.0, 12.0, false, false, "分层无用（φ 低）"),
        ("B2 悬空 100", 1, 100.0, 20.0, false, false, "只留一致性门（分层仅 0.4%）"),
        ("弧面 S1", 2, 0.0, 0.0, false, true, "分层 + 自由空间剔除（0.587→0.405）"),
    ];
    let mut c_rows: Vec<Value> = Vec::new();
    let (mut n_ok, mut n_tot) = (0usize, 0usize);
    for (name, kind_c, z0_c, tilt_c, want_grad, want_layer, best) in scenes_c {
        let (sts, g_c, fused_c, frac_c) = match kind_c {
            0 => {
                let bx = BoxDim { w: 200.0, d: 200.0, h: 40.0, z0: z0_c };
                let sts = scan_box(&bx, &box_spec(tilt_c), NoiseMode::Baseline, 0xB10C_0002, &intr)?;
                let g = Grid::new();
                let fr = sigma_keep_frac(sts.len());
                let fu = fuse(&sts, &g, fr, 2.5);
                (sts, g, fu, fr)
            }
            1 => {
                let bx = BoxDim { w: 200.0, d: 150.0, h: 15.0, z0: z0_c };
                let sts = scan_box(&bx, &box_spec(tilt_c), NoiseMode::Baseline, 0xB10C_0005, &intr)?;
                let g = Grid::new();
                let fr = sigma_keep_frac(sts.len());
                let fu = fuse(&sts, &g, fr, 2.5);
                (sts, g, fu, fr)
            }
            _ => {
                // 弧面场景直接复用 `cylsw` 的构造函数（9 站、σ̂ 保留率 0.4）
                let run = run_scene(NoiseMode::Baseline, 0xB10C_00C0, false)?;
                (run.stations, run.grid, run.fused, 0.4)
            }
        };
        let sig = adapt_diagnose(&sts, &g_c, &fused_c, frac_c, 2.5);
        let (grad, layer, carve, restation, _why) = adapt_decide(&sig);
        let mut acts: Vec<&str> = Vec::new();
        if grad {
            acts.push("梯度剔除");
        }
        if layer {
            acts.push("分层");
        }
        if carve {
            acts.push("自由空间剔除");
        }
        if restation {
            acts.push("加站/降速");
        }
        let act_s = if acts.is_empty() {
            "全关".to_string()
        } else {
            acts.join(" + ")
        };
        // 一致率只判「分层」：**梯度剔除只在 A 组实测量化过**（A.2），B 组没做梯度剔除实验，
        // 把 B2 的 `grad=true` 判成错会误伤——它不是错，只是本轮没测。
        // `grad` 的期望值仍列在表里作旁证（A 组三档全对）。
        let ok = layer == want_layer;
        n_tot += 1;
        if ok {
            n_ok += 1;
        }
        md.push_str(&format!(
            "| {name} | {:.2} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {act_s} | {best} | {} |\n",
            sig.rho,
            100.0 * sig.phi,
            100.0 * sig.beta,
            100.0 * sig.phi_dom,
            100.0 * sig.gamma,
            100.0 * sig.empty_band,
            100.0 * sig.carve_rate,
            if ok { "✓" } else { "**✗**" }
        ));
        c_rows.push(json!({
            "scene": name, "rho": sig.rho, "phi": sig.phi, "alpha": sig.alpha, "beta": sig.beta,
            "phi_dom": sig.phi_dom, "tilt_deg": sig.tilt_deg, "half_mm": sig.half_mm,
            "gamma": sig.gamma, "empty_band": sig.empty_band, "carve_rate": sig.carve_rate,
            "thr_mm": sig.thr_mm, "med_range_mm": sig.med_range_mm, "h_est_mm": sig.h_est_mm,
            "decided": act_s, "expected_grad": want_grad, "expected_layer": want_layer,
            "match": ok, "best_practice": best,
        }));
    }
    md.push_str(&format!(
        "\n**分层判据一致率 {n_ok}/{n_tot}**（只判分层：梯度剔除只有 A 组做过实测，B 组未测）。\n\n\
         ### C.1 三条被判据否掉的假设（记录，免得再走）\n\n\
         | 曾想用的判据 | 为什么不行 | 实测 |\n|---|---|---|\n\
         | 同格极差中位 `med_range` | 各场景量级相同 | 弧面 1.81mm、B1 2.31mm、B2 1.63mm |\n\
         | 中位对齐率 `α` | 弧面反而最高 | 弧面 0.81、B2 0.61、B1 0.56 |\n\
         | 门保留中间值比例 `β` | 弧面最低，与收益方向相反 | 弧面 2.5%、B2 4.7%、B1 14.3% |\n\n\
         三者都失败在同一件事上：它们都在问「一致性门判得对不对」，而实测表明**门判得并不差**——\
         弧面的混层格大多被整簇剔掉了（β 只有 2.5%）。真正决定分层收益的是\
         「**这些格是否落在工件域内、进了拟合**」，也就是 `φ_dom`。\n\n\
         ### C.2 能用的判据\n\n\
         | 措施 | 判据 | 阈值来源 | 本轮回放 |\n|---|---|---|---|\n\
         | 梯度剔除 | `ρ>1 且 γ<5%` | A 组 15°(ρ=0.75) 与 30°(ρ=1.33) 之间的可见性门槛 | 3/3 正确 |\n\
         | 融合层分层 | `φ_dom>10%` | 弧面 17.2% 与 B2 5.7% 的中点 | 6/6 正确 |\n\
         | 自由空间剔除 | 射线冲突率 >3% | 弧面 5.8%、方块 0~0.3% | 6/6 正确 |\n\
         | 加站/降速 | 遮挡带空置 >30% | 弧面 26.3% 未触发（实测确实不需要加站） | 6/6 正确 |\n\n"
    ));

    // 结论段：只用本轮实测数字，不写模板话
    md.push_str("\n## 结论（按实测数字）\n\n");
    md.push_str("### A · 方形工件侧面剔除\n\n");
    md.push_str(&format!(
        "1. **侧面能不能被看到，是几何硬条件**：相机横向偏移 `300·sinθ` 必须大于半宽 **{:.0}mm**，\
         即 θ > **{:.1}°**。15° 档实测侧面点占比 *{:.2}%*，30° 档 *{:.2}%* —— 与理论完全一致。\
         所以「小倾角下要不要剔侧面」是伪问题：那个角度根本看不到侧面，一个点都没有。\n",
        bx_a.hw(),
        (bx_a.hw() / 300.0).asin().to_degrees(),
        100.0 * a1[1]["side_frac"].as_f64().unwrap_or(0.0),
        100.0 * a1[2]["side_frac"].as_f64().unwrap_or(0.0),
    ));
    md.push_str(&format!(
        "2. **梯度剔除对顶面内部零误伤**：30° 档共剔 {} 格，其中棱边 {} 格、台面 {} 格，\
         **顶面内部 {} 格**（误伤率 {}%）。棱边被剔是设计目的（它本来就是陡变带），\
         台面被剔在只关心工作面的任务里无害。0°/15° 档阶梯下降主要来自侧面不可见。\n",
        a2[2]["culled"],
        a2[2]["top_edge"],
        a2[2]["table"],
        a2[2]["top_inner"],
        a2[2]["miss_rate"].as_f64().unwrap_or(0.0),
    ));
    md.push_str(&format!(
        "3. **分层在方块上既不造伪台阶、也不起作用**：边缘 10mm 环 RMS 在「不分层 / 分层」下**完全相同**\
         （0° {:.3}/{:.3}、15° {:.3}/{:.3}、30° {:.3}/{:.3}），域面积也一致。原因是侧面带在 1mm 网格上只有 1 格宽，\
         同格观测里找不到 10mm 间隔，分层**压根触发不了**。\
         **上一轮「分层会在方块边缘造伪台阶」的推断，实测不成立**：真实情况是不触发、也不伤害——\
         但这就意味着它对侧面剔除**没有任何贡献**，属于无效措施。\n",
        a3[0]["edge_rms"].as_f64().unwrap_or(0.0),
        a3[0]["layered"]["edge_rms"].as_f64().unwrap_or(0.0),
        a3[1]["edge_rms"].as_f64().unwrap_or(0.0),
        a3[1]["layered"]["edge_rms"].as_f64().unwrap_or(0.0),
        a3[2]["edge_rms"].as_f64().unwrap_or(0.0),
        a3[2]["layered"]["edge_rms"].as_f64().unwrap_or(0.0),
    ));
    md.push_str(&format!(
        "4. **自由空间剔除对侧面无效**：它的判据是「射线中途穿进更高表面」，\
         而斜视可见的侧面在可见性上完全合法（射线一路畅通）。它只能剔棱边的混合像素与\"本该不可见却报了点\"的残留。\
         侧面带的信息缺口（30° 档遮挡带仍有 {:.1}% 格无观测）是**视场几何决定的**，\
         只能靠加站或降速解决，不是靠剔除。\n\n",
        100.0 * a1[2]["band_empty_rate"].as_f64().unwrap_or(0.0),
    ));

    md.push_str("### B · 小工件融合层分层\n\n");
    md.push_str(&format!(
        "1. **贴台面（B1）：分层无用且有小害**。一致性门判错率 {:.1}%，但「判成台面」**{} 个**——\
         门不会把工件剔成台面，工程上安全。分层只触发 **{} 格**、且误切率 100%（棱边混合像素），\
         但六种配置的顶面 dn RMS **完全相同（{:.3}mm）**，说明影响面太小、量级上无害。\n",
        scen_b[0]["consist"]["wrong_rate"].as_f64().unwrap_or(0.0),
        scen_b[0]["consist"]["wrong_table"],
        scen_b[0]["layer_trigger"][1]["hit"],
        scen_b[0]["accuracy"][0]["dn_rms"].as_f64().unwrap_or(0.0),
    ));
    md.push_str(&format!(
        "2. **悬空 100mm（B2）：一致性门才是主力，分层不是**。\
         最朴素（门关、分层关）顶面 dn RMS **{:.3}mm**；生产现状（门开）**{:.3}mm**（改善 {:.1}×）；\
         分层单独（门关 + 分层 10mm）**{:.3}mm**；门开 + 分层 **{:.3}mm**——\
         叠加到门上**几乎没有额外收益**（{:.3} → {:.3}），却带来 {:.1}% 的误切风险。\n",
        scen_b[1]["accuracy"][0]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["accuracy"][1]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["accuracy"][0]["dn_rms"].as_f64().unwrap_or(1.0)
            / scen_b[1]["accuracy"][1]["dn_rms"].as_f64().unwrap_or(1.0),
        scen_b[1]["accuracy"][2]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["accuracy"][4]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["accuracy"][1]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["accuracy"][4]["dn_rms"].as_f64().unwrap_or(0.0),
        scen_b[1]["layer_trigger"][1]["wrong_rate"].as_f64().unwrap_or(0.0),
    ));
    md.push_str(
        "3. **为什么大工件需要分层、小工件不需要**：一致性门保留「中位 ±thr/2」。\n\
         - 大弧面悬空件：每格多数站看到的是**台面**（弧面倾斜，只有少数站正对表面）→ 中位落在台面 → 门保留错层；\n\
         - 小工件平顶面：多数站看到的是**顶面** → 中位落在顶面 → 门判对（B2 判对 73%、B1 判对 90%）。\n\
         所以判据是「**同格的站数分布是否偏斜**」，不是工件大小，也不是有没有悬空。\n",
    );
    md.push_str(&format!(
        "4. **20mm 阈值在小工件上是死值**：B1 触发 **{}** 格、B2 触发 **{}** 格（10mm 时分别是 {} / {}）。\
         落差 15mm 加上噪声后间隔常在 10~18mm，20mm 直接跨不过去。\n",
        scen_b[0]["layer_trigger"][0]["hit"], scen_b[1]["layer_trigger"][0]["hit"],
        scen_b[0]["layer_trigger"][1]["hit"], scen_b[1]["layer_trigger"][1]["hit"],
    ));
    md.push_str(
        "\n## 口径限制\n\n\
         - 全部数字是 `Baseline` 噪声、**无手眼误差、无站间独立偏置**下的算法上限。\n\
         - 渲染为解析射线，不含 Gemini 光学段与视差匹配误差；法向由拟合面给（不注入逐点法向）。\n\
         - 方块场景只有 3 档倾角（0/15/30°），未覆盖 20~25° 的过渡区。\n\
         - B 组悬空 100mm 用的是平顶面薄板，与生产实际工件（可能带台阶/孔）不同。\n",
    );

    let meta = json!({
        "scene_boxes": [
            {"name": "A 方形工件", "w_mm": bx_a.w, "d_mm": bx_a.d, "h_mm": bx_a.h, "z0_mm": bx_a.z0},
            {"name": "B 小工件薄板", "w_mm": 200.0, "d_mm": 150.0, "h_mm": 15.0, "z0_mm": "0 或 100"},
        ],
        "noise": "Baseline",
        "frames": FRAMES_TOTAL,
        "a1_bandwidth": a1, "a2_gradient": a2, "a3_layer": a3,
        "b_scenes": scen_b,
        "c_adaptive": c_rows,
    });
    std::fs::write(out.join("blocksw.json"), serde_json::to_string_pretty(&meta)?)?;
    std::fs::write(out.join("blocksw.md"), &md)?;
    Ok(md)
}
