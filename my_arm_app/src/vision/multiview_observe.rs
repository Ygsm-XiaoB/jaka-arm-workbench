//! 多视位观察入口（手动 / 自动，9 个视位）。
//!
//! 每个视位调用生产 `depth_cloud_from_camera` 取一轮 3×5 帧并完成时域滤波、域提取与反投影，
//! 输出该视位的逐像素质量摘要与拟合结果；最后把各视位点云合并再拟合一次（第一版融合为
//! 点云并集，硬剔除/加权等融合策略在后续阶段接入）。
//!
//! **自动流程的视位表是球面视位**（初始位姿 + 绕工件中心四方向 10°/20° 倾斜，见 [`orbital_targets`]）：
//! 融合要的是"同一工件从不同方向看"，所以位姿必须绕工件转、且始终对着它。
//! 早先用的是手眼标定的关节增量表（J1~J5 各几度），那套位姿只是把相机原地晃了晃——
//! 末端平移几十毫米、观察方向几乎不变，融合拿不到新的视角。
//!
//! **球心取第一视位点云的域中心**，不是"初始光轴与基准面的交点"：初始位姿一偏，
//! 后者就落在工件外面，绕它倾斜只会把后续视位全甩到背景上（融合失败的根因）。
//! 每个视位采完做**一致性检查**（中位中心 / 包围盒跨度），但**只提示、不拒绝**：
//! 视位点云由深度按各自位姿反投影，xy 是物理坐标，不依赖各视位中心相近，照样进融合。
//!
//! **识别不在这里做**：取点云阶段只出裸点云（不跑 3.3 的特征检测、不挖洞），
//! 融合出**新面**之后才用第一视位的缓存帧识别一次，再按新面重投影成工作点——
//! 融合前没有面，那时的任何 `(u,v)` 都是按旧面投的，视位一变就成片丢弃（日志里
//! "因面域外丢弃 197 个"就是这么来的）。

use anyhow::{Context, Result};
use crate::config::AppConfig;
use crate::execution;
use crate::vision::auto_calib;
use crate::vision::surface_scan::{self, DepthScan};
use crate::kernel::surface::Surface;
use nalgebra as na;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// 多视位观察的视位数：初始位姿（中心正对）+ 环形 8 个视位（每 45°）。
pub const VIEW_COUNT: usize = 9;

/// 环形视位数与倾角（度）：绕工件中心均布，每 45° 一个，倾角 15°。
///
/// 旧布局是"四方向 × 10°/20°"（上下左右各两档），相邻视位光轴夹角 90°、对角没有视位：
/// 200803 离线实测多视位格只占 58%、三视位格 0.2%、同格跨视位极差 P50 5.12mm。
/// 环形均布把相邻夹角降到 45°、补齐对角；15° 是 `σ ∝ 1/cos²θ` 的折中
/// （cos²15° = 0.93，斜视损失 7%；旧 20° 档是 0.88、25° 档 0.82 且 IK 有解率下降）。
const ORBITAL_RING_COUNT: usize = 8;
const ORBITAL_TILT_DEG: f64 = 15.0;

/// 多视位一致性门限：各视位点云的中位中心与第一视位之差（mm，b 系）。
///
/// 同一工件 ~150mm 宽、视距 ~300mm，正常视位之间的中心差只来自"可见部分随视角变化"，
/// 在十几毫米内；看错对象（背景/桌面）时是几十到几百毫米。25mm 取在两者之间。
const CONSIST_CENTROID_MM: f64 = 25.0;
/// 包围盒（5%~95% 分位）各轴跨度之比的上限：超过 2 倍或小于 1/2 视为不是同一块工件。
const CONSIST_BBOX_RATIO: f64 = 2.0;

/// 单视位/融合后的输出摘要（不依赖真值，生产只输出这些可观测指标）。
#[derive(Clone, Debug)]
pub struct ViewSummary {
    pub index: usize,
    pub label: String,
    pub points: usize,
    pub sigma_p50_mm: f32,
    pub sigma_p90_mm: f32,
    pub flyer_pct: f32,
    pub valid_pct: f32,
    pub fit_path: String,
    pub fit_n: usize,
    pub fit_rms_mm: f64,
    pub fit_body_mm: f64,
    pub fit_outlier_pct: f64,
}

fn pct(vals: &mut [f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = (((vals.len() - 1) as f64) * q).round() as usize;
    vals[i.min(vals.len() - 1)]
}

/// 从一个已完成的 `DepthScan` 提取可观测质量摘要与独立拟合结果。
pub fn summarize(view: &DepthScan, index: usize, label: &str) -> ViewSummary {
    let q = &view.quality;
    let n = q.sigma_mm.len();
    let mut sig_all: Vec<f32> = Vec::new();
    let mut sig_pos: Vec<f32> = Vec::new();
    let mut fly_sum = 0.0f64;
    let mut n_pos = 0usize;
    for i in 0..n {
        if q.z_filtered_mm[i] > 0.0 {
            n_pos += 1;
            fly_sum += q.flyer_frac[i] as f64;
            sig_pos.push(q.sigma_mm[i]);
            if q.sigma_mm[i] > 0.0 {
                sig_all.push(q.sigma_mm[i]);
            }
        }
    }
    let _ = sig_all;
    let mut fit_path = String::from("未拟合");
    let mut fit_n = 0usize;
    let mut fit_rms = 0.0f64;
    let mut fit_body = 0.0f64;
    let mut fit_outlier = 0.0f64;
    // 识别链统一在 `p` 系：点云已是 p 系，参数域取单位位姿
    if let Ok(s) = surface_scan::from_points(
        &view.points,
        surface_scan::IDENTITY_POSE7,
        "r34_multi",
        "r34_multi",
        "depth",
    ) {
        if let Some(p) = s.patches.first() {
            fit_path = if p.nurbs.is_some() { "全局NURBS".into() } else { "二次隐式".into() };
            fit_n = p.fit.n;
            fit_rms = p.fit.rms_mm;
            fit_body = p.fit.rms_body_mm;
            fit_outlier = p.fit.outlier_frac * 100.0;
        }
    }
    ViewSummary {
        index,
        label: label.to_string(),
        points: view.points.len(),
        sigma_p50_mm: pct(&mut sig_pos.clone(), 0.5),
        sigma_p90_mm: pct(&mut sig_pos.clone(), 0.9),
        flyer_pct: if n_pos > 0 { (100.0 * fly_sum / n_pos as f64) as f32 } else { 0.0 },
        valid_pct: if n > 0 { 100.0 * n_pos as f32 / n as f32 } else { 0.0 },
        fit_path,
        fit_n,
        fit_rms_mm: fit_rms,
        fit_body_mm: fit_body,
        fit_outlier_pct: fit_outlier,
    }
}

/// 多视位融合（第一版生产策略）：基准面 1mm 网格上按覆盖率目标自适应选 σ̂ 门限 → 硬剔除
/// → 过门限点等权网格平均 → 再交生产 `from_points`。不使用逆方差加权（实验表明硬剔除后等权更优）。
///
/// 返回（融合点云 b系米, 拟合面, 诊断 JSON 文本）。
/// 融合前低可信点 σ̂ 门限的**离线覆盖值**（mm）。NaN（初始）= 未设，此时读配置
/// `vision.camera.depth.fuse_sigma_gate_mm`（默认 10.0，0 = 关闭）；
/// `set_fuse_sigma_gate_mm` 设过（含显式设 0）就优先用覆盖值。
static FUSE_SIGMA_GATE_OVERRIDE_MM: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x7FF8_0000_0000_0000);

/// 设置融合前低可信点 σ̂ 门限的离线覆盖值（mm；0 = 显式关闭）。不影响配置默认值。
///
/// 目前**没有调用点**（配置项 `vision.camera.depth.fuse_sigma_gate_mm` 是默认来源，
/// 见 `config::vision` 的说明）；留着这个入口是为了让"离线覆盖"这条路在需要时可用。
#[allow(dead_code)]
pub(crate) fn set_fuse_sigma_gate_mm(v: f64) {
    FUSE_SIGMA_GATE_OVERRIDE_MM.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

fn fuse_sigma_gate_override_mm() -> Option<f64> {
    let v = f64::from_bits(FUSE_SIGMA_GATE_OVERRIDE_MM.load(std::sync::atomic::Ordering::Relaxed));
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// 多视位融合（无诊断版）。**当前无调用点**：生产与离线都走 [`fuse_views_diag`]，
/// 它多返回一段可打印的诊断；这里保留是因为诊断版是它的薄包装。
#[allow(dead_code)]
pub(crate) fn fuse_views(views: &[DepthScan], t_b_p: [f64; 7]) -> Result<(Vec<na::Vector3<f64>>, Surface)> {
    let (pts, s, _diag) = fuse_views_diag(views, t_b_p)?;
    Ok((pts, s))
}

/// 同 `fuse_views`，另返回可打印的融合诊断（门限 τ、覆盖率、保留率、占用格数）。
/// **外推稳定性 S5**（mm）：面在参数域边界外推 5mm 时的 z 变化量，四边取最大。
///
/// 用控制网边界差分近似（不采样求值）：`S5 = max(|Δz_ctrl| / |Δxy_ctrl|) × 5mm`。
/// 离线实测（`_lam_proxy`，200803/201210/纸盒）：λ=0 时 S5 = 20.9 / 16.3 / 25.6mm，
/// λ≥3 时 0.6~3.2mm；200803 有真值：λ=0 的 3D RMS 5.797mm、λ=3 的 3.525mm。
/// 因此 `S5 > 8mm` 可作为"外推失控"的在线判据（写进 diag，超阈值打印告警）。
pub(crate) fn extrap_stability_mm(s: &Surface) -> f64 {
    let Some(p0) = s.patches.first() else { return 0.0 };
    let Some(nb) = p0.nurbs.as_ref() else { return 0.0 };
    let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
    let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
    if nu < 2 || nv < 2 || nb.ctrl.len() < nu * nv {
        return 0.0;
    }
    let z = |i: usize, j: usize| nb.ctrl[j * nu + i][2];
    let x = |i: usize, j: usize| nb.ctrl[j * nu + i][0];
    let y = |i: usize, j: usize| nb.ctrl[j * nu + i][1];
    let mut s5: f64 = 0.0;
    for i in 0..nu - 1 {
        let dz = ((z(i + 1, 0) - z(i, 0)).powi(2) + (z(i + 1, nv - 1) - z(i, nv - 1)).powi(2)).sqrt();
        let dxy = ((x(i + 1, 0) - x(i, 0)).powi(2) + (y(i + 1, 0) - y(i, 0)).powi(2)).sqrt();
        if dxy > 1e-9 {
            s5 = s5.max(dz / dxy * 5.0);
        }
    }
    for j in 0..nv - 1 {
        let dz = ((z(0, j + 1) - z(0, j)).powi(2) + (z(nu - 1, j + 1) - z(nu - 1, j)).powi(2)).sqrt();
        let dxy = ((x(0, j + 1) - x(0, j)).powi(2) + (y(0, j + 1) - y(0, j)).powi(2)).sqrt();
        if dxy > 1e-9 {
            s5 = s5.max(dz / dxy * 5.0);
        }
    }
    s5
}

/// **同格多值分离**：一格被两个面穿过时，只保留**离相机近**的那一簇。
///
/// # 为什么必须放在一致性门**之前**
///
/// 一致性门动作时保留的是「中位 ± thr/2」。若放在门之后，异簇早已被剔掉，分层等于没做；
/// 更糟的是**中位本身可能落在台面一侧**（该格多数视位看到背景时），那时门保留的正是错的那层。
/// R36-02 实测踩过这个坑：先门后分层，分层从未触发。
///
/// # 判据
///
/// 观测按 z 排序，找**最大相邻间隔**；`间隔 > gap` 就认为该格被两个面穿过，保留 `z` 大的一簇。
/// `gap` 由调用方给（`max(10mm, 4×格内极差中位)`），**不用固定 20mm**——小工件落差只有
/// 12.7~18.7mm，20mm 直接跨不过去（R36-03 实测触发 0 格）。
///
/// # 两道保护（缺一不可）
///
/// 1. 近簇至少 2 个视位：防止单站飞点被当成一个面；
/// 2. 近簇站数占比 ≥ `min_keep`：等价于域内分层的 `domain_layer_min_keep`。格内没有空间邻接，
///    用不了"交界是否落在台阶墙上"那道门，只能靠占比兜底。
fn split_near_cluster(
    obs: &[(usize, [f64; 3])],
    gap_m: f64,
    min_keep: f64,
) -> Vec<(usize, [f64; 3])> {
    if obs.len() < 2 || !(gap_m > 0.0) {
        return obs.to_vec();
    }
    let mut idx: Vec<usize> = (0..obs.len()).collect();
    idx.sort_by(|&a, &b| obs[a].1[2].partial_cmp(&obs[b].1[2]).unwrap_or(std::cmp::Ordering::Equal));
    let mut best_gap = 0.0f64;
    let mut best_i = 0usize;
    for j in 0..idx.len() - 1 {
        let gp = obs[idx[j + 1]].1[2] - obs[idx[j]].1[2];
        if gp > best_gap {
            best_gap = gp;
            best_i = j;
        }
    }
    if best_gap <= gap_m {
        return obs.to_vec();
    }
    let near: Vec<(usize, [f64; 3])> = idx[(best_i + 1)..].iter().map(|&i| obs[i]).collect();
    let far_n = best_i + 1;
    // 保护 1 + 2
    if near.len() < 2 || (near.len() as f64) < min_keep * (near.len() + far_n) as f64 {
        return obs.to_vec();
    }
    near
}

/// **融合后取域**（P3）：在 `p` 系 1mm 网格上从"最高的一片"生长出工件主体，剔除台面/背景。
///
/// # 为什么不用台阶墙
///
/// 工件抬高或悬空后，四周台面会被工件**自身遮挡**：R36-02 实测 `x>±500` 处融合高度图上
/// 一个观测都没有（`(515,0)/(530,0)/(545,0)` 三格计数为 0）。台阶墙落在无观测区，
/// 四方向射线取交必然只剩一条 56mm 窄带（行带 146057 格 vs 列带 374571 格）。
///
/// # 为什么是"曲面连续性生长"
///
/// 高度分层（Otsu 一分二）在**连续曲面**上会切在曲面中部：R36-02 实测 Otsu 切在 124mm，
/// 把真实曲面 `z∈[100,124]` 削掉了。生长法只要求相邻格 `|Δz| ≤ tol`，曲面再陡也是连续的，
/// 而工件与台面之间有真实的 100mm 落差 → 生长不会越界。
///
/// # 三道门
///
/// 1. 种子 = 带内最高 3% 的格（工件一定比背景更靠近相机，这是本链路一直在用的物理先验）；
/// 2. 8 邻域 `|Δz| ≤ tol` **且** 相对种子 `|z − 种子| ≤ tol_rel`（见下）；
/// 3. 取最大连通域后，把 `z < P2 − 10mm` 的格回剔（被生长顺带吃进来的背景填充）。
///
/// # 为什么必须有第 2 道的「相对种子」约束（串联爬升）
///
/// 只用逐格相邻差挡不住**串联爬升**：真实深度图的台阶过渡带被飞点与 D2C 摊到 5~20 像素，
/// 一个 28mm 的真落差落在 3~4 个 1mm 格上，每格只有 7~9mm，全都 ≤ `tol`（实测 9.6mm），
/// 于是 BFS 一格格爬到台面上。201210 实测：主体 xy 从工件真实的 **224×216mm** 涨到
/// **540×380mm**、z 从 34.4~39.2mm 涨到 6.6~38.2mm——台面被整块吃进来，
/// 而因为台面又平又大，拟合 rms 反而从 0.667mm「降」到 0.714mm 区间，是**假改善**。
///
/// `tol_rel = max(12mm, 6×格内极差中位)`：真实数据 `med_range` 2.4mm → 14.6mm，
/// 两批工件（z 跨度 4.7 / 21.7mm）都保得住，台面（低 28mm）被挡在外面。
///
/// 返回与 `pts` 等长的保留标志。
fn segment_fused_domain(
    pts: &[na::Vector3<f64>],
    cell_m: f64,
    tol_m: f64,
    tol_rel_m: f64,
) -> Vec<bool> {
    let n = pts.len();
    let mut keep = vec![true; n];
    if n < 64 {
        return keep;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in pts {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let cell = cell_m.max(1e-4);
    let nx = (((x1 - x0) / cell).ceil() as usize + 1).min(4000);
    let ny = (((y1 - y0) / cell).ceil() as usize + 1).min(4000);
    if nx < 3 || ny < 3 || nx * ny > 16_000_000 {
        return keep;
    }
    // 每格 z 均值与计数
    let mut zs = vec![0.0f64; nx * ny];
    let mut cnt = vec![0u32; nx * ny];
    let mut idx_of = vec![usize::MAX; n];
    for (i, p) in pts.iter().enumerate() {
        let ix = (((p.x - x0) / cell) as isize).clamp(0, nx as isize - 1) as usize;
        let iy = (((p.y - y0) / cell) as isize).clamp(0, ny as isize - 1) as usize;
        let c = iy * nx + ix;
        zs[c] += p.z;
        cnt[c] += 1;
        if idx_of[i] == usize::MAX {
            idx_of[i] = c;
        }
    }
    for c in 0..nx * ny {
        if cnt[c] > 0 {
            zs[c] /= cnt[c] as f64;
        }
    }
    // 种子：有效格 z 的最高 3%
    let mut v: Vec<f64> = (0..nx * ny).filter(|&c| cnt[c] > 0).map(|c| zs[c]).collect();
    if v.len() < 32 {
        return keep;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    let seed_thr = q(0.97);
    let z_low = q(0.02) - 0.010;
    // 生长（8 邻域，BFS）
    let mut vis = vec![false; nx * ny];
    let mut best: Vec<usize> = Vec::new();
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for c in 0..nx * ny {
        if cnt[c] == 0 || vis[c] || zs[c] < seed_thr {
            continue;
        }
        vis[c] = true;
        queue.clear();
        queue.push_back(c);
        let mut comp: Vec<usize> = Vec::new();
        while let Some(k) = queue.pop_front() {
            comp.push(k);
            let (ix, iy) = (k % nx, k / nx);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (jx, jy) = (ix as i32 + dx, iy as i32 + dy);
                    if jx < 0 || jy < 0 || jx >= nx as i32 || jy >= ny as i32 {
                        continue;
                    }
                    let j = jy as usize * nx + jx as usize;
                    if vis[j] || cnt[j] == 0 {
                        continue;
                    }
                    if (zs[j] - zs[k]).abs() > tol_m {
                        continue;
                    }
                    // 相对种子的绝对约束：防串联爬升（见头注释）
                    if (zs[j] - seed_thr).abs() > tol_rel_m {
                        continue;
                    }
                    vis[j] = true;
                    queue.push_back(j);
                }
            }
        }
        if comp.len() > best.len() {
            best = comp;
        }
    }
    if best.is_empty() {
        return keep;
    }
    let mut in_dom = vec![false; nx * ny];
    for &c in &best {
        in_dom[c] = true;
    }
    for i in 0..n {
        let c = idx_of[i];
        keep[i] = c != usize::MAX && in_dom[c] && pts[i].z >= z_low;
    }
    // ---- 硬证据：主体的 z 分布与 xy 尺寸 ----
    //
    // 只看"主体格数/百分比"分不清这批点到底是**工件**还是**整块台面**——台面又平又大，
    // 拟合它的 rms 反而更小（201210 实测：全开 rms 0.802 vs 全关 0.667，但全开的域面积是 4.3 倍）。
    // 所以必须把 z 的 P2/P50/P98 与 xy 尺寸一起打出来：工件有真实高度差（本例 38~45mm），
    // 台面只有噪声起伏（<2mm）。
    let mut zb: Vec<f64> = best.iter().map(|&c| zs[c]).collect();
    zb.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let qb = |p: f64| zb[((zb.len() - 1) as f64 * p).round() as usize];
    let (mut ix0, mut ix1, mut iy0, mut iy1) = (usize::MAX, 0usize, usize::MAX, 0usize);
    for &c in &best {
        let (ix, iy) = (c % nx, c / nx);
        ix0 = ix0.min(ix);
        ix1 = ix1.max(ix);
        iy0 = iy0.min(iy);
        iy1 = iy1.max(iy);
    }
    println!(
        "[多视位] 融合后取域：网格 {nx}×{ny}（cell {:.2}mm）、tol 相邻 {:.1}mm / 相对种子 {:.1}mm、\
         种子 z≥{:.1}mm、主体 {} 格（{:.1}% 有效格）",
        cell * 1000.0,
        tol_m * 1000.0,
        tol_rel_m * 1000.0,
        seed_thr * 1000.0,
        best.len(),
        100.0 * best.len() as f64 / v.len().max(1) as f64
    );
    println!(
        "[多视位] 融合后取域·主体几何：z P2/P50/P98 = {:.1}/{:.1}/{:.1}mm（跨度 {:.1}mm）、\
         xy {}×{}mm、面积约 {} mm²、有效格总 z 跨度 {:.1}mm",
        qb(0.02) * 1000.0,
        qb(0.50) * 1000.0,
        qb(0.98) * 1000.0,
        (qb(0.98) - qb(0.02)) * 1000.0,
        ix1.saturating_sub(ix0) + 1,
        iy1.saturating_sub(iy0) + 1,
        best.len(),
        (q(0.98) - q(0.02)) * 1000.0
    );
    keep
}

/// **自由空间剔除**：站 A 看到点 P ⇒ A→P 射线全程为空。
///
/// 若某格的代表观测在射线上被**更高表面**挡住（`z_grid > z_ray + margin`），说明这条观测
/// 与"更近处有实体"矛盾。典型场景：斜视透过**悬空工件下方的缝隙**看到台面——台面格的射线
/// 必须穿过工件，而工件格的高度更高，于是台面格被判不可信。
///
/// **为什么只在格级做**：逐点做是 `点数×视位×步数`（本例 176 万 × 9 × 300 ≈ 47 亿次），
/// 产线等不起。格级只做 `格数×步数`（34 万 × 300 ≈ 1 亿次），一次约 0.3 秒；
/// 格内各视位共用同一空间位置，遮挡关系相同，精度损失很小。
///
/// 返回 `(剔除后的 by_cell, 剔掉的观测数, 总观测数)`。
#[allow(clippy::type_complexity)]
fn carve_free_space_views(
    by_cell: &HashMap<usize, Vec<(usize, [f64; 3])>>,
    nx: usize,
    ny: usize,
    cell_m: f64,
    cam_p: &[(f64, f64, f64)],
    margin_m: f64,
) -> (HashMap<usize, Vec<(usize, [f64; 3])>>, usize, usize) {
    let n_cells = nx * ny;
    if n_cells == 0 || cam_p.is_empty() {
        return (by_cell.clone(), 0, 0);
    }
    // 每格取最高 z 作"该格表面高度"（近层代表）
    let mut z_grid = vec![f64::NAN; n_cells];
    let mut total = 0usize;
    for (&c, obs) in by_cell.iter() {
        if c >= n_cells {
            continue;
        }
        total += obs.len();
        let mut zmax = f64::NEG_INFINITY;
        for o in obs {
            if o.1[2] > zmax {
                zmax = o.1[2];
            }
        }
        z_grid[c] = zmax;
    }
    let cell_m = cell_m.max(1e-4);
    let mut out: HashMap<usize, Vec<(usize, [f64; 3])>> = HashMap::with_capacity(by_cell.len());
    let mut dropped = 0usize;
    for (&c, obs) in by_cell.iter() {
        if c >= n_cells || obs.is_empty() {
            out.insert(c, obs.clone());
            continue;
        }
        // 该格代表观测：z 最大的那条（最近层），用它的视位相机定射线
        let mut best = 0usize;
        for (i, o) in obs.iter().enumerate() {
            if o.1[2] > obs[best].1[2] {
                best = i;
            }
        }
        let (vi, p) = (obs[best].0, obs[best].1);
        let Some(&(cx, cy, cz)) = cam_p.get(vi) else {
            out.insert(c, obs.clone());
            continue;
        };
        let (dx, dy, dz) = (p[0] - cx, p[1] - cy, p[2] - cz);
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if !(dist > 2.0 * cell_m) {
            out.insert(c, obs.clone());
            continue;
        }
        let steps = ((dist / cell_m).ceil() as usize).clamp(1, 600);
        let mut blocked = false;
        // 从相机侧向点推进（跳过离点很近的最后 2 步，避免自遮挡）
        for s in 1..steps.saturating_sub(2) {
            let t = s as f64 / steps as f64;
            let (qx, qy, qz) = (cx + dx * t, cy + dy * t, cz + dz * t);
            let iz = ((qy / cell_m).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let ix = ((qx / cell_m).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let j = iz * nx + ix;
            let zj = z_grid[j];
            if zj.is_finite() && zj > qz + margin_m {
                blocked = true;
                break;
            }
        }
        if blocked {
            dropped += obs.len();
            continue;
        }
        out.insert(c, obs.clone());
    }
    (out, dropped, total)
}


pub fn fuse_views_diag(views: &[DepthScan], t_b_p: [f64; 7]) -> Result<(Vec<na::Vector3<f64>>, Surface, String)> {
    anyhow::ensure!(!views.is_empty(), "没有可融合的视位");
    // 识别链统一在 `p` 系：点云用各视位的 `points`（米，p 系），分格/一致性门/平均都在 p 系里做。
    // `t_b_p` 只在两处用到：① 最后写进 `Surface.t_b_p`（下游把面搬回 b 系）；② 相机深度窗口用
    // `points`（b 系）反算相机深度。
    let b_to_p_iso = crate::public::geom::pose7_to_iso(&t_b_p)?; // b ← p（mm）
    // 汇总所有视位点（b系米）、逐点 σ̂(mm) 与**相机深度**（供分层用）。
    // 两步过滤在这里做完：① 相机深度窗口（背景/桌面在深度上与工件差 10%~30%）
    // ② σ̂ 门限（固定值，或按"保留率反解"取分位——分层后 σ̂ 分布右偏，P85 反而放宽）。
    let dcfg = crate::config::config().vision.camera.depth.clone();
    let win_frac = dcfg.fuse_depth_window_frac;
    let keep_frac = dcfg.fuse_sigma_keep_frac;
    let base_gate = fuse_sigma_gate_override_mm().unwrap_or(dcfg.fuse_sigma_gate_mm);
    let mut raw_p: Vec<na::Vector3<f64>> = Vec::new();
    let mut raw_sig: Vec<f32> = Vec::new();
    let mut raw_view: Vec<u16> = Vec::new();
    let mut raw_zcam: Vec<f64> = Vec::new();
    // ---- P3 先融合后取域：有全视场点云就用它（域判据要全局视野，取域后的点云则没有台面）----
    //
    // **自动启用判据**：`fuse_before_domain=true` 只表示"允许"，真正要不要走还看两点——
    // ① 有视位的工作面域**贴到视场边界**（工件被裁断，单视位取域不可用）；
    // ② 各视位都带上了全视场点云。
    // 工件完整落在视场内时（域 492×469px 在 1280×800 图中央，不贴边），老行为够用，
    // 开 P3 只有坏处：全视场点云含台面，融合后取域一旦不严就把台面整块拟合进来
    // （201210 实测 xy 从工件真实的 224×216mm 涨到 540×380mm、z 从 34.4~39.2mm
    //  涨到 6.6~38.2mm，「rms 改善」全是拟合台面的假象）。
    let edge_hit = views.iter().any(|v| v.domain_touches_edge);
    // 取域失败的视位（`points` 空、只带全视场点云）——这是 P3 **真正会被触发**的那条路。
    // 失败视位会把 `domain_touches_edge` 置真，所以 `edge_hit` 已覆盖，这里只为日志分开统计。
    let n_failed = views.iter().filter(|v| v.domain_failed).count();
    let have_all = views
        .iter()
        .all(|v| v.all_points.len() >= 64 && v.all_sigma_mm.len() == v.all_points.len());
    let use_all = dcfg.fuse_before_domain && edge_hit && have_all;
    if n_failed > 0 {
        println!(
            "[多视位] 有 {n}/{total} 个视位**取域失败**（只带全视场点云），已改由先融合后取域接管",
            n = n_failed,
            total = views.len()
        );
    }
    if dcfg.fuse_before_domain && !use_all {
        println!(
            "[多视位] 先融合后取域：**自动跳过**（{}）——工件完整落在视场内，沿用单视位取域",
            if !have_all {
                "有视位缺少全视场点云"
            } else {
                "没有视位的工作面域四至贴图像边界"
            }
        );
    }
    println!(
        "[多视位] 融合输入：{}（各视位 {} 点，合计约 {} 万点）",
        if use_all {
            "**全视场点云**（先融合后取域）"
        } else {
            "各视位已取域点云（先域后融合）"
        },
        if use_all { "全视场" } else { "取域后" },
        views
            .iter()
            .map(|v| if use_all { v.all_points.len() } else { v.points.len() })
            .sum::<usize>()
            / 10_000
    );
    for (vi, v) in views.iter().enumerate() {
        let (pts_v, sig_v): (&[na::Vector3<f64>], &[f32]) = if use_all {
            (v.all_points.as_slice(), v.all_sigma_mm.as_slice())
        } else {
            (v.points.as_slice(), v.point_sigma_mm.as_slice())
        };
        anyhow::ensure!(
            sig_v.len() == pts_v.len(),
            "点云（{}）与逐点σ̂（{}）长度不一致",
            pts_v.len(),
            sig_v.len()
        );
        let inv_c = v.t_b_ci.inverse();
        for (p, sg) in pts_v.iter().zip(sig_v.iter()) {
            raw_p.push(*p);
            raw_sig.push(*sg);
            raw_view.push(vi as u16);
            // 相机深度：p 系点 → b 系（`t_b_p`）→ 相机系（`t_b_ci⁻¹`），与原 b 系点等价
            let p_b = b_to_p_iso.transform_point(&na::Point3::from(*p * 1000.0));
            raw_zcam.push(inv_c.transform_point(&p_b).coords.z);
        }
    }
    // ① 相机深度窗口
    let mut dropped_depth = 0usize;
    let mut keep_idx: Vec<usize> = (0..raw_p.len()).collect();
    let mut z_window = (f64::NAN, f64::NAN);
    if win_frac > 0.0 && !raw_zcam.is_empty() {
        let mut zs: Vec<f64> = raw_zcam.iter().copied().filter(|z| *z > 1.0 && *z < 5000.0).collect();
        if zs.is_empty() {
            // 有效深度一个都不在相机窗口内（外参错、点云落在相机后方，正是视位错的时候）：
            // 没有中位可算，这一步跳过，z_window 保持 NaN，所有点按"未设深度窗口"继续。
            println!("[多视位] 相机深度窗口：有效深度全在外，跳过该步");
        } else {
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let zmed = zs[zs.len() / 2];
            let lo = zmed * (1.0 - win_frac);
            let hi = zmed * (1.0 + win_frac);
            z_window = (lo, hi);
            let before = keep_idx.len();
            keep_idx.retain(|&i| raw_zcam[i] >= lo && raw_zcam[i] <= hi);
            dropped_depth = before - keep_idx.len();
            println!(
                "[多视位] 相机深度窗口：中位 {:.1}mm、窗口 [{:.1}, {:.1}]mm——剔除 {} 点，保留 {} 点",
                zmed,
                lo,
                hi,
                dropped_depth,
                keep_idx.len()
            );
        }
    }
    // ② σ̂ 门限
    let gate = if keep_frac > 0.0 && !keep_idx.is_empty() {
        let mut s: Vec<f64> = keep_idx
            .iter()
            .map(|&i| raw_sig[i] as f64)
            .filter(|v| v.is_finite())
            .collect();
        if s.is_empty() {
            // σ̂ 全是非有限值（上游没填或已损坏）：没有排序样本可反解分位，退回配置的固定门限。
            println!(
                "[多视位] σ̂ 门限：可分位反解的 σ̂ 全非有限，退回固定门限 {:.2}mm",
                base_gate
            );
            base_gate
        } else {
            s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let qi = (((s.len() - 1) as f64) * keep_frac).round() as usize;
            s[qi.min(s.len() - 1)].max(3.0)
        }
    } else {
        base_gate
    };
    let mut dropped_lowconf = 0usize;
    let mut all_p: Vec<na::Vector3<f64>> = Vec::new();
    let mut all_sig: Vec<f32> = Vec::new();
    let mut all_view: Vec<u16> = Vec::new();
    for &i in &keep_idx {
        if gate <= 0.0 || (raw_sig[i] as f64) <= gate {
            all_p.push(raw_p[i]);
            all_sig.push(raw_sig[i]);
            all_view.push(raw_view[i]);
        } else {
            dropped_lowconf += 1;
        }
    }
    if gate > 0.0 {
        println!(
            "[多视位] 低可信点剔除：σ̂ > {:.2} mm 的点不进融合——剔除 {} 点（{} 视位），保留 {} 点{}",
            gate,
            dropped_lowconf,
            views.len(),
            all_p.len(),
            if keep_frac > 0.0 {
                format!("（按保留率 {:.0}% 反解）", keep_frac * 100.0)
            } else {
                String::new()
            }
        );
    }
    anyhow::ensure!(!all_p.is_empty(), "所有视位都没有反投影点（σ̂ 门限 {:.2} mm 可能把点全剔了）", gate);
    // p系 xy（mm）范围：用 1%~99% 分位，避免个别飞点撑大网格
    let mut xs: Vec<f64> = Vec::with_capacity(all_p.len());
    let mut ys: Vec<f64> = Vec::with_capacity(all_p.len());
    for p in &all_p {
        let l = *p * 1000.0;
        xs.push(l.x);
        ys.push(l.y);
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |v: &[f64], f: f64| -> f64 {
        let i = (((v.len() - 1) as f64) * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let (x0, x1, y0, y1) = (q(&xs, 0.01), q(&xs, 0.99), q(&ys, 0.01), q(&ys, 0.99));
    anyhow::ensure!(x1 > x0 && y1 > y0, "融合点云在基准面 xy 上退化");
    let cell = ((x1 - x0).max(y1 - y0) / 600.0).max(1.0);
    let nx = (((x1 - x0) / cell).floor() as usize + 1).min(700);
    let ny = (((y1 - y0) / cell).floor() as usize + 1).min(700);
    let cell_of = |p: &na::Vector3<f64>| -> usize {
        let l = *p * 1000.0;
        let ix = (((l.x - x0) / cell).floor() as i64).clamp(0, nx as i64 - 1) as usize;
        let iy = (((l.y - y0) / cell).floor() as i64).clamp(0, ny as i64 - 1) as usize;
        iy * nx + ix
    };
    let cells: Vec<usize> = all_p.iter().map(cell_of).collect();
    // 覆盖率目标：0.94（可配置入口时再开放参数）
    let target_cov = 0.94f64;
    let cands = [2.0f64, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0];
    // 占用格（所有点）
    let mut used_all = vec![false; nx * ny];
    for &c in &cells {
        used_all[c] = true;
    }
    let n_used = used_all.iter().filter(|&&b| b).count().max(1);
    let mut chosen = *cands.last().unwrap();
    let mut hit_n = 0usize;
    let mut hit = vec![false; nx * ny];
    for t in cands {
        hit.iter_mut().for_each(|b| *b = false);
        let mut n = 0usize;
        for (i, &c) in cells.iter().enumerate() {
            if all_sig[i] as f64 <= t && !hit[c] {
                hit[c] = true;
                n += 1;
            }
        }
        hit_n = n;
        if n as f64 / n_used as f64 >= target_cov {
            chosen = t;
            break;
        }
        chosen = t;
    }
    // 过门限点先按 (视位, 格) 汇成视位观测均值；再做跨视位一致性前置门：
    // 同格多视位 z 的中位为共识，偏离 > max(2.0mm, 3×1.4826×MAD) 的视位观测整条剔除；
    // 最后对保留的视位观测等权平均（每个视位在每格最多一票，避免像素多的视位主导）。
    let mut per_view: Vec<HashMap<usize, [f64; 4]>> = vec![HashMap::new(); views.len()];
    let mut kept = 0usize;
    for (i, &c) in cells.iter().enumerate() {
        if all_sig[i] as f64 <= chosen {
            let e = per_view[all_view[i] as usize].entry(c).or_insert([0.0; 4]);
            e[0] += all_p[i].x;
            e[1] += all_p[i].y;
            e[2] += all_p[i].z;
            e[3] += 1.0;
            kept += 1;
        }
    }
    let mut by_cell: HashMap<usize, Vec<(usize, [f64; 3])>> = HashMap::new();
    for (vi, map) in per_view.iter().enumerate() {
        for (&c, e) in map {
            let n = e[3].max(1.0);
            by_cell.entry(c).or_default().push((vi, [e[0] / n, e[1] / n, e[2] / n]));
        }
    }
    // ---- P1-2 自由空间剔除（在分层与一致性门**之前**）----
    //
    // 自动余量取 5mm：R36-02 仿真实测用 10mm（100mm 悬空落差场景）能剔掉 5.8% 伪观测，
    // 但产线工件落差普遍更小，取 5mm 更保守（余量越大剔得越狠，也越容易误伤）。
    let carve_cfg = dcfg.fuse_carve_margin_mm;
    let carve_margin_m = if carve_cfg < 0.0 { 0.005 } else { carve_cfg };
    let (by_cell, carve_dropped, carve_total) = if carve_margin_m > 0.0 {
        let p_from_b = b_to_p_iso.inverse();
        let cam_p: Vec<(f64, f64, f64)> = views
            .iter()
            .map(|v| {
                let c_b = v.t_b_ci.translation.vector;
                let c_p = p_from_b.transform_point(&na::Point3::from(c_b)).coords * 0.001;
                (c_p.x, c_p.y, c_p.z)
            })
            .collect();
        let (bc, drop, tot) =
            carve_free_space_views(&by_cell, nx, ny, cell * 0.001, &cam_p, carve_margin_m);
        println!(
            "[多视位] 自由空间剔除：余量 {:.1}mm，剔除 {} / {} 个视位观测（{:.1}%）",
            carve_margin_m * 1000.0,
            drop,
            tot,
            100.0 * drop as f64 / tot.max(1) as f64
        );
        (bc, drop, tot)
    } else {
        (by_cell, 0, 0)
    };
    let mut fused: Vec<na::Vector3<f64>> = Vec::new();
    let mut total_obs = 0usize;
    let mut gate_rejected = 0usize;
    let mut cells_consensus = 0usize;
    // 跨视位一致性门（P0-3）：先算全场景"格内跨视位 z 极差"中位，再按倍数定阈值。
    // 原判据 `max(2mm, 3×MAD)` 在只有 2~3 视位的格上几乎不触发（200803 剔 0 个）；
    // 新判据：极差 > k×全局中位时，剔偏离格中位超过 阈值/2 的视位观测。
    let consist_k = crate::config::config().vision.camera.depth.fuse_consist_gate_k;
    // `med_range` **无条件算**：一致性门用它定阈值，融合层分层用它定 `gap`。
    // 原来只在 `consist_k > 0` 时算，导致门关闭时分层拿不到 `gap` 只能退回死值。
    let med_range = {
        let mut ranges: Vec<f64> = Vec::new();
        for obs in by_cell.values() {
            if obs.len() >= 2 {
                let mut zs: Vec<f64> = obs.iter().map(|o| o.1[2]).collect();
                zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                ranges.push(zs[zs.len() - 1] - zs[0]);
            }
        }
        ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if ranges.is_empty() { 0.0 } else { ranges[ranges.len() / 2] }
    };
    let thr_global = consist_k * med_range;

    // ---- P1-1 融合层分层的**自适应判据** ----
    //
    // 三个候选信号在 R36-04 都被实测检验过，只有第三个能用：
    // ① `med_range`（格内极差中位）：各场景 1.6~2.3mm，区分不了（就是上面这个值）；
    // ② 中位对齐率 α：弧面 0.81 **反而最高** → "弧面多数站看到台面"的推理是错的；
    // ③ 门保留中间值的比例 β：弧面 2.5% **最低**，与收益方向相反。
    // 真正决定收益的是「混层格是否落在工件域内、进了拟合」。融合层还没取域，
    // 这里用两个**可算且方向正确**的替代：φ（同格多值率）+ 多值格的**平均跨度**。
    //
    // `跨度 > 50mm` 这一条是关键：噪声不会让同一格的不同视位差出 50mm，
    // 差出来了就一定是"两个面"（弧面 100mm、悬空小件 100mm、贴台面小件 15mm、方块 40mm）。
    // 只靠 φ 会把贴台面小件（8.1%）也打开，加了跨度就干净排除。
    let (phi, med_span, n_multi_cells) = {
        let thr_big = thr_global.max(0.050); // ≥50mm 才算"两个面"
        let (mut nm, mut nb, mut ss) = (0usize, 0usize, 0.0f64);
        for obs in by_cell.values() {
            if obs.len() < 2 {
                continue;
            }
            nm += 1;
            let mut zs: Vec<f64> = obs.iter().map(|o| o.1[2]).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let r = zs[zs.len() - 1] - zs[0];
            if r > thr_big {
                nb += 1;
                ss += r;
            }
        }
        (
            if nm > 0 { nb as f64 / nm as f64 } else { 0.0 },
            if nb > 0 { ss / nb as f64 } else { 0.0 },
            nm,
        )
    };
    let lcfg = dcfg.fuse_layer_gate_frac;
    let layer_on = if lcfg < 0.0 {
        phi > 0.05 && med_span > 0.050
    } else {
        lcfg > 0.0 && phi > lcfg
    };
    // `gap` = max(10mm, 4×格内极差中位)：自适应、不做死值
    let gap_m = (4.0 * med_range).max(0.010);
    let layer_min_keep = dcfg.domain_layer_min_keep;
    println!(
        "[多视位] 融合层分层：{}（判据 {}；同格≥2视位 {n_multi_cells} 格、φ {:.1}%、\
         多值格平均跨度 {:.0}mm、gap {:.1}mm、近簇占比下限 {:.2}）",
        if layer_on { "开启" } else { "跳过" },
        if lcfg < 0.0 {
            format!("自动：φ>5% 且 跨度>50mm")
        } else {
            format!("固定 φ>{lcfg:.2}")
        },
        100.0 * phi,
        med_span * 1000.0,
        gap_m * 1000.0,
        layer_min_keep
    );
    if consist_k > 0.0 {
        println!(
            "[多视位] 一致性门：格内极差中位 {:.2}mm × {:.1} → 阈值 {:.2}mm（关闭时为 max(2mm,3×MAD)）",
            med_range * 1000.0,
            consist_k,
            thr_global * 1000.0
        );
    }
    let mut layer_touched = 0usize;
    let mut layer_obs_total = 0usize;
    for obs0 in by_cell.values() {
        total_obs += obs0.len();
        // ---- P1-1 同格多值分离（**在一致性门之前**，理由见 `split_near_cluster` 的头注释）----
        let layer_buf;
        let obs: &[(usize, [f64; 3])] = if layer_on && obs0.len() >= 2 {
            layer_buf = split_near_cluster(obs0, gap_m, layer_min_keep);
            if layer_buf.len() != obs0.len() {
                layer_touched += 1;
                layer_obs_total += obs0.len() - layer_buf.len();
            }
            &layer_buf
        } else {
            obs0.as_slice()
        };
        let keep_idx: Vec<usize> = if obs.len() >= 2 {
            cells_consensus += 1;
            let mut zs: Vec<f64> = obs.iter().map(|o| o.1[2]).collect();
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = zs[zs.len() / 2];
            let k: Vec<usize> = if consist_k > 0.0 && thr_global > 0.0 {
                let range = zs[zs.len() - 1] - zs[0];
                if range > thr_global {
                    obs.iter()
                        .enumerate()
                        .filter(|(_, o)| (o.1[2] - med).abs() <= thr_global * 0.5)
                        .map(|(i, _)| i)
                        .collect()
                } else {
                    (0..obs.len()).collect()
                }
            } else {
                let mut dev: Vec<f64> = zs.iter().map(|z| (z - med).abs()).collect();
                dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mad = dev[dev.len() / 2];
                // zs 单位是米，阈值 2mm=0.002m；`3×1.4826×MAD` 同单位
                let tau = (0.002f64).max(3.0 * 1.4826 * mad);
                obs.iter().enumerate().filter(|(_, o)| (o.1[2] - med).abs() <= tau).map(|(i, _)| i).collect()
            };
            // 全剔时保留最接近共识的一个，而不是任意第一个（HashMap 迭代顺序随机，等价于随机挑）
            if k.is_empty() {
                let mut best = 0usize;
                let mut best_dev = f64::INFINITY;
                for (i, o) in obs.iter().enumerate() {
                    let d = (o.1[2] - med).abs();
                    if d < best_dev {
                        best_dev = d;
                        best = i;
                    }
                }
                vec![best]
            } else {
                k
            }
        } else {
            vec![0]
        };
        gate_rejected += obs.len() - keep_idx.len();
        let m = keep_idx.len() as f64;
        let mut x = 0.0;
        let mut y = 0.0;
        let mut z = 0.0;
        for &i in &keep_idx {
            x += obs[i].1[0];
            y += obs[i].1[1];
            z += obs[i].1[2];
        }
        fused.push(na::Vector3::new(x / m, y / m, z / m));
    }
    anyhow::ensure!(fused.len() >= 12, "硬剔除后只剩 {} 个网格点，不足以拟合", fused.len());
    // ---- P3 融合后取域：只有"全视场点云"才需要（取域后的点云本来就不含台面）----
    let mut domain_dropped = 0usize;
    if use_all {
        // `tol` 自适应：`max(6mm, 4×格内极差中位)`。曲面自身起伏是连续的，4×噪声足够跨过去；
        // 工件与台面之间是 100mm 级真实落差，生长不会越界。
        let tol_m = (4.0 * med_range).max(0.006);
        // 相对种子的绝对容差：防串联爬升（`med_range` 2.4mm → 14.6mm，见 `segment_fused_domain`）
        let tol_rel_m = (6.0 * med_range).max(0.012);
        let keep = segment_fused_domain(&fused, cell * 0.001, tol_m, tol_rel_m);
        let before = fused.len();
        let mut it = keep.into_iter();
        fused.retain(|_| it.next().unwrap_or(true));
        domain_dropped = before - fused.len();
        println!(
            "[多视位] 融合后取域：{} → {} 点（剔 {:.1}%）",
            before,
            fused.len(),
            100.0 * domain_dropped as f64 / before.max(1) as f64
        );
        anyhow::ensure!(
            fused.len() >= 12,
            "融合后取域只剩 {} 个网格点（剔除 {}），
             说明曲面连续性生长把工件也吃掉了：检查 `fuse_before_domain` 或抬高工件",
            fused.len(),
            domain_dropped
        );
    }
    // ---- A/B 公共口径：拟合输入的几何范围 ----
    //
    // 这一条是判断"拟合的是工件还是整块台面"的**唯一可靠口径**，A/B 两态都会打印。
    // 只看 rms 会被骗：台面又平又大，拟合它的 rms 更小（201210 实测全开 0.802 vs 全关 0.667，
    // 但全开的 xy 范围是 4.3 倍）。所以必须把 z 跨度与 xy 尺寸一起比。
    {
        let mut za: Vec<f64> = fused.iter().map(|p| p.z).collect();
        za.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let qz = |p: f64| za[((za.len() - 1) as f64 * p).round() as usize] * 1000.0;
        let (mut fx0, mut fx1, mut fy0, mut fy1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &fused {
            fx0 = fx0.min(p.x);
            fx1 = fx1.max(p.x);
            fy0 = fy0.min(p.y);
            fy1 = fy1.max(p.y);
        }
        println!(
            "[多视位] 融合点几何：{} 点，z P2/P50/P98 = {:.1}/{:.1}/{:.1}mm（跨度 {:.1}mm）、\
             xy {:.0}×{:.0}mm、面积约 {} mm²",
            fused.len(),
            qz(0.02),
            qz(0.50),
            qz(0.98),
            qz(0.98) - qz(0.02),
            (fx1 - fx0) * 1000.0,
            (fy1 - fy0) * 1000.0,
            fused.len()
        );
    }

    // **输出顺序固定为 Hilbert 曲线序**：上面 `for obs in by_cell.values()` 的迭代顺序由
    // HashMap 随机种子决定，`fused` 的先后顺序每次运行都不同；下游 `from_points` 的
    // `thin(…,5000)` 等步长抽稀与偶/奇索引两折留出集因此抽到不同子样本——在全局
    // `NURBS_CURV_LAMBDA=10` 状态下可让同一融合点集拟出好面（离群≈5%）或坏面（离群≈47%）
    // （实测）。Hilbert 排序只依赖坐标：确定可复现、空间局部性强、各向同性。
    sort_by_hilbert(&mut fused);
    // 点云与融合都已 p 系：拟合参数域取单位位姿；`Surface.t_b_p` 写真实基准面位姿
    let mut s = surface_scan::from_points(
        &fused,
        surface_scan::IDENTITY_POSE7,
        "r34_multi",
        "r34_multi",
        "depth",
    )?;
    s.t_b_p = t_b_p;
    let s5 = extrap_stability_mm(&s);
    let s5_warn = crate::config::config().vision.camera.depth.s5_warn_mm;
    if s5_warn > 0.0 && s5 > s5_warn {
        println!(
            "[面] 外推稳定性告警：S5 = {:.2}mm > {:.1}mm——边缘外推失控，建议 λ≥3 或收窄域",
            s5, s5_warn
        );
    }
    let diag = format!(
        "自适应门限 τ={:.1}mm（目标覆盖{:.0}%），占用格 {}，过门限格 {}（{:.1}%），原始点 {}（剔低可信 {}、剔深度窗口 {}）保留 {}（{:.1}%），网格 cell={:.2}mm {}×{}；相机深度窗口 [{:.1},{:.1}]mm；\
         融合输入={}；自由空间剔除（余量 {:.1}mm）剔 {} / {} 观测（{:.1}%）；\
         融合层分层={}（φ {:.1}%、多值格平均跨度 {:.0}mm、gap {:.1}mm）：改判 {} 格、剔除 {} 个远景观测；\
         跨视位一致性门（k={:.1}，阈值 {:.2}mm）：多视位格 {}、视位观测 {} 个剔除 {} 个 → 融合点 {}（融合后取域剔 {}）；外推稳定性 S5={:.2}mm",
        chosen,
        target_cov * 100.0,
        n_used,
        hit_n,
        100.0 * hit_n as f64 / n_used as f64,
        raw_p.len(),
        dropped_lowconf,
        dropped_depth,
        kept,
        100.0 * kept as f64 / all_p.len() as f64,
        cell,
        nx,
        ny,
        z_window.0,
        z_window.1,
        if use_all { "全视场点云" } else { "各视位取域后" },
        carve_margin_m * 1000.0,
        carve_dropped,
        carve_total,
        100.0 * carve_dropped as f64 / carve_total.max(1) as f64,
        if layer_on { "开启" } else { "跳过" },
        100.0 * phi,
        med_span * 1000.0,
        gap_m * 1000.0,
        layer_touched,
        layer_obs_total,
        consist_k,
        thr_global * 1000.0,
        cells_consensus,
        total_obs,
        gate_rejected,
        fused.len(),
        domain_dropped,
        s5
    );
    Ok((fused, s, diag))
}

/// Hilbert 曲线索引（2^bits × 2^bits 网格，xy → d）。
fn hilbert_d(x: u32, y: u32, bits: u32) -> u64 {
    let n: u64 = 1 << bits;
    let (mut x, mut y) = (x as u64, y as u64);
    let mut d: u64 = 0;
    let mut s = n / 2;
    while s > 0 {
        let rx = ((x & s) > 0) as u64;
        let ry = ((y & s) > 0) as u64;
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = n - 1 - x;
                y = n - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}

/// 按 Hilbert 曲线对融合点排序（xy 归一到 12 位网格；z 只作同格 tie-break）。
/// 输出顺序只由坐标决定 → 与 HashMap 迭代顺序无关、每次运行一致。
fn sort_by_hilbert(pts: &mut [na::Vector3<f64>]) {
    if pts.is_empty() {
        return;
    }
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in pts.iter() {
        xmin = xmin.min(p.x);
        xmax = xmax.max(p.x);
        ymin = ymin.min(p.y);
        ymax = ymax.max(p.y);
    }
    let bits = 12u32;
    let scale = ((1u32 << bits) - 1) as f64;
    let key = |p: &na::Vector3<f64>| -> u64 {
        let ux = (((p.x - xmin) / (xmax - xmin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        let uy = (((p.y - ymin) / (ymax - ymin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        hilbert_d(ux, uy, bits)
    };
    pts.sort_by(|a, b| {
        key(a).cmp(&key(b)).then(a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal))
    });
}

fn print_summary(s: &ViewSummary) {
    println!(
        "[多视位] #{} {}：点 {}，σ̂ P50/P90 {:.2}/{:.2} mm，飞点 {:.1}%，有效 {:.1}%，拟合 {}（n={}，rms {:.3} / 主体 {:.3} mm，离群 {:.1}%）",
        s.index + 1,
        s.label,
        s.points,
        s.sigma_p50_mm,
        s.sigma_p90_mm,
        s.flyer_pct,
        s.valid_pct,
        s.fit_path,
        s.fit_n,
        s.fit_rms_mm,
        s.fit_body_mm,
        s.fit_outlier_pct
    );
}

fn print_fusion(s: &Surface, npts: usize, nviews: usize) {
    if let Some(p) = s.patches.first() {
        println!(
            "[多视位] 融合（{} 个视位，点云并集 {} 点）：拟合 {}，n={}，rms {:.3} mm，主体 {:.3} mm，偏置 {:+.3} mm，离群 {:.1}%",
            nviews,
            npts,
            if p.nurbs.is_some() { "全局NURBS" } else { "二次隐式" },
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            p.fit.mean_signed_mm,
            p.fit.outlier_frac * 100.0
        );
    }
}

/// 多视位观察菜单：1 手动（逐位回车） / 2 自动（球面视位表，机械臂自行走位）。
///
/// 返回融合面与**融合后**投出的工作点（工作点为空表示第一视位没检出可用特征）。
pub fn menu(
    cfg: &AppConfig,
    robot: Option<&Arc<Mutex<libjaka::JakaA5>>>,
    t_b_p: [f64; 7],
) -> Result<Option<(Surface, Vec<crate::kernel::work::PointRecord>)>> {
    crate::vision::ensure_calibrated(cfg)?;
    // 走 `Menu` 框架：输出 `=== 块` + `  1 | ...` 形式，前端才能生成按钮、日志也完整。
    let mut c = String::new();
    let auto_label = format!(
        "自动：初始位姿 + 绕工件中心四方向 10°/20° 倾斜（共 {} 个位姿，机械臂自行移动）",
        VIEW_COUNT
    );
    crate::public::menu::Menu::new("多视位观察")
        .item("1", "手动：每个视位自行摆好，回车采集一次（输入 q 结束）")
        .item("2", &auto_label)
        .item("3", "离线：读本地 mv_raw_* 目录（用 meta 里各视位的实测位姿，不连机械臂）")
        .run(|key, _args| {
            c = key.to_string();
            Ok(true)
        })?;
    if c == "3" {
        // 默认目录不再写死：取 `Data_Warehouse` 下**最新的一批**（带 `meta.json` 的 `mv_raw_*` / `mv_sim_*`）。
        // 直接回车用它；也可以点前端的「选择目录」或手工输入任意路径。
        let def = crate::public::path::latest_data_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        let d = crate::public::prompt::line(&format!(
            "离线数据目录（回车 = {}）: ",
            if def.is_empty() { "手动输入（Data_Warehouse 下没找到带 meta.json 的批次）" } else { &def }
        ))
        .unwrap_or_default();
        let d = if d.trim().is_empty() { def } else { d.trim().to_string() };
        anyhow::ensure!(
            !d.trim().is_empty(),
            "没有可用的离线数据目录：把 `mv_raw_*` / `mv_sim_*` 批次放进 `Data_Warehouse/`，\
             或直接输入/选择目录"
        );
        crate::vision::offline::run(cfg, std::path::Path::new(&d))?;
        return Ok(None);
    }
    // 1/2 才需要机械臂：连接下移到这里（离线分支不连控制器）
    let rb = match robot {
        Some(r) => r.clone(),
        None => crate::public::session::robot()?,
    };
    if c == "2" {
        run_auto(cfg, &rb, t_b_p)
    } else {
        run_manual(cfg, &rb, t_b_p)
    }
}

pub(crate) fn run_manual(
    cfg: &AppConfig,
    robot: &Arc<Mutex<libjaka::JakaA5>>,
    t_b_p: [f64; 7],
) -> Result<Option<(Surface, Vec<crate::kernel::work::PointRecord>)>> {
    let mut scans: Vec<DepthScan> = Vec::new();
    for i in 0..VIEW_COUNT {
        let ans = crate::public::prompt::line(&format!(
            "第 {}/{} 个视位：摆好位姿后回车采集（q 结束）: ",
            i + 1,
            VIEW_COUNT
        ))
        .unwrap_or_default();
        if ans.trim().eq_ignore_ascii_case("q") {
            break;
        }
            crate::trace::set_tag(&format!("手动视位{}", i + 1));
            let scan = surface_scan::depth_cloud_from_camera(cfg, robot, t_b_p)?;
            let s = summarize(&scan, i, "手动视位");
        print_summary(&s);
        scans.push(scan);
    }
    finish(cfg, &scans, t_b_p)
}

/// 自动多视位：按球面视位表逐个走位、取点云，最后融合。
///
/// 顺序：先采**第 1 个视位**（当前位姿，不移动）→ 由它的点云算球心（工件中心）→
/// 再生成并执行 8 个倾斜位姿。球心必须来自"看过工件之后"，不能先用初始光轴猜。
///
/// 每个后续视位采完做 [`check_view_consistency`]：只提示、不拒绝（超限照常继续）。
pub(crate) fn run_auto(
    cfg: &AppConfig,
    robot: &Arc<Mutex<libjaka::JakaA5>>,
    t_b_p: [f64; 7],
) -> Result<Option<(Surface, Vec<crate::kernel::work::PointRecord>)>> {
    let q0 = execution::read_robot_state(robot)?;
    let out = run_auto_from(cfg, robot, t_b_p, &q0);
    // 识别完成或失败（含一致性检查、采集、融合任一步 bail）都回初始位姿：
    // 失败时机械臂往往停在某个倾斜位姿上，下一次识别若从那里起步，
    // "第一视位"就不是正对工件的初始位姿了。
    println!("[多视位] 回到初始位姿：{}", auto_calib::joint_str(&q0));
    let back = execution::wait_until_target_reached(robot, q0, &cfg.execution);
    match &back {
        Ok(()) => println!("[多视位] 已回到初始位姿"),
        Err(e) => println!("[多视位] ⚠ 回初始位姿失败：{e:#}"),
    }
    match out {
        Ok(v) => {
            back?;
            Ok(v)
        }
        Err(e) => Err(e),
    }
}

/// 自动多视位的采集主体（`run_auto` 负责开头读 q0、结尾无论成败都回 q0）。
fn run_auto_from(
    cfg: &AppConfig,
    robot: &Arc<Mutex<libjaka::JakaA5>>,
    t_b_p: [f64; 7],
    q0: &[f64; 6],
) -> Result<Option<(Surface, Vec<crate::kernel::work::PointRecord>)>> {
    println!("[多视位] 起始关节（deg）：{}", auto_calib::joint_str(q0));

    // ---- 第 1 个视位：初始位姿，不移动 ----
    // 先采它，为的是拿到"工件在哪"：球心 = 这个视位点云的域中心。
    println!("[多视位] 第 1/{} 个视位：初始位姿（不动）", VIEW_COUNT);
    crate::trace::set_tag("自动视位1");
    // 第 1 视位是球心的唯一来源，失败就没有球面视位表可算，不能像后续视位那样跳过；
    // 先打原因，再按"有效视位不足"的统一口径报错。
    let scan0 = match surface_scan::depth_cloud_from_camera(cfg, robot, t_b_p) {
        Ok(v) => v,
        Err(e) => {
            println!("[多视位] 第 1/{} 个视位（初始位姿）取点云失败：{e:#}", VIEW_COUNT);
            anyhow::bail!(
                "有效视位只有 0 个（至少 3 个才能融合）：第 1 个视位（初始位姿）取点云失败：{e:#}"
            );
        }
    };
    let s0 = summarize(&scan0, 0, "自动视位");
    print_summary(&s0);
    let center_mm = cloud_center_mm(&scan0.points)
        .context("第一视位点云为空：算不出球心（先确认初始位姿能看到工件）")?;
    println!(
        "[多视位] 球心 = 第一视位点云域中心（b 系）：({:.1}, {:.1}, {:.1}) mm",
        center_mm.x, center_mm.y, center_mm.z
    );

    // ---- 由球心生成 8 个倾斜位姿 ----
    let targets = orbital_targets(cfg, robot, q0, &center_mm)?;
    anyhow::ensure!(
        !targets.is_empty(),
        "球面视位表一个可用位姿都算不出来：检查手眼标定与关节限位"
    );
    let total = 1 + targets.len();
    let mut scans: Vec<DepthScan> = vec![scan0];
    // 采集失败的视位（序号 + 原因）：单个视位失败不再丢已采视位，末尾统一写进错误信息
    let mut failures: Vec<String> = Vec::new();
    for (k, &target) in targets.iter().enumerate() {
        let view_no = k + 2;
        println!(
            "\n[多视位] 移动到第 {}/{} 个位姿：{}",
            view_no,
            total,
            auto_calib::joint_str(&target)
        );
        if let Err(e) = execution::wait_until_target_reached(robot, target, &cfg.execution) {
            println!(
                "[多视位] 第 {}/{} 个视位（第 {} 个位姿）走位失败，跳过：{e:#}",
                view_no, total, view_no
            );
            failures.push(format!("第 {view_no} 个视位走位失败：{e:#}"));
            continue;
        }
        std::thread::sleep(std::time::Duration::from_millis(auto_calib::HANDEYE_SETTLE_MS));
        crate::trace::set_tag(&format!("自动视位{}", view_no));
        let scan = match surface_scan::depth_cloud_from_camera(cfg, robot, t_b_p) {
            Ok(v) => v,
            Err(e) => {
                println!(
                    "[多视位] 第 {}/{} 个视位取点云失败，跳过：{e:#}",
                    view_no, total
                );
                failures.push(format!("第 {view_no} 个视位取点云失败：{e:#}"));
                continue;
            }
        };
        // 采完就查：这个视位看到的还是不是第一视位那块工件？只提示、不拒绝
        let _ = check_view_consistency(&scans[0], &scan, view_no);
        let s = summarize(&scan, k + 1, "自动视位");
        print_summary(&s);
        scans.push(scan);
    }
    let fail_msg = if failures.is_empty() {
        format!("没有失败的视位，球面视位表只给出 {} 个可用位姿", targets.len())
    } else {
        failures.join("；")
    };
    anyhow::ensure!(
        scans.len() >= 3,
        "有效视位只有 {} 个（至少 3 个才能融合）：{}",
        scans.len(),
        fail_msg
    );
    finish(cfg, &scans, t_b_p)
}

/// 球面视位表：绕**工件中心**（第一视位点云的域中心）**环形均布 8 个视位（每 45°、倾角 15°）**，
/// 返回 8 个关节目标。
///
/// 为什么不用手眼标定那张关节增量表：它是给 `AX=XB` 凑旋转激励的（J1~J5 各几度），
/// 九个位姿里末端只平移几十毫米、观察方向几乎不变；拿来做多视位融合等于把相机原地晃了晃，
/// 每个视位看到的几乎是同一片像素——融合再多也用不上。
///
/// 为什么从"四方向 × 10°/20°"改成环形：旧布局相邻视位光轴夹角 90°、对角是空白，
/// 200803 实测多视位格 58%、三视位格 0.2%、同格跨视位极差 P50 5.12mm——一致性门与
/// 多视位投票几乎无从发挥。环形均布把相邻夹角降到 45°、对角补齐，倾角统一 15°。
///
/// 做法：把相机绕 `center_mm`（b 系，工件表面上的域中心）做球面转动。转轴取相机系 xy 平面内
/// `(cosφ, sinφ, 0)`、φ 每 45° 一个，绕它转 15°——等价于"把相机沿方位 φ 抬起 15°"，
/// 光轴始终指向球心。绕该点转保证三件事不变：视距、光轴指向、以及"看的是同一个工件位置"；
/// 变的只有观察方向——这正是融合需要的激励。
///
/// 球心**不再取"初始光轴与 `p` 系 z=0 的交点"**：初始位姿一偏，交点就落在工件外，
/// 绕它倾斜只会把后续视位甩到背景上（日志：视位#2 起 `h` P2=−677mm、大面积背景）。
///
/// 返回的 8 个位姿**不含初始位姿**（第一视位已由调用方采完）。IK 解不出或超关节限位的
/// 位姿**跳过并打印**，不整体失败：环上某个方位在机械臂接近工作空间边界时解不出来是正常的。
pub(crate) fn orbital_targets(
    cfg: &AppConfig,
    robot: &Arc<Mutex<libjaka::JakaA5>>,
    q0: &[f64; 6],
    center_mm: &na::Vector3<f64>,
) -> Result<Vec<[f64; 6]>> {
    let f_c = crate::vision::pose7_to_iso(
        cfg.vision
            .camera
            .to_flange
            .as_ref()
            .context("手眼未标定（先做 2.2 手眼标定）")?,
    )?;
    let mut solver = crate::public::utils::FkSolver::new()?;
    let (t_b_f0, _) = crate::vision::flange_pose_prefer_controller(robot, &mut solver, q0)?;
    let t_b_c0 = t_b_f0 * f_c;
    let cam0 = t_b_c0.translation.vector;
    let center = *center_mm;
    let radius = (cam0 - center).norm();
    println!(
        "[多视位] 球面视位：绕工件中心转（视距 {radius:.1}mm），环形 {} 个 × {:.0}° 倾角",
        ORBITAL_RING_COUNT, ORBITAL_TILT_DEG
    );

    let mut out: Vec<[f64; 6]> = Vec::new();
    let mut seed = *q0;
    // 视位顺序：按方位角 0°→315° 递增，相邻位姿只差 45°，机械臂调整路径最短。
    // 轴取相机系 xy 平面内 (cosφ, sinφ, 0)：绕它转 15° = "把相机沿方位 φ 抬起 15°"，
    // 光轴仍指向球心。φ=0 对应旧布局的"上"，φ=90° 对应"右"（相机系 x 向右、y 向下）。
    for k in 0..ORBITAL_RING_COUNT {
        let phi = 360.0 * k as f64 / ORBITAL_RING_COUNT as f64;
        let (sp, cp) = phi.to_radians().sin_cos();
        let axis_b = (t_b_c0.rotation * na::Vector3::new(cp, sp, 0.0)).normalize();
        let rot = na::UnitQuaternion::from_axis_angle(
            &na::Unit::new_normalize(axis_b),
            ORBITAL_TILT_DEG.to_radians(),
        );
        // 刚体绕 `center` 转 `15°`：朝向转、位置也绕点转，光轴因此仍指向该点
        let mut t_new = t_b_c0;
        t_new.rotation = rot * t_b_c0.rotation;
        t_new.translation.vector = center + rot * (cam0 - center);
        // 相机 ← 法兰（mm）→ 米，`FkSolver::ik` 的平移按米
        let mut t_f = t_new * f_c.inverse();
        t_f.translation.vector *= 0.001;
        let dir_name = format!("环{:.0}°", phi);
        match solver.ik(&t_f, &seed) {
            Ok(q) => {
                // 限位必须在这里查：走到一半才发现超限，臂已经在动了
                if let Some(j) = (0..6).find(|&j| {
                    q[j] < crate::config::A5_JOINT_MIN[j]
                        || q[j] > crate::config::A5_JOINT_MAX[j]
                }) {
                    println!(
                        "[多视位] 跳过{}（{}）：J{} 超限（{:.2}°）",
                        dir_name,
                        auto_calib::joint_str(&q),
                        j + 1,
                        q[j].to_degrees()
                    );
                    continue;
                }
                println!(
                    "[多视位] 视位 {}：{} → {}",
                    out.len() + 2,
                    dir_name,
                    auto_calib::joint_str(&q)
                );
                seed = q;
                out.push(q);
            }
            Err(e) => println!("[多视位] 跳过{}：IK 无解（{e:#}）", dir_name),
        }
    }
    Ok(out)
}

/// 点云（b 系，米）的**鲁棒中心**：各轴取中位数，返回 mm。
///
/// 不用均值：飞点会把均值拉走（现场单视位飞点 20%~25%，个别点离工件几百毫米）。
/// 这就是"第一视位点云的域中心"，用作球面视位的球心。
pub(crate) fn cloud_center_mm(pts: &[na::Vector3<f64>]) -> Option<na::Vector3<f64>> {
    if pts.is_empty() {
        return None;
    }
    let mut xs: Vec<f64> = pts.iter().map(|p| p.x).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p.y).collect();
    let mut zs: Vec<f64> = pts.iter().map(|p| p.z).collect();
    let med = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let (mx, my, mz) = (med(&mut xs), med(&mut ys), med(&mut zs));
    Some(na::Vector3::new(mx * 1000.0, my * 1000.0, mz * 1000.0))
}

/// 一个视位点云的几何摘要：中位中心 + 5%~95% 分位包围盒（mm，b 系）。
struct CloudStat {
    center: na::Vector3<f64>,
    lo: na::Vector3<f64>,
    hi: na::Vector3<f64>,
    n: usize,
}

fn cloud_stat(pts: &[na::Vector3<f64>]) -> Option<CloudStat> {
    if pts.is_empty() {
        return None;
    }
    let q = |mut v: Vec<f64>, f: f64| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let i = (((v.len() - 1) as f64) * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let axis = |get: fn(&na::Vector3<f64>) -> f64| -> (f64, f64, f64) {
        let v: Vec<f64> = pts.iter().map(|p| get(p) * 1000.0).collect();
        (q(v.clone(), 0.5), q(v.clone(), 0.05), q(v, 0.95))
    };
    let (cx, x0, x1) = axis(|p| p.x);
    let (cy, y0, y1) = axis(|p| p.y);
    let (cz, z0, z1) = axis(|p| p.z);
    Some(CloudStat {
        center: na::Vector3::new(cx, cy, cz),
        lo: na::Vector3::new(x0, y0, z0),
        hi: na::Vector3::new(x1, y1, z1),
        n: pts.len(),
    })
}

/// 多视位一致性检查：新采的视位与**第一视位**看的是不是同一块工件。
///
/// **只判断、不拒绝**：各视位点云都由深度按各自位姿反投影到 b 系（xy 坐标是物理坐标，
/// 不依赖"各视位中位中心相近"）；中心/包围盒不一致只作为现场提示打印，继续采集与融合。
/// 判据（都以第一视位为准）：
/// - 中位中心距离 ≤ [`CONSIST_CENTROID_MM`]（25mm）；
/// - 5%~95% 分位包围盒三轴跨度之比都在 `[1/2, 2]` 之内。
///
/// 返回是否一致（`true` = 通过）；不一致时打印 ⚠ 与两个视位的中心/包围盒/点数。
fn check_view_consistency(first: &DepthScan, new: &DepthScan, idx: usize) -> bool {
    let Some(s0) = cloud_stat(&first.points) else {
        println!("[多视位] ⚠ #{idx} 一致性（仅提示）：第一视位点云为空，无法比较");
        return false;
    };
    let Some(si) = cloud_stat(&new.points) else {
        println!(
            "[多视位] ⚠ #{idx} 一致性（仅提示）：第 {idx} 个视位{}，无法比较",
            if new.domain_failed {
                "取域失败（只有全视场点云）"
            } else {
                "点云为空"
            }
        );
        return false;
    };
    let dc = (si.center - s0.center).norm();
    let (sp0, spi) = (s0.hi - s0.lo, si.hi - si.lo);
    let ratio: Vec<f64> = (0..3)
        .map(|a| if sp0[a] > 1e-6 { spi[a] / sp0[a] } else { 1.0 })
        .collect();
    let mut bad: Vec<String> = Vec::new();
    if dc > CONSIST_CENTROID_MM {
        bad.push(format!("中位中心差 {dc:.1}mm > {CONSIST_CENTROID_MM}mm"));
    }
    for (a, name) in ["x", "y", "z"].iter().enumerate() {
        if ratio[a] > CONSIST_BBOX_RATIO || ratio[a] < 1.0 / CONSIST_BBOX_RATIO {
            bad.push(format!(
                "{name} 跨度 {:.1}→{:.1}mm（{:.2}×，允许 1/{:.0}~{:.0}×）",
                sp0[a], spi[a], ratio[a], CONSIST_BBOX_RATIO, CONSIST_BBOX_RATIO
            ));
        }
    }
    if !bad.is_empty() {
        // 只提示、不拒绝：继续采集与融合（点云 xy 由位姿反投影保证，见函数头注释）
        println!(
            "[多视位] ⚠ #{idx} 一致性（仅提示，不拒绝）：与第一视位不像同一块工件：{}",
            bad.join("；")
        );
        println!(
            "    第一视位：中心 ({:.1}, {:.1}, {:.1})mm，包围盒 x {:.1} / y {:.1} / z {:.1}mm，{} 点",
            s0.center.x, s0.center.y, s0.center.z, sp0.x, sp0.y, sp0.z, s0.n
        );
        println!(
            "    第 {idx} 个：中心 ({:.1}, {:.1}, {:.1})mm，包围盒 x {:.1} / y {:.1} / z {:.1}mm，{} 点",
            si.center.x, si.center.y, si.center.z, spi.x, spi.y, spi.z, si.n
        );
        return false;
    }
    println!(
        "[多视位] #{idx} 一致性：中心差 {dc:.1}mm（≤{CONSIST_CENTROID_MM}），包围盒跨度比 x {:.2} / y {:.2} / z {:.2} → 通过",
        ratio[0], ratio[1], ratio[2]
    );
    true
}

/// 融合建面，并在**面建成之后**投出工作点。
///
/// 顺序不能倒：各视位的识别只用于挖洞（点云已经挖干净了），
/// 工作点必须按**融合出来的新面**求交——用旧面投的话，视位一变就成片落在域外。
pub(crate) fn finish(
    cfg: &AppConfig,
    scans: &[DepthScan],
    t_b_p: [f64; 7],
) -> Result<Option<(Surface, Vec<crate::kernel::work::PointRecord>)>> {
    // 多视位融合阶段的 trace 独立目录（auto/manual/离线都从这里开始）；基准面位姿一并写入供前端拟合叠加
    crate::trace::begin("多视位融合");
    crate::trace::stage_json(
        "plane_t_bp",
        serde_json::json!({"t_b_p": t_b_p, "note": "基准面位姿（mm+四元数），前端拟合/叠加用"}),
    );
    if scans.is_empty() {
        println!("[多视位] 未采集任何视位，结束");
        return Ok(None);
    }
    // 手动流程没有在采集时逐个查，这里补一次（自动流程已查过，重复无害）。
    // 一致性只提示、不拒绝：各视位点云 xy 由位姿反投影保证，超限照常进入融合。
    for i in 1..scans.len() {
        let _ = check_view_consistency(&scans[0], &scans[i], i + 1);
    }
    let out = match fuse_views_diag(scans, t_b_p) {
            Ok((pts, s, diag)) => {
                {
                    // 融合后的点云（p 系）先搬回 b 系再落盘：前端 3D 视图按基座系渲染
                    let mut b_iso = crate::public::geom::pose7_to_iso(&t_b_p)?;
                    b_iso.translation.vector *= 0.001;
                    let fused3: Vec<[f64; 3]> = pts
                        .iter()
                        .map(|p| {
                            let q = b_iso.transform_point(&na::Point3::from(*p)).coords * 1000.0;
                            [q.x, q.y, q.z]
                        })
                        .collect();
                    crate::trace::stage_cloud("step_13_views_fuse", &fused3);
                }
                println!("[多视位] 融合策略：{}", diag);
            print_fusion(&s, pts.len(), scans.len());
            // 在线质量门禁（第一版仅提示，不拒用）：主体残差、离群率两个可观测指标
            if let Some(p) = s.patches.first() {
                let body_ok = p.fit.rms_body_mm <= 2.0;
                let outlier_ok = p.fit.outlier_frac <= 0.10;
                println!(
                    "[多视位] 质量门禁（提示）：主体 rms {:.3} mm（阈值≤2.0）{}；离群率 {:.1}%（阈值≤10%）{}；融合点数 {}",
                    p.fit.rms_body_mm,
                    if body_ok { "通过" } else { "超限" },
                    p.fit.outlier_frac * 100.0,
                    if outlier_ok { "通过" } else { "超限" },
                    pts.len()
                );
            }
            // 融合阶段数据：策略、融合点数、拟合统计
            let (rms_body, rms_all, outlier) = s
                .patches
                .first()
                .map(|p| (p.fit.rms_body_mm, p.fit.rms_mm, p.fit.outlier_frac))
                .unwrap_or((0.0, 0.0, 0.0));
            crate::trace::stage_json(
                "step_13_views_fuse",
                serde_json::json!({
                    "n_scans": scans.len(),
                    "fused_points": pts.len(),
                    "strategy": diag.to_string(),
                    "rms_body_mm": rms_body,
                    "rms_mm": rms_all,
                    "outlier_frac": outlier,
                    "model_id": s.model_id,
                    "note": "多视位融合（finish）：各视位点云合面结果",
                }),
            );
            // 工作点：**第一视位**的像素检出 + 融合面求交。
            // 只用第一视位是为了让 (u,v) 与"哪个视位看到的"一一对应；其它视位的检出
            // 若也投进来，同一个孔会按不同视位各投一次，重复点反而要另做去重。
            let landed = match scans.first() {
                Some(v0) if !v0.pixel_dets.is_empty() => {
                    let p = surface_scan::land_pixels(cfg, &v0.pixel_dets, &s, &v0.t_ci_p);
                    println!(
                        "[多视位] 第一视位像素检出 {} 个（只用于挖洞），按融合面重投影得到 {} 个工作点",
                        v0.pixel_dets.len(),
                        p.len()
                    );
                    p
                }
                _ => {
                    println!("[多视位] 第一视位没有像素检出：本次融合不带工作点（可随后走 3.3）");
                    Vec::new()
                }
            };
            Some((s, landed))
        }
        Err(e) => {
            println!("[多视位] 融合拟合失败：{e:#}");
            crate::trace::stage_json(
                "step_18_fused",
                serde_json::json!({"ok": false, "error": format!("{e:#}"), "n_scans": scans.len(), "note": "多视位融合失败（finish）"}),
            );
            None
        }
    };
    println!("[多视位] 完成：{} 个视位（σ̂自适应硬剔除+等权网格融合）", scans.len());
    Ok(out)
}
