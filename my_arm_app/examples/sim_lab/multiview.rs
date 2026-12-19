//! R33 · 多角度马鞍面深度 → 基准面 → 按可信度融合 → 生产拟合 → 相对/绝对精度。
//!
//! **实验代码边界**：噪声、几何渲染、多视角前端与融合在本文件（外围 sim_lab）；
//! 最终拟合一律调用生产 `vision::surface_scan::from_points`（源 `depth`），
//! 单一正面对照还调用生产 `vision::surface_scan::depth_cloud_from_frames` 全链。
//! 不修改任何 `src/` 生产文件。
//!
//! **真值**：基准面 p 系原点在桌面、z 指向相机；工作面为与实机 STL 同一马鞍面
//! `g(x,y)=g0+(x²−y²)/R`，g0=34mm、R=520mm、200×200mm。相机绕目标中心倾斜 α/β（绕 p-X / p-Y）。
//! 绝对误差 = 拟合曲面在自身参数域 90×90 均匀采样后到解析真值鞍面的法向距离（一阶法向，坡度≤21°）；
//! 相对精度 = 拟合内残差（`FitStat`）与多视位在基准面同一网格上的跨视位离散度。

use anyhow::{anyhow, Result};
use my_arm_app::config;
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::surface_scan;
use nalgebra as na;
use serde_json::{json, Value};
use std::path::Path;

use super::common::{quantile, Rnd};
use super::depth_noise::*;

const NFRAMES: usize = 15; // 与生产默认 3 段 × 5 帧一致
const CELL_MM: f64 = 1.0;
const GN: usize = 200; // 基准面融合网格 200×200，覆盖 [-100,100]²

struct ViewGeo {
    label: &'static str,
    alpha: f64,
    beta: f64,
    pose: Pose,
    render: Render,
}

fn view_specs() -> Vec<(&'static str, f64, f64)> {
    vec![
        ("正面(0°,0°)", 0.0, 0.0),
        ("绕p-X轴+15°", 15.0, 0.0),
        ("绕p-X轴-15°", -15.0, 0.0),
        ("绕p-Y轴+15°", 0.0, 15.0),
        ("绕p-Y轴-15°", 0.0, -15.0),
        ("绕p-X轴+25°", 25.0, 0.0),
        ("绕p-X轴-25°", -25.0, 0.0),
        ("绕p-Y轴+25°", 0.0, 25.0),
        ("绕p-Y轴-25°", 0.0, -25.0),
    ]
}

fn build_views(intr: &Intr640) -> Vec<ViewGeo> {
    view_specs()
        .into_iter()
        .map(|(label, a, b)| {
            let pose = pose_of(ViewSpec::new(a, b));
            let render = render_saddle(&pose, intr);
            ViewGeo { label, alpha: a, beta: b, pose, render }
        })
        .collect()
}

/// 单视位单像素的观测记录（供硬阈值剔除消融逐点筛选；只在内存中保留本轮对象像素）。
#[derive(Clone, Copy)]
struct PixelObs {
    cell: u32,
    /// 该观测在深度图上的像素坐标（局部自适应按图像块统计）
    u: u16,
    v: u16,
    x_mm: f32,
    y_mm: f32,
    z_mm: f32,
    /// 该像素15帧样本标准差（mm）——可观测的不信度
    sigma_mm: f32,
    /// 该像素有效帧比例
    valid_frac: f32,
    /// 入射几何权重 q_geo（斜视投影像素面积）
    q_geo: f32,
    /// 时域中位相对几何真值深度的绝对误差（mm）——仅 oracle 上界使用，不是可观测判据
    abs_err_true_mm: f32,
}

/// 一个视位在基准面网格上的加权聚合（以及该视位前端相对几何真值深度的误差）。
struct ViewAgg {
    samples: Vec<PixelObs>,
    /// Σ w·z（m? 用 mm 与权重乘积）
    zsum: Vec<f64>,
    xsum: Vec<f64>,
    ysum: Vec<f64>,
    wsum: Vec<f64>,
    /// 每格被该视位多少个有效像素投中（用于把"信息总量"与"单像素平均可信度"分开）
    counts: Vec<u32>,
    valid_pix: usize,
    front_n: usize,
    front_rmse: f64,
    front_mae: f64,
    front_abs: Vec<f64>,
}

/// 单视位前端：逐像素对 15 帧原始深度取**时域中位**，由原始帧的样本标准差与有效率给出可信度权重；
/// 反投影到 p 系后按 1mm 网格做视位内加权平均。`render.kind==2` 的名义工件轮廓作为各方法共用 ROI。
fn analyze_view(vg: &ViewGeo, frames: &[Vec<u16>], intr: &Intr640) -> ViewAgg {
    let n = frames.len();
    let cells = GN * GN;
    let mut agg = ViewAgg {
        samples: Vec::with_capacity(45000),
        zsum: vec![0.0; cells],
        xsum: vec![0.0; cells],
        ysum: vec![0.0; cells],
        wsum: vec![0.0; cells],
        counts: vec![0u32; cells],
        valid_pix: 0,
        front_n: 0,
        front_rmse: 0.0,
        front_mae: 0.0,
        front_abs: Vec::new(),
    };
    let mut sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let r = &vg.pose.r;
    let c = &vg.pose.c;
    for v in 0..LH {
        for u in 0..LW {
            let idx = v * LW + u;
            if vg.render.kind[idx] != 2 {
                continue; // 共用 ROI：名义工件上表面
            }
            let mut vals: Vec<f64> = Vec::with_capacity(n);
            for f in frames {
                let code = f[idx];
                if code != 0 {
                    vals.push(code as f64 * 0.1);
                }
            }
            if vals.len() < 3 {
                continue;
            }
            let nv = vals.len();
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = if nv % 2 == 1 { vals[nv / 2] } else { 0.5 * (vals[nv / 2 - 1] + vals[nv / 2]) };
            let mean = vals.iter().sum::<f64>() / nv as f64;
            let var = vals.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (nv as f64 - 1.0).max(1.0);
            let sig = var.sqrt();
            let ff = nv as f64 / n as f64;
            // 观测可信度：原始帧样本标准差（粗大误差/高 σ 片区的直接可观测量）+ 有效率
            let w_pix = 1.0 / (sig * sig + 0.25) * ff * ff;
            // 相机像素 → 相机系 → p 系
            let dc = na::Vector3::new((u as f64 - intr.cx) / intr.fx, (v as f64 - intr.cy) / intr.fy, 1.0);
            let dp = r * dc;
            let cosv = (-dp.z / dp.norm()).clamp(0.2, 1.0);
            let q_geo = cosv * cosv; // 斜视投影像素的立体角/面积权重
            let pc = dc * med;
            let pw = c + r * pc;
            // 名义工件范围门（排除尚未剔除干净的严重错误定位）
            if pw.x.abs() > SADDLE_HALF_MM || pw.y.abs() > SADDLE_HALF_MM || pw.z < 0.0 || pw.z > 90.0 {
                continue;
            }
            let ix = (((pw.x + SADDLE_HALF_MM) / CELL_MM).floor() as i64).clamp(0, GN as i64 - 1) as usize;
            let iy = (((pw.y + SADDLE_HALF_MM) / CELL_MM).floor() as i64).clamp(0, GN as i64 - 1) as usize;
            let ci = iy * GN + ix;
            let w = w_pix * q_geo;
            agg.zsum[ci] += w * (pw.z * 0.001);
            agg.xsum[ci] += w * pw.x;
            agg.ysum[ci] += w * pw.y;
            agg.wsum[ci] += w;
            agg.counts[ci] += 1;
            agg.valid_pix += 1;
            let e = med - vg.render.z[idx] as f64;
            agg.samples.push(PixelObs {
                cell: ci as u32,
                u: u as u16,
                v: v as u16,
                x_mm: pw.x as f32,
                y_mm: pw.y as f32,
                z_mm: pw.z as f32,
                sigma_mm: sig as f32,
                valid_frac: ff as f32,
                q_geo: q_geo as f32,
                abs_err_true_mm: e.abs() as f32,
            });
            sq += e * e;
            sum_abs += e.abs();
            agg.front_abs.push(e.abs());
        }
    }
    agg.front_n = agg.front_abs.len();
    agg.front_rmse = (sq / agg.front_n.max(1) as f64).sqrt();
    agg.front_mae = sum_abs / agg.front_n.max(1) as f64;
    agg
}

enum FusionMethod {
    Mean,
    Median,
    Weighted,
    /// 两段式可信度筛选：① 时序方差/有效率/入射角给出每视位每格观测质量；
    /// ② 以跨视位中值为共识中心，剔除偏离超过稳健阈值的不可信视位观测，再对保留观测按质量加权。
    Confidence,
}

struct FusionOut {
    points_m: Vec<na::Vector3<f64>>,
    cells_ge1: usize,
    cells_ge3: usize,
    cross_view_std: Vec<f64>,
}

fn fuse(aggs: &[ViewAgg], idxs: &[usize], method: FusionMethod) -> FusionOut {
    let cells = GN * GN;
    let mut pts = Vec::new();
    let mut ge1 = 0usize;
    let mut ge3 = 0usize;
    let mut spreads = Vec::new();
    // (z_m, 信息量 wsum, 单像素平均质量, x_mm, y_mm)
    let mut zs: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    for c in 0..cells {
        zs.clear();
        for &vi in idxs {
            let a = &aggs[vi];
            let w = a.wsum[c];
            if w > 0.0 {
                let cnt = a.counts[c].max(1) as f64;
                zs.push((a.zsum[c] / w, w, w / cnt, a.xsum[c] / w, a.ysum[c] / w));
            }
        }
        if zs.is_empty() {
            continue;
        }
        ge1 += 1;
        if zs.len() >= 3 {
            ge3 += 1;
        }
        if zs.len() >= 2 {
            let m = zs.iter().map(|t| t.0).sum::<f64>() / zs.len() as f64;
            let var = zs.iter().map(|t| (t.0 - m) * (t.0 - m)).sum::<f64>() / (zs.len() - 1) as f64;
            spreads.push(var.sqrt() * 1000.0);
        }
        let (x, y, z) = match method {
            FusionMethod::Mean => {
                let mut xm = 0.0;
                let mut ym = 0.0;
                for &vi in idxs {
                    let a = &aggs[vi];
                    let w = a.wsum[c];
                    if w > 0.0 {
                        xm += a.xsum[c] / w;
                        ym += a.ysum[c] / w;
                    }
                }
                let k = zs.len() as f64;
                (xm / k * 0.001, ym / k * 0.001, zs.iter().map(|t| t.0).sum::<f64>() / k)
            }
            FusionMethod::Median => {
                let mut zz: Vec<f64> = zs.iter().map(|t| t.0).collect();
                zz.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let k = zz.len();
                let zm = if k % 2 == 1 { zz[k / 2] } else { 0.5 * (zz[k / 2 - 1] + zz[k / 2]) };
                let mut xm = 0.0;
                let mut ym = 0.0;
                for &vi in idxs {
                    let a = &aggs[vi];
                    let w = a.wsum[c];
                    if w > 0.0 {
                        xm += a.xsum[c] / w;
                        ym += a.ysum[c] / w;
                    }
                }
                (xm / k as f64 * 0.001, ym / k as f64 * 0.001, zm)
            }
            FusionMethod::Weighted => {
                let sw: f64 = zs.iter().map(|t| t.1).sum();
                let zw = zs.iter().map(|t| t.1 * t.0).sum::<f64>() / sw;
                let xw = zs.iter().map(|t| t.1 * t.3).sum::<f64>() / sw;
                let yw = zs.iter().map(|t| t.1 * t.4).sum::<f64>() / sw;
                (xw * 0.001, yw * 0.001, zw)
            }
            FusionMethod::Confidence => {
                let m = zs.len();
                let mut zz: Vec<f64> = zs.iter().map(|t| t.0).collect();
                zz.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let z_cons = if m % 2 == 1 { zz[m / 2] } else { 0.5 * (zz[m / 2 - 1] + zz[m / 2]) };
                let resid: Vec<f64> = zs.iter().map(|t| (t.0 - z_cons).abs() * 1000.0).collect();
                let mut rs = resid.clone();
                rs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med_r = quantile(&rs, 0.5);
                // 稳健阈值：正常高斯随机散度约 2.5×(1.4826·MAD)，下限 1.0mm 防止过度剔除
                let tau = (2.5 * 1.4826 * med_r).max(1.0);
                let mut sel: Vec<usize> = (0..m).filter(|&i| resid[i] <= tau).collect();
                if sel.len() < 2 && m >= 2 {
                    let mut order: Vec<usize> = (0..m).collect();
                    order.sort_by(|&i, &j| resid[i].partial_cmp(&resid[j]).unwrap_or(std::cmp::Ordering::Equal));
                    sel = order.into_iter().take(2).collect();
                }
                if sel.is_empty() {
                    sel.push(0);
                }
                // 保留观测按 ① 时序方差/有效率/入射角质量 加权；质量为 0 时退化为等权
                let use_w = sel.iter().map(|&i| zs[i].2).sum::<f64>() > 1e-12;
                let mut sw = 0.0;
                let (mut zw, mut xw, mut yw) = (0.0, 0.0, 0.0);
                for &i in &sel {
                    let w = if use_w { zs[i].2 } else { 1.0 };
                    sw += w;
                    zw += w * zs[i].0;
                    xw += w * zs[i].3;
                    yw += w * zs[i].4;
                }
                (xw / sw * 0.001, yw / sw * 0.001, zw / sw)
            }
        };
        pts.push(na::Vector3::new(x, y, z));
    }
    FusionOut { points_m: pts, cells_ge1: ge1, cells_ge3: ge3, cross_view_std: spreads }
}

/// 硬剔除门：逐视位逐像素先把不可信点完全丢弃（权重置零、不参与任何平均），再融合剩余可靠点。
#[derive(Clone, Copy)]
enum HardGate {
    /// 可观测判据：该像素15帧原始深度样本标准差 σ̂ ≤ 阈值(mm)
    SigmaLe(f64),
    /// 自适应全局门：每视位按自身 σ̂ 分布取分位（保留该视位 keep 比例最低 σ̂ 的点），
    /// 门限夹在 [lo,hi] mm。适合"各视位整体噪声水平不同"（实机新/旧视位 σ 中位 13.6 vs 9.3mm）。
    SigmaQuantile { keep: f64, lo: f64, hi: f64 },
    /// 自适应局部门：先按全局分位门保覆盖率，再按 16×16 图像块统计该视位 σ̂ 的中位与 MAD，
    /// 剔除"相对本块异常高"（σ̂ > 块中位 + 3·1.4826·块MAD + 1mm）的像素。
    SigmaLocalBlock { keep: f64, lo: f64, hi: f64 },
    /// 自适应覆盖率门：在所有视位样本上扫描 τ，取"使基准面网格覆盖率达到 target_cov 的最小
    /// σ̂ 门限"。这才是可部署的形式：不假设固定 mm 门限，也不假设各视位分布相同，
    /// 只要求保留足够的工作面覆盖（如 ≥94%），门限随数据质量自动松紧。
    SigmaCoverage { target_cov: f64, lo: f64, hi: f64 },
    /// 上界参考（oracle）：该像素时域中值相对真值的绝对误差 ≤ 阈值(mm)，仅用于估计“若知道真值能提多少”
    OracleErrLe(f64),
}

/// 通过门限后的融合权重。
#[derive(Clone, Copy, PartialEq)]
enum HardWeight {
    /// 等权：每格只做通过门限点的算术平均
    Equal,
    /// 逆方差×几何×有效率：w=q_geo/(σ̂²+0.25)·有效帧比²，与前端软加权同式但只在通过门限的点内归一化
    InverseVar,
}

/// 每视位每个 16×16 图像块的 σ̂ 中位与 MAD（样本 <8 的块留 NaN）。
fn block_sigma_stats(samples: &[PixelObs]) -> ([f32; 1000], [f32; 1000]) {
    const BW: usize = LW / 16;
    const BH: usize = (LH + 15) / 16;
    let mut buckets: Vec<Vec<f32>> = vec![Vec::new(); BW * BH];
    for s in samples {
        let bx = (s.u as usize / 16).min(BW - 1);
        let by = (s.v as usize / 16).min(BH - 1);
        buckets[by * BW + bx].push(s.sigma_mm);
    }
    let mut med = [f32::NAN; 1000];
    let mut mad = [f32::NAN; 1000];
    for (b, v) in buckets.iter_mut().enumerate() {
        if v.len() < 8 {
            continue;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = v.len();
        let m = if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) };
        let mut dev: Vec<f32> = v.iter().map(|x| (x - m).abs()).collect();
        dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        med[b] = m;
        mad[b] = dev[dev.len() / 2] * 1.4826;
    }
    (med, mad)
}

/// 逐视位硬剔除后融合：每格只由各视位通过门限的像素参与（未过门限点权重严格为0），
/// 可按等权或逆方差加权；不再给坏点任何小权重。
fn hard_fuse(aggs: &[ViewAgg], idxs: &[usize], gate: HardGate, weight: HardWeight) -> FusionOut {
    let cells = GN * GN;
    let mut sz = vec![0.0f64; cells];
    let mut sx = vec![0.0f64; cells];
    let mut sy = vec![0.0f64; cells];
    let mut sw = vec![0.0f64; cells];
    let mut cnt = vec![0u32; cells];
    // 自适应门：每视位自己的门限与局部块统计
    let mut thr: Vec<f64> = vec![f64::INFINITY; aggs.len()];
    let mut blocks: Vec<Option<([f32; 1000], [f32; 1000])>> = vec![None; aggs.len()];
    for &vi in idxs {
        match gate {
            HardGate::SigmaQuantile { keep, lo, hi } | HardGate::SigmaLocalBlock { keep, lo, hi } => {
                let mut v: Vec<f32> = aggs[vi].samples.iter().map(|s| s.sigma_mm).collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let t = if v.is_empty() {
                    hi
                } else {
                    let i = ((v.len() - 1) as f64 * keep.clamp(0.0, 1.0)).round() as usize;
                    (v[i.min(v.len() - 1)] as f64).clamp(lo, hi)
                };
                thr[vi] = t;
                if matches!(gate, HardGate::SigmaLocalBlock { .. }) {
                    blocks[vi] = Some(block_sigma_stats(&aggs[vi].samples));
                }
            }
            HardGate::SigmaCoverage { target_cov, lo, hi } => {
                let first = *idxs.first().unwrap_or(&vi);
                if thr[first].is_finite() {
                    thr[vi] = thr[first];
                } else {
                // 覆盖优先：从最严门限往上放宽，直到网格覆盖达到目标（每档只需一遍样本）
                let cands = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0];
                let mut chosen = hi;
                for t in cands {
                    let mut hit = vec![false; cells];
                    let mut n_hit = 0usize;
                    for &vj in idxs {
                        for s in &aggs[vj].samples {
                            if s.sigma_mm as f64 <= t && !hit[s.cell as usize] {
                                hit[s.cell as usize] = true;
                                n_hit += 1;
                            }
                        }
                    }
                    let cov = n_hit as f64 / cells as f64;
                    if cov >= target_cov {
                        chosen = t.clamp(lo, hi);
                        break;
                    }
                }
                thr[vi] = chosen; // 所有视位共用同一 τ
                }
            }
            _ => {}
        }
    }
    for &vi in idxs {
        for s in &aggs[vi].samples {
            let keep = match gate {
                HardGate::SigmaLe(t) => s.sigma_mm as f64 <= t,
                HardGate::SigmaQuantile { .. } => s.sigma_mm as f64 <= thr[vi],
                HardGate::SigmaCoverage { .. } => s.sigma_mm as f64 <= thr[vi],
                HardGate::SigmaLocalBlock { .. } => {
                    if s.sigma_mm as f64 > thr[vi] {
                        false
                    } else {
                        match &blocks[vi] {
                            Some((med, mad)) => {
                                let bx = (s.u as usize / 16).min(39);
                                let by = (s.v as usize / 16).min(24);
                                let bi = by * 40 + bx;
                                let m = med[bi] as f64;
                                let d = mad[bi] as f64;
                                if m.is_finite() && d.is_finite() {
                                    s.sigma_mm as f64 <= m + 3.0 * d + 1.0
                                } else {
                                    true
                                }
                            }
                            None => true,
                        }
                    }
                }
                HardGate::OracleErrLe(t) => s.abs_err_true_mm as f64 <= t,
            };
            if !keep {
                continue;
            }
            let w = match weight {
                HardWeight::Equal => 1.0,
                HardWeight::InverseVar => {
                    let sg = s.sigma_mm as f64;
                    let ff = s.valid_frac as f64;
                    s.q_geo as f64 / (sg * sg + 0.25) * ff * ff
                }
            };
            let c = s.cell as usize;
            sz[c] += w * s.z_mm as f64 * 0.001;
            sx[c] += w * s.x_mm as f64;
            sy[c] += w * s.y_mm as f64;
            sw[c] += w;
            cnt[c] += 1;
        }
    }
    let mut pts = Vec::new();
    let mut ge1 = 0usize;
    let mut ge3 = 0usize;
    for c in 0..cells {
        if cnt[c] == 0 || sw[c] <= 0.0 {
            continue;
        }
        ge1 += 1;
        if cnt[c] >= 3 {
            ge3 += 1;
        }
        pts.push(na::Vector3::new(sx[c] / sw[c] * 0.001, sy[c] / sw[c] * 0.001, sz[c] / sw[c]));
    }
    FusionOut { points_m: pts, cells_ge1: ge1, cells_ge3: ge3, cross_view_std: Vec::new() }
}

fn pcts(v: &[f64], qs: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    qs.iter().map(|&q| if s.is_empty() { f64::NAN } else { quantile(&s, q) }).collect()
}

// ---------------- 交叉模型精炼（二次隐式 vs 全局 NURBS） ----------------

/// 两种候选模型的一次拟合结果。`resid` 与输入点同序，单位 mm。
struct ModelFit {
    kind: &'static str,
    body_rms: f64,
    rms: f64,
    resid: Vec<f64>,
}

fn fit_quadric_model(pts: &[na::Vector3<f64>], t_b_p: [f64; 7]) -> Option<ModelFit> {
    let iso = my_arm_app::public::geom::pose7_to_iso(&t_b_p).ok()?;
    let inv = iso.inverse();
    let f = my_arm_app::planning::surface::fit_patch(pts, t_b_p, "depth").ok()?;
    let mut resid = Vec::with_capacity(pts.len());
    for q in pts {
        let l = inv.transform_point(&na::Point3::from(*q)).coords;
        resid.push(my_arm_app::planning::surface::signed_distance(&f.params, &l)? * 1000.0);
    }
    Some(ModelFit { kind: "quadric", body_rms: f.fit.rms_body_mm, rms: f.fit.rms_mm, resid })
}

fn fit_nurbs_model(pts: &[na::Vector3<f64>], t_b_p: [f64; 7], ctrl: f64) -> Option<ModelFit> {
    let s = surface_scan::from_global_nurbs(pts, t_b_p, "r33_cross", "r33_saddle", ctrl, "depth", None).ok()?;
    let patch = s.patches.first()?;
    let resid = surface_scan::nurbs_residuals(&s, pts, t_b_p)?;
    Some(ModelFit { kind: "nurbs", body_rms: patch.fit.rms_body_mm, rms: patch.fit.rms_mm, resid })
}

/// 稳健剔点阈值：τ=clamp(3·1.4826·median|e|, floor, cap)。
fn robust_trim_tau(resid: &[f64], floor: f64, cap: f64) -> f64 {
    let mut a: Vec<f64> = resid.iter().map(|x| x.abs()).collect();
    a.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if a.is_empty() {
        return floor;
    }
    let med = a[a.len() / 2];
    (3.0 * 1.4826 * med).max(floor).min(cap)
}

/// 同时拟合并交叉剔点。`trim_source`：`"other"` = 用较差模型的残差剔点（用户要求的方案），
/// `"best"` = 用较优模型残差剔点（对照）。每轮都重新拟合并重选，返回最终点集、逐轮记录与选择。
fn cross_refine(
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    ctrl: f64,
    trim_source: &str,
    rounds: usize,
) -> (Vec<na::Vector3<f64>>, Vec<Value>, String) {
    let mut cur: Vec<na::Vector3<f64>> = pts.to_vec();
    let mut log: Vec<Value> = Vec::new();
    let mut best_kind = String::from("none");
    for it in 0..=rounds {
        let q = fit_quadric_model(&cur, t_b_p);
        let n = fit_nurbs_model(&cur, t_b_p, ctrl);
        let (best, other) = match (&q, &n) {
            (Some(q), Some(n)) => {
                if q.body_rms <= n.body_rms {
                    ("quadric", "nurbs")
                } else {
                    ("nurbs", "quadric")
                }
            }
            (Some(_), None) => ("quadric", ""),
            (None, Some(_)) => ("nurbs", "quadric"),
            (None, None) => break,
        };
        best_kind = best.to_string();
        let pick = |k: &str| -> Option<&ModelFit> {
            if k == "quadric" {
                q.as_ref()
            } else if k == "nurbs" {
                n.as_ref()
            } else {
                None
            }
        };
        log.push(json!({
            "iter": it, "n": cur.len(), "best": best,
            "quadric_body_rms": q.as_ref().map(|x| x.body_rms),
            "nurbs_body_rms": n.as_ref().map(|x| x.body_rms),
            "quadric_rms": q.as_ref().map(|x| x.rms),
            "nurbs_rms": n.as_ref().map(|x| x.rms),
        }));
        if it == rounds {
            return (cur, log, best_kind);
        }
        let src = pick(if trim_source == "best" { best } else { other });
        let Some(ts) = src else { break };
        let tau = robust_trim_tau(&ts.resid, 2.0, 8.0);
        let keep: Vec<na::Vector3<f64>> = cur
            .iter()
            .zip(ts.resid.iter())
            .filter(|(_, e)| e.abs() <= tau)
            .map(|(p, _)| *p)
            .collect();
        log.push(json!({"iter": it, "trim_by": if trim_source == "best" { best } else { other },
            "tau_mm": tau, "keep": keep.len(), "from": cur.len()}));
        if keep.len() < 16 || (keep.len() as f64) < 0.35 * (cur.len() as f64) {
            log.push(json!({"iter": it, "trim_stop": true, "keep": keep.len()}));
            return (cur, log, best_kind);
        }
        cur = keep;
    }
    (cur, log, best_kind)
}

/// 生产抽稀同口径：等步长最多保留 5000 点（生产 `thin` 用网格抽稀；这里保持确定性）。
fn thin_points(pts: &[na::Vector3<f64>], max: usize) -> Vec<na::Vector3<f64>> {
    if pts.len() <= max {
        return pts.to_vec();
    }
    let step = (pts.len() as f64 / max as f64).ceil() as usize;
    pts.iter().step_by(step.max(1)).copied().collect()
}

/// 原始（未拟合）3D 点相对解析鞍面的法向误差统计——检验前端/融合在数据点上的绝对偏差。
fn raw_metrics(points_m: &[na::Vector3<f64>]) -> Value {
    let mut d = Vec::new();
    let mut outside = 0usize;
    for p in points_m {
        let (x, y, z) = (p.x * 1000.0, p.y * 1000.0, p.z * 1000.0);
        if x.abs() > SADDLE_HALF_MM + 1e-9 || y.abs() > SADDLE_HALF_MM + 1e-9 || z < 0.0 || z > 90.0 {
            outside += 1;
            continue;
        }
        let gx = 2.0 * x / SADDLE_R_MM;
        let gy = -2.0 * y / SADDLE_R_MM;
        let dn = (z - saddle_height_mm(x, y)) / (1.0 + gx * gx + gy * gy).sqrt();
        d.push(dn);
    }
    if d.is_empty() {
        return json!({"n_fit": 0});
    }
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
    let abs: Vec<f64> = d.iter().map(|x| x.abs()).collect();
    let q = pcts(&abs, &[0.5, 0.95]);
    json!({"raw_n": d.len(), "raw_outside": outside, "raw_bias_mm": mean, "raw_rms_mm": rms, "raw_p50_abs_mm": q[0], "raw_p95_abs_mm": q[1]})
}

/// 拟合并对照解析真值。`export_surface` 非空时同时把 90×90 的法向误差写 CSV。
fn fit_and_eval(points_m: &[na::Vector3<f64>], curv: f64, ctrl: f64, export_surface: Option<&Path>) -> Result<Value> {
    surface_scan::set_nurbs_curv_lambda(curv);
    surface_scan::set_nurbs_ctrl_mm(ctrl);
    surface_scan::set_nurbs_tik0(1e-3);
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut out = raw_metrics(points_m);
    let surf: Surface = surface_scan::from_points(points_m, t_b_p, "r33_sim", "r33_saddle", "depth")?;
    let p = surf.patches.first().ok_or_else(|| anyhow!("拟合结果无 patch"))?;
    let fs = &p.fit;
    let obj = out.as_object_mut().unwrap();
    obj.insert("fit_n".into(), json!(fs.n));
    obj.insert("fit_rms_mm".into(), json!(fs.rms_mm));
    obj.insert("fit_rms_body_mm".into(), json!(fs.rms_body_mm));
    obj.insert("fit_p50_mm".into(), json!(fs.p50_mm));
    obj.insert("fit_p95_mm".into(), json!(fs.p95_mm));
    obj.insert("fit_max_mm".into(), json!(fs.max_mm));
    obj.insert("fit_mean_signed_mm".into(), json!(fs.mean_signed_mm));
    obj.insert("fit_outlier_frac".into(), json!(fs.outlier_frac));
    obj.insert("domain_mm".into(), json!(p.domain));
    obj.insert("is_nurbs".into(), json!(p.nurbs.is_some()));
    let Some(nb) = &p.nurbs else {
        // 融合后数据足够准，生产 `from_points` 会走 10 参数单片二次隐式（鞍面正属于二次曲面）；
        // 这是合法且更低自由度的结果，按 `Surface::point_at` 在同一真值定义域均匀采样评估。
        let q = eval_quadric_surface(&surf, export_surface)?;
        if let Some(qo) = q.as_object() {
            for (k, val) in qo {
                obj.insert(k.clone(), val.clone());
            }
        }
        return Ok(out);
    };
    let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
    let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
    if nu < 4 || nv < 4 || nb.ctrl.len() != nu * nv {
        return Err(anyhow!("控制网尺寸不一致（{nu}×{nv}，ctrl {}）", nb.ctrl.len()));
    }
    obj.insert("nurbs_nu".into(), json!(nu));
    obj.insert("nurbs_nv".into(), json!(nv));
    // 控制点二阶差分（mm，诊断过拟合/过平滑）
    let mut d2: Vec<f64> = Vec::new();
    for j in 0..nv {
        for i in 0..nu {
            let m = j * nu + i;
            if i >= 1 && i + 1 < nu {
                d2.push((nb.ctrl[m - 1][2] - 2.0 * nb.ctrl[m][2] + nb.ctrl[m + 1][2]).abs() * 1000.0);
            }
            if j >= 1 && j + 1 < nv {
                d2.push((nb.ctrl[(j - 1) * nu + i][2] - 2.0 * nb.ctrl[m][2] + nb.ctrl[(j + 1) * nu + i][2]).abs() * 1000.0);
            }
        }
    }
    if !d2.is_empty() {
        let q = pcts(&d2, &[0.5, 0.95, 1.0]);
        obj.insert("ctrl_d2_p50_p95_max_mm".into(), json!(q));
    }
    // 曲面本身均匀采样 90×90（与 _stl_icp_check 同口径：按张量基函数直接求值）
    const G: usize = 90;
    let mut dn = Vec::with_capacity(G * G);
    let mut vert = Vec::with_capacity(G * G);
    let mut outside = 0usize;
    let mut csv = if export_surface.is_some() { Some(String::new()) } else { None };
    if let Some(c) = csv.as_mut() {
        c.push_str("x_mm,y_mm,z_fit_mm,z_true_mm,dz_vert_mm,dn_normal_mm\n");
    }
    for gi in 0..G {
        for gj in 0..G {
            let s = gi as f64 / (G - 1) as f64;
            let t = gj as f64 / (G - 1) as f64;
            let bu = surface_scan::basis_at(&nb.knots_u, nb.deg[0], nu, s);
            let bv = surface_scan::basis_at(&nb.knots_v, nb.deg[1], nv, t);
            let (mut sw, mut zw, mut xw, mut yw) = (0.0, 0.0, 0.0, 0.0);
            for &(ii, wi) in &bu {
                for &(jj, wj) in &bv {
                    let cc = nb.ctrl[jj * nu + ii];
                    let w = wi * wj;
                    sw += w * cc[3];
                    xw += w * cc[0];
                    yw += w * cc[1];
                    zw += w * cc[2];
                }
            }
            if sw.abs() < 1e-12 {
                continue;
            }
            let x = xw / sw * 1000.0;
            let y = yw / sw * 1000.0;
            let z = zw / sw * 1000.0;
            if x.abs() > SADDLE_HALF_MM + 0.5 || y.abs() > SADDLE_HALF_MM + 0.5 || z < -50.0 || z > 150.0 {
                outside += 1;
                continue;
            }
            let zt = saddle_height_mm(x, y);
            let gx = 2.0 * x / SADDLE_R_MM;
            let gy = -2.0 * y / SADDLE_R_MM;
            let nrm = (1.0 + gx * gx + gy * gy).sqrt();
            let ez = z - zt;
            let d = ez / nrm;
            dn.push(d);
            vert.push(ez);
            if let Some(c) = csv.as_mut() {
                c.push_str(&format!("{x:.3},{y:.3},{z:.4},{zt:.4},{ez:.4},{d:.4}\n"));
            }
        }
    }
    if let Some(c) = csv.as_ref() {
        if let Some(path) = export_surface {
            if let Some(par) = path.parent() {
                std::fs::create_dir_all(par)?;
            }
            std::fs::write(path, c)?;
        }
    }
    if dn.is_empty() {
        return Err(anyhow!("拟合曲面在真值定义域内无有效采样点"));
    }
    let mean = dn.iter().sum::<f64>() / dn.len() as f64;
    let rms = (dn.iter().map(|x| x * x).sum::<f64>() / dn.len() as f64).sqrt();
    let centered = (dn.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / dn.len() as f64).sqrt();
    let abs: Vec<f64> = dn.iter().map(|x| x.abs()).collect();
    let q = pcts(&abs, &[0.5, 0.95, 0.99, 1.0]);
    let vr = (vert.iter().map(|x| x * x).sum::<f64>() / vert.len() as f64).sqrt();
    obj.insert("surf_n".into(), json!(dn.len()));
    obj.insert("surf_outside_true_domain".into(), json!(outside));
    obj.insert("surf_rms_mm".into(), json!(rms));
    obj.insert("surf_rms_centered_mm".into(), json!(centered));
    obj.insert("surf_bias_mm".into(), json!(mean));
    obj.insert("surf_p50_abs_mm".into(), json!(q[0]));
    obj.insert("surf_p95_abs_mm".into(), json!(q[1]));
    obj.insert("surf_p99_abs_mm".into(), json!(q[2]));
    obj.insert("surf_max_abs_mm".into(), json!(q[3]));
    obj.insert("vert_rms_mm".into(), json!(vr));
    Ok(out)
}

fn row_with_common(scenario: &str, mode: NoiseMode, method: &str, nviews: usize, views: &str, frames: usize) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("scenario".into(), json!(scenario));
    m.insert("mode".into(), json!(format!("{mode:?}")));
    m.insert("method".into(), json!(method));
    m.insert("n_views".into(), json!(nviews));
    m.insert("views".into(), json!(views));
    m.insert("frames_per_view".into(), json!(frames));
    m
}

fn finalize_row(mut m: serde_json::Map<String, Value>, res: Result<Value>) -> Value {
    match res {
        Ok(v) => {
            if let Some(o) = v.as_object() {
                for (k, val) in o {
                    m.insert(k.clone(), val.clone());
                }
            }
            m.insert("ok".into(), json!(true));
        }
        Err(e) => {
            m.insert("ok".into(), json!(false));
            m.insert("error".into(), json!(format!("{e:#}")));
        }
    }
    Value::Object(m)
}

/// 生产入口 `r33fusion`：所有场景/视位/方法的结果落 `out/fusion/`。
pub fn r33fusion(out: &Path) -> Result<String> {
    let cfg_arc = config::config();
    let cfg: config::AppConfig = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    let curv = cfg.vision.camera.depth.nurbs_curv_k;
    let ctrl = 20.0;
    let dir = out.join("fusion");
    std::fs::create_dir_all(&dir)?;
    let views = build_views(&intr);
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    // 场景：(名, 模式)
    let scenes: [(&str, NoiseMode); 5] = [
        ("S0-理想无噪声", NoiseMode::Clean),
        ("S1-基线噪声_无区域不可信", NoiseMode::Baseline),
        ("S2-轻度区域不可信_对标纸盒工件", NoiseMode::Mild),
        ("S3-重度区域不可信_实测结构校准V2", NoiseMode::SevereV2),
        ("S4-重度+视差层跳变_离散层混合V3", NoiseMode::SevereV3),
    ];
    let mut rows: Vec<Value> = Vec::new();
    let mut front_rows: Vec<Value> = Vec::new();
    for (si, (sname, mode)) in scenes.iter().enumerate() {
        eprintln!("[r33fusion] 场景 {sname} ...");
        let model = NoiseModel::for_mode(*mode);
        let mut aggs: Vec<ViewAgg> = Vec::with_capacity(views.len());
        let mut fronto_frames: Option<Vec<Vec<u16>>> = None;
        for (vi, vg) in views.iter().enumerate() {
            let seed = 0x5233_3300u64 ^ ((si as u64 + 1) * 0x9E37_79B9_7F4A_7C15) ^ ((vi as u64 + 1) * 7919);
            let mut eng = NoiseEngine::new(model.clone(), &vg.render, seed);
            let mut frames: Vec<Vec<u16>> = Vec::with_capacity(NFRAMES);
            for _ in 0..NFRAMES {
                frames.push(eng.next_depth());
            }
            let a = analyze_view(vg, &frames, &intr);
            let fq = pcts(&a.front_abs, &[0.5, 0.95, 0.99]);
            front_rows.push(json!({
                "scenario": sname, "view": vg.label, "alpha_deg": vg.alpha, "beta_deg": vg.beta,
                "object_pixels_used": a.front_n, "temporal_median_rmse_vs_true_mm": a.front_rmse, "mae_mm": a.front_mae,
                "abs_p50_mm": fq[0], "abs_p95_mm": fq[1], "abs_p99_mm": fq[2], "grid_cells_filled": a.wsum.iter().filter(|&&w| w > 0.0).count(),
            }));
            if vi == 0 {
                fronto_frames = Some(frames);
            }
            aggs.push(a);
        }
        let fronto = &views[0];
        // ---------- 单一正面对照 ①：生产全链 depth_cloud_from_frames → from_points ----------
        {
            let mut m = row_with_common(sname, *mode, "单视位-生产全链(含时域MAD降噪/域提取)", 1, fronto.label, NFRAMES);
            let res = (|| -> Result<Value> {
                let frames = fronto_frames.as_ref().ok_or_else(|| anyhow!("缺正面帧"))?;
                let mut cfg2 = cfg.clone();
                let diag = dir.join("diag");
                std::fs::create_dir_all(&diag)?;
                cfg2.paths.vision_calib_dir = diag.to_string_lossy().to_string();
                cfg2.vision.screw.mask_enable = false;
                surface_scan::set_nurbs_curv_lambda(curv);
                surface_scan::set_nurbs_ctrl_mm(ctrl);
                surface_scan::set_nurbs_tik0(1e-3);
                let iso = pose_to_iso(&fronto.pose);
                let mut k = 0usize;
                let scan = surface_scan::depth_cloud_from_frames(
                    &cfg2,
                    iso,
                    t_b_p,
                    None,
                    || {
                        if k >= frames.len() {
                            return None;
                        }
                        let f = frame_from_latent(&frames[k], k);
                        k += 1;
                        Some(f)
                    },
                    || {},
                )?;
                let mut out = raw_metrics(&scan.points);
                let surf = surface_scan::from_points(&scan.points, t_b_p, "r33_prod", "r33_saddle", "depth")?;
                if let Some(p) = surf.patches.first() {
                    let fs = &p.fit;
                    let o = out.as_object_mut().unwrap();
                    o.insert("fit_n".into(), json!(fs.n));
                    o.insert("fit_rms_mm".into(), json!(fs.rms_mm));
                    o.insert("fit_rms_body_mm".into(), json!(fs.rms_body_mm));
                    o.insert("fit_p50_mm".into(), json!(fs.p50_mm));
                    o.insert("fit_p95_mm".into(), json!(fs.p95_mm));
                    o.insert("fit_max_mm".into(), json!(fs.max_mm));
                    o.insert("fit_mean_signed_mm".into(), json!(fs.mean_signed_mm));
                    o.insert("fit_outlier_frac".into(), json!(fs.outlier_frac));
                    o.insert("is_nurbs".into(), json!(p.nurbs.is_some()));
                }
                // 对生产全链输出的面也做独立解析真值采样评估
                let eval = fit_eval_surface_only(&surf, None)?;
                let o = out.as_object_mut().unwrap();
                for (k, v) in eval.as_object().unwrap() {
                    o.insert(k.clone(), v.clone());
                }
                Ok(out)
            })();
            rows.push(finalize_row(m, res));
        }
        // ---------- 对照 ②：单视位仅用本实验前端（时域中位）+ 生产 from_points ----------
        {
            let m = row_with_common(sname, *mode, "单视位-时域中值+生产拟合(正面)", 1, fronto.label, NFRAMES);
            let fo = fuse(&aggs, &[0], FusionMethod::Weighted);
            let mut m = m;
            m.insert("cells_filled".into(), json!(fo.cells_ge1));
            let res = fit_and_eval(&fo.points_m, curv, ctrl, None);
            rows.push(finalize_row(m, res));
        }
        // ---------- 多角度：累积视位数 + 三类融合规则（9 视位全量） ----------
        let sets: [(&str, &str, Vec<usize>, FusionMethod); 8] = [
            ("3视位(正面+绕X±15°)", "可信度筛选融合", vec![0, 1, 2], FusionMethod::Confidence),
            ("5视位(正面+绕X/Y±15°)", "可信度筛选融合", vec![0, 1, 2, 3, 4], FusionMethod::Confidence),
            ("9视位(正面+绕X/Y±15°±25°)", "可信度筛选融合", (0..9).collect(), FusionMethod::Confidence),
            ("3视位(正面+绕X±15°)", "逐像素逆方差加权(消融)", vec![0, 1, 2], FusionMethod::Weighted),
            ("9视位(正面+绕X/Y±15°±25°)", "逐像素逆方差加权(消融)", (0..9).collect(), FusionMethod::Weighted),
            ("9视位(正面+绕X/Y±15°±25°)", "等权均值", (0..9).collect(), FusionMethod::Mean),
            ("9视位(正面+绕X/Y±15°±25°)", "跨视位中值", (0..9).collect(), FusionMethod::Median),
            ("5视位(正面+绕X/Y±15°)", "等权均值", vec![0, 1, 2, 3, 4], FusionMethod::Mean),
        ];
        for (setlabel, mlabel, idxs, method) in sets {
            let fo = fuse(&aggs, &idxs, method);
            let mut m = row_with_common(sname, *mode, &format!("多视位-{mlabel}"), idxs.len(), setlabel, NFRAMES);
            m.insert("cells_filled".into(), json!(fo.cells_ge1));
            m.insert("cells_ge3views".into(), json!(fo.cells_ge3));
            let q = pcts(&fo.cross_view_std, &[0.5, 0.9]);
            m.insert("cross_view_std_p50_mm".into(), json!(q[0]));
            m.insert("cross_view_std_p90_mm".into(), json!(q[1]));
            let export = if idxs.len() == 9 && matches!(mode, NoiseMode::SevereV2 | NoiseMode::SevereV3) && mlabel == "可信度筛选融合" {
                Some(dir.join(format!("surf_S3_{}_confidence9.csv", if *mode == NoiseMode::SevereV3 { "v3" } else { "v2" })))
            } else if idxs.len() == 9 && *mode == NoiseMode::Mild && mlabel == "可信度筛选融合" {
                Some(dir.join("surf_S2_mild_confidence9.csv"))
            } else if idxs.len() == 9 && *mode == NoiseMode::Baseline && mlabel == "等权均值" {
                Some(dir.join("surf_S1_baseline_mean9.csv"))
            } else {
                None
            };
            let res = fit_and_eval(&fo.points_m, curv, ctrl, export.as_deref());
            rows.push(finalize_row(m, res));
        }
        // ---------- 硬剔除实验（V2/V3 重度档）：各视位不可信像素完全剔除，再对剩余点融合 ----------
        if matches!(mode, NoiseMode::SevereV2 | NoiseMode::SevereV3) {
            let all: Vec<usize> = (0..9).collect();
            let mut gates: Vec<(String, HardGate, HardWeight)> = Vec::new();
            for t in [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0] {
                gates.push((format!("硬剔除-可观测时域σ≤{t:.0}mm后等权融合"), HardGate::SigmaLe(t), HardWeight::Equal));
            }
            for t in [0.5, 1.0, 2.0, 3.0, 5.0] {
                gates.push((format!("oracle上界-真值误差|e|≤{t:.1}mm硬剔除后等权融合"), HardGate::OracleErrLe(t), HardWeight::Equal));
            }
            for (label, gate, w) in gates {
                let fo = hard_fuse(&aggs, &all, gate, w);
                let mut m = row_with_common(sname, *mode, &label, 9, "全部9视位·仅保留过门限像素·等权", NFRAMES);
                m.insert("cells_filled".into(), json!(fo.cells_ge1));
                m.insert("cells_filled_pct".into(), json!(100.0 * fo.cells_ge1 as f64 / (GN * GN) as f64));
                m.insert("raw_points_passed".into(), json!(fo.points_m.len()));
                let res = if fo.points_m.len() >= 16 {
                    fit_and_eval(&fo.points_m, curv, ctrl, None)
                } else {
                    Err(anyhow!("通过硬门限的像素过少（{}个），不足以拟合", fo.points_m.len()))
                };
                rows.push(finalize_row(m, res));
            }
            // ---------- 改进①：自适应门限；改进②：门限内加权；改进③：双模型竞争+交叉剔点 ----------
            let adv: Vec<(&str, HardGate, HardWeight)> = vec![
                ("自适应-覆盖率优先≥97%+等权", HardGate::SigmaCoverage { target_cov: 0.97, lo: 2.0, hi: 20.0 }, HardWeight::Equal),
                ("自适应-覆盖率优先≥94%+等权", HardGate::SigmaCoverage { target_cov: 0.94, lo: 2.0, hi: 20.0 }, HardWeight::Equal),
                ("自适应-覆盖率优先≥90%+等权", HardGate::SigmaCoverage { target_cov: 0.90, lo: 2.0, hi: 20.0 }, HardWeight::Equal),
                ("自适应-每视位σ分位保60%+等权", HardGate::SigmaQuantile { keep: 0.60, lo: 2.0, hi: 20.0 }, HardWeight::Equal),
                ("自适应-每视位σ分位保75%+等权", HardGate::SigmaQuantile { keep: 0.75, lo: 2.0, hi: 20.0 }, HardWeight::Equal),
                ("σ≤6mm硬剔除+逆方差加权", HardGate::SigmaLe(6.0), HardWeight::InverseVar),
                ("自适应-覆盖率优先≥94%+逆方差加权", HardGate::SigmaCoverage { target_cov: 0.94, lo: 2.0, hi: 20.0 }, HardWeight::InverseVar),
            ];
            for (label, gate, w) in adv {
                let fo = hard_fuse(&aggs, &all, gate, w);
                let mut m = row_with_common(sname, *mode, label, 9, "全部9视位·自适应门限内融合", NFRAMES);
                m.insert("cells_filled".into(), json!(fo.cells_ge1));
                m.insert("cells_filled_pct".into(), json!(100.0 * fo.cells_ge1 as f64 / (GN * GN) as f64));
                m.insert("cells_ge3views".into(), json!(fo.cells_ge3));
                m.insert("raw_points_passed".into(), json!(fo.points_m.len()));
                let res = if fo.points_m.len() >= 16 {
                    fit_and_eval(&fo.points_m, curv, ctrl, None)
                } else {
                    Err(anyhow!("覆盖不足（{}格）", fo.points_m.len()))
                };
                rows.push(finalize_row(m, res));
            }
            // 改进③的基座：自适应局部门+逆方差（前面已跑，这里重算一次点集喂给交叉精炼）
            surface_scan::set_nurbs_curv_lambda(curv);
            surface_scan::set_nurbs_ctrl_mm(ctrl);
            let base = hard_fuse(
                &aggs,
                &all,
                HardGate::SigmaLe(6.0),
                HardWeight::Equal,
            );
            let base_pts = thin_points(&base.points_m, 5000);
            for (label, src, rounds) in [
                ("双模型竞争+交叉剔点2轮(用较好模型残差)", "best", 2usize),
                ("双模型竞争+交叉剔点2轮(用另一模型残差,对照)", "other", 2usize),
                ("双模型竞争-只选优不剔点(对照)", "other", 0usize),
            ] {
                let (pts, log, best) = cross_refine(&base_pts, t_b_p, ctrl, src, rounds);
                let mut m = row_with_common(sname, *mode, label, 9, "基座=σ≤6mm硬剔除等权", NFRAMES);
                m.insert("cells_filled".into(), json!(base.cells_ge1));
                m.insert("fit_input_n".into(), json!(pts.len()));
                m.insert("cross_final_model".into(), json!(best));
                m.insert("cross_rounds".into(), json!(log));
                let res = if pts.len() >= 16 {
                    fit_and_eval(&pts, curv, ctrl, None)
                } else {
                    Err(anyhow!("交叉精炼后点太少（{}）", pts.len()))
                };
                rows.push(finalize_row(m, res));
            }
        }
    }
    std::fs::write(dir.join("fusion_metrics.json"), serde_json::to_string_pretty(&rows)?)?;
    std::fs::write(dir.join("frontend_views.json"), serde_json::to_string_pretty(&front_rows)?)?;
    // CSV 扁平表
    let keys = ["scenario", "mode", "method", "n_views", "views", "frames_per_view", "ok", "cells_filled", "cells_filled_pct", "raw_points_passed", "fit_input_n", "cross_final_model", "cells_ge3views", "cross_view_std_p50_mm", "cross_view_std_p90_mm", "raw_n", "raw_bias_mm", "raw_rms_mm", "raw_p50_abs_mm", "raw_p95_abs_mm", "fit_n", "fit_rms_mm", "fit_rms_body_mm", "fit_p50_mm", "fit_p95_mm", "fit_mean_signed_mm", "fit_outlier_frac", "is_nurbs", "nurbs_nu", "nurbs_nv", "surf_n", "surf_rms_mm", "surf_rms_centered_mm", "surf_bias_mm", "surf_p50_abs_mm", "surf_p95_abs_mm", "surf_p99_abs_mm", "surf_max_abs_mm", "vert_rms_mm", "error"];
    let mut csv = String::new();
    csv.push_str(&keys.join(","));
    csv.push('\n');
    for r in &rows {
        let mut cells = Vec::new();
        for k in keys {
            let v = r.get(k);
            let s = match v {
                Some(Value::String(s)) => format!("\"{}\"", s.replace('"', "\"\"")),
                Some(Value::Null) | None => String::new(),
                Some(x) => x.to_string(),
            };
            cells.push(s);
        }
        csv.push_str(&cells.join(","));
        csv.push('\n');
    }
    std::fs::write(dir.join("fusion_metrics.csv"), csv)?;
    // 人类可读的 Markdown 由 Rust 输出核心表（图与综合讨论由分析报告另写）
    let mut md = String::from("### R33 · 多角度马鞍面基准面融合与生产拟合\n\n");
    md.push_str("真值：`g(x,y)=34.0+(x²−y²)/520` mm（200×200mm，与实机 STL 同形）；每视位 15 帧 640×400 潜帧（2×2 复制打包）；最终拟合调用生产 `surface_scan::from_points`（源 depth，NURBS 曲率惩罚 k=10，控制间距20mm）。\n\n");
    md.push_str("| 场景 | 方法 | 视位数 | 拟合点数 | 内残差 rms / 主体 / 有符号偏置 (mm) | 曲面 vs 真值：法向 RMS / 偏置 / P95 / Max (mm) | 竖向RMS (mm) | 数据点 vs 真值 RMS (mm) | 备注 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for r in &rows {
        let g = |k: &str| r.get(k);
        let f = |k: &str, n: usize| match g(k) {
            Some(x) if x.is_number() => format!("{:.*}", n, x.as_f64().unwrap()),
            _ => "—".into(),
        };
        let ok = g("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        if ok {
            md.push_str(&format!(
                "| {} | {} | {} | {} | {} / {} / {} | **{}** / {} / {} / {} | {} | {} | {} |\n",
                g("scenario").unwrap().as_str().unwrap(), g("method").unwrap().as_str().unwrap(), f("n_views", 0),
                f("fit_n", 0), f("fit_rms_mm", 3), f("fit_rms_body_mm", 3), f("fit_mean_signed_mm", 3),
                f("surf_rms_mm", 3), f("surf_bias_mm", 3), f("surf_p95_abs_mm", 3), f("surf_max_abs_mm", 3),
                f("vert_rms_mm", 3), f("raw_rms_mm", 3),
                match g("cross_view_std_p50_mm") { Some(x) if x.is_number() => format!("跨视位σ中位 {}mm", f("cross_view_std_p50_mm", 3)), _ => "单视位/生产链".into() }
            ));
        } else {
            let e = g("error").and_then(|v| v.as_str()).unwrap_or("失败").replace('\n', " ").chars().take(90).collect::<String>();
            md.push_str(&format!("| {} | {} | {} | — | — | — | — | — | 失败：{e} |\n", g("scenario").unwrap().as_str().unwrap(), g("method").unwrap().as_str().unwrap(), f("n_views", 0)));
        }
    }
    md.push_str("\n- 相对精度看 `拟合内残差` 与 `跨视位 σ`（相对自身/相互一致性）；绝对精度看 `曲面 vs 真值`（不 ICP、不做任何刚体配准，直接在同一基准面比较）以及 `数据点 vs 真值`。\n");
    md.push_str("- `S0` 为几何/拟合链无噪声对照；`S1` 只有基线时空红噪声+固定系统面形；`S2/S3` 在工件轮廓内叠加区域性高不可信度重尾飞点、缺测与随风险偏置，只有 `S3` 对标本机新视位实机工件噪声。\n");
    Ok(md)
}

/// 二次隐式面（生产 `from_points` 低自由度路径）的绝对精度评估：
/// 在拟合定义域与工件名义足迹的交集上取 90×90 均匀横向网格，用生产 `Surface::point_at(x,y)` 求高度，
/// 再与解析马鞍面比较。与 NURBS 路径一样不 ICP、不做任何配准。
fn eval_quadric_surface(surf: &Surface, export_surface: Option<&Path>) -> Result<Value> {
    let p = surf.patches.first().ok_or_else(|| anyhow!("无 patch"))?;
    let d = &p.domain;
    let x0 = d[0].max(-100.0).min(100.0);
    let x1 = d[1].min(100.0).max(-100.0);
    let y0 = d[2].max(-100.0).min(100.0);
    let y1 = d[3].min(100.0).max(-100.0);
    if !(x1 > x0 && y1 > y0) {
        return Err(anyhow!("二次面定义域与真值足迹无交集：{d:?}"));
    }
    const G: usize = 90;
    let mut dn = Vec::new();
    let mut vert = Vec::new();
    let mut fails = 0usize;
    let mut outside = 0usize;
    let mut csv = export_surface.map(|_| String::from("x_mm,y_mm,z_fit_mm,z_true_mm,dz_vert_mm,dn_normal_mm\n"));
    for gi in 0..G {
        let x = x0 + (x1 - x0) * gi as f64 / (G - 1) as f64;
        for gj in 0..G {
            let y = y0 + (y1 - y0) * gj as f64 / (G - 1) as f64;
            // 优先用 NURBS 的 basis 路径之外的生产点查询接口；这里只在二次隐式分支调用
            let z = match quadric_z_mm(&p.params, x, y) {
                Some(v) => v,
                None => {
                    fails += 1;
                    continue;
                }
            };
            if z < -50.0 || z > 150.0 {
                outside += 1;
                continue;
            }
            let zt = saddle_height_mm(x, y);
            let gx = 2.0 * x / SADDLE_R_MM;
            let gy = -2.0 * y / SADDLE_R_MM;
            let ez = z - zt;
            let dd = ez / (1.0 + gx * gx + gy * gy).sqrt();
            dn.push(dd);
            vert.push(ez);
            if let Some(c) = csv.as_mut() {
                c.push_str(&format!("{x:.3},{y:.3},{z:.4},{zt:.4},{ez:.4},{dd:.4}\n"));
            }
        }
    }
    if let (Some(c), Some(path)) = (csv, export_surface) {
        if let Some(par) = path.parent() {
            std::fs::create_dir_all(par)?;
        }
        std::fs::write(path, c)?;
    }
    if dn.is_empty() {
        return Err(anyhow!("二次面求值全部失败（domain {d:?}，失败 {fails}）"));
    }
    let mean = dn.iter().sum::<f64>() / dn.len() as f64;
    let rms = (dn.iter().map(|x| x * x).sum::<f64>() / dn.len() as f64).sqrt();
    let centered = (dn.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / dn.len() as f64).sqrt();
    let abs: Vec<f64> = dn.iter().map(|x| x.abs()).collect();
    let q = pcts(&abs, &[0.5, 0.95, 0.99, 1.0]);
    let vr = (vert.iter().map(|x| x * x).sum::<f64>() / vert.len() as f64).sqrt();
    Ok(json!({
        "is_quadric": true, "is_nurbs": false, "surf_n": dn.len(), "surf_eval_fail": fails,
        "surf_outside_true_domain": outside,
        "quadric_x_range": [x0, x1], "quadric_y_range": [y0, y1],
        "surf_rms_mm": rms, "surf_rms_centered_mm": centered, "surf_bias_mm": mean,
        "surf_p50_abs_mm": q[0], "surf_p95_abs_mm": q[1], "surf_p99_abs_mm": q[2], "surf_max_abs_mm": q[3],
        "vert_rms_mm": vr,
    }))
}

/// 生产二次隐式参数（`SurfPatch::params`，米制）：F(x,y,z)=0 视为关于 z 的二次方程求高度根（mm）。
/// 不调用 `Surface::point_at`：该接口从切平面 z=0 沿局部 −Z 发射线，只适用于工作面在切平面下方；
/// 本实验基准面原点在桌面、工件在其上方（z>0），直接解生产参数方程可避免这个定义域约定差异。
fn quadric_z_mm(params: &[f64; 10], x_mm: f64, y_mm: f64) -> Option<f64> {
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
    // 取离名义高度 g0 最近的物理解，且须在合理的工件高度范围（米）
    let mut best: Option<f64> = None;
    for z in roots {
        let zm = z * 1000.0;
        if zm < -20.0 || zm > 120.0 {
            continue;
        }
        let d = (z * 1000.0 - SADDLE_G0_MM).abs();
        if best.map(|b| d < (b - SADDLE_G0_MM).abs()).unwrap_or(true) {
            best = Some(zm);
        }
    }
    best
}

/// 只评估生产链已拟合好的面（绝对精度：按其 NURBS 90×90 采样对解析真值）。
fn fit_eval_surface_only(surf: &Surface, export_surface: Option<&Path>) -> Result<Value> {
    let p = surf.patches.first().ok_or_else(|| anyhow!("无 patch"))?;
    let mut out = serde_json::Map::new();
    let fs = &p.fit;
    out.insert("fit_n_surface_only".into(), json!(fs.n));
    out.insert("is_nurbs".into(), json!(p.nurbs.is_some()));
    out.insert("domain_mm".into(), json!(p.domain));
    let Some(nb) = &p.nurbs else {
        return eval_quadric_surface(surf, export_surface);
    };
    let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
    let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
    if nu < 4 || nv < 4 || nb.ctrl.len() != nu * nv {
        return Err(anyhow!("控制网尺寸不一致"));
    }
    out.insert("nurbs_nu".into(), json!(nu));
    out.insert("nurbs_nv".into(), json!(nv));
    const G: usize = 90;
    let mut dn = Vec::new();
    let mut vert = Vec::new();
    let mut outside = 0usize;
    let mut csv = export_surface.map(|_| String::from("x_mm,y_mm,z_fit_mm,z_true_mm,dz_vert_mm,dn_normal_mm\n"));
    for gi in 0..G {
        for gj in 0..G {
            let s = gi as f64 / (G - 1) as f64;
            let t = gj as f64 / (G - 1) as f64;
            let bu = surface_scan::basis_at(&nb.knots_u, nb.deg[0], nu, s);
            let bv = surface_scan::basis_at(&nb.knots_v, nb.deg[1], nv, t);
            let (mut sw, mut zw, mut xw, mut yw) = (0.0, 0.0, 0.0, 0.0);
            for &(ii, wi) in &bu {
                for &(jj, wj) in &bv {
                    let cc = nb.ctrl[jj * nu + ii];
                    let w = wi * wj;
                    sw += w * cc[3];
                    xw += w * cc[0];
                    yw += w * cc[1];
                    zw += w * cc[2];
                }
            }
            if sw.abs() < 1e-12 {
                continue;
            }
            let x = xw / sw * 1000.0;
            let y = yw / sw * 1000.0;
            let z = zw / sw * 1000.0;
            if x.abs() > SADDLE_HALF_MM + 0.5 || y.abs() > SADDLE_HALF_MM + 0.5 || z < -50.0 || z > 150.0 {
                outside += 1;
                continue;
            }
            let zt = saddle_height_mm(x, y);
            let gx = 2.0 * x / SADDLE_R_MM;
            let gy = -2.0 * y / SADDLE_R_MM;
            let ez = z - zt;
            let d = ez / (1.0 + gx * gx + gy * gy).sqrt();
            dn.push(d);
            vert.push(ez);
            if let Some(c) = csv.as_mut() {
                c.push_str(&format!("{x:.3},{y:.3},{z:.4},{zt:.4},{ez:.4},{d:.4}\n"));
            }
        }
    }
    if let (Some(c), Some(path)) = (csv, export_surface) {
        if let Some(par) = path.parent() {
            std::fs::create_dir_all(par)?;
        }
        std::fs::write(path, c)?;
    }
    if dn.is_empty() {
        return Err(anyhow!("采样为空"));
    }
    let mean = dn.iter().sum::<f64>() / dn.len() as f64;
    let rms = (dn.iter().map(|x| x * x).sum::<f64>() / dn.len() as f64).sqrt();
    let centered = (dn.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / dn.len() as f64).sqrt();
    let abs: Vec<f64> = dn.iter().map(|x| x.abs()).collect();
    let q = pcts(&abs, &[0.5, 0.95, 0.99, 1.0]);
    let vr = (vert.iter().map(|x| x * x).sum::<f64>() / vert.len() as f64).sqrt();
    out.insert("surf_n".into(), json!(dn.len()));
    out.insert("surf_outside_true_domain".into(), json!(outside));
    out.insert("surf_rms_mm".into(), json!(rms));
    out.insert("surf_rms_centered_mm".into(), json!(centered));
    out.insert("surf_bias_mm".into(), json!(mean));
    out.insert("surf_p50_abs_mm".into(), json!(q[0]));
    out.insert("surf_p95_abs_mm".into(), json!(q[1]));
    out.insert("surf_p99_abs_mm".into(), json!(q[2]));
    out.insert("surf_max_abs_mm".into(), json!(q[3]));
    out.insert("vert_rms_mm".into(), json!(vr));
    Ok(Value::Object(out))
}

#[allow(dead_code)]
fn _unused_rnd_guard(mut r: Rnd) -> f64 {
    r.normal()
}
