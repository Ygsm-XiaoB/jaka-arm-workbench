//! 多视位「先融合、后工作域判断」实验（离线工具；生产 `src/` 零改动）。
//!
//! 数据：本机室内日光灯场景、马鞍面工件的多视位原始深度（9 视位 × 60 帧，uint16、0.1mm）。
//!
//! 与生产多视位链路（`depth_cloud_from_frames` → `fuse_views_diag`）的差别只有一处：
//! **工作域判断被挪到多视位融合之后**。其余口径（段内 MAD + Huber 时域估计、段间平均、
//! 5×5 中值、半径 2 双边、反投影、`from_points` 拟合参数）与生产一致。
//!
//! 融合规则（本次实验要验证的规则）：
//!   1mm 网格；格内汇集**所有视位的所有点**（不按视位选代表）；
//!   格内统一做不可信点剔除：① σ̂ > 门限（取配置 `fuse_sigma_gate_mm`）整点剔除；
//!   ② 剩余点按格内 z 中位 + MAD 剔除偏离 > max(2mm, 3×1.4826×MAD) 的点；
//!   剩余点按 w = 1/(σ²+0.25) 加权平均出该格的一个融合点；
//!   剔除后格内点数 < 3 → 该网格舍弃。
//!
//! 流程与产物（每步都落盘，供 HTML 逐步演示）：
//!   ① 原始帧统计             → step1_frames.csv
//!   ② 每视位滤波后点云（b 系）→ step2_b_points.csv（抽样点 + 全量点数与分位）
//!   ③ 变换到基准面（p 系）    → step3_p_points.csv
//!   ④ 融合前多视位并集        → step4_union_p.csv
//!   ⑤ 1mm 网格融合           → step5_fused_p.csv（含每格剔除/保留计数）
//!   ⑥ 融合点云上的工作域判断  → step6_domain_p.csv、step6_domain_mask.csv
//!   ⑦ 域内点曲面拟合          → step7_surface.json
//!   summary.json             → 全部统计与关键数字
//!
//! 用法：`_fuse_nodomain.exe [数据目录] [输出目录] [像素步长=1] [网格 mm=1.0]`

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use nalgebra::{Point3, Vector3};
use serde_json::{json, Value};

use my_arm_app::config::{config, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::frame::DEPTH_UNIT_MM;
use my_arm_app::vision::pnp::unproject;
use my_arm_app::vision::pose7_to_iso;
use my_arm_app::vision::surface_scan::{from_points, set_nurbs_curv_factor_cap, set_nurbs_curv_lambda};

// ---------------------------------------------------------------------------
// 时域 / 空间滤波（与生产 `surface_scan` 同名函数逐位等价，这里复制一份避免改生产代码）
// ---------------------------------------------------------------------------

/// 时域鲁棒估计：中位/MAD 定尺度 → Huber 加权位置（IRLS）→ 内点标准差与飞点计数。
/// 返回 `(位置, 内点标准差, 内点数, 飞点数)`。
fn robust_estimate(buf: &mut [f64], k_mad: f64, floor: f64, use_huber: bool) -> (f64, f64, u32, u32) {
    if buf.is_empty() {
        return (0.0, 0.0, 0, 0);
    }
    if buf.len() < 3 {
        let n = buf.len() as f64;
        let mean = buf.iter().sum::<f64>() / n;
        let var = buf.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0).max(1.0);
        return (mean, var.sqrt(), buf.len() as u32, 0);
    }
    buf.sort_by(|a, b| a.total_cmp(b));
    let med = buf[buf.len() / 2];
    let mut dev: Vec<f64> = buf.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(|a, b| a.total_cmp(b));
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
    (mean, sigma, n_kept as u32, n_fly)
}

/// 5×5 中值去噪（25 格里至少 9 格有效才处理，否则保留原值）。
fn median5(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut smooth = z_mm.to_vec();
    if w < 5 || h < 5 {
        return smooth;
    }
    const R: isize = 2;
    let mut nb: Vec<f64> = Vec::with_capacity(25);
    for y in (R as usize)..(h - R as usize) {
        for x in (R as usize)..(w - R as usize) {
            let idx = y * w + x;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            nb.clear();
            for dy in -R..=R {
                for dx in -R..=R {
                    let v = z_mm[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if v > 0.0 {
                        nb.push(v);
                    }
                }
            }
            if nb.len() >= 9 {
                nb.sort_by(|a, b| a.total_cmp(b));
                smooth[idx] = nb[nb.len() / 2];
            }
        }
    }
    smooth
}

/// 保边双边滤波（半径 2px、空间 σ=1.5px、值域 σ=2.5mm）。
fn bilateral(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    const RAD: isize = 2;
    const SIG_S: f64 = 1.5;
    const SIG_R: f64 = 2.5;
    let mut out = z_mm.to_vec();
    if w < 5 || h < 5 {
        return out;
    }
    let inv_ss = 1.0 / (2.0 * SIG_S * SIG_S);
    let inv_sr = 1.0 / (2.0 * SIG_R * SIG_R);
    for y in (RAD as usize)..(h - RAD as usize) {
        for x in (RAD as usize)..(w - RAD as usize) {
            let idx = y * w + x;
            let c = z_mm[idx];
            if c <= 0.0 {
                continue;
            }
            let mut sw = 0.0f64;
            let mut sz = 0.0f64;
            for dy in -RAD..=RAD {
                for dx in -RAD..=RAD {
                    let v = z_mm[((y as isize + dy) as usize) * w + (x as isize + dx) as usize];
                    if v <= 0.0 {
                        continue;
                    }
                    let ds2 = (dx * dx + dy * dy) as f64;
                    let dv = v - c;
                    let wt = (-ds2 * inv_ss - dv * dv * inv_sr).exp();
                    sw += wt;
                    sz += wt * v;
                }
            }
            if sw > 0.0 {
                out[idx] = sz / sw;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 工作域判断（融合点云上的 1mm 栅格版，思路与生产 `depth_step_wall` /
// `ray_scan_domain` / `label_components` / `pick_work_domain` 相同）
// ---------------------------------------------------------------------------

fn adaptive_jump(h: &[f64], cap_mm: f64) -> (f64, String) {
    const MIN_MM: f64 = 6.0;
    let cap = cap_mm.max(MIN_MM);
    let mut v: Vec<f64> = h.iter().copied().filter(|&x| x != 0.0).collect();
    if v.len() < 1000 {
        return (cap, format!("有效格只有 {} 个（<1000），不估分位、直接用上限", v.len()));
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f64| -> f64 {
        let i = ((v.len() - 1) as f64 * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let (p2, p98) = (q(0.02), q(0.98));
    let span = (p98 - p2).abs();
    let raw = 0.4 * span;
    let jump = raw.clamp(MIN_MM, cap);
    let how = if raw > cap {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm 撞上限 {cap:.1}，取上限")
    } else if raw < MIN_MM {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm 撞下限 {MIN_MM:.1}，取下限")
    } else {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm")
    };
    (jump, how)
}

/// 窗口累积差找台阶（行、列各扫一遍，落点取窗口内梯度最大处）。
fn step_wall(h: &[f64], w: usize, hh: usize, win: usize, jump: f64) -> Vec<bool> {
    let mut wall = vec![false; w * hh];
    let win = win.max(1);
    if w > win {
        for y in 0..hh {
            for i in 0..w - win {
                let (a, b) = (h[y * w + i], h[y * w + i + win]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    let mut best = i;
                    let mut best_d = 0.0;
                    for k in i..i + win {
                        let d = (h[y * w + k] - h[y * w + k + 1]).abs();
                        if d > best_d {
                            best_d = d;
                            best = k;
                        }
                    }
                    wall[y * w + best] = true;
                }
            }
        }
    }
    if hh > win {
        for x in 0..w {
            for i in 0..hh - win {
                let (a, b) = (h[i * w + x], h[(i + win) * w + x]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    let mut best = i;
                    let mut best_d = 0.0;
                    for k in i..i + win {
                        let d = (h[k * w + x] - h[(k + 1) * w + x]).abs();
                        if d > best_d {
                            best_d = d;
                            best = k;
                        }
                    }
                    wall[best * w + x] = true;
                }
            }
        }
    }
    wall
}

fn dilate(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    out[ny as usize * w + nx as usize] = true;
                }
            }
        }
    }
    out
}

/// 四方向射线扫描（射线带宽 5 格、按墙 bbox 收缩 `shrink_frac`）。
fn ray_scan(wall: &[bool], w: usize, h: usize, shrink_frac: f64) -> (Vec<bool>, [usize; 2], usize) {
    let mut left = vec![usize::MAX; h];
    let mut right = vec![usize::MAX; h];
    let mut top = vec![usize::MAX; w];
    let mut bottom = vec![usize::MAX; w];
    const RAY_HALF: usize = 2;
    for y in 0..h {
        let y0 = y.saturating_sub(RAY_HALF);
        let y1 = (y + RAY_HALF).min(h - 1);
        for x in 0..w {
            if (y0..=y1).any(|yy| wall[yy * w + x]) {
                if left[y] == usize::MAX {
                    left[y] = x;
                }
                right[y] = x;
            }
        }
    }
    for x in 0..w {
        let x0 = x.saturating_sub(RAY_HALF);
        let x1 = (x + RAY_HALF).min(w - 1);
        for y in 0..h {
            if (x0..=x1).any(|xx| wall[y * w + xx]) {
                if top[x] == usize::MAX {
                    top[x] = y;
                }
                bottom[x] = y;
            }
        }
    }
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if wall[y * w + x] {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    if !any {
        return (vec![false; w * h], [0, 0], 0);
    }
    let f = shrink_frac.clamp(0.0, 0.45);
    let mx = (((bx1 - bx0 + 1) as f64) * f).round() as usize;
    let my = (((by1 - by0 + 1) as f64) * f).round() as usize;
    let build = |mx: usize, my: usize| -> Vec<bool> {
        let mut inside = vec![false; w * h];
        for y in 0..h {
            if left[y] == usize::MAX {
                continue;
            }
            let lo = left[y].saturating_add(1 + mx);
            let hi = right[y].saturating_sub(mx);
            if lo >= hi {
                continue;
            }
            for x in lo..hi {
                if top[x] == usize::MAX {
                    continue;
                }
                if y > top[x].saturating_add(my) && y < bottom[x].saturating_sub(my) {
                    inside[y * w + x] = true;
                }
            }
        }
        inside
    };
    let inside = build(mx, my);
    if (mx > 0 || my > 0) && !inside.iter().any(|&b| b) {
        return (build(0, 0), [0, 0], 0);
    }
    (inside, [mx, my], 0)
}

fn label_components(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32, usize) {
    let mut label = vec![0u32; w * h];
    let mut best_label = 0u32;
    let mut best_n = 0usize;
    let mut next = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    for seed in 0..w * h {
        if !mask[seed] || label[seed] != 0 {
            continue;
        }
        next += 1;
        let mut n = 0usize;
        label[seed] = next;
        stack.push(seed);
        while let Some(idx) = stack.pop() {
            n += 1;
            let (x, y) = (idx % w, idx / w);
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !mask[ni] || label[ni] != 0 {
                    continue;
                }
                label[ni] = next;
                stack.push(ni);
            }
        }
        if n > best_n {
            best_n = n;
            best_label = next;
        }
    }
    (label, best_label, best_n)
}

// ---------------------------------------------------------------------------
// 数据结构
// ---------------------------------------------------------------------------

/// 格内一条观测（某视位某像素反投影到 p 系的一个点）。
#[derive(Clone, Copy)]
struct Obs {
    ix: i32,
    iy: i32,
    view: u8,
    z: f32,
    sig: f32,
}

/// 融合后的一个网格（已通过不可信点剔除与加权平均）。
#[derive(Clone, Copy)]
struct FusedCell {
    ix: i32,
    iy: i32,
    x: f64,
    y: f64,
    z: f64,
    sig: f32,
    n_raw: u16,
    n_rej_sigma: u16,
    n_rej_mad: u16,
    n_kept: u16,
    n_views: u8,
}

struct ViewStat {
    dir: String,
    label: String,
    frames: usize,
    valid_px: usize,
    z_p50: f64,
    sigma_p50: f64,
    n_points: usize,
    pz_p2: f64,
    pz_p50: f64,
    pz_p98: f64,
    bbox: [f64; 6],
}

/// 已排序切片上的分位（避免重复排序）。
fn q_sorted(v: &[f64], f: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let i = ((v.len() - 1) as f64 * f).round() as usize;
    v[i.min(v.len() - 1)]
}

fn read_frames(root: &Path, dir: &str, want: usize, dw: usize, dh: usize) -> Result<Vec<Vec<u16>>> {
    let mut out = Vec::with_capacity(want);
    for i in 0..want {
        let p = root.join(dir).join(format!("frame_{i:03}.bin"));
        if !p.exists() {
            break;
        }
        let bytes = fs::read(&p).with_context(|| format!("读 {} 失败", p.display()))?;
        let n = (bytes.len() / 2).min(dw * dh);
        let mut d = Vec::with_capacity(n);
        for ch in bytes.chunks_exact(2) {
            d.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        ensure!(n == dw * dh, "{} 的像素数 {} 与 {}×{} 不符", p.display(), n, dw, dh);
        out.push(d);
    }
    Ok(out)
}

fn surf_json(s: &Surface, note: &str) -> Value {
    let p0 = s.patches.first();
    let fit = p0.map(|p| {
        json!({
            "n": p.fit.n,
            "rms_mm": p.fit.rms_mm,
            "rms_body_mm": p.fit.rms_body_mm,
            "mean_signed_mm": p.fit.mean_signed_mm,
            "outlier_frac": p.fit.outlier_frac,
        })
    });
    let nurbs = p0.and_then(|p| p.nurbs.as_ref()).map(|nb| {
        json!({
            "deg": nb.deg,
            "knots_u": nb.knots_u,
            "knots_v": nb.knots_v,
            "ctrl": nb.ctrl.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
        })
    });
    let pdom = p0.map(|p| json!({"domain": p.domain, "frame": p.frame}));
    json!({
        "note": note,
        "fit": fit,
        "nurbs": nurbs,
        "patch_frame_domain": pdom,
        "n_patches": s.patches.len(),
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(args.get(0).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803".to_string()
    }));
    let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261218_01\fuse_nodomain".to_string()
    }));
    let px_step: usize = args.get(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    let cell_mm: f64 = args.get(3).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0).max(0.2);
    fs::create_dir_all(&out)?;

    println!("[融合-无域] 数据目录：{}", root.display());
    println!("[融合-无域] 输出目录：{}", out.display());
    println!("[融合-无域] 像素步长 {px_step}、网格 {cell_mm:.2}mm");

    let meta: Value = serde_json::from_str(&fs::read_to_string(root.join("meta.json"))?)?;
    let scene = meta["scene_note"].as_str().unwrap_or("?").to_string();
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let t_b_p_iso = pose7_to_iso(&t_b_p).context("t_b_p 解析失败")?;
    let inv_t_b_p = t_b_p_iso.inverse();
    let fw = meta["color_w"].as_u64().unwrap_or(1280) as f64;
    let fh = meta["color_h"].as_u64().unwrap_or(800) as f64;
    let cfg = (*config()).clone();
    set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    let sigma_gate = cfg.vision.camera.depth.fuse_sigma_gate_mm.max(0.0);
    println!(
        "[融合-无域] 场景：{scene}；NURBS λ={}（cap {}）；σ̂ 门限 {:.2}mm（0=关闭）",
        cfg.vision.camera.depth.nurbs_curv_k, cfg.vision.camera.depth.curv_factor_cap, sigma_gate
    );

    // 时域段/帧：与生产同口径（3 段 × 10 帧，总量≤32）
    let n_seg_want = cfg.vision.camera.depth.temporal_segments.max(1);
    let m_seg_want = cfg.vision.camera.depth.frames_per_segment.max(1);
    let mad_k = if cfg.vision.camera.depth.mad_k > 0.0 { cfg.vision.camera.depth.mad_k } else { 3.0 };
    const MAX_TOTAL_FRAMES: usize = 32;
    let total_want = (n_seg_want * m_seg_want).min(MAX_TOTAL_FRAMES);
    let n_seg = n_seg_want.min(total_want).max(1);
    let m_seg = (total_want / n_seg).max(1);
    println!("[融合-无域] 时域 {n_seg} 段 × {m_seg} 帧（配置 {n_seg_want}×{m_seg_want}）");

    let views = meta["views"].as_array().context("meta.views 非数组")?.clone();
    ensure!(!views.is_empty(), "meta.views 为空");

    let mut obs: Vec<Obs> = Vec::with_capacity(10_000_000);
    let mut stats: Vec<ViewStat> = Vec::new();
    let mut samples_b: Vec<(u8, f64, f64, f64, f64)> = Vec::new();
    let mut samples_p: Vec<(u8, f64, f64, f64, f64)> = Vec::new();
    let t_all = Instant::now();

    for (vi, v) in views.iter().enumerate() {
        let t0 = Instant::now();
        let dir = v["dir"].as_str().context("view.dir")?.to_string();
        let label = v["label"].as_str().unwrap_or("?").to_string();
        let pose: [f64; 7] = serde_json::from_value(v["t_b_ci_pose7_mm"].clone())?;
        let t_b_ci = pose7_to_iso(&pose).with_context(|| format!("{dir} 的 t_b_ci 解析失败"))?;
        let dw = v["depth_w"].as_u64().unwrap_or(1280) as usize;
        let dh = v["depth_h"].as_u64().unwrap_or(800) as usize;

        let frames = read_frames(&root, &dir, n_seg * m_seg, dw, dh)?;
        ensure!(frames.len() >= n_seg * m_seg, "视位 {dir} 只有 {} 帧（需要 {}）", frames.len(), n_seg * m_seg);

        // ---- 时域：段内 MAD+Huber → 段间平均 ----
        let mut seg_maps: Vec<Vec<f64>> = Vec::with_capacity(n_seg);
        let mut seg_sigmas: Vec<Vec<f32>> = Vec::with_capacity(n_seg);
        for s in 0..n_seg {
            let lo = s * m_seg;
            let hi = (lo + m_seg).min(frames.len());
            let mut seg_map = vec![0.0f64; dw * dh];
            let mut seg_sigma = vec![0.0f32; dw * dh];
            let mut buf: Vec<f64> = Vec::with_capacity(m_seg);
            for idx in 0..dw * dh {
                buf.clear();
                for f in &frames[lo..hi] {
                    let z = f[idx] as f64 * DEPTH_UNIT_MM;
                    if (100.0..=3000.0).contains(&z) {
                        buf.push(z);
                    }
                }
                if buf.len() * 2 >= m_seg {
                    let (mean, sigma, _, _) = robust_estimate(&mut buf, mad_k, DEPTH_UNIT_MM, true);
                    seg_map[idx] = mean;
                    seg_sigma[idx] = sigma as f32;
                }
            }
            seg_maps.push(seg_map);
            seg_sigmas.push(seg_sigma);
        }
        let mut z_mm = vec![0.0f64; dw * dh];
        let mut valid_px = 0usize;
        let mut buf: Vec<f64> = Vec::with_capacity(n_seg);
        for idx in 0..dw * dh {
            buf.clear();
            for m in &seg_maps {
                if m[idx] > 0.0 {
                    buf.push(m[idx]);
                }
            }
            if buf.len() * 2 >= n_seg {
                z_mm[idx] = buf.iter().sum::<f64>() / buf.len() as f64;
                valid_px += 1;
            }
        }
        // ---- 空间：5×5 中值 → 双边 ----
        let z_median = median5(&z_mm, dw, dh);
        let z_smooth = bilateral(&z_median, dw, dh);

        // 像素级 σ̂（与生产 pix_sigma 同口径）
        let pix_sigma = |idx: usize| -> f32 {
            let mut n_ok = 0usize;
            let mut within = 0.0f64;
            let mut sum_m = 0.0f64;
            let mut sum_m2 = 0.0f64;
            for s in 0..seg_maps.len() {
                let m = seg_maps[s][idx];
                if m > 0.0 {
                    n_ok += 1;
                    within += (seg_sigmas[s][idx] as f64) * (seg_sigmas[s][idx] as f64);
                    sum_m += m;
                    sum_m2 += m * m;
                }
            }
            if n_ok == 0 {
                return f32::INFINITY;
            }
            let mean_m = sum_m / n_ok as f64;
            let between = (sum_m2 / n_ok as f64 - mean_m * mean_m).max(0.0);
            (within / n_ok as f64 + between).sqrt() as f32
        };

        // ---- 反投影（不做工作域判断）：逐像素 → b 系 mm → p 系 mm ----
        let k_px = (((dw * dh) as f64 / 5000.0).sqrt().ceil() as usize).max(1);
        let mut n_points = 0usize;
        let mut pz: Vec<f64> = Vec::with_capacity(dw * dh / 2);
        let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut bz0, mut bz1) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut zvals: Vec<f64> = Vec::with_capacity(dw * dh / 2);
        let mut svals: Vec<f64> = Vec::with_capacity(dw * dh / 2);
        for dv in (0..dh).step_by(px_step) {
            for du in (0..dw).step_by(px_step) {
                let idx = dv * dw + du;
                let z = z_smooth[idx];
                if z <= 0.0 {
                    continue;
                }
                let u = du as f64 * fw / dw as f64;
                let vv = dv as f64 * fh / dh as f64;
                let p_cam = unproject(u, vv, z, &intr);
                let p_b = t_b_ci.transform_point(&Point3::from(p_cam)).coords; // mm
                let p_p = inv_t_b_p.transform_point(&Point3::from(p_b)).coords; // p 系 mm
                let sig = pix_sigma(idx);
                obs.push(Obs {
                    ix: (p_p.x / cell_mm).floor() as i32,
                    iy: (p_p.y / cell_mm).floor() as i32,
                    view: vi as u8,
                    z: p_p.z as f32,
                    sig: if sig.is_finite() { sig } else { 1.0e4 },
                });
                n_points += 1;
                pz.push(p_p.z);
                zvals.push(z);
                svals.push(sig as f64);
                bx0 = bx0.min(p_b.x);
                bx1 = bx1.max(p_b.x);
                by0 = by0.min(p_b.y);
                by1 = by1.max(p_b.y);
                bz0 = bz0.min(p_b.z);
                bz1 = bz1.max(p_b.z);
                // 显示用抽样：图像上均匀网格
                if du % k_px == 0 && dv % k_px == 0 {
                    let s = if sig.is_finite() { sig as f64 } else { f64::NAN };
                    samples_b.push((vi as u8, p_b.x, p_b.y, p_b.z, s));
                    samples_p.push((vi as u8, p_p.x, p_p.y, p_p.z, s));
                }
            }
        }
        let (pz2, pz50, pz98) = {
            pz.sort_by(|a, b| a.total_cmp(b));
            (q_sorted(&pz, 0.02), q_sorted(&pz, 0.5), q_sorted(&pz, 0.98))
        };
        zvals.sort_by(|a, b| a.total_cmp(b));
        svals.sort_by(|a, b| a.total_cmp(b));
        let z50 = q_sorted(&zvals, 0.5);
        let sig50 = q_sorted(&svals, 0.5);
        println!(
            "[融合-无域] 视位 {vi}（{label}）：有效像素 {valid_px}，反投影 {n_points} 点；\
             z(相机) P50 {z50:.1}mm，σ̂ P50 {sig50:.2}mm；p 系 z P2/P50/P98 = {pz2:.1}/{pz50:.1}/{pz98:.1}；\
             用时 {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        stats.push(ViewStat {
            dir,
            label,
            frames: n_seg * m_seg,
            valid_px,
            z_p50: z50,
            sigma_p50: sig50,
            n_points,
            pz_p2: pz2,
            pz_p50: pz50,
            pz_p98: pz98,
            bbox: [bx0, by0, bz0, bx1, by1, bz1],
        });
    }
    println!(
        "[融合-无域] 全部视位完成：反投影观测 {} 点，用时 {:.1}s",
        obs.len(),
        t_all.elapsed().as_secs_f64()
    );
    let t_fuse = Instant::now();

    // ---- 步骤 1：原始帧统计 ----
    {
        let mut s = String::from("view,dir,label,frames,valid_px,z_cam_p50_mm,sigma_p50_mm,n_points,p_z_p2_mm,p_z_p50_mm,p_z_p98_mm,b_x0,b_y0,b_z0,b_x1,b_y1,b_z1\n");
        for (i, st) in stats.iter().enumerate() {
            s.push_str(&format!(
                "{i},{},{},{},{},{:.2},{:.3},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
                st.dir, st.label, st.frames, st.valid_px, st.z_p50, st.sigma_p50, st.n_points,
                st.pz_p2, st.pz_p50, st.pz_p98,
                st.bbox[0], st.bbox[1], st.bbox[2], st.bbox[3], st.bbox[4], st.bbox[5]
            ));
        }
        fs::write(out.join("step1_frames.csv"), s)?;
    }

    // ---- 步骤 2/3/4：滤波后点云（b 系 / p 系 / 并集） ----
    {
        let mut sb = String::from("view,x_mm,y_mm,z_mm,sigma_mm\n");
        let mut sp = String::from("view,x_mm,y_mm,z_mm,sigma_mm\n");
        for (vi, x, y, z, s) in &samples_b {
            sb.push_str(&format!("{vi},{x:.3},{y:.3},{z:.3},{s:.3}\n"));
        }
        for (vi, x, y, z, s) in &samples_p {
            sp.push_str(&format!("{vi},{x:.3},{y:.3},{z:.3},{s:.3}\n"));
        }
        fs::write(out.join("step2_b_points.csv"), &sb)?;
        fs::write(out.join("step3_p_points.csv"), &sp)?;
        fs::write(out.join("step4_union_p.csv"), &sp)?;
        println!(
            "[融合-无域] 步骤 2/3/4 抽样点云：每视位约 {} 点，合计 {} 点（图像上均匀网格抽样）",
            samples_b.len() / stats.len().max(1),
            samples_b.len()
        );
    }

    // ---- 步骤 5：1mm 网格融合（格内统一剔除 + 加权平均 + <3 点舍弃） ----
    obs.sort_by(|a, b| (a.iy, a.ix).cmp(&(b.iy, b.ix)));
    let mut fused: Vec<FusedCell> = Vec::with_capacity(500_000);
    let (mut n_cells, mut n_cell_dropped, mut n_rej_sigma, mut n_rej_mad) = (0usize, 0usize, 0usize, 0usize);
    let (mut n_obs_used, n_obs_total) = (0usize, obs.len());
    let mut hist_kept: Vec<usize> = vec![0; 33]; // n_kept 直方图（>32 归 32）
    {
        let mut i = 0usize;
        let mut keep_z: Vec<f64> = Vec::with_capacity(128);
        let mut zs: Vec<f64> = Vec::with_capacity(128);
        let mut dev: Vec<f64> = Vec::with_capacity(128);
        let mut views: Vec<u8> = Vec::with_capacity(16);
        while i < obs.len() {
            let mut j = i + 1;
            while j < obs.len() && obs[j].ix == obs[i].ix && obs[j].iy == obs[i].iy {
                j += 1;
            }
            n_cells += 1;
            let grp = &obs[i..j];
            // ① σ̂ 门限（所有视位统一）
            keep_z.clear();
            let mut rej_sigma_here = 0u32;
            for o in grp {
                if sigma_gate > 0.0 && (o.sig as f64) > sigma_gate {
                    n_rej_sigma += 1;
                    rej_sigma_here += 1;
                    continue;
                }
                keep_z.push(o.z as f64);
            }
            // ② 格内 z 中位 + MAD（统一门限）
            let mut tau = f64::INFINITY;
            let mut med = 0.0f64;
            if keep_z.len() >= 3 {
                zs.clear();
                zs.extend_from_slice(&keep_z);
                zs.sort_by(|a, b| a.total_cmp(b));
                med = zs[zs.len() / 2];
                dev.clear();
                dev.extend(zs.iter().map(|z| (z - med).abs()));
                dev.sort_by(|a, b| a.total_cmp(b));
                let mad = dev[dev.len() / 2];
                tau = (2.0f64).max(3.0 * 1.4826 * mad);
            }
            // ③ 剩余点按 w = 1/(σ²+0.25) 加权平均
            let mut kept_pts = 0usize;
            let mut rej_mad_here = 0u32;
            let mut zsum = 0.0f64;
            let mut sw = 0.0f64;
            views.clear();
            for o in grp {
                if sigma_gate > 0.0 && (o.sig as f64) > sigma_gate {
                    continue;
                }
                let z = o.z as f64;
                if (z - med).abs() > tau {
                    n_rej_mad += 1;
                    rej_mad_here += 1;
                    continue;
                }
                let w = 1.0 / ((o.sig as f64) * (o.sig as f64) + 0.25);
                zsum += w * z;
                sw += w;
                views.push(o.view);
                kept_pts += 1;
            }
            views.sort_unstable();
            views.dedup();
            if kept_pts >= 3 && sw > 0.0 {
                n_obs_used += kept_pts;
                // x/y 用格中心（同格内 xy 差异 < 1 格），z 用加权平均
                let xf = (obs[i].ix as f64 + 0.5) * cell_mm;
                let yf = (obs[i].iy as f64 + 0.5) * cell_mm;
                fused.push(FusedCell {
                    ix: obs[i].ix,
                    iy: obs[i].iy,
                    x: xf,
                    y: yf,
                    z: zsum / sw,
                    sig: (1.0 / sw.sqrt()) as f32,
                    n_raw: grp.len().min(u16::MAX as usize) as u16,
                    n_rej_sigma: rej_sigma_here.min(u16::MAX as u32) as u16,
                    n_rej_mad: rej_mad_here.min(u16::MAX as u32) as u16,
                    n_kept: kept_pts.min(u16::MAX as usize) as u16,
                    n_views: views.len().min(255) as u8,
                });
                hist_kept[kept_pts.min(32)] += 1;
            } else {
                n_cell_dropped += 1;
            }
            i = j;
        }
    }
    println!(
        "[融合-无域] 分格：{cell_mm:.2}mm，占用格 {n_cells}；观测 {n_obs_total} 点；\
         σ̂ > {sigma_gate:.1}mm 剔除 {n_rej_sigma} 点；格内中位/MAD 剔除 {n_rej_mad} 点；\
         每格 ≥3 点保留 {n_obs_used} 点 → 融合格 {}（<3 点舍弃 {n_cell_dropped} 格），用时 {:.1}s",
        fused.len(),
        t_fuse.elapsed().as_secs_f64()
    );
    // 步骤 5 落盘（融合点全量）
    {
        let mut s = String::from("ix,iy,x_mm,y_mm,z_mm,sigma_fused_mm,n_raw,n_rej_sigma,n_rej_mad,n_kept,n_views\n");
        for c in &fused {
            s.push_str(&format!(
                "{},{},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{}\n",
                c.ix, c.iy, c.x, c.y, c.z, c.sig, c.n_raw, c.n_rej_sigma, c.n_rej_mad, c.n_kept, c.n_views
            ));
        }
        fs::write(out.join("step5_fused_p.csv"), s)?;
        let n_kept_hi = fused.iter().filter(|c| c.n_kept >= 30).count();
        fs::write(
            out.join("fuse_stats.json"),
            serde_json::to_string_pretty(&json!({
                "cell_mm": cell_mm,
                "sigma_gate_mm": sigma_gate,
                "n_obs": n_obs_total,
                "n_obs_kept_after_reject": n_obs_used,
                "n_rej_sigma": n_rej_sigma,
                "n_rej_mad": n_rej_mad,
                "n_cells_occupied": n_cells,
                "n_cells_fused": fused.len(),
                "n_cells_dropped": n_cell_dropped,
                "n_cells_kept_ge30": n_kept_hi,
                "hist_n_kept": hist_kept,
            }))?,
        )?;
    }

    // ---- 步骤 6：融合点云上的工作域判断 ----
    let mut ixv: Vec<i32> = fused.iter().map(|c| c.ix).collect();
    let mut iyv: Vec<i32> = fused.iter().map(|c| c.iy).collect();
    let ix0 = *ixv.iter().min().context("融合点云为空")?;
    let ix1 = *ixv.iter().max().context("融合点云为空")?;
    let iy0 = *iyv.iter().min().context("融合点云为空")?;
    let iy1 = *iyv.iter().max().context("融合点云为空")?;
    let mut nx = (ix1 - ix0 + 1) as usize;
    let mut ny = (iy1 - iy0 + 1) as usize;
    let mut clip_note = String::new();
    const MAX_SIDE: usize = 3000;
    if nx > MAX_SIDE || ny > MAX_SIDE {
        // 栅格过大（远处背景把 bbox 撑开）：按分位裁剪，被裁掉的边缘点直接不参与域判断。
        let qx = |v: &mut Vec<i32>, f: f64| -> i32 {
            v.sort_unstable();
            v[(((v.len() - 1) as f64) * f).round() as usize]
        };
        let (cx0, cx1) = (qx(&mut ixv, 0.005), qx(&mut ixv, 0.995));
        let (cy0, cy1) = (qx(&mut iyv, 0.005), qx(&mut iyv, 0.995));
        clip_note = format!(
            "融合点云 xy 栅格 {nx}×{ny} 超过 {MAX_SIDE} 上限（远处背景撑开），按 0.5%~99.5% 分位裁剪到 {cx0}..{cx1} × {cy0}..{cy1}"
        );
        println!("[融合-无域] ⚠ {clip_note}");
        let (mut nx2, mut ny2) = ((cx1 - cx0 + 1) as usize, (cy1 - cy0 + 1) as usize);
        if nx2 > MAX_SIDE {
            nx2 = MAX_SIDE;
        }
        if ny2 > MAX_SIDE {
            ny2 = MAX_SIDE;
        }
        // 记录裁剪后的原点，后续用它
        let mut h = vec![0.0f64; nx2 * ny2];
        for c in &fused {
            if c.ix < cx0 || c.ix > cx1 || c.iy < cy0 || c.iy > cy1 {
                continue;
            }
            let gx = (c.ix - cx0) as usize;
            let gy = (c.iy - cy0) as usize;
            if gx < nx2 && gy < ny2 {
                h[gy * nx2 + gx] = c.z;
            }
        }
        nx = nx2;
        ny = ny2;
        domain_and_fit(
            &out, &mut h, nx, ny, cx0, cy0, cell_mm, &fused, &cfg, &t_b_p, sigma_gate,
            &clip_note, &hist_kept,
        )?;
    } else {
        let mut h = vec![0.0f64; nx * ny];
        for c in &fused {
            let gx = (c.ix - ix0) as usize;
            let gy = (c.iy - iy0) as usize;
            h[gy * nx + gx] = c.z;
        }
        domain_and_fit(
            &out, &mut h, nx, ny, ix0, iy0, cell_mm, &fused, &cfg, &t_b_p, sigma_gate,
            &clip_note, &hist_kept,
        )?;
    }

    Ok(())
}

/// 融合点云上的工作域判断 + 域内拟合 + 落盘（步骤 6/7 与 summary）。
#[allow(clippy::too_many_arguments)]
fn domain_and_fit(
    out: &Path,
    h: &mut [f64],
    nx: usize,
    ny: usize,
    ix0: i32,
    iy0: i32,
    cell_mm: f64,
    fused: &[FusedCell],
    cfg: &my_arm_app::config::AppConfig,
    t_b_p: &[f64; 7],
    sigma_gate: f64,
    clip_note: &str,
    hist_kept: &[usize],
) -> Result<()> {
    let total = nx * ny;
    // 物理先验：工件不可能低于基准面 10mm 以上 → 置无数据（生产 R33-14 同口径）
    let below_n = h.iter().filter(|&&v| v != 0.0 && v < -10.0).count();
    for v in h.iter_mut() {
        if *v < -10.0 {
            *v = 0.0;
        }
    }
    // 面积门槛的"全帧"口径：这里用**有高度的有效格数**（不是 nx×ny）。
    // 融合点云的 xy 栅格被远景/桌面撑得很大（本次 2285×1152 = 263 万格），而工件只占其中
    // 一万多格；若沿用图像口径的"5% 全帧"，面积门槛会变成 13 万格，任何工件都过不了。
    let n_valid = h.iter().filter(|&&v| v != 0.0).count();
    println!(
        "[融合-无域] 工作域：1mm 栅格 {nx}×{ny}（{total} 格，有效 {n_valid} 格）；先剔 h<−10mm 的 {} 格（占有效格 {:.1}%）",
        below_n,
        100.0 * below_n as f64 / total.max(1) as f64
    );
    let (jump0, how) = adaptive_jump(h, cfg.vision.camera.depth.scan_step_jump_mm);
    println!("[融合-无域] 跳变量 {jump0:.1}mm —— {how}");
    let win = cfg.vision.camera.depth.scan_step_window_px.max(1);
    let shrink = cfg.vision.camera.depth.domain_shrink_frac;

    let mut picked: Option<(Vec<u32>, u32, usize, f64, usize, usize, u32)> = None;
    let mut jump_used = jump0;
    for k in 0..2 {
        let jump_try = if k == 0 { jump0 } else { jump0 * 0.75 };
        if k > 0 && (jump_try - jump0).abs() <= 1e-9 {
            break;
        }
        let wall = dilate(&step_wall(h, nx, ny, win, jump_try), nx, ny);
        let n_wall = wall.iter().filter(|&&b| b).count();
        let (inside, _margin, _) = ray_scan(&wall, nx, ny, shrink);
        let n_inside = inside.iter().filter(|&&b| b).count();
        let (label, _bl, _bn) = label_components(&inside, nx, ny);
        let n_dom = label.iter().copied().max().unwrap_or(0);
        // 候选域：面积 ≥ 5% 全格；域内 h 均值最大（工件高出基准面）
        let mut sum = vec![0.0f64; n_dom as usize + 1];
        let mut cnt = vec![0usize; n_dom as usize + 1];
        let mut zc = vec![0usize; n_dom as usize + 1];
        for (idx, &l) in label.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as usize;
            cnt[l] += 1;
            if h[idx] != 0.0 {
                sum[l] += h[idx];
                zc[l] += 1;
            }
        }
        let mut cands: Vec<(u32, usize, f64)> = (1..=n_dom as usize)
            .filter(|&l| cnt[l] * 20 >= n_valid)
            .map(|l| (l as u32, cnt[l], if zc[l] > 0 { sum[l] / zc[l] as f64 } else { f64::NEG_INFINITY }))
            .collect();
        cands.sort_by(|a, b| b.2.total_cmp(&a.2));
        println!(
            "[融合-无域] 台阶/域（第 {} 次）：窗口 {win}格、跳变 >{jump_try:.1}mm、收缩 {:.1}% → \
             墙 {n_wall} 格（{:.2}%）、内部 {n_inside} 格、域 {n_dom} 个{}",
            k + 1,
            100.0 * shrink,
            100.0 * n_wall as f64 / total.max(1) as f64,
            if cands.is_empty() {
                String::new()
            } else {
                format!(
                    "、候选（格数/h 均值）{}",
                    cands.iter().take(5).map(|c| format!("{}格/{:.1}mm", c.1, c.2)).collect::<Vec<_>>().join("  ")
                )
            }
        );
        if let Some(&(bl, bn, _)) = cands.first() {
            picked = Some((label, bl, bn, jump_try, n_wall, n_inside, n_dom));
            jump_used = jump_try;
            break;
        }
        if k == 0 {
            println!("[融合-无域] 跳变 {jump_try:.1}mm 选不出工作面 → 回退到 {:.1}mm（× 3/4）再扫", jump0 * 0.75);
        }
    }
    let (label, best, best_n, jump_used2, n_wall, n_inside, n_dom) = match picked {
        Some(p) => (p.0, p.1, p.2, p.3, p.4, p.5, p.6),
        None => {
            anyhow::bail!("融合点云上的工作域判断失败（两次台阶判据都没选出候选域）");
        }
    };
    let _ = jump_used2;
    println!(
        "[融合-无域] 工作域定案：jump {jump_used:.1}mm、墙 {n_wall} 格、内部 {n_inside} 格、域 {n_dom} 个、\
         最大 {best_n} 格（{:.2}% 栅格）",
        100.0 * best_n as f64 / total.max(1) as f64
    );

    // 域内 / 域外融合点
    let mut dom_pts: Vec<(f64, f64, f64)> = Vec::new();
    let mut dom_cells: Vec<&FusedCell> = Vec::new();
    let mut n_out = 0usize;
    for c in fused {
        let gx = (c.ix - ix0) as i64;
        let gy = (c.iy - iy0) as i64;
        if gx < 0 || gy < 0 || gx >= nx as i64 || gy >= ny as i64 {
            n_out += 1;
            continue;
        }
        let idx = gy as usize * nx + gx as usize;
        if label[idx] == best {
            dom_pts.push((c.x, c.y, c.z));
            dom_cells.push(c);
        } else {
            n_out += 1;
        }
    }
    println!(
        "[融合-无域] 域内融合点 {}（{:.1}%），域外/被剔除 {} 点",
        dom_pts.len(),
        100.0 * dom_pts.len() as f64 / fused.len().max(1) as f64,
        n_out
    );
    // 落盘：域内点 + 域掩膜（只写有高度的格）
    {
        let mut s = String::from("ix,iy,x_mm,y_mm,z_mm,n_kept,n_views\n");
        for c in &dom_cells {
            s.push_str(&format!(
                "{},{},{:.3},{:.3},{:.3},{},{}\n",
                c.ix, c.iy, c.x, c.y, c.z, c.n_kept, c.n_views
            ));
        }
        fs::write(out.join("step6_domain_p.csv"), s)?;

        let mut m = String::from("ix,iy,h_mm,in_domain\n");
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                if h[idx] == 0.0 {
                    continue;
                }
                m.push_str(&format!(
                    "{},{},{:.2},{}\n",
                    ix0 + ix as i32,
                    iy0 + iy as i32,
                    h[idx],
                    if label[idx] == best { 1 } else { 0 }
                ));
            }
        }
        fs::write(out.join("step6_domain_mask.csv"), m)?;
    }

    // ---- 步骤 7：域内点拟合（生产 `from_points`，单位米） ----
    ensure!(dom_pts.len() >= 12, "域内只有 {} 个融合点，无法拟合", dom_pts.len());
    let pts_m: Vec<Vector3<f64>> = dom_pts
        .iter()
        .map(|&(x, y, z)| Vector3::new(x * 0.001, y * 0.001, z * 0.001))
        .collect();
    let s = from_points(&pts_m, *t_b_p, "fuse_nodomain", "fuse_nodomain", "depth")
        .context("from_points 拟合失败")?;
    let p0 = s.patches.first().context("无面片")?;
    println!(
        "[融合-无域] 拟合：n={} rms={:.4}mm body={:.4}mm bias={:+.4}mm outlier={:.2}% ctrl={}",
        p0.fit.n,
        p0.fit.rms_mm,
        p0.fit.rms_body_mm,
        p0.fit.mean_signed_mm,
        p0.fit.outlier_frac * 100.0,
        p0.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
    );
    fs::write(
        out.join("step7_surface.json"),
        serde_json::to_string_pretty(&surf_json(&s, "融合点云 → 工作域判断 → 域内拟合"))?,
    )?;

    // ---- 汇总 ----
    let hist: Vec<usize> = hist_kept.to_vec();
    let summary = json!({
        "sigma_gate_mm": sigma_gate,
        "n_cells_or_total": total,
        "domain": {
            "jump_mm": jump_used,
            "n_wall_cells": n_wall,
            "n_inside_cells": n_inside,
            "n_domains": n_dom,
            "best_cells": best_n,
            "best_frac": 100.0 * best_n as f64 / total.max(1) as f64,
            "below_base_cells": below_n,
            "clip_note": clip_note,
        },
        "fused_points": fused.len(),
        "domain_points": dom_pts.len(),
        "outside_points": n_out,
        "hist_n_kept": hist,
        "fit": {
            "n": p0.fit.n,
            "rms_mm": p0.fit.rms_mm,
            "rms_body_mm": p0.fit.rms_body_mm,
            "mean_signed_mm": p0.fit.mean_signed_mm,
            "outlier_frac": p0.fit.outlier_frac,
            "ctrl": p0.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0),
        },
        "cell_mm": cell_mm,
        "nurbs_lambda": cfg.vision.camera.depth.nurbs_curv_k,
        "nurbs_cap": cfg.vision.camera.depth.curv_factor_cap,
        "domain_rule": "台阶墙(窗口10格) + 3×3 膨胀 + 四方向射线(带宽5格, 收缩2%) + 4邻接连通域 + 面积≥5% 栅格 + 域内h均值最大",
    });
    fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary)?)?;
    println!("[融合-无域] 完成：{}", out.display());
    Ok(())
}
