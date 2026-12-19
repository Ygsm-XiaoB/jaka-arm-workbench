//! P0-2 / P0-3 / P0-4 离线 A/B（生产 `src/` 不改）。
//!
//! 用 200803 原始 60 帧、生产 `depth_cloud_from_frames` 重建 9 个视位点云后，
//! 在融合与拟合环节做四组对照，拟合统一走生产 `from_points`（λ=0），保证口径一致：
//!
//!   A_base     生产基线：σ̂ 门限固定 10mm，`fuse_views_diag`（每视位每格一票 + 跨视位中位/MAD），等权
//!   B1_depth   P0-2：先按**相机深度**分层，剔掉 z_cam ∉ [0.85, 1.15]×中位 的点
//!   B2_consist P0-3：再加重叠格**跨视位一致性门**（格内视位极差 > 2.5×全场景极差中位 → 剔偏离格中位的视位点）
//!   B3_adapt   P0-4：σ̂ 门限改自适应 `max(3, P85(σ̂))`
//!
//! 用法：`_p0_ab.exe <数据目录> <输出目录>`
//! 产物：`A_base|B1_depth|B2_consist|B3_adapt/{merged_points.csv, surface.json, diag.txt}`

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use my_arm_app::config::{config, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::multiview_observe::{fuse_views_diag, set_fuse_sigma_gate_mm};
use my_arm_app::vision::surface_scan::{depth_cloud_from_frames, from_points, DepthScan};
use my_arm_app::vision::{pose7_to_iso, Frame};

const DEPTH_LO: f64 = 0.85;
const DEPTH_HI: f64 = 1.15;
const CONSIST_K: f64 = 2.5;

fn load_view(root: &Path, dir: &str) -> Result<Vec<Frame>> {
    let mut frames = Vec::new();
    for i in 0..600usize {
        let p = root.join(dir).join(format!("frame_{i:03}.bin"));
        if !p.exists() {
            break;
        }
        let bytes = std::fs::read(&p).with_context(|| format!("读 {}", p.display()))?;
        let n = bytes.len() / 2;
        let mut d = Vec::with_capacity(n);
        for ch in bytes.chunks_exact(2) {
            d.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        let dw0 = 1280u32;
        let dh0 = (n as u32) / dw0;
        frames.push(Frame {
            seq: i as u64,
            t_host: Instant::now(),
            gray: Vec::new(),
            w: 1280,
            h: 800,
            depth: Some(d),
            depth_w: dw0,
            depth_h: dh0,
            color: None,
        });
    }
    Ok(frames)
}

fn write_points(path: &Path, pts: &[nalgebra::Vector3<f64>]) -> Result<()> {
    let mut s = String::from("x_mm,y_mm,z_mm,sigma_mm\n");
    for p in pts {
        s.push_str(&format!("{:.3},{:.3},{:.3},NaN\n", p.x * 1000.0, p.y * 1000.0, p.z * 1000.0));
    }
    std::fs::write(path, s).with_context(|| format!("写 {}", path.display()))
}

fn surface_json(s: &Surface, views: &[String], diag: &str) -> Value {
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
        "views": views,
        "diag": diag,
        "n_patches": s.patches.len(),
        "fit": fit,
        "nurbs": nurbs,
        "patch_frame_domain": pdom,
    })
}

fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut a = v.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    a[a.len() / 2]
}

fn subset(s: &DepthScan, keep: &[bool]) -> DepthScan {
    let mut pts = Vec::new();
    let mut sig = Vec::new();
    for (i, p) in s.points.iter().enumerate() {
        if keep.get(i).copied().unwrap_or(false) {
            pts.push(*p);
            sig.push(s.point_sigma_mm.get(i).copied().unwrap_or(f32::NAN));
        }
    }
    DepthScan {
        points: pts,
        t_b_ci: s.t_b_ci,
        rough: Vec::new(),
        pixel_dets: Vec::new(),
        t_ci_p: s.t_ci_p,
        quality: s.quality.clone(),
        point_sigma_mm: sig,
    }
}

fn run_variant(out: &Path, name: &str, scans: &[DepthScan], labels: &[String], gate: f64, t_b_p: [f64; 7]) -> Result<()> {
    set_fuse_sigma_gate_mm(gate);
    let (pts, _surf, diag) = fuse_views_diag(scans, t_b_p).with_context(|| format!("{name} 融合失败"))?;
    let s = from_points(&pts, t_b_p, "p_ab", "m_ab", "depth").with_context(|| format!("{name} 拟合失败"))?;
    let d = out.join(name);
    std::fs::create_dir_all(&d)?;
    write_points(&d.join("merged_points.csv"), &pts)?;
    std::fs::write(d.join("surface.json"), serde_json::to_string_pretty(&surface_json(&s, labels, &diag))?)?;
    std::fs::write(d.join("diag.txt"), &diag)?;
    let f = s.patches.first().map(|p| {
        (
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            p.fit.mean_signed_mm,
            p.fit.outlier_frac,
        )
    });
    println!("[{name}] gate={gate:.2} 融合点 {} fit {:?}", pts.len(), f);
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(args.get(0).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803".to_string()
    }));
    let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261218_04\p0_ab".to_string()
    }));
    std::fs::create_dir_all(out.join("diag"))?;

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root.join("meta.json"))?)?;
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let mut cfg = (*config()).clone();
    cfg.vision.camera.intrinsics = Some(intr);
    cfg.paths.vision_calib_dir = out.join("diag").to_string_lossy().into_owned();

    let views = meta["views"].as_array().context("meta.views 非数组")?.clone();
    let mut scans: Vec<DepthScan> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    for v in &views {
        let dir = v["dir"].as_str().context("view.dir")?.to_string();
        let pose: [f64; 7] = serde_json::from_value(v["t_b_ci_pose7_mm"].clone())?;
        let t_b_ci = pose7_to_iso(&pose)?;
        let frames = load_view(&root, &dir)?;
        let mut it = frames.into_iter();
        let scan = depth_cloud_from_frames(&cfg, t_b_ci, t_b_p, None, move || it.next(), || {})
            .with_context(|| format!("视位 {dir} 重建点云失败"))?;
        println!("[重建] {dir}：{} 点", scan.points.len());
        labels.push(dir);
        scans.push(scan);
    }

    // ---- P0-2：相机深度分层 ----
    // 注意：`scan.points` 是 b 系**米**，`t_b_ci` 是 b 系**毫米**（生产 `depth_cloud_from_frames` 内部按 mm 变换再 /1000 输出）。
    // nalgebra 的 `Iso * Vector3` 只旋转、不含平移，所以这里必须走 `Point3`。
    let mut zcam_all: Vec<f64> = Vec::new();
    let mut zcam: Vec<Vec<f64>> = Vec::new();
    for s in &scans {
        let inv = s.t_b_ci.inverse();
        let v: Vec<f64> = s
            .points
            .iter()
            .map(|p| inv.transform_point(&nalgebra::Point3::from(p * 1000.0)).coords.z)
            .collect();
        zcam_all.extend(v.iter().copied().filter(|z| *z > 1.0 && *z < 3000.0));
        zcam.push(v);
    }
    let z_med = median(&zcam_all);
    let lo = DEPTH_LO * z_med;
    let hi = DEPTH_HI * z_med;
    let mut depth_scans: Vec<DepthScan> = Vec::new();
    let mut removed_depth = 0usize;
    for (i, s) in scans.iter().enumerate() {
        let keep: Vec<bool> = zcam[i].iter().map(|z| *z >= lo && *z <= hi).collect();
        removed_depth += keep.iter().filter(|k| !**k).count();
        depth_scans.push(subset(s, &keep));
    }
    println!("[P0-2] 相机深度中位 {z_med:.1}mm，窗口 [{lo:.1}, {hi:.1}]，剔除 {removed_depth} 点");

    // ---- P0-3：跨视位一致性门 ----
    let t_p = pose7_to_iso(&t_b_p)?;
    let inv_p = t_p.inverse();
    let mut cells: HashMap<(i64, i64), Vec<(usize, usize, f64)>> = HashMap::new();
    for (vi, s) in depth_scans.iter().enumerate() {
        for (pi, p) in s.points.iter().enumerate() {
            let q = inv_p.transform_point(&nalgebra::Point3::from(p * 1000.0)).coords;
            let ix = q.x.floor() as i64;
            let iy = q.y.floor() as i64;
            cells.entry((ix, iy)).or_default().push((vi, pi, q.z));
        }
    }
    // 每格每视位均值 + 该视位在该格的点索引
    let per_view = |v: &[(usize, usize, f64)]| -> HashMap<usize, (f64, Vec<usize>)> {
        let mut per: HashMap<usize, (f64, Vec<usize>)> = HashMap::new();
        for (vi, pi, z) in v {
            let e = per.entry(*vi).or_insert((0.0, Vec::new()));
            e.0 += *z;
            e.1.push(*pi);
        }
        per
    };
    let mut ranges: Vec<f64> = Vec::new();
    for v in cells.values() {
        let per = per_view(v);
        if per.len() >= 2 {
            let mut means: Vec<f64> = per.values().map(|(s, idxs)| s / idxs.len() as f64).collect();
            means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ranges.push(means[means.len() - 1] - means[0]);
        }
    }
    let med_range = median(&ranges);
    let thr = CONSIST_K * med_range;
    let mut keep_flags: Vec<Vec<bool>> = depth_scans.iter().map(|s| vec![true; s.points.len()]).collect();
    let mut bad_cells = 0usize;
    let mut removed_consist = 0usize;
    for v in cells.values() {
        let per = per_view(v);
        if per.len() < 2 {
            continue;
        }
        let mut means: Vec<(usize, f64)> = per
            .iter()
            .map(|(vi, (s, idxs))| (*vi, s / idxs.len() as f64))
            .collect();
        means.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let r = means[means.len() - 1].1 - means[0].1;
        if r <= thr {
            continue;
        }
        bad_cells += 1;
        let mut sorted: Vec<f64> = means.iter().map(|(_, z)| *z).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = sorted[sorted.len() / 2];
        for (vi, m) in &means {
            if (*m - mid).abs() > thr * 0.5 {
                for pi in &per[vi].1 {
                    if keep_flags[*vi][*pi] {
                        keep_flags[*vi][*pi] = false;
                        removed_consist += 1;
                    }
                }
            }
        }
    }
    let mut consist_scans: Vec<DepthScan> = Vec::new();
    for (i, s) in depth_scans.iter().enumerate() {
        consist_scans.push(subset(s, &keep_flags[i]));
    }
    println!("[P0-3] 格内极差中位 {med_range:.2}mm，阈值 {thr:.2}mm，超限格 {bad_cells}，剔除 {removed_consist} 点");

    // ---- P0-4：自适应 σ̂ 门限 ----
    // 分位必须在**深度分层之后**的点云上算：分层前域里还混着背景点，σ̂ 的 P85 会被抬到 20mm，
    // 门限反而放宽（这正是本次 A/B 要先验证的一个副作用）。
    let mut sig: Vec<f64> = depth_scans
        .iter()
        .flat_map(|s| s.point_sigma_mm.iter().filter(|x| x.is_finite()).map(|&v| v as f64))
        .collect();
    sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // 分位数不能取高（P85 在 200803 上 = 19.9mm，比固定 10mm 还松）；改为**按目标保留率反解**：
    // 保留 40% / 30% 两档，与生产 gate=10（实际保留 39.5%）同量级，但跨场景自适应。
    let quant = |f: f64| -> f64 {
        if sig.is_empty() {
            10.0
        } else {
            sig[(((sig.len() - 1) as f64) * f).round() as usize]
        }
    };
    let gate_adapt = quant(0.40).max(3.0);
    let gate_strict = quant(0.30).max(3.0);
    println!("[P0-4] σ̂ 分位 P50={:.2} P60={:.2} P70={:.2} P85={:.2}mm → 保留40%门限 {:.2}mm，保留30%门限 {:.2}mm",
        quant(0.50), quant(0.60), quant(0.70), quant(0.85), gate_adapt, gate_strict);

    // ---- 四个变体 ----
    run_variant(&out, "A_base", &scans, &labels, 10.0, t_b_p)?;
    run_variant(&out, "B1_depth", &depth_scans, &labels, 10.0, t_b_p)?;
    run_variant(&out, "B2_consist", &consist_scans, &labels, 10.0, t_b_p)?;
    run_variant(&out, "B3_keep40", &consist_scans, &labels, gate_adapt, t_b_p)?;
    run_variant(&out, "B4_keep30", &consist_scans, &labels, gate_strict, t_b_p)?;

    let summary = json!({
        "gate_A": 10.0,
        "gate_keep40": gate_adapt,
        "gate_keep30": gate_strict,
        "depth_median_mm": z_med,
        "depth_window": [lo, hi],
        "removed_depth_points": removed_depth,
        "consist_median_range_mm": med_range,
        "consist_thr_mm": thr,
        "consist_bad_cells": bad_cells,
        "consist_removed_points": removed_consist,
        "variants": ["A_base", "B1_depth", "B2_consist", "B3_keep40", "B4_keep30"],
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary)?)?;
    println!("[完成] {}", out.display());
    Ok(())
}
