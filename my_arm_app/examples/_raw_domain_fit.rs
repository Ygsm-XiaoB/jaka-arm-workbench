//! 原始单视位（**不经时域/空间滤波**）+ 工作域扣除 的离线拟合（不走生产流程）：
//! - 数据：200803 的 `view_00_初始/frame_000.bin`（原始 uint16 0.1mm），逐像素 `pnp::unproject` → `t_b_ci·p_cam`（b 系 mm）；
//! - 工作域：对照已选出的工作域直接扣除——用当前深度链滤波后点云 `exp_200803_3x10/before/view_00_初始_points.csv`（9389 点）
//!   的 xy 1mm 栅格覆盖并膨胀 3mm 当掩膜，凡落在掩膜外的原始点一律剔除；
//! - 对域内原始点直接 `from_points` 拟合（全局 NURBS 参数取当前 config：λ=0、cap=1.5）；
//! - 输出 `raw_domain_fit/group3_all/surface.json`（供 Python 绝对精度/二维误差图）与 `raw_domain_fit/raw_domain_points_display.csv`（原始域内点云，等间隔抽样 ≤80000 点，供叠加图）。

use anyhow::{Context, Result};
use nalgebra::{Point3, Vector3};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use my_arm_app::config::CameraIntrinsics;
use my_arm_app::vision::pnp::unproject;
use my_arm_app::vision::pose7_to_iso;
use my_arm_app::vision::surface_scan::{from_points, set_nurbs_curv_factor_cap, set_nurbs_curv_lambda};

fn surf_json(s: &my_arm_app::planning::surface::Surface) -> Value {
    let p0 = s.patches.first();
    let fit = p0.map(|p| json!({"n": p.fit.n, "rms_mm": p.fit.rms_mm, "rms_body_mm": p.fit.rms_body_mm, "mean_signed_mm": p.fit.mean_signed_mm, "outlier_frac": p.fit.outlier_frac}));
    let nurbs = p0.and_then(|p| p.nurbs.as_ref()).map(|nb| json!({"deg": nb.deg, "knots_u": nb.knots_u, "knots_v": nb.knots_v, "ctrl": nb.ctrl.iter().map(|c| c.to_vec()).collect::<Vec<_>>()}));
    let pdom = p0.map(|p| json!({"domain": p.domain, "frame": p.frame}));
    json!({"fit": fit, "nurbs": nurbs, "patch_frame_domain": pdom})
}

fn main() -> Result<()> {
    let base = PathBuf::from(r"E:\06.project_Code\_analysis\R33_analyze_20261217_04");
    let data = base.join("mv_raw_indoor_daylight_20261217_200803");
    let out = base.join("raw_domain_fit");
    fs::create_dir_all(out.join("group3_all"))?;
    let meta: Value = serde_json::from_str(&fs::read_to_string(data.join("meta.json"))?)?;
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let fw = meta["color_w"].as_u64().unwrap_or(1280) as f64;
    let fh = meta["color_h"].as_u64().unwrap_or(800) as f64;
    let views = meta["views"].as_array().context("meta.views")?;
    let v0 = &views[0];
    let dir = v0["dir"].as_str().unwrap_or("view_00_初始").to_string();
    let pose: [f64; 7] = serde_json::from_value(v0["t_b_ci_pose7_mm"].clone())?;
    let t_b_ci = pose7_to_iso(&pose)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let cfg = my_arm_app::config::config();
    set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    println!("[raw域] 全局 NURBS：λ={}（=config.nurbs_curv_k） cap={}", cfg.vision.camera.depth.nurbs_curv_k, cfg.vision.camera.depth.curv_factor_cap);

    // ---- 工作域掩膜：滤波后点云 xy 的 1mm 栅格 + 3mm 膨胀 ----
    let bpath = base.join("exp_200803_3x10/before").join(format!("{dir}_points.csv"));
    let btxt = fs::read_to_string(&bpath).with_context(|| format!("读 {} 失败", bpath.display()))?;
    let radius: i32 = 3;
    let mut covered: HashSet<(i32, i32)> = HashSet::new();
    let mut nb = 0usize;
    for line in btxt.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let (Ok(x), Ok(y)) = (f[0].parse::<f64>(), f[1].parse::<f64>()) else { continue };
        let (ix, iy) = (x.floor() as i32, y.floor() as i32);
        for dx in -radius..=radius {
            for dy in -radius..=radius {
                covered.insert((ix + dx, iy + dy));
            }
        }
        nb += 1;
    }
    println!("[raw域] 工作域来自 {}（滤波后 {} 点）→ 1mm 栅格 + {}mm 膨胀，共 {} 格", bpath.display(), nb, radius, covered.len());

    // ---- 原始单帧 frame_000 反投影 + 域扣除 ----
    let bin = data.join(&dir).join("frame_000.bin");
    let bytes = fs::read(&bin).with_context(|| format!("读 {} 失败", bin.display()))?;
    let (dw, dh) = (v0["depth_w"].as_u64().unwrap_or(1280) as usize, v0["depth_h"].as_u64().unwrap_or(800) as usize);
    let mut pts_dom: Vec<Vector3<f64>> = Vec::new();
    let mut n_valid_raw = 0usize;
    let n = (dw * dh).min(bytes.len() / 2);
    for i in 0..n {
        let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        let z = raw as f64 * my_arm_app::vision::frame::DEPTH_UNIT_MM;
        if !(100.0..=3000.0).contains(&z) {
            continue;
        }
        n_valid_raw += 1;
        let du = i % dw;
        let dv = i / dw;
        let u = du as f64 * fw / dw as f64;
        let v = dv as f64 * fh / dh as f64;
        let p_cam = unproject(u, v, z, &intr);
        let pb = t_b_ci.transform_point(&Point3::from(p_cam)).coords; // mm
        let key = (pb.x.floor() as i32, pb.y.floor() as i32);
        if covered.contains(&key) {
            pts_dom.push(pb * 0.001); // 米
        }
    }
    println!("[raw域] frame_000 有效 {} 点 → 域内保留 {} 点（{:.1}%），域外/背景剔除 {} 点", n_valid_raw, pts_dom.len(), 100.0 * pts_dom.len() as f64 / n_valid_raw.max(1) as f64, n_valid_raw.saturating_sub(pts_dom.len()));
    anyhow::ensure!(!pts_dom.is_empty(), "域内没有原始点");

    let s = from_points(&pts_dom, t_b_p, "raw_domain", "raw_domain", "depth").context("from_points 失败")?;
    let p0 = s.patches.first().context("无面片")?;
    println!(
        "[raw域] 拟合（原始单视位域内点，λ={}）：n={} rms={:.4} body={:.4} bias={:+.4} outlier={:.2}% ctrl={}",
        cfg.vision.camera.depth.nurbs_curv_k, p0.fit.n, p0.fit.rms_mm, p0.fit.rms_body_mm, p0.fit.mean_signed_mm, p0.fit.outlier_frac * 100.0,
        p0.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
    );
    fs::write(out.join("group3_all").join("surface.json"), serde_json::to_string_pretty(&surf_json(&s))?)?;

    // ---- 显示用点云（等间隔抽样 ≤ 80000 点）----
    let step = ((pts_dom.len() as f64) / 80000.0).ceil().max(1.0) as usize;
    let mut o = String::from("x_mm,y_mm,z_mm\n");
    let mut shown = 0usize;
    for p in pts_dom.iter().step_by(step) {
        o.push_str(&format!("{:.3},{:.3},{:.3}\n", p.x * 1000.0, p.y * 1000.0, p.z * 1000.0));
        shown += 1;
    }
    fs::write(out.join("raw_domain_points_display.csv"), &o)?;
    println!("[raw域] 写出 {}\\group3_all\\surface.json 与 raw_domain_points_display.csv（{} 点抽样，全量 {}）", out.display(), shown, pts_dom.len());
    Ok(())
}
