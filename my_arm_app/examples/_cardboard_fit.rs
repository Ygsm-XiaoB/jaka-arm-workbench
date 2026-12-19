//! 纸盒（cardboard）单视位拟合（离线）：用当前生产深度链（`depth_cloud_from_frames`）+ `from_points`
//! 对 `_analysis/R32_analyze_20261212_02/depth_cardboard_20261212_192620` 的 40 帧原始深度跑一次单视位拟合。
//! 离线约定同 `_stl_icp_check`：t_b_ci = identity、t_b_p = [0,0,0,0,0,0,1]（单位位姿）、to_flange 单位、
//! 内参取 meta.json（k1..k3=0）；全局 NURBS 参数取当前 config.json（nurbs_curv_k=0、cap=1.5、3×10 时域）。
//! 输出：`_analysis/R33_analyze_20261217_04/cardboard_fit/{surface.json, points.csv, diag/}`。

use anyhow::{Context, Result};
use nalgebra::Isometry3;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;

use my_arm_app::config::CameraIntrinsics;
use my_arm_app::vision::surface_scan::{depth_cloud_from_frames, from_points, nurbs_residuals};
use my_arm_app::vision::Frame;

const ID7: [f64; 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn main() -> Result<()> {
    let data = PathBuf::from(
        std::env::args().nth(1).unwrap_or_else(|| {
            r"E:\06.project_Code\_analysis\R32_analyze_20261212_02\depth_cardboard_20261212_192620".to_string()
        }),
    );
    let out = PathBuf::from(
        std::env::args().nth(2).unwrap_or_else(|| {
            r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\cardboard_fit".to_string()
        }),
    );
    std::fs::create_dir_all(out.join("diag"))?;

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(data.join("meta.json"))?)?;
    let ik = &meta["intrinsics"];
    let f = |k: &str| ik[k].as_f64().unwrap_or(0.0);
    let intr = CameraIntrinsics { fx: f("fx"), fy: f("fy"), cx: f("cx"), cy: f("cy"), k1: 0.0, k2: 0.0, p1: 0.0, p2: 0.0, k3: 0.0 };

    let mut cfg = (*my_arm_app::config::config()).clone();
    cfg.vision.calib_done = true;
    cfg.vision.camera.intrinsics = Some(intr);
    cfg.vision.camera.to_flange = Some(ID7);
    cfg.paths.vision_calib_dir = out.join("diag").to_string_lossy().to_string();
    println!(
        "[纸盒] cfg：nurbs_curv_k={} cap={} 时域={}×{}；场景：{}",
        cfg.vision.camera.depth.nurbs_curv_k,
        cfg.vision.camera.depth.curv_factor_cap,
        cfg.vision.camera.depth.temporal_segments,
        cfg.vision.camera.depth.frames_per_segment,
        meta["scene_note"].as_str().unwrap_or("?")
    );

    let mut frames: Vec<Frame> = Vec::new();
    for i in 0..400usize {
        let p = data.join(format!("frame_{i:03}.bin"));
        if !p.exists() {
            break;
        }
        let bytes = std::fs::read(&p)?;
        let mut d = Vec::with_capacity(bytes.len() / 2);
        for c in bytes.chunks_exact(2) {
            d.push(u16::from_le_bytes([c[0], c[1]]));
        }
        let dh = (d.len() / 1280) as u32;
        frames.push(Frame { seq: i as u64, t_host: Instant::now(), gray: Vec::new(), w: 1280, h: 800, depth: Some(d), depth_w: 1280, depth_h: dh, color: None });
    }
    println!("[纸盒] 读到 {} 帧原始深度", frames.len());
    let mut it = frames.into_iter();
    let t0 = Instant::now();
    let scan = depth_cloud_from_frames(&cfg, Isometry3::identity(), ID7, None, move || it.next(), || {})
        .context("depth_cloud_from_frames 失败")?;
    println!("[纸盒] 深度链输出点云 {} 点（σ̂ 长度 {}），用时 {:.1}s", scan.points.len(), scan.point_sigma_mm.len(), t0.elapsed().as_secs_f64());

    let s = from_points(&scan.points, ID7, "cardboard", "cardboard", "depth").context("from_points 失败")?;
    let p = s.patches.first().context("无面片")?;
    println!(
        "[纸盒] 拟合：n={} rms={:.4} body={:.4} bias={:+.4} outlier={:.2}% ctrl={}",
        p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.mean_signed_mm, p.fit.outlier_frac * 100.0,
        p.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
    );
    if let Some(res) = nurbs_residuals(&s, &scan.points, ID7) {
        let mut a: Vec<f64> = res.iter().map(|x| x.abs()).collect();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let q = |f: f64| a[(((a.len() - 1) as f64) * f).round() as usize];
        println!("[纸盒] 点到面 |残差|：P50={:.3} P90={:.3} P95={:.3} P99={:.3} max={:.3} mm", q(0.5), q(0.9), q(0.95), q(0.99), a[a.len() - 1]);
    }

    let p0 = s.patches.first();
    let fit = p0.map(|p| json!({"n": p.fit.n, "rms_mm": p.fit.rms_mm, "rms_body_mm": p.fit.rms_body_mm, "mean_signed_mm": p.fit.mean_signed_mm, "outlier_frac": p.fit.outlier_frac}));
    let nurbs = p0.and_then(|p| p.nurbs.as_ref()).map(|nb| json!({"deg": nb.deg, "knots_u": nb.knots_u, "knots_v": nb.knots_v, "ctrl": nb.ctrl.iter().map(|c| c.to_vec()).collect::<Vec<_>>()}));
    let pdom = p0.map(|p| json!({"domain": p.domain, "frame": p.frame}));
    std::fs::write(out.join("surface.json"), serde_json::to_string_pretty(&json!({"fit": fit, "nurbs": nurbs, "patch_frame_domain": pdom}))?)?;

    let mut o = String::from("x_mm,y_mm,z_mm,sigma_mm\n");
    for (i, q) in scan.points.iter().enumerate() {
        o.push_str(&format!("{:.3},{:.3},{:.3},{:.3}\n", q.x * 1000.0, q.y * 1000.0, q.z * 1000.0, scan.point_sigma_mm.get(i).copied().unwrap_or(f32::NAN)));
    }
    std::fs::write(out.join("points.csv"), o)?;
    println!("[纸盒] 写出 {}\\surface.json 与 points.csv", out.display());
    Ok(())
}
