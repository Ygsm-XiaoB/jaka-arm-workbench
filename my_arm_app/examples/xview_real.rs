//! 本机跨视位实机灰度图像复核（外围实验工具）：
//! 读 `vision_calib/handeye_20261212_125723` 的 13 张实机标定图 + `handeye_pairs.json` 的 `fk`，
//! 逐帧调**生产** `detect_and_solve` 得 `T_ci_p`，用 config 的 `to_flange` 外参算
//! `T_b_ci = FK · T_f_c`、`T_b_p = T_b_ci · T_ci_p`，导出逐帧板位姿/平面量/像面位置，供
//! `real_vs_model.py` 做“跨视位误差模型 vs 实机图像”的对比。
//!
//! 用法：`cargo +nightly run --release --example xview_real --features vision_cv -- <输出目录> [实机图像目录]`

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use nalgebra as na;
use serde_json::{json, Value};

use my_arm_app::config::config;
use my_arm_app::vision::detect::{detect_and_solve, detect_board, normalize_board_frame};
use my_arm_app::vision::{Frame, Iso};

fn iso7(p: &[f64]) -> Result<Iso> {
    anyhow::ensure!(p.len() == 7, "iso7 需要 7 个值");
    let q = na::UnitQuaternion::from_quaternion(na::Quaternion::new(p[6], p[3], p[4], p[5]));
    Ok(Iso::from_parts(
        na::Translation3::from(na::Vector3::new(p[0], p[1], p[2])),
        q,
    ))
}

fn mat(m: &Iso) -> [[f64; 4]; 4] {
    let r = m.rotation.to_rotation_matrix();
    let t = m.translation.vector;
    let mut a = [[0.0f64; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = r[(i, j)];
        }
        a[i][3] = t[i];
    }
    a[3][3] = 1.0;
    a
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "../../_analysis/xview_real".to_string()));
    let img_dir = PathBuf::from(args.next().unwrap_or_else(|| "vision_calib/handeye_20261212_125723".to_string()));
    std::fs::create_dir_all(&out_dir)?;
    let cfg_arc = config();
    let cfg = cfg_arc.as_ref();
    let to_flange = cfg
        .vision
        .camera
        .to_flange
        .ok_or_else(|| anyhow::anyhow!("config 缺 vision.camera.to_flange"))?;
    let tfc = iso7(&to_flange)?;
    let intr = cfg.vision.camera.intrinsics.as_ref().context("config 缺内参")?;

    let pairs: Value = serde_json::from_str(&std::fs::read_to_string(img_dir.join("handeye_pairs.json"))?)?;
    let pairs = pairs.as_array().context("handeye_pairs.json 不是数组")?;
    let mut imgs: Vec<PathBuf> = std::fs::read_dir(&img_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .map(|n| {
                    let s = n.to_string_lossy();
                    s.starts_with("img_") && (s.ends_with(".png") || s.ends_with(".jpg") || s.ends_with(".bmp"))
                })
                .unwrap_or(false)
        })
        .collect();
    imgs.sort();
    anyhow::ensure!(imgs.len() == pairs.len(), "图像数 {} 与 pairs 数 {} 不一致", imgs.len(), pairs.len());

    let mut frames_out = Vec::new();
    for (idx, (ip, pr)) in imgs.iter().zip(pairs.iter()).enumerate() {
        let fname = ip.file_name().unwrap().to_string_lossy().to_string();
        let fk = pr["fk"].as_array().context("pair 缺 fk")?;
        let fkv: Vec<f64> = fk.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect();
        let tbf = iso7(&fkv)?;
        let t_b_ci = tbf * tfc;
        let img = image::open(ip).with_context(|| format!("读图失败 {}", ip.display()))?.to_luma8();
        let (w, h) = img.dimensions();
        let gray = img.into_raw();
        let mean_g = gray.iter().map(|&x| x as f64).sum::<f64>() / gray.len() as f64;
        let std_g = (gray.iter().map(|&x| ((x as f64) - mean_g).powi(2)).sum::<f64>() / gray.len() as f64).sqrt();
        let frame = Frame {
            seq: idx as u64, t_host: Instant::now(), gray: gray.clone(), w, h,
            depth: None, depth_w: 0, depth_h: 0, color: None,
        };
        let mut row = json!({
            "idx": idx, "file": fname, "image_dir": img_dir.display().to_string(),
            "gray_mean": mean_g, "gray_std": std_g,
            "fk": fkv,
            "t_b_ci": mat(&t_b_ci),
        });
        match detect_and_solve(&frame, cfg) {
            Ok(Some((t_ci_p, n_pts, rms_px))) => {
                let t_b_p = t_b_ci * t_ci_p;
                let mut nrm = t_b_p.rotation * na::Vector3::z();
                if nrm.z < 0.0 {
                    nrm = -nrm;
                }
                let d = nrm.dot(&t_b_p.translation.vector);
                // 检测板系点：用于像面中心/径向像素与物理黑格质心
                let mut radial_px = f64::NAN;
                let mut tilt_deg = f64::NAN;
                let mut center = Value::Null;
                let mut c_b = Value::Null;
                if let Ok(mut r) = detect_board(&frame.gray, w as usize, h as usize, &cfg.vision.target) {
                    let um = r.points.iter().map(|p| p.u).sum::<f64>() / r.points.len().max(1) as f64;
                    let vm = r.points.iter().map(|p| p.v).sum::<f64>() / r.points.len().max(1) as f64;
                    radial_px = ((um - intr.cx).powi(2) + (vm - intr.cy).powi(2)).sqrt();
                    if normalize_board_frame(&mut r.points, &cfg.vision.target) && !r.points.is_empty() {
                        let n = r.points.len() as f64;
                        let x = r.points.iter().map(|p| p.x_mm).sum::<f64>() / n;
                        let y = r.points.iter().map(|p| p.y_mm).sum::<f64>() / n;
                        c_b = json!([x, y]);
                        let pt = t_b_p * na::Point3::new(x, y, 0.0);
                        center = json!([pt.x, pt.y, pt.z]);
                    }
                    // 相机系板法向与光轴夹角
                    let nc = t_ci_p.rotation * na::Vector3::z();
                    tilt_deg = (nc.z.abs().clamp(0.0, 1.0)).acos().to_degrees();
                }
                row["ok"] = json!(true);
                row["n_points"] = json!(n_pts);
                row["rms_px"] = json!(rms_px);
                row["t_ci_p"] = json!(mat(&t_ci_p));
                row["t_b_p"] = json!(mat(&t_b_p));
                row["normal_b"] = json!([nrm.x, nrm.y, nrm.z]);
                row["d_mm"] = json!(d);
                row["center_mm"] = center;
                row["c_b"] = c_b;
                row["radial_px"] = json!(radial_px);
                row["tilt_deg"] = json!(tilt_deg);
                row["dist_mm"] = json!(t_ci_p.translation.vector.z);
            }
            Ok(None) => {
                row["ok"] = json!(false);
                row["reason"] = json!("detect_and_solve 返回 None");
            }
            Err(e) => {
                row["ok"] = json!(false);
                row["reason"] = json!(format!("{e:#}"));
            }
        }
        println!("[xview_real] {}：ok={}", fname, row["ok"]);
        frames_out.push(row);
    }
    let doc = json!({
        "note": "本机实机 handeye_20261212_125723 13 张标定板灰度图，逐帧生产 detect_and_solve；T_b_p = FK·to_flange·T_ci_p。不是仿真数据。",
        "image_dir": img_dir.display().to_string(),
        "to_flange": to_flange,
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "k1": intr.k1, "k2": intr.k2},
        "frames": frames_out,
    });
    let p = out_dir.join("real_handeye.json");
    std::fs::write(&p, serde_json::to_string_pretty(&doc)?)?;
    println!("[xview_real] 写出：{}", p.display());
    Ok(())
}
