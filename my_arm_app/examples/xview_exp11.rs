//! EXP-11（跨视位校准：重叠特征点 × 重解平面联合平差）的仿真离线观测生成器。
//!
//! 生成 4 批棋盘灰度数据：视位固定为 (az0,15°,320mm) 与 (az180,15°,320mm) 两个跨视位；
//! 通过 hand-eye 平移注入两视位间的相对拼缝：s=0（基线）、1.2、2.5、9.0 mm
//! （两视位在 b 系位移相反 → 两视位板点云相对差约 2s = 2.4/5/18mm）。
//! 对每视位每帧调生产 `detect_and_solve` + `detect_board`/`normalize_board_frame`，
//! 导出 54 个黑格中心在板系与 p 系（mm）的坐标，供 `exp11_post.py` 做
//! 面内重叠通道 / 平面通道 / 联合平差与留一残差（不改生产代码）。
//!
//! 用法：`cargo +nightly run --release --example xview_exp11 --features vision_cv -- <产物目录>`

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use nalgebra as na;
use serde_json::{json, Value};

use my_arm_app::config::{config, AppConfig};
use my_arm_app::sim_lab as lab;
use my_arm_app::vision::detect::{detect_and_solve, detect_board, normalize_board_frame};
use my_arm_app::vision::{Frame, Iso};

const SEED_BASE: u64 = 20_261_228;

fn gray_ns() -> lab::GrayOpts {
    let mut g = lab::GrayOpts::default();
    g.shadow = 0.0;
    g
}

fn pose6_to_iso(v: &Value) -> Result<Iso> {
    let a = v.as_array().context("位姿不是数组")?;
    anyhow::ensure!(a.len() == 6, "仿真位姿应为 6 元数组");
    let g = |i: usize| a[i].as_f64().context("位姿项不是数字");
    Ok(Iso::from_parts(
        na::Translation3::from(na::Vector3::new(g(0)?, g(1)?, g(2)?)),
        na::UnitQuaternion::from_euler_angles(g(3)?, g(4)?, g(5)?),
    ))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "../../_analysis/xview_exp11".to_string()));
    std::fs::create_dir_all(&out_dir)?;
    let frames: usize = std::env::var("XVIEW_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let cfg_arc = config();
    let cfg: &AppConfig = cfg_arc.as_ref();
    let data_root = my_arm_app::public::path::data_warehouse_root().context("找不到 Data_Warehouse")?;
    let gray_root = data_root.join("仿真灰度图像");
    let depth_root = data_root.join("仿真深度图像");
    let intr = lab::Intr640::from_cfg(cfg)?;
    let shape = lab::shape_of(lab::ShapeKind::Checkerboard, 100.0);

    let mut batches_out = Vec::new();
    for (tag, s) in [("s0", 0.0f64), ("s12", 1.2), ("s25", 2.5), ("s90", 9.0)] {
        let scene = format!("x11_{tag}");
        let spec = lab::BatchSpec {
            shape: shape.clone(),
            pattern: lab::ViewPattern::Manual {
                views: vec![lab::ViewSpec::new(0.0, 15.0, 320.0), lab::ViewSpec::new(180.0, 15.0, 320.0)],
            },
            stations: lab::StationLayout::Single,
            frames,
            mode: lab::NoiseMode::Clean,
            seed: SEED_BASE,
            threads: 8,
            w: 1280,
            h: 800,
            scene: scene.clone(),
            layout: "manual".to_string(),
            note: format!("xview_exp11 仿真：handeye 平移 {s}mm，两个跨视位（非实机）"),
            pose_err: lab::PoseErrSpec { handeye_trans_mm: s, seed: SEED_BASE, ..Default::default() },
            gray_w: 1280,
            gray_h: 800,
            gray_opts: gray_ns(),
            content: lab::BatchContent::GrayOnly,
            gray_every_frame: true,
            drop_rate: 0.0,
            time_jitter_ms: 0.0,
            edge_mix_px: 0,
        };
        let r = lab::batch::run(&spec, &depth_root, Some(&gray_root), &intr, None)
            .with_context(|| format!("生成 EXP-11 批次 {scene} 失败"))?;
        let dir = r.gray_dir.unwrap_or(r.dir);
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
        let views_meta = meta["views"].as_array().context("meta 缺 views[]")?;
        let mut views_out = Vec::new();
        for vm in views_meta {
            let label = vm["label"].as_str().unwrap_or("?").to_string();
            let dir_name = vm["dir"].as_str().context("view 缺 dir")?;
            let vdir = dir.join(dir_name);
            let t_b_ci = pose6_to_iso(&vm["t_b_ci_pose7_mm"])?;
            let mut files: Vec<PathBuf> = std::fs::read_dir(&vdir)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| {
                            let s = n.to_string_lossy();
                            s.starts_with("frame_") && s.ends_with("_gray.bmp")
                        })
                        .unwrap_or(false)
                })
                .collect();
            files.sort();
            let mut frames_out = Vec::new();
            for fp in &files {
                let fname = fp.file_name().unwrap().to_string_lossy().to_string();
                let img = image::open(fp)?.to_luma8();
                let (w, h) = img.dimensions();
                let frame = Frame {
                    seq: 0, t_host: Instant::now(), gray: img.into_raw(), w, h,
                    depth: None, depth_w: 0, depth_h: 0, color: None,
                };
                match detect_and_solve(&frame, cfg) {
                    Ok(Some((t_ci_p, n_pts, rms_px))) => {
                        let mut pts = match detect_board(&frame.gray, w as usize, h as usize, &cfg.vision.target) {
                            Ok(r) => r,
                            Err(e) => {
                                frames_out.push(json!({"file": fname, "ok": false, "reason": format!("detect_board 失败: {e:#}")}));
                                continue;
                            }
                        };
                        if !normalize_board_frame(&mut pts.points, &cfg.vision.target) {
                            frames_out.push(json!({"file": fname, "ok": false, "reason": "normalize_board_frame 失败"}));
                            continue;
                        }
                        let t_b_board = t_b_ci * t_ci_p;
                        let mut keys = Vec::new();
                        let mut pp = Vec::new();
                        for bp in &pts.points {
                            let q = t_b_board * na::Point3::new(bp.x_mm, bp.y_mm, 0.0);
                            keys.push([bp.x_mm, bp.y_mm]);
                            pp.push([q.x, q.y, q.z]);
                        }
                        frames_out.push(json!({
                            "file": fname, "ok": true, "n_points": n_pts, "rms_px": rms_px,
                            "key": keys, "p_mm": pp,
                        }));
                    }
                    Ok(None) => frames_out.push(json!({"file": fname, "ok": false, "reason": "detect_and_solve 返回 None"})),
                    Err(e) => frames_out.push(json!({"file": fname, "ok": false, "reason": format!("{e:#}")})),
                }
            }
            views_out.push(json!({"label": label, "frames": frames_out}));
        }
        println!("[exp11] {tag}（s={s}mm）完成：{}", dir.display());
        batches_out.push(json!({"tag": tag, "handeye_trans_mm": s, "batch_dir": dir.display().to_string(), "views": views_out}));
    }
    let doc = json!({
        "note": "EXP-11 仿真：棋盘黑格中心作重叠特征；两视位 az0/az180（tilt15°/320mm）跨视位；手眼平移 s 注入相对拼缝≈2s；非同实机证据。",
        "batch_spec": {"frames": frames, "views": ["az0_tilt15", "az180_tilt15"], "gray": "默认成像去阴影（shadow=0）"},
        "batches": batches_out,
    });
    let p = out_dir.join("exp11_observations.json");
    std::fs::write(&p, serde_json::to_string_pretty(&doc)?)?;
    println!("[exp11] 观测已写出：{}", p.display());
    Ok(())
}
