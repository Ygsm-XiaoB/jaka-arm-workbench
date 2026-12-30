//! EXP-81~84 的仿真版（外围实验工具，不改生产代码）。
//!
//! - EXP-81 同视位重复：同一视位（az0/tilt15/320mm）10 批 ×10 帧；两条件：理想灰度 / 默认成像去阴影
//! - EXP-82 纯姿态扫描：板居中（光轴始终指向板中心），倾角 −20/−10/0/+10/+20°，每档 3 批 ×10 帧
//! - EXP-83 纯站位扫描：正视姿态固定，站位（等效板心像面平移）±50/±100/±150mm，每档 3 批 ×10 帧
//! - EXP-84 视位因素部分因子：`z`(240/300) `φ`(0/15°) `r`(0/0.45，像面径向=半高 400px 的 0.45)
//!   `倾角方位`(0/90°) `r方位`(0/90°) 的 2^(5-1)=16 次分辨度 V 设计（E=ABCD）；中心点重复 4 批；
//!   同图换算法侧标称参数 A/B/C/D 做检测/求解参数敏感性（原预处理 A/B/C/D 在当前工具未暴露，
//!   这里用内参/主点/板格距标称变体代替，口径见 README）。
//!   **自旋（绕法向）当前 `ViewSpec/to_pose` 无 roll 参数、棋盘图案不能旋转，未纳入**。
//!
//! 用法（cwd = `robot_control/my_arm_app`）：
//! `cargo +nightly run --release --example xview_exp8184 --features vision_cv -- <产物目录> [which]`
//! which：`all` / `81` / `82` / `83` / `84` / `81,82`。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use nalgebra as na;
use serde_json::{json, Value};

use my_arm_app::config::{config, AppConfig};
use my_arm_app::sim_lab as lab;
use my_arm_app::vision::detect::{detect_and_solve, detect_board, normalize_board_frame};
use my_arm_app::vision::{Frame, Iso};

const SEED_BASE: u64 = 20_261_228;
const G0: f64 = 34.0;
const FX1280: f64 = 632.274_350_973_574_9;

fn gray_ns() -> lab::GrayOpts {
    let mut g = lab::GrayOpts::default();
    g.shadow = 0.0;
    g
}

fn gray_ideal() -> lab::GrayOpts {
    let mut g = lab::GrayOpts::default();
    g.blur_sigma_px = 0.0;
    g.noise_sigma_dn = 0.0;
    g.black_dn = 0.0;
    g.white_dn = 255.0;
    g.background_dn = 200.0;
    g.vignette = 0.0;
    g.gradient = 0.0;
    g.shadow = 0.0;
    g.highlight_dn = 0.0;
    g.highlight_sigma_px = 0.0;
    g.jpeg_quality = 0;
    g.exposure_jitter = 0.0;
    g.link_highlight_depth = false;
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

fn angle_deg(a: &na::Vector3<f64>, b: &na::Vector3<f64>) -> f64 {
    let c = (a.dot(b) / (a.norm() * b.norm())).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

fn gen_gray_batch(
    scene: &str,
    pattern: lab::ViewPattern,
    stations: lab::StationLayout,
    frames: usize,
    opts: lab::GrayOpts,
    pose_err: lab::PoseErrSpec,
    seed: u64,
    data_root: &Path,
) -> Result<PathBuf> {
    let shape = lab::shape_of(lab::ShapeKind::Checkerboard, 100.0);
    let spec = lab::BatchSpec {
        shape,
        pattern,
        stations,
        frames,
        mode: lab::NoiseMode::Clean,
        seed,
        threads: 8,
        w: 1280,
        h: 800,
        scene: scene.to_string(),
        layout: "manual".to_string(),
        note: format!("xview_exp8184 仿真实验 {scene}（不是实机采集）"),
        pose_err,
        gray_w: 1280,
        gray_h: 800,
        gray_opts: opts,
        content: lab::BatchContent::GrayOnly,
        gray_every_frame: true,
        drop_rate: 0.0,
        time_jitter_ms: 0.0,
        edge_mix_px: 0,
    };
    let gray_root = data_root.join("仿真灰度图像");
    let depth_root = data_root.join("仿真深度图像");
    let intr = lab::Intr640::from_cfg(&config())?;
    let r = lab::batch::run(&spec, &depth_root, Some(&gray_root), &intr, None)
        .with_context(|| format!("生成批次 {scene} 失败"))?;
    Ok(r.gray_dir.unwrap_or(r.dir))
}

/// 对一批灰度图逐帧走生产 detect_and_solve，取板中心（物理黑格质心）/法向/平面高度。
fn analyze_batch(cfg: &AppConfig, dir: &Path) -> Result<Value> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
    let views_meta = meta["views"].as_array().context("meta 缺 views[]")?;
    let mut views = Vec::new();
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
        let mut frames_json = Vec::new();
        for fp in &files {
            let fname = fp.file_name().unwrap().to_string_lossy().to_string();
            let img = image::open(fp).with_context(|| format!("读图失败 {}", fp.display()))?.to_luma8();
            let (w, h) = img.dimensions();
            let frame = Frame {
                seq: 0,
                t_host: Instant::now(),
                gray: img.into_raw(),
                w,
                h,
                depth: None,
                depth_w: 0,
                depth_h: 0,
                color: None,
            };
            match detect_and_solve(&frame, cfg) {
                Ok(Some((t_ci_p, n_pts, rms_px))) => {
                    let c_b = detect_board(&frame.gray, w as usize, h as usize, &cfg.vision.target)
                        .ok()
                        .and_then(|mut r| {
                            if normalize_board_frame(&mut r.points, &cfg.vision.target) && !r.points.is_empty() {
                                let n = r.points.len() as f64;
                                let x = r.points.iter().map(|p| p.x_mm).sum::<f64>() / n;
                                let y = r.points.iter().map(|p| p.y_mm).sum::<f64>() / n;
                                Some(na::Vector3::new(x, y, 0.0))
                            } else {
                                None
                            }
                        });
                    let t_b_board = t_b_ci * t_ci_p;
                    let mut nrm = t_b_board.rotation * na::Vector3::z();
                    if nrm.z < 0.0 {
                        nrm = -nrm;
                    }
                    let d = nrm.dot(&t_b_board.translation.vector);
                    let theta = angle_deg(&nrm, &na::Vector3::z());
                    let center = c_b.map(|c| t_b_board * na::Point3::new(c.x, c.y, c.z));
                    let cetrue = na::Vector3::new(-5.0 / 9.0, 0.0, G0);
                    let cerr = center.map(|p| p.coords - cetrue);
                    frames_json.push(json!({
                        "file": fname,
                        "ok": true,
                        "n_points": n_pts,
                        "rms_px": rms_px,
                        "d_mm": d,
                        "e_d_mm": d - G0,
                        "theta_deg": theta,
                        "normal": [nrm.x, nrm.y, nrm.z],
                        "center_mm": center.map(|p| [p.x, p.y, p.z]),
                        "center_err_mm": cerr.map(|c| [c.x, c.y, c.z]),
                        "center_err_norm_mm": cerr.map(|c| c.norm()),
                    }));
                }
                Ok(None) => frames_json.push(json!({"file": fname, "ok": false, "reason": "未检出/编号失败"})),
                Err(e) => frames_json.push(json!({"file": fname, "ok": false, "reason": format!("{e:#}")})),
            }
        }
        views.push(json!({"label": label, "frames": frames_json}));
    }
    Ok(json!({"batch_dir": dir.display().to_string(), "views": views}))
}

fn run_one(
    scene: &str,
    pattern: lab::ViewPattern,
    stations: lab::StationLayout,
    frames: usize,
    opts: lab::GrayOpts,
    pose_err: lab::PoseErrSpec,
    seed: u64,
    cfg: &AppConfig,
    data_root: &Path,
) -> Result<Value> {
    let dir = gen_gray_batch(scene, pattern, stations, frames, opts, pose_err, seed, data_root)?;
    let mut v = analyze_batch(cfg, &dir)?;
    v["scene"] = json!(scene);
    v["seed"] = json!(seed);
    Ok(v)
}

fn zero_pose(seed: u64) -> lab::PoseErrSpec {
    lab::PoseErrSpec { seed, ..Default::default() }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "../../_analysis/xview_exp8184".to_string()));
    let which = args.next().unwrap_or_else(|| "all".to_string());
    let frames: usize = std::env::var("XVIEW_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(10);
    std::fs::create_dir_all(&out_dir)?;
    let cfg_arc = config();
    let cfg = cfg_arc.as_ref();
    let data_root = my_arm_app::public::path::data_warehouse_root().context("找不到 Data_Warehouse")?;
    let do_it = |tag: &str| which == "all" || which.split(',').any(|w| w.trim() == tag);
    let result_path = out_dir.join("exp8184_results.json");
    let mut doc: Value = if result_path.is_file() {
        serde_json::from_str(&std::fs::read_to_string(&result_path)?)?
    } else {
        json!({"note": "EXP-81~84 仿真版（xview_exp8184.rs）：棋盘板灰度 + 生产 detect_and_solve；非实机证据"})
    };

    // ---------------- EXP-81 同视位重复 ----------------
    if do_it("81") {
        let mut out81 = Vec::new();
        for cond in ["ideal", "ns"] {
            let opts = if cond == "ideal" { gray_ideal() } else { gray_ns() };
            let mut reps = Vec::new();
            for rep in 0..10u64 {
                let scene = format!("x81_{cond}_r{rep:02}");
                let pattern = lab::ViewPattern::Manual { views: vec![lab::ViewSpec::new(0.0, 15.0, 320.0)] };
                let v = run_one(&scene, pattern, lab::StationLayout::Single, frames, opts, zero_pose(SEED_BASE), SEED_BASE + rep * 101, cfg, &data_root)?;
                println!("[exp81] {cond} rep{rep} 完成：{}", v["batch_dir"].as_str().unwrap_or("?"));
                reps.push(v);
            }
            out81.push(json!({"cond": cond, "replicates": reps}));
        }
        doc["exp81"] = json!(out81);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
    }

    // ---------------- EXP-82 纯姿态扫描 ----------------
    if do_it("82") {
        let mut levels = Vec::new();
        for tilt in [-20.0f64, -10.0, 0.0, 10.0, 20.0] {
            let mut reps = Vec::new();
            for rep in 0..3u64 {
                let tstr = if tilt < 0.0 { format!("m{:.0}", -tilt) } else { format!("p{:.0}", tilt) };
                let scene = format!("x82_t{tstr}_r{rep}");
                let pattern = lab::ViewPattern::Manual { views: vec![lab::ViewSpec::new(0.0, tilt, 320.0)] };
                let v = run_one(&scene, pattern, lab::StationLayout::Single, frames, gray_ns(), zero_pose(SEED_BASE), SEED_BASE + rep * 101 + 7, cfg, &data_root)?;
                println!("[exp82] tilt={tilt} rep{rep} 完成：{}", v["batch_dir"].as_str().unwrap_or("?"));
                reps.push(v);
            }
            levels.push(json!({"tilt_deg": tilt, "replicates": reps}));
        }
        doc["exp82"] = json!(levels);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
    }

    // ---------------- EXP-83 纯站位扫描 ----------------
    if do_it("83") {
        let mut levels = Vec::new();
        for d in [50.0f64, 100.0, 150.0] {
            let mut reps = Vec::new();
            for rep in 0..3u64 {
                let scene = format!("x83_d{d:.0}_r{rep}");
                let pattern = lab::ViewPattern::Manual { views: vec![lab::ViewSpec::new(0.0, 0.0, 320.0)] };
                // Raster 2×1 间距 2d → 两站 ±d，板心等效像面平移约 ±(f*d/320) px
                let stations = lab::StationLayout::Raster { nx: 2, ny: 1, pitch_mm: 2.0 * d };
                let v = run_one(&scene, pattern, stations, frames, gray_ns(), zero_pose(SEED_BASE), SEED_BASE + rep * 101 + 13, cfg, &data_root)?;
                println!("[exp83] d={d} rep{rep} 完成：{}", v["batch_dir"].as_str().unwrap_or("?"));
                reps.push(v);
            }
            levels.push(json!({"station_pitch_half_mm": d, "replicates": reps}));
        }
        doc["exp83"] = json!(levels);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
    }

    // ---------------- EXP-84 视位因素部分因子 + 中心重复 + 同图标称变体 ----------------
    if do_it("84") {
        let mut runs = Vec::new();
        for idx in 0..16u64 {
            // a,b,c,d∈{−1,+1}；e = a*b*c*d（I=ABCDE，分辨度 V）
            let a = if (idx >> 0) & 1 == 1 { 1 } else { -1 };
            let b = if (idx >> 1) & 1 == 1 { 1 } else { -1 };
            let c = if (idx >> 2) & 1 == 1 { 1 } else { -1 };
            let d = if (idx >> 3) & 1 == 1 { 1 } else { -1 };
            let e = a * b * c * d;
            let z = if a > 0 { 300.0 } else { 240.0 };
            let phi = if b > 0 { 15.0 } else { 0.0 };
            let r = if c > 0 { 0.45 } else { 0.0 };
            let tilt_az = if d > 0 { 90.0 } else { 0.0 };
            let r_az = if e > 0 { 90.0 } else { 0.0 };
            let pattern = lab::ViewPattern::Manual { views: vec![lab::ViewSpec::new(tilt_az, phi, z)] };
            let stations = if r == 0.0 {
                lab::StationLayout::Single
            } else {
                // r 定义：像面径向偏移 = r × 半高 400px；再按视距折算为站位偏移（fx 用 config 1280 口径）
                let off_px = r * 400.0;
                let off_mm = off_px * z / FX1280;
                if r_az == 0.0 {
                    lab::StationLayout::Raster { nx: 2, ny: 1, pitch_mm: 2.0 * off_mm }
                } else {
                    lab::StationLayout::Raster { nx: 1, ny: 2, pitch_mm: 2.0 * off_mm }
                }
            };
            let scene = format!("x84_run{idx:02}");
            let v = run_one(&scene, pattern, stations, frames, gray_ns(), zero_pose(SEED_BASE), SEED_BASE + idx * 101 + 17, cfg, &data_root)?;
            println!("[exp84] run{idx:02} 完成：{}", v["batch_dir"].as_str().unwrap_or("?"));
            runs.push(json!({
                "run": idx,
                "factors": {"a_z": a, "b_phi": b, "c_r": c, "d_tilt_az": d, "e_r_az": e},
                "levels": {"z_mm": z, "phi_deg": phi, "r": r, "tilt_az_deg": tilt_az, "r_az_deg": r_az},
                "result": v,
            }));
        }
        doc["exp84_runs"] = json!(runs);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;

        // 中心点重复 4 批：z=270、φ=7.5°、az=45°、r=0（r 方位在 r=0 奇点无定义，按 EXP-84 说明置 0）
        let mut centers = Vec::new();
        for rep in 0..4u64 {
            let scene = format!("x84_ctr{rep}");
            let pattern = lab::ViewPattern::Manual { views: vec![lab::ViewSpec::new(45.0, 7.5, 270.0)] };
            let v = run_one(&scene, pattern, lab::StationLayout::Single, frames, gray_ns(), zero_pose(SEED_BASE), SEED_BASE + rep * 101 + 29, cfg, &data_root)?;
            println!("[exp84] 中心重复 {rep} 完成：{}", v["batch_dir"].as_str().unwrap_or("?"));
            centers.push(v);
        }
        doc["exp84_centers"] = json!(centers);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;

        // 同图换算法侧标称参数 A/B/C/D（不是原预处理阈值/滤波核/亚像素窗口，工具未暴露）
        let variant_cfgs: Vec<(&str, AppConfig)> = {
            let mut b = cfg.clone();
            if let Some(i) = b.vision.camera.intrinsics.as_mut() { i.fx *= 1.005; i.fy *= 1.005; }
            let mut c = cfg.clone();
            if let Some(i) = c.vision.camera.intrinsics.as_mut() { i.cx += 1.5; i.cy += 1.5; }
            let mut d = cfg.clone();
            d.vision.target.square_mm *= 1.005;
            vec![("A_base", cfg.clone()), ("B_intr_scale_0p5pct", b), ("C_principal_1p5px", c), ("D_square_0p5pct", d)]
        };
        let mut variant_out = Vec::new();
        for (name, vcfg) in &variant_cfgs {
            let mut per_batch = Vec::new();
            for ctr in &centers {
                let dir = PathBuf::from(ctr["batch_dir"].as_str().context("center batch_dir 缺失")?);
                let mut a = analyze_batch(vcfg, &dir)?;
                a["scene"] = ctr["scene"].clone();
                per_batch.push(a);
            }
            println!("[exp84] 变体 {name} 完成（{} 批同图）", per_batch.len());
            variant_out.push(json!({"variant": name, "batches": per_batch}));
        }
        doc["exp84_variants"] = json!(variant_out);
        std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
    }

    println!("[exp8184] 完成，结果：{}", result_path.display());
    Ok(())
}
