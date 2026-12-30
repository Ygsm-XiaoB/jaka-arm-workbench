//! 生产深度建面链路的跨视位相对误差 / 绝对误差来源对照（外围实验工具）。
//!
//! 与 `xview_err`（灰度检测/PnP 链）同一场景、同一视位计划、同一注入参数：
//! 1. `sim_lab::batch::run` 生成棋盘板的深度离线批次（8 视位 × 30 帧 × 1280×800，DepthOnly）；
//! 2. 逐视位调用**生产** `vision::surface_scan::depth_cloud_from_frames`（时域降噪→取域→反投影）；
//! 3. 对返回的 p 系点云（米）做平面拟合，得到板面法向 `n` 与平面高度 `d`，与真值（z=g0、法向 +z）比较；
//!    并计算各视位之间的两两差（跨视位差模）。
//!
//! 用法（cwd = `robot_control/my_arm_app`）：
//! ```text
//! cargo +nightly run --release --example xview_depth --features vision_cv -- <产物目录> [组过滤]
//! ```
//! 环境变量：`XVIEW_VIEWS`（默认 8）、`XVIEW_DEPTH_FRAMES`（默认 30，与生产 3 段 × 10 帧一致）。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use nalgebra as na;
use serde_json::{json, Value};

use my_arm_app::config::config;
use my_arm_app::sim_lab as lab;
use my_arm_app::vision::surface_scan::depth_cloud_from_frames;
use my_arm_app::vision::{Frame, Iso};

#[derive(Clone)]
struct DGroup {
    id: &'static str,
    desc: &'static str,
    he_t: f64,
    he_r: f64,
    rb_t: f64,
    rb_r: f64,
    pose_seed: u64,
    mode: &'static str,
    core: bool,
}

const SEED_DEFAULT: u64 = 20_261_228;
const SEED_2: u64 = 20_261_229;

fn mode_of(s: &str) -> lab::NoiseMode {
    match s {
        "Clean" => lab::NoiseMode::Clean,
        "Baseline" => lab::NoiseMode::Baseline,
        "Mild" => lab::NoiseMode::Mild,
        "Severe" => lab::NoiseMode::Severe,
        "SevereV2" => lab::NoiseMode::SevereV2,
        "SevereV3" => lab::NoiseMode::SevereV3,
        "Glare" => lab::NoiseMode::Glare,
        _ => lab::NoiseMode::SevereV3,
    }
}

fn groups() -> Vec<DGroup> {
    let mut v = Vec::new();
    let mk = |id, desc, he_t, he_r, rb_t, rb_r, seed, mode, core| DGroup {
        id,
        desc,
        he_t,
        he_r,
        rb_t,
        rb_r,
        pose_seed: seed,
        mode,
        core,
    };
    // 深度噪声档梯度（无位姿误差）
    v.push(mk("d_clean", "深度基线：Clean 噪声 + 无位姿误差", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "Clean", true));
    v.push(mk("d_base", "深度噪声 Baseline（空场基线噪声）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "Baseline", true));
    v.push(mk("d_mild", "深度噪声 Mild（纸盒类低反光）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "Mild", true));
    v.push(mk("d_v3", "深度噪声 SevereV3（默认重噪声）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "SevereV3", true));
    // 位姿误差源（Clean 噪声以隔离）
    v.push(mk("d_he_t2", "手眼平移 2mm（Clean）", 2.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "Clean", true));
    v.push(mk("d_he_r05", "手眼旋转 0.5°（Clean）", 0.0, 0.5, 0.0, 0.0, SEED_DEFAULT, "Clean", true));
    v.push(mk("d_rb_t2", "机械臂平移 2mm（Clean）", 0.0, 0.0, 2.0, 0.0, SEED_DEFAULT, "Clean", true));
    v.push(mk("d_rb_r05", "机械臂旋转 0.5°（Clean）", 0.0, 0.0, 0.0, 0.5, SEED_DEFAULT, "Clean", true));
    v.push(mk("d_rb_r05_s2", "机械臂旋转 0.5°（种子2，Clean）", 0.0, 0.0, 0.0, 0.5, SEED_2, "Clean", true));
    v.push(mk("d_all_v3", "全位姿误差（手眼+机械臂各 2mm/0.5°）+ SevereV3", 2.0, 0.5, 2.0, 0.5, SEED_DEFAULT, "SevereV3", true));
    v.push(mk("d_glare", "深度噪声 Glare（局部高反光失效）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, "Glare", false));
    v
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { return f64::NAN; }
    v.iter().sum::<f64>() / v.len() as f64
}
fn rms(v: &[f64]) -> f64 {
    if v.is_empty() { return f64::NAN; }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return f64::NAN; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((s.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    s[k]
}

fn pose6_to_iso(v: &Value) -> Result<Iso> {
    let a = v.as_array().with_context(|| format!("位姿不是数组: {v}"))?;
    anyhow::ensure!(a.len() == 6, "仿真位姿应为 6 元数组，实际 {}", a.len());
    let g = |i: usize| a[i].as_f64().context("位姿项不是数字");
    let t = na::Vector3::new(g(0)?, g(1)?, g(2)?);
    let q = na::UnitQuaternion::from_euler_angles(g(3)?, g(4)?, g(5)?);
    Ok(Iso::from_parts(na::Translation3::from(t), q))
}

fn angle_deg(a: &na::Vector3<f64>, b: &na::Vector3<f64>) -> f64 {
    let c = (a.dot(b) / (a.norm() * b.norm())).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

/// 点云平面拟合（PCA）：返回（法向取 z>0、质心 mm、平面高度 d=n·centroid mm、残差序列 mm）
fn fit_plane_pts(pts_mm: &[na::Vector3<f64>]) -> Option<(na::Vector3<f64>, na::Vector3<f64>, f64, Vec<f64>)> {
    if pts_mm.len() < 10 {
        return None;
    }
    let n = pts_mm.len() as f64;
    let c = pts_mm.iter().sum::<na::Vector3<f64>>() / n;
    let mut cov = na::Matrix3::zeros();
    for p in pts_mm {
        let d = p - c;
        cov += d * d.transpose();
    }
    cov /= n;
    let eig = na::SymmetricEigen::new(cov);
    // 最小特征值对应的特征向量
    let mut idx = 0;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[idx] {
            idx = i;
        }
    }
    let mut normal = eig.eigenvectors.column(idx).into_owned();
    if normal.z < 0.0 {
        normal = -normal;
    }
    if normal.norm() < 1e-12 {
        return None;
    }
    let normal = normal.normalize();
    let d = normal.dot(&c);
    let resid: Vec<f64> = pts_mm.iter().map(|p| normal.dot(&(*p - c))).collect();
    Some((normal, c, d, resid))
}

fn run_group(
    g: &DGroup,
    data_root: &Path,
    cfg: &my_arm_app::config::AppConfig,
    intr: &lab::Intr640,
    frames: usize,
    n_views: usize,
) -> Result<Value> {
    let t0 = Instant::now();
    // 深度链用 200×200mm 平面工件（g0=34mm）：棋盘板只有 120×90mm，占 1280×800 全帧 4.05%，
    // 低于生产取域门槛 5%，会被生产链判"无满足面积门槛的域"；这里换成同高同材质的平面件，
    // 让生产取域正常走通（灰度检测链对照仍用棋盘板）。
    let shape = lab::shape_of(lab::ShapeKind::Plane, 100.0);
    let g0 = shape.g0_mm;
    let spec = lab::BatchSpec {
        shape,
        pattern: lab::ViewPattern::Ring {
            count: n_views,
            tilt_deg: 15.0,
            dist_mm: 320.0,
        },
        stations: lab::StationLayout::Single,
        frames,
        mode: mode_of(g.mode),
        seed: SEED_DEFAULT,
        threads: 8,
        w: 1280,
        h: 800,
        scene: format!("xviewd_{}", g.id),
        layout: "ring".to_string(),
        note: format!("xview_depth 仿真深度实验组 {}：{}（不是实机采集）", g.id, g.desc),
        pose_err: lab::PoseErrSpec {
            handeye_trans_mm: g.he_t,
            handeye_rot_deg: g.he_r,
            robot_trans_mm: g.rb_t,
            robot_rot_deg: g.rb_r,
            seed: g.pose_seed,
        },
        gray_w: 1280,
        gray_h: 800,
        gray_opts: lab::GrayOpts::default(),
        content: lab::BatchContent::DepthOnly,
        gray_every_frame: false,
        drop_rate: 0.0,
        time_jitter_ms: 0.0,
        edge_mix_px: 6,
    };
    let depth_root = data_root.join("仿真深度图像");
    let r = lab::batch::run(&spec, &depth_root, None, intr, None)
        .with_context(|| format!("生成深度组 {} 批次失败", g.id))?;
    let batch_dir = r.dir.clone();
    println!("[xviewd] 组 {} 生成完成：{}（{:.1}s）", g.id, batch_dir.display(), r.elapsed_s);

    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(batch_dir.join("meta.json"))
            .with_context(|| format!("读不到 {}/meta.json", batch_dir.display()))?,
    )?;
    let views_meta = meta["views"].as_array().context("meta 缺 views[]")?;

    let mut view_rows = Vec::new();
    let mut vd: Vec<f64> = Vec::new();
    let mut vn: Vec<na::Vector3<f64>> = Vec::new();
    let mut vz: Vec<Vec<f64>> = Vec::new(); // 每视位逐点 z 误差（mm）
    let mut all_z_err: Vec<f64> = Vec::new();
    let mut all_abs_z_err: Vec<f64> = Vec::new();
    let mut plane_d_err: Vec<f64> = Vec::new();
    let mut plane_theta: Vec<f64> = Vec::new();

    for vm in views_meta {
        let label = vm["label"].as_str().unwrap_or("?").to_string();
        let dir_name = vm["dir"].as_str().context("view 缺 dir")?;
        let vdir = batch_dir.join(dir_name);
        let t_b_ci = pose6_to_iso(&vm["t_b_ci_pose7_mm"])?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(&vdir)
            .with_context(|| format!("读不到视位目录 {}", vdir.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().map(|e| e == "bin").unwrap_or(false)
                    && p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("frame_"))
                        .unwrap_or(false)
            })
            .collect();
        files.sort();
        anyhow::ensure!(!files.is_empty(), "视位 {} 没有深度帧", vdir.display());
        // 读入全部帧（0.1mm u16 码值，与生产 offline::OfflineView::grab 同口径）
        let mut frames_vec: Vec<Frame> = Vec::new();
        for (fi, fp) in files.iter().enumerate() {
            let bytes = std::fs::read(fp).with_context(|| format!("读帧失败 {}", fp.display()))?;
            let depth: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let f = Frame {
                seq: fi as u64,
                t_host: Instant::now(),
                gray: Vec::new(),
                w: 1280,
                h: 800,
                depth: Some(depth),
                depth_w: 1280,
                depth_h: 800,
                color: None,
            };
            frames_vec.push(f);
        }
        let mut idx = 0usize;
        let t_view = Instant::now();
        let scan_res = depth_cloud_from_frames(
            cfg,
            t_b_ci,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            None,
            || {
                if idx < frames_vec.len() {
                    let f = frames_vec[idx].clone();
                    idx += 1;
                    Some(f)
                } else {
                    None
                }
            },
            || {},
        );
        let view_s = t_view.elapsed().as_secs_f64();
        match scan_res {
            Ok(scan) => {
                let n_pts = scan.points.len();
                let n_all = scan.all_points.len();
                let pts_mm: Vec<na::Vector3<f64>> = scan
                    .points
                    .iter()
                    .map(|p| na::Vector3::new(p.x * 1000.0, p.y * 1000.0, p.z * 1000.0))
                    .collect();
                let fit = fit_plane_pts(&pts_mm);
                let mut row = json!({
                    "label": label,
                    "domain_failed": scan.domain_failed,
                    "domain_touches_edge": scan.domain_touches_edge,
                    "n_points": n_pts,
                    "n_all_points": n_all,
                    "elapsed_s": view_s,
                });
                if let Some((normal, c, d, resid)) = &fit {
                    let theta = angle_deg(normal, &na::Vector3::z());
                    let z_err: Vec<f64> = pts_mm.iter().map(|p| p.z - g0).collect();
                    let abs_z: Vec<f64> = z_err.iter().map(|x| x.abs()).collect();
                    vd.push(*d);
                    vn.push(*normal);
                    vz.push(z_err.clone());
                    for &x in &z_err {
                        all_z_err.push(x);
                    }
                    for &x in &abs_z {
                        all_abs_z_err.push(x);
                    }
                    plane_d_err.push(d - g0);
                    plane_theta.push(theta);
                    row["plane_theta_deg"] = json!(theta);
                    row["plane_d_mm"] = json!(d);
                    row["plane_d_err_mm"] = json!(d - g0);
                    row["centroid_mm"] = json!([c.x, c.y, c.z]);
                    row["pts_z_bias_mm"] = json!(mean(&z_err));
                    row["pts_z_rms_mm"] = json!(rms(&z_err));
                    row["pts_abs_z_p50_mm"] = json!(pct(&abs_z, 0.5));
                    row["pts_abs_z_p95_mm"] = json!(pct(&abs_z, 0.95));
                    row["plane_resid_rms_mm"] = json!(rms(resid));
                }
                view_rows.push(row);
            }
            Err(e) => {
                println!("[xviewd] 组 {} 视位 {} 深度链失败：{e:#}", g.id, label);
                view_rows.push(json!({
                    "label": label,
                    "failed": true,
                    "reason": format!("{e:#}"),
                    "elapsed_s": view_s,
                }));
            }
        }
    }

    let mut dd_abs: Vec<f64> = Vec::new();
    let mut dth: Vec<f64> = Vec::new();
    for i in 0..vd.len() {
        for j in (i + 1)..vd.len() {
            dd_abs.push((vd[i] - vd[j]).abs());
            dth.push(angle_deg(&vn[i], &vn[j]));
        }
    }
    let mut dd_ref1 = Vec::new();
    let mut dth_ref1 = Vec::new();
    for i in 1..vd.len() {
        dd_ref1.push((vd[i] - vd[0]).abs());
        dth_ref1.push(angle_deg(&vn[i], &vn[0]));
    }
    // 跨视位逐点差：在各自点云上直接看逐点 z 误差的视位离散（各视位 z_err 中位数之差已由 dd_abs 给）
    let view_z_med: Vec<f64> = vz.iter().map(|v| pct(v, 0.5)).collect();
    let mut dz_med_abs = Vec::new();
    for i in 0..view_z_med.len() {
        for j in (i + 1)..view_z_med.len() {
            dz_med_abs.push((view_z_med[i] - view_z_med[j]).abs());
        }
    }
    let abs_d_err: Vec<f64> = plane_d_err.iter().map(|x| x.abs()).collect();
    let total_s = t0.elapsed().as_secs_f64();
    let summary = json!({
        "n_views_ok": vd.len(),
        "n_views_failed": view_rows.iter().filter(|r| r["failed"].as_bool().unwrap_or(false)).count(),
        "n_pairs": dd_abs.len(),
        "n_points_total": all_z_err.len(),
        "abs_z_bias_mm": mean(&all_z_err),
        "abs_z_rms_mm": rms(&all_z_err),
        "abs_z_abs_p50_mm": pct(&all_abs_z_err, 0.5),
        "abs_z_abs_p95_mm": pct(&all_abs_z_err, 0.95),
        "abs_z_abs_max_mm": pct(&all_abs_z_err, 1.0),
        "abs_plane_d_bias_mm": mean(&plane_d_err),
        "abs_plane_d_rms_mm": rms(&plane_d_err),
        "abs_plane_d_abs_p95_mm": pct(&abs_d_err, 0.95),
        "abs_plane_theta_rms_deg": rms(&plane_theta),
        "abs_plane_theta_p95_deg": pct(&plane_theta, 0.95),
        "rel_d_diff_rms_mm": rms(&dd_abs),
        "rel_d_diff_p50_mm": pct(&dd_abs, 0.5),
        "rel_d_diff_p95_mm": pct(&dd_abs, 0.95),
        "rel_d_diff_max_mm": pct(&dd_abs, 1.0),
        "rel_theta_diff_rms_deg": rms(&dth),
        "rel_theta_diff_p50_deg": pct(&dth, 0.5),
        "rel_theta_diff_p95_deg": pct(&dth, 0.95),
        "ref1_d_diff_rms_mm": rms(&dd_ref1),
        "ref1_theta_diff_rms_deg": rms(&dth_ref1),
        "rel_z_med_diff_rms_mm": rms(&dz_med_abs),
        "rel_z_med_diff_max_mm": pct(&dz_med_abs, 1.0),
    });
    println!(
        "[xviewd] 组 {} 汇总：绝对 z RMS={:.3}mm P95={:.3} | 平面 d RMS={:.3}mm Δθ RMS={:.3}° | 跨视位 Δd RMS={:.3}mm Δθ RMS={:.3}° | 成功视位 {}/{} | {:.1}s",
        g.id,
        summary["abs_z_rms_mm"].as_f64().unwrap_or(f64::NAN),
        summary["abs_z_abs_p95_mm"].as_f64().unwrap_or(f64::NAN),
        summary["abs_plane_d_rms_mm"].as_f64().unwrap_or(f64::NAN),
        summary["abs_plane_theta_rms_deg"].as_f64().unwrap_or(f64::NAN),
        summary["rel_d_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
        summary["rel_theta_diff_rms_deg"].as_f64().unwrap_or(f64::NAN),
        vd.len(),
        n_views,
        total_s
    );
    Ok(json!({
        "id": g.id,
        "desc": g.desc,
        "core": g.core,
        "pose": {"handeye_trans_mm": g.he_t, "handeye_rot_deg": g.he_r, "robot_trans_mm": g.rb_t, "robot_rot_deg": g.rb_r, "seed": g.pose_seed},
        "noise_mode": g.mode,
        "batch_dir": batch_dir.display().to_string(),
        "frames": frames,
        "gen_and_analysis_s": total_s,
        "summary": summary,
        "views": view_rows,
    }))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "../../_analysis/xview_depth_latest".to_string()));
    let filter = args.next().unwrap_or_else(|| "all".to_string());
    let frames: usize = std::env::var("XVIEW_DEPTH_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let n_views: usize = std::env::var("XVIEW_VIEWS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    std::fs::create_dir_all(&out_dir)?;
    println!("[xviewd] 产物目录：{}；过滤：{}；视位 {} × 深度帧 {}", out_dir.display(), filter, n_views, frames);

    let cfg_arc = config();
    let cfg = cfg_arc.as_ref();
    let intr = lab::Intr640::from_cfg(cfg)?;
    let data_root = my_arm_app::public::path::data_warehouse_root()
        .context("找不到 Data_Warehouse（可用环境变量 MY_ARM_APP_DATA_WAREHOUSE 指定）")?;

    let wanted: Vec<String> = filter.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let all_groups = groups();
    let selected: Vec<&DGroup> = all_groups
        .iter()
        .filter(|g| {
            filter == "all"
                || (filter == "core" && g.core)
                || wanted.iter().any(|w| w == g.id)
        })
        .collect();
    anyhow::ensure!(!selected.is_empty(), "过滤条件没有匹配到任何组：{filter}");

    let result_path = out_dir.join("xview_depth_results.json");
    let mut results: Vec<Value> = if result_path.is_file() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&result_path)?)?;
        v["groups"].as_array().cloned().unwrap_or_default()
    } else {
        Vec::new()
    };

    for g in &selected {
        let prev = results.iter().find(|r| r["id"].as_str() == Some(g.id)).cloned();
        if let Some(p) = &prev {
            if let Some(dir) = p["batch_dir"].as_str() {
                let exists = Path::new(dir).join("meta.json").is_file();
                if exists
                    && p["frames"].as_u64() == Some(frames as u64)
                    && std::env::var("XVIEW_REGEN").ok().as_deref() != Some("1")
                {
                    println!("[xviewd] 组 {} 已有结果与批次目录，跳过：{}", g.id, dir);
                    continue;
                }
            }
        }
        match run_group(g, &data_root, cfg, &intr, frames, n_views) {
            Ok(v) => {
                results.retain(|r| r["id"].as_str() != Some(g.id));
                results.push(v);
                let doc = json!({
                    "note": "xview_depth 仿真实验（生产深度建面链）：绝对误差=逐点 z 与真值 z=g0 之差 / 拟合平面高度 d / 法向；相对误差=各视位拟合平面参数两两差。非实机证据。",
                    "config": {
                        "n_views": n_views, "tilt_deg": 15.0, "dist_mm": 320.0, "frames": frames,
                        "shape": "plane 200×200mm, g0=34mm（与灰度链棋盘板同高同材质）",
                        "chain": "vision::surface_scan::depth_cloud_from_frames（生产时域降噪→取域→反投影）"
                    },
                    "groups": results,
                });
                std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
            }
            Err(e) => eprintln!("[xviewd] 组 {} 失败：{e:#}", g.id),
        }
    }

    let mut md = String::from("# xview_depth · 生产深度建面链路的跨视位相对误差与绝对误差来源对照（仿真离线批次）\n\n");
    md.push_str(&format!(
        "> 由 `my_arm_app/examples/xview_depth.rs` 生成（外围实验工具）。视位：环形 {} 位 × 倾角 15° × 视距 320mm；每视位 {} 帧深度；平面板 200×200mm（g0=34mm；棋盘板 120×90mm 占全帧 4.05%，低于生产取域门槛 5%）；逐视位调生产 `depth_cloud_from_frames`。**仿真数据，不是实机证据**。\n\n",
        n_views, frames
    ));
    md.push_str("口径：绝对误差 = 点云逐点 `z − g0`（mm）与 PCA 平面高度 `d − g0`（mm）/ 平面法向相对真值 `+z` 的夹角（°）；跨视位相对误差 = 各视位拟合平面 `d` 与法向的两两差；另有逐视位 z 误差中位数的两两差 `rel_z_med`。\n\n");
    md.push_str("| 组 | 说明 | 视位成功 | 绝对 z RMS | 绝对 z P95 | 平面 d 偏差 RMS | 平面 Δθ RMS | 跨视位 Δd RMS | 跨视位 Δd P95 | 跨视位 Δθ RMS | 跨视位 Δθ P95 | 跨视位 z中位差 RMS | 点数 |\n");
    md.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for r in &results {
        let s = &r["summary"];
        md.push_str(&format!(
            "| {} | {} | {}/{} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} |\n",
            r["id"].as_str().unwrap_or("?"),
            r["desc"].as_str().unwrap_or(""),
            s["n_views_ok"].as_u64().unwrap_or(0),
            s["n_views_ok"].as_u64().unwrap_or(0) + s["n_views_failed"].as_u64().unwrap_or(0),
            s["abs_z_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["abs_z_abs_p95_mm"].as_f64().unwrap_or(f64::NAN),
            s["abs_plane_d_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["abs_plane_theta_rms_deg"].as_f64().unwrap_or(f64::NAN),
            s["rel_d_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["rel_d_diff_p95_mm"].as_f64().unwrap_or(f64::NAN),
            s["rel_theta_diff_rms_deg"].as_f64().unwrap_or(f64::NAN),
            s["rel_theta_diff_p95_deg"].as_f64().unwrap_or(f64::NAN),
            s["rel_z_med_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["n_points_total"].as_u64().unwrap_or(0),
        ));
    }
    md.push_str(&format!("\n明细见 `{}`。\n", result_path.display()));
    std::fs::write(out_dir.join("xview_depth_report.md"), &md)?;
    println!("[xviewd] 完成：{} 组；报告 {}", results.len(), out_dir.join("xview_depth_report.md").display());
    Ok(())
}
