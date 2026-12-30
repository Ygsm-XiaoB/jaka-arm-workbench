//! 跨视位相对误差与绝对误差来源定量分析（外围实验工具）。
//!
//! 用法（cwd = `robot_control/my_arm_app`）：
//! ```text
//! cargo +nightly run --release --example xview_err --features vision_cv -- <产物目录> [组过滤]
//! ```
//! 组过滤：`all`（默认） / `core` / 组号逗号分隔（如 `base,he_r05`）。
//!
//! 做什么：
//! 1. 用当前 `sim_lab::batch::run` 生成棋盘板灰度离线批次（8 视位 × 3 帧 × 1280×800）。
//! 2. 对每帧灰度调**生产** `detect_and_solve`，得到板位姿 `T_ci_p`。
//! 3. 用 meta 的名义外参换算板面在 p 系的法向 `n` 与平面高度 `d = n·t`：
//!    - 绝对误差：与真值板面 `z=g0`、法向 `+z` 比较；
//!    - 跨视位相对误差（差模）：各视位帧均值之间的两两差。
//!
//! 纪律：检测/PnP 只调生产函数；生成只调 `sim_lab`；不改 `src/`、不写实机数据。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use nalgebra as na;
use serde_json::{json, Value};

use my_arm_app::config::config;
use my_arm_app::sim_lab as lab;
use my_arm_app::vision::detect::{detect_and_solve, detect_board, normalize_board_frame};
use my_arm_app::vision::{Frame, Iso};

// ==========================================================================
// 实验组定义
// ==========================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ImgPreset {
    Ideal,
    Default,
    DefaultNoShadow,
    LevelsOnly,
    OnlyNoise,
    OnlyExpo,
    OnlyPsf,
    OnlyJpeg,
    OnlyVig,
    OnlyGrad,
    OnlyShadow,
    OnlyHighlight,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IntrMode {
    Nominal,
    ScaleCenter,
    Distortion,
}

#[derive(Clone)]
struct Group {
    id: &'static str,
    desc: &'static str,
    he_t: f64,
    he_r: f64,
    rb_t: f64,
    rb_r: f64,
    pose_seed: u64,
    img: ImgPreset,
    intr_mode: IntrMode,
    core: bool,
}

const SEED_DEFAULT: u64 = 20_261_228;
const SEED_2: u64 = 20_261_229;
const SEED_3: u64 = 20_261_230;

fn ideal_gray() -> lab::GrayOpts {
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

fn gray_opts(p: ImgPreset) -> lab::GrayOpts {
    let mut g = ideal_gray();
    match p {
        ImgPreset::Ideal => {}
        ImgPreset::Default => g = lab::GrayOpts::default(),
        ImgPreset::DefaultNoShadow => {
            g = lab::GrayOpts::default();
            g.shadow = 0.0;
        }
        ImgPreset::LevelsOnly => {
            g.black_dn = 45.0;
            g.white_dn = 215.0;
            g.background_dn = 150.0;
        }
        ImgPreset::OnlyNoise => g.noise_sigma_dn = 2.0,
        ImgPreset::OnlyExpo => g.exposure_jitter = 0.03,
        ImgPreset::OnlyPsf => g.blur_sigma_px = 0.5,
        ImgPreset::OnlyJpeg => g.jpeg_quality = 90,
        ImgPreset::OnlyVig => g.vignette = 0.12,
        ImgPreset::OnlyGrad => g.gradient = 0.10,
        ImgPreset::OnlyShadow => g.shadow = 0.35,
        ImgPreset::OnlyHighlight => {
            g.highlight_dn = 20.0;
            g.highlight_sigma_px = 28.0;
            g.highlight_seed = SEED_DEFAULT;
        }
    }
    g
}

fn truth_intr(base: &lab::Intr640, mode: IntrMode) -> lab::Intr640 {
    let mut i = *base;
    match mode {
        IntrMode::Nominal => {}
        IntrMode::ScaleCenter => {
            // 640 口径：fx/fy +0.5%（1280 口径约 +3.16px）；cx/cy +0.75px（1280 口径 +1.5px）
            i.fx *= 1.005;
            i.fy *= 1.005;
            i.cx += 0.75;
            i.cy += 0.75;
        }
        IntrMode::Distortion => {
            // 真值畸变相对标称的差分：k1 +1e-3、k2 +3e-3（标称 k1≈2.84e-4、k2≈-3.21e-3）
            i.k1 += 1.0e-3;
            i.k2 += 3.0e-3;
        }
    }
    i
}

fn groups() -> Vec<Group> {
    let mut v = Vec::new();
    let mk = |id, desc, he_t, he_r, rb_t, rb_r, seed, img, intr_mode, core| Group {
        id,
        desc,
        he_t,
        he_r,
        rb_t,
        rb_r,
        pose_seed: seed,
        img,
        intr_mode,
        core,
    };
    // ---- 核心组：位姿误差源 + 成像链 + 内参残差 ----
    v.push(mk("base", "基线：无位姿误差 + 理想灰度 + 标称内参", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("he_t2", "仅手眼平移 2mm", 2.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("he_r05", "仅手眼旋转 0.5°", 0.0, 0.5, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_t2", "仅机械臂平移 2mm（逐视位独立）", 0.0, 0.0, 2.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_r05", "仅机械臂旋转 0.5°（逐视位独立）", 0.0, 0.0, 0.0, 0.5, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("he_tr", "手眼平移 2mm + 旋转 0.5°", 2.0, 0.5, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_tr", "机械臂平移 2mm + 旋转 0.5°", 0.0, 0.0, 2.0, 0.5, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("all_pose", "手眼 + 机械臂 全位姿误差（各 2mm / 0.5°）", 2.0, 0.5, 2.0, 0.5, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("img_default", "默认灰度成像链（无位姿误差）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Default, IntrMode::Nominal, true));
    v.push(mk("img_ns", "默认成像链去阴影（其余默认；无位姿误差）", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::DefaultNoShadow, IntrMode::Nominal, true));
    v.push(mk("he_r05_img", "手眼旋转 0.5° + 默认成像（去阴影）", 0.0, 0.5, 0.0, 0.0, SEED_DEFAULT, ImgPreset::DefaultNoShadow, IntrMode::Nominal, true));
    v.push(mk("rb_r05_img", "机械臂旋转 0.5° + 默认成像（去阴影）", 0.0, 0.0, 0.0, 0.5, SEED_DEFAULT, ImgPreset::DefaultNoShadow, IntrMode::Nominal, true));
    v.push(mk("all_pose_img", "全位姿误差 + 默认成像（去阴影）", 2.0, 0.5, 2.0, 0.5, SEED_DEFAULT, ImgPreset::DefaultNoShadow, IntrMode::Nominal, true));
    v.push(mk("intr_scale", "仅内参残差：真值 fx/fy +0.5%、cx/cy +1.5px@1280", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::ScaleCenter, true));
    v.push(mk("intr_dist", "仅畸变残差：真值 k1 +1e-3、k2 +3e-3", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::Ideal, IntrMode::Distortion, true));
    // ---- 随机方向重复：同一注入幅值、不同误差方向种子 ----
    v.push(mk("he_r05_s2", "手眼旋转 0.5°（种子2）", 0.0, 0.5, 0.0, 0.0, SEED_2, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("he_r05_s3", "手眼旋转 0.5°（种子3）", 0.0, 0.5, 0.0, 0.0, SEED_3, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_r05_s2", "机械臂旋转 0.5°（种子2）", 0.0, 0.0, 0.0, 0.5, SEED_2, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_r05_s3", "机械臂旋转 0.5°（种子3）", 0.0, 0.0, 0.0, 0.5, SEED_3, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_t2_s2", "机械臂平移 2mm（种子2）", 0.0, 0.0, 2.0, 0.0, SEED_2, ImgPreset::Ideal, IntrMode::Nominal, true));
    v.push(mk("rb_t2_s3", "机械臂平移 2mm（种子3）", 0.0, 0.0, 2.0, 0.0, SEED_3, ImgPreset::Ideal, IntrMode::Nominal, true));
    // ---- 成像链单因素（无位姿误差）----
    v.push(mk("img_levels", "仅灰度电平：黑45/白215/背景150", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::LevelsOnly, IntrMode::Nominal, false));
    v.push(mk("img_noise", "仅传感器噪声 σ=2 DN", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyNoise, IntrMode::Nominal, false));
    v.push(mk("img_expo", "仅曝光抖动 3%", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyExpo, IntrMode::Nominal, false));
    v.push(mk("img_psf", "仅 PSF 模糊 σ=0.5px", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyPsf, IntrMode::Nominal, false));
    v.push(mk("img_jpeg", "仅 JPEG 质量 90", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyJpeg, IntrMode::Nominal, false));
    v.push(mk("img_vig", "仅径向暗角 0.12", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyVig, IntrMode::Nominal, false));
    v.push(mk("img_grad", "仅线性光照渐变 0.10", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyGrad, IntrMode::Nominal, false));
    v.push(mk("img_shadow", "仅板投影阴影 0.35", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyShadow, IntrMode::Nominal, false));
    v.push(mk("img_highlight", "仅局部高光 20 DN / σ28px", 0.0, 0.0, 0.0, 0.0, SEED_DEFAULT, ImgPreset::OnlyHighlight, IntrMode::Nominal, false));
    v
}

// ==========================================================================
// 统计小工具
// ==========================================================================

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { return f64::NAN; }
    v.iter().sum::<f64>() / v.len() as f64
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() { return f64::NAN; }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

fn std(v: &[f64]) -> f64 {
    if v.len() < 2 { return 0.0; }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return f64::NAN; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((s.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    s[k]
}

// ==========================================================================
// 位姿解析与观测量
// ==========================================================================

/// meta 里仿真位姿是 `[x,y,z(mm), rx,ry,rz(rad)]`（欧拉角，R = Rz·Ry·Rx）。
fn pose6_to_iso(v: &Value) -> Result<Iso> {
    let a = v.as_array().with_context(|| format!("位姿不是数组: {v}"))?;
    anyhow::ensure!(a.len() == 6, "仿真位姿应为 6 元数组，实际 {}", a.len());
    let g = |i: usize| a[i].as_f64().context("位姿项不是数字");
    let t = na::Vector3::new(g(0)?, g(1)?, g(2)?);
    let q = na::UnitQuaternion::from_euler_angles(g(3)?, g(4)?, g(5)?);
    Ok(Iso::from_parts(na::Translation3::from(t), q))
}

/// 由 `T_b_board` 取板面法向（取 z 分量朝上的一支）与平面高度 `d = n·t`。
fn plane_of(t_b_board: &Iso) -> (na::Vector3<f64>, f64) {
    let mut n = t_b_board.rotation * na::Vector3::z();
    if n.z < 0.0 {
        n = -n;
    }
    let t = t_b_board.translation.vector;
    let d = n.dot(&t);
    (n, d)
}

fn angle_deg(a: &na::Vector3<f64>, b: &na::Vector3<f64>) -> f64 {
    let c = (a.dot(b) / (a.norm() * b.norm())).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

// ==========================================================================
// 单组：生成批次 + 逐帧检测 + 统计
// ==========================================================================

struct ViewAcc {
    label: String,
    frames: Vec<Value>,
    ds: Vec<f64>,
    thetas: Vec<f64>,
    centers: Vec<na::Vector3<f64>>,
    rms_px: Vec<f64>,
    n_pt: Vec<f64>,
    misses: usize,
}

fn group_scene(id: &str) -> String {
    format!("xview_{id}")
}

fn run_group(
    g: &Group,
    out_dir: &Path,
    data_root: &Path,
    cfg: &my_arm_app::config::AppConfig,
    base_intr: &lab::Intr640,
    frames: usize,
    n_views: usize,
    do_generate: bool,
) -> Result<Value> {
    let t0 = Instant::now();
    let shape = lab::shape_of(lab::ShapeKind::Checkerboard, 100.0);
    let g0 = shape.g0_mm;
    let scene = group_scene(g.id);
    let spec = lab::BatchSpec {
        shape: shape.clone(),
        pattern: lab::ViewPattern::Ring {
            count: n_views,
            tilt_deg: 15.0,
            dist_mm: 320.0,
        },
        stations: lab::StationLayout::Single,
        frames,
        mode: lab::NoiseMode::Clean,
        seed: SEED_DEFAULT,
        threads: 8,
        w: 1280,
        h: 800,
        scene: scene.clone(),
        layout: "ring".to_string(),
        note: format!("xview_err 仿真实验组 {}：{}（不是实机采集）", g.id, g.desc),
        pose_err: lab::PoseErrSpec {
            handeye_trans_mm: g.he_t,
            handeye_rot_deg: g.he_r,
            robot_trans_mm: g.rb_t,
            robot_rot_deg: g.rb_r,
            seed: g.pose_seed,
        },
        gray_w: 1280,
        gray_h: 800,
        gray_opts: gray_opts(g.img),
        content: lab::BatchContent::GrayOnly,
        gray_every_frame: true,
        drop_rate: 0.0,
        time_jitter_ms: 0.0,
        edge_mix_px: 0,
    };
    let gray_root = data_root.join("仿真灰度图像");
    let depth_root = data_root.join("仿真深度图像");
    let intr_truth = truth_intr(base_intr, g.intr_mode);

    let batch_dir = if do_generate {
        let r = lab::batch::run(&spec, &depth_root, Some(&gray_root), &intr_truth, None)
            .with_context(|| format!("生成组 {} 批次失败", g.id))?;
        let d = r.gray_dir.clone().unwrap_or(r.dir.clone());
        println!("[xview] 组 {} 生成完成：{}（{:.1}s）", g.id, d.display(), r.elapsed_s);
        d
    } else {
        anyhow::bail!("组 {} 要求跳过生成，但本程序尚未实现批次复用", g.id);
    };
    let gen_s = t0.elapsed().as_secs_f64();

    // ---- 读 meta ----
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(batch_dir.join("meta.json"))
            .with_context(|| format!("读不到 {}/meta.json", batch_dir.display()))?,
    )?;
    let views_meta = meta["views"].as_array().context("meta 缺 views[]")?;
    anyhow::ensure!(views_meta.len() == n_views, "视位数不符：meta {} vs 期望 {}", views_meta.len(), n_views);
    // 校验欧拉解析与误差模型重建（自检，不通过则拒绝出数）
    {
        let v0 = &views_meta[0];
        let nom = pose6_to_iso(&v0["t_b_ci_pose7_mm"])?;
        let tru = pose6_to_iso(&v0["true_t_b_ci_pose7_mm"])?;
        let err = &v0["pose_err_sample"];
        let f = |k: &str| -> [f64; 3] {
            let a = err[k].as_array().unwrap();
            [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]
        };
        let a = f("handeye_t_mm");
        let he_t = na::Vector3::new(a[0], a[1], a[2]);
        let a = f("handeye_r_deg");
        let he_r = na::Vector3::new(a[0], a[1], a[2]);
        let a = f("robot_t_mm");
        let rb_t = na::Vector3::new(a[0], a[1], a[2]);
        let a = f("robot_r_deg");
        let rb_r = na::Vector3::new(a[0], a[1], a[2]);
        let qh = na::UnitQuaternion::from_scaled_axis(he_r.map(|x| x.to_radians()));
        let qr = na::UnitQuaternion::from_scaled_axis(rb_r.map(|x| x.to_radians()));
        let eh = Iso::from_parts(na::Translation3::from(he_t), qh);
        let er = Iso::from_parts(na::Translation3::from(rb_t), qr);
        let chk = nom * eh * er;
        let dt = (chk.translation.vector - tru.translation.vector).norm();
        let ang = chk.rotation.angle_to(&tru.rotation).to_degrees();
        println!("[xview] 自检 欧拉位姿重建误差：dt={:.3e} mm, dθ={:.3e}°", dt, ang);
        anyhow::ensure!(dt < 1e-6 && ang < 1e-6, "欧拉角重建与 meta 真值不一致（dt={dt}, dθ={ang}）");
    }

    // ---- 逐视位、逐帧检测 ----
    let mut accs: Vec<ViewAcc> = Vec::new();
    let mut n_detect_fail_err = 0usize;
    for (_vi, vm) in views_meta.iter().enumerate() {
        let label = vm["label"].as_str().unwrap_or("?").to_string();
        let dir_name = vm["dir"].as_str().context("view 缺 dir")?;
        let vdir = batch_dir.join(dir_name);
        let t_b_ci = pose6_to_iso(&vm["t_b_ci_pose7_mm"])?;
        let mut files: Vec<PathBuf> = std::fs::read_dir(&vdir)
            .with_context(|| format!("读不到视位目录 {}", vdir.display()))?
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
        anyhow::ensure!(!files.is_empty(), "视位 {} 没有灰度图", vdir.display());
        let mut acc = ViewAcc {
            label: label.clone(),
            frames: Vec::new(),
            ds: Vec::new(),
            thetas: Vec::new(),
            centers: Vec::new(),
            rms_px: Vec::new(),
            n_pt: Vec::new(),
            misses: 0,
        };
        // 观测量参考：板面物理真值 z=g0、法向 +z；板中心黑格质心真值（见分析说明）
        // 黑格中心集合质心在板中心的物理坐标：x=-0.5556mm、y=0（12×9 格、i+j 偶黑）
        for fp in &files {
            let fname = fp.file_name().unwrap().to_string_lossy().to_string();
            let img = image::open(fp)
                .with_context(|| format!("读图失败 {}", fp.display()))?
                .to_luma8();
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
            let solved = detect_and_solve(&frame, cfg);
            match solved {
                Ok(Some((t_ci_p, n_pts, rms_px))) => {
                    // 同帧另取板系黑格质心坐标（归一化后的检测点均值）——只依赖生产编号/归一化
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
                    let (n, d) = plane_of(&t_b_board);
                    let theta = angle_deg(&n, &na::Vector3::z());
                    let e_d = d - g0;
                    // 板中心估计：物理黑格质心 = 板中心 + (-0.5556, 0, 0)（12×9 格、i+j 偶黑）
                    // 注：仅当 c_b 可用时记录；真值点用于后续核对
                    let center_est = c_b.map(|c| {
                        t_b_board * na::Point3::new(c.x, c.y, c.z)
                    });
                    acc.ds.push(d);
                    acc.thetas.push(theta);
                    acc.rms_px.push(rms_px);
                    acc.n_pt.push(n_pts as f64);
                    if let Some(ce) = center_est {
                        acc.centers.push(ce.coords);
                    }
                    acc.frames.push(json!({
                        "file": fname,
                        "ok": true,
                        "n_points": n_pts,
                        "rms_px": rms_px,
                        "d_mm": d,
                        "e_d_mm": e_d,
                        "theta_deg": theta,
                        "normal": [n.x, n.y, n.z],
                        "c_b": c_b.map(|c| [c.x, c.y]),
                        "center_est_mm": center_est.map(|p| [p.x, p.y, p.z]),
                    }));
                }
                Ok(None) => {
                    acc.misses += 1;
                    acc.frames.push(json!({
                        "file": fname, "ok": false, "reason": "detect_and_solve 返回 None（未检出/编号失败）"
                    }));
                }
                Err(e) => {
                    n_detect_fail_err += 1;
                    acc.misses += 1;
                    acc.frames.push(json!({
                        "file": fname, "ok": false, "reason": format!("detect_and_solve 返回错误: {e:#}")
                    }));
                }
            }
        }
        accs.push(acc);
    }
    let analysis_s = t0.elapsed().as_secs_f64() - gen_s;
    println!(
        "[xview] 组 {} 检测完成：{} 视位 × {} 帧，未检出帧 {}，调用错误 {}（分析 {:.1}s）",
        g.id,
        n_views,
        frames,
        accs.iter().map(|a| a.misses).sum::<usize>(),
        n_detect_fail_err,
        analysis_s
    );

    // ---- 统计 ----
    // 逐视位：对各帧取中位数作为视位代表值（对单帧离群稳健）
    let mut view_rows = Vec::new();
    let mut vd: Vec<f64> = Vec::new();
    let mut vn: Vec<na::Vector3<f64>> = Vec::new();
    let mut all_ed: Vec<f64> = Vec::new();
    let mut all_th: Vec<f64> = Vec::new();
    let mut all_rms: Vec<f64> = Vec::new();
    let mut within_ed_std: Vec<f64> = Vec::new();
    let mut within_th_std: Vec<f64> = Vec::new();
    for acc in &accs {
        let n_ok = acc.ds.len();
        let d_med = pct(&acc.ds, 0.5);
        let th_med = pct(&acc.thetas, 0.5);
        // 视位代表法向：取求解位姿的均值？用第一帧中位帧法向，角度差对法向取均值方向
        // 用各 ok 帧 normal 的均值方向（归一化）
        let mut nsum = na::Vector3::zeros();
        for fr in &acc.frames {
            if fr["ok"].as_bool() == Some(true) {
                let a = &fr["normal"];
                nsum += na::Vector3::new(
                    a[0].as_f64().unwrap(),
                    a[1].as_f64().unwrap(),
                    a[2].as_f64().unwrap(),
                );
            }
        }
        let nmean = if nsum.norm() > 1e-12 { nsum.normalize() } else { na::Vector3::z() };
        // 板中心（物理黑格质心）真值：板中心 + (-5/9, 0, g0) mm（12×9 格、i+j 偶黑）
        let center_true = na::Vector3::new(-5.0 / 9.0, 0.0, g0);
        let center_med = if acc.centers.is_empty() {
            None
        } else {
            let mut xs: Vec<f64> = acc.centers.iter().map(|c| c.x).collect();
            let mut ys: Vec<f64> = acc.centers.iter().map(|c| c.y).collect();
            let mut zs: Vec<f64> = acc.centers.iter().map(|c| c.z).collect();
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
            zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Some(na::Vector3::new(
                xs[xs.len() / 2],
                ys[ys.len() / 2],
                zs[zs.len() / 2],
            ))
        };
        if n_ok > 0 {
            vd.push(d_med);
            vn.push(nmean);
        }
        for &x in &acc.ds {
            all_ed.push(x - g0);
        }
        for &x in &acc.thetas {
            all_th.push(x);
        }
        for &x in &acc.rms_px {
            all_rms.push(x);
        }
        let s_ed = std(&acc.ds);
        let s_th = std(&acc.thetas);
        if n_ok >= 2 {
            within_ed_std.push(s_ed);
            within_th_std.push(s_th);
        }
        let center_std = if acc.centers.len() >= 2 {
            let m = acc.centers.iter().sum::<na::Vector3<f64>>() / acc.centers.len() as f64;
            (acc.centers.iter().map(|c| (c - m).norm().powi(2)).sum::<f64>()
                / (acc.centers.len() - 1) as f64)
                .sqrt()
        } else {
            f64::NAN
        };
        view_rows.push(json!({
            "view": view_rows.len(),
            "label": acc.label,
            "frames_saved": acc.frames.len(),
            "n_ok": n_ok,
            "misses": acc.misses,
            "d_med_mm": d_med,
            "theta_med_deg": th_med,
            "e_d_med_mm": d_med - g0,
            "rms_px_mean": mean(&acc.rms_px),
            "n_points_mean": mean(&acc.n_pt),
            "within_d_std_mm": s_ed,
            "within_theta_std_deg": s_th,
            "within_center_std_mm": center_std,
            "center_med_mm": center_med.map(|c| [c.x, c.y, c.z]),
            "center_err_mm": center_med.map(|c| {
                let e = c - center_true;
                [e.x, e.y, e.z]
            }),
            "frames": acc.frames,
        }));
    }

    // 组级板中心统计
    let center_true = na::Vector3::new(-5.0 / 9.0, 0.0, g0);
    let mut vc: Vec<na::Vector3<f64>> = Vec::new();
    let mut center_err_norm: Vec<f64> = Vec::new();
    let mut center_err_comps: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for row in &view_rows {
        if let Some(a) = row["center_med_mm"].as_array() {
            let c = na::Vector3::new(
                a[0].as_f64().unwrap(),
                a[1].as_f64().unwrap(),
                a[2].as_f64().unwrap(),
            );
            vc.push(c);
            let e = c - center_true;
            center_err_norm.push(e.norm());
            center_err_comps[0].push(e.x);
            center_err_comps[1].push(e.y);
            center_err_comps[2].push(e.z);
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
    // 相对第一视位口径（仅在视位0有效时）
    let mut dd_ref1: Vec<f64> = Vec::new();
    let mut dth_ref1: Vec<f64> = Vec::new();
    let mut dc_abs: Vec<f64> = Vec::new();
    let mut dc_ref1: Vec<f64> = Vec::new();
    if !vd.is_empty() {
        for i in 1..vd.len() {
            dd_ref1.push((vd[i] - vd[0]).abs());
            dth_ref1.push(angle_deg(&vn[i], &vn[0]));
        }
    }
    for i in 0..vc.len() {
        for j in (i + 1)..vc.len() {
            dc_abs.push((vc[i] - vc[j]).norm());
        }
    }
    for i in 1..vc.len() {
        dc_ref1.push((vc[i] - vc[0]).norm());
    }
    let abs_ed_abs: Vec<f64> = all_ed.iter().map(|x| x.abs()).collect();
    let summary = json!({
        "n_views_ok": vd.len(),
        "n_pairs": dd_abs.len(),
        "n_frames_ok": all_ed.len(),
        "n_frames_missing": accs.iter().map(|a| a.misses).sum::<usize>(),
        "abs_d_bias_mm": mean(&all_ed),
        "abs_d_rms_mm": rms(&all_ed),
        "abs_d_abs_p50_mm": pct(&abs_ed_abs, 0.5),
        "abs_d_abs_p95_mm": pct(&abs_ed_abs, 0.95),
        "abs_d_abs_max_mm": pct(&abs_ed_abs, 1.0),
        "abs_theta_mean_deg": mean(&all_th),
        "abs_theta_rms_deg": rms(&all_th),
        "abs_theta_p50_deg": pct(&all_th, 0.5),
        "abs_theta_p95_deg": pct(&all_th, 0.95),
        "abs_theta_max_deg": pct(&all_th, 1.0),
        "rel_d_diff_rms_mm": rms(&dd_abs),
        "rel_d_diff_p50_mm": pct(&dd_abs, 0.5),
        "rel_d_diff_p95_mm": pct(&dd_abs, 0.95),
        "rel_d_diff_max_mm": pct(&dd_abs, 1.0),
        "rel_theta_diff_rms_deg": rms(&dth),
        "rel_theta_diff_p50_deg": pct(&dth, 0.5),
        "rel_theta_diff_p95_deg": pct(&dth, 0.95),
        "rel_theta_diff_max_deg": pct(&dth, 1.0),
        "ref1_d_diff_rms_mm": rms(&dd_ref1),
        "ref1_theta_diff_rms_deg": rms(&dth_ref1),
        "abs_center_rms_mm": rms(&center_err_norm),
        "abs_center_p50_mm": pct(&center_err_norm, 0.5),
        "abs_center_p95_mm": pct(&center_err_norm, 0.95),
        "abs_center_max_mm": pct(&center_err_norm, 1.0),
        "abs_center_bias_x_mm": mean(&center_err_comps[0]),
        "abs_center_bias_y_mm": mean(&center_err_comps[1]),
        "abs_center_bias_z_mm": mean(&center_err_comps[2]),
        "rel_center_diff_rms_mm": rms(&dc_abs),
        "rel_center_diff_p50_mm": pct(&dc_abs, 0.5),
        "rel_center_diff_p95_mm": pct(&dc_abs, 0.95),
        "rel_center_diff_max_mm": pct(&dc_abs, 1.0),
        "ref1_center_diff_rms_mm": rms(&dc_ref1),
        "within_d_std_pooled_mm": rms(&within_ed_std),
        "within_theta_std_pooled_deg": rms(&within_th_std),
        "rms_px_mean": mean(&all_rms),
        "rms_px_max": pct(&all_rms, 1.0),
        "n_points_mean": mean(&accs.iter().flat_map(|a| a.n_pt.clone()).collect::<Vec<_>>()),
    });
    println!(
        "[xview] 组 {} 汇总：绝对 |Δd| RMS={:.3}mm P95={:.3} | Δθ RMS={:.3}° | 跨视位差 Δd RMS={:.3}mm Δθ RMS={:.3}° | 帧内 σ_d={:.3} σ_θ={:.3}",
        g.id,
        summary["abs_d_rms_mm"].as_f64().unwrap_or(f64::NAN),
        summary["abs_d_abs_p95_mm"].as_f64().unwrap_or(f64::NAN),
        summary["abs_theta_rms_deg"].as_f64().unwrap_or(f64::NAN),
        summary["rel_d_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
        summary["rel_theta_diff_rms_deg"].as_f64().unwrap_or(f64::NAN),
        summary["within_d_std_pooled_mm"].as_f64().unwrap_or(f64::NAN),
        summary["within_theta_std_pooled_deg"].as_f64().unwrap_or(f64::NAN),
    );

    let _ = out_dir;
    let go = gray_opts(g.img);
    let go_json = json!({
        "blur_sigma_px": go.blur_sigma_px,
        "noise_sigma_dn": go.noise_sigma_dn,
        "black_dn": go.black_dn,
        "white_dn": go.white_dn,
        "background_dn": go.background_dn,
        "vignette": go.vignette,
        "gradient": go.gradient,
        "shadow": go.shadow,
        "highlight_dn": go.highlight_dn,
        "highlight_sigma_px": go.highlight_sigma_px,
        "jpeg_quality": go.jpeg_quality,
        "exposure_jitter": go.exposure_jitter,
        "link_highlight_depth": go.link_highlight_depth
    });
    Ok(json!({
        "id": g.id,
        "desc": g.desc,
        "core": g.core,
        "pose": {"handeye_trans_mm": g.he_t, "handeye_rot_deg": g.he_r, "robot_trans_mm": g.rb_t, "robot_rot_deg": g.rb_r, "seed": g.pose_seed},
        "impl": {"img": format!("{:?}", g.img), "intr": format!("{:?}", g.intr_mode)},
        "batch_dir": batch_dir.display().to_string(),
        "gray_opts": go_json,
        "gen_s": gen_s,
        "analysis_s": analysis_s,
        "summary": summary,
        "views": view_rows,
    }))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().unwrap_or_else(|| "../../_analysis/xview_latest".to_string()));
    let filter = args.next().unwrap_or_else(|| "all".to_string());
    let frames: usize = std::env::var("XVIEW_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    let n_views: usize = std::env::var("XVIEW_VIEWS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    std::fs::create_dir_all(&out_dir)?;
    println!("[xview] 产物目录：{}；过滤：{}；视位 {} × 帧 {}", out_dir.display(), filter, n_views, frames);

    let cfg_arc = config();
    let cfg = cfg_arc.as_ref();
    let base_intr = lab::Intr640::from_cfg(cfg)?;
    let data_root = my_arm_app::public::path::data_warehouse_root()
        .context("找不到 Data_Warehouse（可用环境变量 MY_ARM_APP_DATA_WAREHOUSE 指定）")?;
    println!("[xview] 数据仓库：{}", data_root.display());

    let wanted: Vec<String> = filter
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let all_groups = groups();
    let selected: Vec<&Group> = all_groups
        .iter()
        .filter(|g| {
            filter == "all"
                || (filter == "core" && g.core)
                || (filter == "img" && !g.core)
                || wanted.iter().any(|w| w == g.id)
        })
        .collect();
    anyhow::ensure!(!selected.is_empty(), "过滤条件没有匹配到任何组：{filter}");

    let result_path = out_dir.join("xview_results.json");
    let mut results: Vec<Value> = if result_path.is_file() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&result_path)?)?;
        v["groups"].as_array().cloned().unwrap_or_default()
    } else {
        Vec::new()
    };

    for g in &selected {
        let mut saved_batches = Vec::new();
        // 若上次已有本组结果且对应批次目录仍在，则跳过生成（复用离线数据）
        let prev = results.iter().find(|r| r["id"].as_str() == Some(g.id)).cloned();
        if let Some(p) = &prev {
            if let Some(dir) = p["batch_dir"].as_str() {
                let exists = Path::new(dir).join("meta.json").is_file();
                let same_shape = p["views"].as_array().map(|v| v.len() == n_views).unwrap_or(false);
                if exists && same_shape && std::env::var("XVIEW_REGEN").ok().as_deref() != Some("1") {
                    println!("[xview] 组 {} 已有结果与批次目录，跳过生成与分析：{}", g.id, dir);
                    saved_batches.push(dir.to_string());
                    continue;
                }
            }
        }
        match run_group(g, &out_dir, &data_root, cfg, &base_intr, frames, n_views, true) {
            Ok(v) => {
                results.retain(|r| r["id"].as_str() != Some(g.id));
                results.push(v);
                // 每组跑完即落盘，进程中断不丢已完成组
                let doc = json!({
                    "note": "xview_err 仿真实验（灰度检测链）：绝对误差=板面高度/法向相对真值；相对误差=各视位帧均值间的两两差模。非实机证据。",
                    "config": {
                        "n_views": n_views, "tilt_deg": 15.0, "dist_mm": 320.0, "frames": frames,
                        "shape": "checkerboard 12×9 格 × 10mm, g0=34mm",
                        "cross_archiver": "vision_cv 检测（生产 detect_and_solve）"
                    },
                    "groups": results,
                });
                std::fs::write(&result_path, serde_json::to_string_pretty(&doc)?)?;
            }
            Err(e) => {
                eprintln!("[xview] 组 {} 失败：{e:#}", g.id);
            }
        }
    }
    // ---- 生成中文报告 ----
    let mut md = String::from("# xview_err · 跨视位相对误差与绝对误差来源定量分析（仿真灰度离线批次）\n\n");
    md.push_str(&format!(
        "> 由 `my_arm_app/examples/xview_err.rs` 生成（外围实验工具，非生产流程）。视位：环形 {} 位 × 倾角 15° × 视距 320mm；每视位 {} 帧灰度；棋盘板 12×9 格 × 10mm（g0=34mm）；检测/PnP 调生产 `detect_and_solve`。**仿真数据，不是实机证据**。\n\n",
        n_views, frames
    ));
    md.push_str("口径：绝对误差 = 板面平面高度 `d=n·t` 与真值 `g0` 之差（mm）/ 法向 `n` 与真值 `+z` 的夹角（°）/ 板中心（物理黑格质心）相对真值 `(-5/9, 0, g0)` 的三维平移误差（mm）；跨视位相对误差 = 各视位帧中位数之间的两两差（mm / °）及板中心两两距离（mm）；帧内重复性 = 同一视位各帧的标准差（合并 RMS）。\n\n");
    md.push_str("| 组 | 说明 | 绝对 \\|Δd\\| RMS | 绝对 \\|Δd\\| P95 | 绝对 Δθ RMS | 绝对中心 RMS | 跨视位 Δd 差 RMS | 跨视位 Δd P95 | 跨视位 Δθ 差 RMS | 跨视位 Δθ P95 | 跨视位中心差 RMS | 帧内 σ_d | 帧内 σ_θ | 帧偏移 | RMS(px) |\n");
    md.push_str("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for r in &results {
        let s = &r["summary"];
        md.push_str(&format!(
            "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {:.3} |\n",
            r["id"].as_str().unwrap_or("?"),
            r["desc"].as_str().unwrap_or(""),
            s["abs_d_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["abs_d_abs_p95_mm"].as_f64().unwrap_or(f64::NAN),
            s["abs_theta_rms_deg"].as_f64().unwrap_or(f64::NAN),
            s["abs_center_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["rel_d_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["rel_d_diff_p95_mm"].as_f64().unwrap_or(f64::NAN),
            s["rel_theta_diff_rms_deg"].as_f64().unwrap_or(f64::NAN),
            s["rel_theta_diff_p95_deg"].as_f64().unwrap_or(f64::NAN),
            s["rel_center_diff_rms_mm"].as_f64().unwrap_or(f64::NAN),
            s["within_d_std_pooled_mm"].as_f64().unwrap_or(f64::NAN),
            s["within_theta_std_pooled_deg"].as_f64().unwrap_or(f64::NAN),
            s["n_frames_missing"].as_u64().unwrap_or(0),
            s["rms_px_mean"].as_f64().unwrap_or(f64::NAN),
        ));
    }
    md.push_str(&format!("\n明细见 `{}`。\n", result_path.display()));
    std::fs::write(out_dir.join("xview_report.md"), &md)?;
    println!("[xview] 完成：{} 组；报告 {}", results.len(), out_dir.join("xview_report.md").display());
    Ok(())
}
