//! 视觉端的观测层：标定闸门、手眼位姿来源、同一姿态多帧平均、取证落盘。
//!
//! 这些函数**不属于**模块门面：auto_calib 要用它们，门面（vision/mod.rs）又要
//! 转出 auto_calib 的结果，放在一起就成了模块级双向依赖。单独一个文件之后，
//! 依赖方向是 mod → auto_calib → observe → {detect, pnp, public::geom}，单向。

use std::path::{Path, PathBuf};

use anyhow::{Context, ensure};
use nalgebra as na;

use super::detect;
use super::frame::FrameSource;
use super::pnp;
use super::{Frame, Iso, iso_from_fk, pose7_to_iso};

/// 标定前的总闸：`calib_done` 且内参与手眼都真的有效。
///
/// **这是 P1 硬门槛的代码落点**：标定不准时后面三种模式全会以"控制器背锅"的形式骗人，
/// 所以在线功能一律先过这里，而不是各自 `if calib_done`。
pub fn ensure_calibrated(cfg: &crate::config::AppConfig) -> anyhow::Result<()> {
    let v = &cfg.vision;
    ensure!(
        v.calib_done,
        "视觉标定未完成（config.vision.calib_done=false）：请先做 2 基础标定 → 2.1 内参 / 2.2 手眼"
    );
    ensure!(
        v.camera.intrinsics_ready(),
        "vision.camera.intrinsics 无效（fx/fy 必须 > 1）：请重新标定内参"
    );
    ensure!(
        v.camera.to_flange_ready(),
        "vision.camera.to_flange 无效（需要 7 个有限数、四元数模长≈1）：请重新标定手眼"
    );
    Ok(())
}

/// 手眼 `T_f_ci`（相机 → 法兰）。
pub(crate) fn flange_from_camera(cfg: &crate::config::AppConfig) -> anyhow::Result<Iso> {
    let p = cfg
        .vision
        .camera
        .to_flange
        .context("vision.camera.to_flange 未设置")?;
    pose7_to_iso(&p).context("vision.camera.to_flange 解析失败")
}

// ==========================================================================
// 取证：标定/手眼的原始帧落盘
// ==========================================================================

/// 把一帧灰度图存成 PNG（`<dir>/img_NNN.png`），返回落盘路径。
///
/// 与内参标定同款：现场失败时这张图是唯一能复盘的东西。
/// 目录不存在会自动创建；写失败只返回错误，由调用方决定是否告警（不影响主流程）。
pub(crate) fn save_frame_png(f: &Frame, dir: &Path, idx: usize) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("创建目录失败：{}", dir.display()))?;
    let path = dir.join(format!("img_{idx:03}.png"));
    image::GrayImage::from_raw(f.w, f.h, f.gray.clone())
        .context("灰度图尺寸与缓冲区不符")?
        .save(&path)
        .with_context(|| format!("写 PNG 失败：{}", path.display()))?;
    Ok(path)
}

/// 证据目录：`<vision_calib_dir>/<prefix>_<本地时间戳>/`。
///
/// 内参用 `calib_`、手眼用 `handeye_`，重跑不会覆盖上一次的证据。
/// `vision_calib_dir` 为空时退化成当前目录下的 `vision_calib/`（双击 exe 时工作目录是
/// `target/debug/examples`，所以现场配置里必须是绝对路径）。
pub(crate) fn evidence_dir(cfg: &crate::config::AppConfig, prefix: &str) -> PathBuf {
    let base = if cfg.paths.vision_calib_dir.trim().is_empty() {
        PathBuf::from("vision_calib")
    } else {
        PathBuf::from(cfg.paths.vision_calib_dir.trim())
    };
    base.join(format!("{prefix}_{}", crate::public::utils::now_stamp()))
}

// ==========================================================================
// 同一姿态多帧平均（手眼 / 内参 / 手动手眼三处共用）
// ==========================================================================

/// 每个采样点连续抓取的帧数（三处共用，要更稳就调大）。
///
/// 依据（release、静止实测）：同一姿态连抓 30 帧，`T_ci_p` 平移极差 1.79 mm、
/// **姿态相对首帧差 1.428°**——都超过验收线（1 mm / 0.5°）。噪声是随机的，N 帧平均
/// 理论降到 `1/√N`：**N=10 → 姿态 ~0.45°、平移 ~0.34 mm**，刚好进判据。
/// 代价：每个采样点多 `N×33 ms`（N=10 约 0.33 s）。
pub const SAMPLE_FRAMES: usize = 10;

/// 同一姿态连抓 `n` 帧，**对棋盘角点的像素坐标取平均**（内参标定用）。
///
/// 按板上世界坐标 `(x_mm, y_mm)` 对齐（每帧检出的点顺序不保证一致）；
/// 只保留出现在 ≥1 帧里的点，`u/v` 按出现次数平均。合格帧 `< 3` 或点数 `< 40` 返回 `None`。
///
/// `save = Some((目录, 序号))`：把**第一帧合格图**存成 PNG（标定复盘用）。
pub(crate) fn average_points(
    src: &mut dyn FrameSource,
    target: &crate::config::VisionTargetConfig,
    n: usize,
    save: Option<(&Path, usize)>,
) -> anyhow::Result<Option<(Vec<detect::BoardPoint>, usize, usize, usize)>> {
    let mut frames: Vec<Vec<detect::BoardPoint>> = Vec::new();
    let mut saved = false;
    let mut dims = (0usize, 0usize);
    for _ in 0..n {
        let Some(f) = src.grab()? else { continue };
        let Ok(d) = detect::detect_board(&f.gray, f.w as usize, f.h as usize, target) else {
            continue;
        };
        if d.points.len() < 40 {
            continue;
        }
        if !saved {
            if let Some((dir, idx)) = save {
                match save_frame_png(&f, dir, idx) {
                    Ok(p) => println!("  已保存 {}", p.display()),
                    Err(e) => println!("  ⚠ 保存标定图失败（不影响采样）：{e:#}"),
                }
            }
            saved = true;
        }
        if frames.is_empty() {
            dims = (f.w as usize, f.h as usize);
        }
        frames.push(d.points);
    }
    if frames.len() < 3 {
        return Ok(None);
    }
    // 以**点最多的一帧**为参考，后续帧按**像素最近邻**匹配过去，世界坐标一律用参考帧的。
    //
    // 不能按世界坐标 `(x_mm,y_mm)` 合并：多帧的编号原点并不一致（`order_blocks` 的原点
    // 跟着"视野里最小的 i/j"走，板在画面里偏上/偏下就会平移一整格），同一个物理角点会有
    // 两组世界坐标，合并后点数翻倍（实测 108 = 2×54），张正友直接把它们当成"两块不同的板"，
    // RMS 冲到 3.6 亿。
    let ref_idx = frames
        .iter()
        .enumerate()
        .max_by_key(|(_, p)| p.len())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let ref_pts = frames[ref_idx].clone();
    let mut su = vec![0.0f64; ref_pts.len()];
    let mut sv = vec![0.0f64; ref_pts.len()];
    let mut cnt = vec![0usize; ref_pts.len()];
    let mut used_frames = 0usize;
    for fr in &frames {
        let mut used = vec![false; ref_pts.len()];
        for p in fr {
            let mut best = f64::INFINITY;
            let mut bi: Option<usize> = None;
            for (k, r) in ref_pts.iter().enumerate() {
                if used[k] {
                    continue;
                }
                let d2 = (r.u - p.u).powi(2) + (r.v - p.v).powi(2);
                if d2 < best {
                    best = d2;
                    bi = Some(k);
                }
            }
            if let Some(k) = bi {
                if best.sqrt() < 6.0 {
                    used[k] = true;
                    su[k] += p.u;
                    sv[k] += p.v;
                    cnt[k] += 1;
                }
            }
        }
        used_frames += 1;
    }
    let mut pts = Vec::with_capacity(ref_pts.len());
    for (k, r) in ref_pts.iter().enumerate() {
        if cnt[k] == 0 {
            continue;
        }
        let c = cnt[k] as f64;
        pts.push(detect::BoardPoint {
            u: su[k] / c,
            v: sv[k] / c,
            x_mm: r.x_mm,
            y_mm: r.y_mm,
        });
    }
    if pts.len() < 40 {
        return Ok(None);
    }
    Ok(Some((pts, used_frames, dims.0, dims.1)))
}

/// 同一姿态连抓 `n` 帧，各自检测+PnP，返回**平均后的 `T_ci_p`**、参与帧数、平均 rms。
///
/// - 合格帧：检出 ≥40 点且 `solve_pnp_front_facing` 的 rms < 3.5 px；
/// - **平移**：先取中位数、剔除偏离 >5 mm 的帧（挡 near/far 跳支），再算术平均；
/// - **姿态**：四元数 `q` 与 `-q` 是同一旋转，先按"与首帧点积为正"对齐再平均、归一化；
/// - 保留帧 < 3 返回 `None`（上层按"没检出"处理）。
///
/// `save = Some((目录, 序号))`：把**第一帧合格图**存成 PNG（手眼复盘用）。
pub fn average_observation(
    src: &mut dyn FrameSource,
    target: &crate::config::VisionTargetConfig,
    intr: &crate::config::CameraIntrinsics,
    n: usize,
    save: Option<(&Path, usize)>,
    depth: &crate::config::CameraDepthConfig,
) -> anyhow::Result<Option<(Iso, usize, f64)>> {
    let y_mm = target.rows as f64 * target.square_mm;
    let mut samples: Vec<(Iso, f64)> = Vec::new();
    let mut saved = false;
    // 深度增强统计：`enable=false` 时恒为 0，不参与任何分支（与只用彩色完全一致）。
    let mut depth_fixed = 0usize;
    let mut depth_ang = 0.0f64;
    // 深度被跳过的原因：开关开着却一帧都没用上时，必须把"卡在哪道门"打出来。
    // 只在开关真的打开时统计——关闭时每次调用都会拿到 `SwitchOff`，统计出来只是噪声。
    let report_depth = depth.enable && depth.apply_pose;
    let mut depth_miss: std::collections::BTreeMap<super::depth::DepthMiss, usize> =
        std::collections::BTreeMap::new();
    // 最多尝试 n×6（不少于 60）帧，凑够 n 个合格帧即停：只抓固定 n 帧的话，
    // 现场 10 帧里常有 7~10 帧检测失败（板偏/反光/运动残余），多数位姿会被误判
    // "没观测"（实测 13 个只成 4 个）。
    let max_try = (n * 6).max(60);
    for _ in 0..max_try {
        let Some(f) = src.grab()? else { continue };
        let Ok(mut d) = detect::detect_board(&f.gray, f.w as usize, f.h as usize, target) else {
            continue;
        };
        if d.points.len() < 40 {
            continue;
        }
        // **必须与 `detect_and_solve` 同口径**（`normalize_board_frame`）：否则 `2.4` 建系
        // 记下的 `T_f_p` 与 `r <n>` 实时观测的板坐标系差 180°——机械臂不动也报
        // ~136mm 残差、闭环方向反。详见 `vision::detect::normalize_board_frame` 的注释。
        if !detect::normalize_board_frame(&mut d.points, target) {
            continue; // 编号不可信（缺角偏一格）：这一帧丢弃，不参与平均
        }
        // 选支只看板法向（`solve_pnp_front_facing` 的物理先验）：near/far 两支重投影相同、
        // 板中心只差 ~10mm，深度分不开它们（见 `改动说明.md` ⑪）。手眼标定对 `T_ci_p` 的
        // z 最敏感，将来若恢复深度选支，先证明两支在板中心处的间距大于深度噪声。
        let Ok((iso, rms)) =
            pnp::solve_pnp_front_facing(&d.points, intr, target.board_thickness_mm, y_mm)
        else {
            continue;
        };
        if rms >= 3.5 {
            continue;
        }
        // 深度增强：只修倾斜（绕面内轴），面内旋转与平移仍用 PnP 的结果；
        // 质量门不过时原样返回 None，行为与没有深度时逐位一致。
        let px: Vec<(f64, f64)> = d.points.iter().map(|p| (p.u, p.v)).collect();
        let iso = match super::depth::refine_tilt_with_depth(&f, &px, intr, target, &iso, depth) {
            Ok((iso2, ang)) => {
                depth_fixed += 1;
                depth_ang += ang;
                iso2
            }
            Err(m) => {
                if report_depth {
                    *depth_miss.entry(m).or_insert(0) += 1;
                }
                iso
            }
        };
        if !saved {
            if let Some((dir, idx)) = save {
                match save_frame_png(&f, dir, idx) {
                    Ok(p) => println!("  已保存 {}", p.display()),
                    Err(e) => println!("  ⚠ 保存手眼图失败（不影响记录）：{e:#}"),
                }
            }
            saved = true;
        }
        samples.push((iso, rms));
        if samples.len() >= n {
            break;
        }
    }
    // 不足 3 帧也退回"已有的帧"（单帧兜底）：现场板在视野边缘时 60 帧里常只成 1~2 帧，
    // 直接判 `None` 会把整个位姿丢掉（实测 13 个只成 10 个）。至少保留最后一次可用观测，
    // 由调用方按 `used` 打标。
    // 深度修正的汇总：成功与**被跳过**都要说，否则现场只会看到"开了 enable 却没变化"。
    if depth_fixed > 0 {
        println!(
            "  [深度] {depth_fixed} 帧用深度修正板姿态倾斜（平均法向差 {:.2}°，blend={:.2}）",
            depth_ang / depth_fixed as f64,
            depth.blend
        );
    }
    if report_depth && !depth_miss.is_empty() {
        let skipped: usize = depth_miss.values().sum();
        let detail = depth_miss
            .iter()
            .map(|(m, n)| format!("{} × {n}", m.why()))
            .collect::<Vec<_>>()
            .join("、");
        if depth_fixed == 0 {
            println!("  [深度] ⚠ 深度已开，但这批没有任何一帧用上（跳过 {skipped} 帧：{detail}）");
        } else {
            println!("  [深度] ⚠ 另有 {skipped} 帧跳过：{detail}");
        }
    }
    if samples.is_empty() {
        return Ok(None);
    }
    // 平移中位数 + 5mm 剔除：near/far 若有一帧跳支，会偏离几十厘米。
    //
    // `cc` 是**板几何中心**（点集实际跨度的一半：`cols·sq/2, rows·sq/2`），用来把各帧
    // 的 `T_ci_p` 投到同一个物理点上比较。它与"内角点序号中心 `(cols-1)·sq/2`"是两个
    // 不同口径——后者偏半个格距 `sq/2`，一致性判据必须用点集实际跨度，否则缺角帧的
    // 中心会跟着编号一起平移。
    //
    // 用中心（`T_ci_p · cc`）而不是板原点做判据：缺角时 `order_blocks` 的编号原点可能
    // 平移一整格，个别帧（15 帧里 2 帧）的原点会落到板的另一个角（相差一整条对角线
    // 116mm），但**板中心是同一个点**。用原点判据会把这类帧当成有效样本、把中点当平均；
    // 用板中心就能干净剔掉。
    let cc = na::Point3::new(
        target.cols as f64 * target.square_mm / 2.0,
        target.rows as f64 * target.square_mm / 2.0,
        0.0,
    );
    let mut tx: Vec<f64> = samples.iter().map(|(i, _)| (i * cc).x).collect();
    let mut ty: Vec<f64> = samples.iter().map(|(i, _)| (i * cc).y).collect();
    let mut tz: Vec<f64> = samples.iter().map(|(i, _)| (i * cc).z).collect();
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let m = na::Vector3::new(med(&mut tx), med(&mut ty), med(&mut tz));
    let kept: Vec<(Iso, f64)> = samples
        .into_iter()
        .filter(|(iso, _)| ((iso * cc).coords - m).norm() < 5.0)
        .collect();
    if kept.is_empty() {
        return Ok(None);
    }
    let nk = kept.len() as f64;
    let t = kept
        .iter()
        .map(|(iso, _)| iso.translation.vector)
        .sum::<na::Vector3<f64>>()
        / nk;
    let q_ref = kept[0].0.rotation;
    let mut acc = na::Quaternion::new(0.0, 0.0, 0.0, 0.0);
    for (iso, _) in &kept {
        let sign = if iso.rotation.dot(&q_ref) < 0.0 {
            -1.0
        } else {
            1.0
        };
        acc += *iso.rotation.quaternion() * sign;
    }
    let q = na::UnitQuaternion::from_quaternion(acc);
    let rms = kept.iter().map(|(_, r)| r).sum::<f64>() / nk;
    Ok(Some((
        Iso::from_parts(na::Translation3::from(t), q),
        kept.len(),
        rms,
    )))
}

// ==========================================================================
// 手眼的法兰位姿来源
// ==========================================================================
/// 手眼标定用的 `T_b_f`：**优先控制器上报的法兰位姿**，控制器不给时退回 bullet FK。
///
/// 依据（实测）：自算 FK（bullet + URDF）与控制器上报的法兰位姿差 **1.62 mm / 0.008°**，
/// 与手眼位置残差同量级。控制器是同一台设备自己的 DH 口径，且相对运动由它保证，
/// 所以手眼优先用它；`solver` 只在控制器不给位姿时兜底（保留原有能力，不改变调用方语义）。
///
/// 返回 `(T_b_f, 是否来自控制器)`。
pub fn flange_pose_prefer_controller(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
    solver: &mut crate::public::utils::FkSolver,
    q: &[f64; 6],
) -> anyhow::Result<(Iso, bool)> {
    if let Some(p) = crate::execution::read_flange_pose7(robot)? {
        return Ok((pose7_to_iso(&p)?, true));
    }
    let fk_m = solver.fk(q)?;
    Ok((iso_from_fk(&fk_m.translation.vector, fk_m.rotation), false))
}

