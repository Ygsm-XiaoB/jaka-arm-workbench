//! 标定流程的能力层：内参（张正友）与手眼（Tsai-Lenz，AX=XB）的采集、求解与写回。
//! 菜单与交互在 `src/app/`，算法在 `vision::calib` / `vision::handeye`，
//! 自动遍历在 `vision::auto_calib`。
//!
//! 两条不变量：内参与分辨率绑定（只对同一档有效）；只写内参时**不置** `calib_done`，
//! 否则 3/4/5 会以为手眼已标定，而 `to_flange` 仍是 null。

// 输入中枢与相机单例都在 `public/`，这里 glob 引进来：`ask` / `read_line` / `src_slot` /  `ensure_preview_source` 直接用。

use std::path::Path;
use std::sync::{Arc, Mutex};
use anyhow::{Context, Result, ensure, bail};

use libjaka::JakaA5;

use crate::config::{self, AppConfig, CameraIntrinsics};
use crate::execution::read_robot_state;
use crate::planning::KinematicsSolver;
use crate::public::prompt;
use crate::vision::{
    Iso, 
    frame::FrameSource,
    calib::{CalibSample, calibrate_intrinsics, coverage_missing, coverage_report},
    detect::detect_board,grab_points,
    handeye::HandEyeDiag, iso_to_pose7,solve_handeye_and_report,
};
use crate::vision::camera::*;
use crate::public::input::*;

/// 从目录回放标定：`2.1 <目录>`。
///
/// 重拍一轮要摆十几分钟；有时只是"用同一批图换个参数再标一轮"，或者手眼那一步
/// 把内参弄丢了。这个入口把 `my_arm_app\vision_calib\calib_<时间戳>\` 直接吃回来。
/// 目录里混着坏图没关系——`calibrate_intrinsics` 会先预剔除残差 >25px 的。
pub fn cmd_calib_from_dir(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>, dir: &str) -> Result<()> {
    let path = std::path::PathBuf::from(dir);
    ensure!(path.is_dir(), "不是目录：{dir}");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&path)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    files.sort();
    ensure!(!files.is_empty(), "目录里没有 png：{}", path.display());
    println!();
    println!("== 从目录回放标定 ==");
    println!("目录：{}", path.display());
    println!("共 {} 张图", files.len());

    let mut samples: Vec<CalibSample> = Vec::new();
    for f in &files {
        let img = image::open(f)?.to_luma8();
        let (w, h) = img.dimensions();
        match detect_board(img.as_raw(), w as usize, h as usize, &cfg.vision.target) {
            Ok(d) if d.points.len() >= 40 => {
                samples.push(CalibSample {
                    points: d.points,
                    w: w as usize,
                    h: h as usize,
                });
            }
            Ok(d) => println!(
                "  跳过 {:?}：只检出 {} 点（板不完整？）",
                f.file_name().unwrap_or_default(),
                d.points.len()
            ),
            Err(e) => println!("  跳过 {:?}：{e}", f.file_name().unwrap_or_default()),
        }
    }
    ensure!(samples.len() >= 6, "有效样本只有 {} 张，至少 6 张", samples.len());
    println!("有效样本 {} 张，开始标定...", samples.len());

    let (intr, rms) = calibrate_intrinsics(&samples)?;
    println!(
        "内参：fx={:.3} fy={:.3} cx={:.3} cy={:.3} k1={:.6} k2={:.6}，重投影 RMS={:.3}px",
        intr.fx, intr.fy, intr.cx, intr.cy, intr.k1, intr.k2, rms
    );
    match prompt::line("  1 保存内参 / 2 保存并继续手眼 / 0 放弃 : ").unwrap_or_default().as_str() {
        "1" => {
            save_intrinsics_to_config(&intr)?;
            println!("已写回 config.json：vision.camera.intrinsics 已更新（calib_done 仍为 false，手眼未标）");
            Ok(())
        }
        "2" => {
            save_intrinsics_to_config(&intr)?;
            println!("内参已写回 config.json，接着做手眼（板要固定不动，机械臂带着相机动）");
            // 回放路径同样能选手动或自动手眼。
            let drive = ask_drive("接着做手眼标定：");
            cmd_handeye_menu(cfg, robot, Some(&intr), drive)
        }
        _ => {
            println!("已放弃本次标定（图都在 {}）", path.display());
            Ok(())
        }
    }
}

/// `vision_calib_dir` 下最新的一次内参标定目录（`calib_<时间戳>`，目录名本身即时间序）。
///
/// 回放入口默认用它，省掉现场敲长路径。目录不存在、或还没拍过内参图时返回 `None`，
/// 由调用方决定怎么提示。
pub fn latest_calib_dir(cfg: &AppConfig) -> Option<std::path::PathBuf> {
    let base = if cfg.paths.vision_calib_dir.trim().is_empty() {
        std::path::PathBuf::from("vision_calib")
    } else {
        std::path::PathBuf::from(cfg.paths.vision_calib_dir.trim())
    };
    let mut dirs: Vec<std::path::PathBuf> = std::fs::read_dir(&base)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.starts_with("calib_"))
                .unwrap_or(false)
        })
        .collect();
    dirs.sort();
    dirs.pop()
}

/// 内参标定的「从目录回放」入口：`dir` 为空就回放**最新一次**目录。
///
/// 与手动/自动并列的第三条路：图已经拍好时不必重摆板，直接读盘重标
/// （残差剔除、覆盖检查、写回与继续手眼都走 [`cmd_calib_from_dir`] 的同一套）。
pub fn cmd_calib_replay(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>, dir: &str) -> Result<()> {
    let dir = dir.trim();
    if !dir.is_empty() {
        return cmd_calib_from_dir(cfg, robot, dir);
    }
    let latest = latest_calib_dir(cfg).context(
        "没有可回放的目录：vision_calib_dir 下还没有 calib_* 目录（先跑一次 1 手动 / 2 自动）",
    )?;
    cmd_calib_from_dir(cfg, robot, &latest.display().to_string())
}

/// 标定的驱动方式。
///
/// `Manual` = 人摆棋盘格 / 人移动机械臂，每摆好一个按回车记录一次；
/// `Auto` = 机械臂按位姿表自己走，走完自动回起始位姿。位姿表在
/// `vision::auto_intrinsics_deltas_rad()` / `vision::auto_handeye_deltas_rad()`。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Drive {
    Manual,
    Auto,
}

/// 问一次驱动方式。自动模式由 `1 auto` / `2 auto` 直接指定时不会调用它。
pub fn ask_drive(prompt: &str) -> Drive {
    println!("  {prompt}");
    println!("    1 手动 / 2 自动");
    match prompt::line("  请选择 [1/2，回车=手动]: ")
        .unwrap_or_default()
        .trim()
    {
        "2" | "2 auto" | "auto" => Drive::Auto,
        _ => Drive::Manual,
    }
}

pub fn cmd_calib_intrinsics(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>, drive: Drive) -> Result<()> {
    match drive {
        Drive::Manual => cmd_calib_intrinsics_manual(cfg, robot),
        Drive::Auto => cmd_calib_intrinsics_auto(cfg, robot),
    }
}

/// 内参标定的现场拍摄路径：人摆棋盘格、按回车拍，拍到的图逐张落盘。
///
/// 失败不顶掉进程：数量不足 / 覆盖不足由人决定继续还是退出，求解失败也只报错回菜单
/// （图都留在盘上，可 `1 calib <目录>` 重放）。
pub fn cmd_calib_intrinsics_manual(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    println!();
    println!("== 内参标定（张正友） ==");
    // `cfg.vision.target` 的 cols/rows 是**内角点数**（不是方格数）。
    println!("做法：把棋盘格（{}x{} 个内角点，格长 {:.2}mm）摆到相机视野内的不同位置和角度，",
        cfg.vision.target.cols, cfg.vision.target.rows, cfg.vision.target.square_mm);
    println!("要求：**至少覆盖画面四角**，且姿态要有倾斜（不要全部正对）。建议 15~20 张。");
    println!("每摆好一个位置按回车拍一张；输入 done 结束。");

    // 共享源：与预览线程共用一把锁，命令**等输入时**预览实时更新
    // （`grab_points` 只在拍照那一下持锁）。相机没开就先补一个。
    let src = src_slot();
    ensure_preview_source(cfg);
    // 曝光自适应：背景深、标定板反光时自动曝光会把板冲成死白或压成全黑，先确保检得出。
    let _exposure_guard = crate::vision::exposure::best_effort(cfg, "——若拍不出棋盘格，请挪板/调光后重来");
    if let Ok(g) = src.lock() {
        if let Some(s) = g.as_ref() {
            println!("相机：{}", s.describe());
        }
    }

    // 标定图落盘：每次标定新建一个目录，拍到一张存一张。
    // 标定失败时（覆盖不足、求解失败、板被碰动）这些图是唯一的复盘依据。
    let calib_dir = calib_image_dir(cfg);
    std::fs::create_dir_all(&calib_dir)
        .with_context(|| format!("创建标定图目录失败：{}", calib_dir.display()))?;
    println!("标定图保存目录：{}", calib_dir.display());

    let mut samples: Vec<CalibSample> = Vec::new();
    'shoot: loop {
        loop {
            let line = prompt::line(&format!("[已拍 {} 张] 回车拍照 / done 结束: ", samples.len())).unwrap_or_default();
            if line == "done" || line == "q" {
                break;
            }
            match grab_points(&src, cfg, Some((calib_dir.as_path(), samples.len() + 1)))? {
                Some((points, w, h)) => {
                    println!("  拍到 {} 个点（画面 {}x{}）", points.len(), w, h);
                    samples.push(CalibSample { points, w, h });
                }
                None => println!("  没检出棋盘格，换个位置再试"),
            }
        }

        // ---- 数量门槛：不够时给"继续 / 退出"，不要把整个程序顶掉
        if samples.len() < 8 {
            println!(
                "\n⚠ 只有 {} 张，内参标定至少需要 8 张（建议 15~20）。",
                samples.len()
            );
            match prompt::line("  1 继续拍 / 0 退出到菜单 : ").unwrap_or_default().as_str() {
                "1" => continue 'shoot,
                _ => {
                    println!("已退出标定；已拍的图在 {}", calib_dir.display());
                    return Ok(());
                }
            }
        }

        // ---- 覆盖检查（不足时由人决定继续补拍、照样标定还是退出）
        println!();
        println!("{}", coverage_report(&samples));
        let missing = coverage_missing(&samples);
        if !missing.is_empty() {
            println!("  缺：{missing:?}。四角必须覆盖，否则主点/径向畸变不可分辨。");
            match prompt::line("  1 继续补拍 / 2 不管，照样标定 / 0 退出到菜单 : ").unwrap_or_default().as_str() {
                "1" => continue 'shoot,
                "2" => {}
                _ => {
                    println!("已退出标定；已拍的图在 {}", calib_dir.display());
                    return Ok(());
                }
            }
        }
        break 'shoot;
    }

    // 内参与分辨率是绑定的：标定用哪一档，运行时就必须用哪一档。
    // `CameraIntrinsics` 里不存宽高，所以这里显式拦一次，避免"标完又改了 width/height"的静默偏差。
    {
        let (cw, ch) = (cfg.vision.camera.width as usize, cfg.vision.camera.height as usize);
        if let Some(b) = samples.iter().find(|s| s.w != cw || s.h != ch) {
            bail!(
                "标定画面的尺寸 {}x{} 与 config 的 vision.camera.width/height（{cw}x{ch}）不一致：\
                 内参只对同一档分辨率有效，请统一后再标",
                b.w,
                b.h
            );
        }
    }

    // 求解失败不要用 `?` 把整个程序顶出去：把图留在盘上、回菜单。
    let (intr, rms) = match calibrate_intrinsics(&samples) {
        Ok(v) => v,
        Err(e) => {
            println!("\n✗ 内参求解失败：{e:#}");
            println!("  {} 张图都在 {}", samples.len(), calib_dir.display());
            println!("  可以 `1 calib` 重来（会新建目录），或先检查板参数 / 图像质量。");
            return Ok(());
        }
    };
    // "打印结果 → 问是否写回 → 要不要接着做手眼"统一在 `finish_intrinsics` 里，
    // 手动 / 自动两条路共用。
    finish_intrinsics(cfg, robot, &intr, rms, &calib_dir)
}

/// 自动内参标定：遍历逻辑在 `vision::auto_calib` 的 `collect_intrinsics_samples`，
/// 这里只做"建目录 → 调库 → 求解 → 收尾"。
pub fn cmd_calib_intrinsics_auto(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    println!();
    println!("== 自动内参标定（张正友） ==");
    println!(
        "位姿表：{} 个（J1~J3 ±5°、J4 +15°/−12°、J5 ±15°、J6 ±12° + 3 个组合倾斜）",
        crate::vision::auto_intrinsics_deltas_rad().len()
    );
    println!("要求：棋盘格**固定不动**且全程在视野内；机械臂自己走位，走完自动回起始位姿。");

    let src = src_slot();
    ensure_preview_source(cfg);
    // 曝光自适应：整段自动走位期间必须同一曝光，否则亮度变化会被当成板动了。
    let _exposure_guard = crate::vision::exposure::best_effort(cfg, "，整段自动走位仍用当前曝光");
    let calib_dir = calib_image_dir(cfg);
    std::fs::create_dir_all(&calib_dir)
        .with_context(|| format!("创建标定图目录失败：{}", calib_dir.display()))?;
    println!("标定图保存目录：{}", calib_dir.display());

    let samples = crate::vision::collect_intrinsics_samples(cfg, robot, src, &calib_dir)?;

    ensure!(
        samples.len() >= 6,
        "有效样本只有 {} 张，至少 6 张（建议 12 张以上）",
        samples.len()
    );
    println!("\n{}", coverage_report(&samples));

    // 内参与分辨率绑定：与手动路径同一条检查。
    {
        let (cw, ch) = (cfg.vision.camera.width as usize, cfg.vision.camera.height as usize);
        if let Some(b) = samples.iter().find(|s| s.w != cw || s.h != ch) {
            bail!(
                "标定画面的尺寸 {}x{} 与 config 的 vision.camera.width/height（{cw}x{ch}）不一致：\
                 内参只对同一档分辨率有效，请统一后再标",
                b.w,
                b.h
            );
        }
    }

    println!("[标定] 正在求解内参（{} 张图）...", samples.len());
    let (intr, rms) = match calibrate_intrinsics(&samples) {
        Ok(v) => v,
        Err(e) => {
            println!("\n✗ 内参求解失败：{e:#}");
            println!("  {} 张图都在 {}", samples.len(), calib_dir.display());
            println!("  可以重来（会新建目录），或先检查板参数 / 图像质量。");
            return Ok(());
        }
    };
    finish_intrinsics(cfg, robot, &intr, rms, &calib_dir)
}

/// 内参求解后的统一收尾（手动 / 自动共用）：
/// 打印结果 → 问是否写回（可只存内参、也可接着做手眼）→ 需要时转手眼。
pub fn finish_intrinsics(
    cfg: &AppConfig,
    robot: &Arc<Mutex<JakaA5>>,
    intr: &CameraIntrinsics,
    rms: f64,
    dir: &Path,
) -> Result<()> {
    println!(
        "内参：fx={:.3} fy={:.3} cx={:.3} cy={:.3} k1={:.6} k2={:.6}，重投影 RMS={:.3}px",
        intr.fx, intr.fy, intr.cx, intr.cy, intr.k1, intr.k2, rms
    );
    if rms > 0.3 {
        println!(
            "⚠ 重投影 RMS {:.3}px 超过验收线 0.3px：补拍四角、增加倾斜、或检查棋盘格尺寸是否填错。",
            rms
        );
    }

    // 内参是硬门槛且**不依赖机械臂**，手眼才要连机器人。
    // 先给"立刻保存内参"的出口：手眼那一步如果卡住（等机械臂 / 等运动学初始化），
    // 内参结果不至于一起丢掉。选 1 只写 intrinsics，**不动 `calib_done`**。
    match prompt::line("  1 立即保存内参（手眼稍后再做） / 2 继续手眼 / 0 放弃 : ").unwrap_or_default().trim() {
        "1" => {
            save_intrinsics_to_config(intr)?;
            println!("已写回 config.json：vision.camera.intrinsics 已更新（calib_done 仍为 false，手眼未标）");
            Ok(())
        }
        "2" => {
            // 先把内参落盘再继续：手眼那一步如果失败 / 中断，内参不至于白标。
            save_intrinsics_to_config(intr)?;
            println!("内参已先写回 config.json（calib_done 仍为 false）");
            // 接着做手眼时同样可以选手动或自动。
            let drive = ask_drive("接着做手眼标定：");
            cmd_handeye_menu(cfg, robot, Some(intr), drive)
        }
        _ => {
            println!("已放弃本次标定（图都留在 {}）", dir.display());
            Ok(())
        }
    }
}

/// 手眼标定的统一入口：决定手动还是自动。
///
/// `intr` 为 `None` 时用 `config.json` 里的内参（菜单直接选 `2` / `2 auto` 走这条），
/// 有值时用刚算出来、还没写回的那份（内参标定完"继续手眼"走这条）。
pub fn cmd_handeye_menu(
    cfg: &AppConfig,
    robot: &Arc<Mutex<JakaA5>>,
    intr: Option<&CameraIntrinsics>,
    drive: Drive,
) -> Result<()> {
    let owned: CameraIntrinsics;
    let intr: &CameraIntrinsics = match intr {
        Some(i) => i,
        None => {
            owned = cfg
                .vision
                .camera
                .intrinsics
                .clone()
                .context("内参未标定：请先做一次内参标定（本菜单选 1 或 1 auto）")?;
            &owned
        }
    };
    match drive {
        Drive::Manual => cmd_handeye_manual(cfg, robot, intr),
        Drive::Auto => cmd_handeye_auto(cfg, robot, intr),
    }
}

/// 手眼标定的现场路径：人把机械臂摆到不同位姿、按回车记录一次 `(T_b_f, T_ci_p)` 对。
///
/// 棋盘格必须**不动**、机械臂必须**转动多样**（只平移算不出手眼）。记录数不足 `ensure!` 会拦。
pub fn cmd_handeye_manual(
    cfg: &AppConfig,
    robot: &Arc<Mutex<JakaA5>>,
    intr: &CameraIntrinsics,
) -> Result<()> {
    // 共享源（与预览线程共用锁）。
    let src = src_slot();
    ensure_preview_source(cfg);
    // 曝光自适应：棋盘格要能检出，手眼才有的算。
    let _exposure_guard = crate::vision::exposure::best_effort(cfg, "——手眼会因检不出板而报错");
    // 手眼取证目录：每成功记录一个位姿存一张图（与内参标定同款）。
    // 手眼失败时这些图能复盘"当时到底看到了什么"，也能离线重跑 PnP 检查 near/far 选支。
    let evidence = crate::vision::evidence_dir(cfg, "handeye");
    std::fs::create_dir_all(&evidence)
        .with_context(|| format!("创建手眼图目录失败：{}", evidence.display()))?;
    println!();
    println!("== 手眼标定（Tsai-Lenz，AX=XB）· 手动 ==");
    println!("手眼图保存目录：{}", evidence.display());
    println!("做法：保持棋盘格**不动**，让机械臂带着相机从不同位姿去看它。");
    println!("要求：10~15 个位姿，**转动要多样**（只平移不转算不出手眼）。");
    println!("每摆好一个位姿按回车记录一次（会同时读关节角做 FK）。输入 done 结束。");

    // `KinematicsSolver::new()` 要加载 bullet + URDF，现场可能停在这一步
    // （没有输出、看起来像卡死）。前后各打一行且 flush。
    step("正在初始化运动学模型（bullet + URDF）...");
    let mut solver = KinematicsSolver::new()?;
    step("运动学模型就绪。");
    let mut pairs: Vec<(Iso, Iso)> = Vec::new();
    loop {
        let line = prompt::line(&format!("[已记录 {} 个位姿] 回车记录 / done 结束: ", pairs.len())).unwrap_or_default();
        if line == "done" || line == "q" {
            break;
        }
        // 用本阶段刚算出的内参，不要从 cfg 快照里取（那是 None）
        // 第 n 个位姿的图存成 handeye_<时间戳>/img_nnn.png
        let Some(obs) =
            grab_single_obs_with(&src, cfg, intr, Some((evidence.as_path(), pairs.len() + 1)))?
        else {
            println!("  没检出棋盘格");
            continue;
        };
        step("  正在读取机械臂关节角...");
        let q = read_robot_state(robot)?;
        // `T_b_f` 优先用控制器上报的法兰位姿：自算 FK 与它差 1.62mm，与手眼位置残差同量级；
        // 控制器不给位姿时退回 bullet FK（兜底）。
        let (fk, from_ctrl) =
            crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)?;
        println!(
            "  T_b_f 来源：{}",
            if from_ctrl {
                "控制器 flange pose"
            } else {
                "bullet FK（兜底）"
            }
        );
        // A 需要 T_b_f，B 需要 T_ci_p
        pairs.push((fk, obs));
        println!("  记录第 {} 个位姿（目标距相机 {:.1}mm）", pairs.len(), obs.translation.vector.norm());
    }
    ensure!(pairs.len() >= 8, "手眼至少需要 8 个位姿，当前只有 {}", pairs.len());

    let (t_f_c, diag) = solve_handeye_and_report(&evidence, &pairs)?;
    finish_handeye(intr, &t_f_c, &diag)
}

/// 自动手眼标定：遍历逻辑在 `vision::auto_calib` 的 `collect_handeye_pairs`，
/// 这里只做"建取证目录 → 调库 → 求解 → 收尾"。
pub fn cmd_handeye_auto(
    cfg: &AppConfig,
    robot: &Arc<Mutex<JakaA5>>,
    intr: &CameraIntrinsics,
) -> Result<()> {
    println!();
    println!("== 自动手眼标定（Tsai-Lenz，AX=XB） ==");
    println!(
        "位姿表：{} 个（J1~J3 ±6°、J4 ±10°、J5 ±14°、J6 ±12° + 1 个组合）",
        crate::vision::auto_handeye_deltas_rad().len()
    );
    println!("要求：棋盘格**固定不动**且全程在视野内（J4 的两帧最容易出画）。");
    println!(
        "      机械臂自己走到各个位姿，每步静置 1s 后抓 {} 帧求平均；走完自动回起始位姿。",
        crate::vision::SAMPLE_FRAMES
    );

    let src = src_slot();
    ensure_preview_source(cfg);
    // 曝光自适应：整段自动走位期间必须同一曝光。
    let _exposure_guard = crate::vision::exposure::best_effort(cfg, "，整段自动走位仍用当前曝光");
    let evidence = crate::vision::evidence_dir(cfg, "handeye");
    std::fs::create_dir_all(&evidence)
        .with_context(|| format!("创建手眼图目录失败：{}", evidence.display()))?;
    println!("手眼图保存目录：{}", evidence.display());

    let pairs = crate::vision::collect_handeye_pairs(cfg, robot, intr, src, &evidence)?;
    println!("[汇总] 有效位姿 {} 对", pairs.len());
    ensure!(pairs.len() >= 6, "至少需要 6 个位姿，当前 {}", pairs.len());

    let (t_f_c, diag) = solve_handeye_and_report(&evidence, &pairs)?;
    finish_handeye(intr, &t_f_c, &diag)
}

/// 打印手眼结果 + 询问是否写回（手动 / 自动共用）。
pub fn finish_handeye(intr: &CameraIntrinsics, t_f_c: &Iso, diag: &HandEyeDiag) -> Result<()> {
    println!(
        "手眼 T_f_ci：t=[{:.2}, {:.2}, {:.2}]mm，q=[{:.5}, {:.5}, {:.5}, {:.5}]",
        t_f_c.translation.x, t_f_c.translation.y, t_f_c.translation.z,
        t_f_c.rotation.coords.x, t_f_c.rotation.coords.y, t_f_c.rotation.coords.z, t_f_c.rotation.w
    );
    println!(
        "残差：平均 {:.3}mm / {:.3}°，最大 {:.3}mm / {:.3}°（{} 对）",
        diag.mean_trans_mm, diag.mean_rot_deg, diag.max_trans_mm, diag.max_rot_deg, diag.pairs
    );
    println!(
        "  法兰原点 → 相机光心 |T_f_ci| 为 {:.2}mm",
        t_f_c.translation.vector.norm()
    );
    if diag.max_trans_mm > 1.0 || diag.max_rot_deg > 0.5 {
        println!("⚠ 手眼残差超过验收线（1mm / 0.5°）：检查是否有位姿转动太少、或棋盘格被碰动。");
    }

    if !prompt::confirm("把内参与手眼写回 config.json？", false, prompt::Eof::Fallback).unwrap_or(false) {
        println!("已放弃保存（本次结果不落盘）");
        return Ok(());
    }
    let to_flange = iso_to_pose7(t_f_c);
    save_calib_to_config(intr, &to_flange)?;
    println!("已写回 config.json：vision.calib_done=true，内参与手眼已更新");
    println!("提示：`config()` 有进程内缓存，本进程继续用旧快照；重启或重载后生效。");
    Ok(())
}

/// 用**指定的**内参做一次观测（多帧平均）。
///
/// 手眼阶段必须走这个：内参是刚算出来的、还没写回 config.json，
/// `cfg` 是进程启动时的快照，`cfg.vision.camera.intrinsics` 仍是 `None`——
/// 走需要内参的路径会报"内参未标定"。
///
/// `save = Some((目录, 序号))` 时，把**命中那一帧**存成 PNG
/// （与内参标定的 `grab_points` 同款）；写盘失败只告警，不影响记录。
pub fn grab_single_obs_with(
    src: &std::sync::Arc<std::sync::Mutex<Option<Box<dyn FrameSource>>>>,
    cfg: &AppConfig,
    intr: &CameraIntrinsics,
    save: Option<(&Path, usize)>,
) -> Result<Option<Iso>> {
    // 共享源：拍照那一下持锁，其余时间预览线程可用。
    let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
    let src = g.as_mut().context("相机被占用（来源未就绪）")?;
    match crate::vision::average_observation(
        &mut **src,
        &cfg.vision.target,
        intr,
        crate::vision::SAMPLE_FRAMES,
        save,
        &cfg.vision.camera.depth,
    )? {
        Some((iso, used, rms)) => {
            println!(
                "  [观测] {}，rms 均值 {rms:.2}px",
                if used >= 3 {
                    format!("{used} 帧平均")
                } else {
                    format!("单帧兜底（只成 {used} 帧）")
                }
            );
            Ok(Some(iso))
        }
        None => Ok(None),
    }
}

/// 只写内参：**不动** `calib_done`、**不动** `to_flange`。
///
/// 手眼还没做时用这个 —— 提前置 `calib_done=true` 会让 3/4/5 认为手眼已标定，
/// 而 `to_flange` 仍是 null，那些功能会在半路失败。
pub fn save_intrinsics_to_config(intr: &CameraIntrinsics) -> Result<()> {
    update_vision_in_config(|vis| {
        vis["camera"]["intrinsics"] =
            serde_json::to_value(intr).unwrap_or(serde_json::Value::Null);
    })
}

pub fn save_calib_to_config(intr: &CameraIntrinsics, to_flange: &[f64; 7]) -> Result<()> {
    update_vision_in_config(|vis| {
        vis["calib_done"] = serde_json::json!(true);
        vis["camera"]["intrinsics"] =
            serde_json::to_value(intr).unwrap_or(serde_json::Value::Null);
        vis["camera"]["to_flange"] = serde_json::json!(to_flange);
    })
}

/// 读 config.json → 改 `vision` 段 → tmp + rename 写回 → 热重载。
pub fn update_vision_in_config<F: FnOnce(&mut serde_json::Value)>(f: F) -> Result<()> {
    let path = config::config_path();
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("读取 config.json 失败: {}", path.display()))?;
    let mut v: serde_json::Value = serde_json::from_str(&text)?;
    let vis = v
        .get_mut("vision")
        .context("config.json 缺少 vision 段")?;
    f(vis);
    let tmp = format!("{}.tmp", path.display());
    std::fs::write(&tmp, serde_json::to_string_pretty(&v)?)?;
    std::fs::rename(&tmp, &path)?;
    let _ = config::reload_config();
    Ok(())
}

