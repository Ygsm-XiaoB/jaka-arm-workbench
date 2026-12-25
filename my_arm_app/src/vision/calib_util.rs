//! 标定流程用的小工具：找目录、问驱动方式、做一次观测。
//!
//! 三者共同点：**叶子函数**，不推进流程、不写配置、失败就返回或返回 `None`，
//! 由 [`super::calib_menu`] 的流程决定怎么办。放这里是为了让 `calib_menu.rs` 只剩
//! "读输入 → 采集 → 求解 → 收尾"这条主线。

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};

use crate::config::{AppConfig, CameraIntrinsics};
use crate::public::prompt;
use crate::vision::frame::FrameSource;
use crate::vision::Iso;

/// `vision_calib_dir` 下最新的一次内参标定目录（`calib_<时间戳>`，目录名本身即时间序）。
///
/// 回放入口默认用它，省掉现场敲长路径。目录不存在、或还没拍过内参图时返回 `None`，
/// 由调用方决定怎么提示。
pub fn latest_calib_dir(cfg: &AppConfig) -> Option<PathBuf> {
    let base = if cfg.paths.vision_calib_dir.trim().is_empty() {
        PathBuf::from("vision_calib")
    } else {
        PathBuf::from(cfg.paths.vision_calib_dir.trim())
    };
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&base)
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
pub fn ask_drive(prompt_text: &str) -> Drive {
    println!("  {prompt_text}");
    println!("    1 手动 / 2 自动");
    match prompt::line("  请选择 [1/2，回车=手动]: ")
        .unwrap_or_default()
        .trim()
    {
        "2" | "2 auto" | "auto" => Drive::Auto,
        _ => Drive::Manual,
    }
}

/// 用**指定的**内参做一次观测（多帧平均）。
///
/// 手眼阶段必须走这个：内参是刚算出来的、还没写回 `config.json`，
/// `cfg` 是进程启动时的快照，`cfg.vision.camera.intrinsics` 仍是 `None`——
/// 走需要内参的路径会报"内参未标定"。
///
/// `save = Some((目录, 序号))` 时，把**命中那一帧**存成 PNG
/// （与内参标定的 `grab_points` 同款）；写盘失败只告警，不影响记录。
pub(crate) fn grab_single_obs_with(
    src: &Arc<Mutex<Option<Box<dyn FrameSource>>>>,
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
