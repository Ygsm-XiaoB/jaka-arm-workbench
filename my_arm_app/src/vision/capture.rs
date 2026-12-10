//! 识别取帧落盘：原图 PNG + 旁挂侧车 JSON（像素坐标 / 半径 / 类型）。
//!
//! 目录：`paths.vision_calib_dir/capture_<时间戳>/`（与标定图同级）；
//! 每次 `run_detect` 一个批次，每帧一对文件：
//!
//! ```text
//! frame_000.png   原始灰度图（相机帧）
//! frame_000.json  {"frame":0,"file":"frame_000.png","width":1280,"height":800,
//!                  "mode":"land","backend":"nn",
//!                  "detections":[{"kind":"hole","u_px":612.3,"v_px":401.7,
//!                                 "radius_px":8.4,"quality":0.62,"axis_px":0.0}]}
//! ```
//!
//! 用途：神经网络训练/微调需要"图 ↔ 像素"配对，而 `observations[]` 只存毫米坐标；
//! 侧车把检测器当时看到的像素与类型原样留下，后续可直接切片训练（见 `train/README.md`）。
//! 只读检测结果、不改任何几何口径；写盘失败只打印一次，不影响识别主流程。

use anyhow::{Context, Result};
use serde_json::json;
use std::path::{Path, PathBuf};

use super::feature_detect::FeatureObs;
use crate::config::AppConfig;

/// 新建一个批次目录；`cfg.vision.capture.dir` 非空时用它作为根，否则用
/// `paths.vision_calib_dir`（空则相对 `vision_calib`）。
pub fn make_dir(cfg: &AppConfig) -> Result<PathBuf> {
    let base = if cfg.vision.capture.dir.trim().is_empty() {
        let d = &cfg.paths.vision_calib_dir;
        PathBuf::from(if d.trim().is_empty() {
            "vision_calib".to_string()
        } else {
            d.clone()
        })
    } else {
        PathBuf::from(&cfg.vision.capture.dir)
    };
    let dir = base.join(format!(
        "capture_{}",
        crate::public::utils::now_stamp_compact()
    ));
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("创建抓拍目录失败：{}", dir.display()))?;
    Ok(dir)
}

/// 保存一帧：`frame_NNN.png` + `frame_NNN.json`。
pub fn save_frame(
    dir: &Path,
    frame: &crate::vision::Frame,
    det: &[FeatureObs],
    idx: usize,
    mode: &str,
    backend: &str,
) -> Result<()> {
    let png = dir.join(format!("frame_{idx:03}.png"));
    let img = image::GrayImage::from_raw(frame.w, frame.h, frame.gray.clone())
        .context("灰度缓冲尺寸与 w*h 不符")?;
    img.save(&png)
        .with_context(|| format!("保存抓拍图失败：{}", png.display()))?;

    let side = dir.join(format!("frame_{idx:03}.json"));
    let doc = json!({
        "frame": idx,
        "file": format!("frame_{idx:03}.png"),
        "width": frame.w,
        "height": frame.h,
        "mode": mode,
        "backend": backend,
        "detections": det.iter().map(|d| json!({
            "kind": d.kind,
            "u_px": d.u_px,
            "v_px": d.v_px,
            "radius_px": d.radius_px,
            "quality": d.quality,
            "axis_px": d.axis_px,
        })).collect::<Vec<_>>(),
    });
    std::fs::write(&side, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("保存侧车失败：{}", side.display()))?;
    Ok(())
}
