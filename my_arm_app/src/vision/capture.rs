//! 识别取帧落盘：原图 PNG + 旁挂侧车 JSON（像素坐标 / 半径 / 类型）。
//!
//! 目录：`paths.vision_calib_dir/capture/`（与标定图同级），**所有批次共用一个目录**，
//! 不再按批次开子目录；每帧一对文件，文件名 = `cap_<时间戳>_<编号>`：
//!
//! ```text
//! cap_20261212_190714_0001.png   原始灰度图（相机帧）
//! cap_20261212_190714_0001.json  {"frame":1,"stamp":"20261212_190714",
//!                                 "file":"cap_20261212_190714_0001.png",
//!                                 "width":1280,"height":800,
//!                                 "mode":"land","backend":"nn",
//!                                 "detections":[{"kind":"hole","u_px":612.3,"v_px":401.7,
//!                                                "radius_px":8.4,"quality":0.62,"axis_px":0.0}]}
//! ```
//!
//! `stamp` 是该帧落盘时刻（本地时间 UTC+8，`YYYYMMDD_HHMMSS`）；`frame` 是编号，
//! 在整个 `capture/` 目录内**全局递增**——新建一批时扫描已有文件取最大值续编，
//! 所以文件名排序即采集顺序，训练/复盘直接枚举目录即可。
//!
//! 用途：神经网络训练/微调需要"图 ↔ 像素"配对，而 `observations[]` 只存毫米坐标；
//! 侧车把检测器当时看到的像素与类型原样留下，后续可直接切片训练（见 `train/README.md`）。
//! 只读检测结果、不改任何几何口径；写盘失败只打印一次，不影响识别主流程。

use anyhow::{Context, Result};
use serde_json::json;
use std::path::{Path, PathBuf};

use super::feature_detect::FeatureObs;
use crate::config::AppConfig;

/// 落盘根目录：`vision.capture.dir` 非空时直接用它，否则
/// `paths.vision_calib_dir/capture`（`vision_calib_dir` 也空时相对 `vision_calib`）。
pub(crate) fn capture_dir(cfg: &AppConfig) -> PathBuf {
    if !cfg.vision.capture.dir.trim().is_empty() {
        return PathBuf::from(&cfg.vision.capture.dir);
    }
    let base = if cfg.paths.vision_calib_dir.trim().is_empty() {
        PathBuf::from("vision_calib")
    } else {
        PathBuf::from(&cfg.paths.vision_calib_dir)
    };
    base.join("capture")
}

/// 目录里已有的最大编号（没有则 0）。只认 `cap_<时间戳>_<编号>.png` 这种名字。
fn max_index(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut best = 0u64;
    for e in rd.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cap_") || !name.ends_with(".png") {
            continue;
        }
        let stem = &name[..name.len() - 4];
        if let Some((_, tail)) = stem.rsplit_once('_') {
            if let Ok(n) = tail.parse::<u64>() {
                best = best.max(n);
            }
        }
    }
    best
}

/// 一批识别共用的落盘句柄：目录建好一次，编号在各帧之间连续。
///
/// 一批里只用到 `max_frames` 帧，编号也就只占到这几帧；下一批接着往后续编。
pub struct Sink {
    dir: PathBuf,
    next_idx: u64,
}

impl Sink {
    /// 建目录并确定本批的起始编号（= 目录里已有的最大编号 + 1）。
    pub fn new(cfg: &AppConfig) -> Result<Self> {
        let dir = capture_dir(cfg);
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("创建抓拍目录失败：{}", dir.display()))?;
        let next_idx = max_index(&dir) + 1;
        Ok(Self { dir, next_idx })
    }

    /// 本批写入的目录。
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// 本批第一帧将用的编号（用于日志）。
    pub fn next_index(&self) -> u64 {
        self.next_idx
    }

    /// 保存一帧：`cap_<时间戳>_<编号>.png` + 同名 `.json`。
    ///
    /// 时间戳在写盘时刻取，逐帧可能不同；编号由 `Sink` 自己续。
    pub fn save(
        &mut self,
        frame: &crate::vision::Frame,
        det: &[FeatureObs],
        mode: &str,
        backend: &str,
    ) -> Result<PathBuf> {
        let stamp = crate::public::utils::now_stamp();
        let idx = self.next_idx;
        // 编号先占后写：写盘失败时宁可留一个空号，也不让下一帧覆盖半成品文件。
        self.next_idx += 1;
        let stem = format!("cap_{stamp}_{idx:04}");

        let png = self.dir.join(format!("{stem}.png"));
        let img = image::GrayImage::from_raw(frame.w, frame.h, frame.gray.clone())
            .context("灰度缓冲尺寸与 w*h 不符")?;
        img.save(&png)
            .with_context(|| format!("保存抓拍图失败：{}", png.display()))?;

        let side = self.dir.join(format!("{stem}.json"));
        let doc = json!({
            "frame": idx,
            "stamp": stamp,
            "file": format!("{stem}.png"),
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

        Ok(png)
    }
}
