//! 过程快照（期 2）：把 18 个阶段的中间产物落盘，供页签 A 回看。
//!
//! # 开关
//!
//! `config.ui.trace_enable`（默认 `true`，与现场 `config.json` 同档）。关闭时所有入口立刻返回——不建目录、不写文件，
//! `3.2` 的终端输出与结果**逐字不变**。
//!
//! # 落盘
//!
//! 目录：`<MY_ARM_APP_RUN_DIR>/trace_<tag>/`（没有 RUN_DIR 时落 `logs/trace_<tag>/`），
//! **不加时间戳**，`<tag>` 写明对应哪个视位/哪一步：离线多视位是 `视位{i}_{label}`
//! （如 `trace_视位1_初始`），融合阶段是 `trace_多视位融合`，单视位相机是
//! `trace_视位_单视位相机`。每个阶段三件套，缺的就不写，文件名带中文步骤说明：
//!
//! | 文件 | 内容 |
//! | --- | --- |
//! | `step_NN_<name>_<中文步骤>.json` | 统计（同 UI 的 JSON 文本区）：`n_points` / `rms_mm` / `keep_frac` / `threshold` / `note` …；01-06 为原始数组元数据 |
//! | `step_NN_<name>_<中文步骤>.u16` | 01-06 原始数值数组（u16LE，0.1mm，`mm=raw*0.1+offset`，0=无效）——前端渲染 |
//! | `step_NN_<name>_<中文步骤>.u8` | 07-11 原始掩膜（8 字节头 w,h + 0/1 像素）——前端渲染 |
//! | `step_NN_<name>_<中文步骤>.bin` | 点云：`Float32LE`，每点 3 个分量（米，b 系）——前端 3D 渲染 |
//!
//! 写盘在独立线程（通道），算法线程只做一次拷贝，不阻塞取帧/拟合。

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};

enum Job {
    Json(PathBuf, String),
    Bin(PathBuf, Vec<u8>),
}

static TX: OnceLock<Sender<Job>> = OnceLock::new();
static DIR: OnceLock<Mutex<PathBuf>> = OnceLock::new();
/// 下一次 `begin` 使用的视位名（由采集入口设置，如 `视位1_初始`）。
static PENDING_TAG: Mutex<Option<String>> = Mutex::new(None);

/// 标记"下一次 `depth_cloud_from_frames` 的 trace 属于哪个视位"。
pub fn set_tag(tag: &str) {
    if let Ok(mut g) = PENDING_TAG.lock() {
        *g = Some(tag.to_string());
    }
}

/// `ui.trace_enable` 当前值。
pub fn enabled() -> bool {
    crate::config::config().ui.trace_enable
}

fn dir() -> PathBuf {
    DIR.get_or_init(|| Mutex::new(PathBuf::new()))
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

fn send(job: Job) {
    if let Some(tx) = TX.get() {
        let _ = tx.send(job);
    }
}

/// 开一次 trace：建目录、写 `meta.json`、起落盘线程。幂等（同一进程只起一个线程）。
pub fn begin(tag: &str) {
    if !enabled() {
        return;
    }
    // 视位名优先于调用点的默认 tag（`32single` 等）
    let tag = PENDING_TAG
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_else(|| tag.to_string());
    let base = std::env::var("MY_ARM_APP_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("logs"));
    let ts = crate::public::utils::now_stamp();
    // 目录只用「对应哪个视位/哪一步」的 tag 命名，不加时间戳（同一会话按目录区分视位）
    let dir = base.join(format!("trace_{tag}"));
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    if let Ok(mut g) = DIR.get_or_init(|| Mutex::new(PathBuf::new())).lock() {
        *g = dir.clone();
    }
    let _ = TX.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::spawn(move || {
            for job in rx {
                match job {
                    Job::Json(p, s) => {
                        let _ = std::fs::write(p, s);
                    }
                    Job::Bin(p, bytes) => {
                        if let Ok(mut f) = File::create(p) {
                            let _ = f.write_all(&bytes);
                        }
                    }
                }
            }
        });
        tx
    });
    let meta = serde_json::json!({
        "tag": tag,
        "started_at": ts,
        "config": {
            "global_scale": crate::config::config().execution.global_scale,
            "temporal_segments": crate::config::config().vision.camera.depth.temporal_segments,
            "frames_per_segment": crate::config::config().vision.camera.depth.frames_per_segment,
        }
    });
    let _ = std::fs::write(dir.join("meta.json"), meta.to_string());
}

/// 写一个阶段的统计 JSON。
pub fn stage_json(name: &str, v: serde_json::Value) {
    if !enabled() || dir().as_os_str().is_empty() {
        return;
    }
    send(Job::Json(dir().join(format!("{}.json", step_name(name))), v.to_string()));
}

/// 写一阶段的点云（米，b 系）为 `Float32LE x3`。
pub fn stage_cloud(name: &str, pts: &[[f64; 3]]) {
    if !enabled() || dir().as_os_str().is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(pts.len() * 12);
    for p in pts {
        for v in p {
            out.extend_from_slice(&(*v as f32).to_le_bytes());
        }
    }
    send(Job::Bin(dir().join(format!("{}.bin", step_name(name))), out));
}

/// 落盘**原始数值数组**（u16LE，0.1 mm）：`mm = raw * 0.1 + offset`；`raw = 0` 保留为无效。
/// 同名的 `.json` 写元数据（`dtype/width/height/scale/offset/unit`），由前端自行做灰度/热力渲染。
pub fn stage_raw_u16(name: &str, img: &[f64], w: usize, h: usize, zero_invalid: bool) {
    if !enabled() || dir().as_os_str().is_empty() || w == 0 || h == 0 || img.len() < w * h {
        return;
    }
    let mut vmin = f64::INFINITY;
    for &v in &img[..w * h] {
        if v.is_finite() && (!zero_invalid || v != 0.0) {
            vmin = vmin.min(v);
        }
    }
    if !vmin.is_finite() {
        return;
    }
    // 让最小合法值落到 raw >= 10：0 只表示无效（兼容负高度）
    let offset = -vmin + 1.0;
    let mut buf = Vec::with_capacity(w * h * 2);
    for &v in &img[..w * h] {
        let raw: u16 = if !v.is_finite() || (zero_invalid && v == 0.0) {
            0
        } else {
            (((v + offset) * 10.0).round()).clamp(1.0, 65535.0) as u16
        };
        buf.extend_from_slice(&raw.to_le_bytes());
    }
    let meta = serde_json::json!({
        "dtype": "u16le",
        "width": w,
        "height": h,
        "scale": 0.1,
        "offset": offset,
        "unit": "mm",
        "invalid": 0,
        "note": "原始数值数组（u16LE，mm = raw*0.1 + offset；raw=0 无效）——前端自行渲染",
    });
    send(Job::Json(
        dir().join(format!("{}.json", step_name(name))),
        meta.to_string(),
    ));
    send(Job::Bin(
        dir().join(format!("{}.u16", step_name(name))),
        buf,
    ));
}

/// 落盘**原始掩膜**（0/1 u8）：文件头 8 字节 = `w u32 LE` + `h u32 LE`，随后 w×h 个字节；
/// 由前端自行渲染成黑白图（不再由后端压成 PNG）。
pub fn stage_mask_raw(name: &str, m: &[bool], w: usize, h: usize) {
    if !enabled() || dir().as_os_str().is_empty() || w == 0 || h == 0 || m.len() < w * h {
        return;
    }
    let mut buf = Vec::with_capacity(8 + w * h);
    buf.extend_from_slice(&(w as u32).to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    for &b in &m[..w * h] {
        buf.push(if b { 1 } else { 0 });
    }
    send(Job::Bin(
        dir().join(format!("{}.u8", step_name(name))),
        buf,
    ));
}

/// 文件名带上"哪一步出的数据"的中文说明：`step_01_raw` → `step_01_raw_原始帧`。
fn step_name(name: &str) -> String {
    // 期 2 修订：多视位**点云融合**发生在拟合之前 → 单独 `step_13_views_fuse`；
    // 原 13–18（拟合相关）顺延为 14–19。内部 key 仍用旧名，这里映射成新文件名。
    let (id, label) = match name {
        "step_01_raw" => ("step_01_raw", "原始帧"),
        "step_02_seg" => ("step_02_seg", "段内鲁棒均值"),
        "step_03_avg" => ("step_03_avg", "段间平均"),
        "step_04_median" => ("step_04_median", "中值"),
        "step_05_bilateral" => ("step_05_bilateral", "双边"),
        "step_06_height" => ("step_06_height", "到基准面高度"),
        "step_07_wall" => ("step_07_wall", "台阶墙"),
        "step_08_domain" => ("step_08_domain", "射线域"),
        "step_09_layers" => ("step_09_layers", "域内分层"),
        "step_10_cloud" => ("step_10_cloud", "反投影点云"),
        "step_10_sampled" => ("step_10_sampled", "抽稀选中像素"),
        "step_11_muted" => ("step_11_muted", "粗识别挖洞掩膜"),
        "step_12_thin" => ("step_12_thin", "抽稀"),
        "step_13_views_fuse" => ("step_13_views_fuse", "多视位点云融合"),
        "step_14_fit_thin" => ("step_14_fit_thin", "拟合用抽稀点云"),
        "step_13_quadric" => ("step_15_quadric", "二次面"),
        "step_14_nurbs_init" => ("step_16_nurbs_init", "NURBS初拟"),
        "step_15_residual" => ("step_17_residual", "残差剔除"),
        "step_16_refine" => ("step_18_refine", "精炼"),
        "step_17_compete" => ("step_19_compete", "双模型竞争"),
        "step_18_fused" => ("step_20_final", "最终面"),
        _ => return name.to_string(),
    };
    format!("{id}_{label}")
}
