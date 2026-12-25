//! 过程快照（期 2）：把 20 个阶段的中间产物落盘，供页签 A 回看。
//!
//! # 开关
//!
//! `config.ui.trace_enable`（默认 `true`，与现场 `config.json` 同档）。关闭时所有入口立刻返回——不建目录、不写文件，
//! `3.2` 的终端输出与结果**逐字不变**。
//!
//! # 落盘
//!
//! 目录：`<会话目录>/trace_<tag>/`。会话目录按 [`base_dir`] 的优先级取——前端「新建目录」
//! 改写 `MY_ARM_APP_RUN_DIR_PTR` 指向的文件后，**同一个后端进程**的下一次采集就落进新目录。
//! 目录名**不加时间戳**，`<tag>` 写明对应哪个视位/哪一步：离线多视位是 `视位{i}_{label}`
//! （如 `trace_视位1_初始`），融合阶段是 `trace_多视位融合`，单视位相机是
//! `trace_视位_单视位相机`；同一会话里同名目录已用过就顺延 `_2`、`_3`（见 [`unique_dir`]）。
//! 每个阶段三件套，缺的就不写，文件名带中文步骤说明：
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
    /// 排空标记：写盘线程处理到它就回执一次，[`flush`] 据此确认之前的作业都已落盘。
    Sync(Sender<()>),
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

/// 等落盘队列排空（最多 2 s）：**进程退出前**调用。
///
/// 写盘是独立线程 + 通道 FIFO，"收到回执"就说明回执之前的阶段文件都已写完。
/// 不这么做的话，跑完就关窗口/停后端会把最后几个阶段（`step_17` `.bin`、`step_18` 等）
/// 丢在队列里——前端看就是"图不全"，而且文件永远补不回来。
/// 没开过 trace（`trace_enable=false` 或还没跑过识别）时立即返回。
pub fn flush() {
    let Some(tx) = TX.get() else {
        return;
    };
    let (ack, wait) = channel::<()>();
    if tx.send(Job::Sync(ack)).is_ok() {
        let _ = wait.recv_timeout(std::time::Duration::from_secs(2));
    }
}

/// 会话目录基址（`trace_*` 的父目录）。
///
/// 优先级：
/// 1. `MY_ARM_APP_RUN_DIR_PTR` 指向的文本文件（首行 = 目录绝对路径）——前端「新建目录」改它；
/// 2. `MY_ARM_APP_RUN_DIR`——进程启动那一刻的会话目录；
/// 3. 相对目录 `logs`——从终端直接跑 `arm_app` 时的老行为。
///
/// 为什么要有第 1 条：环境变量在子进程启动后就改不动了，而现场需要"后端还在跑、换个目录接着采"。
/// 文件可以随时改写，所以**每次** `begin` 都重读一次（切目录不需要重启后端）。
fn base_dir() -> PathBuf {
    if let Ok(ptr) = std::env::var("MY_ARM_APP_RUN_DIR_PTR") {
        if let Ok(text) = std::fs::read_to_string(&ptr) {
            if let Some(line) = text.lines().next() {
                let p = PathBuf::from(line.trim());
                if p.is_dir() {
                    return p;
                }
            }
        }
    }
    std::env::var("MY_ARM_APP_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("logs"))
}

/// 同名目录已经写过东西就顺延 `_2`、`_3`……
///
/// 同一个后端进程连着跑两次 `3.2` 时 tag 相同（单视位都是 `视位_单视位相机`），
/// 直接复用目录会把上一次的阶段图覆盖掉——两次采集的图像就混在一个目录里了。
/// 空目录（建过还没写）可以复用，不给用户留一堆空目录。
fn unique_dir(dir: PathBuf) -> PathBuf {
    let occupied = |p: &PathBuf| {
        std::fs::read_dir(p)
            .map(|mut it| it.next().is_some())
            .unwrap_or(false)
    };
    if !occupied(&dir) {
        return dir;
    }
    let stem = dir.to_string_lossy().to_string();
    for k in 2..1000u32 {
        let p = PathBuf::from(format!("{stem}_{k}"));
        if !occupied(&p) {
            return p;
        }
    }
    dir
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
    let base = base_dir();
    let ts = crate::public::utils::now_stamp();
    // 目录只用「对应哪个视位/哪一步」的 tag 命名，不加时间戳（同一会话按目录区分视位）；
    // 同一会话里同名目录已用过则顺延 `_2`、`_3`，免得两次采集的图混在一起
    let dir = unique_dir(base.join(format!("trace_{tag}")));
    if std::fs::create_dir_all(&dir).is_err() {
        // 建不出来就清空当前目录：否则后续阶段会继续写进上一次的目录里
        if let Ok(mut g) = DIR.get_or_init(|| Mutex::new(PathBuf::new())).lock() {
            *g = PathBuf::new();
        }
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
                    Job::Sync(ack) => {
                        let _ = ack.send(());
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
    // 多视位**点云融合**与"拟合用抽稀"发生在拟合之前 → 单独 `step_13_views_fuse` /
    // `step_14_fit_thin`；原 13–18（拟合相关）顺延为 15–20。内部 key 仍用旧名，这里映射成新文件名。
    let (id, label) = match name {
        "step_01_raw" => ("step_01_raw", "原始帧"),
        "step_02_seg" => ("step_02_seg", "段内鲁棒均值"),
        "step_03_avg" => ("step_03_avg", "段间平均"),
        "step_04_median" => ("step_04_median", "中值"),
        "step_05_bilateral" => ("step_05_bilateral", "双边"),
        "step_06_height" => ("step_06_height", "到基准面高度"),
        // 判断与修补分两步：`07a` 是判据的原始 1px 落点（缺口在这一步可见），
        // `07b` 是修完的墙。用 a/b 而不是 `07_wall` / `07_wall_fix`：前端按**文件名字符串**
        // 排序（BTreeMap），`step_07_wall` 里 'w' > 'b'，会把"修复后"排到"判断"前面。
        "step_07a_wall" => ("step_07a_wall", "台阶墙判据"),
        "step_07b_wall_fix" => ("step_07b_wall_fix", "墙修复"),
        // 旧会话的 trace 目录里还是这个名字（只剩这一张图），保留映射免得显示成裸 key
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

#[cfg(test)]
mod tests {
    use super::*;

    /// 同名目录：不存在→原样、空目录→复用、有内容→顺延 `_2`。
    ///
    /// 这条守的是"同一后端进程连跑两次 `3.2` 不会把上一次的阶段图覆盖掉"。
    #[test]
    fn unique_dir_skips_occupied_dirs() {
        let base = std::env::temp_dir().join(format!(
            "my_arm_app_trace_unique_{}",
            crate::public::utils::now_stamp()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("建临时目录");
        let d1 = base.join("trace_视位_单视位相机");
        assert_eq!(unique_dir(d1.clone()), d1, "目录不存在时原样返回");
        std::fs::create_dir_all(&d1).expect("建 trace 目录");
        assert_eq!(unique_dir(d1.clone()), d1, "空目录可以复用");
        std::fs::write(d1.join("meta.json"), "{}").expect("写 meta");
        assert_eq!(
            unique_dir(d1.clone()),
            base.join("trace_视位_单视位相机_2"),
            "已有内容就顺延 _2"
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
