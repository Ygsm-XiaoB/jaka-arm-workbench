//! 相机源与 MJPEG 预览单例（全进程只开一个源 / 一个端口）。
//!
//! 契约：
//! - 相机是**独占**资源：同一时刻只能有一个 `FrameSource` 在 grab。[`src_slot`] 持有全局
//!   那一份，命令要用相机先 [`take_source`] 取走、用完 [`put_source`] 放回；
//! - 预览由 [`start_preview`] 在启动时拉起一次（HTTP 服务 + 常驻抓帧），命令结束不断流；
//! - 相机打不开不阻断启动：命令里会再试一次。
//!
//! **为什么在 `vision` 而不是 `public`**：这里的每个函数都要 `FrameSource` /
//! `open_source` / `PreviewSlot`，属于视觉域；放在 `public` 会让"公共层"反向依赖视觉端
//! （公共层的红线是只依赖 `config` 与同层模块）。

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Result;

use crate::config::AppConfig;

use crate::vision::{frame::{FrameSource, open_source}, preview::PreviewSlot};

/// 全局预览槽：所有菜单命令共用同一个 HTTP 服务（端口只绑一次）。
pub static PREVIEW: std::sync::OnceLock<PreviewSlot> = std::sync::OnceLock::new();

pub fn preview() -> &'static PreviewSlot {
    PREVIEW.get_or_init(PreviewSlot::new)
}

/// 全局取帧源槽位：进程内唯一的相机句柄，命令之间靠 `take_source` / `put_source` 交接。
///
/// 预览要有画面，槽位里就得一直有源：第一条用相机的命令会经 [`ensure_preview_source`] 打开。
/// 命令要用相机时先 `take_source()` 把源取走（相机独占，避免两个 grab 抢），用完 `put_source()` 放回。
pub static SRC: std::sync::OnceLock<std::sync::Arc<Mutex<Option<Box<dyn FrameSource>>>>> =
    std::sync::OnceLock::new();

pub fn src_slot() -> &'static std::sync::Arc<Mutex<Option<Box<dyn FrameSource>>>> {
    SRC.get_or_init(|| std::sync::Arc::new(Mutex::new(None)))
}

/// 命令要独占相机时把源取走（预览线程会看到 `None` 而空转）。
pub fn take_source() -> Option<Box<dyn FrameSource>> {
    src_slot().lock().ok()?.take()
}

/// 命令用完把源放回，预览继续。
pub fn put_source(src: Box<dyn FrameSource>) {
    if let Ok(mut g) = src_slot().lock() {
        *g = Some(src);
    }
}

/// 命令结束后恢复预览源：命令会 `take_source()` 取走全局源、结束 drop，预览线程就没源了
/// （表现为"进入菜单有图、选 1 或 3 后断流"）。每次命令返回后检查一次，源空就重开。
pub fn ensure_preview_source(cfg: &AppConfig) {
    if let Some(s) = take_source() {
        put_source(s); // 已有：原样放回
        return;
    }
    if let Ok(s) = open_src(cfg) {
        put_source(s);
    }
}

/// 打开取帧源并挂上预览（预览挂了不影响取帧，见 `vision::preview` 的注释）。
pub fn open_src(cfg: &AppConfig) -> Result<Box<dyn FrameSource>> {
    Ok(preview().wrap(open_source(&cfg.vision.camera)?))
}

/// 启动实时预览：`http://127.0.0.1:8080` 看相机画面（10fps 缩略图，不参与控制）。
///
/// 三件事缺一不可：**服务**没起浏览器连不上；没人持续 [`FrameSource::grab`]，预览槽只在
/// 命令主动取帧的那一下才更新（停在菜单上等输入就是一张灰占位图）；**源**没打开更没有画面。
///
/// 幂等：重复调用不会起第二个服务、第二个抓帧线程，只重试打开相机（没接相机不阻断启动，
/// 命令里会再试）。
pub fn start_preview(cfg: &AppConfig) {
    static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    STARTED.get_or_init(|| {
        preview().spawn_server(8080);
        // 抓帧泵：每 30ms 抢一次共享源取一帧，只为了让预览槽有新帧。
        // 抢不到锁（命令正在拍照、视觉线程正在取帧）就跳过这一拍，绝不阻塞命令；
        // 命令 `take_source()` 期间槽里是 `None`，泵空转等它放回。
        let slot = src_slot().clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(30));
            let mut g = match slot.lock() {
                Ok(g) => g,
                Err(_) => continue,
            };
            if let Some(s) = g.as_mut() {
                let _ = s.grab();
            }
        });
    });
    ensure_preview_source(cfg);
    // 相机没接时 `ensure_preview_source` 是静默失败（它在每条命令前都会被调用，不能刷屏）。
    // 启动这一下给一行提示，否则现场只会看到"预览还是没有画面"。
    let empty = src_slot().lock().map(|g| g.is_none()).unwrap_or(true);
    if empty {
        eprintln!(
            "[预览] 相机未就绪（source={}），暂无画面；进 2.1 / 2.2 等命令时会再试",
            cfg.vision.camera.source
        );
    }
}

/// 起一条视觉线程（录制 / 跟随 / 复位三个入口的同一段样板）。
///
/// 传的是**共享源的克隆**而不是取走它：`VisionThread` 每帧只在取帧那一下持锁，
/// 预览与其它命令仍能看到源（见 `vision::frame` 的 `SrcSlot` 注释）。
/// 调用前先 [`ensure_preview_source`]，否则线程会一直取不到帧（现场表现为"相机没图像"）。
pub fn spawn_vision_thread(cfg: &AppConfig) -> crate::vision::frame::VisionThread {
    crate::vision::frame::VisionThread::spawn(src_slot().clone(), cfg.clone(), None)
}

/// 本次内参标定的图像目录：`<vision_calib_dir>/calib_YYYYMMDD_HHMMSS/`。
///
/// 每次标定一个新目录，重标不会覆盖上次的证据。目录名逻辑统一在 `vision::evidence_dir`
/// （内参前缀 `calib_`、手眼前缀 `handeye_`）。
pub fn calib_image_dir(cfg: &AppConfig) -> PathBuf {
    crate::vision::evidence_dir(cfg, "calib")
}
