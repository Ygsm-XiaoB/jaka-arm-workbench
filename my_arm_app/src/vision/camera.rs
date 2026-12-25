//! 相机源与 MJPEG 预览单例（全进程只开一个源 / 一个端口）。
//!
//! 契约：
//! - 相机是**独占**资源：同一时刻只能有一个 `FrameSource` 在 grab。[`src_slot`] 持有全局
//!   那一份，命令要用相机先 [`take_source`] 取走、用完 [`put_source`] 放回；
//! - 预览由 [`start_preview`] 在启动时拉起一次（HTTP 服务 + 常驻抓帧），命令结束不断流；
//! - 预览泵只在**没有视觉链在取帧**时抢相机（[`vision_busy`]）：相机是独占资源，两方同时
//!   `grab` 会把帧流对半分，而 `orbbec::grab` 是阻塞等帧、还占着 `src_slot` 的锁。泵让路
//!   期间预览停在上一帧（HTTP 端 multipart 不断流，浏览器继续显示最后一次提交的图），
//!   视觉链松手后下一拍自动恢复更新；
//! - 相机打不开不阻断启动：命令里会再试一次。
//!
//! **为什么在 `vision` 而不是 `public`**：这里的每个函数都要 `FrameSource` /
//! `open_source` / `PreviewSlot`，属于视觉域；放在 `public` 会让"公共层"反向依赖视觉端
//! （公共层的红线是只依赖 `config` 与同层模块）。

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;

use crate::config::AppConfig;

use crate::vision::{frame::{Frame, FrameSource, open_source}, preview::PreviewSlot};

/// 全局预览槽：所有菜单命令共用同一个 HTTP 服务（端口只绑一次）。
pub static PREVIEW: std::sync::OnceLock<PreviewSlot> = std::sync::OnceLock::new();

pub(crate) fn preview() -> &'static PreviewSlot {
    PREVIEW.get_or_init(PreviewSlot::new)
}

/// 全局取帧源槽位：进程内唯一的相机句柄，命令之间靠 `take_source` / `put_source` 交接。
///
/// 预览要有画面，槽位里就得一直有源：第一条用相机的命令会经 [`ensure_preview_source`] 打开。
/// 命令要用相机时先 `take_source()` 把源取走（相机独占，避免两个 grab 抢），用完 `put_source()` 放回。
pub static SRC: std::sync::OnceLock<std::sync::Arc<Mutex<Option<Box<dyn FrameSource>>>>> =
    std::sync::OnceLock::new();

pub(crate) fn src_slot() -> &'static std::sync::Arc<Mutex<Option<Box<dyn FrameSource>>>> {
    SRC.get_or_init(|| std::sync::Arc::new(Mutex::new(None)))
}

/// 命令要独占相机时把源取走（预览线程会看到 `None` 而空转）。
pub(crate) fn take_source() -> Option<Box<dyn FrameSource>> {
    src_slot().lock().ok()?.take()
}

/// 命令用完把源放回，预览继续。
pub(crate) fn put_source(src: Box<dyn FrameSource>) {
    if let Ok(mut g) = src_slot().lock() {
        *g = Some(src);
    }
}

/// "视觉链正在用相机"的进程级计数（>0 = 有视觉链在 `grab`）。
///
/// 相机是独占资源：预览泵与视觉线程/命令同时 `grab` 会把帧流对半分，而 `orbbec::grab` 还要
/// 持锁等帧，另一方只能干等。用计数而不是布尔：`take_source` 拿走的源与 `src_slot` 里的源是
/// 同一个对象，可能被两处同时持有，计数才不会因一次提前归零而把门放开。
static VISION_BUSY: AtomicUsize = AtomicUsize::new(0);

/// [`begin_vision_busy`] 的凭证：`Drop` 时归还占用（含 `?` 提前返回与 panic 展开）。
pub struct BusyToken(());

impl Drop for BusyToken {
    fn drop(&mut self) {
        VISION_BUSY.fetch_sub(1, Ordering::SeqCst);
    }
}

/// 标记"视觉链即将占用相机"，返回的凭证活到这次 `grab` 结束。
pub(crate) fn begin_vision_busy() -> BusyToken {
    VISION_BUSY.fetch_add(1, Ordering::SeqCst);
    BusyToken(())
}

/// 当前有没有视觉链在占用相机（预览泵据此让路）。
pub(crate) fn vision_busy() -> bool {
    VISION_BUSY.load(Ordering::SeqCst) > 0
}

std::thread_local! {
    /// 本次 `grab` 是不是**预览泵**发起的（只在本线程内有效）。
    ///
    /// 泵只做显示，它的取帧不能把 [`VISION_BUSY`] 立起来——否则泵第一拍就把自己永远挡在
    /// 门外。用线程局部而不是全局标志：泵与视觉线程并发，全局标志会在两边串味。
    static PUMP_GRAB: Cell<bool> = Cell::new(false);
}

/// 泵的"这一拍是我抓的"标记：`Drop` 时复位。
struct PumpGrabGuard;

impl PumpGrabGuard {
    fn new() -> Self {
        PUMP_GRAB.with(|c| c.set(true));
        Self
    }
}

impl Drop for PumpGrabGuard {
    fn drop(&mut self) {
        PUMP_GRAB.with(|c| c.set(false));
    }
}

/// 取帧源外层的"视觉链占用"闸门：[`FrameSource::grab`] 期间置位 [`VISION_BUSY`]。
///
/// 为什么包在源外面、而不是让每个调用方自己置标志：全进程只有一个打开源的生产入口
/// （[`open_src`]），包一层就同时覆盖了预览泵、视觉线程、以及各命令（`take_source` 拿走的
/// 也是这个对象），不必去改 `frame` / `exposure` / `obs_session` 里的每一处 `grab`。
/// 泵线程经 [`PUMP_GRAB`] 旁路，不置位。
struct BusyProbe {
    inner: Box<dyn FrameSource>,
}

impl FrameSource for BusyProbe {
    fn grab(&mut self) -> anyhow::Result<Option<Frame>> {
        // 凭证在本函数返回（含 `?` 早退）时归还：`inner.grab` 失败也不会把门卡住。
        let _busy = if PUMP_GRAB.with(|c| c.get()) {
            None
        } else {
            Some(begin_vision_busy())
        };
        self.inner.grab()
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn frame_interval(&self) -> std::time::Duration {
        self.inner.frame_interval()
    }

    // 曝光三件套必须逐条透传：trait 默认实现是"该帧源不支持曝光"，包装器漏转发会让实机在
    // 标定前的曝光搜索里拿到"不支持"，整段静默跳过。
    fn set_auto_exposure(&mut self, on: bool) -> anyhow::Result<()> {
        self.inner.set_auto_exposure(on)
    }

    fn set_exposure_value(&mut self, value: i32) -> anyhow::Result<()> {
        self.inner.set_exposure_value(value)
    }

    fn get_auto_exposure(&mut self) -> anyhow::Result<bool> {
        self.inner.get_auto_exposure()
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
pub(crate) fn open_src(cfg: &AppConfig) -> Result<Box<dyn FrameSource>> {
    // 顺序：BusyProbe(预览包装(真相机))。`grab` 从外到内先置 `VISION_BUSY` 再进 SDK，
    // 预览槽仍由内层的 `PreviewSource` 在每次成功取帧后更新。
    let src: Box<dyn FrameSource> = Box::new(BusyProbe {
        inner: preview().wrap(open_source(&cfg.vision.camera)?),
    });
    Ok(src)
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
        // 视觉链（视觉线程 / 命令）正在 `grab` 时**不抢**：那一拍直接跳过，绝不阻塞命令。
        // 泵让路期间预览停在上一帧（槽里留着上次提交的图，HTTP 端照常续推 multipart），
        // 而 30ms 的节拍远快于视觉链两次 `grab` 之间的检测/求解耗时，间隙里仍能抓到帧。
        // 判定与真正取帧之间有一个窄窗口（双方都在等 `src_slot` 的锁），这由锁本身串行兜住。
        // 命令 `take_source()` 期间槽里是 `None`，泵空转等它放回。
        let slot = src_slot().clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(30));
            if vision_busy() {
                continue;
            }
            let mut g = match slot.lock() {
                Ok(g) => g,
                Err(_) => continue,
            };
            if let Some(s) = g.as_mut() {
                // 标记"这一拍是泵抓的"：BusyProbe 因此不置 `VISION_BUSY`。
                let _pump = PumpGrabGuard::new();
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
pub(crate) fn spawn_vision_thread(cfg: &AppConfig) -> crate::vision::frame::VisionThread {
    crate::vision::frame::VisionThread::spawn(src_slot().clone(), cfg.clone(), None)
}

/// 本次内参标定的图像目录：`<vision_calib_dir>/calib_YYYYMMDD_HHMMSS/`。
///
/// 每次标定一个新目录，重标不会覆盖上次的证据。目录名逻辑统一在 `vision::evidence_dir`
/// （内参前缀 `calib_`、手眼前缀 `handeye_`）。
pub(crate) fn calib_image_dir(cfg: &AppConfig) -> PathBuf {
    crate::vision::evidence_dir(cfg, "calib")
}
