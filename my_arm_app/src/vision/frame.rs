//! 取帧（附录 E §3.5）。
//!
//! # 为什么只有 PC 侧时间戳
//!
//! 相机端时钟不可信（没有 PTP/NTP 同步时，两边时钟差几十毫秒是很常见的，
//! 而这里整个延迟预算才 50~95ms）。所以：
//!
//! - 时间戳一律在这里用 `Instant` 打；
//! - 相机自身的固定延迟（曝光 + 读出 + 传输）作为**常数**从配置里补：
//!   `vision.camera.latency_const_ms`，`Obs.t_vis` 已经是"扣掉常数延迟后的曝光时刻"。
//! - 丢帧按 `seq` 跳号统计，不试图"补时间"。
//!
//! # 三种取帧源
//!
//! - [`NetworkFrameSource`]：TCP 拉流，一帧一请求（相机侧不用做流控，延迟可控）。
//! - [`LocalFrameSource`]：本地图像文件/目录循环喂帧，**只用于离线验证与联调**，
//!   它没有真实延迟特性，所以标定、录制、跟随都可以用它跑通流程，但不能拿它的
//!   延迟数字去调参。
//! - `super::orbbec::OrbbecFrameSource`：USB 直连
//!   Orbbec Gemini 305（Orbbec SDK v2 的 C API），现场唯一在用的真相机源。

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use anyhow::{Context, bail, ensure};

use super::Iso;

/// 深度原始值 → mm 的换算系数。
///
/// Gemini 305 的 Y16 原始值单位是 **0.1mm**（实测：板前 246mm 读到 `2388`，÷10 = 238.8mm）。
/// 换相机型号时若深度整体差 10 倍，先查这里；要按型号配就提升成 `vision.camera.depth_unit_mm`。
pub const DEPTH_UNIT_MM: f64 = 0.1;

/// 一帧灰度图（彩色流解出的灰度）+ 可选的同步深度图。
#[derive(Clone)]
pub struct Frame {
    /// 帧序号，从 0 起自增（丢帧时这里会跳号，可据此统计丢帧率）。
    pub seq: u64,
    /// PC 侧收到该帧的时刻。
    pub t_host: Instant,
    /// 行优先灰度像素，长度 = `w * h`。
    pub gray: Vec<u8>,
    /// 灰度图宽高（像素）。
    pub w: u32,
    pub h: u32,
    /// 深度图（单位 **mm**，`0` = 该点无效/超量程），
    /// 行优先、长度 = `depth_w * depth_h`。`None` = 该取帧源不提供深度（local/network 回放）。
    ///
    /// **分辨率通常与彩色不同**（Gemini 305 深度 640×480 vs 彩色 1280×800），
    /// 用像素查深度请走 `depth_at_color()`，它负责按比例映射。
    pub depth: Option<Vec<u16>>,
    /// 深度图宽高（像素），`depth` 为 `None` 时无意义。
    pub depth_w: u32,
    pub depth_h: u32,
    /// 彩色副本（RGB8，长度 = `w * h * 3`），**只给实时预览用**。
    ///
    /// 为什么是 `Option`：彩色只有"浏览器正连着预览"时才有意义（`preview::wants_color`），
    /// 没有连接时取帧侧不复制它，保证取帧/检测/伺服的成本与引入彩色之前完全一致。
    /// **算法一律只读 `gray`**——`detect`/`pnp`/`calib`/`hole` 拿彩色没有任何好处，
    /// 只会多一份内存拷贝。回放源（本地/网络）没有彩色，恒为 `None`。
    pub color: Option<Vec<u8>>,
}

impl Frame {
    pub fn size(&self) -> usize {
        self.gray.len()
    }

    pub fn idx(&self, u: u32, v: u32) -> usize {
        (v as usize) * (self.w as usize) + (u as usize)
    }

    /// 取灰度（越界返回 0，简化边缘处理）。
    pub fn at(&self, u: i32, v: i32) -> u8 {
        if u < 0 || v < 0 || u >= self.w as i32 || v >= self.h as i32 {
            return 0;
        }
        self.gray[self.idx(u as u32, v as u32)]
    }

    /// 按**彩色像素坐标**取深度（mm）。`None` = 无深度/越界/该点无效。
    ///
    /// 深度图分辨率通常与彩色不同（Gemini 305：640×480 vs 1280×800），这里按宽高比例线性映射。
    /// ⚠ 严格说深度与彩色有基线、视场不完全重合，比例映射在画面边缘有 1~2 个深度像素的偏差；
    /// 板在画面中央时够用。若以后要精确对齐，应改用 SDK 的 align 滤镜（`OB_FRAME_DEPTH` 对齐到彩色）。
    ///
    /// **单位换算**：Gemini 305 的 Y16 原始值是 **0.1mm**（实测板前 246mm 处读到 2388，
    /// ÷10 = 238.8mm），所以这里统一乘 `DEPTH_UNIT_MM` 换成 mm 再返回。
    /// 换相机型号时如果深度整体差 10 倍，先查这里。
    pub fn depth_at_color(&self, u: f64, v: f64) -> Option<f64> {
        let d = self.depth.as_ref()?;
        if self.w == 0 || self.h == 0 || self.depth_w == 0 || self.depth_h == 0 {
            return None;
        }
        let du = (u * self.depth_w as f64 / self.w as f64).round();
        let dv = (v * self.depth_h as f64 / self.h as f64).round();
        if !(du >= 0.0 && dv >= 0.0 && du < self.depth_w as f64 && dv < self.depth_h as f64) {
            return None;
        }
        let idx = dv as usize * self.depth_w as usize + du as usize;
        d.get(idx)
            .copied()
            .filter(|&z| z > 0)
            .map(|z| z as f64 * DEPTH_UNIT_MM)
    }

    /// 对 `radius` 邻域取**中位深度**（mm）。
    /// 单个像素在边缘/反光处常是 0，中位数比直接取值稳得多。
    ///
    /// **自适应扩窗**：板面反光/超量程时中心点常是一片 0，固定 5×5 会在约一半帧上
    /// 返回 `None`（实测 30 帧里 12 帧无深度，那些帧只能退回 `x_cam` 先验、于是翻 180°）。
    /// 这里从给定半径起步，空了就翻倍，最大 15。
    pub fn depth_at_color_median(&self, u: f64, v: f64, radius: i32) -> Option<f64> {
        if self.depth.is_none() {
            return None;
        }
        let mut r = radius.max(1);
        loop {
            let mut vals: Vec<f64> = Vec::new();
            for dy in -r..=r {
                for dx in -r..=r {
                    if let Some(z) = self.depth_at_color(u + dx as f64, v + dy as f64) {
                        vals.push(z);
                    }
                }
            }
            if !vals.is_empty() {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                return Some(vals[vals.len() / 2]);
            }
            if r >= 15 {
                return None;
            }
            r *= 2;
        }
    }
}

/// 相机源槽：命令与预览线程共用的同一把锁（取帧那一下才持锁，别整段占住相机）。
pub type SrcSlot = std::sync::Arc<std::sync::Mutex<Option<Box<dyn FrameSource>>>>;

/// 取帧源。
pub trait FrameSource: Send {
    /// 取下一帧。返回 `Ok(None)` 表示暂时没有（比如非阻塞源还没准备好），调用方重试。
    fn grab(&mut self) -> anyhow::Result<Option<Frame>>;

    /// 描述性名字，日志用。
    fn describe(&self) -> String;

    /// 期望帧间隔（用于决定循环节拍），默认 30fps。
    fn frame_interval(&self) -> Duration {
        Duration::from_millis(33)
    }

    /// 设置彩色**自动曝光**开关。
    ///
    /// 默认实现**报不支持**：回放/网络源背后没有真相机，没有曝光可调。
    ///
    /// 现场为什么需要它：背景换成深色、占比又大时，自动曝光会被大片暗区带偏，
    /// 把白色标定板冲成一片死白（或反过来压到全黑），棋盘格连黑格边都分不出来。
    /// 标定入口会先用它关掉自动曝光、扫一档能检出棋盘格的固定值，标定结束再恢复。
    fn set_auto_exposure(&mut self, _on: bool) -> anyhow::Result<()> {
        anyhow::bail!("该帧源不支持设置曝光（只有实机 Orbbec 源可以）")
    }

    /// 设置**手动曝光值**（单位与相机 SDK 一致）。调用前应先关自动曝光。
    fn set_exposure_value(&mut self, _value: i32) -> anyhow::Result<()> {
        anyhow::bail!("该帧源不支持设置曝光（只有实机 Orbbec 源可以）")
    }

    /// 读当前**自动曝光是否开启**。
    fn get_auto_exposure(&mut self) -> anyhow::Result<bool> {
        anyhow::bail!("该帧源不支持读取曝光（只有实机 Orbbec 源可以）")
    }
}

// ==========================================================================
// 网络源
// ==========================================================================

/// TCP 拉流（一帧一请求）。
///
/// 协议（**本项目自定义，大端**，服务端实现见 `_ai_handoff/附录E_视觉伺服方案.md` 的实施笔记）：
///
/// ```text
/// 请求：1 字节  b'F'
/// 应答：u32 magic = 0x4A4B5653 ("JKVS")
///       u32 width
///       u32 height
///       u32 payload_len   // 必须 == width * height
///       payload_len 字节灰度
/// ```
///
/// 一帧一请求的好处：相机端不需要维护缓冲队列，延迟 = 单帧传输时间；
/// 坏处：RTT 计入延迟预算。1080p 灰度一帧 2MB，千兆网 ≈ 16ms，可接受。
pub struct NetworkFrameSource {
    addr: String,
    conn: Option<TcpStream>,
    seq: u64,
    last_grab: Option<Instant>,
    /// 无数据时的等待上限（连接已建立但服务端还没准备好）
    read_timeout: Duration,
}

const MAGIC: u32 = 0x4A4B_5653; // "JKVS"

impl NetworkFrameSource {
    pub fn new(addr: impl Into<String>) -> Self {
        Self {
            addr: addr.into(),
            conn: None,
            seq: 0,
            last_grab: None,
            read_timeout: Duration::from_millis(500),
        }
    }

    fn connect(&mut self) -> anyhow::Result<()> {
        let s = TcpStream::connect(&self.addr)
            .with_context(|| format!("连接相机源 {} 失败", self.addr))?;
        // 关掉 Nagle：一帧一请求的交互模式下，攒小包只会加延迟。
        let _ = s.set_nodelay(true);
        s.set_read_timeout(Some(self.read_timeout))?;
        s.set_write_timeout(Some(self.read_timeout))?;
        self.conn = Some(s);
        Ok(())
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> anyhow::Result<bool> {
        let s = self.conn.as_mut().context("连接未建立")?;
        let mut filled = 0usize;
        while filled < buf.len() {
            match s.read(&mut buf[filled..]) {
                Ok(0) => return Ok(false),
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) if e.kind() == std::io::ErrorKind::TimedOut => return Ok(false),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(true)
    }
}

impl FrameSource for NetworkFrameSource {
    fn grab(&mut self) -> anyhow::Result<Option<Frame>> {
        if self.conn.is_none() {
            self.connect()?;
        }
        let t_send = Instant::now();
        {
            let s = self.conn.as_mut().context("连接未建立")?;
            if let Err(e) = s.write_all(b"F") {
                self.conn = None;
                return Err(anyhow::anyhow!("发送取帧请求失败: {e}"));
            }
        }

        let mut head = [0u8; 16];
        if !self.read_exact_or_eof(&mut head)? {
            // 断线或超时：丢弃连接，下一帧重连（相机重启/replug 后能自愈）。
            self.conn = None;
            return Ok(None);
        }
        let magic = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let w = u32::from_be_bytes([head[4], head[5], head[6], head[7]]);
        let h = u32::from_be_bytes([head[8], head[9], head[10], head[11]]);
        let len = u32::from_be_bytes([head[12], head[13], head[14], head[15]]) as usize;
        ensure!(magic == MAGIC, "帧头 magic 不对（收到 0x{magic:08X}），协议不匹配");
        ensure!(w > 0 && h > 0 && w < 8192 && h < 8192, "帧尺寸异常: {w}x{h}");
        ensure!(len == (w as usize) * (h as usize), "帧长度 {len} 与 {w}x{h} 不符");

        let mut gray = vec![0u8; len];
        if !self.read_exact_or_eof(&mut gray)? {
            self.conn = None;
            return Ok(None);
        }

        let t_host = Instant::now();
        let _ = t_send;
        let seq = self.seq;
        self.seq += 1;
        self.last_grab = Some(t_host);
        Ok(Some(Frame {
            seq,
            t_host,
            gray,
            w,
            h,
            // 网络源不传深度（协议里没有这一路；要深度就得在相机侧一起送过来）
            depth: None,
            depth_w: 0,
            depth_h: 0,
            // 网络源只送灰度（协议里没有彩色通道）
            color: None,
        }))
    }

    fn describe(&self) -> String {
        format!("网络源 {}", self.addr)
    }
}

// ==========================================================================
// 本地源（离线验证用）
// ==========================================================================

/// 本地图像循环源：从文件或目录按名字顺序反复读。
///
/// **只用于离线跑通流程**：它的"帧"没有真实曝光时刻，帧间隔靠 `sleep` 伪造。
pub struct LocalFrameSource {
    files: Vec<PathBuf>,
    next: usize,
    seq: u64,
    interval: Duration,
    last: Option<Instant>,
}

impl LocalFrameSource {
    pub fn new(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let files = if path.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(path)
                .with_context(|| format!("读取目录 {} 失败", path.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    matches!(
                        p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("png" | "jpg" | "jpeg" | "bmp")
                    )
                })
                .collect();
            v.sort();
            v
        } else {
            vec![path.to_path_buf()]
        };
        ensure!(!files.is_empty(), "本地帧源 {} 下没有可用图像", path.display());
        Ok(Self {
            files,
            next: 0,
            seq: 0,
            interval: Duration::from_millis(33),
            last: None,
        })
    }

    pub fn with_interval(mut self, interval: Duration) -> Self {
        self.interval = interval;
        self
    }
}

impl FrameSource for LocalFrameSource {
    fn grab(&mut self) -> anyhow::Result<Option<Frame>> {
        if let Some(t) = self.last {
            let elapsed = t.elapsed();
            if elapsed < self.interval {
                std::thread::sleep(self.interval - elapsed);
            }
        }
        let path = &self.files[self.next % self.files.len()];
        self.next += 1;
        let img = image::open(path)
            .with_context(|| format!("读取图像 {}", path.display()))?
            .to_luma8();
        let (w, h) = img.dimensions();
        let t_host = Instant::now();
        let seq = self.seq;
        self.seq += 1;
        self.last = Some(t_host);
        Ok(Some(Frame {
            seq,
            t_host,
            gray: img.into_raw(),
            w,
            h,
            // 本地回放没有深度（PNG 里只有灰度）
            depth: None,
            depth_w: 0,
            depth_h: 0,
            // 本地回放只读 PNG 灰度（彩色叠加需要相机流；回放时预览不叠加）
            color: None,
        }))
    }

    fn describe(&self) -> String {
        format!("本地源（{} 个文件，循环）", self.files.len())
    }

    fn frame_interval(&self) -> Duration {
        self.interval
    }
}

/// 按配置打开取帧源。
pub fn open_source(cfg: &crate::config::VisionCameraConfig) -> anyhow::Result<Box<dyn FrameSource>> {
    match cfg.source.as_str() {
        "network" => {
            ensure!(!cfg.addr.trim().is_empty(), "vision.camera.addr 未设置（形如 192.168.1.10:9000）");
            Ok(Box::new(NetworkFrameSource::new(cfg.addr.trim())))
        }
        "local" | "file" => {
            ensure!(!cfg.device.trim().is_empty(), "vision.camera.device 未设置（图像文件或目录）");
            Ok(Box::new(LocalFrameSource::new(cfg.device.trim())?))
        }
        // Orbbec Gemini 305：分辨率/帧率由配置钉死，
        // 内参（`vision.camera.intrinsics`）必须与这里的宽高一致，否则 PnP 会静默偏。
        // 深度流由 `vision.camera.depth.stream` 单独控制（默认 true = 与旧版一致地开流；
        // 是否**应用**深度看 `depth.enable`）。
        "orbbec" | "orbbec305" => Ok(Box::new(super::orbbec::OrbbecFrameSource::new(
            cfg.width,
            cfg.height,
            cfg.fps,
            cfg.depth.stream,
            cfg.depth.stream_width,
            cfg.depth.stream_height,
        )?)),
        other => bail!(
            "不支持的 vision.camera.source: {other}（支持 network / local / orbbec）"
        ),
    }
}

// ==========================================================================
// 观测槽：视觉线程 → 主线程
// ==========================================================================

/// 一次成功的视觉观测。
#[derive(Clone)]
pub struct Obs {
    /// 视觉线程的观测序号（与 `Frame.seq` 不是一回事：**只有成功检出的帧**才 +1，缺帧/失败不占号）。
    pub seq: u64,
    /// **曝光时刻**（已扣掉 `latency_const_ms` 的常数），同一进程内可比。
    pub t_vis: Instant,
    /// **工作基准平面（标定板）**在手内相机系下的位姿（mm）。
    /// 命名：`p` = 工作基准平面（标定板），`t` = 真正的目标点（位姿 `T_ci_t`）；
    /// 两者不要混用——`t_ci_p` 里是板，不是目标。
    pub t_ci_p: Iso,
    /// 参与 PnP 的角点数（质量信号：越多越稳）。
    pub n_points: usize,
    /// 重投影 RMS（像素），质量信号。
    pub rms_px: f64,
}

/// 单写单读观测槽。
///
/// **8ms 帧里绝不能阻塞**：所以主线程用 [`ObsSlot::try_take`]（`try_lock`），
/// 抢不到就当"这一帧没有新观测"，用上一条继续（滚动拟合本来就吃延迟）。
/// 视觉线程写同样 `try_lock`，写不进去就丢一帧——宁可丢，也不要让 125Hz 的主循环等 30Hz 的视觉。
#[derive(Clone, Default)]
pub struct ObsSlot {
    inner: Arc<Mutex<Option<Obs>>>,
}

impl ObsSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// 视觉线程调用：非阻塞写入（覆盖旧观测）。
    pub fn try_put(&self, obs: Obs) -> bool {
        match self.inner.try_lock() {
            Ok(mut g) => {
                *g = Some(obs);
                true
            }
            Err(_) => false,
        }
    }

    /// 主线程调用：非阻塞取走。
    pub fn try_take(&self) -> Option<Obs> {
        match self.inner.try_lock() {
            Ok(mut g) => g.take(),
            Err(_) => None,
        }
    }

    /// 只读窥视（阻塞版，调试/收尾用；**不要放进伺服循环**）。
    pub fn peek_blocking(&self) -> Option<Obs> {
        self.inner.lock().ok().and_then(|g| g.clone())
    }
}

/// 视觉线程句柄：`Drop` 时置停止位并 join。
pub struct VisionThread {
    pub slot: ObsSlot,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl VisionThread {
    /// 起一个"取帧 → 检测 → PnP"的常驻线程。
    ///
    /// `on_stat` 每帧回调一次（已经成功/失败的计数），用于日志节流，可为 `None`。
    pub fn spawn(
        // `source` 是**共享源**（`Arc<Mutex<Option<Box>>>`）：
        // 视觉线程每帧锁一下取帧、取完放锁，预览线程和命令都能在同一把锁上 `grab`——
        // 这样 `r <n>` / `4.2 录制` / `4.2 跟随` 执行期间预览也不会冻结。
        source: std::sync::Arc<std::sync::Mutex<Option<Box<dyn FrameSource>>>>,
        cfg: crate::config::AppConfig,
        mut on_stat: Option<Box<dyn FnMut(&VisionStat) + Send>>,
    ) -> Self {
        let slot = ObsSlot::new();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop2 = stop.clone();
        let slot2 = slot.clone();
        let interval = source
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| s.frame_interval()))
            .unwrap_or(Duration::from_millis(33));

        let handle = std::thread::spawn(move || {
            let mut stat = VisionStat::default();
            let mut seq = 0u64;
            let mut consecutive_err = 0u32;
            while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                let t0 = Instant::now();
                // 每帧锁一下取帧、取完放锁（共享源）。
                let frame = {
                    let mut g = match source.lock() {
                        Ok(g) => g,
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                    };
                    let Some(s) = g.as_mut() else {
                        drop(g);
                        std::thread::sleep(Duration::from_millis(20));
                        continue;
                    };
                    s.grab()
                };
                let frame = match frame {
                    Ok(Some(f)) => f,
                    Ok(None) => {
                        std::thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(e) => {
                        consecutive_err += 1;
                        stat.errors += 1;
                        if consecutive_err <= 3 || consecutive_err % 50 == 0 {
                            eprintln!("[vision] 取帧失败（连续 {consecutive_err} 次）: {e:#}");
                        }
                        std::thread::sleep(Duration::from_millis(200));
                        continue;
                    }
                };
                consecutive_err = 0;
                stat.frames += 1;

                // 每帧独立 PnP，不做"翻支帧过滤 / 连续 N 帧换锚点"：
                // 基于 `last_t_ci_p` 的 50mm 过滤只会在"板真的被移动"时把前几帧丢掉；
                // 检测层稳定后（静止 30 帧极差 0.30mm）翻支帧已不出现，过滤没有收益。
                match super::detect::detect_and_solve(&frame, &cfg) {
                    Ok(Some((t_ci_p, n_points, rms_px))) => {
                        stat.hits += 1;
                        stat.last_rms_px = rms_px;
                        stat.last_points = n_points;
                        let t_vis = frame
                            .t_host
                            .checked_sub(Duration::from_millis(
                                cfg.vision.camera.latency_const_ms.max(0),
                            ))
                            .unwrap_or(frame.t_host);
                        let obs = Obs {
                            seq,
                            t_vis,
                            t_ci_p,
                            n_points,
                            rms_px,
                        };
                        seq += 1;
                        if !slot2.try_put(obs) {
                            stat.dropped_by_consumer += 1;
                        }
                    }
                    Ok(None) => {
                        stat.misses += 1;
                    }
                    Err(e) => {
                        stat.errors += 1;
                        if stat.errors <= 3 {
                            eprintln!("[vision] 检测/求解失败: {e:#}");
                        }
                    }
                }

                if let Some(cb) = on_stat.as_mut() {
                    cb(&stat);
                }
                // 节拍：留出 1ms 余量，避免和主循环抢 CPU 抢得太难看成"卡顿"。
                let elapsed = t0.elapsed();
                if elapsed + Duration::from_millis(1) < interval {
                    std::thread::sleep(interval - elapsed - Duration::from_millis(1));
                }
            }
        });

        Self {
            slot,
            stop,
            handle: Some(handle),
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for VisionThread {
    fn drop(&mut self) {
        self.stop();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// 视觉线程统计（日志节流用）。
#[derive(Default, Clone, Copy)]
pub struct VisionStat {
    pub frames: u64,
    pub hits: u64,
    pub misses: u64,
    pub errors: u64,
    /// 消费端（主循环）没及时取走的次数——不是错，但太大说明主循环太慢。
    pub dropped_by_consumer: u64,
    /// 检测成功但被判"翻支"而丢弃的帧数。当前检测链不再做翻支过滤，所以恒为 0；
    /// 字段保留在统计结构里（日志格式稳定、将来若恢复过滤直接可用）。
    /// 与 `misses` 区分：那不是"没检出"，是"检出了但明显是另一支"。
    pub rejected_flip: u64,
    pub last_points: usize,
    pub last_rms_px: f64,
}

impl VisionStat {
    pub fn hit_rate(&self) -> f64 {
        if self.frames == 0 {
            0.0
        } else {
            self.hits as f64 / self.frames as f64
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "帧 {} / 命中 {} / 未检出 {} / 翻支丢弃 {} / 错误 {} / 未取走 {} / 命中率 {:.1}% / 角点 {} / RMS {:.2}px",
            self.frames,
            self.hits,
            self.misses,
            self.rejected_flip,
            self.errors,
            self.dropped_by_consumer,
            self.hit_rate() * 100.0,
            self.last_points,
            self.last_rms_px
        )
    }
}
