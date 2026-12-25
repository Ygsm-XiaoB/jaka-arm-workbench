//! 实时预览：把相机画面用 MJPEG 推给浏览器。
//!
//! # 为什么不用 OrbbecViewer
//!
//! Viewer 是独立进程，相机在 Windows 上被 UVC 独占：我们的程序一开流它就连不上；
//! SDK 也没有"外部帧输入"的接口（`RecordPlayback` 只能回放 SDK 自己录的文件）。
//! 所以预览做在自己的进程里。
//!
//! # 三条硬约束
//!
//! 1. **不能拖慢取帧**：`grab` 里只做一次 `Vec` 拷贝（`try_lock` 拿不到就丢这一帧），
//!    降采样 / JPEG 编码 / socket 写全在预览线程里。
//! 2. **预览挂了不影响主流程**：端口绑定失败只打印一行，取帧照常。
//! 3. **不参与任何控制逻辑**：它只读帧、不写帧，也不回传时间戳。
//!
//! 用法：`vision.exe` 启动后浏览器打开 `http://127.0.0.1:8080`。

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::frame::{Frame, FrameSource};

/// 是否有人正连着预览——决定取帧侧要不要复制彩色副本（RGB 3MB/帧）。
///
/// 用全局标志而不是参数传下去：`open_source` 那条路上拿不到预览槽，而 orbbec 在解码
/// 那一瞬间需要这个答案。**只有 HTTP 连接建立时置 true、断开时复位**，所以没人看预览时
/// 彩色副本一次都不会生成，取帧耗时与引入彩色之前完全一致。
static WANT_COLOR: AtomicBool = AtomicBool::new(false);

/// 取帧侧问：现在需要彩色副本吗？（叠加与彩色预览都建立在它之上）
pub(crate) fn wants_color() -> bool {
    WANT_COLOR.load(Ordering::Relaxed)
}

/// 进入 `serve` 时置位、离开时复位（RAII，任何返回路径都能清掉）。
struct ColorWantGuard;

impl ColorWantGuard {
    fn new() -> Self {
        WANT_COLOR.store(true, Ordering::Relaxed);
        Self
    }
}

impl Drop for ColorWantGuard {
    fn drop(&mut self) {
        WANT_COLOR.store(false, Ordering::Relaxed);
    }
}

/// 最新一帧的灰度副本（预览线程取它编码），有彩色时连彩色一起存。
struct Lite {
    seq: u64,
    w: usize,
    h: usize,
    gray: Vec<u8>,
    /// RGB8；`None` = 这一帧没有彩色（没人看预览 / 回放源）。
    color: Option<Vec<u8>>,
}

/// 预览槽：取帧线程写、HTTP 线程读，单写单读。
#[derive(Clone)]
pub struct PreviewSlot {
    inner: Arc<Mutex<Option<Lite>>>,
    seq: Arc<AtomicU64>,
}

impl Default for PreviewSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewSlot {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
            seq: Arc::new(AtomicU64::new(0)),
        }
    }

    fn put(&self, f: &Frame) {
        // 拿不到锁就丢这一帧：绝不让预览阻塞取帧
        if let Ok(mut g) = self.inner.try_lock() {
            *g = Some(Lite {
                seq: self.seq.fetch_add(1, Ordering::Relaxed),
                w: f.w as usize,
                h: f.h as usize,
                gray: f.gray.clone(),
                // `f.color` 只有"有人看预览"时才被取帧侧填上，这里照抄即可（没有就 None）
                color: f.color.clone(),
            });
        }
    }

    /// 把任意取帧源包成"顺带更新预览"的源。
    pub fn wrap(&self, inner: Box<dyn FrameSource>) -> Box<dyn FrameSource> {
        Box::new(PreviewSource { inner, slot: self.clone() })
    }

    /// 起 HTTP 服务线程。端口占用时只告警，不影响其它功能。
    pub fn spawn_server(&self, port: u16) {
        let slot = self.clone();
        std::thread::spawn(move || {
            let addr = format!("127.0.0.1:{port}");
            let listener = match TcpListener::bind(&addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("[预览] 端口 {port} 绑定失败：{e}（预览不可用，不影响标定/控制）");
                    return;
                }
            };
            println!("[预览] 浏览器打开 http://{addr} 实时看相机画面（10fps 缩略图，不参与控制）");
            for s in listener.incoming() {
                if let Ok(s) = s {
                    let _ = serve(s, slot.clone());
                }
            }
        });
    }
}

struct PreviewSource {
    inner: Box<dyn FrameSource>,
    slot: PreviewSlot,
}

impl FrameSource for PreviewSource {
    fn grab(&mut self) -> anyhow::Result<Option<Frame>> {
        let f = self.inner.grab()?;
        if let Some(f) = f.as_ref() {
            self.slot.put(f);
        }
        Ok(f)
    }

    fn describe(&self) -> String {
        format!("{}（预览 :8080）", self.inner.describe())
    }

    fn frame_interval(&self) -> Duration {
        self.inner.frame_interval()
    }

    // 曝光控制要**透传**给真正的相机源。否则标定前的曝光搜索会拿到 trait 默认实现
    // （"该帧源不支持曝光控制"）而静默跳过——包装器只转发 grab 的话，实机也调不到相机。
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

/// 单连接服务：浏览器一个标签页就够用，第二个连接会排队。
fn serve(mut s: TcpStream, slot: PreviewSlot) -> std::io::Result<()> {
    // 有人连着才要彩色（断开即复位）。放在最前面，连同下面所有 return/break 一起生效。
    let _want = ColorWantGuard::new();
    let mut buf = [0u8; 2048];
    let _ = s.read(&mut buf); // 请求内容用不上，读掉即可
    s.write_all(
        b"HTTP/1.1 200 OK\r\n\
          Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\
          Cache-Control: no-store\r\n\
          Connection: close\r\n\r\n",
    )?;
    let mut last = u64::MAX;
    let mut sent_placeholder = false;
    loop {
        let next = snapshot(&slot, last);
        let Some((seq, w, h, gray, color)) = next else {
            // 没有新帧，分两种情况：
            // - 相机还没开流（比如停在菜单）→ 送一张占位图。不发任何数据的话，浏览器会一直等
            //   multipart 的第一段，等到超时就显示"无法访问"——这正是现场看到的现象；
            // - 只是这一拍帧号没变（相机 30fps、预览 10fps）→ 睡一会儿即可，不重发。
            if has_frame(&slot) {
                std::thread::sleep(Duration::from_millis(50));
            } else {
                if !sent_placeholder {
                    if !send_frame(&mut s, placeholder_jpeg())? {
                        break;
                    }
                    sent_placeholder = true;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            continue;
        };
        last = seq;
        sent_placeholder = false;
        // 有彩色就走彩色路径（底图彩色 + 叠加图元）；没有彩色就退回灰度路径，
        // 两条路径的降采样倍数、JPEG 质量、推送节奏都一致，只有内容不同。
        let colored = color.filter(|c| c.len() >= w * h * 3).map(|rgb| {
            let (nw, nh, mut small) = downsample_rgb(&rgb, w, h, 2);
            // 叠加层按 1/2 缩放到图上；没数据/过期时 draw_rgb 返回 false，画面就是纯彩色原图
            super::overlay::draw_rgb(&mut small, nw, nh, 0.5);
            let mut jpg = Vec::new();
            let ok = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 70)
                .encode(&small, nw as u32, nh as u32, image::ExtendedColorType::Rgb8)
                .is_ok();
            ok.then_some(jpg)
        });
        let jpg = match colored {
            Some(Some(j)) => j,
            _ => {
                let (nw, nh, small) = downsample(&gray, w, h, 2);
                let mut jpg = Vec::new();
                let mut enc =
                    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 70);
                if enc
                    .encode(&small, nw as u32, nh as u32, image::ExtendedColorType::L8)
                    .is_err()
                {
                    continue;
                }
                jpg
            }
        };
        if !send_frame(&mut s, &jpg)? {
            break;
        }
        // 10fps 足够看清目标在不在视野里，又不吃 CPU
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

fn send_frame(s: &mut TcpStream, jpg: &[u8]) -> std::io::Result<bool> {
    let head = format!(
        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
        jpg.len()
    );
    if s.write_all(head.as_bytes()).is_err()
        || s.write_all(jpg).is_err()
        || s.write_all(b"\r\n").is_err()
        || s.flush().is_err()
    {
        return Ok(false);
    }
    Ok(true)
}

/// 320×240 的灰色占位图（只编码一次）。
fn placeholder_jpeg() -> &'static [u8] {
    static PLACEHOLDER: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    PLACEHOLDER.get_or_init(|| {
        let img = image::GrayImage::from_pixel(320, 240, image::Luma([64u8]));
        let mut jpg = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 60);
        let _ = enc.encode(img.as_raw(), 320, 240, image::ExtendedColorType::L8);
        jpg
    })
}

/// 取一份待发送的快照；`None` = 没有新帧（槽里没帧，或 `seq` 与上一份相同）。
///
/// **先比 `seq` 再拷贝**：相机 30fps、预览 10fps，三分之二的轮次帧号没变，
/// 那些轮次原来会白拷灰度 + 彩色（1280×800 约 1MB + 3MB）。
fn snapshot(
    slot: &PreviewSlot,
    last: u64,
) -> Option<(u64, usize, usize, Vec<u8>, Option<Vec<u8>>)> {
    let g = slot.inner.lock().ok()?;
    let l = g.as_ref()?;
    if l.seq == last {
        return None;
    }
    Some((l.seq, l.w, l.h, l.gray.clone(), l.color.clone()))
}

/// 槽里有没有帧（只看有没有，不拷贝）。用来区分"还没开流"与"这一拍没变"。
fn has_frame(slot: &PreviewSlot) -> bool {
    slot.inner
        .lock()
        .map(|g| g.as_ref().is_some())
        .unwrap_or(false)
}

/// 每 `k×k` 取左上像素的降采样（比 Lanczos 快一个量级，预览够用）。
fn downsample(gray: &[u8], w: usize, h: usize, k: usize) -> (usize, usize, Vec<u8>) {
    let nw = (w / k).max(1);
    let nh = (h / k).max(1);
    let mut out = vec![0u8; nw * nh];
    for y in 0..nh {
        let src = y * k * w;
        for x in 0..nw {
            out[y * nw + x] = gray.get(src + x * k).copied().unwrap_or(0);
        }
    }
    (nw, nh, out)
}

/// 同上，RGB 三通道版（彩色预览用）。
fn downsample_rgb(rgb: &[u8], w: usize, h: usize, k: usize) -> (usize, usize, Vec<u8>) {
    let nw = (w / k).max(1);
    let nh = (h / k).max(1);
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        let src_row = y * k * w;
        for x in 0..nw {
            let si = (src_row + x * k) * 3;
            let di = (y * nw + x) * 3;
            for c in 0..3 {
                out[di + c] = rgb.get(si + c).copied().unwrap_or(0);
            }
        }
    }
    (nw, nh, out)
}
