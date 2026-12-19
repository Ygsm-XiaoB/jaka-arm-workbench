//! 实时预览面板：作为客户端消费 `arm_app` 的 MJPEG 预览流（`:8080`）。
//!
//! # 为什么必须"真连 HTTP"
//!
//! `vision/preview.rs` 的彩色副本与叠加层由**连接建立**触发：`ColorWantGuard`
//! 在 `serve` 入口置 `WANT_COLOR`，取帧侧只有看到它才生成彩色帧（3 MB/帧）并调用
//! `overlay::draw_rgb` 画坐标系、工作面网格、圆孔。改读文件 / 共享内存都拿不到
//! 彩色与叠加层，只剩灰度原图——所以这里老老实实做 HTTP 客户端。
//!
//! # 与浏览器互斥是既定行为
//!
//! 预览服务是串行 `for s in listener.incoming() { serve(s) }`，同一时刻只服务一条
//! 连接（附录 N §5.4）。本面板开预览时浏览器打不开 `:8080`；面板的"停止预览"
//! 断开连接后浏览器即可访问。这是刻意的，不做多连接改造。
//!
//! # 线程模型
//!
//! 网络与解码全在后台线程（`run`），UI 只做两件事：`try_recv` 取最新帧、贴纹理。
//! 帧是"最新优先"——UI 卡一下只掉帧，不会积压。

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui;

pub const DEFAULT_PORT: u16 = 8080;

#[derive(Clone, Debug)]
pub enum State {
    Idle,
    Connecting,
    Live,
    Error(String),
}

enum Msg {
    State(State),
    Frame { w: usize, h: usize, rgb: Vec<u8> },
}

pub struct Preview {
    pub port: u16,
    stop: Arc<AtomicBool>,
    sock: Arc<Mutex<Option<TcpStream>>>,
    rx: Receiver<Msg>,
    tx: Sender<Msg>,
    state: State,
    frame: Option<(usize, usize, Vec<u8>)>,
    texture: Option<egui::TextureHandle>,
}

impl Preview {
    pub fn new(port: u16) -> Self {
        let (tx, rx) = channel();
        Self {
            port,
            stop: Arc::new(AtomicBool::new(false)),
            sock: Arc::new(Mutex::new(None)),
            rx,
            tx,
            state: State::Idle,
            frame: None,
            texture: None,
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self.state, State::Live | State::Connecting)
    }

    /// 开始预览（幂等：已在连/已连上就什么都不做）。
    pub fn start(&mut self) {
        if self.is_active() {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        self.state = State::Connecting;
        let tx = self.tx.clone();
        let stop = self.stop.clone();
        let sock = self.sock.clone();
        let port = self.port;
        std::thread::spawn(move || {
            let stop_err = stop.clone();
            if let Err(e) = run(port, tx.clone(), stop, sock) {
                // 用户点"停止"导致的中断不算错误
                if !stop_err.load(Ordering::SeqCst) {
                    let _ = tx.send(Msg::State(State::Error(format!("{e:#}"))));
                }
            }
        });
    }

    /// 停止预览并释放连接（浏览器随即可用）。
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(s) = self.sock.lock().ok().and_then(|mut g| g.take()) {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
        self.state = State::Idle;
        self.texture = None;
        self.frame = None;
    }

    /// 画预览：收消息 → 更新纹理 → 显示。
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::State(s) => self.state = s,
                Msg::Frame { w, h, rgb } => self.frame = Some((w, h, rgb)),
            }
        }
        if let Some((w, h, rgb)) = self.frame.take() {
            let img = egui::ColorImage::from_rgb([w, h], &rgb);
            if let Some(t) = self.texture.as_mut() {
                t.set(img, egui::TextureOptions::LINEAR);
            } else {
                self.texture = Some(ui.ctx().load_texture(
                    "preview",
                    img,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }

        if let State::Error(e) = &self.state {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
            ui.label("常见原因：后端未启动、8080 被浏览器占着（单连接串行）、相机未开流。");
        }

        if let Some(tex) = &self.texture {
            let size = tex.size_vec2();
            let avail = ui.available_width().max(64.0);
            let scale = (avail / size.x).min(1.0);
            let draw = size * scale;
            ui.add(egui::Image::new(egui::load::SizedTexture::new(
                tex.id(),
                draw,
            )));
        } else {
            let msg = match &self.state {
                State::Idle => "预览未启动（点左上「开始预览」）",
                State::Connecting => "正在连接 127.0.0.1:8080 …",
                State::Live => "已连上，等待第一帧…",
                State::Error(_) => "无法连接",
            };
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.weak(msg);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn tiny_jpeg() -> Vec<u8> {
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb([255, 0, 0]));
        let mut jpg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, 80)
            .encode(img.as_raw(), 2, 2, image::ExtendedColorType::Rgb8)
            .expect("编码测试 JPEG");
        jpg
    }

    /// 起一个最小的 MJPEG 服务，验证 `--frame` / `Content-Length` 的切帧与解码。
    ///
    /// 这条测试挡的是"现场才发现预览一直黑屏"——协议按行切就会错，必须按长度切。
    #[test]
    fn mjpeg_frames_are_parsed() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("绑定本地端口");
        let port = listener.local_addr().unwrap().port();
        let jpg = tiny_jpeg();

        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("接受连接");
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf); // 读掉 GET 请求
            s.write_all(
                b"HTTP/1.1 200 OK\r\n\
                  Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\
                  Cache-Control: no-store\r\n\r\n",
            )
            .expect("写 HTTP 头");
            for _ in 0..2 {
                let head = format!(
                    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                    jpg.len()
                );
                s.write_all(head.as_bytes()).expect("写段头");
                s.write_all(&jpg).expect("写 JPEG");
                s.write_all(b"\r\n").expect("写段尾");
            }
            s.flush().ok();
            std::thread::sleep(Duration::from_millis(300));
        });

        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let sock = Arc::new(Mutex::new(None));
        let stop_client = stop.clone();
        std::thread::spawn(move || {
            let _ = run(port, tx, stop_client, sock);
        });

        let mut frames = 0;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline && frames < 2 {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(Msg::Frame { w, h, rgb }) => {
                    assert_eq!((w, h), (2, 2), "帧尺寸应与 JPEG 一致");
                    assert_eq!(rgb.len(), 2 * 2 * 3, "RGB 每像素 3 字节");
                    frames += 1;
                }
                Ok(Msg::State(State::Error(e))) => panic!("不应出错：{e}"),
                _ => {}
            }
        }
        stop.store(true, Ordering::SeqCst);
        let _ = server.join();
        assert_eq!(frames, 2, "应收到 2 帧");
    }
}

/// 网络 + 解码线程。正常结束（用户停止）返回 `Ok(())`。
fn run(
    port: u16,
    tx: Sender<Msg>,
    stop: Arc<AtomicBool>,
    sock: Arc<Mutex<Option<TcpStream>>>,
) -> anyhow::Result<()> {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse()?;
    let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(800))
        .map_err(|e| anyhow::anyhow!("连不上 127.0.0.1:{port}：{e}"))?;
    let _ = stream.set_nodelay(true);
    if let Ok(mut g) = sock.lock() {
        *g = Some(stream.try_clone()?);
    }

    let mut w = stream.try_clone()?;
    w.write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")?;
    w.flush()?;

    let mut r = BufReader::new(stream);

    // HTTP 响应头：读到空行结束
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            anyhow::bail!("预览连接被关闭");
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    let _ = tx.send(Msg::State(State::Live));

    loop {
        if stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        // boundary 行：`--frame`
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            if stop.load(Ordering::SeqCst) {
                return Ok(());
            }
            anyhow::bail!("预览连接被关闭");
        }
        if !line.starts_with("--frame") {
            continue;
        }
        // 段头：Content-Type / Content-Length / 空行
        let mut len = 0usize;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 {
                anyhow::bail!("预览连接被关闭");
            }
            let h = h.trim_end_matches(['\r', '\n']);
            if h.is_empty() {
                break;
            }
            if let Some(v) = h.strip_prefix("Content-Length:") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
        if len == 0 || len > 16 * 1024 * 1024 {
            continue;
        }
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf)?;
        if let Ok(img) = image::load_from_memory(&buf) {
            let rgb = img.to_rgb8();
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            if tx
                .send(Msg::Frame {
                    w,
                    h,
                    rgb: rgb.into_raw(),
                })
                .is_err()
            {
                return Ok(());
            }
        }
    }
}
