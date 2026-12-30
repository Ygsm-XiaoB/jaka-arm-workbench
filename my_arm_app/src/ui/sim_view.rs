//! 页签「仿真」：轨迹 / 记录回放（附录 N §6，期 3）。
//!
//! # 分工
//!
//! 3D 场景在**外部 Bullet 窗口**（`sim_preview.exe`）里，本页签是它的遥控器：
//!
//! - 工具栏选轨迹 / 记录文件 → 启动子进程；
//! - 播放器把 `pause / play / next / prev / seek / rate` 写进子进程 stdin；
//! - 状态从子进程 **stdout** 解析（窗口标题在别的进程里读不到，日志是唯一可靠回传）。
//!
//! # 为什么不用 `5 仿真预览`
//!
//! 那条路径在 arm_app 进程里跑，必须 `terminal_control = false`——全进程唯一读 stdin
//! 的是 `public::input::input_hub`，再起一个 stdin 线程会和它抢行。前端要控仿真，
//! 只能让仿真自己是一个进程（`examples/sim_preview.rs`）。

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};

use eframe::egui;

pub struct SimView {
    exe: PathBuf,
    cwd: PathBuf,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    rx: Option<Receiver<String>>,
    /// 仿真端原始输出（页签 B 不再单独占一块，显示在底部日志面板的右栏）。
    pub log: Vec<String>,
    /// 仿真日志落盘（`<run>/sim.log`，行首带时间戳）。
    log_file: Option<std::fs::File>,
    /// `log_file` 当前写的是哪一份合并日志：前端换会话目录后要跟着换文件。
    log_path: PathBuf,
    traj: String,
    record: String,
    frame: usize,
    total: usize,
    rate: f64,
    looping: bool,
    playing: bool,
    /// 拖动滑块前是否在播放：松手后自动 `play`，不用再点一遍。
    seek_resume: bool,
    /// 把 Bullet 窗口嵌进本窗口（Win32 `SetParent`），而不是让它独立悬浮。
    embed: bool,
    /// 本窗口 HWND（懒找）。
    hwnd: usize,
    /// 子弹进程的窗口 HWND（懒找）。
    bullet_hwnd: usize,
    embedded_once: bool,
    /// 首次定位后延迟"抖"一次窗口尺寸（w-1 → w），强制 bullet 重算 GL viewport。
    nudge_at: Option<std::time::Instant>,
    /// 上次写给子窗口的位置（x, y, w, h）：尺寸没变就不重复 `SetWindowPos`，
    /// 每帧都调会把 bullet 的鼠标捕获/重绘状态打断（实测几秒后转不动视角）。
    last_embed_pos: (i32, i32, i32, i32),
    deviation: Option<String>,
    error: Option<String>,
}

impl SimView {
    pub fn new(cwd: PathBuf) -> Self {
        let exe = find_exe(&cwd);
        Self {
            exe,
            cwd,
            child: None,
            stdin: None,
            rx: None,
            log: Vec::new(),
            log_file: None,
            log_path: PathBuf::new(),
            traj: String::new(),
            record: String::new(),
            frame: 0,
            total: 0,
            rate: 1.0,
            looping: false,
            playing: false,
            seek_resume: false,
            embed: true,
            hwnd: 0,
            bullet_hwnd: 0,
            embedded_once: false,
            nudge_at: None,
            last_embed_pos: (0, 0, 0, 0),
            deviation: None,
            error: None,
        }
    }

    fn start(&mut self) {
        self.stop();
        if !self.exe.exists() {
            self.error = Some(format!(
                "找不到 sim_preview.exe：{}\n先 `cargo build --example sim_preview --release`",
                self.exe.display()
            ));
            return;
        }
        let mut cmd = Command::new(&self.exe);
        if !self.traj.trim().is_empty() {
            cmd.args(["--traj", self.traj.trim()]);
        }
        if !self.record.trim().is_empty() {
            cmd.args(["--record", self.record.trim()]);
        }
        cmd.arg("--pause");
        if self.looping {
            cmd.arg("--loop");
        }
        cmd.current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // 不弹控制台黑窗：sim_preview 是 console 子系统，spawn 时默认会多出
            // 一个属于它的控制台窗口（用户看到的"左侧弹窗"）。stdout/stderr 走管道，
            // 不依赖控制台。
            cmd.creation_flags(0x0800_0000);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                self.stdin = child.stdin.take();
                if let Some(out) = child.stdout.take() {
                    let (tx, rx) = channel();
                    std::thread::spawn(move || {
                        for line in BufReader::new(out).lines() {
                            match line {
                                Ok(l) => {
                                    if tx.send(l).is_err() {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    });
                    self.rx = Some(rx);
                }
                self.log.clear();
                self.frame = 0;
                self.total = 0;
                self.playing = false;
                self.bullet_hwnd = 0;
                self.embedded_once = false;
                self.nudge_at = None;
                self.last_embed_pos = (0, 0, 0, 0);
                self.deviation = None;
                self.error = None;
                self.child = Some(child);
            }
            Err(e) => self.error = Some(format!("启动失败：{e}")),
        }
    }

    fn stop(&mut self) {
        self.unembed();
        self.stdin = None;
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        self.rx = None;
        self.playing = false;
        self.bullet_hwnd = 0;
        self.embedded_once = false;
        self.nudge_at = None;
        self.last_embed_pos = (0, 0, 0, 0);
    }

    /// 离开「仿真」页签时调用：仿真在跑就关掉（切回来再点启动）。
    pub fn stop_if_running(&mut self) {
        if self.child.is_some() {
            self.stop();
        }
    }

    fn write(&mut self, cmd: &str) {
        if let Some(f) = self.log_file.as_mut() {
            let _ = writeln!(f, "[{}] IN   {cmd}", crate::ui::ops::log_stamp());
            let _ = f.flush();
        }
        if let Some(s) = self.stdin.as_mut() {
            let _ = writeln!(s, "{cmd}");
            let _ = s.flush();
        }
    }

    fn poll(&mut self) {
        let mut got = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(l) = rx.try_recv() {
                got.push(l);
            }
        }
        for l in got {
            self.feed(&l);
        }
        // 进程退出（窗口关掉 / 崩了）
        if let Some(c) = &mut self.child {
            if matches!(c.try_wait(), Ok(Some(_))) {
                self.child = None;
                self.stdin = None;
                self.playing = false;
                self.log.push("[前端] 仿真进程已退出".to_string());
            }
        }
    }

    /// 从仿真端的一行 stdout 里更新状态。
    fn feed(&mut self, line: &str) {
        if let Some(f) = self.log_file.as_mut() {
            let _ = writeln!(f, "[{}] OUT  {line}", crate::ui::ops::log_stamp());
            let _ = f.flush();
        }
        self.log.push(line.to_string());
        if self.log.len() > 600 {
            self.log.drain(..200);
        }
        if let Some(rest) = line.strip_prefix("[回放] 共 ") {
            if let Some(n) = rest.split_whitespace().next().and_then(|v| v.parse().ok()) {
                self.total = n;
            }
        }
        if line.starts_with("[控制]") || line.starts_with("[回放]") {
            if let Some(n) = frame_after(line) {
                self.frame = n;
            }
        }
        // 与后端同步播放状态：seek/暂停都会让后端 `playing = false`，
        // 不同步的话按钮会停在"暂停"上，点它等于再发一次 `pause`（这就是
        // "必须点停止再播放"的根因）。
        if line.contains("暂停")
            || line.contains("跳到帧")
            || line.contains("前进")
            || line.contains("后退")
        {
            self.playing = false;
        }
        if line.contains("继续播放") {
            self.playing = true;
        }
        if let Some(i) = line.find("最大偏差 ") {
            let tail = &line[i + "最大偏差 ".len()..];
            let v: String = tail.chars().take_while(|c| *c != '、').collect();
            self.deviation = Some(v);
        }
        if line.contains("到底了") {
                self.playing = false;
                self.seek_resume = false;
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, log_path: &std::path::Path) {
        self.begin(log_path);
        let alive = self.child.is_some();
        self.toolbar(ui, alive);
        ui.separator();
        self.player(ui, alive);
        if let Some(d) = &self.deviation {
            ui.colored_label(
                egui::Color32::from_rgb(220, 160, 60),
                format!("计划 vs 实际 最大偏差：{d}"),
            );
        }
        if let Some(e) = &self.error {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
        }
        ui.separator();
        self.viewer_area(ui, alive);
    }

    /// 日志文件跟着前端会话目录走；收子进程输出、更新播放状态。
    fn begin(&mut self, log_path: &std::path::Path) {
        // 换会话目录（前端「新建目录」）后要重开文件，否则仿真日志还写在上一个目录里
        if self.log_file.is_none() || self.log_path.as_path() != log_path {
            self.log_path = log_path.to_path_buf();
            // 写 ops 那一份合并日志（append），与后端行按到达时刻交错
            self.log_file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(log_path)
                .ok();
        }
        self.poll();
    }

    fn toolbar(&mut self, ui: &mut egui::Ui, alive: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.label("轨迹");
            ui.add(
                egui::TextEdit::singleline(&mut self.traj)
                    .desired_width(230.0)
                    .hint_text("JSON/traj_planning.json"),
            );
            if crate::ui::pick_button(ui, "选择文件").clicked() {
                if let Some(p) = pick_json(&self.cwd, &self.traj) {
                    self.traj = p;
                }
            }
            ui.separator();
            ui.label("记录");
            ui.add(
                egui::TextEdit::singleline(&mut self.record)
                    .desired_width(230.0)
                    .hint_text("record_*.json（可空）"),
            );
            if crate::ui::pick_button(ui, "选择文件").clicked() {
                let dir = self.cwd.join("realtime_record");
                if let Some(p) = pick_json(&dir, &self.record) {
                    self.record = p;
                }
            }
            ui.separator();
            if alive {
                if ui.button("■ 停止仿真").clicked() {
                    self.stop();
                }
            } else if ui.button("▶ 启动仿真").clicked() {
                self.start();
            }
            if ui
                .checkbox(&mut self.embed, "嵌入")
                .on_hover_text("把 Bullet 窗口 SetParent 嵌进本窗口；取消则独立悬浮")
                .changed()
                && !self.embed
            {
                self.unembed();
            }
            if !alive {
                // 只有启动时能带 --loop，运行时改不了（scene.rs 没有 loop 命令）
                let _ = ui.checkbox(&mut self.looping, "循环");
            }
        });
    }

    /// 播放器（⏮ / ⏯ / ⏭ / 滑块 / 倍率）。
    fn player(&mut self, ui: &mut egui::Ui, alive: bool) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(alive, egui::Button::new("⏮"))
                .on_hover_text("seek 0")
                .clicked()
            {
                self.write("seek 0");
            }
            let play_label = if self.playing { "⏸" } else { "▶" };
            if ui.add_enabled(alive, egui::Button::new(play_label)).clicked() {
                if self.playing {
                    self.write("pause");
                } else {
                    self.write("play");
                }
                self.playing = !self.playing;
            }
            if ui
                .add_enabled(alive, egui::Button::new("⏭"))
                .on_hover_text("next 100")
                .clicked()
            {
                self.write("next 100");
            }
            ui.separator();
            let max = self.total.saturating_sub(1).max(1) as f64;
            let mut f = self.frame as f64;
            let resp = ui.add_enabled(
                alive,
                egui::Slider::new(&mut f, 0.0..=max).show_value(false),
            );
            if resp.drag_started() {
                self.seek_resume = self.playing;
            }
            if resp.changed() {
                let n = f as usize;
                if n != self.frame {
                    self.frame = n;
                    self.write(&format!("seek {n}"));
                }
            }
            if resp.drag_stopped() {
                // 拖之前是在播的，松手就继续播；原来暂停的保持暂停
                if self.seek_resume {
                    self.write("play");
                }
                self.seek_resume = false;
            }
            ui.monospace(format!("{} / {}", self.frame, self.total));
            ui.separator();
            ui.label("倍率");
            let r = ui.add_enabled(
                alive,
                egui::DragValue::new(&mut self.rate)
                    .speed(0.02)
                    .range(0.05..=4.0)
                    .fixed_decimals(2),
            );
            if r.changed() {
                self.write(&format!("rate {:.2}", self.rate));
            }
        });
    }

    /// 3D 区：嵌入模式下这里是一块"给 Bullet 窗口用的洞"——egui 不在这里画东西，
    /// 每帧把子弹窗口的位置同步到这个矩形上。日志已挪到底部面板右栏，
    /// 3D 区直接占满本页签剩余高度。
    fn viewer_area(&mut self, ui: &mut egui::Ui, alive: bool) {
        if !alive {
            ui.centered_and_justified(|ui| {
                ui.weak("3D 未启动：生成轨迹后会自动加载，也可点「▶ 启动 3D」");
            });
            return;
        }
        if !self.embed {
            ui.weak("3D 在独立窗口里显示（「嵌入」已取消），本区域不画内容");
        }
        let scene_h = ui.available_height().max(120.0);
        if self.embed {
            let (_, scene_rect) =
                ui.allocate_space(egui::vec2(ui.available_width(), scene_h));
            // 子窗口要贴到 panel 的边：`CentralPanel` 默认带 `menu_margin` 内边距，
            // 只覆盖内容区的话四周会露出一圈 egui 背景——看起来就是"左右下的框"。
            let mm = ui.spacing().menu_margin;
            let pad = egui::vec2(
                (mm.left as f32 + mm.right as f32) * 0.5,
                (mm.top as f32 + mm.bottom as f32) * 0.5,
            );
            self.embed_window(ui.ctx(), scene_rect.expand2(pad));
        }
    }

    /// 把子弹窗口嵌进本窗口，并每帧把它的位置同步到 `rect`。
    ///
    /// 不改渲染：bullet 仍在自己的 GL 上下文里画，只是成了本窗口的子窗口。
    /// "嵌入"= **无边框独立窗口 + 每帧吸附到 3D 区域的屏幕矩形**。
    ///
    /// 不再用 `SetParent`：GLFW 的窗口一旦变成子窗口，鼠标拖拽/旋转就失效
    /// （实测：独立悬浮窗正常；`SetParent` 后只剩滚轮能缩放，焦点/捕获都救不回来）。
    /// 视觉上仍是同一块画面，输入走顶层窗口自己的消息循环。
    fn embed_window(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        #[cfg(not(windows))]
        {
            let _ = (ctx, rect);
        }
        #[cfg(windows)]
        {
            if !self.embed || self.child.is_none() {
                return;
            }
            if self.hwnd == 0 {
                self.hwnd = find_window_by_pid(std::process::id());
            }
            if self.bullet_hwnd == 0 {
                if let Some(c) = self.child.as_ref() {
                    // 只认 GLFW 的渲染窗口（类名 GLFW 开头）。bullet 进程还有自带的
                    // 弹窗，`EnumWindows` 第一个不一定是主窗口——选错会把渲染窗口
                    // 当"其它窗口"隐藏（第一次启动窗口闪退、第二次才成功就是这个）。
                    let pid = c.id();
                    let all = find_windows_by_pid(pid);
                    self.bullet_hwnd = all
                        .iter()
                        .copied()
                        .find(|&h| {
                            // 实测（rsbullet 0.4.0 + bullet3）：渲染窗口类名是
                            // `DeviceWin32`（标题 `Bullet Physics ExampleBrowser using
                            // OpenGL3+ [btgl] Release build`），不是 GLFW 的窗口；
                            // GLFW 前缀只是给别的构建留的兼容。
                            let c = window_class(h);
                            c == "DeviceWin32" || c.starts_with("GLFW")
                        })
                        .unwrap_or(0);
                    if self.bullet_hwnd == 0 {
                        // 渲染窗口还没建出来：等下一帧，别拿弹窗充数
                        return;
                    }
                }
            }
            if self.hwnd == 0 || self.bullet_hwnd == 0 {
                return;
            }
            unsafe {
                if !self.embedded_once {
                    // 去标题栏 / 边框；TOOLWINDOW 让它不进任务栏与 Alt-Tab。
                    let style = win::GetWindowLongPtrW(self.bullet_hwnd, win::GWL_STYLE);
                    let style = (style & !(win::WS_CAPTION | win::WS_THICKFRAME))
                        | win::WS_POPUP
                        | win::WS_VISIBLE;
                    win::SetWindowLongPtrW(self.bullet_hwnd, win::GWL_STYLE, style);
                    let ex = win::GetWindowLongPtrW(self.bullet_hwnd, win::GWL_EXSTYLE)
                        | win::WS_EX_TOOLWINDOW;
                    win::SetWindowLongPtrW(self.bullet_hwnd, win::GWL_EXSTYLE, ex);
                    win::SetWindowPos(
                        self.bullet_hwnd,
                        0,
                        0,
                        0,
                        0,
                        0,
                        win::SWP_NOZORDER | win::SWP_NOACTIVATE | win::SWP_FRAMECHANGED,
                    );
                    // bullet 自带的弹窗（同进程的其它可见窗口）藏掉
                    let pid = self.child.as_ref().map(|c| c.id()).unwrap_or(0);
                    let others: Vec<usize> = find_windows_by_pid(pid)
                        .into_iter()
                        .filter(|&h| h != self.bullet_hwnd && window_class(h) != "PseudoConsoleWindow")
                        .collect();
                    for h in others {
                        win::ShowWindow(h, 0); // SW_HIDE
                    }
                    // owner 关系（不是父窗口）：bullet 窗口是 egui 窗口的 owned window，
                    // 永远显示在 owner 之上（egui 激活/重绘也不会盖住它 → 不再白屏），
                    // 同时仍是顶层窗口 → 鼠标/键盘输入正常（SetParent 的子窗口输入会失效）。
                    win::SetWindowLongPtrW(
                        self.bullet_hwnd,
                        win::GWLP_HWNDPARENT,
                        self.hwnd as isize,
                    );
                    self.embedded_once = true;
                }
                let ppp = ctx.pixels_per_point();
                let mut origin = win::Point::default();
                win::ClientToScreen(self.hwnd, &mut origin);
                // bullet 自带的 Gwen 面板（左 250px 的 Explorer、右 ~314px 的 Params、
                // 上 22px 菜单、下 120px 文本输出+状态栏）是窗口内 GL 渲染的，不是独立
                // HWND，ShowWindow 关不掉。这里把窗口做大一圈、再用 SetWindowRgn 裁到
                // 中间的 3D 视口：面板落在窗口区域之外 → 看不见也点不到。
                // 像素来自截图（2557×995）实测，DPI 感知已开，是物理像素。
                const PANEL_L: i32 = 252;
                const PANEL_R: i32 = 314;
                const PANEL_T: i32 = 22;
                const PANEL_B: i32 = 120;
                let vw = (rect.width() * ppp).round().max(16.0) as i32;
                let vh = (rect.height() * ppp).round().max(16.0) as i32;
                let x = origin.x + (rect.min.x * ppp).round() as i32 - PANEL_L;
                let y = origin.y + (rect.min.y * ppp).round() as i32 - PANEL_T;
                let w = vw + PANEL_L + PANEL_R;
                let h = vh + PANEL_T + PANEL_B;
                let pos = (x, y, w, h);
                if self.last_embed_pos != pos {
                    win::SetWindowPos(
                        self.bullet_hwnd,
                        0, // HWND_TOP
                        x,
                        y,
                        w,
                        h,
                        win::SWP_NOACTIVATE,
                    );
                    // 裁剪到 3D 视口；成功后 region 归系统所有，不用 DeleteObject
                    let hrgn = win::CreateRectRgn(
                        PANEL_L,
                        PANEL_T,
                        w - PANEL_R,
                        h - PANEL_B,
                    );
                    win::SetWindowRgn(self.bullet_hwnd, hrgn, 1);
                    self.last_embed_pos = pos;
                    // 首次定位后稍等再抖一次尺寸：实测"拖一下窗口大小就正常"，
                    // 说明 bullet 的 GL viewport 需要一次迟到的 resize 事件才会
                    // 跟上（刚建窗口就设尺寸时它还没准备好）。
                    self.nudge_at =
                        Some(std::time::Instant::now() + std::time::Duration::from_millis(700));
                } else if let Some(t) = self.nudge_at {
                    if std::time::Instant::now() >= t {
                        self.nudge_at = None;
                        // 先窄 1px 再回原尺寸，制造一次真实的 WM_SIZE
                        win::SetWindowPos(
                            self.bullet_hwnd,
                            0,
                            x,
                            y,
                            (w - 1).max(16),
                            h,
                            win::SWP_NOZORDER | win::SWP_NOACTIVATE,
                        );
                        win::SetWindowPos(
                            self.bullet_hwnd,
                            0,
                            x,
                            y,
                            w,
                            h,
                            win::SWP_NOZORDER | win::SWP_NOACTIVATE,
                        );
                    }
                }
            }
        }
    }

    /// 取消嵌入：还给一个独立窗口（样式也还原，否则没有标题栏就关不掉了）。
    fn unembed(&mut self) {
        #[cfg(windows)]
        {
            if self.embedded_once && self.bullet_hwnd != 0 {
                unsafe {
                    // 解除 owner 关系
                    win::SetWindowLongPtrW(self.bullet_hwnd, win::GWLP_HWNDPARENT, 0);
                    let style = win::GetWindowLongPtrW(self.bullet_hwnd, win::GWL_STYLE);
                    let style = (style & !win::WS_POPUP)
                        | win::WS_CAPTION
                        | win::WS_THICKFRAME
                        | win::WS_VISIBLE;
                    win::SetWindowLongPtrW(self.bullet_hwnd, win::GWL_STYLE, style);
                    let ex = win::GetWindowLongPtrW(self.bullet_hwnd, win::GWL_EXSTYLE)
                        & !win::WS_EX_TOOLWINDOW;
                    win::SetWindowLongPtrW(self.bullet_hwnd, win::GWL_EXSTYLE, ex);
                    win::SetWindowPos(
                        self.bullet_hwnd,
                        0,
                        0,
                        0,
                        0,
                        0,
                        win::SWP_NOMOVE
                            | win::SWP_NOSIZE
                            | win::SWP_NOZORDER
                            | win::SWP_FRAMECHANGED,
                    );
                }
            }
        }
        self.embedded_once = false;
        self.bullet_hwnd = 0;
        self.last_embed_pos = (0, 0, 0, 0);
    }
}

impl Drop for SimView {
    /// 前端关闭时把仿真子进程一起收掉（否则关掉窗口后 Bullet 窗口还挂着）。
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------- Win32：父子窗口嵌套 ----------------
//
// 为什么用 `SetParent` 而不是在 egui 里重画：`rsbullet_sys` 只导出了
// `b3CreateInProcessGraphicsServer*`，没有 `b3RenderScene` / `b3VRCommand`，
// 拿不到 bullet 的渲染命令；bullet 的 Gui 模式本身就是自建 Win32 + OpenGL 窗口。
// 所以"嵌入"只能是 OS 层的父子窗口嵌套，渲染仍由 bullet 自己完成。

#[cfg(windows)]
mod win {
    pub const GWL_STYLE: i32 = -16;
    pub const GWL_EXSTYLE: i32 = -20;
    pub const GWLP_HWNDPARENT: i32 = -8;
    pub const WS_VISIBLE: isize = 0x1000_0000;
    pub const WS_POPUP: isize = 0x8000_0000;
    pub const WS_CAPTION: isize = 0x00C0_0000;
    pub const WS_THICKFRAME: isize = 0x0004_0000;
    pub const WS_EX_TOOLWINDOW: isize = 0x0000_0080;
    pub const SWP_NOSIZE: u32 = 0x0001;
    pub const SWP_NOMOVE: u32 = 0x0002;
    pub const SWP_NOZORDER: u32 = 0x0004;
    pub const SWP_NOACTIVATE: u32 = 0x0010;
    pub const SWP_FRAMECHANGED: u32 = 0x0020;

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn GetWindowLongPtrW(hwnd: usize, index: i32) -> isize;
        pub fn SetWindowLongPtrW(hwnd: usize, index: i32, value: isize) -> isize;
        pub fn SetWindowPos(
            hwnd: usize,
            after: usize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        pub fn IsWindowVisible(hwnd: usize) -> i32;
        pub fn GetWindowThreadProcessId(hwnd: usize, pid: *mut u32) -> u32;
        pub fn EnumWindows(cb: extern "system" fn(usize, isize) -> i32, lparam: isize) -> i32;
        pub fn ClientToScreen(hwnd: usize, point: *mut Point) -> i32;
        pub fn ShowWindow(hwnd: usize, cmd: i32) -> i32;
        pub fn GetClassNameW(hwnd: usize, buf: *mut u16, len: i32) -> i32;
        pub fn SetWindowRgn(hwnd: usize, hrgn: isize, redraw: i32) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        pub fn CreateRectRgn(l: i32, t: i32, r: i32, b: i32) -> isize;
    }
}

/// 窗口类名（GLFW 的窗口是 `GLFW30` 之类；bullet 自带弹窗不是）。
#[cfg(windows)]
fn window_class(hwnd: usize) -> String {
    let mut buf = [0u16; 128];
    let n = unsafe { win::GetClassNameW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
    let n = n.max(0) as usize;
    String::from_utf16_lossy(&buf[..n])
}

/// 按进程 ID 找第一个可见顶层窗口（`scene.rs` 的 `maximize_own_window` 同款做法）。
#[cfg(windows)]
fn find_window_by_pid(pid: u32) -> usize {
    find_windows_by_pid(pid).into_iter().next().unwrap_or(0)
}

/// 列出某进程的所有可见顶层窗口（bullet 自带弹窗要按这个藏掉）。
#[cfg(windows)]
fn find_windows_by_pid(pid: u32) -> Vec<usize> {
    use std::sync::atomic::Ordering;
    static ALL_PID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static ALL: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    extern "system" fn pick_all(hwnd: usize, _: isize) -> i32 {
        use std::sync::atomic::Ordering;
        unsafe {
            let mut p: u32 = 0;
            win::GetWindowThreadProcessId(hwnd, &mut p);
            if p == ALL_PID.load(Ordering::SeqCst) && win::IsWindowVisible(hwnd) != 0 {
                if let Ok(mut g) = ALL.lock() {
                    g.push(hwnd);
                }
            }
        }
        1
    }
    if let Ok(mut g) = ALL.lock() {
        g.clear();
    }
    ALL_PID.store(pid, Ordering::SeqCst);
    unsafe {
        win::EnumWindows(pick_all, 0);
    }
    ALL.lock().map(|g| g.clone()).unwrap_or_default()
}

/// 找 `sim_preview.exe`。
///
/// `Cargo.toml` 的 `[[bin]]` 把它编到 `target/release/`；如果是从旧的
/// `examples/sim_preview` 升级上来的目录，`target/release/examples/` 下可能还有残留，
/// 一起认，免得用户手里只有旧产物时前端报"找不到"。
fn find_exe(cwd: &Path) -> PathBuf {
    let cands = [
        cwd.join("target/release/sim_preview.exe"),
        cwd.join("target/release/examples/sim_preview.exe"),
    ];
    for c in &cands {
        if c.exists() {
            return c.clone();
        }
    }
    if let Ok(e) = std::env::current_exe() {
        if let Some(d) = e.parent() {
            for name in ["sim_preview.exe", "examples/sim_preview.exe"] {
                let p = d.join(name);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    cands[0].clone()
}

fn pick_json(dir: &Path, current: &str) -> Option<String> {
    let mut dlg = rfd::FileDialog::new().add_filter("json", &["json"]);
    if dir.is_dir() {
        dlg = dlg.set_directory(dir);
    } else if let Some(p) = Path::new(current).parent().filter(|p| p.is_dir()) {
        dlg = dlg.set_directory(p);
    }
    dlg.pick_file().map(|p| p.display().to_string())
}

/// `[控制] 跳到帧 100` / `[控制] 前进 3 帧 → 8` / `[控制] 暂停 @ 帧 5` → 帧号。
fn frame_after(line: &str) -> Option<usize> {
    for pat in ["帧 ", "→ "] {
        if let Some(i) = line.find(pat) {
            let rest = &line[i + pat.len()..];
            let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !num.is_empty() {
                return num.parse().ok();
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_is_parsed_from_control_lines() {
        assert_eq!(frame_after("[控制] 暂停 @ 帧 5"), Some(5));
        assert_eq!(frame_after("[控制] 跳到帧 100（t=0.80s）"), Some(100));
        assert_eq!(frame_after("[控制] 前进 3 帧 → 8（t=0.06s）"), Some(8));
        assert_eq!(frame_after("[控制] 后退 2 帧 → 4"), Some(4));
        assert_eq!(frame_after("[控制] 倍率 1.5"), None);
    }

    #[test]
    fn total_is_parsed_from_header() {
        let mut v = SimView::new(std::env::current_dir().unwrap());
        v.feed("[回放] 共 2683 帧（21.46s，125Hz）");
        assert_eq!(v.total, 2683);
    }

    #[test]
    fn deviation_is_parsed() {
        let mut v = SimView::new(std::env::current_dir().unwrap());
        v.feed("[轨迹线] 计划 2679 段（4 段换色）、实际 1271 段、同序号最大偏差 1.23mm、均值 0.40mm（1272 对）");
        assert_eq!(v.deviation.as_deref(), Some("1.23mm"));
    }

    /// headless 渲染两帧：没启动子进程时播放器要能画出来且不 panic。
    #[test]
    fn ui_renders_without_panic() {
        let ctx = egui::Context::default();
        let mut v = SimView::new(std::env::current_dir().unwrap());
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.ui(ui, &std::env::temp_dir());
                });
            });
        }
    }

    /// 端到端：真的把 `sim_preview.exe` 拉起来，读总帧、发 `seek 100`、读回帧号。
    #[test]
    #[ignore = "会开 Bullet 窗口；需要 sim_preview.exe"]
    fn sim_process_answers_commands() {
        let cwd = std::env::current_dir().unwrap();
        let exe = find_exe(&cwd);
        if !exe.exists() || !cwd.join("JSON/traj_planning.json").exists() {
            println!("缺 sim_preview.exe 或 traj_planning.json，跳过");
            return;
        }
        let mut child = Command::new(&exe)
            .args(["--traj", "JSON/traj_planning.json", "--pause"])
            .current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = channel::<String>();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                if tx.send(l).is_err() {
                    break;
                }
            }
        });

        let mut total: Option<usize> = None;
        let mut got_seek = None;
        let mut flange_100 = None;
        let mut flange_1500 = None;
        let mut phase = 0u8;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(40);
        while std::time::Instant::now() < deadline {
            let Ok(l) = rx.recv_timeout(std::time::Duration::from_millis(500)) else {
                continue;
            };
            if let Some(rest) = l.strip_prefix("[回放] 共 ") {
                total = rest.split_whitespace().next().and_then(|v| v.parse().ok());
                let _ = writeln!(stdin, "seek 100");
                let _ = stdin.flush();
                phase = 1;
            }
            if l.contains("跳到帧") && phase == 1 {
                got_seek = frame_after(&l);
            }
            // 暂停状态下 seek 必须真的把模型挪过去（夹具坐标会随帧变）
            if let Some(f) = parse_flange(&l) {
                if phase == 1 && l.contains("帧 100 ") {
                    flange_100 = Some(f);
                    let _ = writeln!(stdin, "seek 1500");
                    let _ = stdin.flush();
                    phase = 2;
                } else if phase == 2 && l.contains("帧 1500 ") {
                    flange_1500 = Some(f);
                    break;
                }
            }
        }
        let _ = child.kill();
        let _ = child.wait();
        println!(
            "total={total:?} seek→{got_seek:?} 帧100={flange_100:?} 帧1500={flange_1500:?}"
        );
        assert!(total.is_some(), "没读到总帧");
        assert_eq!(got_seek, Some(100));
        let (a, b) = (flange_100.expect("没读到帧 100 的法兰"), flange_1500.expect("没读到帧 1500 的法兰"));
        assert!(
            (a.0 - b.0).abs() + (a.1 - b.1).abs() + (a.2 - b.2).abs() > 1.0,
            "两帧法兰几乎重合（{a:?} vs {b:?}）：暂停时 seek 没有真的挪动模型"
        );
    }

    /// `[控制] 帧 100 法兰 (798.5, 7.8, 7.0)mm` → (798.5, 7.8, 7.0)
    fn parse_flange(line: &str) -> Option<(f64, f64, f64)> {
        let s = line.split("法兰 (").nth(1)?.split(')').next()?;
        let v: Vec<f64> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() == 3 {
            Some((v[0], v[1], v[2]))
        } else {
            None
        }
    }

    /// 嵌入链第一环：能不能按子进程 PID 找到 Bullet 的窗口。
    #[test]
    #[ignore = "会开 Bullet 窗口"]
    fn bullet_window_can_be_found_by_pid() {
        let cwd = std::env::current_dir().unwrap();
        let exe = find_exe(&cwd);
        if !exe.exists() || !cwd.join("JSON/traj_planning.json").exists() {
            println!("缺 exe 或轨迹文件，跳过");
            return;
        }
        let mut child = std::process::Command::new(&exe)
            .args(["--traj", "JSON/traj_planning.json", "--pause"])
            .current_dir(&cwd)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut hwnd = 0usize;
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_millis(500));
            hwnd = find_window_by_pid(child.id());
            if hwnd != 0 {
                break;
            }
        }
        let parent = find_window_by_pid(std::process::id());
        let _ = child.kill();
        let _ = child.wait();
        println!("子弹窗口 HWND = {hwnd:#x}；本进程窗口 = {parent:#x}");
        assert!(hwnd != 0, "按 PID 没找到 Bullet 窗口");
    }

    /// 关闭前端时，`SimView` 的 Drop 必须把仿真子进程一起收掉。
    #[test]
    #[ignore = "会开 Bullet 窗口"]
    fn drop_kills_sim_child() {
        let cwd = std::env::current_dir().unwrap();
        let exe = find_exe(&cwd);
        if !exe.exists() || !cwd.join("JSON/traj_planning.json").exists() {
            println!("缺 exe 或轨迹文件，跳过");
            return;
        }
        let mut v = SimView::new(cwd.clone());
        v.traj = "JSON/traj_planning.json".to_string();
        v.embed = false; // 不嵌入，避免依赖测试进程的窗口
        v.start();
        let pid = v.child.as_ref().map(|c| c.id()).expect("没启动");
        std::thread::sleep(std::time::Duration::from_secs(3));
        drop(v);
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        println!("pid={pid} 残留检查: {text}");
        assert!(!text.contains(&pid.to_string()), "drop 后 sim_preview 还活着");
    }
}
