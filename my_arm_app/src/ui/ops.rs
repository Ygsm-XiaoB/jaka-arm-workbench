//! 顶栏操作台：子进程管道 + 菜单解析 + 日志面板（期 1）。
//!
//! # 为什么是"起子进程"而不是"注入输入中枢"
//!
//! 附录 N §8.4 定了两条路：子进程管道（0 行生产改动）与同进程注入（+30 行）。
//! 期 1 走前者：`arm_view` 用 `Command` 起 `arm_app.exe`，双向管道读写。
//!
//! 必须注入 `MY_ARM_APP_INTERACTIVE=1`：管道下 `stdin.is_terminal()` 为假，
//! `4.1` 的"规划方式"菜单会被静默跳过、安全裁决直接返回重做（见
//! `planning::interactive::stdin_is_interactive` 的注释）。
//!
//! 还必须注入 `MY_ARM_APP_RUN_DIR`：过程数据与日志要落在同一个会话目录里
//! （附录 N §4.2）。后端不认这个变量时（旧 exe）只是少建一层目录，不影响运行。
//!
//! 另外注入 `MY_ARM_APP_RUN_DIR_PTR`（指向 `logs/.run_dir_ptr`）：里面写当前会话目录。
//! 「新建目录」改写这个文件就能让**正在跑的后端**换目录——环境变量在子进程里改不动。
//!
//! # 三条纪律
//!
//! 1. **日志只读不阻塞**：读线程把字节流切成行，经 channel 交给 UI；UI 侧限长 4000 行。
//! 2. **菜单只认"菜单块"**：只有 `=====` 行之后的 `key | 说明` 才算菜单项，避免把正文里
//!    的竖线误判成按钮。
//! 3. **后端退出要能看见**：`try_wait` 每 500 ms 看一次，退出后把状态与退出码打进日志。

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

use crate::public::utils::now_stamp;

/// 日志缓冲上限。超过后一次丢最旧的 1000 行（菜单与最近输出必须留着）。
const MAX_LINES: usize = 4000;
/// 一个菜单块的项数上限：超过说明不是菜单，直接放弃这一块。
const MAX_MENU_ITEMS: usize = 24;

/// 一个菜单块（标题 + `key → 说明`）。
#[derive(Clone, Debug)]
pub struct MenuBlock {
    pub title: String,
    pub items: Vec<(String, String)>,
}

/// 读线程交给 UI 的事件。
pub enum Ev {
    /// 一条完整行（已去掉行尾 `\r\n`）。
    Line(String, bool),
    /// 还没有换行的片段（例如 `请选择: `）。UI 侧按"覆盖式"显示。
    Partial(String, bool),
}

pub struct Backend {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    rx: Receiver<Ev>,
    tx: Sender<Ev>,
    /// 当前菜单（顶栏按钮的来源）。
    pub menu: Option<MenuBlock>,
    /// 正在累积、尚未提交的菜单块。
    pending_menu: Option<MenuBlock>,
    /// 后端刚打印的"选项列表"（`prompt::choice` / `pick` 的 `  1 | 描述` 行）。
    /// 与菜单块互斥：块内的是菜单，块外连续出现的是选项。
    pub choices: Vec<(String, String)>,
    pending_choices: Vec<(String, String)>,
    /// 已完成的输出行。
    pub lines: Vec<String>,
    /// 尚未换行的提示片段。
    pub partial: String,
    pub running: bool,
    pub exe: PathBuf,
    pub cwd: PathBuf,
    pub run_dir: PathBuf,
    /// 会话目录指针文件（`<cwd>/logs/.run_dir_ptr`）：后端每次采集前重读，用来热切换目录。
    pub run_dir_ptr: PathBuf,
    /// 合并日志的路径：`<run>/log_<YYYYMMDD_HHMMSS>.log`（命名沿用 `run_arm_app_logged.py`）。
    /// 后端输出、输入回显、仿真子进程输出都写这一份，按到达时刻（时间戳）顺序追加。
    pub log_path: PathBuf,
    pub auto_scroll: bool,
    last_check: Instant,
    /// 最近一次启动失败的原因（给 UI 显示）。
    pub last_error: Option<String>,
    /// 后端原始输出落盘（`<run>/backend_raw.log`），排查"菜单不出现"用。
    raw_log: Option<std::fs::File>,
    /// 前端屏幕上的完整日志（`<run>/frontend.log`）：后端行 + 前端/交互回显。
    ui_log: Option<std::fs::File>,
    /// 后端**没启动**时规划日志单独写的那一份（`<cwd>/logs/plan_<时间戳>.log`）。
    /// 后端一旦启动就关掉它，之后的规划日志并进 `ui_log`。
    plan_log: Option<std::fs::File>,
    /// 上面那份的路径（给 UI 显示"日志写在哪"）。
    pub plan_log_path: Option<PathBuf>,
    /// 落盘用的 `OUT>` 未换行片段（与 `run_arm_app_logged.py` 同语义：静默 50ms /
    /// 遇完整行 / 遇输入时冲掉）。
    log_partial: String,
    log_partial_at: Option<Instant>,
    /// 来自后端的完整行数（前端自己写的日志不算），用来判断"后端是否已有输出"。
    pub backend_lines: usize,
}

impl Backend {
    pub fn new() -> Self {
        let (tx, rx) = channel();
        let exe = default_exe();
        let cwd = default_cwd(&exe);
        let run_dir_ptr = cwd.join("logs").join(".run_dir_ptr");
        Self {
            child: None,
            stdin: None,
            rx,
            tx,
            menu: None,
            pending_menu: None,
            choices: Vec::new(),
            pending_choices: Vec::new(),
            lines: Vec::new(),
            partial: String::new(),
            running: false,
            exe,
            cwd,
            run_dir: PathBuf::new(),
            run_dir_ptr,
            log_path: PathBuf::new(),
            auto_scroll: true,
            last_check: Instant::now(),
            last_error: None,
    raw_log: None,
    ui_log: None,
            log_partial: String::new(),
            log_partial_at: None,
            plan_log: None,
            plan_log_path: None,
            backend_lines: 0,
        }
    }

    /// 启动后端。已在运行则直接返回。
    pub fn start(&mut self) -> anyhow::Result<()> {
        if self.running {
            return Ok(());
        }
        if !self.exe.is_file() {
            let msg = format!("[前端] 找不到后端：{}", self.exe.display());
            self.push_line(msg.clone());
            anyhow::bail!("{msg}");
        }
        self.run_dir = make_run_dir(&self.cwd, &self.exe, "前端启动的会话目录（附录 N §4.2）")?;
        // 指针文件先写成启动时的会话目录：后端每次采集前读它
        if let Some(parent) = self.run_dir_ptr.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&self.run_dir_ptr, self.run_dir.display().to_string());

        let mut cmd = Command::new(&self.exe);
        cmd.current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("MY_ARM_APP_INTERACTIVE", "1")
            .env("MY_ARM_APP_RUN_DIR", &self.run_dir)
            .env("MY_ARM_APP_RUN_DIR_PTR", &self.run_dir_ptr);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("[前端] 启动 {} 失败：{e}", self.exe.display());
                self.push_line(msg.clone());
                return Err(e.into());
            }
        };
        self.stdin = child.stdin.take();
        let out = child.stdout.take().expect("stdout 已 piped");
        let err = child.stderr.take().expect("stderr 已 piped");
        spawn_pump(out, self.tx.clone(), false);
        spawn_pump(err, self.tx.clone(), true);
        self.child = Some(child);

        self.running = true;
        self.backend_lines = 0;
        // 只写一份日志：命名沿用脚本 `log_<YYYYMMDD_HHMMSS>.log`；sim 子进程用 append 写同一文件
        let tsname = crate::public::utils::now_stamp();
        self.log_path = self.run_dir.join(format!("log_{tsname}.log"));
        self.raw_log = None;
        self.ui_log = std::fs::File::create(&self.log_path).ok();
        // 之前后端没起时单独写过规划日志：从这里起并进合并日志
        self.plan_log = None;
        // 与 `run_arm_app_logged.py` 一致的头部两行
        if let Some(f) = self.ui_log.as_mut() {
            let ts = log_stamp();
            let _ = writeln!(f, "[{ts}] # start exe={}", self.exe.display());
            let _ = writeln!(f, "[{ts}] # cwd={}", self.cwd.display());
            let _ = f.flush();
        }
        self.lines.clear();
        self.partial.clear();
        self.menu = None;
        self.pending_menu = None;
        self.choices.clear();
        self.pending_choices.clear();
        self.last_error = None;
        self.lines.push(format!(
            "[前端] 已启动 {}（cwd={}）",
            self.exe.display(),
            self.cwd.display()
        ));
        self.lines
            .push(format!("[前端] 会话目录 {}", self.run_dir.display()));
        Ok(())
    }

    /// 停止后端：关 stdin 让它自然退出，2 s 内没退就强杀。
    pub fn stop(&mut self) {
        self.stdin = None; // 关管道 = 后端读到 EOF
        if let Some(mut child) = self.child.take() {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        self.push_line_impl(format!("[前端] 后端已退出（{status}）"), false);
                        break;
                    }
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(50));
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        self.push_line_impl(
                            "[前端] 后端未在 2 s 内退出，已强制结束".to_string(),
                            false,
                        );
                        break;
                    }
                }
            }
        }
        self.running = false;
        self.menu = None;
        self.pending_menu = None;
    }

    /// 「新建目录」：在同一个后端进程里另起一个会话目录，此后的过程数据与日志都落进去。
    ///
    /// 做法是改写 `MY_ARM_APP_RUN_DIR_PTR` 指向的文本文件——后端的 `trace::begin` 每次采集前
    /// 重读它，所以不用重启后端（环境变量在子进程里改不动）。前端自己的合并日志也换到新目录。
    pub fn new_session(&mut self) -> anyhow::Result<PathBuf> {
        if !self.running {
            anyhow::bail!("后端未运行：新建目录只对正在跑的后端生效");
        }
        let dir = make_run_dir(
            &self.cwd,
            &self.exe,
            "前端「新建目录」创建的会话目录：此后的过程数据与日志写入这里",
        )?;
        if let Err(e) = std::fs::write(&self.run_dir_ptr, dir.display().to_string()) {
            anyhow::bail!("写会话目录指针失败（{}）：{e}", self.run_dir_ptr.display());
        }
        self.run_dir = dir.clone();
        // 合并日志换新文件：每个会话目录里各有一份，回看时不会两份日志交错
        let tsname = crate::public::utils::now_stamp();
        self.log_path = dir.join(format!("log_{tsname}.log"));
        self.raw_log = None;
        self.ui_log = std::fs::File::create(&self.log_path).ok();
        if let Some(f) = self.ui_log.as_mut() {
            let ts = log_stamp();
            let _ = writeln!(f, "[{ts}] # 新建会话目录（此后的数据与日志写入这里）");
            let _ = writeln!(f, "[{ts}] # cwd={}", self.cwd.display());
            let _ = f.flush();
        }
        self.push_line_impl(format!("[前端] 已新建会话目录 {}", dir.display()), false);
        Ok(dir)
    }

    /// 向后端 stdin 写一行。返回是否写成功。
    pub fn send(&mut self, line: &str) -> bool {
        // 发出这一行后，之前那组选项/菜单就不再是"当前在等的东西"。
        // 菜单块也必须作废：否则下一帧仍拿旧菜单判断 `Wait::MainMenu` / 「退回一级菜单」
        // （从一级菜单发出 4 后，后端的新菜单还没打印时会被误判成"已退回一级菜单"而中止），
        // 顶栏也会继续挂着上一级的按钮直到新菜单打出第一项。新菜单块打出时会重新填入。
        self.choices.clear();
        self.pending_choices.clear();
        self.menu = None;
        self.pending_menu = None;
        let Some(s) = self.stdin.as_mut() else {
            self.last_error = Some("后端未启动".to_string());
            return false;
        };
        let ok = s.write_all(line.as_bytes()).is_ok()
            && s.write_all(b"\n").is_ok()
            && s.flush().is_ok();
        if ok {
            // 回声行不清 `partial`：正在显示的提示（如"离线数据目录…:"）是后端 `print!`
            // 的未换行片段，用户按回车/点按钮发一行时不该把它抹掉——否则提示只在
            // "没发过东西"时可见（表现为要按几次回车提示才出现）。
            // 输入落盘（同 python wrapper）：`IN   输入`，空行记 `(空行)`
            self.flush_log_partial();
            let ts = log_stamp();
            let shown = if line.trim().is_empty() {
                "(空行)".to_string()
            } else {
                line.to_string()
            };
            if let Some(f) = self.ui_log.as_mut() {
                let _ = writeln!(f, "[{ts}] IN   {shown}");
                let _ = f.flush();
            }
            let keep_partial = self.partial.clone();
            self.push_line_impl(format!("[前端] > {line}"), false);
            self.partial = keep_partial;
        } else {
            self.last_error = Some("写入后端失败（管道已断开）".to_string());
        }
        ok
    }

    /// 前端自己的消息写进日志面板（启动失败、检测到已有实例等）。
    pub fn log(&mut self, text: impl Into<String>) {
        self.push_line_impl(text.into(), false);
    }

    /// 规划页签的日志落盘。
    ///
    /// - 后端在跑：并进**它那一份**日志（同一文件，按到达顺序追加，所以两个来源
    ///   天然按时间戳交错），行的前缀是 `PLAN`，与后端 `OUT` / 输入 `IN` 区分；
    /// - 后端没起：单独开一份 `<cwd>/logs/plan_<时间戳>.log`，惰性创建。
    ///
    /// 后端后来启动了，`start()` 会把单独那份收起来（之后都写合并日志）。
    pub fn append_plan_log(&mut self, lines: &[String]) {
        if lines.is_empty() {
            return;
        }
        if let Some(f) = self.ui_log.as_mut() {
            for l in lines {
                let _ = writeln!(f, "[{}] PLAN {l}", log_stamp());
            }
            let _ = f.flush();
            return;
        }
        if self.plan_log.is_none() {
            let dir = self.cwd.join("logs");
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("plan_{}.log", crate::public::utils::now_stamp()));
            self.plan_log = std::fs::File::create(&path).ok();
            self.plan_log_path = self.plan_log.as_ref().map(|_| path);
        }
        if let Some(f) = self.plan_log.as_mut() {
            for l in lines {
                let _ = writeln!(f, "[{}] PLAN {l}", log_stamp());
            }
            let _ = f.flush();
        }
    }

    /// 收事件、推进菜单、检测退出。UI 每帧调一次。
    pub fn poll(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                Ev::Line(text, is_err) => {
                    self.backend_lines += 1;
                    // stderr 只进日志，**不参与菜单解析**：`camera.rs` 的
                    // `[预览] 相机未就绪` 走 eprintln，会插在横幅与菜单项之间，
                    // 混进去就把整块菜单判成"非菜单行"而丢弃（真机复现过）。
                    self.push_line_impl(text, !is_err);
                }
                Ev::Partial(text, is_err) => {
                    self.partial = text;
                    if !is_err {
                        // 落盘：未换行片段先攒着（同 python wrapper 的 `OUT>`）
                        self.log_partial = self.partial.clone();
                        self.log_partial_at = Some(Instant::now());
                    }
                    // 提示出现 = 后面的选项组已经打印完了，固化给 UI
                    if !is_err && !self.pending_choices.is_empty() {
                        self.choices = std::mem::take(&mut self.pending_choices);
                    }
                    // 出现提示片段 = 菜单打印完了，可以提交
                    if !is_err
                        && self
                            .pending_menu
                            .as_ref()
                            .is_some_and(|m| !m.items.is_empty())
                    {
                        self.menu = self.pending_menu.take();
                    }
                }
            }
        }
        // `OUT>` 的 50ms 静默：提示不再变化才作为一条落盘，断词不碎成多行
        if !self.log_partial.is_empty()
            && self
                .log_partial_at
                .map(|t| t.elapsed() >= Duration::from_millis(50))
                .unwrap_or(false)
        {
            self.flush_log_partial();
        }
        if self.running && self.last_check.elapsed() >= Duration::from_millis(500) {
            self.last_check = Instant::now();
            let exited = match self.child.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => Some(status.to_string()),
                    _ => None,
                },
                None => None,
            };
            if let Some(status) = exited {
                self.running = false;
                self.stdin = None;
                self.push_line_impl(format!("[前端] 后端已退出（{status}）"), false);
            }
        }
    }

    fn push_line(&mut self, text: String) {
        // 默认按"后端 stdout"处理：参与菜单解析。前端自己的消息请用
        // `push_line_impl(_, false)`，否则会打断正在累积的菜单块。
        self.push_line_impl(text, true);
    }

    /// `as_menu` = 这行是否允许参与菜单解析（只有后端 **stdout** 才允许）。
    fn push_line_impl(&mut self, text: String, as_menu: bool) {
        self.partial.clear();
        self.flush_log_partial();
        // `[前端] …` 是前端自己的消息（非 arm_app 输出）：不写进两份终端日志
        //（`[前端] > x` 的回显由 `send()` 按 `IN   x` 落盘，同 python wrapper）
        if !text.starts_with("[前端]") {
            let ts = log_stamp();
            // 合并日志（唯一一份）：后端输出、输入回显、仿真输出都写这里
            if let Some(f) = self.ui_log.as_mut() {
                let _ = writeln!(f, "[{ts}] OUT  {text}");
                let _ = f.flush();
            }
        }
        if as_menu {
            // 菜单块内的行由 `feed_menu` 消费；块外的连续 `key | 说明` 是选项列表
            if !self.feed_menu(&text) {
                self.feed_choice(&text);
            }
        }
        if self.lines.len() >= MAX_LINES {
            self.lines.drain(..1000);
        }
        self.lines.push(text);
    }

    /// 把还没换行的片段作为一条 `OUT>` 落盘（同 `run_arm_app_logged.py::flush_partial`）。
    fn flush_log_partial(&mut self) {
        if self.log_partial.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.log_partial);
        self.log_partial_at = None;
        let ts = log_stamp();
        if let Some(f) = self.ui_log.as_mut() {
            let _ = writeln!(f, "[{ts}] OUT> {text}");
            let _ = f.flush();
        }
    }

    /// 菜单解析：只有 `=====` 开头的行才开启一个新块，块内的 `key | 说明` 才收。
    fn feed_menu(&mut self, line: &str) -> bool {
        let t = line.trim();
        if t.starts_with("===") {
            let title = t.trim_matches('=').trim().to_string();
            self.pending_menu = Some(MenuBlock {
                title,
                items: Vec::new(),
            });
            return true;
        }
        if self.pending_menu.is_none() {
            return false;
        }
        // 真实输出里横幅后、菜单项后都有空行；空行不能结束菜单块，
        // 否则 `=====` 之后第一行是空行，整块菜单被丢掉（真机实测踩到）。
        if t.is_empty() {
            return true;
        }

        // `Menu::print` 打印完横幅与各项就直接 `read_line_opt()` 阻塞，
        // **没有任何"菜单结束"提示行**（没有 `请选择:`）。所以不能等"下一个非菜单行"
        // 才提交——那样按钮永远不出现。这里每收到一项就实时同步给顶栏。
        let (pushed, empty) = {
            let Some(m) = self.pending_menu.as_mut() else {
                return true;
            };
            let mut pushed = false;
            if let Some((key, label)) = t.split_once('|') {
                let key = key.trim();
                let label = label.trim();
                if key_ok(key)
                    && !label.is_empty()
                    && label.chars().count() <= 80
                    && m.items.len() < MAX_MENU_ITEMS
                {
                    m.items.push((key.to_string(), label.to_string()));
                    pushed = true;
                }
            }
            (pushed, m.items.is_empty())
        };

        if pushed {
            self.menu = self.pending_menu.clone();
        } else if t.starts_with('[') {
            // 块内出现日志行（`[xx] …`）：块结束（还没收项的空块直接丢弃）
            if empty {
                self.pending_menu = None;
            } else {
                self.menu = self.pending_menu.take();
            }
        }
        // 其它非菜单行（`Menu::hint` 的说明文字，如 `来源优先级：…`、`⚠ …`）：
        // 忽略但**不结束块**、也不清 pending——hint 可以出现在第一个 item 之前或
        // item 之间；之前 items 为空时遇 hint 会把刚建的块清掉（3.2 无按钮就是这么来的）。
        true
    }

    /// 块外的选项行：`  1 | 描述`（`prompt::choice` / `pick` 的输出格式与菜单项相同）。
    /// 选项组必须连续，遇到别的文字就作废。
    fn feed_choice(&mut self, line: &str) {
        let t = line.trim();
        if t.is_empty() {
            return;
        }
        if let Some((key, label)) = t.split_once('|') {
            let key = key.trim();
            let label = label.trim();
            if key_ok(key)
                && !label.is_empty()
                && label.chars().count() <= 80
                && self.pending_choices.len() < MAX_MENU_ITEMS
            {
                self.pending_choices
                    .push((key.to_string(), label.to_string()));
                return;
            }
        }
        self.pending_choices.clear();
    }
}

/// 键的形状：1~3 个 ASCII 字母/数字/`+`/`-`（`1`、`10`、`r`、`q`、`b`）。
fn key_ok(key: &str) -> bool {
    !key.is_empty()
        && key.chars().count() <= 3
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-')
}

/// 日志时间戳：`HH:MM:SS.mmm`（本地），与 `_ai_handoff/tools/run_arm_app_logged.py` 的行格式一致。
pub(crate) fn log_stamp() -> String {
    let s = crate::public::utils::now_stamp(); // YYYYMMDD_HHMMSS
    let hms = if s.len() >= 15 {
        format!("{}:{}:{}", &s[9..11], &s[11..13], &s[13..15])
    } else {
        String::new()
    };
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_millis())
        .unwrap_or(0);
    format!("{hms}.{ms:03}")
}

impl Drop for Backend {
    /// 前端退出时把 `arm_app` 一起收掉：否则关掉窗口后终端还挂着。
    fn drop(&mut self) {
        self.stop();
    }
}

impl Default for Backend {
    fn default() -> Self {
        Self::new()
    }
}

/// 会话目录：`<cwd>/logs/run_<YYYYMMDD_HHMMSS>/`（附录 N §4.2）。
///
/// 同一秒内连点两次「新建目录」会撞名：撞了就顺延 `_2`、`_3`，保证两次会话的图不会混。
/// `note` 写进 `session.json`，用来区分"启动时建的"与"「新建目录」建的"。
fn make_run_dir(cwd: &Path, exe: &Path, note: &str) -> anyhow::Result<PathBuf> {
    let logs = cwd.join("logs");
    std::fs::create_dir_all(&logs)?;
    let stamp = now_stamp();
    let mut dir = logs.join(format!("run_{stamp}"));
    let mut k = 2;
    while dir.exists() {
        dir = logs.join(format!("run_{stamp}_{k}"));
        k += 1;
    }
    std::fs::create_dir_all(&dir)?;
    let meta = serde_json::json!({
        "started": now_stamp(),
        "exe": exe.display().to_string(),
        "cwd": cwd.display().to_string(),
        "note": note,
    });
    let _ = std::fs::write(
        dir.join("session.json"),
        serde_json::to_string_pretty(&meta)?,
    );
    Ok(dir)
}

/// 读线程：字节流 → 行 / 未完成片段。
fn spawn_pump(mut r: impl Read + Send + 'static, tx: Sender<Ev>, is_err: bool) {
    std::thread::spawn(move || {
        let mut buf = [0u8; 8192];
        let mut raw: Vec<u8> = Vec::new();
        loop {
            let n = match r.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(_) => break,
            };
            raw.extend_from_slice(&buf[..n]);
            while let Some(pos) = raw.iter().position(|&b| b == b'\n') {
                let mut line: Vec<u8> = raw.drain(..=pos).collect();
                line.pop();
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                let mut text = String::from_utf8_lossy(&line).to_string();
                if is_err {
                    text = format!("[err] {text}");
                }
                if tx.send(Ev::Line(text, is_err)).is_err() {
                    return;
                }
            }
            // 未完成片段：只有能整体解码成 UTF-8 才发（避免把半个汉字刷上去）
            if !raw.is_empty() {
                if let Ok(s) = std::str::from_utf8(&raw) {
                    let text = if is_err {
                        format!("[err] {s}")
                    } else {
                        s.to_string()
                    };
                    if tx.send(Ev::Partial(text, is_err)).is_err() {
                        return;
                    }
                }
            }
        }
    });
}

/// 默认后端 exe：与 `arm_view.exe` 同目录的 `arm_app.exe`（example 输出在同一目录）。
fn default_exe() -> PathBuf {
    if let Ok(p) = std::env::var("MY_ARM_APP_EXE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(mut p) = std::env::current_exe() {
        p.pop();
        let same = p.join("arm_app.exe");
        if same.is_file() {
            return same;
        }
        // 少数构建布局把 example 放在 examples/ 子目录
        let up = p.join("..").join("arm_app.exe");
        if up.is_file() {
            return up;
        }
        return same;
    }
    PathBuf::from("arm_app.exe")
}

/// 默认工作目录：从 exe 向上找含 `config.json` 的目录（最多 4 层）。
fn default_cwd(exe: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("MY_ARM_APP_CWD") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let mut cur = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    for _ in 0..4 {
        if cur.join("config.json").is_file() {
            return cur;
        }
        if !cur.pop() {
            break;
        }
    }
    std::env::current_dir().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 后端没起时，规划日志单独落一份（`logs/plan_<时间戳>.log`）。
    #[test]
    fn plan_log_has_its_own_file_without_backend() {
        let cwd = std::env::temp_dir().join(format!("armview_planlog_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cwd);
        std::fs::create_dir_all(&cwd).unwrap();
        let mut b = Backend::new();
        b.cwd = cwd.clone();
        b.append_plan_log(&[
            "[规划] 第一行".to_string(),
            "[规划] 第二行".to_string(),
        ]);
        let path = b.plan_log_path.clone().expect("应单独建一份");
        assert!(path.starts_with(cwd.join("logs")), "应落在 <cwd>/logs 下：{}", path.display());
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.lines().filter(|l| l.contains("] PLAN ")).count(),
            2,
            "两行都要落盘：{text}"
        );
        assert!(text.contains("[规划] 第二行"));
        let _ = std::fs::remove_dir_all(&cwd);
    }

    /// 菜单解析：正文里的竖线不能变成按钮；`=====` 之后的 `key | 说明` 才算。
    #[test]
    fn menu_block_is_parsed_only_after_banner() {
        let mut b = Backend::new();

        // 正文里形如 `域内点数 | 说明` 的行，不在菜单块内，不应被收
        b.push_line("域内点数 | 这是正文里的竖线".to_string());
        assert!(b.menu.is_none(), "正文竖线不应生成菜单");

        b.push_line("=================== JAKA 机械臂 上位机 ===================".to_string());
        b.push_line("  1 | 上电使能".to_string());
        b.push_line("  3 | 视觉伺服".to_string());
        b.push_line("  r | 复位".to_string());
        // 非菜单行（提示行）出现 = 菜单打印结束
        b.push_line("请选择: ".to_string());

        let m = b.menu.as_ref().expect("菜单应已提交");
        assert_eq!(m.title, "JAKA 机械臂 上位机");
        assert_eq!(
            m.items,
            vec![
                ("1".to_string(), "上电使能".to_string()),
                ("3".to_string(), "视觉伺服".to_string()),
                ("r".to_string(), "复位".to_string()),
            ]
        );
    }

    /// 新横幅要覆盖旧菜单，而不是把两轮菜单拼在一起。
    #[test]
    fn new_banner_replaces_previous_menu() {
        let mut b = Backend::new();
        b.push_line("=========== 一级 ===========".to_string());
        b.push_line("  1 | A".to_string());
        b.push_line("请选择: ".to_string());
        assert_eq!(b.menu.as_ref().unwrap().items.len(), 1);

        b.push_line("=========== 二级 ===========".to_string());
        b.push_line("  b | 返回".to_string());
        b.push_line("请选择: ".to_string());
        let m = b.menu.as_ref().unwrap();
        assert_eq!(m.title, "二级");
        assert_eq!(m.items, vec![("b".to_string(), "返回".to_string())]);
    }

    /// 真实输出格式：横幅后有空行、`1  |` 数字后两个空格、`10 |` 两位数字。
    /// 这条挡的是"现场菜单按钮一个都不出现"。
    #[test]
    fn real_menu_layout_with_blank_lines() {
        let mut b = Backend::new();
        b.push_line("[预览] 浏览器打开 http://127.0.0.1:8080 实时看相机画面".to_string());
        b.push_line("".to_string());
        b.push_line(
            "=================== JAKA 机械臂 上位机 ===================".to_string(),
        );
        b.push_line("".to_string());
        b.push_line("  1  | 上电使能".to_string());
        b.push_line("  2  | 基础标定".to_string());
        b.push_line("  10 | 去使能下电".to_string());
        b.push_line("  r  | 位姿复位（r = 默认位姿 / r <n> = poses[n]）".to_string());
        b.push_line("  q  | 程序退出".to_string());
        b.push_line("".to_string());
        b.push_line("[配置] 本条命令继续使用上次的配置".to_string());

        let m = b.menu.as_ref().expect("真机格式的菜单必须能解析");
        assert_eq!(m.title, "JAKA 机械臂 上位机");
        assert_eq!(m.items.len(), 5, "应收到 5 项，实际 {:?}", m.items);
        assert_eq!(m.items[2], ("10".to_string(), "去使能下电".to_string()));
        assert_eq!(m.items[3].0, "r");
        assert_eq!(m.items[4].0, "q");
    }

    /// 用真实的 `arm_app.exe` 跑一遍管道 → 解析，确认端到端能出菜单。
    ///
    /// `cargo test --features ui real_backend -- --ignored --nocapture`
    /// （默认忽略：它真的会起后端、尝试开相机、占 8080）
    #[test]
    #[ignore = "需要真实 arm_app.exe，手动跑"]
    fn real_backend_prints_menu() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut b = Backend::new();
        b.exe = root.join("target/release/examples/arm_app.exe");
        b.cwd = root.clone();
        b.start().expect("启动后端");
        let t0 = std::time::Instant::now();
        let deadline = t0 + Duration::from_secs(20);
        while std::time::Instant::now() < deadline && b.menu.is_none() {
            b.poll();
            std::thread::sleep(Duration::from_millis(100));
        }
        let elapsed = t0.elapsed();
        let menu = b.menu.clone();
        let lines = b.lines.len();
        b.stop();
        println!(
            "首个菜单耗时 {elapsed:?}，已收 {lines} 行，backend_lines={}",
            b.backend_lines
        );
        let m = menu.expect("应解析出菜单");
        assert!(m.items.len() >= 10, "菜单项应 ≥10，实际 {}", m.items.len());
        println!("解析到 {} 项：{:?}", m.items.len(), m.items.first());
    }

    /// `prompt::choice` 打印的选项列表在菜单块外，应被收成"可选按钮"。
    #[test]
    fn choice_list_is_collected_outside_menu_block() {
        let mut b = Backend::new();
        b.push_line("".to_string());
        b.push_line("[选择] 请选择执行方案".to_string());
        b.push_line("  1 | 关节空间".to_string());
        b.push_line("  2 | 笛卡尔空间".to_string());
        b.push_line("  3 | 分段执行".to_string());
        // 真实路径在 `poll` 收到 `Ev::Partial` 时做这一步
        b.choices = std::mem::take(&mut b.pending_choices);
        assert_eq!(b.choices.len(), 3);
        assert_eq!(b.choices[0], ("1".to_string(), "关节空间".to_string()));
        assert_eq!(b.choices[2].0, "3");
    }

    /// 菜单块里的项不能串进选项列表（否则交互条会把一级菜单当选项按钮）。
    #[test]
    fn menu_items_do_not_leak_into_choices() {
        let mut b = Backend::new();
        b.push_line("=========== 菜单 ===========".to_string());
        b.push_line("  1 | A".to_string());
        b.push_line("  2 | B".to_string());
        assert!(b.pending_choices.is_empty(), "菜单项不应进选项组");
        assert_eq!(b.menu.as_ref().map(|m| m.items.len()), Some(2));
    }

    /// 选项组必须连续：中间插一行别的文字就作废（避免把旧选项当成当前问题）。
    #[test]
    fn choice_group_is_reset_by_other_text() {
        let mut b = Backend::new();
        b.push_line("  1 | 关节空间".to_string());
        b.push_line("  2 | 笛卡尔空间".to_string());
        assert_eq!(b.pending_choices.len(), 2);
        b.push_line("[主线程] 开始执行…".to_string());
        assert!(b.pending_choices.is_empty());
    }

    /// `Menu::hint` 出现在第一个 item 之前 / item 之间，不能把菜单块清掉或结束。
    #[test]
    fn hint_lines_do_not_drop_menu_items() {
        let mut b = Backend::new();
        b.push_line("=================== 3.2 工作面识别（面从哪来） ===================".to_string());
        b.push_line("来源优先级：**CAD > 视觉深度**（同一工件不要混用）".to_string());
        b.push_line("  1 | CAD：`.nurbs.json`（NURBS）或 `.stl`".to_string());
        b.push_line("  2 | 视觉深度：**相机实时深度**".to_string());
        b.push_line("⚠ 板区排除按「板仍在 2.4 建系位置」算".to_string());
        b.push_line("  3 | 基准面：无数据时兜底".to_string());
        let m = b.menu.as_ref().expect("menu");
        assert_eq!(m.items.len(), 3, "hint 行丢了菜单项：{:?}", m.items);
    }

    /// 发一行后旧菜单块作废：流程不会拿旧菜单误判，顶栏也不会继续挂上一级按钮。
    #[test]
    fn send_invalidates_previous_menu() {
        let mut b = Backend::new();
        b.push_line("=========== 轨迹制作 ===========".to_string());
        b.push_line("  3 | 工序文件".to_string());
        assert_eq!(b.menu.as_ref().map(|m| m.title.as_str()), Some("轨迹制作"));
        assert!(!b.send("3"), "没有后端 stdin 时发送失败");
        assert!(b.menu.is_none(), "发送后旧菜单块必须失效");
        assert!(b.pending_menu.is_none());
    }
}
