//! 可视化前端外壳（`ui` feature，入口 `examples/arm_view.rs`）。
//!
//! 页签：视觉过程（期 2）/ 仿真（期 3）/ 规划（轨迹制作 + 3D）/ 分析（期 4）/
//! 实验（图像级实验环境，`sim_lab_view.rs`，**不开 Bullet 故与「仿真」不互斥**）/
//! 参数配置（`config.json` 的表格式编辑，右对齐）。
//!
//! 设计要点：
//! - 外壳是**独立进程**，生产崩溃/前端崩溃互不影响（附录 N §12 红线 4）；
//! - 前端只读文件与管道、不连控制器；业务文件里只有「规划」页签的工序文件编辑面板
//!   会在校验通过后原子写回用户选定的工序文件（`process_targets.json`），其余仍只读；
//! - 预览保持单连接、与浏览器互斥（附录 N §5.4）。

pub mod analysis_view;
pub mod config_hints;
pub mod config_view;
pub mod ops;
pub mod plan_edit;
pub mod plan_view;
pub mod scene3d;
pub mod sim_lab_view;
pub mod sim_view;
pub mod trace_view;
pub mod vision;

use std::sync::Arc;
use std::time::Duration;

use eframe::egui;

pub const TITLE: &str = "JAKA 工作台 · 可视化终端";

const LOG_FILTERS: &[&str] = &[
    "全部",
    "[深度]",
    "[面]",
    "[多视位]",
    "[识别]",
    "[实机]",
    "[分析]",
];

/// 日志面板一次最多渲染的行数（过滤后取尾部）。上限越大越卡，4000 行缓冲够用。
const LOG_SHOW: usize = 1200;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Vision,
    /// 仿真：轨迹 / 记录回放（Bullet 场景 + 播放器）。
    Sim,
    /// 规划：轨迹制作的四条入口 + 手动输入参数表 + 右侧 3D。
    Plan,
    Analysis,
    /// 实验：形状 / 视位参数台 + 点「生成」出一张深度图（不开 Bullet，与「仿真」不互斥）。
    SimLab,
    /// 参数配置：`config.json` 全部键的列表式编辑。
    Config,
}

pub struct ArmView {
    tab: Tab,
    ops: ops::Backend,
    preview: vision::Preview,
    cmd_input: String,
    log_filter: usize,
    font_note: String,
    /// 最近一次"选文件"的结果，供用户确认。
    picked: Option<String>,
    analysis: analysis_view::AnalysisView,
    sim: sim_view::SimView,
    sim_lab: sim_lab_view::SimLabView,
    plan: plan_view::PlanView,
    config: config_view::ConfigView,
    trace: trace_view::TraceView,
}

impl ArmView {
    pub fn new(font_note: String) -> Self {
        let ops = ops::Backend::new();
        // 记录目录跟工作目录走（与 `config.json` 的 `paths.realtime_record_dir` 一致）
        let record_dir = ops.cwd.join("realtime_record");
        let sim = sim_view::SimView::new(ops.cwd.clone());
        // 规划页签要自己起批处理子进程（同一份 arm_app.exe），所以把后端 exe 与工作目录一起给它
        let plan = plan_view::PlanView::new(ops.cwd.clone(), ops.exe.clone());
        let config = config_view::ConfigView::new(&ops.cwd);
        Self {
            tab: Tab::Vision,
            ops,
            preview: vision::Preview::new(vision::DEFAULT_PORT),
            cmd_input: String::new(),
            log_filter: 0,
            font_note,
            picked: None,
            analysis: analysis_view::AnalysisView::new(record_dir),
            sim,
            sim_lab: sim_lab_view::SimLabView::new(),
            plan,
            config,
            trace: trace_view::TraceView::new(),
        }
    }
}

impl eframe::App for ArmView {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ops.poll();
        // 仿真窗口只属于「仿真」页签：切走就关掉子进程（否则它留在屏幕上
        // 盖住别的页签）。回到该页签要再点「启动仿真」。
        if self.tab != Tab::Sim {
            self.sim.stop_if_running();
        }
        // 规划页签的 3D 同理：进页签自动挂上已有轨迹，切走关掉子进程
        if self.tab == Tab::Plan {
            self.plan.on_enter();
        } else {
            self.plan.on_leave();
        }
        self.top_bar(ctx);
        self.log_panel(ctx);
        self.central(ctx);
        // 预览 10 fps、日志随时可能来：100 ms 刷一次足够，又不用满帧空转。
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

impl ArmView {
    fn try_start_backend(&mut self) {
        // 8080 已有人在监听 = 已经有 arm_app 在跑（预览服务随启动拉起）。
        // **只警告、不阻止**：用户双击前端就是要前端能干活；阻止启动的代价比
        // "预览可能连的是旧进程"更大。真起两个时，后者的预览服务绑不上端口，
        // 但命令通道（stdin/stdout）仍是各管各的。
        let probe: std::net::SocketAddr = "127.0.0.1:8080".parse().expect("常量地址");
        if std::net::TcpStream::connect_timeout(&probe, Duration::from_millis(200)).is_ok() {
            self.ops.log(
                "[前端] 注意：127.0.0.1:8080 已有服务在监听（可能你已经在终端里跑着 arm_app）。\
                 前端仍会启动自己的后端；预览画面可能来自那个旧进程"
                    .to_string(),
            );
        }
        if let Err(e) = self.ops.start() {
            let msg = format!("[前端] 启动后端失败：{e:#}");
            self.ops.last_error = Some(msg.clone());
            self.ops.log(msg);
        }
    }

    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("ops").show(ctx, |ui| {
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.heading("JAKA 工作台");
                ui.separator();

                // 后端进程
                if self.ops.running {
                    if ui.button("停止后端").clicked() {
                        self.ops.stop();
                    }
                    // 忙期（实机执行中）后端不读菜单，只把读到的一行当"中止"。
                    // 发空行最安全：忙 → request_abort()；空闲 → 菜单 trim 后忽略。
                    let stop_btn = egui::Button::new(
                        egui::RichText::new("⛔ 停止执行")
                            .color(egui::Color32::WHITE)
                            .size(15.0),
                    )
                    .fill(egui::Color32::from_rgb(190, 45, 45));
                    if ui
                        .add(stop_btn)
                        .on_hover_text("执行中发 `abort` 即中止（忙期任何输入都算中止）；空闲时是无效命令，不会触发默认")
                        .clicked()
                    {
                        // 不发空行：`prompt::line` 会把空行当"取默认值"，
                        // 执行中/空闲时都可能意外执行默认分支。`abort` 是明确的无效命令，
                        // 忙期同样走 `request_abort()`（input_hub 不认内容，只认"读到了一行"）。
                        self.ops.send("abort");
                        self.ops.log("[前端] 已发送 abort（忙期输入=中止；空闲时是无效命令）".to_string());
                    }
                    ui.colored_label(egui::Color32::from_rgb(60, 170, 90), "运行中");
                } else {
                    let btn = egui::Button::new(egui::RichText::new("▶ 启动后端").size(15.0));
                    if ui.add(btn).clicked() {
                        self.try_start_backend();
                    }
                    ui.weak("未启动");
                    if !self.ops.exe.is_file() {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 80, 80),
                            format!("找不到 {}（可用 MY_ARM_APP_EXE 指定）", self.ops.exe.display()),
                        );
                    }
                }
                if let Some(e) = &self.ops.last_error {
                    ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
                }
                ui.separator();

                // 菜单按钮：从后端输出解析，菜单改了前端自动跟随
                let items: Vec<(String, String)> = self
                    .ops
                    .menu
                    .as_ref()
                    .map(|m| m.items.clone())
                    .unwrap_or_default();
                if items.is_empty() {
                    if self.ops.running {
                        if self.ops.backend_lines == 0 {
                            ui.colored_label(
                                egui::Color32::from_rgb(230, 160, 40),
                                "后端已启动但还没有任何输出…（多半卡在相机初始化，等 10~30 s；\
                                 也可先关掉 OrbbecViewer）",
                            );
                        } else {
                            ui.weak("等待菜单…");
                        }
                    } else {
                        ui.weak("后端未运行（点「▶ 启动后端」）");
                    }
                } else {
                    let shift = ui.input(|i| i.modifiers.shift);
                    for (key, label) in items {
                        let resp = ui
                            .button(format!("{key} {label}"))
                            .on_hover_text(
                                "带 <n> 的命令点一下只填参数；Shift+点击也可只填进输入框",
                            );
                        if resp.clicked() {
                            // 参数可选的命令（如 `r <n>`）点击后**不直接执行**，
                            // 先填进输入框让用户补位姿号；直接回车仍是默认行为。
                            let needs_arg = label.contains('<') && label.contains('>');
                            if shift || needs_arg {
                                self.cmd_input = format!("{key} ");
                            } else {
                                self.ops.send(&key);
                            }
                        }
                    }
                }
            });

            ui.add_space(2.0);
        });

        // 交互条：后端正在等什么 + 直接回哪一句。
        // `prompt::line` 是 `print!` + `flush`，提示会作为"未完成行"实时到达。
        egui::TopBottomPanel::top("interact").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let hints = if self.ops.partial.is_empty() {
                    None
                } else {
                    Some(prompt_hints(&self.ops.partial))
                };
                if hints.is_some() {
                    ui.colored_label(egui::Color32::from_rgb(230, 180, 60), "⏳");
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(&self.ops.partial)
                                .monospace()
                                .strong(),
                        )
                        .wrap(),
                    );
                } else if self.ops.running {
                    ui.weak("就绪");
                } else {
                    ui.weak("后端未运行");
                }

                // 输入框**常驻**：后端没在提问时也要能直接输 `r 1` / `6 JSON/traj_process.json`。
                // 位置紧跟提示（左对齐）。
                let entered = ui.input(|i| i.key_pressed(egui::Key::Enter))
                    && !self.cmd_input.trim().is_empty();
                ui.add_sized(
                    [220.0, 20.0],
                    egui::TextEdit::singleline(&mut self.cmd_input)
                        .hint_text("r 1 / 6 JSON/traj_process.json / 数字 / 路径"),
                );
                if (ui.button("发送 ⏎").clicked() || entered)
                    && !self.cmd_input.trim().is_empty()
                {
                    let line = self.cmd_input.trim().to_string();
                    self.ops.send(&line);
                    self.cmd_input.clear();
                }
                // 只发空行：`(Y/N，回车 = N)`、`(回车 = 自动)` 这类默认值就是这么取的。
                // 输入框为空时"发送"不会发，所以单独给一个回车按钮。
                if ui
                    .button("⏎ 回车")
                    .on_hover_text("发送空行（用于「回车 = 默认」的提示）")
                    .clicked()
                {
                    self.ops.send("");
                }

                if let Some(h) = hints {
                    // 后端打印过选项列表（`prompt::choice` / `pick`）→ 直接给按钮，
                    // 用户不用记"1 就是那个方案"
                    let choices = self.ops.choices.clone();
                    if !choices.is_empty() {
                        ui.separator();
                        for (key, label) in &choices {
                            if ui.button(format!("{key} {label}")).clicked() {
                                self.ops.send(key);
                            }
                        }
                    } else {
                        // 没有选项列表：按提示推断（确认 / 区间 / 文件）
                        if h.yes_no {
                            ui.separator();
                            if ui.button("是 y").clicked() {
                                self.ops.send("y");
                            }
                            if ui.button("否 n").clicked() {
                                self.ops.send("n");
                            }
                        }
                        if let Some((lo, hi)) = h.numbers {
                            ui.separator();
                            let top = hi.min(lo.saturating_add(9));
                            for v in lo..=top {
                                if ui.small_button(v.to_string()).clicked() {
                                    self.ops.send(&v.to_string());
                                }
                            }
                        }
                        if h.numbers.is_none() && !h.choice.is_empty() {
                            ui.separator();
                            for v in &h.choice {
                                if ui.small_button(v.to_string()).clicked() {
                                    self.ops.send(&v.to_string());
                                }
                            }
                        }
                // 目录与文件互斥：目录提示（"离线数据目录…"）给「选择目录」+ `pick_folder`，
                // 其余文件提示给「选择文件」+ `pick_file`。
                if h.dir && pick_button(ui, "选择目录").clicked() {
                    let mut dlg = rfd::FileDialog::new();
                    if self.ops.cwd.is_dir() {
                        dlg = dlg.set_directory(&self.ops.cwd);
                    }
                    if let Some(p) = dlg.pick_folder() {
                        let s = p.display().to_string();
                        self.cmd_input = s.clone();
                        self.picked = Some(s);
                    }
                } else if h.file && pick_button(ui, "选择文件").clicked() {
                    let mut dlg = rfd::FileDialog::new();
                    if self.ops.cwd.is_dir() {
                        dlg = dlg.set_directory(&self.ops.cwd);
                    }
                    if let Some(p) = dlg.pick_file() {
                        let s = p.display().to_string();
                        self.cmd_input = s.clone();
                        self.picked = Some(s);
                    }
                }
                    }
                }
            });
        });
    }

    fn log_panel(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("log")
            .resizable(true)
            .default_height(220.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("日志");
                    if ui.small_button("清空").clicked() {
                        self.ops.lines.clear();
                        self.ops.partial.clear();
                    }
                    ui.checkbox(&mut self.ops.auto_scroll, "跟随");
                    egui::ComboBox::from_id_salt("log_filter")
                        .selected_text(LOG_FILTERS[self.log_filter])
                        .show_ui(ui, |ui| {
                            for (i, name) in LOG_FILTERS.iter().enumerate() {
                                ui.selectable_value(&mut self.log_filter, i, *name);
                            }
                        });
                    if let Some(p) = &self.picked {
                        ui.weak(format!("已选：{p}"));
                    }
                });
                ui.separator();

                let visible: Vec<&String> = self
                    .ops
                    .lines
                    .iter()
                    .filter(|l| line_matches(l, self.log_filter))
                    .collect();
                let start = visible.len().saturating_sub(LOG_SHOW);
                let mut clear_sim = false;
                // 底部日志分两栏：左 = 后端（arm_app）原始输出，右 = 子进程输出。
                // 「仿真」页签右栏是 Bullet 回放日志，「规划」页签右栏是规划批处理日志；
                // 其它页签单栏（子进程日志不占它们的纵向空间）。
                let is_plan = self.tab == Tab::Plan;
                if self.tab == Tab::Sim || is_plan {
                    ui.columns(2, |cols| {
                        egui::ScrollArea::vertical()
                            .id_salt("log_backend")
                            .auto_shrink([false, false])
                            .stick_to_bottom(self.ops.auto_scroll)
                            .show(&mut cols[0], |ui| {
                                for line in &visible[start..] {
                                    // stderr 行（`[err] ` 前缀）染红：它们不参与菜单解析，
                                    // 但常常是"为什么没菜单"的线索
                                    if line.starts_with("[err] ") {
                                        ui.add(egui::Label::new(
                                            egui::RichText::new(*line)
                                                .monospace()
                                                .color(egui::Color32::from_rgb(220, 120, 120)),
                                        ));
                                    } else {
                                        ui.monospace(*line);
                                    }
                                }
                                if !self.ops.partial.is_empty()
                                    && line_matches(&self.ops.partial, self.log_filter)
                                {
                                    // 没有换行的提示（`请选择: `）——加个光标块，一眼看出在等输入
                                    ui.monospace(format!("{}▍", self.ops.partial));
                                }
                            });
                        cols[1].horizontal(|ui| {
                            ui.strong(if is_plan { "规划日志" } else { "仿真日志" });
                            if ui.small_button("清空").clicked() {
                                clear_sim = true;
                            }
                        });
                        egui::ScrollArea::vertical()
                            .id_salt("log_child")
                            .auto_shrink([false, false])
                            .stick_to_bottom(true)
                            .show(&mut cols[1], |ui| {
                                let lines = if is_plan { &self.plan.log } else { &self.sim.log };
                                for l in lines {
                                    ui.monospace(l);
                                }
                            });
                    });
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("log_backend")
                        .auto_shrink([false, false])
                        .stick_to_bottom(self.ops.auto_scroll)
                        .show(ui, |ui| {
                            for line in &visible[start..] {
                                if line.starts_with("[err] ") {
                                    ui.add(egui::Label::new(
                                        egui::RichText::new(*line)
                                            .monospace()
                                            .color(egui::Color32::from_rgb(220, 120, 120)),
                                    ));
                                } else {
                                    ui.monospace(*line);
                                }
                            }
                            if !self.ops.partial.is_empty()
                                && line_matches(&self.ops.partial, self.log_filter)
                            {
                                ui.monospace(format!("{}▍", self.ops.partial));
                            }
                        });
                }
                if clear_sim {
                    if is_plan {
                        self.plan.log.clear();
                    } else {
                        self.sim.log.clear();
                    }
                }
            });
    }

    fn central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Vision, "视觉过程");
                ui.selectable_value(&mut self.tab, Tab::Sim, "仿真");
                ui.selectable_value(&mut self.tab, Tab::Plan, "规划");
                ui.selectable_value(&mut self.tab, Tab::Analysis, "分析");
                ui.selectable_value(&mut self.tab, Tab::SimLab, "实验");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // 右对齐：参数配置贴在页签行最右侧（先画的在最右）
                    ui.selectable_value(&mut self.tab, Tab::Config, "参数配置");
                    if !self.font_note.is_empty() {
                        ui.weak(&self.font_note);
                    }
                });
            });
            ui.separator();

            match self.tab {
                Tab::Vision => self.vision_tab(ui),
                Tab::Sim => self.sim.ui(ui, &self.ops.log_path),
                Tab::Plan => {
                    // `plan` 与 `ops` 是两个字段，同时可变借用各自的字段是允许的；
                    // 日志路径先取出来，避免第二次借用 `ops`
                    let log_path = self.ops.log_path.clone();
                    self.plan.ui(ui, &mut self.ops, &log_path);
                }
                Tab::Analysis => self.analysis.ui(ui),
                Tab::SimLab => self.sim_lab.ui(ui, ctx),
                Tab::Config => self.config.ui(ui),
            }
        });
    }

    fn vision_tab(&mut self, ui: &mut egui::Ui) {
        egui::SidePanel::left("preview_pane")
            .resizable(true)
            .default_width(660.0)
            .show_inside(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("开始预览").clicked() {
                        self.preview.start();
                    }
                    if ui.button("停止预览").clicked() {
                        self.preview.stop();
                    }
                    ui.weak(format!(":{}", self.preview.port));
                    ui.weak("与浏览器互斥：停止后浏览器可打开");
                });
                ui.separator();
                self.preview.ui(ui);
            });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            let act = self.trace.ui(ui, &self.ops.run_dir, &self.ops.cwd, self.ops.running);
            match act {
                trace_view::Action::NewSession => {
                    if let Err(e) = self.ops.new_session() {
                        let msg = format!("[前端] 新建目录失败：{e:#}");
                        self.ops.last_error = Some(msg.clone());
                        self.ops.log(msg);
                    }
                }
                trace_view::Action::None => {}
            }
        });
    }
}

/// 「选择文件 / 选择目录」按钮：顶栏 / 交互条 / 仿真页签共用。
///
/// **尺寸与普通 `ui.button` 完全一致**（不设固定宽高）：同一行里其它按钮都是默认尺寸，
/// 单独给选择按钮套 96×24 会高出一截、基线也对不齐。
pub fn pick_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.button(label)
}

fn line_matches(line: &str, filter: usize) -> bool {
    filter == 0 || line.contains(LOG_FILTERS[filter])
}

/// 从后端当前提示里推断能给哪些快捷输入。
struct Hints {
    yes_no: bool,
    /// 提示里出现 `1-5` / `1~3` 这类区间时，给出可点数字范围
    numbers: Option<(u8, u8)>,
    /// 提示里出现 `[1/2/3]` 或 `1 xxx / 2 xxx` 这种枚举时，给出的数字按钮
    choice: Vec<u8>,
    file: bool,
    /// 提示要的是**目录**（"离线数据目录…"）而不是文件：按钮走 `pick_folder`，
    /// 两者互斥——目录提示里通常也带"路径"二字，不先判目录会错出"选择文件"。
    dir: bool,
}

/// 提示文本是唯一信号：`prompt::line` 把提示 `print!` 出来再 `flush`，
/// 所以这里能从"后端正在等什么"反推应该给用户哪些按钮。
fn prompt_hints(prompt: &str) -> Hints {
    let low = prompt.to_lowercase();
    let yes_no = low.contains("y/n")
        || low.contains("y 或 n")
        || low.contains("是否")
        || low.contains("确认");
    let dir = low.contains("目录") || low.contains("文件夹");
    let file = !dir && (low.contains("文件") || low.contains("路径") || low.contains(".json"));
    Hints {
        yes_no,
        numbers: parse_range(&low),
        choice: choice_numbers(&low),
        file,
        dir,
    }
}

/// 从提示里找 `[1/2/3]` 或 `1 xxx / 2 xxx` 形式的枚举数字。
///
/// 这些是 `prompt::line` 直接写的多选提示（不是 `Menu` 框架），前端按数字给按钮，
/// 省得用户去数"哪个数字对应哪个选项"。
fn choice_numbers(prompt: &str) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    // `[1/2/3]` / `[1/2/3，回车=1]`
    if let Some(l) = prompt.find('[') {
        let rest = &prompt[l + 1..];
        let close = rest.find(']').unwrap_or(rest.len().min(16));
        let inner = &rest[..close];
        if inner.contains('/') {
            for tok in inner.split('/') {
                let num: String = tok
                    .chars()
                    .skip_while(|c| !c.is_ascii_digit())
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(v) = num.parse::<u8>() {
                    if !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
        }
    }
    // `1 单视位识别 / 2 多视位识别`
    if out.is_empty() {
        for seg in prompt.split('/') {
            let t = seg.trim_start();
            let num: String = t.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !num.is_empty()
                && t[num.len()..].starts_with(' ')
                && !t[num.len()..].starts_with("  ") 
            {
                if let Ok(v) = num.parse::<u8>() {
                    if !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
        }
    }
    out
}

/// 找提示里的 `a-b` / `a~b` 数字区间（只认跨度 ≤20 的，避免把 `0-255` 画成 256 个按钮）。
fn parse_range(s: &str) -> Option<(u8, u8)> {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        let Ok(a) = chars[start..i].iter().collect::<String>().parse::<u8>() else {
            continue;
        };
        if i >= chars.len() {
            break;
        }
        if !matches!(chars[i], '-' | '~' | '–' | '—') {
            continue;
        }
        let mut j = i + 1;
        let bstart = j;
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
        if j == bstart {
            continue;
        }
        let Ok(b) = chars[bstart..j].iter().collect::<String>().parse::<u8>() else {
            continue;
        };
        if b >= a && b - a <= 20 {
            return Some((a, b));
        }
    }
    None
}

/// 装中文字体。`eframe` 的 `default_fonts` 只含拉丁字形，不装就是一片方块。
fn install_cn_font(ctx: &egui::Context) -> String {
    const CANDIDATES: &[&str] = &[
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
    ];
    for path in CANDIDATES {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "cn".to_owned(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
            family.insert(0, "cn".to_owned());
        }
        if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Monospace) {
            // 等宽族里放中文字体，日志里的中文才不变方块
            family.push("cn".to_owned());
        }
        ctx.set_fonts(fonts);
        return format!("中文字体：{path}");
    }
    "未找到中文字体（simhei/msyh/simsun），中文会显示为方块".to_owned()
}

/// 入口：`arm_view` example 调它。
pub fn run() -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 920.0])
            .with_min_inner_size([980.0, 640.0])
            .with_title(TITLE),
        ..Default::default()
    };
    eframe::run_native(
        TITLE,
        options,
        Box::new(|cc| {
            let note = install_cn_font(&cc.egui_ctx);
            Ok(Box::new(ArmView::new(note)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("启动前端失败：{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_is_parsed_from_common_prompts() {
        assert_eq!(parse_range("请选择方案 (1-5): "), Some((1, 5)));
        assert_eq!(parse_range("选哪个？(1~3)"), Some((1, 3)));
        assert_eq!(parse_range("输入 0-255 的整数"), None);
        assert_eq!(parse_range("没有区间"), None);
    }

    #[test]
    fn hints_cover_yes_no_and_file() {
        assert!(prompt_hints("是否继续 (y/n): ").yes_no);
        assert!(prompt_hints("确认执行？").yes_no);
        assert!(prompt_hints("输入轨迹文件路径: ").file);
        assert!(prompt_hints("traj_process.json").file);
        assert!(!prompt_hints("请选择方案 (1-5): ").yes_no);
    }

    /// "目录"提示必须走「选择目录」而不是「选择文件」。
    ///
    /// `3 离线：读本地 mv_raw_* 目录` 的第二问是 `离线数据目录（回车 = …）：`，里面
    /// 同时出现"目录"和"路径"两个字——不先判目录，前端会给一个只能选文件的按钮，
    /// 选了 `.bin` 也没用（后端要的是批量目录）。
    #[test]
    fn hints_prefer_dir_over_file() {
        let h = prompt_hints("离线数据目录（回车 = E:\\x\\mv_raw_1）: ");
        assert!(h.dir, "含「目录」要认成目录提示");
        assert!(!h.file, "目录提示不应再出「选择文件」");
        let h = prompt_hints("输入轨迹文件路径: ");
        assert!(!h.dir && h.file, "文件提示保持原样");
    }
}
