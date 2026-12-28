//! 页签「规划」：轨迹制作的四条入口 + 手动输入参数表 + 右侧 3D 预览。
//!
//! # 四条入口与终端菜单的对应
//!
//! | 按钮 | 终端等价 |
//! | --- | --- |
//! | 手工规划 · 导入文件 | `4 → 1 → 2`（读 `spec_traj.json`，后端自己起子进程跑完） |
//! | 手工规划 · 手动输入 | 页签内填参数 → 前端起 `--internal-planning` 批处理子进程 |
//! | 视觉录制 | `4 → 2 → 1`（只测不控 → `vision_traj.json`） |
//! | 工序文件 | `4 → 3`（`process_targets.json` → `work_traj.json`） |
//!
//! 前三条是"把命令行流程自动填进终端"：[`Flow`] 按后端打印的菜单标题与未换行提示
//! **逐行推进**，不做盲目连发。原因是后端任何一步失败都会退回上一级菜单，
//! 连发会让后续行被那一级菜单吃掉——例如 `4 → 1` 失败返回一级菜单后，排队的 `2`
//! 会被当成「基础标定」。按提示推进则最差只是停在原地并报一句"没等到预期提示"。
//!
//! # 手动输入为什么不复用常驻后端
//!
//! 常驻后端是**交互式**的（`MY_ARM_APP_INTERACTIVE=1`）：规划失败时它会
//! `Retry` 重新问同一段的模式与参数，前端预排的输入行就地错位一格。
//! 手动输入走与 `spec_import` **完全相同**的批处理口径——
//! `build_steps` 把表单翻译成输入行、同一 exe 的 `--internal-planning` 子进程消费，
//! 非交互下失败即退出，只影响这一次生成，菜单状态不受污染。
//! 区别只在于规格 JSON 在内存里现造，不落 `spec_traj.json`。
//!
//! # 一次生成 = 把"当前所有要生成的段"重放一遍
//!
//! 逐段点击生成的语义是"生成到第 i 段为止"，所以每次点击都会从头重放前 i 段。
//! 这与手工规划"段循环 + 定稿一次写文件"的口径一致（`planning_traj.json` 只有一份）。
//! 删除某一段后同样重放剩余段，于是"删掉中间一段"自然变成"前后两段接起来"。
//!
//! # 右侧 3D 是自绘的
//!
//! 不启 Bullet 子进程（那是「仿真」页签的口径：整份场景、外部进程、刷新靠重启）：
//! 规划页签只看轨迹，用 `scene3d` 的正交投影画布直接画，轨迹文件变了立刻重画。
//! 可叠加当前工作面（`process_targets.json` 的 `surface`）与工作点（`points`）。

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use nalgebra as na;
use serde_json::Value;

use crate::planning::spec_import;
use crate::ui::ops::Backend;
use crate::ui::scene3d::{Marker, MeshGrid, Polyline, View3d};

/// 规划子进程的超时（本机 5 段 44 行输入不到 3 s；与 `spec_import::IMPORT_TIMEOUT` 同量级）。
const JOB_TIMEOUT: Duration = Duration::from_secs(120);
/// 自动填终端的单步等待上限：超过就停下并提示，不再盲等。
const FLOW_STEP_TIMEOUT: Duration = Duration::from_secs(60);
/// 轨迹文件轮询间隔：规划完成后用它触发 3D 重载。
const WATCH_EVERY: Duration = Duration::from_millis(700);
/// 规划日志上限（行）。超出一次丢最旧的 500 行。
const LOG_MAX: usize = 2000;

// ==========================================================================
// 手动输入的数据模型
// ==========================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    FreePose,
    Joint,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PosEq {
    Hold,
    Line,
    Polyline,
    Arc,
    Goto,
    Helix,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RotEq {
    Hold,
    Axis,
    Goto,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NextKind {
    Finish,
    Merge,
    Separate,
}

/// 一段的参数草稿。所有方程的字段都留着（切换方程不丢已填内容）。
struct Seg {
    mode: Mode,
    // ---- joint ----
    joint_cartesian: bool,
    delta_rad: [f64; 6],
    xyz_mm: [f64; 3],
    rpy_deg: [f64; 3],
    // ---- free_pose · 位置 ----
    pos: PosEq,
    pos_dir: [f64; 3],
    pos_dist: f64,
    pos_scale: f64,
    pos_xyz: [f64; 3],
    pos_tangent: [f64; 3],
    pos_radial: [f64; 3],
    pos_radius: f64,
    pos_angle: f64,
    pos_axis: [f64; 3],
    pos_pitch: f64,
    pos_turns: f64,
    /// 折线的每一小段：`(方向, 距离 mm)`。
    pos_points: Vec<([f64; 3], f64)>,
    // ---- free_pose · 姿态 ----
    rot: RotEq,
    rot_axis: [f64; 3],
    rot_angle: f64,
    rot_spin: f64,
    rot_rpy: [f64; 3],
    // ---- 段间关系 ----
    next: NextKind,
    wait_s: f64,
    /// 本段是否已生成进 `planning_traj.json`。
    generated: bool,
}

impl Seg {
    fn new() -> Self {
        Self {
            mode: Mode::FreePose,
            joint_cartesian: false,
            delta_rad: [0.0; 6],
            xyz_mm: [0.0; 3],
            rpy_deg: [0.0; 3],
            pos: PosEq::Line,
            pos_dir: [1.0, 0.0, 0.0],
            pos_dist: 100.0,
            pos_scale: 1.0,
            pos_xyz: [0.0; 3],
            pos_tangent: [1.0, 0.0, 0.0],
            pos_radial: [0.0, 1.0, 0.0],
            pos_radius: 50.0,
            pos_angle: 90.0,
            pos_axis: [0.0, 0.0, 1.0],
            pos_pitch: 2.0,
            pos_turns: 3.0,
            pos_points: vec![([1.0, 0.0, 0.0], 50.0), ([0.0, 1.0, 0.0], 50.0)],
            rot: RotEq::Hold,
            rot_axis: [0.0, 0.0, 1.0],
            rot_angle: 90.0,
            rot_spin: 1.0,
            rot_rpy: [180.0, 0.0, 0.0],
            next: NextKind::Separate,
            wait_s: 1.0,
            generated: false,
        }
    }

    fn mode_label(&self) -> &'static str {
        match self.mode {
            Mode::FreePose => "free_pose",
            Mode::Joint => "joint",
        }
    }

    /// 位置方程的 JSON（键名必须落在 `spec_import` 的白名单里）。
    fn pos_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        let vec3 = |v: &[f64; 3]| Value::Array(v.iter().map(|x| serde_json::json!(x)).collect());
        match self.pos {
            PosEq::Hold => {
                m.insert("eq".into(), serde_json::json!("hold"));
            }
            PosEq::Line => {
                m.insert("eq".into(), serde_json::json!("line"));
                m.insert("dir".into(), vec3(&self.pos_dir));
                m.insert("dist_mm".into(), serde_json::json!(self.pos_dist));
                m.insert("scale".into(), serde_json::json!(self.pos_scale));
            }
            PosEq::Polyline => {
                m.insert("eq".into(), serde_json::json!("polyline"));
                let pts: Vec<Value> = self
                    .pos_points
                    .iter()
                    .map(|(dir, dist)| {
                        serde_json::json!({ "dir": vec3(dir), "dist_mm": dist })
                    })
                    .collect();
                m.insert("points".into(), Value::Array(pts));
                m.insert("scale".into(), serde_json::json!(self.pos_scale));
            }
            PosEq::Arc => {
                m.insert("eq".into(), serde_json::json!("arc"));
                m.insert("tangent".into(), vec3(&self.pos_tangent));
                m.insert("radial".into(), vec3(&self.pos_radial));
                m.insert("radius_mm".into(), serde_json::json!(self.pos_radius));
                m.insert("angle_deg".into(), serde_json::json!(self.pos_angle));
                m.insert("scale".into(), serde_json::json!(self.pos_scale));
            }
            PosEq::Goto => {
                m.insert("eq".into(), serde_json::json!("goto"));
                m.insert("xyz_mm".into(), vec3(&self.pos_xyz));
            }
            PosEq::Helix => {
                m.insert("eq".into(), serde_json::json!("helix"));
                m.insert("axis".into(), vec3(&self.pos_axis));
                m.insert("radial".into(), vec3(&self.pos_radial));
                m.insert("radius_mm".into(), serde_json::json!(self.pos_radius));
                m.insert("pitch_mm".into(), serde_json::json!(self.pos_pitch));
                m.insert("turns".into(), serde_json::json!(self.pos_turns));
            }
        }
        Value::Object(m)
    }

    fn rot_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        let vec3 = |v: &[f64; 3]| Value::Array(v.iter().map(|x| serde_json::json!(x)).collect());
        match self.rot {
            RotEq::Hold => {
                m.insert("eq".into(), serde_json::json!("hold"));
            }
            RotEq::Axis => {
                m.insert("eq".into(), serde_json::json!("axis"));
                m.insert("axis".into(), vec3(&self.rot_axis));
                m.insert("angle_deg".into(), serde_json::json!(self.rot_angle));
                m.insert("spin".into(), serde_json::json!(self.rot_spin));
            }
            RotEq::Goto => {
                m.insert("eq".into(), serde_json::json!("goto"));
                m.insert("rpy_deg".into(), vec3(&self.rot_rpy));
            }
        }
        Value::Object(m)
    }

    /// 一段的规格 JSON。`is_last` 时 `next` 强制 `finish`（规格里末段必须是结束，
    /// 否则 `build_steps` 会告警并自行改掉它）。
    fn to_json(&self, is_last: bool) -> Value {
        let next = if is_last {
            "finish"
        } else {
            match self.next {
                NextKind::Finish => "finish",
                NextKind::Merge => "merge",
                NextKind::Separate => "separate",
            }
        };
        let mut m = serde_json::Map::new();
        match self.mode {
            Mode::Joint => {
                m.insert("mode".into(), serde_json::json!("joint"));
                m.insert("cartesian".into(), serde_json::json!(self.joint_cartesian));
                if self.joint_cartesian {
                    m.insert(
                        "xyz_mm".into(),
                        Value::Array(self.xyz_mm.iter().map(|x| serde_json::json!(x)).collect()),
                    );
                    m.insert(
                        "rpy_deg".into(),
                        Value::Array(self.rpy_deg.iter().map(|x| serde_json::json!(x)).collect()),
                    );
                } else {
                    m.insert(
                        "delta_rad".into(),
                        Value::Array(self.delta_rad.iter().map(|x| serde_json::json!(x)).collect()),
                    );
                }
            }
            Mode::FreePose => {
                m.insert("mode".into(), serde_json::json!("free_pose"));
                m.insert("pos".into(), self.pos_json());
                m.insert("rot".into(), self.rot_json());
            }
        }
        m.insert("next".into(), serde_json::json!(next));
        m.insert("wait_s".into(), serde_json::json!(self.wait_s));
        Value::Object(m)
    }
}

/// 手动输入表单：工具编号 + 段列表。
struct Form {
    tool_id: u8,
    tools: Vec<(u8, String)>,
    segs: Vec<Seg>,
}

impl Form {
    /// 生成到第 `upto` 段（含）为止的规格 JSON。
    fn spec(&self, upto: usize) -> Value {
        let segs: Vec<Value> = self
            .segs
            .iter()
            .take(upto + 1)
            .enumerate()
            .map(|(i, s)| s.to_json(i == upto))
            .collect();
        serde_json::json!({ "tool_id": self.tool_id, "segments": segs })
    }
}

// ==========================================================================
// 自动填终端
// ==========================================================================

/// 一步：等到 `wait` 成立，就把 `line` 写进后端 stdin。
struct FlowStep {
    wait: Wait,
    line: &'static str,
}

/// 等待条件。
enum Wait {
    /// 一级菜单已打印（标题含「上位机」）。
    MainMenu,
    /// 指定标题的菜单块已出现。
    Menu(&'static str),
    /// 当前未换行提示里含该片段。
    Prompt(&'static str),
}

struct Flow {
    name: &'static str,
    steps: Vec<FlowStep>,
    idx: usize,
    step_at: Instant,
    /// 启动时后端日志的行数：只看这之后的新行判失败。
    seen: usize,
}

/// 四条入口的流程定义。
fn flow_for(kind: Entry) -> Flow {
    let steps = match kind {
        // 4 → 1 手工规划 → 2 导入文件：之后 `run_import` 全自动，不再读终端
        Entry::Import => vec![
            FlowStep { wait: Wait::MainMenu, line: "4" },
            FlowStep { wait: Wait::Menu("轨迹制作"), line: "1" },
            FlowStep { wait: Wait::Prompt("规划方式"), line: "2" },
        ],
        // 4 → 2 视觉录制 → 1 录制：之后是标定检查 / 连接控制器 / 路径问询，交给交互条
        Entry::Record => vec![
            FlowStep { wait: Wait::MainMenu, line: "4" },
            FlowStep { wait: Wait::Menu("轨迹制作"), line: "2" },
            FlowStep { wait: Wait::Prompt("请选择（回车 = 1）"), line: "1" },
        ],
        // 4 → 3 工序文件：之后是 `planning::work::run` 的问询
        Entry::Work => vec![
            FlowStep { wait: Wait::MainMenu, line: "4" },
            FlowStep { wait: Wait::Menu("轨迹制作"), line: "3" },
        ],
        // 手动输入不经过终端菜单（见文件头）
        Entry::Manual => Vec::new(),
    };
    Flow {
        name: kind.name(),
        steps,
        idx: 0,
        step_at: Instant::now(),
        seen: 0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    Import,
    Manual,
    Record,
    Work,
}

impl Entry {
    fn name(self) -> &'static str {
        match self {
            Entry::Import => "手工规划 · 导入文件",
            Entry::Manual => "手工规划 · 手动输入",
            Entry::Record => "视觉录制",
            Entry::Work => "工序文件",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Entry::Import => {
                "终端流程 4 → 1 → 2：读默认输出目录下的 spec_traj.json，按规格自动跑完整规划"
            }
            Entry::Manual => "在左侧填每段的模式 / 方程 / 参数，不经过终端逐项问询",
            Entry::Record => "终端流程 4 → 2 → 1：只测不控录制一遍，产出 vision_traj.json（需要已标定）",
            Entry::Work => "终端流程 4 → 3：读 process_targets.json（schema 4）产出 work_traj.json",
        }
    }
}

// ==========================================================================
// 生成任务
// ==========================================================================

struct Job {
    child: Child,
    rx: Receiver<String>,
    started: Instant,
    /// 本次生成到第几段（1 起）。
    segs: usize,
}

// ==========================================================================
// 页签本体
// ==========================================================================

pub struct PlanView {
    cwd: PathBuf,
    /// 后端 exe（`arm_app.exe`）：手动输入的批处理子进程与它同一个程序。
    exe: PathBuf,
    flow: Option<Flow>,
    form: Form,
    job: Option<Job>,
    /// 规划子进程输出（显示在底部日志面板右栏）。
    pub log: Vec<String>,
    /// 轨迹文件 → 最近一次看到的修改时间。
    seen: Vec<(PathBuf, Option<SystemTime>)>,
    /// 产物路径缓存（`config.json` 的 `paths.*`，随轮询一起刷新，
    /// 不每帧读文件）。
    paths: TrajPaths,
    last_watch: Instant,
    /// 还没交给后端落盘的规划日志行（`ui()` 里每帧冲刷）。
    pending_file: Vec<String>,
    /// 首次进入页签时重建一次场景（只做一次）。
    entered: bool,
    /// 轨迹文件变了就重画。
    follow_traj: bool,
    /// 3D 画布（自绘：轨迹 / 工作面 / 工作点）。
    scene: View3d,
    /// 当前画面里的图元与定标。
    data: SceneData,
    /// 三个图层的开关。
    show_traj: bool,
    show_surface: bool,
    show_points: bool,
    /// 上次重建时的指纹（两个文件的 mtime + 三个开关）。
    data_key: SceneKey,
    /// 是否已经建过一次（区分"数据本来就这么空"与"还没建"）。
    built: bool,
    status: Option<(String, bool)>,
    show_form: bool,
}

/// 一次画面里的全部图元与定标（重建时整体替换）。
#[derive(Default)]
struct SceneData {
    polylines: Vec<Polyline>,
    mesh: Option<MeshGrid>,
    markers: Vec<Marker>,
    /// 定标中心与半径（基座系 mm）。
    center: [f32; 3],
    radius: f32,
    /// 状态行：多少段、面与点各加载了多少。
    note: String,
}

/// 重建指纹：两个数据文件的 mtime + 三个图层开关。
#[derive(Clone, PartialEq, Eq, Default)]
struct SceneKey {
    traj: Option<SystemTime>,
    targets: Option<SystemTime>,
    traj_on: bool,
    surface_on: bool,
    points_on: bool,
}

impl PlanView {
    pub fn new(cwd: PathBuf, exe: PathBuf) -> Self {
        let form = Form {
            tool_id: default_tool_id(&cwd),
            tools: tool_options(&cwd),
            segs: vec![Seg::new()],
        };
        let paths = traj_paths(&cwd);
        // 正运动学的求解器是进程级静态，首次构造要几百毫秒（加载机器人模型）。
        // 先在后头线程预热一次，免得第一次点开「规划」页签时整界面卡一下。
        std::thread::spawn(|| {
            let _ = crate::public::utils::calc_cartesian_for_jaka(&[0.0; 6]);
        });
        Self {
            cwd,
            exe,
            flow: None,
            form,
            job: None,
            log: Vec::new(),
            seen: Vec::new(),
            paths,
            last_watch: Instant::now(),
            pending_file: Vec::new(),
            entered: false,
            follow_traj: true,
            scene: View3d::default(),
            data: SceneData::default(),
            show_traj: true,
            // 默认只看轨迹：工作面与工作点要用户勾选才加载（面 33×33 采样与点定位都要读文件）
            show_surface: false,
            show_points: false,
            data_key: SceneKey::default(),
            built: false,
            status: None,
            show_form: false,
        }
    }

    /// 切到本页签时调用一次：重建场景（轨迹文件可能刚被生成过）。
    pub fn on_enter(&mut self) {
        if self.entered {
            return;
        }
        self.entered = true;
        self.paths = traj_paths(&self.cwd);
        self.seen.clear();
        for p in [&self.paths.planning, &self.paths.vision, &self.paths.work] {
            let m = std::fs::metadata(p).and_then(|m| m.modified()).ok();
            self.seen.push((p.clone(), m));
        }
        self.rebuild_scene(false);
    }

    /// 离开本页签时调用：这里没有子进程要停，只复位"已进入"标志。
    pub fn on_leave(&mut self) {
        self.entered = false;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, ops: &mut Backend, log_path: &Path) {
        self.poll_job();
        self.watch_traj();
        self.advance_flow(ops);
        self.flush_log_file(ops);

        egui::SidePanel::left("plan_tools")
            .resizable(true)
            .default_width(470.0)
            .min_width(320.0)
            .show_inside(ui, |ui| {
                self.left_panel(ui, ops);
            });
        egui::CentralPanel::default().show_inside(ui, |ui| {
            self.right_panel(ui, log_path);
        });
    }

    // ---------------- 左侧：入口按钮 + 手动输入表 ----------------

    fn left_panel(&mut self, ui: &mut egui::Ui, ops: &mut Backend) {
        ui.horizontal(|ui| {
            ui.heading("轨迹制作");
            ui.weak("左侧填参数 · 右侧看 3D");
        });
        ui.separator();

        if let Some(flow) = self.flow.as_ref() {
            let name = flow.name;
            let step = flow.idx + 1;
            let total = flow.steps.len();
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("正在自动输入终端：{name}（第 {step}/{total} 步）"));
            });
            if ui.button("中止自动流程").clicked() {
                self.flow = None;
                self.status = Some(("已中止自动输入（后端停在当前提示上）".into(), false));
            }
        } else {
            let mut picked: Option<Entry> = None;
            for entry in [Entry::Import, Entry::Manual, Entry::Record, Entry::Work] {
                let label = match entry {
                    Entry::Import => "手工规划 · 导入文件",
                    Entry::Manual => "手工规划 · 手动输入",
                    Entry::Record => "视觉录制",
                    Entry::Work => "工序文件",
                };
                if ui
                    .add_sized([260.0, 26.0], egui::Button::new(label))
                    .on_hover_text(entry.hint())
                    .clicked()
                {
                    picked = Some(entry);
                }
            }
            if let Some(entry) = picked {
                self.enter(entry, ops);
            }
        }

        if let Some((text, is_err)) = &self.status {
            let color = if *is_err {
                egui::Color32::from_rgb(220, 90, 90)
            } else {
                egui::Color32::from_rgb(80, 170, 110)
            };
            ui.colored_label(color, text);
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.strong("手动输入");
            ui.checkbox(&mut self.show_form, "展开参数表");
            if !self.show_form {
                ui.weak("（点「手工规划 · 手动输入」展开）");
            }
        });
        if self.show_form {
            egui::ScrollArea::vertical()
                .id_salt("plan_form")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    self.form_ui(ui);
                });
        }
    }

    /// 点了一个入口按钮。
    fn enter(&mut self, entry: Entry, ops: &mut Backend) {
        // 记下当前日志长度：自动流程只看这之后的新行，历史里的 `[失败]` 不算
        let seen = ops.lines.len();
        let begin = |v: &mut Self, flow: Flow| {
            let name = flow.name;
            v.flow = Some(Flow { seen, ..flow });
            v.push_log(format!("[规划] 点「{name}」：开始自动填终端"));
        };
        match entry {
            Entry::Manual => {
                self.show_form = true;
                self.status = Some((
                    "填好每段参数后点「生成本段」或「全部生成」；不要求把所有段都生成".to_string(),
                    false,
                ));
                self.push_log("[规划] 点「手动输入」：左侧表单可直接填".to_string());
            }
            Entry::Import => {
                let spec = spec_path(&self.cwd);
                if !spec.is_file() {
                    self.status = Some((
                        format!(
                            "找不到 {}：把规格文件放到这个位置后再点一次",
                            spec.display()
                        ),
                        true,
                    ));
                    self.push_log(format!("[规划] 找不到规格文件 {}", spec.display()));
                    return;
                }
                self.status = Some((
                    format!("按 {} 自动完成规划", spec.display()),
                    false,
                ));
                begin(self, flow_for(entry));
            }
            Entry::Record | Entry::Work => {
                begin(self, flow_for(entry));
            }
        }
    }

    fn form_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("工具");
            let cur = self.form.tool_id;
            let cur_name = self
                .form
                .tools
                .iter()
                .find(|(id, _)| *id == cur)
                .map(|(_, n)| n.clone())
                .unwrap_or_else(|| "未登记".to_string());
            egui::ComboBox::from_id_salt("plan_tool")
                .selected_text(format!("{cur} · {cur_name}"))
                .width(300.0)
                .show_ui(ui, |ui| {
                    for (id, name) in &self.form.tools {
                        ui.selectable_value(&mut self.form.tool_id, *id, format!("{id} · {name}"));
                    }
                });
            if ui.small_button("刷新").on_hover_text("重新扫描内置工具与标定文件").clicked() {
                self.form.tools = tool_options(&self.cwd);
            }
        });
        ui.weak("工具编号决定 free_pose 的采样空间与 joint 的笛卡尔输入口径（同终端「工具选择」）");
        ui.separator();

        let mut delete: Option<usize> = None;
        let mut gen_one: Option<usize> = None;
        let n = self.form.segs.len();
        for i in 0..n {
            let running = self.job.is_some();
            let seg = &mut self.form.segs[i];
            let title = format!(
                "段 {}（{}）{}",
                i + 1,
                seg.mode_label(),
                if seg.generated { "  ✔ 已生成" } else { "" }
            );
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(title);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(n > 1, egui::Button::new("删除"))
                            .on_hover_text("删除这一段；若已生成过会把剩余段重新生成一遍")
                            .clicked()
                        {
                            delete = Some(i);
                        }
                    });
                });
                egui::Grid::new(("seg_grid", i))
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("规划模式");
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut seg.mode, Mode::FreePose, "0 free_pose");
                            ui.selectable_value(&mut seg.mode, Mode::Joint, "1 joint");
                        });
                        ui.end_row();

                        match seg.mode {
                            Mode::FreePose => {
                                ui.label("位置方程");
                                egui::ComboBox::from_id_salt(("pos_eq", i))
                                    .selected_text(pos_label(seg.pos))
                                    .width(230.0)
                                    .show_ui(ui, |ui| {
                                        for eq in [
                                            PosEq::Hold,
                                            PosEq::Line,
                                            PosEq::Polyline,
                                            PosEq::Arc,
                                            PosEq::Goto,
                                            PosEq::Helix,
                                        ] {
                                            ui.selectable_value(&mut seg.pos, eq, pos_label(eq));
                                        }
                                    });
                                ui.end_row();

                                pos_params(ui, i, seg);

                                ui.label("姿态方程");
                                egui::ComboBox::from_id_salt(("rot_eq", i))
                                    .selected_text(rot_label(seg.rot))
                                    .width(230.0)
                                    .show_ui(ui, |ui| {
                                        for eq in [RotEq::Hold, RotEq::Axis, RotEq::Goto] {
                                            ui.selectable_value(&mut seg.rot, eq, rot_label(eq));
                                        }
                                    });
                                ui.end_row();

                                rot_params(ui, i, seg);
                            }
                            Mode::Joint => {
                                ui.label("终点口径");
                                ui.horizontal(|ui| {
                                    ui.radio_value(
                                        &mut seg.joint_cartesian,
                                        false,
                                        "关节增量 ΔJ",
                                    );
                                    ui.radio_value(
                                        &mut seg.joint_cartesian,
                                        true,
                                        "笛卡尔位姿（工具 TCP）",
                                    );
                                });
                                ui.end_row();
                                if seg.joint_cartesian {
                                    ui.label("终点 X,Y,Z(mm)");
                                    ui.horizontal(|ui| vec3(ui, "xyz", &mut seg.xyz_mm));
                                    ui.end_row();
                                    ui.label("终点 R,P,Y(°)");
                                    ui.horizontal(|ui| vec3(ui, "rpy", &mut seg.rpy_deg));
                                    ui.end_row();
                                } else {
                                    ui.label("ΔJ1..ΔJ6(rad)");
                                    ui.horizontal(|ui| {
                                        for k in 0..6 {
                                            ui.add(
                                                egui::DragValue::new(&mut seg.delta_rad[k])
                                                    .speed(0.01)
                                                    .max_decimals(4)
                                                    .prefix(format!("J{} ", k + 1)),
                                            );
                                        }
                                    });
                                    ui.end_row();
                                }
                            }
                        }

                        ui.label("与下一段");
                        egui::ComboBox::from_id_salt(("seg_next", i))
                            .selected_text(next_label(seg.next))
                            .width(230.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut seg.next,
                                    NextKind::Finish,
                                    next_label(NextKind::Finish),
                                );
                                ui.selectable_value(
                                    &mut seg.next,
                                    NextKind::Merge,
                                    next_label(NextKind::Merge),
                                );
                                ui.selectable_value(
                                    &mut seg.next,
                                    NextKind::Separate,
                                    next_label(NextKind::Separate),
                                );
                            });
                        ui.end_row();

                        if seg.next != NextKind::Merge {
                            ui.label("本段停顿(s)");
                            ui.add(
                                egui::DragValue::new(&mut seg.wait_s)
                                    .speed(0.05)
                                    .range(0.0..=60.0)
                                    .max_decimals(2),
                            );
                            ui.end_row();
                        } else {
                            ui.label("本段停顿");
                            ui.weak("拼接不断开，不问停顿");
                            ui.end_row();
                        }
                    });
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!running, egui::Button::new(format!("生成本段（1~{}）", i + 1)))
                        .on_hover_text("从头重放到这一段；前面的段按各自参数重新生成一遍")
                        .clicked()
                    {
                        gen_one = Some(i);
                    }
                    if let Some((text, _)) = &self.status {
                        if text.contains("参数不完整") || text.contains("生成失败") {
                            ui.weak("看底部「规划日志」");
                        }
                    }
                });
            });
            ui.add_space(4.0);
        }

        ui.separator();
        let running = self.job.is_some();
        ui.horizontal_wrapped(|ui| {
            if ui.button("＋ 添加一段").clicked() {
                let mut seg = Seg::new();
                // 新段默认接着上一段的段间关系走，只有首段默认独立
                if let Some(prev) = self.form.segs.last() {
                    seg.next = match prev.next {
                        NextKind::Merge => NextKind::Merge,
                        _ => NextKind::Separate,
                    };
                }
                self.form.segs.push(seg);
            }
            if ui
                .add_enabled(
                    !running && !self.form.segs.is_empty(),
                    egui::Button::new("全部生成"),
                )
                .on_hover_text("把当前全部段一次生成（等价于终端里一次性走完段循环）")
                .clicked()
            {
                let last = self.form.segs.len() - 1;
                self.run_job(last);
            }
            if ui
                .add_enabled(!running, egui::Button::new("清空全部"))
                .clicked()
            {
                self.form.segs = vec![Seg::new()];
                self.status = Some(("已清空参数表（轨迹文件未改动）".into(), false));
            }
            if running {
                ui.spinner();
                ui.label("生成中…");
            }
            ui.weak(format!("共 {} 段", self.form.segs.len()));
        });

        if let Some(i) = gen_one {
            self.run_job(i);
        }
        if let Some(i) = delete {
            self.delete_seg(i);
        }
    }

    /// 删除一段：若剩余段里有已生成的，就重放剩余全部段（"删掉中间一段"变成前后接起来）。
    fn delete_seg(&mut self, i: usize) {
        if self.form.segs.len() <= 1 {
            return;
        }
        let had_generated = self.form.segs.iter().any(|s| s.generated);
        self.form.segs.remove(i);
        self.status = Some((format!("已删除第 {} 段", i + 1), false));
        if had_generated && !self.form.segs.is_empty() {
            let last = self.form.segs.len() - 1;
            self.run_job(last);
        } else {
            self.status = Some((
                format!("已删除第 {} 段：轨迹文件未改动（还没有生成过的段）", i + 1),
                false,
            ));
        }
    }

    // ---------------- 右侧：3D ----------------

    fn right_panel(&mut self, ui: &mut egui::Ui, _log_path: &Path) {
        let mut refresh = false;
        let mut toggled = false;
        ui.horizontal_wrapped(|ui| {
            ui.strong("轨迹视图");
            if ui.button("刷新").on_hover_text("重读轨迹 / 工作面 / 工作点").clicked() {
                refresh = true;
            }
            ui.separator();
            toggled |= ui.checkbox(&mut self.show_traj, "轨迹").changed();
            toggled |= ui
                .checkbox(&mut self.show_surface, "工作面")
                .on_hover_text("process_targets.json 的 surface（NURBS 面 → 网格线框）")
                .changed();
            toggled |= ui
                .checkbox(&mut self.show_points, "工作点")
                .on_hover_text("process_targets.json 的 points（点位 + id）")
                .changed();
            ui.separator();
            if ui.button("视角复位").clicked() {
                self.scene.reset();
            }
            ui.checkbox(&mut self.follow_traj, "文件变化后自动刷新");
            ui.separator();
            ui.weak(&self.data.note);
        });
        if self.job.is_some() {
            ui.colored_label(egui::Color32::from_rgb(230, 170, 60), "正在生成轨迹…");
        }
        if refresh || toggled {
            self.rebuild_scene(true);
        }
        ui.separator();
        self.scene.draw(
            ui,
            self.data.center,
            self.data.radius,
            &self.data.polylines,
            self.data.mesh.as_ref(),
            &self.data.markers,
            None,
        );
    }

    // ---------------- 生成 / 轮询 ----------------

    /// 起一次批处理规划：把 `0..=upto` 段翻译成终端输入行，喂给 `--internal-planning` 子进程。
    fn run_job(&mut self, upto: usize) {
        if self.job.is_some() {
            self.status = Some(("上一次生成还在跑，等它结束".into(), true));
            return;
        }
        if self.form.segs.is_empty() {
            return;
        }
        let spec = self.form.spec(upto);
        let steps = match spec_import::build_steps(&spec) {
            Ok(s) => s,
            Err(e) => {
                self.status = Some((format!("参数不完整：{e:#}"), true));
                return;
            }
        };
        if !self.exe.is_file() {
            self.status = Some((format!("找不到后端 {}", self.exe.display()), true));
            return;
        }

        let mut cmd = Command::new(&self.exe);
        cmd.arg(spec_import::INTERNAL_PLANNING_ARG)
            .current_dir(&self.cwd)
            // 批处理子进程不读"规划方式"那一行（见 `interactive::stdin_is_interactive`）
            .env_remove("MY_ARM_APP_INTERACTIVE")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // 不弹额外控制台窗口（stdout/stderr 走管道）
            cmd.creation_flags(0x0800_0000);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.status = Some((format!("启动规划子进程失败：{e}"), true));
                return;
            }
        };
        let (tx, rx) = channel::<String>();
        if let Some(out) = child.stdout.take() {
            spawn_pump(out, tx.clone());
        }
        if let Some(err) = child.stderr.take() {
            spawn_pump(err, tx.clone());
        }
        {
            let mut stdin = match child.stdin.take() {
                Some(s) => s,
                None => {
                    self.status = Some(("规划子进程 stdin 不可用".into(), true));
                    let _ = child.kill();
                    let _ = child.wait();
                    return;
                }
            };
            let mut write_failed = None;
            for (desc, line) in &steps {
                if let Err(e) = writeln!(stdin, "{line}") {
                    write_failed = Some(format!("写第「{desc}」失败：{e}"));
                    break;
                }
            }
            let _ = stdin.flush();
            // 提前关掉 stdin：让子进程在输入耗尽时按 EOF 收尾，而不是等超时
            drop(stdin);
            if let Some(msg) = write_failed {
                self.status = Some((msg, true));
            }
        }

        self.push_log("────────────────────────────────────────".to_string());
        self.push_log(format!(
            "[规划] 启动 {} {}（第 1~{} 段，{} 行输入）",
            self.exe.display(),
            spec_import::INTERNAL_PLANNING_ARG,
            upto + 1,
            steps.len()
        ));
        for (k, (desc, line)) in steps.iter().enumerate() {
            self.push_log(format!("  {:>3}. {desc:<34} ← {line:?}", k + 1));
        }
        self.status = Some((format!("已启动：生成第 1~{} 段", upto + 1), false));
        self.job = Some(Job {
            child,
            rx,
            started: Instant::now(),
            segs: upto + 1,
        });
    }

    fn poll_job(&mut self) {
        let mut got: Vec<String> = Vec::new();
        if let Some(job) = &mut self.job {
            while let Ok(l) = job.rx.try_recv() {
                got.push(l);
            }
        }
        for l in got {
            self.push_log(l);
        }
        let exit = match self.job.as_mut() {
            Some(job) => match job.child.try_wait() {
                Ok(Some(status)) => Some(Ok(status)),
                Ok(None) if job.started.elapsed() > JOB_TIMEOUT => Some(Err(true)),
                Ok(None) => None,
                Err(_) => Some(Err(false)),
            },
            None => None,
        };
        let Some(exit) = exit else { return };
        let segs = self.job.as_ref().map(|j| j.segs).unwrap_or(0);
        match exit {
            Ok(status) if status.success() => {
                self.job = None;
                for seg in self.form.segs.iter_mut().take(segs) {
                    seg.generated = true;
                }
                self.push_log(format!("[规划] 完成（退出码 0），第 1~{segs} 段已写入轨迹文件"));
                self.status = Some((format!("第 1~{segs} 段已生成，右侧视图将刷新"), false));
                self.rebuild_scene(true);
            }
            Ok(status) => {
                self.job = None;
                self.push_log(format!(
                    "[规划] 失败（退出码 {:?}），见上面对应的「[规划失败] / 未通过校验」等行",
                    status.code()
                ));
                self.status = Some((
                    format!("生成失败（退出码 {:?}），详见底部「规划日志」", status.code()),
                    true,
                ));
            }
            Err(timed_out) => {
                if let Some(mut job) = self.job.take() {
                    let _ = job.child.kill();
                    let _ = job.child.wait();
                }
                let msg = if timed_out {
                    format!("生成超时（{} s），已终止子进程", JOB_TIMEOUT.as_secs())
                } else {
                    "查询规划子进程状态失败".to_string()
                };
                self.push_log(format!("[规划] {msg}"));
                self.status = Some((msg, true));
            }
        }
    }

    /// 产物文件变了就重画（覆盖导入文件 / 视觉录制 / 工序文件三条路）。
    fn watch_traj(&mut self) {
        if self.last_watch.elapsed() < WATCH_EVERY {
            return;
        }
        self.last_watch = Instant::now();
        // 顺手刷新路径缓存：用户可能在「参数配置」页签里改了 paths.*
        self.paths = traj_paths(&self.cwd);
        let paths = self.paths.clone();
        let mut hit: Option<PathBuf> = None;
        for p in [&paths.planning, &paths.vision, &paths.work, &paths.targets] {
            let m = std::fs::metadata(p).and_then(|x| x.modified()).ok();
            match self.seen.iter_mut().find(|(q, _)| q == p) {
                Some((_, slot)) => {
                    if *slot != m {
                        *slot = m;
                        if m.is_some() && hit.is_none() {
                            hit = Some(p.clone());
                        }
                    }
                }
                None => {
                    self.seen.push((p.clone(), m));
                }
            }
        }
        if let Some(p) = hit {
            self.push_log(format!("[规划] 产物已更新：{}", p.display()));
            if self.follow_traj && (p == paths.planning || p == paths.targets) {
                self.rebuild_scene(true);
            }
        }
    }

    // ---------------- 3D 场景数据 ----------------

    fn scene_key(&self) -> SceneKey {
        let m = |p: &Path| std::fs::metadata(p).and_then(|x| x.modified()).ok();
        SceneKey {
            traj: m(&self.paths.planning),
            targets: m(&self.paths.targets),
            traj_on: self.show_traj,
            surface_on: self.show_surface,
            points_on: self.show_points,
        }
    }

    /// 重建三张图层。`force = false` 且指纹没变时直接返回——不重算正运动学、不重采面。
    fn rebuild_scene(&mut self, force: bool) {
        let key = self.scene_key();
        if !force && self.built && key == self.data_key {
            return;
        }
        self.data_key = key;
        self.built = true;

        let mut data = SceneData::default();
        let mut notes: Vec<String> = Vec::new();

        if self.show_traj {
            match load_traj_lines(&self.paths.planning) {
                Ok((lines, note)) => {
                    data.polylines = lines;
                    notes.push(note);
                }
                Err(e) => notes.push(format!("轨迹：{e}")),
            }
        }

        if self.show_surface || self.show_points {
            match load_targets(&self.paths.targets, self.show_surface, self.show_points) {
                Ok((mesh, markers, note)) => {
                    data.mesh = mesh;
                    data.markers = markers;
                    notes.push(note);
                }
                Err(e) => notes.push(format!("面/点：{e}")),
            }
        }

        fit_scene(&mut data);
        data.note = notes.join("；");
        self.data = data;
    }

    /// 自动填终端：等一步的提示成立再发下一行。
    fn advance_flow(&mut self, ops: &mut Backend) {
        let Some(flow) = self.flow.as_ref() else {
            return;
        };
        if flow.idx >= flow.steps.len() {
            self.flow = None;
            return;
        }
        if !ops.running {
            self.flow = None;
            self.status = Some(("后端未运行，自动流程已取消（先点「▶ 启动后端」）".into(), true));
            return;
        }
        // 后端已经报错、或已经退回一级菜单：立刻中止。
        // 不然只能等满 60 s——`4→2` 连不上控制器时后端当场打印 `[失败]` 就退回菜单，
        // 而这一步等的提示永远不会出现。
        let (name, seen, idx) = (flow.name, flow.seen, flow.idx);
        let start = seen.min(ops.lines.len());
        if let Some(bad) = ops.lines[start..].iter().find(|l| {
            l.contains("[失败]")
                || l.contains("[错误]")
                || l.contains("[规划失败]")
                || l.contains("连不上控制器")
        }) {
            let bad = bad.trim().to_string();
            self.flow = None;
            self.status = Some((
                format!("{name}：后端报失败，已停止自动输入。{bad}"),
                true,
            ));
            self.push_log(format!("[规划] {name}：中止 —— {bad}"));
            return;
        }
        if idx > 0 && ops.menu.as_ref().is_some_and(|m| m.title.contains("上位机")) {
            self.flow = None;
            self.status = Some((
                format!("{name}：后端已退回一级菜单，这一步没有进去（看下方日志）"),
                true,
            ));
            self.push_log(format!("[规划] {name}：中止 —— 后端已退回一级菜单"));
            return;
        }
        let step = &flow.steps[flow.idx];
        let ready = match step.wait {
            Wait::MainMenu => ops
                .menu
                .as_ref()
                .is_some_and(|m| m.title.contains("上位机")),
            Wait::Menu(title) => ops
                .menu
                .as_ref()
                .is_some_and(|m| m.title.contains(title)),
            Wait::Prompt(frag) => ops.partial.contains(frag),
        };
        let line = step.line;
        let done = flow.idx + 1 >= flow.steps.len();
        let timed_out = flow.step_at.elapsed() > FLOW_STEP_TIMEOUT;
        if ready {
            ops.send(line);
            if let Some(flow) = self.flow.as_mut() {
                flow.idx += 1;
                flow.step_at = Instant::now();
            }
            if done {
                self.flow = None;
                self.status = Some((
                    format!("{name}：输入已交给后端，后续按正常流程走（交互条可继续作答）"),
                    false,
                ));
            }
        } else if timed_out {
            self.flow = None;
            self.status = Some((
                format!(
                    "{name}：等了 {} s 没等到预期提示，已停止自动输入（看下方日志）",
                    FLOW_STEP_TIMEOUT.as_secs()
                ),
                true,
            ));
        }
    }

    fn push_log(&mut self, line: String) {
        if self.log.len() >= LOG_MAX {
            self.log.drain(..500);
        }
        self.log.push(line.clone());
        // 攒着由 `ui()` 交给 `Backend` 落盘：后端在跑就并进它那份日志，
        // 没跑就单独开一份（见 `Backend::append_plan_log`）
        self.pending_file.push(line);
    }

    /// 把攒下的规划日志交给后端落盘（每帧调一次，通常是空的）。
    fn flush_log_file(&mut self, ops: &mut Backend) {
        if self.pending_file.is_empty() {
            return;
        }
        let lines = std::mem::take(&mut self.pending_file);
        ops.append_plan_log(&lines);
    }
}

impl Drop for PlanView {
    fn drop(&mut self) {
        if let Some(mut job) = self.job.take() {
            let _ = job.child.kill();
            let _ = job.child.wait();
        }
    }
}

// ==========================================================================
// 表单小控件与文案
// ==========================================================================

fn pos_label(eq: PosEq) -> &'static str {
    match eq {
        PosEq::Hold => "0 不动（hold）",
        PosEq::Line => "1 直线（line）",
        PosEq::Polyline => "2 折线（polyline）",
        PosEq::Arc => "3 圆弧（arc）",
        PosEq::Goto => "4 绝对点位（goto）",
        PosEq::Helix => "5 螺旋（helix）",
    }
}

fn rot_label(eq: RotEq) -> &'static str {
    match eq {
        RotEq::Hold => "0 不动（hold）",
        RotEq::Axis => "1 定轴旋转（axis）",
        RotEq::Goto => "2 绝对姿态（goto）",
    }
}

fn next_label(n: NextKind) -> &'static str {
    match n {
        NextKind::Finish => "0 结束保存",
        NextKind::Merge => "1 下一段拼接",
        NextKind::Separate => "2 下一段独立",
    }
}

/// 三个分量的数字输入。
fn vec3(ui: &mut egui::Ui, tag: &str, v: &mut [f64; 3]) {
    for (k, slot) in v.iter_mut().enumerate() {
        ui.push_id((tag, k), |ui| {
            ui.add(
                egui::DragValue::new(slot)
                    .speed(0.5)
                    .max_decimals(4)
                    .prefix(match k {
                        0 => "X ",
                        1 => "Y ",
                        _ => "Z ",
                    }),
            );
        });
    }
}

/// 位置方程的随方程变化的参数行（在 Grid 里追加）。
fn pos_params(ui: &mut egui::Ui, i: usize, seg: &mut Seg) {
    match seg.pos {
        PosEq::Hold => {}
        PosEq::Line => {
            ui.label("方向向量");
            ui.horizontal(|ui| vec3(ui, "pdir", &mut seg.pos_dir));
            ui.end_row();
            ui.label("距离(mm)");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut seg.pos_dist).speed(1.0).max_decimals(3));
                ui.label("幅值放缩");
                ui.add(egui::DragValue::new(&mut seg.pos_scale).speed(0.01).max_decimals(3));
            });
            ui.end_row();
        }
        PosEq::Polyline => {
            ui.label("折线段数");
            ui.horizontal(|ui| {
                ui.add_enabled(false, egui::DragValue::new(&mut (seg.pos_points.len() as i64)));
                if ui.button("＋ 加一段折线").clicked() {
                    seg.pos_points.push(([1.0, 0.0, 0.0], 50.0));
                }
            });
            ui.end_row();
            let mut remove: Option<usize> = None;
            let n = seg.pos_points.len();
            for k in 0..n {
                ui.label(format!("第 {} 段", k + 1));
                ui.horizontal(|ui| {
                    let (dir, dist) = &mut seg.pos_points[k];
                    vec3(ui, &format!("pt{k}"), dir);
                    ui.label("距离");
                    ui.add(egui::DragValue::new(dist).speed(1.0).max_decimals(3));
                    if n > 1 && ui.small_button("✕").clicked() {
                        remove = Some(k);
                    }
                });
                ui.end_row();
            }
            if let Some(k) = remove {
                seg.pos_points.remove(k);
            }
            ui.label("幅值放缩");
            ui.add(egui::DragValue::new(&mut seg.pos_scale).speed(0.01).max_decimals(3));
            ui.end_row();
        }
        PosEq::Arc => {
            ui.label("切向向量");
            ui.horizontal(|ui| vec3(ui, "atan", &mut seg.pos_tangent));
            ui.end_row();
            ui.label("径向向量");
            ui.horizontal(|ui| vec3(ui, "arad", &mut seg.pos_radial));
            ui.end_row();
            ui.label("半径(mm) / 角度(°)");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut seg.pos_radius)
                        .speed(1.0)
                        .max_decimals(3),
                );
                ui.add(
                    egui::DragValue::new(&mut seg.pos_angle)
                        .speed(1.0)
                        .max_decimals(3),
                );
            });
            ui.end_row();
            ui.label("幅值放缩");
            ui.add(egui::DragValue::new(&mut seg.pos_scale).speed(0.01).max_decimals(3));
            ui.end_row();
        }
        PosEq::Goto => {
            ui.label("终点 X,Y,Z(mm)");
            ui.horizontal(|ui| vec3(ui, "gxyz", &mut seg.pos_xyz));
            ui.end_row();
        }
        PosEq::Helix => {
            ui.label("螺旋轴");
            ui.horizontal(|ui| vec3(ui, "haxis", &mut seg.pos_axis));
            ui.end_row();
            ui.label("起点→圆心");
            ui.horizontal(|ui| vec3(ui, "hrad", &mut seg.pos_radial));
            ui.end_row();
            ui.label("半径(mm)");
            ui.add(
                egui::DragValue::new(&mut seg.pos_radius)
                    .speed(1.0)
                    .max_decimals(3),
            );
            ui.end_row();
            ui.label("螺距(mm/圈)");
            ui.add(
                egui::DragValue::new(&mut seg.pos_pitch)
                    .speed(0.1)
                    .max_decimals(3),
            );
            ui.end_row();
            ui.label("圈数");
            ui.add(
                egui::DragValue::new(&mut seg.pos_turns)
                    .speed(0.1)
                    .max_decimals(3),
            );
            ui.end_row();
        }
    }
    let _ = i;
}

/// 姿态方程的随方程变化的参数行。
fn rot_params(ui: &mut egui::Ui, i: usize, seg: &mut Seg) {
    match seg.rot {
        RotEq::Hold => {}
        RotEq::Axis => {
            ui.label("旋转轴向量");
            ui.horizontal(|ui| vec3(ui, &format!("raxis{i}"), &mut seg.rot_axis));
            ui.end_row();
            ui.label("角度(°) / 自旋放缩");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut seg.rot_angle)
                        .speed(1.0)
                        .max_decimals(3),
                );
                ui.add(
                    egui::DragValue::new(&mut seg.rot_spin)
                        .speed(0.01)
                        .max_decimals(3),
                );
            });
            ui.end_row();
        }
        RotEq::Goto => {
            ui.label("终点 R,P,Y(°)");
            ui.horizontal(|ui| vec3(ui, "grpy", &mut seg.rot_rpy));
            ui.end_row();
        }
    }
}

// ==========================================================================
// 路径与工具
// ==========================================================================

#[derive(Clone)]
struct TrajPaths {
    planning: PathBuf,
    vision: PathBuf,
    work: PathBuf,
    /// 工序文件：工作面与工作点的来源。
    targets: PathBuf,
}

/// 产物路径：取 `config.json` 的 `paths.*`，读不到就按工作目录下的同名文件。
fn traj_paths(cwd: &Path) -> TrajPaths {
    let doc = read_config(cwd);
    let get = |key: &str, fallback: &str| -> PathBuf {
        doc.as_ref()
            .and_then(|d| d.get("paths"))
            .and_then(|p| p.get(key))
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| cwd.join(fallback))
    };
    TrajPaths {
        planning: get("planning_traj_json", "planning_traj.json"),
        vision: get("vision_traj_json", "vision_traj.json"),
        work: get("work_traj_json", "work_traj.json"),
        targets: get("process_targets_json", "process_targets.json"),
    }
}

/// 规格文件位置：与 `spec_import::spec_path` 同口径——`planning_traj_json` 的同目录。
fn spec_path(cwd: &Path) -> PathBuf {
    let planning = traj_paths(cwd).planning;
    planning
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(spec_import::SPEC_FILE_NAME))
        .unwrap_or_else(|| PathBuf::from(spec_import::SPEC_FILE_NAME))
}

fn read_config(cwd: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(cwd.join("config.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn default_tool_id(cwd: &Path) -> u8 {
    read_config(cwd)
        .as_ref()
        .and_then(|d| d.get("tool"))
        .and_then(|t| t.get("active_id"))
        .and_then(Value::as_u64)
        .map(|v| v as u8)
        .unwrap_or(0)
}

/// 可选工具：内置工具 ∪ 标定文件里出现过的编号（与 `interactive::select_tool` 同口径）。
fn tool_options(cwd: &Path) -> Vec<(u8, String)> {
    use crate::tool;
    let mut ids: Vec<u8> = tool::builtin_tools().iter().map(|t| t.id).collect();
    let calib = read_config(cwd)
        .as_ref()
        .and_then(|d| d.get("paths"))
        .and_then(|p| p.get("tool_calib_json"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| cwd.join("tool_calibration.json"));
    for record in tool::calibrate::load_file(&calib).tools {
        if !ids.contains(&record.id) {
            ids.push(record.id);
        }
    }
    ids.sort_unstable();
    ids.into_iter()
        .map(|id| {
            let name = match tool::load_tool(id) {
                Ok(frame) => frame.name,
                Err(e) => format!("（不可用：{e}）"),
            };
            (id, name)
        })
        .collect()
}

// ==========================================================================
// 3D 图层的数据来源
// ==========================================================================

/// 轨迹折线：`planning_traj.json` 的 `points[].q` 逐点正运动学 → **工具末端**（基座系 mm）。
///
/// 轨迹文件里的点只有关节角（`q`）与段内时间，没有末端位姿，所以必须自己算 FK；
/// `keys[]` 虽然带 `pose_mm_deg`，但一段只有 6 个左右，连起来是一条折角很重的粗线。
/// 段色沿用「仿真」页签的循环配色，方便对照。
fn load_traj_lines(path: &Path) -> anyhow::Result<(Vec<Polyline>, String)> {
    use anyhow::Context;

    let text =
        std::fs::read_to_string(path).with_context(|| format!("读不到 {}", path.display()))?;
    let doc: Value = serde_json::from_str(&text).context("轨迹文件不是合法 JSON")?;
    let schema = doc.get("schema").and_then(Value::as_u64).unwrap_or(0);
    anyhow::ensure!(schema == 3, "轨迹 schema={schema}（只认 3）");
    let tool_id = doc.get("tool_id").and_then(Value::as_u64).unwrap_or(0) as u8;
    let tool = crate::tool::load_tool(tool_id).ok();
    let segments = doc
        .get("segments")
        .and_then(Value::as_array)
        .context("轨迹文件缺少 segments")?;

    const COLORS: [egui::Color32; 6] = [
        egui::Color32::from_rgb(235, 120, 90),
        egui::Color32::from_rgb(235, 195, 90),
        egui::Color32::from_rgb(120, 220, 140),
        egui::Color32::from_rgb(110, 185, 235),
        egui::Color32::from_rgb(200, 145, 235),
        egui::Color32::from_rgb(235, 145, 190),
    ];

    let mut lines: Vec<Polyline> = Vec::new();
    let mut total = 0usize;
    for (si, seg) in segments.iter().enumerate() {
        let Some(points) = seg.get("points").and_then(Value::as_array) else {
            continue;
        };
        let mut pts: Vec<[f32; 3]> = Vec::with_capacity(points.len());
        for p in points {
            let Some(q) = p.get("q").and_then(Value::as_array) else {
                continue;
            };
            if q.len() != 6 {
                continue;
            }
            let mut joints = [0.0f64; 6];
            for (k, v) in q.iter().enumerate() {
                joints[k] = v.as_f64().unwrap_or(0.0);
            }
            // 纯数学 FK（`execution::fk`，进程级缓存，µs 级）：给的是法兰位姿 [mm, deg]。
            // 不用 `KinematicsSolver::solve_fk`——那个走完整运动学链路，单点约 0.4 ms，
            // 三千点要一秒，每次刷新都会把界面卡住。
            let Ok(pose) = crate::public::utils::calc_cartesian_for_jaka(&joints) else {
                continue;
            };
            // 有工具编号时换成工具 TCP，与生成端口径一致
            let iso = crate::public::geom::IsoMm(crate::public::geom::iso_from_mm_deg(pose)).to_m();
            let tip = match &tool {
                Some(t) => t.to_tool(&iso),
                None => iso,
            };
            let t = tip.translation() * 1000.0;
            pts.push([t.x as f32, t.y as f32, t.z as f32]);
        }
        if pts.len() >= 2 {
            total += pts.len();
            lines.push(Polyline {
                pts,
                color: COLORS[si % COLORS.len()],
                width: 2.2,
            });
        }
    }
    let note = format!(
        "{} 段 / {} 点（工具 {}）",
        lines.len(),
        total,
        tool.as_ref().map(|t| t.id).unwrap_or(tool_id)
    );
    Ok((lines, note))
}

/// 工作面（NURBS 面 → 网格线框）与工作点（点位 + id），都从 `process_targets.json` 读。
///
/// `(u,v)` 是 patch 局部切平面的两维（mm），`surface.point_at(u,v)` 返回 `p` 系**米**；
/// 再经 `t_b_p`（mm 位姿）换到基座系。域外/求交失败的格子记 `NaN`，画线时自动断开。
fn load_targets(
    path: &Path,
    want_surface: bool,
    want_points: bool,
) -> anyhow::Result<(Option<MeshGrid>, Vec<Marker>, String)> {
    use anyhow::Context;

    if !path.is_file() {
        anyhow::bail!("没有 {}", path.display());
    }
    let mut file = crate::kernel::work::ProcessFile::load(&path.to_string_lossy())
        .with_context(|| format!("读 {} 失败", path.display()))?;
    if let Some(surface) = file.plane.as_mut() {
        surface
            .compile()
            .context("工作面编译失败（NURBS → Bézier）")?;
    }
    let Some(surface) = file.plane.as_ref() else {
        anyhow::bail!("工序文件里没有工作面（先做 3.2 建面）");
    };
    let t_b_p =
        crate::public::geom::pose7_to_iso(&surface.t_b_p).context("t_b_p 不是合法位姿")?;
    // p 系（米）→ 基座系（mm）
    let to_b = |p: &na::Vector3<f64>| -> [f32; 3] {
        let q = t_b_p.transform_point(&na::Point3::new(
            p.x * 1000.0,
            p.y * 1000.0,
            p.z * 1000.0,
        ));
        [q.x as f32, q.y as f32, q.z as f32]
    };

    let mut mesh: Option<MeshGrid> = None;
    if want_surface {
        // 各片 domain 的并集（多片时按并集铺网格，域外格子自然记 NaN）
        let (mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut v0, mut v1) = (f64::INFINITY, f64::NEG_INFINITY);
        for patch in &surface.patches {
            u0 = u0.min(patch.domain[0]);
            u1 = u1.max(patch.domain[1]);
            v0 = v0.min(patch.domain[2]);
            v1 = v1.max(patch.domain[3]);
        }
        if u1 > u0 && v1 > v0 {
            // 长边固定 33 格，短边按比例（太密看不清轨迹，太疏看不出面的起伏）
            const LONG: usize = 33;
            let (du, dv) = (u1 - u0, v1 - v0);
            let (nx, ny) = if du >= dv {
                (
                    LONG,
                    ((dv / du * (LONG - 1) as f64).round() as usize + 1).max(5),
                )
            } else {
                (
                    ((du / dv * (LONG - 1) as f64).round() as usize + 1).max(5),
                    LONG,
                )
            };
            let mut pts = Vec::with_capacity(nx * ny);
            for j in 0..ny {
                let v = v0 + (v1 - v0) * j as f64 / (ny.max(2) - 1) as f64;
                for i in 0..nx {
                    let u = u0 + (u1 - u0) * i as f64 / (nx.max(2) - 1) as f64;
                    match surface.point_at(u, v) {
                        Ok(hit) => pts.push(to_b(&hit.point)),
                        Err(_) => pts.push([f32::NAN; 3]),
                    }
                }
            }
            mesh = Some(MeshGrid {
                nx,
                ny,
                pts,
                color: egui::Color32::from_rgb(120, 200, 235),
            });
        }
    }

    let mut markers: Vec<Marker> = Vec::new();
    if want_points {
        for rec in &file.points {
            // 面上点用面高度；离面点用文件里的 z（`on_surface = false` 时必须给）
            let z_mm = if rec.on_surface {
                surface
                    .point_at(rec.u_mm, rec.v_mm)
                    .ok()
                    .map(|h| h.point.z * 1000.0)
            } else {
                rec.z_mm
            };
            let Some(z) = z_mm else { continue };
            let p_b = to_b(&na::Vector3::new(rec.u_mm, rec.v_mm, z));
            markers.push(Marker {
                p: p_b,
                color: marker_color(&rec.kind),
                radius: 3.5,
                label: Some(rec.id.clone()),
            });
        }
    }

    let mut note = String::new();
    if want_surface {
        note.push_str(&format!("面 {} 片", surface.patches.len()));
    }
    if want_points {
        if !note.is_empty() {
            note.push_str(" / ");
        }
        note.push_str(&format!("工作点 {} 个", markers.len()));
    }
    Ok((mesh, markers, note))
}

/// 点位配色：孔蓝、十字/标记绿、槽/六角黄、其余白（只用来区分，不带判据含义）。
fn marker_color(kind: &str) -> egui::Color32 {
    match kind {
        "hole" => egui::Color32::from_rgb(110, 185, 245),
        "cross" | "aruco" => egui::Color32::from_rgb(120, 235, 150),
        "hex" | "rect" | "slot" => egui::Color32::from_rgb(240, 200, 110),
        _ => egui::Color32::from_rgb(235, 235, 235),
    }
}

/// 定标：有轨迹按轨迹（轨迹只占工作面一小块，按整份面定标会缩成一点），
/// 没有轨迹才用面与点。中心取逐轴中位数、半径取到中心的 P98，零星飞点不会把画面拉空。
fn fit_scene(data: &mut SceneData) {
    let mut pts: Vec<[f32; 3]> = data
        .polylines
        .iter()
        .flat_map(|l| l.pts.iter().copied())
        .collect();
    if pts.is_empty() {
        if let Some(m) = &data.mesh {
            pts.extend(m.pts.iter().copied().filter(|p| p[0].is_finite()));
        }
        pts.extend(data.markers.iter().map(|m| m.p));
    }
    pts.retain(|p| p.iter().all(|x| x.is_finite()));
    if pts.is_empty() {
        data.center = [0.0; 3];
        data.radius = 100.0;
        return;
    }
    let median = |k: usize| -> f32 {
        let mut v: Vec<f32> = pts.iter().map(|p| p[k]).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let center = [median(0), median(1), median(2)];
    let mut dist: Vec<f32> = pts
        .iter()
        .map(|p| {
            ((p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2) + (p[2] - center[2]).powi(2))
                .sqrt()
        })
        .collect();
    dist.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let radius = dist[((dist.len() - 1) as f64 * 0.98) as usize].max(2.0);
    data.center = center;
    data.radius = radius;
}


fn spawn_pump<R: std::io::Read + Send + 'static>(r: R, tx: Sender<String>) {
    std::thread::spawn(move || {
        let mut reader = BufReader::new(r);
        // 按字节读再 lossy 解码：后端万一打出非 UTF-8 字节（现场代码页），
        // 也只是那一行变成替换字符，不会把整条日志流断掉
        let mut buf: Vec<u8> = Vec::new();
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    let text = String::from_utf8_lossy(&buf);
                    let line = text.trim_end_matches(['\r', '\n']).to_string();
                    if tx.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 表单默认的一个 free_pose 直线段必须能直接过 `build_steps`（键名全在白名单里）。
    #[test]
    fn default_form_builds_valid_steps() {
        let form = Form {
            tool_id: 1,
            tools: vec![(1, "内置".to_string())],
            segs: vec![Seg::new()],
        };
        let spec = form.spec(0);
        let steps = spec_import::build_steps(&spec).expect("默认表单应能翻译成输入行");
        let lines: Vec<&str> = steps.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(lines[0], "1", "工具编号");
        assert_eq!(lines[1], "0", "free_pose");
        assert_eq!(lines[2], "1", "直线");
        assert_eq!(lines[3], "1,0,0", "方向");
        assert_eq!(lines[4], "100", "距离");
        assert_eq!(lines[6], "0", "姿态 hold");
        assert_eq!(lines[7], "0", "末段强制 finish");
        assert_eq!(lines[8], "1", "停顿");
    }

    /// 每种位置方程都能被 `build_steps` 接受（键名与参数个数都要对）。
    #[test]
    fn every_equation_builds() {
        for pos in [
            PosEq::Hold,
            PosEq::Line,
            PosEq::Polyline,
            PosEq::Arc,
            PosEq::Goto,
            PosEq::Helix,
        ] {
            for rot in [RotEq::Hold, RotEq::Axis, RotEq::Goto] {
                let mut seg = Seg::new();
                seg.pos = pos;
                seg.rot = rot;
                let form = Form {
                    tool_id: 0,
                    tools: Vec::new(),
                    segs: vec![seg],
                };
                let spec = form.spec(0);
                spec_import::build_steps(&spec)
                    .unwrap_or_else(|e| panic!("位置 {pos:?} / 姿态 {rot:?} 翻译失败：{e:#}"));
            }
        }
    }

    /// joint 的两种终点口径都能翻译。
    #[test]
    fn joint_variants_build() {
        for cartesian in [false, true] {
            let mut seg = Seg::new();
            seg.mode = Mode::Joint;
            seg.joint_cartesian = cartesian;
            seg.delta_rad = [0.0, 0.1, 0.0, 0.0, 0.0, 0.0];
            seg.xyz_mm = [100.0, 0.0, 300.0];
            seg.rpy_deg = [180.0, 0.0, 0.0];
            let form = Form {
                tool_id: 0,
                tools: Vec::new(),
                segs: vec![seg],
            };
            spec_import::build_steps(&form.spec(0))
                .unwrap_or_else(|e| panic!("joint(cartesian={cartesian}) 翻译失败：{e:#}"));
        }
    }

    /// 多段 + 拼接：末段强制 finish，拼接段不问停顿。
    #[test]
    fn multi_segment_next_and_wait() {
        let mut a = Seg::new();
        a.next = NextKind::Merge;
        a.wait_s = 2.0;
        let mut b = Seg::new();
        b.next = NextKind::Separate;
        let form = Form {
            tool_id: 0,
            tools: Vec::new(),
            segs: vec![a, b],
        };
        let spec = form.spec(1);
        let steps = spec_import::build_steps(&spec).expect("两段应能翻译");
        let lines: Vec<&str> = steps.iter().map(|(_, l)| l.as_str()).collect();
        // 段 1 的 next = 1（拼接）→ 不追问停顿；段 2 是末段 → next 强制 0（结束）→ 问停顿
        assert_eq!(lines[7], "1", "第 1 段 next 应为拼接：{lines:?}");
        assert_eq!(lines[14], "0", "末段 next 强制结束：{lines:?}");
        assert_eq!(lines[15], "1", "末段停顿：{lines:?}");
        assert_eq!(lines.len(), 16, "两段共 16 行（拼接段省掉一处停顿）：{lines:?}");
    }

    /// `spec_path` 与 `spec_import::spec_path` 同口径。
    #[test]
    fn spec_file_sits_next_to_planning_traj() {
        let cwd = std::env::temp_dir();
        let p = spec_path(&cwd);
        assert_eq!(p.file_name().unwrap(), spec_import::SPEC_FILE_NAME);
    }

    /// headless 渲染两帧（表单展开 + 3D 未启动）：不能 panic。
    #[test]
    fn ui_renders_without_panic() {
        let ctx = egui::Context::default();
        let cwd = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut ops = Backend::new();
        let mut v = PlanView::new(cwd, std::path::PathBuf::from("arm_app.exe"));
        v.show_form = true;
        v.form.segs.push(Seg::new());
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.ui(ui, &mut ops, &std::env::temp_dir());
                });
            });
        }
    }

    /// 删除一段后段号重排，剩下的段仍能翻译成合法的输入序列。
    #[test]
    fn delete_keeps_remaining_segments_valid() {
        let form = Form {
            tool_id: 0,
            tools: Vec::new(),
            segs: vec![Seg::new(), Seg::new(), Seg::new()],
        };
        let mut v = PlanView::new(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            std::path::PathBuf::from("arm_app.exe"),
        );
        v.form = form;
        v.form.segs[0].generated = true;
        v.form.segs.remove(1);
        assert_eq!(v.form.segs.len(), 2);
        let steps = spec_import::build_steps(&v.form.spec(1)).expect("剩余两段应能翻译");
        assert!(steps.len() > 10);
    }

    /// 真起后端驱动「自动填终端」，停在最后一步要发的**前一刻**（不真发出去，
    /// 免得 `4→1→2` 真跑完规划覆盖掉现场产物）。
    ///
    /// 标 `ignore`：会真起 `arm_app.exe`。手工跑：
    /// `cargo +nightly test --release --lib --features ui flow_reaches -- --ignored --nocapture`
    struct FlowProbe {
        ready: bool,
        partial: String,
        menu: Option<String>,
        status: Option<(String, bool)>,
        /// 规划日志里出现的 `PLAN` 行数（验证日志落盘）。
        plan_lines_on_disk: usize,
        elapsed: Duration,
    }

    fn drive_until_ready(entry: Entry) -> FlowProbe {
        let cwd = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let exe = cwd.join("target/release/examples/arm_app.exe");
        assert!(exe.is_file(), "先构建 {}", exe.display());
        let mut ops = Backend::new();
        ops.exe = exe.clone();
        ops.cwd = cwd.clone();
        ops.start().expect("后端应能启动");
        let mut v = PlanView::new(cwd.clone(), exe);
        v.enter(entry, &mut ops);
        let t0 = std::time::Instant::now();
        let deadline = std::time::Instant::now() + Duration::from_secs(40);
        let mut ready = false;
        while std::time::Instant::now() < deadline {
            ops.poll();
            // 已到最后一步、且它的等待条件成立 → 不调 advance_flow，停在发之前
            if let Some(f) = v.flow.as_ref() {
                if f.idx + 1 == f.steps.len() {
                    let r = match f.steps[f.idx].wait {
                        Wait::MainMenu => ops
                            .menu
                            .as_ref()
                            .is_some_and(|m| m.title.contains("上位机")),
                        Wait::Menu(t) => ops.menu.as_ref().is_some_and(|m| m.title.contains(t)),
                        Wait::Prompt(t) => ops.partial.contains(t),
                    };
                    if r {
                        ready = true;
                        break;
                    }
                }
            } else {
                break;
            }
            v.advance_flow(&mut ops);
            std::thread::sleep(Duration::from_millis(50));
        }
        ops.poll();
        // 把攒着的规划日志冲进文件（正常由每帧的 `ui()` 做）
        v.flush_log_file(&mut ops);
        let log_path = ops.log_path.clone();
        let plan_lines_on_disk = std::fs::read_to_string(&log_path)
            .map(|t| t.lines().filter(|l| l.contains("] PLAN ")).count())
            .unwrap_or(0);
        let probe = FlowProbe {
            ready,
            partial: ops.partial.clone(),
            menu: ops.menu.as_ref().map(|m| m.title.clone()),
            status: v.status.clone(),
            plan_lines_on_disk,
            elapsed: t0.elapsed(),
        };
        ops.stop();
        let _ = std::fs::remove_dir_all(&ops.run_dir);
        probe
    }

    #[test]
    #[ignore]
    fn flow_reaches_import_prompt() {
        let p = drive_until_ready(Entry::Import);
        println!(
            "menu={:?} partial={:?} status={:?} elapsed={:?}",
            p.menu, p.partial, p.status, p.elapsed
        );
        assert!(
            p.ready,
            "「导入文件」应停在「规划方式」提示上，实际 partial={:?}",
            p.partial
        );
        assert!(p.plan_lines_on_disk > 0, "规划日志应落进后端那份日志");
    }

    /// 「视觉录制」要么停在它的提示上，要么**很快**报错中止（不要傻等 60 s）。
    ///
    /// 本机连不上控制器时走后者；现场能连就走前者，两种都算通过。
    #[test]
    #[ignore]
    fn flow_reaches_record_prompt() {
        let p = drive_until_ready(Entry::Record);
        println!(
            "menu={:?} partial={:?} status={:?} elapsed={:?}",
            p.menu, p.partial, p.status, p.elapsed
        );
        let aborted = p.status.as_ref().is_some_and(|(_, err)| *err);
        assert!(
            p.ready || aborted,
            "应停在提示上、或明确报错中止；实际 partial={:?} status={:?}",
            p.partial,
            p.status
        );
        assert!(
            p.elapsed < Duration::from_secs(20),
            "失败时应立刻中止，不该等到 60 s 超时（实际 {:?}）",
            p.elapsed
        );
    }

    #[test]
    #[ignore]
    fn flow_reaches_work_prompt() {
        let p = drive_until_ready(Entry::Work);
        println!(
            "menu={:?} partial={:?} status={:?} elapsed={:?}",
            p.menu, p.partial, p.status, p.elapsed
        );
        assert!(p.ready, "「工序文件」应停在轨迹制作菜单上");
    }

    /// 用工程目录里真实的产物跑一遍三个图层的构建（FK 全部轨迹点 + 面网格采样）。
    ///
    /// 标 `ignore`：依赖 `planning_traj.json` / `process_targets.json` 这两份现场产物，
    /// 换机器或清过产物就会失败。手工跑：
    /// `cargo +nightly test --release --lib --features ui scene_loads -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn scene_loads_from_cwd() {
        let cwd = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let t0 = std::time::Instant::now();
        let (lines, note) = load_traj_lines(&cwd.join("planning_traj.json")).expect("轨迹应能加载");
        let t1 = std::time::Instant::now();
        println!("轨迹：{note}，耗时 {:?}", t1 - t0);
        let t1b = std::time::Instant::now();
        let _ = load_traj_lines(&cwd.join("planning_traj.json")).expect("第二次也应能加载");
        println!("轨迹（第二次，FK 求解器已预热）：{:?}", t1b.elapsed());
        assert!(!lines.is_empty());
        let (mesh, markers, note2) =
            load_targets(&cwd.join("process_targets.json"), true, true).expect("工序文件应能加载");
        let t2 = std::time::Instant::now();
        println!("面/点：{note2}，耗时 {:?}", t2 - t1);
        let mesh = mesh.expect("应有面网格");
        let valid = mesh.pts.iter().filter(|p| p[0].is_finite()).count();
        println!("网格 {}×{}，有效格 {valid}/{}", mesh.nx, mesh.ny, mesh.pts.len());
        assert!(valid * 2 > mesh.pts.len(), "面网格有效格应过半");
        let mut data = SceneData {
            polylines: lines,
            mesh: Some(mesh),
            markers,
            ..Default::default()
        };
        fit_scene(&mut data);
        println!(
            "定标 center=[{:.1},{:.1},{:.1}] radius={:.1}",
            data.center[0], data.center[1], data.center[2], data.radius
        );

        // 有数据时走完整的 `PlanView::ui`（左表 + 右 3D）渲染两帧：不能 panic
        let ctx = egui::Context::default();
        let mut ops = Backend::new();
        let mut v = PlanView::new(cwd.clone(), std::path::PathBuf::from("arm_app.exe"));
        v.show_surface = true;
        v.show_points = true;
        v.rebuild_scene(true);
        assert!(!v.data.polylines.is_empty(), "轨迹折线应有数据");
        assert!(v.data.mesh.is_some(), "工作面网格应有数据");
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.ui(ui, &mut ops, &std::env::temp_dir());
                });
            });
        }
    }
}
