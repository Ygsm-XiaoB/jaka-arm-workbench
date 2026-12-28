//! 「实验」页签：形状 / 视位参数台 + **四个视图**（深度图 / 噪声图 / 覆盖热图 / 点云）。
//!
//! # 视觉规范（每条都是踩出来的）
//!
//! 1. **两端对齐**：每行 = 固定宽标签列（[`LABEL_W`]）+ 填满剩余宽度的控件列。
//!    不用 `egui::Grid`——Grid 的列宽按内容算，滑块会缩到文字那么长；
//!    这里用 `add_sized([w, h])` 显式给宽度，滑块才会跟着面板变宽。
//! 2. **字号统一**：说明文字一律 `ui.label()`，不用 `ui.small()`。
//!    小字号在 1080p 上要凑近看，而参数台的信息密度本来就不高。
//! 3. **每组都有复位**：只改一个参数想退回去时，不该记得住默认值。
//!
//! # 实时预览 = 防抖重算
//!
//! 改参数打脏标记，停手 **250 ms** 才真算一次。拖滑块时不算（848×530 一次 10~48 ms，
//! 每帧算会把 UI 拖到 10 fps），松手即出图。
//!
//! 噪声图另有一套缓存：引擎 `new` 要 ~0.3 s（σ 场/风险场按视位算），
//! 所以只有**几何或档位变了**才重建；只改帧序号时复用引擎继续推进。
//!
//! # 零文件
//!
//! 四个视图**只在内存里转纹理**，不落盘、不写 `%TEMP%`。
//! 原始 `z`（mm）与 `kind` 保持原值，伪彩是显示时现算的（红线"深度图不上色"）。

use std::time::{Duration, Instant};

use eframe::egui;

use crate::sim_lab::batch::{self, BatchResult, BatchSpec};
use crate::sim_lab::coverage::{self, CoverageCfg, CoverageReport};
use crate::sim_lab::field::{Intr640, Pose, RenderView, ShapeKind, ShapeSpec, TABLE_Z_MM};
use crate::sim_lab::noise::{bilinear_upsample, NoiseEngine, NoiseMode, NoiseModel};
use crate::sim_lab::view_gen::{to_pose, Plan, StationLayout, ViewPattern};
use crate::sim_lab::{pose_aim, render_shape_par, shape_of};
use crate::ui::scene3d::{PointCloud, View3d};

/// 分辨率档。第一档就是实机深度档。
const SIZES: [(usize, usize, &str); 4] = [
    (848, 530, "848×530（实机档）"),
    (640, 400, "640×400（分析口径）"),
    (320, 200, "320×200（粗档）"),
    (160, 100, "160×100（最快）"),
];

/// 参数台宽度。450 = 原 300 的 1.5 倍。
const PANEL_W: f32 = 450.0;
/// 标签列宽。所有行的控件列因此**右端对齐**。
const LABEL_W: f32 = 172.0;
/// 防抖窗口。
const DEBOUNCE: Duration = Duration::from_millis(250);
/// 点云目标点数上限（egui 每帧重建 mesh）。
const CLOUD_MAX_PTS: usize = 12_000;
/// 图例条宽度（px）。
const LEGEND_W: f32 = 84.0;

const VIEW_NAMES: [&str; 4] = ["深度图", "噪声图", "覆盖热图", "点云 3D"];

/// 噪声档的中文名，与 [`NoiseMode`] 一一对应。
const NOISE_NAMES: [&str; 6] = [
    "Clean（无噪声）",
    "Baseline（空场标定）",
    "Mild（轻度）",
    "Severe（重度）",
    "SevereV2（残余结构）",
    "SevereV3（视差层跳变）",
];

const NOISE_MODES: [NoiseMode; 6] = [
    NoiseMode::Clean,
    NoiseMode::Baseline,
    NoiseMode::Mild,
    NoiseMode::Severe,
    NoiseMode::SevereV2,
    NoiseMode::SevereV3,
];

/// 后台生成线程发回的消息。
enum GenMsg {
    P(crate::sim_lab::batch::Progress),
    Done(Result<BatchResult, String>),
}

/// 一个在跑的生成任务。**放后台线程**：一批 9 视位 × 60 帧要一分多钟，
/// 同步跑会把 UI 冻住，连"取消"都点不到。
struct GenJob {
    rx: std::sync::mpsc::Receiver<GenMsg>,
    started: Instant,
    last: String,
    done_views: usize,
    total_views: usize,
    eta_s: f64,
}

/// 噪声引擎缓存。key 变了才重建。
struct NoiseCache {
    key: String,
    eng: NoiseEngine,
    /// 引擎已推进到第几帧（`next_depth` 调用次数）
    frames: usize,
}

/// `Data_Warehouse/仿真深度图像` —— **规定位置，不让改**。
///
/// 依据 `Data_Warehouse/README.md`：仿真多视位原始深度固定落这里，
/// 目录名 `mv_sim_<场景>_<视位表>_<YYYYMMDD>_<HHMMSS>`，`tag=multiview_sim_*`。
/// 做成可编辑输入框只会产生"这批数据到底在哪"的问题，而这正是数据仓库要消除的。
fn data_warehouse_root() -> std::path::PathBuf {
    let mut p = std::env::current_dir().unwrap_or_default();
    for _ in 0..5 {
        let c = p.join("Data_Warehouse").join("仿真深度图像");
        if c.is_dir() {
            return c;
        }
        match p.parent() {
            Some(pp) => p = pp.to_path_buf(),
            None => break,
        }
    }
    // 找不到就明说路径，不要悄悄写到别处
    std::env::current_dir()
        .unwrap_or_default()
        .join("Data_Warehouse")
        .join("仿真深度图像")
}

pub struct SimLabView {
    // ---- 几何 ----
    kind_idx: usize,
    /// x 方向半宽（mm）
    lx_mm: f32,
    /// y 方向半高（mm）
    ly_mm: f32,
    /// 长宽联动（方形轮廓）
    square: bool,
    /// 工件**自身**高度（起伏幅值 `amp_mm`）。`height_auto` 时跟随形状默认值。
    height_mm: f32,
    height_auto: bool,
    /// 曲率 / 球面半径 R（mm）。`r_auto` 时按形状与 amp 推导。
    r_mm: f32,
    r_auto: bool,
    /// 波纹波长（mm）
    wave_mm: f32,
    /// 台阶圆角宽度（mm）
    step_w_mm: f32,
    /// **离台面高度** = 最低点离台面（mm）。`floor_auto` 时不动 `g0`。
    floor_mm: f32,
    floor_auto: bool,
    /// 导入的 STL（仅 `ShapeKind::Stl` 用）
    stl: Option<std::sync::Arc<crate::sim_lab::stl::StlField>>,
    alpha_deg: f32,
    beta_deg: f32,
    /// 单视位视距（mm）。`0` = 自动（`TABLE_Z_MM − g0`，即相机在桌面以上）
    view_dist_mm: f32,
    size_idx: usize,
    threads: usize,
    // ---- 视位计划 ----
    ring_count: usize,
    tilt_deg: f32,
    dist_mm: f32,
    station_idx: usize,
    // ---- 噪声预览 ----
    noise_mode_idx: usize,
    /// 时序 σ 倍率（只缩放 `sigma_med_mm`，不动飞点/层跳变幅度）
    sigma_scale: f32,
    noise_frame: usize,
    // ---- 视图 ----
    view_idx: usize,
    cloud_by_depth: bool,
    view3d: View3d,
    // ---- 结果 ----
    tex: Option<egui::TextureHandle>,
    noise_tex: Option<egui::TextureHandle>,
    cov_tex: Option<egui::TextureHandle>,
    cloud: Option<PointCloud>,
    noise_cache: Option<NoiseCache>,
    info: Vec<String>,
    err: Option<String>,
    cov_verdict: String,
    /// 深度色标范围（mm）
    z_range: (f32, f32),
    /// 噪声图的名义 σ（mm）
    noise_sigma: f64,
    // ---- 批次 ----
    frames: usize,
    gen_job: Option<GenJob>,
    last_batch: Option<String>,
    // ---- 防抖 ----
    dirty: bool,
    last_edit: Option<Instant>,
}

impl Default for SimLabView {
    fn default() -> Self {
        Self::new()
    }
}

impl SimLabView {
    pub fn new() -> Self {
        let spec = shape_of(ShapeKind::Saddle, 100.0);
        Self {
            kind_idx: 1, // 默认鞍面：与实机 STL 同族，也是 r36 实验的主形状
            lx_mm: 100.0,
            ly_mm: 100.0,
            square: true,
            height_mm: spec.amp_mm as f32,
            height_auto: true,
            r_mm: 0.0,
            r_auto: true,
            wave_mm: spec.wave_mm as f32,
            step_w_mm: spec.step_w_mm as f32,
            floor_mm: 0.0,
            // 默认不动 `g0`：与既有实验（鞍面中心离桌面 34 mm）保持一致。
            // 取消勾选才按"最低点对齐"重算。
            floor_auto: true,
            stl: None,
            alpha_deg: 0.0,
            beta_deg: 0.0,
            // 0 = 自动：相机固定在桌面以上 TABLE_Z_MM，视距随 g0 变化。
            // 这正是老行为（`dist = TABLE_Z_MM − g0`），所以默认不改变任何结果。
            view_dist_mm: 0.0,
            size_idx: 0,
            threads: (std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4)
                / 3)
                .clamp(1, 16),
            ring_count: 8,
            tilt_deg: 15.0,
            // 320 = 225（Gemini 近端）+ 100（半边长）+ 余量：
            // 覆盖诊断实测 247.7 mm 时工件近侧边缘只有约 150 mm，低于近端下限
            dist_mm: 320.0,
            station_idx: 0,
            noise_mode_idx: 5,
            sigma_scale: 1.0,
            noise_frame: 0,
            view_idx: 0,
            cloud_by_depth: true,
            view3d: View3d::default(),
            tex: None,
            noise_tex: None,
            cov_tex: None,
            cloud: None,
            noise_cache: None,
            info: vec!["改任一参数，停手 0.25 s 后自动重算。".to_string()],
            err: None,
            cov_verdict: String::new(),
            z_range: (0.0, 1.0),
            noise_sigma: 0.0,
            frames: 60,
            gen_job: None,
            last_batch: None,
            dirty: true,
            last_edit: None,
        }
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.last_edit = Some(Instant::now());
    }

    /// 默认形状的幅值（未覆盖时用它显示）。
    fn default_height(&self) -> f32 {
        shape_of(ShapeKind::ALL[self.kind_idx], self.lx_mm as f64).amp_mm as f32
    }

    /// 当前形状规格。
    ///
    /// 三个"自动"互不影响：`height_auto` 管幅值、`r_auto` 管曲率半径、
    /// `floor_auto` 管是否按最低点对齐台面。全都自动时与 `shape_of` 完全一致
    /// （这就是 `fieldcheck` 逐位相同的那条路径）。
    fn spec(&self) -> ShapeSpec {
        let mut s = shape_of(ShapeKind::ALL[self.kind_idx], self.lx_mm as f64);
        s.lx_mm = self.lx_mm as f64;
        s.ly_mm = self.ly_mm as f64;
        if !self.height_auto {
            s.amp_mm = self.height_mm as f64;
        }
        if !self.r_auto && self.r_mm > 0.0 {
            s.r_mm = self.r_mm as f64;
        }
        s.wave_mm = self.wave_mm.max(1.0) as f64;
        s.step_w_mm = self.step_w_mm.max(0.5) as f64;
        if ShapeKind::ALL[self.kind_idx] == ShapeKind::Stl {
            s.stl = self.stl.clone();
        }
        if !self.floor_auto {
            s.align_floor(self.floor_mm as f64, 81);
        }
        s
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.poll_gen(ctx);

        if self.dirty {
            let ready = self
                .last_edit
                .map(|t| t.elapsed() >= DEBOUNCE)
                .unwrap_or(true);
            if ready {
                self.dirty = false;
                self.recompute(ctx);
            } else {
                // 还在防抖窗口里：下一帧再看（否则要等用户再动一次鼠标）
                ctx.request_repaint_after(DEBOUNCE);
            }
        }

        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            // **参数栏必须先占固定宽度**。
            //
            // 之前写成 `ScrollArea::vertical().auto_shrink([false, false])`：
            // `auto_shrink(false)` 的语义是"不收缩、占满可用空间"，在水平布局里
            // 它会吃掉整条宽度 —— 后果有两个，看起来像两件事但其实是同一个：
            //   ① 参数栏被它撑到全宽，右侧画布被挤没（"参数栏不见了"）；
            //   ② 参数栏内部的 `ui.available_width()` 返回的是**全窗口宽**
            //      而不是 450，于是滑块被拉到整窗宽（"对齐范围错"）。
            //
            // 所以这里用 `allocate_ui_with_layout` 明确划出 `PANEL_W` 的地盘：
            // 参数栏内部的 `available_width()` 从此恒为 450，`row()` 的两端对齐
            // 只在参数栏内生效。`auto_shrink([false, false])` 保留在 ScrollArea 上——
            // 此时它占的是已划好的 450，正合适。
            ui.allocate_ui_with_layout(
                egui::vec2(PANEL_W, h),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(PANEL_W);
                    egui::ScrollArea::vertical()
                        .id_salt("sim_lab_params")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_width(PANEL_W);
                            self.params(ui);
                        });
                },
            );
            ui.separator();
            self.canvas(ui);
        });
    }

    // ======================================================================
    // 参数台
    // ======================================================================

    fn params(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading("仿真实验");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("复位全部").clicked() {
                    let d = Self::new();
                    // 保留线程数与批次状态：这两项不属于"形状/视位参数"
                    let (threads, gen_job, last_batch) =
                        (self.threads, self.gen_job.take(), self.last_batch.clone());
                    *self = d;
                    self.threads = threads;
                    self.gen_job = gen_job;
                    self.last_batch = last_batch;
                    self.mark_dirty();
                }
            });
        });
        ui.label("改参数自动出图；点「生成批次」写进 Data_Warehouse。");
        ui.add_space(6.0);

        self.group_shape(ui);
        ui.add_space(4.0);
        self.group_view(ui);
        ui.add_space(4.0);
        self.group_plan(ui);
        ui.add_space(4.0);
        self.group_noise(ui);
        ui.add_space(4.0);
        self.group_batch(ui);
        ui.add_space(6.0);

        for line in self.info.clone() {
            ui.label(line);
        }
        if let Some(e) = &self.err {
            let e = e.clone();
            ui.colored_label(egui::Color32::from_rgb(220, 90, 90), e);
        }
        ui.label("色标：工件按深度着色（近红远蓝），桌面灰、无表面黑。");
        ui.label("预览零文件：图只在内存里转纹理，不落盘。");
    }

    /// 一行：固定宽标签 + 填满剩余宽度的控件（两端对齐）。
    fn row<R>(ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui, f32) -> R) -> R {
        ui.horizontal(|ui| {
            ui.add_sized([LABEL_W, 20.0], egui::Label::new(label));
            let w = ui.available_width().max(60.0);
            add(ui, w)
        })
        .inner
    }

    /// 分组标题 + 右侧「复位」。
    fn group_header(ui: &mut egui::Ui, title: &str, reset: &mut bool) {
        ui.horizontal(|ui| {
            ui.strong(title);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("复位").clicked() {
                    *reset = true;
                }
            });
        });
    }

    fn group_shape(&mut self, ui: &mut egui::Ui) {
        let mut reset = false;
        ui.group(|ui| {
            Self::group_header(ui, "① 工件", &mut reset);
            let d = Self::new();
            let mut changed = false;
            let kind = ShapeKind::ALL[self.kind_idx];

            // ---------- 种类 ----------
            {
                let mut idx = self.kind_idx;
                Self::row(ui, "形状", |ui, w| {
                    egui::ComboBox::from_id_salt("shape_kind")
                        .width(w)
                        .selected_text(ShapeKind::ALL[idx].label_zh())
                        .show_ui(ui, |ui| {
                            for (i, k) in ShapeKind::ALL.iter().enumerate() {
                                ui.selectable_value(&mut idx, i, k.label_zh());
                            }
                        });
                });
                if idx != self.kind_idx {
                    self.kind_idx = idx;
                    // 换形状时把"形状特有的参数"重置为新形状的默认值：
                    // 各形状的默认幅值差 3~4 倍（波纹 0.10·a vs 台阶 0.40·a），
                    // 沿用旧值会直接出畸形工件。
                    let s = shape_of(ShapeKind::ALL[idx], self.lx_mm as f64);
                    self.height_mm = s.amp_mm as f32;
                    self.height_auto = true;
                    self.r_auto = true;
                    self.wave_mm = s.wave_mm as f32;
                    self.step_w_mm = s.step_w_mm as f32;
                    changed = true;
                }
            }

            // ---------- 长 / 宽 ----------
            if ui.checkbox(&mut self.square, "方形轮廓（长 = 宽）").changed() {
                if self.square {
                    self.ly_mm = self.lx_mm;
                }
                changed = true;
            }
            if self.square {
                changed |= Self::row(ui, "半边长（长=宽）mm", |ui, w| {
                    let mut v = self.lx_mm;
                    let r = ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut v, 10.0..=250.0).fixed_decimals(1),
                    );
                    if r.changed() {
                        self.lx_mm = v;
                        self.ly_mm = v;
                    }
                    r.changed()
                });
            } else {
                changed |= Self::row(ui, "长（x 半宽）mm", |ui, w| {
                    ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut self.lx_mm, 10.0..=250.0).fixed_decimals(1),
                    )
                    .changed()
                });
                changed |= Self::row(ui, "宽（y 半高）mm", |ui, w| {
                    ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut self.ly_mm, 10.0..=250.0).fixed_decimals(1),
                    )
                    .changed()
                });
            }

            // ---------- 形状特有参数 ----------
            // 曲率半径：鞍面 / 球冠 / 圆柱。平面、波纹、台阶没有"半径"这个概念。
            if matches!(
                kind,
                ShapeKind::Saddle
                    | ShapeKind::Dome
                    | ShapeKind::Bowl
                    | ShapeKind::CylRidge
                    | ShapeKind::CylGroove
            ) {
                let auto_r = shape_of(ShapeKind::ALL[self.kind_idx], self.lx_mm as f64)
                    .radius_mm() as f32;
                changed |= Self::row(ui, "曲率半径 R mm", |ui, w| {
                    let mut ch = false;
                    ui.horizontal(|ui| {
                        let mut v = if self.r_auto { auto_r } else { self.r_mm };
                        let r = ui.add_sized(
                            [w - 92.0, 20.0],
                            egui::Slider::new(&mut v, 30.0..=3000.0)
                                .fixed_decimals(0)
                                .logarithmic(true),
                        );
                        if r.changed() {
                            self.r_mm = v;
                            self.r_auto = false;
                            ch = true;
                        }
                        if ui.checkbox(&mut self.r_auto, "自动").changed() {
                            // 从"自动"切到"手动"时把当前推导值接过来，
                            // 否则滑块会从 0 开始跳（0 表示"用默认"，拖动前没有意义）
                            if !self.r_auto {
                                self.r_mm = auto_r;
                            }
                            ch = true;
                        }
                    });
                    ch
                });
            }

            // 幅值（自身起伏）：平面与鞍面没有这个量——鞍面的高低由 R 与长宽决定。
            if !matches!(kind, ShapeKind::Plane | ShapeKind::Saddle | ShapeKind::Stl) {
                changed |= Self::row(ui, "幅值（起伏）mm", |ui, w| {
                    let mut ch = false;
                    ui.horizontal(|ui| {
                        let mut v = if self.height_auto {
                            self.default_height()
                        } else {
                            self.height_mm
                        };
                        let r = ui.add_sized(
                            [w - 92.0, 20.0],
                            egui::Slider::new(&mut v, 0.0..=120.0).fixed_decimals(1),
                        );
                        if r.changed() {
                            self.height_mm = v;
                            self.height_auto = false;
                            ch = true;
                        }
                        if ui.checkbox(&mut self.height_auto, "默认").changed() {
                            if self.height_auto {
                                self.height_mm = self.default_height();
                            }
                            ch = true;
                        }
                    });
                    ch
                });
            }

            if kind == ShapeKind::Ripple {
                changed |= Self::row(ui, "波纹波长 λ mm", |ui, w| {
                    ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut self.wave_mm, 10.0..=400.0).fixed_decimals(1),
                    )
                    .changed()
                });
            }
            if kind == ShapeKind::Step {
                changed |= Self::row(ui, "台阶圆角宽 mm", |ui, w| {
                    ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut self.step_w_mm, 0.5..=30.0).fixed_decimals(1),
                    )
                    .changed()
                });
            }

            // ---------- STL ----------
            if kind == ShapeKind::Stl {
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("导入 STL…").clicked() {
                        self.pick_stl();
                        changed = true;
                    }
                    match &self.stl {
                        Some(f) => {
                            ui.label(format!("{}（{} 面）", f.name, f.tris));
                        }
                        None => {
                            ui.label("未导入 —— **没有工件像素**（只渲染桌面）");
                        }
                    }
                });
                if let Some(f) = self.stl.clone() {
                    ui.label(format!(
                        "X {:.0}~{:.0} mm、Y {:.0}~{:.0} mm、Z {:.0}~{:.0} mm",
                        f.x_range.0,
                        f.x_range.1,
                        f.y_range.0,
                        f.y_range.1,
                        f.z_min,
                        f.z_max
                    ));
                    if f.flatten_frac > 0.02 {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 170, 70),
                            format!(
                                "压平 {:.1}%：该部分悬垂/侧壁/内孔无法用高度场表示，批次里会是压平后的工件",
                                f.flatten_frac * 100.0
                            ),
                        );
                    } else {
                        ui.label(format!(
                            "压平 {:.1}%（高度场表示良好）",
                            f.flatten_frac * 100.0
                        ));
                    }
                }
                ui.separator();
            }

            // ---------- 两个高度 ----------
            //
            // 这是两个**独立**的量，必须分开给：
            //   · 离台面高度 = 最低点离台面（工件垫多高）；
            //   · 自身高度   = 最高点 − 最低点（工件自己有多厚）。
            // 混成一个"高度"会出现"我想把工件抬高 20 mm，结果它被压扁了"。
            changed |= Self::row(ui, "离台面高度 mm", |ui, w| {
                let mut ch = false;
                ui.horizontal(|ui| {
                    let r = ui.add_sized(
                        [w - 92.0, 20.0],
                        egui::Slider::new(&mut self.floor_mm, -20.0..=200.0).fixed_decimals(1),
                    );
                    if r.changed() {
                        self.floor_auto = false;
                        ch = true;
                    }
                    if ui.checkbox(&mut self.floor_auto, "自动").changed() {
                        ch = true;
                    }
                });
                ch
            })
            .tap(|c| {
                if *c {
                    changed = true;
                }
            });

            // 实测（由当前参数算出，只读）
            let s = self.spec();
            let (zlo, zhi) = s.z_bounds(81);
            ui.label(format!(
                "最低点 {zlo:.1} mm、最高点 {zhi:.1} mm、**自身高度 {:.1} mm**",
                (zhi - zlo).max(0.0)
            ));
            if self.floor_auto {
                ui.label("「自动」= 不动基准面（与既有实验一致）；取消勾选可按最低点对齐台面。");
            }
            let cam_gap = TABLE_Z_MM as f32 - zhi as f32;
            if cam_gap < 225.0 {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 170, 70),
                    format!("顶面离相机 {cam_gap:.0} mm < 225 mm（近端下限）"),
                );
            }

            if changed {
                self.mark_dirty();
            }
            if reset {
                self.kind_idx = d.kind_idx;
                self.lx_mm = d.lx_mm;
                self.ly_mm = d.ly_mm;
                self.square = d.square;
                self.height_auto = true;
                self.height_mm = d.height_mm;
                self.r_auto = true;
                self.wave_mm = d.wave_mm;
                self.step_w_mm = d.step_w_mm;
                self.floor_auto = true;
                self.floor_mm = d.floor_mm;
            }
        });
        if reset {
            self.mark_dirty();
        }
    }

    /// 选文件 → 读 STL → 长宽自动对齐其 bbox。
    fn pick_stl(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("STL 网格", &["stl", "STL"])
            .set_title("导入工件 STL")
            .pick_file()
        else {
            return;
        };
        match crate::sim_lab::stl::StlField::load(&path) {
            Ok(f) => {
                // 长宽直接取 STL 的投影尺寸：否则 `edge_frac` 与覆盖诊断会用错量纲
                self.lx_mm = ((f.x_range.1 - f.x_range.0) * 0.5) as f32;
                self.ly_mm = ((f.y_range.1 - f.y_range.0) * 0.5) as f32;
                self.square = (self.lx_mm - self.ly_mm).abs() < 0.5;
                self.stl = Some(std::sync::Arc::new(f));
                self.mark_dirty();
            }
            Err(e) => self.err = Some(format!("导入 STL 失败：{e:#}")),
        }
    }
    fn group_view(&mut self, ui: &mut egui::Ui) {
        let mut reset = false;
        ui.group(|ui| {
            Self::group_header(ui, "② 单视位（深度图 / 噪声图 / 点云）", &mut reset);
            let d = Self::new();
            let mut changed = false;

            changed |= Self::row(ui, "倾角 α（绕 X）°", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.alpha_deg, -30.0..=30.0).fixed_decimals(1),
                )
                .changed()
            });
            changed |= Self::row(ui, "倾角 β（绕 Y）°", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.beta_deg, -30.0..=30.0).fixed_decimals(1),
                )
                .changed()
            });
            changed |= Self::row(ui, "视距 mm", |ui, w| {
                let mut ch = false;
                ui.horizontal(|ui| {
                    // 0 = 自动。`logarithmic` 不开：150~600 的线性刻度够用，
                    // 对数会让"±10 mm 微调"变难。
                    let r = ui.add_sized(
                        [w - 92.0, 20.0],
                        egui::Slider::new(&mut self.view_dist_mm, 0.0..=600.0).fixed_decimals(0),
                    );
                    if r.changed() && self.view_dist_mm > 0.0 && self.view_dist_mm < 80.0 {
                        // 与 `single_pose` 的 80 mm 下限对齐，避免滑块停在无效值上
                        self.view_dist_mm = 80.0;
                    }
                    if r.changed() {
                        ch = true;
                    }
                    let auto = self.view_dist_mm <= 0.0;
                    let mut auto_v = auto;
                    if ui.checkbox(&mut auto_v, "自动").changed() {
                        if auto_v {
                            self.view_dist_mm = 0.0;
                        } else {
                            // 取消自动时从"当前自动值"接续，避免从 0 跳到 0
                            self.view_dist_mm =
                                (TABLE_Z_MM as f32 - self.spec().g0_mm as f32).max(80.0);
                        }
                        ch = true;
                    }
                });
                ch
            })
            .tap(|c| {
                if *c {
                    changed = true;
                }
            });

            changed |= Self::row(ui, "分辨率", |ui, w| {
                let mut idx = self.size_idx;
                egui::ComboBox::from_id_salt("sim_size")
                    .width(w)
                    .selected_text(SIZES[idx].2)
                    .show_ui(ui, |ui| {
                        for (i, s) in SIZES.iter().enumerate() {
                            ui.selectable_value(&mut idx, i, s.2);
                        }
                    });
                if idx != self.size_idx {
                    self.size_idx = idx;
                    true
                } else {
                    false
                }
            });
            let max_t = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(8);
            changed |= Self::row(ui, "渲染线程", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.threads, 1..=max_t).fixed_decimals(0),
                )
                .changed()
            });

            if changed {
                self.mark_dirty();
            }
            if reset {
                self.alpha_deg = d.alpha_deg;
                self.beta_deg = d.beta_deg;
                self.view_dist_mm = d.view_dist_mm;
                self.size_idx = d.size_idx;
            }
        });
        if reset {
            self.mark_dirty();
        }
    }

    fn group_plan(&mut self, ui: &mut egui::Ui) {
        let mut reset = false;
        ui.group(|ui| {
            Self::group_header(ui, "③ 视位计划（覆盖热图 / 批次）", &mut reset);
            let d = Self::new();
            let mut changed = false;

            changed |= Self::row(ui, "环形视位数", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.ring_count, 1..=16).fixed_decimals(0),
                )
                .changed()
            });
            changed |= Self::row(ui, "倾角 °", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.tilt_deg, 0.0..=45.0).fixed_decimals(0),
                )
                .changed()
            });
            changed |= Self::row(ui, "视距 mm", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.dist_mm, 150.0..=500.0).fixed_decimals(0),
                )
                .changed()
            });
            changed |= Self::row(ui, "站位", |ui, w| {
                let mut idx = self.station_idx;
                egui::ComboBox::from_id_salt("sim_stations")
                    .width(w)
                    .selected_text(["单站", "栅格 2×2", "栅格 3×3"][idx])
                    .show_ui(ui, |ui| {
                        for (i, s) in ["单站", "栅格 2×2", "栅格 3×3"].iter().enumerate() {
                            ui.selectable_value(&mut idx, i, *s);
                        }
                    });
                if idx != self.station_idx {
                    self.station_idx = idx;
                    true
                } else {
                    false
                }
            });

            // 视距下限提示：225 mm（Gemini 近端）+ 半边长 + 余量
            let need = 225.0 + self.lx_mm.max(self.ly_mm) as f64;
            if (self.dist_mm as f64) < need {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 170, 70),
                    format!(
                        "视距偏近：工件近侧边缘会低于 Gemini 225 mm 近端。建议 ≥ {:.0} mm",
                        need
                    ),
                );
            }
            ui.label(format!(
                "共 {} 个视位（{} × 环 {}）",
                self.plan().len(),
                match self.station_idx {
                    0 => 1,
                    1 => 4,
                    _ => 9,
                },
                self.ring_count
            ));

            if changed {
                self.mark_dirty();
            }
            if reset {
                self.ring_count = d.ring_count;
                self.tilt_deg = d.tilt_deg;
                self.dist_mm = d.dist_mm;
                self.station_idx = d.station_idx;
            }
        });
        if reset {
            self.mark_dirty();
        }
    }

    fn group_noise(&mut self, ui: &mut egui::Ui) {
        let mut reset = false;
        ui.group(|ui| {
            Self::group_header(ui, "④ 噪声预览", &mut reset);
            let d = Self::new();
            let mut changed = false;

            changed |= Self::row(ui, "噪声档", |ui, w| {
                let mut idx = self.noise_mode_idx;
                egui::ComboBox::from_id_salt("sim_noise_mode")
                    .width(w)
                    .selected_text(NOISE_NAMES[idx])
                    .show_ui(ui, |ui| {
                        for (i, n) in NOISE_NAMES.iter().enumerate() {
                            ui.selectable_value(&mut idx, i, *n);
                        }
                    });
                if idx != self.noise_mode_idx {
                    self.noise_mode_idx = idx;
                    true
                } else {
                    false
                }
            });
            changed |= Self::row(ui, "σ 倍率", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.sigma_scale, 0.1..=3.0).fixed_decimals(2),
                )
                .changed()
            });
            changed |= Self::row(ui, "帧序号", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.noise_frame, 0..=59).fixed_decimals(0),
                )
                .changed()
            });

            ui.label(format!(
                "名义 σ = {:.2} mm（只缩放时序 σ，不改飞点/层跳变幅度）",
                self.noise_sigma
            ));
            ui.label("噪声图按 M1：640×400 生成 → 上采样到所选分辨率。");

            if changed {
                self.mark_dirty();
            }
            if reset {
                self.noise_mode_idx = d.noise_mode_idx;
                self.sigma_scale = d.sigma_scale;
                self.noise_frame = d.noise_frame;
            }
        });
        if reset {
            self.mark_dirty();
        }
    }

    fn group_batch(&mut self, ui: &mut egui::Ui) {
        let mut reset = false;
        ui.group(|ui| {
            Self::group_header(ui, "⑤ 生成批次（Data_Warehouse）", &mut reset);
            let root = data_warehouse_root();
            ui.label("落盘位置（规定，不可改）：");
            ui.label(root.display().to_string());
            ui.label("目录名 mv_sim_<场景>_<视位表>_<日期>_<时刻>，tag=multiview_sim_*");

            let mut changed = false;
            changed |= Self::row(ui, "每视位帧数", |ui, w| {
                ui.add_sized(
                    [w, 20.0],
                    egui::Slider::new(&mut self.frames, 1..=120).fixed_decimals(0),
                )
                .changed()
            });
            if changed {
                self.mark_dirty();
            }

            let spec = self.batch_spec();
            ui.label(spec.summary());

            match &self.gen_job {
                Some(j) => {
                    let frac = if j.total_views == 0 {
                        0.0
                    } else {
                        j.done_views as f32 / j.total_views as f32
                    };
                    ui.add(egui::ProgressBar::new(frac).text(format!(
                        "{}/{} 视位，剩余约 {:.0}s",
                        j.done_views, j.total_views, j.eta_s
                    )));
                    let last = j.last.clone();
                    let el = j.started.elapsed().as_secs_f64();
                    ui.label(last);
                    ui.label(format!("已用 {el:.0} s"));
                }
                None => {
                    if ui.button("生成批次").clicked() {
                        self.start_gen();
                    }
                }
            }
            if let Some(b) = &self.last_batch {
                let b = b.clone();
                ui.label(format!("上次完成：{b}"));
            }
        });
        if reset {
            self.frames = Self::new().frames;
            self.mark_dirty();
        }
    }

    // ======================================================================
    // 画布
    // ======================================================================

    fn canvas(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                for (i, n) in VIEW_NAMES.iter().enumerate() {
                    ui.selectable_value(&mut self.view_idx, i, *n);
                }
                if self.view_idx == 3 {
                    ui.checkbox(&mut self.cloud_by_depth, "按深度着色");
                }
            });
            ui.separator();

            match self.view_idx {
                0 => {
                    let t = self.tex.clone();
                    self.image_with_legend(ui, t, Some((self.z_range, "近", "远 (mm)")), None);
                }
                1 => {
                    let t = self.noise_tex.clone();
                    self.image_with_legend(ui, t, Some((self.z_range, "近", "远 (mm)")), None);
                }
                2 => {
                    let v = self.cov_verdict.clone();
                    let t = self.cov_tex.clone();
                    self.image_with_legend(ui, t, None, Some(v));
                }
                _ => {
                    let pc = self.cloud.clone();
                    self.view3d
                        .draw(ui, [0.0, 0.0, 40.0], 140.0, &[], None, &[], pc.as_ref());
                }
            }
        });
    }

    /// 图 + 右侧图例标尺（**图占满剩余空间，图例固定宽**）。
    ///
    /// `zr` 有值画深度色标（近红远蓝）；无值时画覆盖色标（0 次红 → max 绿）。
    fn image_with_legend(
        &mut self,
        ui: &mut egui::Ui,
        tex: Option<egui::TextureHandle>,
        zr: Option<((f32, f32), &str, &str)>,
        caption: Option<String>,
    ) {
        if let Some(c) = &caption {
            ui.label(c);
        }
        let Some(tex) = tex else {
            ui.add_space(40.0);
            ui.label("还没有图。检查左侧参数，或看下方错误信息。");
            return;
        };
        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            // ---- 图：占满除图例外的宽度 ----
            let img_w = (ui.available_width() - LEGEND_W - 16.0).max(80.0);
            ui.allocate_ui_with_layout(
                egui::vec2(img_w, h),
                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                |ui| {
                    let (tw, th) = (tex.size()[0] as f32, tex.size()[1] as f32);
                    let avail = (ui.available_size() - egui::vec2(16.0, 16.0))
                        .max(egui::vec2(1.0, 1.0));
                    // 等比放大到刚好塞进画布：**不设 1:1 上限**，否则窗口一大就留白
                    let scale = (avail.x / tw).min(avail.y / th).max(0.01);
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(
                        tex.id(),
                        egui::vec2(tw * scale, th * scale),
                    )));
                },
            );
            // ---- 图例 ----
            Self::legend(ui, h, zr);
        });
    }

    /// 纵色标：上端 = 第一个标签，下端 = 第二个。
    fn legend(ui: &mut egui::Ui, h: f32, zr: Option<((f32, f32), &str, &str)>) {
        let bar_h = (h - 40.0).max(60.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(LEGEND_W, bar_h), egui::Sense::hover());
        let painter = ui.painter_at(rect);
        let bar_w = 18.0;
        let bar = egui::Rect::from_min_size(
            egui::pos2(rect.left() + 6.0, rect.top()),
            egui::vec2(bar_w, rect.height()),
        );
        // 分 64 段画渐变（比 mesh 简单，且足够平滑）
        const N: usize = 64;
        for k in 0..N {
            let f0 = k as f32 / N as f32;
            let f1 = (k + 1) as f32 / N as f32;
            // 上 = 值大（近/绿），下 = 值小（远/红）：翻转成显示顺序
            let t = 1.0 - (f0 + f1) * 0.5;
            let (r, g, b) = match zr {
                Some(_) => ramp(t),
                None => coverage_color(t),
            };
            let col = egui::Color32::from_rgb(r, g, b);
            let y0 = bar.top() + bar.height() * f0;
            let y1 = bar.top() + bar.height() * f1;
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(bar.left(), y0), egui::pos2(bar.right(), y1)),
                0.0,
                col,
            );
        }
        painter.rect_stroke(
            bar,
            0.0,
            egui::Stroke::new(1.0, egui::Color32::from_gray(90)),
            egui::StrokeKind::Inside,
        );

        // 刻度文字：5 个位置
        let font = egui::FontId::proportional(11.0);
        let dim = egui::Color32::from_gray(190);
        let (lo, hi) = match zr {
            Some(((a, b), _, _)) => (a, b),
            None => (0.0, 100.0),
        };
        for k in 0..=4 {
            let f = k as f32 / 4.0;
            let y = bar.top() + bar.height() * f;
            let v = hi + (lo - hi) * f; // 上端是 hi
            let txt = if zr.is_some() {
                format!("{v:.0}")
            } else {
                format!("{:.0}", v / 100.0)
            };
            painter.text(
                egui::pos2(bar.right() + 4.0, y),
                egui::Align2::LEFT_CENTER,
                txt,
                font.clone(),
                dim,
            );
            painter.line_segment(
                [egui::pos2(bar.right(), y), egui::pos2(bar.right() + 3.0, y)],
                egui::Stroke::new(1.0, egui::Color32::from_gray(120)),
            );
        }
        if let Some((_, top_lbl, bot_lbl)) = zr {
            painter.text(
                egui::pos2(bar.left(), bar.top() - 12.0),
                egui::Align2::LEFT_BOTTOM,
                top_lbl,
                font.clone(),
                dim,
            );
            painter.text(
                egui::pos2(bar.left(), bar.bottom() + 12.0),
                egui::Align2::LEFT_TOP,
                bot_lbl,
                font,
                dim,
            );
        } else {
            painter.text(
                egui::pos2(bar.left(), bar.top() - 12.0),
                egui::Align2::LEFT_BOTTOM,
                "多",
                egui::FontId::proportional(11.0),
                dim,
            );
            painter.text(
                egui::pos2(bar.left(), bar.bottom() + 12.0),
                egui::Align2::LEFT_TOP,
                "盲",
                egui::FontId::proportional(11.0),
                dim,
            );
        }
    }

    // ======================================================================
    // 计算
    // ======================================================================

    fn plan(&self) -> Plan {
        let pitch = 2.0 * self.lx_mm.max(self.ly_mm) as f64 + 10.0;
        let stations = match self.station_idx {
            0 => StationLayout::Single,
            1 => StationLayout::Raster {
                nx: 2,
                ny: 2,
                pitch_mm: pitch,
            },
            _ => StationLayout::Raster {
                nx: 3,
                ny: 3,
                pitch_mm: pitch,
            },
        };
        Plan::build(
            ViewPattern::Ring {
                count: self.ring_count,
                tilt_deg: self.tilt_deg as f64,
                dist_mm: self.dist_mm as f64,
            },
            stations,
        )
    }

    fn single_pose(&self, spec: &ShapeSpec) -> Pose {
        // 视距：`view_dist_mm = 0` 表示自动 —— 相机固定在桌面以上
        // `TABLE_Z_MM`，于是`dist = TABLE_Z_MM − g0`（老行为，逐位不变）。
        // 手动给值则相机高度随之变化（`g0 + dist`），可做"拉远/贴近"的实验。
        let dist = if self.view_dist_mm > 0.0 {
            self.view_dist_mm as f64
        } else {
            (TABLE_Z_MM - spec.g0_mm).max(80.0)
        };
        pose_aim(
            spec.g0_mm,
            dist,
            self.alpha_deg as f64,
            self.beta_deg as f64,
        )
    }

    fn recompute(&mut self, ctx: &egui::Context) {
        self.err = None;
        self.info.clear();

        let cfg = crate::config::config();
        let intr = match Intr640::from_cfg(cfg.as_ref()) {
            Ok(i) => i,
            Err(e) => {
                self.err = Some(format!("读内参失败：{e:#}"));
                return;
            }
        };
        let (w, h, size_name) = SIZES[self.size_idx];
        let spec = self.spec();

        // ---------- 几何：深度图 + 点云 ----------
        let pose = self.single_pose(&spec);
        let t0 = Instant::now();
        let (view, stat) = render_shape_par(&spec, &pose, &intr, w, h, self.threads);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.z_range = z_range_of(&view);
        self.tex = Some(depth_texture(ctx, &view, self.z_range, "sim_lab_depth"));
        self.cloud = Some(view_to_cloud(&view, &pose, &intr, self.cloud_by_depth));
        self.info.push(format!(
            "{size_name}：{ms:.1} ms，桌面 {:.0}%、相干 {:.0}%、回退 {}",
            stat.desk as f64 / (w * h) as f64 * 100.0,
            stat.hint as f64 / (w * h) as f64 * 100.0,
            stat.fallback
        ));
        self.info.push(format!(
            "深度范围 {:.1}~{:.1} mm，点云 {} 点",
            self.z_range.0,
            self.z_range.1,
            self.cloud.as_ref().map(|c| c.pts.len()).unwrap_or(0)
        ));

        // ---------- 噪声图 ----------
        self.recompute_noise(ctx, &spec, &pose, &intr, w, h);

        // ---------- 覆盖诊断 ----------
        let plan = self.plan();
        let poses: Vec<Pose> = plan
            .views
            .iter()
            .map(|v| to_pose(&v.spec, spec.g0_mm, v.station_xy))
            .collect();
        let t1 = Instant::now();
        // 覆盖诊断用 640 口径算（判遮挡只看结构），快 4 倍
        let rep: CoverageReport = coverage::diagnose(
            &spec,
            &poses,
            &intr,
            640,
            400,
            CoverageCfg::default(),
            self.threads,
        );
        let cov_ms = t1.elapsed().as_secs_f64() * 1000.0;
        self.cov_tex = Some(coverage_texture(ctx, &spec, &rep));
        self.cov_verdict = format!(
            "{} 视位、{} 表面点、覆盖 {:.1}%、多视 {:.1}%、盲点 {}、{cov_ms:.0} ms → {}",
            plan.len(),
            rep.points,
            rep.cover_frac() * 100.0,
            rep.multi_frac() * 100.0,
            rep.unseen,
            rep.verdict()
        );
        self.info.push(format!("覆盖诊断：{cov_ms:.0} ms"));
    }

    /// 噪声图：M1（640 生成 → 上采样）+ 引擎缓存。
    fn recompute_noise(
        &mut self,
        ctx: &egui::Context,
        spec: &ShapeSpec,
        pose: &Pose,
        intr: &Intr640,
        w: usize,
        h: usize,
    ) {
        let mode = NOISE_MODES[self.noise_mode_idx.min(5)];
        if mode == NoiseMode::Clean {
            self.noise_tex = self.tex.clone();
            self.noise_sigma = 0.0;
            return;
        }
        // 只要几何/档位/视位变了就重建引擎（`new` 里算的是该视位的 σ 场与风险场）
        // `g0_mm` 必须在 key 里：它改的是工件位置（几何），不是噪声参数。
        // 漏了它会出现"抬高工件后，噪声图还是旧位置的"。
        let key = format!(
            "{:?}|{:.3}|{:.3}|{:.3}|{}|{:.2}|{:.2}|{:.2}|{}",
            spec.kind,
            spec.half_mm,
            spec.amp_mm,
            spec.g0_mm,
            self.noise_mode_idx,
            self.sigma_scale,
            self.alpha_deg,
            self.beta_deg,
            self.noise_frame
        );
        // 帧序号不进 key：只改帧号应当复用引擎。但缓存已推过头时要重建。
        let geom_key = key.rsplit_once('|').map(|(a, _)| a).unwrap_or(&key);

        let need_new = match &self.noise_cache {
            None => true,
            Some(c) => !c.key.starts_with(geom_key) || c.frames > self.noise_frame + 1,
        };

        if need_new {
            let t0 = Instant::now();
            let (rv640, _) = render_shape_par(spec, pose, intr, 640, 400, self.threads);
            let mut model = NoiseModel::for_mode(mode);
            model.sigma_med_mm *= self.sigma_scale as f64;
            self.noise_sigma = model.sigma_med_mm;
            let eng = NoiseEngine::new(model, &rv640.z, &rv640.kind, 20_261_228);
            self.noise_cache = Some(NoiseCache {
                key: geom_key.to_string(),
                eng,
                frames: 0,
            });
            self.info
                .push(format!("噪声引擎重建：{:.0} ms", t0.elapsed().as_secs_f64() * 1000.0));
        }

        let Some(cache) = self.noise_cache.as_mut() else {
            return;
        };
        let target = self.noise_frame + 1;
        let t1 = Instant::now();
        while cache.frames < target {
            let d = cache.eng.next_depth();
            cache.frames += 1;
            if cache.frames == target {
                let up = if w == crate::sim_lab::LW && h == crate::sim_lab::LH {
                    d
                } else {
                    bilinear_upsample(&d, crate::sim_lab::LW, crate::sim_lab::LH, w, h)
                };
                self.noise_tex = Some(codes_texture(ctx, &up, w, h, self.z_range, "sim_lab_noise"));
            }
        }
        self.info.push(format!(
            "噪声帧 {} 推进：{:.0} ms",
            self.noise_frame,
            t1.elapsed().as_secs_f64() * 1000.0
        ));
    }

    // ======================================================================
    // 批次
    // ======================================================================

    fn batch_spec(&self) -> BatchSpec {
        let plan = self.plan();
        BatchSpec {
            // **传完整形状**：只传 `kind + 半径` 会把 UI 里调好的长宽、曲率、
            // 幅值、波长、STL、离台面高度全丢掉，批次与覆盖热图就不是同一个工件。
            shape: self.spec(),
            pattern: plan.pattern,
            stations: plan.stations,
            frames: self.frames,
            mode: NOISE_MODES[self.noise_mode_idx.min(5)],
            seed: 20_261_228,
            threads: self.threads,
            w: 848,
            h: 530,
            scene: "indoor".to_string(),
            layout: "ring".to_string(),
            note: "仿真数据（解析几何 + 标定噪声），不是实机采集；禁止当实机证据使用"
                .to_string(),
        }
    }

    fn start_gen(&mut self) {
        if self.gen_job.is_some() {
            return;
        }
        let spec = self.batch_spec();
        let root = data_warehouse_root();
        let cfg = crate::config::config();
        let intr = match Intr640::from_cfg(cfg.as_ref()) {
            Ok(i) => i,
            Err(e) => {
                self.err = Some(format!("读内参失败：{e:#}"));
                return;
            }
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let total = spec.view_count();
        std::thread::spawn(move || {
            let mut f = |p: crate::sim_lab::batch::Progress| {
                let _ = tx.send(GenMsg::P(p));
            };
            let r = batch::run(&spec, &root, &intr, Some(&mut f));
            let _ = tx.send(GenMsg::Done(r.map_err(|e| format!("{e:#}"))));
        });
        self.gen_job = Some(GenJob {
            rx,
            started: Instant::now(),
            last: "启动中…".to_string(),
            done_views: 0,
            total_views: total,
            eta_s: 0.0,
        });
    }

    fn poll_gen(&mut self, ctx: &egui::Context) {
        let Some(job) = self.gen_job.as_mut() else {
            return;
        };
        let mut finished: Option<Result<BatchResult, String>> = None;
        loop {
            match job.rx.try_recv() {
                Ok(GenMsg::P(p)) => match p {
                    crate::sim_lab::batch::Progress::Start {
                        views,
                        frames,
                        est_s,
                    } => {
                        job.total_views = views;
                        job.eta_s = est_s;
                        job.last = format!("开始：{views} 视位 × {frames} 帧，预计 {est_s:.0} s");
                    }
                    crate::sim_lab::batch::Progress::ViewStart { idx, label } => {
                        job.last = format!("视位 {idx}（{label}）渲染中…");
                    }
                    crate::sim_lab::batch::Progress::ViewDone {
                        idx,
                        depth_med_mm,
                        valid_frac,
                        elapsed_s,
                        eta_s,
                    } => {
                        job.done_views = idx + 1;
                        job.eta_s = eta_s;
                        job.last = format!(
                            "视位 {idx} 完成：深度中位 {depth_med_mm:.1} mm、有效率 {valid_frac:.3}、已用 {elapsed_s:.0} s"
                        );
                    }
                    crate::sim_lab::batch::Progress::Finish { dir, elapsed_s } => {
                        job.last = format!("提交：{dir}（{elapsed_s:.0} s）");
                    }
                },
                Ok(GenMsg::Done(r)) => {
                    finished = Some(r);
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    finished = Some(Err("生成线程异常退出（无结果）".to_string()));
                    break;
                }
            }
        }
        ctx.request_repaint_after(Duration::from_millis(120));

        if let Some(r) = finished {
            self.gen_job = None;
            match r {
                Ok(res) => self.last_batch = Some(batch::result_line(&res)),
                Err(e) => self.err = Some(format!("生成失败：{e}")),
            }
        }
    }
}

// ==========================================================================
// 颜色与纹理
// ==========================================================================

/// 工件像素的深度范围（mm）。桌面不参与色标，否则色标被 281.7 拉平。
fn z_range_of(v: &RenderView) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for i in 0..(v.w * v.h) {
        if v.kind[i] != 2 {
            continue;
        }
        let z = v.z[i];
        if z.is_finite() {
            lo = lo.min(z);
            hi = hi.max(z);
        }
    }
    if lo > hi {
        (0.0, 1.0)
    } else if (hi - lo).abs() < 1e-3 {
        (lo - 1.0, hi + 1.0)
    } else {
        (lo, hi)
    }
}

/// 蓝 → 青 → 绿 → 黄 → 红。`t=1` 是近（红）。
fn ramp(t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    let stops = [
        (0.00f32, (40u8, 70u8, 200u8)),
        (0.25, (40, 190, 210)),
        (0.50, (70, 200, 90)),
        (0.75, (240, 200, 60)),
        (1.00, (220, 60, 50)),
    ];
    for k in 1..stops.len() {
        if t <= stops[k].0 {
            let (t0, c0) = stops[k - 1];
            let (t1, c1) = stops[k];
            let u = (t - t0) / (t1 - t0).max(1e-6);
            let mix = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * u) as u8;
            return (mix(c0.0, c1.0), mix(c0.1, c1.1), mix(c0.2, c1.2));
        }
    }
    let c = stops[stops.len() - 1].1;
    (c.0, c.1, c.2)
}

/// 覆盖热图色标：`t=1` 是多次可见（绿），`t=0` 是盲点（红）。
fn coverage_color(t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        let u = t / 0.5;
        ((210.0 - 40.0 * u) as u8, (60.0 + 100.0 * u) as u8, 55)
    } else {
        let u = (t - 0.5) / 0.5;
        ((170.0 - 130.0 * u) as u8, (160.0 + 90.0 * u) as u8, (55.0 - 15.0 * u) as u8)
    }
}

/// 深度图 → 纹理。原始值不动，颜色只在显示时算。
fn depth_texture(
    ctx: &egui::Context,
    v: &RenderView,
    zr: (f32, f32),
    name: &str,
) -> egui::TextureHandle {
    let mut rgba = vec![0u8; v.w * v.h * 4];
    let span = (zr.1 - zr.0).max(1e-3);
    for i in 0..(v.w * v.h) {
        let px = match v.kind[i] {
            2 => {
                let t = 1.0 - ((v.z[i] - zr.0) / span).clamp(0.0, 1.0);
                let (r, g, b) = ramp(t);
                [r, g, b, 255]
            }
            1 => [56, 58, 66, 255],
            _ => [12, 12, 14, 255],
        };
        rgba[i * 4..i * 4 + 4].copy_from_slice(&px);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([v.w, v.h], &rgba);
    ctx.load_texture(name, img, egui::TextureOptions::NEAREST)
}

/// `u16` 码值图 → 纹理（0 = 无效 → 黑）。噪声图用。
fn codes_texture(
    ctx: &egui::Context,
    codes: &[u16],
    w: usize,
    h: usize,
    zr: (f32, f32),
    name: &str,
) -> egui::TextureHandle {
    let mut rgba = vec![0u8; w * h * 4];
    let span = (zr.1 - zr.0).max(1e-3);
    for i in 0..(w * h) {
        let px = if codes[i] == 0 {
            [12, 12, 14, 255]
        } else {
            let mm = codes[i] as f32 * 0.1;
            let t = 1.0 - ((mm - zr.0) / span).clamp(0.0, 1.0);
            let (r, g, b) = ramp(t);
            [r, g, b, 255]
        };
        rgba[i * 4..i * 4 + 4].copy_from_slice(&px);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    ctx.load_texture(name, img, egui::TextureOptions::NEAREST)
}

/// 覆盖热图 → 纹理（参数域网格，61×61）。
fn coverage_texture(
    ctx: &egui::Context,
    spec: &ShapeSpec,
    rep: &CoverageReport,
) -> egui::TextureHandle {
    // **格子数必须等于覆盖采样的网格数**（`CoverageCfg::grid_n`，默认 41）。
    // 采到的点是 `grid_n × grid_n` 个，画到更细的网格上会有一多半格子落空、
    // 保持 `u16::MAX` 哨兵，显示成"轮廓外"的黑点 —— 看起来像工件被打了一堆洞。
    let n = rep.cfg.grid_n.clamp(8, 512);
    let hm = coverage::heatmap(spec, rep, n);
    let kmax = hm.max().max(1) as f32;
    let mut rgba = vec![0u8; n * n * 4];
    for j in 0..n {
        for i in 0..n {
            let c = hm.cells[j * n + i];
            let px = if c == u16::MAX {
                [30, 32, 38, 255]
            } else {
                let f = (c as f32 / kmax).clamp(0.0, 1.0);
                let (r, g, b) = coverage_color(f);
                [r, g, b, 255]
            };
            rgba[(j * n + i) * 4..(j * n + i) * 4 + 4].copy_from_slice(&px);
        }
    }
    // 参数域 y 向上、纹理 y 向下：不翻转会让形状上下镜像
    let mut flipped = vec![0u8; n * n * 4];
    for j in 0..n {
        let src = (n - 1 - j) * n * 4;
        let dst = j * n * 4;
        flipped[dst..dst + n * 4].copy_from_slice(&rgba[src..src + n * 4]);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([n, n], &flipped);
    ctx.load_texture("sim_lab_coverage", img, egui::TextureOptions::NEAREST)
}

/// 深度图 → 点云（反投影到 p 系，mm）。
///
/// 848×530 ≈ 45 万点，egui 每帧重建 mesh 会卡死，所以按 [`CLOUD_MAX_PTS`] 自适应降采样。
fn view_to_cloud(v: &RenderView, pose: &Pose, intr: &Intr640, by_depth: bool) -> PointCloud {
    let (fx, fy, cx, cy) = intr.at(v.w, v.h);
    let valid = (0..(v.w * v.h)).filter(|i| v.kind[*i] > 0).count();
    let stride = ((valid as f64 / CLOUD_MAX_PTS as f64).sqrt().ceil() as usize).max(1);
    let zr = z_range_of(v);
    let span = (zr.1 - zr.0).max(1e-3);

    let mut pts = Vec::with_capacity(valid / (stride * stride) + 16);
    let mut colors = Vec::with_capacity(pts.capacity());
    for y in (0..v.h).step_by(stride) {
        for x in (0..v.w).step_by(stride) {
            let i = y * v.w + x;
            let kind = v.kind[i];
            if kind == 0 {
                continue;
            }
            let g = v.z[i] as f64;
            if !g.is_finite() || g <= 0.0 {
                continue;
            }
            // 反投影：q 是相机系坐标，z 轴朝前
            let q = nalgebra::Vector3::new(
                (x as f64 - cx) / fx * g,
                (y as f64 - cy) / fy * g,
                g,
            );
            let p = pose.c + pose.r * q;
            pts.push([p.x as f32, p.y as f32, p.z as f32]);
            if by_depth {
                let t = 1.0 - ((v.z[i] - zr.0) / span).clamp(0.0, 1.0);
                let (r, gg, b) = ramp(t);
                colors.push(egui::Color32::from_rgb(r, gg, b));
            } else {
                colors.push(if kind == 2 {
                    egui::Color32::from_rgb(150, 200, 220)
                } else {
                    egui::Color32::from_rgb(70, 74, 82)
                });
            }
        }
    }
    PointCloud {
        pts,
        colors,
        color: egui::Color32::from_rgb(150, 200, 220),
        size_px: 2.0,
    }
}

/// 小工具：对 `&mut bool` 做副作用，避免在闭包里重复写 `if *c { changed = true }`。
trait Tap {
    fn tap(self, f: impl FnOnce(&mut Self)) -> Self;
}

impl Tap for bool {
    fn tap(mut self, f: impl FnOnce(&mut Self)) -> Self {
        f(&mut self);
        self
    }
}
