//! 统一配置模块。
//! - 所有字段都带 `#[serde(default, deny_unknown_fields)]`，配置文件只写想覆盖的项也能解析；
//! - **唯一内置基线是仓库根目录的 `config.json`**（`include_str!` 编进 exe），**只用于比对**：
//!   默认值仍是手写的 `Default` 实现（不能用它反序列化，理由见下面 `EMBEDDED_CONFIG_JSON`），
//!   由单测逐键与这份基线核对，保证"代码默认值"与"现场配置"不会漂成两套键；
//! - 缺文件/写坏时回退到这份基线并打印**一条**告警（不 panic）；
//! - `deny_unknown_fields`：键名拼错会当场报错，而不是静默用默认值继续跑；
//! - `validate()` 对自相矛盾的参数组合给出明确告警（dt 与控制周期不一致等）。

#![allow(clippy::approx_constant)]

use std::{env, path::PathBuf, sync::{Arc, OnceLock, RwLock}};
use serde::{Deserialize, Serialize};

/// 编进 exe 的那份现场配置（只用于**比对**，不参与默认值构造）。
///
/// 为什么不用它反序列化出 `Default`：serde 的容器级 `#[serde(default)]` 在解析前会先
/// 调 `Default::default()` 再覆盖字段，于是「Default → 解析 JSON → Default」会自锁
/// （表现为启动即卡死、无任何报错，实测踩过一次）。所以默认值仍是手写，由单测
/// `embedded_baseline_matches_config_json` 逐字段比对，保证两边不会悄悄漂移。
pub const EMBEDDED_CONFIG_JSON: &str = include_str!("../config.json");

pub const SERVO_FREQUENCY: f64 = 125.0;                                                 // 伺服下发频率（Hz），必须与 `libjaka::JAKA_FREQUENCY` 相同
pub const SERVO_DT: f64 = 1.0 / SERVO_FREQUENCY;                                        // 伺服流的标准时间步（= 1/125 = 8ms）
pub const A5_JOINT_MIN: [f64; 6] = [-6.2832, -1.48, -3.05, -1.48, -6.2832, -6.2832];    // JAKA A5 的真实关节限位（来自 asserts/jaka/jaka_a5.urdf）
pub const A5_JOINT_MAX: [f64; 6] = [6.2832, 4.628, 3.05, 4.62, 6.2832, 6.2832];

// 运行参数结构体定义
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AppConfig {
    pub paths: PathsConfig,                                                             // 轨迹文件路径参数
    pub planning: PlanningConfig,                                                       // 轨迹规划参数
    pub execution: ExecutionConfig,                                                     // 轨迹执行参数
    pub analysis: AnalysisConfig,                                                       // 实机记录分析参数
    pub simulink: SimulinkConfig,                                                       // 仿真参数
    // 工具坐标系参数
    pub tool: ToolConfig,                                                               // 当前工具编号（0 = 不加载工具）
    // 视觉伺服参数（附录 E §6.4）
    pub vision: VisionConfig,                                                           // 相机标定 / 目标板 / 跟随限制
    /// 可视化前端的过程快照（期 2）：关时 3.2 的输出与结果逐字不变。
    pub ui: UiConfig,
}

/// 可视化前端开关（附录 N §9.1）。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct UiConfig {
    /// 过程快照（20 阶段）落盘。默认**开**，与现场 `config.json` 同档。
    ///
    /// 关掉时所有入口立刻返回：不建目录、不写文件，`3.2` 的终端输出与结果逐字不变。
    /// 现场数据量大、不想每跑一次建面都留一份 trace 时再关。兜底值跟着现场走：
    /// 否则一次读盘失败就会静默把排查用的快照全停掉，看的人还以为是"这一步没问题"。
    pub trace_enable: bool,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            trace_enable: true,
        }
    }
}

/// 工具坐标系参数。
///
/// 工具的具体位姿不写在这里：内置标称参数在 `src/tool/frame.rs::builtin_tools()`，
/// 现场标定结果在 `tool_calibration.json`（同编号时优先于内置值）。
/// 这里只保留"当前用哪个工具"。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolConfig {
    pub active_id: u8,                                                                  // 工具编号：0 = 不加载工具，1 = 法兰 Z +200mm（内置），其余后续添加
}

// ==========================================================================
// 视觉伺服参数（附录 E §6.4）
//
// 口径说明（与附录 E §2 一致）：
// - **长度一律 mm**，姿态一律四元数 `[qx, qy, qz, qw]`，内部计算用 rad 但配置里角度写"度"；
// - 所有数值都从 config 注入，`src/vision/` 内不硬编码（与 `servo_*` 注入 `libjaka::ServoConfig` 同口径）。
// - 未标定的量用 `Option` 表达：`None` = 还没标，任何依赖它的功能必须显式报错，
//   不允许"用 0 凑合"（全 0 的内参/四元数在数学上是非法的，静默使用只会得到看似正常的错结果）。
// ==========================================================================

/// 视觉伺服总参数（`config.json` 的 `vision` 段）。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionConfig {
    /// 标定是否已完成。**3 个在线功能（复位 / 录制 / 跟随）都要求它为 true**。
    pub calib_done: bool,
    /// 棋盘格标定板（单相机 PnP 与内参标定共用）
    pub target: VisionTargetConfig,
    /// 相机：数据源 + 内参 + 手眼 + 固定延迟
    pub camera: VisionCameraConfig,
    /// 板居中：自动内参 / 自动手眼 / 视位样本的前置精修（粗居中靠人工摆放）
    pub center: VisionCenterConfig,
    /// 目标运动限制（§7.1）
    pub limits: VisionLimitsConfig,
    /// 视野软限（"能不动就不动"的触发判据）
    pub fov: VisionFovConfig,
    /// 录制时的周期性追赶
    pub chase: VisionChaseConfig,
    /// 实时跟随的缓冲三态
    pub queue: VisionQueueConfig,
    /// 实时跟随的滚动参考生成
    pub refgen: VisionRefgenConfig,
    /// 实时跟随的关节指令平滑（一阶低通）
    pub follow: VisionFollowConfig,
    /// 默认复位目标；`None` 时回退 `poses["1"].rel_pose`（§5.3.1）
    pub default_rel_pose: Option<[f64; 7]>,
    /// 视觉录制的后处理
    pub record: VisionRecordConfig,
    /// 目标复位（闭环 / 停滞 / 闸门 / 安全阀）参数
    pub reset: VisionResetConfig,
    /// 工作面建系 `T_b_p` 的稳定性判据（附录 F §4.4）
    pub plane: VisionPlaneConfig,
    /// 工作面圆孔（圆形黑点）检测参数
    pub hole: VisionHoleConfig,
    /// 目标检测后端：神经网络（位置+分类解耦）或手写（经典）
    pub detect: VisionDetectConfig,
    /// 识别取帧落盘（原图 + 侧车 JSON，供神经网络训练/复盘）
    pub capture: VisionCaptureConfig,
    /// 跨视位校准（平面通道 + 孔通道的联合修正）
    pub stitch: VisionStitchConfig,
    /// 紧固件障碍建模（掩膜半径 / 障碍半径 / 加性高度余量 / 螺柱缺省）
    pub screw: VisionScrewConfig,
}

/// 板居中（自动内参 / 自动手眼 / `2.5` 视位样本的前置精修）。
///
/// **粗居中靠人工摆放**：这里只允许小范围修正，单步与累计都有预算；超了居中就停手，
/// 提示人工把板摆到画面中央附近，不会为了追大误差把臂和相机拖出视野。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionCenterConfig {
    /// 单步平移上限（mm）
    pub step_cap_mm: f64,
    /// 累计平移上限（mm）：整个居中过程允许走的总距离
    pub total_cap_mm: f64,
    /// 单步姿态上限（度）：只修倾斜，不追绕光轴 roll
    pub step_cap_deg: f64,
    /// 累计姿态上限（度）
    pub total_cap_deg: f64,
    /// 闭环最多迭代几次：**先摆正、再对中**，一次运行要覆盖这两段
    pub max_iters: usize,
}

impl Default for VisionCenterConfig {
    fn default() -> Self {
        Self {
            step_cap_mm: 20.0,
            total_cap_mm: 80.0,
            step_cap_deg: 5.0,
            total_cap_deg: 20.0,
            max_iters: 10,
        }
    }
}

/// 工作面建系判据：任一项不过就**不落盘**。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionPlaneConfig {
    /// 连拍帧数（平均降噪 √N）
    pub frames: usize,
    /// 至少要有多少帧参与平均
    pub min_frames: usize,
    /// 帧间 T_ci_p 平移极差上限（mm）
    pub spread_mm: f64,
    /// 帧间姿态极差上限（deg）
    pub spread_deg: f64,
    /// 重投影 RMS 上限（px）
    pub rms_px: f64,
    /// `2.5` 自动遍历时每个位姿平均的帧数。
    ///
    /// 比手动的 10 帧多：跨视位反解对**重复性**敏感（同一视位的 10 帧平均只到 ~1.8mm/0.5°，
    /// 而 `grade` 要求 C6 残差 ≤ 0.2°），加帧数是降噪最直接的手段（√N）。
    pub auto_frames: usize,
    /// **单帧质量门（比 `rms_px` 严）**：`2.5` 采集时 `rms` 超这个值就跳过该视位。
    ///
    /// `rms_px`（1.0）是"这一帧根本不能用"的硬失败；这里是"能用但会污染 C6"的软门。
    /// 实测（EXP-42/45）：`rms 0.5~0.7px` 的坏帧会把 `fit_c6` 残差从 0.5° 抬到 1.3°，
    /// 而正常帧是 0.09~0.23px。
    pub outlier_rms_px: f64,
    /// **离群平移门**：某视位的 `T_b_p` 与建系基准差超过这个值（mm）就跳过。
    ///
    /// 板在采集期间固定，所以任何视位都该贴近基准；实测正常帧 0.9~4.9mm，
    /// 坏帧（如 `img_010`）到 10mm。
    pub outlier_mm: f64,
    /// **离群旋转门**：同上，单位度。
    pub outlier_deg: f64,
}

impl Default for VisionPlaneConfig {
    fn default() -> Self {
        Self {
            frames: 20,
            min_frames: 15,
            spread_mm: 0.5,
            spread_deg: 0.2,
            rms_px: 1.0,
            auto_frames: 20,
            outlier_rms_px: 0.30,
            outlier_mm: 6.0,
            outlier_deg: 1.20,
        }
    }
}

/// 圆孔（圆形黑点）检测参数：工作点先按"圆孔"建模。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionHoleConfig {
    /// 二值化阈值；0 = Otsu 自动
    pub threshold: u8,
    pub min_area_px: usize,
    pub max_area_px: usize,
    /// 圆度 4πA/P² 下限（1.0 = 完美圆），**已接线**：`obs_session` 把它塞进
    /// `feature_detect::KindCfg.min_roundness`，手写检测器的"圆孔"判据读它。
    ///
    /// 0.82 是现场调出来的值；调低会把椭圆/六边形标记也算成孔（孔是最严判据，
    /// 一旦判成孔就不会再落到别的类型上）。神经网络后端不用这个门槛（它按分割面积/质量分筛）。
    pub min_roundness: f64,
    /// 连拍帧数（多帧平均 + 极差过滤）
    pub frames: usize,
    /// 单个孔至少要出现多少帧才算数（不够的当反光/阴影剔掉；自动夹到 `frames` 以内）
    pub min_frames: usize,
    /// 质量分下限（0~1）
    pub min_quality: f64,
    /// 半径相对中位数的允许偏差比例：偏离超过这个比例的孔剔除（0 = 不筛尺寸）
    pub radius_tol_ratio: f64,
}

impl Default for VisionHoleConfig {
    fn default() -> Self {
        Self {
            threshold: 0,
            min_area_px: 30,
            max_area_px: 200_000,
            min_roundness: 0.82,
            frames: 10,
            min_frames: 3,
            min_quality: 0.5,
            radius_tol_ratio: 0.3,
        }
    }
}

/// 目标检测后端（`vision.detect` 段）。
///
/// 两套检测器输出同一个 `Vec<FeatureObs>`：神经网络（位置 2 类分割 + 32×32 ROI 分类，
/// 见 `vision/detect_nn.rs`）与手写（经典，`vision/feature_detect.rs`）。切换只影响
/// "像素 → 结构"这一步，投影 / 归并 / 筛查 / 落盘完全一致。模型由 `train/` 下的脚本
/// 训练并导出 ONNX；`vision_nn` feature 关闭时自动回退手写。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionDetectConfig {
    /// 默认后端：`"nn"` 神经网络（3.2 默认）/ `"hand"` 手写（经典）
    pub backend: String,
    /// 位置模型 ONNX（2 类：背景 / 前景）
    pub pos_model: String,
    /// 分类模型 ONNX（32×32 输入、6 类）。空 = 不做分类，类型统一写 `"point"`
    pub cls_model: String,
    /// 前景概率阈值
    pub fg_thresh: f64,
    /// 最小前景面积（640×400 输入尺度的像素）
    pub min_area_px: usize,
    /// 分类置信度下限：低于它时保留位置、类型记 `"point"`
    pub min_cls_conf: f64,
}

impl Default for VisionDetectConfig {
    fn default() -> Self {
        Self {
            backend: "nn".to_string(),
            pos_model: "train/models/pos_unet.onnx".to_string(),
            cls_model: "train/models/cls_roi.onnx".to_string(),
            fg_thresh: 0.5,
            min_area_px: 12,
            min_cls_conf: 0.3,
        }
    }
}

/// 识别取帧落盘（`vision.capture` 段）。
///
/// `3.2`/`3.3` 每次识别把**原图**与**旁挂侧车 JSON**（检测器当时的像素坐标/半径/类型）
/// 写到 `paths.vision_calib_dir/capture/`——**所有批次共用一个目录**，文件名带时间戳与全局编号
/// （`cap_<YYYYMMDD_HHMMSS>_<编号>.png`），供神经网络训练与失败复盘。
/// 只写检测结果，不改任何几何口径；写盘失败只打印一次、不影响识别主流程。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionCaptureConfig {
    /// 是否保存（默认开；现场数据量大时可关）
    pub enable: bool,
    /// 每批最多保存多少帧
    pub max_frames: usize,
    /// 落盘目录；空 = `<paths.vision_calib_dir>/capture`（再空则相对 `vision_calib/capture`）
    pub dir: String,
}

impl Default for VisionCaptureConfig {
    fn default() -> Self {
        Self {
            enable: true,
            max_frames: 10,
            dir: String::new(),
        }
    }
}

/// 跨视位校准：平面通道（多次重解 `T_b_p`）与孔通道（重叠孔）的联合修正。
///
/// 两条通道估计同一个偏移，但观测不同——平面给完整 6 参数（含倾斜），孔只给面内 3 参数
/// （倾斜对孔坐标的灵敏度只有 `D·δθ·tan φ`，噪声下不可信）。所以合并规则是
/// **面内信孔、倾斜信平面**，不是把两个结果平均。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionStitchConfig {
    /// 重叠孔匹配门限（mm）：本批孔与历史批孔的距离小于它就认作同一个孔
    pub overlap_tol_mm: f64,
    /// 半径一致性（相对差）：超过就不认作同一个孔（斜视会让半径系统性变大 `1/cos φ`）
    pub radius_tol_ratio: f64,
    /// 最少重叠孔数：3 个才能定面内刚体，4 个起才有冗余判残差
    pub min_overlap: usize,
    /// 留一验证残差放行线（mm）
    pub ok_mm: f64,
    /// 留一验证残差报警线（mm）：超过要提示，但不阻断写入
    pub warn_mm: f64,
    /// 平面样本最多保留多少个（超出丢最旧的）
    pub max_batches: usize,
    /// 反解手眼旋转误差至少要几个样本（含基准）
    pub c_min_batches: usize,
    /// `3.2` 里"板在场"的检测帧数：取这么多帧做一次 PnP，成功就用板当锚（含倾斜）
    pub board_try_frames: usize,
    /// 基准孔锚的匹配门限（mm）：比普通重叠更严——锚错了整批都偏
    pub anchor_tol_mm: f64,
    /// 基准孔锚的半径相对差门限
    pub anchor_radius_ratio: f64,
    /// 用 `G(T)` 外推时的最大位置差（mm）：超过就不预测（外推不可信）
    pub extrap_max_mm: f64,
    /// 用 `G(T)` 外推时的最大姿态差（deg）
    pub extrap_max_deg: f64,
    /// 6 参数分级的**残差门槛**（度）。
    ///
    /// 现场跨视位重复性约 0.4°，留 0.2 时 C6 永远降级到 3（只信旋转）；
    /// 想让它在噪声水平上判 6，就放到 0.5——代价是外推误差也跟着有这个量级。
    pub grade_residual_deg: f64,
}

impl Default for VisionStitchConfig {
    fn default() -> Self {
        Self {
            overlap_tol_mm: 2.0,
            radius_tol_ratio: 0.35,
            min_overlap: 4,
            ok_mm: 0.3,
            warn_mm: 0.5,
            max_batches: 24,
            c_min_batches: 4,
            board_try_frames: 5,
            anchor_tol_mm: 1.0,
            anchor_radius_ratio: 0.15,
            extrap_max_mm: 150.0,
            extrap_max_deg: 15.0,
            grade_residual_deg: 0.2,
        }
    }
}

/// 棋盘格标定板：`cols`/`rows` 是**内角点数**（12×9 格的板 = 11×8 个内角点）。
///
/// 板的外形尺寸 = `(cols+1) × square_mm` 与 `(rows+1) × square_mm`；板区排除窗口
/// 还要各向外半格（原点在左下格中心），见 [`VisionTargetConfig::board_window_mm`]。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionTargetConfig {
    pub cols: u32,
    pub rows: u32,
    /// 单个格子的边长（mm）
    pub square_mm: f64,
    /// 板的厚度（mm）：目标点在板正面，PnP 解到板背面时要补偿
    pub board_thickness_mm: f64,
    /// 板区排除窗口的外扩量（mm）：板在基准面 `p` 系的占地再向四周放大这么多。
    /// 板格是异物、不是工件特征，所以宁可排大一点；`3.3` 的板区判据用它。
    pub board_margin_mm: f64,
}

impl VisionTargetConfig {
    /// 板区排除窗口 `(u0, u1, v0, v1)`，单位 mm，在基准面 `p` 系。
    ///
    /// 板外形 = `(cols+1)×square × (rows+1)×square`；原点在**左下格中心**，
    /// 所以板左/下边缘各在 `−square/2`，右/上边缘在 `(cols+1)×square − square/2`。
    /// 再四周外扩 `board_margin_mm`。
    pub fn board_window_mm(&self) -> (f64, f64, f64, f64) {
        let sq = self.square_mm.max(0.0);
        let half = sq * 0.5;
        let m = self.board_margin_mm.max(0.0);
        let u1 = (self.cols as f64 + 1.0) * sq - half;
        let v1 = (self.rows as f64 + 1.0) * sq - half;
        (-half - m, u1 + m, -half - m, v1 + m)
    }
}

/// 紧固件（螺钉 / 螺母 / 螺柱）障碍建模参数（`config.json` 的 `vision.screw`）。
///
/// **`table_path` 与那四个派生量当前未接线（改了不生效）**：`vision/screw_table.rs` 只被
/// 它自己的单测驱动，生产链没有调用点。字段留着是为了不动现场已有配置。
/// 掩膜那三项（`mask_enable` / `mask_min_radius_mm` / `mask_dilate_mm`）**是接线的**，
/// `3.2` 建面时整块挖掉检出的小块（`vision/surface_scan.rs`）。
///
/// 三个派生量各管一件事，别合并：
/// - `mask_inflate_mm`：**深度掩膜**半径相对头径的外扩，要盖住边缘飞点与无效区
/// - `radius_scale`：**安全门**用的障碍半径倍数，保守外扩
/// - `height_margin_mm`：**加性**高度余量。乘性（`2h`）在沉头这种 `h≈0` 的件上会归零
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionScrewConfig {
    /// **当前未接线（改了不生效）**：紧固件尺寸表路径（绝对路径最稳：双击 exe 时 cwd 是
    /// `target/release/examples`）。
    ///
    /// `vision/screw_table.rs` 只被它自己的单测调用，生产链（`3.2` 建面、执行端安全门）
    /// 没有调用点，所以这张表和下面四个派生量都不参与任何判据。
    pub table_path: String,
    /// **当前未接线（改了不生效）**：掩膜外扩（mm）。`vision/screw_table.rs` 里有个同名同义的
    /// 字段，但那是它自己的 `ScrewCfg`，本字段没有任何代码转进去。
    pub mask_inflate_mm: f64,
    /// **当前未接线（改了不生效）**：障碍半径倍数（相对头径的一半）
    pub radius_scale: f64,
    /// **当前未接线（改了不生效）**：障碍高度加性余量（mm）
    pub height_margin_mm: f64,
    /// **当前未接线（改了不生效）**：螺柱缺省凸起 = 该倍数 × 同规格螺母高度
    pub stud_nut_factor: f64,
    /// `3.2` 建面用 **RGB 特征掩膜**：同一批帧里检出的小块（螺钉头/孔的轮廓）整块挖掉，
    /// 不让它们把工作面顶起来。`false` = 不做掩膜（按裸点云建面，等价于掩膜之前的旧行为）
    pub mask_enable: bool,
    /// 掩膜最小半径（mm）：检出轮廓的等效半径再小也按这个包成圆
    pub mask_min_radius_mm: f64,
    /// 掩膜外扩（mm）：盖住轮廓边缘飞点与深度无效区
    pub mask_dilate_mm: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionCameraConfig {
    /// `"network"`（独立 IP 相机/取帧服务）、`"local"`（本地文件/目录），
    /// 或 `"orbbec"`（USB 直连 Orbbec Gemini 305，走 SDK 的 C API）
    pub source: String,
    /// 网络取帧服务地址 `host:port`（附录 §6.4 未列，但不配就没法取帧）
    pub addr: String,
    /// 本地数据源：文件路径或目录（目录 = 按文件名顺序逐帧喂，便于离线回放）
    pub device: String,
    // Orbbec 彩色流的取流参数（附录 F §4）。
    // **这三个值必须与 `intrinsics` 标定时用的分辨率/帧率一致**：改了宽高就要重标内参，
    // 否则 PnP 会拿错尺子，结果"看起来正常但尺度全错"。
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// 相机内参（张正友标定产物）；`None` = 未标定
    pub intrinsics: Option<CameraIntrinsics>,
    /// 相机在法兰系下的位姿 `[x,y,z(mm), qx,qy,qz,qw]`；`None` = 未标定（eye-in-hand 的 `T_f_ci`）
    pub to_flange: Option<[f64; 7]>,
    /// 相机到帧的固定延迟（采集 + 编码 + 传输，ms）：只做常数补偿，不参与滤波
    pub latency_const_ms: u64,
    /// 深度流与深度增强（Orbbec 专用；其他源忽略）
    pub depth: CameraDepthConfig,
}

/// 深度流开关与"用深度修正板位姿倾斜"的参数。
///
/// **总开关 `enable`**：`false` = 不请求深度流、`Frame.depth` 恒为 `None`，算法与"只用彩色"
/// 完全一致；`true` = 请求深度流（D2C 硬件对齐，对齐后与彩色 1280×800 1:1）并在
/// [`crate::vision::average_observation`] 里用深度平面修正 `T_ci_p` 的倾斜。
///
/// **只修倾斜、不动面内**：板 PnP 的退化方向是倾斜与距离（重投影看不出来），孔位对倾斜
/// 只有二阶灵敏度；面内 3 参数（θ、tx、ty）仍由 PnP/孔通道给。见附录 H §10.10。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CameraDepthConfig {
    /// 是否请求深度流（**只控流，不控算法**）。
    ///
    /// 默认 `true`：与"没加深度增强之前"逐位一致——流一直开着、只是没人用。
    /// 改 `false` 才真正关流（省带宽、关 IR 投射器，但灰度可能因失去红外补光变暗）。
    pub stream: bool,

    /// **向 SDK 请求的深度流宽度**（像素）。默认 `848`（与现场 `config.json` 同档）。
    ///
    /// 这个值**不是**最终帧宽度：开了 D2C 硬件对齐后，帧会被重投影成彩色分辨率
    /// （`vision.camera.width`），实际宽高由 `take_depth` 动态读取。所以它只影响
    /// **双目视差在哪一档分辨率上算**——而这决定深度精度：`δz = z²/(fB)·δd`，
    /// 请求 640×480 时 SDK 要把原生 1280×800 的视差图降采样，`δd` 折算到毫米翻倍
    /// （640 视口 12.34 mm/px、1280 视口 6.17 mm/px）。
    ///
    /// `Gemini 305` 的深度流官方支持 `1280×800 / 1280×720 / 848×530 / 848×480 / 640×480`
    /// 五档（见产品规格书 4.4 节的表）。**默认取 848×530，不要改回 1280×800**：
    /// 这台相机上「彩色 1280×800 MJPG + 深度请求 1280×800 + 硬件 D2C」直接开不起来
    /// （`ob_pipeline_start_with_config` 报 `Current stream profile is not support
    /// hardware d2c process`，见 `examples/_depth_combo.rs` 的组合实测）；848×530 这一档
    /// 能开、能对齐，深度帧再被 D2C 重投影成彩色分辨率。
    /// **改动前务必 A/B**：同一场景两种配置各采 40 帧，比空场（`e11_empty_field.m`）
    /// 的 rms 与块均值，别只看图上清不清楚。
    pub stream_width: u32,

    /// 深度流请求高度。默认 `530`。见 [`Self::stream_width`]。
    pub stream_height: u32,
    /// 是否**应用**深度：`false` 时哪怕流开着也一次都不进深度分支
    pub enable: bool,
    /// 只控"是否应用"：留着 `enable=true, apply_pose=false` 做开流不修位姿的对照
    pub apply_pose: bool,
    /// 拟合平面所需的**有效深度点**下限（少于它就不修，回退 PnP）
    pub min_points: usize,
    /// 深度平面拟合残差上限（mm）；板面不平时会超
    pub max_rms_mm: f64,
    /// 深度法向与 PnP 法向的夹角上限（°）；超了说明深度不可信（或板被挡住），不修
    pub max_tilt_deg: f64,
    /// 修正权重 0~1：0 = 不修，1 = 法向完全采用深度；0.5 = 折中
    pub blend: f64,
    /// 是否在 `3.2` 孔识别时用深度检查孔周围（环形）的 z 与局部法向
    pub apply_hole: bool,
    /// 环形采样的内半径（×孔像素半径）：从孔边缘略外起，避开黑孔本身的深度空洞
    pub ring_inner: f64,
    /// 环形采样的外半径（×孔像素半径）
    pub ring_outer: f64,
    /// 环形采样的角度分度数（每圈这么多方向）
    pub ring_dirs: usize,
    /// 环形有效深度点下限（少于它就不判定）
    pub min_ring_points: usize,
    /// **当前未接线（改了不生效）**：孔心在 p 系的 `z` 允许偏差（mm）；超了说明孔不在
    /// 工作面上（台阶/凹陷/凸起）。它和下面那条倾斜容差都没有读取点，只在 `validate()`
    /// 里要求为正——当留档用，未参与判据。
    pub hole_z_tol_mm: f64,
    /// **当前未接线（改了不生效）**：孔周围局部法向与工作面法向的夹角允许值（°）；
    /// 超了说明孔在斜面/倒角上。同样只留档，未参与判据。
    pub hole_tilt_tol_deg: f64,
    /// **基准面下多深算"不属于工件"**（mm，负数）：高度场低于它的像素置 0（不参与台阶/
    /// 域识别），点云反投影也剔除它们（不进入融合）。
    ///
    /// 默认 `-5.0`：地面、远处背景、负向飞点都在这以下，留 5mm 余量给基准面拟合误差与
    /// 工件负向起伏。调小（接近 0）会连工件本身的负向起伏一起剔；调大（−20 附近）会让
    /// 地面混进点云，把自适应跳变量的 P2 拉到几百毫米外（实测 jump 永远撞上限）。
    pub below_base_exclude_mm: f64,
    /// `3.2` 相机深度建面的**时域降噪段数** `n`：把取到的帧按观测时间切成 `n` 段。
    ///
    /// 两级时域的**后一级**：段内先做鲁棒均值（[`Self::frames_per_segment`]），再把 `n` 段的
    /// 结果逐像素**平均**。鲁棒均值先按 MAD 剔掉离群值、再对剩下的求平均，随机噪声已经在
    /// 段内按 √`m` 压过一轮，段间平均再压 √`n`。
    ///
    /// 顺序不能倒：平均不是鲁棒估计，先平均会被单个飞点拉偏；先剔除后平滑才是正解。
    /// `0` 或 `1` = 不做段间平均（只剩段内鲁棒均值）。
    pub temporal_segments: usize,
    /// `3.2` 相机深度建面的**每段帧数** `m`：单段帧数，总帧数 = `n × m`。
    ///
    /// `m` 越大，段内鲁棒均值的样本越多：MAD 的尺度估计更稳，被剔离群值后剩下的样本也更多，
    /// 噪声按 √`m` 下降。`n` 越大，段间平均降噪越强。取帧耗时 ≈ `n×m / fps`：
    /// 30fps 下 3×5=15 帧约 0.5s。
    /// `0` 或 `1` = 每段只有一帧（段内无剔除，退化成纯平均）。
    pub frames_per_segment: usize,
    /// `3.2` 相机深度建面：段内鲁棒均值的 **MAD 倍数阈值** `k`。
    ///
    /// 逐像素先算段内中值 `med` 与 `MAD = median(|v − med|) × 1.4826`（正态下等于标准差），
    /// 剔除 `|v − med| > k × MAD` 的帧，再对剩下的求平均。`k` 越小剔得越狠：留 2.5 偏保守、
    /// 3.0 是常用值（正态下约留 99.7%）、4.0 只剔明显飞点。
    ///
    /// 尺度下限按一个深度量化单位兜底：同类值占多数时 `MAD` 会算成 0，不兜底会把样本全剔光。
    /// 取 `<= 0` 时按 3.0 处理。
    pub mad_k: f64,
    /// `3.2` 相机深度建面：**深度台阶判据的窗口宽度**（像素）。
    ///
    /// 判据是 `|h(i+W) − h(i)| > scan_step_jump_mm`（`h` = 到基准面的高度），
    /// 不是相邻像素差：深度边缘的过渡被相机飞点与 D2C 对齐摊开到 5~20 像素，
    /// 相邻一阶差只剩 1~5mm，固定阈值抓不住；窗口累积差判的是"这段跨了多少"，
    /// 与过渡带有多宽无关，因此对陡台阶和缓过渡都成立。
    ///
    /// `W` 要大于最长过渡带（实测纵向 12~20px）、小于工件最小特征尺寸，否则会把工件
    /// 自身的曲面起伏当成边界。`0` 按 1 处理。
    pub scan_step_window_px: usize,
    /// `3.2` 相机深度建面：**深度台阶的跳变量下限**（mm）。
    ///
    /// 窗口两端的高度差超过它就算台阶。取工件"高出背景"的量的 60%~80%：
    /// 工件边缘距底板至少 15mm 时取 15 就能覆盖，取到接近落差本身会漏掉缓的那几条边。
    ///
    /// `scan_step_jump_auto = true` 时它是**上限**（自适应结果不超过它），
    /// `false` 时它就是固定值（老行为）。
    pub scan_step_jump_mm: f64,
    /// `3.2` 相机深度建面：台阶跳变量是否**自适应**。
    ///
    /// `true` 时不用 [`Self::scan_step_jump_mm`] 的固定值，而是按**本帧**有效像素的
    /// `h`（到基准面的高度）P2~P98 跨度定初值：`jump₀ = clamp(0.4 × Δh, 6mm, 配置值)`。
    ///
    /// 理由：固定 15mm 只对"工件高出背景 ≥15mm"的场合成立。本案马鞍面工件表面起伏
    /// 只有 20mm 时，15mm 会把工件自身的曲面切出假墙、把完整工件切成两块（离线实测：
    /// jump=15 剩 6377px、jump=8 得 22492px）。自适应让它跟着场景的**实际落差**走。
    ///
    /// 域选择失败（围不出内部 / 无满足面积门槛的域）时会**自动回退**一次，
    /// 改用 `jump₀ × 3/4` 重扫（见 `surface_scan::ray_scan_domain` 的调用点）。
    pub scan_step_jump_auto: bool,
    /// `3.2` 相机深度建面：工作面域**按墙 bbox 边长向内收缩的比例**（0~0.25）。
    ///
    /// 台阶墙两侧那圈过渡带是飞点最密的地方：边缘一个像素同时收到前景与背景的反射，
    /// 深度会在 5~20px 内从工件高度跳到背景高度，落点前后都是不可信值。收缩把这一圈
    /// 直接排除在域外，**不参与反投影**。
    ///
    /// 收缩发生在**四方向射线扫描的同时**（逐行把 `left/right`、逐列把 `top/bottom`
    /// 各内缩），所以下游（反投影、ROI 有效率、补细缝、拟合）一次全部受益，不额外遍历。
    ///
    /// 作用不是降 `rms`，而是**消系统偏置**：离线实验的对照（收缩+剔除 vs 不收缩+剔除）
    /// `rms` 几乎一样（2.35 vs 2.33mm），但常数偏置从 **1.05mm 降到 0.04mm**。
    /// 偏置会整体抬起/压低工作面，直接进工具—工件层，比 `rms` 更要命。
    ///
    /// `0` = 不收缩（老行为）。收缩后域面积会掉约 `4 × frac`，所以不要超过 0.1。
    pub domain_shrink_frac: f64,

    /// **域收缩是否按几何自适应**（`h·tanθ`），默认 `true`。
    ///
    /// 固定比例（[`Self::domain_shrink_frac`]）是按**小工件小倾角**标定的：200mm 边 × 2% = 4mm。
    /// 但斜视时侧面在**远侧**挡住一片台面，带宽是 `h·tanθ`——40mm 高的方块在 30° 时是 **23mm**，
    /// 比 4mm 大 6 倍（R36-03 A.1 实测）。这圈既不是工件顶面、也没有台面观测，留在域内就是污染。
    ///
    /// 自适应项 `h_est × tanθ`：`h_est` 取域内高度场 `P98 − P2`（R36-04 仿真里 40mm 方块与
    /// 15mm 薄板都估对；真实数据 201210 算出 38.2mm，与台面到工件顶面的真实高度一致）、
    /// `θ` 取**光轴倾斜角**（`|pose.r 第三列的 xy 分量|`，不是相机平移量）。
    ///
    /// # 追加判据：**只在域四至贴图像边界时**才真的追加（`domain_shrink_auto=true` 时内部还要过这关）
    ///
    /// 几何项补的是"斜视时工件远侧挡住的那条台面带"。但台阶墙一旦**闭合到工件真实边缘**，
    /// 那条带已被射线扫描排除，再按 `h·tanθ` 收一遍切掉的就是**工件本身**。
    /// 判据 = **域的四至**有没有一条落在图像边缘 5px 内（布尔，贴边 = 台阶墙没闭合）。
    /// 不能用"边缘像素占比"：比例被域面积稀释，单边贴边只占 1%、四边全贴也才 ~3.4%，
    /// 那道 `>8%` 的门在真实尺寸的域上永远打不开。
    ///
    /// 实测（201210 泡沫塑料，200mm 级工件完整在视场内、高 38mm、倾角 1.5~21°）：
    /// 无条件追加时单视位点云 107949 → 97517（**-9.7%**）、rms 几乎不变（0.667→0.664），
    /// 但**外推稳定性 S5 从 3.53mm 恶化到 7.05mm（+100%，告警阈值 8.0）**
    /// ——面参数域被切小，边缘外推变差。加判据后两批真实数据都不再追加（域四至离边界很远）。
    ///
    /// `false` = 只用固定比例（老行为，与加判据后的效果一致）。
    pub domain_shrink_auto: bool,
    /// `3.2` 相机深度建面：域内**按 z 分层**剔掉背景/桌面时，两层之间的最小高差（mm）。
    ///
    /// 域选择只保证"每行/列的墙之间"，不保证"墙之间只有工件"：画面里若还有桌面边缘、
    /// 反光假墙、画面边界这些**更外侧的墙**，域会一路扩到它们那里，于是域内同时含工件
    /// 与桌面两层。离线实测：域里混进 **20%~34%** 的桌面、两层相差
    /// **12.7~18.7mm**，后果是全场 `rms` 3.3~8.9mm 而主体 `rms` 只有 1.5mm。
    ///
    /// 判据用整域的 Otsu 阈值把 `z` 一分二，两层均值差 ≥ 本值才真的分层，
    /// 然后只保留**离相机近的那一层**（工件立在背景上）的**最大连通域**。
    ///
    /// **调大** = 更保守（只剔掉明显分层的东西）；**调小** = 更激进（连工件自身的
    /// 起伏都可能被切开——马鞍面工件 z 跨度 38mm，设到 10mm 以下就会误伤）。
    /// `0` = 关闭分层（老行为）。
    pub domain_layer_gap_mm: f64,
    /// `3.2` 相机深度建面：域内分层后**必须保留的最小面积比例**（0.1~1.0）。
    ///
    /// 最后一道保护：分层会切掉一部分像素，如果切完只剩不到这个比例，说明
    /// "被切掉的其实是工件主体"（Otsu 在鞍形上把鞍切成了两半），此时**不做分层**、
    /// 宁可留着污染也不要把工件删掉半块。`0.4` 意味着切掉超过 60% 就放弃。
    pub domain_layer_min_keep: f64,

    /// NURBS 全局拟合的**曲率惩罚系数**（相对正规方程对角均值的倍数）。`0` = 关闭。
    ///
    /// 惩罚的是控制网的二阶差分 `c[i−1] − 2c[i] + c[i+1]`，也就是曲率——它只抑制
    /// "不该有的起伏"，对整体平移与倾斜严格无偏。
    ///
    /// **当前默认 `3.0`**：按**绝对精度**口径选（200803 离线 A/B `_p0_ab` / `_lam_proxy`）——
    /// λ=0 的 3D RMS 5.797 / z 2.910mm，λ=3 的 3.525 / 1.791mm，λ=10 的 3.034 / 1.824mm。
    /// 内部 rms 反而 λ=0 最好（1.353 vs 1.429）：那是拟合残差，看不到外推与偏置，
    /// **不能拿内部指标选 λ**。Hilbert 固定顺序 + 残差剔除 + 精炼后做的 λ×cap 扫描
    /// （离线，24770 点）也印证同一件事：λ=0 内部最优、λ 越大 rms 与离群越差
    /// （λ=1：1.6360/1.5441/3.29%；λ=10：1.6911/1.5623/4.88%；λ=15：1.7275/1.5801/5.66%）。
    /// 历史上默认 10 是为小样本下控制网在数据点之间摆动（旧数据曲面 rms 3.375/5.384→2.250/2.293mm）；
    /// 现在拟合链带 Hilbert 固定顺序 + 残差剔除 + 精炼，需要正则化时取 1~3 即可。
    /// 范围 0~100；50 以上会把马鞍面的真实曲率也削平（旧实测 50→3.095、100→3.245mm）。
    pub nurbs_curv_k: f64,

    /// **曲率惩罚自适应倍率上限**：`k_eff = curv_k · clamp((σ_body/1.2mm)^1.5, 0.15, 本值)`。
    ///
    /// 自适应按初审面的主体残差 `σ_body` 缩放曲率惩罚系数，噪声大时往上抬；本值是这条抬升的
    /// 上界。**设 `1.0` 即"噪声大时不加强、只在干净数据上减弱"**；下限 0.15 由实现夹住。
    /// 默认 `1.5`。仅当 `nurbs_curv_k > 0` 时起作用（λ=0 时曲率惩罚整个关掉，谈不到倍率；
    /// λ 扫描中 cap 1.0 与 1.5 的 rms 差 ≤0.012mm，属次要因素）。
    pub curv_factor_cap: f64,

    /// 多视位融合前的**低可信点 σ̂ 门限**（mm）：`point_sigma_mm` 大于它的点不进融合。
    /// `0` = 关闭；离线可用 `multiview_observe::set_fuse_sigma_gate_mm` 显式覆盖（覆盖优先）。
    /// **默认 `10.0`**：离线三场景×门限对比（3×10、Hilbert 序）里 gate=10 让 200803 全部组
    /// rms 1.6568→1.5761（λ=10）/ 1.3881（λ=0），过滤组 1.6816→1.5710 / 1.4314；
    /// gate=5 对全部组变坏（剔后点太少）、gate=15 改善小；泡沫塑料 σ̂ 中位 1.05~1.53mm 不受影响。
    pub fuse_sigma_gate_mm: f64,

    /// 多视位融合前的**相机深度窗口**（占全场景中位深度的比例）：
    /// `|z_cam − 中位| / 中位 > 本值` 的点不进融合。
    ///
    /// 背景/桌面与工件在**相机深度**上差 10%~30%，而融合的分格统计只看 `p` 系高度、
    /// 分不开这两层（`σ̂` 中位数被抬到 9~13mm 主因）。离线 A/B（200803，`_p0_ab`）：
    /// `0.15`（中位 258.9mm → 窗口 220.0~297.7mm）剔 770 点（1.2%），
    /// z 向 RMS 2.910→2.160mm、z 最大偏差 31.3→4.9mm；**单独用**时 3D 口径略变差
    /// （点云 xy 覆盖收缩、边缘外推变远），必须与 [`Self::fuse_consist_gate_k`] 一起用。
    /// `0` = 关闭。
    pub fuse_depth_window_frac: f64,

    /// 多视位融合前的 σ̂ 门限**按保留率反解**：`> 0` 时忽略 [`Self::fuse_sigma_gate_mm`]，
    /// 取 σ̂ 分布的第 `keep_frac` 分位作门限（`0.40` = 保留 40% 最稳的点）。
    ///
    /// 离线实测（200803，`_p0_ab`）：深度分层后 σ̂ 分布右偏（P50=11.83、P85=19.92mm），
    /// 按 P85 取门限反而比固定 10mm 更松；按保留 40% 反解得 10.04mm，与本场景固定 10mm
    /// 等价，但可跨场景自适应（泡沫塑料 σ̂ 中位 1~1.5mm 时不会误伤）。
    /// `0` = 关闭（用固定门限）。
    pub fuse_sigma_keep_frac: f64,

    /// 跨视位**一致性门**的倍数：格内跨视位 z 极差 `> 本值 × 全场景极差中位` 时，
    /// 剔掉偏离格中位超过 `阈值/2` 的视位观测。`0` = 关闭（退回原 `max(2mm, 3×MAD)` 判据）。
    ///
    /// 原判据在只有 2~3 视位的格上几乎不触发（200803 剔 0 个）。本判据取 `2.5` 时
    /// 200803 超限格 1679、剔 2521 点（3.9%），3D 口径 5.797→5.172mm（λ=0）、
    /// 3.525→3.489mm（λ=3），z 1.791→1.763mm。
    pub fuse_consist_gate_k: f64,

    /// **融合层多值分离**（分层）开关，在跨视位一致性门**之前**执行。
    ///
    /// 语义：`<0` = 自动（默认 `-1.0`，按域内多值率 `φ_dom` 判）；`0` = 关闭；`>0` = 固定阈值
    /// （`φ_dom > 本值` 时开）。
    ///
    /// **为什么必须在一致性门之前**：门一旦动作（`极差 > thr`），异簇已被"保留中位±thr/2"剔掉，
    /// 分层等于没做；而中位本身可能落在台面一侧，那时门保留的正是错的那层（实测踩过这个坑）。
    ///
    /// 判据 `φ_dom` = **域内**多值格 / 域内格。R36-04 实测：弧面悬空件 **17.2%**（分层有 31% 收益）、
    /// 悬空薄板 5.7%（收益 0.4%）、贴台面薄板 0.1%（收益 0）、方块 0~1.5%。
    /// 三条被实测否掉的判据（勿再试）：`med_range`（各场景同量级）、
    /// 中位对齐率 `α`（弧面反而最高 0.81）、门保留中间值比例 `β`（弧面最低 2.5%）。
    pub fuse_layer_gate_frac: f64,

    /// **自由空间剔除**的射线余量（mm）。`<0` = 自动（默认 `-1.0`，取 `3×格内极差中位`）；
    /// `0` = 关闭。
    ///
    /// 判据：站 A 看到点 P ⇒ A→P 射线全程为空。若另一站报的点 Q 落在该射线上、
    /// 且沿途更高表面 `Hmax > z(Q) + margin`，则 Q 与"A 看到了 P"矛盾 → Q 不可信。
    ///
    /// R36-02 实测（弧面悬空件）：剔 **5.8%**（101789/1762000）伪观测，域 56.9%→**61.6%**
    /// （= 真值足迹），融合 `Max|·|` **44.2→4.2mm**、`P99|·|` 21.2→2.2mm。
    pub fuse_carve_margin_mm: f64,

    /// **梯度剔除**（方形/带直角棱边工件的侧面带）。`<0` = 自动（默认 `-1.0`，按 `ρ/γ` 判）；
    /// `0` = 关闭；`>0` = 固定 `k`（`|∇z| > k × P99(|∇z|)`）。
    ///
    /// 判据（自动模式）：`ρ > 1` 且 `γ < 5%`。
    /// - `ρ = D·sinθ / sqrt(域面积/π)`：侧面**可见性**。实测 0°/15°/30° = **0.00 / 0.75 / 1.33**，
    ///   与"θ > arcsin(半宽/距离) = 19.47° 才看得到侧面"一致。小倾角下侧面一个点都没有，剔了纯误伤。
    /// - `γ` = 域内高梯度格占比。
    ///
    /// R36-03 实测（200×200×40mm 方块、30°）：剔 1394 格 = 棱边 348 + 台面 1046 + **顶面内部 0**。
    pub grad_cull_k: f64,

    /// **先融合后取域**（P3）**允许开关**：`true`（默认）= 按自动判据决定，
    /// `false` = 一律沿用"各视位先取域再融合"（老行为）。
    ///
    /// # 失败语义会变（重要）
    ///
    /// `true` 时，**取域失败不再报错**：`depth_cloud_from_frames` 返回一个 `points` 为空、
    /// `domain_failed = true` 的 `DepthScan`（只带全视场点云与粗识别结果），
    /// 由融合层"先融合后取域"接手。`false` 时失败恢复为返回 `Err`。
    ///
    /// # 自动判据（`true` 时内部还要过这一关）
    ///
    /// **主判据是"取域失败"**（`domain_failed`）：这个视位根本没取出工作面，只剩全视场点云，
    /// 单视位链路对它已无路可走。副判据是"工作面域四至贴到图像边界"（任一边落在边缘 5px 内）。
    ///
    /// 为什么以"失败"为主：仿真（`sim_lab prodcheck`，6 个平板尺寸）证明**贴边到不了**——
    /// 越界时台阶墙直接消失，`ray_scan_domain` 要求"每行最左/最右都有墙"才判内部，
    /// 于是整行不算内部、**取域在判据之前就失败**；而比例收缩又保证域至少离边界 `mx+1` 像素。
    /// 所以"贴边"只可能出现在取域失败之后，判据只能是失败本身。
    ///
    /// 端到端验证（`prodcheckmulti`）：600×200mm 平板、5 站平移覆盖，5/5 取域失败
    /// → 融合后得 xy **602×206mm**（工件真实 600×200mm）、rms **0.350mm**、离群 **0.0%**、
    /// 台面被正确剔除（有效格 z 跨度 39.0mm → 主体 4.7mm）。
    ///
    /// # 为什么必须加这道判据（实测踩过）
    ///
    /// 无条件开 P3 会把**台面**带进拟合：全视场点云含台面，而"融合后取域"的曲面连续性生长
    /// 在有噪声的真实数据上会**串联爬升**——28mm 真落差被边缘过渡带摊到 3~4 个 1mm 格上，
    /// 每格都 ≤ `tol`，于是从工件一路爬到台面。201210 实测：
    /// 主体 xy 从工件真实的 **224×216mm** 涨到 **540×380mm**、z 从 34.4~39.2mm 涨到 6.6~38.2mm，
    /// 而 rms 反而"改善"（0.667 → 0.714 区间）——**拟合台面的假象**。
    ///
    /// 已加"相对种子"绝对约束（`tol_rel = max(12mm, 6×格内极差中位)`）堵住串联爬升，
    /// 但判据仍然保留：工件没被裁断时 P3 没有任何收益，只有风险。
    ///
    /// # 代价（启用时）
    ///
    /// 全视场点云比取域后约 **×1.76**（实测 810 万 vs 107 万点），融合与拟合耗时同步上涨；
    /// 误差传播面变大（一个视位的外点会污染相邻格）。
    pub fuse_before_domain: bool,

    /// 面拟合后的**外推稳定性**告警阈值（mm）。`S5` = 面在参数域边界外推 5mm 时的 z 变化量
    /// （控制网边界差分 × 5mm/间距，四边取最大），写进 `surface` 的 diag。
    ///
    /// 离线实测：λ=0 时 200803/201210/纸盒 的 S5 = 20.9/16.3/25.6mm；λ≥3 时 0.6~3.2mm。
    /// 200803 有真值：λ=0 的 3D RMS 5.797mm、λ=3 的 3.525mm——**S5 > 8mm 即"外推失控"**。
    /// `0` = 关闭告警。
    pub s5_warn_mm: f64,

    /// **平面件的 λ**：点云平面度（到最佳拟合平面的 RMS）低于
    /// [`Self::planar_planarity_mm`] 时，用这个 λ 替代 [`Self::nurbs_curv_k`]。默认 `0.0`。
    ///
    /// 近平面件的曲率惩罚会磨掉真实存在的微小起伏（纸盒离线实测：λ=3 的 body 0.727mm、
    /// λ=0 的 0.598mm）。曲面件（马鞍面 38mm 跨度）平面度远大于阈值，不受影响。
    /// `0` = 沿用 `nurbs_curv_k`（关闭自动降 λ）。
    pub planar_curv_k: f64,
    /// **平面度阈值**（mm）：点云到最佳拟合平面的 RMS 低于它即判为平面件，改用
    /// [`Self::planar_curv_k`]。`0` = 关闭自动降 λ。
    ///
    /// 默认 `3.0`，取在纸盒与泡沫块量级（纸盒实测平面度 2.67mm、z 跨度 3.3mm 的泡沫块
    /// 约 1~2mm）：纸盒 λ=0 body 0.598 / λ=3 body 0.727，泡沫块 λ=0 rms 0.731 / λ=3 0.759——
    /// 两件都是 λ=0 更好，而鞍面（平面度几十毫米）必须 λ=3。近平面件靠
    /// [`Self::planar_curv_k`] 单独降 λ，所以阈值只要"能把平面件和鞍面分开"。
    pub planar_planarity_mm: f64,
}

/// 针孔 + 5 参数畸变（OpenCV 口径）：`fx/fy/cx/cy` 单位是像素，
/// `k1/k2/k3` 为径向、`p1/p2` 为切向畸变系数（无量纲）。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CameraIntrinsics {
    /// x 方向焦距（px）
    pub fx: f64,
    /// y 方向焦距（px）
    pub fy: f64,
    /// 主点 x（px）
    pub cx: f64,
    /// 主点 y（px）
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
    pub k3: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionLimitsConfig {
    /// 目标允许的平动速度上限（mm/s）
    pub v_max_mm_s: f64,
    /// 平动加速度上限（mm/s²）
    pub a_max_mm_s2: f64,
    /// 平动加加速度上限（mm/s³）
    pub j_max_mm_s3: f64,
    /// 角速度上限（deg/s）
    pub omega_max_deg_s: f64,
    /// 角加速度上限（deg/s²）
    pub alpha_max_deg_s2: f64,
    /// **当前未接线（改了不生效）**：目标运动曲率半径下限（mm）——太小意味着急转，
    /// PBVS 跟不上。它只随 `vision::policy::Limits` 一路传递，没有任何判据读它。
    pub min_radius_mm: f64,
    /// 末端可达工作距离（相机到目标，mm）；0 = 不检查
    pub working_dist_min_mm: f64,
    pub working_dist_max_mm: f64,
    /// 板法向与相机光轴的最大夹角（deg），设计上的姿态容限（附录 E §10 第 3 条：硬约束 ≤60°）。
    ///
    /// **当前没有任何判据读它**：只随 `vision::policy::Limits` 一路传递。PnP 的姿态退化由
    /// `pnp::solve_pnp_front_facing` 的物理先验与 GN 后的 `det≈1` 断言兜，不看这个角——
    /// 所以"板偏 60° 以上"不会在这里被拦下。要给它接判据（例如曲面接触的姿态容限），
    /// 在调用点另写（现状见附录 H §9.7.14）。
    pub normal_angle_max_deg: f64,
}

/// 视野软限（"能不动就不动"的触发判据）。
///
/// **整段当前未接线（改了不生效）**：采集/录制链里没有 FOV 软限这一步，两个字段都没有
/// 读取点（`validate()` 里也没有它们的判据检查，只剩解析）。字段留着是为了不动现场已有配置。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionFovConfig {
    /// **当前未接线（改了不生效）**：标称工作距下的视野半宽（mm）；
    /// 0 = 不启用 FOV 软限（录制时就只会"能不动就不动"）
    pub half_width_mm_at_nominal: f64,
    /// **当前未接线（改了不生效）**：上式对应的标称工作距（mm）
    pub nominal_dist_mm: f64,
}

/// 录制时"目标跑出视野就追一段"的参数。
///
/// **当前没有读者**：录制已确定为"机械臂不动、人手持板走"（见 vision/record.rs 模块头），
/// 没有自动追赶这一步。字段保留是为了不改现场已有配置——`validate()` 里那条
/// `trigger_frac <= target_frac` 的检查也一并保留，但改这些值不会影响任何行为。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionChaseConfig {
    /// 目标偏出到视野半宽的多少比例时触发追赶（0.7 = 70%）
    pub trigger_frac: f64,
    /// 追赶后回到视野的多少比例（0.3 = 留足余量，避免贴边反复触发）
    pub target_frac: f64,
    /// 追赶速度上限（mm/s）
    pub v_chase_max_mm_s: f64,
    /// 连续追赶段数上限：超过则报"目标运动超出跟随能力"
    pub max_consecutive: u32,
}

/// 实时跟随的观测缓冲三态（深度 / 积压 / 枯竭）。
///
/// **当前没有读者**：跟随只用单槽 ObsSlot（主循环 `try_take`，不许等视觉），没有队列版缓冲。
/// 字段保留是为了不改现场已有配置——不要为它们新增逻辑。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionQueueConfig {
    /// 期望缓冲深度（帧）：2~4 帧 = 16~32ms
    pub target_depth: usize,
    /// 积压判据（帧）：超过则不许跳点，只能限加速追赶或整体时间重标定
    pub backlog_threshold: usize,
    /// 枯竭超时（ms）：超过则报"视觉中断"并减速停车
    pub starve_timeout_ms: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionRefgenConfig {
    /// 滚动拟合用的观测窗口（帧）：t−2 到 t−5 这类
    pub fit_window: usize,
    /// 拟合窗口的远端偏移（帧）：往过去推几帧才开始拟合（"用延迟换平滑"）
    pub fit_delay_frames: usize,
    /// 拟合多项式阶数（3 = 三次，天然 C1 连续）
    pub poly_order: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionRecordConfig {
    /// 位姿平滑窗（点）：录制是 30fps 均匀采样，3~5 点足够（不要用分析链的 11）
    pub smooth_window: usize,
    /// 离群点判据（mm/s）：相邻点等效速度超过它视为误检；0 = 用 3σ 自适应
    pub outlier_v_mm_s: f64,
    /// 平滑前后允许的最大偏差（mm）：超过说明"磨圆了真拐角"
    pub max_smooth_dev_mm: f64,
    /// IK 解出的关节轨迹再做一遍平滑的窗（点数；0/1 = 关闭）。
    ///
    /// 位姿层的 `smooth_window` 只压位姿噪声，IK 逐帧独立求解仍可能给出轻微的关节抖动
    /// （分支微跳 / 数值噪声）。这一道在**关节空间**、落盘之前，复用生成端的
    /// `public::utils::low_pass_filter`（与 `traj_planning` 收尾同一个函数、同一窗口径）。
    pub joint_smooth_window: usize,
}

/// 实时跟随（`4.2 → 2 跟随`）的关节指令平滑参数。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionFollowConfig {
    /// IK 解出的关节目标再做一阶低通（EMA）的截止频率（Hz）；0 = 关闭。
    ///
    /// 实时伺服只能用**因果**滤波：生成端的 `low_pass_filter` 与分析端 `smooth_reflect`
    /// 都是中心窗、要看未来点，不能用。默认 10 Hz——只压视觉 30fps 附近的抖动，
    /// 对手动运动（<1 Hz）几乎无衰减；群延迟约 `1/(2πf)` ≈ 16 ms，**不参与**
    /// `camera.latency_const_ms` 的常数补偿，调低会变成额外的跟踪滞后。
    pub joint_lpf_hz: f64,
}

/// 目标复位（顶菜单 `r <n>`）的全部可调参数。
///
/// 来源：`src/vision/reset.rs::ResetParams` 的硬编码默认值 + 观测闸门
/// （跳变 100mm / 超时 2500ms / 翻 180° 阈值 90°）+ `src/vision/frame.rs` 的
/// 选支稳定阈值 50mm + 三道安全阀（z 下降 200mm / 单段关节增量 20° / 关节裕度 0.05rad）。
///
/// **口径**：长度 mm、角度写"度"（与 `vision` 段其它字段一致），内部用 rad 时自行换算。
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VisionResetConfig {
    // ---------------- 闭环判据 ----------------
    /// 最多几轮（每轮重检测一次）。板被移动 137mm 时实测要 7~8 轮才进 20mm 以内。
    pub max_iters: usize,
    /// 判据：位置残差（mm）。
    ///
    /// 5.0 = 视觉平移观测的重复性本身：现场 29 轮复位日志（`my_arm_app/复位日志.txt`）的
    /// 稳定段残差仍在 1.8~17mm 间跳，±5mm 就是噪声地板。判据比噪声还严的结果是永远进不了
    /// 容差、只能靠停滞检测退出。这里表达的是"**不再明显改善就算到位**"，别拿它当精度指标。
    pub pos_tol_mm: f64,
    /// 判据：姿态残差（deg）
    ///
    /// 2.0：同一份日志稳定段实测 0.15~2.42°，0.5° 同样低于观测噪声。
    pub rot_tol_deg: f64,
    /// 单步限幅（mm）：每轮最多走这么远，走不完留给下一轮重检测
    pub step_max_mm: f64,
    /// 单步限幅（deg）
    pub step_max_deg: f64,
    /// 每轮最多分几段（留作分段能力，当前每轮只走一段）
    pub max_steps: usize,
    /// 运动后等视觉重新稳定（ms）
    pub settle_ms: u64,

    // ---------------- 停滞检测 ----------------
    /// 连续几轮残差没有实质性下降就判定"卡在噪声里"、提前退出（0 = 关闭）
    pub stall_rounds: usize,
    /// "实质性下降"的容差（mm）：本轮残差 > 上一轮 − 它，就算没下降
    pub stall_eps_mm: f64,

    // ---------------- 观测闸门 ----------------
    /// 单帧 T_f_p 相对上一帧好观测的平移跳变上限（mm）：超过判翻支、丢弃该帧
    pub obs_jump_max_mm: f64,
    /// 等一帧合格观测的超时（ms）：超过报"没有可用的视觉观测"
    pub obs_timeout_ms: u64,
    /// 观测与参考位姿的姿态差超过它（deg）时做 180° 校正（绕板法向翻支）
    pub flip_rot_max_deg: f64,

    // ---------------- 目标丢失时的视野搜索 ----------------
    /// 识别不到目标时，沿**相机 Z 轴负方向**（远离目标、视野变大）后退的步长倍数，
    /// 单位是 `step_max_mm` 的倍数（需求给的 1.5 倍步长）。
    pub search_back_scale: f64,
    /// 最多后退搜索几次；用完仍识别不到目标就报错退出复位。
    pub search_back_max: usize,

    // ---------------- 三道安全阀（撞机事故后加，别关）----------------
    /// 每段目标法兰 z 不得低于「当前 z − 它」（mm）
    pub z_fall_max_mm: f64,
    /// 单段关节增量上限（rad）
    pub max_joint_step_rad: f64,
    /// 关节限位裕度下限（rad）：低于它判"接近限位、别走"
    pub joint_margin_min_rad: f64,

    /// 干跑：`true` 时视觉复位只算不动（不向机械臂下发指令）。
    pub dry_run: bool,
}

impl Default for VisionResetConfig {
    fn default() -> Self {
        Self {
            // 轮数 30：板被移动 137mm 时实测要 7~8 轮才进 20mm 以内，留足重试余量
            max_iters: 30,
            pos_tol_mm: 2.0,
            rot_tol_deg: 1.0,
            step_max_mm: 20.0,
            step_max_deg: 8.0,
            max_steps: 6,
            settle_ms: 200,
            // 停滞检测：连 3 轮没有 ≥0.5mm 的实质下降就退出
            stall_rounds: 5,
            stall_eps_mm: 0.5,
            // 观测闸门
            obs_jump_max_mm: 100.0,
            obs_timeout_ms: 2500,
            flip_rot_max_deg: 90.0,
            // 目标丢失时的视野搜索：每次后退 1.5×步长（30mm），最多 3 次
            search_back_scale: 1.5,
            search_back_max: 3,
            // 三道安全阀（撞机事故后加，别关）：z 下降上限 / 单段关节增量 / 关节裕度
            z_fall_max_mm: 200.0,
            max_joint_step_rad: 0.35,
            joint_margin_min_rad: 0.05,
            dry_run: false,
        }
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            calib_done: false,
            target: VisionTargetConfig::default(),
            camera: VisionCameraConfig::default(),
            center: VisionCenterConfig::default(),
            limits: VisionLimitsConfig::default(),
            fov: VisionFovConfig::default(),
            chase: VisionChaseConfig::default(),
            queue: VisionQueueConfig::default(),
            refgen: VisionRefgenConfig::default(),
            follow: VisionFollowConfig::default(),
            default_rel_pose: None,
            record: VisionRecordConfig::default(),
            reset: VisionResetConfig::default(),
            plane: VisionPlaneConfig::default(),
            hole: VisionHoleConfig::default(),
            detect: VisionDetectConfig::default(),
            capture: VisionCaptureConfig::default(),
            stitch: VisionStitchConfig::default(),
            screw: VisionScrewConfig::default(),
        }
    }
}

impl Default for VisionScrewConfig {
    fn default() -> Self {
        Self {
            // 与 `JSON/screw_table.json` 同名；现场建议改成绝对路径。
            table_path: "JSON/screw_table.json".to_string(),
            mask_inflate_mm: 2.0,
            radius_scale: 1.5,
            height_margin_mm: 2.5,
            stud_nut_factor: 2.0,
            mask_enable: true,
            mask_min_radius_mm: 3.0,
            mask_dilate_mm: 2.0,
        }
    }
}

impl Default for VisionTargetConfig {
    fn default() -> Self {
        // 现场标定板 GP150-10-12×9：12×9 **个格子**、格长 10mm，
        // 所以内角点是 11×8（内角点 = 格数 − 1）。这里必须与实物一致：
        // 参数差 1，`detect_board` 的网格编号解就不唯一，表现是"每张图都检测不到"。
        //
        // `board_thickness_mm` 是**棋盘格面到被控目标表面**的距离，不是板子的物理厚度：
        // 靶标就是板本身时填 0；只有"板贴在工件上、要控工件表面"时才填板厚。
        // 填错这一项会让所有位姿沿板法向整体偏一个板厚（10mm 的板 = 10mm 系统误差）。
        //
        // 板区窗口由 `board_window_mm()` 算，不再硬编码：12×9 格 → 板 120×90mm，
        // 原点在左下格中心（各边再外半格 5mm），外扩 15mm → `u∈[−20,130]`、`v∈[−20,100]`。
        Self {
            cols: 11,
            rows: 8,
            square_mm: 10.0,
            board_thickness_mm: 0.0,
            board_margin_mm: 15.0,
        }
    }
}

impl Default for VisionCameraConfig {
    fn default() -> Self {
        Self {
            // 现场唯一在用的源是 USB 直连的 Orbbec Gemini 305
            source: "orbbec".to_string(),
            addr: "127.0.0.1:9000".to_string(),
            device: String::new(),
            // 1280×800 的出厂典型 fx≈620：10mm 的格子在 40cm 处约 15px，够棋盘格检测。
            width: 1280,
            height: 800,
            fps: 30,
            intrinsics: None,
            to_flange: None,
            latency_const_ms: 0,
            depth: CameraDepthConfig::default(),
        }
    }
}

impl Default for CameraDepthConfig {
    fn default() -> Self {
        Self {
            // 默认：流开着（与旧版一致），但**不应用**——输出逐位不变。
            // 现场要启用深度增强改 `enable=true`；要连流一起关（省带宽/关 IR）改 `stream=false`。
            stream: true,
            // **848×530**：与现场配置同档。这台相机上请求 1280×800 开不起 D2C 深度流
            // （SDK 报 `Current stream profile is not support hardware d2c process`，
            // 深度流一起崩就只剩单目链路），848×530 是官方支持的五档之一、现场能稳定出图，
            // 深度帧仍会被 D2C 硬件对齐重投影成彩色分辨率（`vision.camera.width/height`）。
            // 视差精度口径见 `CameraDepthConfig::stream_width` 的文档（`δz = z²/(fB)·δd`）。
            // 真要换档位先按那里写的方式做 A/B（空场两种配置各 40 帧比 rms），别只看图清不清楚。
            stream_width: 848,
            stream_height: 530,
            enable: false,
            apply_pose: true,
            // 板最多 11×8=88 个角点，扣掉边缘/反光丢的深度，60 是"够拟合又不至于永远不过"的值。
            min_points: 60,
            max_rms_mm: 6.0,
            max_tilt_deg: 8.0,
            blend: 1.0,
            apply_hole: true,
            // 从孔边缘 1.1 倍起绕到 2 倍：孔内是空的（黑孔常无深度），环形外才是材料面。
            ring_inner: 1.1,
            ring_outer: 4.0,
            ring_dirs: 24,
            min_ring_points: 24,
            hole_z_tol_mm: 2.0,
            hole_tilt_tol_deg: 10.0,
            below_base_exclude_mm: -5.0,
            // 3 段 × 10 帧 = 30 帧（默认）。离线对比 3×5：单视位 rms 10.2604→7.8779，
            // 融合 1.7119→1.6568；多视位绝对精度改善并首次两口径都优于单视位。
            temporal_segments: 3,
            frames_per_segment: 10,
            // 3.0：正态下约留 99.7%，现场实测工件侧飞点率过半，靠它把离群帧剔掉再平均。
            mad_k: 3.0,
            // 10px：实测纵向最长过渡带约 12~20px，取 10 能在缓过渡上仍跨出 15mm。
            scan_step_window_px: 10,
            // 15mm：工件边缘距底板至少 15mm，取落差下限即可覆盖四条边。
            scan_step_jump_mm: 15.0,
            // 自适应：同一套 15mm 在"工件起伏只有 20mm"的场合会切出假墙（离线实测 22492→6377px），
            // 而开自适应后由本帧实际落差定初值，失败再回退 3/4。
            scan_step_jump_auto: true,
            // 2%：离线实验的收敛点——rms 不再改善，但常数偏置从 1.05mm 掉到 0.04mm。
            domain_shrink_frac: 0.02,
            // true：按 h·tanθ 追加几何收缩（30° 斜视时侧面带 23mm，固定 2% 只有 4mm）。
            domain_shrink_auto: true,
            // 10mm：域内混层时工件/桌面差 12.7~18.7mm，10mm 能分开；
            // 而工件自身起伏（马鞍面 z 跨度 38mm）是连续变化，Otsu 不会在中间切出 10mm 的差。
            domain_layer_gap_mm: 10.0,
            // 0.4：切掉超过 60% 就认为切错了，放弃分层。
            domain_layer_min_keep: 0.4,
            // 3.0：按**绝对精度**口径选（200803 离线 A/B `_p0_ab`/`_lam_proxy`）：
            // λ=0 的 3D RMS 5.797 / z 2.910mm，λ=3 的 3.525 / 1.791mm，λ=10 的 3.034 / 1.824mm。
            // 内部 rms 反而 λ=0 最好（1.353 vs 1.429）——内部指标不能用来选 λ。
            nurbs_curv_k: 3.0,
            // 1.5：曲率自适应抬升的上界（λ=0 时不生效；λ 扫描里 cap 为主要因素以下量级）。
            curv_factor_cap: 1.5,
            // 10.0：融合前低可信点 σ̂ 门限（mm）——σ̂ 大于它的点不进融合；0 = 关闭。
            fuse_sigma_gate_mm: 10.0,
            // 0.15：融合前相机深度窗口（±15%，200803 中位 258.9mm → 220.0~297.7mm）。
            fuse_depth_window_frac: 0.15,
            // 0.40：σ̂ 门限按保留 40% 反解（200803 ≈10.04mm，与固定 10mm 等价）。
            fuse_sigma_keep_frac: 0.40,
            // 2.5：跨视位一致性门倍数（200803 阈值 12.69mm，剔 3.9% 观测）。
            fuse_consist_gate_k: 2.5,
            // -1.0：自动（按域内多值率 φ_dom 判；弧面 17.2% 开、小件 0.1~5.7% 不开）。
            fuse_layer_gate_frac: -1.0,
            // -1.0：自动（射线余量取 3×格内极差中位；弧面实测剔 5.8%、Max 44.2→4.2mm）。
            fuse_carve_margin_mm: -1.0,
            // -1.0：自动（ρ>1 且 γ<5% 才开；方块 30° 档顶面内部零误伤）。
            grad_cull_k: -1.0,
            // true：多视位用全视场点云融合后再取域（域有全局视野）。
            fuse_before_domain: true,
            // 8.0：外推稳定性告警（λ=0 三场景 16~26mm，λ≥3 时 0.6~3.2mm）。
            s5_warn_mm: 8.0,
            // 0.0：平面件用 λ=0（纸盒 body 0.598 vs λ=3 的 0.727）。
            planar_curv_k: 0.0,
            // 3.0：平面度阈值（mm）。纸盒实测 2.67mm、泡沫块约 1~2mm、鞍面几十毫米。
            planar_planarity_mm: 3.0,
        }
    }
}

impl Default for CameraIntrinsics {
    fn default() -> Self {
        Self { fx: 0.0, fy: 0.0, cx: 0.0, cy: 0.0, k1: 0.0, k2: 0.0, p1: 0.0, p2: 0.0, k3: 0.0 }
    }
}

impl Default for VisionLimitsConfig {
    fn default() -> Self {
        // 附录 E §7.1 的推荐区间取中值偏保守
        Self {
            v_max_mm_s: 80.0,
            a_max_mm_s2: 250.0,
            j_max_mm_s3: 1000.0,
            omega_max_deg_s: 30.0,
            alpha_max_deg_s2: 90.0,
            min_radius_mm: 50.0,
            working_dist_min_mm: 0.0,
            working_dist_max_mm: 0.0,
            normal_angle_max_deg: 60.0,
        }
    }
}

impl Default for VisionFovConfig {
    fn default() -> Self {
        Self { half_width_mm_at_nominal: 0.0, nominal_dist_mm: 0.0 }
    }
}

impl Default for VisionChaseConfig {
    fn default() -> Self {
        Self { trigger_frac: 0.7, target_frac: 0.3, v_chase_max_mm_s: 100.0, max_consecutive: 2 }
    }
}

impl Default for VisionQueueConfig {
    fn default() -> Self {
        Self { target_depth: 3, backlog_threshold: 8, starve_timeout_ms: 200 }
    }
}

impl Default for VisionRefgenConfig {
    fn default() -> Self {
        // 窗口 8 帧：三次（4 参数）对 8 点才是超定最小二乘，窗口中心噪声增益约 0.54；
        // 4 帧时恰好插值、没有平滑能力，只能靠"回退评估点"抑制外推放大。
        Self { fit_window: 8, fit_delay_frames: 2, poly_order: 3 }
    }
}

impl Default for VisionFollowConfig {
    fn default() -> Self {
        // 10 Hz ≈ 群延迟 16ms：只压 30fps 视觉帧率的抖动，不改变手动的慢运动
        Self { joint_lpf_hz: 10.0 }
    }
}

impl Default for VisionRecordConfig {
    fn default() -> Self {
        // 关节平滑窗默认 5，与生成端 `planning.filter_window_size` 同口径
        Self { smooth_window: 4, outlier_v_mm_s: 0.0, max_smooth_dev_mm: 10.0, joint_smooth_window: 5 }
    }
}

impl CameraIntrinsics {
    /// 是否是可用的内参（fx/fy 必须为正，主点必须在图像内由调用方再查）。
    pub fn is_valid(&self) -> bool {
        self.fx.is_finite() && self.fy.is_finite() && self.fx > 1.0 && self.fy > 1.0
    }
}

impl VisionTargetConfig {
    /// 内角点总数（PnP 至少需要 4 个，实际用全部）。
    pub fn corners(&self) -> usize {
        (self.cols as usize).saturating_mul(self.rows as usize)
    }
}

impl VisionCameraConfig {
    /// 内参就绪。
    pub fn intrinsics_ready(&self) -> bool {
        self.intrinsics.as_ref().map(CameraIntrinsics::is_valid).unwrap_or(false)
    }

    /// 手眼 `T_f_ci` 就绪（四元数模长必须接近 1）。
    pub fn to_flange_ready(&self) -> bool {
        self.to_flange
            .map(|p| p.iter().all(|v| v.is_finite()) && quat_norm(&p[3..7]) > 0.99 && quat_norm(&p[3..7]) < 1.01)
            .unwrap_or(false)
    }
}

/// `[qx,qy,qz,qw]` 的模长（用于校验"这个四元数能不能用"）。
pub fn quat_norm(q: &[f64]) -> f64 {
    (q.iter().map(|v| v * v).sum::<f64>()).sqrt()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PathsConfig {
    pub current_state_json: String,                                                     // 当前关节角/位姿状态的读写文件
    // 4.1 手工规划的轨迹输出文件
    pub planning_traj_json: String,                                                     // 4.1 手工规划的输出
    // 4.2 视觉录制的轨迹输出
    pub vision_traj_json: String,
    // 4.3 工序文件：输入 process_targets_json、输出 work_traj_json
    pub process_targets_json: String,
    pub work_traj_json: String,
    // 工具标定结果文件：与内置标称值同编号时，现场标定结果优先
    pub tool_calib_json: String,
    pub realtime_record_dir: String,                                                    // 实机状态记录的落盘目录
    // 标定图保存目录：每次标定在其下建 `calib_<时间戳>/`，拍到一张存一张（PNG 灰度），
    // 标定失败也能回头复盘"当时到底看到了什么"。空 = 工作目录下的 `vision_calib/`。
    pub vision_calib_dir: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlanningConfig {
    pub filter_window_size: usize,                                                      // 低通滤波窗口（点数，取奇数）
    // 抽稀判据是"末端弦高"（rdp_cartesian_eps_mm），没有逐段的初始/最小 epsilon 参数。
    pub rdp_safe_max_delta: f64,                                                        // 关键点弦长的安全上限
    pub rdp_cartesian_eps_mm: f64,                                                      // 抽稀的末端弦高阈值（mm）
    pub servo_dt: f64,                                                                  // 方案 3 伺服流时间步，必须等于 1/125

    /// 关节加加速度限幅基准（rad/s³，**未乘 `global_scale`**，与速度/加速度同一套倍率）。
    ///
    /// 时间重采样把它乘 `global_scale` 之后交给 S 曲线。jerk 段时长
    /// `t1 = a_max / (j × scale)` 与 `scale` 无关（加速度也乘同一个倍率），
    /// 所以这个值直接决定加减速"肩部"的宽度：
    /// - 250（`scale=0.2` → 有效 50 rad/s³）时 `t1 ≈ 50 ms = 6 帧（8 ms）`，能看到渐变；
    /// - 1000 时 `t1 ≈ 12.6 ms ≈ 1.6 帧`，8 ms 采样下与梯形无法区分；
    /// - 超过 1e5 只剩数值意义，一律拒绝。
    ///
    /// 上限还兼作防护：依赖库的梯形退化判据是 `j_max == f64::MAX` 精确比较，
    /// 而调用侧一定会乘 `scale`、还会除以弧长做归一化，所以那个分支永远走不到；
    /// 传极大值只会进 S 曲线分支并数值退化成梯形。限制在 1e5 以内可以让"想跑梯形"
    /// 的人改用 `global_scale` 或显式的短段，而不是靠一个不可观测的魔法数。
    pub joint_jerk_bound: f64,

    // 轨迹拼接判据 + 关节空间圆角（实现见 `src/planning/seam.rs`）
    pub seam_turn_max_rad: f64,        // 接缝转角硬上限（rad）：超过直接判拼接失败，防高速急转
    pub seam_radius_min_rad: f64,      // 圆角半径下限（关节空间弧长 rad）
    pub seam_centripetal_factor: f64,  // 向心加速度安全系数：R = v^2/(a*k)，越小越保守
    pub seam_max_trim_ratio: f64,      // 圆角单侧最多吃掉段长的比例（0~1）

    /// RDP 抽稀的最少关键点数（短段保护）。
    /// 抽稀结果少于它时先继续收紧弦高，仍不足则从全量点等距取这么多个。
    pub rdp_min_key_points: usize,

    /// free_pose 的**设计位姿弧长步距**（mm，默认 0.5）。
    ///
    /// 采样点数由路径长度自适应决定（`ceil(L/step)`），不再是固定点数：
    /// 短段自动降到 `free_pose_min_samples`，长段封顶 `free_pose_max_samples`。
    /// 固定点数会让长段变成 2.5mm/点（粗于弦高阈值）、短段白白浪费 200 点。
    pub free_pose_step_mm: f64,
    /// 自适应采样的点数下限（短段保底，保证 RDP 有足够点可用）
    pub free_pose_min_samples: usize,
    /// 自适应采样的点数上限（长段封顶，防止 5m 路径生成一万个位姿）
    pub free_pose_max_samples: usize,
    /// 笛卡尔时间律的加加速度基准（mm/s³，**未乘 `global_scale`**）。
    ///
    /// 速度与加速度沿用 `execution.cartesian_speed_mm_s` / `cartesian_acc_mm_s2` 的"基准 × scale"，
    /// 这里只补一个 jerk。夹紧会把它与速度一起压成 `a ≤ 0.8·√(j·v)`，保证 S 曲线形状成立。
    pub cartesian_jerk_mm_s3: f64,
    /// 手工规划的起点来源：`current_state`（默认，读 current_state.json）/
    /// `default_joint` / `zero`。
    pub start_source: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExecutionConfig {
    pub jaka_ip: String,                                                                // JAKA 控制器 IP
    pub global_scale: f64,                                                              // 全局速度控制系数
    // 笛卡尔速度/加速度是"基准上限"，实际下发时再乘 `global_scale`，由 `global_scale`
    // **全局统一**控制（关节速度走 `set_scale`、笛卡尔走同一倍率）。
    // 基准值取硬件上限的一半：A5 的 `CARTESIAN_VEL_BOUND = 3.5 m/s`、`CARTESIAN_ACC_BOUND = 8.0 m/s²`
    // → 1750 mm/s、4000 mm/s²；乘 `global_scale=0.2` 后是 350 mm/s、800 mm/s²。
    pub cartesian_speed_mm_s: f64,                                                      // 笛卡尔速度基准（mm/s，还要乘 global_scale）
    pub cartesian_acc_mm_s2: f64,                                                       // 笛卡尔加速度基准（mm/s²，还要乘 global_scale）
    pub default_joint: [f64; 6],                                                        // 默认初始关节角度（rad，J1~J6）

    pub tol_scale_factor: f64,                                                          // 过渡半径tol动态计算系数
    pub tol_neighbor_ratio: f64,                                                        // 过渡半径tol"最短相邻线段"计算系数
    pub tol_min: f64,                                                                   // 过渡半径tol最小值
    pub tol_max: f64,                                                                   // 过渡半径tol最大值，必须与最短弦长联动

    pub window_scale_factor: f64,                                                       // 控制器队列背压等待--误差安全窗口动态计算系数
    pub window_min: f64,                                                                // 控制器队列背压等待--误差安全窗口最小值
    pub window_max: f64,                                                                // 控制器队列背压等待--误差安全窗口最大值
    // 方案 3 的背压判据是"允许队列里压几段"：
    // 放行窗口 = (上一段段长 × queue_depth_segs).clamp(window_min, window_max)。
    // 不要退回"段长 × 0.3 再夹到 0.005"：在 14 mrad 的段上只剩 5 mrad，控制器永远追不上。
    pub queue_depth_segs: f64, // 控制器队列背压等待--允许积压的段数（方案 3）

    /// 背压等待的硬超时（秒）。**10 s 是实测下限**：3 s 对非阻塞背压太短
    /// （状态通道接通后 3 s 必超时），只会把正常段判成失败。
    pub queue_wait_timeout_secs: u64,
    pub queue_pass_sleep_ms: u64,                                                       // 控制器队列背压等待--指令下发间隔时间（ms）
    pub queue_loop_sleep_ms: u64,                                                       // 控制器队列背压等待--等待轮询时间间隔（ms）
    // 背压判据：优先读控制器真实队列深度（`queue_depth_segs`），退化时按关节差/固定限流。

    pub target_reached_max_retries: u64,                                                // 向目标点运动最大静止次数
    pub target_reached_tolerance: f64,                                                  // 向目标点运动最大误差（rad，逐关节比较）
    pub poll_loop_max: u64,                                                             // 向目标点运动最大轮询次数
    pub poll_interval_max: u64,                                                         // 向目标点运动单次轮询间隔（ms）

    pub record_sampling_period_udp: u64,                                                // 机械臂实时状态记录udp采样周期（ms，8 = 125Hz）
    pub record_sampling_period_tcp: u64,                                                // 机械臂实时状态记录tcp采样周期（ms，降级后使用）

    /// 伺服落后时的追赶限幅：每帧最多前进这么多点（`servo.rs` 的 `catchup`），
    /// 让落后平滑追赶而不是一步阶跃。1 = 严格 1 点/帧。
    pub servo_max_catchup_points: usize,

    /// 伺服透传的背压/超时参数：运行时注入 `libjaka` 的 `ServoConfig`（见 `execution/run.rs`），
    /// 驱动侧不硬编码这些值。
    pub servo_tracking_window: f64,
    pub servo_tracking_timeout_ms: u64,
    pub servo_drain_tolerance: f64,
    pub servo_drain_timeout_secs: u64,
    pub servo_enter_delay_ms: u64,
    pub servo_step_budget_ratio: f64,                                         // 单帧步长预算计算系数
    /// 驱动层帧日志（`libjaka::set_debug_frames`）：
    /// 打印 `[frame 10000]/[frame 10001]` 与 `[req ]`，用于定位回执错位。
    pub debug_frames: bool,

    // 滞后冻结（"允许执行时间延长"的伺服节流）：
    // 每帧比较"当前目标点"与 10000 推送来的实际关节角，偏差超过 `servo_lag_limit_rad`
    // 就**暂停推进时间轴**（继续重复下发当前点，伺服保持位置），等实际追上来再继续。
    //
    // 为什么需要：控制器偶发卡顿（实测停摆约 140ms）会丢掉一部分 `servo_j`，而 PC 仍按墙钟
    // 推进，指令就会超前实际 8~11°；控制器恢复后要"跳着追"，按关节位置偏差判严重碰撞
    // （0x983092 / JOINTP1）并 Cat.1 Stop。冻结后目标序列始终连续，代价是整段耗时变长。
    //
    // 阈值必须**小于控制器自己的判据**：控制器对"目标 - 实际"偏差的容忍是出厂值
    // （约 10°、不可读不可配）。PC 这里一旦比它宽，冻结就永远慢一步，报警必然由控制器先发。
    // 实测常态跟踪误差 med 3.4° / p95 4.8°，断流时峰 8~11°，所以取 **0.1 rad（≈5.7°）**：
    // 只比常态峰值高一点，断流一开始就冻结；代价是跟踪波动大时会多停几次（表现为"顿一下"）。
    // 解除冻结用 0.7 倍（= 0.07 rad）做滞回，避免阈值附近逐帧开关。
    pub servo_lag_limit_rad: f64,  // 触发冻结的"目标 - 实际"偏差阈值（rad）
    pub servo_lag_freeze_max_frames: usize, // 连续冻结帧数上限（1 帧 = 8ms），超过按故障终止

    /// 状态推送（TCP 10000）的新鲜度上限（ms）：超过它没有新包就认为"实际位置未知"，
    /// 伺服闭包把 `meas.q` 填 `None`，上层据此**冻结时间轴**（不再推进目标）。
    ///
    /// 推送实测间隔 p50 19ms / p95 40ms，取 80ms ≈ 2 倍 p95：正常抖动不误判，
    /// 真断流时 PC 能在 80ms 内停住，而不是等 200ms 后目标已经多走了 6°。
    /// 运行时注入 `libjaka::set_state_fresh_ms`，驱动侧不硬编码。
    pub servo_state_fresh_ms: u64,

    /// 控制器"已发未回执"的帧数上限：超过它就**停止推进时间轴**。
    ///
    /// 正常 0~1 帧（`servo_j` 回执 RTT 中位约 7.9ms，略小于 8ms 周期）；
    /// 控制器卡顿时该计数持续累积（实测卡顿 135ms ≈ 17 帧）。8 帧 = 64ms，
    /// 不到卡顿时长的一半，能在积压变深之前刹住——积压恢复后会被一次性消费，
    /// 控制器 `json.loads` 不按行分帧，一次读到多条就回 `0x1`（粘包）并造成目标阶跃。
    pub servo_ack_backlog_limit: usize,

    /// 段末"稳定保持"帧数：到达最后一点后**继续重复下发终点**这么多帧
    /// （1 帧 = 8ms），再退出伺服。
    ///
    /// 为什么需要：减速到 0 时残余振动还有 2~4.5°/s（实测），若立刻 `servo_move(relFlag:0)` 退伺服，
    /// 控制器从"伺服位置保持"切到普通保持、再叠加段间 2s 停顿，段末就会出现明显的抖动/异响。
    /// 25 帧 = 0.2s，只增加 0.2s/段，但能把切换点推到振动衰减之后。
    pub servo_end_hold_frames: usize,

    // 伺服模式滤波器（协议 §8.5），只对方案 3（servo_j 透传）生效。
    // 截止频率与执行速度绑定：f_c = clamp(per_scale × global_scale, min, max)。
    // 依据：轨迹内容带宽随执行速度上升，低速时 10 Hz 够用，高速时必须放宽，
    // 否则会把轨迹本身滤掉（表现为跟随滞后变大、路径变"肉"）。
    /// 0 不滤波 / 1 关节一阶低通 / 2 关节非线性 / 3 多阶均值；只有 1 用 servo_lpf_cf。
    ///
    /// 现场用 **1**（关节空间一阶低通，截止频率由 `servo_lpf_cf()` 按 `global_scale` 现算）。
    /// 用 2 时控制器会回 `0x000353`（`ERROR_SERVO_FILTER_INVALID`）——协议 §8.5 规定
    /// `filter_type=2` 必须同时带 `nlf_max_vr` / `nlf_max_ar` / `nlf_max_jr` 三个参数，
    /// 当前数据只发 `filter_type`，等于每条伺服段都被拒、等于没开滤波。
    /// 所以这个值必须与 `config.json` 一致（现在只剩那一份）。
    pub servo_filter_type: u8,
    pub servo_lpf_cf_per_scale: f64,  // 每单位 global_scale 对应的截止频率（Hz）
    pub servo_lpf_cf_min: f64,        // 截止频率下限（Hz），防止低速时滤得太狠
    pub servo_lpf_cf_max: f64,        // 截止频率上限（Hz），伺服采样 125 Hz，超过一半无意义

    // 分段执行的起点偏差策略：第 2 段起的段首点必须与当前实际位置接近。
    pub segment_start_tolerance: f64,     // 允许的偏差（rad）；超出后按下面的开关处理
    // true = 自动运动补齐；false = 偏差超阈值即停止（不再询问，忙期无法读终端）
    pub segment_start_auto_correct: bool,
    /// `auto` 模式下某段没有可用 automode 时的缺省方案。
    /// 0 = 不回退（直接报错，要求手选）；1~3 = 回退到该方案（默认 3）。
    pub segment_auto_fallback: u8,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnalysisConfig {
    pub dt: f64,
    /// 重采样步长（秒）：**0 = 自动**（取记录中位采样间隔，夹到 [8, 40] ms）。
    ///
    /// 实测网格 ≈ 采样间隔时速度 RMS 从 6% 降到 2~3%、峰值不再虚高，详见 `analysis::pipeline::run`。
    /// 夹取区间依据：记录端 UDP/推送分支按 8 ms 落盘，TCP 降级 + 调度抖动时实测可到 40 ms 级。
    pub resample_step: f64,                                                             // 分析前重采样的步长（0=自动）
    pub smooth_window: usize,
    pub drop_edges: usize,                                                              // 微分后丢弃两端的样本数（边界效应）

    // 出图相关的三项：只从配置读，不读环境变量。
    pub png_fast: bool,                                                                 // PNG 用 Fast 编码（快 3~6 倍，体积变大）
    pub png_timing: bool,                                                               // 出图分阶段计时
    pub font: String,                                                                   // 出图字体
    /// **出图布局开关**：`true` = 全部列（含 3D 四视图）合成一张大图；
    /// `false` = 按列拆成 7 张单独的图（1 张 3D + 6 张数据列），逐列看更清楚。
    pub fuse_all: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SimulinkConfig {
    /// 仿真引擎：true = Bullet DIRECT（无窗口），false = GUI。
    pub direct: bool,
    /// 仿真步数上限；0 = 按轨迹时长自动推算。
    pub steps: u64,
}

// 运行参数默认值。**必须与仓库根 config.json 逐项一致**（单测
// `embedded_baseline_matches_config_json` 会逐字段比对）：
// 不能"从 JSON 反序列化出默认值"——serde 的容器级 #[serde(default)] 会先调
// `Default::default()` 再覆盖字段，那样 `Default → 解析 JSON → Default` 直接自锁。
impl Default for AppConfig {
    fn default() -> Self {
        Self {
            paths: PathsConfig::default(),
            planning: PlanningConfig::default(),
            execution: ExecutionConfig::default(),
            analysis: AnalysisConfig::default(),
            simulink: SimulinkConfig::default(),
            tool: ToolConfig::default(),
            vision: VisionConfig::default(),
            ui: UiConfig::default(),
        }
    }
}

impl Default for ToolConfig {
    fn default() -> Self {
        Self { active_id: 1 }
    }
}
impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            current_state_json: "JSON/current_state.json".to_string(),
            planning_traj_json: "JSON/traj_planning.json".to_string(),
            vision_traj_json: "JSON/traj_vision.json".to_string(),
            process_targets_json: "JSON/process_targets.json".to_string(),
            work_traj_json: "JSON/traj_process.json".to_string(),
            tool_calib_json: "JSON/tool_calibration.json".to_string(),
            realtime_record_dir: ".".to_string(),
            // 空 = 落在工作目录下的 `vision_calib/`
            vision_calib_dir: String::new(),
        }
    }
}
impl Default for PlanningConfig {
    fn default() -> Self {
        Self {
            filter_window_size: 5,
            rdp_safe_max_delta: 0.3,
            rdp_cartesian_eps_mm: 1.5,
            servo_dt: SERVO_DT,
            joint_jerk_bound: 100.0,
            seam_turn_max_rad: 1.571,
            seam_radius_min_rad: 0.02,
            seam_centripetal_factor: 0.5,
            seam_max_trim_ratio: 0.5,
            rdp_min_key_points: 6,
            free_pose_step_mm: 0.5,
            free_pose_min_samples: 16,
            free_pose_max_samples: 2000,
            cartesian_jerk_mm_s3: 20000.0,
            start_source: "default_joint".to_string(),
        }
    }
}
impl Default for ExecutionConfig {
    /// 内置默认值：读盘失败时的兜底，**逐项与现场 `config.json` 保持一致**。
    ///
    /// 兜底一旦发生就会静默改掉复位姿态与速度倍率（`global_scale` 与 `default_joint` 的 J4
    /// 尤其敏感），所以改 `config.json` 时**必须**同步改这里。
    fn default() -> Self {
        Self {
            jaka_ip: "10.5.5.100".to_string(),
            global_scale: 0.2,
            // 硬件上限（3.5 m/s、8.0 m/s²）的一半，再乘 global_scale 生效
            cartesian_speed_mm_s: 3500.0,
            cartesian_acc_mm_s2: 8000.0,
            default_joint: [0.0000, 2.0944, -2.0944, 1.5708, 1.5708, 0.0000],

            tol_scale_factor: 0.5,
            tol_neighbor_ratio: 0.4,
            tol_min: 0.05,
            tol_max: 10.0,

            window_scale_factor: 0.75,
            // 放行窗口的下限；0 = 不夹，窗口完全由「上一段段长 × queue_depth_segs」决定。
            window_min: 0.0,
            window_max: 0.1,
            queue_depth_segs: 5.0,

            // 3s 对非阻塞背压太短（状态通道接通后实测 3s 必超时），10s 才够
            queue_wait_timeout_secs: 10,
            queue_pass_sleep_ms: 0,
            queue_loop_sleep_ms: 1,

            target_reached_max_retries: 60,
            target_reached_tolerance: 0.005,
            poll_loop_max: 600,
            poll_interval_max: 50,

            record_sampling_period_udp: 8,
            record_sampling_period_tcp: 12,

            servo_max_catchup_points: 1,

            servo_tracking_window: 0.15,
            servo_tracking_timeout_ms: 200,
            servo_drain_tolerance: 0.005,
            servo_drain_timeout_secs: 5,
            servo_enter_delay_ms: 50,
            servo_step_budget_ratio: 0.8,
            debug_frames: false,

            // 滞后冻结：0.1 rad（5.7°）阈值 / 连续 250 帧（2s）封顶
            //
            // 阈值必须小于控制器自己的判据（约 10°，出厂不可配），否则控制器先报警。
            // 常态跟踪误差 med 3.4° / p95 4.8°，断流时峰 8~11°；0.1 rad 只比常态峰值高一点，
            // 断流一开始就冻结，代价是跟踪波动大时会多停几次。
            servo_lag_limit_rad: 0.1,
            servo_lag_freeze_max_frames: 250,
            // 状态推送新鲜度上限 80ms ≈ 2 倍 p95（实测 p50 19ms / p95 40ms）。
            // 超过它 `meas.q` 填 None，上层按"无限滞后"冻结时间轴。
            servo_state_fresh_ms: 80,
            // 未回执帧数上限 8 帧 = 64ms
            servo_ack_backlog_limit: 8,
            // 段末稳定保持 25 帧 = 0.2s
            servo_end_hold_frames: 25,

            // 1 = 关节空间一阶低通（现场用法）。0 是"不滤波"，兜底退回 0 会让滤波悄无声息地消失，
            // 退回 2 又会因为缺 nlf 参数被控制器拒绝（0x000353）。
            servo_filter_type: 1,
            servo_lpf_cf_per_scale: 100.0,
            servo_lpf_cf_min: 8.0,
            servo_lpf_cf_max: 60.0,
            segment_start_tolerance: 0.01,
            segment_start_auto_correct: true,
            segment_auto_fallback: 3,
        }
    }
}

impl ExecutionConfig {
    /// 按 `global_scale` 折算一阶低通的截止频率（Hz）。
    ///
    /// ```text
    /// f_c = clamp(servo_lpf_cf_per_scale × global_scale, servo_lpf_cf_min, servo_lpf_cf_max)
    /// ```
    ///
    /// 取值依据（2026-11-05 实机扫描，`_ai_handoff/tools/servo_filter_probe.py`）：
    /// - `scale = 0.1` → 10 Hz：超时帧从 0.64% 降到 0.24%，是扫过的谷底；
    /// - `scale = 0.3 / 0.5` → 30 / 50 Hz：轨迹跑得更快、内容带宽更高，截止频率必须跟着抬，
    ///   否则会把轨迹本身当噪声滤掉；
    /// - 上下限兜底：太低会拖慢响应，太高等于不滤波。
    ///
    /// 注意：只有 `servo_filter_type == 1`（关节一阶低通）时才真正下发这个截止频率；
    /// 现场用 1。用 2（非线性滤波）时控制器会因缺 `nlf_max_*` 参数回 `0x000353`，
    /// 等于每段都被拒——那种情况下 `servo_lpf_cf_*` 三项不参与控制。
    pub fn servo_lpf_cf(&self) -> f64 {
        let raw = self.servo_lpf_cf_per_scale * self.global_scale;
        let lo = self.servo_lpf_cf_min.min(self.servo_lpf_cf_max);
        raw.clamp(lo, self.servo_lpf_cf_max)
    }
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            dt: SERVO_DT,
            // 0 = 自动跟随记录采样间隔
            resample_step: 0.0,
            smooth_window: 9,
            drop_edges: 5,
            png_fast: false,
            png_timing: false,
            font: "SimHei".to_string(),
            // 默认合成一张大图（工具图/关节图/3D 一次看全）
            fuse_all: true,
        }
    }
}

impl Default for SimulinkConfig {
    fn default() -> Self {
        Self {
            direct: false,
            steps: 0,
        }
    }
}

impl AppConfig {
    /// 自检：把互相矛盾的参数组合直接告警。
    pub fn validate(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let p = &self.planning;
        let e = &self.execution;

        if (p.servo_dt - SERVO_DT).abs() > 1e-9 {
            warnings.push(format!(
                "planning.servo_dt={} 与伺服周期 {}s 不一致：方案 3 的回放速度会被缩放 {:.1} 倍",
                p.servo_dt,
                SERVO_DT,
                p.servo_dt / SERVO_DT
            ));
        }
        if !(p.joint_jerk_bound.is_finite()
            && p.joint_jerk_bound > 0.0
            && p.joint_jerk_bound <= 1.0e5)
        {
            warnings.push(format!(
                "planning.joint_jerk_bound={} 不在 (0, 1e5] 内（rad/s³，基准值，运行时再乘 global_scale）：\
                 S 曲线的抖动/退化都由它决定，先按 100 量级给值",
                p.joint_jerk_bound
            ));
        }
        // S 曲线的"恒加速相"要求 a²/j < v。关节单位下 a = 4π×scale、v = 150°/s×scale，
        // 化简后**与 scale 无关**：joint_jerk_bound > (4π)² / 2.618 ≈ 60.3。
        // 低于它，低速段（含降速后的进给）会掉进"相位错乱、位置回退"的坏区。
        const JERK_MIN_FOR_SCURVE: f64 = 60.3;
        if p.joint_jerk_bound > 0.0 && p.joint_jerk_bound <= JERK_MIN_FOR_SCURVE {
            warnings.push(format!(
                "planning.joint_jerk_bound={} 太低：S 曲线要求 a²/j < v，等价于 jerk 基准 > {:.1}；\
                 低于它低速段会相位错乱（速度上限失效、位置回退）",
                p.joint_jerk_bound, JERK_MIN_FOR_SCURVE
            ));
        }
        if !(p.free_pose_step_mm.is_finite()
            && p.free_pose_step_mm > 0.0
            && p.free_pose_step_mm <= 50.0)
        {
            warnings.push(format!(
                "planning.free_pose_step_mm={} 不在 (0, 50] mm 内：设计位姿采样步距，默认 0.5",
                p.free_pose_step_mm
            ));
        }
        if p.free_pose_min_samples < 4 || p.free_pose_min_samples >= p.free_pose_max_samples {
            warnings.push(format!(
                "planning.free_pose_min_samples={} / free_pose_max_samples={} 不合理（要求 4 ≤ min < max）",
                p.free_pose_min_samples, p.free_pose_max_samples
            ));
        }
        if !(p.cartesian_jerk_mm_s3.is_finite() && p.cartesian_jerk_mm_s3 > 0.0) {
            warnings.push(format!(
                "planning.cartesian_jerk_mm_s3={} 必须是正数（mm/s³，基准值，运行时再乘 global_scale）",
                p.cartesian_jerk_mm_s3
            ));
        }
        if !(e.global_scale > 0.0 && e.global_scale <= 1.0) {
            warnings.push(format!("execution.global_scale={} 不在 (0,1] 内", e.global_scale));
        }
        if e.tol_min > e.tol_max {
            warnings.push("execution.tol_min > tol_max".to_string());
        }
        if e.window_min > e.window_max {
            warnings.push("execution.window_min > window_max".to_string());
        }
        // 方案 3 用 window_max 作为固定窗口，必须小于最小关键点段长才有背压意义。
        if e.window_max > 0.1 {
            warnings.push(format!(
                "execution.window_max={} rad 偏大：方案 3 的背压窗口应小于关键点段长（≈0.02~0.05 rad）",
                e.window_max
            ));
        }
        if self.analysis.smooth_window % 2 == 0 {
            warnings.push(format!(
                "analysis.smooth_window={} 为偶数，滑窗会左右各多取一个点",
                self.analysis.smooth_window
            ));
        }
        // 视觉段自检：只查"一定导致功能报错或精度塌陷"的组合。
        let v = &self.vision;
        if v.calib_done && !v.camera.intrinsics_ready() {
            warnings.push(
                "vision.calib_done=true 但 vision.camera.intrinsics 无效（fx/fy 必须 > 1）：在线功能会拒绝启动"
                    .to_string(),
            );
        }
        if v.calib_done && !v.camera.to_flange_ready() {
            warnings.push(
                "vision.calib_done=true 但 vision.camera.to_flange 无效（需要 7 个有限数、四元数模长≈1）"
                    .to_string(),
            );
        }
        if v.target.cols < 3 || v.target.rows < 3 {
            warnings.push(format!(
                "vision.target 的 cols={}/rows={} 太小：PnP 至少需要 4 个内角点",
                v.target.cols, v.target.rows
            ));
        }
        if !(v.target.square_mm > 0.0) {
            warnings.push(format!("vision.target.square_mm={} 必须为正", v.target.square_mm));
        }
        // 深度增强：只查"开了也不会生效/会算歪"的组合。
        if v.camera.depth.enable && !v.camera.depth.stream {
            warnings.push(
                "vision.camera.depth.enable=true 但 stream=false：深度流没开，深度增强不会生效"
                    .to_string(),
            );
        }
        if v.camera.depth.enable || v.camera.depth.stream {
            if !(0.0..=1.0).contains(&v.camera.depth.blend) {
                warnings.push(format!(
                    "vision.camera.depth.blend={} 不在 0~1：0=不修、1=完全采用深度法向",
                    v.camera.depth.blend
                ));
            }
            if v.camera.depth.min_points < 40 {
                warnings.push(format!(
                    "vision.camera.depth.min_points={} 太少：拟合平面至少 40 点，建议 ≥120",
                    v.camera.depth.min_points
                ));
            }
            // 3.2 建面的时域帧数：0/1 会被 `max(1)` 兜成"每段一帧"，等于退化回单帧取样——
            // 不做段内中值就没有抗飞点能力，这里显式提醒，别把"配了 1"当成"降噪开着"。
            if v.camera.depth.temporal_segments < 2 || v.camera.depth.frames_per_segment < 3 {
                warnings.push(format!(
                    "vision.camera.depth.temporal_segments={} / frames_per_segment={}：\
                     段内中值要 ≥3 帧、段间平均要 ≥2 段才有意义，当前组合接近单帧取样",
                    v.camera.depth.temporal_segments, v.camera.depth.frames_per_segment
                ));
            }
            if !(v.camera.depth.max_rms_mm > 0.0) {
                warnings.push(format!(
                    "vision.camera.depth.max_rms_mm={} 必须为正",
                    v.camera.depth.max_rms_mm
                ));
            }
            if v.camera.source != "orbbec" && v.camera.source != "orbbec305" {
                warnings.push(format!(
                    "vision.camera.depth.enable=true 但 source={}：深度流只对 orbbec 生效，当前配置会被忽略",
                    v.camera.source
                ));
            }
            if v.camera.depth.apply_hole {
                if !(v.camera.depth.ring_outer > v.camera.depth.ring_inner)
                    || !(v.camera.depth.ring_inner > 0.0)
                {
                    warnings.push(format!(
                        "vision.camera.depth 环形参数非法：ring_inner={} / ring_outer={}（要求 0 < inner < outer）",
                        v.camera.depth.ring_inner, v.camera.depth.ring_outer
                    ));
                }
                if v.camera.depth.ring_dirs < 8 {
                    warnings.push(format!(
                        "vision.camera.depth.ring_dirs={} 太少：至少 8 个方向才能拟合平面",
                        v.camera.depth.ring_dirs
                    ));
                }
                if v.camera.depth.min_ring_points < 8 {
                    warnings.push(format!(
                        "vision.camera.depth.min_ring_points={} 太少（至少 8）",
                        v.camera.depth.min_ring_points
                    ));
                }
                if !(v.camera.depth.hole_z_tol_mm > 0.0)
                    || !(v.camera.depth.hole_tilt_tol_deg > 0.0)
                {
                    warnings.push(format!(
                        "vision.camera.depth 孔判据必须为正（仅留档，未参与判据）：\
                         hole_z_tol_mm={} / hole_tilt_tol_deg={}",
                        v.camera.depth.hole_z_tol_mm, v.camera.depth.hole_tilt_tol_deg
                    ));
                }
                if !(v.camera.depth.below_base_exclude_mm < 0.0) {
                    warnings.push(format!(
                        "vision.camera.depth.below_base_exclude_mm={} 必须为负（低于基准面才剔），\
                         改成 0 或正数会把工件本体的低处一起剔掉",
                        v.camera.depth.below_base_exclude_mm
                    ));
                }
            }
        }
        // 3.2 的台阶判据与域收缩**不受 `depth.enable` 控制**（`3.2` 是独立的建面入口），
        // 所以这两项无条件查，否则配错时一句提示都没有。
        if !(0.0..=0.25).contains(&v.camera.depth.domain_shrink_frac) {
            warnings.push(format!(
                "vision.camera.depth.domain_shrink_frac={} 不在 0~0.25：0=不收缩；\
                 超过 0.1 时域面积会掉 40% 以上，容易跌破 5% 面积门槛",
                v.camera.depth.domain_shrink_frac
            ));
        }
        if !(0.0..=50.0).contains(&v.camera.depth.domain_layer_gap_mm) {
            warnings.push(format!(
                "vision.camera.depth.domain_layer_gap_mm={} 不在 0~50：0=不分层；\
                 大于工件的实际高差就不会分层（等于关闭），设到 10mm 以下会把工件自身起伏切开",
                v.camera.depth.domain_layer_gap_mm
            ));
        }
        if !(0.1..=1.0).contains(&v.camera.depth.domain_layer_min_keep) {
            warnings.push(format!(
                "vision.camera.depth.domain_layer_min_keep={} 不在 0.1~1.0：\
                 分层后保留比例低于它就放弃分层，设 1.0 等于关闭分层",
                v.camera.depth.domain_layer_min_keep
            ));
        }
        if !(0.0..=100.0).contains(&v.camera.depth.nurbs_curv_k) {
            warnings.push(format!(
                "vision.camera.depth.nurbs_curv_k={} 不在 0~100：0 关闭曲率惩罚（默认 3.0，按绝对精度口径取），\
                 50 以上会把马鞍面的真实曲率也削平",
                v.camera.depth.nurbs_curv_k
            ));
        }
        if !(0.15..=1.5).contains(&v.camera.depth.curv_factor_cap) {
            warnings.push(format!(
                "vision.camera.depth.curv_factor_cap={} 不在 0.15~1.5：\
                 它是曲率自适应倍率的上界，1.0=噪声大时不加强（k_eff 不超过 nurbs_curv_k），\
                 1.5=原有行为",
                v.camera.depth.curv_factor_cap
            ));
        }
        if !(0.0..=100.0).contains(&v.camera.depth.fuse_sigma_gate_mm) {
            warnings.push(format!(
                "vision.camera.depth.fuse_sigma_gate_mm={} 不在 0~100：0 关闭（低可信点不剔除），\
                 10 是三场景×门限离线对比推荐值",
                v.camera.depth.fuse_sigma_gate_mm
            ));
        }
        if !(0.0..=0.9).contains(&v.camera.depth.fuse_depth_window_frac) {
            warnings.push(format!(
                "vision.camera.depth.fuse_depth_window_frac={} 不在 0~0.9：0 关闭（不做相机深度分层），\
                 0.15 是 200803 A/B 推荐值",
                v.camera.depth.fuse_depth_window_frac
            ));
        }
        if !(0.0..1.0).contains(&v.camera.depth.fuse_sigma_keep_frac) {
            warnings.push(format!(
                "vision.camera.depth.fuse_sigma_keep_frac={} 不在 [0,1)：0 关闭（用固定门限），\
                 0.40 是 200803 A/B 推荐值（保留 40% 最稳点）",
                v.camera.depth.fuse_sigma_keep_frac
            ));
        }
        if !(0.0..=10.0).contains(&v.camera.depth.fuse_consist_gate_k) {
            warnings.push(format!(
                "vision.camera.depth.fuse_consist_gate_k={} 不在 0~10：0 关闭（退回 max(2mm,3×MAD)），\
                 2.5 是 200803 A/B 推荐值",
                v.camera.depth.fuse_consist_gate_k
            ));
        }
        if !(0.0..=100.0).contains(&v.camera.depth.planar_curv_k) {
            warnings.push(format!(
                "vision.camera.depth.planar_curv_k={} 不在 0~100：平面件使用的 λ（是否启用见 planar_planarity_mm）",
                v.camera.depth.planar_curv_k
            ));
        }
        if !(0.0..=50.0).contains(&v.camera.depth.planar_planarity_mm) {
            warnings.push(format!(
                "vision.camera.depth.planar_planarity_mm={} 不在 0~50：0 关闭平面件自动降 λ，\
                 1.5 是纸盒/泡沫块量级",
                v.camera.depth.planar_planarity_mm
            ));
        }
        if !(0.0..=100.0).contains(&v.camera.depth.s5_warn_mm) {
            warnings.push(format!(
                "vision.camera.depth.s5_warn_mm={} 不在 0~100：0 关闭外推稳定性告警，\
                 8.0 是三场景 λ=0 失控/λ≥3 稳定的分界",
                v.camera.depth.s5_warn_mm
            ));
        }
        if !(v.camera.depth.scan_step_jump_mm > 0.0) {
            warnings.push(format!(
                "vision.camera.depth.scan_step_jump_mm={} 必须为正（自适应时它是上限）",
                v.camera.depth.scan_step_jump_mm
            ));
        }
        if v.limits.working_dist_min_mm > 0.0
            && v.limits.working_dist_max_mm > 0.0
            && v.limits.working_dist_min_mm >= v.limits.working_dist_max_mm
        {
            warnings.push("vision.limits.working_dist_min_mm >= working_dist_max_mm".to_string());
        }
        if v.chase.trigger_frac <= v.chase.target_frac {
            warnings.push(format!(
                "vision.chase.trigger_frac={} 不大于 target_frac={}：追赶触发后立刻再次触发",
                v.chase.trigger_frac, v.chase.target_frac
            ));
        }
        if !(0.0..=1.0).contains(&v.hole.min_roundness) {
            warnings.push(format!(
                "vision.hole.min_roundness={} 不在 0~1：这是圆度 4πA/P² 的下限（1.0 = 完美圆），\
                 0.82 是现场口径；调低会让椭圆/六边形标记也判成孔",
                v.hole.min_roundness
            ));
        }
        // 未接线字段：校验照常跑，但改这些键**不会改变任何行为**。
        //
        // 只在启动时打**一条**汇总（不逐键刷屏）：现场看到一堆 `[配置告警]` 会以为程序出错，
        // 而这些字段是**故意留档**的——结构体是 `deny_unknown_fields`，删字段会让现场旧
        // config.json 直接读不进来，所以只能留。逐键细节在各字段的文档注释里。
        warnings.push(
            "有 9 个留档字段当前实现不读（改它们不生效，**不是错误**）：\
             vision.fov.half_width_mm_at_nominal / nominal_dist_mm（录制链没有 FOV 软限）、\
             vision.limits.min_radius_mm（只随 policy::Limits 传递，无判据）、\
             vision.screw.table_path / mask_inflate_mm / radius_scale / height_margin_mm / \
             stud_nut_factor（screw_table.rs 只被自身单测调用）、\
             vision.camera.depth.hole_z_tol_mm / hole_tilt_tol_deg（仅留档）。\
             字段无法删除：`deny_unknown_fields` 会让含这些键的旧配置读不进来"
                .to_string(),
        );
        if let Some(p) = v.default_rel_pose {
            if quat_norm(&p[3..7]) < 0.99 || quat_norm(&p[3..7]) > 1.01 {
                warnings.push(format!(
                    "vision.default_rel_pose 的四元数模长 {:.4} 不在 1±0.01 内",
                    quat_norm(&p[3..7])
                ));
            }
        }
        // 复位参数自检：只查"一定跑不通或会让安全阀失效"的组合。
        let r = &v.reset;
        if r.max_iters == 0 {
            warnings.push("vision.reset.max_iters=0：目标复位一轮都不跑".to_string());
        }
        if !(r.pos_tol_mm > 0.0) || !(r.rot_tol_deg > 0.0) {
            warnings.push(format!(
                "vision.reset.pos_tol_mm={} / rot_tol_deg={} 必须为正",
                r.pos_tol_mm, r.rot_tol_deg
            ));
        }
        if !(r.step_max_mm > 0.0) || !(r.step_max_deg > 0.0) {
            warnings.push(format!(
                "vision.reset.step_max_mm={} / step_max_deg={} 必须为正",
                r.step_max_mm, r.step_max_deg
            ));
        }
        if r.obs_timeout_ms < 500 {
            warnings.push(format!(
                "vision.reset.obs_timeout_ms={} 偏小（<500ms）：运动/曝光调整期容易误报「视觉不可用」",
                r.obs_timeout_ms
            ));
        }
        if r.stall_rounds == 1 {
            warnings.push("vision.reset.stall_rounds=1：任意一轮都被判停滞（0 = 关闭，≥2 才有意义）".to_string());
        }
        if !(r.z_fall_max_mm > 0.0) {
            warnings.push(format!(
                "vision.reset.z_fall_max_mm={}：复位的第一道安全阀（z 下降上限）等于关闭",
                r.z_fall_max_mm
            ));
        }
        if !(r.max_joint_step_rad > 0.0) || !(r.joint_margin_min_rad >= 0.0) {
            warnings.push(format!(
                "vision.reset.max_joint_step_rad={} / joint_margin_min_rad={} 非法（前者必须为正）",
                r.max_joint_step_rad, r.joint_margin_min_rad
            ));
        }
        warnings
    }
}

/// 配置文件路径：环境变量 > 当前目录 > crate 根目录。
///
/// 视觉端标定完成后要把内参/手眼写回 `config.json` 的 `vision` 段，
/// 所以这里 `pub` 出去，写入端与加载端用同一个路径口径。
pub fn config_path() -> PathBuf {
    if let Ok(path) = env::var("MY_ARM_APP_CONFIG") {
        return PathBuf::from(path);
    }
    let cwd = PathBuf::from("config.json");
    if cwd.exists() {
        return cwd;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config.json")
}

/// 配置全局缓存，**支持热重载**。
///
/// - 第一次调用 [`config`] 才真正读盘；读/解析失败**回退内置默认值**并告警（与改造前一致）；
/// - [`reload_config`] 重新读盘：成功则整体替换；**失败保留旧配置并返回 Err**，
///   避免"文件改到一半就重载"把现场参数悄悄冲成默认值；
/// - 调用方拿到的是 `Arc<AppConfig>` 快照：替换只影响之后新取的快照，
///   已经在执行的流程（手里握着一份 `Arc`）不会中途变参数。
static CFG: OnceLock<RwLock<Arc<AppConfig>>> = OnceLock::new();

fn cfg_cell() -> &'static RwLock<Arc<AppConfig>> {
    CFG.get_or_init(|| RwLock::new(Arc::new(load_from_disk_or_default())))
}

/// 从磁盘加载；失败回退内置默认值（只用于进程内**第一次**加载）。
fn load_from_disk_or_default() -> AppConfig {
    let path = config_path();
    let cfg = match load_from_disk() {
        Ok(cfg) => {
            println!("[配置] 已加载 {}", path.display());
            cfg
        }
        Err(err) => {
            eprintln!(
                "[配置] 读取/解析 {} 失败（{}），本次使用内置默认参数",
                path.display(),
                err
            );
            AppConfig::default()
        }
    };
    report_validate(&cfg);
    cfg
}

/// 从磁盘加载配置文件；失败返回 Err（不静默改行为，供热重载使用）。
fn load_from_disk() -> Result<AppConfig, String> {
    let path = config_path();
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    serde_json::from_str::<AppConfig>(&text).map_err(|e| e.to_string())
}

fn report_validate(cfg: &AppConfig) {
    for warning in cfg.validate() {
        eprintln!("[配置告警] {}", warning);
    }
}

/// 取当前配置快照（Arc）。
///
/// **快照语义**：调用方拿到的是一份不可变快照，`reload_config` 之后才换成新值；
/// 已经握在手里的快照不会被中途改掉。因此约定是——
/// **一次逻辑操作只在入口取一次** `config()`，然后一路往下传 `&AppConfig` 或克隆出来的
/// 段；流程中途不要再去调 `config()`，否则同一个操作里会混用新旧两套参数
/// （热重载只在 `app` 的命令边界发生，见 [`reload_if_changed`]）。
pub fn config() -> Arc<AppConfig> {
    let cell = cfg_cell();
    match cell.read() {
        Ok(guard) => guard.clone(),
        // 锁中毒：取回内部值继续用，绝不 panic（与 LockExt 的容错口径一致）
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// 重新从磁盘加载配置并替换全局缓存（热重载）。
///
/// **调用点只有一个**：`app` 层每接收一条命令、开始执行之前（`app::mod` 的
/// `begin_command`）。这样"改完 `config.json` 直接跑下一条"就能生效，不必重启进程，
/// 而**一次命令内部**拿到的永远是同一份快照（流程中途不再重读，避免半新半旧）。
///
/// 语义（刻意与启动时不同）：
/// - 读不到 / 解析失败 → **保留旧配置**、返回 `Err`，由调用方决定"告警并继续"还是中止；
/// - 成功 → 打印校验告警并替换；已经在跑的流程不受影响（它们持有旧快照）。
///
/// 注意：`#[serde(deny_unknown_fields)]` 下，键名拼错会解析失败 → 走上面的"保留旧配置"，
/// 所以看到"重新加载失败"要先怀疑配置里的键名。
pub fn reload_config() -> anyhow::Result<Arc<AppConfig>> {
    let cfg = load_from_disk()
        .map_err(|err| anyhow::anyhow!("重新加载 {} 失败（{}）；继续使用上次的配置", config_path().display(), err))?;
    report_validate(&cfg);
    let arc = Arc::new(cfg);
    let cell = cfg_cell();
    match cell.write() {
        Ok(mut guard) => *guard = arc.clone(),
        Err(poisoned) => *poisoned.into_inner() = arc.clone(),
    }
    println!("[配置] 已重新加载 {}（对之后取用的参数生效）", config_path().display());
    Ok(arc)
}

/// 内容变了才重载（热重载的**唯一入口**，由 `app` 在每条命令开始前调一次）。
///
/// 判据是文件**内容哈希**而不是 mtime：同一秒内改两次、或编辑器"保存后长度不变"的写法
/// 用时间戳会漏掉。磁盘上根本没这个文件、内容也没变时，直接返回 `Ok(false)`，一声不响。
///
/// 返回 `Ok(true)` = 真的换了新配置；`Err` = 文件变了但解析失败（**保留旧配置**）。
pub fn reload_if_changed() -> anyhow::Result<bool> {
    static LAST: OnceLock<std::sync::Mutex<Option<u64>>> = OnceLock::new();
    use std::hash::{Hash, Hasher};
    let path = config_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return Ok(false); // 没有文件：沿用当前（可能是内置基线）
    };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let digest = hasher.finish();
    let cell = LAST.get_or_init(|| std::sync::Mutex::new(None));
    let unchanged = match cell.lock() {
        Ok(g) => *g == Some(digest),
        Err(p) => *p.into_inner() == Some(digest),
    };
    if unchanged {
        return Ok(false);
    }
    match serde_json::from_str::<AppConfig>(&text) {
        Ok(cfg) => {
            report_validate(&cfg);
            let arc = Arc::new(cfg);
            let store = cfg_cell();
            match store.write() {
                Ok(mut guard) => *guard = arc,
                Err(poisoned) => *poisoned.into_inner() = arc,
            }
            match cell.lock() {
                Ok(mut g) => *g = Some(digest),
                Err(p) => *p.into_inner() = Some(digest),
            }
            println!("[配置] 检测到 {} 有改动，已重新加载（本条命令开始生效）", path.display());
            Ok(true)
        }
        Err(err) => Err(anyhow::anyhow!(
            "{} 已改动但解析失败（{}）；本条命令继续使用上次的配置",
            path.display(),
            err
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 内置默认值必须能通过自身校验的关键项。
    #[test]
    fn default_config_is_consistent() {
        let cfg = AppConfig::default();
        assert!((cfg.planning.servo_dt - SERVO_DT).abs() < 1e-9);
        assert!(cfg.execution.global_scale > 0.0 && cfg.execution.global_scale <= 1.0);
    }

    /// 缺字段的配置文件要能解析（全部字段有默认值）。
    #[test]
    fn partial_config_parses() {
        let cfg: AppConfig = serde_json::from_str(r#"{"execution":{"global_scale":0.2}}"#).unwrap();
        assert!((cfg.execution.global_scale - 0.2).abs() < 1e-12);
        assert!((cfg.planning.servo_dt - SERVO_DT).abs() < 1e-9);
    }

    /// 代码兜底值必须与现场 `config.json` **覆盖同一批键、且每个键的 JSON 类型相同**。
    ///
    /// 守的是"兜底和现场配置描述同一张参数表"：`config.rs` 加字段忘了同步 `config.json`
    /// （或反过来），这里就会红。**具体取值允许不同**——现场调过的开关（倍率、阈值、
    /// 采样周期）不该被当成默认值，也不该要求两者逐位相等。
    ///
    /// 只有**现场标定产物**放宽类型：`intrinsics` / `to_flange` 的默认值必须是"未标定"
    /// （`null`），现场则是有内容的对象 / 数组——键仍然要存在，只是类型必然不同。
    #[test]
    fn defaults_match_config_json() {
        use serde_json::Value;
        let doc: Value = serde_json::from_str(EMBEDDED_CONFIG_JSON).unwrap();
        let def = serde_json::to_value(AppConfig::default()).unwrap();
        /// 标定产物：默认 `null`、现场有值，类型必然不同。
        const LENIENT: [&str; 2] = ["vision.camera.intrinsics", "vision.camera.to_flange"];
        let mut bad: Vec<String> = Vec::new();

        fn kind_of(v: &Value) -> &'static str {
            match v {
                Value::Null => "null",
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            }
        }

        /// 比键集合与类型；对象逐层下钻（键集合两边都要对上）。
        fn walk(path: &str, js: &Value, dv: &Value, bad: &mut Vec<String>) {
            let (ka, kb) = (kind_of(js), kind_of(dv));
            if ka != kb {
                if !LENIENT.contains(&path) {
                    bad.push(format!("{path}: 类型不同（配置={ka} 默认={kb}）"));
                }
                return;
            }
            if let (Value::Object(a), Value::Object(b)) = (js, dv) {
                for (k, v) in a {
                    let p = format!("{path}.{k}");
                    match b.get(k) {
                        Some(d) => walk(&p, v, d, bad),
                        None => bad.push(format!("{p}: 默认值里没有这个键")),
                    }
                }
                for k in b.keys() {
                    if !a.contains_key(k) {
                        bad.push(format!("{path}.{k}: config.json 里没有这个键"));
                    }
                }
            }
        }

        let (Some(doc_obj), Some(def_obj)) = (doc.as_object(), def.as_object()) else {
            panic!("config.json 与默认值都应是 JSON 对象");
        };
        for k in doc_obj.keys() {
            if !def_obj.contains_key(k) {
                bad.push(format!("{k}: 默认值里没有这个顶层键"));
            }
        }
        for k in def_obj.keys() {
            if !doc_obj.contains_key(k) {
                bad.push(format!("{k}: config.json 里没有这个顶层键"));
            }
        }
        for (k, v) in doc_obj {
            if let Some(d) = def_obj.get(k) {
                walk(k, v, d, &mut bad);
            }
        }
        assert!(
            bad.is_empty(),
            "默认值与 config.json 的键集合 / 类型不一致（改一处就要改另一处）：\n{}",
            bad.join("\n")
        );
        // 反序列化必须成功（字段齐全 + 没有未知键），否则说明 config.json 结构有问题
        let _: AppConfig =
            serde_json::from_str(EMBEDDED_CONFIG_JSON).expect("内置 config.json 必须可解析");
    }
    /// 键名拼错必须当场报错（否则会静默用默认值跑实机）。
    #[test]
    fn unknown_key_is_rejected() {
        let bad = r#"{"execution":{"global_scale":0.2,"globalscale":0.3}}"#;
        assert!(serde_json::from_str::<AppConfig>(bad).is_err());
    }
}
