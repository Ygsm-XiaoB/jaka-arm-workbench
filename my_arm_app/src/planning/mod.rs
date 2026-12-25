//! 轨迹规划端。
//!
//! 子模块分工：
//! - 运动学（FK / IK / 位姿序列 → 关节序列）：实现在 [`crate::kernel::kinematics`]，这里只重导出
//! - [`generate`]：位姿方程 → 位姿序列（弧长等距）
//! - [`resample`]：几何 / 时间重采样、时间律 [`TimeLaw`] 与低通滤波
//! - [`scurve`]：标量 S 曲线（关节弧长与笛卡尔弧长共用的唯一时间律实现）
//! - [`simplify`]：末端弦高判据的 RDP 抽稀
//! - [`limits`]：限位 / 奇异 / 步长预算 / 等效速度 / 设计曲线偏差
//! - [`traj_file`]：schema 3 轨迹文件写出
//! - [`automode`]：按轨迹特征推荐执行方案
//! - [`seam`]：段间接缝判据 + 关节空间圆角
//! - [`collision`]：工具 vs 非末端连杆的自碰撞近似检查
//! - [`trajectory_lib`]：常用位姿方程库 + 终端交互选择（只在 free_pose 模式使用）
//! - [`spec_import`]：`spec_traj.json` → 终端输入序列 → 子进程自动规划
//! - [`interactive`]：手工逐段交互规划（终端菜单流程由 `src/app/` 编排）
//! - [`segment`]：段描述 [`SegmentPlan`] + 执行层 [`execute_segments`]（两个入口共用）
//! - [`op`]：工序文件 schema 4 的 `steps[]` → op 展开 → 段执行（`4.3` / `--internal-op`）
//! - [`surface`]：**转发到 [`crate::kernel::surface`]**（曲面工作面的求值 / 法向 / 求交 / 距离 / 拟合 / 配准在那里）
//! - [`work`]：**转发到 [`crate::kernel::work`]**（工序文件的结构在那里），本模块只保留生成入口 `run`
//!
//! 单位口径：**规划端内存里用米**（关节角 rad、位置 m、位姿 `Isometry3` 平移 m）；
//! **落盘与终端一律 mm / 度**（`pose_mm_deg`）。跨这条线的地方各自显式乘/除 1000，
//! 视觉链路的换算入口是 `public::geom::iso_from_fk`（它只负责米→毫米那一步）。
//! 通用终端输入（读行、数字、向量、y/N、菜单，含 EOF 策略）在 crate 根的 [`crate::public::prompt`]。

// JAKA A5 的真实关节限位在 `crate::kernel`：`kinematics` 的逐点限位与 `limits` 的安全判据
// 必须共用同一份数值，所以只在那里定义一次，这里重导出。
pub use crate::kernel::{A5_LIMIT_MAX, A5_LIMIT_MIN};

// ==================== 一、纯数学：不碰文件、不碰硬件 ====================
// FK / IK 在 `crate::kernel::kinematics`（视觉端手眼标定也用 `solve_ik`）。
// S 曲线加减速（时间参数化）
mod scurve;
// 重采样（等距 / 等时）
mod resample;
// 轨迹简化（RDP / 共线剔除）
mod simplify;
// 关节限位与可达性
mod limits;
// 自碰撞检查（胶囊近似）
pub mod collision;
// 段间接缝处理
mod seam;

// ==================== 二、生成：把段变成关键点序列 ====================
// 轨迹生成（直线 / 圆弧 / 关节插补 → 关键点）
mod generate;
// automode 标注（段执行方案标记）
mod automode;
// 段描述 + 执行层：手工规划与工序生成共用（拼接 / 定稿 / 落盘）。
pub mod segment;

// ==================== 三、序列化：与文件 / 外部规格打交道 ====================
// 轨迹文件读写与校验（`traj_*.json`）
mod traj_file;
// 常用位姿方程库（位置方程 + 姿态方程）与终端交互选择；只有 free_pose 模式用，故对外 `pub`。
pub mod trajectory_lib;
// 规格文件导入：`spec_traj.json` → 终端输入序列 → 子进程自动规划（`interactive` 的"规划方式"菜单用）。
pub mod spec_import;

// ==================== 四、流程：菜单背后的实现 ====================
// 工序文件 schema 4 的 op 展开与执行（`4.3` 菜单 / `--internal-op`）。
pub mod op;
// 交互式手工规划：每段"选模式 → 规划 → 安全校验 → 落位/拼接"的实现层。
pub mod interactive;
// 段定稿：原始 IK 点 → 可写出的段（抽稀 / 时间律 / 校验 / automode），手工段与工序段共用。
pub mod finalize;

// ==================== 五、领域模型转发（实现在 kernel） ====================
// 曲面工作面：实现在 `crate::kernel::surface`，这里只做转发，保留 `planning::surface::…` 引用。
pub mod surface;
// 工序文件：结构在 `crate::kernel::work`，这里只做转发 + 保留生成入口 `run`（流程不进领域层）。
pub mod work;

pub use automode::attach_automode;
pub use collision::{inspect_self_collision, Capsule};
pub use generate::{generate_trajectory, generate_trajectory_keyed};
pub use crate::kernel::kinematics::KinematicsSolver;
pub use op::run_op;
pub use segment::{execute_segments, ExecCtx, SegmentPlan, SeamPolicy};
pub use limits::{
    SafetyReport, calculate_step_budget, check_step_accel,
    check_step_velocity, inspect_joint_limits_and_singularity, pose_curve_error,
    report_step_accel,
};
pub use resample::{arc_resample, global_velocity_smooth_resample, low_pass_filter, TimeLaw};
pub use scurve::SCurve;
pub use simplify::dynamic_safe_rdp_cartesian;
pub use seam::{append_with_seam, check_seam, SeamParams};
pub use surface::{
    Datum, FitStat, Hit, PlaneBatch, PlaneCalib, PlaneStats, Surface, SurfPatch,
};
pub use traj_file::{
    build_keys, build_points, check_step_budget, save_traj, save_traj_full, SeamRecord,
    SegmentOut, TrajKeyPoint, TrajServoPoint,
};
