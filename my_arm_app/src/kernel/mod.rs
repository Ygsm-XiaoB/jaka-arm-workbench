//! 共享内核：曲面工作面（[`surface`]）、工序文件（[`work`]）与运动学（[`kinematics`]）。
//!
//! # 为什么独立成层
//!
//! 这些模块是**领域模型 + 领域能力**，不是零散工具：`Surface` 带 `surface_id` / `plane_id` /
//! `t_b_w_now`，`ProcessFile` 带 schema 版本规则与落盘路径，`KinematicsSolver` 提供 FK / IK。
//! 使用方是五个端——视觉端**生产**（`3.2` 建面、`3.3` 识别后写盘，
//! 手眼标定要用 `solve_ik` 反推关节角）、规划端**消费**（`op` 展开工序、`map_poses_to_joints`）、
//! 仿真端与前端只读、`app` 只读摘要。若把它们放进 `planning/`，视觉端就得依赖规划端的
//! 内部结构——生产者反过来依赖消费者。
//!
//! 依赖方向（单向）：
//!
//! ```text
//! public ← kernel ← planning / vision / sim / ui / app
//! ```
//!
//! 本层**不得** `use` 任何端模块（`planning` / `execution` / `vision` / `analysis` /
//! `sim` / `ui` / `app`）。`surface` 与 `work` 之间可以互相引用——它们同属领域模型的
//! 一个整体（面模型里挂着识别记录、工序文件里挂着障碍几何），拆开任何一个都不完整。
//!
//! # 与 `planning/` 的分工
//!
//! 本层只回答"是什么"与"算得出什么"：数据结构、几何口径、单位约定（文件里毫米/度，
//! 几何计算换米）、以及不含流程的运动学求解。
//! "怎么做"——op 展开、段执行、轨迹生成、菜单流程、位姿精修后的落盘——留在 `planning/`。
//! 所以 `work::run`（工序生成入口）留在 `planning/work.rs`：它是流程，不是数据。
//!
//! `planning/surface.rs` 与 `planning/work.rs` 是转发层，让 `planning::surface::…` /
//! `planning::work::…` 这两个引用路径继续有效；`planning::KinematicsSolver` 是重导出。

use crate::config::{A5_JOINT_MAX, A5_JOINT_MIN};

/// JAKA A5 的真实关节限位（来自 URDF）。全 crate 只此一份，避免各处常量漂移。
///
/// 放在共享内核而不是规划端：`kinematics` 的逐点限位检查与 `planning::limits` 的
/// 安全判据必须用同一份数值，视觉端的可达性预判也读它。
pub const A5_LIMIT_MIN: [f64; 6] = A5_JOINT_MIN;
pub const A5_LIMIT_MAX: [f64; 6] = A5_JOINT_MAX;

pub mod kinematics;
pub mod surface;
pub mod work;
