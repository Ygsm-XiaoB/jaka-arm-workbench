//! 记录 / 轨迹分析模块。
//!
//! - [`types`]：两种输入文件的结构
//! - [`filters`]：去重 / 重采样 / 平滑 / 中心差分 / 包络降采样
//! - [`cartesian`]：FK 求解器 + 位置与姿态差分
//! - [`metrics`]：指标计算与终端报表
//! - [`plot2d`] / [`plot3d`] / [`plot_common`]：总图（5 列 20 幅）、3D 轨迹图与共用字体
//! - [`io`]：参考轨迹读取
//! - [`pipeline`]：按阶段编排的完整分析流程（对外唯一入口 [`run`]）
//!
//! 对外只导出 [`AnalysisInput`] 与 [`run`]，其余项为 `pub(crate)`：
//! example 只需要"解析命令行 → 调 run"，细节留在库内，公开面不再随实现膨胀。

mod cartesian;
mod filters;
mod io;
mod metrics;
mod pipeline;
mod plot2d;
mod plot3d;
pub(crate) mod plot_common;
mod types;

pub use pipeline::{AnalysisInput, run};
