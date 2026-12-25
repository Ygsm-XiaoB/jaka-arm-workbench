//! 工具（TCP）坐标系模块。
//!
//! 应用层固定工具变换（`_ai_handoff/工具坐标变换方案排序建议.md` 的方案 A）：
//! - [`frame`]：工具参数表（编号 0 起，0 = 不加载工具）+ 法兰↔工具的正/逆变换；
//! - [`calibrate`]：4 点 / 6 点标定的求解与独立校验（纯数学，不碰硬件）；
//! - [`calib_menu`]：实机菜单里的「工具标定」交互流程（读状态 → 求解 → 校验 → 重标/结束）。
//!
//! # 为什么放在这里而不是 `planning/`
//! 工具变换同时被**规划端**（工具空间规划 → 逆变换回法兰）和**分析端**
//! （法兰 FK → 工具位姿）使用，不专属规划；单独成模块可以避免 `planning` 与 `analysis`
//! 互相引用，也方便以后加"多工具 / 换刀"而不动这两个模块的内部。
//!
//! # 坐标系约定
//! `${}^{F}T_{T}$`（本模块的 `ToolFrame::transform()`）= **工具坐标系在法兰坐标系下的位姿**。
//! - 正变换：`T_B_T = T_B_F · T_F_T`（[`ToolFrame::to_tool`]）；
//! - 逆变换：`T_B_F = T_B_T · (T_F_T)^{-1}`（[`ToolFrame::to_flange`]）。
//! 内部一律用 `Isometry3`（米 / 弧度），只在读写文件与终端时转 mm / 度。

// 类型与正/逆变换（纯数据结构，无 IO）
pub mod frame;
// 4 点 / 6 点标定的求解与独立校验（纯数学，不碰硬件）
pub mod calibrate;
// 菜单流程（读状态 → 求解 → 校验 → 重标/结束）
pub mod calib_menu;

pub use frame::{
    TOOL_NONE, ToolFrame, active_tool, builtin_tools, find_tool, load_tool, resolve_tool,
};
