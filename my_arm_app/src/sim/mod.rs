//! 仿真端：场景构建与回放。
//!
//! 与 [`crate::execution`] **分开**：这里不连控制器、不发 TCP、不写记录文件，
//! 只在 Bullet 里建场景并把轨迹放出来。
//!
//! 入口只有一个：[`scene::run`]（`ScenePlayback` 控制起点/倍率/暂停/循环/播完是否退出/
//! 是否接管 stdin）。生产菜单 `5 仿真预览` 在 `app::run::sim_preview` 里直接调它，
//! **不再有一层 `run_sim` 薄封装**。
//!
//! **别把场景代码写回 `execution/`**：执行端只认控制器与轨迹，仿真端的 Bullet 场景
//! （网格、mesh、工具跟随）与它是两件事。

pub mod scene;
pub mod cli;
