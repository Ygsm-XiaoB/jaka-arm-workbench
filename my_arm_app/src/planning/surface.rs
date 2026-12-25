//! 曲面工作面：**实现已迁到 [`crate::kernel::surface`]，本文件只做转发**。
//!
//! 保留这层转发，是为了让 `crate::planning::surface::…` 这条旧路径继续可用：
//! `planning/mod.rs` 的门面转出（`planning::Surface` 等名字）与
//! `examples/sim_lab/*` 的十几处引用都还走这条路径。
//! **新代码请直接写 `crate::kernel::surface`**；等 `sim_lab` 也改指 `kernel` 后，
//! 这层可以删掉。
//!
//! 曲面模型的坐标系与单位口径（只有一个几何系 `p`、`(u,v)` 恒在 `p` 系、
//! 文件里毫米/度而几何计算用米）见 [`crate::kernel::surface`] 的模块文档。

pub use crate::kernel::surface::*;
