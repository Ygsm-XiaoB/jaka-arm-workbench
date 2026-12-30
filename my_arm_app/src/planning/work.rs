//! 工序文件 `process_targets.json`（schema 4）：**结构与几何口径已迁到
//! [`crate::kernel::work`]，本文件只做转发，并保留生成入口 [`run`]**。
//!
//! 保留转发的理由与 `planning/surface.rs` 相同：让 `crate::planning::work::…` 这条旧路径
//! 继续可用（`app/make.rs` 的 `4.3 工序文件` 与 `vision/obs_session.rs` 都按这个名字调
//! [`run`]）。**新代码请直接写 `crate::kernel::work`**。
//!
//! 结构、schema 版本规则（`schema ≤ 3` 直接拒读）、两个面（基准面 `T_b_p` 与工作面）的
//! 区别、以及单位口径（文件里毫米/度、进几何计算换米）都在 [`crate::kernel::work`] 的
//! 模块文档里，本文不复述。

pub use crate::kernel::work::*;

use anyhow::Result;

/// 工序生成入口：解析工序文件 → op 展开 → 段执行 → 写 `traj_process.json`。
///
/// 这条是**流程**而非领域模型，所以留在 `planning`、不进 `kernel`。
/// 实现在 [`crate::planning::op::run_op`]。
pub fn run(cfg: &crate::config::AppConfig) -> Result<()> {
    crate::planning::op::run_op(cfg)
}
