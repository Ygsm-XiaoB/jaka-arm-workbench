//! 执行端进程级静态量：FK 求解器缓存、方案 3 开环标记。
//!
//! 这些量跨线程共享：记录线程读开环标记，各执行方案取同一个 FK 求解器，
//! 不要在这里放任何按次执行可变、却需要重置的状态（那类状态在 [`crate::execution::cmd_channel`]）。

use std::sync::OnceLock;

// 缓存 `Result`，初始化失败时把错误带回调用方（成功时是公共求解器 `utils::FkSolver`）
pub(crate) static FK_SOLVER: OnceLock<Result<std::sync::Mutex<crate::public::utils::FkSolver>, String>> =
    OnceLock::new();

/// 本次执行是否是"方案 3 开环"（没有中间采样），记录线程据此写标记。
pub(crate) static SERVO_OPEN_LOOP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
