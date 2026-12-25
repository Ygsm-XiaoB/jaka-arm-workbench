//! 执行端进程级静态量：方案 3 开环标记。
//!
//! 这些量跨线程共享：记录线程读开环标记。
//! 不要在这里放任何按次执行可变、却需要重置的状态（那类状态在 [`crate::execution::cmd_channel`]）。
//!
//! FK 求解器缓存已随 `calc_cartesian_for_jaka` 上移到 [`crate::public::utils`]。

/// 本次执行是否是"方案 3 开环"（没有中间采样），记录线程据此写标记。
pub(crate) static SERVO_OPEN_LOOP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
