//! 三个执行方案，各自一个文件。
//!
//! 方案分派在 [`crate::execution::run::exec_one_segment`]，这里只提供各方案的实现；
//! 每个方案都要求入参是已到达的**起点序列**（首点由调用方先行到位）：
//! - 1 = 直接 PTP（`joint_move` 一次一个点，只看段末点）
//! - 2 = 笛卡尔过渡（带位姿，`move_l` 容差平滑过渡 + 队列背压）
//! - 3 = 伺服透传（8ms 逐帧下发，帧首 poll、只发本帧、退出 drain）

mod cartesian;
mod ptp;
mod servo;

pub use cartesian::exec_cartesian_blending;
pub use ptp::exec_ptp_direct;
pub(crate) use servo::apply_servo_filter;
pub use servo::exec_servo_traj;
