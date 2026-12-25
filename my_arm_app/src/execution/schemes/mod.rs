//! 三个执行方案，各自一个文件。
//!
//! 方案分派在 [`crate::execution::run::exec_one_segment`]，这里只提供各方案的实现；
//! 每个方案都要求入参是已到达的**起点序列**（首点由调用方先行到位）：
//! - 1 = 直接 PTP（`joint_move` 一次一个点，只看段末点）
//! - 2 = 笛卡尔过渡（带位姿，`move_l` 容差平滑过渡 + 队列背压）
//! - 3 = 伺服透传（8ms 逐帧下发，帧首 poll、只发本帧、退出 drain）
//!
//! # 方案的统一形状
//!
//! 三个方案都只收一个 [`ExecCtx`]、只返回 `Result<()>`。这层抽象不是为了省参数，
//! 而是为了**加方案只改一处**：新方案实现 `fn(&ExecCtx) -> Result<()>`，
//! 在 `run.rs` 的分派表加一行即可，调用方不必为它单独准备参数。
//!
//! 各方案需要的输入不一样，差异写在 [`ExecCtx`] 的字段上：共同项是机器人、关节序列、配置；
//! `poses` 只有方案 2 用，`times` / `sample_sink` / `record_dir` 只有方案 3 用。
//! 每个方案在函数开头把自己要的字段取出来并校验（缺了报明确错误），
//! 于是"某方案缺哪个输入"是代码而不是注释。

use std::sync::{Arc, Mutex};
use std::time::Instant;

use libjaka::JakaA5;

use crate::config::ExecutionConfig;

/// 三个执行方案共用的输入。
///
/// 字段的可选性就是"哪个方案需要它"的说明书；方案内部各自校验必需项，
/// 调用方只负责把手里有的都填上。
pub struct ExecCtx<'a> {
    pub robot: &'a Arc<Mutex<JakaA5>>,
    /// 已到达的起点序列（首点由调用方先行到位）
    pub joints: &'a [[f64; 6]],
    /// 与 `joints` 逐点对应的位姿（mm + 度）；长度不齐时传 `None`，方案 2 会退回 FK
    pub poses: Option<&'a [[f64; 6]]>,
    /// 与 `joints` 逐点对应的绝对时间（秒）；方案 3 必需
    pub times: Option<&'a [f64]>,
    pub cfg: &'a ExecutionConfig,
    /// 逐帧取样通道（记录线程用）；方案 3 用
    pub sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
    /// 逐帧诊断 CSV 的落地目录（取自 `config.paths.realtime_record_dir`）；方案 3 用
    pub record_dir: &'a str,
}

mod cartesian;
mod ptp;
mod servo;

pub use cartesian::exec_cartesian_blending;
pub use ptp::exec_ptp_direct;
pub(crate) use servo::apply_servo_filter;
pub use servo::exec_servo_traj;
