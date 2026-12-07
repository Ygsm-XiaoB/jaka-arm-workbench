//! 方案 1（PTP 直达）。
//!
//! 用 `move_to`（阻塞 PTP，每点减速到 0），只看段末点、**丢弃路径形状**。
//! 适合"纯 joint 段"（关节空间直接给增量，本来就没有形状要求）。

use std::sync::{Arc, Mutex};

use libjaka::JakaA5;
use robot_behavior::behavior::*;
use robot_behavior::RobotException;

use super::super::cmd_channel::set_cmd;
use super::super::robot_io::{LockExt, poll_until_arrived};
use crate::config::ExecutionConfig;

// ==================== 轨迹执行方案集====================

/// 【方案1】：PTP 直达终点（最快，但只保证终点、不保证路径）
///
/// 直接忽略中间点，走到最终目标。
pub fn exec_ptp_direct(
    robot: &Arc<Mutex<JakaA5>>,
    joints_only: &[[f64; 6]],
    cfg: &ExecutionConfig,
) -> anyhow::Result<()> {
    if joints_only.is_empty() {
        return Err(RobotException::CommandException("传入的轨迹点为空！".to_string()).into());
    }
    let target = *joints_only.last().unwrap();
    set_cmd(target); // 记录 q_cmd
    {
        let mut r = robot.lock_ok();
        println!("[PTP终点模式] 正在运动到终点..");
        println!(
            "[PTP终点模式] 注意：本方案只保证终点精确，不保证路径形状，路径偏差预期 0.005~0.012 rad"
        );
        if let Err(e) = (&mut *r).move_to::<JointSpace<6>>(target) {
            println!("[PTP终点模式] TCP 报错:方案1 PTP 直达失败: {:?}", e);
            return Err(e.into());
        }
    } // 释放锁
    println!("[PTP终点模式] 等待控制器执行完剩余轨迹...");
    let final_target = *joints_only.last().unwrap();
    poll_until_arrived(robot, &final_target, cfg, false)?;

    println!("[PTP终点模式] 轨迹执行完毕。");
    Ok(())
}
