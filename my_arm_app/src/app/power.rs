//! 会话级动作：上电使能 / 故障清除 / 去使能下电（一级菜单 `1` / `9` / `10`）。
//!
//! 时序：
//! - `1` 上电使能：上电 → **等 10s** → 使能；
//! - `10` 去使能下电：去使能 → **等 3s** → 下电。
//!
//! 为什么上电后必须等：控制器上电到"可接受使能"有硬件自检窗口，紧接着使能有概率被拒；
//! 为什么下电前要等：去使能后抱闸与母线放电需要时间，立刻下电偶发通讯异常。

use std::time::Duration;
use robot_behavior::behavior::*;

use crate::config::config;
use crate::execution::LockExt;
use crate::public::session;
use crate::public::utils::PUSH_FRESH_MS;

/// 上电 → 使能之间的固定等待（硬件自检窗口，见模块头）。
pub const POWER_ON_SETTLE_SECS: u64 = 10;
/// 去使能 → 下电之间的固定等待（抱闸与母线放电，见模块头）。
pub const POWER_OFF_SETTLE_SECS: u64 = 3;

fn countdown(secs: u64, what: &str) {
    for left in (1..=secs).rev() {
        println!("  {} 还有 {}s", what, left);
        std::thread::sleep(Duration::from_secs(1));
    }
}

pub fn power_on() -> anyhow::Result<()> {
    let robot = session::robot()?;
    println!("[上电] 上电中...");
    robot
        .lock_ok()
        .init()
        .map_err(|e| anyhow::anyhow!("上电失败: {e:?}"))?;
    println!(
        "[上电] 已上电，等待 {}s 后自动使能（这段时间不要碰示教器）",
        POWER_ON_SETTLE_SECS
    );
    countdown(POWER_ON_SETTLE_SECS, "[上电]");

    println!("[使能] 使能中...");
    robot
        .lock_ok()
        .enable()
        .map_err(|e| anyhow::anyhow!("使能失败: {e:?}"))?;
    println!("[使能] 已使能");

    // 状态推送（TCP 10000）的 enabled 实测滞后 1~3s，使能后立刻执行轨迹会被
    // "机器人未使能" 误拦。这里等推送确认，最多 3s；超时只告警（执行前还会再查一次）。
    let state_arc = { robot.lock_ok().get_shared_state() };
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut confirmed = false;
    while std::time::Instant::now() < deadline {
        let synced = state_arc
            .read()
            .map(|s| s.enabled[0] && s.is_fresh(Duration::from_millis(PUSH_FRESH_MS)))
            .unwrap_or(false);
        if synced {
            confirmed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    if confirmed {
        println!("[使能] 实机状态推送已确认 enabled=true");
    } else {
        println!("[使能] 警告：3s 内推送未刷新到实机状态 enabled=true，继续（执行前还会再检查一次）");
    }
    Ok(())
}

/// `9` 故障清除：清控制器报警（协议 `clear_error`）。
pub fn clear_fault() -> anyhow::Result<()> {
    let robot = session::robot()?;
    println!("[故障清除] 清理报警中...");
    robot
        .lock_ok()
        .clear_emergency_stop()
        .map_err(|e| anyhow::anyhow!("清除实机故障失败: {e:?}"))?;
    println!("[故障清除] 已发送清错指令");
    // 回读一次，把结果直接告诉现场（失败也不当作命令失败）
    if let Ok(snap) = robot.lock_ok().read_state() {
        if snap.error_code.is_empty() || snap.error_code == "0" {
            println!("[故障清除] 当前无报警");
        } else {
            println!(
                "[故障清除] 仍有报警 0x{}（{}）——可能需要在示教器上复位后重试",
                snap.error_code, snap.error_msg
            );
        }
    }
    Ok(())
}

/// `10` 去使能下电。
pub fn power_off() -> anyhow::Result<()> {
    let robot = session::robot()?;
    println!("[下电] 去使能中...");
    robot
        .lock_ok()
        .disable()
        .map_err(|e| anyhow::anyhow!("去使能失败: {e:?}"))?;
    println!(
        "[下电] 已去使能，等待 {}s 后下电",
        POWER_OFF_SETTLE_SECS
    );
    countdown(POWER_OFF_SETTLE_SECS, "[下电]");
    println!("[下电] 下电中...");
    robot
        .lock_ok()
        .shutdown()
        .map_err(|e| anyhow::anyhow!("下电失败: {e:?}"))?;
    println!("[下电] 已下电");
    // 下电后推送会停：把配置里的连接状态提示一下，避免下一次命令误以为"没反应"
    let cfg = config();
    println!(
        "[下电] 提示：控制器 {} 已断电；再上电请先用 1（会重新走 10s 等待）",
        cfg.execution.jaka_ip
    );
    Ok(())
}
