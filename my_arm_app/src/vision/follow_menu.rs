//! 实时跟随（`4.2 → 2 跟随`）的能力层：起视觉线程、按参数选下发方式、调 `vision::follow`
//! 跑实时跟随，最后打印统计。菜单与交互在 `src/app/`，控制律在 `vision::follow`。
//! 
// 相机单例在 `vision::camera`，输入中枢在 `public::input`：这里 glob 引进来，
// `src_slot` / `ensure_preview_source` / `busy_guard` 直接用。

use std::sync::{Arc, Mutex};
use anyhow::Result;

use libjaka::JakaA5;

use crate::config::AppConfig;
use crate::planning::KinematicsSolver;
use crate::vision::{
    follow::{FollowRuntime, FollowScheme, exec_follow},
};
use crate::vision::camera::*;
use crate::public::input::*;

/// 实时跟随的入口。
///
/// `arg` 决定下发方式（在 `4.2` 的子选择里问）：`2` = 方案 2（move_to_with_tol + 队列背压）、
/// `3` 或不带参数 = 方案 3（servo_j 伺服流）。只认这三个取值，没有旧编号兼容。
/// 结束方式有两种：触发停车判定，或全局输入线程读到回车（置 `abort_requested()`，
/// `exec_follow` 每帧检查）。
pub fn cmd_follow(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>, arg: &str) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    let scheme = FollowScheme::from_arg(arg)?;
    println!();
    println!("== 实时跟随 ==");
    println!("下发方式：{}", scheme.label());
    println!("目标怎么动，法兰就怎么动，保持相对位姿不变。Ctrl+C 可中止。");
    println!("开始后… 按回车结束（或触发停车条件自动停）。");

    // 同 record：先确保共享源在，否则跟随循环拿不到帧。
    ensure_preview_source(cfg);
    let thread = spawn_vision_thread(cfg);
    let slot = thread.slot.clone();
    let mut solver = KinematicsSolver::new()?;

    // 不 spawn 读行线程，理由与录制相同（见 `record_menu` 同位置注释：会与 `input_hub` 抢 stdin）：
    // 全局输入线程读到回车时置 `abort_requested()`，`exec_follow` 每帧检查（follow.rs）。
    let stats = {
        let _busy = busy_guard();
        let rt = FollowRuntime {
            cfg,
            slot: &slot,
            solver: &mut solver,
        };
        exec_follow(robot, rt, scheme)?
    };
    println!(
        "[跟随] 统计：{} 帧，观测 {} / 缺 {}，最大 {:.1}mm/s、{:.1}°/s，{}",
        stats.frames,
        stats.obs_consumed,
        stats.obs_missing,
        stats.max_v_mm_s,
        stats.max_omega_deg_s,
        match &stats.stop {
            Some(c) => format!("停车：{}", c.as_str()),
            None => "正常结束".to_string(),
        }
    );
    Ok(())
}

