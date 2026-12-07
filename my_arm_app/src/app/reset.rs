//! `r` 位姿复位：关节复位与视觉闭环复位共用一个入口。
//!
//! - `r`     → 复位到 `execution.default_joint`（纯运动学，不碰相机）；
//! - `r <n>` → 视觉闭环复位到 `current_state.json` 的相机-目标相对位姿 `poses[n].rel_pose`；
//!   **视觉不可用 / 目标丢失时退回关节复位**，且用的是关节角记录`poses[n].joint`，不是 `default_joint`

use crate::config::config;
use crate::execution::LockExt;
use crate::public::session;

pub fn run(arg: Option<&str>) -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    let key = arg.map(|s| s.trim()).filter(|s| !s.is_empty());
    match key {
        None => {
            println!("[复位] 关节复位到默认位姿 default_joint");
            joint_to(&robot, cfg.execution.default_joint, "default_joint")
        }
        Some(k) => {
            println!("[复位] 目标 poses[\"{k}\"]：先尝试视觉闭环");
            match crate::vision::reset_menu::cmd_reset(
                &cfg,
                &robot,
                &cfg.paths.current_state_json,
                k,
            ) {
                Ok(()) => Ok(()),
                Err(e) => {
                    println!("[复位] 视觉复位不可用：{e:#}");
                    println!("[复位] 退回关节复位（poses[\"{k}\"].joint）");
                    let entry = crate::execution::get_pose_entry(&cfg.paths.current_state_json, k)?
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "poses[\"{k}\"] 不存在（先做 2.4 工作面标定：建系视位会自动记成 poses 里的一条）"
                            )
                        })?;
                    let q = entry.joint.ok_or_else(|| {
                        anyhow::anyhow!(
                            "poses[\"{k}\"] 没有记录 joint（只有 rel_pose），无法退回关节复位；\
                             可改用 `r`（默认位姿），或重做一次 2.4 建系"
                        )
                    })?;
                    joint_to(&robot, q, &format!("poses[\"{k}\"].joint"))
                }
            }
        }
    }
}

/// 盲 PTP 到目标关节角：安全倍率进、执行、恢复、回存 `current_state.json`。
fn joint_to(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
    target: [f64; 6],
    label: &str,
) -> anyhow::Result<()> {
    let cfg = config();
    let exec = cfg.execution.clone();
    println!("[复位] 运动到 {label}: {:.4?}", target);
    // 复位一律用低倍率 0.1，不要改回 global_scale
    robot.lock_ok().set_scale(0.1);
    let result = crate::execution::wait_until_target_reached(robot, target, &exec);
    robot.lock_ok().set_scale(exec.global_scale);
    result?;
    if let Err(e) =
        crate::execution::print_and_save_state(robot, &cfg.paths.current_state_json)
    {
        println!("[复位] 读取状态失败：{e}");
    }
    println!("[复位] 已到 {label}");
    Ok(())
}
