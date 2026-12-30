//! `4 轨迹制作`：4.1 手工规划 / 4.2 视觉录制与跟随 / 4.3 工序文件。
//!
//! 子项产物：
//! - 4.1 → `traj_planning.json`
//! - 4.2 → `traj_vision.json`（录制；"跟随"不落轨迹文件）
//! - 4.3 → `traj_process.json`（按工序文件 `process_targets.json` 生成）

use crate::config::config;
use crate::vision::camera;
use crate::public::menu::{Menu, back_hint};
use crate::public::prompt;
use crate::public::session;

pub fn menu() -> anyhow::Result<()> {
    Menu::new("轨迹制作")
        .item("1", "手工规划（模式/方程/段循环/校验/拼接）")
        .item("2", "视觉录制（只测不控 → 后处理 → 关节平滑）")
        .item("3", "工序文件（JSON/process_targets.json schema 4 → JSON/traj_process.json）")
        .item("4", "工序摘要（点位 / 工序 / 圆孔数量，不改文件）")
        .hint(back_hint())
        .run(|key, _args| match key {
            "1" => {
                manual_plan()?;
                Ok(false)
            }
            "2" => {
                vision_record()?;
                Ok(false)
            }
            "3" => {
                process_file()?;
                Ok(false)
            }
            "4" => {
                process_summary()?;
                Ok(false)
            }
            "0" | "q" | "quit" | "exit" => Ok(true),
            other => {
                println!("未知命令：{other}");
                Ok(false)
            }
        })
}

/// 4.1 手工规划：整段流程在 `planning::interactive::run`（规划参数从 `config.json` 的
/// `planning` 段读，输出固定 `paths.planning_traj_json`）。
pub fn manual_plan() -> anyhow::Result<()> {
    let cfg = config();
    crate::planning::interactive::run(&cfg)
}

/// 4.2 视觉：录制 / 实时跟随。
///
/// 一级菜单没有单独的"跟随"项，两者都收在 4.2 的子选择里：
/// - `1 录制`（默认）：只测不控 → `traj_vision.json`；
/// - `2 跟随`：不落轨迹文件，方案 2（笛卡尔过渡）/ 3（servo_j）现问。
///
/// 进入前要求已完成标定（`vision::ensure_calibrated`）。
fn vision_record() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    crate::vision::ensure_calibrated(&cfg)?;
    println!();
    println!("视觉：1 录制轨迹（只测不控 → traj_vision.json） / 2 实时跟随（不落轨迹文件）");
    let pick = prompt::line_required("请选择（回车 = 1）: ")?;
    camera::ensure_preview_source(&cfg);
    let result = if pick.trim() == "2" {
        let scheme = prompt::line_required(
            "跟随方案（2 = 队列背压下的笛卡尔过渡 / 3 = 伺服透传，回车 = 3）: ",
        )?;
        crate::vision::follow_menu::menu(&cfg, &robot, scheme.trim())
    } else {
    crate::vision::record_menu::menu(&cfg, &robot)
    };
    camera::ensure_preview_source(&cfg);
    result
}

/// 4.3 工序文件。
fn process_file() -> anyhow::Result<()> {
    let cfg = config();
    // 工序生成是**流程**，留在 `planning`（`kernel` 只放数据结构）。
    crate::planning::work::run(&cfg)
}

/// 4.4 工序摘要：只打印点位/工序/圆孔数量，不生成轨迹、不改文件。
fn process_summary() -> anyhow::Result<()> {
    let cfg = config();
    crate::kernel::work::print_summary(&cfg);
    Ok(())
}
