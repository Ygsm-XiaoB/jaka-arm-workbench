//! 实机菜单里的「工具标定」交互流程。
//!
//! 入口是一级菜单 `2 基础标定` → `3 工具标定`（`app::calib::tool_calib` → [`menu`]）。
//! 选 4/6 点标定 → 依次把工具尖端移动到标定点并读状态 → 求解 → 可选独立校验 →
//! 回菜单（再次进入即"重新标定"，选 0 返回即"结束"）。
//!
//! 约定：
//! - 标定点由**操作员手动**把机械臂/TCP 移到位置，程序只负责"读状态"；
//! - 读到的关节角经 FK 转成法兰位姿（`public::utils::calc_cartesian_for_jaka`，与执行端同源）；
//! - 标定结果默认先算出来给现场看，问过之后才写 `tool_calibration.json`。

use std::sync::{Arc, Mutex};

use anyhow::Context;
use libjaka::JakaA5;

use super::calibrate::{self, CalibMethod, CalibSample, CalibrationRecord};
use super::frame::{self, ToolFrame};
use crate::config::config;
use crate::execution::read_robot_state;
use crate::public::utils::calc_cartesian_for_jaka;
use crate::public::prompt::{self, Eof};

/// 进入「工具标定」子菜单。
///
/// 命名约定与其余各端一致：**一条菜单流程的入口叫 `menu`**，单条命令才叫 `cmd_*`
/// （见 `vision::calib_menu`）。模块名已经是 `calib_menu`，所以外部读作
/// `tool::calib_menu::menu`，不会与"模块叫 menu、函数也叫 menu"的重复混淆。
pub fn menu(robot: &Arc<Mutex<JakaA5>>) -> anyhow::Result<()> {
    let cfg = config();
    let active = frame::active_tool(&cfg)
        .map(|t| format!("{}（{}）", t.id, t.name))
        .unwrap_or_else(|e| format!("{}（配置无效：{}）", cfg.tool.active_id, e));
    println!();
    println!("=================== 工具标定 ===================");
    println!("  当前配置的工具：{}", active);
    loop {
        println!();
        println!("  1 | 4 点标定（只求 TCP 位置，工具姿态=法兰姿态）");
        println!("  2 | 6 点标定（TCP 位置 + 工具姿态：Z 轴 / X 轴方向）");
        println!("  3 | 校验已有标定（用独立校验点算偏差）");
        println!("  0 | 返回主菜单");
        let Some(line) = prompt::line("请选择: ") else {
            println!("终端输入已结束（EOF），退出工具标定");
            return Ok(());
        };
        match line.as_str() {
            "1" => calibrate_menu(robot, CalibMethod::FourPoint)?,
            "2" => calibrate_menu(robot, CalibMethod::SixPoint)?,
            "3" => verify_menu(robot)?,
            "0" | "q" | "quit" | "exit" => return Ok(()),
            "" => continue,
            other => println!("未知选项: {}", other),
        }
    }
}

/// 4/6 点标定主流程。
fn calibrate_menu(robot: &Arc<Mutex<JakaA5>>, method: CalibMethod) -> anyhow::Result<()> {
    println!();
    println!("--- {} ---", method.label());
    println!("操作说明：");
    println!("  - 用示教器/手动方式把**工具尖端**移动到标定点，然后回车，程序读取当前状态；");
    println!("  - 4 个点必须触碰同一个固定参考点，且**姿态明显不同**（至少相差 10°）；");
    if method == CalibMethod::SixPoint {
        println!("  - 第 5 点：从第 4 点**保持姿态**沿工具 Z 轴平移一段（建议 50~100mm）；");
        println!("  - 第 6 点：从第 5 点**保持姿态**沿工具 X 轴平移一段（建议 30~80mm）。");
    }
    let n = method.points_needed();
    let mut samples: Vec<CalibSample> = Vec::with_capacity(n);
    for i in 0..n {
        println!();
        println!("[第 {}/{} 点] {}", i + 1, n, point_hint(method, i));
        // EOF 不能当成"已就绪"：那会在终端结束时凭空采一个点进标定样本。
        let line = prompt::line_required("        就绪后按回车读取状态（输入 q 取消）: ")?;
        if matches!(line.as_str(), "q" | "quit" | "exit") {
            println!("已取消本次标定。");
            return Ok(());
        }
        let sample = capture(robot)?;
        print_sample(i + 1, &sample);
        samples.push(sample);
    }

    let default_id = config().tool.active_id.max(1);
    let id = prompt::u8_value(
        "标定结果保存为工具编号（0 = 不加载工具）",
        default_id,
        Eof::Fallback,
    )?;
    anyhow::ensure!(id != frame::TOOL_NONE, "工具编号 0 表示不加载工具，不能作为标定结果");
    let name = format!("标定工具 {}（{}）", id, method.label());

    let outcome = calibrate::solve(&samples, method, id, &name)
        .context("标定求解失败（数据不够或点选得不好）")?;

    println!();
    println!("================ 标定结果 ================");
    let off = outcome.tool.offset_mm_deg();
    println!("工具编号   : {}", outcome.tool.id);
    println!("工具名称   : {}", outcome.tool.name);
    println!(
        "工具偏移   : X={:.2} mm, Y={:.2} mm, Z={:.2} mm, RX={:.3}°, RY={:.3}°, RZ={:.3}°",
        off[0], off[1], off[2], off[3], off[4], off[5]
    );
    println!(
        "标定固定点 : X={:.2} mm, Y={:.2} mm, Z={:.2} mm",
        outcome.fixed_point_mm[0], outcome.fixed_point_mm[1], outcome.fixed_point_mm[2]
    );
    println!(
        "拟合残差   : rms {:.3} mm, max {:.3} mm（**这是拟合残差，不是精度**）",
        outcome.rms_mm, outcome.max_mm
    );
    if outcome.max_mm > 1.0 {
        println!("警告：残差偏大（>1mm），请检查是否真的碰到了同一个参考点、姿态变化是否足够。");
    }

    if prompt::confirm(
        "是否用**独立校验点**校验这套标定（强烈建议）？",
        true,
        Eof::Fallback,
    )? {
        verify_with(robot, &outcome.tool, outcome.fixed_point_mm)?;
    }

    if prompt::confirm("是否保存这套标定结果到 JSON/tool_calibration.json？", true, Eof::Fallback)? {
        let record = CalibrationRecord::from_outcome(&outcome);
        let path = calibrate::save_record(&record)?;
        println!("已保存：{}", path.display());
        println!(
            "提示：把 config.json 的 \"tool\": {{ \"active_id\": {} }} 设为该编号，\
             规划端与分析端会自动使用这套标定结果（优先于内置标称参数）。",
            outcome.tool.id
        );
    }

    println!();
    println!("本次标定结束：再次选择 1/2 可重新标定，选择 0 返回主菜单。");
    Ok(())
}

/// 校验已有标定（从 `tool_calibration.json` 取固定点）。
fn verify_menu(robot: &Arc<Mutex<JakaA5>>) -> anyhow::Result<()> {
    let default_id = config().tool.active_id.max(1);
    let id = prompt::u8_value("要校验的工具编号", default_id, Eof::Fallback)?;
    let file = calibrate::load_file(&calibrate::calibration_path());
    let record = file.tools.iter().find(|r| r.id == id).ok_or_else(|| {
        anyhow::anyhow!(
            "{} 里没有工具 {} 的标定记录：请先做 1/2 标定并保存",
            calibrate::calibration_path().display(),
            id
        )
    })?;
    let tool = ToolFrame::from_mm_deg(record.id, record.name.clone(), record.offset_mm_deg);
    println!();
    println!("校验工具 {}（{}），标定 rms {:.3} mm", record.id, record.name, record.rms_mm);
    verify_with(robot, &tool, record.fixed_point_mm)
}

/// 用独立校验点校验：不参与求解，只统计"工具尖端点 vs 标定固定点"的距离。
fn verify_with(
    robot: &Arc<Mutex<JakaA5>>,
    tool: &ToolFrame,
    fixed_point_mm: [f64; 3],
) -> anyhow::Result<()> {
    let n = prompt::u8_value("校验点数（建议 3~5，至少 1）", 3, Eof::Fallback)? as usize;
    if n == 0 {
        // 0 点 = 一个校验点都不采，`verify` 会给出 mean/max 全 0 的"偏差 < 0.5mm"结论。
        // 没做过校验却打印"可用"，现场会据此上机，所以这里直接不判。
        println!("校验点数不能为 0（至少要采 1 个点）；本次不做校验。");
        return Ok(());
    }
    println!();
    println!(
        "请把工具尖端依次移动到 {} 个**校验点**（与标定点的位置/姿态都要不同），\
         到达后回车读取状态。",
        n
    );
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let line = prompt::line_required(&format!(
            "[校验 {}/{}] 就绪后按回车读取状态（输入 q 取消）: ",
            i + 1,
            n
        ))?;
        if matches!(line.as_str(), "q" | "quit" | "exit") {
            println!("已取消校验。");
            return Ok(());
        }
        let sample = capture(robot)?;
        print_sample(i + 1, &sample);
        samples.push(sample);
    }
    let report = calibrate::verify(&samples, tool, fixed_point_mm);
    println!();
    println!("================ 校验结果 ================");
    if report.per_point_mm.is_empty() {
        // 防御：空样本的 mean/max 都是 0，会得出"偏差 < 0.5mm，可用"的假结论。
        println!("未采集到校验点，本次不判。");
        return Ok(());
    }
    for (i, d) in report.per_point_mm.iter().enumerate() {
        println!("  校验点 {:<2}: {:.3} mm", i + 1, d);
    }
    println!(
        "  平均偏差 {:.3} mm，最大偏差 {:.3} mm（工具 {}）",
        report.mean_mm, report.max_mm, tool.id
    );
    println!(
        "提示：这是**工具 TCP 位置**的独立校验；姿态精度还需用第 5/6 点的轴向偏差另行判断。"
    );
    if report.max_mm > 1.0 {
        println!("结论：偏差超过 1 mm，建议重新标定（或检查工具是否松动）。");
    } else if report.max_mm > 0.5 {
        println!("结论：偏差 0.5~1 mm，可用于一般作业；高精度任务建议重标或加补偿。");
    } else {
        println!("结论：偏差 < 0.5 mm，标定结果可用。");
    }
    Ok(())
}

// ==========================================================================
// 读数与终端小工具
// ==========================================================================

/// 读一次实机状态：关节角 → FK → 法兰位姿。
fn capture(robot: &Arc<Mutex<JakaA5>>) -> anyhow::Result<CalibSample> {
    let q = read_robot_state(robot)?;
    let pose = calc_cartesian_for_jaka(&q).context("FK 计算法兰位姿失败（URDF 是否可用？）")?;
    Ok(CalibSample {
        flange_mm_deg: pose,
    })
}

fn print_sample(i: usize, s: &CalibSample) {
    let p = s.flange_mm_deg;
    println!(
        "        已读取第 {} 点：法兰 X={:.2}, Y={:.2}, Z={:.2} mm，RX={:.2}°, RY={:.2}°, RZ={:.2}°",
        i, p[0], p[1], p[2], p[3], p[4], p[5]
    );
}

fn point_hint(method: CalibMethod, i: usize) -> &'static str {
    match (method, i) {
        (_, 0..=3) => "把工具尖端移动到固定参考点（4 个点要触碰同一位置，姿态尽量不同）",
        (CalibMethod::SixPoint, 4) => "保持姿态，把工具尖端沿**工具 Z 轴**平移一段",
        (CalibMethod::SixPoint, 5) => "保持姿态，把工具尖端沿**工具 X 轴**平移一段",
        _ => "",
    }
}
