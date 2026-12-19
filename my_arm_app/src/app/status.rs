//! `3 状态读取`：3.1 机械臂状态 / 3.2 工作面识别 / 3.3 工作点位识别 / 3.c 清空工作点。
//!
//! 3.2 只回答"面长什么样"（`surface`），3.3 只回答"工件上有哪些点位"（`points`）。
//! 两者分开是因为变更来源不同：
//!
//! | 变了什么 | 要重做 |
//! |---|---|
//! | 基准面（`2.4` 重新标定） | 面与点都作废 |
//! | 工件形状（换型号） | 3.2 重拟合面（点一并作废） |
//! | **同形状工件、面内挪了位置** | `2.6 工件定位`（按实测搬点表；面与 `t_b_p` 不动） |
//! | **换件后姿态/高度也变了** | 3.2 重拟合面 → 3.3 重识别（或把板放进视野让 3.3 当场重解） |
//! | 工件上多/少了个孔 | 3.3 再识别一批（累计进点表） |
//! | 点位是一批误检 | `3.c` 清空（可在 3.3 落盘时选"替换"） |

use crate::config::config;
use crate::public::menu::{Menu, back_hint};
use crate::public::prompt;
use crate::public::session;
use crate::vision::feature_detect::FeatureKind;

pub fn menu() -> anyhow::Result<()> {
    Menu::new("状态读取")
        .item("1", "机械臂状态读取（关节角 / 位姿 → current_state.json）")
        .item("2", "工作面识别（面从哪来：基准面 / 点云 / STL → surface）")
        .item("3", "工作点位识别（类型见下级菜单 → points）")
        .item("c", "清空工作点（points / observations，可选连 steps）")
        .hint(back_hint())
        .run(|key, _args| match key {
            "1" => {
                robot_state()?;
                Ok(false)
            }
            "2" => {
                let cfg = config();
                // 不预先连机械臂：3.2 里只有真正取相机/走位时才连（离线多视位不需要）
                crate::vision::surface_scan::run_menu(&cfg, None)?;
                Ok(false)
            }
            "3" => {
                work_points()?;
                Ok(false)
            }
            "c" | "C" => {
                clear_work_points()?;
                Ok(false)
            }
            "0" | "q" | "quit" | "exit" => Ok(true),
            other => {
                println!("未知命令：{other}");
                Ok(false)
            }
        })
}

fn robot_state() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    match crate::execution::read_robot_state(&robot) {
        Ok(_) => {
            crate::execution::print_and_save_state(&robot, &cfg.paths.current_state_json)?;
            Ok(())
        }
        Err(e) => {
            println!("[状态] 读取失败：{e}");
            Ok(())
        }
    }
}

/// 3.3 的下级菜单：先选目标类型，再跑识别。
///
/// 选"全部"时只跑**支持**的类型（角点与 ArUco 会显式提示为什么不做，不静默跳过）。
fn work_points() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    println!();
    println!("== 3.3 工作点位识别 · 检测后端 ==");
    println!("  1 神经网络（默认；位置 + 分类）");
    println!("  2 手写（经典 Rust 检测器）");
    let b = prompt::line("请选择 [1..2，回车=1]: ")
        .unwrap_or_default()
        .trim()
        .to_string();
    let backend = match b.as_str() {
        "2" => crate::vision::obs_session::DetectBackend::Hand,
        _ => crate::vision::obs_session::DetectBackend::Nn,
    };
    println!("[识别] 本次检测后端：{}", backend.title());
    println!();
    println!("== 3.3 工作点位识别 · 目标类型 ==");
    println!("  1 圆孔");
    println!("  2 十字标记");
    println!("  3 六边形");
    println!("  4 矩形 / 方孔");
    println!("  5 腰形槽");
    println!("  6 全部支持的类型（推荐）");
    println!("  7 自由角点（不支持，会说明原因）");
    println!("  8 ArUco（不支持，会说明原因）");
    let choice = prompt::line("请选择 [1..8，回车=6]: ")
        .unwrap_or_default()
        .trim()
        .to_string();
    let kinds: Vec<FeatureKind> = match choice.as_str() {
        "1" => vec![FeatureKind::Hole],
        "2" => vec![FeatureKind::Cross],
        "3" => vec![FeatureKind::Hex],
        "4" => vec![FeatureKind::Rect],
        "5" => vec![FeatureKind::Slot],
        "7" => vec![FeatureKind::Corner],
        "8" => vec![FeatureKind::Aruco],
        _ => Vec::new(),
    };
    crate::vision::obs_session::run_detect(
        &cfg,
        Some(&robot),
        &kinds,
        crate::vision::obs_session::DetectMode::Land,
        Some(backend),
        None,
        None,
    )?;
    Ok(())
}

/// 3.c 清空工作点：清 `points[]` 与 `observations[]`，`steps[]` 由用户决定是否一起清。
///
/// `steps[].point` 引用 `points[].id`，点位清空后它就悬空——所以默认连 `steps` 一起清。
/// `surface`（面）与 `anchors`（基准孔真值）一律保留：换一批点位不该把面也作废。
fn clear_work_points() -> anyhow::Result<()> {
    let cfg = config();
    let mut file = crate::planning::work::load_for_update(&cfg)?;
    let (np, ns, nh, no) = (
        file.points.len(),
        file.steps.len(),
        file.holes.len(),
        file.obstacles.len(),
    );
    println!();
    println!("== 3.c 清空工作点 ==");
    if np == 0 && ns == 0 && nh == 0 && no == 0 {
        println!("[清空] 已经是空的（{}）", cfg.paths.process_targets_json);
        return Ok(());
    }
    println!(
        "  当前：点位 {np} 个、观测 {nh} 条、工序 {ns} 条、紧固件障碍 {no} 个；\
         面（surface）与基准孔锚（anchors）不动"
    );
    println!("  1 清空点位 + 观测 + 工序（推荐：steps 引用 points[].id，不清会悬空）");
    println!("  2 清空点位 + 观测，保留工序（之后要手工把 steps[].point 指到新点位）");
    println!("  0 取消");
    let ans = prompt::line("请选择 [1/2/0，回车=0]: ").unwrap_or_default();
    let clear_steps = match ans.trim() {
        "1" => true,
        "2" => false,
        _ => {
            println!("[清空] 已取消，文件未改动");
            return Ok(());
        }
    };
    let what = if clear_steps {
        format!("{np} 个点位与 {ns} 条工序")
    } else {
        format!("{np} 个点位（工序 {ns} 条保留）")
    };
    if !prompt::confirm(
        &format!("确认清空 {what}？此操作直接写盘"),
        false,
        prompt::Eof::Fallback,
    )
    .unwrap_or(false)
    {
        println!("[清空] 已取消，文件未改动");
        return Ok(());
    }
    file.points.clear();
    file.holes.clear();
    // 紧固件障碍与点位同生命周期：点位一空，`obstacles[]` 就成了"单边存在"，
    // 加载时被 `check_obstacle_ids` 拒读（整个工序文件打不开）。
    file.obstacles.clear();
    if clear_steps {
        file.steps.clear();
    }
    crate::planning::work::save_for(&cfg, &file)?;
    println!(
        "[清空] 已写入 {}（点位 0、观测 0、紧固件障碍 0、工序 {}）",
        cfg.paths.process_targets_json,
        file.steps.len()
    );
    Ok(())
}
