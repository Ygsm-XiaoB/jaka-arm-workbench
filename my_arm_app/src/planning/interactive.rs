//! 交互式手工规划：每段"选模式 → 规划 → 安全校验 → 落位/拼接"的实现层。
//!
//! 终端菜单与整体流程编排在 `src/app/`，本文件只提供函数这一层能力：
//! - 规划：[`plan_one`] / [`plan_joint`] / [`plan_free_pose`]，失败统一由 [`finish_planning`] 翻译；
//! - 校验：[`verify_segment`]（限位 / 奇异 / 自碰撞，"先问后落位"）；
//! - 组织：[`place_part`] / [`merge_into_last`]（分段 / 拼接）、[`finalize`]（定稿成一段）。
//!
//! 关键不变量：
//! - **先问后落位**：本段先问"结束 / 拼接 / 分段 / 重做"，落位在问询之后，所以"重做"直接丢弃即可；
//! - 拼接失败**不改动上一段**（判据不过就返回），因此不需要回滚；
//! - 生成端的可恢复失败统一翻译成 [`PlanOutcome::Retry`]，
//!   **唯一例外是 stdin EOF（`prompt::EofCancelled`）与非终端输入必须退出**——
//!   继续重规划只会重复读取同一段已耗尽的输入。

use anyhow::{Context, ensure};
use nalgebra as na;

use robot_behavior::Joints;

use crate::SimJakaA5;
use crate::planning::{
    A5_LIMIT_MAX, A5_LIMIT_MIN, KinematicsSolver, SCurve, SeamParams, SegmentOut, TimeLaw,
    append_with_seam, arc_resample, attach_automode, build_keys, build_points,
    calculate_step_budget, check_step_budget, check_step_velocity, dynamic_safe_rdp_cartesian,
    generate_trajectory, global_velocity_smooth_resample, inspect_joint_limits_and_singularity,
    inspect_self_collision, low_pass_filter, pose_curve_error, report_step_accel, save_traj,
};
use crate::planning::SeamRecord;
use crate::planning::trajectory_lib::{self, PoseAnchor};
use crate::public::prompt::{self, Eof};

/// 一段规划完成的中间结果（还没做 RDP / 时间律）。
///
/// 加 `Clone`：拼接前留一份快照，拼接产物校验不过时用来撤销本次拼接。
#[derive(Clone)]
pub struct PlannedPart {
    modes: Vec<String>,             // 生成方式链：每拼接进来一段就追加一个元素（单段恒为 1 个）
    raw: Vec<[f64; 6]>,             // 原始 IK 点序列（关节 rad），拼接时会被圆角改写
    design: Option<Vec<na::Isometry3<f64>>>,// 设计位姿曲线（只有 free_pose 有；`joint` 模式为 `None`）
    end_q: [f64; 6],                // 本段末点关节角 = 下一段起点
    seams: Vec<SeamRecord>,         // 本段内部的接缝记录（由"拼接到上一段"产生）
    seam_spans: Vec<(usize, usize)>,// 接缝在 `raw` 里的下标区间
    merged: bool,                   // 本段是否由拼接产生（定稿时跳过低通滤波，避免二次削角）
}

impl PlannedPart {
    fn new(mode: &str, raw: Vec<[f64; 6]>, design: Option<Vec<na::Isometry3<f64>>>) -> Self {
        let end_q = *raw.last().expect("规划结果不可能为空");
        Self {
            // 单段起步时链长为 1
            modes: vec![mode.to_string()],
            raw,
            design,
            end_q,
            seams: Vec::new(),
            seam_spans: Vec::new(),
            merged: false,
        }
    }
}

/// 各段共用的规划上下文。
pub struct PlanCtx {
    /// 设计位姿的弧长步距（mm）：点数由"路径长 / 步距"自适应决定
    step_mm: f64,
    /// 自适应点数下限（短段保底）
    min_samples: usize,
    /// 自适应点数上限（长段封顶）
    max_samples: usize,
    /// 关节加加速度基准限幅（rad/s³，未乘 `scale`）：joint 模式用。
    jerk_bound: f64,
}

/// 手工规划入口：读起点 → 选规划方式（手动 / 导入规格 / 退出）→ 逐段规划 + 落位 → 定稿写出。
///
/// 配置全部来自 `config()`：起点来源读 `planning.start_source`、采样点数读
/// `planning.free_pose_samples`、输出固定 `paths.planning_traj_json`；生成端**没有命令行选项**。
/// 进入时重新加载一次配置（失败则沿用启动时的配置并打印原因）。
pub fn run(_cfg: &crate::config::AppConfig) -> anyhow::Result<()> {
    let cfg = crate::config::config();
    let cfg = match crate::config::reload_config() {
        Ok(reloaded) => reloaded,
        Err(err) => {
            println!("[配置] {}", err);
            cfg
        }
    };
    println!("已加载规划配置");

    let out_path = cfg.paths.planning_traj_json.clone();

    let state_file = &cfg.paths.current_state_json;
    // 起点来源三选一：`zero` / `default_joint` / 其它（读 current_state.json）。
    let start_joints: [f64; 6] = match cfg.planning.start_source.trim() {
        "zero" => {
            println!(
                "以关节角全 0 为起点规划，仅供离线预览，不要直接下发实机（配置文件planning.start_source=zero）",
            );
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        }
        "default_joint" => {
            println!(
                "以默认关节角为起点: {:.4?}（配置文件execution.default_joint）",
                cfg.execution.default_joint
            );
            cfg.execution.default_joint
        }
        _ => {
            let state = crate::execution::load_state_file(state_file)?;
            ensure!(
                state.current.iter().any(|v| v.abs() > 1e-9),
                "{} 的 current 全 0：请先让实机运动到工作位姿并读取状态（3.1 状态读取），\
                 或把配置文件 planning.start_source 改成 `default_joint` / `zero`",
                state_file
            );
            state.current
        }
    };
    let mut solver = KinematicsSolver::new()?; // 新建纯运动学求解器

    // 输出起点关节角与末端位姿
    let start_pose = solver.solve_fk(&start_joints)?;
    let (roll, pitch, yaw) = start_pose.rotation.euler_angles();
    println!("读取到实机起点数据：{}", state_file);
    println!("起点关节空间角: {:.4?}", start_joints);
    println!(
        "法兰笛卡尔位姿: X={:.3}mm, Y={:.3}mm, Z={:.3}mm, R={:.3}°, P={:.3}°, Y={:.3}°",
        start_pose.translation.x * 1000.0,
        start_pose.translation.y * 1000.0,
        start_pose.translation.z * 1000.0,
        roll.to_degrees(),
        pitch.to_degrees(),
        yaw.to_degrees()
    );

    // 读完起点先问"这次怎么规划"：手动 / 导入 spec_traj.json / 退出。
    // 导入失败（子进程退出码非 0）只回到本菜单，不会把整个程序带走。
    loop {
        match select_plan_mode()? {
            PlanMode::Manual => break,
            PlanMode::Quit => {
                println!("[退出] 本次没有生成轨迹");
                return Ok(());
            }
            PlanMode::Import => match crate::planning::spec_import::run_import(&cfg) {
                Ok(true) => return Ok(()),
                Ok(false) => println!("→ 导入失败，回到规划方式选择"),
                Err(err) => println!("→ 导入失败：{:#}\n→ 回到规划方式选择", err),
            },
        }
    }

    // 当前工具：free_pose 在工具空间采样；joint 的笛卡尔输入按工具 TCP 解释；
    // 抽稀弦高判据统一按工具 TCP；工具编号写进轨迹文件。
    let tool = select_tool(&cfg)?;
    if !tool.is_identity() {
        println!("当前工具: {}（{}）", tool.id, tool.name);
    }

    let scale = cfg.execution.global_scale;
    let dt = cfg.planning.servo_dt;
    let step_budget = calculate_step_budget(scale, dt)?;
    let seam_params = SeamParams {
        scale,
        turn_max_rad: cfg.planning.seam_turn_max_rad,
        radius_min_rad: cfg.planning.seam_radius_min_rad,
        centripetal_factor: cfg.planning.seam_centripetal_factor,
        max_trim_ratio: cfg.planning.seam_max_trim_ratio,
    };
    let ctx = PlanCtx {
        step_mm: cfg.planning.free_pose_step_mm,
        min_samples: cfg.planning.free_pose_min_samples,
        max_samples: cfg.planning.free_pose_max_samples,
        jerk_bound: cfg.planning.joint_jerk_bound,
    };

    // =========== 段循环 ===========
    // 交互顺序：先生成这一段 → 再问"本段与下一段怎么接"。
    // `parts` 就是最终要写出的段列表，`waits[i]` 是段 i 执行完后的停顿（None = 还没问）。
    let mut parts: Vec<PlannedPart> = Vec::new();
    let mut waits: Vec<Option<f64>> = Vec::new();
    let mut cur_q = start_joints;
    // 模式终端交互：每段开始规划前问一次。
    // 默认值固定为 `free_pose`，不"沿用上一段"——
    // 变化的默认值会让 stdin 提前耗尽时的重试无限打转（详见 `select_mode` 的说明）。
    // 重新规划本段（`NextAction::Redo`）时也会再问一次。
    // 本段与**上一段**的关系，由上一段结束时的选择决定（首段没有上一段，恒 `Separate`）。
    let mut link = Link::Separate;
    loop {
        // 模式只在段循环内使用，不跨段保留（否则就成了下一段的隐含默认值）。
        let mode = select_mode(parts.len() + 1)?;
        println!();
        println!(
            "==================== 规划第 {} 段（模式 {}，起点 J={:.3?}）====================",
            parts.len() + 1,
            mode,
            cur_q
        );
        // 规划一段：返回原始 IK 点序列 + 设计位姿曲线（还没做 RDP 与时间律）。
        let part = match plan_one(mode, &mut solver, cur_q, &tool, &ctx)? {
            PlanOutcome::Done(p) => p,
            PlanOutcome::Retry => continue,   // 退回段循环，重新选模式/重新规划本段
        };
        // 限位 / 奇异校验放在"分段轨迹生成后、拼接/进入下一分段之前"：
        // 不通过时可当场选"继续"或"重新生成本段"，不会等到所有段定稿才失败。
        match verify_segment(&part.raw, parts.len() + 1, "本段", &mut solver, &tool)? {
            SafetyVerdict::Redo => {
                // 批处理没有"重新生成"的输入，`continue` 只会把后续输入吃错位——直接中止。
                if !stdin_is_interactive() {
                    anyhow::bail!(
                        "批处理输入：第 {} 段安全校验未通过，无法重新生成，已中止（不写出错误轨迹）",
                        parts.len() + 1
                    );
                }
                continue;
            }
            SafetyVerdict::Proceed => {}
        }
        // ---- 询问：本段怎么办----
        // 选择语义 = 本段与**下一段**的关系；此时本段还没有落到 `parts` 里，
        // 选择"重新规划"直接丢弃。
        let next = ask_next()?;
        if matches!(next, NextAction::Redo) {
            println!("[重新规划] 丢弃本段（尚未落位），重新生成本段");
            continue;
        }
        // ---- 落位：按"与上一段的关系"（上一轮留下的 link）决定独立成段 / 拼接到上一段 ----
        let (status, over_next) =
        place_part(part, link, &mut parts, &mut waits, &seam_params, &mut solver, &tool)?;
        match status {
            Placed::Done => {}
            Placed::Redo => continue,
            Placed::Finish => break,
        }
        // 拼接失败时改选了 1/2，over 优先；否则用 ask_next() 的结果
        let next = over_next.unwrap_or(next);
        // ---- 落位之后，按刚才的选择更新本段与下一段的关系 ----
        match next {
            NextAction::Finish => {
                settle_wait(&mut waits)?;
                break;
            }
            NextAction::Merge => {
                // 接缝连续，本段末尾不停顿，所以不问 wait
                link = Link::Merge;
                println!("[继续] 下一段拼接到本段末尾（落位前先过接缝判据）");
            }
            NextAction::Separate => {
                settle_wait(&mut waits)?;
                link = Link::Separate;
                println!("[继续] 下一段独立成段");
            }
            NextAction::Redo => unreachable!("重做已在落位前处理"),
        }
        // 拼接时 `parts.last()` 就是拼接段本身，其末点已更新
        cur_q = parts.last().map(|p| p.end_q).unwrap_or(cur_q);
    }

    // ===== 定稿：按生成方式产出 segments 并写文件 =====
    let fcfg = FinalizeCfg::from_config(
        &cfg,
        scale,
        dt,
        step_budget,
        (!tool.is_identity()).then_some(&tool),
    );
    let mut segments: Vec<SegmentOut> = Vec::new();
    // `parts` 里每段自带接缝记录（`seams`/`seam_spans`）与"是否拼接"标志（`merged`），逐段定稿即可。
    // 顶层不写生成方式：`source` 固定 `"planning"`，
    // 生成方式（single/merge/segmented）只作日志，段级生成方式看 `segments[].mode`。
    let gen_kind = if parts.len() == 1 {
        if parts[0].merged { "merge" } else { "single" }
    } else {
        "segmented"
    };
    for (i, part) in parts.iter().enumerate() {
        // 末段 wait 强制 0（用户要求：末段不再停顿）
        let wait = if i + 1 == parts.len() {
            0.0
        } else {
            waits.get(i).copied().flatten().unwrap_or(0.0)
        };
        let seg = finalize(
            &part.raw, part.design.as_deref(), &part.modes,
            i, wait,
            &part.seam_spans, &part.seams,
            &mut solver,
            &fcfg,
            part.merged,
            false,
            TimeLaw::JointArc { v_cap: None },
        )?;
        segments.push(seg);
    }
    save_traj(&out_path, dt, scale, tool.id, "planning", &segments)?;
    println!("【完成】来源=planning，生成方式={}，共 {} 段", gen_kind, segments.len());
    Ok(())
}

// 规划后的处理：未报错则进入落位 / 定稿流程，报错则重新规划本段。
/// 一段规划的结果：`Done` = 拿到原始轨迹；`Retry` = 本段没生成，回到段循环重新选模式/重新规划。
/// `joint` 与 `free_pose` 的可恢复失败统一走 `Retry`，不让程序退出。
pub enum PlanOutcome { Done(PlannedPart), Retry,}

/// 两种模式共用的规划产物：原始 IK 点序列 + 设计位姿曲线（`joint` 没有设计曲线）。
pub type RawPlan = (Vec<[f64; 6]>, Option<Vec<na::Isometry3<f64>>>);

/// 规划一段：只负责"选模式 + 统一失败处理"，具体规划在 [`plan_joint`] / [`plan_free_pose`]。
/// 两个模式的失败处理**在程序上是同一套**：
/// 分支内部只用 `bail!` / `ensure!` 表达"本段没规划出来"，
/// 由 [`finish_planning`] 统一翻译成"打印原因 + 返回 `Retry`（重新规划）"。
/// 起点 FK 失败属于环境级故障（URDF/求解器），不在可重试范围内，直接上报。
pub fn plan_one(
    mode: &str,
    solver: &mut KinematicsSolver,
    start_q: [f64; 6],
    tool: &crate::tool::ToolFrame,
    ctx: &PlanCtx,
) -> anyhow::Result<PlanOutcome> {
    let start_pose = solver.solve_fk(&start_q).context("读取起点 FK 失败")?;

    let planned = match mode {
        "joint" => plan_joint(solver, start_q, &start_pose, tool, ctx.jerk_bound),
        "free_pose" => plan_free_pose(solver, start_q, &start_pose, tool, ctx),
        _ => anyhow::bail!("未知模式: {}。可用: joint, free_pose（默认）", mode),
    };
    finish_planning(planned, mode)
}

/// 启动时缓存下来的"stdin 是不是终端"。
///
/// **不能在用的时候现调 `stdin.is_terminal()`**：`input_hub` 的常驻读线程此时正阻塞在
/// `stdin.read_line()` 上、持有 `Stdin` 的内部锁，`is_terminal()` 要等这把锁——
/// 实测表现就是"菜单不打印，直到用户随便敲一行才和输入一起冒出来"。
/// 所以由 [`probe_stdin_tty`] 在第一次读 stdin **之前**（`app::run` 开头）算好缓存。
static STDIN_TTY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// 在进程启动、第一次读 stdin 之前调用一次（`app::run` / `app::run_planning_only` 开头）。
pub fn probe_stdin_tty() {
    // 不直接 `std::io::stdin().is_terminal()`：那会拿 stdin 的全局锁，可能与
    // `input_hub` 的读线程（持锁阻塞在 read_line）互相卡住——用同一个不拿锁的平台判断。
    let _ = STDIN_TTY.set(crate::public::prompt::stdin_is_tty());
}

/// 当前进程是不是 `spec_import` 拉起的 `--internal-planning` 批处理子进程。
fn is_internal_planning_child() -> bool {
    static BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BATCH.get_or_init(|| std::env::args().any(|a| a == "--internal-planning"))
}

/// stdin 是否按"人在终端交互"处理。
///
/// 判据（按优先级）：
/// 1. `--internal-planning` 子进程 → **永远非交互**。它是 `spec_import` 用同一个 exe
///    拉起来的、靠管道喂规格行的批处理，绝不能读"规划方式"那一行，否则整段错位一格；
/// 2. 环境变量 `MY_ARM_APP_INTERACTIVE` 存在 → 交互。给 `run_arm_app_logged.py` 这类
///    "用管道接管 stdin、同时把输出落盘"的包装脚本用；
/// 3. 否则用启动时缓存的 tty 判定（见 [`STDIN_TTY`]）。
///
/// 非交互（管道 / 重定向，例如 `traj_from_spec.py` / `run_verify.py`）时"重新规划"没有意义：
/// 没有人能改参数，继续 `Retry` 只会把 stdin 后面各段的输入行吃掉、整体错位。
pub fn stdin_is_interactive() -> bool {
    if is_internal_planning_child() {
        return false;
    }
    std::env::var_os("MY_ARM_APP_INTERACTIVE").is_some()
        || *STDIN_TTY.get().unwrap_or(&false)
}

/// 统一的"规划结果 → 段循环动作"出口。
/// - 成功且非空 → [`PlanOutcome::Done`]；
/// - 终端 EOF（[`prompt::EofCancelled`]）→ 上报错误退出：段循环会再次询问同样的参数，重试只会无限重复；
/// - **非终端输入（管道 / 重定向，如 `traj_from_spec.py`）→ 上报错误退出**：
///   没有人能在重规划时改参数，继续 `Retry` 只会把后面各段的输入行吃错位；
/// - 其他任何失败（输入非法 / 超限位 / IK 不可达 / 空轨迹）→ 打印原因后 [`PlanOutcome::Retry`]。
///
/// 这条"可恢复失败一律 Retry，只有 stdin EOF 与非终端输入必须退出"的约定是本模块的硬规则，
/// 不要在某个分支里单独返回错误（否则段循环与 stdin 的节奏会错位）。
pub fn finish_planning(planned: anyhow::Result<RawPlan>, mode: &str) -> anyhow::Result<PlanOutcome> {
    match planned {
        Ok((traj, _)) if traj.is_empty() => {
            println!("[规划失败] {} 模式生成的轨迹为空（本段未生成）", mode);
            // 空轨迹同样属于"规划失败"，非交互输入时不再重规划。
            if !stdin_is_interactive() {
                println!("→ 输入来自管道 / 重定向（非终端），无法重新规划，直接退出");
                return Err(anyhow::anyhow!("{} 模式生成的轨迹为空（非交互输入，直接退出）", mode));
            }
            println!("→ 返回重新规划（会重新选择模式与参数）");
            Ok(PlanOutcome::Retry)
        }
        Ok((traj, design)) => Ok(PlanOutcome::Done(PlannedPart::new(mode, traj, design))),
        Err(err) => {
            if err.downcast_ref::<prompt::EofCancelled>().is_some() {
                println!();
                println!("[中止] 终端输入已结束（EOF），无法继续输入本段参数，退出规划");
                return Err(err);
            }
            // 非交互输入：没有"人"能在重规划时改参数。
            // 继续 Retry 只会把 stdin 后面几段的输入行吃掉、整体错位，所以第一次失败就退出。
            if !stdin_is_interactive() {
                println!();
                println!("[规划失败] {:#}", err);
                println!("→ 输入来自管道 / 重定向（非终端），无法重新规划，直接退出");
                return Err(err);
            }
            println!();
            println!("[规划失败] {:#}", err);
            println!("→ 本段未生成，返回重新规划（会重新选择模式与参数）");
            Ok(PlanOutcome::Retry)
        }
    }
}

/// `joint` 模式：关节空间 S 曲线（可选笛卡尔终点）。
///
/// 两种终点输入口径：
/// - `y` = 笛卡尔位姿（mm / 度，按**工具 TCP** 解释，内部换回法兰再 IK）；
/// - `n` = 各关节增量 ΔJ1..ΔJ6（rad，加到起点上）。
/// 终点先过 A5 限位，再用 `joint_s_curve` 在起点/终点之间取 21 个等时间点（`steps = 20`）；
/// 定稿时 `finalize` 会按 `servo_dt` 重新做时间重采样，这里的点数只决定形状分辨率。
/// `jerk_bound` 是配置里的关节加加速度**基准值**（rad/s³）：配置里写基准，运行时由
/// `resample` 乘 `global_scale` 后交给 S 曲线，**不要预先缩放**（与速度/加速度同一套倍率）。
/// 所有"本段没规划出来"的情况都用 `bail!` / `ensure!` 表达，由 [`finish_planning`] 统一决定可重试。
pub fn plan_joint(
    solver: &mut KinematicsSolver,
    start_q: [f64; 6],
    start_pose: &na::Isometry3<f64>,
    tool: &crate::tool::ToolFrame,
    jerk_bound: f64,
) -> anyhow::Result<RawPlan> {
    let use_cartesian = prompt::confirm(
        "joint 模式：改用【笛卡尔空间位姿】输入终点？（N = 输入各关节增量）",
        false,
        Eof::Fallback,
    )?;

    let end_joint = if use_cartesian {
        let start_tool = tool.to_tool(&crate::public::geom::IsoM(*start_pose));
        let start_tool_mm_deg = crate::tool::ToolFrame::pose_to_mm_deg(&start_tool);
        println!(
            "位姿输入口径：{}",
            if tool.is_identity() {
                "法兰盘中心（工具 0，与法兰一致）".to_string()
            } else {
                format!("工具 {}（{}）的 TCP", tool.id, tool.name)
            }
        );
        let xyz = prompt::vec3(
            "终点位置 X,Y,Z（mm）",
            [start_tool_mm_deg[0], start_tool_mm_deg[1], start_tool_mm_deg[2]],
            Eof::Fallback,
        )?;
        let rpy = prompt::vec3(
            "终点姿态 R,P,Y（度，ZYX 欧拉角，与轨迹文件 pose_mm_deg 同口径）",
            [start_tool_mm_deg[3], start_tool_mm_deg[4], start_tool_mm_deg[5]],
            Eof::Fallback,
        )?;
        let target_pose_mm_deg = [xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2]];
        let target_tool = crate::tool::ToolFrame::pose_from_mm_deg(target_pose_mm_deg);
        let target_flange = tool.to_flange(&target_tool);
        println!(
            "目标位姿（{}）: X={:.3} Y={:.3} Z={:.3}mm, R={:.3}° P={:.3}° Y={:.3}°",
            if tool.is_identity() { "法兰" } else { "工具 TCP" },
            target_pose_mm_deg[0],
            target_pose_mm_deg[1],
            target_pose_mm_deg[2],
            target_pose_mm_deg[3],
            target_pose_mm_deg[4],
            target_pose_mm_deg[5]
        );
        let tf = target_flange.translation() * 1000.0;
        println!(
            "目标位姿（法兰，IK 输入）: X={:.3} Y={:.3} Z={:.3}mm",
            tf.x, tf.y, tf.z
        );
        let end_joint = solver
            .solve_ik(&target_flange.0, &start_q)
            .with_context(|| "joint 模式：笛卡尔目标位姿 IK 失败（目标不可达或超限位）")?;
        println!("IK 求得终点关节角: {:.3?}", end_joint);
        end_joint
    } else {
        // 关节增量由终端输入：
        // 6 个数按 J1..J6 顺序解释，正负均可；回车 = 全 0（下面用 ensure! 拦）。
        // EOF 用 `Eof::Cancel`，不能用 `Eof::Fallback`：回落成全 0 会让 `ensure!` 失败 → `Retry`
        // → 段循环重新选模式 → 再读 EOF → 无限循环。现在 EOF 直接上报，由 `finish_planning`
        // 打印【中止】并退出。
        let delta = prompt::vec6(
            "各关节增量 ΔJ1..ΔJ6（rad，正负均可，如 0,0,0,0.20,-0.10,0）",
            [0.0; 6],
            Eof::Cancel,
        )?;
        println!("关节增量输入: {:?}", delta);
        ensure!(
            delta.iter().any(|d| d.abs() > 1e-9),
            "joint 模式的关节增量全为 0：本段不会产生位移，请重新输入非零增量（或改用 free_pose）"
        );
        let mut end_joint = start_q;
        for joint in 0..6 {
            end_joint[joint] += delta[joint];
        }
        println!("终点关节角（起点 + 增量）: {:.3?}", end_joint);
        end_joint
    };

    for joint in 0..6 {
        ensure!(
            end_joint[joint] >= A5_LIMIT_MIN[joint] && end_joint[joint] <= A5_LIMIT_MAX[joint],
            "joint 模式的终点 J{}={:.3} rad 超出 A5 限位 [{:.3}, {:.3}]，请重新核对增量（或改用 free_pose）",
            joint + 1,
            end_joint[joint],
            A5_LIMIT_MIN[joint],
            A5_LIMIT_MAX[joint]
        );
    }

    // 6 轴同步：把"各轴按自身限位同时到达"归一化成一条 progress 0→1 的标量 S 曲线
    // （`t1 = min_i(limit_i / |Δq_i|)` 取最受限的那根轴）。
    //
    // 这里**不乘 `global_scale`**：本段只给"形状"，真正的速度由定稿时的
    // `global_velocity_smooth_resample` 按 `scale` 重采样决定（与改造前一致）。
    let mut v_path = f64::INFINITY;
    let mut a_path = f64::INFINITY;
    let mut j_path = f64::INFINITY;
    for k in 0..6 {
        let d = (end_joint[k] - start_q[k]).abs();
        if d > 1e-9 {
            v_path = v_path.min(SimJakaA5::JOINT_VEL_BOUND[k] / d);
            a_path = a_path.min(SimJakaA5::JOINT_ACC_BOUND[k] / d);
            j_path = j_path.min(jerk_bound.max(1.0) / d);
        }
    }
    ensure!(
        v_path.is_finite() && a_path.is_finite() && j_path.is_finite(),
        "joint 模式：起点与终点完全相同，没有可规划的位移"
    );
    let curve = SCurve::plan(1.0, v_path, a_path, j_path);
    let steps = 20;
    let mut joint_traj = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let s = curve.at(curve.duration() * (i as f64) / (steps as f64));
        let mut q = start_q;
        for k in 0..6 {
            q[k] = start_q[k] + (end_joint[k] - start_q[k]) * s;
        }
        joint_traj.push(q);
    }
    Ok((joint_traj, None))
}

/// `free_pose` 模式：位置方程 + 姿态方程（运行时终端选择），工具空间采样 → 逆变换回法兰 → IK。
/// 所有"本段没规划出来"的情况只表达"失败"，重试与否交给 [`finish_planning`]。
pub fn plan_free_pose(
    solver: &mut KinematicsSolver,
    start_q: [f64; 6],
    start_pose: &na::Isometry3<f64>,
    tool: &crate::tool::ToolFrame,
    ctx: &PlanCtx,
) -> anyhow::Result<RawPlan> {
    let start_tool = tool.to_tool(&crate::public::geom::IsoM(*start_pose));
    println!("--- 任意位置与姿态自由组合（方程在终端交互选择）---");
    println!(
        "采样步距={:.2} mm（点数自适应 {}~{}），工具 {}（{}）",
        ctx.step_mm, ctx.min_samples, ctx.max_samples, tool.id, tool.name
    );
    let anchor = PoseAnchor::new(start_tool.translation(), start_tool.rotation());
    let pos_fn = trajectory_lib::select_position_equation(&anchor)?;
    let rot_fn = trajectory_lib::select_rotation_equation(&anchor)?;
    println!(
        "\n按所选方程采样（步距 {:.2} mm，{}~{} 点）...",
        ctx.step_mm, ctx.min_samples, ctx.max_samples
    );
    let tool_poses = generate_trajectory(
        ctx.step_mm,
        ctx.min_samples,
        ctx.max_samples,
        pos_fn,
        rot_fn,
    );
    ensure!(!tool_poses.is_empty(), "free_pose 采样得到空位姿序列");
    let poses: Vec<na::Isometry3<f64>> = tool_poses
        .iter()
        .map(|p| tool.to_flange(&crate::public::geom::IsoM(*p)).0)
        .collect();
    let last_tool = tool_poses.last().map(|p| p.translation.vector * 1000.0);
    println!(
        "设计位姿曲线已生成：{} 个位姿（工具终点 {:.3?} mm，法兰终点 {:.3?} mm）",
        poses.len(),
        last_tool.unwrap_or_else(|| na::Vector3::zeros()),
        poses[poses.len() - 1].translation.vector * 1000.0
    );
    let traj = solver
        .map_poses_to_joints(&poses, &start_q)
        .map_err(|err| err.context("free_pose 位姿序列 IK 失败（目标不可达或超限位）"))?;
    Ok((arc_resample(&traj, poses.len()), Some(poses)))
}

/// 段级安全校验（限位 / 奇异）的处理决定：继续（保留本段） / 重新生成本段。
/// 校验点就在"每段生成完之后、拼接 / 进入下一段之前"，因此不通过时能当场重做这一段。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SafetyVerdict { Proceed, Redo, }

/// 对一段原始轨迹做限位 / 奇异校验；**只有超限位与自碰撞**会让它"未通过"。
/// - 超限位 = 硬失败（A5 物理限位）；
/// - 自碰撞 = 硬失败；
/// - 腕部奇异 = **仅警告**（打印后在 `limits_ok()` 判据里不参与，见函数体）；
/// - 回车 / EOF = **继续**，避免没有 stdin 的批处理在这里无限重规划；
/// - **批处理输入（[`stdin_is_interactive`] 为 false）不询问，直接返回 [`SafetyVerdict::Redo`]**：
///   规格序列里没有这一问的应答，读一行会把它后面的输入整段错位。调用方按上下文处理——
///   拼接产物 → 降级为"本段独立成段"；本段 → 批处理没有"重新生成"的输入，直接中止。
/// `what` 用于提示语（"本段" / "拼接产物"），`seg_no` 是段号（1 起）。
pub fn verify_segment(
    raw: &[[f64; 6]],
    seg_no: usize,
    what: &str,
    solver: &mut KinematicsSolver,
    // **必须传本次规划实际选定的工具**（`select_tool` 的返回值），不能回头读
    // `config.tool.active_id`：配置里是 0 时自碰撞检查会被整段跳过，终端却仍打印"通过"。
    tool: &crate::tool::ToolFrame,
) -> anyhow::Result<SafetyVerdict> {
    let report = inspect_joint_limits_and_singularity(raw);
    // 自碰撞（带工具）：工具 = 沿 Z 轴、半径 100mm 的圆柱；
    // 连杆 = 相邻 link 原点连线的胶囊（R=60mm）。每 10 点抽样一次。
    let collisions = inspect_self_collision(raw, tool, solver, 10);

    // 腕部奇异只是**警告**：`|J5| < 0.2 rad` 的邻域在执行端仍有限位/碰撞/伺服三道保护，
    // 要不要为此重规划是现场取舍；让一个警告把整份工序在批处理里中止没有道理。
    // 判"未通过"的只有两类硬信号：超限位、自碰撞。
    if report.has_singularity() {
        println!(
            "[段 {}] 警告：腕部奇异邻域 {} 处（不阻断，继续按原轨迹生成）",
            seg_no,
            report.singular_warnings.len()
        );
        for message in report.singular_warnings.iter().take(5) {
            println!("  - {}", message);
        }
        if report.singular_warnings.len() > 5 {
            println!("  ……共 {} 处（只显示前 5 处）", report.singular_warnings.len());
        }
    }

    if report.limits_ok() && collisions.is_empty() {
        println!("[段 {}] 安全性检查通过：未发现超限位或自碰撞。", seg_no);
        return Ok(SafetyVerdict::Proceed);
    }
    println!();
    println!(
        "==================== 段 {} 安全性校验未通过（{}） ====================",
        seg_no, what
    );
    if !report.limits_ok() {
        println!("超限位 {} 处：", report.limit_violations.len());
        for message in report.limit_violations.iter().take(5) {
            println!("  - {}", message);
        }
        if report.limit_violations.len() > 5 {
            println!("  ……共 {} 处（只显示前 5 处）", report.limit_violations.len());
        }
    }
    if !collisions.is_empty() {
        println!("自碰撞风险 {} 处（工具 R=100mm / 连杆 R=60mm）：", collisions.len());
        for message in collisions.iter().take(5) {
            println!("  - {}", message);
        }
        if collisions.len() > 5 {
            println!("  ……共 {} 处（只显示前 5 处）", collisions.len());
        }
    }
    println!("提示：选\"继续\"会原样保留——执行端仍会按 A5 限位再拦一次。");

    // 批处理输入：不重问（规格序列里没有这一问的应答，读一行就会整段错位）。
    // 统一返回 Redo（保守：不通过就不原样保留），由调用方按上下文降级或中止。
    if !stdin_is_interactive() {
        println!("[校验] 批处理输入：不询问，按\"未通过、需重新生成\"处理");
        return Ok(SafetyVerdict::Redo);
    }

    let verdict = prompt::pick(
        &format!("{}校验未通过：0 继续（保留本段） | 1 重新生成本段: ", what),
        &[("0", SafetyVerdict::Proceed), ("1", SafetyVerdict::Redo)],
        SafetyVerdict::Proceed,
        // EOF 按"继续"（批处理在上面的 `stdin_is_interactive` 分支已经提前返回，走不到这里）
        prompt::PickEof::Fallback(SafetyVerdict::Proceed),
    )?;
    Ok(verdict)
}

/// 本段与**下一段**的关系：由"本段结束时"的选择决定。
/// - `Merge`：下一段接到本段末尾（走接缝判据 + 关节空间圆角），本段末尾不停顿
/// - `Separate`：下一段独立成段，本段结束时要问停顿
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Link {Merge, Separate,}

/// 落位的结局。
pub enum Placed { 
    Done,// 已落到 `parts` 里
    Redo,// 重新规划本段（拼接产物安全校验不通过 / 拼接失败后选择重做）
    Finish,// 放弃本段并结束（只在拼接失败、选"放弃"时出现）
}

/// 把本段落位：`Link::Separate` → 独立成段、`Link::Merge` → 拼接到上一段末尾。
/// 落位在**问询之后**，所以这里只管"按既定关系落到位"，不再参与"结束 / 继续 / 重做"的决策。
#[allow(clippy::too_many_arguments)]
pub fn place_part(
    part: PlannedPart,
    link: Link,
    parts: &mut Vec<PlannedPart>,
    waits: &mut Vec<Option<f64>>,
    seam_params: &SeamParams,
    solver: &mut KinematicsSolver,
    tool: &crate::tool::ToolFrame,
) -> anyhow::Result<(Placed, Option<NextAction>)> {
    match link {
        Link::Separate => {
            push_segment(part, parts, waits);
            println!("[分段] 本段独立成段，当前共 {} 段", parts.len());
            Ok((Placed::Done, None))
        }
        Link::Merge => merge_into_last(part, parts, waits, seam_params, solver, tool),
    }
}

/// 把本段作为**独立的一段**落位（`parts` / `waits` 各追加一项）。
pub fn push_segment(part: PlannedPart, parts: &mut Vec<PlannedPart>, waits: &mut Vec<Option<f64>>) {
    parts.push(part);
    waits.push(None);
}

/// 把本段拼接到 `parts.last()` 的末尾：接缝判据 + 关节空间圆角 + 拼接产物安全校验。
/// `append_with_seam` 的失败只可能发生在改动上一段**之前**（接缝判据不过即返回），
/// 所以拼接失败时上一段仍是原状，不需要回滚。
///
/// 拼接失败时问"本段怎么办"。**批处理输入（[`stdin_is_interactive`] 为 false）不重问**：
/// `spec_import` 的规格序列里没有这一问的应答，读一行会把后面各段的输入整段错位一格。
/// 批处理一律降级为"本段独立成段"，段间关系沿用本段已经答过的选择（不覆盖），
/// 上一段的停顿按默认 1.0 s 落槽（原计划是拼接、本来不问 wait）。
#[allow(clippy::too_many_arguments)]
pub fn merge_into_last(
    part: PlannedPart,
    parts: &mut Vec<PlannedPart>,
    waits: &mut Vec<Option<f64>>,
    seam_params: &SeamParams,
    solver: &mut KinematicsSolver,
    tool: &crate::tool::ToolFrame,
) -> anyhow::Result<(Placed, Option<NextAction>)> {
    if parts.is_empty() { 
        push_segment(part, parts, waits); // 首段没有"上一段"可接：本段先占位，下一段再拼接到它的末点
        println!("[拼接] 已记录第 1 段：下一段会拼接到它的末点（拼前先做接缝判据）");
        return Ok((Placed::Done, None));
    }
    let idx = parts.len() - 1;
    // 拼接会原地改写上一段（追加 + 圆角），先留一份快照：
    // 拼接产物限位/奇异校验不过时用它撤销本次拼接。
    let snapshot = parts[idx].clone();
    match append_with_seam(&mut parts[idx].raw, &part.raw, seam_params, solver) {
        Ok(plan) => {
            let last = &mut parts[idx];
            println!(
                "[拼接] 通过：累计 {} 点 / {:.3} rad，接缝半径 {:.3} rad、末端偏差 {:.3} mm",
                last.raw.len(),
                joint_len(&last.raw),
                plan.record.radius_rad,
                plan.record.max_dev_mm
            );
            last.seam_spans.push(plan.raw_span);
            last.seams.push(plan.record);
            if let (Some(a), Some(b)) = (last.design.as_mut(), part.design.as_ref()) {
                a.extend(b.iter().copied());
            }
            println!("[拼接] 段 {} 已并入段 {} ，下一段会继续拼接到它的末点", idx + 1, idx);
            last.end_q = part.end_q;
            // 把拼进来的那段模式追加到链上：拼接产物只留"被拼接的第一段"的模式会丢失后半段的形状信息。
            last.modes.extend(part.modes.iter().cloned());
            last.merged = true;
            // 拼接产物也要过一遍限位/奇异校验（接缝圆角改写了段中段的关节序列，不能只看拼接前的两段）。
            if let SafetyVerdict::Redo =
                verify_segment(&parts[idx].raw, idx + 1, "拼接产物", solver, &tool)?
            {
                parts[idx] = snapshot;
                // 批处理：没有"重新生成"的输入，降级为"本段独立成段"（与拼接失败同一处理）。
                if !stdin_is_interactive() {
                    if let Some(slot) = waits.last_mut() {
                        if slot.is_none() {
                            *slot = Some(1.0);
                        }
                    }
                    push_segment(part, parts, waits);
                    println!(
                        "[分段] 批处理输入：拼接产物校验未通过，已撤销拼接，本段改为独立成段\
                         （上一段停顿按默认 1.0s），当前共 {} 段；段间关系沿用本段已答的选择",
                        parts.len()
                    );
                    return Ok((Placed::Done, None));
                }
                println!("[拼接] 已撤销本次拼接（上一段恢复原状），重新生成本段");
                return Ok((Placed::Redo, None));
            }
            Ok((Placed::Done, None))
        }
        Err(err) => {
            println!();
            println!("{}", err);
            // 先回滚上一段：`append_with_seam` 在"接缝判据通过、末端 FK 偏差校验失败"时
            // **已经**改写过 `parts[idx].raw`（截断 + 插入圆角），所以"失败必然不改动上一段"
            // 只在接缝判据那一层成立。不回滚的话，上一段带着新段的一截圆角、本段又独立入列，
            // 同一段动作会跑两遍，下一段起点还用陈旧的 `end_q`。
            parts[idx] = snapshot;
            // 批处理输入：不重问（规格序列没有这一问的应答，读一行就会整段错位）。
            // 降级为"本段独立成段"；段间关系沿用本段已答的 `next`，这里返回 None 即可。
            if !stdin_is_interactive() {
                if let Some(slot) = waits.last_mut() {
                    if slot.is_none() {
                        *slot = Some(1.0);
                    }
                }
                push_segment(part, parts, waits);
                println!(
                    "[分段] 批处理输入：拼接失败不重问，本段改为独立成段（上一段停顿按默认 1.0s），当前共 {} 段；\
                     段间关系沿用本段已答的选择",
                    parts.len()
                );
                return Ok((Placed::Done, None));
            }
            let ans = prompt::line(
                "[拼接] 与上一段拼接失败，本段？：0 舍弃并结束规划 | 1 独立成段 | 2.与上段独立，下段继续拼接 | 3 重新规划: ",
            )
            .unwrap_or_else(|| "0".to_string());
            match ans.as_str() {
                "1" => {
                    settle_wait(waits)?; // 首先更新上一段的停顿
                    push_segment(part, parts, waits); // 而后把本段独立成段
                    let over_next = NextAction::Separate;
                    println!("[分段] 与上一段拼接失败，本段改为独立成段，当前共 {} 段", parts.len());
                    Ok((Placed::Done, Some(over_next)))
                }
                "2" => {
                    settle_wait(waits)?;
                    push_segment(part, parts, waits);
                    let over_next = NextAction::Merge;
                    println!("[分段] 拼接失败，本段独立成段，下一段继续拼接到它的末点");
                    Ok((Placed::Done, Some(over_next)))
                }
                "3" => Ok((Placed::Redo, None)),
                _ => Ok((Placed::Finish, None)),
            }
        }
    }
}

/// 每段规划完后的选择（"本段与下一段的关系"）：
/// 结束并保存 / 下一段与本段拼接 / 下一段与本段分段 / 重新规划本段。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NextAction {Finish, Merge, Separate, Redo,}

/// 问"本段已完成，接下来怎么办"。
///
/// **EOF 必须是 `Cancel`**：批处理序列提前耗尽时若"当结束保存"，会静默写出一条半截轨迹
/// （改造前的行为，实测是"序列错位 → 少几段 → 退出码 0"）。
pub fn ask_next() -> anyhow::Result<NextAction> {
    println!(
        "本段已完成，接下来？0 检查并结束保存 | 1 检查并继续（下一段拼接） | \
         2 检查并继续（下一段分段） | 3 重新规划本段"
    );
    prompt::pick(
        "选择（0/1/2/3，回车 = 0）: ",
        &[
            ("0", NextAction::Finish),
            ("1", NextAction::Merge),
            ("2", NextAction::Separate),
            ("3", NextAction::Redo),
        ],
        NextAction::Finish,
        prompt::PickEof::Cancel,
    )
}

/// 段数 > 0 且刚规划完的一段的停顿还没问过时，现在就问（"这一段已规划结束"的时候）。
pub fn settle_wait(waits: &mut Vec<Option<f64>>) -> anyhow::Result<()> {
    // 先把段号取出来：`last_mut()` 的可变借用期间不能再借用 `waits`
    let seg_no = waits.len();
    if let Some(slot) = waits.last_mut() {
        if slot.is_none() {
            *slot = Some(ask_wait(seg_no)?);
        }
    }
    Ok(())
}

/// 询问**第 `seg_no` 段**执行完后的等待时长：默认 1.0 s（回车），下限 0（末段的 wait 会在定稿时强制清零）。
///
/// 下限**不是 1.0**：工序里有 300ms 这类亚秒级停顿，用 `max(1.0)` 会把它们全变成 1 秒。
/// 空回车仍是 1.0 s（现场习惯不变），只有显式填 0 才表示"不停"。
pub fn ask_wait(seg_no: usize) -> anyhow::Result<f64> {
    let text = prompt::line(&format!(
        "第 {} 段执行完后的等待时长（秒，回车 = 1.0，0 = 不停）: ",
        seg_no
    ));
    let value = text
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .and_then(|t| t.parse::<f64>().ok())
        .unwrap_or(1.0);
    if value > 0.0 && value < 0.05 {
        println!("  ! 停顿 {value:.3}s 小于 50ms，按原值下发（执行端的段间调度开销有同量级抖动）");
    }
    Ok(value.max(0.0))
}

/// 定稿时用到的配置快照（避免 finalize 参数爆炸）。
pub struct FinalizeCfg<'a> {
    scale: f64,
    dt: f64,
    step_budget: f64,
    /// 关节加加速度基准（rad/s³，未乘 `scale`）：时间重采样用。
    jerk_bound: f64,
    /// 笛卡尔时间律的速度硬件上限（mm/s，**已乘 `scale`**）：spec 的速度只会被它压低。
    cart_v_limit_mm_s: f64,
    /// 笛卡尔时间律的加速度（mm/s²，**已乘 `scale`**）。
    cart_a_mm_s2: f64,
    /// 笛卡尔时间律的加加速度（mm/s³，**已乘 `scale`**）。
    cart_j_mm_s3: f64,
    rdp_eps_mm: f64,
    rdp_safe_max_delta: f64,
    rdp_min_key_points: usize,
    filter_window: usize,
    tool: Option<&'a crate::tool::ToolFrame>,
}

impl<'a> FinalizeCfg<'a> {
    /// 从配置快照构造（字段私有，别的模块拿不到）。
    ///
    /// 工序段（`planning::work`）走的是**同一套**后处理，所以抽稀/滤波参数必须与手工规划
    /// 同源：一律从 `config.planning` 取，别在调用侧另抄一份默认值。
    /// `scale` / `dt` / `step_budget` 由调用方给——这三项在各自模块里都有自己的来源与校验；
    /// `jerk_bound` 与抽稀/滤波参数一样从 `config.planning` 取。
    pub fn from_config(
        cfg: &crate::config::AppConfig,
        scale: f64,
        dt: f64,
        step_budget: f64,
        tool: Option<&'a crate::tool::ToolFrame>,
    ) -> Self {
        Self {
            scale,
            dt,
            step_budget,
            jerk_bound: cfg.planning.joint_jerk_bound,
            cart_v_limit_mm_s: cfg.execution.cartesian_speed_mm_s * scale,
            cart_a_mm_s2: cfg.execution.cartesian_acc_mm_s2 * scale,
            cart_j_mm_s3: cfg.planning.cartesian_jerk_mm_s3 * scale,
            rdp_eps_mm: cfg.planning.rdp_cartesian_eps_mm,
            rdp_safe_max_delta: cfg.planning.rdp_safe_max_delta,
            rdp_min_key_points: cfg.planning.rdp_min_key_points,
            filter_window: cfg.planning.filter_window_size,
            tool,
        }
    }
}

/// 原始 IK 点 → 一个可写出的段（RDP 抽稀 + 时间律 + 校验 + 段级 automode）。
///
/// 入参：`raw` 原始 IK 关节序列（rad）、`design` 设计位姿曲线（free_pose 才有）、
/// `modes` 生成方式链、`num` 段号（0 起）、`wait` 段级停顿（秒）、
/// `seam_spans` 接缝在 `raw` 中的下标区间、`seam_records` 对应的接缝记录、
/// `fcfg` 定稿用的配置快照。
///
/// 处理顺序：RDP 抽稀（出 `keys`）→ 时间律（[`TimeLaw`]；`skip_resample=true` 时保留调用方
/// 给的等时间参数化）→ 非拼接产物做低通滤波并把首末点回填成原始点
/// → 速度 / 加速度 / 单步预算校验 → 设计曲线偏差统计 → 段级 automode
/// → 接缝下标按点数比例换算成 `points` 帧号。任一步校验失败即 `Err`（拒绝写出）。
/// `skip_filter=true` 是**拼接产物专用**：
/// 接缝已经用关节空间圆角处理过，再叠一次滑动平均会二次削角、把接缝磨得比设计的更平。
/// `skip_resample=true` 是**自己已经定了时间律的段专用**（工序的进给段）：
/// 进给速度由工序文件的 `feed_v_mm_s` 决定、是匀速，交给限位 S 曲线重采样会把它整段提速，
/// 所以这类段只做抽稀/滤波/校验/automode，不重定时。
#[allow(clippy::too_many_arguments)]
pub fn finalize(
    raw: &[[f64; 6]],
    design: Option<&[na::Isometry3<f64>]>,
    // 生成方式链（单段恒为 1 个元素，拼接后 >1）
    modes: &[String],
    num: usize,
    wait: f64,
    seam_spans: &[(usize, usize)],
    seam_records: &[SeamRecord],
    solver: &mut KinematicsSolver,
    fcfg: &FinalizeCfg,
    skip_filter: bool,
    skip_resample: bool,
    // 本段的时间律：`JointArc` = 关节弧长 S 曲线（过渡段）；`CartArc` = 末端等速（工艺段）
    law: TimeLaw,
) -> anyhow::Result<SegmentOut> {
    if raw.is_empty() {
        anyhow::bail!("段 {} 的轨迹为空", num);
    }
    println!("\n--- 段 {} 定稿（{} 点，模式 {}）---", num + 1 , raw.len(), modes.join("+"));

    let key_points = dynamic_safe_rdp_cartesian(
        solver,
        raw,
        fcfg.rdp_eps_mm / 1000.0,
        fcfg.rdp_safe_max_delta,
        fcfg.tool,
        fcfg.rdp_min_key_points,
    )?;

    // 段时长口径：`points` 一帧一个 `dt`，共 `len` 帧，所以时长 = `len × dt`
    // （与 `points[last].t + dt` 一致，`skip_resample` 两种分支必须同口径）。
    let (mut final_traj, duration) = if skip_resample {
        println!(
            "[匀速段] 保留调用方的等时间参数化（{} 点，{:.3}s），不做全局速度重采样",
            raw.len(),
            raw.len() as f64 * fcfg.dt
        );
        (raw.to_vec(), raw.len() as f64 * fcfg.dt)
    } else {
        global_velocity_smooth_resample(
            solver,
            fcfg.tool,
            raw,
            law,
            fcfg.dt,
            fcfg.scale,
            fcfg.step_budget,
            fcfg.jerk_bound,
            fcfg.cart_v_limit_mm_s,
            fcfg.cart_a_mm_s2,
            fcfg.cart_j_mm_s3,
        )
    };

    if skip_filter {
        println!("[拼接产物] 跳过低通滤波（接缝已做关节空间圆角，避免二次削角）");
    } else {
        final_traj = low_pass_filter(&final_traj, fcfg.filter_window);
        if let (Some(first_q), Some(last_q)) = (raw.first(), raw.last()) {
            final_traj[0] = *first_q;
            *final_traj.last_mut().unwrap() = *last_q;
        }
    }
    check_step_velocity(&final_traj, fcfg.dt, fcfg.scale)?;
    check_step_budget(&final_traj, fcfg.step_budget)?;
    // 关节加速度：笛卡尔时间律必须严格（末端加速度经 Jacobian 会被放大），关节时间律只告警
    // （后者由 S 曲线结构保证，出现超限只可能是滤波尖峰）。
    if report_step_accel(&final_traj, fcfg.dt, fcfg.scale) && law.is_cart() {
        anyhow::bail!(
            "段 {} 的关节加速度超过 JOINT_ACC_BOUND×scale：笛卡尔等速时间律在该段不可用，\
             请降低进给速度、缩短姿态变化，或改回关节弧长时间律",
            num + 1
        );
    }

    if let Some(design) = design {
        let (max_mm, mean_mm) = pose_curve_error(solver, &final_traj, design)?;
        println!(
            "轨迹-设计曲线偏差: max {:.3} mm, mean {:.3} mm（设计位姿 {} 点）",
            max_mm,
            mean_mm,
            design.len()
        );
    } else {
        println!("该段没有设计位姿曲线，跳过几何偏差统计");
    }

    // 段级 automode：用内存里的 keys/poses/points 直接判断。
    let keys = build_keys(solver, &key_points)?;
    let key_q: Vec<[f64; 6]> = key_points.to_vec();
    let key_poses: Vec<[f64; 6]> = keys.iter().filter_map(|k| k.pose_mm_deg).collect();
    // 把生成方式链与"是否拼接"传进去：只有**纯 joint 且未拼接**才在推荐层短路成方案 1
    let automode = attach_automode(
        &key_q,
        &key_poses,
        &final_traj,
        fcfg.dt,
        fcfg.scale,
        modes,
        !seam_spans.is_empty(),
    )?
        .map(|n| n.to_string())
        .unwrap_or_else(|| "none".to_string());
    println!("[段 {} 推荐方案] {}", num+1, automode);

    // 接缝在 raw 中的下标 → `points` 帧号（按点数比例换算）
    let n_raw = raw.len().max(2);
    let n_pts = final_traj.len().max(2);
    let to_pt = |i: usize| -> usize {
        ((i as f64) / ((n_raw - 1) as f64) * ((n_pts - 1) as f64)).round() as usize
    };
    let n_keys = key_points.len().max(2);
    let mut seams: Vec<SeamRecord> = Vec::new();
    for (k, rec) in seam_records.iter().enumerate() {
        let span = seam_spans.get(k).copied().unwrap_or((rec.start_pt, rec.end_pt));
        let mut r = rec.clone();
        r.start_pt = to_pt(span.0);
        r.end_pt = to_pt(span.1);
        r.key_at = ((span.0 as f64) / ((n_raw - 1) as f64) * ((n_keys - 1) as f64)).round() as usize;
        seams.push(r);
    }

    let points = build_points(&final_traj, fcfg.dt);
    Ok(SegmentOut {
        num,
        // 写出生成方式链（单段为长度 1 的数组）
        mode: modes.to_vec(),
        automode: Some(automode),
        wait,
        duration,
        seams,
        keys,
        points,
    })
}
// ==========================================================================
// 生成端的终端交互（规划模式 / 工具选择）。
// ==========================================================================

/// 规划方式：手动逐段交互 / 导入规格文件 / 退出。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PlanMode {
    Manual,
    Import,
    Quit,
}

/// 问"这次怎么规划"。
///
/// - `1` / 回车 = **手动输入**：逐段交互选模式 / 方程参数 / 段间关系；
/// - `2` = **导入文件**：读 `spec_traj.json`，按规格自动跑一遍规划（失败回本菜单）；
/// - `q` / `退出` / EOF = 退出，不生成轨迹。
///
/// **非终端 stdin（管道 / 重定向，例如 `traj_from_spec.py` 或导入用的子进程）只打印菜单、
/// 按"手动输入"走，不读任何一行** —— 否则会吃掉脚本的第一行（工具编号），后面全部错位一格。
/// 菜单仍然打印，是为了让"为什么没问"这件事在屏幕上可见；判定走 [`stdin_is_interactive`]，
/// 包装脚本可以用环境变量把它声明显式化。
pub fn select_plan_mode() -> anyhow::Result<PlanMode> {
    // 交互（终端直连，或包装脚本已声明）才真正读行；批处理只打印、按手动继续。
    let interactive = stdin_is_interactive();
    println!();
    println!("规划方式：");
    println!("  1 | 手动输入   逐段交互选择模式 / 方程参数 / 段间关系（原流程）");
    println!("  2 | 导入文件   读默认输出目录下的 spec_traj.json，自动完成规划");
    println!("  q | 退出       不生成轨迹");
    if !interactive {
        println!(
            "  [非终端输入] 按 1（手动输入）继续，不读取本行；批处理脚本请从工具编号开始给输入"
        );
        return Ok(PlanMode::Manual);
    }
    prompt::pick(
        "规划方式（1/2/q，回车 = 1）: ",
        &[
            ("1", PlanMode::Manual),
            ("2", PlanMode::Import),
            ("q", PlanMode::Quit),
            ("退出", PlanMode::Quit),
        ],
        PlanMode::Manual,
        // EOF：没有输入可读 → 不生成轨迹（与改造前一致）
        prompt::PickEof::Fallback(PlanMode::Quit),
    )
}

/// 规划模式选择：0 = free_pose（默认）、1 = joint。
///
/// 默认值**固定为 `free_pose`**，不沿用上一段的模式。若默认值跟着上一段变（提示会变成
/// "回车 = joint"，回车 / EOF 都回落到它），一旦 stdin 提前耗尽（例如 `traj_from_spec.py`
/// 的输入序列与程序问询错位），就会出现"EOF → 用变化的默认值 → 规划失败 → 重新规划 → 又 EOF"
/// 的无限循环：默认值每轮都变，所以每轮打印同一个提示、永远不结束。
/// 默认值恒定后，`free_pose` 的方程选择是 `Eof::Cancel`，
/// 没有 stdin 的批处理会在下一步直接中止退出，不会再打转。
pub fn select_mode(segment_num: usize) -> anyhow::Result<&'static str> {
    const DEFAULT_MODE: &str = "free_pose";
    println!();
    println!("请选择第 {} 段的规划模式（回车 = {}）：", segment_num, mode_label(DEFAULT_MODE));
    println!("  0 | free_pose  位置方程 + 姿态方程自由组合");
    println!("  1 | joint      关节空间 S 曲线（可选笛卡尔终点）");
    prompt::pick(
        &format!("模式（0/1，回车 = {}）: ", mode_label(DEFAULT_MODE)),
        &[
            ("0", "free_pose"),
            ("1", "joint"),
            ("free_pose", "free_pose"),
            ("joint", "joint"),
        ],
        DEFAULT_MODE,
        // EOF 按默认 free_pose：它的方程选择是 `Eof::Cancel`，会在下一步中止，
        // 不会出现"EOF → 用变化的默认值 → 无限重规划"的打转。
        prompt::PickEof::Fallback(DEFAULT_MODE),
    )
}

/// 工具坐标系选择：列出内置工具 + 标定文件里的工具，终端输入编号。
/// 优先级与 `tool::load_tool` 一致（同编号的现场标定 > 内置标称）。
/// 回车或 EOF 一律回落到 `config.json` 的 `tool.active_id`。
pub fn select_tool(cfg: &crate::config::AppConfig) -> anyhow::Result<crate::tool::ToolFrame> {
    use crate::tool;

    let default = tool::active_tool(cfg)?;
    // 可选编号 = 内置工具 ∪ 标定文件里出现过的编号（去重、升序）
    let mut ids: Vec<u8> = tool::builtin_tools().iter().map(|t| t.id).collect();
    let calib_path = tool::calibrate::calibration_path();
    for record in tool::calibrate::load_file(&calib_path).tools {
        if !ids.contains(&record.id) {
            ids.push(record.id);
        }
    }
    ids.sort_unstable();

    println!();
    println!(
        "请选择工具坐标系（回车 = 按配置文件 config.json 的 tool.active_id 执行，当前 {}）：",
        default.id
    );
    for id in &ids {
        match tool::load_tool(*id) {
            Ok(frame) => {
                let o = frame.offset_mm_deg();
                println!(
                    "  {} | {}  偏移 X={:.3} Y={:.3} Z={:.3}mm, R={:.3} P={:.3} Y={:.3}°{}",
                    frame.id, frame.name,
                    o[0], o[1],o[2], o[3], o[4], o[5],
                    if *id == default.id { "   ← 配置默认" } else { "" }
                );
            }
            Err(err) => println!("  {} | （不可用：{}）", id, err),
        }
    }

    loop {
        let id = prompt::u8_value(
            &format!("工具编号（回车 = {}）", default.id),
            default.id,
            prompt::Eof::Fallback,
        )?;
        if id == default.id {
            // 回车 / EOF 都回落到配置默认（与改造前一致）
            println!("[工具] 使用配置默认：{}（{}）", default.id, default.name);
            return Ok(default);
        }
        match tool::load_tool(id) {
            Ok(frame) => {
                println!("[工具] 已选择：{}（{}）", frame.id, frame.name);
                return Ok(frame);
            }
            Err(err) => println!("  ! {}", err),
        }
    }
}

/// 关节空间累积弧长（6 维欧氏距离之和）。
pub fn joint_len(points: &[[f64; 6]]) -> f64 {
    let mut sum = 0.0;
    for pair in points.windows(2) {
        let mut sq = 0.0;
        for k in 0..6 {
            sq += (pair[1][k] - pair[0][k]).powi(2);
        }
        sum += sq.sqrt();
    }
    sum
}

/// 模式的显示名（只用于提示文字）。
pub fn mode_label(mode: &str) -> &'static str {
    if mode == "joint" { "joint" } else { "free_pose" }
}
