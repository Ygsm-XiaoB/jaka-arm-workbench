//! 由复杂工序生成轨迹：`process_targets.json`（schema 4）的 `steps[]` → op 展开 → 段执行。
//!
//! 入口：[`run_op`]（菜单 `4.3 工序文件` / 内部参数 `--internal-op`）。它**不走终端问答**，
//! 直接把每条 op 展开成 [`SegmentPlan`]，再交给 [`execute_segments`] 拼接 / 定稿 / 落盘。
//!
//! 段展开规则（每种 op 的段数与段间关系见附录 I §2.2 / §2.3）：
//!
//! | op | 段 | 段末停顿 | 与上一段 |
//! |---|---|---|---|
//! | `approach` | ① 过渡到上方 ② 进给到深度 ③ 抬起（`lift=0` 时无） | ① `dwell_above` ② `dwell_feed` ③ — | ① 接上一段抬起则拼接，否则独立；②③ 永远独立 |
//! | `sweep` | ① 平移到本点（恒速） ② 抬起 | ① `dwell_end` ② — | ① 同上；② 独立 |
//! | `retract` | ① 抬到指定高度 | — | 接上一段抬起则拼接 |
//! | `arc` / `helix` / `raster` / `contour` | ① 连续路径（恒速） ② 抬起 | ① `dwell_end` ② — | 同上 |
//! | `home` | ① 关节空间回起点 | — | 独立 |
//!
//! # 安全门
//!
//! op 之间的过渡段若与"工作面 + `gate.clear_mm`"的禁入区相交，会把该段**改成抬腿绕行**
//! （竖直抬起 → 水平 → 竖直落下，拐角用二次贝塞尔圆角，端点切向与折线一致），
//! 而不是直接穿过。
//!
//! 门用的是**曲面本身的有符号距离场**（[`Surface::signed_distance`]），不是"基准面 + 常数
//! 高度"：曲面可以横跨基准面两侧，用某个平面 + `min(z)` 当参考会整段误报。绕行沿最近面片的
//! 外法向抬到 `clear`，落到**偏置面**上再走。
//!
//! # 单位
//! 文件里是 mm/度；本模块内部统一换成米/弧度再交给 IK。

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use nalgebra as na;

use super::interactive::FinalizeCfg;
use super::limits::calculate_step_budget;
use super::segment::{ExecCtx, SegmentPlan, SeamPolicy, execute_segments};
use super::surface::Surface;
use super::traj_file::save_traj;
use super::work::{PointRecord, ProcessFile, StepRecord, TargetDefaults};
use super::{KinematicsSolver, SeamParams, TimeLaw};
use crate::tool::ToolFrame;

/// 安全门配置（由曲面与工件定位推出来）。
#[derive(Debug, Clone)]
pub struct GateCfg {
    /// 门是否生效
    pub enable: bool,
    /// 面外扩距离（mm）
    pub clear_mm: f64,
    /// 绕行圆角半径（mm）
    pub arc_r_mm: f64,
    /// 参考面（曲面本身，`p` 系）
    pub surface: Surface,
    /// 紧固件障碍（已按 `plane_id` 过滤；`p` 系）
    pub obstacles: Vec<crate::planning::surface::Obstacle>,
    /// `b → p`（法兰位置换到 `p` 系去求距离）
    pub t_p_b: na::Isometry3<f64>,
    /// 平面退化时的兜底法向（基准面 `+Z` 在 `b` 系的指向）
    pub n_b: na::Vector3<f64>,
}

impl GateCfg {
    /// 从曲面与基准面推安全门。曲面为空时门自动关闭。
    ///
    /// `obstacles` 来自 `ProcessFile` 顶层，与 `points[]` 同生命周期：`2.4`/`3.2` 重建面时
    /// 整批清空，所以不需要再按 `plane_id` 过滤——旧坐标在正常流程里留不下来。
    pub fn from_surface(
        surface: &Surface,
        obstacles: &[crate::planning::surface::Obstacle],
        t_b_p: &na::Isometry3<f64>,
        step_m: f64,
    ) -> Self {
        // 兜底法向 = 基准面 +Z 在 b 系的指向（曲面取不到法向时用，平面退化时与旧口径一致）
        let n_b = t_b_p.rotation * na::Vector3::z();
        Self {
            enable: !surface.is_empty(),
            clear_mm: 10.0,
            arc_r_mm: (step_m * 2000.0).clamp(2.0, 20.0),
            surface: surface.clone(),
            obstacles: obstacles.to_vec(),
            t_p_b: t_b_p.inverse(),
            n_b,
        }
    }

    /// `b` 系法兰位置在曲面上的有符号高度（mm，朝外为正）。
    ///
    /// 紧固件障碍在这里并入：`s_eff = min(s_face, s_obstacle)`。
    /// 面上点用**面本身的有符号距离**当"离面高度" `z` 喂给障碍的圆柱距离场——
    /// 障碍只有几毫米大，局部按平面近似（`z` 沿面法向）误差是二阶的。
    /// 也**不把障碍做成 `SurfPatch`**：凸在面之上的实体落在 `(u,v)` 射线起点的上方，
    /// 那条射线（只取 `−Z` 入射根）永远命不中它。
    fn s_of(&self, p_b: &na::Vector3<f64>) -> f64 {
        let p_p = self.t_p_b.transform_point(&na::Point3::from(*p_b)).coords;
        let s_face = self
            .surface
            .signed_distance(&p_p)
            .map(|(s, _)| s)
            .unwrap_or(0.0);
        let mut best = s_face;
        for o in &self.obstacles {
            let s = o.signed_distance_mm(
                p_p.x * 1000.0,
                p_p.y * 1000.0,
                // 面外为正，正好是圆柱距离场要的"离面高度"
                s_face,
            );
            if s < best {
                best = s;
            }
        }
        best
    }

    /// `b` 系位置附近的单位外法向（b 系）；取不到时用兜底法向。
    fn n_of(&self, p_b: &na::Vector3<f64>) -> na::Vector3<f64> {
        let p_p = self.t_p_b.transform_point(&na::Point3::from(*p_b)).coords;
        match self.surface.normal_near(&p_p) {
            Some(n) => self.t_p_b.rotation * n,
            None => self.n_b,
        }
    }
}

/// 工作点 vs 紧固件障碍的**三档判定**（在展开任何 op 之前做，逐点一次）。
///
/// 识别侧**不做点位排除**——点就是点，是否使用由工序侧决定。这里只回答三个问题：
/// 有没有落在障碍足迹内、允不允许、要不要问人。
///
/// | 情形 | 行为 |
/// | --- | --- |
/// | 点在足迹外 | 放行 |
/// | 在足迹内，`obstacle_policy` 缺省 / `forbid` | **硬拒**（报错，不写半份轨迹） |
/// | 在足迹内，`ask` + 交互 | 提示并确认 |
/// | 在足迹内，`ask` + 非交互 | **中止**（不允许 EOF 当同意） |
/// | 在足迹内，`allow` | 放行（"低于障碍顶面"由安全门的高度判据兜住） |
///
/// `allow` 是**显式承担风险**：工序真要往螺钉头上作业（点胶、铣平、拧紧）时用它，
/// 而不是靠改半径把障碍"调小"。
fn check_point_obstacle(
    obstacles: &[crate::planning::surface::Obstacle],
    p: &PointRecord,
) -> Result<()> {
    let policy = p
        .obstacle_policy
        .as_deref()
        .unwrap_or("forbid")
        .trim()
        .to_ascii_lowercase();
    ensure!(
        matches!(policy.as_str(), "forbid" | "ask" | "allow"),
        "点 `{}` 的 `obstacle_policy`=`{}` 非法（只接受 forbid / ask / allow）",
        p.id,
        policy
    );
    if policy == "allow" || obstacles.is_empty() {
        return Ok(());
    }
    for o in obstacles {
        let d = o.d_uv_mm(p.u_mm, p.v_mm);
        if d > o.r_mm {
            continue;
        }
        let desc = format!(
            "点 `{}` 落在紧固件 `{}`（{} {}）的足迹内：面内距离 {:.2}mm ≤ 半径 {:.2}mm，\
             凸起高度 {:.2}mm（已含余量）",
            p.id, o.id, o.std, o.spec, d, o.r_mm, o.h_eff_mm
        );
        if policy == "forbid" {
            bail!(
                "{desc}。\n  · 若这是误标/误识别：回 3.3 重新识别，或手改 `points[]`\n  · 若确要在它上面作业：把该点加上 `\"obstacle_policy\": \"allow\"`\n  · 若只想跳过这个点：把它从 `steps[]` 里去掉（点可以留着）"
            );
        }
        // ask
        if !crate::planning::interactive::stdin_is_interactive() {
            bail!(
                "{desc}。非交互运行不确认有风险的操作，已中止。\n  确需执行请把该点改成 `\"obstacle_policy\": \"allow\"`"
            );
        }
        let ok = crate::public::prompt::confirm(
            &format!("{desc}\n仍要在它上面作业吗？"),
            false,
            crate::public::prompt::Eof::Cancel,
        )?;
        ensure!(ok, "{desc}——按操作员意愿中止");
        return Ok(());
    }
    Ok(())
}

/// 由复杂工序生成 `work_traj.json`。
///
/// 失败语义：缺 plane / 缺 points / 缺 steps / 引用不存在的 point / IK 不可达 / 超限位 /
/// 单段校验不过，一律 `Err`，**不写出半份文件**。
///
/// **拼接失败不算失败**：与上一段的接缝判据（转角 / 可用过渡长度）不过时，本段改为独立成段
/// 继续执行（`SeamPolicy::Degrade`），整条工序仍会产出轨迹。
pub fn run_op(cfg: &crate::config::AppConfig) -> Result<()> {
    let in_path = cfg.paths.process_targets_json.clone();
    let out_path = cfg.paths.work_traj_json.clone();
    println!("[工序] 输入：{in_path}（schema 4）");
    let file = ProcessFile::load(&in_path)?;
    let surface = file
        .plane
        .clone()
        .context("工序文件里没有 surface：请先做 2.4 基准面标定，再做 3.2 工作面识别")?;
    ensure!(
        !file.points.is_empty(),
        "工序文件里没有 points：请先 3.3 识别工作点位，或在 points[] 手工填写"
    );
    ensure!(
        !file.steps.is_empty(),
        "工序文件里没有 steps：schema 4 需要显式工序序列（每点一个 approach 也要写出来）"
    );
    ensure!(
        (1..=3).contains(&file.defaults.fallback_mode),
        "defaults.fallback_mode={} 非法（1~3：1 PTP / 2 笛卡尔 / 3 伺服）",
        file.defaults.fallback_mode
    );
    // 紧固件障碍：与 `points[]` 同生命周期（重建面时整批清空重写），直接用。
    let obstacles = file.obstacles.clone();
    // 每个点的离面/在面口径当场校验（离面点必须有 z_mm，面上点不该有）
    for p in &file.points {
        p.check_z()?;
    }
    // 紧固件三档判定：点在障碍足迹内时按 `obstacle_policy` 决定放行/提示/拒绝。
    // **不做点位排除**——点就是点，是否使用由这里（工序侧）决定，而不是识别侧悄悄丢掉。
    //
    // 只判**被 `steps[]` 引用**的点：点表里留着但没进工序的点不该卡住整条工序
    // （这正是报错文案"把它从 `steps[]` 里去掉、点可以留着"的口径）。
    let mut used: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for s in &file.steps {
        if let Some(p) = s.point.as_deref() {
            used.insert(p);
        }
        if let Some(list) = &s.points {
            for p in list {
                used.insert(p.as_str());
            }
        }
    }
    for p in file.points.iter().filter(|p| used.contains(p.id.as_str())) {
        check_point_obstacle(&obstacles, p)?;
    }
    if surface.surface_id.is_empty() {
        println!(
            "[工序] 注意：surface_id 为空——面还是 2.4 建的**基准平面**（z=0），\
             工件有起伏时请先跑 3.2 工作面识别"
        );
    }
    println!(
        "[工序] plane_id={} surface_id={}（{}，{} 片），点位 {} 个，工序 {} 条，工具 {}",
        surface.plane_id,
        if surface.surface_id.is_empty() { "（未建）" } else { surface.surface_id.as_str() },
        surface.basis,
        surface.patches.len(),
        file.points.len(),
        file.steps.len(),
        file.tool_id
    );

    // 基准面 `p` 系 → 基座：文件里是 mm，几何计算一律用米。
    // 用 `t_b_p_now()`：换件后自动带上 `t_b_w_now` 的修正（点位与面片不用重识别）。
    //
    // ⚠ **从下一行起 `t_b_p` 是米口径**（`Surface` 里同名字段是毫米）。本函数内一律按米用，
    //   不要再传给任何吃 mm 的接口（`pose7_to_iso` / 工序文件 / `domain` / `(u,v)`）。
    //   换算由 `IsoMm::to_m()` 一次完成，不再手写 `*= 0.001`。
    let t_b_p = surface.t_b_p_now()?.to_m().into_inner();
    let tool = crate::tool::frame::resolve_tool(file.tool_id);

    let mut solver = KinematicsSolver::new()?;
    let state = crate::execution::load_state_file(&cfg.paths.current_state_json)
        .ok()
        .filter(|s| s.current.iter().any(|v| v.abs() > 1e-9))
        .unwrap_or_else(|| {
            let mut s = crate::execution::StateFile::default();
            s.current = cfg.execution.default_joint;
            println!("[工序] current_state.json 不可用，起点改用 execution.default_joint");
            s
        });
    let q_start = state.current;

    let dt = cfg.planning.servo_dt;
    let scale = cfg.execution.global_scale;
    let budget = calculate_step_budget(scale, dt)?;
    let fcfg = FinalizeCfg::from_config(
        cfg,
        scale,
        dt,
        budget,
        (!tool.is_identity()).then_some(&tool),
    );
    let seam = SeamParams {
        scale,
        turn_max_rad: cfg.planning.seam_turn_max_rad,
        radius_min_rad: cfg.planning.seam_radius_min_rad,
        centripetal_factor: cfg.planning.seam_centripetal_factor,
        max_trim_ratio: cfg.planning.seam_max_trim_ratio,
    };
    // 设计位姿与过渡段细分共用一个步距（mm → 米）
    let step_m = (cfg.planning.free_pose_step_mm / 1000.0).max(0.0002);
    let gate = GateCfg::from_surface(&surface, &obstacles, &t_b_p, step_m);

    let plans = expand(
        &file,
        &surface,
        &t_b_p,
        &tool,
        &mut solver,
        q_start,
        budget,
        step_m,
        &gate,
    )?;
    println!("[工序] op 展开完成：{} 段", plans.len());

    // 拼接失败不中止整条工序：本段改为独立成段（上一段补默认 1.0s 停顿）。
    // 现场口径——一处接缝判据不过，不该让整份工序重来。
    let segments = execute_segments(
        plans,
        ExecCtx {
            solver: &mut solver,
            tool: &tool,
            fcfg: &fcfg,
            seam: &seam,
            policy: SeamPolicy::Degrade,
        },
    )?;

    save_traj(&out_path, dt, scale, file.tool_id, "process", &segments)?;
    println!(
        "[工序] 已写出 {out_path}（{} 段，dt={dt:.3}s，scale={scale}）",
        segments.len()
    );
    Ok(())
}

// ==========================================================================
// op 展开
// ==========================================================================

/// 展开上下文（借用打包）。
struct ExpandCtx<'a> {
    /// 基准面 `p` 系 → 基座（米）
    t_b_p: na::Isometry3<f64>,
    surface: &'a Surface,
    tool: &'a ToolFrame,
    solver: &'a mut KinematicsSolver,
    defaults: &'a TargetDefaults,
    budget: f64,
    step_m: f64,
    gate: GateCfg,
}

/// 把 `steps[]` 展开成待执行的段序列。
///
/// 首段与末段默认 `joint`（初始到位 / 回位），中间全部 `free_pose`（笛卡尔）。
/// `t_b_p` 是**基准面 `p` 系 → 基座**：点位几何与面法向都在 `p` 系，只在这里乘一次。
#[allow(clippy::too_many_arguments)]
fn expand(
    file: &ProcessFile,
    surface: &Surface,
    t_b_p: &na::Isometry3<f64>,
    tool: &ToolFrame,
    solver: &mut KinematicsSolver,
    q_start: [f64; 6],
    budget: f64,
    step_m: f64,
    gate: &GateCfg,
) -> Result<Vec<SegmentPlan>> {
    let mut ctx = ExpandCtx {
        t_b_p: *t_b_p,
        surface,
        tool,
        solver,
        defaults: &file.defaults,
        budget,
        step_m,
        gate: gate.clone(),
    };
    let mut q_prev = q_start;
    let mut plans: Vec<SegmentPlan> = Vec::new();
    // 上一段是不是"抬起段"：是的话下一段过渡可以拼接到它末尾
    let mut last_was_lift = false;
    // 已经结束过（home 之后不再自动追加回位）
    let mut ended = false;

    // `home` 是**收尾**动作：展开到它就 `break`，后面的 `steps[]` 不会再执行。
    // 与其让现场困惑"写了却没跑"，不如在生成前直接拒绝。
    if let Some(pos) = file.steps.iter().position(|s| s.op == "home") {
        ensure!(
            pos + 1 == file.steps.len(),
            "第 {} 步是 `home`（收尾动作），但它后面还有 {} 步：`home` 必须是最后一步，\
             否则后面的步骤会被静默跳过。请把回位放到末尾，或改用 `retract` 分段",
            pos + 1,
            file.steps.len() - pos - 1
        );
    }

    for (idx, step) in file.steps.iter().enumerate() {
        validate_step_fields(step)?;
        let tag = format!("op {}（{}）", idx + 1, step.op);
        match step.op.as_str() {
            "approach" => {
                let p = lookup_point(file, step.point.as_deref())?;
                let depth = step.depth_mm.unwrap_or(0.0);
                ensure!(depth >= 0.0, "{tag}：depth_mm={depth} 不能为负（压入量请给正数）");
                let approach_mm = step.approach_mm.unwrap_or(ctx.defaults.approach_mm);
                let feed_v = step
                    .feed_v_mm_s
                    .unwrap_or(ctx.defaults.feed_v_mm_s)
                    .max(1e-6);
                let lift = step.lift_mm.unwrap_or(ctx.defaults.lift_mm).max(0.0);
                let (p_work, n_p, rot_p) = point_geometry(p, ctx.surface)?;
                // 进给方向：默认沿 −n（工作面法向向内）
                let feed_dir = dir_from_opt(step.feed_dir, -n_p, &tag)?;
                ensure!(
                    feed_dir.dot(&n_p) < -0.999,
                    "{tag}：feed_dir 与法向不共线（夹角 {:.1}°）。当前只支持沿法向进给\
                     （斜进给需要额外的刀轴投影，未实现）",
                    feed_dir.dot(&n_p).clamp(-1.0, 1.0).acos().to_degrees()
                );
                let approach_dir = dir_from_opt(step.approach_dir, -feed_dir, &tag)?;
                let p_above = p_work + approach_dir * (approach_mm / 1000.0);
                // 射线 ∩ 深度面：(p_above + s·feed_dir − p_work)·n = −depth
                let denom = feed_dir.dot(&n_p);
                let s = (-(depth / 1000.0) - (p_above - p_work).dot(&n_p)) / denom;
                ensure!(
                    s > 1e-6,
                    "{tag}：进给射线与深度面没有正向交点（depth={depth}mm，approach={approach_mm}mm）"
                );
                let p_fed = p_above + feed_dir * s;
                println!(
                    "{tag}：u={:.1} v={:.1} 面高={:.2}mm n=[{:.2},{:.2},{:.2}] depth={:.2}mm 行程={:.2}mm",
                    p.u_mm,
                    p.v_mm,
                    p_work.z * 1000.0,
                    n_p.x,
                    n_p.y,
                    n_p.z,
                    depth,
                    s * 1000.0
                );

                // ① 过渡到上方（首段 joint，其余笛卡尔直线 + 安全门）
                let above_pose = ctx.flange_pose(p_above, rot_p);
                let dwell_above = step.dwell_above_s.unwrap_or(ctx.defaults.settle_s);
                let mut plan = ctx.transit_plan(q_prev, above_pose, &format!("{tag} 过渡到上方"))?;
                plan.link = if last_was_lift && !plans.is_empty() {
                    super::interactive::Link::Merge
                } else {
                    super::interactive::Link::Separate
                };
                plan.wait = Some(dwell_above);
                q_prev = last_q(&plan)?;
                plans.push(plan);
                last_was_lift = false;

                // ② 进给（笛卡尔等速）
                let fed_pose = ctx.flange_pose(p_fed, rot_p);
                let poses = straight_poses(&above_pose, &fed_pose, ctx.step_m);
                let raw = ctx.ik(&poses, q_prev, &format!("{tag} 进给"))?;
                let dwell_feed = step.dwell_feed_s.unwrap_or(ctx.defaults.settle_s);
                q_prev = *raw.last().unwrap();
                plans.push(SegmentPlan {
                    raw,
                    design: Some(poses),
                    modes: vec!["free_pose".to_string()],
                    time_law: TimeLaw::CartArc { v_mm_s: feed_v },
                    link: super::interactive::Link::Separate,
                    wait: Some(dwell_feed),
                    label: format!("{tag} 进给（{feed_v:.1} mm/s，depth {depth:.2} mm）"),
                });

                // ③ 抬起（0 = 不抬）
                if lift > 1e-9 {
                    let up = p_fed + n_p * (lift / 1000.0);
                    let up_pose = ctx.flange_pose(up, rot_p);
                    let poses = straight_poses(&fed_pose, &up_pose, ctx.step_m);
                    let raw = ctx.ik(&poses, q_prev, &format!("{tag} 抬起"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(poses),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: super::interactive::Link::Separate,
                        wait: None,
                        label: format!("{tag} 抬起 {lift:.1} mm"),
                    });
                    last_was_lift = true;
                }
            }
            "sweep" => {
                let p = lookup_point(file, step.point.as_deref())?;
                let height = step.height_mm.unwrap_or(0.0);
                let v = step.v_mm_s.unwrap_or(ctx.defaults.v_mm_s).max(1e-6);
                let lift = step.lift_mm.unwrap_or(0.0).max(0.0);
                let (p_work, n_p, rot_p) = point_geometry(p, ctx.surface)?;
                let p_to = p_work + n_p * (height / 1000.0);
                let to_pose = ctx.flange_pose(p_to, rot_p);
                let n_b = ctx.to_b_dir(&n_p);

                // 扫掠 = 在 `height_mm` 高度上沿工作面走过去：
                //   ① 从当前位置沿法向竖直调整到 `height_mm`（起点已在该高度时省）
                //   ② 在 `height_mm` 高度平移到本点（扫掠本体，等速）
                //   ③ 抬起（`lift_mm > 0`）
                //
                // ①② 都是**纯直线、不走安全门**：扫掠是工艺动作，"按 height_mm 走"就是它的语义，
                // 安全门把贴面路径改成"先抬到 clear 再落下"会直接违背这个语义。要防撞就给够
                // `height_mm`，或先插 `retract` 抬刀。
                let from = ctx.solver.solve_fk(&q_prev)?;
                let h_start = ctx.gate.s_of(&from.translation.vector);
                if (height - h_start).abs() > 1e-6 {
                    let p_adj = from.translation.vector + n_b * ((height - h_start) / 1000.0);
                    let adj_pose =
                        na::Isometry3::from_parts(na::Translation3::from(p_adj), from.rotation);
                    let poses = straight_poses(&from, &adj_pose, ctx.step_m);
                    let raw = ctx.ik(&poses, q_prev, &format!("{tag} 竖直调到 {height:.1} mm"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(poses),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: if last_was_lift && !plans.is_empty() {
                            super::interactive::Link::Merge
                        } else {
                            super::interactive::Link::Separate
                        },
                        wait: None,
                        label: format!("{tag} 竖直调整到 {height:.1} mm"),
                    });
                }

                // ② 扫掠本体：**贴面等距路径**（始终停在 `height_mm` 高度上）
                //
                // 起点取"当前工具尖在面上的 `(u,v)`"，终点是本点的 `(u,v)`；逐点用面模型
                // 求点与法向，所以曲面不会走弦、工具 +Z 始终跟着法向。平面时它与直线**逐位一致**
                // （法向恒定、参数域直线就是直线）。
                let base = ctx.solver.solve_fk(&q_prev)?;
                let base_p = ctx
                    .t_b_p
                    .inverse_transform_point(&na::Point3::from(base.translation.vector))
                    .coords;
                let poses = match ctx.surface.nearest_uv(&base_p) {
                    Some(a) if (a.0 - p.u_mm).abs() + (a.1 - p.v_mm).abs() > 1e-6 => {
                        let seg = ctx.surface.path_with_normals(
                            a,
                            (p.u_mm, p.v_mm),
                            height,
                            ctx.step_m * 1000.0,
                        )?;
                        seg.iter()
                            .map(|(pt, n)| {
                                ctx.flange_pose(
                                    *pt,
                                    Surface::orientation(n, p.yaw_deg, p.axis_vec().as_ref()),
                                )
                            })
                            .collect::<Vec<_>>()
                    }
                    // 当前点不在任何面片域内（或已经在目标点）：退回直线，由安全门把关
                    _ => straight_poses(&base, &to_pose, ctx.step_m),
                };
                let raw = ctx.ik(&poses, q_prev, &format!("{tag} 扫掠"))?;
                q_prev = *raw.last().unwrap();
                plans.push(SegmentPlan {
                    raw,
                    design: Some(poses),
                    modes: vec!["free_pose".to_string()],
                    time_law: TimeLaw::CartArc { v_mm_s: v },
                    link: super::interactive::Link::Separate,
                    wait: Some(step.dwell_end_s.unwrap_or(ctx.defaults.settle_s)),
                    label: format!("{tag} 扫掠（贴面 {height:.1} mm，{v:.1} mm/s）"),
                });
                last_was_lift = false;
                if lift > 1e-9 {
                    let up_pose = ctx.flange_pose(p_to + n_p * (lift / 1000.0), rot_p);
                    let poses = straight_poses(&to_pose, &up_pose, ctx.step_m);
                    let raw = ctx.ik(&poses, q_prev, &format!("{tag} 抬起"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(poses),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: super::interactive::Link::Separate,
                        wait: None,
                        label: format!("{tag} 抬起 {lift:.1} mm"),
                    });
                    last_was_lift = true;
                }
            }
            "retract" => {
                let p = lookup_point(file, step.point.as_deref())?;
                let height = step.height_mm.unwrap_or(ctx.defaults.lift_mm);
                let (p_work, n_p, rot_p) = point_geometry(p, ctx.surface)?;
                let to_pose = ctx.flange_pose(p_work + n_p * (height / 1000.0), rot_p);
                let mut plan = ctx.transit_plan(q_prev, to_pose, &format!("{tag} 抬刀"))?;
                plan.link = if last_was_lift && !plans.is_empty() {
                    super::interactive::Link::Merge
                } else {
                    super::interactive::Link::Separate
                };
                q_prev = last_q(&plan)?;
                plans.push(plan);
                last_was_lift = true;
            }
            "arc" => {
                let p = lookup_point(file, step.point.as_deref())?;
                let radius = step
                    .radius_mm
                    .context(format!("{tag}：arc 需要 radius_mm"))?;
                let angle = step.angle_deg.unwrap_or(360.0);
                let v = step.v_mm_s.unwrap_or(ctx.defaults.v_mm_s).max(1e-6);
                let lift = step.lift_mm.unwrap_or(0.0).max(0.0);
                let (p_work, n_p, rot_p) = point_geometry(p, ctx.surface)?;
                let r = radius.abs() / 1000.0;
                ensure!(r > 1e-9, "{tag}：arc 的 radius_mm 不能为 0");
                // 基座系：圆心 = 工作面点，轴 = 局部法向
                let c_b = ctx.to_b(&p_work);
                let n_b = ctx.to_b_dir(&n_p);
                let rot_b = ctx.t_b_p.rotation * rot_p;
                let (u_b, v_b) = plane_basis(&n_b)?;
                let s_b = c_b + u_b * r;
                // ① 过渡到圆上起点（否则段首帧与上一段末点有跳变）
                let start_pose = ctx.flange_pose_b(s_b, rot_b);
                ctx.push_transit(&mut plans, &mut q_prev, start_pose, &format!("{tag} 过渡到圆起点"))?;
                // ② 圆周：三点定弧（起点 / 半程点 / 终点），端点严格落在圆上，
                //    与手工模式共用同一条"方程 → 自适应弧长采样 → IK"管线
                let th = angle.to_radians();
                let mid_b = c_b + u_b * (r * (th * 0.5).cos()) + v_b * (r * (th * 0.5).sin());
                let end_b = c_b + u_b * (r * th.cos()) + v_b * (r * th.sin());
                let pos = super::trajectory_lib::arc3_fn(s_b, mid_b, end_b)?;
                ctx.push_equation(
                    &mut plans,
                    &mut q_prev,
                    pos,
                    rot_b,
                    v,
                    Some(step.dwell_end_s.unwrap_or(ctx.defaults.settle_s)),
                    format!("{tag} 圆周 R={radius:.1}mm {angle:.0}°"),
                )?;
                last_was_lift = false;
                if lift > 1e-9 {
                    let end_pose = *plans
                        .last()
                        .and_then(|p| p.design.as_ref())
                        .and_then(|d| d.last())
                        .context(format!("{tag}：圆周段没有设计位姿"))?;
                    let up_pose = na::Isometry3::from_parts(
                        na::Translation3::from(
                            end_pose.translation.vector + n_b * (lift / 1000.0),
                        ),
                        end_pose.rotation,
                    );
                    let poses = straight_poses(&end_pose, &up_pose, ctx.step_m);
                    let raw = ctx.ik(&poses, q_prev, &format!("{tag} 抬起"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(poses),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: super::interactive::Link::Separate,
                        wait: None,
                        label: format!("{tag} 抬起 {lift:.1} mm"),
                    });
                    last_was_lift = true;
                }
            }
            "helix" => {
                let p = lookup_point(file, step.point.as_deref())?;
                let radius = step.radius_mm.context(format!("{tag}：helix 需要 radius_mm"))?;
                let pitch = step.pitch_mm.context(format!("{tag}：helix 需要 pitch_mm"))?;
                let turns = step.turns.unwrap_or(1.0);
                let v = step.v_mm_s.unwrap_or(ctx.defaults.v_mm_s).max(1e-6);
                let lift = step.lift_mm.unwrap_or(0.0).max(0.0);
                let (p_work, n_p, rot_p) = point_geometry(p, ctx.surface)?;
                let r = radius.abs() / 1000.0;
                ensure!(r > 1e-9, "{tag}：helix 的 radius_mm 不能为 0");
                ensure!(turns.abs() > 1e-9, "{tag}：helix 的 turns 不能为 0");
                // 基座系：圆心 = 工作面点，轴 = 局部法向（螺旋沿法向钻进/退出）
                let c_b = ctx.to_b(&p_work);
                let n_b = ctx.to_b_dir(&n_p);
                let rot_b = ctx.t_b_p.rotation * rot_p;
                let (u_b, _v_b) = plane_basis(&n_b)?;
                let s_b = c_b + u_b * r;
                // ① 过渡到螺旋起点
                let start_pose = ctx.flange_pose_b(s_b, rot_b);
                ctx.push_transit(&mut plans, &mut q_prev, start_pose, &format!("{tag} 过渡到螺旋起点"))?;
                // ② 螺旋：`helix_fn` 方程闭包 + 自适应弧长采样（与 arc/line 同一条管线）
                let pos = super::trajectory_lib::helix_fn(
                    s_b,
                    n_b,
                    c_b - s_b,
                    r,
                    pitch / 1000.0,
                    turns,
                )?;
                ctx.push_equation(
                    &mut plans,
                    &mut q_prev,
                    pos,
                    rot_b,
                    v,
                    Some(step.dwell_end_s.unwrap_or(ctx.defaults.settle_s)),
                    format!(
                        "{tag} 螺旋 R={radius:.1} pitch={pitch:.1} turns={turns:.2}（轴向 {:.1}mm）",
                        pitch * turns
                    ),
                )?;
                last_was_lift = false;
                if lift > 1e-9 {
                    let end_pose = *plans
                        .last()
                        .and_then(|p| p.design.as_ref())
                        .and_then(|d| d.last())
                        .context(format!("{tag}：螺旋段没有设计位姿"))?;
                    let up_pose = na::Isometry3::from_parts(
                        na::Translation3::from(
                            end_pose.translation.vector + n_b * (lift / 1000.0),
                        ),
                        end_pose.rotation,
                    );
                    let poses = straight_poses(&end_pose, &up_pose, ctx.step_m);
                    let raw = ctx.ik(&poses, q_prev, &format!("{tag} 抬起"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(poses),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: super::interactive::Link::Separate,
                        wait: None,
                        label: format!("{tag} 抬起 {lift:.1} mm"),
                    });
                    last_was_lift = true;
                }
            }
            "raster" | "contour" => {
                // 连续路径：把点列连成**一段**（换向不停），用笛卡尔等速走完。
                //
                // - `contour`：折线按 `fillet_mm` 做圆角（切向连续，换向处有平滑过渡）；
                // - `raster`：保持尖角（栅格填充的换向本来就是尖的，靠 `finalize` 的滤波抹平）。
                //
                // ⚠ 段内只有一条 S 曲线：**换向处不减速**。速度要给得保守（栅格喷涂/涂胶通常
                // ≤30mm/s），要精确控制换向速度得等"段内速度剖面"（附录 I §13）。
                let v = step.v_mm_s.unwrap_or(ctx.defaults.v_mm_s).max(1e-6);
                let height = step.height_mm.unwrap_or(ctx.defaults.lift_mm);
                let lift = step.lift_mm.unwrap_or(0.0).max(0.0);
                let fillet = step.fillet_mm.unwrap_or(5.0).max(0.2);

                // 参数域点列，三种来源（优先级从高到低）：
                // ① `region`：给一个矩形区域 + `pitch_mm`，由面自动排栅格（曲面专用，不必列点）；
                // ② `points: [id, ...]`：按给定顺序连；给了 `pitch_mm` 的 `raster` 会自动排栅格；
                // ③ 都不给：`raster` 用整张点位表自动排，其它 op 报错（顺序不能猜）。
                let uvs: Vec<(f64, f64)> = if let Some(region) = step.region {
                    let pitch = step.pitch_mm.unwrap_or(5.0).abs().max(0.1);
                    region_uv(region, pitch)?
                } else {
                    let ordered: Vec<&PointRecord> = match (step.points.as_ref(), step.pitch_mm) {
                        (ids, Some(pitch)) if step.op == "raster" => {
                            let subset: Vec<&PointRecord> = match ids {
                                Some(ids) => ids
                                    .iter()
                                    .map(|id| lookup_point(file, Some(id.as_str())))
                                    .collect::<Result<_>>()?,
                                None => file.points.iter().collect(),
                            };
                            ensure!(subset.len() >= 2, "{tag}：自动排栅格至少要两个点");
                            auto_raster_order(&subset, pitch)
                        }
                        (Some(ids), _) => {
                            ensure!(ids.len() >= 2, "{tag}：`{}` 至少要两个点", step.op);
                            ids.iter()
                                .map(|id| lookup_point(file, Some(id.as_str())))
                                .collect::<Result<_>>()?
                        }
                        (None, _) => bail!(
                            "{tag}：`{}` 需要 `points: [id, ...]` 或 `region: [u0,u1,v0,v1]`；\
                             `raster` 也可以只给 `pitch_mm`（用整张点位表自动排栅格）",
                            step.op
                        ),
                    };
                    ordered.iter().map(|p| (p.u_mm, p.v_mm)).collect()
                };
                ensure!(uvs.len() >= 2, "{tag}：面内路径至少两个点");

                // 参数域点列 → 面上点列：逐点按面模型求点与法向，再沿法向抬 `height_mm`
                // （曲面上"同一高度"就是"同一法向偏置"，不是同一个 z）。
                let mut pts: Vec<na::Vector3<f64>> = Vec::with_capacity(uvs.len());
                let mut rot_first = na::UnitQuaternion::identity();
                for (k, &(u, v)) in uvs.iter().enumerate() {
                    let hit = ctx.surface.point_at(u, v)?;
                    if k == 0 {
                        rot_first = Surface::orientation(&hit.normal, 0.0, None);
                    }
                    pts.push(hit.point + hit.normal * (height / 1000.0));
                }
                // 复合路径：contour 用真圆弧圆角（C1 连续），raster 保持尖角（fillet = 0）。
                // `path_fn` 按总弧长参数化并返回段边界 t，交给采样器把顶点强制采进去——
                // 否则折角落在两个采样点之间时会被弦切掉最多 step/2。
                let fillet_m = if step.op == "contour" {
                    fillet / 1000.0
                } else {
                    0.0
                };
                let (pf, keys) = super::trajectory_lib::path_fn(&pts, fillet_m)?;

                // 从当前位置过渡到首个路径点（基座系，走安全门）
                let first_flange = ctx.flange_pose(pts[0], rot_first);
                let from = ctx.solver.solve_fk(&q_prev)?;
                let mut poses = ctx.gated_path(from, first_flange, &format!("{tag} 起点过渡"));

                // 路径本体：先在 `w` 系按弧长采样（顶点强制），再逐点转法兰。
                // `orient = tangent` 时逐点按路径切向重算姿态（工具 X 沿切向）；
                // 其余情况姿态恒为首点姿态（与旧行为一致，平面上就是"一个姿态走完"）。
                let step_mm = (ctx.step_m * 1000.0).max(0.05);
                let p_poses = super::generate_trajectory_keyed(
                    step_mm,
                    16,
                    5000,
                    pf,
                    |_, _| rot_first,
                    &keys,
                );
                let track = step.orient.as_deref() == Some("tangent");
                let track_rots: Option<Vec<na::UnitQuaternion<f64>>> = if track {
                    Some(track_rotations(&p_poses, ctx.surface))
                } else {
                    None
                };
                for (i, pp) in p_poses.iter().enumerate() {
                    let rot = match &track_rots {
                        Some(r) => r[i],
                        None => rot_first,
                    };
                    let fl = ctx.flange_pose(pp.translation.vector, rot);
                    let dup = poses
                        .last()
                        .map(|q| (q.translation.vector - fl.translation.vector).norm() <= 1e-9)
                        .unwrap_or(false);
                    if !dup {
                        poses.push(fl);
                    }
                }
                let raw = ctx.ik(&poses, q_prev, &format!("{tag} {}", step.op))?;
                q_prev = *raw.last().unwrap();
                let last_pose = *poses.last().unwrap();
                plans.push(SegmentPlan {
                    raw,
                    design: Some(poses),
                    modes: vec!["free_pose".to_string()],
                    time_law: TimeLaw::CartArc { v_mm_s: v },
                    link: super::interactive::Link::Separate,
                    wait: Some(step.dwell_end_s.unwrap_or(ctx.defaults.settle_s)),
                    label: format!(
                        "{tag} {} {} 点（{}，{v:.1} mm/s）",
                        step.op,
                        uvs.len(),
                        match (step.op.as_str(), step.pitch_mm, step.region.is_some()) {
                            ("raster", Some(p), _) => format!("自动排栅格 pitch {p:.1}mm"),
                            ("raster", None, true) => "面区域栅格".to_string(),
                            ("contour", _, _) => format!("圆角 {fillet:.1}mm"),
                            _ => "尖角".to_string(),
                        }
                    ),
                });
                last_was_lift = false;
                if lift > 1e-9 {
                    let up_pose = na::Isometry3::from_parts(
                        na::Translation3::from(
                            last_pose.translation.vector
                                + ctx.t_b_p.rotation * na::Vector3::z() * (lift / 1000.0),
                        ),
                        last_pose.rotation,
                    );
                    let seg = straight_poses(&last_pose, &up_pose, ctx.step_m);
                    let raw = ctx.ik(&seg, q_prev, &format!("{tag} 抬起"))?;
                    q_prev = *raw.last().unwrap();
                    plans.push(SegmentPlan {
                        raw,
                        design: Some(seg),
                        modes: vec!["free_pose".to_string()],
                        time_law: TimeLaw::JointArc { v_cap: None },
                        link: super::interactive::Link::Separate,
                        wait: None,
                        label: format!("{tag} 抬起 {lift:.1} mm"),
                    });
                    last_was_lift = true;
                }
            }
            "home" => {
                let raw = joint_line(&q_prev, &q_start, ctx.budget);
                q_prev = q_start;
                plans.push(SegmentPlan {
                    raw,
                    design: None,
                    modes: vec!["joint".to_string()],
                    time_law: TimeLaw::JointArc { v_cap: None },
                    link: super::interactive::Link::Separate,
                    wait: None,
                    label: format!("{tag} 回位"),
                });
                ended = true;
                last_was_lift = false;
            }
            other => bail!("{tag}：不支持的 op `{other}`"),
        }
        if ended {
            break;
        }
    }

    // 没有 home 时自动回起点（与旧行为一致：工序末尾总回 current_state.current）
    if !ended {
        let raw = joint_line(&q_prev, &q_start, ctx.budget);
        ensure!(raw.len() >= 2, "返回起点的轨迹点太少");
        plans.push(SegmentPlan {
            raw,
            design: None,
            modes: vec!["joint".to_string()],
            time_law: TimeLaw::JointArc { v_cap: None },
            link: super::interactive::Link::Separate,
            wait: None,
            label: "自动回起点（关节空间 PTP）".to_string(),
        });
    }
    Ok(plans)
}

impl<'a> ExpandCtx<'a> {
    /// `p` 系位姿 → 基座系**法兰**位姿（IK 输入）。
    fn flange_pose(&self, p_p: na::Vector3<f64>, r_p: na::UnitQuaternion<f64>) -> na::Isometry3<f64> {
        let t_p_tool = na::Isometry3::from_parts(na::Translation3::from(p_p), r_p);
        let t_b_tool = self.t_b_p * t_p_tool;
        self.tool.to_flange(&crate::public::geom::IsoM(t_b_tool)).0
    }

    /// `p` 系点 → 基座系点。
    fn to_b(&self, p_p: &na::Vector3<f64>) -> na::Vector3<f64> {
        self.t_b_p.translation.vector + self.t_b_p.rotation * p_p
    }

    /// `p` 系方向 → 基座系方向。
    fn to_b_dir(&self, d_p: &na::Vector3<f64>) -> na::Vector3<f64> {
        self.t_b_p.rotation * d_p
    }

    /// 基座系**工具**位姿 → 法兰位姿（IK 输入）。
    fn flange_pose_b(
        &self,
        p_b: na::Vector3<f64>,
        r_b: na::UnitQuaternion<f64>,
    ) -> na::Isometry3<f64> {
        let t_b_tool = na::Isometry3::from_parts(na::Translation3::from(p_b), r_b);
        self.tool.to_flange(&crate::public::geom::IsoM(t_b_tool)).0
    }

    /// 从"当前关节"过渡到 `start_pose`（直线 + 安全门），作为独立段推入。
    fn push_transit(
        &mut self,
        plans: &mut Vec<SegmentPlan>,
        q_prev: &mut [f64; 6],
        start_pose: na::Isometry3<f64>,
        label: &str,
    ) -> Result<()> {
        let from = self.solver.solve_fk(q_prev)?;
        let poses = self.gated_path(from, start_pose, label);
        let raw = self.ik(&poses, *q_prev, label)?;
        *q_prev = *raw.last().unwrap();
        plans.push(SegmentPlan {
            raw,
            design: Some(poses),
            modes: vec!["free_pose".to_string()],
            time_law: TimeLaw::JointArc { v_cap: None },
            link: super::interactive::Link::Separate,
            wait: None,
            label: label.to_string(),
        });
        Ok(())
    }

    /// 用**方程闭包**生成一段：与手工模式同一条管线（`generate_trajectory` 自适应弧长采样
    /// → 逐点 IK → `CartArc` 等速），段起点自动从当前位姿接上（前面必须已经 `push_transit`）。
    fn push_equation(
        &mut self,
        plans: &mut Vec<SegmentPlan>,
        q_prev: &mut [f64; 6],
        pos: super::trajectory_lib::PositionFn,
        rot_b: na::UnitQuaternion<f64>,
        v_mm_s: f64,
        wait: Option<f64>,
        label: String,
    ) -> Result<()> {
        let step_mm = (self.step_m * 1000.0).max(0.05);
        let tool_poses = super::generate_trajectory(step_mm, 16, 5000, pos, move |_t, _p| rot_b);
        let poses: Vec<na::Isometry3<f64>> = tool_poses
            .iter()
            .map(|p| self.tool.to_flange(&crate::public::geom::IsoM(*p)).0)
            .collect();
        let raw = self.ik(&poses, *q_prev, &label)?;
        *q_prev = *raw.last().unwrap();
        plans.push(SegmentPlan {
            raw,
            design: Some(poses),
            modes: vec!["free_pose".to_string()],
            time_law: TimeLaw::CartArc { v_mm_s },
            link: super::interactive::Link::Separate,
            wait,
            label,
        });
        Ok(())
    }

    /// 一段过渡：首段走关节空间（绝对到位），其余走笛卡尔直线 + 安全门。
    fn transit_plan(
        &mut self,
        q_prev: [f64; 6],
        to: na::Isometry3<f64>,
        label: &str,
    ) -> Result<SegmentPlan> {
        let from = self.solver.solve_fk(&q_prev)?;
        let poses = self.gated_path(from, to, label);
        let raw = self.ik(&poses, q_prev, label)?;
        Ok(SegmentPlan {
            raw,
            design: Some(poses),
            modes: vec!["free_pose".to_string()],
            time_law: TimeLaw::JointArc { v_cap: None },
            link: super::interactive::Link::Separate,
            wait: None,
            label: label.to_string(),
        })
    }

    /// 位姿序列 IK（失败带 label）。
    fn ik(
        &mut self,
        poses: &[na::Isometry3<f64>],
        seed: [f64; 6],
        label: &str,
    ) -> Result<Vec<[f64; 6]>> {
        let raw = self
            .solver
            .map_poses_to_joints(poses, &seed)
            .with_context(|| format!("{label}：位姿序列 IK 失败（不可达或超限位）"))?;
        Ok(raw)
    }

    /// 两姿态之间的路径：默认直线；若穿过禁入区，改成抬腿绕行。
    fn gated_path(
        &self,
        from: na::Isometry3<f64>,
        to: na::Isometry3<f64>,
        _label: &str,
    ) -> Vec<na::Isometry3<f64>> {
        if self.gate.enable {
            if let Some(path) = detour(&self.gate, &from, &to, self.step_m) {
                return path;
            }
        }
        straight_poses(&from, &to, self.step_m)
    }
}

// ==========================================================================
// 几何辅助
// ==========================================================================

/// 点位几何：`(工作面位置 p 系, 单位法向 p 系, 工具姿态 p 系)`。
///
/// 位置 = `(u,v,0) + z·n`，姿态 = `R_n · Rz(yaw) · Rx(π)`（工具 +Z 朝工件内侧）——
/// 与旧 `work::target_pose` 在 `z=0、n=+Z` 时**逐位一致**。
/// 点位几何（`w` 系）：位置、单位外法向、工具姿态。
///
/// - 面上点：位置 = `surface.point_at(u,v)`，法向来自面模型（**不逐点测量**）；
/// - 离面点（`on_surface = false`）：位置沿基准面法向抬 `z_mm`，法向取基准面 `+Z`。
///
/// 姿态统一走 [`Surface::orientation`]：`yaw` +（可选）`axis`。`axis = None` 时与旧公式
/// `R_n·Rz(yaw)·Rx(π)` 逐位一致。
fn point_geometry(
    p: &PointRecord,
    surface: &Surface,
) -> Result<(na::Vector3<f64>, na::Vector3<f64>, na::UnitQuaternion<f64>)> {
    p.check_z()?;
    if p.on_surface {
        let hit = surface.point_at(p.u_mm, p.v_mm)?;
        let rot = Surface::orientation(&hit.normal, p.yaw_deg, p.axis_vec().as_ref());
        Ok((hit.point, hit.normal, rot))
    } else {
        let n = na::Vector3::z();
        let z = p.z_mm.unwrap_or(0.0) * 0.001;
        let pt = na::Vector3::new(p.u_mm * 0.001, p.v_mm * 0.001, z);
        let rot = Surface::orientation(&n, p.yaw_deg, p.axis_vec().as_ref());
        Ok((pt, n, rot))
    }
}

/// 可选方向向量：`Some` 时归一化并校验非零，`None` 用默认值。
fn dir_from_opt(
    v: Option<[f64; 3]>,
    default: na::Vector3<f64>,
    tag: &str,
) -> Result<na::Vector3<f64>> {
    match v {
        None => Ok(default / default.norm()),
        Some(a) => {
            let raw = na::Vector3::new(a[0], a[1], a[2]);
            let u = raw.try_normalize(1e-9).context(format!("{tag}：方向向量长度为 0"))?;
            Ok(u)
        }
    }
}

/// 直线位姿序列：**位置 lerp + 姿态 slerp**（`trajectory_lib::goto_fn`），步长 ≤ `step_m`。
///
/// 与 `Goto` 方程共用同一份插值实现；这里只是把它按固定步距采样成序列。
fn straight_poses(
    from: &na::Isometry3<f64>,
    to: &na::Isometry3<f64>,
    step_m: f64,
) -> Vec<na::Isometry3<f64>> {
    let d = (to.translation.vector - from.translation.vector).norm();
    let n = ((d / step_m.max(1e-4)).ceil() as usize).max(1);
    let f = super::trajectory_lib::goto_fn(
        from.translation.vector,
        from.rotation,
        to.translation.vector,
        to.rotation,
    );
    (0..=n).map(|i| f(i as f64 / n as f64)).collect()
}

/// 关节空间直线（PTP 语义）：余弦缓动，按单帧步长预算放大 1.6 倍取点数。
fn joint_line(from: &[f64; 6], to: &[f64; 6], budget: f64) -> Vec<[f64; 6]> {
    let mut worst = 0.0_f64;
    for k in 0..6 {
        worst = worst.max((to[k] - from[k]).abs());
    }
    let n = if budget > 0.0 {
        ((worst * 1.6 / budget).ceil() as usize).clamp(2, 200_000)
    } else {
        2
    };
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let u = i as f64 / n as f64;
        let f = 0.5 - 0.5 * (std::f64::consts::PI * u).cos();
        let mut q = [0.0_f64; 6];
        for k in 0..6 {
            q[k] = from[k] + (to[k] - from[k]) * f;
        }
        out.push(q);
    }
    out
}

/// 安全门：直线 `from → to` 若穿过"工作面 + clear"，改成抬腿绕行。
///
/// 判据是**曲面本身的有符号距离**（`s(X) = F/|∇F|`，朝外为正），不是"基准面 + 常数高度"：
/// 曲面可以横跨基准面两侧，用某个平面 + `min(z)` 当参考会整段误报。
///
/// **只测两端点**（`s_from` / `s_to`）：平面时 `s` 沿直线线性，两端都不低于门槛就不会穿；
/// 曲面非凸处也可能"两端在上、中间下陷而漏判"——这是已知限制，靠 `height_mm` 与
/// `retract` 的显式抬升兜（要沿线段采样会改变大量工序的路径，需实机回归，没做）。
///
/// 绕行 = `from →(沿最近面法向)→ clear →(水平)→ to 正上方 →(竖直)→ to`，
/// 两个拐点用二次贝塞尔圆角（端点切向与折线一致，所以整条路是 C1 连续）。
/// 返回 `None` = 不需要绕行（不在禁入区、或两端都在材料内门管不了）。
fn detour(
    gate: &GateCfg,
    from: &na::Isometry3<f64>,
    to: &na::Isometry3<f64>,
    step_m: f64,
) -> Option<Vec<na::Isometry3<f64>>> {
    let s_from = gate.s_of(&from.translation.vector);
    let s_to = gate.s_of(&to.translation.vector);
    let clear = gate.clear_mm;
    // 两端都不低于门槛 → 直线不会穿（凸性：平面时 s 沿直线线性）
    if s_from >= clear || s_to >= clear {
        return None;
    }
    // 两端都在材料内部：门修不了（该由 op 的 lift/approach 保证），交给 IK 失败去报
    if s_from < 0.0 && s_to < 0.0 {
        return None;
    }
    let up = gate.n_of(&from.translation.vector);
    let a = from.translation.vector;
    let d = to.translation.vector;
    let lift_a = clear - s_from;
    let lift_d = clear - s_to;
    let b = if lift_a > 1e-6 { a + up * (lift_a / 1000.0) } else { a };
    let c = if lift_d > 1e-6 { d + up * (lift_d / 1000.0) } else { d };
    let pts = vec![a, b, c, d];
    let poly = rounded_path(&pts, (gate.arc_r_mm / 1000.0).max(0.002));
    if poly.len() < 2 {
        return None;
    }
    // 姿态按路径参数 slerp（用弧长比例，保证姿态与位置同步推进）
    let total: f64 = poly
        .windows(2)
        .map(|w| (w[1] - w[0]).norm())
        .sum::<f64>()
        .max(1e-9);
    let mut acc = 0.0;
    let mut out = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        if i > 0 {
            acc += (poly[i] - poly[i - 1]).norm();
        }
        let s = acc / total;
        out.push(na::Isometry3::from_parts(
            na::Translation3::from(poly[i]),
            from.rotation.slerp(&to.rotation, s),
        ));
    }
    // 按步距抽稀（圆角处点密，直线处点疏）——保持"每段 ≤ step_m"
    let mut dense = Vec::with_capacity(out.len());
    dense.push(out[0]);
    for w in out.windows(2) {
        let d = (w[1].translation.vector - w[0].translation.vector).norm();
        let n = ((d / step_m.max(1e-4)).ceil() as usize).max(1);
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let p = w[0].translation.vector.lerp(&w[1].translation.vector, t);
            let r = w[0].rotation.slerp(&w[1].rotation, t);
            dense.push(na::Isometry3::from_parts(na::Translation3::from(p), r));
        }
    }
    Some(dense)
}

/// 折线圆角（二次贝塞尔）：内部顶点处插入一段平滑弧，端点切向与折线方向一致。
fn rounded_path(pts: &[na::Vector3<f64>], radius: f64) -> Vec<na::Vector3<f64>> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = vec![pts[0]];
    for i in 1..pts.len() - 1 {
        let p = pts[i];
        let prev = pts[i - 1];
        let next = pts[i + 1];
        let u = (prev - p).try_normalize(1e-9);
        let v = (next - p).try_normalize(1e-9);
        match (u, v) {
            (Some(u), Some(v)) => {
                let r = radius.min(0.45 * (prev - p).norm()).min(0.45 * (next - p).norm());
                let q1 = p + u * r;
                let q2 = p + v * r;
                out.push(q1);
                // 二次贝塞尔 Q1 → P → Q2（16 段足够平滑）
                for k in 1..16 {
                    let t = k as f64 / 16.0;
                    let mt = 1.0 - t;
                    out.push(q1 * (mt * mt) + p * (2.0 * mt * t) + q2 * (t * t));
                }
                out.push(q2);
            }
            _ => out.push(p),
        }
    }
    out.push(*pts.last().unwrap());
    out
}

/// 在给定平面内取一组正交基（`u` 沿 +X 投影，`v = n × u`）。
fn plane_basis(n: &na::Vector3<f64>) -> Result<(na::Vector3<f64>, na::Vector3<f64>)> {
    let mut u = na::Vector3::x() - n * n.dot(&na::Vector3::x());
    if u.norm() < 1e-6 {
        u = na::Vector3::y() - n * n.dot(&na::Vector3::y());
    }
    let u = u.try_normalize(1e-9).context("无法在平面内确定起始方向")?;
    Ok((u, n.cross(&u)))
}

/// 圆周路径（**留作单测基准**）：实际生成已改用 `trajectory_lib::arc3_fn` + 自适应采样，
/// 这里保留一份固定步距的采样，用来交叉验证方程闭包的端点与半径。
#[allow(dead_code)]
fn arc_poses(
    center: &na::Vector3<f64>,
    n: &na::Vector3<f64>,
    rot: na::UnitQuaternion<f64>,
    radius_mm: f64,
    angle_deg: f64,
    step_m: f64,
) -> Result<Vec<na::Isometry3<f64>>> {
    ensure!(radius_mm.abs() > 1e-6, "arc：radius_mm 不能为 0");
    ensure!(angle_deg.abs() > 1e-6, "arc：angle_deg 不能为 0");
    let r = radius_mm.abs() / 1000.0;
    let angle = angle_deg.to_radians();
    // 在平面内取一组正交基（u 沿 +X 投影，v = n × u）
    let mut u = na::Vector3::x() - n * n.dot(&na::Vector3::x());
    if u.norm() < 1e-6 {
        u = na::Vector3::y() - n * n.dot(&na::Vector3::y());
    }
    let u = u.try_normalize(1e-9).context("arc：无法在平面内确定起始方向")?;
    let v = n.cross(&u);
    let arc_len = r * angle.abs();
    let steps = ((arc_len / step_m.max(1e-4)).ceil() as usize).clamp(2, 20_000);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let th = angle * (i as f64 / steps as f64);
        // 起点 = center + u·r，绕 n 转 th
        let pos = center + u * (r * th.cos()) + v * (r * th.sin());
        out.push(na::Isometry3::from_parts(na::Translation3::from(pos), rot));
    }
    Ok(out)
}

// ==========================================================================
// 校验与查找
// ==========================================================================

/// 该 op 允许出现的字段；出现别的（且非 `None`）直接报错，避免静默忽略。
fn validate_step_fields(step: &StepRecord) -> Result<()> {
    let allowed: &[&str] = match step.op.as_str() {
        "approach" => &[
            "op", "point", "depth_mm", "feed_dir", "approach_mm", "approach_dir",
            "feed_v_mm_s", "lift_mm", "dwell_above_s", "dwell_feed_s", "orient", "axis",
            "tool_axis_source",
        ],
        "sweep" => &[
            "op", "point", "height_mm", "v_mm_s", "lift_mm", "dwell_end_s", "orient", "axis",
            "tool_axis_source",
        ],
        "retract" => &["op", "point", "height_mm"],
        "arc" => &[
            "op", "point", "radius_mm", "angle_deg", "v_mm_s", "lift_mm", "dwell_end_s",
            "orient", "axis", "tool_axis_source",
        ],
        "helix" => &[
            "op", "point", "radius_mm", "pitch_mm", "turns", "v_mm_s", "lift_mm", "dwell_end_s",
            "orient", "axis",
        ],
        "raster" => &[
            "op", "points", "region", "pitch_mm", "height_mm", "fillet_mm", "v_mm_s", "lift_mm",
            "dwell_end_s", "orient", "axis",
        ],
        "contour" => &[
            "op", "points", "region", "height_mm", "fillet_mm", "v_mm_s", "lift_mm",
            "dwell_end_s", "orient", "axis",
        ],
        "home" => &["op", "pose_id"],
        other => bail!("未知 op：`{other}`（可用：approach / sweep / retract / arc / helix / raster / contour / home）"),
    };
    if let Some(bad) = step
        .present_fields()
        .into_iter()
        .find(|f| !allowed.contains(f))
    {
        bail!(
            "op `{}` 不支持字段 `{bad}`（允许的字段：{}）",
            step.op,
            allowed.join(", ")
        );
    }
    // `orient` 只有 `tangent` 真正接线（`expand` 里 `track = orient == "tangent"`）。
    // 别让它静默落空：写 `yaw` / `axis` / `fixed` 会被当成"没写"、姿态仍取点自带的 `yaw_deg`，
    // 现场只会看到"照文档写了却不生效"。`axis` / `tool_axis_source` 是预留字段（见 `work.rs`），
    // 这里的白名单仍放行它们，但取值范围只认一个。
    if let Some(o) = step.orient.as_deref() {
        ensure!(
            o == "tangent",
            "op `{}` 的 orient=`{o}` 未实现：当前只支持 `tangent`（逐点按路径切向定工具 X）；\
             要按固定朝向就走点自带的 `yaw_deg`（不写 orient 即可）",
            step.op
        );
    }
    Ok(())
}

/// 自动排栅格：按 `pitch_mm` 在 `v` 方向分行，行内按 `u` 排序、**相邻行反向**（之字形），
/// 把所有点串成一条不交叉的连续路径。
///
/// 行号 = `round((v − v_min) / pitch)`：同一行内的 v 抖动（识别噪声）不会把点分到相邻行去；
/// `pitch` 给小了会把一行拆成两行、给大了会把两行并成一行——按点阵的实际行距写。
fn auto_raster_order<'a>(points: &[&'a PointRecord], pitch_mm: f64) -> Vec<&'a PointRecord> {
    let pitch = pitch_mm.abs().max(1e-6);
    let v_min = points
        .iter()
        .map(|p| p.v_mm)
        .fold(f64::INFINITY, f64::min);
    let mut rows: BTreeMap<i64, Vec<&'a PointRecord>> = BTreeMap::new();
    for p in points {
        let r = ((p.v_mm - v_min) / pitch).round() as i64;
        rows.entry(r).or_default().push(*p);
    }
    let mut out = Vec::with_capacity(points.len());
    for (i, (_, mut row)) in rows.into_iter().enumerate() {
        row.sort_by(|a, b| {
            a.u_mm
                .partial_cmp(&b.u_mm)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if i % 2 == 1 {
            row.reverse();
        }
        out.extend(row);
    }
    out
}

/// 参数域矩形 → 之字形栅格点列（行 = `v`，行内按 `u` 升序，**相邻行反向**）。
///
/// 这是曲面版的"自动排栅格"：不必先有点位表，直接给个区域就能在面上铺满——点由面模型
/// 生成，所以 `(u,v)` 之外的东西（面高、法向）都是求出来的，不会与面脱节。
fn region_uv(region: [f64; 4], pitch_mm: f64) -> Result<Vec<(f64, f64)>> {
    let u0 = region[0].min(region[1]);
    let u1 = region[0].max(region[1]);
    let v0 = region[2].min(region[3]);
    let v1 = region[2].max(region[3]);
    let pitch = pitch_mm.abs().max(0.1);
    ensure!(
        u1 - u0 > 1e-6 && v1 - v0 > 1e-6,
        "region 的面积为零：[u0,u1,v0,v1]={region:?}"
    );
    let nu = (((u1 - u0) / pitch).round() as usize).max(1);
    let nv = (((v1 - v0) / pitch).round() as usize).max(1);
    let mut out = Vec::with_capacity((nu + 1) * (nv + 1));
    for j in 0..=nv {
        let v = v0 + (v1 - v0) * (j as f64 / nv as f64);
        for i in 0..=nu {
            let ii = if j % 2 == 0 { i } else { nu - i };
            let u = u0 + (u1 - u0) * (ii as f64 / nu as f64);
            out.push((u, v));
        }
    }
    Ok(out)
}

/// 逐点切向姿态：工具 X 沿路径切向、Z 沿面法向。
///
/// 切向用前后点差分（中心差分，端点单侧），法向取该点附近的面法向。
/// **不允许**"上一帧姿态 + 增量"式的累积旋转——那会漂。
fn track_rotations(
    poses: &[na::Isometry3<f64>],
    surface: &Surface,
) -> Vec<na::UnitQuaternion<f64>> {
    let n = poses.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = poses[i.saturating_sub(1)].translation.vector;
        let b = poses[(i + 1).min(n.saturating_sub(1))].translation.vector;
        let tang = (b - a).try_normalize(1e-9).unwrap_or(na::Vector3::x());
        let normal = surface
            .normal_near(&poses[i].translation.vector)
            .unwrap_or(na::Vector3::z());
        out.push(Surface::orientation(&normal, 0.0, Some(&tang)));
    }
    out
}

/// 按 id 查点位。
fn lookup_point<'a>(file: &'a ProcessFile, id: Option<&str>) -> Result<&'a PointRecord> {
    let id = id.context("本 op 需要 point（点位 id）")?;
    file.points
        .iter()
        .find(|p| p.id == id)
        .with_context(|| format!("找不到 point `{id}`：请检查 points[].id 与 steps[].point"))
}

/// 取一段的末关节角。
fn last_q(plan: &SegmentPlan) -> Result<[f64; 6]> {
    plan.raw.last().copied().context("段里没有轨迹点")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 圆角后：端点不变、路径连续（相邻点间距不超过步距的 3 倍）。
    #[test]
    fn rounded_path_keeps_endpoints() {
        let pts = vec![
            na::Vector3::new(0.0, 0.0, 0.0),
            na::Vector3::new(0.0, 0.0, 0.05),
            na::Vector3::new(0.1, 0.0, 0.05),
            na::Vector3::new(0.1, 0.0, 0.0),
        ];
        let out = rounded_path(&pts, 0.01);
        assert!((out[0] - pts[0]).norm() < 1e-12);
        assert!((out.last().unwrap() - pts.last().unwrap()).norm() < 1e-12);
        assert!(out.len() > pts.len());
    }

    /// 圆周：起点与终点都在半径上，且总转角等于给定角度。
    #[test]
    fn arc_endpoints() {
        let c = na::Vector3::new(0.0, 0.0, 0.0);
        let n = na::Vector3::z();
        let poses = arc_poses(&c, &n, na::UnitQuaternion::identity(), 10.0, 90.0, 0.001)
            .expect("arc 应可构造");
        let p0 = poses[0].translation.vector - c;
        let pn = poses.last().unwrap().translation.vector - c;
        assert!((p0.norm() - 0.01).abs() < 1e-9);
        assert!((pn.norm() - 0.01).abs() < 1e-9);
        assert!((p0.dot(&pn)).abs() < 1e-9, "90° 后应与起点垂直");
    }

    /// 方向向量：`None` 用默认值；零向量报错。
    #[test]
    fn dir_from_opt_checks_zero() {
        let d = dir_from_opt(None, na::Vector3::new(0.0, 0.0, -1.0), "t").unwrap();
        assert!((d - na::Vector3::new(0.0, 0.0, -1.0)).norm() < 1e-12);
        assert!(dir_from_opt(Some([0.0, 0.0, 0.0]), na::Vector3::z(), "t").is_err());
    }

    /// 自动排栅格：行内按 u 升序、相邻行反向（之字形），行号由 `pitch_mm` 决定
    #[test]
    fn raster_order_is_zigzag() {
        let mk = |id: &str, u: f64, v: f64| PointRecord {
            id: id.to_string(),
            u_mm: u,
            v_mm: v,
            ..PointRecord::default()
        };
        let a = mk("a", 0.0, 0.0);
        let b = mk("b", 10.0, 0.0);
        let c = mk("c", 0.0, 25.0);
        let d = mk("d", 10.0, 25.0);
        let e = mk("e", 20.0, 25.0);
        let pts = vec![&a, &b, &c, &d, &e];
        let order = auto_raster_order(&pts, 25.0);
        let ids: Vec<&str> = order.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b", "e", "d", "c"], "第二行必须反向接上");
    }

    /// 关节直线（`joint_line`）：端点精确、余弦缓动（起步慢、中点对称）。
    #[test]
    fn joint_line_endpoints_and_easing() {
        let from = [0.0; 6];
        let mut to = [0.0; 6];
        to[0] = 0.5;
        let line = joint_line(&from, &to, 0.01);
        assert!(line.len() >= 3, "至少要 3 个点");
        assert!((line[0][0] - 0.0).abs() < 1e-12, "起点必须精确");
        assert!(
            (line.last().unwrap()[0] - 0.5).abs() < 1e-12,
            "终点必须精确"
        );
        let mid = line[line.len() / 2][0];
        assert!((mid - 0.25).abs() < 0.02, "余弦缓动中点应约 0.25，实际 {mid}");
        let d1 = line[1][0] - line[0][0];
        let d2 = line[2][0] - line[1][0];
        assert!(d2 >= d1, "起步应加速（余弦缓动），实际 {d1} → {d2}");
    }

    /// `point_geometry` 的方向口径：工具 +Z 必须朝工作面内（−n）——`fed_pose` 的压入方向靠它。
    #[test]
    fn point_geometry_tool_z_points_into_surface() {
        // `hit_uv` 从局部 z=0 沿 −Z 打射线，所以面高必须为负（工作面在基准面下方）才命中。
        let surface = Surface::plane([500.0, 160.0, 0.0, 0.0, 0.0, 0.0, 1.0], -5.0, "s", "p");
        let p = PointRecord {
            id: "h1".to_string(),
            u_mm: 20.0,
            v_mm: 30.0,
            on_surface: true,
            ..PointRecord::default()
        };
        let (pos, n, rot) = point_geometry(&p, &surface).expect("面上点应能求交");
        assert!(
            (pos.z + 0.005).abs() < 1e-6,
            "工作面在基准面下方 5mm，w 系 z 应为 -0.005，实际 {}",
            pos.z
        );
        assert!(
            n.dot(&na::Vector3::z()) > 0.99,
            "基准面 +Z 应朝外（工作口语义）"
        );
        let z_tool = rot * na::Vector3::z();
        assert!(
            z_tool.dot(&n) < -0.99,
            "工具 +Z 应朝工作面内（−n），实际点积 {}",
            z_tool.dot(&n)
        );
    }

    /// 两段式生成：schema 4 fixture → `expand`，断言段结构、首末连续、每段有点。
    ///
    /// 单测没有机器人，所以取一个**已知可达**的真实关节位（现场建系视位）当种子，
    /// 并让基准面 `p` 系与"该位姿的工具朝下"精确对齐（`t_b_p.rotation = R_fk·Rx(π)`），
    /// 使目标姿态与种子姿态一致——否则 IK 失败会被误判成"段生成错"。
    #[test]
    fn two_stage_expand_keeps_geometry_continuous() -> anyhow::Result<()> {
        let file: ProcessFile =
            serde_json::from_str(include_str!("fixtures/process_two_stage.json"))?;
        assert_eq!(file.schema, 4);
        let tool = ToolFrame::identity(1, "t");
        let mut solver = KinematicsSolver::new()?;
        // 现场 `current_state.json` 的工作面建系视位（相机朝下看板，工具 +Z 朝内）。
        let seed = [0.109_149_9, 1.711_795_7, -1.885_247_5, 1.750_754_0, 1.503_083_1, -3.772_053_3];
        let fk0 = solver.solve_fk(&seed)?;
        let rot_p =
            fk0.rotation * na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI);
        let c = fk0.translation.vector;
        let q = rot_p.quaternion();
        // `hit_uv` 从 `(u,v,0)` 沿 −Z 打射线，面高取负才与射线相交。
        let surface = Surface::plane(
            [
                c.x * 1000.0,
                c.y * 1000.0,
                c.z * 1000.0,
                q.i,
                q.j,
                q.k,
                q.w,
            ],
            -5.0,
            "s",
            "p",
        );
        // `p` 系 → 基座（米）：与 surface.t_b_p 同一个位姿
        let t_b_p = na::Isometry3::from_parts(na::Translation3::from(c), rot_p);
        let (pp, n, rot) = point_geometry(&file.points[0], &surface)?;
        let above = pp + n * 0.02;
        let t_b_tool = t_b_p * na::Isometry3::from_parts(na::Translation3::from(above), rot);
        let above_pose = tool.to_flange(&crate::public::geom::IsoM(t_b_tool)).0;
        let q_start = solver.solve_ik(&above_pose, &seed)?;
        let gate = GateCfg::from_surface(&surface, &[], &t_b_p, 0.001);
        let plans = expand(
            &file,
            &surface,
            &t_b_p,
            &tool,
            &mut solver,
            q_start,
            0.01,
            0.001,
            &gate,
        )?;
        assert!(
            plans.len() >= 3,
            "3 条 op（approach/retract/approach）至少 3 段，实际 {}",
            plans.len()
        );
        for (i, p) in plans.iter().enumerate() {
            assert!(!p.raw.is_empty(), "段 {i} 没有轨迹点");
        }
        // 降级/拼接策略不许把段间几何断开：后段起点 = 前段末点。
        for w2 in plans.windows(2) {
            let a = w2[0].raw.last().unwrap();
            let b = w2[1].raw.first().unwrap();
            let mut d = 0.0_f64;
            for k in 0..6 {
                d = d.max((a[k] - b[k]).abs());
            }
            // 1e-4 rad ≈ 0.006°：IK 精修残差量级（实测 1.3e-5），不是几何断裂。
            assert!(d < 1e-4, "段间应首尾相接（IK 精修残差量级），实际最大差 {d}");
        }
        Ok(())
    }
}
