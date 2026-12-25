//! 段定稿：原始 IK 点 → 一个可写出的段。
//!
//! 这是**手工规划与工序生成共用**的后处理，原先住在 `interactive.rs`（交互流程）里，
//! 让 `segment.rs`（段描述层）反向依赖交互层。抽出来之后依赖方向是单向的：
//! `interactive → finalize`、`segment → finalize`，两者互不依赖。
//!
//! 处理顺序（详见 [`finalize`] 的文档）：RDP 抽稀 → 时间律重采样 → 可选低通滤波
//! → 速度/加速度/步长校验 → 设计曲线偏差 → 段级 automode → 接缝下标换算。
//!
//! 抽稀、滤波、时间律的参数一律经 [`FinalizeCfg::from_config`] 从 `config.planning` 取——
//! 别在调用侧另抄一份默认值，否则手工段与工序段的后处理会漂。

use nalgebra as na;

use super::{
    KinematicsSolver, SeamRecord, SegmentOut, TimeLaw, attach_automode, build_keys, build_points,
    check_step_budget, check_step_velocity, dynamic_safe_rdp_cartesian,
    global_velocity_smooth_resample, low_pass_filter, pose_curve_error, report_step_accel,
};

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
/// 处理顺序：RDP 抽稀（出 `keys`）→ 时间律（[`TimeLaw`] 的全局速度重采样）
/// → 非拼接产物做低通滤波并把首末点回填成原始点
/// → 速度 / 加速度 / 单步预算校验 → 设计曲线偏差统计 → 段级 automode
/// → 接缝下标按点数比例换算成 `points` 帧号。任一步校验失败即 `Err`（拒绝写出）。
/// `skip_filter=true` 是**拼接产物专用**：
/// 接缝已经用关节空间圆角处理过，再叠一次滑动平均会二次削角、把接缝磨得比设计的更平。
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
    // （与 `points[last].t + dt` 一致）。
    let (mut final_traj, duration) = global_velocity_smooth_resample(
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
    );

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
