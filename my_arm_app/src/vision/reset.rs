//! 目标复位（附录 E §5.3）：每轮重新观测、每轮只走一步的闭环，把法兰从当前位置拉回
//! 相对目标的参考位姿 `T_f_p^ref`（= `poses[n].rel_pose`）。调用方是顶菜单 `r <n>`
//! （`vision::reset_menu`）；本模块只管闭环本身，观测 / 运动 / 读关节都靠回调注入。
//!
//! # 为什么要"分段 + 重检测"，不能一次算齐
//! 一次 PTP 需要一次算准"目标会在哪、法兰该怎么走"。但 PnP 的绝对误差在 1mm 量级，
//! 而 A5 的重复定位精度是 0.02mm——用视觉开环走一次，误差就是 PnP 的误差，白白浪费机械臂。
//! 分段的目的是让**最后一小步**只依赖视觉的相对精度：每走一步重新检测，
//! 误差被压到"当前这帧的 PnP 噪声"水平，而不是"整程累积"。
//!
//! # 符号与误差方向
//! 记号：`b` 基座、`f` 法兰、`ci` 相机（内参系）、`p` 标定板 = 工作基准平面。
//! `E = (T_f_p^ref)⁻¹ · T_f_p` 是法兰系下的残差。因为目标固定、法兰动 `Δ`（自身系）时
//! `T_f'_p = Δ⁻¹ · T_f_p`，要让 `T_f'_p = T_f_p^ref`，就得 `Δ = E`，即
//! `T_b_f' = T_b_f · E`。

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use nalgebra as na;

use super::policy::joint_margin;
use super::{Iso, clamp_delta, iso_from_trans_rotvec, iso_to_trans_rotvec, pos_err_mm, rot_err_deg};
use crate::planning::KinematicsSolver;

/// 复位参数。
///
/// 全部字段由 `config.json` 的 `vision.reset` 段注入（`From<&VisionResetConfig>`）；
/// 本结构另有一份与 `VisionResetConfig::default()` 逐项一致的 `Default`，供单测与
/// 没有配置的离线调用使用。字段的取值依据写在 `config.rs` 的 `VisionResetConfig` 里，
/// 这里只说明闭环怎么用它们。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResetParams {
    /// 最多几轮闭环（一轮 = 取一次观测 + 走一步）。用完仍未进容差就返回 `ok = false`。
    pub max_iters: usize,
    /// 到位判据：位置残差（mm）。这个数是**视觉观测重复性**，不是精度指标——
    /// 比它小的残差在视觉上分辨不出来，再走只会来回晃。
    pub pos_tol_mm: f64,
    /// 到位判据：姿态残差（deg）。与 [`Self::pos_tol_mm`] 同时满足才算到位。
    pub rot_tol_deg: f64,
    /// 单步限幅（mm）：残差大于它时本轮只走一个步长，小于它则一步到位。
    pub step_max_mm: f64,
    /// 单步限幅（deg），同上。
    pub step_max_deg: f64,
    /// [`plan_steps`] 一次展开的段数上限；闭环主循环不用它（闭环每轮只走一步）。
    pub max_steps: usize,
    /// 每步运动后睡眠这么久等相机画面稳定（ms）。
    pub settle_ms: u64,
    /// 停滞检测：连续几轮没把残差压到新低就提前退出（0 = 关闭）。
    /// 停在原地来回晃比继续走更接近"到位"，所以停滞按未到位但不再改善处理。
    pub stall_rounds: usize,
    /// 停滞检测里"实质性下降"的容差（mm）：本轮残差要比历史最好值低这么多才算有进展。
    pub stall_eps_mm: f64,
    /// 安全阀：每段目标法兰 z 不得低于「当前 z − 它」（mm）。
    pub z_fall_max_mm: f64,
    /// 安全阀：单段关节增量上限（rad）。
    pub max_joint_step_rad: f64,
    /// 安全阀：关节限位裕度下限（rad），小于它视为贴着限位、不执行。
    pub joint_margin_min_rad: f64,
    /// 识别不到目标时沿相机 −Z 后退的步长，单位是 [`Self::step_max_mm`] 的倍数。
    pub search_back_scale: f64,
    /// 最多连续后退搜索几次；用完仍识别不到就回复位初始位置并报错退出。
    pub search_back_max: usize,
}

impl Default for ResetParams {
    fn default() -> Self {
        Self {
            // 与 `VisionResetConfig::default()` 逐项一致（改了要同步，单测会校验）
            max_iters: 30,
            // 8.0：现场 29 轮复位日志里稳定段残差 1.8~17mm、姿态 0.15~2.42°，判据比观测重复性
            // （±5mm 量级）还严就永远进不了容差、只能靠停滞检测退出。8mm/3° 是"不再明显改善"。
            pos_tol_mm: 2.0,
            rot_tol_deg: 1.0,
            // 20.0：复位 80mm 时分 2 段、每段 40mm 时，第二段 IK 从种子解往 40mm 外的目标偏了
            // 22.7mm。20mm/段更容易收敛——段数变多，但每段都落在种子解附近。
            step_max_mm: 20.0,
            step_max_deg: 8.0,
            max_steps: 6,
            settle_ms: 200,
            // 连续 5 轮没有 ≥0.5mm 的实质下降才判停滞
            stall_rounds: 5,
            stall_eps_mm: 0.5,
            z_fall_max_mm: 200.0,
            max_joint_step_rad: 0.35,
            joint_margin_min_rad: 0.05,
            // 目标丢失时：每次后退 1.5×步长（20mm → 30mm），最多 3 次
            search_back_scale: 1.5,
            search_back_max: 3,
        }
    }
}

impl From<&crate::config::VisionResetConfig> for ResetParams {
    fn from(c: &crate::config::VisionResetConfig) -> Self {
        Self {
            max_iters: c.max_iters.max(1),
            pos_tol_mm: c.pos_tol_mm,
            rot_tol_deg: c.rot_tol_deg,
            step_max_mm: c.step_max_mm,
            step_max_deg: c.step_max_deg,
            max_steps: c.max_steps.max(1),
            settle_ms: c.settle_ms,
            stall_rounds: c.stall_rounds,
            stall_eps_mm: c.stall_eps_mm,
            z_fall_max_mm: c.z_fall_max_mm,
            max_joint_step_rad: c.max_joint_step_rad,
            joint_margin_min_rad: c.joint_margin_min_rad,
            search_back_scale: c.search_back_scale,
            search_back_max: c.search_back_max,
        }
    }
}

/// 一次复位的结果。
///
/// 三种收尾要分开看：`ok` = 进容差；`stalled` = 停滞提前退出（此时 `ok` 为 false）；
/// 两者皆 false = 轮数耗尽。`iters` 是实际走过的闭环轮数（1 基），`history` 是每轮
/// 观测到的残差 `(mm, deg)`，用来回看收敛过程。
#[derive(Debug, Clone)]
pub struct ResetReport {
    pub iters: usize,
    pub pos_err_mm: f64,
    pub rot_err_deg: f64,
    pub ok: bool,
    /// 每轮结束时的误差，便于看收敛过程
    pub history: Vec<(f64, f64)>,
    /// 是否因**停滞检测**提前退出（而不是进容差 / 轮数耗尽）。
    /// 为 true 时 `iters` 是实际停止的那一轮，上层打印要区分。
    pub stalled: bool,
}

/// 观测回调：返回 `(当前关节, 当前 T_f_p)`，`None` = 这一帧没检测到。
pub type ObserveFn<'a> = dyn FnMut() -> Result<Option<([f64; 6], Iso)>> + 'a;
/// 运动回调：给定关节序列（分段），依次执行。
pub type MoveFn<'a> = dyn FnMut(&[[f64; 6]]) -> Result<()> + 'a;
/// 读当前关节角。
///
/// 与 [`ObserveFn`] 分开是因为"目标丢失"时恰恰拿不到观测（`ObserveFn` 返回 `None`），
/// 但后退搜索仍然要知道"法兰现在在哪"才能算出该退到哪。
pub type ReadQFn<'a> = dyn FnMut() -> Result<[f64; 6]> + 'a;

/// "目标丢失时后退搜索"的单步增量（法兰系）。
///
/// # 方向：相机 Z 轴**负方向**
///
/// `T_f_ci` 的旋转第三列就是相机光轴在法兰系下的方向（相机固连在法兰上，所以它同时也是
/// `poses` 里那个**存储位姿**的相机光轴方向）。相机 `+Z` 朝目标，`−Z` 是"往后退"：
/// 后退让相机与目标拉开距离，视野按距离线性变大，用来把走出取景框的目标重新框回来。
///
/// # 步长：`search_back_scale × step_max_mm`
///
/// 需求给的 1.5 倍步长（默认 1.5 × 20mm = 30mm）。比例放大是为了"一次搜索动作就明显扩大视野"，
/// 但又小于闭环单步，避免后退过多导致后续几轮要重新走回来。
pub fn search_back_step(f_c: &Iso, params: &ResetParams) -> Iso {
    let z_cam = f_c.rotation * na::Vector3::<f64>::z();
    let d = params.search_back_scale * params.step_max_mm;
    iso_from_trans_rotvec(
        [-z_cam.x * d, -z_cam.y * d, -z_cam.z * d],
        [0.0, 0.0, 0.0],
    )
}

/// 闭环复位主循环。
/// `f_c` 是 `T_f_ci`（手眼）。`observe` 每轮开头调一次拿最新观测，`move` 拿到关节分段序列去执行。
/// `read_q` 只在**目标丢失、后退搜索**时用（此时 `observe` 返回 `None`，拿不到关节角）。
///
/// # 为什么每轮都要重新观测
/// 上一轮"走到哪了"只能从视觉知道：机械臂自己的编码器知道法兰在哪，但目标在哪只有相机知道。
/// 想算 `T_f_p`，必须两者都有。所以每轮开头先要一次新观测，**不接受陈旧观测**
/// （超过 `settle_ms` 的观测直接当没有，让调用方去等）。
///
/// # 目标丢失时怎么处理
/// 丢目标不等于失败，先退一步把目标重新框回视野：
///     1. 以 `search_back_scale × step_max_mm` 为步长，沿**相机 Z 轴负方向**（远离目标、视野变大）后退一步（同样过三道安全阀），再重新检测；  
///     2. 最多**连续** `search_back_max` 次；
///     3. 用完仍识别不到 → 先回复位初始位置，再报错退出（错误信息含"没有可用的视觉观测"，上层 `r <n>` 对它的专门提示依赖这句话）； 
///     4. **一旦重新识别到目标，计数清零**——上限管的是"连续丢目标"，不是"整段复位累计"；下次再丢时重新从 1 数起。
/// 后退搜索**不消耗**闭环轮数（`iter` 只在真正闭环的一轮结束时 +1），否则"先找目标"会把 30 轮的收敛预算吃掉。
///
/// # 结构
/// 本函数只做编排：每轮按 `取观测 → 残差与判据 → 落位（夹步长 / IK / 安全阀）→ 执行` 走一趟，
/// 各阶段拆成下面的私有 `fn`，跨阶段要留的量放在 `ResetCtx` 里。阶段顺序、数值与日志文案
/// 与拆分前逐句一致。
pub fn reset_to(
    solver: &mut KinematicsSolver,
    f_c: &Iso,
    f_p_ref: &Iso,
    params: &ResetParams,
    observe: &mut ObserveFn<'_>,
    read_q: &mut ReadQFn<'_>,
    move_q: &mut MoveFn<'_>,
) -> Result<ResetReport> {
    // 前置检查（dry_run 开关、复位初始位置、各计数器）在 `ResetCtx::new` 里
    let mut ctx = ResetCtx::new(params, read_q)?;

    // 每轮只走一个步长（≤20mm），误差小于步长后**一步到位**：一轮走多段时，大误差走不完
    // 又要重新检测，等于白消耗轮数（实测 110mm 这样要走 6 轮）。
    // 用 `while` 而不是 `for`：后退搜索要 `continue` 且**不递增** `iter`；轮数上限由
    // `vision.reset.max_iters` 给。
    while ctx.iter < ctx.params.max_iters {
        // 1) 拿最新观测；目标不在视野就走后退搜索（不占闭环轮数）
        let Some((q_cur, f_p_cur)) = take_observation(observe, ctx.iter + 1)? else {
            if let Some(report) = retreat_search(&mut ctx, solver, f_c, read_q, move_q)? {
                return Ok(report);
            }
            continue;
        };

        // 重新识别到目标 → 搜索计数清零（上限管的是"连续丢目标"，不是整段累计）
        clear_search_count(&mut ctx);

        // 2) 算增量（法兰系）并记进 history；再判"到位 / 停滞"
        let (delta, d_mm, d_deg) = round_delta(&mut ctx, f_p_cur, f_p_ref);
        if let Some(report) = finish_if_settled(&mut ctx, d_mm, d_deg) {
            return Ok(report);
        }

        // 3) 落位：夹步长 → IK → 关节裕度。dry-run 只算不动，这条路直接结束。
        let Some(plan) = plan_reset_step(&ctx, solver, &q_cur, &delta, d_mm, d_deg)? else {
            let iters = ctx.iter + 1;
            return Ok(dry_report(&mut ctx, iters, d_mm, d_deg));
        };

        // 4) 执行前安全闸 → 执行 → 等视觉稳定；轮数在这一轮真正走完时才 +1
        check_step_safe(&ctx, solver, &plan.q_steps, &plan.t_bf_cur, &q_cur)?;
        execute_step(&mut ctx, move_q, &plan.q_steps)?;
    }

    // 用完轮数还没收敛：返回最后一轮的误差（判据在 `exhausted_report` 里）
    Ok(exhausted_report(&mut ctx))
}

// ==========================================================================
// 闭环复位的各阶段（`reset_to` 只做编排，实现在这里）
// ==========================================================================

/// 闭环复位跨阶段保留的中间量：原先散在 `reset_to` 作用域里的局部量。
///
/// 拆分后每个阶段函数只读写这一份状态，阶段顺序、数值与日志文案都与拆分前逐句一致。
struct ResetCtx<'a> {
    params: &'a ResetParams,
    /// `vision.reset.dry_run`：为真时只算不执行
    dry: bool,
    /// 已经走完的闭环轮数（0 基；打印与报告里用 `iter + 1`）
    iter: usize,
    /// 每轮的残差 `(mm, deg)`，进 `ResetReport.history`
    history: Vec<(f64, f64)>,
    /// 最后一轮的残差（在这一轮动作**之前**算出来的），轮数耗尽时填进报告
    last: (f64, f64),
    /// 停滞检测：历史最好的平移残差
    best_mm: f64,
    /// 停滞检测：连续没把 `best_mm` 压低的轮数
    no_gain_rounds: usize,
    /// 连续丢目标的次数（重新识别到目标即清零；不占 `iter`）
    searches: usize,
    /// 复位初始位置（进入复位时的关节角）
    q_start: [f64; 6],
}

/// 一轮真正要下发的那一段（当前实现恒为单段）：关节序列 + 它出发时的法兰位姿。
///
/// `t_bf_cur` 是安全阀的基准（z 下限按它算），必须与 `q_steps` 同源。
struct StepPlan {
    q_steps: Vec<[f64; 6]>,
    t_bf_cur: Iso,
}

impl<'a> ResetCtx<'a> {
    /// 前置检查：读 `vision.reset.dry_run`、记录复位初始位置、初始化各计数器。
    fn new(params: &'a ResetParams, read_q: &mut ReadQFn<'_>) -> Result<Self> {
        // 安全闸：`vision.reset.dry_run` 为真时**只算不执行**，解出目标关节就带着报告返回。
        // 撞机事故（2026-11-09 23:42）后加的：当时 `delta` 算成 18486mm、段序列把 J2/J3 往下带，
        // `move_q` 直接执行撞到桌面。凡是"数据明显不对"的排查都先开干跑。
        let dry = crate::config::config().vision.reset.dry_run;
        // 记录**复位初始位置**（进入复位时的关节角）。
        // 后退搜索用尽仍找不到目标时，机械臂必须先退回这里再报错退出——
        // 否则它会停在"后退了 N×30mm"的地方，现场看不出发生了什么，下一次复位还得先挪回来。
        let q_start = read_q().context("记录复位初始位置：读取当前关节角失败")?;
        Ok(Self {
            params,
            dry,
            iter: 0,
            history: Vec::new(),
            // 停滞检测：记"历史最好残差"和"连续没打破它的轮数"。
            // 现场日志（29 轮）里第 8 轮就到 1.82mm，之后 22 轮在 0.8~17.2mm 随机游走，再也没回到新低
            // ——那不是"还在收敛"，是撞上了视觉噪声地板。继续走只会让机械臂在目标附近来回晃。
            best_mm: f64::INFINITY,
            no_gain_rounds: 0,
            searches: 0,
            last: (f64::INFINITY, f64::INFINITY),
            q_start,
        })
    }
}

/// 取帧与检测：取一帧合格观测。`Ok(None)` = 这一帧没检测到目标（调用方走后退搜索）。
fn take_observation(
    observe: &mut ObserveFn<'_>,
    iter_1based: usize,
) -> Result<Option<([f64; 6], Iso)>> {
    observe().with_context(|| format!("第 {iter_1based} 轮取观测失败"))
}

/// 重新识别到目标 → 清零后退搜索计数（带一行打印）。
///
/// 上限管的是"连续丢目标"：反复"丢—找到—再丢"时若共用一个计数器，只要累计退满
/// `search_back_max` 次，下一次丢目标就直接判失败并回位，预算全浪费在第一次搜索上。
fn clear_search_count(ctx: &mut ResetCtx<'_>) {
    if ctx.searches > 0 {
        println!(
            "[搜索] 已重新识别到目标（本次后退 {} 次），搜索计数清零；再次丢失时重新从 1 数",
            ctx.searches
        );
        ctx.searches = 0;
    }
}

/// 算本轮残差（**法兰系**）：`delta = T_f_p_cur · T_f_p_ref⁻¹`（同一点在两个法兰位姿之比）。
///
/// 每轮都打印 `f_p_cur` / `f_p_ref` 与 `delta`：现场排查"观测 dt 与残差对不上"时，
/// 要靠这三者看 `delta` 的平移究竟是哪一步被放大的。残差同时记进 `history` 与 `last`。
fn round_delta(ctx: &mut ResetCtx<'_>, f_p_cur: Iso, f_p_ref: &Iso) -> (Iso, f64, f64) {
    let delta = f_p_cur * f_p_ref.inverse();
    let d_mm = delta.translation.vector.norm();
    let d_deg = delta.rotation.angle().to_degrees();
    println!(
        "[增量] 当前 T=[{:.1},{:.1},{:.1}]mm  目标 T=[{:.1},{:.1},{:.1}]mm",
        f_p_cur.translation.x, f_p_cur.translation.y, f_p_cur.translation.z,
        f_p_ref.translation.x, f_p_ref.translation.y, f_p_ref.translation.z
    );
    println!(
        "       △T=[{:.2},{:.2},{:.2}]mm |△T|={:.2}mm △角度={:.2}°",
        delta.translation.x,
        delta.translation.y,
        delta.translation.z,
        d_mm,
        d_deg
    );
    ctx.history.push((d_mm, d_deg));
    ctx.last = (d_mm, d_deg);
    (delta, d_mm, d_deg)
}

/// 落位判据：先进容差、再看停滞。命中就返回收尾报告（调用方直接 `return Ok(report)`），
/// `None` = 需要再走一步。
///
/// 停滞检测放在"进容差"之后：只看平移——姿态实测本来就能到 0.15~2.4°，噪声主要吃在平移上。
fn finish_if_settled(ctx: &mut ResetCtx<'_>, d_mm: f64, d_deg: f64) -> Option<ResetReport> {
    let params = *ctx.params;
    if d_mm <= params.pos_tol_mm && d_deg <= params.rot_tol_deg {
        println!(
            "[复位] 已进入容差（<{:.1}mm / <{:.1}°）",
            params.pos_tol_mm, params.rot_tol_deg
        );
        return Some(ResetReport {
            // `iters` 是 1 基：首轮就进容差时打印"完成 1 轮"，不是 0 轮
            iters: ctx.iter + 1,
            pos_err_mm: d_mm,
            rot_err_deg: d_deg,
            ok: true,
            history: std::mem::take(&mut ctx.history),
            stalled: false,
        });
    }
    if params.stall_rounds > 0 {
        if d_mm < ctx.best_mm - params.stall_eps_mm {
            ctx.best_mm = d_mm;
            ctx.no_gain_rounds = 0;
        } else {
            ctx.no_gain_rounds += 1;
            if ctx.no_gain_rounds >= params.stall_rounds {
                println!(
                    "[复位] 停滞：连续 {} 轮没把残差压到新低（最好 {:.2}mm，本轮 {:.2}mm / {:.2}°），提前退出。\n\
                     说明视觉观测已到噪声地板（现场实测 ±5mm 量级），继续走只会在目标附近来回晃。\n\
                     要放宽只能改 vision.reset.pos_tol_mm，但不要低于观测重复性；深度数据仍保留在帧里，后续可用于绝对选支。",
                    ctx.no_gain_rounds, ctx.best_mm, d_mm, d_deg
                );
                return Some(ResetReport {
                    iters: ctx.iter + 1,
                    pos_err_mm: d_mm,
                    rot_err_deg: d_deg,
                    ok: false,
                    history: std::mem::take(&mut ctx.history),
                    stalled: true,
                });
            }
        }
    }
    None
}

/// 落位：夹单步限幅 → 打印本轮计划 → FK → IK → 关节裕度。
///
/// `solve_ik` 要的是**法兰在基座系**的位姿，不是"目标相对法兰"，所以先用 FK 拿 `T_b_f_cur`、
/// 再 `T_b_f_cur · piece` 交给 IK；直接喂 `T_f_p` 序列会让 IK 解到几十万 mm 外。
/// `Ok(None)` = dry-run（只算不动，报告由调用方用 `dry_report` 造）。
fn plan_reset_step(
    ctx: &ResetCtx<'_>,
    solver: &mut KinematicsSolver,
    q_cur: &[f64; 6],
    delta: &Iso,
    d_mm: f64,
    d_deg: f64,
) -> Result<Option<StepPlan>> {
    let params = *ctx.params;
    // 一次只走一个步长（≤20mm）；残差已经小于步长时才一步到位。
    let one_step_away = d_mm > params.step_max_mm || d_deg > params.step_max_deg;
    let capped = if one_step_away {
        clamp_delta(delta, params.step_max_mm, params.step_max_deg)
    } else {
        *delta
    };
    let (bt, brv) = iso_to_trans_rotvec(&capped);
    println!(
        "\n[复位] 第 {} 轮：残差 {:.2}mm / {:.2}°，{}",
        ctx.iter + 1,
        d_mm,
        d_deg,
        if one_step_away {
            format!("走一个步长 {:.0}mm", params.step_max_mm)
        } else {
            "误差小于步长 → 一步到位".to_string()
        }
    );

    let fk = solver.solve_fk(q_cur)?;
    let t_bf_cur = crate::vision::iso_from_fk(&fk.translation.vector, fk.rotation);
    let piece = iso_from_trans_rotvec([bt[0], bt[1], bt[2]], [brv[0], brv[1], brv[2]]);
    let target_mm = t_bf_cur * piece;
    // `solve_ik` 吃**米**，`t_bf_cur` 是 mm。
    let target_m = na::Isometry3::from_parts(
        na::Translation3::from(target_mm.translation.vector * 0.001),
        target_mm.rotation,
    );
    let q = solver
        .solve_ik(&target_m, q_cur)
        .with_context(|| format!("复位第 {} 轮 IK 失败", ctx.iter + 1))?;
    let q_steps = vec![q];
    // 关节裕度检查（接近限位就别走了）；下限由 `vision.reset.joint_margin_min_rad` 给。
    let m = joint_margin(&q);
    ensure!(
        m > params.joint_margin_min_rad,
        "复位目标会让关节接近限位（最小裕度 {:.3} rad，下限 {:.3}），已中止",
        m,
        params.joint_margin_min_rad
    );
    if ctx.dry {
        println!(
            "[复位][DRY] 不执行：{} 段，目标末段关节={:?}",
            q_steps.len(),
            q_steps.last()
        );
        return Ok(None);
    }
    Ok(Some(StepPlan { q_steps, t_bf_cur }))
}

/// 执行前安全闸，逐段都查：
/// 1) 每段目标法兰 z 不得低于「当前 z − `z_fall_max_mm`」；
/// 2) 每段关节增量 ≤ `max_joint_step_rad`（clamp 后仍要复核，IK 可能偏离）；
/// 3) 关节限位。三个阈值都在 `vision.reset` 配置里（各自字段见 `config.rs`）。
///
/// 主闸是第 1 条——事故那次的危险下降（第 6 段 z=96 < 134）就是靠 z 检查拦住的；
/// 关节增量只是辅助（20° 单段、低速 PTP 不构成危险）。
fn check_step_safe(
    ctx: &ResetCtx<'_>,
    solver: &mut KinematicsSolver,
    q_steps: &[[f64; 6]],
    t_bf_cur: &Iso,
    q_cur: &[f64; 6],
) -> Result<()> {
    let params = *ctx.params;
    let z_cur_mm = t_bf_cur.translation.z;
    let z_floor_mm = z_cur_mm - params.z_fall_max_mm;
    let mut prev_q = *q_cur;
    for (k, q) in q_steps.iter().enumerate() {
        let fk_k = solver.solve_fk(q)?;
        let z_k = fk_k.translation.z * 1000.0;
        ensure!(
            z_k >= z_floor_mm,
            "复位第 {} 段目标 z={:.1}mm 低于安全下限 {:.1}mm（当前 {:.1}mm，下降超过 {:.0}cm）——已中止；\
             先把配置 `vision.reset.dry_run` 设为 true 复核 delta 是不是又翻支了",
            k + 1,
            z_k,
            z_floor_mm,
            z_cur_mm,
            params.z_fall_max_mm / 10.0
        );
        let mut max_dq = 0.0f64;
        for j in 0..6 {
            max_dq = max_dq.max((q[j] - prev_q[j]).abs());
        }
        // 20°（0.35 rad）而不是更严的 15°：77mm 的正常复位出现过 15.4° 的单段增量。
        ensure!(
            max_dq <= params.max_joint_step_rad,
            "复位第 {} 段单段关节增量 {:.2}° 超过 {:.1}°——已中止",
            k + 1,
            max_dq.to_degrees(),
            params.max_joint_step_rad.to_degrees()
        );
        for j in 0..6 {
            ensure!(
                q[j] >= crate::config::A5_JOINT_MIN[j]
                    && q[j] <= crate::config::A5_JOINT_MAX[j],
                "复位第 {} 段 J{}={:.2}° 超关节限位——已中止",
                k + 1,
                j + 1,
                q[j].to_degrees()
            );
        }
        prev_q = *q;
    }
    Ok(())
}

/// 执行这一段并等视觉重新稳定；闭环轮数在**这一轮真正走完**时才 +1
/// （后退搜索用 `continue` 跳过这里，不占收敛预算）。
fn execute_step(
    ctx: &mut ResetCtx<'_>,
    move_q: &mut MoveFn<'_>,
    q_steps: &[[f64; 6]],
) -> Result<()> {
    move_q(q_steps).context("复位运动执行失败")?;
    if ctx.params.settle_ms > 0 {
        std::thread::sleep(Duration::from_millis(ctx.params.settle_ms));
    }
    ctx.iter += 1;
    Ok(())
}

/// 退避与走位：目标不在视野时沿**相机 Z 轴负方向**退一步，把目标重新框回视野再重新取观测。
///
/// - `Ok(None)` = 已经退完一步，调用方回到循环开头（不消耗闭环轮数）；
/// - `Ok(Some(report))` = 只在 dry-run 下出现（只算不动）；
/// - `Err` = 连续搜索用尽（已尝试回到复位初始位置）或 IK / 安全阀 / 执行失败。
fn retreat_search(
    ctx: &mut ResetCtx<'_>,
    solver: &mut KinematicsSolver,
    f_c: &Iso,
    read_q: &mut ReadQFn<'_>,
    move_q: &mut MoveFn<'_>,
) -> Result<Option<ResetReport>> {
    let params = *ctx.params;
    let back_mm = params.search_back_scale * params.step_max_mm;
    if ctx.searches >= params.search_back_max {
        // 搜索用尽 → 先回到复位初始位置，再报错退出。
        // 只有真的后退过（`searches > 0`）才需要回位：`search_back_max = 0`（关闭搜索）
        // 时机械臂一步没动，回位就是原地 PTP，白跑一趟。
        if ctx.searches > 0 {
            println!(
                "\n[搜索] 后退 {} 次仍无目标 → 回到复位初始位置，然后退出复位",
                ctx.searches
            );
            return_to_start(ctx, move_q)?;
        }
        bail!(
            "没有可用的视觉观测（目标是否在视野内？）：已沿相机 Z 轴负方向后退搜索 {} 次\
             （每次 {:.1}mm = {:.2}×步长），仍未识别到目标；{}退出复位",
            ctx.searches,
            back_mm,
            params.search_back_scale,
            if ctx.searches > 0 {
                "机械臂已回到复位初始位置，"
            } else {
                ""
            }
        );
    }
    ctx.searches += 1;
    let q_now = read_q().context("后退搜索目标：读取当前关节角失败")?;
    let fk = solver.solve_fk(&q_now)?;
    let t_bf_cur = crate::vision::iso_from_fk(&fk.translation.vector, fk.rotation);
    let piece = search_back_step(f_c, &params);
    let target_mm = t_bf_cur * piece;
    println!(
        "\n[搜索] 视野内没有目标（第 {}/{} 次）：沿相机 Z 轴负方向后退 {:.1}mm\
         （= {:.2}× 步长 {:.0}mm），扩大视野后重试",
        ctx.searches, params.search_back_max, back_mm, params.search_back_scale, params.step_max_mm
    );
    // 后退同样要过三道安全阀（阈值与闭环步同一套，别只给闭环步加闸）
    let q_search = plan_retreat_step(ctx, solver, &q_now, &t_bf_cur, &target_mm)?;
    if ctx.dry {
        println!("[搜索][DRY] 不执行后退：目标关节={:?}", q_search);
        let iters = ctx.iter;
        return Ok(Some(dry_report(ctx, iters, f64::INFINITY, f64::INFINITY)));
    }
    move_q(&[q_search]).context("后退搜索目标的运动执行失败")?;
    if params.settle_ms > 0 {
        std::thread::sleep(Duration::from_millis(params.settle_ms));
    }
    Ok(None)
}

/// 一次后退搜索的目标关节：沿相机 −Z 退一步的 IK + 三道安全阀（与闭环步同一套阈值）。
fn plan_retreat_step(
    ctx: &ResetCtx<'_>,
    solver: &mut KinematicsSolver,
    q_now: &[f64; 6],
    t_bf_cur: &Iso,
    target_mm: &Iso,
) -> Result<[f64; 6]> {
    let params = *ctx.params;
    // `solve_ik` 吃**米**，`target_mm` 是 mm。
    let target_m = na::Isometry3::from_parts(
        na::Translation3::from(target_mm.translation.vector * 0.001),
        target_mm.rotation,
    );
    let q_search = solver
        .solve_ik(&target_m, q_now)
        .with_context(|| format!("后退搜索第 {} 次的 IK 失败", ctx.searches))?;
    let m = joint_margin(&q_search);
    ensure!(
        m > params.joint_margin_min_rad,
        "后退搜索目标会让关节接近限位（最小裕度 {:.3} rad，下限 {:.3}），已中止",
        m,
        params.joint_margin_min_rad
    );
    let fk_s = solver.solve_fk(&q_search)?;
    let z_s = fk_s.translation.z * 1000.0;
    let z_floor_mm = t_bf_cur.translation.z - params.z_fall_max_mm;
    ensure!(
        z_s >= z_floor_mm,
        "后退搜索目标 z={:.1}mm 低于安全下限 {:.1}mm（当前 {:.1}mm，下降超过 {:.0}cm）——已中止",
        z_s,
        z_floor_mm,
        t_bf_cur.translation.z,
        params.z_fall_max_mm / 10.0
    );
    let max_dq = (0..6)
        .map(|j| (q_search[j] - q_now[j]).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_dq <= params.max_joint_step_rad,
        "后退搜索单步关节增量 {:.2}° 超过 {:.1}°——已中止",
        max_dq.to_degrees(),
        params.max_joint_step_rad.to_degrees()
    );
    for j in 0..6 {
        ensure!(
            q_search[j] >= crate::config::A5_JOINT_MIN[j]
                && q_search[j] <= crate::config::A5_JOINT_MAX[j],
            "后退搜索 J{}={:.2}° 超关节限位——已中止",
            j + 1,
            q_search[j].to_degrees()
        );
    }
    Ok(q_search)
}

/// 搜索用尽后的回位：盲 PTP 走回复位初始位置（没有视觉兜底，执行前先复核限位）。
fn return_to_start(ctx: &mut ResetCtx<'_>, move_q: &mut MoveFn<'_>) -> Result<()> {
    let params = *ctx.params;
    // 初值来自 `read_robot_state`，正常必在限位内；这里再兜一次，
    // 防的是"读到异常值还按它走"（回位是盲 PTP，没有视觉兜底）。
    for j in 0..6 {
        ensure!(
            ctx.q_start[j] >= crate::config::A5_JOINT_MIN[j]
                && ctx.q_start[j] <= crate::config::A5_JOINT_MAX[j],
            "复位初始位置 J{}={:.2}° 超关节限位——不执行回位（机械臂停在后退后的位置）",
            j + 1,
            ctx.q_start[j].to_degrees()
        );
    }
    if let Err(e) = move_q(&[ctx.q_start]) {
        return Err(e).context(format!(
            "视觉搜索失败（已沿相机 Z 轴负方向后退 {} 次仍未识别到目标），\
             尝试回到复位初始位置也失败",
            ctx.searches
        ));
    }
    if params.settle_ms > 0 {
        std::thread::sleep(Duration::from_millis(params.settle_ms));
    }
    Ok(())
}

/// dry-run 的收尾报告（只算不动）：两处命中点共用，`iters` 的 1 基口径由调用方给。
fn dry_report(ctx: &mut ResetCtx<'_>, iters: usize, pos_mm: f64, rot_deg: f64) -> ResetReport {
    ResetReport {
        iters,
        pos_err_mm: pos_mm,
        rot_err_deg: rot_deg,
        ok: false,
        history: std::mem::take(&mut ctx.history),
        stalled: false,
    }
}

/// 收尾：轮数用完还没收敛，用最后一轮的残差填报告（`ok` 按同一套容差判一次）。
fn exhausted_report(ctx: &mut ResetCtx<'_>) -> ResetReport {
    let params = *ctx.params;
    let ok = ctx.last.0 <= params.pos_tol_mm && ctx.last.1 <= params.rot_tol_deg;
    ResetReport {
        iters: params.max_iters,
        pos_err_mm: ctx.last.0,
        rot_err_deg: ctx.last.1,
        ok,
        history: std::mem::take(&mut ctx.history),
        stalled: false,
    }
}

/// 判断 `poses[n].rel_pose` 是否可用（附录 E §5.3.3）。
pub fn rel_pose_usable(rel: Option<&[f64; 7]>) -> bool {
    let Some(r) = rel else { return false };
    if r.len() != 7 {
        return false;
    }
    if !r.iter().all(|v| v.is_finite()) {
        return false;
    }
    // 四元数只占 `r[3..7]`：整个 `r`（7 维）传进 `quat_norm` 的话，平移量（~400mm）会把模长
    // 撑到几百，`(n-1).abs() < 0.01` 永远不成立，所有 rel_pose 都被判"不合法"。
    let n = crate::config::quat_norm(&r[3..7]);
    (n - 1.0).abs() < 0.01
}

/// 两个位姿是否"基本一致"（用于手眼验收）。
pub fn poses_agree(a: &Iso, b: &Iso, tol_mm: f64, tol_deg: f64) -> bool {
    pos_err_mm(a, b) <= tol_mm && rot_err_deg(a, b) <= tol_deg
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::iso_from_parts;
    use nalgebra as na;

    /// `ResetParams::default()` 必须与 `VisionResetConfig::default()` 逐项一致：
    /// 两处数值一旦漂了，离线调用（`default()`）与现场（`config.json`）的行为会悄悄分叉。
    #[test]
    fn params_default_matches_config_default() {
        let cfg = crate::config::VisionResetConfig::default();
        assert_eq!(ResetParams::default(), ResetParams::from(&cfg));
    }



    #[test]
    fn rel_pose_validation() {
        assert!(rel_pose_usable(Some(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])));
        assert!(!rel_pose_usable(Some(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])));
        assert!(!rel_pose_usable(None));
    }


    /// 后退搜索的**方向**必须沿相机 −Z。
    /// 手眼取"相机绕法兰 X 轴转 +90°"（相机 +Z → 法兰 −Y），
    /// 那么后退（法兰系）应当是 +Y、大小 = `search_back_scale × step_max_mm`。
    /// 这条单测守的是"方向别写反"——写反就变成往目标上拱，有撞机风险。
    #[test]
    fn search_back_step_follows_negative_camera_z() {
        let f_c = iso_from_parts(
            [0.0, 0.0, 0.0],
            na::UnitQuaternion::from_axis_angle(
                &na::Vector3::<f64>::x_axis(),
                std::f64::consts::FRAC_PI_2,
            ),
        );
        let p = ResetParams::default();
        let step = search_back_step(&f_c, &p);
        let d = p.search_back_scale * p.step_max_mm;
        assert!(step.translation.x.abs() < 1e-9, "x {:?}", step.translation.x);
        assert!(step.translation.z.abs() < 1e-9, "z {:?}", step.translation.z);
        assert!(
            (step.translation.y - d).abs() < 1e-9,
            "y {:?} 应为 +{d}（相机 −Z）",
            step.translation.y
        );
        // 纯平移，不带旋转
        assert!(step.rotation.angle().abs() < 1e-12);
    }
}
