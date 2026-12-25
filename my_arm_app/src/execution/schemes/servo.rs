//! 方案 3（伺服透传）：按时间戳调度 + 限幅追赶，逐帧诊断。
//!
//! 红线（改动前先想清楚）：
//! - **伺服帧只发不收**：帧首只 poll 一次控制器推送的 `state.meas.q`（零 TCP 成本），
//!   每帧只下发本帧对应的那**一个**点 `joints_only[sent]`，不在帧内等回执；
//!   退出后由 `servo_session` 统一 drain，再由 `poll_until_arrived` 闭环确认到位。
//! - 时间轴可暂停但不可倒退：滞后超阈值时冻结 `now`（见 `LAG_RELEASE_RATIO`），
//!   目标序列始终连续；一帧直接跳到最新点会让 `servo_j` 目标阶跃，实机上就是一顿一顿。
//!
//! 结构（[`exec_servo_traj`] 只做编排，三段各一个私有函数）：
//! 1. [`servo_self_check`]：起点偏差与逐帧步长自检，**进入伺服会话之前**完成；
//! 2. [`run_servo_session`]：进入会话并逐帧下发（闭包状态放在 [`ServoRunCtx`] 里）；
//! 3. [`servo_finish`]：逐帧诊断落盘、滞后冻结摘要、`q_cmd` 争用与落后统计。

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Context;

use libjaka::JakaA5;
use robot_behavior::behavior::*;
use robot_behavior::{ControlWith, RobotException};

use super::super::cmd_channel::{cmd_skip_count, set_cmd, set_skip_stats};
use super::super::robot_io::{LockExt, finish_and_wait, read_robot_state};
use super::super::servo_diag::ServoFrameDiag;
use super::super::servo_diag::report_servo_diag;
use super::super::statics::SERVO_OPEN_LOOP;
use super::ExecCtx;
use crate::config::{ExecutionConfig, SERVO_DT};

/// 滞后冻结的**解除滞回**：已经处于冻结时，滞后要回落到`servo_lag_limit_rad × 0.7` 以下才恢复推进。
/// 没有滞回的话，滞后在阈值附近上下波动会变成"冻结→恢复→再冻结"逐帧开关，
/// 机械臂看起来就是一顿一顿地蹭；加了滞回之后每次冻结至少持续若干帧，运动是"停一段、走一段"，
/// 而不是"每帧抖一下"。这个比例不需要进 `config.json`——它不是现场可调量。
const LAG_RELEASE_RATIO: f64 = 0.7;

/// 进入冻结前需要的**连续**超阈值帧数（去抖）。
/// 单帧超阈值多半是假信号：10000 推送的正常抖动（p95 40ms）会让 `meas.q` 落后十几毫秒，
/// 用陈旧角度算出来的"目标 − 实际"会瞬间被高估。若单帧就冻结，机械臂会凭空急停 24~32ms
/// 再恢复，实机上就是"走着走着顿一下"。连续 3 帧（24ms）仍超阈值才算真落后——
/// 真卡顿要持续 100ms 以上，24ms 的判定延迟不影响保护效果。
const LAG_TRIGGER_FRAMES: usize = 3;

/// 给伺服模式挂滤波器（当前只用到一阶低通）。
///
/// 截止频率由 `config.rs` 的 [`ExecutionConfig::servo_lpf_cf`] 按 `global_scale` 折算：
/// 低速时 10 Hz 够用，高速时必须放宽，否则会把轨迹本身滤掉。
/// 协议要求"退出 servo 模式后设置"，本函数在 `servo_move(relFlag:1)` 之前调用；
/// 就算上次异常没退出伺服，控制器会返回非 0 errorCode，这里只告警不中断。
///
/// 轨迹方案 3 与实时跟随都走这一份实现：两处必须在进伺服前用同一套参数设置，
/// 否则跟随时会继承"上一次跑轨迹时的截止频率"，手感取决于上一次跑了什么。
pub(crate) fn apply_servo_filter(robot: &Arc<Mutex<JakaA5>>, cfg: &ExecutionConfig) {
    let ftype = cfg.servo_filter_type;
    if ftype == 0 {
        return;
    }
    let cf = (ftype == 1).then(|| cfg.servo_lpf_cf());
    let mut guard = robot.lock_ok();
    match guard.set_servo_move_filter(ftype, cf) {
        Ok(state) => {
            if !state.error_code.is_empty() && state.error_code != "0" {
                println!(
                    "[伺服滤波器] 控制器拒绝设置（errorCode={}，msg={}），本次按控制器现有滤波执行",
                    state.error_code, state.error_msg
                );
            } else {
                match cf {
                    Some(hz) => println!(
                        "[伺服滤波器] 关节空间一阶低通已启用：截止 {:.1} Hz（global_scale={}）",
                        hz, cfg.global_scale
                    ),
                    None => println!("[伺服滤波器] 已启用 filter_type={}", ftype),
                }
            }
        }
        Err(err) => println!("[伺服滤波器] 设置失败（继续执行）：{:?}", err),
    }
}

/// 自检通过后交给调度阶段的量。
struct ServoPlan {
    /// 轨迹点数
    total: usize,
    /// 末点时间（秒，段内相对时间）
    t_last: f64,
    /// 逐帧步长预算（rad），只用于打印
    budget: f64,
}

/// 伺服会话的逐帧状态：闭包捕获它并就地累加，会话结束后由 [`servo_finish`] 读取。
///
/// 这些量原来散在 `exec_servo_traj` 的 20 多个局部变量里，闭包与收尾代码交错在同一作用域；
/// 收进结构体后，"哪些量要跨闭包边界"一目了然。
struct ServoRunCtx {
    /// 轨迹点数（收尾统计用作分母）
    total: usize,
    /// 末点时间（收尾统计用）
    t_last: f64,
    /// 已经下发到的最新索引
    sent: usize,
    /// **因落后未逐点下发的点数（按帧累计）**：每帧累计 `desired - 本次实际下发到的点`。
    ///
    /// 不能按"一帧跨过几个点"统计：`servo_max_catchup_points` 默认 1 时一帧最多推进一个点，
    /// 那个口径恒为 0，整条统计链（记录文件字段、告警、诊断 CSV）都是死路径。
    late_frames: usize,
    /// 时间基准（首次进入闭包时懒初始化，与"实际开始下发"对齐）
    t_ref: Option<Instant>,
    /// 逐帧诊断（闭包内只 push，不做任何 IO）
    diag: Vec<ServoFrameDiag>,
    /// 上一帧进入闭包的时刻（算帧间隔）
    prev_tick: Option<Instant>,
    /// 累计冻结秒数：从墙钟里扣掉，使时间轴"暂停"
    freeze_offset: f64,
    /// 冻结帧数
    frozen_frames: usize,
    /// 当前连续冻结帧数 / 历史最长连续冻结帧数
    frozen_run: usize,
    frozen_run_max: usize,
    /// 连续冻结超限（判定卡阻/失步）
    freeze_aborted: bool,
    /// 连续超过阈值的帧数（去抖用，见 `LAG_TRIGGER_FRAMES`）
    lag_hits: usize,
    /// 冻结原因统计：按"触发那一帧的主导原因"归类，只累加不打印
    frozen_by_lag: usize,
    frozen_by_ack: usize,
    /// 首次进入冻结的位置与原因（会话结束后随摘要打印一次）
    first_freeze_info: Option<String>,
    /// 段末稳定保持的帧计数（到达终点后重复下发终点的帧数）
    end_hold: usize,
}

impl ServoRunCtx {
    fn new(total: usize, t_last: f64) -> Self {
        Self {
            total,
            t_last,
            sent: 0,
            late_frames: 0,
            t_ref: None,
            diag: Vec::with_capacity(total.min(200_000) + 16),
            prev_tick: None,
            freeze_offset: 0.0,
            frozen_frames: 0,
            frozen_run: 0,
            frozen_run_max: 0,
            freeze_aborted: false,
            lag_hits: 0,
            frozen_by_lag: 0,
            frozen_by_ack: 0,
            first_freeze_info: None,
            end_hold: 0,
        }
    }
}

/// 方案 3 的入口：自检 → 伺服会话 → 收尾统计与到位确认。
///
/// 用 `control_with_flow`（观察者机制）替代 `servo_stream`：
/// `servo_stream` 内部是 libjaka 的纯循环，拿不到 `crate::public::utils::abort_requested()`，
/// 点下发期间按 Ctrl+C 完全无效，只能等整条轨迹或排空超时。
/// 现在每一帧在闭包里检查中止标志，命中即 `ControlFlow::Break(())`，
/// 由 `servo_session` 统一下发 `servo_move(relflag:0)` 退出伺服。
///
/// 与 `servo_stream` 的差别：不走它的"逐帧步长预算 + 背压 + 排空"，而是
/// 执行前一次首帧偏差/限位检查 + 结束后 `poll_until_arrived` 闭环等待。
/// 换来的能力是中止：`servo_stream` 拿不到中止标志，点下发期间 Ctrl+C 完全无效。
pub fn exec_servo_traj(
    ctx: &ExecCtx<'_>,
) -> anyhow::Result<()> {
    let robot = ctx.robot;
    let joints_only = ctx.joints;
    // 方案 3 必须按时间轴调度：缺时间戳不能猜——猜错就是整段节拍失真，
    // 实机上表现为机器人按错误速度走完。所以缺了直接拒绝，不降级。
    let times = ctx.times.context(
        "[伺服透传模式] 缺少逐点时间戳：方案 3 按时间轴调度，时间戳长度必须与轨迹点数一致",
    )?;
    let cfg = ctx.cfg;
    let sample_sink = ctx.sample_sink.clone();
    let record_dir = ctx.record_dir;
    // ---- 第一阶段：自检（此时还没有进入伺服会话）----
    let plan = servo_self_check(robot, joints_only, times, cfg, &sample_sink)?;
    println!(
        "[伺服透传模式] 正在按时间戳调度下发轨迹（共 {} 个点，总时长 {:.3}s，步长预算 {:.5} rad）...",
        plan.total, plan.t_last, plan.budget
    );

    // ---- 第二阶段：会话与闭包 ----
    let mut run = ServoRunCtx::new(plan.total, plan.t_last);
    let result = run_servo_session(robot, joints_only, times, cfg, &mut run);

    // ---- 第三阶段：收尾统计（诊断落盘 / 冻结摘要 / 落后统计）----
    servo_finish(&run, cfg, record_dir)?;

    match result {
        Ok(()) => {
            // 开环执行：退出伺服后再记一个终点样本
            if let Ok(q) = read_robot_state(robot) {
                if let Ok(mut g) = sample_sink.lock() {
                    g.push((Instant::now(), q));
                }
            }
            // 方案 3 每点都实打实下发，没到位即为异常 → strict=true。
            finish_and_wait(
                robot,
                *joints_only.last().unwrap(),
                cfg,
                true,
                "[伺服透传模式]",
            )?;
            Ok(())
        }
        Err(e) => {
            // 打印真实帧号、该帧在时间轴上的时刻、以及已下发的目标点数，
            // 否则失败时看不出断点，只能靠 servo_diag 的行数反推。
            match run.diag.last() {
                Some(d) => println!(
                    "[伺服透传模式] 伺服透传在第 {} 帧被打断（t={:.3}ms，已下发 {}/{} 点）！底层错误原因: {:?}",
                    d.frame, d.t_ms, d.sent, run.total, e
                ),
                None => println!(
                    "[伺服透传模式] 伺服透传在首帧之前就被打断（共 {} 点）！底层错误原因: {:?}",
                    run.total, e
                ),
            }
            Err(e)
        }
    }
}

/// 第一阶段：进入伺服会话之前的自检。
///
/// 顺序与原来一致：空轨迹/时间戳长度 → 挂滤波 → 起点偏差 → 起点样本 → 逐帧步长预算。
/// `SERVO_OPEN_LOOP` 不在这里置位：本函数任何一条 `ensure!` 失败都意味着**没有进入伺服会话**，
/// 记录线程不该把这次执行标成"跑过开环伺服"（该标记在会话首帧才置位，见 [`run_servo_session`]）。
fn servo_self_check(
    robot: &Arc<Mutex<JakaA5>>,
    joints_only: &[[f64; 6]],
    times: &[f64],
    cfg: &ExecutionConfig,
    sample_sink: &Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
) -> anyhow::Result<ServoPlan> {
    if joints_only.is_empty() {
        return Err(RobotException::CommandException("传入的轨迹点为空！".to_string()).into());
    }
    anyhow::ensure!(
        times.len() == joints_only.len(),
        "[伺服透传模式] 时间戳数量 {} 与轨迹点数 {} 不一致，拒绝执行",
        times.len(),
        joints_only.len()
    );

    // 进入伺服会话前挂滤波器（协议 §8.5：必须退出 servo 模式后设置）。
    // 失败只告警不中断——滤波是"压掉偶发错过周期的顿挫"的优化项，不该挡住轨迹执行。
    apply_servo_filter(robot, cfg);

    // 执行前自检：起点偏差（替代 servo_stream 里的首帧校验）
    let now = read_robot_state(robot)?;
    let worst_start = crate::public::utils::max_joint_diff(&joints_only[0], &now);
    anyhow::ensure!(
        worst_start <= cfg.servo_tracking_window,
        "[伺服透传模式] 起点与当前实际位置相差 {:.3} rad（阈值 {:.3}），请先运动到起点",
        worst_start,
        cfg.servo_tracking_window
    );
    // 开环执行：先记一个起点样本，否则无 UDP 时记录里只有终点一个点
    if let Ok(q) = read_robot_state(robot) {
        if let Ok(mut g) = sample_sink.lock() {
            g.push((Instant::now(), q));
        }
    }
    // 逐帧步长自检：预算 = 0.8 × 最小关节速度上限 × global_scale × servo_dt
    let min_vel = crate::public::utils::min_joint_vel_bound();
    let budget = cfg.servo_step_budget_ratio * min_vel * cfg.global_scale * SERVO_DT;
    let mut worst_step = 0.0_f64;
    for pair in joints_only.windows(2) {
        worst_step = worst_step.max(crate::public::utils::max_joint_diff(&pair[0], &pair[1]));
    }
    anyhow::ensure!(
        worst_step <= budget * 1.05,
        "[伺服透传模式] 最大单步 {:.5} rad 超过逐帧预算 {:.5} rad（dt={}s, scale={}），拒绝执行",
        worst_step,
        budget,
        SERVO_DT,
        cfg.global_scale
    );

    let total = joints_only.len();
    Ok(ServoPlan {
        total,
        t_last: times[total - 1],
        budget,
    })
}

/// 第二阶段：进入伺服会话，逐帧按时间戳调度下发。
///
/// 时间戳调度 + 限幅追赶：
/// 用轨迹文件里的绝对时间 `t` 调度：
///   - 到点（t[k] <= 已用时）才把目标推进到第 k 点；
///   - 落后时**每帧最多前进 `servo_max_catchup_points` 个点**，
///     而不是一帧直接跳到最新点——后者会让 `servo_j` 的目标出现阶跃，
///     控制器加速追上去，下一帧又停住，实机上就是"一顿一顿"的抖动；
///   - 还没到下一个点的时刻就重复下发当前点（servo_j 幂等），保持位置。
fn run_servo_session(
    robot: &Arc<Mutex<JakaA5>>,
    joints_only: &[[f64; 6]],
    times: &[f64],
    cfg: &ExecutionConfig,
    ctx: &mut ServoRunCtx,
) -> anyhow::Result<()> {
    let total = ctx.total;
    let t_last = ctx.t_last;
    // 指令落后实机时，指令最多跳帧前进的点数（可配）
    let catchup = cfg.servo_max_catchup_points.max(1);
    let result = {
        let mut guard = robot.lock_ok();
        <JakaA5 as ControlWith<JointPositionControl<6>>>::control_with_flow(
            &mut *guard,
            |state, period| {
                // 每帧检查 Ctrl+C：伺服透传也能立即中止
                if crate::public::utils::abort_requested() {
                    return ControlFlow::Break(());
                }
                // 首帧才开始计时（此时 servo_move 握手已经完成）
                let tick_now = Instant::now();
                // "开环伺服"标记只在**首帧真的进入回调**时置位：自检失败、会话握手失败、
                // 首帧就被中止都不会留下"跑过开环伺服"的假标记（记录线程据此写
                // `servo_open_loop`）。置位后保留到本次执行结束，由 `reset_exec_state`
                // 在下一次执行前复位——记录文件是**整次执行**的产物，中途清掉会让
                // "这次跑过方案 3"这条信息丢失。
                if ctx.t_ref.is_none() {
                    SERVO_OPEN_LOOP.store(true, Ordering::SeqCst);
                }
                let started = *ctx.t_ref.get_or_insert(tick_now);
                let now_raw = started.elapsed().as_secs_f64();
                // 滞后冻结：`state.meas.q` 是 10000 推送的最新实际关节角
                // （libjaka 每帧填，零 TCP 成本）。实际落后当前目标超过阈值时**暂停推进时间轴**，
                // 本帧继续重复下发 `joints_only[sent]`（servo_j 幂等），等机械臂追上来再继续。
                //
                // 为什么需要：控制器偶发卡顿（2026-11-11 实测停摆 135ms）会丢掉部分 servo_j，
                // 而 PC 仍按墙钟推进 → 指令超前实际 8.7° → 恢复后"跳着追" → J1 力矩尖峰→ 碰撞报警 0x983092。
                // 冻结后目标序列始终连续，代价是整段耗时变长。
                let lag_rad = match state.meas.q {
                    Some(q_act) => (0..6)
                        .map(|k| (joints_only[ctx.sent][k] - q_act[k]).abs())
                        .fold(0.0_f64, f64::max),
                    // 状态推送断流（超过 `servo_state_fresh_ms` 没有新包）→ 实际位置未知。
                    // 已经开始下发（`sent > 0`）时按"无限滞后"处理：冻结时间轴、重复下发当前点，
                    // 等推送恢复再继续。继续推进会让"指令超前、实际不动"的偏差持续拉大，
                    // 控制器按关节位置偏差判碰撞（0x983092）会先于 PC 侧冻结动作。
                    // 起步阶段（`sent == 0`）不判断，避免没有推送通道时永远不开始。
                    None => {
                        if ctx.sent > 0 {
                            f64::INFINITY
                        } else {
                            0.0
                        }
                    }
                };
                // 控制器侧"已发未回执"的帧数（驱动层每帧刷新）。
                // 它比推送滞后更早、更直接地反映"控制器没在处理指令"：正常时 0~1，卡顿时持续累积。
                // 卡顿期间继续推进目标，积压会在恢复后被控制器一次性消费
                // 控制器 `json.loads` 不按行分帧，一次读到多条就抛`0x1 Exception: function call failed`（粘包），
                // 目标随之阶跃并被判碰撞（0x983092）。所以积压超限时**停止推进**，恢复后从当前点平滑接续。
                let ack_backlog = libjaka::servo_ack_backlog();
                let ack_over = ack_backlog > cfg.servo_ack_backlog_limit;
                // 带滞回 + 去抖：进入要连续 `LAG_TRIGGER_FRAMES` 帧超阈值，退出要回落到 0.7 倍。
                let over = if ctx.frozen_run > 0 {
                    // 已冻结：只要还超"解除线"就继续保持，避免阈值附近逐帧开关
                    lag_rad > cfg.servo_lag_limit_rad * LAG_RELEASE_RATIO || ack_over
                } else {
                    if lag_rad > cfg.servo_lag_limit_rad || ack_over {
                        ctx.lag_hits += 1;
                    } else {
                        ctx.lag_hits = 0;
                    }
                    ctx.lag_hits >= LAG_TRIGGER_FRAMES
                };
                if over {
                    // 原因归类：ACK 积压优先（它比"用陈旧角度算出的 lag"更可信）
                    if ack_over {
                        ctx.frozen_by_ack += 1;
                    } else {
                        ctx.frozen_by_lag += 1;
                    }
                    if ctx.first_freeze_info.is_none() {
                        let why = if ack_over {
                            format!(
                                "ACK 积压 {} 帧（阈值 {}）",
                                ack_backlog, cfg.servo_ack_backlog_limit
                            )
                        } else if lag_rad.is_finite() {
                            format!(
                                "滞后 {:.1}°（阈值 {:.1}°）",
                                lag_rad.to_degrees(),
                                cfg.servo_lag_limit_rad.to_degrees()
                            )
                        } else {
                            "推送断流（实际位置未知）".to_string()
                        };
                        ctx.first_freeze_info = Some(format!(
                            "第 {} 帧（段内 {:.3}s）：{}",
                            ctx.diag.len(),
                            now_raw * 1000.0,
                            why
                        ));
                    }
                    ctx.freeze_offset += period.as_secs_f64();
                    ctx.frozen_frames += 1;
                    ctx.frozen_run += 1;
                    ctx.frozen_run_max = ctx.frozen_run_max.max(ctx.frozen_run);
                    if ctx.frozen_run > cfg.servo_lag_freeze_max_frames {
                        // 连续冻结太久：机械臂可能被挡住、或控制器已失步 → 交给外层报错
                        ctx.freeze_aborted = true;
                        return ControlFlow::Break(());
                    }
                } else {
                    ctx.frozen_run = 0;
                }
                // 冻结期间 `now` 不增长 → `desired` 不动 → `target == sent` → 重复下发当前点
                let now = (now_raw - ctx.freeze_offset).max(0.0);
                let frame_idx = ctx.diag.len() as u64;
                let dt_ms = ctx
                    .prev_tick
                    .map(|p| tick_now.duration_since(p).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                ctx.prev_tick = Some(tick_now);
                // 时间轴对应的目标点（可能远超 sent）
                let mut desired = ctx.sent;
                while desired + 1 < total && times[desired + 1] <= now {
                    desired += 1;
                }
                // 限幅：每帧最多前进 catchup 点，落后时平滑追赶而不是阶跃
                let target = desired.min(ctx.sent + catchup);
                // 本帧"时间轴要求的点"减去"本帧实际下发到的点"= 因落后未逐点下发的点数。
                // 这个口径在 catchup=1（默认）时也会增长，才看得出真实滞后。
                let late_this_frame = desired - target;
                ctx.late_frames += late_this_frame;
                if target > ctx.sent {
                    ctx.sent = target;
                }
                // 只缓冲，不打印
                ctx.diag.push(ServoFrameDiag {
                    frame: frame_idx,
                    t_ms: now * 1000.0,
                    dt_ms,
                    desired,
                    sent: ctx.sent,
                    skipped: late_this_frame,
                });
                let q = joints_only[ctx.sent];
                set_cmd(q); // 记录 q_cmd
                // 到达最后一个点且时间已到 → 本周期先下发终点，再进入"稳定保持"
                let at_end = ctx.sent == total - 1 && now >= t_last;
                // 段末稳定保持：到达终点后**继续重复下发终点** `servo_end_hold_frames`
                // 帧（默认 25 帧 = 0.2s）再退出伺服。
                //
                // 实测减速结束瞬间残余振动还有 2~4.5°/s（静止噪声地板只有 0.006~0.013），
                // 若立刻退伺服，控制器会从"伺服位置保持"切到普通位置保持，叠加段间 2s 停顿，
                // 段末就表现为抖动/异响。保持 0.2s（默认 25 帧）把切换点推到振动衰减之后。
                let finished = if at_end {
                    ctx.end_hold += 1;
                    ctx.end_hold > cfg.servo_end_hold_frames
                } else {
                    false
                };
                ControlFlow::Continue((q, finished))
            },
        )
    };
    match result {
        Ok(()) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// 第三阶段：收尾统计。顺序与原实现一致（诊断摘要 → 冻结摘要 → 卡阻判定 → 争用 → 落后）。
fn servo_finish(ctx: &ServoRunCtx, cfg: &ExecutionConfig, record_dir: &str) -> anyhow::Result<()> {
    // 伺服会话已结束：一次性打印逐帧摘要并落盘诊断 CSV
    report_servo_diag(&ctx.diag, ctx.total, ctx.t_last, record_dir);
    // 滞后冻结统计：只在真的冻结过时打印，说明"这轮变慢了多少"
    if ctx.frozen_frames > 0 {
        println!(
            "[伺服透传模式] 滞后冻结：累计 {} 帧（{:.3}s，最长连续 {} 帧）；\
             计划 {:.3}s，实际执行约 {:.3}s（阈值 {:.3} rad）",
            ctx.frozen_frames,
            ctx.freeze_offset,
            ctx.frozen_run_max,
            ctx.t_last,
            ctx.t_last + ctx.freeze_offset,
            cfg.servo_lag_limit_rad
        );
        println!(
            "               触发原因：滞后超阈值 {} 帧 / ACK 积压 {} 帧（积压阈值 {} 帧）{}",
            ctx.frozen_by_lag,
            ctx.frozen_by_ack,
            cfg.servo_ack_backlog_limit,
            ctx.first_freeze_info
                .as_deref()
                .map(|s| format!("；首次冻结在 {s}"))
                .unwrap_or_default()
        );
    }
    // 连续冻结超限：机械臂没能跟上目标（卡阻/控制器失步），
    // 主动失败，不再往下走 `poll_until_arrived`（那会把真实原因掩盖成"到位超时"）。
    if ctx.freeze_aborted {
        return Err(RobotException::CommandException(format!(
            "伺服滞后冻结连续超过 {} 帧（{:.2}s，阈值 {:.3} rad）：机械臂没能跟上目标，判定为卡阻或控制器失步",
            cfg.servo_lag_freeze_max_frames,
            cfg.servo_lag_freeze_max_frames as f64 * SERVO_DT,
            cfg.servo_lag_limit_rad
        ))
        .into());
    }
    // `set_cmd` 改 try_lock 后的代价：q_cmd 可能少更新某几帧。
    // 这里把"被跳过多少帧"打出来，便于判断（通常应当是 0）。
    let cmd_skips = cmd_skip_count();
    if cmd_skips > 0 {
        println!(
            "[伺服透传模式] q_cmd 因争用被跳过 {} 帧（共 {} 帧，{:.2}%）；q 记录与轨迹执行不受影响",
            cmd_skips,
            ctx.diag.len(),
            100.0 * cmd_skips as f64 / (ctx.diag.len().max(1)) as f64
        );
    } else {
        println!("[伺服透传模式] q_cmd 零争用（set_cmd 的 try_lock 从未跳过）");
    }
    // 落后统计：交给记录线程写进记录文件；>20% 单独警告。
    // 口径是"因落后未逐点下发的点数（按帧累计）"，不是"跳帧次数"——
    // `servo_max_catchup_points` 默认 1 时后者恒为 0。
    set_skip_stats(ctx.late_frames, ctx.total);
    if ctx.late_frames > 0 {
        let ratio = ctx.late_frames as f64 / ctx.total as f64;
        if ratio > 0.2 {
            println!(
                "[伺服透传模式] 警告：落后点数占总点数 {:.1}%（{} / {}），实际路径会明显切角；请降低 global_scale、加大抽稀间距（rdp_cartesian_eps_mm）或降低段速，或排查 TCP 周期",
                ratio * 100.0,
                ctx.late_frames,
                ctx.total
            );
        } else {
            println!(
                "[伺服透传模式] 因落后未逐点下发的点数累计 {}（共 {} 点，{:.1}%），总时长仍按 {:.3}s 执行",
                ctx.late_frames,
                ctx.total,
                ratio * 100.0,
                ctx.t_last
            );
        }
    }
    Ok(())
}
