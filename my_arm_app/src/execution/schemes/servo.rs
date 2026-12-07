//! 方案 3（伺服透传）：按时间戳调度 + 限幅追赶，逐帧诊断。
//!
//! 红线（改动前先想清楚）：
//! - **伺服帧只发不收**：帧首只 poll 一次控制器推送的 `state.meas.q`（零 TCP 成本），
//!   每帧只下发本帧对应的那**一个**点 `joints_only[sent]`，不在帧内等回执；
//!   退出后由 `servo_session` 统一 drain，再由 [`poll_until_arrived`] 闭环确认到位。
//! - 时间轴可暂停但不可倒退：滞后超阈值时冻结 `now`（见 `LAG_RELEASE_RATIO`），
//!   目标序列始终连续；一帧直接跳到最新点会让 `servo_j` 目标阶跃，实机上就是一顿一顿。

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use libjaka::JakaA5;
use robot_behavior::behavior::*;
use robot_behavior::{ControlWith, RobotException};

use super::super::cmd_channel::{cmd_skip_count, set_cmd, set_skip_stats};
use super::super::robot_io::{LockExt, poll_until_arrived, read_robot_state};
use super::super::servo_diag::report_servo_diag;
use super::super::servo_diag::ServoFrameDiag;
use super::super::statics::SERVO_OPEN_LOOP;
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

/// 【方案3】：底层伺服透传（8ms 一帧，按轨迹时间戳调度，落后时限幅追赶）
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
    robot: &Arc<Mutex<JakaA5>>,
    joints_only: &[[f64; 6]],
    // 每个点的绝对时间（秒）；长度必须与 joints_only 一致
    times: &[f64],
    cfg: &ExecutionConfig,
    sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
    // 逐帧诊断 CSV 的落地目录（取自 config.paths.realtime_record_dir）
    record_dir: &str,
) -> anyhow::Result<()> {
    if joints_only.is_empty() { return Err(RobotException::CommandException("传入的轨迹点为空！".to_string()).into()); }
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
    SERVO_OPEN_LOOP.store(true, Ordering::SeqCst);
    let now = read_robot_state(robot)?;
    let mut worst_start = 0.0_f64;
    for k in 0..6 {
        worst_start = worst_start.max((joints_only[0][k] - now[k]).abs());
    }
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
        for k in 0..6 {
            worst_step = worst_step.max((pair[1][k] - pair[0][k]).abs());
        }
    }
    anyhow::ensure!(
        worst_step <= budget * 1.05,
        "[伺服透传模式] 最大单步 {:.5} rad 超过逐帧预算 {:.5} rad（dt={}s, scale={}），拒绝执行",
        worst_step,
        budget,
        SERVO_DT,
        cfg.global_scale
    );

    println!(
        "[伺服透传模式] 正在按时间戳调度下发轨迹（共 {} 个点，总时长 {:.3}s，步长预算 {:.5} rad）...",
        joints_only.len(),
        times[times.len() - 1],
        budget
    );

    // 时间戳调度 + 限幅追赶：
    // 用轨迹文件里的绝对时间 `t` 调度：
    //   - 到点（t[k] <= 已用时）才把目标推进到第 k 点；
    //   - 落后时**每帧最多前进 `servo_max_catchup_points` 个点**，
    //     而不是一帧直接跳到最新点——后者会让 `servo_j` 的目标出现阶跃，
    //     控制器加速追上去，下一帧又停住，实机上就是"一顿一顿"的抖动；
    //   - 还没到下一个点的时刻就重复下发当前点（servo_j 幂等），保持位置。
    let total = joints_only.len();
    let t_last = times[total - 1];
    let mut sent = 0usize;      // 已经下发到的最新索引
    let mut skipped = 0usize;   // 因落后而跳过的点数
    // 指令落后实机时，指令最多跳帧前进的点数（可配）
    let catchup = cfg.servo_max_catchup_points.max(1);
    // 时间基准为首次进入闭包时懒初始化；与"实际开始下发"对齐，首帧因此不是确定性的跳帧来源。
    let mut t_ref: Option<Instant> = None;
    // 逐帧诊断：闭包内只 push 到预分配 Vec，不做任何 IO；
    // 整条轨迹结束后统一打印摘要 + 写出一个 `servo_diag_<时间戳>.csv`（见 `report_servo_diag`）。
    // 这样既能把"首帧跳 / 中途 RTT 抖动 / 系统调度"分开看，又不会把日志变成抖动源。
    let mut diag: Vec<ServoFrameDiag> = Vec::with_capacity(total.min(200_000) + 16);
    let mut prev_tick: Option<Instant> = None;
    // 滞后冻结（允许执行时间延长）的三个状态：
    // - `freeze_offset`：累计冻结秒数，从墙钟里扣掉，使时间轴"暂停"；
    // - `frozen_*`：冻结帧数统计（终段打印）；
    // - `freeze_aborted`：连续冻结超限 → 判定卡阻/失步，由外层统一报错。
    let mut freeze_offset = 0.0_f64;
    let mut frozen_frames = 0usize;
    let mut frozen_run = 0usize;
    let mut frozen_run_max = 0usize;
    let mut freeze_aborted = false;
    // 连续超过阈值的帧数（去抖用，见 `LAG_TRIGGER_FRAMES`）
    let mut lag_hits = 0usize;
    // 冻结原因统计：按"触发那一帧的主导原因"归类，只累加不打印（回路内不做 IO）
    let mut frozen_by_lag = 0usize;
    let mut frozen_by_ack = 0usize;
    // 首次进入冻结的位置与原因（会话结束后随摘要打印一次）
    let mut first_freeze_info: Option<String> = None;
    // 段末稳定保持的帧计数（到达终点后重复下发终点的帧数）
    let mut end_hold = 0usize;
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
                let started = *t_ref.get_or_insert(tick_now);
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
                        .map(|k| (joints_only[sent][k] - q_act[k]).abs())
                        .fold(0.0_f64, f64::max),
                    // 状态推送断流（超过 `servo_state_fresh_ms` 没有新包）→ 实际位置未知。
                    // 已经开始下发（`sent > 0`）时按"无限滞后"处理：冻结时间轴、重复下发当前点，
                    // 等推送恢复再继续。继续推进会让"指令超前、实际不动"的偏差持续拉大，
                    // 控制器按关节位置偏差判碰撞（0x983092）会先于 PC 侧冻结动作。
                    // 起步阶段（`sent == 0`）不判断，避免没有推送通道时永远不开始。
                    None => {
                        if sent > 0 {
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
                let over = if frozen_run > 0 {
                    // 已冻结：只要还超"解除线"就继续保持，避免阈值附近逐帧开关
                    lag_rad > cfg.servo_lag_limit_rad * LAG_RELEASE_RATIO || ack_over
                } else {
                    if lag_rad > cfg.servo_lag_limit_rad || ack_over {
                        lag_hits += 1;
                    } else {
                        lag_hits = 0;
                    }
                    lag_hits >= LAG_TRIGGER_FRAMES
                };
                if over {
                    // 原因归类：ACK 积压优先（它比"用陈旧角度算出的 lag"更可信）
                    if ack_over {
                        frozen_by_ack += 1;
                    } else {
                        frozen_by_lag += 1;
                    }
                    if first_freeze_info.is_none() {
                        let why = if ack_over {
                            format!("ACK 积压 {} 帧（阈值 {}）", ack_backlog, cfg.servo_ack_backlog_limit)
                        } else if lag_rad.is_finite() {
                            format!("滞后 {:.1}°（阈值 {:.1}°）", lag_rad.to_degrees(), cfg.servo_lag_limit_rad.to_degrees())
                        } else {
                            "推送断流（实际位置未知）".to_string()
                        };
                        first_freeze_info = Some(format!(
                            "第 {} 帧（段内 {:.3}s）：{}",
                            diag.len(),
                            now_raw * 1000.0,
                            why
                        ));
                    }
                    freeze_offset += period.as_secs_f64();
                    frozen_frames += 1;
                    frozen_run += 1;
                    frozen_run_max = frozen_run_max.max(frozen_run);
                    if frozen_run > cfg.servo_lag_freeze_max_frames {
                        // 连续冻结太久：机械臂可能被挡住、或控制器已失步 → 交给外层报错
                        freeze_aborted = true;
                        return ControlFlow::Break(());
                    }
                } else {
                    frozen_run = 0;
                }
                // 冻结期间 `now` 不增长 → `desired` 不动 → `target == sent` → 重复下发当前点
                let now = (now_raw - freeze_offset).max(0.0);
                let frame_idx = diag.len() as u64;
                let dt_ms = prev_tick
                    .map(|p| tick_now.duration_since(p).as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                prev_tick = Some(tick_now);
                // 时间轴对应的目标点（可能远超 sent）
                let mut desired = sent;
                while desired + 1 < total && times[desired + 1] <= now {
                    desired += 1;
                }
                // 限幅：每帧最多前进 catchup 点，落后时平滑追赶而不是阶跃
                let target = desired.min(sent + catchup);
                let mut skipped_this_frame = 0usize;
                if target > sent {
                    // 一次跨过多个点就是"跳帧"（正常推进 1 个点不算）
                    if target - sent > 1 {
                        skipped_this_frame = target - sent - 1;
                        skipped += skipped_this_frame;
                    }
                    sent = target;
                }
                // 只缓冲，不打印
                diag.push(ServoFrameDiag {
                    frame: frame_idx,
                    t_ms: now * 1000.0,
                    dt_ms,
                    desired,
                    sent,
                    skipped: skipped_this_frame,
                });
                let q = joints_only[sent];
                set_cmd(q); // 记录 q_cmd
                // 到达最后一个点且时间已到 → 本周期先下发终点，再进入"稳定保持"
                let at_end = sent == total - 1 && now >= t_last;
                // 段末稳定保持：到达终点后**继续重复下发终点** `servo_end_hold_frames`
                // 帧（默认 25 帧 = 0.2s）再退出伺服。
                //
                // 实测减速结束瞬间残余振动还有 2~4.5°/s（静止噪声地板只有 0.006~0.013），
                // 若立刻退伺服，控制器会从"伺服位置保持"切到普通位置保持，叠加段间 2s 停顿，
                // 段末就表现为抖动/异响。保持 0.2s（默认 25 帧）把切换点推到振动衰减之后。
                let finished = if at_end {
                    end_hold += 1;
                    end_hold > cfg.servo_end_hold_frames
                } else {
                    false
                };
                ControlFlow::Continue((q, finished))
            },
        )
    };
    // 伺服会话已结束：一次性打印逐帧摘要并落盘诊断 CSV
    report_servo_diag(&diag, total, t_last, record_dir);
    // 滞后冻结统计：只在真的冻结过时打印，说明"这轮变慢了多少"
    if frozen_frames > 0 {
        println!(
            "[伺服透传模式] 滞后冻结：累计 {} 帧（{:.3}s，最长连续 {} 帧）；\
             计划 {:.3}s，实际执行约 {:.3}s（阈值 {:.3} rad）",
            frozen_frames,
            freeze_offset,
            frozen_run_max,
            t_last,
            t_last + freeze_offset,
            cfg.servo_lag_limit_rad
        );
        println!(
            "               触发原因：滞后超阈值 {} 帧 / ACK 积压 {} 帧（积压阈值 {} 帧）{}",
            frozen_by_lag,
            frozen_by_ack,
            cfg.servo_ack_backlog_limit,
            first_freeze_info
                .as_deref()
                .map(|s| format!("；首次冻结在 {s}"))
                .unwrap_or_default()
        );
    }
    // 连续冻结超限：机械臂没能跟上目标（卡阻/控制器失步），
    // 主动失败，不再往下走 `poll_until_arrived`（那会把真实原因掩盖成"到位超时"）。
    if freeze_aborted {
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
            diag.len(),
            100.0 * cmd_skips as f64 / (diag.len().max(1)) as f64
        );
    } else {
        println!("[伺服透传模式] q_cmd 零争用（set_cmd 的 try_lock 从未跳过）");
    }
    // 跳帧统计：统计交给记录线程写进记录文件；>20% 单独警告
    set_skip_stats(skipped, total);
    if skipped > 0 {
        let ratio = skipped as f64 / total as f64;
        if ratio > 0.2 {
            println!(
                "[伺服透传模式] 警告：跳帧比例 {:.1}%（{} / {} 点），实际路径会明显切角；请降低 global_scale、加大抽稀间距（rdp_cartesian_eps_mm）或降低段速，或排查 TCP 周期",
                ratio * 100.0,
                skipped,
                total
            );
        } else {
            println!(
                "[伺服透传模式] 因落后而跳过了 {} 个点（共 {}，{:.1}%），总时长仍按 {:.3}s 执行",
                skipped,
                total,
                ratio * 100.0,
                t_last
            );
        }
    }

    match result {
        Ok(()) => {
            // 开环执行：退出伺服后再记一个终点样本
            if let Ok(q) = read_robot_state(robot) {
                if let Ok(mut g) = sample_sink.lock() {
                    g.push((Instant::now(), q));
                }
            }
            println!("[伺服透传模式] 等待控制器执行完剩余轨迹...");
            let final_target = *joints_only.last().unwrap();
            poll_until_arrived(robot, &final_target, cfg, true)?;

            println!("[伺服透传模式] 轨迹执行完毕。");
            Ok(())
        }
        Err(e) => {
            // 打印真实帧号、该帧在时间轴上的时刻、以及已下发的目标点数，
            // 否则失败时看不出断点，只能靠 servo_diag 的行数反推。
            match diag.last() {
                Some(d) => println!(
                    "[伺服透传模式] 伺服透传在第 {} 帧被打断（t={:.3}ms，已下发 {}/{} 点）！底层错误原因: {:?}",
                    d.frame, d.t_ms, d.sent, total, e
                ),
                None => println!(
                    "[伺服透传模式] 伺服透传在首帧之前就被打断（共 {} 点）！底层错误原因: {:?}",
                    total, e
                ),
            }
            return Err(e.into());
        }
    }
}
