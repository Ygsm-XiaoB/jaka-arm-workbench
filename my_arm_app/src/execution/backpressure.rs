//! 控制器队列背压：按**真实队列深度**限制积压段数。
//!
//! 主判据是控制器的真实队列深度（`get_motion_state` 的 `queue` / `queue_full`，按一个伺服周期节流）；
//! 拿不到时退回两条降级判据：UDP 推送的关节差、TCP 现读关节差；两者都不通才按固定 10ms 节流放行。
//! 全流程可用 ctrl+c 中止，并有 `queue_wait_timeout_secs` 硬超时兜底。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use libjaka::JakaA5;

use super::robot_io::{LockExt, read_robot_state};
use crate::config::ExecutionConfig;

/// 队列背压等待：队列未满就放行，满了就等。
///
/// # 判据顺序
/// 1. **真实队列深度**（8ms 节流）：`queue <= queue_depth_segs` 且 `!queue_full` → 小睡后放行；
/// 2. **UDP 推送**：目标与实际的关节差 ≤ `max_delta`（调用方按段长/关节跨度算好）→ 放行；
/// 3. **TCP 现读**：同上判据（一次往返约 10ms，远小于干等一整帧）；
/// 4. **都读不到**：固定 10ms 限流放行（不破坏 `move_l(tol>0)` 的平滑过渡，也不死等）。
///
/// 每轮检查 `queue_wait_timeout_secs` 硬超时。
pub(crate) fn wait_until_queue_ready(
    robot: &Arc<Mutex<JakaA5>>,
    target: &[f64; 6],      // 本帧目标关节角（rad）
    max_delta: f64,         // 放行窗口（rad）：目标与实际的最大关节差不超过它就放行
    cfg: &ExecutionConfig,
    has_warned: &mut bool,  // 本次轨迹是否已告警过"UDP 不可用"，避免每段刷屏
) -> anyhow::Result<()> {
    let start_time = std::time::Instant::now();
    let max_wait = Duration::from_secs(cfg.queue_wait_timeout_secs);
    let state_arc = { robot.lock_ok().get_shared_state() };
    let mut udp_fail_count = 0;
    // 真实队列深度查询：节流状态 + 老固件降级开关
    let mut last_queue_query: Option<Instant> = None;
    let mut queue_probe_supported = true;
    // 探针节流间隔（= 一个伺服周期）：每个关键点都会调一次本函数，若不节流则几乎每点
    // 都发一条 `get_motion_state`，数千点的轨迹光探针就多几万次往返。
    const PROBE_INTERVAL: Duration = Duration::from_millis(8);
    let max_queued = cfg.queue_depth_segs.max(1.0) as i64;

    loop {
        // 等待队列时也要能 ctrl+c 中止
        if crate::public::utils::abort_requested() {
            anyhow::bail!("[队列背压等待] 收到 ctrl+c 中止请求");
        }
        // 优先用控制器的**真实队列深度**做判据：`queue` 是队列里积压的段数，能自限；
        // 而"目标−实际 关节差"会随积压持续增长，在推送变快时必然超时、把正常段误判成滞后。
        if queue_probe_supported {
            let due = last_queue_query.map_or(true, |t| t.elapsed() >= PROBE_INTERVAL);
            if due {
                last_queue_query = Some(Instant::now());
                let probe = {
                    let mut r = robot.lock_ok();
                    r.robot_impl._get_motion_state()
                };
                // "无报警"在控制器上有两种写法：`"0"` 与空串（`execution/run.rs` 的前置检查
                // 也是这两种都认）。只认字面 `"0"` 会让空串落到下一支，把
                // `queue_probe_supported` 永久置 false —— 整场执行静默退回关节差/固定限流。
                match probe {
                    Ok(state) if state.error_code.is_empty() || state.error_code == "0" => {
                        if state.queue <= max_queued && !state.queue_full {
                            std::thread::sleep(Duration::from_millis(cfg.queue_pass_sleep_ms));
                            return Ok(());
                        }
                    }
                    Ok(state) => {
                        // 控制器报了真报警：这不是"探针不可用"，不该永久降级——
                        // 保持探针开启，报警解除后队列判据立刻恢复。
                        if !*has_warned {
                            println!(
                                "[队列背压等待] get_motion_state 返回报警 0x{}（{}），本条判据暂不可用，先按关节差判",
                                state.error_code, state.error_msg
                            );
                            *has_warned = true;
                        }
                    }
                    Err(_) => {
                        queue_probe_supported = false;
                        println!("[队列背压等待] get_motion_state 不可用，退回关节差值/固定限流判据");
                    }
                }
            }
        }
        // UDP 分支：读关节状态，拿不到可用数据（推送过期/非有限数）则 None
        let current_q = match state_arc.read() {
            Ok(state) => {
                // 新鲜度只看 recv_at/is_fresh，不看数值：J1≈J2≈0 是合法姿态，
                // 按"关节角全 0"判无效会把零位附近的真实推送当成坏包丢掉。
                let fresh = state.is_fresh(Duration::from_millis(50)) && state.has_valid_joints();
                if fresh {
                    udp_fail_count = 0;
                    let q_deg: [f64; 6] = state.joint_actual_position[..6].try_into().unwrap();
                    Some(q_deg.map(|f| f.to_radians()))
                } else {
                    udp_fail_count += 1;
                    None
                }
            }
            Err(_) => {
                udp_fail_count += 1;
                None
            }
        };

        if let Some(current_q) = current_q {
            let mut max_diff: f64 = 0.0;
            for j in 0..6 {
                let diff = (target[j] - current_q[j]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            // 最大关节差不超过放行窗口 → 空一小会儿后放行（让插补器吃满当前指令）
            if max_diff <= max_delta {
                std::thread::sleep(Duration::from_millis(cfg.queue_pass_sleep_ms));
                return Ok(());
            }
        } else {
            // 没有状态推送时不能"睡一次就放行"（那等于没有背压）：
            // 先用 TCP 读一次实际关节角当判据，读不到才退回固定 10ms 限流。
            if !*has_warned {
                println!(
                    "[队列背压等待] 无状态推送（连续 {} 次无效），改用 TCP 读关节角做背压；TCP 也读不到时按 10ms 固定限流",
                    udp_fail_count
                );
                *has_warned = true;
            }
            match read_robot_state(robot) {
                Ok(q_tcp) => {
                    let mut max_diff: f64 = 0.0;
                    for j in 0..6 {
                        let diff = (target[j] - q_tcp[j]).abs();
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                    if max_diff <= max_delta {
                        std::thread::sleep(Duration::from_millis(cfg.queue_pass_sleep_ms));
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(cfg.queue_loop_sleep_ms.max(1)));
                    if start_time.elapsed() > max_wait {
                        anyhow::bail!(
                            "[队列背压等待] 无状态推送、TCP 判据也在 {:?} 内未推进，终止下发",
                            max_wait
                        );
                    }
                }
                Err(err) => {
                    // TCP 也不通：固定限流后放行，不阻塞轨迹执行
                    println!("[队列背压等待] 警告：TCP 读关节角失败（{}），按 10ms 限流放行", err);
                    std::thread::sleep(Duration::from_millis(10));
                    return Ok(());
                }
            }
        }

        // UDP 分支：执行超时断连保护
        if start_time.elapsed() > max_wait {
            anyhow::bail!(
                "[队列背压等待] 控制器执行滞后超过 {:?} 秒，可能触发保护，终止下发！",
                max_wait
            );
        }
        std::thread::sleep(Duration::from_millis(cfg.queue_loop_sleep_ms));
    }
}
