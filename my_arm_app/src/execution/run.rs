//! 轨迹执行内核（菜单 `6 实机执行` 的实现）。
//!
//! 菜单与流程编排在 `src/app/`；[`exec_file`] 负责一次完整执行：读盘校验（限位/dt 在
//! `load_traj` 阶段一起查）→ 方案选择（含 auto 逐段 automode）→ 前置检查（使能/报警/急停）
//! → 记录线程 → 逐段下发 → 统一收尾。
//! 全流程只有一份记录线程，覆盖全部分段与段间 wait。

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use libjaka::JakaA5;
use libjaka::types::RobotState;
use robot_behavior::behavior::*;

use crate::config::{SERVO_DT, config};
use crate::execution::{
    ExecCtx, LockExt, RecordGuard, calc_cartesian_for_jaka, exec_cartesian_blending,
    exec_ptp_direct, exec_servo_traj, load_traj, print_and_save_state, read_robot_state,
    reset_exec_state, start_record_thread, wait_until_target_reached, LoadedSegment,
};
use crate::public::utils::{PUSH_FRESH_MS, max_joint_diff};

/// 取一段的下发点：方案 1/2 用 `keys`（每点一条指令），方案 3 用 `points`（8ms 伺服流）。
pub fn segment_waypoints(seg: &LoadedSegment, scheme: &str) -> anyhow::Result<Vec<[f64; 6]>> {
    let wp: Vec<[f64; 6]> = if matches!(scheme, "1" | "2") {
        seg.keys.iter().map(|p| p.joints).collect()
    } else {
        seg.points.iter().map(|p| p.joints).collect()
    };
    anyhow::ensure!(
        !wp.is_empty(),
        "段 {} 在方案 {} 下没有可用轨迹点",
        seg.num,
        scheme
    );
    Ok(wp)
}

/// 可被 Ctrl+C 打断的等待（段间 wait 用）。
pub fn sleep_interruptible(secs: f64) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_secs_f64(secs);
    while Instant::now() < deadline {
        if crate::public::utils::abort_requested() {
            anyhow::bail!("等待期间收到 Ctrl+C");
        }
        let remain = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(remain.min(Duration::from_millis(100)));
    }
    Ok(())
}

/// 执行前置检查（安全门）。
///
/// 两条通道能查到的项**不一样**，这里必须把差异说清楚：
/// - `udp` = `Some`：10000 推送的新鲜快照，四项（保护停/急停/报警/使能）**都查**；
/// - `udp` = `None`：推送不可用，TCP 的 `state()`（`ArmState`）里**没有**这四项，
///   只能确认"读得到关节角"。此时逐项打印"未检查 / 需人工确认"，
///   不把"没查"说成"已查完"。
///
/// 不要用 `read_state()` 在这种情形下补一个快照：它读的是驱动缓存，推送断流后
/// 返回的是**旧值**，拿它检查四项等于假装检查过（`is_fresh` 也可能已经很旧）。
fn preflight(udp: Option<&RobotState>, tcp_joint_ok: bool) -> anyhow::Result<()> {
    match udp {
        Some(snapshot) => {
            anyhow::ensure!(
                !snapshot.protective_stop[0],
                "[主线程] 机器人处于保护性停止，拒绝执行"
            );
            anyhow::ensure!(!snapshot.emergency_stop[0], "[主线程] 急停被按下，拒绝执行");
            anyhow::ensure!(
                snapshot.error_code.is_empty() || snapshot.error_code == "0",
                "[主线程] 存在报警 0x{}（{}），请先执行 9（故障清除）",
                snapshot.error_code,
                snapshot.error_msg
            );
            anyhow::ensure!(
                snapshot.enabled[0],
                "[主线程] 机器人未使能，请先执行 1（上电使能）"
            );
            Ok(())
        }
        None => {
            anyhow::ensure!(tcp_joint_ok, "[主线程] TCP 读取关节角失败，拒绝执行");
            println!(
                "[主线程] 警告：状态推送（10000）不可用，TCP 通道只能读到关节角，\
                 以下四项安全门**本次未检查**，开动前请人工确认："
            );
            println!("         · 急停：未检查，需人工确认（菜单 3 查看状态，或看示教器急停按钮）");
            println!("         · 保护停：未检查，需人工确认（菜单 3 或示教器）");
            println!("         · 报警：未检查，需人工确认（菜单 3 或示教器）");
            println!("         · 使能：未检查，需人工确认（菜单 3 或示教器）");
            Ok(())
        }
    }
}

/// 执行一段：取点 → 起点偏差策略 → 按方案下发 → 段末 wait。
///
/// 起点策略：首段由主流程"运动到首段起点"；其余段只做**偏差检测**，
/// 偏差 ≤ `segment_start_tolerance` 静默通过；超出时按 `segment_start_auto_correct`
/// 决定自动补齐，还是打印偏差后停止执行（等待期间可能有工具作业，不能擅自移动）。
///
/// 为什么不再"问一句要不要补齐"：本函数在 `busy_guard` 生效期间运行，忙期从终端读到的
/// 任何一行都只被转成 `request_abort()`、**不进队列**（`public/input.rs`），
/// 在这里等确认会永久阻塞。所以策略只由配置决定，不再询问。
#[allow(clippy::too_many_arguments)]
pub fn exec_one_segment(
    robot: &Arc<Mutex<JakaA5>>,
    seg: &LoadedSegment,
    scheme: &str,
    cfg: &crate::config::ExecutionConfig,
    sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
    record_dir: &str,
    is_first: bool,
) -> anyhow::Result<()> {
    let waypoints = segment_waypoints(seg, scheme)?;
    let poses: Vec<[f64; 6]> = seg.keys.iter().filter_map(|p| p.pose).collect();
    let pose_slice: &[[f64; 6]] = if !poses.is_empty() && poses.len() == seg.keys.len() {
        &poses
    } else {
        &[]
    };
    let times: Vec<f64> = if seg.points.iter().all(|p| p.t.is_some()) {
        seg.points.iter().map(|p| p.t.unwrap()).collect()
    } else {
        (0..seg.points.len()).map(|i| i as f64 * SERVO_DT).collect()
    };

    if !is_first {
        let start = waypoints[0];
        let now = read_robot_state(robot)?;
        let worst = max_joint_diff(&start, &now);
        if worst <= cfg.segment_start_tolerance {
            println!(
                "[分段执行] 段 {} 起点偏差 {:.4} rad ≤ 阈值 {:.4}，静默通过",
                seg.num, worst, cfg.segment_start_tolerance
            );
        } else {
            println!(
                "[分段执行] 段 {} 起点偏差 {:.4} rad 超过阈值 {:.4}",
                seg.num, worst, cfg.segment_start_tolerance
            );
            if !cfg.segment_start_auto_correct {
                anyhow::bail!(
                    "[分段执行] 段 {} 起点偏差 {:.4} rad 超过阈值 {:.4}：已按 \
                     execution.segment_start_auto_correct=false 停止；\
                     需要自动补齐请把该配置改为 true",
                    seg.num,
                    worst,
                    cfg.segment_start_tolerance
                );
            }
            println!("[分段执行] segment_start_auto_correct=true，自动补齐");
            println!("[分段执行] 正在运动补齐到段起点...");
            wait_until_target_reached(robot, start, cfg)?;
        }
    }

    // 三个方案共用一份输入，各自在内部只取自己要的字段（见 `schemes::ExecCtx`）：
    // 加第四个方案时只需在下面的分派表加一行，不必再改这里的参数准备。
    let ctx = ExecCtx {
        robot,
        joints: &waypoints,
        poses: (!pose_slice.is_empty()).then_some(pose_slice),
        times: Some(&times),
        cfg,
        sample_sink,
        record_dir,
    };
    let result = match scheme {
        "1" => exec_ptp_direct(&ctx),
        "2" => exec_cartesian_blending(&ctx),
        "3" => exec_servo_traj(&ctx),
        other => anyhow::bail!("未知方案 {}（只支持 1~3）", other),
    };
    result?;

    if seg.wait > 0.0 {
        println!(
            "[分段执行] 段 {} 执行完，等待 {:.2} s（供工具作业）",
            seg.num, seg.wait
        );
        sleep_interruptible(seg.wait)?;
    }
    Ok(())
}

/// 执行一个轨迹文件（菜单 `6` 的完整流程）。
///
/// 参数：`file_arg` = 轨迹文件名（裸名按 `paths.planning_traj_json` 目录解析由入口层负责，这里只收路径字符串）；
/// `scheme_arg_in` = `Some("auto")` 或 `Some("1".."3")`，`None` = 默认方案 1。
pub fn exec_file(
    robot: &Arc<Mutex<JakaA5>>,
    file_arg: &str,
    scheme_arg_in: Option<&str>,
) -> anyhow::Result<()> {
    // 本函数自己探一次 10000 推送是否新鲜（判据 `PUSH_FRESH_MS`）；不可用时前置检查改走 TCP。
    let udp_available = robot.lock_ok().udp_is_fresh(PUSH_FRESH_MS);
    // 记录线程的取样通道由会话持有，与视觉端共用同一个。
    let sample_sink = crate::public::session::sample_sink()?;
    // 轨迹执行期间临时瘦身推送（10000 推送 8764B → 759B），由 RAII 守卫负责恢复：
    // 提前 return / panic 都不会漏恢复。
    let _push_guard = crate::execution::PushFieldGuard::new(&robot);
    // 配置快照：热重载已经在命令边界（`app::mod` 的 begin_command）做过一次，
    // 这里只取快照、不再重读盘，保证整条执行用的是同一套参数。
    let app_cfg = config();
    let cfg = app_cfg.execution.clone();
    let cfg_paths = app_cfg.paths.clone();
    {
        // 伺服参数只在这里从配置注入一次（组装本身在 public::session::servo_config）。
        let mut guard = robot.lock_ok();
        guard.set_servo_config(crate::public::session::servo_config(&cfg));
    }
    // 文件名与方案由入口层（`app/run.rs`）传入，本函数不做命令行分词。
    let file = file_arg.to_string();
    let scheme_arg: Option<String> = scheme_arg_in.map(|s| s.to_string());
    crate::public::utils::reset_stop_flag();
    reset_exec_state();

    let loaded = load_traj(&PathBuf::from(&file))?;
    // ---- 方案选择器（auto 逐段读 automode ；显式方案全段统一）----
    let auto = scheme_arg.as_deref() == Some("auto");
    let manual_scheme: String = match scheme_arg.as_deref() {
        Some("auto") => String::new(),
        Some(s) => {
            anyhow::ensure!(
                matches!(s, "1" | "2" | "3"),
                "[主线程] 未知方案 {}，只支持 1~3 或 auto",
                s
            );
            println!("[主线程] 手动方案：{}（全部 {} 段统一使用）", s, loaded.segments.len());
            s.to_string()
        }
        None => {
            println!("[主线程] 未指定方案，默认使用方案 1");
            "1".to_string()
        }
    };
    if auto {
        let fb = cfg.segment_auto_fallback;
        if fb == 0 {
            // 严格模式：任一段判不出就拒绝执行（"不猜"是历史约定）
            for seg in &loaded.segments {
                match seg.automode.as_deref() {
                    Some("1" | "2" | "3") => {}
                    other => anyhow::bail!(
                        "[主线程] 段 {} 没有可用的 automode（{}）：segment_auto_fallback=0，请用生成端重新生成，或在菜单里显式指定方案 `6 <文件> <1~3>`",
                        seg.num,
                        other.unwrap_or("字段缺失")
                    ),
                }
            }
            println!("[主线程] 自动方案：逐段按各自 automode 执行（无缺省回退）");
        } else {
            anyhow::ensure!(
                (1..=3).contains(&fb),
                "[主线程] segment_auto_fallback={} 非法（只允许 0~3）",
                fb
            );
            println!(
                "[主线程] 自动方案：逐段按各自 automode 执行，缺失/无效时回退方案 {}",
                fb
            );
        }
    }

    // ---- 全局静态检查 ----
    anyhow::ensure!(
        (loaded.dt - SERVO_DT).abs() <= 1e-9,
        "[主线程] 轨迹 dt={}s 与伺服周期 {}s 不一致：方案 3 的回放速度会被缩放 {:.1} 倍。\
         请把 planning.servo_dt 改成 0.008 后重新规划",
        loaded.dt, SERVO_DT, loaded.dt / SERVO_DT
    );
    // 逐点限位/有限值校验不在这里：`load_traj` 的 `validate_segments` 已经逐点查过
    // `points` 与 `keys`，而 `load_traj` 在进入本段之前就已经执行完毕。
    let udp_snapshot: Option<RobotState> = if udp_available {
        let snapshot = robot.lock_ok().read_state()?;
        if snapshot.is_fresh(Duration::from_millis(PUSH_FRESH_MS)) {
            Some(snapshot)
        } else {
            println!(
                "[主线程] 警告：UDP 快照不新鲜，改按 TCP 通道做最小检查（四项安全门仍需人工确认）"
            );
            None
        }
    } else {
        None
    };
    // 没有新鲜推送时只能确认"TCP 读得到关节角"，四项安全门由 `preflight` 明确标"未检查"。
    let tcp_joint_ok = match udp_snapshot.is_some() {
        true => true,
        false => robot.lock_ok().state().map(|s| s.joint.meas.q.is_some())?,
    };
    preflight(udp_snapshot.as_ref(), tcp_joint_ok)?;

    // ---- 首段起点：方案 1/2 用 keys，方案 3 用 points ----
    let first_scheme = if auto {
        loaded.segments[0]
            .automode
            .clone()
            .filter(|s| matches!(s.as_str(), "1" | "2" | "3"))
            .unwrap_or_else(|| cfg.segment_auto_fallback.max(1).to_string())
    } else {
        manual_scheme.clone()
    };
    let first_wp = segment_waypoints(&loaded.segments[0], &first_scheme)?;
    // FK 预热（记录线程第一次算位姿时才初始化 rsbullet 会阻塞几十毫秒）
    match calc_cartesian_for_jaka(&first_wp[0]) {
        Ok(p) => println!(
            "[主线程] FK 预热完成（首段起点位姿 X={:.3}mm, Y={:.3}mm, Z={:.3}mm）, R={:.3}°, P={:.3}°, Y={:.3}°",
            p[0], p[1], p[2], p[3], p[4], p[5]
        ),
        Err(e) => println!("[主线程] 警告：FK 预热失败，记录里的 pose_mm_deg 将写成 null：{}", e),
    }
    // 笛卡尔速度/加速度也乘 `global_scale`：
    // 关节速度由 `set_scale` 管、笛卡尔速度由这里管，**同一个倍率控制全部**。
    // `config.json` 里的基准值是硬件上限的一半（1750 mm/s、4000 mm/s²），
    // 乘 global_scale=0.2 后实际下发 350 mm/s、800 mm/s²。
    robot.lock_ok().set_scale(cfg.global_scale);
    robot.lock_ok().set_cartesian_speed(
        cfg.cartesian_speed_mm_s * cfg.global_scale,
        cfg.cartesian_acc_mm_s2 * cfg.global_scale,
    )?;
    println!(
        "[主线程] 速度倍率 global_scale={} → 笛卡尔 {:.0} mm/s / {:.0} mm/s²（基准 {:.0}/{:.0}）",
        cfg.global_scale,
        cfg.cartesian_speed_mm_s * cfg.global_scale,
        cfg.cartesian_acc_mm_s2 * cfg.global_scale,
        cfg.cartesian_speed_mm_s,
        cfg.cartesian_acc_mm_s2
    );
    println!("[主线程] 运动到首段起点...");
    let start = first_wp[0];
    if let Err(e) = wait_until_target_reached(&robot, start, &cfg) {
        anyhow::bail!("[主线程] 已取消轨迹下发: {}", e);
    }

    // ---- 记录线程在整个执行循环之外：一次记录全部分段 + 等待 ----
    // 记录文件名只标**方案**，不标段数：多段时若写成 `plan_multi4`，
    // 看文件名根本不知道用的哪个方案。不论几段都写方案号（auto 模式取首段方案）。
    let record_tag = first_scheme.clone();
    let state_arc = { robot.lock_ok().get_shared_state() };
    let auto_record_running = Arc::new(AtomicBool::new(true));
    let record_ready = Arc::new(AtomicBool::new(false));
    // 记录线程启动失败的原因（建文件/写头失败）
    let record_startup_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let auto_record_handle = start_record_thread(
        state_arc,
        robot.clone(),
        auto_record_running.clone(),
        &record_tag,
        loaded.tool_id,
        &cfg_paths.realtime_record_dir,
        &cfg,
        sample_sink.clone(),
        record_ready.clone(),
        record_startup_error.clone(),
    );
    let t0 = Instant::now();
    while !record_ready.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_millis(300) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut record_guard = RecordGuard::new(auto_record_running, auto_record_handle);
    // 启动失败不会"假装已开启"：误以为有记录，事后才发现文件不存在
    match record_startup_error.lock().ok().and_then(|g| g.clone()) {
        Some(err) => println!(
            "[主线程] 警告：实机关节数据记录未能开启（{}）；本次执行将没有记录文件",
            err
        ),
        None => println!(
            "[主线程] 已开启实机关节数据记录（{} 段，标签 {}）...",
            loaded.segments.len(),
            record_tag
        ),
    }

    // 执行期间把输入变成"中止"：`busy_guard` 让全局读线程把读到的任何一行
    // 转成 `request_abort()`（见 `public/input.rs`），执行端的关节轮询每帧检查
    // `abort_requested()`（`execution/robot_io.rs`），收到即 bail 停止本段。
    // `follow_menu` / `record_menu` 本来就是这套做法，实机执行这一路漏了。
    // 前端「⛔ 停止执行」发的是 `abort`：忙期任何一行都算中止；空闲时它是无效命令，
    // 不会像空行那样被 `prompt::line` 当"取默认值"。
    let busy = crate::public::input::busy_guard();

    let run_start = Instant::now();
    let mut exec_result: anyhow::Result<()> = Ok(());
    for (idx, seg) in loaded.segments.iter().enumerate() {
        let scheme = if auto {
            match seg.automode.as_deref() {
                Some(s @ ("1" | "2" | "3")) => s.to_string(),
                other => {
                    let fb = cfg.segment_auto_fallback;
                    println!(
                        "[主线程] 段 {} 没有可用 automode（{}）→ 缺省回退方案 {}",
                        seg.num,
                        other.unwrap_or("字段缺失"),
                        fb
                    );
                    fb.to_string()
                }
            }
        } else {
            manual_scheme.clone()
        };
        println!(
            "\n[主线程] ===== 第 {}/{} 段（num={}, 模式 {}）→ 方案 {} =====",
            idx + 1,
            loaded.segments.len(),
            seg.num,
            // mode 是生成方式链
            seg.mode.join("+"),
            scheme
        );
        if scheme == "1" && loaded.segments.len() > 1 {
            println!(
                "[主线程] 提示：方案 1 只保证段末点，本段的段内路径形状会被丢弃"
            );
        }
        match exec_one_segment(
            &robot, seg, &scheme, &cfg,
            sample_sink.clone(), &cfg_paths.realtime_record_dir, idx == 0,
        ) {
            Ok(()) => {}
            Err(e) => {
                exec_result = Err(e);
                break;
            }
        }
    }

    record_guard.stop();
    // 记录停了就立刻放开输入，否则用户回菜单后的第一次回车会被当"中止"吃掉。
    drop(busy);
    println!("[主线程] 实机关节数据记录结束，数据已自动保存。");
    // 逐帧诊断在**整条轨迹**（全部段）跑完后统一落一个 CSV。
    crate::execution::flush_servo_diag();

    match &exec_result {
        Ok(_) => {
            println!(
                "[主线程] 全部 {} 段执行成功，共耗时 {:.3?} 秒（含段间等待）。",
                loaded.segments.len(),
                run_start.elapsed()
            );
            if let Err(e) = print_and_save_state(&robot, &cfg_paths.current_state_json) {
                println!("[主线程] 读取状态失败 {}", e);
            }
        }
        Err(e) => {
            println!("[主线程] 轨迹执行失败，原因如下: \n{}", e);
            if let Ok(q_end) = read_robot_state(&robot) {
                println!("[主线程] 当前关节位置（弧度）: {:.3?}", &q_end);
                println!(
                    "[主线程] 当前关节位置（角度）: {:.3?}",
                    q_end.iter().map(|&rad| rad * 180.0 / std::f64::consts::PI).collect::<Vec<_>>()
                );
            }
        }
    }
    // 失败必须返回给入口层：只打印不返回时，菜单与批处理脚本都会把它当成成功。
    // `app::run` 的 `6` 分支交给菜单框架统一打印（"命令失败"），程序不退出。
    exec_result
}
