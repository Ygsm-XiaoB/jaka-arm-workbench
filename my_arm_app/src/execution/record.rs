//! 实机记录线程：把采样写成JSON，并带末端位姿。
//!
//! 两条不变量：
//! - **每包都落**：判据是"新包到了"（`RobotState::recv_at` 变了），不是"值变没变"，
//!   也不再有 1s 心跳。时间戳取包到达时刻，才与真实采样时刻一一对应，
//!   分析端 `resample_step = 0`（自动）才有意义。
//! - 位姿是附属品：每个样本做一次 FK，失败写 `null`，绝不因为位姿拖垮关节记录。
//!
//! 单位：`joint_rad` / `joint_cmd_rad` 为 rad，`pose_mm_deg` 为 `[X,Y,Z(mm), RX,RY,RZ(deg)]`，
//! `t` 为相对第一个写出样本的秒数。
//!
//! 结构（线程体只做编排，三段各一个私有函数）：
//! 1. [`open_record_file`]：建文件、写文件头、与主线程握手；
//! 2. [`record_loop`]：采样循环（推送缓存 / `sample_sink` / 主动查询三条来源）；
//! 3. [`finish_record`]：收尾统计（落后比例、开环标记、降级采样计数）。

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use libjaka::JakaA5;
use libjaka::types::RobotState;

use super::cmd_channel::{cmd_sink, skip_stats};
use super::fk::{calc_cartesian_for_jaka, continuous_euler_deg};
use super::robot_io::push_joints_rad;
use super::statics::SERVO_OPEN_LOOP;
use crate::config::ExecutionConfig;
use crate::public::utils::SAMPLE_FRESH_MS;

/// 启动后台线程，定时读取实机状态并写入 JSON，优先通过 UDP 广播读取，失败后降级为 TCP。
/// 虚拟实机只允许一条 TCP 连接（开第二条会把第一条踢掉，实测直接断链），
/// 所以记录线程不能自建连接；只消费运动主线程推进来的采样（角度 `JakaRobot::push_sample`）。
/// 主线程在 `move_to` 等待到位、`servo_stream` 伺服透传时都会顺带 push。
pub fn start_record_thread(
    state_arc: Arc<std::sync::RwLock<RobotState>>,
    robot: Arc<Mutex<JakaA5>>,
    running: Arc<AtomicBool>, 
    file_tag: &str,  
    // 本次执行使用的工具编号，只写进记录文件头（不改任何控制语义）
    tool_id: u8,
    record_dir: &str, 
    cfg: &ExecutionConfig,
    sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
    ready: Arc<AtomicBool>,
    // 启动失败原因（建文件 / 写文件头失败）。不能只在线程里 println，
    // 否则主线程照样打印"已开启记录"，用户无从察觉文件其实没生成。
    startup_error: Arc<Mutex<Option<String>>>,
) -> thread::JoinHandle<()> {
    let file_tag = file_tag.to_string();
    let record_dir = record_dir.to_string();
    let sampling_period_udp = cfg.record_sampling_period_udp;
    let sampling_period_tcp = cfg.record_sampling_period_tcp;

    thread::spawn(move || {
        //"边采边写"，每秒flush 一次，防止程序崩溃/断电等于整段数据丢失，最多丢 1 秒数据
        let tick_period_udp = std::time::Duration::from_millis(sampling_period_udp);// 默认按8ms（125Hz）周期采样
        let tick_period_tcp = std::time::Duration::from_millis(sampling_period_tcp);// 降级 tcp 后周期采样
        // 建文件 + 写文件头 + 握手；失败时原因已写进 `startup_error`，主线程负责提示"记录未开启"。
        let Some((mut writer, file_path)) = open_record_file(
            &record_dir,
            &file_tag,
            tool_id,
            sampling_period_udp,
            &ready,
            &startup_error,
        ) else {
            return;
        };
        // 采样循环：三条来源（推送缓存 / 主线程推送样本 / 主动查询）都原地落盘。
        let stats = record_loop(
            &state_arc,
            &robot,
            &running,
            &sample_sink,
            &mut writer,
            tick_period_udp,
            tick_period_tcp,
        );
        // 收尾统计：落后比例、开环标记、降级采样计数
        finish_record(&mut writer, &file_path, &stats);
    })
}

/// 建记录文件并写 schema 头，成功后与主线程握手（`ready`）。
///
/// 失败（建文件 / 写头）时把原因写进 `startup_error` 并**仍然**置 `ready`：
/// 主线程在等这个握手，卡住它等于把"没有记录"变成"执行卡在起跑线"。
/// 返回 `None` 表示线程应当直接结束。
fn open_record_file(
    record_dir: &str,
    file_tag: &str,
    tool_id: u8,
    sampling_period_udp: u64,
    ready: &Arc<AtomicBool>,
    startup_error: &Arc<Mutex<Option<String>>>,
) -> Option<(std::io::BufWriter<File>, PathBuf)> {
    // 文件名带时间戳：同一方案多次执行不会互相覆盖。
    // 格式「`record_` + 6 位日期 + 6 位时间 + `_plan_` + 方案标签」：
    //   有方案标签：`record_261106201530_plan_2.json`
    //   无方案标签（`file_tag` 为空）：`record_261106201530.json`
    // 时间是**本地时间（UTC+8）**（与 servo_diag 的文件名同源）。
    let stamp = crate::public::utils::now_stamp_compact();
    let file_path = if file_tag.is_empty() {
        PathBuf::from(&record_dir).join(format!("record_{}.json", stamp))
    } else {
        PathBuf::from(&record_dir).join(format!("record_{}_plan_{}.json", stamp, file_tag))
    };
    let file = match File::create(&file_path) {
        Ok(file) => file,
        Err(err) => {
            println!("[实机状态记录] 无法创建 {}: {}", file_path.display(), err);
            // 把原因交给主线程（它负责提示"记录未开启"）
            if let Ok(mut slot) = startup_error.lock() {
                *slot = Some(format!("创建记录文件失败: {}", err));
            }
            ready.store(true, Ordering::SeqCst);
            return None;
        }
    };
    let mut writer = std::io::BufWriter::new(file);
    // 记录文件加 schema 字段（对象格式），
    // 分析端按 `schema` 校验，不再靠 `#[serde(default)]` 猜旧格式。
    // 文件头同时写 `tool_id`：分析端据此选工具变换（缺失=0）。
    if writeln!(
        writer,
        "{{\"schema\": 2, \"tool_id\": {}, \"points\": [",
        tool_id
    )
    .is_err()
    {
        println!("[实机状态记录] 写入文件头失败 {}", file_path.display());
        // 同上：让主线程知道"没有记录"
        if let Ok(mut slot) = startup_error.lock() {
            *slot = Some(format!("写入记录文件头失败: {}", file_path.display()));
        }
        ready.store(true, Ordering::SeqCst);
        return None;
    }
    println!(
        "[实机状态记录] 开始实时记录关节数据.. (采样周期 {}ms, 文件 {})",
        sampling_period_udp,
        file_path.display()
    );
    // 握手：文件已建好并写好文件头，主线程可以开始执行了
    ready.store(true, Ordering::SeqCst);
    Some((writer, file_path))
}

/// 采样循环的结果，交给 [`finish_record`] 写收尾统计。
struct RecordStats {
    /// 实际落盘的样本数
    count: usize,
    /// 中途写盘是否失败过（记录不完整）
    write_failed: bool,
    /// 降级到 TCP 后，主线程推送样本贡献的帧数
    cnt_sink: usize,
    /// 降级到 TCP 后，主动查询贡献的帧数
    cnt_query: usize,
}

/// 采样循环：按 UDP（推送缓存）采样，持续无效时降级为 TCP（推送样本 + 主动查询）。
///
/// 时间基准取下面写出循环里的 `t_base`（第一个写出的样本时刻），
/// 不能用"记录线程启动时刻"（会因残留样本被 clamp 成 0）。
fn record_loop(
    state_arc: &Arc<std::sync::RwLock<RobotState>>,
    robot: &Arc<Mutex<JakaA5>>,
    running: &Arc<AtomicBool>,
    sample_sink: &Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
    writer: &mut std::io::BufWriter<File>,
    tick_period_udp: Duration,
    tick_period_tcp: Duration,
) -> RecordStats {
    let mut use_tcp = false; // TCP 降级标志
    // 降级后两类数据来源的计数：只在记录结束时汇总打印一行，
    // 降级开始时仍由"UDP 持续无效，自动降级为 TCP 读取"提示一次。
    let mut cnt_sink = 0usize;
    let mut cnt_query = 0usize;
    let mut udp_fail_count = 0; // UDP 连续失败计数
    let mut udp_ever_ok = false; // UDP 是否曾经成功过（虚拟实机从不广播）
    let mut count = 0usize;
    let mut first = true;
    let mut last_flush = std::time::Instant::now();
    let mut write_failed = false;
    let mut warned_no_cmd = false; // "q_cmd 暂用实际值"的告警只打一次
    // 记录时间基准：以第一个写出的样本为准
    let mut t_base: Option<Instant> = None;
    // TCP 采样的固定网格节拍（降级到 TCP 后第一次使用时初始化）
    let mut next_tick: Option<Instant> = None;
    // 位姿欧拉角的连续性状态（跨 ±π / 支路切换时选最近的那一支）
    let mut prev_pose_euler: Option<[f64; 3]> = None;
    // **每包都落**：记下"已落盘的最新推送包到达时刻"。
    // 用"包到了没有"判新包，而不是判"值是否变化"——推送本身就是一包一帧（控制器可配 8ms 一包），
    // 值相同也可能是新包；按值判断会把它吞掉，把采样间隔从 8~20ms 拉到 24.9ms 且不均匀。
    // 判据用 `RobotState::recv_at` 而不是 `RobotState::seq`：驱动层每包都是
    // "新构造的 `RobotState`（`seq=0`）+ `touch()`（seq→1）"再整体覆盖共享状态
    // （`robot_state.rs::state_from_json` / `network.rs::state_connect`），
    // 所以 `seq` 恒等于 1 —— 用 `seq` 判新包时记录端只会在第一包落一帧，之后永远不落。
    // `recv_at` 在 `touch()` 里每包刷新成当前时刻， 因此"变了就是新包"。
    let mut last_recv_at: Option<std::time::Instant> = None;

    // 丢弃"记录开始之前"攒下的样本（运动到起点那一段），
    // 否则它们的时间戳会全部被 saturating_duration_since clamp 成 0。
    if let Ok(mut g) = sample_sink.lock() {
        g.clear();
    }

    // 记录线程也响应中止请求，避免 Ctrl+C 后线程卡位
    while running.load(Ordering::SeqCst) && !crate::public::utils::abort_requested() {
        let tick_start = std::time::Instant::now();
        // 一批样本：(采样时刻, 关节角)
        let mut batch: Vec<(Instant, [f64; 6])> = Vec::new();
        if !use_tcp { // 读取 UDP 共享内存（极速、无锁竞争）
            if let Ok(state) = state_arc.read() {
                // 新鲜度只看 recv_at/is_fresh，不看数值：J1≈J2≈0 是合法姿态，
                // 按"关节角全 0"判无效会把零位附近的真实推送当成坏包丢掉。
                // 这组数能不能用由驱动层判（非有限数才算坏），这一处不再自己写判据。
                if let Some(q_rad) = push_joints_rad(&state, Duration::from_millis(SAMPLE_FRESH_MS)) {
                    udp_fail_count = 0; // 成功则重置
                    udp_ever_ok = true;
                    // **每包都落**：`recv_at` 变了才取这一帧（一个推送包一帧），
                    // 时间戳用**包到达时刻** `recv_at`，而不是这里的 `Instant::now()`
                    // —— 后者会被记录线程的调度耽误 1~10ms，直接污染差分分母。
                    // 控制器 `port10000_delay_ms` 可配 8ms，因此采样间隔等于推送周期（8~20ms）。
                    if state.recv_at != last_recv_at {
                        let arrived = state.recv_at.unwrap_or_else(Instant::now);
                        last_recv_at = state.recv_at;
                        batch.push((arrived, q_rad));
                    }
                } else {
                    udp_fail_count += 1;
                    // 无 UDP/TCP 10000端口广播 ：只要从未成功过，连续 5 次（约40ms）就立刻降级，不必等 400ms 把开头的数据全丢掉。
                    let threshold = if udp_ever_ok { 50 } else { 5 };
                    if udp_fail_count >= threshold {
                        println!("[实机状态记录] UDP/TCP 10000端口广播持续无效，自动降级为 TCP 读取（采样周期 {} ms…）", tick_period_tcp.as_millis());
                        use_tcp = true;
                    }
                }
            }
            // 读取时间补偿
            let elapsed = tick_start.elapsed();
            if elapsed < tick_period_udp  {
                thread::sleep(tick_period_udp - elapsed);
            }
        } else { // 降级 TCP 读取：消费主线程推来的全部样本；没有样本时按"请求时刻 + RTT/2"补一帧
            // 降级后有两类数据来源，但**不逐条打印**（只在降级开始时打印一次，
            // 由上面的"UDP 持续无效，自动降级为 TCP 读取"那条负责），这里只做计数，
            // 记录结束时由"降级采样统计"一行统一给出。
            //   · 「主线程推送样本」：阻塞式运动（`run_blocking_move`）在等位时每 10 ms 调
            //     `get_data()`，顺手把 `joint_actual_position` 推进 `sample_sink`（走 10001）；
            //   · 「主动查询」：主线程没在等位时，记录线程自己发 `get_joint_pos`（也走 10001，
            //     8 ms 网格，RTT 超过 2 个周期就丢弃；拿不到机器人锁时本周期跳过）。
            let mut used_sink = 0usize;
            if let Ok(mut guard) = sample_sink.lock() {
                used_sink = guard.len();
                batch.append(&mut guard);
            }
            if batch.is_empty() {
                // TCP 采样的时间戳校正：
                // 不能用"读到之后"的 `Instant::now()` 当采样时刻——位置对应的是
                // "发请求时"控制器里的值，而 `get_joint_pos` 往返有 2~10ms 抖动，
                // 于是差分分母被污染（速度误差可达 ±50%，表现为梳齿）。
                // 口径：t_sample = t_send + rtt/2；rtt 过大的帧直接丢弃。
                let t_send = Instant::now();
                if let Ok(mut r) = robot.try_lock() {
                    if let Ok(state) = r.get_joint_pos_lightweight() {
                        let t_read = Instant::now();
                        let rtt = t_read.duration_since(t_send);
                        // 超过 2 个采样周期的往返说明这一帧的时刻不可信，丢弃
                        if rtt <= tick_period_tcp * 2 {
                            batch.push((t_send + rtt / 2, state));
                        }
                    }
                }
            }
            // 只计数：拿到推送样本记 sink，否则本次查询落了一帧记 query
            if used_sink > 0 {
                cnt_sink += used_sink;
            } else if !batch.is_empty() {
                cnt_query += 1;
            }
            // 固定网格节拍：按采样周期的整数倍推进（next_tick += period），
            // 而不是"读完后 sleep"——后者会把每次的 rtt 都累加进周期，
            // 采样间隔在 8~24ms 之间漂移。
            let period = tick_period_tcp;
            let nt = next_tick.get_or_insert_with(|| Instant::now() + period);
            *nt += period;
            let now = Instant::now();
            if *nt > now {
                thread::sleep(*nt - now);
            } else {
                // 落后超过一个周期（如抢锁失败/系统卡顿）：重置网格，避免连续追赶
                *nt = now + period;
            }
        }

        // **每包都落**：三个采样来源（推送缓存 / `sample_sink` / 主动查询）
        // 都按"包到了就写一帧"落盘（判据与理由见本函数开头 `last_recv_at` 那段）。
        for (sample_at, q) in batch {
            // 以第一个写出的样本为基准，即使有运动到起点时的残留样本也能得到单调时间轴。
            let base = *t_base.get_or_insert(sample_at);
            let t = sample_at.saturating_duration_since(base).as_secs_f64();
            // q_cmd 必填：取最近一次下发的目标，还没下发过指令时退化为实际值（并只告警一次）。
            let q_cmd = match cmd_sink().lock().ok().and_then(|g| *g) {
                Some(cmd) => cmd,
                None => {
                    if !warned_no_cmd {
                        println!("[实机状态记录] 尚未记录到下发指令，q_cmd 暂用实际值填充");
                        warned_no_cmd = true;
                    }
                    q
                }
            };
            // 每个样本做一次 FK（≈0.1~0.3ms，占 8ms 周期约 2%），
            // 失败就写 null，绝不因为位姿拖垮关节记录。
            let pose_text = match calc_cartesian_for_jaka(&q) {
                Ok(p) => {
                    let euler = continuous_euler_deg(prev_pose_euler, [p[3], p[4], p[5]]);
                    prev_pose_euler = Some(euler);
                    Some(format!(
                        "[{:.4}, {:.4}, {:.4}, {:.4}, {:.4}, {:.4}]",
                        p[0], p[1], p[2], euler[0], euler[1], euler[2]
                    ))
                }
                Err(_) => None,
            };
            // 直接写进 BufWriter，只对位姿那一小段做一次 format!（整行 format! 会每样本两次分配）。
            // 字节格式：样本行以 ","（非首个）或 "  {" 开头、以换行结尾。
            let written = write_sample(writer, first, t, &q, &q_cmd, pose_text.as_deref());
            if written.is_err() {
                write_failed = true;
                break;
            }
            first = false;
            count += 1;
            if last_flush.elapsed() >= Duration::from_secs(1) {
                let _ = writer.flush();
                last_flush = std::time::Instant::now();
            }
        }
    }

    RecordStats {
        count,
        write_failed,
        cnt_sink,
        cnt_query,
    }
}

/// 写一帧样本（键名 `joint_rad` / `joint_cmd_rad` 见本模块头的单位说明）。
fn write_sample(
    writer: &mut std::io::BufWriter<File>,
    first: bool,
    t: f64,
    q: &[f64; 6],
    q_cmd: &[f64; 6],
    pose_text: Option<&str>,
) -> std::io::Result<()> {
    if !first {
        write!(writer, ",")?;
    }
    // 键名 `joint_rad` / `joint_cmd_rad`：单字母键看不出是弧度还是角度、
    // 是实测还是指令，外部脚本（Python）读 JSON 时最容易搞混。
    // schema 仍为 2；分析端只认这两个键名，不再兼容旧的 `q` / `q_cmd`。
    write!(
        writer,
        "  {{\"t\": {:.4}, \"joint_rad\": [{:.8}, {:.8}, {:.8}, {:.8}, {:.8}, {:.8}], ",
        t, q[0], q[1], q[2], q[3], q[4], q[5]
    )?;
    write!(
        writer,
        "\"joint_cmd_rad\": [{:.8}, {:.8}, {:.8}, {:.8}, {:.8}, {:.8}], ",
        q_cmd[0], q_cmd[1], q_cmd[2], q_cmd[3], q_cmd[4], q_cmd[5]
    )?;
    match pose_text {
        Some(pose) => write!(writer, "\"pose_mm_deg\": {}", pose)?,
        None => write!(writer, "\"pose_mm_deg\": null")?,
    }
    write!(writer, "}}\n")
}

/// 收尾统计：补齐 JSON 结尾，写落后比例与开环标记，打印记录结果。
fn finish_record(
    writer: &mut std::io::BufWriter<File>,
    file_path: &PathBuf,
    stats: &RecordStats,
) {
    // 把方案 3 的落后比例写进记录文件（`skipped_points` = 因落后未逐点下发的点数累计），
    // 分析端可以据此判断"这条记录的实际路径是否已经明显切角"。
    // JSON 结构：{"schema":2, "points":[...], "skipped_points":N, "total_points":M, "skipped_ratio":r}
    let skip_extra = match skip_stats().lock().ok().and_then(|g| *g) {
        Some((skipped, total)) if total > 0 => format!(
            ", \"skipped_points\": {}, \"total_points\": {}, \"skipped_ratio\": {:.4}",
            skipped,
            total,
            skipped as f64 / total as f64
        ),
        _ => String::new(),
    };
    let open_loop_extra = if SERVO_OPEN_LOOP.load(Ordering::SeqCst) {
        ", \"servo_open_loop\": true"
    } else {
        ""
    };
    let _ = writeln!(writer, "\n]{}{} }}", skip_extra, open_loop_extra);
    let _ = writer.flush();
    if stats.write_failed {
        println!("[实机状态记录] 写入失败，记录不完整: {}", file_path.display());
    }
    // 降级路径的收尾统计：一眼看清「主线程推送」/「主动查询」各贡献了多少帧
    if stats.cnt_sink > 0 || stats.cnt_query > 0 {
        println!(
            "[实机状态记录] 降级采样统计：主线程推送样本 {} 帧 / 主动查询 {} 帧",
            stats.cnt_sink, stats.cnt_query
        );
    }
    println!(
        "[实机状态记录] 实时记录已停止，共 {} 个点保存到 {}",
        stats.count,
        file_path.display()
    );
}

/// 记录线程的 RAII 守卫
/// 保证无论以何种方式退出，记录线程都会被通知停止并回收，不会泄漏线程
pub struct RecordGuard {
    pub(crate) running: Arc<AtomicBool>,
    pub(crate) handle: Option<thread::JoinHandle<()>>,
}

impl RecordGuard {
    pub fn new(running: Arc<AtomicBool>, handle: thread::JoinHandle<()>) -> Self {
        Self { running, handle: Some(handle) }
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            if let Err(err) = handle.join() {
                println!("[实机状态记录] 记录线程异常退出 {:?}", err);
            }
        }
    }
}

impl Drop for RecordGuard {
    fn drop(&mut self) {
        self.stop();
    }
}
