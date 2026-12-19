//! 机械臂会话：**全进程唯一一条 10001 连接**。
//!
//! 协议 §3.1 规定 10001 **只允许一个客户端，后连的立即替代前一个**：任何模块再自己
//! `JakaA5::new()` 都会把别人踢下线，表现为"某个端静默失效"。所有端一律经 [`session`]
//! 取同一个 `Arc<Mutex<JakaA5>>`。
//!
//! 连接是**惰性**的：`5 仿真预览` / `8 数据分析` 不需要机械臂，现场没接也不该起不来。
//! 建连失败必须是**可读错误**而不是 panic：先探 10000 端口做快速失败，
//! 建连后再查驱动记下的命令通道（10001）失败原因——两处都不通就返回 anyhow 错误回菜单。

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use libjaka::JakaA5;

use crate::config::config;
use crate::public::utils::{LockExt, PUSH_FRESH_MS};

pub struct Session {
    pub robot: Arc<Mutex<JakaA5>>,
    /// 记录线程的取样通道：控制器只允许一个 TCP 连接，记录线程不能自己连，
    /// 由运动主线程把实际关节角推进来。
    pub sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>>,
}

static SESSION: OnceLock<Session> = OnceLock::new();

/// 取会话（首次调用时建连）。连接失败**不缓存**，下次命令会重试。
pub fn session() -> anyhow::Result<&'static Session> {
    if let Some(s) = SESSION.get() {
        return Ok(s);
    }
    let s = Session::connect()?;
    // 并发下可能已被别的线程塞进去；无论谁赢，取已有的那份
    let _ = SESSION.set(s);
    SESSION.get().ok_or_else(|| anyhow::anyhow!("会话初始化失败"))
}

/// 便利函数：拿 `Arc` 副本（所有端都按 `&Arc<Mutex<JakaA5>>` 传参）。
pub fn robot() -> anyhow::Result<Arc<Mutex<JakaA5>>> {
    Ok(session()?.robot.clone())
}

pub fn sample_sink() -> anyhow::Result<Arc<Mutex<Vec<(Instant, [f64; 6])>>>> {
    Ok(session()?.sample_sink.clone())
}

impl Session {
    fn connect() -> anyhow::Result<Self> {
        let app_cfg = config();
        let cfg = app_cfg.execution.clone();
        // 建连前先探一次 10000 端口。
        //
        // 为什么还要探：`JakaA5::new` 只是起后台线程 + 建 10001 连接，800ms 内连
        // 10000 都不通说明控制器根本不在线，先失败能省掉后面 300ms 的推送等待；
        // 这一层是"快速失败"，不是唯一防线（下面还会查 10001 的建连结果）。
        if !probe_port(&cfg.jaka_ip, 10000, 800) {
            anyhow::bail!(
                "连不上控制器 {}（10000 端口 {}ms 内无响应）：请确认机械臂已上电、网线连通、\
                 config.execution.jaka_ip 正确",
                cfg.jaka_ip,
                800
            );
        }
        let robot_raw = JakaA5::new(&cfg.jaka_ip);
        // `JakaA5::new` 的签名固定为 `-> Self`，建连失败既不 panic 也不返回错误，
        // 只把原因记在驱动里（`connection_error()`）。这里必须把它读出来：
        // 探测通过但 10001 仍连不上（控制器只放行一个客户端、端口被别的进程占着、
        // 网线在 800ms 窗口后掉了）时，宁可返回错误让菜单提示重连，
        // 也不要交出一个"每条命令都报链路错误"的空会话。
        //
        // 不再额外调 `libjaka::try_connect` 做 10001 预检：那条连接连上就断，
        // 而 10001 是"后连替代前连"，多连一条会把真正在用的那条踢下线。
        if let Some(err) = robot_raw.connection_error() {
            anyhow::bail!(
                "连不上控制器 {}：{}（请确认机械臂已上电、网线连通、config.execution.jaka_ip 正确）",
                cfg.jaka_ip,
                err
            );
        }
        let robot = Arc::new(Mutex::new(robot_raw));
        let sample_sink: Arc<Mutex<Vec<(Instant, [f64; 6])>>> = Arc::new(Mutex::new(Vec::new()));
        {
            let mut guard = robot.lock_ok();
            guard.set_servo_config(servo_config(&cfg));
            guard.set_sample_sink(Some(sample_sink.clone()));
            // 断一次"控制器工具坐标系必须为 0"：
            // 程序内部 FK 一律法兰口径，控制器若残留非 0 工具坐标系就成了双基准。
            // 只告警不中断（未使能时该只读命令可能不可用）。
            match guard.curr_tool_id() {
                Ok(0) => {}
                Ok(id) => println!(
                    "[会话] 警告：控制器工具坐标系 tool_id={id}（应为 0）。\
                     程序内部 FK 是法兰口径，二者构成双基准——请先把示教器工具坐标置 0 再跑轨迹。"
                ),
                Err(err) => println!("[会话] 提示：查询工具坐标系失败（{err}），已跳过双基准检查"),
            }
        }
        // 探一次"状态推送到了没有"（控制器在 TCP 10000 上约 20ms 推一包）。
        std::thread::sleep(Duration::from_millis(300));
        let push_ok = robot.lock_ok().udp_is_fresh(PUSH_FRESH_MS);
        if push_ok {
            println!("[会话] 状态推送正常（TCP 10000 有数据）");
        } else {
            // 顺手把驱动记下的连接原因讲清楚：没有推送可能是"连不上"，
            // 也可能是"连上了但控制器没在推"，这两种现场的处置完全不同。
            match robot.lock_ok().state_connection_error() {
                Some(err) => println!(
                    "[会话] 警告：状态通道（10000）连不上（{err}），静态检查走 TCP，记录改走 TCP/轮询采样"
                ),
                None => println!(
                    "[会话] 警告：300ms 内没有收到状态推送，静态检查走 TCP，记录改走 TCP/轮询采样"
                ),
            }
        }
        Ok(Self { robot, sample_sink })
    }
}

/// 由 `execution` 段组装驱动侧的 `ServoConfig`（**全项目唯一出处**）。
///
/// 以前这份 6 字段的组装在"建连 / 执行前 / 一个没人调的函数"里各写了一遍，改一个字段
/// 要改三处、漏一处就是"参数没生效但看起来生效了"。新增字段只改这里。
pub fn servo_config(cfg: &crate::config::ExecutionConfig) -> libjaka::ServoConfig {
    libjaka::ServoConfig {
        tracking_window: cfg.servo_tracking_window,
        tracking_timeout_ms: cfg.servo_tracking_timeout_ms,
        drain_tolerance: cfg.servo_drain_tolerance,
        drain_timeout_secs: cfg.servo_drain_timeout_secs,
        enter_delay_ms: cfg.servo_enter_delay_ms,
        step_budget_ratio: cfg.servo_step_budget_ratio,
    }
}

/// TCP 端口可达性预检（不含协议语义，连上就断）。
///
/// 只用来"提前失败"：控制器不在线时立刻给出可读错误，而不是等后面的建连与 300ms 推送采样。
fn probe_port(ip: &str, port: u16, timeout_ms: u64) -> bool {
    use std::net::{TcpStream, ToSocketAddrs};
    let addr = format!("{ip}:{port}");
    let Ok(mut addrs) = addr.to_socket_addrs() else {
        return false;
    };
    match addrs.next() {
        Some(a) => TcpStream::connect_timeout(&a, Duration::from_millis(timeout_ms)).is_ok(),
        None => false,
    }
}
