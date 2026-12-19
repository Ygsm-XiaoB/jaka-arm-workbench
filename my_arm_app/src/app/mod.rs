//! 一级菜单与分派：整机的唯一入口。
//!
//! `examples/arm_app.rs` → [`run`] → 本模块按菜单项分派到 `app/*`，
//! 具体流程在四端模块里（`planning` / `execution` / `vision` / `analysis`）。
//!
//! 12 项一级菜单：1 上电使能 / 2 基础标定 / 3 状态读取 / 4 轨迹制作 / 5 仿真预览 /
//! 6 实机执行 / 7 仿真同步 / 8 数据分析 / 9 故障清除 / 10 去使能下电 / r 位姿复位 / q 退出。
//! 需要 10001 连接的是 1 / 2（四项都要）/ 3 / 4.2 / 6 / 7 / 9 / 10 / r；
//! 5 仿真预览、8 数据分析、4.1 手工规划不连控制器、直接能跑；
//! 4.3 工序文件同样不连控制器，但要有 `process_targets.json`（面由 2.4 / 3.2 建、点位由 3.3 给），
//! 文件里没有 `surface` 就当场报错。
//!
//! 分层：`app` 只允许 `use` 四端与 `public`；任何端都**不许** `use crate::app`。

pub mod analysis;
pub mod calib;
pub mod make;
pub mod mirror;
pub mod power;
pub mod reset;
pub mod run;
pub mod status;

use crate::config::config;
use crate::public::menu::Menu;

use std::sync::atomic::{AtomicU8, Ordering};

/// 本次进程的**建议退出码**：0 = 正常，2 = 分析有超限（批处理 / CI 用）。
///
/// 只是"记一笔"，不 `exit`：`analysis` 内部有绘图缓冲与写盘，跳过析构会丢图
/// （`analysis::run` 的注释写了为什么它自己不 `exit`）。`main` 在菜单返回后读取它。
static SUGGESTED_EXIT_CODE: AtomicU8 = AtomicU8::new(0);

/// 取建议退出码（`main` 用；未设置过时为 0）。
pub fn suggested_exit_code() -> u8 {
    SUGGESTED_EXIT_CODE.load(Ordering::Relaxed)
}

/// `spec_traj.json` 导入用的子进程入口：跳过一级菜单，直接跑「4.1 手工规划」。
///
/// 由 `planning::spec_import` 以同一 exe + 喂 stdin 起子进程，并用 `--internal-planning`
/// 命中这里（见 `examples/arm_app.rs` 的 `main`）。不越过菜单的话，菜单的读行会把导入序列吃光。
pub fn run_planning_only() -> anyhow::Result<()> {
    make::manual_plan()
}

pub fn run() -> anyhow::Result<()> {
    // 必须在第一次读 stdin（`input_hub` 启动）之前缓存终端判定：
    // 之后 `stdin.is_terminal()` 会和常驻读线程争 `Stdin` 锁，导致菜单迟迟不打印。
    crate::planning::interactive::probe_stdin_tty();
    println!(
        "[版本] {} v{}，构建时间 {}",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
        crate::public::utils::build_stamp()
    );
    let cfg = config();
    // 驱动层帧日志由配置 `execution.debug_frames` 控制。
    libjaka::set_debug_frames(cfg.execution.debug_frames);
    println!("==================================================");
    println!("  JAKA A5 上位机（生成 / 执行 / 视觉 / 分析 四端融合）");
    println!(
        "  控制器 {}    速度倍率 global_scale={}    工具编号 {}",
        cfg.execution.jaka_ip, cfg.execution.global_scale, cfg.tool.active_id
    );
    println!(
        "  标定：{}    规划输出 {}",
        if cfg.vision.calib_done {
            "已完成"
        } else {
            "未完成（先 2.1 / 2.2）"
        },
        cfg.paths.planning_traj_json
    );
    println!("  连接是惰性的：只有 1 / 2 / 3 / 4.2 / 6 / 7 / 9 / 10 / r 需要机械臂");
    println!("==================================================");

    // 实时预览：浏览器打开 http://127.0.0.1:8080 看相机画面（不参与控制）。
    // 相机按需打开，这里只把 HTTP 服务与抓帧泵拉起来；没接相机不阻断启动。
    crate::vision::camera::start_preview(&cfg);

    Menu::new("JAKA 机械臂 上位机")
        .hint("")
        .item("1 ", "上电使能")
        .item("2 ", "基础标定")
        .item("3 ", "状态读取")
        .item("4 ", "轨迹制作")
        .item("5 ", "仿真预览")
        .item("6 ", "实机执行")
        .item("7 ", "仿真同步")
        .item("8 ", "数据分析")
        .item("9 ", "故障清除")
        .item("10", "去使能下电")
        .item("r ", "位姿复位（r = 默认位姿 / r <n> = poses[n]）")
        .item("q ", "程序退出")
        .run(|key, args| {
            // **命令边界**：每条命令开始前热重载一次配置（内容没变则静默跳过）。
            // 一次命令内部的流程只用手里的快照，不再重读 —— 保证同一操作里不会半新半旧。
            if let Err(err) = crate::config::reload_if_changed() {
                println!("[配置] {err}");
            }
            // 驱动层开关跟着配置走：帧日志 + 状态推送新鲜度上限，每条命令开始前重新注入。
            {
                let cfg = config();
                libjaka::set_debug_frames(cfg.execution.debug_frames);
                libjaka::set_state_fresh_ms(cfg.execution.servo_state_fresh_ms);
            }
            match key {
            "1" => {
                power::power_on()?;
                Ok(false)
            }
            "2" => {
                calib::menu()?;
                Ok(false)
            }
            "3" => {
                status::menu()?;
                Ok(false)
            }
            "4" => {
                make::menu()?;
                Ok(false)
            }
            "5" => {
                run::sim_preview()?;
                Ok(false)
            }
            "6" => {
                run::real_exec(args.first().copied(), args.get(1).copied())?;
                Ok(false)
            }
            "7" => {
                mirror::run()?;
                Ok(false)
            }
            "8" => {
                let code = analysis::run()?;
                // 2 = 有超限：记下来，由 `main` 变成进程退出码（菜单继续可用）。
                if code != 0 {
                    SUGGESTED_EXIT_CODE.store(code, Ordering::Relaxed);
                }
                Ok(false)
            }
            "9" => {
                power::clear_fault()?;
                Ok(false)
            }
            "10" => {
                power::power_off()?;
                Ok(false)
            }
            "r" | "R" | "return" => {
                reset::run(args.first().copied())?;
                Ok(false)
            }
            "q" | "Q" | "quit" | "exit" => {
                println!("[退出] 程序结束");
                Ok(true)
            }
            other => {
                println!("未知命令：{other}");
                Ok(false)
            }
            }
        })
}

/// 取某个路径的父目录（菜单里"裸文件名"要拼到它下面）。
pub(crate) fn dir_of(path: &str) -> String {
    std::path::Path::new(path)
        .parent()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| ".".to_string())
}
