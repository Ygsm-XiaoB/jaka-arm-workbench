//! 仿真预览的命令行参数（`src/bin/sim_preview.rs` 与将来的 `5` 共用）。
//!
//! 参数解析放这里而不是入口文件：入口只该有一行 `main`，而"哪些开关、默认值是什么"
//! 属于仿真端自己的约定，跟 `scene.rs` 放在一起才不会两处漂移。

use crate::sim_view::scene::ScenePlayback;

/// 用法文本（`--help` 与前端"找不到参数"提示共用）。
pub const USAGE: &str = "用法：sim_preview [--traj <轨迹.json>] [--record <record_*.json>] \
                         [--start N] [--rate X] [--pause] [--loop]";

/// 把命令行参数解析成 [`ScenePlayback`]。
///
/// 默认值按"被前端管道遥控"的场景给：开终端控制、播完不退出；生产菜单 `5` 用
/// `..Default::default()` 自己的默认值，不受这里影响。
pub fn parse_args(args: &[String]) -> ScenePlayback {
    let mut p = ScenePlayback {
        terminal_control: true,
        exit_at_end: false,
        // 前端遥控：不最大化（否则一启动就全屏盖住终端）
        maximize: false,
        ..Default::default()
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--traj" => {
                i += 1;
                p.traj = args.get(i).cloned();
            }
            "--record" => {
                i += 1;
                p.record = args.get(i).cloned();
            }
            "--start" => {
                i += 1;
                p.start = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
            }
            "--rate" => {
                i += 1;
                p.rate = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(1.0);
            }
            "--pause" => p.paused = true,
            "--loop" => p.looping = true,
            other => println!("[前端] 忽略未知参数：{other}"),
        }
        i += 1;
    }
    p
}

/// 入口的完整流程：`--help` → 解析 → 打印一行摘要 → 交给 `scene::run`。
pub fn run() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let opt = parse_args(&args);
    println!(
        "[仿真] 轨迹 {} / 记录 {}",
        opt.traj.as_deref().unwrap_or("（无）"),
        opt.record.as_deref().unwrap_or("（无）")
    );
    crate::sim_view::scene::run(opt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_all_switches() {
        let p = parse_args(&args(&[
            "--traj",
            "a.json",
            "--record",
            "b.json",
            "--start",
            "120",
            "--rate",
            "2.5",
            "--pause",
            "--loop",
        ]));
        assert_eq!(p.traj.as_deref(), Some("a.json"));
        assert_eq!(p.record.as_deref(), Some("b.json"));
        assert_eq!(p.start, 120);
        assert_eq!(p.rate, 2.5);
        assert!(p.paused && p.looping);
        assert!(p.terminal_control, "前端遥控必须开终端控制");
        assert!(!p.exit_at_end, "播完要停在末帧");
    }

    #[test]
    fn defaults_are_pipe_friendly() {
        let p = parse_args(&args(&[]));
        assert!(p.traj.is_none() && p.record.is_none());
        assert_eq!(p.rate, 1.0);
        assert!(!p.paused && !p.looping);
        assert!(p.terminal_control);
    }

    #[test]
    fn missing_value_is_ignored() {
        let p = parse_args(&args(&["--traj"]));
        assert!(p.traj.is_none());
    }
}
