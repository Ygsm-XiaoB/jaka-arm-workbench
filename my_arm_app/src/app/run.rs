//! `5 仿真预览` / `6 实机执行`：都要先问轨迹文件名。
//!
//! 回车直接取 `paths.planning_traj_json`（默认 `planning_traj.json`）；也可以输裸文件名
//! （到规划输出目录里找）、或完整路径。`6` 另支持 `6 <file>` 带参跳过提问。

use crate::config::config;
use crate::public::path::{ask_file, resolve_input};
use crate::public::prompt;
use crate::public::session;

use super::dir_of;

/// 问出要用的轨迹文件完整路径。
fn ask_traj_path(what: &str) -> anyhow::Result<String> {
    let cfg = config();
    let default = cfg.paths.planning_traj_json.clone();
    let name = ask_file(&format!("请输入{}的轨迹文件名", what), &default);
    let dir = dir_of(&default);
    resolve_input(Some(&name), &dir, &[])
}

/// 5 仿真预览：只问文件，不连控制器。
///
/// 场景与播放器在 [`crate::sim::scene`]（与执行端分开）。这里直接给口径：
/// 从起点播到末帧就返回，且**不接管 stdin**（全进程唯一读 stdin 的是 `input_hub`）。
pub fn sim_preview() -> anyhow::Result<()> {
    let path = ask_traj_path("仿真预览")?;
    println!("[仿真] 轨迹文件：{path}");
    crate::sim::scene::run(crate::sim::scene::ScenePlayback {
        traj: Some(path),
        // 显式关掉终端控制：全进程唯一读 stdin 的是 `public::input::input_hub`。
        // 谁再起一个 `io::stdin()` 线程都会和它抢锁，而且 stdin 内部是 8KB BufReader——
        // 抢到的那一次 `read_line` 会把后面几行一起预读进该线程的缓冲，线程一退这些行就
        // 随缓冲消失，表现为"某个问询怎么敲都不理"（菜单 8 分析卡在「输出图名」那次）。
        terminal_control: false,
        ..Default::default()
    })
}

/// 6 实机执行：先取会话（需要机械臂），再问文件与方案。
/// `pre` 是命令后直接跟的文件名（`6 <file>`），给了就跳过文件提问。
pub fn real_exec(pre: Option<&str>) -> anyhow::Result<()> {
    let robot = session::robot()?;
    // `6 <file>` 允许直接把文件名跟在命令后面，跳过提问。
    let path = match pre.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(name) => {
            let cfg = config();
            let dir = dir_of(&cfg.paths.planning_traj_json);
            resolve_input(Some(name), &dir, &[])?
        }
        None => ask_traj_path("实机执行")?,
    };
    println!("[实机] 轨迹文件：{path}");
    println!();
    println!("方案：回车 = 1（PTP 直达） / auto = 逐段读 automode / 1~3 = 全段统一方案");
    println!("      1 = PTP 直达（只保证终点） / 2 = 笛卡尔过渡（平滑） / 3 = 伺服透传（8ms）");
    // EOF 不能回落成"默认方案 1"：那等于在终端已经结束的情况下**静默下发实机动作**。
    // 空行仍然是"回车 = 默认 1"（现场习惯），只有 EOF 才算取消本次执行。
    let asked = prompt::line_required("方案: ")?;
    let scheme = asked.trim();
    let scheme = if scheme.is_empty() { "1" } else { scheme };
    let scheme_arg: Option<&str> = Some(scheme);
    crate::execution::run::exec_file(&robot, &path, scheme_arg)
}
