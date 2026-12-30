//! `8 数据分析`：问一个文件，出三张图。
//! 输入全部走终端问答（源文件、可选参考轨迹、输出图名），底层是 `analysis::run(AnalysisInput)`。
//! **不需要连接机械臂**：`8` 必须能离线跑。

use crate::config::config;
use crate::public::prompt;
use crate::public::path::{ask_file, resolve_input};

/// 返回**建议退出码**：0 = 正常，2 = 有超限（由 `app::mod` 记到进程退出码上）。
pub fn run() -> anyhow::Result<u8> {
    let cfg = config();
    let dir = cfg.paths.realtime_record_dir.clone();
    let name = ask_file("请输入要分析的记录 / 轨迹文件名（回车 = 目录下最新）", "");
    // 支持 record_* / traj_planning / traj_vision / traj_process 四类
    let prefixes = ["record_", "traj_planning", "traj_vision", "traj_process"];
    let file_path = resolve_input(
        if name.trim().is_empty() { None } else { Some(name.as_str()) },
        &dir,
        &prefixes,
    )?;
    println!("[分析] 输入：{file_path}");

    let ref_arg = if prompt::confirm("是否叠加参考轨迹（看理论上该走的路）？", false, prompt::Eof::Fallback).unwrap_or(false) {
        let r = ask_file("参考轨迹文件名", &cfg.paths.planning_traj_json);
        if r.trim().is_empty() {
            None
        } else {
            // 路径规则与输入记录一致：裸文件名 → 规划输出目录；含分隔符/绝对路径 → 原样。
            // 解析放在这一层，`analysis` 就不必知道任何本机目录。
            let dir = super::dir_of(&cfg.paths.planning_traj_json);
            Some(resolve_input(Some(r.trim()), &dir, &[])?)
        }
    } else {
        None
    };

    // 输出名：留空 = 按"记录时间戳 + 说明"自动生成
    let out = prompt::line("输出图名（回车 = 自动）: ").unwrap_or_default();
    let explicit_out = if out.trim().is_empty() {
        None
    } else {
        let mut n = out.trim().to_string();
        if std::path::Path::new(&n).extension().is_none() {
            n.push_str(".png");
        }
        Some(n)
    };

    // 分析流水线返回退出码（`i32`）：0 = 正常，2 = 有超限（供批处理/CI 判定）。
    // 这里把 2 原样交出去（`app::mod` 记到进程退出码上），**不 bail**——bail 会让
    // "分析成功、只是有超限"变成"命令失败（退出码 1）"，两种语义就被合并了。
    let code = crate::analysis::run(crate::analysis::AnalysisInput {
        file_path,
        ref_arg,
        explicit_out,
    })?;
    match code {
        0 => Ok(0),
        2 => {
            println!();
            println!("================ 分析判定：不合格 ================");
            println!("存在超限项（退出码 2）。批处理 / CI 可据此判定「这一趟不合格」。");
            Ok(2)
        }
        other => anyhow::bail!("分析流水线返回未知码（{other}），详见上面的日志"),
    }
}
