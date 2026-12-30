//! JAKA 机械臂上位机 —— **唯一入口**。
//!
//! - 本文件只有一句话：真正的编排在 `src/app/`，四端流程在
//!   `src/planning` / `src/execution` / `src/vision` / `src/analysis`；
//! - 全进程**只有一条 10001 连接**（`public::session`），任何模块都不得自己连控制器；
//! - 一级菜单：1 上电使能 / 2 基础标定 / 3 状态读取 / 4 轨迹制作 / 5 仿真预览 /
//!   6 实机执行 / 7 仿真同步 / 8 数据分析 / 9 故障清除 / 10 去使能下电 / r 位姿复位 / q 退出。
//!
//! 构建：
//! cd my_arm_app（仓库根下）
//! $env:BULLET_SKIP_ASSET_EXPORT="1"; $env:ROPLAT_SKIP_ASSET_EXPORT="1"
//! cargo +nightly build --release --example arm_app --features vision_cv,vision_nn
//! 
//! 运行：
//! target\release\examples\arm_app.exe（需先按 config.example.json 建好 config.json）
//!
//! 运行期的环境变量只有两个：`MY_ARM_APP_CONFIG`（排障时指向一份配置副本）与
//! `MY_ARM_APP_INTERACTIVE`（强制按"人在终端"处理，`run_arm_app_logged.py` 这类
//! 管道包装脚本用）；构建期另有 `ORBBEC_SDK_DIR`。其余开关全在 `config.json` 里，
//! 仿真 vs 实机是一级菜单 5 / 6。内部参数 `--internal-planning` 由 `spec_traj.json`
//! 导入的子进程使用。

fn main() -> std::process::ExitCode {
    // 退出码约定：0 = 正常；1 = 出错；2 = 分析跑完但**有超限**（`8 数据分析` 判定不合格）。
    // 用 `ExitCode` 而不是 `process::exit`：后者会跳过析构，绘图缓冲与文件可能没 flush。
    match run_main() {
        Ok(code) => std::process::ExitCode::from(code),
        Err(err) => {
            // 与 `fn main() -> anyhow::Result<()>` 的默认打印保持同一形状（`Debug` 带 cause 链）。
            eprintln!("Error: {err:?}");
            std::process::ExitCode::from(1)
        }
    }
}

fn run_main() -> anyhow::Result<u8> {
    // 内部参数：`spec_traj.json` 导入会以"同一 exe + 喂 stdin"起子进程，
    // 子进程必须跳过一级菜单直达「4.1 手工规划」，否则菜单会把导入序列吃光。
    if std::env::args().any(|a| a == my_arm_app::planning::spec_import::INTERNAL_PLANNING_ARG) {
        my_arm_app::app::run_planning_only()?;
        return Ok(0);
    }
    // 内部参数：`--internal-op` 跳过一级菜单直达「工序 op 生成」（`traj_process.json`）。
    // 给脚本/回归用；不读任何 stdin。
    if std::env::args().any(|a| a == "--internal-op") {
        let cfg = my_arm_app::config::config();
        my_arm_app::planning::op::run_op(&cfg)?;
        return Ok(0);
    }
    // 过程快照是异步线程落盘的：退出前等队列写完，否则最后几个阶段文件会丢在队列里
    let done = my_arm_app::app::run();
    my_arm_app::trace::flush();
    done?;
    Ok(my_arm_app::app::suggested_exit_code())
}
