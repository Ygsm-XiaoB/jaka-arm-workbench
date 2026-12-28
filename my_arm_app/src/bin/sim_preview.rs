//! 仿真预览的独立进程入口。
//!
//! 只有一行：真正的参数解析在 [`my_arm_app::sim_view::cli`]，场景/回放在
//! `my_arm_app::sim_view::scene`。这里之所以必须是一个**独立可执行文件**，是因为页签 B
//! 要用管道遥控它（stdin 发命令、stdout 收状态）；而 vin 进程内唯一读 stdin 的是
//! `public::input::input_hub`，仿真若留在 arm_app 里会和菜单抢行。
//!
//! `cargo build` 会把它编到 `target/release/sim_preview.exe`（`src/bin/` 自动发现）。

fn main() -> anyhow::Result<()> {
    my_arm_app::sim_view::cli::run()
}
