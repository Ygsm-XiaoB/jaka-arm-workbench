//! 可视化前端入口（`cargo run --example arm_view --features ui`）。
//!
//! 与生产入口 `examples/arm_app.rs` 并列：`arm_app` 是业务终端，`arm_view` 是
//! 图形化观察台。两者互相独立，`arm_view` 通过子进程管道驱动 `arm_app`。
//!
//! 构建产物 `arm_view.exe` 比 `arm_app.exe` 大（eframe + glutin），这是独立的
//! example，**不进生产 exe**（附录 N §2.3）。

fn main() -> std::process::ExitCode {
    match my_arm_app::ui::run() {
        Ok(()) => {
            println!("前端已关闭。");
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("前端启动失败：{e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
