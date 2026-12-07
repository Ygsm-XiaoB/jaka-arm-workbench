//! `7 仿真同步`：真机主、仿真从（实现在 `lib.rs::run_mirror`）。

use crate::execution::LockExt;
use crate::public::session;

pub fn run() -> anyhow::Result<()> {
    let robot = session::robot()?;
    println!("[仿真同步] 真机是唯一运动来源，仿真模型 20Hz 跟随；按 Ctrl+C 停止");
    let mut r = robot.lock_ok();
    crate::run_mirror(&mut r)
}
