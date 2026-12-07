//! 终端输入通道（全进程唯一 stdin 读线程）。
//!
//! 本层只管**通道**，不做问询呈现与解析：
//! - [`input_hub`] 的常驻线程是唯一读 stdin 的地方，读到的行入队；
//! - [`read_line_opt`] 取一行（`None` = EOF）；菜单层靠它区分"终端结束"与"用户敲了空行"；
//! - 命令执行期间（[`busy_guard`] 生效时）读到的行**不进队列**，只用来置全局停止标志——
//!   这就是 `4.2 录制` / `4.2 跟随` 的"回车停止"；
//! - **[`crate::public::prompt`] 负责"打提示 + 读 + 解析/重问"**：它经 [`read_line_opt`] 取行，
//!   本文件不再提供 `ask` / `ask_yes` 这类问询函数（避免同一件事有两份实现）。
//!
//! 菜单与流程编排在 `src/app/`，本文件不碰业务。

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

/// 全局"有命令在等回车停止"标志：为真时读到的行只当停止信号，不进菜单队列。
pub static INPUT_BUSY: std::sync::OnceLock<Arc<std::sync::atomic::AtomicBool>> =
    std::sync::OnceLock::new();

pub fn input_busy() -> &'static Arc<std::sync::atomic::AtomicBool> {
    INPUT_BUSY.get_or_init(|| Arc::new(std::sync::atomic::AtomicBool::new(false)))
}

pub struct InputHub {
    rx: Mutex<std::sync::mpsc::Receiver<String>>,
}

pub static INPUT: std::sync::OnceLock<InputHub> = std::sync::OnceLock::new();

/// 全局输入中枢：**只允许一个线程读 stdin**，菜单从队列取。
///
/// 为什么不能多线程各读一行：命令可能比"回车"先结束（如 `4.2 跟随` 因丢帧过多自动停），
/// 遗留的读线程会继续阻塞在 `read_line` 上，把回到菜单后用户敲的第一个键吃掉；菜单那次
/// 读到空串 → 被当成 EOF → 直接退出程序。现在读线程常驻：命令期间（[`busy_guard`]）读到
/// 的行只置中止标志，其余时候进队列给菜单。
pub fn input_hub() -> &'static InputHub {
    INPUT.get_or_init(|| {
        let busy = input_busy().clone();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || loop {
            // 全进程唯一真正读 stdin 的地方（`prompt::line` 也从这里取行）
            let mut buf = String::new();
            if io::stdin().read_line(&mut buf).is_err() || buf.is_empty() {
                break; // EOF / 读失败：线程退出，之后 `recv` 失败按 EOF 处理
            }
            let text = buf.trim().to_string();
            // 命令在等"回车停止"：置全局中止，这一行不进菜单队列
            if busy.load(std::sync::atomic::Ordering::SeqCst) {
                crate::public::utils::request_abort();
                continue;
            }
            if tx.send(text).is_err() {
                break;
            }
        });
        InputHub { rx: Mutex::new(rx) }
    })
}

/// EOF 感知版读行：`None` = 终端输入结束（EOF），`Some("")` = 用户敲了空行。
///
/// 菜单层必须能区分这两种情况：EOF 要退出菜单，空行只是忽略。若把 EOF 退化成空串，
/// 终端已关闭时菜单会反复打印自己（死循环打屏）。问询层（`prompt::line`）也从这里取行。
pub fn read_line_opt() -> Option<String> {
    input_hub().rx.lock().ok().and_then(|r| r.recv().ok())
}

/// 命令开始/结束的 RAII 守卫：`drop` 时把"等回车"标志复位，异常/提前返回路径也不会漏。
pub struct BusyGuard;

impl Drop for BusyGuard {
    fn drop(&mut self) {
        input_busy().store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// 开始一条会等"回车停止"的命令：置忙标志并返回守卫（`drop` 即复位）。
pub fn busy_guard() -> BusyGuard {
    // 确保输入线程已启动（菜单路径本来就会先调 `read_line`，这里兜底）
    let _ = input_hub();
    input_busy().store(true, std::sync::atomic::Ordering::SeqCst);
    BusyGuard
}

/// 当前是否处于"命令忙"状态（[`busy_guard`] 生效期间）。
///
/// 忙期读到的行只置全局停止标志、不进队列，所以这时调 `prompt::*` 会阻塞或把用户的
/// 停止信号吃掉——属于结构性误用。问询层用它在 debug 构建里断言（见 `prompt::line`）。
pub fn is_busy() -> bool {
    input_busy().load(std::sync::atomic::Ordering::SeqCst)
}

/// 打印一行并立刻 flush。
///
/// 现场用 PowerShell 跑时，块缓冲会把"在算"与"卡死"变得无法区分。
pub fn step(msg: &str) {
    println!("{msg}");
    let _ = io::stdout().flush();
}
