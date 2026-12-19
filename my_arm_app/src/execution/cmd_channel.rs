//! `q_cmd` 共享通道（记录线程据此写跟踪误差）与方案 3 落后统计。
//!
//! 不变量：下发动件在各 `exec_*` 函数里、记录线程拿不到，因此"最后一条下发指令"存在一个
//! 进程级槽里传递；`q_cmd` 写入失败只能影响 `q_cmd`（停留上一帧），绝不能影响实际关节角。

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use super::statics::SERVO_OPEN_LOOP;

/// "最后一条下发指令"的共享槽。
/// 记录线程要写 `q_cmd`（指令位置 vs 实际位置才能算跟踪误差），但下发动件在各 `exec_*` 函数里、记录线程拿不到；用一个进程级 `OnceLock` 传递。
pub(crate) static CMD_SINK: OnceLock<Arc<Mutex<Option<[f64; 6]>>>> = OnceLock::new();

/// `q_cmd` 因争用被跳过的次数。
/// 配套 `set_cmd` 的 `try_lock`：拿不到锁就跳过本次写入，并用这个计数器留下证据——若整场执行它为 0，说明这条改动只是保险，没有任何可观测代价。
pub(crate) static CMD_SKIP_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// 每次下发一条运动指令时调用（方案 1~3 都调），记录线程据此写 `q_cmd`。
/// 锁的临界区只有一次 `Option<[f64;6]>` 的整体赋值，不存在"读到一半"的中间态；
/// 拿不到锁时该帧 `q_cmd` 停留上一帧（8ms 粒度），**`q`（实际关节角）完全不受影响**。
/// 中毒锁仍要写进去（不能因为一次 panic 就让 `q_cmd` 永久冻结）。
pub(crate) fn set_cmd(target: [f64; 6]) {
    match cmd_sink().try_lock() {
        Ok(mut guard) => *guard = Some(target),
        Err(std::sync::TryLockError::WouldBlock) => {
            CMD_SKIP_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        Err(std::sync::TryLockError::Poisoned(poisoned)) => {
            *poisoned.into_inner() = Some(target);
        }
    }
}

/// 读取"q_cmd 因争用被跳过"的累计次数（供伺服会话结束时打印）。
pub(crate) fn cmd_skip_count() -> usize {
    CMD_SKIP_COUNT.load(Ordering::Relaxed)
}
pub(crate) fn cmd_sink() -> &'static Arc<Mutex<Option<[f64; 6]>>> {
    CMD_SINK.get_or_init(|| Arc::new(Mutex::new(None)))
}

/// 方案 3 的落后统计，供记录线程写进记录文件。
///
/// 内容为 `(skipped_points, total_points)`：`skipped_points` 是**因落后未逐点下发的点数
/// （按帧累计）**，不是"跳帧次数"——`servo_max_catchup_points` 默认 1 时一帧最多推进一个点，
/// 按"一次跨过几个点"计会恒为 0，看不出任何滞后。其他方案不设置（保持 `None`）。
pub(crate) static SKIP_STATS: OnceLock<Arc<Mutex<Option<(usize, usize)>>>> = OnceLock::new();

pub(crate) fn skip_stats() -> &'static Arc<Mutex<Option<(usize, usize)>>> {
    SKIP_STATS.get_or_init(|| Arc::new(Mutex::new(None)))
}

/// 每次执行前清场：落后统计归零 + 开环标记复位。
/// 注意：`SERVO_OPEN_LOOP` 是原子量，不依赖 `skip_stats` 的锁是否成功。
pub fn reset_exec_state() {
    if let Ok(mut guard) = skip_stats().lock() {
        *guard = None;
    }
    SERVO_OPEN_LOOP.store(false, Ordering::SeqCst);
    // q_cmd 争用计数也按"每次执行"清零
    CMD_SKIP_COUNT.store(0, Ordering::Relaxed);
}

/// 记录某次执行的落后统计（`skipped` 为因落后未逐点下发的点数累计，`total` 为总点数）。
pub(crate) fn set_skip_stats(skipped: usize, total: usize) {
    if let Ok(mut guard) = skip_stats().lock() {
        *guard = Some((skipped, total));
    }
}
