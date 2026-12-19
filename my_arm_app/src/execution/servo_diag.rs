//! 方案 3 的逐帧诊断缓冲与落盘（`servo_diag_<时间戳>.csv`）。
//!
//! 写出时机：分段执行**不**一段一个文件。整次"6 实机执行"（可能含多段）的逐帧时序先攒在
//! 内存里，等整条轨迹跑完由 [`flush_servo_diag`] 统一写出**一个** CSV；段号作为独立列
//! `segment` 保留，事后想按段分析照样能筛。落盘失败只打印，不打断执行。

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

/// 伺服透传的单帧诊断记录（只在内存里缓冲，会话结束后落盘）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct ServoFrameDiag {
    pub(crate) frame: u64,         // 闭包调用序号（0 起）
    pub(crate) t_ms: f64,          // 相对"首帧基准"的毫秒（基准为首次进入闭包的时刻）
    pub(crate) dt_ms: f64,         // 与上一帧进入闭包的间隔（毫秒）；首帧为 0。它包含上一帧的 servo_j 往返耗时
    pub(crate) desired: usize,     // 时间轴要求的目标点索引（未限幅）
    pub(crate) sent: usize,        // 本帧实际下发到的点索引（限幅后）
    pub(crate) skipped: usize,     // 本帧因落后而跳过的点数
}

#[derive(Default)]
struct DiagSession {
    /// 本次执行的时间戳（UTC+8），首次追加时取，保证"一次执行 = 一个文件"
    stamp: String,
    /// 第几次伺服会话（= 第几段）
    calls: usize,
    /// 已格式化的 CSV 行（含 `segment` 列）
    rows: Vec<String>,
    /// 记录目录
    dir: String,
}

static SESSION: OnceLock<Mutex<DiagSession>> = OnceLock::new();

fn session() -> &'static Mutex<DiagSession> {
    SESSION.get_or_init(|| Mutex::new(DiagSession::default()))
}

/// 一段伺服结束后：终端打印摘要（不变）+ 把逐帧数据**追加**到会话缓冲。
///
/// 之所以不在循环里打印：`println!` 是同步写 stdout，在 125Hz 回路里本身就是抖动源。
pub(crate) fn report_servo_diag(
    diag: &[ServoFrameDiag],
    total: usize,
    t_last: f64,
    record_dir: &str,
) {
    if diag.is_empty() {
        return;
    }
    let frames = diag.len();
    let first_skipped = diag.first().map(|d| d.skipped).unwrap_or(0);
    let steady_skipped: usize = diag.iter().skip(1).map(|d| d.skipped).sum();
    // 落后帧：时间轴要求的点已经超过实际下发的点
    let late_frames = diag.iter().filter(|d| d.desired > d.sent).count();
    let mut gaps: Vec<f64> = diag.iter().skip(1).map(|d| d.dt_ms).collect();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pick = |q: f64| -> f64 {
        if gaps.is_empty() {
            0.0
        } else {
            let idx = (((gaps.len() - 1) as f64) * q).round() as usize;
            gaps[idx.min(gaps.len() - 1)]
        }
    };
    println!(
        "[伺服透传模式] 逐帧诊断：共 {} 帧 / {} 个点（计划 {:.3}s）",
        frames, total, t_last
    );
    println!(
        "               帧间隔 中位 {:.2}ms / p95 {:.2}ms / 最大 {:.2}ms；落后帧 {}；首帧落后 {} 点，中途落后 {} 点",
        pick(0.5),
        pick(0.95),
        gaps.last().copied().unwrap_or(0.0),
        late_frames,
        first_skipped,
        steady_skipped
    );
    if first_skipped > 0 {
        println!(
            "                提示：首帧跳过 {} 点说明计时基准仍早于实际下发开始（请查锁等待/握手耗时）",
            first_skipped
        );
    }

    if let Ok(mut s) = session().lock() {
        if s.stamp.is_empty() {
            s.stamp = crate::public::utils::now_stamp();
        }
        if !record_dir.is_empty() {
            s.dir = record_dir.to_string();
        }
        s.calls += 1;
        let seg = s.calls;
        for d in diag {
            s.rows.push(format!(
                "{},{},{:.3},{:.3},{},{},{}",
                seg, d.frame, d.t_ms, d.dt_ms, d.desired, d.sent, d.skipped
            ));
        }
        println!(
            "               本次执行累计 {} 段（{} 帧），CSV 将在整条轨迹结束后统一写出",
            seg,
            s.rows.len()
        );
    }
}

/// 整条轨迹（全部段）执行完毕后统一落盘：**一个文件**。
pub fn flush_servo_diag() {
    let Ok(mut s) = session().lock() else { return };
    if s.rows.is_empty() {
        return;
    }
    let dir = if s.dir.is_empty() {
        ".".to_string()
    } else {
        s.dir.clone()
    };
    let path = PathBuf::from(&dir).join(format!("servo_diag_{}.csv", s.stamp));
    match File::create(&path) {
        Ok(file) => {
            let mut writer = std::io::BufWriter::new(file);
            let _ = writeln!(writer, "segment,frame,t_ms,dt_ms,desired,sent,skipped");
            for row in &s.rows {
                let _ = writeln!(writer, "{}", row);
            }
            let _ = writer.flush();
            println!(
                "[伺服透传模式] 逐帧时序已统一写入 {}（{} 段 / {} 帧）",
                path.display(),
                s.calls,
                s.rows.len()
            );
        }
        Err(err) => println!("               诊断 CSV 写入失败 {}: {}", path.display(), err),
    }
    // 为下一次执行重新开始（同一进程里连跑两次不会混在一起）
    s.rows.clear();
    s.stamp.clear();
    s.calls = 0;
}
