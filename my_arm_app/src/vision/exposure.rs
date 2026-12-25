//! 标定前的**曝光自适应**：确保目标（棋盘格）在当前光照下真的能被检出。
//!
//! # 解决的现场问题
//!
//! 背景换成深色且占比很大之后，彩色相机的自动曝光会被大片暗区带偏：
//! 白色标定板被冲成一片死白，黑格边界消失，`detect_board` 直接检不出来；
//! 反过来也有压成全黑的情形。此时内参 / 手眼 / 基准面三个标定全都做不下去，
//! 而且报错只是"没检出棋盘格"，看不出根因是曝光。
//!
//! # 做法
//!
//! 标定入口在抓第一张图之前调 [`ensure_board_detectable`]：
//!
//! 1. 记下当前自动曝光状态；
//! 2. **关掉**自动曝光，按一档对数序列逐个试手动曝光值；
//! 3. 每档等曝光稳定、丢掉缓冲里的旧帧，再抓一帧跑 `detect_board`；
//! 4. 检出就把曝光**固定在这个值**上，返回 [`ExposureGuard`]；
//! 5. 标定结束（含中途出错、提前 return）时 `Drop` 自动恢复原来的自动曝光。
//!
//! 关键点是第 4 步的"固定"：标定的多张样本必须**同一曝光**，
//! 否则内参标定会把亮度变化当成板动了。
//!
//! # 不支持的源
//!
//! 回放 / 网络源背后没有真相机，`set_auto_exposure` 会报错。这时本模块**不中断标定**，
//! 只提示一句然后返回一个不做事儿的 guard —— 离线回放仍然可以正常标定。

use anyhow::{Context, Result, bail};

use crate::config::AppConfig;
use crate::vision::detect::detect_board;

/// 待试的曝光值（SDK 内部单位，实测自动曝光收敛值在 600 上下）。
///
/// 从中间往两头扩：现场多数情况在 300~1200 之间就够，
/// 先试这两档能少等两轮；真遇到极端光照再往 75 / 6400 走。
const EXPOSURE_CANDIDATES: &[i32] = &[600, 300, 1200, 150, 2400, 75, 4800, 6400];

/// 每换一档曝光后等待稳定的时间。相机要重新曝光、再把旧帧从缓冲里排空。
const SETTLE_MS: u64 = 150;

/// 排空缓冲时丢弃的帧数（`grab` 之后直接扔，不进检测）。
const FLUSH_FRAMES: usize = 3;

/// 曝光已被固定住；`Drop` 时恢复标定前的自动曝光设置。
pub struct ExposureGuard {
    /// 标定前自动曝光是否开着（`None` = 本帧源不支持曝光，guard 空转）。
    restore_auto: Option<bool>,
    /// 实际固定住的曝光值，仅用于日志。
    pub fixed_value: Option<i32>,
}

impl Drop for ExposureGuard {
    fn drop(&mut self) {
        let Some(prev) = self.restore_auto else {
            return;
        };
        if !prev {
            // 本来就不是自动曝光，恢复成原来的手动值也无从得知，保持现状更安全。
            println!("[曝光] 标定前自动曝光就是关的，保持当前手动曝光");
            return;
        }
        let src = crate::vision::camera::src_slot();
        let Ok(mut g) = src.lock() else { return };
        let Some(s) = g.as_mut() else { return };
        match s.set_auto_exposure(true) {
            Ok(()) => println!("[曝光] 已恢复自动曝光"),
            Err(e) => eprintln!("[曝光] 恢复自动曝光失败（不影响已保存的标定）：{e:#}"),
        }
    }
}

/// [`ensure_board_detectable`] 的**尽力而为**版本：扫不出可检出的档位时打印原因并返回 `None`，
/// **不中止调用方的流程**。
///
/// 标定入口普遍该用这个，而不是把 `ensure_board_detectable` 的结果直接 `?`：
/// 曝光只是"让棋盘格更清楚"的手段之一，扫不到合适档位往往是因为板没摆好、太远/太近、
/// 或者本来就该由后续的帧检出报错——此时中止反而把真正的原因盖住了。
/// 失败路径内部已恢复自动曝光（见 `ensure_board_detectable` 末尾的 `drop`），所以吞掉错误安全。
///
/// `fallback` 是接在"继续当前流程"后面的一句说明，写清楚**接下来会发生什么**，
/// 让现场知道该不该在这里停手。
pub(crate) fn best_effort(cfg: &AppConfig, fallback: &str) -> Option<ExposureGuard> {
    match ensure_board_detectable(cfg) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("[曝光] 未能扫出可检出的档位：{e:#}");
            println!("[曝光] 继续当前流程{fallback}");
            None
        }
    }
}

/// 保证棋盘格可检出：必要时扫一档能检出的**固定**曝光。
///
/// 返回的 guard 必须活到标定结束（放 `_guard` 即可），它负责恢复自动曝光。
pub(crate) fn ensure_board_detectable(cfg: &AppConfig) -> Result<ExposureGuard> {
    println!("[曝光] 检查棋盘格是否可检出…");
    let src = crate::vision::camera::src_slot();

    // 源还没就绪（相机没开）时不插手，交给各标定入口自己报错。
    let prev_auto = {
        let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
        let Some(s) = g.as_mut() else {
            println!("[曝光] 相机尚未就绪，跳过曝光检查（不影响后续报错定位）");
            return Ok(ExposureGuard {
                restore_auto: None,
                fixed_value: None,
            });
        };
        match s.get_auto_exposure() {
            Ok(v) => {
                println!("[曝光] 当前自动曝光 = {v}");
                Some(v)
            }
            Err(e) => {
                // 回放 / 网络源：不支持曝光，保持原样继续标定。
                println!("[曝光] 该帧源不支持曝光控制，跳过（{e:#}）");
                return Ok(ExposureGuard {
                    restore_auto: None,
                    fixed_value: None,
                });
            }
        }
    };

    // 先按自动曝光的现状试一帧：很多时候根本不用调。
    if frame_detects_board(cfg)? {
        println!("[曝光] 当前画面已能检出棋盘格，不改曝光");
        return Ok(ExposureGuard {
            restore_auto: prev_auto,
            fixed_value: None,
        });
    }

    // 需要介入：关自动曝光，逐档试。
    {
        let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
        let s = g.as_mut().context("相机被占用（来源未就绪）")?;
        s.set_auto_exposure(false)
            .context("关闭自动曝光失败")?;
    }
    println!("[曝光] 检出失败，开始扫描固定曝光（{} 档）…", EXPOSURE_CANDIDATES.len());

    for &v in EXPOSURE_CANDIDATES {
        {
            let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
            let Some(s) = g.as_mut() else { continue };
            if let Err(e) = s.set_exposure_value(v) {
                eprintln!("[曝光] 设 {v} 失败：{e:#}");
                continue;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(SETTLE_MS));
        flush_frames()?;

        match frame_detects_board(cfg) {
            Ok(true) => {
                println!("[曝光] 曝光 {v} 可检出棋盘格，标定期间固定在此值");
                return Ok(ExposureGuard {
                    restore_auto: prev_auto,
                    fixed_value: Some(v),
                });
            }
            Ok(false) => println!("  · {v}：仍检不出"),
            Err(e) => println!("  · {v}：检测出错（{e:#}），继续下一档"),
        }
    }

    // 全档失败：先恢复，再报错（错误信息要能指导现场动作）。
    drop(ExposureGuard {
        restore_auto: prev_auto,
        fixed_value: None,
    });
    bail!(
        "已试 {} 档曝光都检不出棋盘格（{}x{} 内角点）——\
         请确认板在视野内、大小合适、没有强反光，然后重试",
        EXPOSURE_CANDIDATES.len(),
        cfg.vision.target.cols,
        cfg.vision.target.rows
    )
}

/// 丢几帧，把曝光切换前残留的旧帧从缓冲里排空。
fn flush_frames() -> Result<()> {
    let src = crate::vision::camera::src_slot();
    for _ in 0..FLUSH_FRAMES {
        let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
        let Some(s) = g.as_mut() else { return Ok(()) };
        let _ = s.grab();
    }
    Ok(())
}

/// 抓一帧并跑棋盘格检测，返回是否检出。
fn frame_detects_board(cfg: &AppConfig) -> Result<bool> {
    let frame = {
        let mut g = crate::vision::camera::src_slot()
            .lock()
            .map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
        let s = g.as_mut().context("相机被占用（来源未就绪）")?;
        s.grab()?
    };
    let Some(f) = frame else { return Ok(false) };

    match detect_board(&f.gray, f.w as usize, f.h as usize, &cfg.vision.target) {
        Ok(res) => {
            // `reject.is_none()` 才算真正编号成功；只凑到黑格不算数。
            Ok(res.reject.is_none() && res.points.len() >= 4)
        }
        Err(_) => Ok(false),
    }
}
