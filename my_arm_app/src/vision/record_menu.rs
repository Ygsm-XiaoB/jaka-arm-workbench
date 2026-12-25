//! 视觉录制（`4.2 → 1 录制`）的能力层：起视觉线程、机械臂不动地采一段目标轨迹、
//! 交给 `vision::record` 做后处理并落盘。菜单与交互在 `src/app/`。

// 相机单例在 `vision::camera`，输入中枢在 `public::input`：这里 glob 引进来，
// `src_slot` / `ensure_preview_source` / `busy_guard` 直接用。

use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use anyhow::{Context, Result, ensure};

use libjaka::JakaA5;

use crate::config::AppConfig;
use crate::execution::read_robot_state;
use crate::kernel::kinematics::KinematicsSolver;
use crate::public::prompt;
use crate::public::utils::FkSolver;
use crate::vision::{
    iso_from_fk, pose7_to_iso,
    record::{PostParams, Recorder, postprocess, save_vision_record},
};
use crate::vision::camera::*;
use crate::public::input::*;

/// 录制一段目标轨迹并落盘。
///
/// 机械臂全程不动，人手持棋盘格在视野内移动；每帧按 8ms 节拍取一次视觉观测。
/// 结束条件：全局输入线程读到回车（置 `abort_requested()`）。
/// 样本不足 10 帧、后处理任一道校验不过都会返回 `Err`，不写文件。
pub fn menu(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    println!();
    println!("== 录制目标轨迹（只测不控） ==");
    println!("做法：**机械臂保持不动**，用手拿着棋盘格在相机视野内缓慢移动。");
    println!("注意：本轮未实现附录 E §5.4 的 FOV 追赶，请自己保证目标不出画面。");
    println!("开始后按回车结束录制。");

    let f_c = pose7_to_iso(&cfg.vision.camera.to_flange.context("手眼未标定")?)?;
    // 共享源可能被上个命令取走（Option=None）：这里先确保全局源在，
    // 否则视觉线程一直取不到帧（现场表现为"相机取不到图像"）。
    ensure_preview_source(cfg);
    let thread = spawn_vision_thread(cfg);
    let slot = thread.slot.clone();

    let mut fk = FkSolver::new()?;
    let mut rec = Recorder::new();
    let mut frame_count = 0u64;
    rec.start_now();
    println!("[录制中…] 回车结束");

    // 不 spawn 读行线程（会与菜单抢 stdin，见 `input_hub` 注释）：
    // 全局输入线程读到回车时置 `abort_requested()`，这里每 tick 检查。
    // `_busy` 只在录制循环期间有效：循环一结束就 drop，后面 `prompt::line_required("保存到…")` 才拿得到输入。
    {
        let _busy = busy_guard();
        let interval = Duration::from_millis(8);
        let mut next_tick = Instant::now();
        while !crate::public::utils::abort_requested() {
            let now = Instant::now();
            if now < next_tick {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            next_tick = now + interval;
            let Some(obs) = slot.try_take() else { continue };
            let q = read_robot_state(robot)?;
            let (t_m, r) = fk.solve(&q)?;
            let t_b_f = iso_from_fk(&t_m, r);
            let t_b_p = t_b_f * (f_c * obs.t_ci_p);
            rec.push(t_b_p, obs.t_ci_p, "high", obs.rms_px, false);
            frame_count += 1;
            if frame_count % 30 == 0 {
                print!("\r[录制中…] 已记录 {frame_count} 帧，{:.1}s", rec.elapsed());
                let _ = io::stdout().flush();
            }
        }
    }
    println!();
    ensure!(
        rec.samples.len() >= 10,
        "只录到 {} 帧，太少（至少 10 帧）",
        rec.samples.len()
    );
    println!("录制结束：{} 帧，{:.2}s", rec.samples.len(), rec.duration());

    let params = PostParams::from_config(cfg);
    let q_seed = read_robot_state(robot)?;
    let mut solver = KinematicsSolver::new()?;
    println!(
        "后处理：剔离群 → 位姿平滑(窗{}) → 时间重标定 → 8ms 重采样 → IK 回验 → 关节平滑(窗{})…",
        params.smooth_window, params.joint_smooth_window
    );
    let post = postprocess(&rec.samples, &f_c, &params, &mut solver, &q_seed)?;
    println!(
        "后处理完成：{} 帧，剔除离群 {}，时间放慢 ×{:.3}，位姿平滑偏差 {:.3}mm，关节平滑偏差 {:.3}mm",
        post.q.len(),
        post.outliers_removed,
        post.time_scale,
        post.max_smooth_dev_mm,
        post.joint_smooth_dev_mm
    );

    // 默认落盘位置 = `paths.vision_traj_json`（配置里那一项就是给这里用的：
    // 4.2 录制的产物，也是主菜单 5/6 可以直接喂回去的轨迹文件）。
    let default_out = cfg.paths.vision_traj_json.clone();
    let answered = prompt::line_required(&format!("保存到（回车={}）: ", default_out))?;
    let path = if answered.trim().is_empty() {
        std::path::PathBuf::from(&default_out)
    } else {
        std::path::PathBuf::from(answered.trim())
    };
    save_vision_record(&path, &rec, &post, &params, cfg.execution.global_scale, cfg.tool.active_id, &mut solver)?;
    println!("已保存：{}", path.display());
    println!(
        "轨迹内容：keys {} 点（8ms 插值前，方案 2 用）/ points {} 点（8ms 伺服流，方案 3 用）",
        post.q_pre.len(),
        post.q.len()
    );
    println!("回放：方案 3 → `6 {} 3`（只发不收）；方案 2 → `6 {} 2`（笛卡尔过渡）", path.display(), path.display());
    Ok(())
}
