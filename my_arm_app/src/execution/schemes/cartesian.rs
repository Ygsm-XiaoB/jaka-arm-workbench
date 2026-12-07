//! 方案 2（笛卡尔过渡）：动态 tol 切角 + 背压。
//!
//! `tol`（过渡半径）由当前段与相邻段的笛卡尔距离共同决定，并受三条约束压制：
//! 大转角（> 0.5 rad ≈ 28°）、短段（Δd ≤ 3mm 不判转角）、大姿态变化（> 5°）都收缩 tol 到
//! `tol_min` 或 0，防止控制器跳过点或产生 J6 速度尖峰。终点连发两次（先小 tol，再 0）确保精确到达。

use std::sync::{Arc, Mutex};

use libjaka::JakaA5;
use robot_behavior::RobotException;

use super::super::backpressure::wait_until_queue_ready;
use super::super::cmd_channel::set_cmd;
use super::super::fk::calc_cartesian_for_jaka;
use super::super::robot_io::{LockExt, poll_until_arrived};

use crate::public::utils::{calc_cart_dist, pose_from_mm_deg};
use crate::config::ExecutionConfig;

/// 【方案2】：带过渡半径（tol）的笛卡尔直线指令背压控流下发
/// 循环调用 move_to，底层会自动在点之间做圆弧过渡，速度不中断。
pub fn exec_cartesian_blending(
    robot: &Arc<Mutex<JakaA5>>, 
    traj_joints: &[[f64; 6]], 
    traj_poses: &[[f64; 6]],
    cfg: &ExecutionConfig
) -> anyhow::Result<()> {
    if traj_joints.is_empty() { return Err(RobotException::CommandException( "传入的轨迹点为空！".to_string()).into()); }
    if traj_poses.is_empty() { println!("[笛卡尔平滑模式] 笛卡尔位姿数据为空，降级为FK计算"); }
    
    println!("[笛卡尔平滑模式] 正在执行（共 {} 个关键点）...", traj_joints.len());
    let mut has_warned = false;
    let total_wps = traj_joints.len();

    // 读取 JSON 里的位姿，如果没带位姿再降级，借助 rsbullet 算 FK
    let get_pose = |idx: usize| -> anyhow::Result<[f64; 6]> {
        if idx < traj_poses.len() { // 如果传入了位姿，且长度足够
            Ok(traj_poses[idx])
        } else { // 没传位姿，或者位姿长度对不上
            calc_cartesian_for_jaka(&traj_joints[idx])
        }
    };
    // 缓存上一帧
    let mut prev_pose_array = get_pose(0)?;

    // 因为已到达轨迹起点，所以从第 2 个点开始执行
    for n in 1..total_wps + 1 { 
        // 为防止倒数第二点 tol 语义污染终点，多循环 1 次，终点发两次，
        // 第一次使用小 tol，第二次 tol = 0.0 确保精确到达
        let i = if n < total_wps { n } else { total_wps - 1 };

        let wp = &traj_joints[i];
        let pose_array = get_pose(i)?;

        // 根据当前段的笛卡尔距离(Δd)，动态调整tol（过渡半径） 
        // 计算当前段的距离与下一段的距离：JAKA 的 tol 不能大于相邻线段长度，否则会跳过该点
        let delta_d = calc_cart_dist(&pose_array, &prev_pose_array);
        let next_delta_d = if i + 1 < total_wps {
            match get_pose(i + 1) {
                Ok(next) => calc_cart_dist(&next, &pose_array),
                // 不静默兜底：位姿来源只有两种（文件里带了，不会失败；或 FK 现算，可能失败），
                // 走到这里说明 **FK 失败**，而过渡半径要靠"到下一个点的距离"，
                // 拿当前段距离顶替会让 tol 判断失真、继续下发一个未验证的切角。
                // 因此保留降级，但给出明显告警，便于事后排查。
                Err(err) => {
                    eprintln!(
                        "[笛卡尔平滑模式] 警告：第 {} 点位姿计算失败（{}）；本段过渡半径退化为按 Δd 估计",
                        i + 2,
                        err
                    );
                    delta_d
                }
            }
        } else {
            0.0
        };
        let neighbor_min = if i + 1 < total_wps {
            delta_d.min(next_delta_d)
        } else {
            delta_d
        };
        // 如果是最后一个点，发两次，必须精确到达，第一次使用小 tol ，第二次 tol = 0.0 确保精确到达
        let mut dynamic_tol = if i == total_wps - 1 {
            if n == total_wps - 1 {
                0.1
            } else {
                0.0
            }
        } else {
            (delta_d * cfg.tol_scale_factor)
                .min(neighbor_min * cfg.tol_neighbor_ratio)
                .clamp(cfg.tol_min, cfg.tol_max)
        };
        // 计算连续三点的空间转角，识别大曲率拐角（用位姿的相对方向向量计算），强制限制 tol 为最小值
        let mut turn_angle = 0.0;
        // 短段不判转角：Δd 只有 1~2mm 时，位姿/IK 噪声足以把"方向夹角"抬到 90°，
        // 于是 `dynamic_tol` 被误压到 `tol_min`，每个点都必须精确减速到位。
        // 实测：Δd p50=1.16mm 的段里 39% 的点命中该判据、tol 变 0.01mm，是顿挫最重的一段。
        // 只有当前段长度 > 3mm 时方向向量才有意义。
        if i > 1 && i < total_wps - 1 && delta_d > 3.0 {
            let prev_pose = get_pose(i - 1)?;
            let next_pose = get_pose(i + 1)?;
            let vec_in = [
                pose_array[0] - prev_pose[0],
                pose_array[1] - prev_pose[1],
                pose_array[2] - prev_pose[2],
            ];
            let vec_out = [
                next_pose[0] - pose_array[0],
                next_pose[1] - pose_array[1],
                next_pose[2] - pose_array[2],
            ];
            let dot = vec_in[0] * vec_out[0] + vec_in[1] * vec_out[1] + vec_in[2] * vec_out[2];
            let norm_in = (vec_in[0] * vec_in[0] + vec_in[1] * vec_in[1] + vec_in[2] * vec_in[2]).sqrt();
            let norm_out = (vec_out[0] * vec_out[0] + vec_out[1] * vec_out[1] + vec_out[2] * vec_out[2]).sqrt();
            if norm_in > 1e-6 && norm_out > 1e-6 {
                // acos 算出夹角（0 表示直行，PI/2 表示 90 度大拐角）
                turn_angle = (dot / (norm_in * norm_out)).clamp(-1.0, 1.0).acos();
            }
        }
        // 大拐角（约 28 度）绝不切大圆角，直接收缩 tol 防止奇异。
        dynamic_tol = if turn_angle > 0.5 { cfg.tol_min } else { dynamic_tol };

        // 姿态变化 drot 也纳入判断：tol 只作用于位置，姿态是硬转，短线段 + 大姿态变化会带来 J6 速度尖峰。
        let drot = [
            (pose_array[3] - prev_pose_array[3]).abs(),
            (pose_array[4] - prev_pose_array[4]).abs(),
            (pose_array[5] - prev_pose_array[5]).abs(),
        ]
            .into_iter()
            .fold(0.0_f64, f64::max);
        if drot > 5.0 {
            dynamic_tol = 0.0;
        }

        // 根据当前段的最大关节跨度(Δq)，动态调整safety_window（安全窗口）。
        // **首点没有"上一个点"**：单关键点段（`total_wps == 1`，例如工序文件只有一个目标
        // 且抽稀后只剩 1 个键点）会走到 `i == 0`，此时 Δq 记 0 —— 下面的等待在 `i > 1` 才执行，
        // 不会用 0 窗口去等；不做 `i - 1` 会让 usize 下溢直接 panic。
        let mut delta_q: f64 = 0.0;
        if i > 0 {
            for j in 0..6 {
                let diff = (wp[j] - traj_joints[i - 1][j]).abs();
                if diff > delta_q { delta_q = diff; }
            }
        }
        // 窗口必须小于段长
        let scale = cfg.window_scale_factor;
        let upper = cfg
            .window_max
            .min((delta_q * 0.9).max(cfg.window_min))
            .max(cfg.window_min);
        let safety_window = (delta_q * scale).clamp(cfg.window_min, upper);
       
        // 排故模式下，检查队列就绪情况
        if cfg.debug_frames {
            println!("下发第 {:>3}/{} 点 | Δd: {:>2.1} mm | tol: {:.1} mm | Δq: {:.3} rad | Δ姿态 {:.1}° | 窗口: {:.3} rad",
                    i, total_wps - 1, delta_d, dynamic_tol, delta_q, drot, safety_window
            );
        }
        // 每段开始前响应 Ctrl+C
        if crate::public::utils::abort_requested() {
            anyhow::bail!("[笛卡尔平滑模式] 收到 Ctrl+C 中止请求（第 {} 点）", i);
        }
        // 如果是第一个点，此时控制器还没收到指令，直接发。
        if i > 1 {
            wait_until_queue_ready(robot, wp, safety_window, cfg, &mut has_warned)?;
        }

        // 下发轨迹点
        let target_pose = pose_from_mm_deg(&pose_array);
        set_cmd(*wp); // 记录 q_cmd（该点目标关节角）
        {
            let mut r = robot.lock_ok(); //加锁
            // 连续平滑下发中间点（非阻塞，tol > 0）
            if let Err(e) = r.move_to_with_tol(target_pose, dynamic_tol ) {
                println!("[笛卡尔平滑模式] TCP 报错：下发第 {}/{} 点(tol={:.1}mm) 失败: {:?}",
                          i, total_wps - 1, dynamic_tol , e);
                return Err(e.into());
            }
        } // 释放锁
        prev_pose_array = pose_array;
    }

    println!("[笛卡尔平滑模式] 等待控制器执行完剩余轨迹...");
    let final_target = *traj_joints.last().unwrap();
    poll_until_arrived(robot, &final_target, cfg, true)?;
    
    println!("[笛卡尔平滑模式] 轨迹执行完毕。");
    Ok(())
}
