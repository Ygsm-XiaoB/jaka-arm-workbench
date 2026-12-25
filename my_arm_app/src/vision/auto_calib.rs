//! 自动标定流程（位姿遍历 + 取帧 + 手眼求解）。
//!
//! 内参与自动手眼共用同一套骨架，所以把**通用流程**集中在这里：
//!
//! - 位姿表（唯一真源，改幅度只改这里）；
//! - 限位预检（走之前一次性校验，避免走到一半才失败）；
//! - 逐位姿走位 → 静置 → 多帧平均取观测 → 走完回起始位姿；
//! - 手眼求解 + 迭代剔除 + 交叉验证 + 位姿对落盘。
//!
//! 调用方：`src/app/calib.rs`（一级菜单 `2.1` / `2.2` 选自动时）。手眼只读诊断另有独立程序
//! `examples/handeye_sync.rs`。
//!
//! **不在这里做的事**：交互（`ask`/`ask_yes`）与写 config。入口层要按现场习惯问话，
//! 库层只把结果交出去。

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, ensure};

use super::calib::CalibSample;
use super::detect::BoardPoint;
use super::handeye::{HandEyeDiag, pairs_from_observations, residual_diag, solve_ax_xb};
// 依赖方向固定为 auto_calib → observe → {detect, pnp, public::geom}：
// 不要从门面 `crate::vision::` 取这些（那会让 mod ↔ auto_calib 成环）。
use super::observe::{
    SAMPLE_FRAMES, average_observation, average_points, flange_pose_prefer_controller,
};
use crate::public::geom::{Iso, iso_to_pose7};
use crate::config::{AppConfig, CameraIntrinsics};
use crate::execution::{read_robot_state, wait_until_target_reached};
use crate::public::utils::FkSolver;

/// 相机源槽：命令与预览线程共用的同一把锁（类型与 `vision::src_slot()` 一致）。
///
/// 用槽而不是 `&mut dyn FrameSource`，是为了取帧那一下才持锁——否则整段自动流程
/// 会占住相机几十秒，预览画面冻结。
pub use super::frame::SrcSlot;

/// 机械臂句柄（与各 example / 视觉端同一类型）。
pub type Robot = Arc<Mutex<libjaka::JakaA5>>;

/// 内参每个位姿到位后的静置（ms）。
///
/// 臂刚停稳时的残余振动会让角点抖，实测 500ms 不够；内参要的是"干净的角点"，
/// 所以比手眼多等 500ms。
pub const INTRINSICS_SETTLE_MS: u64 = 1500;

/// 手眼每个位姿到位后的静置（ms）。
///
/// 为什么比内参短（1000ms vs 1500ms）：静置越久，读取的 `q` 与那一帧图像的时间差越大，
/// 而手眼对 `T_b_f` 与 `T_ci_p` 的时间差敏感；内参只需要角点稳定，不受这个约束。
pub const HANDEYE_SETTLE_MS: u64 = 1000;

// ==========================================================================
// 位姿表（唯一真源）
// ==========================================================================

/// 自动**内参**标定用的关节增量（rad，相对起始位姿）。
///
/// J1~J3 只给 **±5°**（±10° 时板整体出画、覆盖反而更差），
/// J4 **+15° / −12°**（负向不对称：−15° 时板整体出视野，实测连拍 20 组全部检不出，
/// 那一档位姿的图只能作废）、J5 **±15°**、J6 **±12°**，最后 3 个是叠加倾斜的组合位姿。
/// 目的不是"让机械臂走远"，而是让板落在画面四角、带不同倾斜——张正友要的是
/// **覆盖与倾斜**，不是运动量。
pub(crate) fn auto_intrinsics_deltas_rad() -> Vec<[f64; 6]> {
    let d = |v: [f64; 6]| v.map(f64::to_radians);
    vec![
        d([5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        d([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, 5.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, -5.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, 5.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, -5.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, 15.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, -12.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, 15.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, -15.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, 0.0, 12.0]),
        d([0.0, 0.0, 0.0, 0.0, 0.0, -12.0]),
        d([4.0, 4.0, 0.0, 9.0, -9.0, 0.0]),
        d([-4.0, -4.0, 0.0, -9.0, 9.0, 0.0]),
        d([5.0, -5.0, 5.0, 7.5, 7.5, 9.0]),
    ]
}

/// 自动**手眼**标定用的关节增量（rad，相对起始位姿）。
///
/// AX=XB 只能靠**转动**解出来，只平移不转是解不出的。J1~J3 给 ±6°（让相机平移几十毫米），
/// J4 **±10°**（旋转激励最大的轴；±15° 时棋盘格整体出视野）、
/// J5 ±14°、J6 ±12°，最后 1 个组合。末端位移约 20~40mm。
pub(crate) fn auto_handeye_deltas_rad() -> Vec<[f64; 6]> {
    let d = |v: [f64; 6]| v.map(f64::to_radians);
    vec![
        d([6.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        d([-6.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, 6.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, -6.0, 0.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, 6.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, -6.0, 0.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, 10.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, -10.0, 0.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, 14.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, -14.0, 0.0]),
        d([0.0, 0.0, 0.0, 0.0, 0.0, 12.0]),
        d([0.0, 0.0, 0.0, 0.0, 0.0, -12.0]),
        d([3.0, 3.0, 0.0, 10.0, 0.0, 0.0]),
    ]
}

/// 自动**视位样本**（`2.5`）用的位姿表。
///
/// 比手眼表多 8 个位姿：跨视位校准最终要解 `G(T)`（6 参刚体；9 参还带 `k_t`/`k_s`），
/// 可辨识性要求样本在**深度 `z`、绕光轴 `φ`、径向偏心 `r`** 三个方向都拉开档位——
/// 全挤在 J4/J5 几度的小角度里，样本落在一张薄壳上，`C6` 的平移分量与将来的 `C9`
/// 非刚体项都解不出来（附录 H §10.9 的可观测性分析）。
///
/// 前 13 个直接沿用 [`auto_handeye_deltas_rad`]（两套流程的样本可比），后 8 个专补三类激励：
/// **深度**（J2/J3 反向，末端前后移动）、**roll**（J6 大角度）、**径向**（J1 大角度）。
/// 改幅度只改这里。
pub(crate) fn auto_sample_deltas_rad() -> Vec<[f64; 6]> {
    let d = |v: [f64; 6]| v.map(f64::to_radians);
    let mut v = auto_handeye_deltas_rad();
    v.extend([
        // 深度：J2 与 J3 反向，让末端沿视线前后走（改变板到相机的距离）
        d([0.0, 4.0, -4.0, 0.0, 0.0, 0.0]),
        d([0.0, -4.0, 4.0, 0.0, 0.0, 0.0]),
        d([0.0, 7.0, -7.0, 0.0, 0.0, 0.0]),
        d([0.0, -7.0, 7.0, 0.0, 0.0, 0.0]),
        // roll：J6 大角度，给"绕光轴转动"充分激励
        d([0.0, 0.0, 0.0, 0.0, 0.0, 20.0]),
        d([0.0, 0.0, 0.0, 0.0, 0.0, -20.0]),
        // 径向：J1 大角度，板在视野里整体偏心，检验"径向放大"项
        d([10.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        d([-10.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]);
    v
}

#[cfg(test)]
mod pose_table_tests {
    use super::*;

    /// 诊断：逐个数出每个样本位姿把末端移动了多少毫米。
    /// 位移接近 0 的位姿对跨视位反解没有信息量，反而会拉高残差。
    #[test]
    fn sample_poses_move_the_end_effector() {
        let mut solver = FkSolver::new().unwrap();
        let q0 = [0.5712, 1.2069, -1.1109, 0.7710, 1.4189, 0.6681];
        let p0 = solver.fk(&q0).unwrap().translation.vector;
        for (k, d) in auto_sample_deltas_rad().iter().enumerate() {
            let mut q = q0;
            for j in 0..6 {
                q[j] += d[j];
            }
            let p = solver.fk(&q).unwrap().translation.vector;
            let deg = d.map(f64::to_degrees);
            println!(
                "位姿 {:2}: 位移 {:6.1} mm   delta(deg)=[{:.1},{:.1},{:.1},{:.1},{:.1},{:.1}]",
                k + 1,
                (p - p0).norm() * 1000.0,
                deg[0], deg[1], deg[2], deg[3], deg[4], deg[5]
            );
        }
    }
}

// ==========================================================================
// 小工具
// ==========================================================================

/// 把 6 个关节角按度拼成一行（逐位姿打印用）。
pub(crate) fn joint_str(q: &[f64; 6]) -> String {
    q.iter()
        .enumerate()
        .map(|(i, v)| format!("J{}={:.2}", i + 1, v.to_degrees()))
        .collect::<Vec<_>>()
        .join(" ")
}

/// 走之前一次性校验所有目标位姿在限位内。
///
/// 必须放在循环外面：走到一半才发现超限，机械臂已经动了（生成端同理）。
pub(crate) fn check_limits(q0: &[f64; 6], deltas: &[[f64; 6]]) -> Result<()> {
    for (k, dlt) in deltas.iter().enumerate() {
        for j in 0..6 {
            let t = q0[j] + dlt[j];
            ensure!(
                t >= crate::config::A5_JOINT_MIN[j] && t <= crate::config::A5_JOINT_MAX[j],
                "位姿 #{} 的 J{} 超限（{:.2}°）",
                k + 1,
                j + 1,
                t.to_degrees()
            );
        }
    }
    Ok(())
}

/// 取一组内参角点：多帧平均，检不出就重试（最多 20 组）。
///
/// 与视觉端手动内参用的是同一段逻辑（`average_points`
/// 内部已经最多试 `n×6` 帧，这里再包一层是因为现场常见"整组都检不出"）。
pub(crate) fn grab_points(
    src: &SrcSlot,
    cfg: &AppConfig,
    save: Option<(&Path, usize)>,
) -> Result<Option<(Vec<BoardPoint>, usize, usize)>> {
    let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
    let s = g.as_mut().context("相机被占用（来源未就绪）")?;
    for attempt in 0..20 {
        if let Some((points, used, w, h)) =
            average_points(&mut **s, &cfg.vision.target, SAMPLE_FRAMES, save)?
        {
            println!(
                "  {} 帧平均成 1 组点（{} 个点，画面 {}x{}）",
                used,
                points.len(),
                w,
                h
            );
            return Ok(Some((points, w, h)));
        }
        println!(
            "  [重试 {}/20] 这一组 {} 帧里检出不足（板要完整、别被挡）",
            attempt + 1,
            SAMPLE_FRAMES
        );
        // 重试之间歇 100ms：让自动曝光/对焦有机会收敛，否则下一轮还是同样几张废帧。
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(None)
}

// ==========================================================================
// 内参：自动遍历
// ==========================================================================

/// 自动内参：机械臂按位姿表走一圈，每个位姿取一组角点，走完回到起始位姿。
///
/// 返回 `samples`（可能少于位姿数，检不出的位姿会被跳过），**不求解**——求解与
/// 结果处理（`coverage_report` / `calibrate_intrinsics` / 问是否写回）留给调用方，
/// 因为两个入口的文案与写回策略不同。
///
/// 板要固定不动：内参本质上要"板相对相机有不同位置与倾斜"，臂带着相机走等效。
pub(crate) fn collect_intrinsics_samples(
    cfg: &AppConfig,
    robot: &Robot,
    src: &SrcSlot,
    save_dir: &Path,
) -> Result<Vec<CalibSample>> {
    // 先把板居中（内参还没标，用角点质心 + 板尺寸的尺度，不依赖任何标定）。
    // 居中只做小幅精修（相机系 ≈ 法兰系，不引入手眼）；粗居中由人工摆放完成。
    if let Err(e) = super::center::auto_center(
        cfg,
        robot,
        src,
        None,
        20.0,
        0.0,
        cfg.vision.center.max_iters.max(1),
    ) {
        println!("[居中] 跳过：{e}");
    }
    let deltas = auto_intrinsics_deltas_rad();
    let q0 = read_robot_state(robot)?;
    println!("[起始] 当前关节（deg）：{}", joint_str(&q0));
    check_limits(&q0, &deltas)?;

    let mut samples: Vec<CalibSample> = Vec::new();
    for (k, dlt) in deltas.iter().enumerate() {
        // 视野自适应：先按 100% 幅度走；整组都检不出就把这一档的关节增量缩到 2/3、再缩到 1/3。
        // 判据是"这一组能不能凑够帧"——板出画时缩角度比加等待有效；三档都不行才放弃这个位姿。
        let mut got: Option<(Vec<BoardPoint>, usize, usize)> = None;
        for (stage, div) in [(0usize, 1.0f64), (1, 2.0 / 3.0), (2, 1.0 / 3.0)] {
            let mut target = q0;
            for j in 0..6 {
                target[j] += dlt[j] * div;
            }
            if stage > 0 {
                println!(
                    "  [退让 {}/3] 上一档检不出棋盘格，幅度缩到 {}%",
                    stage,
                    (div * 100.0).round() as i32
                );
            }
            println!(
                "\n[位姿 {}/{}] 目标（deg）：{}",
                k + 1,
                deltas.len(),
                joint_str(&target)
            );
            wait_until_target_reached(robot, target, &cfg.execution)?;
            std::thread::sleep(Duration::from_millis(INTRINSICS_SETTLE_MS));
            match grab_points(src, cfg, Some((save_dir, samples.len() + 1)))? {
                Some((points, w, h)) => {
                    println!("  拍到 {} 个点（画面 {}x{}）", points.len(), w, h);
                    got = Some((points, w, h));
                    break;
                }
                None => println!("  ⚠ 这一档没抓到完整棋盘格"),
            }
        }
        match got {
            Some((points, w, h)) => samples.push(CalibSample { points, w, h }),
            None => println!("  [放弃] 三档都检不出（100% / 67% / 33%），跳过这个位姿"),
        }
    }

    println!("\n[回归] 回到起始位姿...");
    wait_until_target_reached(robot, q0, &cfg.execution)?;
    Ok(samples)
}

// ==========================================================================
// 手眼：自动遍历
// ==========================================================================

/// 自动手眼：机械臂按位姿表走一圈，每个位姿记一对 `(T_b_f, T_ci_p)`，走完回到起始位姿。
///
/// 返回原始位姿对（未做相对位姿展开），交给 [`solve_handeye_and_report`]。
pub(crate) fn collect_handeye_pairs(
    cfg: &AppConfig,
    robot: &Robot,
    intr: &CameraIntrinsics,
    src: &SrcSlot,
    save_dir: &Path,
) -> Result<Vec<(Iso, Iso)>> {
    // 先把板居中并摆正（有内参，走 PnP）。居中只做小幅精修（不引入手眼），粗居中由人工摆放完成。
    if let Err(e) = super::center::auto_center(
        cfg,
        robot,
        src,
        Some(intr),
        15.0,
        2.0,
        cfg.vision.center.max_iters.max(1),
    ) {
        println!("[居中] 跳过：{e}");
    }
    let deltas = auto_handeye_deltas_rad();
    let q0 = read_robot_state(robot)?;
    println!("[起始] 当前关节（deg）：{}", joint_str(&q0));
    check_limits(&q0, &deltas)?;

    let mut solver = FkSolver::new()?;
    let mut pairs: Vec<(Iso, Iso)> = Vec::new();
    for (k, dlt) in deltas.iter().enumerate() {
        // 视野自适应：与内参、视位样本同一套——100% 幅度看不到板就缩到 2/3、再缩到 1/3。
        // 手眼多一层约束：`T_b_f` 必须对应"拍那一帧时的关节角"，所以每档都要重新读 q 与法兰位姿。
        let mut got: Option<(Iso, Iso, usize, f64)> = None;
        for (stage, div) in [(0usize, 1.0f64), (1, 2.0 / 3.0), (2, 1.0 / 3.0)] {
            let mut target = q0;
            for j in 0..6 {
                target[j] += dlt[j] * div;
            }
            if stage > 0 {
                println!(
                    "  [退让 {}/3] 上一档看不到板，幅度缩到 {}%",
                    stage,
                    (div * 100.0).round() as i32
                );
            }
            println!(
                "\n[位姿 {}/{}] 目标（deg）：{}",
                k + 1,
                deltas.len(),
                joint_str(&target)
            );
            wait_until_target_reached(robot, target, &cfg.execution)?;
            std::thread::sleep(Duration::from_millis(HANDEYE_SETTLE_MS));

            let q = read_robot_state(robot)?;
            // `T_b_f` 优先用控制器上报的法兰位姿（自算 FK 与它差 1.62mm，
            // 与手眼位置残差同量级）；控制器不给位姿时退回 bullet FK。
            let (fk, from_ctrl) = flange_pose_prefer_controller(robot, &mut solver, &q)?;
            println!(
                "  T_b_f 来源：{}",
                if from_ctrl {
                    "控制器 flange pose"
                } else {
                    "bullet FK（兜底）"
                }
            );
            // 取帧那一下才持锁，其余时间预览线程还能用相机。
            let obs = {
                let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
                let s = g.as_mut().context("相机被占用（来源未就绪）")?;
                // 每帧独立解 PnP（DLT + 板法向物理先验），不传上一帧位姿做初值：
                // 那会把第一帧的错支锁死（实测 15 对里有 11 对差 180°），独立求解 15/15 正常。
                average_observation(
                    &mut **s,
                    &cfg.vision.target,
                    intr,
                    SAMPLE_FRAMES,
                    Some((save_dir, pairs.len() + 1)),
                    &cfg.vision.camera.depth,
                )?
            };
            match obs {
                Some((iso, used, rms)) => {
                    got = Some((fk, iso, used, rms));
                    break;
                }
                None => println!("  ⚠ 这一档没拿到观测（有效帧不足）"),
            }
        }
        match got {
            Some((fk, iso, used, rms)) => {
                let t = iso.translation.vector;
                println!(
                    "  观测 OK：{}，rms 均值 {rms:.2}px，T_ci_p=({:.1}, {:.1}, {:.1})mm",
                    if used >= 3 {
                        format!("{used} 帧平均")
                    } else {
                        format!("单帧兜底（只成 {used} 帧）")
                    },
                    t.x,
                    t.y,
                    t.z
                );
                pairs.push((fk, iso));
            }
            None => println!(
                "  [放弃] 三档都没拿到观测（100% / 67% / 33%），跳过位姿 #{}",
                k + 1
            ),
        }
    }

    println!("\n[回归] 回到起始位姿...");
    wait_until_target_reached(robot, q0, &cfg.execution)?;
    Ok(pairs)
}

// ==========================================================================
// 手眼：求解与报告（两个入口共用）
// ==========================================================================

/// 求解 `A X = X B` 并打印诊断。
///
/// 比早期手动路径多做三件事：先把位姿对落盘到 `dir/handeye_pairs.json`（可离线复盘）、
/// 打印每对 `|R_A|` vs `|R_B|`（FK 与视觉是否同步的直接证据）、迭代剔掉最差 10% 再解；
/// 最后用解出的 `T_f_ci` 反推 `T_b_p` 做交叉验证（板固定 → 应是同一个点）。
pub(crate) fn solve_handeye_and_report(dir: &Path, pairs: &[(Iso, Iso)]) -> Result<(Iso, HandEyeDiag)> {
    let mut ab: Vec<(Iso, Iso)> = pairs_from_observations(pairs, true);
    println!("  可用相对位姿对：{}", ab.len());

    // 先把原始配对落盘：以后可以离线反复分析，不用再动机械臂。
    let dump: Vec<serde_json::Value> = pairs
        .iter()
        .map(|(fk, obs)| {
            serde_json::json!({
                "fk": iso_to_pose7(fk),
                "tct": iso_to_pose7(obs),
            })
        })
        .collect();
    match serde_json::to_string_pretty(&dump) {
        Ok(txt) => {
            let path = dir.join("handeye_pairs.json");
            match std::fs::write(&path, txt) {
                Ok(()) => println!("  [数据] 已保存 {}", path.display()),
                Err(e) => println!("  ⚠ 保存位姿对失败（不影响求解）：{e}"),
            }
        }
        Err(e) => println!("  ⚠ 序列化位姿对失败（不影响求解）：{e}"),
    }

    // AX=XB 的必要条件：|angle(R_A)| == |angle(R_B)|。法兰转了多少度，相机里就该
    // 看到板反向转多少度；这一项成片对不上，说明 FK 与视觉不同步。
    println!("  旋转角比对（|R_A| vs |R_B|）：");
    for (k, (a, b)) in ab.iter().enumerate().take(15) {
        let ra = a.rotation.angle().to_degrees();
        let rb = b.rotation.angle().to_degrees();
        println!(
            "    对 {:02}: A={:6.2}°  B={:6.2}°  差={:+7.2}°",
            k + 1,
            ra,
            rb,
            ra - rb
        );
    }

    let mut final_x = solve_ax_xb(&ab)?.0;
    let mut final_diag = residual_diag(&final_x, &ab);
    for round in 0..6 {
        if ab.len() < 6 {
            break;
        }
        let (x, _) = solve_ax_xb(&ab)?;
        let mut res: Vec<(f64, usize)> = ab
            .iter()
            .enumerate()
            .map(|(i, (a, b))| {
                let left = *a * x;
                let right = x * *b;
                ((left.translation.vector - right.translation.vector).norm(), i)
            })
            .collect();
        res.sort_by(|p, q| q.0.partial_cmp(&p.0).unwrap_or(std::cmp::Ordering::Equal));
        let keep_n = ((ab.len() * 9) / 10).max(6);
        let mut keep_idx: Vec<usize> = res.iter().skip(ab.len() - keep_n).map(|(_, i)| *i).collect();
        keep_idx.sort_unstable();
        let kept: Vec<(Iso, Iso)> = keep_idx.iter().map(|&i| ab[i]).collect();
        let diag = residual_diag(&x, &kept);
        println!(
            "  迭代 {}：{} 对，残差 max {:.2}mm / {:.2}°",
            round + 1,
            kept.len(),
            diag.max_trans_mm,
            diag.max_rot_deg
        );
        let ok = diag.max_trans_mm < 3.0 && diag.max_rot_deg < 1.0;
        final_x = x;
        final_diag = diag;
        ab = kept;
        if ok {
            break;
        }
    }

    // 交叉验证：用解出的 `T_f_ci` 反推每个位姿的 `T_b_p`。板固定 → 必须是同一个点；
    // 极差大说明**数据本身矛盾**，不是求解器的事。
    {
        let mut tbt: Vec<[f64; 3]> = Vec::new();
        for (fk, tct) in pairs.iter() {
            let t = (*fk * final_x * *tct).translation.vector;
            tbt.push([t.x, t.y, t.z]);
        }
        let n = tbt.len() as f64;
        let mean = [
            tbt.iter().map(|p| p[0]).sum::<f64>() / n,
            tbt.iter().map(|p| p[1]).sum::<f64>() / n,
            tbt.iter().map(|p| p[2]).sum::<f64>() / n,
        ];
        let maxdev = tbt
            .iter()
            .map(|p| {
                ((p[0] - mean[0]).powi(2) + (p[1] - mean[1]).powi(2) + (p[2] - mean[2]).powi(2))
                    .sqrt()
            })
            .fold(0.0f64, f64::max);
        println!(
            "[交叉验证] T_b_p 均值 ({:.1},{:.1},{:.1})，到均值最大偏离 {:.1}mm（板应固定，理想 <5mm）",
            mean[0], mean[1], mean[2], maxdev
        );
    }

    Ok((final_x, final_diag))
}
