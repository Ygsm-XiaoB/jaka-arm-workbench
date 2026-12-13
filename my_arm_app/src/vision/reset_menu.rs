//! 视觉闭环复位（`r <n>`）的能力层：观测 / 运动 / 读关节三个回调的构造，
//! 以及 `cmd_reset` 的流程编排。菜单与交互在 `src/app/`，闭环本身在 `vision::reset`。
//!
//! 不变量：观测回调吐出的 `T_f_p` 必须是**同一支**（翻支帧先翻正、跳变帧丢弃），
//! 否则闭环会朝反方向走。

// 相机单例在 `vision::camera`，输入中枢在 `public::input`：这里 glob 引进来，
// `src_slot` / `ensure_preview_source` / `busy_guard` 直接用。

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use anyhow::{Context, Result, bail};
use nalgebra as na;

use libjaka::JakaA5;

use crate::config::AppConfig;
use crate::execution::{
    LockExt, get_pose_entry, read_robot_state, wait_until_target_reached,
};
use crate::planning::KinematicsSolver;
use crate::public::prompt;
use crate::vision::{
    Iso, pose7_to_iso,
    reset::{MoveFn, ObserveFn, ReadQFn, ResetParams, ResetReport, rel_pose_usable, reset_to},
};
use crate::vision::camera::*;
use crate::execution::ask_keys;// 列出 current_state.json 里已有的 poses 键。

/// 构造"视觉观测"闭包：从视觉线程槽取最新 `T_ci_p` → `T_f_p`，
/// 经 180° 校正与跳变闸门后返回 `(当前关节, T_f_p)`；超时仍未取到合格帧则返回 `Ok(None)`。
///
/// `last_good` 由调用方持有而不是闭包内私有：将来若要连续跑多段复位，段间必须能清空，
/// 否则下一段第一帧会被跳变闸门当成翻支帧丢掉。
pub fn make_observe(
    slot: crate::vision::frame::ObsSlot,
    f_c: Iso,
    rel_f_p: Iso,
    flip_rot_deg: f64,
    obs_jump_max_mm: f64,
    obs_timeout: Duration,
    robot: Arc<Mutex<JakaA5>>,
    last_good: Arc<Mutex<Option<Iso>>>,
) -> Box<ObserveFn<'static>> {
    Box::new(move || -> Result<Option<([f64; 6], Iso)>> {
        let t0 = Instant::now();
        loop {
            if let Some(obs) = slot.try_take() {
                let mut f_p = f_c * obs.t_ci_p;
                // 180° 校正：视觉线程偶发"绕板法向翻支"，此时平移几乎不变、姿态差 ~180°
                // （实测 Δt=1.64mm、Δθ=178.92°）。用 poses 的 rel_f_p 作**绝对参考**翻回正确的一支。
                let da = f_p.rotation.angle_to(&rel_f_p.rotation).to_degrees();
                // 判据**只看姿态差**：若还要求"平移差 <5mm"，板一移动平移差就 >5mm，翻支帧会漏过去
                // （实测 371mm/2.14° 的残差就是这么来的）。真正的"板移动"是平移差大、姿态几乎不变
                // （da≈0），不会被误翻。
                // 打印只在**真判翻支**时输出，标签 `[翻支]`：这里的 dt 是"两个平移向量直接相减"
                // （不含姿态耦合），与 `reset.rs` 的 `[增量]`（`T_cur·T_ref⁻¹` 的平移分量）不是同一个
                // 量——常驻打印会让现场把 2.5mm 误读成残差（实际残差 11.7mm 里 ~11mm 是 2° 在
                // 315mm 力臂上的旋转耦合）。
                if da > flip_rot_deg {
                    let dt = (f_p.translation.vector - rel_f_p.translation.vector).norm();
                    println!("[翻支] 平移向量差 {dt:.2}mm / 姿态差 {da:.2}° → 翻正 180°");
                    let rz = Iso::from_parts(
                        na::Translation3::identity(),
                        na::UnitQuaternion::from_axis_angle(
                            &na::Vector3::z_axis(),
                            std::f64::consts::PI,
                        ),
                    );
                    f_p = f_p * rz;
                }
                // `lock_ok()` 只对 `Mutex<JakaA5>` 实现（`LockExt`）；这里锁的是 `Option<Iso>`，
                // 走标准 `lock()`。
                let mut lg = last_good
                    .lock()
                    .map_err(|_| anyhow::anyhow!("last_good 锁中毒"))?;
                let jump = lg
                    .as_ref()
                    .map(|g| (f_p.translation.vector - g.translation.vector).norm())
                    .unwrap_or(0.0);
                // 闸门值来自 `vision.reset.obs_jump_max_mm`。丢弃时打印原因：现场日志里出现过
                // `[obs] dt=104.26mm` 只比闸门多 2mm 的情况，光看输出分不清它到底被丢了没有。
                if jump > obs_jump_max_mm {
                    println!(
                        "  ↑ 丢弃：与上一帧好观测跳变 {:.1}mm > 闸门 {:.0}mm（判翻支帧）",
                        jump, obs_jump_max_mm
                    );
                    drop(lg);
                    continue; // 翻支/噪声帧，丢弃后继续等
                }
                *lg = Some(f_p);
                drop(lg);
                let q = read_robot_state(&robot)?;
                return Ok(Some((q, f_p)));
            }
            // 超时值来自 `vision.reset.obs_timeout_ms`（默认 2500ms）：视觉线程在运动 / 曝光调整期间
            // 会连续出几帧不合格（翻支被跳变检测丢弃、或检测失败），超时太短会直接判"视觉不可用"。
            if t0.elapsed() > obs_timeout {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    })
}

/// 构造"低速执行"闭包：关节序列逐段 `wait_until_target_reached`。
///
/// 复位期间临时把 `global_scale` 压到 0.1（与 `cmd_reset` 原实现一致），结束后恢复。
pub fn make_mover(
    robot: Arc<Mutex<JakaA5>>,
    exec_cfg: crate::config::ExecutionConfig,
) -> Box<MoveFn<'static>> {
    Box::new(move |steps: &[[f64; 6]]| -> Result<()> {
        {
            let mut g = robot.lock_ok();
            g.set_scale(0.1);
        }
        // 倍率必须"先恢复、再上抛"：任何一步 `?` 早退都不能把 0.1 留给后续动作。
        // 症状是"整机突然变得特别慢"，很难联想到是上一次复位失败留下的。
        let result = (|| -> Result<()> {
            for q in steps.iter() {
                // 不打印每段目标：`wait_until_target_reached` 内部已经打「运动到目标点位」，
                // 这里再来一行只是噪声。
                wait_until_target_reached(&robot, *q, &exec_cfg)?;
            }
            Ok(())
        })();
        {
            let mut g = robot.lock_ok();
            g.set_scale(exec_cfg.global_scale);
        }
        result
    })
}

pub fn cmd_reset(
    cfg: &AppConfig,
    robot: &Arc<Mutex<JakaA5>>,
    state_file: &str,
    arg: &str,
) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    println!();
    println!("== 目标复位（视觉闭环） ==");
    let keys = ask_keys(state_file)?;
    if keys.is_empty() {
        bail!("current_state.json 里没有任何 poses：先做 2.4 工作面标定（建系视位会自动记一条），或在 config 里给 vision.default_rel_pose");
    }
    println!("已有位置：{}", keys.join(", "));
    let key = if !arg.is_empty() {
        arg.to_string()
    } else {
        // EOF 不回落成 "1"：复位是动机械臂的命令，不能在输入结束时替用户选目标。
        let k = prompt::line_required("要复位到哪个键？（回车=1）: ")?;
        if k.is_empty() { "1".to_string() } else { k }
    };
    let entry = get_pose_entry(state_file, &key)?
        .with_context(|| format!("poses[\"{key}\"] 不存在"))?;
    let rel = entry.rel_pose;
    let rel_f_p = match (&rel, &cfg.vision.default_rel_pose) {
        (Some(r), _) if rel_pose_usable(Some(r)) => pose7_to_iso(r)?,
        (_, Some(d)) if rel_pose_usable(Some(d)) => {
            println!("poses[\"{key}\"] 没有可用的 rel_pose，改用 config.vision.default_rel_pose");
            pose7_to_iso(d)?
        }
        _ => {
            bail!(
                "poses[\"{key}\"] 没有合法的 rel_pose，且 config.vision.default_rel_pose 也未设置。\n\
                 只能退回关节复位：请用执行端 `r {key}`（它会在视觉不可用时自动走关节）"
            )
        }
    };

    let f_c = pose7_to_iso(&cfg.vision.camera.to_flange.context("手眼未标定")?)?;
    let mut solver = KinematicsSolver::new()?;
    // 视觉线程每帧独立 PnP，不接收任何初值（没有跨次锚点）。
    // 复位参数全部来自 `config.json` 的 `vision.reset` 段：容差 / 轮数 / 步长 / 停滞检测 /
    // 观测闸门 / 三道安全阀。这里必须走 `From<&VisionResetConfig>`，不能写 `default()`——
    // 两者的值一旦漂开，打印出来的参数就和实际行为对不上。
    let params = ResetParams::from(&cfg.vision.reset);
    // 共享源：视觉线程与预览线程走同一把锁。
    ensure_preview_source(cfg);
    // 曝光自适应：与其他标定入口同一套做法——先按当前曝光试一帧，检不出才扫档。
    // 扫不出来不中止：复位本来就自带"目标丢失 → 沿光轴后退搜索"的兜底，
    // 在这个环节卡住反而挡住了它。guard 活到复位结束，收尾时恢复自动曝光。
    let _exposure_guard = crate::vision::exposure::best_effort(
        cfg,
        "——仍检不出就按原流程继续（目标可能不在视野，闭环与后退搜索会自己找）",
    );
    let thread = spawn_vision_thread(cfg);
    println!(
        "视觉线程已启动，开始闭环（最多 {} 轮，单步 ≤{:.0}mm / {:.0}°，停滞 {} 轮退出；\
         目标丢失时沿相机 Z 轴负方向后退 {:.0}mm 搜索，最多 {} 次）",
        params.max_iters,
        params.step_max_mm,
        params.step_max_deg,
        params.stall_rounds,
        params.search_back_scale * params.step_max_mm,
        params.search_back_max
    );

    let slot = thread.slot.clone();
    // 跳变检测：运动期间偶发的翻支帧（平移突变 ~110mm）会污染观测，让复位后几轮都跟错
    // （实测第 1 轮 1.63mm、执行后第 2/3 轮都 109~113mm）。与"上一帧好观测"差超过闸门的帧丢弃。
    //
    // `last_good` 初值是 `None`（第一帧无条件接受），**不能**用 poses 的 `T_f_p` 当初值：
    // 板被移动后当前观测与旧 poses 差 >100mm，会被跳变检测**全部丢弃** → 反复"视觉不可用"
    // （同位置、机械臂不动、3 次复位 2 次失败的现场就是它）。
    //
    // 观测闸门参数（全部来自 `vision.reset`）：
    // - `flip_rot_max_deg`：姿态差超过它就做 180° 校正（绕板法向翻支）
    // - `obs_jump_max_mm`：与上一帧好观测的平移跳变上限，超过丢弃该帧
    // - `obs_timeout_ms`：等一帧合格观测的超时
    let flip_rot_deg = cfg.vision.reset.flip_rot_max_deg;
    let obs_jump_max_mm = cfg.vision.reset.obs_jump_max_mm;
    let obs_timeout = Duration::from_millis(cfg.vision.reset.obs_timeout_ms);
    // 两个闭包独立成 `make_observe` / `make_mover` 便于复用与单测；`last_good` 是共享的
    // `Arc<Mutex<..>>`，调用方可以随时清空。
    let last_good: Arc<Mutex<Option<Iso>>> = Arc::new(Mutex::new(None));
    let mut observe = make_observe(
        slot,
        f_c,
        rel_f_p,
        flip_rot_deg,
        obs_jump_max_mm,
        obs_timeout,
        robot.clone(),
        last_good,
    );
    let mut mover = make_mover(robot.clone(), cfg.execution.clone());
    // 后退搜索用的"读当前关节角"回调。
    // 目标丢失时 `observe()` 返回 None，拿不到关节角，但搜索仍要知道法兰现在在哪。
    let mut read_q: Box<ReadQFn<'static>> = {
        let r = robot.clone();
        Box::new(move || read_robot_state(&r))
    };

    // 诊断：把"poses 记录的 T_f_p"和"当前观测的 T_f_p"逐项打出来，定位残差差在哪个分量。
    if let Some((_, f_t_now)) = observe()? {
        let dt = f_t_now.translation.vector - rel_f_p.translation.vector;
        println!(
            "[诊断] poses[{}] T_f_p t=[{:.2},{:.2},{:.2}] q=[{:.5},{:.5},{:.5},{:.5}]",
            key,
            rel_f_p.translation.x,
            rel_f_p.translation.y,
            rel_f_p.translation.z,
            rel_f_p.rotation.coords.x,
            rel_f_p.rotation.coords.y,
            rel_f_p.rotation.coords.z,
            rel_f_p.rotation.w
        );
        println!(
            "[诊断] 当前     T_f_p t=[{:.2},{:.2},{:.2}] q=[{:.5},{:.5},{:.5},{:.5}]",
            f_t_now.translation.x,
            f_t_now.translation.y,
            f_t_now.translation.z,
            f_t_now.rotation.coords.x,
            f_t_now.rotation.coords.y,
            f_t_now.rotation.coords.z,
            f_t_now.rotation.w
        );
        println!(
            "[诊断] Δt=({:+.2},{:+.2},{:+.2}) |Δt|={:.2}mm，Δθ={:.2}°",
            dt.x,
            dt.y,
            dt.z,
            dt.norm(),
            f_t_now.rotation.angle_to(&rel_f_p.rotation).to_degrees()
        );
    }

    // 走闭环。失败分两类：`Err` 里带"没有可用的视觉观测"的是"板不在视野"（见下面的 match
    // 分支，只提示不动机器人）；其余 `Err` 是真空异常，原样上抛。
    let report: ResetReport = match reset_to(
        &mut solver,
        &f_c,
        &rel_f_p,
        &params,
        &mut *observe,
        &mut *read_q,
        &mut *mover,
    ) {
        Ok(r) => r,
        Err(e) if e.to_string().contains("没有可用的视觉观测") => {
            // **不自动盲复位**：盲复位回的是"记录时的关节角"，板一移动它就偏离目标
            // （现场实测"手动摆回去偏离了"）。只要板在取景框内就该走视觉闭环（`T_f_p` 跟着板走），
            // 所以这里只提示、不动机械臂。
            // 这条错误可能已经包含"后退搜索 N 次仍没找到"；那条路径在报错前会先把机械臂退回
            // 复位开始时的位置，所以下面提示写"已回到复位开始时的位置"，不能写成"离目标更远"。
            return Err(e).context(
                "视觉不可用（板是否完整在相机取景框内？）。不会自动盲复位——\
                 盲复位回到记录时的关节角，板移动后会偏离目标；\n\
                 若上面提示做过后退搜索：机械臂现在**已回到复位开始时的位置**（不会停在后退处），\
                 请把板放进取景框后重试 `r <n>`（会以当前位姿重新算增量）",
            );
        }
        Err(e) => return Err(e),
    };
    if report.stalled {
        // 停滞退出与"轮数耗尽"要分开报：前者说明已经到视觉噪声地板，再跑一次只会重演同样的
        // 几十轮；后者才值得重试。
        println!(
            "[复位] 停滞退出（第 {}/{} 轮），最终残差 {:.2}mm / {:.2}° → 未达判据",
            report.iters, params.max_iters, report.pos_err_mm, report.rot_err_deg
        );
        println!(
            "提示：残差已在视觉噪声地板附近，再执行一次 `r <n>` 意义不大。\
             要么改用能提供绝对选支的手段（当前深度选支已停用），要么按业务需要把 vision.reset.pos_tol_mm 放到观测重复性以上"
        );
    } else {
        println!(
            "[复位] 完成 {}/{} 轮，最终残差 {:.2}mm / {:.2}° → {}",
            report.iters,
            params.max_iters,
            report.pos_err_mm,
            report.rot_err_deg,
            if report.ok { "OK" } else { "未达判据" }
        );
        if !report.ok {
            println!("提示：残差仍在容差外，可再执行一次 `r <n>`（会以当前位姿重新算增量）");
        }
    }
    print_error_trend(&report);
    Ok(())
}

/// 打印一行残差趋势：按轮次顺序列平移残差（mm），轮数多时均匀抽样到 8 个点。
///
/// 数据来自 [`ResetReport::history`]（每轮观测完、动作前的 `(mm, deg)`）。`dry_run`
/// 提前返回时 `history` 为空，不打印；目标丢失后的后退搜索**不占闭环轮数**，也不在序列里。
fn print_error_trend(report: &ResetReport) {
    if report.history.is_empty() {
        return;
    }
    // 最多显示 8 个点：现场一次复位能跑到 30 轮，全列出来这行就没法看了。
    const SHOW: usize = 8;
    let n = report.history.len();
    // 抽样保留首尾（"第 1 轮"和"最后一轮"必须能看到），中间按轮次比例隔开。
    let idx: Vec<usize> = if n <= SHOW {
        (0..n).collect()
    } else {
        (0..SHOW).map(|k| k * (n - 1) / (SHOW - 1)).collect()
    };
    let body = idx
        .iter()
        .map(|&i| format!("{:.2}", report.history[i].0))
        .collect::<Vec<_>>()
        .join(" → ");
    println!("[复位] 残差趋势：{body} mm（{n} 轮）");
}
