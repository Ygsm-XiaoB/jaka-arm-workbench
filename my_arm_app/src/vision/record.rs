//! 视觉轨迹录制与后处理：机械臂不动、人手持板走一遍，
//! 把"目标怎么动"整理成可执行的关节轨迹（`points` 给方案 3、`keys` 给方案 2）。
//!
//! # 位姿从哪来
//! `T_b_p = T_b_f · T_f_ci · T_ci_p`，其中 `T_b_f` 由**实测关节角**（`read_robot_state`）经 FK 得到
//! （见 `record_menu::menu` 的取帧循环）。
//! 录制期间机械臂**不动**，所以"实测"与"指令"本来就相等，不需要为视觉帧做时间对齐。
//! 如果将来改成"边动边录"，这里必须改成用**指令**位姿（指令与视觉帧同一时刻发出，
//! 免得加速度段引入毫秒级错配），并让调用方在 `|q_cmd − q_actual| > 0.01 rad` 时
//! 打 `cmd_unreliable`——字段已经留好，当前路径恒为 0。
//!
//! # 后处理顺序（不能乱）
//! 换算法兰位姿 → 剔离群 → 位姿平滑 → 时间重标定 → 8ms 重采样 → 重采样前逐帧 IK（`keys`）
//! → 重采样后逐帧 IK（`points`）→ 关节平滑 → 限位校验 → 落盘。
//! 先平滑后重采样，是因为重采样会把离群的"尖刺"插值成一段斜坡，之后再剔就晚了。
//!
//! # 与实时跟随的平滑不是一回事
//! 这里是**离线零相位中心窗**（滑动平均 / `public::utils::low_pass_filter`）：能看"未来点"，
//! 不引入相位滞后，代价是必须整段录完才能算。实时跟随只能用**因果 EMA**
//! （`vision.follow.joint_lpf_hz`，见 `follow.rs`）：默认 10Hz 对应群延迟约 16ms，
//! 而那笔延迟**不参与** `camera.latency_const_ms` 的补偿。两处窗宽 / 截止频率各自独立，
//! 别互相套用。

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use nalgebra as na;
use serde_json::json;

use super::{Iso, iso_from_fk, iso_to_pose7, pos_err_mm, relative, rot_err_deg};
use crate::config::AppConfig;
// 录制端复用生成端的轨迹构建与落盘（`build_keys` / `build_points` / `save_traj_full`），
// 所以这里的求解器就是规划端那个：`build_keys` 的签名要求 `KinematicsSolver`，
// 换成 `KinematicsSolver` 会与生成链的接口对不上。
use crate::planning::{
    KinematicsSolver, SegmentOut, build_keys, build_points, save_traj_full,
};
// 低通滤波在 `public`（规划端收尾与视觉端录制后处理共用同一份，不再穿 planning 转一次）。
use crate::public::utils::low_pass_filter;

// ==========================================================================
// 录制缓冲
// ==========================================================================

#[derive(Debug, Clone)]
pub struct TargetSample {
    /// 相对录制开始的秒数
    pub t: f64,
    pub t_b_p: Iso,
    pub t_ci_p: Iso,
    /// high / low / invalid
    pub level: &'static str,
    /// 手眼求解时的条件数/奇异度代理量（此处存 PnP 残差 px）
    pub delta_rad: f64,
}

/// 录制器。单线程使用。
///
/// 录制期间机械臂**不动**、人手持板走一遍（见模块头），所以没有"追赶段"这个概念：
/// 目标跑出视野只由 unreliable 计数反映，不会自动去追。
pub struct Recorder {
    start: Option<Instant>,
    pub samples: Vec<TargetSample>,
    pub unreliable: usize,
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new()
    }
}

impl Recorder {
    pub fn new() -> Self {
        Self {
            start: None,
            samples: Vec::new(),
            unreliable: 0,
        }
    }

    pub fn start_now(&mut self) {
        self.start = Some(Instant::now());
        self.samples.clear();
        self.unreliable = 0;
    }

    pub fn is_recording(&self) -> bool {
        self.start.is_some()
    }

    pub fn elapsed(&self) -> f64 {
        self.start
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0)
    }

    /// 追加一帧。`cmd_unreliable` 为真时会计数（附录 E §5.4 的可信度标记）。
    pub fn push(
        &mut self,
        t_b_p: Iso,
        t_ci_p: Iso,
        level: &'static str,
        delta_rad: f64,
        cmd_unreliable: bool,
    ) {
        let Some(start) = self.start else { return };
        if cmd_unreliable {
            self.unreliable += 1;
        }
        self.samples.push(TargetSample {
            t: start.elapsed().as_secs_f64(),
            t_b_p,
            t_ci_p,
            level,
            delta_rad,
        });
    }

    pub fn duration(&self) -> f64 {
        self.samples.last().map(|s| s.t).unwrap_or(0.0)
    }
}

// ==========================================================================
// 后处理
// ==========================================================================

#[derive(Debug, Clone, Copy)]
pub struct PostParams {
    /// 位姿平滑窗（附录 E 建议 3~5）
    pub smooth_window: usize,
    /// IK 解出的关节轨迹再做一遍平滑的窗（点数；≤1 = 关闭）。
    /// 与 `follow.rs` 的实时 EMA 不同，这里是离线中心窗、无相位滞后。
    pub joint_smooth_window: usize,
    /// 输出采样间隔，恒 0.008（执行端五道闸之一）
    pub resample_dt: f64,
    /// 离群速度阈值（mm/s），超过就剔
    pub outlier_v_mm_s: f64,
    /// 平滑前后最大偏差允许多少（mm），超了就报错
    pub max_smooth_dev_mm: f64,
    /// 时间重标定后的速度上限（mm/s）
    pub v_max_mm_s: f64,
}

impl Default for PostParams {
    fn default() -> Self {
        Self {
            smooth_window: 4,
            // 与生成端 `planning.filter_window_size` 同口径
            joint_smooth_window: 5,
            resample_dt: 0.008,
            outlier_v_mm_s: 0.0,
            max_smooth_dev_mm: 0.5,
            v_max_mm_s: 100.0,
        }
    }
}

impl PostParams {
    pub fn from_config(cfg: &AppConfig) -> Self {
        Self {
            smooth_window: cfg.vision.record.smooth_window.max(1),
            joint_smooth_window: cfg.vision.record.joint_smooth_window,
            resample_dt: cfg.planning.servo_dt,
            outlier_v_mm_s: cfg.vision.record.outlier_v_mm_s,
            max_smooth_dev_mm: cfg.vision.record.max_smooth_dev_mm,
            v_max_mm_s: cfg.vision.limits.v_max_mm_s,
        }
    }
}

#[derive(Debug)]
pub struct PostResult {
    /// 法兰在基座系的位姿序列（mm），长度 = 输出帧数
    pub poses: Vec<Iso>,
    /// 目标在基座系的位姿序列（与 poses 一一对应，供回查）
    pub t_b_p: Vec<Iso>,
    pub q: Vec<[f64; 6]>,
    pub outliers_removed: usize,
    pub time_scale: f64,
    pub max_smooth_dev_mm: f64,
    /// 关节空间平滑前后，FK 位置相对位姿序列的最大偏差（mm）
    pub joint_smooth_dev_mm: f64,
    /// **8ms 重采样（插值）之前**逐帧 IK 解出的关节坐标。
    /// 与 `post.t_b_p` 同一时间轴（剔除离群 + 位姿平滑之后的原始采样帧，**不是**等间隔网格）。
    /// 写轨迹时进 `segments[].keys`，供执行端**方案 2（笛卡尔过渡）**用；
    /// `segments[].points` 仍是用它重采样出来的 8ms 伺服流，供方案 3 用。
    pub q_pre: Vec<[f64; 6]>,
}

/// 录制采样 → 可执行的关节轨迹。
///
/// **链路与公式**：
/// ```text
/// 1) 目标→法兰：T_b_f = T_b_p · (T_f_ci · T_ci_p)⁻¹
/// 2) 剔离群：相邻帧 |Δp|/Δt > outlier_v_mm_s 的丢弃
/// 3) 平滑：滑动平均（旋转取相对首帧的轴角增量平均）
/// 4) 时间重标定：scale = max(1, v_obs/v_max)，dt_src = resample_dt/scale
/// 5) 重采样：对 T_b_f 线性插值（旋转 slerp），输出等间隔 dt_src
/// 6) 逐帧 IK + FK 回验（位置 <10mm 且姿态 <1.0°，避免收敛到远处解；阈值见 `solve_ik`）
/// 7) 关节坐标再平滑（复用生成端 `public::utils::low_pass_filter`，消除 IK 抖动）
/// 8) 限位校验
/// ```
///
/// 在第 6 步之前还多跑一遍：用**重采样前**的原始时间轴逐帧 IK，产出 `q_pre`
/// （轨迹文件的 `keys`，给方案 2）。它与第 6 步（`points`，给方案 3）独立、互不覆盖。
///
/// 失败语义：样本不足 / 平滑偏差超限 / IK 回验超差 / 关节超限都返回 `Err`，不写出文件。
pub(crate) fn postprocess(
    samples: &[TargetSample],
    f_c: &Iso,
    params: &PostParams,
    solver: &mut KinematicsSolver,
    seed0: &[f64; 6],
) -> Result<PostResult> {
    ensure!(
        samples.len() >= 10,
        "录制样本太少（{} 帧），至少要走 10 帧再结束",
        samples.len()
    );
    ensure!(
        params.resample_dt > 0.0,
        "resample_dt 必须为正（当前 {}）",
        params.resample_dt
    );

    // ---- 1. 换算成法兰位姿
    // 要录的是"保持**默认相机-目标相对位姿**（录制第一帧的 `T_f_p`）时，法兰应达到的位姿"，
    // 也就是 `r <n>` 那套闭环的目标：
    //   `T_b_f = T_b_p(当前) · T_f_p_ref⁻¹`
    // 若写成 `T_b_f = T_b_p · (T_f_ci·T_ci_p)⁻¹`，代入 `T_b_p = T_b_f_cmd·T_f_ci·T_ci_p`
    // 后恰好整成 `T_b_f_cmd`——录下来的永远是"机械臂原地不动"，回放没有意义。
    let f_p_ref = f_c * samples[0].t_ci_p;
    let mut frames: Vec<(f64, Iso, Iso)> = Vec::with_capacity(samples.len());
    for s in samples {
        let t_b_f = s.t_b_p * f_p_ref.inverse();
        frames.push((s.t, t_b_f, s.t_b_p));
    }
    frames.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    frames.dedup_by(|a, b| (b.0 - a.0).abs() < 1e-9);

    // ---- 2. 剔离群（相邻点速度异常）
    let outliers_removed = if params.outlier_v_mm_s > 0.0 {
        let mut keep = vec![true; frames.len()];
        for i in 1..frames.len() {
            let dt = frames[i].0 - frames[i - 1].0;
            if dt <= 1e-9 {
                keep[i] = false;
                continue;
            }
            let d = pos_err_mm(&frames[i - 1].1, &frames[i].1);
            if d / dt > params.outlier_v_mm_s {
                keep[i] = false;
            }
        }
        let n_before = frames.len();
        let mut it = keep.into_iter();
        frames.retain(|_| it.next().unwrap_or(true));
        n_before - frames.len()
    } else {
        0
    };
    ensure!(frames.len() >= 10, "剔除离群后样本不足（剩 {} 帧）", frames.len());

    // ---- 3. 位姿平滑（滑动平均，旋转用相对首帧的轴角增量平均）
    let smooth_dev = if params.smooth_window > 1 {
        let win = params.smooth_window.min(frames.len());
        let half = win / 2;
        let anchor = frames[0].1;
        let mut out: Vec<(f64, Iso, Iso)> = Vec::with_capacity(frames.len());
        let mut max_dev = 0.0f64;
        for i in 0..frames.len() {
            let lo = i.saturating_sub(half);
            let hi = (i + half + 1).min(frames.len());
            let n = (hi - lo) as f64;
            let mut t = na::Vector3::zeros();
            let mut rot_delta = na::Vector3::zeros();
            for k in lo..hi {
                t += frames[k].1.translation.vector;
                let rel = anchor.rotation.inverse() * frames[k].1.rotation;
                let aa = rel.scaled_axis();
                rot_delta += aa;
            }
            t /= n;
            rot_delta /= n;
            let iso = Iso::from_parts(
                na::Translation3::from(t),
                anchor.rotation * na::UnitQuaternion::from_scaled_axis(rot_delta),
            );
            let dev = pos_err_mm(&frames[i].1, &iso);
            max_dev = max_dev.max(dev);
            out.push((frames[i].0, iso, frames[i].2));
        }
        frames = out;
        max_dev
    } else {
        0.0
    };
    ensure!(
        params.max_smooth_dev_mm <= 0.0 || smooth_dev <= params.max_smooth_dev_mm,
        "平滑前后最大偏差 {:.3}mm 超过允许值 {:.3}mm（录制时可能有抖动或丢帧）",
        smooth_dev,
        params.max_smooth_dev_mm
    );

    // ---- 4. 时间重标定：估一个整体放慢系数
    let mut v_obs = 0.0f64;
    for i in 1..frames.len() {
        let dt = frames[i].0 - frames[i - 1].0;
        if dt > 1e-9 {
            let d = pos_err_mm(&frames[i - 1].1, &frames[i].1);
            v_obs = v_obs.max(d / dt);
        }
    }
    let time_scale = if params.v_max_mm_s > 0.0 && v_obs > params.v_max_mm_s {
        v_obs / params.v_max_mm_s
    } else {
        1.0
    };

    // ---- 5. 重采样：原始时间步 = resample_dt / time_scale，输出帧间隔恒 resample_dt
    let dt_src = params.resample_dt / time_scale;
    let t0 = frames[0].0;
    let t_end = frames.last().map(|f| f.0).unwrap_or(t0);
    let n_out = (((t_end - t0) / dt_src).floor() as usize) + 1;
    ensure!(n_out >= 10, "重采样后只有 {} 帧，录制太短", n_out);

    let mut poses = Vec::with_capacity(n_out);
    let mut t_bp_out = Vec::with_capacity(n_out);
    let mut cursor = 0usize;
    for i in 0..n_out {
        let t = t0 + i as f64 * dt_src;
        while cursor + 1 < frames.len() && frames[cursor + 1].0 <= t {
            cursor += 1;
        }
        if cursor + 1 >= frames.len() {
            poses.push(frames[frames.len() - 1].1);
            t_bp_out.push(frames[frames.len() - 1].2);
            continue;
        }
        let a = &frames[cursor];
        let b = &frames[cursor + 1];
        let span = b.0 - a.0;
        let u = if span > 1e-9 {
            ((t - a.0) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        poses.push(interp_iso(&a.1, &b.1, u));
        t_bp_out.push(interp_iso(&a.2, &b.2, u));
    }

    // ---- 5.5) 8ms 插值（重采样）**之前**的关节坐标 → 轨迹文件的 `keys`
    //
    // 【为什么要单独再做一遍 IK】第 6 步解的是"重采样到 8ms 等间隔网格之后"的位姿；
    // 而执行端**方案 2（笛卡尔过渡）**用的是 `keys` 里的关键点：点越稀，控制器在两点之间
    // 做直线/圆弧过渡就越容易"抄近道"。录制下来的原始采样（10~30ms 一帧）恰好就是真实运动
    // 的关键点，按 8ms 插值抹平反而丢掉了节奏（减速段被拉直、拐角被磨圆）。
    // 所以这一份按**原始时间轴**（剔离群 + 位姿平滑之后、重采样之前）逐帧 IK，
    // 与 `points` 各自独立、互不覆盖：`keys` 给方案 2，`points` 给方案 3。
    //
    // 种子逐帧传递 + FK 回验（与第 6 步同口径 <10mm/<1.0°），保证分支连续、不跳到远处解。
    let mut q_pre: Vec<[f64; 6]> = Vec::with_capacity(frames.len());
    let mut seed_pre = *seed0;
    for (i, f) in frames.iter().enumerate() {
        let p_m = na::Isometry3::from_parts(
            na::Translation3::from(f.1.translation.vector * 0.001),
            f.1.rotation,
        );
        let qi = solver.solve_ik(&p_m, &seed_pre).with_context(|| {
            format!("第 {}/{} 帧（重采样前）IK 失败", i + 1, frames.len())
        })?;
        let fk = solver.solve_fk(&qi)?;
        let fk_mm = iso_from_fk(&fk.translation.vector, fk.rotation);
        let de = pos_err_mm(&fk_mm, &f.1);
        let dr = rot_err_deg(&fk_mm, &f.1);
        ensure!(
            de < 1.0 && dr < 1.0,
            "第 {}/{} 帧（重采样前）IK 回验超差：{:.3}mm / {:.3}°",
            i + 1,
            frames.len(),
            de,
            dr
        );
        seed_pre.copy_from_slice(&qi);
        q_pre.push(qi);
    }

    // ---- 6. 逐帧 IK + 回验
    let mut q: Vec<[f64; 6]> = Vec::with_capacity(poses.len());
    let mut seed = *seed0;
    for (i, p) in poses.iter().enumerate() {
        // `solve_ik` 吃**米**，`poses` 是 mm（本模块统一 mm 口径）。
        // 把 mm 直接当米传进去，目标就跑到几百米外，IK 会发散成几十万 mm 的残差。
        let p_m = na::Isometry3::from_parts(
            na::Translation3::from(p.translation.vector * 0.001),
            p.rotation,
        );
        let qi = solver.solve_ik(&p_m, &seed).with_context(|| {
            format!(
                "第 {}/{} 帧 IK 失败（位置 {:?} mm）",
                i + 1,
                poses.len(),
                p.translation.vector
            )
        })?;
        // 回验：`solve_fk` 返回**米**，必须经 `iso_from_fk` 换成 mm 再和 `p` 比
        // （直接拿米比 mm 会把误差放大 1000 倍，回验就成了必失败）。
        let fk = solver.solve_fk(&qi)?;
        let fk_mm = iso_from_fk(&fk.translation.vector, fk.rotation);
        let de = pos_err_mm(&fk_mm, p);
        let dr = rot_err_deg(&fk_mm, p);
        ensure!(
            de < 1.0 && dr < 1.0,
            "第 {}/{} 帧 IK 回验超差：{:.3}mm / {:.3}°",
            i + 1,
            poses.len(),
            de,
            dr
        );
        seed.copy_from_slice(&qi);
        q.push(qi);
    }

    // ---- 7. 关节坐标平滑
    //
    // 为什么要加这一道：上面第 3 步平滑的是**位姿**，第 6 步的 IK 是**逐帧独立**求解的，
    // 同一段位姿也可能解出轻微的关节抖动（分支微跳 + 数值噪声）。这些抖动会原样写进
    // 轨迹文件，回放时直接变成伺服指令抖动——用户现场看到的"录制轨迹在抖"就是它。
    //
    // 复用生成端的 `public::utils::low_pass_filter`（`traj_planning.rs` 收尾滤波用的同一个函数、
    // 同一窗口径），不重复实现一份；它是零相位中心窗，离线后处理正好可以用
    // （实时跟随用不了它，见模块头）。平滑后位姿会有极小偏移，这里用 FK 量一下最大位置偏差，
    // 写进报告与文件头备查。
    let (q, joint_smooth_dev_mm) = if params.joint_smooth_window > 1 {
        let q_smoothed = low_pass_filter(&q, params.joint_smooth_window);
        let mut dev = 0.0f64;
        for (qi, p) in q_smoothed.iter().zip(poses.iter()) {
            let fk = solver.solve_fk(qi)?;
            let fk_mm = iso_from_fk(&fk.translation.vector, fk.rotation);
            dev = dev.max(pos_err_mm(&fk_mm, p));
        }
        (q_smoothed, dev)
    } else {
        (q, 0.0)
    };

    // ---- 8. 限位校验（solve_ik 内部已查，这里再兜一次，防 IK 之后又被 unwrap 改动）
    for (i, qi) in q.iter().enumerate() {
        for j in 0..6 {
            ensure!(
                qi[j] >= crate::config::A5_JOINT_MIN[j] - 1e-6
                    && qi[j] <= crate::config::A5_JOINT_MAX[j] + 1e-6,
                "第 {} 帧关节 J{} 超限：{:.4} rad",
                i + 1,
                j + 1,
                qi[j]
            );
        }
    }

    Ok(PostResult {
        poses,
        t_b_p: t_bp_out,
        q,
        outliers_removed,
        time_scale,
        max_smooth_dev_mm: smooth_dev,
        joint_smooth_dev_mm,
        q_pre,
    })
}

fn interp_iso(a: &Iso, b: &Iso, u: f64) -> Iso {
    let t = a.translation.vector * (1.0 - u) + b.translation.vector * u;
    let q = a.rotation.slerp(&b.rotation, u);
    Iso::from_parts(na::Translation3::from(t), q)
}

/// 把后处理结果写成 schema 3 轨迹文件（含 `vision` 扩展段）。
pub(crate) fn save_vision_record(
    path: &Path,
    rec: &Recorder,
    post: &PostResult,
    params: &PostParams,
    scale: f64,
    tool_id: u8,
    solver: &mut KinematicsSolver,
) -> Result<()> {
    ensure!(!post.q.is_empty(), "没有可写出的轨迹点");
    let dt = params.resample_dt;
    let points = build_points(&post.q, dt);
    // `keys` = **8ms 插值前**的关节坐标 + 对应法兰位姿（`pose_mm_deg`），
    // 供执行端方案 2（笛卡尔过渡）使用；`points` 仍是 8ms 伺服流，供方案 3 使用。
    //
    // 位姿为什么用 `build_keys` 就地 FK 算：方案 2 下发的是 `Pose`（mm + 欧拉角度），
    // 而 `q` 是 IK 的产物，必须再 FK 回去才是与它**严格对应**的那一组位姿。
    // 走生成端同一个 `build_keys`（含欧拉角连续化），保证方案 2 拿到的是"离上一点最近的
    // 一支欧拉角"，不会让控制器为了凑同一个旋转绕远路转手腕。
    //
    // 注：录制时从控制器读到的 `q` 是**机械臂当时实际所在的位置**（`4.2 → 1 录制` 期间机械臂不动、
    // 人手持棋盘格移动），它不是目标轨迹的关节角；目标轨迹的 `q` 只能由后处理 IK 得到。
    let keys = build_keys(solver, &post.q_pre)?;
    let seg = SegmentOut {
        num: 0,
        // `mode` 是生成方式链；录制产物只有一种来源
        mode: vec!["free_pose".to_string()],
        automode: Some("none".to_string()),
        wait: 0.0,
        duration: points.last().map(|p| p.t + dt).unwrap_or(0.0),
        seams: Vec::new(),
        keys,
        points,
    };

    // 目标轨迹按 stride 抽稀，避免文件过大；执行端只用 points，vision 段是诊断信息。
    let stride = ((rec.samples.len() / 800).max(1)) as usize;
    let mut target = Vec::with_capacity(post.t_b_p.len() / stride + 1);
    for (i, (p, s)) in post.poses.iter().zip(post.t_b_p.iter()).enumerate() {
        if i % stride != 0 {
            continue;
        }
        let _ = p;
        target.push(json!({
            "t": i as f64 * dt,
            "T_bp": iso_to_pose7(s),
            // 落盘键名是 `T_bp`/`T_fp`（`p` = 标定板 = 工作基准平面），
            // `vision.version` 相应写 2；**不与旧版键名兼容**（旧录制文件需重录）。
            "T_fp": iso_to_pose7(&relative(p, s)),
        }));
    }
    let confidence: Vec<_> = rec
        .samples
        .iter()
        .step_by(stride)
        .map(|s| json!({"level": s.level, "delta_rad": s.delta_rad}))
        .collect();

    let vision = json!({
        // 2 = 落盘键名 `T_bp`/`T_fp`（与 `vision.version = 1` 的 `T_bt`/`T_ft` 不兼容）
        "version": 2,
        "stride": stride,
        "samples": rec.samples.len(),
        "cmd_unreliable": rec.unreliable,
        "target_traj": target,
        "confidence": confidence,

        "fit": {
            "smooth_window": params.smooth_window,
            "resample_dt": dt,
            "time_scale": post.time_scale,
            "outliers_removed": post.outliers_removed,
            "max_smooth_dev_mm": post.max_smooth_dev_mm,
            // 关节空间平滑（落盘 +points 用的就是平滑后的 q）
            "joint_smooth_window": params.joint_smooth_window,
            "joint_smooth_dev_mm": post.joint_smooth_dev_mm,
            // `keys`（8ms 插值前的关节坐标）条数，便于核对方案 2 的路径点规模
            "keys": post.q_pre.len(),
            "points": post.q.len(),
        },
    });

    let path_str = path.to_string_lossy().to_string();
    save_traj_full(
        &path_str,
        dt,
        scale,
        tool_id,
        "vision_record",
        &[seg],
        Some(&vision),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public::geom::iso_from_parts;

    #[test]
    fn interp_hits_endpoints() {
        let a = iso_from_parts([0.0, 0.0, 0.0], na::UnitQuaternion::identity());
        let b = iso_from_parts([10.0, 0.0, 0.0], na::UnitQuaternion::identity());
        let m = interp_iso(&a, &b, 0.5);
        assert!((m.translation.x - 5.0).abs() < 1e-9);
        assert!((interp_iso(&a, &b, 1.0).translation.x - 10.0).abs() < 1e-9);
    }
}
