//! 实时跟随（附录 E §5.5）：eye-in-hand 下保持"相机-目标相对位姿"不变，目标动就跟。
//!
//! 记号：`b` 基座、`f` 法兰、`ci` 相机（内参系）、`p` 标定板 = 工作基准平面。
//!
//! 两套下发方式见 `FollowScheme`：`Servo`（`servo_j` 8ms 伺服流）与 `Cartesian`
//! （`move_to_with_tol` + 队列背压）。**观测、外推、限幅、IK、平滑、停车判定只有一份**
//! （`FollowCore::step`），两种方案唯一的差别是"这一帧怎么下发"。
//!
//! # 控制律：保持相对位姿
//!
//! eye-in-hand 下，相机固定在法兰上。跟随的含义是：**目标怎么动，法兰就怎么动，
//! 两者之间的相对位姿保持不变**。所以每帧：
//!
//! 1. 视觉给出 `T_ci_p`（目标在相机系）→ `T_f_p = T_f_ci · T_ci_p`；
//! 2. 用当前指令法兰位姿换成绝对量 `T_b_p = T_b_f(cmd) · T_f_p`；
//! 3. 对 `T_b_p` 序列做三次多项式拟合，取 `t_target = now − delay` 时刻的值；
//! 4. 目标法兰位姿 `T_b_f*= T_b_p(t_target) · (T_f_p^ref)⁻¹`。
//!
//! 第 4 步里的 `T_f_p^ref` 在进入跟随时锁定一次（稳态下约等于当前的 `T_f_p`）。
//! 这样**纯时间滞后不会破坏相对位姿**：滞后只让机械臂晚一点到位，不至于"追不上就拉大距离"。
//!
//! # 为什么必须读指令位姿而不读实测
//!
//! 步骤 2 用的是**指令**法兰位姿，因为同一帧里 PnP 对应的就是那个时刻的相机位姿。
//! 用实测会引入"相机运动与图像采集不同步"的误差，在加速度段可以到毫米级。
//!
//! # 停车判据要拿"指令 vs 实测"
//!
//! `policy::StopThresholds::cmd_mismatch_rad` 判的是**伺服跟不上**：必须比较
//! "这一帧下发的指令"与"控制器实际到达的角"，不能拿"本帧步长"去比——
//! 步长被 `step_budget` 限死（`scale=0.3` 时只有 0.0056 rad），永远小于 0.03 的阈值，
//! 那条安全停车就形同虚设。实测角由 10000 推送提供（`measured_joint_rad`，零 TCP 成本）。
//!
//! # 连续 Hold 也要能停车
//!
//! 拟合不出参考 / 单帧 IK 失败时本帧不下发（`FrameOut::Hold`），但"保持不动"本身不是
//! 安全状态：目标越界、被遮挡、标定板检不出时会一直 Hold，机械臂不动而界面还显示跟随中。
//! `policy::should_stop` 的六条判据全都需要"有一个能算的目标"才能成立，所以连续 Hold
//! 由 `FollowCore` 自己计数，满 `HOLD_ABORT_FRAMES` 按 `StopCause::HoldStuck` 停车。

use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use libjaka::JakaA5;
use robot_behavior::behavior::*;
use robot_behavior::ControlWith;

use super::frame::ObsSlot;
use super::policy::{
    FollowState, Limits, MotionMonitor, StopCause, StopThresholds, joint_margin, should_stop,
};
use super::refgen::RefGen;
use super::{Iso, flange_from_camera, iso_from_fk};
#[cfg(test)]
use super::{pos_err_mm, rot_err_deg};
use crate::config::{AppConfig, SERVO_DT};
// 方案 2 复用执行端的队列背压 / 指令通道（见 `execution::mod` 的 re-export）
use crate::execution::{
    LockExt, apply_servo_filter, poll_until_arrived, read_robot_state, set_cmd,
    wait_until_queue_ready,
};
use crate::public::utils::{FkSolver, calc_cart_dist, continuous_euler_deg, pose_jaka_from_mm_deg};

/// 连续 Hold（本帧不下发）达到这么多帧就停车。
///
/// 8ms 一拍，50 帧约 0.4s。单帧的 IK 抖动、拟合窗口还没铺满都可以忍；持续 0.4s
/// 说明目标已经落在能算的范围之外（越界、遮挡、标定板检不出），再保持下去就是
/// "界面显示跟随中、机械臂不动、六条停车判据一条都不响"。
const HOLD_ABORT_FRAMES: usize = 50;

/// `FollowCore::hold_warned` 的下标：两处 Hold 出口（拟合无参考 / IK 失败）
/// 各自只在第一次进入时打印一次原因，8ms 逐帧打印会把日志刷爆。
const HOLD_NO_REF: usize = 0;
const HOLD_IK: usize = 1;

/// 跟随统计。
///
/// `frames` 是控制拍数（8ms 一拍），`obs_consumed` / `obs_missing` 是**视觉帧**的取到 / 未取到
/// 次数，两者量纲不同（8ms 控制 vs 30fps 视觉，差 ~4 倍），不要相互比较。
#[derive(Debug, Clone)]
pub struct FollowStats {
    pub frames: u64,
    pub obs_consumed: u64,
    pub obs_missing: u64,
    /// 方案 2：真正下发的点数；方案 3 下等于 `frames`
    pub sent: u64,
    /// 方案 2：因"目标几乎不动"而跳过的帧数；方案 3 恒为 0
    pub skipped_still: u64,
    /// 本轮跟随中出现过的最大笛卡尔速度 / 角速度（用于回看是否贴着限幅跑）
    pub max_v_mm_s: f64,
    pub max_omega_deg_s: f64,
    /// `None` = 未触发停车判定（正常结束或 Ctrl+C 中止）
    pub stop: Option<StopCause>,
    pub duration_s: f64,
}

pub struct FollowRuntime<'a> {
    pub cfg: &'a AppConfig,
    pub slot: &'a ObsSlot,
    pub solver: &'a mut FkSolver,
}

/// 实时跟随的**下发方式**（两者共用同一套观测 / 外推 / 限幅 / 停车判定）。
///
/// - `Cartesian` = **方案 2**：每帧把目标位姿按 `move_to_with_tol` 下发给控制器，
///   靠 `wait_until_queue_ready`（执行端同一个背压函数）把队列控在 2~3 段以内，
///   控制器自己做笛卡尔直线过渡（`tol > 0` 时相邻段切圆角）。
/// - `Servo` = **方案 3**：`servo_j` 8ms 伺服流，只发不收（不等回执、不做到位确认）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowScheme {
    Cartesian,
    Servo,
}

impl FollowScheme {
    /// 从菜单参数解析（`4.2` 的子选择）：`"2"` → 笛卡尔过渡，`"3"` 或不带参数 → 伺服流。
    pub fn from_arg(arg: &str) -> Result<Self> {
        match arg.trim() {
            "" | "3" => Ok(Self::Servo),
            "2" => Ok(Self::Cartesian),
            other => anyhow::bail!(
                "跟随方案只能是 2（笛卡尔过渡）或 3（伺服流），收到 {:?}",
                other
            ),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Cartesian => "2（笛卡尔过渡 + 队列背压）",
            Self::Servo => "3（servo_j 8ms 伺服流）",
        }
    }
}

/// 一帧控制的结果。
pub enum FrameOut {
    /// 本帧不下发：还没拟合出目标，或 IK 单帧失败（保持上一帧指令）
    Hold,
    /// 下发这一帧
    Command(FrameCmd),
    /// 命中停车判据（含 Ctrl+C / 跑满时长上限）
    Stop(StopCause),
}

/// 一帧的下发内容。
pub struct FrameCmd {
    /// 关节指令（已过步长限幅）
    pub q_cmd: [f64; 6],
    /// 目标法兰位姿（**mm**，已过单帧笛卡尔限幅）
    pub t_b_f: Iso,
    /// 本帧实测间隔（秒）
    pub dt: f64,
    /// 本帧最大关节步长（方案 2 的背压窗口用）
    pub delta_q: f64,
}

/// **跟随时唯一的每帧链路**（两种下发方式共用）。
///
/// ```text
/// T_f_p = T_f_ci · T_ci_p                （相机看到的板 → 法兰系）
/// ref  ← refgen（视觉延迟常数补偿 + 多项式外推）
/// T    ← 单帧笛卡尔限幅（v_max·dt / ω_max·dt）
/// q    ← IK(seed=上一帧指令) + FK 回验
/// q    ← JointLpf 一阶低通              （压视觉噪声经 IK 放大后的关节抖动）
/// q    ← 关节步长限幅（step_budget）
///      ← 限幅监视 + 停车判定（六条）
/// ```
pub struct FollowCore<'a> {
    cfg: &'a AppConfig,
    f_c: Iso,
    f_p_ref: Iso,
    limits: Limits,
    refgen: RefGen,
    monitor: MotionMonitor,
    q_lpf: super::smooth::JointLpf,
    th: StopThresholds,
    /// `t_target = now − latency`：相机常数延迟 + 拟合窗口回退（见 `start`）。
    latency: Duration,
    step_budget: f64,
    /// 上一帧下发的关节指令（也是 IK 的种子）
    last_q: [f64; 6],
    /// 上一帧的指令法兰位姿（"读指令不读实测"的载体）
    t_b_f_cmd: Iso,
    frames: u64,
    obs_consumed: u64,
    obs_missing: u64,
    max_v: f64,
    max_w: f64,
    last_obs_t: Option<Instant>,
    /// 过去 1s 内**成功观测**的时间戳。不能按控制帧记 true/false：8ms 控制循环 vs 33ms 视觉，
    /// 天然就有 ~75% 的帧"没观测"，那样一进 follow 就误判「丢帧过多」停车。
    obs_times: Vec<Instant>,
    cmd_mismatch_since: Option<Instant>,
    /// 连续进入 Hold 的帧数（成功出一帧就清零）与累计帧数
    hold_run: usize,
    hold_total: usize,
    /// 最近一次 Hold 的原因（日志与停车统计用）
    last_hold_reason: Option<&'static str>,
    /// 两处 Hold 出口各自是否已打印过首次提示（下标见 `HOLD_NO_REF` / `HOLD_IK`）
    hold_warned: [bool; 2],
    tick_prev: Option<Instant>,
    t_begin: Instant,
    max_dur: Duration,
}

impl<'a> FollowCore<'a> {
    /// 等第一帧观测 → 锁定相对位姿 → 读起点关节。两种方案用同一份入口。
    pub fn start(
        robot: &Arc<Mutex<JakaA5>>,
        cfg: &'a AppConfig,
        slot: &ObsSlot,
        tag: &str,
    ) -> Result<Self> {
        super::ensure_calibrated(cfg)?;
        // 进入前把全局中止标志复位成"运行中"：上一轮 / 上一个命令中止后标志是 false，
        // 不复位的话 `control_with_flow` 第一帧就 Break。
        crate::public::utils::reset_stop_flag();
        let f_c = flange_from_camera(cfg)?;
        let limits = Limits::from_config(&cfg.vision.limits);

        // ---- 0) 等第一帧观测，锁定相对位姿
        let first = wait_first_obs(slot, Duration::from_secs(3))
            .context("进入跟随前没有拿到任何视觉观测：请确认目标在视野内")?;
        let f_p_ref = f_c * first.t_ci_p;
        println!(
            "[跟随{}] 已锁定相对位姿（目标在法兰系 {:?}，{} 点，RMS {:.3}px）",
            tag, f_p_ref.translation.vector, first.n_points, first.rms_px
        );

        // ---- 1) 起点关节与指令位姿
        let q_start = read_robot_state(robot)?;
        let mut fk = FkSolver::new()?;
        let (t_start, r_start) = fk.solve(&q_start)?;
        let t_b_f_cmd = iso_from_fk(&t_start, r_start);

        // 评估点的回退量 = 相机常数延迟（物理量，未标定时为 0）+ 拟合窗口的回退量。
        // 后半项是"用延迟换平滑"的实际载体：`latency_const_ms=0` 时评估点落在
        // 最新样本右侧之外，三次多项式是**外推**（4 点/三次恰好插值，没有平滑能力），
        // 噪声被放大 3~8 倍；回退 2 帧后评估点回到窗口内部，才真正是"拟合"。
        // 帧间隔按 `camera.fps` 折算：拟合回退量 = 帧数 × 真实帧间隔，写死 30fps
        // 会让 fps≠30 时的延迟补偿与 `FollowCore.latency` 一起偏。
        let refgen = RefGen::from_config(&cfg.vision.refgen, cfg.vision.camera.fps)?;
        let latency =
            Duration::from_millis(cfg.vision.camera.latency_const_ms) + refgen.delay();

        let mut core = Self {
            cfg,
            f_c,
            f_p_ref,
            limits,
            refgen,
            monitor: MotionMonitor::new(limits),
            q_lpf: super::smooth::JointLpf::new(cfg.vision.follow.joint_lpf_hz),
            th: StopThresholds::default(),
            latency,
            // 系数与执行端同源（`execution.servo_step_budget_ratio`）：两处各写 0.8 时
            // 改一处漏一处，跟随的关节步长与轨迹执行会悄悄不同口径。
            step_budget: cfg.execution.servo_step_budget_ratio
                * crate::public::utils::min_joint_vel_bound()
                * cfg.execution.global_scale
                * SERVO_DT,
            last_q: q_start,
            t_b_f_cmd,
            frames: 0,
            obs_consumed: 0,
            obs_missing: 0,
            max_v: 0.0,
            max_w: 0.0,
            last_obs_t: None,
            obs_times: Vec::new(),
            cmd_mismatch_since: None,
            hold_run: 0,
            hold_total: 0,
            last_hold_reason: None,
            hold_warned: [false; 2],
            tick_prev: None,
            t_begin: Instant::now(),
            max_dur: Duration::from_secs(3600),
        };
        // 灌进拟合器的必须是 `T_b_p`（与下面每帧 `push` 的坐标系一致）：
        // 这里是 `T_f_p` 的话，拟合窗口里第一帧会在另一个坐标系上，前几帧目标指偏。
        // 时间轴与每帧 `push` 同口径：**到达时刻**（墙钟），评估点在 `now − latency` 处
        // 回退取（见 `step` 的第 2 步），这就是"常数延迟补偿 + 用延迟换平滑"的实现方式。
        core.refgen.push(Instant::now(), core.t_b_f_cmd * (f_c * first.t_ci_p));
        println!(
            "[跟随{}] 开始（延迟补偿 {}ms，关节步长预算 {:.5} rad/帧，Ctrl+C 可中止）",
            tag,
            core.latency.as_millis(),
            core.step_budget
        );
        if core.q_lpf.enabled() {
            println!(
                "[跟随{}] 关节一阶低通已启用：截止 {:.1} Hz（群延迟约 {:.0}ms；只压视觉 {}fps 的抖动）",
                tag,
                core.q_lpf.cutoff_hz(),
                1000.0 / (std::f64::consts::TAU * core.q_lpf.cutoff_hz()),
                cfg.vision.camera.fps
            );
        }
        Ok(core)
    }

    /// 上一帧下发/保持的关节指令（方案 3 每帧都要回一个"当前目标"）。
    pub fn last_q(&self) -> [f64; 6] {
        self.last_q
    }

    /// 整轮跟随里"本帧不下发"的累计帧数（收尾日志用）。
    pub fn hold_total(&self) -> usize {
        self.hold_total
    }

    /// 进入一帧 Hold（本帧不下发），并把"连续 Hold"并入停车判据。
    ///
    /// 两处 Hold 出口（拟合不出参考、单帧 IK 失败）都走这里，`which` 是它们各自的
    /// 首次提示下标：原因只在第一次进入时打印一次，8ms 一拍逐帧打印会把日志刷爆。
    /// 连续帧数满 `HOLD_ABORT_FRAMES` 直接停车 —— 这时目标多半已经越界/被遮挡/不可达，
    /// 继续 Hold 只是"界面在跟随、机械臂不动"，原先唯一的出口是 3600s 时长上限。
    fn enter_hold(&mut self, reason: &'static str, which: usize) -> FrameOut {
        self.hold_run += 1;
        self.hold_total += 1;
        self.last_hold_reason = Some(reason);
        if !self.hold_warned[which] {
            self.hold_warned[which] = true;
            println!(
                "[跟随] 本帧保持不下发（{}）；连续 {} 帧（约 {:.1}s）仍取不到目标就停车",
                reason,
                HOLD_ABORT_FRAMES,
                HOLD_ABORT_FRAMES as f64 * SERVO_DT
            );
        }
        if self.hold_run >= HOLD_ABORT_FRAMES {
            println!(
                "[跟随] 连续 {} 帧取不到可用目标（最近一次：{}），停车",
                self.hold_run,
                self.last_hold_reason.unwrap_or("未知")
            );
            return FrameOut::Stop(StopCause::HoldStuck);
        }
        FrameOut::Hold
    }

    /// 推进一帧。`q_act` = 控制器**实测**关节角（rad）；`None` = 拿不到新鲜状态，
    /// 此时"指令差"这条停车判据不做判断（宁可不停，也不误停）。
    pub fn step(
        &mut self,
        solver: &mut FkSolver,
        slot: &ObsSlot,
        q_act: Option<[f64; 6]>,
    ) -> FrameOut {
        if crate::public::utils::abort_requested() {
            return FrameOut::Stop(StopCause::UserAbort);
        }
        let now = Instant::now();
        let dt = self
            .tick_prev
            .map(|p| now.duration_since(p).as_secs_f64())
            .unwrap_or(SERVO_DT);
        self.tick_prev = Some(now);
        self.frames += 1;
        if now.duration_since(self.t_begin) > self.max_dur {
            return FrameOut::Stop(StopCause::Timeout);
        }

        // 1) 取视觉观测（只 try_take，主循环不等视觉）
        match slot.try_take() {
            Some(obs) => {
                self.obs_consumed += 1;
                self.last_obs_t = Some(now);
                self.obs_times.push(now);
                let t_b_p = self.t_b_f_cmd * (self.f_c * obs.t_ci_p);
                // 时间轴用**到达时刻** `now`，不是曝光时刻 `obs.t_vis`：
                // 下面的评估点是 `t_target = now − latency_const_ms`，正好落在拟合窗口内部，
                // 这就是常数延迟补偿（同时"用延迟换平滑"）。若这里灌 `t_vis`，
                // `t_target` 会等于最新样本的时刻，`latency` 的平滑作用整段消失——
                // 那是偷偷改跟随手感，不是修缺陷。`t_vis` 只留给诊断/离线分析。
                self.refgen.push(now, t_b_p);
            }
            None => self.obs_missing += 1,
        }
        self.obs_times
            .retain(|t| now.duration_since(*t) < Duration::from_secs(1));

        // 2) 目标时刻（延迟补偿）+ 拟合
        let t_target = now.checked_sub(self.latency).unwrap_or(now);
        let t_eval = self.refgen.eval_time();
        let t_b_p = match self.refgen.eval_at(t_target) {
            Some((iso, _q)) => iso,
            None => match t_eval.and_then(|t| self.refgen.eval_at(t)) {
                Some((iso, _)) => iso,
                None => {
                    return self.enter_hold(
                        "拟合不出参考位姿（样本不足或时间跨度为零）",
                        HOLD_NO_REF,
                    )
                }
            },
        };

        // 3) 目标法兰位姿 + 单帧增量限幅
        let inv_ref = self.f_p_ref.inverse();
        let t_b_f_target = clamp_iso_step(
            &self.t_b_f_cmd,
            &(t_b_p * inv_ref),
            self.limits.v_max_mm_s,
            self.limits.omega_max_deg_s,
            dt,
        );

        // 4) IK（以上一帧关节为种子，保证分支连续）
        // `FkSolver::ik` 吃**米**，`T_b_f` 是 mm：必须 ×0.001（与 `record.rs` 同一口径）。
        // 忘了这一步目标就跑到几百米外，IK 恒失败。
        let mut t_b_f_target_m = t_b_f_target;
        t_b_f_target_m.translation.vector *= 0.001;
        let q_target = match solver.ik(&t_b_f_target_m, &self.last_q) {
            Ok(q) => q,
            // IK 失败：本帧保持不动，但不立刻停（可能是单帧噪声）；
            // 连续失败由 `enter_hold` 计数，满阈值才停。
            Err(_) => {
                return self.enter_hold("单帧 IK 失败（目标超出可达范围）", HOLD_IK)
            }
        };
        // 4.5) 关节目标一阶低通（因果 EMA）。
        //      PnP 的像素噪声经手眼 + 逐帧 IK 放大成关节抖动，直接下发就是伺服指令抖动
        //      （上面的笛卡尔单帧限幅只压"大跳变"，压不住 1~2 个像素级的连续抖）。
        let q_target = self.q_lpf.update(&q_target, dt);

        // 5) 关节步长限幅
        let mut q_cmd = [0.0f64; 6];
        let mut delta_q = 0.0f64;
        for k in 0..6 {
            let d = q_target[k] - self.last_q[k];
            let step = d.clamp(-self.step_budget, self.step_budget);
            delta_q = delta_q.max(step.abs());
            q_cmd[k] = self.last_q[k] + step;
        }

        // 6) 限幅监视
        let rep = self.monitor.update(now, &t_b_f_target, dt);
        self.max_v = self.max_v.max(rep.v_mm_s);
        self.max_w = self.max_w.max(rep.omega_deg_s);

        // 7) 指令差（伺服跟不上）：**指令 vs 实测**，不是"本帧步长"
        let cmd_err = match q_act {
            Some(q) => (0..6)
                .map(|k| (q_cmd[k] - q[k]).abs())
                .fold(0.0f64, f64::max),
            None => 0.0,
        };
        if cmd_err > self.th.cmd_mismatch_rad {
            self.cmd_mismatch_since.get_or_insert(now);
        } else {
            self.cmd_mismatch_since = None;
        }
        let cmd_mismatch_ms = self
            .cmd_mismatch_since
            .map(|t| now.duration_since(t).as_millis() as u64)
            .unwrap_or(0);

        // 8) 停车判定。丢帧率 = 过去 1s「实际观测数 / 相机 fps」；
        //    启动不满 1s 不判（窗口还没覆盖一个周期，否则第一帧就算成 100% 丢帧）。
        let drop_ratio = if now.duration_since(self.t_begin) < Duration::from_secs(1) {
            0.0
        } else {
            let fps = self.cfg.vision.camera.fps.max(1) as f64;
            (1.0 - self.obs_times.len() as f64 / fps).clamp(0.0, 1.0)
        };
        // 工作空间两道阀判的是**当前目标到法兰**的距离（相机视距口径，mm），
        // 不是"法兰到基座原点"的距离（后者是臂展，两者差一个量级）。
        // 这里用上一帧指令法兰位姿 `t_b_f_cmd` 把本帧目标 `t_b_p` 换回法兰系：
        // 得到的就是实时的 `T_f_p`，目标远离/贴近法兰时会跟着变。
        // 不能用 `f_p_ref`——它只在进入跟随时锁一次，是个常量（目标跑了也不变）。
        // 上面拟合已经成功，所以距离总是可取；`None` 只留给"没有目标"的情形。
        let working_dist_mm = (self.t_b_f_cmd.inverse() * t_b_p).translation.vector.norm();
        let st = FollowState {
            now,
            last_obs: self.last_obs_t,
            drop_ratio,
            cmd_mismatch_rad: cmd_err,
            cmd_mismatch_ms,
            limit: rep,
            working_dist_mm: Some(working_dist_mm),
            joint_margin_rad: Some(joint_margin(&q_cmd)),
        };
        if let Some(cause) = should_stop(&st, &self.th, &self.limits) {
            return FrameOut::Stop(cause);
        }

        // 9) 接受这一帧
        self.hold_run = 0;
        self.last_q = q_cmd;
        self.t_b_f_cmd = t_b_f_target;
        FrameOut::Command(FrameCmd {
            q_cmd,
            t_b_f: t_b_f_target,
            dt,
            delta_q,
        })
    }

    /// 收尾统计（两个入口各按自己的前缀打印）。
    pub fn stats(&self, stop: Option<StopCause>, sent: u64, skipped_still: u64) -> FollowStats {
        FollowStats {
            frames: self.frames,
            obs_consumed: self.obs_consumed,
            obs_missing: self.obs_missing,
            sent,
            skipped_still,
            max_v_mm_s: self.max_v,
            max_omega_deg_s: self.max_w,
            stop,
            duration_s: self.t_begin.elapsed().as_secs_f64(),
        }
    }
}

/// 主入口：按 `scheme` 分派到两套下发方式。
pub(crate) fn exec_follow(
    robot: &Arc<Mutex<JakaA5>>,
    rt: FollowRuntime<'_>,
    scheme: FollowScheme,
) -> Result<FollowStats> {
    match scheme {
        FollowScheme::Servo => exec_follow_servo(robot, rt),
        FollowScheme::Cartesian => exec_follow_cartesian(robot, rt),
    }
}

/// 方案 3：`servo_j` 8ms 伺服流（只发不收）。
fn exec_follow_servo(robot: &Arc<Mutex<JakaA5>>, rt: FollowRuntime<'_>) -> Result<FollowStats> {
    // 进伺服前按同一套口径设一次控制器滤波（与轨迹方案 3 共用 `apply_servo_filter`）：
    // 不设的话，跟随会继承上一次轨迹执行留下的截止频率（它按当时的 `global_scale` 折算），
    // 手感取决于"上一次跑了什么"；控制器侧的一阶低通也是压住逐帧指令毛刺的最后一级。
    apply_servo_filter(robot, &rt.cfg.execution);
    let mut core = FollowCore::start(robot, rt.cfg, rt.slot, "")?;
    let solver = rt.solver;
    let slot = rt.slot;
    let mut stop: Option<StopCause> = None;
    let mut sent = 0u64;

    let result = {
        let mut guard = robot.lock_ok();
        <JakaA5 as ControlWith<JointPositionControl<6>>>::control_with_flow(
            &mut *guard,
            |state, _period| {
                // 实测关节角来自 10000 推送（零 TCP），给"指令 vs 实测"停车判据用。
                let q_act = state.meas.q;
                match core.step(solver, slot, q_act) {
                    FrameOut::Hold => ControlFlow::Continue((core.last_q(), false)),
                    FrameOut::Command(c) => {
                        sent += 1;
                        ControlFlow::Continue((c.q_cmd, false))
                    }
                    FrameOut::Stop(cause) => {
                        stop = Some(cause);
                        ControlFlow::Break(())
                    }
                }
            },
        )
    };

    if let Err(e) = result {
        println!("[跟随] 伺服流异常：{:?}", e);
        return Err(anyhow::anyhow!("[跟随] 伺服流异常: {:?}", e));
    }
    let last_q = core.last_q();
    // 退出伺服后等剩余动作走完（严格模式：超差也算失败，与方案 3 原来的语义一致）
    if read_robot_state(robot).is_ok() {
        poll_until_arrived(robot, &last_q, &core.cfg.execution, true).ok();
    }
    let stats = core.stats(stop, sent, 0);
    println!(
        "[跟随] 结束：{} 帧 / {:.2}s，观测 {} 帧（缺 {} 帧），保持未下发 {} 帧，最大速度 {:.1}mm/s、{:.1}°/s{}",
        stats.frames,
        stats.duration_s,
        stats.obs_consumed,
        stats.obs_missing,
        core.hold_total(),
        stats.max_v_mm_s,
        stats.max_omega_deg_s,
        match &stats.stop {
            Some(c) => format!("，停车原因：{}", c.as_str()),
            None => String::new(),
        }
    );
    Ok(stats)
}


/// 方案 2：笛卡尔过渡 + 队列背压。
///
/// 与方案 3 **只差最后一步下发**：观测 / 外推 / 限幅 / IK / 平滑 / 步长 / 停车判定
/// 全部走 `FollowCore::step`。
/// 与"整条轨迹一次性下发"的方案 2 不同的只有两点（都是流式跟随的必然）：
/// 1. `tol` 不能沿用关键点轨迹的 `tol_min`（几 mm 的 `tol` 会直接跳过几 mm 的跟随点），
///    所以按"本帧段长 × `tol_scale_factor`、且严格小于段长"现算；
/// 2. 目标几乎不动时**不下发**，否则队列里会堆满同一个点、背压窗口被无意义的重复点占死。
fn exec_follow_cartesian(
    robot: &Arc<Mutex<JakaA5>>,
    rt: FollowRuntime<'_>,
) -> Result<FollowStats> {
    let cfg = rt.cfg;
    let solver = rt.solver;
    let slot = rt.slot;

    // 笛卡尔速度/加速度：与执行端**同一口径**（基准 × global_scale）。
    // 不设会沿用驱动默认的硬件上限（CARTESIAN_VEL_BOUND = 3.5 m/s）——跟随点间距只有几 mm，
    // 那等于按全速下发，tol 会把整条流"抄近道"成一两个点。
    {
        let vel = cfg.execution.cartesian_speed_mm_s * cfg.execution.global_scale;
        let acc = cfg.execution.cartesian_acc_mm_s2 * cfg.execution.global_scale;
        if let Err(e) = robot.lock_ok().set_cartesian_speed(vel, acc) {
            println!("[跟随-方案2] 设置笛卡尔速度失败（沿用驱动默认值）：{:?}", e);
        } else {
            println!(
                "[跟随-方案2] 笛卡尔速度 {:.0} mm/s、加速度 {:.0} mm/s²（基准 × scale {:.2}）",
                vel, acc, cfg.execution.global_scale
            );
        }
    }

    let mut core = FollowCore::start(robot, cfg, slot, "-方案2")?;
    let mut fk = FkSolver::new()?;
    let mut prev_pose6: Option<[f64; 6]> = None;
    let mut prev_euler: Option<[f64; 3]> = None;
    let mut has_warned = false;
    let mut sent = 0u64;
    let mut skipped_still = 0u64;
    // 循环的两个出口（命中停车判据 / 用户中止）都会赋值，所以不给初值
    let stop: Option<StopCause>;
    let tick = Duration::from_millis(8);
    let mut next_tick = Instant::now();

    loop {
        // 节拍：与方案 3 同为 8ms 一拍；wait_until_queue_ready 自身的限流会让实际节拍更慢
        let now0 = Instant::now();
        if now0 < next_tick {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        next_tick = now0 + tick;

        // 实测关节角：读 10000 推送的共享状态（零 TCP）。
        let q_act = measured_joint_rad(robot);
        let cmd = match core.step(solver, slot, q_act) {
            FrameOut::Hold => continue,
            FrameOut::Command(c) => c,
            FrameOut::Stop(cause) => {
                stop = Some(cause);
                break;
            }
        };

        // 关节 → 法兰位姿（方案 2 下发的是 Pose：mm + 欧拉角度）
        //    欧拉角必须走 continuous_euler_deg（±π 处会跳变，且有两支等价表示），
        //    否则控制器会为了凑同一个旋转"绕远路"转手腕——生成端 build_keys 同一条约定。
        let (t_m, r_m) = fk.solve(&cmd.q_cmd)?;
        let pose_iso = iso_from_fk(&t_m, r_m);
        let (roll, pitch, yaw) = pose_iso.rotation.euler_angles();
        let raw_e = [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()];
        let euler = continuous_euler_deg(prev_euler, raw_e);
        prev_euler = Some(euler);
        let pose6 = [
            pose_iso.translation.x,
            pose_iso.translation.y,
            pose_iso.translation.z,
            euler[0],
            euler[1],
            euler[2],
        ];

        // 目标几乎不动：不下发（否则队列里堆满同一个点）
        let (delta_d, drot) = match prev_pose6.as_ref() {
            Some(p) => (
                calc_cart_dist(p, &pose6),
                (0..3)
                    .map(|k| (pose6[3 + k] - p[3 + k]).abs())
                    .fold(0.0f64, f64::max),
            ),
            None => (f64::INFINITY, f64::INFINITY),
        };
        if delta_d < 0.02 && drot < 0.02 {
            skipped_still += 1;
            continue;
        }

        // 过渡半径：必须严格小于本帧段长（跟随点间距只有几 mm，沿用 tol_min 会跳过点）；
        // 姿态变化大时 tol=0（tol 只作用于位置，短段 + 大姿态硬转会让 J6 出尖峰）。
        let tol = if drot > 5.0 {
            0.0
        } else {
            (delta_d * cfg.execution.tol_scale_factor).clamp(0.0, delta_d * 0.8)
        };
        // 背压窗口：与 exec_cartesian_blending 同一个公式（段长 × 系数，夹到 [min, upper]）
        let upper = cfg
            .execution
            .window_max
            .min((cmd.delta_q * 0.9).max(cfg.execution.window_min))
            .max(cfg.execution.window_min);
        let safety_window = (cmd.delta_q * cfg.execution.window_scale_factor)
            .clamp(cfg.execution.window_min, upper);

        // 队列背压（控制器真实队列深度）+ 下发
        if let Err(e) = wait_until_queue_ready(
            robot,
            &cmd.q_cmd,
            safety_window,
            &cfg.execution,
            &mut has_warned,
        ) {
            // Ctrl+C 中止走正常收尾；其它错误（超时/TCP）照旧上报
            if crate::public::utils::abort_requested() {
                stop = Some(StopCause::UserAbort);
                break;
            }
            return Err(e.context("[跟随-方案2] 队列背压等待失败"));
        }

        set_cmd(cmd.q_cmd);
        {
            let mut r = robot.lock_ok();
            if let Err(e) = r.move_to_with_tol(pose_jaka_from_mm_deg(&pose6), tol) {
                println!(
                    "[跟随-方案2] 下发失败（tol={:.2}mm，第 {} 点）：{:?}",
                    tol, sent, e
                );
                return Err(e.into());
            }
        }
        sent += 1;
        prev_pose6 = Some(pose6);
    }

    let last_q = core.last_q();
    // 等控制器把队列里剩下的点走完（非严格模式：不因超差报错，只清队列）
    poll_until_arrived(robot, &last_q, &cfg.execution, false).ok();

    // 循环只有"命中停车判据"和"用户中止"两种出口，都带原因；这里兜底一次
    // （None 只可能来自将来新加的 break，按用户中止记，与旧行为一致）。
    let stats = core.stats(stop.or(Some(StopCause::UserAbort)), sent, skipped_still);
    println!(
        "[跟随-方案2] 结束：{} 帧 / {:.2}s，观测 {} 帧（缺 {} 帧），保持未下发 {} 帧，下发 {} 点（目标静止跳过 {} 帧），最大速度 {:.1}mm/s、{:.1}°/s{}",
        stats.frames,
        stats.duration_s,
        stats.obs_consumed,
        stats.obs_missing,
        core.hold_total(),
        stats.sent,
        stats.skipped_still,
        stats.max_v_mm_s,
        stats.max_omega_deg_s,
        match &stats.stop {
            Some(c) => format!("，停车原因：{}", c.as_str()),
            None => String::new(),
        }
    );
    Ok(stats)
}

/// 控制器**实测**关节角（rad），取 10000 推送的共享状态（零 TCP）。
///
/// 状态不新鲜（>200ms）时返回 `None`：宁可让"指令差"这条判据这一帧不判，
/// 也不要拿一个陈旧值去判"伺服跟不上"。
fn measured_joint_rad(robot: &Arc<Mutex<JakaA5>>) -> Option<[f64; 6]> {
    let shared = { robot.lock_ok().get_shared_state() };
    let st = shared.read().ok()?;
    if !st.is_fresh(Duration::from_millis(200)) {
        return None;
    }
    let mut q = [0.0f64; 6];
    for k in 0..6 {
        q[k] = st.joint_actual_position[k].to_radians();
    }
    Some(q)
}

fn wait_first_obs(slot: &ObsSlot, timeout: Duration) -> Result<super::frame::Obs> {
    let t0 = Instant::now();
    loop {
        if let Some(obs) = slot.try_take() {
            return Ok(obs);
        }
        if t0.elapsed() > timeout {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    anyhow::bail!("等待首帧视觉观测超时（{}ms）", timeout.as_millis())
}

/// 位姿误差摘要。
#[cfg(test)]
pub(crate) fn err_str(a: &Iso, b: &Iso) -> String {
    format!("{:.2}mm / {:.2}°", pos_err_mm(a, b), rot_err_deg(a, b))
}

/// 把 `target` 相对 `prev` 的**单帧增量**钳到 `v_max·dt` / `ω_max·dt`。
///
/// 为什么放在 IK 之前：视觉解算噪声（PnP 偶发跳变、翻支帧漏检）会让目标法兰位姿一帧
/// 跳几十 mm，IK 算出的关节随之跳变；后面虽然有 `step_budget` 的关节限幅，但它只按
/// "最小关节速度"给每帧关节增量兜底，笛卡尔端的速度/加速度仍可能超限触发控制器报警。
/// 这里按 `vision.limits` 的 `v_max_mm_s` / `omega_max_deg_s` × 实测 dt 做**比例**钳制
/// （平移与旋转同时缩放，保持运动方向；与 `clamp_delta` 同思路）。
fn clamp_iso_step(
    prev: &Iso,
    target: &Iso,
    v_max_mm_s: f64,
    omega_max_deg_s: f64,
    dt: f64,
) -> Iso {
    if !(v_max_mm_s > 0.0) || !(omega_max_deg_s > 0.0) || !(dt > 0.0) {
        return *target;
    }
    // 实测帧间隔可能被上一帧的阻塞撑大；按 4~16ms 夹一下，免得一帧卡顿把限幅放大成无效
    let dt = dt.clamp(0.004, 0.016);
    let rel = prev.inverse() * target;
    let (t, rv) = super::iso_to_trans_rotvec(&rel);
    let d_t = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let d_r = ((rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt()).to_degrees();
    let max_t = v_max_mm_s * dt;
    let max_r = omega_max_deg_s * dt;
    let mut k = 1.0_f64;
    if d_t > max_t {
        k = k.min(max_t / d_t);
    }
    if d_r > max_r {
        k = k.min(max_r / d_r);
    }
    if k >= 1.0 {
        return *target;
    }
    let piece = super::iso_from_trans_rotvec(
        [t[0] * k, t[1] * k, t[2] * k],
        [rv[0] * k, rv[1] * k, rv[2] * k],
    );
    *prev * piece
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra as na;

    #[test]
    fn err_str_formats() {
        let a = Iso::identity();
        let b = crate::public::geom::iso_from_parts([1.0, 0.0, 0.0], na::UnitQuaternion::identity());
        assert!(err_str(&a, &b).contains("1.00mm"));
    }
}
