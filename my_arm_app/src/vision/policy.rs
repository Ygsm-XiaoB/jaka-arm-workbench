//! 限幅与停车判定（附录 E §5.5 / §7）。
//!
//! # 分级
//! 分三级：<80% 正常、80~100% 警告、>100% 越限且**持续 300ms**
//! 才算硬停。为什么不用"一超就停"：单帧的差分噪声（尤其是 `j`，对噪声最敏感）
//! 很容易瞬时翻倍，一超就停会让系统在实际能跑的速度上频繁急停。
//!
//! # 六条停车条件
//! 1. 视觉中断 > 200ms（`queue` 报枯竭且超时）
//! 2. 丢帧率超阈
//! 3. `|q_cmd − q_actual|` 超阈且持续 > 50ms（伺服跟不上，说明轨迹不可执行）
//! 4. 目标超限持续 > 300ms
//! 5. 越出工作空间 / 小于最小工作距
//! 6. 关节接近限位
//!
//! 另有一条不在这六条里、由 `FollowCore::step` 自己数的：**连续 Hold 卡死**
//! （`StopCause::HoldStuck`）—— 目标一直拟合不出参考或解不出 IK 时，机械臂不动而
//! 界面仍显示跟随中，上面六条一条都不会响。

use std::time::{Duration, Instant};
use nalgebra as na;
use super::Iso;

/// 运动限幅（从 `vision.limits` 来）。
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub v_max_mm_s: f64,
    pub a_max_mm_s2: f64,
    pub j_max_mm_s3: f64,
    pub omega_max_deg_s: f64,
    pub alpha_max_deg_s2: f64,
    pub min_radius_mm: f64,
    pub dist_min_mm: f64,
    pub dist_max_mm: f64,
    pub normal_angle_max_deg: f64,
}

impl Limits {
    pub fn from_config(c: &crate::config::VisionLimitsConfig) -> Self {
        Self {
            v_max_mm_s: c.v_max_mm_s,
            a_max_mm_s2: c.a_max_mm_s2,
            j_max_mm_s3: c.j_max_mm_s3,
            omega_max_deg_s: c.omega_max_deg_s,
            alpha_max_deg_s2: c.alpha_max_deg_s2,
            min_radius_mm: c.min_radius_mm,
            dist_min_mm: c.working_dist_min_mm,
            dist_max_mm: c.working_dist_max_mm,
            normal_angle_max_deg: c.normal_angle_max_deg,
        }
    }

    /// 按速度估刹车距离（mm），用于枯竭时的"还能不能刹住"判断。
    pub fn brake_distance_mm(&self, v_mm_s: f64) -> f64 {
        if self.a_max_mm_s2 <= 0.0 {
            return 0.0;
        }
        v_mm_s * v_mm_s / (2.0 * self.a_max_mm_s2)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LimitLevel {
    Ok,
    /// 80%~100%
    Warn,
    /// >100%，但还没持续够 300ms
    Over,
}

/// 一次限幅检查的结果。
#[derive(Debug, Clone, Copy)]
pub struct LimitReport {
    pub v_mm_s: f64,
    pub a_mm_s2: f64,
    pub j_mm_s3: f64,
    pub omega_deg_s: f64,
    pub alpha_deg_s2: f64,
    pub level: LimitLevel,
    /// 越限已持续时间（ms）
    pub over_ms: u64,
}

impl Default for LimitReport {
    fn default() -> Self {
        Self {
            v_mm_s: 0.0,
            a_mm_s2: 0.0,
            j_mm_s3: 0.0,
            omega_deg_s: 0.0,
            alpha_deg_s2: 0.0,
            level: LimitLevel::Ok,
            over_ms: 0,
        }
    }
}

/// 逐帧运动学监视（数值差分 + 分级 + 越限计时）。
pub struct MotionMonitor {
    limits: Limits,
    prev_p: Option<Iso>,
    prev_v: Option<na::Vector3<f64>>,
    prev_a: Option<na::Vector3<f64>>,
    /// 上一帧的姿态角（**度**，不是角速度）——差分出角速度用
    prev_w: Option<f64>,
    /// 上一帧的角速度（**度/秒**）——差分出角加速度用
    prev_al: Option<f64>,
    over_since: Option<Instant>,
}

impl MotionMonitor {
    pub fn new(limits: Limits) -> Self {
        Self {
            limits,
            prev_p: None,
            prev_v: None,
            prev_a: None,
            prev_w: None,
            prev_al: None,
            over_since: None,
        }
    }

    /// 喂一个新的参考位姿。`dt` 是距上一次的秒数（首次调用传 `0` 即可）。
    ///
    /// 一阶差出速度、二阶差出加速度/加加速度（数值差分，噪声会放大，所以越限要
    /// 持续 300ms 才算硬停，见 `should_stop`）。
    pub fn update(&mut self, now: Instant, p: &Iso, dt: f64) -> LimitReport {
        let mut r = LimitReport::default();
        let pos = p.translation.vector;
        let ang = p.rotation.angle().to_degrees();

        if let (Some(prev), true) = (self.prev_p, dt > 1e-9) {
            let v = (pos - prev.translation.vector) / dt;
            r.v_mm_s = v.norm();
            if let Some(pv) = self.prev_v {
                let a = (v - pv) / dt;
                r.a_mm_s2 = a.norm();
                if let Some(pa) = self.prev_a {
                    r.j_mm_s3 = ((a - pa) / dt).norm();
                }
                self.prev_a = Some(a);
            }
            self.prev_v = Some(v);

            let w = (ang - self.prev_w.unwrap_or(ang)) / dt;
            r.omega_deg_s = w.abs();
            if let Some(pw) = self.prev_w {
                let _ = pw;
            }
            if let Some(pa) = self.prev_al {
                r.alpha_deg_s2 = (w - pa).abs() / dt;
            }
            self.prev_al = Some(w);
            self.prev_w = Some(ang);
        } else {
            self.prev_w = Some(ang);
        }
        self.prev_p = Some(*p);

        // 分级
        let ratio = |x: f64, max: f64| if max > 0.0 { x / max } else { 0.0 };
        let worst = ratio(r.v_mm_s, self.limits.v_max_mm_s)
            .max(ratio(r.a_mm_s2, self.limits.a_max_mm_s2))
            .max(ratio(r.j_mm_s3, self.limits.j_max_mm_s3))
            .max(ratio(r.omega_deg_s, self.limits.omega_max_deg_s))
            .max(ratio(r.alpha_deg_s2, self.limits.alpha_max_deg_s2));

        r.level = if worst > 1.0 {
            LimitLevel::Over
        } else if worst > 0.8 {
            LimitLevel::Warn
        } else {
            LimitLevel::Ok
        };

        if r.level == LimitLevel::Over {
            let t0 = *self.over_since.get_or_insert(now);
            r.over_ms = now.saturating_duration_since(t0).as_millis() as u64;
        } else {
            self.over_since = None;
            r.over_ms = 0;
        }
        r
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.limits);
    }
}

// ==========================================================================
// 停车判定
// ==========================================================================

/// 停车原因。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopCause {
    VisionLost,
    FrameDrop,
    /// 连续多帧都算不出可用目标（拟合无参考 / IK 失败），机械臂一直保持不动
    HoldStuck,
    CmdMismatch,
    Overspeed,
    Workspace,
    JointLimit,
    /// 用户中止（Ctrl+C / 菜单里的"回车停止"）
    UserAbort,
    /// 跑满单次跟随时长上限（与"用户中止"分开记，事后才分得清是哪种结束）
    Timeout,
}

impl StopCause {
    pub fn as_str(&self) -> &'static str {
        match self {
            StopCause::VisionLost => "视觉中断",
            StopCause::FrameDrop => "丢帧过多",
            StopCause::HoldStuck => "连续无可用目标（保持不动的帧数超限）",
            StopCause::CmdMismatch => "指令与实测差超限",
            StopCause::Overspeed => "速度/加速度越限",
            StopCause::Workspace => "越出工作空间",
            StopCause::JointLimit => "关节接近限位",
            StopCause::UserAbort => "用户中止",
            StopCause::Timeout => "达到单次跟随时长上限",
        }
    }
}

/// 跟随过程中的状态快照（只放判定需要的量）。
#[derive(Debug, Clone)]
pub struct FollowState {
    pub now: Instant,
    /// 最后一次成功观测的时刻（`None` = 从未有过）
    pub last_obs: Option<Instant>,
    /// 最近 1s 的丢帧率（0~1）
    pub drop_ratio: f64,
    /// `|q_cmd − q_actual|` 的最大关节差（rad）
    pub cmd_mismatch_rad: f64,
    /// 指令差超阈已持续（ms）
    pub cmd_mismatch_ms: u64,
    /// 限幅报告
    pub limit: LimitReport,
    /// **实时**目标到法兰的工作距离（mm，`None` = 未知）。阈值为 0 表示不启用该阀。
    pub working_dist_mm: Option<f64>,
    /// 关节到限位的最小裕度（rad，`None` = 未知）
    pub joint_margin_rad: Option<f64>,
}

/// 判定阈值。
#[derive(Debug, Clone, Copy)]
pub struct StopThresholds {
    pub vision_lost_ms: u64,
    pub drop_ratio_max: f64,
    pub cmd_mismatch_rad: f64,
    pub cmd_mismatch_ms: u64,
    pub over_ms: u64,
    pub joint_margin_rad: f64,
}

impl Default for StopThresholds {
    fn default() -> Self {
        Self {
            vision_lost_ms: 200,
            drop_ratio_max: 0.25,
            cmd_mismatch_rad: 0.03,
            cmd_mismatch_ms: 50,
            over_ms: 300,
            joint_margin_rad: 0.05,
        }
    }
}

/// 六条停车条件。返回第一条命中的原因（顺序 = 危险程度从高到低）。
pub(crate) fn should_stop(
    st: &FollowState,
    th: &StopThresholds,
    limits: &Limits,
) -> Option<StopCause> {
    // 1. 视觉中断
    match st.last_obs {
        None => return Some(StopCause::VisionLost),
        Some(t) => {
            if st.now.saturating_duration_since(t) >= Duration::from_millis(th.vision_lost_ms) {
                return Some(StopCause::VisionLost);
            }
        }
    }
    // 2. 丢帧
    if st.drop_ratio > th.drop_ratio_max {
        return Some(StopCause::FrameDrop);
    }
    // 3. 指令与实测差
    if st.cmd_mismatch_rad > th.cmd_mismatch_rad
        && st.cmd_mismatch_ms >= th.cmd_mismatch_ms
    {
        return Some(StopCause::CmdMismatch);
    }
    // 4. 越限持续
    if st.limit.level == LimitLevel::Over && st.limit.over_ms >= th.over_ms {
        return Some(StopCause::Overspeed);
    }
    // 5. 工作空间：`dist_min_mm` / `dist_max_mm` 为 0 表示该阀不启用（默认配置就是 0，
    //    即"不检查"）；距离是**实时**目标到法兰的距离（见 `FollowState::working_dist_mm`）。
    if let Some(d) = st.working_dist_mm {
        if limits.dist_min_mm > 0.0 && d < limits.dist_min_mm {
            return Some(StopCause::Workspace);
        }
        if limits.dist_max_mm > 0.0 && d > limits.dist_max_mm {
            return Some(StopCause::Workspace);
        }
    }
    // 6. 关节限位
    if let Some(m) = st.joint_margin_rad {
        if m < th.joint_margin_rad {
            return Some(StopCause::JointLimit);
        }
    }
    None
}

/// 关节到限位的最小裕度（rad）。
pub(crate) fn joint_margin(q: &[f64; 6]) -> f64 {
    let mut m = f64::INFINITY;
    for i in 0..6 {
        let lo = q[i] - crate::config::A5_JOINT_MIN[i];
        let hi = crate::config::A5_JOINT_MAX[i] - q[i];
        m = m.min(lo.min(hi));
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public::geom::iso_from_parts;

    fn limits() -> Limits {
        Limits {
            v_max_mm_s: 100.0,
            a_max_mm_s2: 250.0,
            j_max_mm_s3: 1000.0,
            omega_max_deg_s: 30.0,
            alpha_max_deg_s2: 90.0,
            min_radius_mm: 50.0,
            dist_min_mm: 30.0,
            dist_max_mm: 2000.0,
            normal_angle_max_deg: 60.0,
        }
    }

    #[test]
    fn overspeed_needs_duration() {
        let l = limits();
        let mut m = MotionMonitor::new(l);
        let t0 = Instant::now();
        let p0 = iso_from_parts([0.0, 0.0, 0.0], na::UnitQuaternion::identity());
        m.update(t0, &p0, 0.0);
        // 每帧 8ms 走 1mm = 125mm/s，超 100 限值
        let mut over_count = 0;
        for k in 1..20 {
            let p = iso_from_parts([k as f64, 0.0, 0.0], na::UnitQuaternion::identity());
            let r = m.update(t0 + Duration::from_millis(8 * k as u64), &p, 0.008);
            if r.level == LimitLevel::Over {
                over_count += 1;
            }
        }
        assert!(over_count > 0, "应该判出越限");
    }

    #[test]
    fn joint_margin_positive_inside() {
        let q = [0.0; 6];
        assert!(joint_margin(&q) > 0.0);
    }
}
