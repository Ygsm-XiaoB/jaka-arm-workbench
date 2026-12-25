//! 关节空间的平滑滤波。
//!
//! # 为什么要滤"关节坐标"而不只是"位姿"
//! 视觉端功能 4（录制）与功能 5（跟随）的最后一步都是 **IK 解出关节坐标**。PnP 的
//! 图像噪声（±0.5px 级）经手眼变换放大后表现为 `T_b_f` 的逐帧抖动，再经逐帧独立 IK，
//! 就变成关节角上的抖动：录制端会把它写进轨迹文件（回放时原样变成伺服指令），
//! 跟随端则**直接**变成下发的 `servo_j` 目标。所以这两处都要在关节空间再滤一道。
//!
//! # 复用关系（能复用现成的就别新写）
//! | 功能 | 用什么 | 说明 |
//! |---|---|---|
//! | 4 录制（离线后处理） | **复用生成端** [`crate::public::utils::low_pass_filter`] | `traj_planning` 收尾滤波用的同一个函数、同一窗口径，见 `record.rs` |
//! | 5 跟随（实时伺服） | 本文件的 [`JointLpf`] | 见下 |
//!
//! **为什么跟随不能复用现成函数**：
//! - 生成端 `low_pass_filter` 与分析端 `filters::smooth_reflect` 都是**中心窗/零相位**滤波，
//!   要看到"未来"的点才能算当前点——离线后处理可以，8ms 一拍的实时伺服用不了；
//! - 控制器固件里的 `servo_filter_type=1` 关节一阶低通在 `libjaka` 与控制器内部，
//!   本项目没有可调用的接口（协议也查不到当前值），不能当库函数复用。
//! 所以这里只提供一个最小的一阶 IIR（指数滑动平均，EMA），数学形状与一阶低通一致：
//! ```text
//! α    = 1 − exp(−2π · f_c · Δt)
//! q_f ← q_f + α · (q_target − q_f)
//! ```text
//! `f_c` 是截止频率（Hz），`Δt` 是实测控制周期。用指数形式（而不是 `Δt/(τ+Δt)`）是为了让
//! 离散极点严格落在 `e^{−2π f_c Δt}`，截止频率的口径与连续一阶低通完全一致——现场调参时
//! "填 10 Hz 就是 10 Hz"，不会因为控制周期抖动而悄悄变形。
//!
//! # 延迟代价（调参前必读）
//! 一阶低通的群延迟 ≈ `1/(2π f_c)`：10 Hz 约 16 ms、5 Hz 约 32 ms。
//! 跟随链的延迟补偿（`vision.camera.latency_const_ms`）**只补偿相机采集到帧的固定延迟**，
//! 不包含这一级，所以截止频率调低会直接变成额外的跟踪滞后：
//! 默认 10 Hz 只压视觉 30fps 附近的抖动，对手动运动（<1 Hz）几乎无衰减；
//! 想要更平滑可以调低，但目标快速运动时会"追不上"。

/// 一阶低通的离散系数：`α = 1 − exp(−2π f_c Δt)`。
///
/// `f_c ≤ 0` 或 `Δt ≤ 0` 时返回 1.0（等价于直通，不做滤波）。
pub(crate) fn alpha_from_hz(f_c_hz: f64, dt_s: f64) -> f64 {
    if !(f_c_hz > 0.0) || !(dt_s > 0.0) {
        return 1.0;
    }
    let a = 1.0 - (-std::f64::consts::TAU * f_c_hz * dt_s).exp();
    a.clamp(0.0, 1.0)
}

/// 关节一阶低通（因果 EMA），逐帧喂 IK 解出的目标关节。
///
/// 用法：每个控制帧 `update(&q_target, dt)` 一次，把返回值当作新的关节目标。
/// 首帧**直通**（不从零开始爬，否则进入跟随会先往默认位姿走一段）。
#[derive(Debug, Clone)]
pub struct JointLpf {
    /// 截止频率（Hz）；≤0 表示关闭（`update` 直通）
    f_c_hz: f64,
    /// 上一帧的滤波输出；`None` = 还没喂过第一帧
    state: Option<[f64; 6]>,
    /// 已处理的帧数（现场统计/打印用）
    updates: u64,
}

impl JointLpf {
    pub fn new(f_c_hz: f64) -> Self {
        Self { f_c_hz, state: None, updates: 0 }
    }

    /// 是否真的在滤波（`f_c > 0`）。
    pub fn enabled(&self) -> bool {
        self.f_c_hz > 0.0
    }

    pub fn cutoff_hz(&self) -> f64 {
        self.f_c_hz
    }

    /// 清掉内部状态（下一帧重新直通）。换目标 / 停下再起步时用。
    pub fn reset(&mut self) {
        self.state = None;
        self.updates = 0;
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// 推进一帧。
    ///
    /// `dt_s` 用实测控制周期；内部夹到 4~16ms——偶发的一帧卡顿（交换/日志）会把 `α`
    /// 放大成接近 1，滤波就等于没做，夹一下保证阻尼稳定。
    pub fn update(&mut self, q_target: &[f64; 6], dt_s: f64) -> [f64; 6] {
        let Some(prev) = self.state else {
            self.state = Some(*q_target);
            self.updates = 1;
            return *q_target;
        };
        if !self.enabled() {
            self.state = Some(*q_target);
            self.updates = self.updates.saturating_add(1);
            return *q_target;
        }
        let dt = dt_s.clamp(0.004, 0.016);
        let a = alpha_from_hz(self.f_c_hz, dt);
        let mut out = [0.0f64; 6];
        for k in 0..6 {
            out[k] = prev[k] + a * (q_target[k] - prev[k]);
        }
        self.state = Some(out);
        self.updates = self.updates.saturating_add(1);
        out
    }

    /// 当前滤波输出（没喂过帧时为 `None`）。
    pub fn state(&self) -> Option<[f64; 6]> {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_frame_passes_through() {
        let mut f = JointLpf::new(10.0);
        let q = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
        assert_eq!(f.update(&q, 0.008), q);
        assert!(f.state().is_some());
    }

    #[test]
    fn step_response_is_monotone_and_converges() {
        let mut f = JointLpf::new(10.0);
        let zero = [0.0; 6];
        let one = [1.0; 6];
        assert_eq!(f.update(&zero, 0.008), zero);
        let mut prev = 0.0f64;
        for _ in 0..500 {
            let out = f.update(&one, 0.008);
            // 单调上升、不超调
            assert!(out[0] >= prev - 1e-12);
            assert!(out[0] <= 1.0 + 1e-12);
            prev = out[0];
        }
        assert!((prev - 1.0).abs() < 1e-6, "should converge to target, got {prev}");
    }

    #[test]
    fn alpha_matches_first_order_cutoff() {
        // 1 - exp(-2π·10·0.008) = 0.3950774…
        let a = alpha_from_hz(10.0, 0.008);
        assert!((a - 0.395_077).abs() < 1e-5, "got {a}");
        // 关闭 / 非法参数 → 直通
        assert_eq!(alpha_from_hz(0.0, 0.008), 1.0);
        assert_eq!(alpha_from_hz(10.0, 0.0), 1.0);
    }

    #[test]
    fn disabled_is_passthrough() {
        let mut f = JointLpf::new(0.0);
        assert!(!f.enabled());
        let a = [0.0; 6];
        let b = [1.0; 6];
        assert_eq!(f.update(&a, 0.008), a);
        assert_eq!(f.update(&b, 0.008), b);
    }

    #[test]
    fn reset_restarts_from_passthrough() {
        let mut f = JointLpf::new(5.0);
        f.update(&[0.0; 6], 0.008);
        f.reset();
        let q = [0.3; 6];
        assert_eq!(f.update(&q, 0.008), q);
        assert_eq!(f.updates(), 1);
    }
}
