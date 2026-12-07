//! 标量 S 曲线：把"走多远 / 多快 / 多大加速度 / 多大加加速度"变成 `s(t)`。
//!
//! 规划端的时间律**只用这一个**实现（关节弧长与笛卡尔弧长共用：它只认数值，不认单位）。
//! 替换 `robot_behavior::utils::path_generate::joint_s_curve`，原因是旧实现有三处缺陷：
//!
//! 1. 短段分支（位移小到加速度上不去）**完全不看速度上限**，会按"纯 jerk"超速 2~4 倍；
//! 2. 长段分支隐含要求 `v > a²/j`：低于这个速度时相位错乱、位置回退（低速进给必然撞上）；
//! 3. 分支判据先比位移再比速度，`v` 很低时会把"速度优先"错送进"加速度优先"的分支。
//!
//! # 判据（改这里之前先看）
//!
//! 关键顺序是**先比 `v` 与 `a²/j`**（谁先到达），再比位移够不够：
//!
//! ```text
//! 能到 a_max：先看 δ 是否 >= 2a³/j²（纯 jerk 三角刚好达到 a_max 的位移）
//!   不够 → J erkOnly（速度、加速度都到不了）
//!   够   → 再看 δ 是否 >= 2·s_acc(v)（加速到 v 再减速的位移）
//!           够   → Cruise（有匀速段）
//!           不够 → NoCruise（到 a_max、到不了 v；恒加速相时长用二分解）
//! 到不了 a_max（v < a²/j）：只有 jerk 相，没有恒加速相
//!   δ >= 2·s_acc → Cruise；否则 JerkOnly
//! ```
//!
//! 恒加速段时长 `t2` 用**二分**求（位移对 t2 单调），不写闭式解——闭式解曾在三处相位假设上
//! 出过偏差（旧实现的 `NoCruise` 就靠末尾一支"硬凑"到 delta）。
//!
//! # 相位
//!
//! 统一记 `(t1, t2, tc)`：加加速度上升 `t1`、恒加速 `t2`、加加速度下降 `t1`、匀速 `tc`，
//! 减速段完全对称。`t2 = tc = 0` 时就是纯 jerk 三角；`tc = 0` 时是"加速-减速"两段式。
//! 总时长 `T = 2t1 + 2t2 + tc`，位移 `T` 处恰好等于 `delta`。

/// 一条标量 S 曲线（不可变，构造后只读）。
#[derive(Debug, Clone, Copy)]
pub struct SCurve {
    delta: f64,
    j: f64,
    phase: Phase,
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    /// 位移为 0：不产生任何运动（参数非法或 delta≈0 时）。
    Hold,
    /// 纯 jerk 三角：`t1` 是单相时长，总时长 `4t1`，峰值速度 `j·t1²`。
    JerkOnly { t1: f64 },
    /// 到 a_max、到不了 v：`t1` = a_max/j，`t2` = 恒加速相时长，总时长 `4t1 + 2t2`。
    NoCruise { t1: f64, t2: f64 },
    /// 有匀速段：`tc` 是匀速时长。
    Cruise { t1: f64, t2: f64, tc: f64 },
}

impl SCurve {
    /// 规划一条 S 曲线。
    ///
    /// 入参单位必须一致（全是关节弧长 rad，或全是末端位移 m），且 `v/a/j > 0`；
    /// 任一非法或 `delta| < 1e-12` 时返回 [`Phase::Hold`]（`duration() == 0`、`at()` 恒 `delta`）。
    pub fn plan(delta: f64, v: f64, a: f64, j: f64) -> Self {
        let mut me = Self { delta: 0.0, j, phase: Phase::Hold };
        if !(delta.is_finite() && v.is_finite() && a.is_finite() && j.is_finite()) {
            return me;
        }
        if delta.abs() < 1e-12 || v <= 0.0 || a <= 0.0 || j <= 0.0 {
            return me;
        }
        me.delta = delta.abs();
        let delta = me.delta;
        // 加速度上限先钳到 √(j·v)：`v < a²/j` 时给定的 `a` 本来就达不到（下面会走"速度先到"
        // 分支），钳制不改变曲线形状，只是让 `peak_acc` 之类的派生量不再虚报。
        // R27-01 的红线 `a ≤ 0.8√(j·v)` 是给调用方的余量要求，比这里的硬边界更保守。
        let a = a.min((j * v).sqrt());

        // 加速度上限能否达到：jerk 三角刚好达到 a_max 的位移是 2a³/j²。
        let d_a_max = 2.0 * a * a * a / (j * j);
        // 到达 a_max 需要的速度（jerk 段末速度 a²/(2j) 再加恒加速相）；低于它说明速度先到。
        let v_at_a_max = a * a / j;

        if v >= v_at_a_max {
            // ---- 先到（或恰好同时到）a_max ----
            let t1 = a / j;
            // 加速段位移 s_acc(t2) = a·t1² + 1.5·a·t1·t2 + 0.5·a·t2²
            // （jerk 上升 + 恒加速 + jerk 下降 三段积分的结果，别再改写成别的形式）
            let s_acc = |t2: f64| a * t1 * t1 + 1.5 * a * t1 * t2 + 0.5 * a * t2 * t2;
            // 达到 v 所需的恒加速时长：末速度 = a(t1 + t2) = v
            let t2_v = (v / a - t1).max(0.0);
            let s_acc_v = s_acc(t2_v);

            if delta < d_a_max {
                // 加速度都上不去：纯 jerk 三角，delta = 2·j·t1³
                let t1 = (delta / (2.0 * j)).cbrt();
                me.phase = Phase::JerkOnly { t1 };
            } else if delta >= 2.0 * s_acc_v {
                let tc = (delta - 2.0 * s_acc_v) / v;
                me.phase = Phase::Cruise { t1, t2: t2_v, tc };
            } else {
                // 到 a_max、到不了 v：二分求 t2，使 2·s_acc(t2) = delta
                let t2 = bisect(|x| 2.0 * s_acc(x), delta, 0.0, t2_v);
                me.phase = Phase::NoCruise { t1, t2 };
            }
        } else {
            // ---- 先到 v_max：加速段只有两相（jerk 上升 + jerk 下降），没有恒加速相 ----
            // 峰值速度 = j·t1² = v  →  t1 = sqrt(v/j)；加速段位移 = j·t1³（两相各占一半靠后的部分）
            let t1 = (v / j).sqrt();
            let s_acc = j * t1 * t1 * t1;
            if delta >= 2.0 * s_acc {
                let tc = (delta - 2.0 * s_acc) / v;
                me.phase = Phase::Cruise { t1, t2: 0.0, tc };
            } else {
                let t1 = (delta / (2.0 * j)).cbrt();
                me.phase = Phase::JerkOnly { t1 };
            }
        }
        me
    }

    /// 目标位移（`Hold` 时是 0）。
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// 总时长（秒）；`Hold` 返回 0。
    ///
    /// 加速段占 `2t1 + t2`（jerk 上升 + 恒加速 + jerk 下降），减速段完全对称，
    /// 所以 `T = 2·(2t1 + t2) + tc = 4t1 + 2t2 + tc`。
    pub fn duration(&self) -> f64 {
        match self.phase {
            Phase::Hold => 0.0,
            Phase::JerkOnly { t1 } => 4.0 * t1,
            Phase::NoCruise { t1, t2 } => 4.0 * t1 + 2.0 * t2,
            Phase::Cruise { t1, t2, tc } => 4.0 * t1 + 2.0 * t2 + tc,
        }
    }

    /// `t` 时刻的位移（弧长）；`t` 超出 `[0, T]` 时按端点夹紧。
    pub fn at(&self, t: f64) -> f64 {
        let (t1, t2, tc) = self.params();
        let total = 4.0 * t1 + 2.0 * t2 + tc;
        if total <= 0.0 {
            return self.delta;
        }
        let t = t.clamp(0.0, total);
        let t_acc = 2.0 * t1 + t2;
        if t <= t_acc {
            self.acc_at(t, t1, t2)
        } else if t <= t_acc + tc {
            // 匀速段：加速末位移 + 峰值速度 × 已过时间
            self.acc_at(t_acc, t1, t2) + self.peak_vel_of(t1, t2, tc) * (t - t_acc)
        } else {
            // 减速段用对称性反算（曲线关于中点中心对称）
            self.delta - self.acc_at(total - t, t1, t2)
        }
    }

    /// `t` 时刻的速度（弧长/秒）。单测用它断言"不超上限、相界连续"。
    pub fn vel(&self, t: f64) -> f64 {
        let (t1, t2, tc) = self.params();
        let total = 4.0 * t1 + 2.0 * t2 + tc;
        if total <= 0.0 {
            return 0.0;
        }
        let t = t.clamp(0.0, total);
        let t_acc = 2.0 * t1 + t2;
        if t <= t_acc {
            self.acc_vel(t, t1, t2)
        } else if t <= t_acc + tc {
            self.peak_vel_of(t1, t2, tc)
        } else {
            self.acc_vel(total - t, t1, t2)
        }
    }

    /// 峰值速度（`Hold` 为 0）。夹具与打印用。
    pub fn peak_vel(&self) -> f64 {
        let (t1, t2, tc) = self.params();
        if !matches!(self.phase, Phase::Hold) {
            self.peak_vel_of(t1, t2, tc)
        } else {
            0.0
        }
    }

    // ---- 内部：相位参数与加速段公式 ----

    fn params(&self) -> (f64, f64, f64) {
        match self.phase {
            Phase::Hold => (0.0, 0.0, 0.0),
            Phase::JerkOnly { t1 } => (t1, 0.0, 0.0),
            Phase::NoCruise { t1, t2 } => (t1, t2, 0.0),
            Phase::Cruise { t1, t2, tc } => (t1, t2, tc),
        }
    }

    /// 峰值速度：末速度 = a(t1 + t2)，其中 `j·t1 = a`（加速度上限）或 `t2 = 0`（纯 jerk）。
    fn peak_vel_of(&self, t1: f64, t2: f64, _tc: f64) -> f64 {
        match self.phase {
            Phase::Hold => 0.0,
            Phase::JerkOnly { .. } => self.j * t1 * t1,
            _ => self.j * t1 * (t1 + t2),
        }
    }

    /// 加速段（0 → 峰值速度）的位移，`t ∈ [0, 2t1+t2]`。
    ///
    /// 峰值加速度用 `a_eff = j·t1`（不是 `self.a`）：纯 jerk 三角时加速度根本到不了上限，
    /// 用 `self.a` 会把第三相算飞。
    fn acc_at(&self, t: f64, t1: f64, t2: f64) -> f64 {
        let j = self.j;
        let a = j * t1;
        let s1 = j * t1 * t1 * t1 / 6.0; // 第一相末位移
        let v1 = j * t1 * t1 / 2.0; // 第一相末速度 = a·t1/2
        if t <= t1 {
            return j * t * t * t / 6.0;
        }
        let s2 = s1 + v1 * t2 + 0.5 * a * t2 * t2;
        if t <= t1 + t2 {
            let w = t - t1;
            return s1 + v1 * w + 0.5 * a * w * w;
        }
        let w = t - t1 - t2;
        let v2 = v1 + a * t2;
        // 第三相：加速度从 a 线性降到 0
        s2 + v2 * w + 0.5 * a * w * w - j * w * w * w / 6.0
    }

    /// 加速段的速度，`t ∈ [0, 2t1+t2]`。
    fn acc_vel(&self, t: f64, t1: f64, t2: f64) -> f64 {
        let j = self.j;
        let a = j * t1;
        let v1 = j * t1 * t1 / 2.0;
        if t <= t1 {
            return j * t * t / 2.0;
        }
        if t <= t1 + t2 {
            return v1 + a * (t - t1);
        }
        let w = t - t1 - t2;
        let v2 = v1 + a * t2;
        v2 + a * w - j * w * w / 2.0
    }
}

/// 单调增函数 `f` 在 `[lo, hi]` 上解 `f(x) = target`（二分 60 次，足够到 f64 精度）。
fn bisect(f: impl Fn(f64) -> f64, target: f64, mut lo: f64, mut hi: f64) -> f64 {
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 三档速度都要落在"到 v 后匀速"的正确形状上：端点、单调、峰值不超 v。
    fn check(delta: f64, v: f64, a: f64, j: f64) {
        let c = SCurve::plan(delta, v, a, j);
        let t = c.duration();
        assert!(t > 0.0, "duration 应为正：δ={delta} v={v} a={a} j={j}");
        assert!((c.at(0.0)).abs() < 1e-12, "at(0) 必须为 0");
        assert!(
            (c.at(t) - delta).abs() < 1e-9,
            "at(T) 必须等于 δ：{} vs {}",
            c.at(t),
            delta
        );
        // 单调不减
        let n = 2000;
        let mut prev = 0.0;
        let mut peak = 0.0_f64;
        for i in 0..=n {
            let tt = t * i as f64 / n as f64;
            let s = c.at(tt);
            assert!(s >= prev - 1e-9, "位置回退：{prev} → {s} @ t={tt}");
            prev = s;
            peak = peak.max(c.vel(tt));
        }
        assert!(peak <= v * (1.0 + 1e-6), "峰值速度 {peak} 超过上限 {v}");
        // 有匀速段时峰值必须正好等于 v；到不了 v 的段（δ < d1）不检查
        let d1 = v * (a / j + v / a);
        assert!(
            (peak - v).abs() < v * 1e-3 || delta < d1,
            "长段应恰好达到 v：peak={peak} v={v} δ={delta} d1={d1}"
        );
    }

    /// 速度优先（低速）：旧实现在这里会超速 2~4 倍，新实现必须恰好等于 v。
    #[test]
    fn low_speed_reaches_cap_exactly() {
        for &delta in &[0.02, 0.05, 0.12, 0.2] {
            let c = SCurve::plan(delta, 0.06, 2.5132, 20.0);
            assert!(
                (c.peak_vel() - 0.06).abs() < 0.06 * 1e-3,
                "δ={delta} 峰值 {} 应等于 0.06",
                c.peak_vel()
            );
            check(delta, 0.06, 2.5132, 20.0);
        }
    }

    /// 加速度优先（现场默认 scale=0.2 的过渡段）：长段必须到 v，短段不能超 v。
    #[test]
    fn default_scale_profile() {
        for &delta in &[0.02, 0.08, 0.12, 0.3, 0.5] {
            check(delta, 0.5236, 2.5132, 20.0);
        }
    }

    /// 纯 jerk 三角（位移小到什么都不上去）：峰值速度必须低于 v。
    #[test]
    fn jerk_only_below_caps() {
        let c = SCurve::plan(0.005, 0.5236, 2.5132, 20.0);
        assert!(matches!(c.phase, Phase::JerkOnly { .. }));
        assert!(c.peak_vel() < 0.5236);
        check(0.005, 0.5236, 2.5132, 20.0);
    }

    /// 加速度相界连续：速度与加速度在相界处不得跳变。
    #[test]
    fn velocity_continuous_at_phase_boundaries() {
        let (v, a, j) = (0.06, 2.5132, 20.0);
        let c = SCurve::plan(0.12, v, a, j);
        let (t1, t2, tc) = c.params();
        let total = 2.0 * t1 + 2.0 * t2 + tc;
        for &b in &[t1, t1 + t2, total - t1 - t2, total - t1] {
            let eps = 1e-7;
            let lo = c.vel(b - eps);
            let hi = c.vel(b + eps);
            assert!(
                (lo - hi).abs() < 1e-5,
                "速度在 t={b} 处跳变：{lo} → {hi}"
            );
        }
    }

    /// 匀速段速度恒定：在 [2t1+t2, T−2t1−t2] 内每点都等于峰值。
    #[test]
    fn cruise_is_flat() {
        let c = SCurve::plan(1.0, 0.06, 0.8764, 20.0);
        let (t1, t2, tc) = c.params();
        assert!(tc > 0.0, "长段必须有匀速段");
        let total = 2.0 * t1 + 2.0 * t2 + tc;
        let peak = c.peak_vel();
        for i in 0..=20 {
            let t = 2.0 * t1 + t2 + tc * i as f64 / 20.0;
            let v = c.vel(t.min(total));
            assert!(
                (v - peak).abs() < peak * 1e-6,
                "匀速段 t={t} 速度 {v} ≠ 峰值 {peak}"
            );
        }
    }

    /// 退化输入一律 Hold：不会 panic、不会产生 NaN。
    #[test]
    fn degenerate_inputs_hold() {
        for &(d, v, a, j) in &[
            (0.0, 1.0, 1.0, 1.0),
            (1.0, 0.0, 1.0, 1.0),
            (1.0, 1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0, 0.0),
            (f64::NAN, 1.0, 1.0, 1.0),
        ] {
            let c = SCurve::plan(d, v, a, j);
            assert_eq!(c.duration(), 0.0);
            assert!(c.at(0.5).is_finite());
            assert_eq!(c.vel(0.5), 0.0);
        }
    }

    /// 反解一致性：规划出的时长与"δ / 峰值 + 加减速余量"同量级。
    #[test]
    fn duration_matches_analytic_order() {
        let c = SCurve::plan(0.12, 0.06, 2.5132, 20.0);
        let t = c.duration();
        let naive = 0.12 / 0.06;
        assert!(
            t >= naive && t < naive * 1.3,
            "时长 {t} 应为 δ/v={naive} 加少量斜坡"
        );
    }
}
