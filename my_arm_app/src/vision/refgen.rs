//! 参考位姿生成（"用延迟换平滑"）。
//!
//! # 问题
//! PnP 单帧噪声 σ ≈ 0.3mm，帧间隔 33ms。如果每一帧都直接拿"最新观测"去算速度，
//! 速度噪声就是 σ/Δt ≈ 9mm/s——比目标真实速度还大。这不是滤波器能救的：
//! **低通会加延迟，而没有延迟估计，低通就是把噪声变成滞后误差**。
//!
//! # 解法：滚动三次拟合
//! 用 `[t−2, t−4]` 这几帧（跳过最近两帧，因为它们最可能还在被"未到齐的帧"污染）
//! 拟合一条三次曲线，在 `t−delay` 处取控制点。三点好处：
//!     1. 每帧只**更新曲线**，不重新设计控制器 —— 控制点之间的平滑来自多项式本身；
//!     2. 三次曲线能跟上匀加速目标（二次曲线跟不上，会留下常值滞后）；
//!     3. 拟合窗口是滚动更新的，延迟是**可配置的常数**，可以按实测补偿掉。
//! 内部把位姿转到"相对基准的 6 维增量"（平移 mm + 轴角 rad）再逐维拟合：
//! 直接对四元数拟合会有模长/符号问题，对旋转矩阵拟合没有意义。

use std::collections::VecDeque;
use std::time::Instant;
use anyhow::ensure;
use nalgebra as na;

use super::{Iso, iso_from_trans_rotvec, iso_to_trans_rotvec};

/// 滚动三次拟合器。
pub struct RefGen {
    /// 参与拟合的样本数（含两端），至少 4
    window: usize,
    /// 评估点相对最新样本回退的**帧数**（用延迟换平滑）
    delay_frames: usize,
    /// 相机实际帧间隔（由 `camera.fps` 折算）。
    ///
    /// 回退量必须是"帧数 × 真实帧间隔"：写死 33ms（=30fps）时，`fps` 配成 60 会让回退
    /// 只有一半、评估点落到窗口右端变成外推；配成 15 则回退过头，评估点跑到旧样本上。
    /// `FollowCore.latency` 直接由 `delay()` 叠加，所以这里错了整条延迟补偿都错。
    frame_dt: std::time::Duration,
    hist: VecDeque<(Instant, Iso)>,
}

/// 拟合质量（供日志与越限判断）。
#[derive(Debug, Clone, Copy, Default)]
pub struct FitQuality {
    pub resid_mm: f64,  // 拟合残差的最大值（mm）
    pub n: usize,       // 参与拟合的样本数
    pub span_s: f64,    // 拟合窗口的时间跨度（秒）
}

impl RefGen {
    pub fn new(window: usize, delay_frames: usize, frame_dt: std::time::Duration) -> Self {
        let window = window.clamp(4, 8);
        Self {
            window,
            delay_frames,
            frame_dt,
            hist: VecDeque::with_capacity(window + 1),
        }
    }

    /// 由 `vision.refgen` 配置 + 相机帧率构造。`fit_order` 目前只支持 3（三次）。
    ///
    /// `fps` 来自 `vision.camera.fps`：回退量按真实帧间隔折算，不再假设 30fps。
    pub fn from_config(
        cfg: &crate::config::VisionRefgenConfig,
        fps: u32,
    ) -> anyhow::Result<Self> {
        ensure!(
            cfg.poly_order == 3,
            "vision.refgen.poly_order 只支持 3（当前 {}）",
            cfg.poly_order
        );
        let frame_dt = std::time::Duration::from_secs_f64(1.0 / (fps.max(1) as f64));
        Ok(Self::new(cfg.fit_window, cfg.fit_delay_frames, frame_dt))
    }

    /// 评估点相对最新样本的回退量（"用延迟换平滑"）。
    ///
    /// `FollowCore` 把它叠加在 `camera.latency_const_ms` 上作为 `t_target` 的回退：
    /// 常数延迟把评估点从"窗口外推"移回"窗口内插"，抖动就不会被三次多项式外推放大。
    pub fn delay(&self) -> std::time::Duration {
        // `Duration * u32`：`fit_delay_frames` 实际只有个位数，饱和处理只是防御
        let frames = self.delay_frames.min(u32::MAX as usize) as u32;
        self.frame_dt.saturating_mul(frames)
    }

    pub fn push(&mut self, t: Instant, iso: Iso) {        // 时间必须单调：视觉线程可能因为重连回退，回退的样本直接丢
        if let Some((t_last, _)) = self.hist.back() {
            if t <= *t_last {
                return;
            }
        }
        self.hist.push_back((t, iso));
        while self.hist.len() > self.window {
            self.hist.pop_front();
        }
    }

    /// 当前应该在什么时候求值（最新样本时刻 − delay）。
    pub fn eval_time(&self) -> Option<Instant> {
        let (t_last, _) = self.hist.back()?;
        t_last.checked_sub(self.delay())
    }

    pub fn len(&self) -> usize {
        self.hist.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    pub fn latest(&self) -> Option<(Instant, Iso)> {
        self.hist.back().copied()
    }

    /// 在 `t_target` 处求控制点。样本不足返回 `None`（调用方按"没有参考"处理）。
    pub fn eval_at(&self, t_target: Instant) -> Option<(Iso, FitQuality)> {
        let n = self.hist.len();
        if n < 4 {
            return None;
        }
        let (t0, base) = *self.hist.front()?;
        let t_last = self.hist.back()?.0;
        let span = t_last.duration_since(t0).as_secs_f64();
        if span < 1e-6 {
            return None;
        }

        // 时间归一化到 [-1, 1]（数值条件更好）
        let norm = |t: Instant| -> f64 {
            let d = t.duration_since(t0).as_secs_f64();
            (d / span) * 2.0 - 1.0
        };

        // 构造 4 阶设计矩阵（三次）：[1, τ, τ², τ³]
        let mut ata = na::Matrix4::<f64>::zeros();
        let mut samples: Vec<([f64; 6], f64)> = Vec::with_capacity(n);
        for (t, iso) in self.hist.iter() {
            let tau = norm(*t);
            let delta = super::relative(&base, iso);
            let (tr, rv) = iso_to_trans_rotvec(&delta);
            let v = [tr[0], tr[1], tr[2], rv[0], rv[1], rv[2]];
            let row = [1.0, tau, tau * tau, tau * tau * tau];
            for i in 0..4 {
                for j in 0..4 {
                    ata[(i, j)] += row[i] * row[j];
                }
            }
            samples.push((v, tau));
        }
        let ata_inv = ata.try_inverse()?;

        // 评估点必须落在窗口内：`n=4` 时窗口跨度只有 3 帧（约 99ms），而 `latency`
        // 可能是 `latency_const + 66ms`，进跟随的头几帧 `t_target` 会早于窗口最左端。
        // 不钳制就变成三次多项式**外推**，噪声被放大 3~8 倍（正是"用延迟换平滑"要避免的）。
        let tau_t = norm(t_target).clamp(-1.0, 1.0);
        let eval = [1.0, tau_t, tau_t * tau_t, tau_t * tau_t * tau_t];

        let mut coeff = [0.0f64; 4];
        let mut out = [0.0f64; 6];
        let mut max_res = 0.0f64;
        for d in 0..6 {
            // 正规方程右手边
            let mut aty = na::Vector4::<f64>::zeros();
            for (v, tau) in samples.iter() {
                let row = [1.0, *tau, tau * tau, tau * tau * tau];
                for i in 0..4 {
                    aty[i] += row[i] * v[d];
                }
            }
            let c = ata_inv * aty;
            for i in 0..4 {
                coeff[i] = c[i];
            }
            let val = eval[0] * coeff[0] + eval[1] * coeff[1] + eval[2] * coeff[2] + eval[3] * coeff[3];
            out[d] = val;
            // 残差：只看平移分量
            if d < 3 {
                for (v, tau) in samples.iter() {
                    let pred = coeff[0] + coeff[1] * tau + coeff[2] * tau * tau + coeff[3] * tau * tau * tau;
                    max_res = max_res.max((pred - v[d]).abs());
                }
            }
        }

        let delta = iso_from_trans_rotvec(
            [out[0], out[1], out[2]],
            [out[3], out[4], out[5]],
        );
        let iso = base * delta;
        Some((
            iso,
            FitQuality {
                resid_mm: max_res,
                n,
                span_s: span,
            },
        ))
    }

    /// 最新样本的"外推速度"（mm/s，用于缓冲枯竭时的末速度外推）。
    pub fn last_velocity(&self) -> Option<na::Vector3<f64>> {
        let n = self.hist.len();
        if n < 2 {
            return None;
        }
        let (t1, p1) = self.hist[n - 1];
        let (t0, p0) = self.hist[n - 2];
        let dt = t1.duration_since(t0).as_secs_f64();
        if dt < 1e-9 {
            return None;
        }
        Some((p1.translation.vector - p0.translation.vector) / dt)
    }

    pub fn clear(&mut self) {
        self.hist.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn mk(t: f64) -> Iso {
        Iso::from_parts(
            na::Translation3::from(na::Vector3::new(100.0 + 50.0 * t, 20.0, 300.0)),
            na::UnitQuaternion::identity(),
        )
    }

    #[test]
    fn fit_follows_linear_motion() {
        let mut g = RefGen::new(4, 2, Duration::from_millis(33));
        let t0 = Instant::now();
        for k in 0..6 {
            // 每帧 33ms，横向 50mm/s
            let t = 0.033 * k as f64;
            g.push(t0 + Duration::from_secs_f64(t), mk(t));
        }
        let target = t0 + Duration::from_secs_f64(0.033 * 4.0);
        let (iso, q) = g.eval_at(target).unwrap();
        // 应该在 50mm/s 的直线上
        let expect = 100.0 + 50.0 * 0.033 * 4.0;
        assert!(
            (iso.translation.vector.x - expect).abs() < 0.5,
            "拟合 x={} 期望 {expect}",
            iso.translation.vector.x
        );
        assert!(q.resid_mm < 0.5, "残差应很小，实际 {}", q.resid_mm);
    }
}
