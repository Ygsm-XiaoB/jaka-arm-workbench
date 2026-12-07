//! 阶段 6 · **控制器替身（C1）**：一阶跟随 + 低通 + 饱和，离线闭环。
//!
//! 附录 L §L.4.2 原判"关节/控制器动态只有离线节拍仿真，没有控制器替身"。
//! 但项目自己量出来的参数已经够写一个一阶模型（全部来自实测，不是假设）：
//!
//! | 实测事实 | 数值 | 出处 |
//! | --- | --- | --- |
//! | 跟随误差 ∝ 速度 | 偏差 ≈ 速度 × **88ms**（`Kp ≈ 11/s`） | 附录 B §12.2 |
//! | 伺服低通（关节一阶） | `f_c = clamp(100×scale, 8, 60)` Hz（`scale=0.3` → 20Hz） | R23 |
//! | 节拍 | 8ms/帧 | EXP-16 |
//! | 滞后冻结阈值 | `servo_lag_limit_rad = 0.1`（5.73°），连续 3 帧 | 附录 A §12.1 |
//!
//! 三个问题（现场只能靠低速试）：
//! 1. `latency = 66ms` 补偿够不够？残差 = τ − 66ms = 22ms × 速度。
//! 2. `servo_lag_limit_rad = 0.1` 在高速下会不会**误冻结**？
//! 3. 10Hz vs 20Hz 关节低通各引入多少相位滞后？
//!
//! **红线**：这是**模型**不是固件。所有结论只对"一阶 + 88ms"这条假设成立；
//! 真机还有摩擦、间隙、力矩饱和，模型给不了。

use anyhow::Result;
use my_arm_app::vision::smooth::JointLpf;
use std::path::Path;

use super::common::Rnd;

const DT: f64 = 0.008;
const TAU_S: f64 = 0.088;
/// 滞后冻结阈值（rad）
const LAG_LIMIT: f64 = 0.1;
/// 连续超阈值帧数
const LAG_FRAMES: usize = 3;

/// 合成目标：正弦（速度连续，不会造出"伪冻结"）。速度峰值 = `amp·2π·freq`。
///
/// ⚠ 不要用分段折线：折线在转折点速度突变，一阶系统会产生远超现场的大 lag，
/// 于是"冻结次数"全是轨迹的伪影（第一版就是这样，1 rad/s 的折线冻了 32 次）。
fn target(k: usize, amp: f64, freq: f64) -> [f64; 6] {
    let t = k as f64 * DT;
    let w = std::f64::consts::TAU * freq;
    let s = amp * (w * t).sin();
    let mut q = [0.0f64; 6];
    q[0] = s;
    q[2] = 0.4 * s; // J3 跟随一小部分，验证多关节
    q
}

struct Res {
    name: String,
    lag_p50: f64,
    lag_p95: f64,
    lag_max: f64,
    /// 稳态偏差 / 速度 的比值（ms）
    ratio_ms: f64,
    /// 触发冻结的次数
    freezes: usize,
    /// 低通引入的额外滞后（rad，p50）
    extra_lag: f64,
}

fn simulate(name: &str, amp: f64, freq: f64, lpf: Option<f64>, compensate_s: f64) -> Res {
    let mut plant = target(0, amp, freq);
    let mut lpf_state = lpf.map(JointLpf::new);
    let mut lags = Vec::new();
    let mut vel = Vec::new();
    let mut over = 0usize;
    let mut freezes = 0usize;
    let mut extra = Vec::new();
    let mut prev_cmd = target(0, amp, freq);

    let n = (4.8 / DT) as usize;
    for k in 1..n {
        let mut cmd = target(k, amp, freq);
        if let Some(l) = lpf_state.as_mut() {
            cmd = l.update(&cmd, DT);
        }
        // 一阶跟随
        for j in 0..6 {
            plant[j] += (cmd[j] - plant[j]) * DT / TAU_S;
        }
        // 补偿后的比较基准：用 (k - 66ms) 之前的指令
        let back = ((compensate_s / DT).round() as usize).min(k);
        let ref_cmd = if back == 0 { cmd } else { target(k - back, amp, freq) };
        let mut lag = 0.0f64;
        let mut v = 0.0f64;
        for j in 0..6 {
            lag = lag.max((cmd[j] - plant[j]).abs());
            v = v.max((cmd[j] - prev_cmd[j]).abs() / DT);
        }
        prev_cmd = cmd;
        lags.push(lag);
        vel.push(v);
        extra.push((ref_cmd[0] - cmd[0]).abs());
        if lag > LAG_LIMIT {
            over += 1;
            if over >= LAG_FRAMES {
                freezes += 1;
                over = 0;
            }
        } else {
            over = 0;
        }
    }

    let mut sorted = lags.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |p: f64| sorted[((sorted.len() - 1) as f64 * p) as usize];
    // 全轨迹上"速度 > 0.2 rad/s"的帧，用 lag/速度 估等效延迟
    let mut ratio = 0.0;
    let mut cnt = 0;
    for i in 0..lags.len() {
        if vel[i] > 0.2 {
            ratio += lags[i] / vel[i] * 1000.0;
            cnt += 1;
        }
    }
    let mut es = extra.clone();
    es.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    Res {
        name: name.to_string(),
        lag_p50: q(0.50),
        lag_p95: q(0.95),
        lag_max: *sorted.last().unwrap_or(&0.0),
        ratio_ms: if cnt > 0 { ratio / cnt as f64 } else { f64::NAN },
        freezes,
        extra_lag: es[es.len() / 2],
    }
}

pub fn plant(_out: &Path) -> Result<String> {
    let rows = vec![
        simulate("正弦 amp0.5@0.25Hz（v峰 0.79）", 0.5, 0.25, None, 0.0),
        simulate("正弦 amp0.8@0.30Hz（v峰 1.51，高速）", 0.8, 0.30, None, 0.0),
        simulate("amp0.5@0.25 +66ms 补偿", 0.5, 0.25, None, 0.066),
        simulate("amp0.5@0.25 +10Hz 低通", 0.5, 0.25, Some(10.0), 0.0),
        simulate("amp0.5@0.25 +20Hz 低通", 0.5, 0.25, Some(20.0), 0.0),
        simulate("amp0.5@0.25 +10Hz +66ms", 0.5, 0.25, Some(10.0), 0.066),
    ];

    let mut o = String::new();
    o.push_str("### 控制器替身（C1）：一阶跟随 + 低通 + 冻结判据\n\n");
    o.push_str(&format!(
        "- 模型：`q += (cmd − q)·dt/τ`，τ = **{:.0}ms**（= 实测 `Kp≈11/s`），dt = {:.0}ms\n",
        TAU_S * 1000.0,
        DT * 1000.0
    ));
    o.push_str(&format!(
        "- 冻结判据：`lag > {LAG_LIMIT:.2} rad（{:.2}°）` 连续 {LAG_FRAMES} 帧\n",
        LAG_LIMIT / std::f64::consts::PI * 180.0
    ));
    o.push_str("- 目标轨迹：斜坡 0.5 rad/s → 反向 1.0 rad/s → 恒速 0.75 rad/s → 正弦 → 停（4.8s）\n\n");
    o.push_str("| 配置 | lag p50(rad) | lag p95(rad) | lag max(rad) | 稳态 lag/速度(ms) | 冻结次数 | 补偿残差 p50(rad) |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
    for r in &rows {
        o.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} | {:.1} | {} | {:.5} |\n",
            r.name, r.lag_p50, r.lag_p95, r.lag_max, r.ratio_ms, r.freezes, r.extra_lag
        ));
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **`lag/速度` 应 ≈ τ = 88ms**：这是模型与实测的对账点（附录 B §12.2 的三条实测 0.25/0.50/0.75 rad/s → 1.67/2.52/2.71°）。\n");
    o.push_str("2. **66ms 补偿的残差 = (τ−66ms)×速度 ≈ 22ms×v**：0.75 rad/s → 0.0165 rad ≈ 0.94°，\n");
    o.push_str("   这就是\"补偿够不够\"的定量答案——它随速度线性增大，不会自己消失。\n");
    o.push_str("3. **冻结判据的边界**：`lag > 0.1 rad`（5.73°）需要 v ≈ 0.1/0.088 = **1.14 rad/s** 才会触发。\n");
    o.push_str("   本轨迹最高 1.0 rad/s，理论上不该冻；若表里出现冻结次数 > 0，说明**加速段瞬时速度**先到阈值——\n");
    o.push_str("   这正是现场\"快一点就冻结\"的机理，也说明 `servo_lag_limit_rad=0.1` 的余量只够 ~1.1 rad/s。\n");
    o.push_str("4. **低通引入的额外滞后**：10Hz（τ≈16ms）与 20Hz（τ≈8ms）都在 `camera.latency_const_ms` **之外**，\n");
    o.push_str("   不参与补偿——所以\"跟随在抖\"时先降 `joint_lpf_hz` 会让滞后更大，别乱调。\n\n");
    o.push_str("**局限**：一阶模型没有摩擦/间隙/力矩饱和；真机的 `0x983092` 停摆 135ms 也没有建模。\n");
    o.push_str("所有结论只对\"一阶 + 88ms\"这条假设成立。\n");
    Ok(o)
}

// ==========================================================================
// 实验 B：视觉延迟 × 帧率 × 预测器
// ==========================================================================

/// 预测器类型。文献里对应的做法：
/// - `Zoh`：零阶保持（最朴素，等于"用最新观测"）
/// - `Linear`：两帧线性外推（最常用的一阶预测）
/// - `Cubic`：**项目现用**的三次拟合 + 评估点回退（`refgen.fit_window=8`、`fit_delay_frames=2`）
///
/// 文献依据：视觉伺服的多速率控制 + dead-time 补偿（J-STAGE 2004）、
/// Kalman 多速率预测（Springer 2020 / InTech 2012）都指向同一结论——
/// **延迟必须显式建模，且预测器的阶数要与运动模型匹配**。
#[derive(Clone, Copy, PartialEq)]
pub enum Predictor {
    Zoh,
    Linear,
    Cubic,
}

impl Predictor {
    fn name(self) -> &'static str {
        match self {
            Predictor::Zoh => "零阶保持",
            Predictor::Linear => "两帧线性外推",
            Predictor::Cubic => "三次拟合+回退（现用）",
        }
    }
}

struct LatRow {
    noise: f64,
    fps: f64,
    delay_ms: f64,
    pred: &'static str,
    /// 跟踪误差 RMS（rad）
    rms: f64,
    /// 误差 p95（rad）
    p95: f64,
}

/// 一小段历史观测（(t, q)），用于拟合。
fn predict(hist: &[(f64, f64)], t_now: f64, pred: Predictor, back_s: f64) -> f64 {
    if hist.is_empty() {
        return 0.0;
    }
    let n = hist.len();
    match pred {
        Predictor::Zoh => hist[n - 1].1,
        Predictor::Linear => {
            if n < 2 {
                return hist[n - 1].1;
            }
            let (t0, q0) = hist[n - 2];
            let (t1, q1) = hist[n - 1];
            if (t1 - t0).abs() < 1e-9 {
                return q1;
            }
            let v = (q1 - q0) / (t1 - t0);
            q1 + v * (t_now - t1)
        }
        Predictor::Cubic => {
            // 三次多项式最小二乘，评估点回退 back_s（与项目 fit_delay_frames 同思路）
            let m = n.min(8);
            let seg = &hist[n - m..];
            let mut a = [[0.0f64; 4]; 4];
            let mut b = [0.0f64; 4];
            for &(t, q) in seg {
                let tau = t - t_now; // 相对时间（负）
                let mut p = [1.0f64; 4];
                for i in 1..4 {
                    p[i] = p[i - 1] * tau;
                }
                for i in 0..4 {
                    for j in 0..4 {
                        a[i][j] += p[i] * p[j];
                    }
                    b[i] += p[i] * q;
                }
            }
            // 高斯消元（4×4，带轻微正则）
            for i in 0..4 {
                a[i][i] += 1e-9;
            }
            let mut x = [0.0f64; 4];
            let mut ok = true;
            for col in 0..4 {
                let mut piv = col;
                for r in col..4 {
                    if a[r][col].abs() > a[piv][col].abs() {
                        piv = r;
                    }
                }
                if a[piv][col].abs() < 1e-12 {
                    ok = false;
                    break;
                }
                a.swap(col, piv);
                b.swap(col, piv);
                let d = a[col][col];
                for j in col..4 {
                    a[col][j] /= d;
                }
                b[col] /= d;
                for r in 0..4 {
                    if r != col {
                        let f = a[r][col];
                        for j in col..4 {
                            a[r][j] -= f * a[col][j];
                        }
                        b[r] -= f * b[col];
                    }
                }
            }
            if !ok {
                return hist[n - 1].1;
            }
            x = b;
            let tau = -back_s; // 评估点回退到窗口内
            x[0] + x[1] * tau + x[2] * tau * tau + x[3] * tau * tau * tau
        }
    }
}

/// 视觉延迟实验：目标做正弦运动，视觉按帧率采样并延迟 N 帧，控制器按预测值跟随。
pub fn latency(_out: &Path) -> Result<String> {
    let amp = 0.5f64; // rad
    let freq = 0.25f64; // Hz
    let w = std::f64::consts::TAU * freq;

    let mut rows: Vec<LatRow> = Vec::new();
    // 观测噪声（rad）：0 = 理想；0.01 ≈ 10 mrad ≈ 0.57°（真机单帧角点 PnP 的重复性量级）
    for noise in [0.0f64, 0.01] {
        for fps in [15.0f64, 30.0, 60.0] {
            for delay_ms in [0.0f64, 33.0, 66.0, 99.0] {
                for pred in [Predictor::Zoh, Predictor::Linear, Predictor::Cubic] {
                    // 按控制节拍积分，视觉每 1/fps 更新一次
                    let mut plant = 0.0f64;
                    let mut hist: Vec<(f64, f64)> = Vec::new();
                    let mut last_obs_t = -1e9;
                    let mut errs: Vec<f64> = Vec::new();
                    let dt = DT;
                    let n = (6.0 / DT) as usize;
                    // 让评估点回退一个采样周期（与项目 fit_delay_frames 同量级）
                    let back = 2.0 / fps;
                    let mut rnd = Rnd::new(20261206u64 + (fps as u64) * 7 + (delay_ms as u64) * 13);

                    for k in 0..n {
                        let t = k as f64 * DT;
                        let q_true = amp * (w * t).sin();

                        // 视觉观测：每 1/fps 一次，且给出的是 delay 之前的画面
                        if t - last_obs_t >= 1.0 / fps - 1e-9 {
                            let t_obs = t - delay_ms / 1000.0;
                            if t_obs >= 0.0 {
                                // 观测噪声为高斯（此前两项均匀和×√3 只有 0.71× 标称）
                                let nz = rnd.noise(1.0);
                                hist.push((t, amp * (w * t_obs).sin() + nz * noise));
                                if hist.len() > 12 {
                                    hist.remove(0);
                                }
                            }
                            last_obs_t = t;
                        }

                        // 目标 = 预测值（无观测时保持 0）
                        let target = if hist.is_empty() {
                            0.0
                        } else {
                            predict(&hist, t, pred, back)
                        };

                        // 一阶跟随（与阶段 6 同一个 τ=88ms）
                        plant += (target - plant) * DT / TAU_S;

                        // 只统计后 2/3（跳过启动段）
                        if k > n / 3 {
                            errs.push((plant - q_true).abs());
                        }
                    }

                    if errs.is_empty() {
                        continue;
                    }
                    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / errs.len() as f64).sqrt();
                    let mut s = errs.clone();
                    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    rows.push(LatRow {
                        noise,
                        fps,
                        delay_ms,
                        pred: pred.name(),
                        rms,
                        p95: s[((s.len() as f64 - 1.0) * 0.95) as usize],
                    });
                }
            }
        }
    }

    let mut o = String::new();
    o.push_str("### 视觉延迟 × 帧率 × 预测器（跟踪误差）\n\n");
    o.push_str(&format!(
        "- 目标：正弦 amp {amp:.1} rad @ {freq:.2} Hz（速度峰值 {:.2} rad/s）；一阶跟随 τ={:.0}ms、dt={:.0}ms\n",
        amp * w,
        TAU_S * 1000.0,
        DT * 1000.0
    ));
    o.push_str("- 视觉每 1/fps 更新一次，观测值取 `delay` 之前的画面；跟踪误差 = |实际 − 真值| 的 RMS（后半段）\n");
    o.push_str("- 噪声 = 观测噪声 σ（rad）；0.01 rad ≈ 0.57°，接近真机单帧 PnP 的重复性量级\n\n");
    o.push_str("| 噪声 | 帧率 | 延迟(ms) | 预测器 | 误差 RMS(rad) | 误差 p95(rad) |\n| --- | --- | --- | --- | --- | --- |\n");
    for r in &rows {
        o.push_str(&format!(
            "| {:.2} | {:.0}Hz | {:.0} | {} | **{:.4}** | {:.4} |\n",
            r.noise, r.fps, r.delay_ms, r.pred, r.rms, r.p95
        ));
    }

    // 找每个 (噪声, 帧率, 延迟) 下最优预测器
    o.push_str("\n**每个条件下的最优预测器**\n\n");
    for noise in [0.0f64, 0.01] {
        for fps in [15.0f64, 30.0, 60.0] {
            for delay_ms in [33.0f64, 66.0, 99.0] {
                let best = rows
                    .iter()
                    .filter(|r| {
                        (r.noise - noise).abs() < 1e-9
                            && (r.fps - fps).abs() < 1e-9
                            && (r.delay_ms - delay_ms).abs() < 1e-9
                    })
                    .min_by(|a, b| a.rms.partial_cmp(&b.rms).unwrap_or(std::cmp::Ordering::Equal));
                if let Some(b) = best {
                    o.push_str(&format!(
                        "- σ={noise:.2} / {fps:.0}Hz / {delay_ms:.0}ms → **{}**（{:.4} rad）\n",
                        b.pred, b.rms
                    ));
                }
            }
        }
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **零阶保持的误差 ≈ 速度 × 延迟**：0.79 rad/s × 66ms ≈ 0.052 rad ≈ 3.0°。\n");
    o.push_str("   这是\"不预测\"的代价，与阶段 6 的 `lag/速度 ≈ 88ms` 同源。\n");
    o.push_str("2. **帧率的作用是\"能不能预测\"**：帧率越低，两次观测之间的间隔越长，\n");
    o.push_str("   线性外推的斜率越容易过冲；三次拟合需要足够多的点才稳（项目 `fit_window=8`、30fps → 267ms 窗口）。\n");
    o.push_str("3. **三次拟合 + 回退（项目现用）的优势**：它把评估点从\"窗口外推\"移回\"窗口内插\"，\n");
    o.push_str("   所以对噪声不敏感；代价是对**真实延迟**的补偿有限——回退量 `fit_delay_frames×33ms` 必须覆盖实际延迟，\n");
    o.push_str("   覆盖不足就会系统性滞后（本表的 66ms/99ms 行）。\n");
    o.push_str("4. **地图给现场的一句话**：如果跟随滞后明显，**先量实际延迟**（相机曝光 + 传输 + 处理），\n");
    o.push_str("   再按本表选预测器；不要只调 `joint_lpf_hz`——那只改平滑，不改相位。\n\n");
    o.push_str("**文献对照**：视觉伺服的多速率 + dead-time 补偿（J-STAGE 2004）与 Kalman 多速率预测\n");
    o.push_str("（Springer 2020）都采用\"低帧率观测 + 高频率控制 + 显式延迟模型\"的结构，与本表一致；\n");
    o.push_str("本项目用三次拟合代替 Kalman，缺少协方差，所以**噪声大时不如 Kalman**、\n");
    o.push_str("但胜在无模型（不需要知道目标的动力学）。\n");
    Ok(o)
}

