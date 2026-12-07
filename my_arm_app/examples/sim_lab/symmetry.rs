//! 阶段 21 · **重解 `T_b_p` 的视位对称性**（基准 + 6 视位）。
//!
//! ```text
//! 基准：相机垂直正视板心（eye = (0,0,300)，光轴沿 −z）
//! x±θ  ：球面偏移 eye = d·(±sinθ, 0, cosθ)，光轴仍指向板心
//! y±θ  ：球面偏移 eye = d·(0, ±sinθ, cosθ)，up 随倾角修正（世界 +Y 正交化）
//! z±θ  ：相机位置不动，绕自身光轴 roll ±θ
//! ```
//!
//! 误差 `e = T_b_p_视位 · T_b_p_基准⁻¹`（基座系），拆 6 分量。p 系 = 板几何系（原点板心），
//! 6 个视位可直接逐分量比，不存在 `normalize_board_frame` 换原点的问题。
//!
//! ## 判据：同号 / 反号
//!
//! 对称双位平均 `(e(+θ)+e(−θ))/2` 只能消掉**反号**的分量；**同号**的分量原样保留。
//! 所以本实验直接判每个分量两侧是同号还是反号，比"镜像残差"更贴近用途。
//!
//! 按镜像 `M_x = diag(−1,1,1)` / `M_y = diag(1,−1,1)`，旋转是赝矢量：
//!
//! ```text
//! x± 对称 ⇒ t = ( t_x,  t_y,  t_z) 两侧  (同, 同, 反)
//!            ω = ( ω_x,  ω_y,  ω_z) 两侧  (同, 反, 反)
//! y± 对称 ⇒ t = ( t_x,  t_y,  t_z) 两侧  (反, 同, 反)
//!            ω = ( ω_x,  ω_y,  ω_z) 两侧  (反, 同, 反)
//! ```
//!
//! 偏离上表的位置就是"性质不一致"的分量。
//!
//! ## 两处实现口径
//!
//! ① 初值用真值位姿：`solve_pnp_with_init(None)` 在本 example 下 >20s 不返回
//! （同批点传 `Some(真值)` 是 0.0ms），未解释；生产 `detect_and_solve` 走无初值入口，现场秒级。
//! ② **板是 12×9（120×90mm），x 与 y 方向长度不同**，这是"x 倾斜 vs y 倾斜"可能不等价的
//! 天然来源。所以同一份表跑两遍：当前板 12×9 + 正方形对照 12×12。

use crate::common::*;
use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::{pnp, Iso};
use nalgebra as na;
use std::path::Path;

const DIST: f64 = 300.0;
const TILT: f64 = 40.0;
const SEEDS: u64 = 256;

type E6 = [f64; 6];

fn err6(truth: &Iso, est: &Iso) -> E6 {
    let e = *est * truth.inverse();
    let t = e.translation.vector;
    let (axis, ang) = match e.rotation.axis_angle() {
        Some((a, a_ang)) => (a.into_inner(), a_ang),
        None => (na::Vector3::z(), 0.0),
    };
    [
        t.x,
        t.y,
        t.z,
        axis.x * ang / DEG,
        axis.y * ang / DEG,
        axis.z * ang / DEG,
    ]
}

fn norm_t(e: &E6) -> f64 {
    (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt()
}

fn norm_w(e: &E6) -> f64 {
    (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]).sqrt()
}

/// 逐种子分布诊断：判"平均值是不是被离群点（跳支）带偏"。
///
/// 单峰且中位数≈均值 → 正常平均；`min/max` 跨得很大而中位数靠近 0 → 有离群解，
/// 平均值是被拖出来的假象。
struct Diag {
    tz_min: f64,
    tz_med: f64,
    tz_max: f64,
    tz_mean: f64,
    tz_std: f64,
    rot_max: f64,
}

#[derive(Clone, Copy)]
struct View {
    ax: f64,
    ay: f64,
    roll: f64,
}

impl View {
    /// 相机位姿 `T_c_w`（`eye` 与返回的 Iso 都是**毫米**）。
    ///
    /// `up` 的取法对两种倾斜**同一规则**：世界 +Y 正交化到垂直于光轴。
    /// `x` 倾斜时光轴 y 分量为 0，正交化结果就是 (0,1,0)；`y` 倾斜时是 (0,cosθ,−sinθ)。
    fn tc(&self, d: f64) -> Iso {
        let (a, b, r) = (self.ax * DEG, self.ay * DEG, self.roll * DEG);
        let eye = na::Vector3::new(d * a.sin() * b.cos(), d * b.sin(), d * a.cos() * b.cos());
        let up0 = na::Vector3::new(0.0, b.cos(), -b.sin());
        let axis = na::Unit::new_normalize(-eye);
        let q = na::UnitQuaternion::from_axis_angle(&axis, r);
        let up = q * up0;
        truth_from_cam(&na::Vector3::zeros(), &eye, &up)
    }
}

/// 板黑格中心的居中坐标：`cols/rows` 是内角点数，黑格 `(cols+1)×(rows+1)`。
fn board_pts(cols: usize, rows: usize, sq: f64) -> Vec<(f64, f64)> {
    let (ni, nj) = (cols + 1, rows + 1);
    let (cx, cy) = (ni as f64 * sq / 2.0, nj as f64 * sq / 2.0);
    let mut v = Vec::new();
    for j in 0..nj {
        for i in 0..ni {
            if (i + j) % 2 != 0 {
                continue;
            }
            v.push(((i as f64 + 0.5) * sq - cx, (j as f64 + 0.5) * sq - cy));
        }
    }
    v
}

fn avg_iso(v: &[Iso]) -> Iso {
    let n = v.len() as f64;
    let t = v.iter().map(|x| x.translation.vector).sum::<na::Vector3<f64>>() / n;
    let q0 = v[0].rotation;
    let mut acc = na::Quaternion::new(0.0, 0.0, 0.0, 0.0);
    for x in v {
        let q = x.rotation;
        let s = if q.dot(&q0) < 0.0 { -1.0 } else { 1.0 };
        let qq = q.quaternion();
        acc += na::Quaternion::new(qq.w, qq.i, qq.j, qq.k) * s;
    }
    Iso::from_parts(
        na::Translation3::from(t),
        na::UnitQuaternion::from_quaternion(acc.normalize()),
    )
}

/// 单视位：`SEEDS` 次不同种子，返回平均 `T_b_p`（p 系 = 板几何系）。
fn measure(
    view: &View,
    intr: &config::CameraIntrinsics,
    pts: &[(f64, f64)],
    base_seed: u64,
    sigma_px: f64,
) -> Result<(Iso, Diag)> {
    let tc = view.tc(DIST);
    let mut ests = Vec::with_capacity(SEEDS as usize);
    let mut tzs = Vec::with_capacity(SEEDS as usize);
    let mut rots = Vec::with_capacity(SEEDS as usize);
    for k in 0..SEEDS {
        // 种子必须**彼此无关**：只用 `base + k` 时相邻种子的第一个输出只差一个常量偏移，
        // 序列高度相关，平均不掉。
        let mut rnd = Rnd(base_seed.wrapping_mul(6364136223846793005) ^ (k.wrapping_mul(1000003)));
        let mut bp = Vec::new();
        for &(x, y) in pts {
            let p = pnp::project(&tc, &[x, y, 0.0], intr)
                .ok_or_else(|| anyhow::anyhow!("点 ({x},{y}) 投影失败"))?;
            // `noise_uv` 一次 Box-Muller 产出相互独立的 (nx, ny)：此前"双独立流"的
            // 目的（避免 u/v 噪声同向相关出对角偏置）由 cos/sin 共轭对保证。
            let (nu, nv) = rnd.noise_uv(sigma_px);
            let u = p[0] + nu;
            let v = p[1] + nv;
            bp.push(BoardPoint {
                u,
                v,
                x_mm: x,
                y_mm: y,
            });
        }
        let (est, _) = pnp::solve_pnp_with_init(&bp, intr, 0.0, Some(&tc))?;
        let tbp = tc.inverse() * est;
        tzs.push(tbp.translation.vector.z);
        rots.push(norm_w(&err6(&Iso::identity(), &tbp)));
        ests.push(tbp);
    }
    let n = tzs.len();
    let mut tz_sorted = tzs.clone();
    tz_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = tzs.iter().sum::<f64>() / n as f64;
    let var = tzs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    rots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok((
        avg_iso(&ests),
        Diag {
            tz_min: tz_sorted[0],
            tz_med: tz_sorted[n / 2],
            tz_max: tz_sorted[n - 1],
            tz_mean: mean,
            tz_std: var.sqrt(),
            rot_max: rots[n - 1],
        },
    ))
}

fn row(v: &str, e: &E6) -> String {
    format!(
        "| {v} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:+.3} | {:.3} |\n",
        e[0],
        e[1],
        e[2],
        e[3],
        e[4],
        e[5],
        norm_t(e)
    )
}

fn run_views(
    intr: &config::CameraIntrinsics,
    pts: &[(f64, f64)],
    label: &str,
    sigma_px: f64,
) -> Result<String> {
    let mut o = String::new();
    o.push_str(&format!(
        "#### {label}（{TILT:.0}°；σ={sigma_px}px × {SEEDS} 种子；误差相对基准）\n\n"
    ));
    o.push_str("| 视位 | t_x mm | t_y mm | t_z mm | ω_x ° | ω_y ° | ω_z ° | \\|t\\| |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");

    let (base, base_diag) = measure(
        &View { ax: 0.0, ay: 0.0, roll: 0.0 },
        intr,
        pts,
        1000,
        sigma_px,
    )?;
    o.push_str(&row("基准（正对）", &[0.0; 6]));

    let views = [
        ("x +θ", View { ax: TILT, ay: 0.0, roll: 0.0 }),
        ("x −θ", View { ax: -TILT, ay: 0.0, roll: 0.0 }),
        ("y +θ", View { ax: 0.0, ay: TILT, roll: 0.0 }),
        ("y −θ", View { ax: 0.0, ay: -TILT, roll: 0.0 }),
        ("z +θ（roll）", View { ax: 0.0, ay: 0.0, roll: TILT }),
        ("z −θ（roll）", View { ax: 0.0, ay: 0.0, roll: -TILT }),
    ];
    let mut got: Vec<E6> = Vec::new();
    let mut diags: Vec<(&str, Diag)> = vec![("基准", base_diag)];
    for (i, (name, v)) in views.iter().enumerate() {
        let (tbp, d) = measure(v, intr, pts, 2000 + 100 * i as u64, sigma_px)?;
        let e = err6(&base, &tbp);
        o.push_str(&row(name, &e));
        got.push(e);
        diags.push((name, d));
    }
    o.push('\n');

    // 逐种子分布：判"平均值是不是被离群解带偏"
    o.push_str("逐种子分布（`t_z` 取 256 个种子的分位，`rot max` 是相对真值的最大旋转角）：\n\n");
    o.push_str("| 视位 | t_z min | t_z 中位 | t_z max | t_z std | rot max° |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- |\n");
    for (name, d) in &diags {
        o.push_str(&format!(
            "| {name} | {:+.3} | {:+.3} | {:+.3} | {:.3} | {:.3} |\n",
            d.tz_min, d.tz_med, d.tz_max, d.tz_std, d.rot_max
        ));
    }
    o.push('\n');
    o.push_str("> 单峰且中位≈均值 → 正常平均；min/max 跨大而中位靠近 0 → 有离群解被平均拖偏。\n\n");

    o.push_str("| 对照 | t_x | t_y | t_z | ω_x | ω_y | ω_z | 平均后 \\|t\\| | 单侧 \\|t\\| | 削减 | 镜像残差 t / ω |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for (label2, pi, ni, flip) in [
        ("x ±θ", 0usize, 1usize, 0usize),
        ("y ±θ", 2, 3, 1),
    ] {
        let p = got[pi];
        let n = got[ni];
        let flag = |i: usize| -> &'static str {
            if p[i].abs() < 1e-9 || n[i].abs() < 1e-9 {
                "·"
            } else if (p[i] > 0.0) == (n[i] > 0.0) {
                "同"
            } else {
                "反"
            }
        };
        let avg: E6 = std::array::from_fn(|i| (p[i] + n[i]) / 2.0);
        let single = norm_t(&p).max(norm_t(&n));
        let cut = 100.0 * (1.0 - norm_t(&avg) / single.max(1e-9));
        // 严格镜像残差：t(−) 应等于 M·t(+)，ω(−) 应等于 −M·ω(+)
        let mut m = [1.0f64; 3];
        m[flip] = -1.0;
        let rt = (0..3)
            .map(|i| (p[i] - n[i] * m[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let rw = (0..3)
            .map(|i| (p[3 + i] + n[3 + i] * m[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        o.push_str(&format!(
            "| {label2} | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.0}% | {rt:.3}mm / {rw:.3}° |\n",
            flag(0),
            flag(1),
            flag(2),
            flag(3),
            flag(4),
            flag(5),
            norm_t(&avg),
            single,
            cut
        ));
    }
    // z± 没有镜像关系（是绕光轴的两个 roll），只给"两侧是否等量反向"
    {
        let p = got[4];
        let n = got[5];
        let avg: E6 = std::array::from_fn(|i| (p[i] + n[i]) / 2.0);
        let single = norm_t(&p).max(norm_t(&n));
        let cut = 100.0 * (1.0 - norm_t(&avg) / single.max(1e-9));
        let flag = |i: usize| -> &'static str {
            if p[i].abs() < 1e-9 || n[i].abs() < 1e-9 {
                "·"
            } else if (p[i] > 0.0) == (n[i] > 0.0) {
                "同"
            } else {
                "反"
            }
        };
        o.push_str(&format!(
            "| z ±θ | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.0}% | — |\n",
            flag(0),
            flag(1),
            flag(2),
            flag(3),
            flag(4),
            flag(5),
            norm_t(&avg),
            single,
            cut
        ));
    }
    o.push('\n');
    o.push_str("> 「同」= 两侧同号（平均保留）；「反」= 两侧反号（平均可抵消）。\n");
    o.push_str("> 严格对称判据：`t(−) = M·t(+)`、`ω(−) = −M·ω(+)`，残差列给出偏差量。\n");
    o.push_str("> 理论期望（x±，`M_x = diag(−1,1,1)`）：t 的 x 反号、y/z 同号；ω 的 x 同号、y/z 反号。\n");
    o.push_str("> 理论期望（y±，`M_y = diag(1,−1,1)`）：t 的 y 反号、x/z 同号；ω 的 y 同号、x/z 反号。\n\n");
    Ok(o)
}

/// 噪声扫描：误差随 σ 怎么长——线性 / 二次 / 不增长，三者指向完全不同的机制。
fn sigma_sweep(intr: &config::CameraIntrinsics, pts: &[(f64, f64)]) -> Result<String> {
    let mut o = String::new();
    o.push_str("#### 噪声扫描：误差随 σ 怎么长\n\n");
    o.push_str("| σ px | 视位 | t_z 中位 | t_z 均值 | t_z std | rot max° |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- |\n");
    let vs = [
        ("x +θ", View { ax: TILT, ay: 0.0, roll: 0.0 }),
        ("x −θ", View { ax: -TILT, ay: 0.0, roll: 0.0 }),
    ];
    for (si, sigma) in [0.0f64, 0.1, 0.3, 1.0].iter().enumerate() {
        for (vi, (name, v)) in vs.iter().enumerate() {
            let (_, d) = measure(v, intr, pts, 5000 + (si * 100 + vi) as u64, *sigma)?;
            o.push_str(&format!(
                "| {sigma} | {name} | {:+.3} | {:+.3} | {:.3} | {:.3} |\n",
                d.tz_med, d.tz_mean, d.tz_std, d.rot_max
            ));
        }
    }
    o.push('\n');
    o.push_str("> 判据：`t_z` 中位随 σ **线性**（0.1/0.3/1.0 → 1:3:10）→ 确定性偏置被噪声调制；\n");
    o.push_str("> **二次**（1:9:100）→ Jensen 非线性偏置；**不增长** → 固定数值项。\n\n");
    Ok(o)
}

pub fn symmetry(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let (cols, rows_n, sq) = (
        cfg.vision.target.cols as usize,
        cfg.vision.target.rows as usize,
        cfg.vision.target.square_mm,
    );

    let mut o = String::new();
    o.push_str("#### 设计\n\n```text\n");
    o.push_str("基准 = 相机垂直正视板心（eye = (0,0,300)，光轴沿 −z）\n");
    o.push_str("x±θ  = 球面偏移 eye = 300·(±sinθ, 0, cosθ)，光轴仍指向板心\n");
    o.push_str("y±θ  = 球面偏移 eye = 300·(0, ±sinθ, cosθ)，up 随倾角修正\n");
    o.push_str("z±θ  = 相机位置不动，绕自身光轴 roll ±θ\n");
    o.push_str("误差  e = T_b_p_视位 · T_b_p_基准⁻¹（基座系）；p 系 = 板几何系（原点板心）\n");
    o.push_str("```\n\n");
    o.push_str(&format!(
        "> θ = {TILT:.0}°；每格 {SEEDS} 个独立种子平均（各视位不同种子段）。\n\n"
    ));

    // 第 0 组：**无噪声**。若这里 `t` 仍不为 0，说明是几何构造/数值的问题，不是噪声。
    o.push_str(&run_views(
        &intr,
        &board_pts(cols, rows_n, sq),
        "【诊断】当前板 12×9 · 理想无噪声（σ=0）",
        0.0,
    )?);

    // 噪声扫描：判"线性 / 二次 / 不增长"
    o.push_str(&sigma_sweep(&intr, &board_pts(cols, rows_n, sq))?);

    // 当前板 12×9 与正方形对照 12×12：判"x 倾斜 vs y 倾斜"的差异是否来自板的长宽比
    o.push_str(&run_views(
        &intr,
        &board_pts(cols, rows_n, sq),
        "当前板 12×9（120×90mm）",
        0.1,
    )?);
    o.push_str(&run_views(
        &intr,
        &board_pts(cols, cols, sq),
        "正方形对照 12×12（120×120mm）",
        0.1,
    )?);

    // 第三组：正方形板 + 零畸变 + 主点严格在图像中心。
    // 若 ω_x 的偏置在这里消失/翻转，说明它来自内参/畸变，而不是几何本身。
    let mut intr_fix = intr.clone();
    intr_fix.k1 = 0.0;
    intr_fix.k2 = 0.0;
    intr_fix.k3 = 0.0;
    intr_fix.p1 = 0.0;
    intr_fix.p2 = 0.0;
    intr_fix.cx = BW as f64 / 2.0;
    intr_fix.cy = BH as f64 / 2.0;
    o.push_str(&run_views(
        &intr_fix,
        &board_pts(cols, cols, sq),
        "正方形 12×12 + 零畸变 + 主点居中（诊断用，非现场内参）",
        0.1,
    )?);
    Ok(o)
}

pub fn symmetry_geom(out: &Path) -> Result<String> {
    symmetry(out)
}
