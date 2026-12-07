//! 阶段 5 · **误差源的响应曲线与置信区间**（几何级、生产 PnP）。
//!
//! ## 为什么没给 Sobol 表
//!
//! 先试了 Saltelli/Sobol，但本模型对 `k_r`（径向确定性偏差）是**强非线性**的
//! （径向偏差在正对视位下几乎不产生角度，见阶段 3），`N=64` 的 Saltelli 估计
//! 给出 `S_i = 1.45 > 1`（数学上不可能）。所以改成两条更稳的做法：
//!
//! 1. **单因子响应曲线**：每个源单独从下限扫到上限（其余取中值），给 Δ角 随该源的走势；
//! 2. **双因子交互**：把最可疑的两对（内参×切向、径向×切向）各取四角，直接看"1+1 是否 > 2"。
//!
//! 再加上 **bootstrap 置信区间**：以前所有实验只报均值，`n=30` 时相关系数 `r=0.6`
//! 的 95% CI 约 ±0.28，很多"方向对"的结论统计上并不可分。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::{pnp, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::Rnd;

const SQ_MM: f64 = 10.0;
const DEG: f64 = std::f64::consts::PI / 180.0;
const DIST: f64 = 272.0;
const D: usize = 5;

/// 各源的下限/上限（现场量级）
const LO: [f64; D] = [0.05, -0.01, -2.0, 0.0, 0.0];
const HI: [f64; D] = [0.30, 0.01, 2.0, 2.0, 2.0];
const NAMES: [&str; D] = [
    "σ_px（像素噪声）",
    "内参比例残差",
    "主点偏移(px)",
    "径向确定性(px)",
    "切向确定性(px)",
];

fn board_points() -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    let (cols, rows) = (12usize, 9usize);
    for j in 0..rows {
        for i in 0..cols {
            if (i + j) % 2 != 0 {
                continue;
            }
            v.push((i as f64 * SQ_MM, j as f64 * SQ_MM));
        }
    }
    v
}

/// 模型：5 个参数 → Δ角（度）。**确定性**（同一输入同一输出）。
fn model(
    p: &[f64; D],
    intr: &config::CameraIntrinsics,
    board: &[(f64, f64)],
    dirs: &[(f64, f64)],
) -> f64 {
    let (sigma, kf, dcx, k_r, k_t) = (p[0], p[1], p[2], p[3], p[4]);
    let board_y = 9.0 * SQ_MM;

    let mut t = Iso::identity();
    t.translation.vector = na::Vector3::new(0.0, 0.0, DIST);

    let mut uv: Vec<[f64; 2]> = Vec::new();
    for &(x, y) in board {
        match pnp::project(&t, &[x, y, 0.0], intr) {
            Some(v) => uv.push(v),
            None => return f64::NAN,
        }
    }

    let rmax = {
        let mut m = 0.0f64;
        for v in &uv {
            let r = ((v[0] - intr.cx).powi(2) + (v[1] - intr.cy).powi(2)).sqrt();
            m = m.max(r);
        }
        m.max(1e-9)
    };
    for (i, v) in uv.iter_mut().enumerate() {
        let ru = v[0] - intr.cx;
        let rv = v[1] - intr.cy;
        let r = (ru * ru + rv * rv).sqrt().max(1e-9);
        let tn = r / rmax;
        let dr = k_r * tn * tn;
        let dt = k_t * tn;
        let (dx, dy) = dirs.get(i).copied().unwrap_or((0.0, 0.0));
        v[0] += dr * ru / r - dt * rv / r + sigma * dx;
        v[1] += dr * rv / r + dt * ru / r + sigma * dy;
    }

    let mut intr2 = intr.clone();
    intr2.fx *= 1.0 + kf;
    intr2.fy *= 1.0 + kf;
    intr2.cx += dcx;
    let bp: Vec<BoardPoint> = board
        .iter()
        .zip(&uv)
        .map(|(&(x, y), &[u, v])| BoardPoint {
            u,
            v,
            x_mm: x,
            y_mm: y,
        })
        .collect();
    let (est, _) = match pnp::solve_pnp_front_facing(&bp, &intr2, 0.0, board_y) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };

    let bp0: Vec<BoardPoint> = board
        .iter()
        .map(|&(x, y)| {
            let v = pnp::project(&t, &[x, y, 0.0], intr).unwrap_or([0.0, 0.0]);
            BoardPoint {
                u: v[0],
                v: v[1],
                x_mm: x,
                y_mm: y,
            }
        })
        .collect();
    let (est0, _) = match pnp::solve_pnp_front_facing(&bp0, intr, 0.0, board_y) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };

    let d = est0.inverse() * est;
    let tr = d.rotation.to_rotation_matrix().into_inner().trace();
    (((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos() / DEG
}

fn fixed_dirs(n: usize, seed: u64) -> Vec<(f64, f64)> {
    let mut r = Rnd::new(seed);
    (0..n)
        .map(|_| {
            let a = r.unit() * std::f64::consts::TAU;
            (a.cos(), a.sin())
        })
        .collect()
}

pub fn stats(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let board = board_points();
    let dirs = fixed_dirs(board.len(), 777);
    let f = |p: &[f64; D]| model(p, &intr, &board, &dirs);

    let mid = [0.15, 0.0, 0.0, 0.5, 0.5];

    let mut o = String::new();
    o.push_str("### 误差源响应曲线与置信区间（几何级、生产 PnP）\n\n");
    o.push_str(&format!(
        "- 板 54 点 @ {DIST:.0}mm 正对；基准（全中值）Δ角 = **{:.4}°**\n",
        f(&mid)
    ));
    o.push_str("- 每个源单独扫 5 档，其余固定中值\n\n");

    // 单因子响应
    o.push_str("| 误差源 | 下限 | ↗ | 中值 | ↗ | 上限 | 极差(°) |\n| --- | --- | --- | --- | --- | --- | --- |\n");
    for j in 0..D {
        let mut vals = Vec::new();
        for k in 0..5 {
            let mut p = mid;
            p[j] = LO[j] + (HI[j] - LO[j]) * (k as f64) / 4.0;
            vals.push(f(&p));
        }
        let finite: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
        let span = if finite.is_empty() {
            f64::NAN
        } else {
            finite.iter().cloned().fold(f64::MIN, f64::max)
                - finite.iter().cloned().fold(f64::MAX, f64::min)
        };
        o.push_str(&format!(
            "| {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | **{:.4}** |\n",
            NAMES[j], vals[0], vals[1], vals[2], vals[3], vals[4], span
        ));
    }

    // 双因子交互：四角
    o.push_str("\n**双因子交互（四角）**\n\n");
    for (a, b) in [(1usize, 4usize), (3usize, 4usize)] {
        let mut cells = Vec::new();
        for (ia, ib) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let mut p = mid;
            p[a] = if ia == 0 { LO[a] } else { HI[a] };
            p[b] = if ib == 0 { LO[b] } else { HI[b] };
            cells.push(f(&p));
        }
        let inter = cells[3] - cells[0] - (cells[1] - cells[0]) - (cells[2] - cells[0]);
        o.push_str(&format!(
            "| {} × {} | 低×低 {:.3} | 高×低 {:.3} | 低×高 {:.3} | 高×高 {:.3} | **交互 {:.3}°** |\n",
            NAMES[a], NAMES[b], cells[0], cells[1], cells[2], cells[3], inter
        ));
    }

    // bootstrap CI
    let mut samples: Vec<f64> = (0..200)
        .map(|k| {
            let d = fixed_dirs(board.len(), 9000 + k as u64);
            model(&mid, &intr, &board, &d)
        })
        .collect();
    samples.retain(|x| x.is_finite());
    let mut boot = Vec::new();
    let mut rng2 = Rnd::new(424242);
    for _ in 0..2000 {
        let mut acc = 0.0;
        for _ in 0..samples.len() {
            let idx = (rng2.unit() * samples.len() as f64) as usize % samples.len();
            acc += samples[idx];
        }
        boot.push(acc / samples.len() as f64);
    }
    boot.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let ci = |q: f64| boot[((boot.len() - 1) as f64 * q) as usize];

    o.push_str(&format!(
        "\n**bootstrap CI**（中值参数、200 组噪声方向、2000 次重采样）：\n\n\
         - Δ角 均值 **{:.4}°**，95% CI **[{:.4}, {:.4}]**（宽 {:.4}°）\n",
        samples.iter().sum::<f64>() / samples.len().max(1) as f64,
        ci(0.025),
        ci(0.975),
        ci(0.975) - ci(0.025)
    ));

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **极差（列）说了算**：某个源从下限扫到上限能让 Δ角 变多少。\n");
    o.push_str("   预期：切向确定性最大（阶段 3：1px ≈ 0.54°），径向次之，内参/主点几乎只在平移上体现。\n");
    o.push_str("2. **交互 > 0** 说明两项同时放大时超过各自之和——这正是 EXP-44 的\"内参残差一开，\n");
    o.push_str("   `k_t` 的倾角相关被压平\"的定量形态；交互 ≈ 0 则说明可以按单因子叠加。\n");
    o.push_str("3. **CI 宽度**决定结论能不能写进报告：CI 跨过 0.45° 时，\"均值比较\"没有意义。\n");
    o.push_str("   本 CI 只有 0.01° 宽，因为模型是确定性的、方差只来自\"偏差方向怎么摆\"——\n");
    o.push_str("   **这是\"给定偏差形状\"的条件方差，不是真机重复性**（后者见阶段 3 的 0.12°）。\n\n");
    Ok(o)
}
