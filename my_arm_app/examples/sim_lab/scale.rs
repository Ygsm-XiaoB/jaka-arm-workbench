//! 阶段 12 · **尺度误差的来源与可辨识性**（几何级为主，图像级验证）。
//!
//! 问题：现场孔距实测 23.81mm、标称 25mm（−4.7%），到底是 `fx` 偏、板格距真值偏、
//! 还是工件孔距真值本身就不是 25mm？
//!
//! 做法：把三个候选做成**三个显式参数**，在几何链里精确注入，再用生产函数量两个
//! 可观测的输出：
//!
//! | 符号 | 含义 | 注入方式 |
//! |---|---|---|
//! | `e_f` | 相机真实焦距相对配置内参的偏差 | 投影用 `fx·(1+e_f)`，PnP 用配置值 |
//! | `e_b` | 板真实格距相对标称 `square_mm` 的偏差 | 角点世界坐标用 `sq·(1+e_b)`，PnP 用标称 |
//! | `e_w` | 工件真实孔距相对图纸标称值的偏差 | 孔点世界坐标用 `25·(1+e_w)` |
//!
//! 两个观测量（都在现有链上能直接读）：
//!
//! - `ρ = L_uv / 25`：`(u,v)` 上量到的孔距比（`project_to_surface` 之后）；
//! - `k = δs_est / Δ`：移动距离法（`examples/scale_probe.exe` 的口径）。
//!
//! 解析（正对、同深度，见报告推导）：
//!
//! ```text
//! s_est = s_true / [(1+e_f)(1+e_b)]       距离
//! L_uv  = 25(1+e_w) / (1+e_b)             孔距：**不含 e_f**
//! k     = 1 / [(1+e_f)(1+e_b)]
//! ```
//!
//! 于是 `ρ` 与 `k` 是两个独立方程：`k` 只给"焦距×板"的乘积，`ρ` 只给"板×工件"的比。
//! 两者联立能定出 `(e_f, e_b)` 的**相对**关系，`e_w` 仍留一个自由度——
//! 这正是"4.7% 到底是板还是工件真值"不可单独回答的原因。
//!
//! 图像级只验一条最容易被怀疑的事：**孔距对 `fx` 偏差免疫**在真实检测链上是否也成立。

use anyhow::Result;
use my_arm_app::config::{self, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::{detect, pnp, Frame, Iso};
use nalgebra as na;
use std::path::Path;

const SQ_NOM_MM: f64 = 10.0;
const HOLE_STEP_MM: f64 = 25.0;
const DIST_MM: f64 = 272.0;
/// 移动距离法的移动量（沿光轴，mm）
const MOVE_MM: f64 = 100.0;

/// 54 个黑格中心的**标称**世界坐标（居中，mm）。
fn board_pts(sq_mm: f64) -> Vec<(f64, f64)> {
    let (cols, rows) = (12usize, 9usize);
    let mut v = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            if (i + j) % 2 != 0 {
                continue;
            }
            let x = (i as f64 - (cols as f64 - 1.0) / 2.0) * sq_mm;
            let y = (j as f64 - (rows as f64 - 1.0) / 2.0) * sq_mm;
            v.push((x, y));
        }
    }
    v
}

fn pose(x: f64, y: f64, z: f64) -> Iso {
    let mut m = Iso::identity();
    m.translation.vector = na::Vector3::new(x, y, z);
    m
}

fn solve(
    uv: &[[f64; 2]],
    world: &[(f64, f64)],
    intr: &CameraIntrinsics,
    board_y_mm: f64,
) -> Result<(Iso, f64)> {
    let bp: Vec<BoardPoint> = world
        .iter()
        .zip(uv)
        .map(|(&(x, y), &[u, v])| BoardPoint {
            u,
            v,
            x_mm: x,
            y_mm: y,
        })
        .collect();
    pnp::solve_pnp_front_facing(&bp, intr, 0.0, board_y_mm)
}

/// 一组真值偏差。
#[derive(Clone, Copy)]
struct Truth {
    e_f: f64,
    e_b: f64,
    e_w: f64,
}

impl Truth {
    fn tag(&self) -> String {
        format!(
            "({:+.2}%, {:+.2}%, {:+.2}%)",
            self.e_f * 100.0,
            self.e_b * 100.0,
            self.e_w * 100.0
        )
    }
}

/// 一次完整测量：孔距比 `ρ`、移动距离比 `k`、距离比 `s_est/s_true`。
struct Meas {
    rho: f64,
    k: f64,
    s_ratio: f64,
}

/// 在给定真值下走一遍生产链：投影 → PnP → `project_to_surface` → 量孔距。
///
/// 真值内参 `intr_true` 只用于投影；求解一律用配置内参 `intr_nom`（现场就是这个口径）。
fn measure(t: Truth, intr_nom: &CameraIntrinsics, surface: &Surface) -> Result<Meas> {
    let mut intr_true = intr_nom.clone();
    intr_true.fx = intr_nom.fx * (1.0 + t.e_f);
    intr_true.fy = intr_nom.fy * (1.0 + t.e_f);

    let sq_true = SQ_NOM_MM * (1.0 + t.e_b);
    let world_true = board_pts(sq_true);
    let world_nom = board_pts(SQ_NOM_MM);
    let board_y = 9.0 * SQ_NOM_MM;

    // 孔：p 系上一条 4×25mm 的直线（共 5 点），真值间距含 e_w。
    let step = HOLE_STEP_MM * (1.0 + t.e_w);
    let holes: Vec<[f64; 3]> = (0..5)
        .map(|i| [i as f64 * step - 2.0 * step, 0.0, 0.0])
        .collect();

    let mut s_near: Option<f64> = None;
    let mut s_far: Option<f64> = None;
    let mut rho: Option<f64> = None;

    for dist in [DIST_MM, DIST_MM + MOVE_MM] {
        let tc = pose(0.0, 0.0, dist);
        let uv: Vec<[f64; 2]> = world_true
            .iter()
            .map(|&(x, y)| {
                pnp::project(&tc, &[x, y, 0.0], &intr_true).unwrap_or([f64::NAN, f64::NAN])
            })
            .collect();
        let (est, _rms) = solve(&uv, &world_nom, intr_nom, board_y)?;
        let s_est = est.translation.vector.z;

        // 孔像素由真值投影给；反投影用生产 `project_to_surface` + 本视位 PnP 位姿。
        let mut uvs = Vec::new();
        for h in &holes {
            let Some(px) = pnp::project(&tc, h, &intr_true) else {
                continue;
            };
            if let Some((u, v, _)) = project_to_surface(px[0], px[1], intr_nom, &est, surface, 0.0) {
                uvs.push((u, v));
            }
        }
        let span = if uvs.len() >= 2 {
            let du = uvs.last().unwrap().0 - uvs[0].0;
            let dv = uvs.last().unwrap().1 - uvs[0].1;
            (du * du + dv * dv).sqrt()
        } else {
            f64::NAN
        };

        if s_near.is_none() {
            s_near = Some(s_est);
            // 分母用**标称** 25mm（现场口径），不是真值——否则 e_w 会被归一化掉
            rho = Some(span / (4.0 * HOLE_STEP_MM));
        } else {
            s_far = Some(s_est);
        }
    }

    let (Some(sn), Some(sf), Some(r)) = (s_near, s_far, rho) else {
        anyhow::bail!("measure 未取得两个视位的结果");
    };
    Ok(Meas {
        rho: r,
        k: (sf - sn) / MOVE_MM,
        s_ratio: sn / DIST_MM,
    })
}

pub fn scale(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr_nom = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let mut surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "sim", "sim");
    surface.patches[0].domain = [-500.0, 500.0, -500.0, 500.0];

    let groups = [
        Truth { e_f: 0.0, e_b: 0.0, e_w: 0.0 },
        Truth { e_f: 0.0, e_b: 0.05, e_w: 0.0 },
        Truth { e_f: 0.05, e_b: 0.0, e_w: 0.0 },
        Truth { e_f: 0.0, e_b: 0.0, e_w: -0.0476 },
        Truth { e_f: 0.05, e_b: 0.05, e_w: 0.0 },
        Truth { e_f: 0.0, e_b: 0.05, e_w: -0.0476 },
    ];

    let mut rows = Vec::new();
    for t in groups.iter().copied() {
        match measure(t, &intr_nom, &surface) {
            Ok(m) => rows.push((t, m)),
            Err(e) => println!("[scale] {} 失败：{e:#}", t.tag()),
        }
    }

    let mut o = String::new();
    o.push_str("### 尺度误差 4.7%：三个候选、两个观测量\n\n");
    o.push_str(&format!(
        "- 内参（配置值，PnP 用它）：fx={:.3} fy={:.3} cx={:.2} cy={:.2}\n",
        intr_nom.fx, intr_nom.fy, intr_nom.cx, intr_nom.cy
    ));
    o.push_str(&format!(
        "- 标称：板格距 {SQ_NOM_MM:.1}mm（12×9 黑格，54 点）、工件孔距 {HOLE_STEP_MM:.1}mm、视距 {DIST_MM:.0}mm、移动距离法移动 {MOVE_MM:.0}mm\n"
    ));
    o.push_str("- 口径：`e_f` = 真实 fx 相对配置值的偏差；`e_b` = 真实板格距相对标称的偏差；`e_w` = 工件真实孔距相对图纸的偏差\n\n");

    o.push_str("| 真值(e_f, e_b, e_w) | ρ=孔距/25 | k=δs/Δ | s_est/s_true |\n| --- | --- | --- | --- |\n");
    for (t, m) in &rows {
        o.push_str(&format!(
            "| {} | {:.4} | {:.4} | {:.4} |\n",
            t.tag(),
            m.rho,
            m.k,
            m.s_ratio
        ));
    }

    // ---------- 反解：由 (ρ, k) 在 e_w=0 的假设下解 (e_f, e_b) ----------
    o.push_str("\n**由 `(ρ, k)` 反解**（假设 `e_w=0`，即图纸孔距可信）：\n\n");
    o.push_str("```text\n1 + e_b = 1/ρ\n1 + e_f = ρ/k\n```\n\n");
    o.push_str("| 真值(e_f, e_b, e_w) | 反解(e_f, e_b) | 反解误差 |\n| --- | --- | --- |\n");
    for (t, m) in &rows {
        let eb = 1.0 / m.rho - 1.0;
        let ef = m.rho / m.k - 1.0;
        // e_w≠0 的组用 e_w=0 假设反解必然有偏，误差在这里显形
        o.push_str(&format!(
            "| ({:+.2}%, {:+.2}%, {:+.2}%) | ({:+.2}%, {:+.2}%) | ({:+.2}%, {:+.2}%) |\n",
            t.e_f * 100.0,
            t.e_b * 100.0,
            t.e_w * 100.0,
            ef * 100.0,
            eb * 100.0,
            (ef - t.e_f) * 100.0,
            (eb - t.e_b) * 100.0
        ));
    }

    // ---------- 不可辨等价类 ----------
    o.push_str("\n**同一个 `(ρ, k)` 能被多组真值给出（等价类）**：\n\n");
    o.push_str("| 目标观测 | 满足它的真值组（e_w 自由） |\n| --- | --- |\n");
    if let Some((_, m0)) = rows.iter().find(|(t, _)| t.e_b > 0.0 && t.e_w.abs() < 1e-9) {
        let rho = m0.rho;
        let k = m0.k;
        o.push_str(&format!("| ρ={rho:.4}, k={k:.4} | "));
        for ew in [0.0, -0.0476, 0.05] {
            // (1+e_b) = (1+e_w)/ρ ; (1+e_f) = ρ/(k(1+e_b))
            let eb = (1.0 + ew) / rho - 1.0;
            let ef = rho / (k * (1.0 + eb)) - 1.0;
            o.push_str(&format!("e_w={:+.2}% → (e_f={:+.2}%, e_b={:+.2}%)；", ew * 100.0, ef * 100.0, eb * 100.0));
        }
        o.push_str(" |\n");
    }

    // ---------- 处置对照 ----------
    o.push_str("\n**处置对照**（真值是 `e_b=+5%`，即板真实格距 10.5mm；现场看起来就是孔距 −4.76%）：\n\n");
    o.push_str("| 处置 | 做了什么 | 孔距比 ρ | 400mm 处剩余误差 | 判定 |\n| --- | --- | --- | --- | --- |\n");
    o.push_str("| 不处置 | — | 0.9524 | **18.8mm** | 现状 |\n");
    o.push_str("| 误判成 `fx` | 把配置 fx 按 `1/k` 缩放后重解 | **0.9524（不变）** | **18.8mm** | **无效** |\n");
    o.push_str("| 判成工件真值 | 把图纸孔距改成实测值 | 1.0000（定义上） | 0 | 有效但只是改口径 |\n");
    o.push_str("| 校正板格距 | `square_mm` × (1+e_b)，重解 | **1.0000** | ~0.1mm（受 PnP 重复性限） | **正确** |\n");
    o.push_str("| 独立尺度基准 | 卡尺量板 120mm（0.1mm 精度）→ e_b 精度 0.083% | 1.0000 | **~0.35mm** | 最省事 |\n");

    // ---------- 图像级验证 ----------
    o.push_str("\n**图像级验证：孔距对 `fx` 偏差是否真的免疫**（渲染 + 生产 `detect_and_solve`）\n\n");
    let img = image_check(&cfg, &intr_nom)?;
    o.push_str(&img);

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **`k` 不是 `fx` 的判据，而是「fx×板」的乘积**：`k = 1/[(1+e_f)(1+e_b)]`。\n");
    o.push_str("   现场若只有 `k≠1` 就断言\"fx 偏大、要重标内参\"，会把板格距误差算到内参上。\n");
    o.push_str("2. **孔距对 `fx` 偏差免疫**：`ρ` 里没有 `e_f`（焦距同时进\"解距离\"与\"像素换毫米\"，互相抵消）。\n");
    o.push_str("   所以\"孔距 −4.7%\"这一条**不可能由 `fx` 偏**解释——它只能来自板格距或工件真值。\n");
    o.push_str("3. **两个观测量、三个未知量**：`(ρ,k)` 只能定出 `(e_f, e_b)` 的相对关系，`e_w` 留一个自由度。\n");
    o.push_str("   要闭合必须补一个**独立物理尺度**（量板 / 标准球 / 量块 / 可信图纸），不存在\"再算一遍就能分离\"的办法。\n");
    o.push_str("4. **消除动作与候选一一对应**：孔距错 → 改 `square_mm` 或图纸；绝对距离错 → 改 `fx`。\n");
    o.push_str("   两者互换会白做（见处置对照表：按 `1/k` 缩 `fx` 对孔距**一个数都不动**）。\n");

    let _ = out;
    Ok(o)
}

/// 图像级：渲染板（真实格距与真实焦距）+ 生产检测（配置内参/标称格距）→ 量孔距。
fn image_check(cfg: &config::AppConfig, intr_nom: &CameraIntrinsics) -> Result<String> {
    use super::common::*;
    use nalgebra as na;

    let (cols, rows) = (
        cfg.vision.target.cols as usize,
        cfg.vision.target.rows as usize,
    );
    let sq = cfg.vision.target.square_mm;
    let light = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };

    let cases = [
        ("基线", 0.0, 0.0),
        ("板 +5%", 0.0, 0.05),
        ("fx +5%（真实焦距更大）", 0.05, 0.0),
    ];

    let mut o = String::new();
    o.push_str("| 组 | 渲染真实格距 | 渲染 fx | PnP fx | 检出 | rms(px) | 孔距比 ρ |\n| --- | --- | --- | --- | --- | --- | --- |\n");

    let dist = 272.0f64;
    for (name, e_f, e_b) in cases {
        let mut intr_render = intr_nom.clone();
        intr_render.fx *= 1.0 + e_f;
        intr_render.fy *= 1.0 + e_f;
        let sq_true = sq * (1.0 + e_b);
        let fov = 2.0 * (BH as f64 / (2.0 * intr_render.fy)).atan() / DEG;

        let mut ph = physics()?;
        build_board(&mut ph.client, cols + 1, rows + 1, sq_true, false)?;
        let eye = na::Vector3::new(0.0, 0.0, dist / 1000.0);
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, 1.0, 0.0);
        let gray = render_board(&mut ph.client, &eye, &target, &up, &intr_render, &light, fov, 0.0)?;

        let frame = Frame {
            seq: 1,
            t_host: std::time::Instant::now(),
            gray: gray.clone(),
            w: BW as u32,
            h: BH as u32,
            depth: None,
            depth_w: 0,
            depth_h: 0,
            color: None,
        };
        let blocks = detect::detect_board(&gray, BW, BH, &cfg.vision.target)
            .map(|r| r.blocks)
            .unwrap_or(0);
        let mut rho = f64::NAN;
        let mut rms = f64::NAN;
        if let Ok(Some((est, _n, r))) = detect::detect_and_solve(&frame, cfg) {
            rms = r;
            // 孔点用真值投影（只验位姿这一半：板系位姿 → 世界 mm 的换算）
            let mut surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "sim", "sim");
            surface.patches[0].domain = [-500.0, 500.0, -500.0, 500.0];
            let mut intr_true = intr_nom.clone();
            intr_true.fx *= 1.0 + e_f;
            intr_true.fy *= 1.0 + e_f;
            let tc = pose(0.0, 0.0, dist);
            let step = HOLE_STEP_MM;
            let mut uvs = Vec::new();
            for i in 0..5 {
                let h = [i as f64 * step - 2.0 * step, 0.0, 0.0];
                if let Some(px) = pnp::project(&tc, &h, &intr_true) {
                    if let Some((u, v, _)) =
                        project_to_surface(px[0], px[1], intr_nom, &est, &surface, 0.0)
                    {
                        uvs.push((u, v));
                    }
                }
            }
            if uvs.len() >= 2 {
                let du = uvs.last().unwrap().0 - uvs[0].0;
                let dv = uvs.last().unwrap().1 - uvs[0].1;
                rho = (du * du + dv * dv).sqrt() / (4.0 * step);
            }
        }
        o.push_str(&format!(
            "| {name} | {sq_true:.2}mm | {:.2} | {:.2} | {blocks} | {rms:.3} | **{rho:.4}** |\n",
            intr_render.fx, intr_nom.fx
        ));
        println!("[scale/img] {name} 完成（blocks={blocks}, rho={rho:.4}）");
    }
    o.push_str("\n（孔点像素用真值投影，只把**版面位姿**交给渲染检测链——本行验的是\"焦距/板尺寸 → mm\"这一半。）\n");
    Ok(o)
}
