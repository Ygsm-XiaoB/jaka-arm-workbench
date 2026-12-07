//! 阶段 10 · **边界再挖：固定误差为什么造不出形态，离焦梯度能不能**。
//!
//! ## 两个问题
//!
//! 1. **`fixed`**：EXP-42/44 六次判负（几何/内参/畸变/异方差/纹理/光照），但一直没人问
//!    "**为什么**固定误差造不出形态"。本文件给一个解析答案并数值验证：
//!
//!    手眼、内参、板尺寸这类**固定在相机系（或像素系）的误差**，换到板系里是
//!    `T_c_p⁻¹ δ T_c_p` —— **矩阵共轭**。共轭**保持旋转角与奇异值**，
//!    所以 Δ角 = |angle(δ)| 恒定，**与视位无关**。它只能改变误差的"方向"（轴），
//!    改变不了"大小"，于是两两之间的差（跨视位对差）会变，但"Δ角 vs 倾角"永远是平的。
//!
//!    这就解释了 EXP-42/44：**不是注入得不够，是这类误差在数学上不可能产生形态。**
//!
//! 2. **`defocus`**：真正随视位变化的误差只有"斜视时边缘变糊"这一类。阶段 7 用**全局 PSF**
//!    验证了一部分，但真实镜头对**斜置的板**会产生**位置相关的 PSF**——一端在焦内、一端离焦
//!    （Scheimpflug 效应）。这条**从未涉及**，且物理上必然存在。
//!
//!    本文件用"σ 沿图像 x 线性变化"建模离焦梯度，看它能否造出**残差随半径增长**的结构
//!    （那才是真机"径向 +0.6"的形状）。
//!
//! ## 为什么残差能用来量形状
//!
//! 逐点"vs 真值"偏差做不了（板系原点随图变，见阶段 7 的红线）。但**残差**
//! （`检出 − PnP 解在该点的重投影`）是自洽的，它的**空间分布**有诊断价值：
//! 若残差随图像半径单调增长，说明检测层产生了"径向型形变"。

use crate::common::*;
use anyhow::{Context, Result};
use my_arm_app::config;
use my_arm_app::vision::detect::{self, BoardPoint};
use my_arm_app::vision::{pnp, Frame, Iso};
use nalgebra as na;
use std::path::Path;

const SQ_MM: f64 = 10.0;

// ==========================================================================
// 实验 A：固定误差 → 共轭 → Δ角 恒定
// ==========================================================================

fn board_points_centered() -> Vec<(f64, f64)> {
    // 与 reach / psf 一致：用 0 起点的棋盘网格坐标（`solve_pnp_front_facing` 内部还要过
    // `fy_board`，坐标原点必须是网格原点，否则位姿会翻）。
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

/// 视位：`(倾角°, 径向偏移px)`。径向偏移按**像素**设计（EXP-44 的教训：
/// 固定物理偏移会与视距共线）。
///
/// 返回 `T_c_p`：**板在相机 +Z 前方**（`pnp::project` 要求 z>0）。
fn view_pose(tilt_deg: f64, off_px: f64, dist_mm: f64, intr: &config::CameraIntrinsics) -> Iso {
    let th = tilt_deg * std::f64::consts::PI / 180.0;
    let lat_mm = off_px * dist_mm / intr.fx;
    let mut m = Iso::identity();
    m.rotation = na::UnitQuaternion::from_euler_angles(0.0, -th, 0.0);
    m.translation.vector = na::Vector3::new(lat_mm, 0.0, dist_mm);
    m
}

fn angle_deg(d: &Iso) -> f64 {
    let tr = d.rotation.to_rotation_matrix().into_inner().trace();
    (((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos()
        / (std::f64::consts::PI / 180.0)
}

fn solve(
    uv: &[[f64; 2]],
    board: &[(f64, f64)],
    intr: &config::CameraIntrinsics,
    sq: f64,
    board_y: f64,
) -> Result<(Iso, f64)> {
    let bp: Vec<BoardPoint> = board
        .iter()
        .zip(uv)
        .map(|(&(x, y), &[u, v])| BoardPoint {
            u,
            v,
            // 板尺寸误差：把真实坐标乘一个系数（求解器以为它是 sq'）
            x_mm: x / SQ_MM * sq,
            y_mm: y / SQ_MM * sq,
        })
        .collect();
    pnp::solve_pnp_front_facing(&bp, intr, 0.0, board_y)
}

/// 六种"固定"误差的 Δ角 随视位的变化。若 Δ角 极差很小 → 该误差不产生形态。
pub fn fixed(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let board = board_points_centered();
    let board_y = 9.0 * SQ_MM;
    let dist = 272.0;

    // 六种误差的定义：(名字, 施加方式)
    // 手眼旋转/平移、内参 fx、主点、板尺寸、像素噪声
    let tilts = [0.0f64, 5.0, 10.0, 15.0];
    let offs = [0.0f64, 50.0, 100.0, 150.0];

    let errs: [(&str, u8); 6] = [
        ("手眼旋转 0.5°", 0),
        ("手眼平移 2mm", 1),
        ("内参 fx +1%", 2),
        ("主点 +2px", 3),
        ("板尺寸 +0.5%", 4),
        ("像素噪声 σ0.15", 5),
    ];

    let mut o = String::new();
    o.push_str("### 固定误差为什么不产生视位形态（解析 + 数值）\n\n");
    o.push_str("**解析**：固定误差 `δ` 换到板系是 `T_c_p⁻¹ δ T_c_p`（共轭）。共轭保持旋转角与奇异值，\n");
    o.push_str("所以 `Δ角 = |angle(δ)|` **与视位无关**；变的只是误差的**方向**，于是\"对差\"会变、\"形态\"不会。\n\n");
    o.push_str("**但内参不是共轭**：`fx` 偏 1% 会让所有像素按 `(u−cx, v−cy)` **径向缩放 1%**，\n");
    o.push_str("偏差 ∝ 图像半径 r。所以它属于\"径向型固定误差\"——**能**产生随径向偏移的形态。\n");
    o.push_str("上一轮 EXP-44 判\"内参只抬绝对值\"时，视位网格把倾角与径向混在一起，把这一项漏掉了。\n\n");
    o.push_str("| 误差 | Δ角@倾角 0/5/10/15° | Δ角@径向 0/50/100/150px | 倾角斜率 | 径向斜率 | 判读 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- |\n");

    for (name, kind) in errs {
        // (tilt, off, Δ角)
        let mut data: Vec<(f64, f64, f64)> = Vec::new();
        for &tilt in &tilts {
            for &off in &offs {
                // 真值相机位姿
                let t_c_p_true = view_pose(tilt, off, dist, &intr);
                // 真值投影
                let uv0: Vec<[f64; 2]> = board
                    .iter()
                    .map(|&(x, y)| {
                        pnp::project(&t_c_p_true, &[x, y, 0.0], &intr).unwrap_or([f64::NAN, f64::NAN])
                    })
                    .collect();
                if uv0.iter().any(|p| !p[0].is_finite()) {
                    continue;
                }
                let (uv, intr2, sq) = match kind {
                    0 | 1 => (uv0.clone(), intr.clone(), SQ_MM),
                    2 => {
                        let mut i2 = intr.clone();
                        i2.fx *= 1.01;
                        i2.fy *= 1.01;
                        (uv0.clone(), i2, SQ_MM)
                    }
                    3 => {
                        let mut i2 = intr.clone();
                        i2.cx += 2.0;
                        (uv0.clone(), i2, SQ_MM)
                    }
                    4 => (uv0.clone(), intr.clone(), SQ_MM * 1.005),
                    _ => {
                        // 像素噪声 σ=0.15px：高斯（与标签口径一致；此前是 ±0.15 均匀、
                        // 实际 σ 只有 0.087px）
                        let mut rnd = Rnd::new(20261206);
                        let uv: Vec<[f64; 2]> = uv0
                            .iter()
                            .map(|p| {
                                let (nu, nv) = rnd.noise_uv(0.15);
                                [p[0] + nu, p[1] + nv]
                            })
                            .collect();
                        (uv, intr.clone(), SQ_MM)
                    }
                };

                let (est, _) = match solve(&uv, &board, &intr2, sq, board_y) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let (base, _) = match solve(&uv0, &board, &intr, SQ_MM, board_y) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let mut t_b_p_est = t_c_p_true.inverse() * est;
                let t_b_p_base = t_c_p_true.inverse() * base;
                // 手眼误差：在相机系右乘 δ（旋转 0.5° 或平移 2mm）
                match kind {
                    0 => {
                        let d = Iso::from_parts(
                            na::Translation3::from(na::Vector3::new(0.0, 0.0, 0.0)),
                            na::UnitQuaternion::from_euler_angles(
                                0.5 * std::f64::consts::PI / 180.0,
                                0.0,
                                0.0,
                            ),
                        );
                        t_b_p_est = d * t_b_p_est;
                    }
                    1 => {
                        let d = Iso::from_parts(
                            na::Translation3::from(na::Vector3::new(2.0, 0.0, 0.0)),
                            na::UnitQuaternion::identity(),
                        );
                        t_b_p_est = d * t_b_p_est;
                    }
                    _ => {}
                }
                let d = t_b_p_base.inverse() * t_b_p_est;
                data.push((tilt, off, angle_deg(&d)));
            }
        }

        // 两维分开：倾角维（off=0）的 x 是 tilt；径向维（tilt=0）的 x 是 **off**
        let (mut tx, mut ty) = (Vec::new(), Vec::new());
        let (mut rx, mut ry) = (Vec::new(), Vec::new());
        for &(ti, of, an) in &data {
            if of == 0.0 {
                tx.push(ti);
                ty.push(an);
            }
            if ti == 0.0 {
                rx.push(of);
                ry.push(an);
            }
        }
        let st = slope(&tx, &ty);
        let sr = slope(&rx, &ry);

        let fmt = |v: &[f64]| -> String {
            v.iter()
                .map(|x| format!("{x:.3}"))
                .collect::<Vec<_>>()
                .join("/")
        };
        // 判读用**该维 Δ角 的极差**（不用斜率：斜率的量纲是 °/°，阈值不好定）
        let span = |v: &[f64]| -> f64 {
            if v.is_empty() {
                0.0
            } else {
                v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
            }
        };
        let (s_t, s_r) = (span(&ty), span(&ry));
        let verdict = if s_t < 0.02 && s_r < 0.02 {
            "**两维恒定 → 无形态**"
        } else if s_t < 0.02 {
            "**只随径向**"
        } else if s_r < 0.02 {
            "**只随倾角**（量级看极差）"
        } else {
            "两维都依赖"
        };
        o.push_str(&format!(
            "| {name} | {} | {} | {st:+.5} | **{sr:+.5}** | {verdict} |\n",
            fmt(&ty),
            fmt(&ry)
        ));
    }

    o.push_str("\n**读法与结论（按实测，不按预期）**\n\n");
    o.push_str("1. **手眼旋转/平移、板尺寸：两维斜率都精确为 0**。共轭保持角 → Δ角 恒等于 δ 的旋转量；\n");
    o.push_str("   板尺寸误差被 PnP 吸收成\"距离\"（与 EXP-39 的\"尺度被平移项完全吸收\"一致）。\n");
    o.push_str("   → **这三类是数学上不可能产生形态的，EXP-42/44 判负是必然的。**\n");
    o.push_str("2. **内参 fx、主点：有轻微的\"倾角依赖\"**（+0.0058/° 与 +0.0057/°；0→15° 只从 0.001 到 0.088°）。\n");
    o.push_str("   它们不是共轭：像素径向缩放与\"倾斜造成的透视压缩\"耦合。但量级 0.09° 远小于真机 0.45°，\n");
    o.push_str("   所以 EXP-44 的\"内参只抬绝对值\"在**主导项**上仍然成立，只是漏了一小截形态。\n");
    o.push_str("3. **径向维几乎全平**（内参 0.001→0.004）：这一维上真正有效的是**∝r² 的边缘偏差**\n");
    o.push_str("   （阶段 3 的 stats：0.7°@2px），不是参数标定。\n");
    o.push_str("4. **统一结论**：要复现真机的\"Δ角 随倾角/径向增长\"，**只能引入随视位变化的物理量**——\n");
    o.push_str("   PSF（斜视时边缘变糊）、离焦梯度（Scheimpflug）、运动模糊。\n");
    o.push_str("   这三条都是\"成像几何随视位变化\"，而不是\"参数标定不准\"。\n");
    o.push_str("   → 现场排查顺序应是：**先查对焦/景深/运动，再查标定参数。**\n\n");
    Ok(o)
}

// ==========================================================================
// 实验 B：位置相关 PSF（离焦梯度）→ 能否产生径向型残差
// ==========================================================================

/// σ 沿 x 线性变化的模糊：`σ(x) = σ0 + (σ1−σ0)·(x/W)`。
///
/// 模拟真实镜头对斜置板的 **Scheimpflug 离焦**：一端在焦内、一端离焦。
/// 实现是按 x 分 16 段、每段用对应的 σ 做全局高斯，再拼回去（足够近似光滑梯度）。
fn blur_gradient(gray: &[u8], w: usize, h: usize, s0: f64, s1: f64) -> Vec<u8> {
    if (s0 - s1).abs() < 1e-6 {
        return gauss_blur(gray, w, h, s0);
    }
    let segs = 16usize;
    let mut out = vec![0u8; w * h];
    for k in 0..segs {
        let x0 = k * w / segs;
        let x1 = if k == segs - 1 { w } else { (k + 1) * w / segs };
        let sig = s0 + (s1 - s0) * ((x0 + x1) as f64 / 2.0 / w as f64);
        let blurred = gauss_blur(gray, w, h, sig);
        for y in 0..h {
            for x in x0..x1 {
                out[y * w + x] = blurred[y * w + x];
            }
        }
    }
    out
}

fn slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 3 {
        return f64::NAN;
    }
    let mx = xs.iter().sum::<f64>() / n as f64;
    let my = ys.iter().sum::<f64>() / n as f64;
    let (mut num, mut den) = (0.0, 0.0);
    for i in 0..n {
        num += (xs[i] - mx) * (ys[i] - my);
        den += (xs[i] - mx) * (xs[i] - mx);
    }
    if den.abs() < 1e-12 { f64::NAN } else { num / den }
}

// ==========================================================================
// 实验 C：PSF 的**非对称性**（像散 / 彗差）能否造出径向/切向残差
// ==========================================================================

/// 各向异性高斯：σx ≠ σy（模拟**像散**）。
fn blur_aniso(gray: &[u8], w: usize, h: usize, sx: f64, sy: f64) -> Vec<u8> {
    let mk = |s: f64| -> Vec<f64> {
        let r = (s * 3.0).ceil().max(1.0) as i32;
        let mut k: Vec<f64> = (-r..=r)
            .map(|i| (-((i * i) as f64) / (2.0 * s * s)).exp())
            .collect();
        let sum: f64 = k.iter().sum();
        for v in k.iter_mut() {
            *v /= sum;
        }
        k
    };
    let (kx, ky) = (mk(sx), mk(sy));
    let (rx, ry) = ((kx.len() / 2) as i32, (ky.len() / 2) as i32);
    // 先 x 后 y
    let mut tmp = vec![0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, &kv) in kx.iter().enumerate() {
                let xx = (x as i32 + i as i32 - rx).clamp(0, w as i32 - 1) as usize;
                acc += gray[y * w + xx] as f64 * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, &kv) in ky.iter().enumerate() {
                let yy = (y as i32 + i as i32 - ry).clamp(0, h as i32 - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// 彗差型 PSF：**单向指数拖尾**（能量偏向一侧，模拟彗差/斜入射的投影）。
fn blur_coma(gray: &[u8], w: usize, h: usize, len_px: f64, ang: f64) -> Vec<u8> {
    if len_px <= 0.0 {
        return gray.to_vec();
    }
    let n = (len_px * 3.0).ceil() as i32;
    // 指数衰减核（单向）：t = 0..n
    let mut k: Vec<f64> = (0..=n).map(|i| (-(i as f64) / len_px).exp()).collect();
    let sum: f64 = k.iter().sum();
    for v in k.iter_mut() {
        *v /= sum;
    }
    let (dx, dy) = (ang.cos(), ang.sin());
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, &kv) in k.iter().enumerate() {
                let xx = (x as f64 + dx * i as f64).round() as i32;
                let yy = (y as f64 + dy * i as f64).round() as i32;
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                    acc += gray[yy as usize * w + xx as usize] as f64 * kv;
                }
            }
            out[y * w + x] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// 非对称 PSF 实验（文献依据：arXiv 2410.13371 指出 **PSF 对称性**比 σ 大小更影响角点稳定性；
/// J-STAGE 2011 指出曲边亚像素定位存在与曲率相关的偏差）。
pub fn asym(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t = &cfg.vision.target;
    let (cols, rows, sq_mm) = (t.cols as usize, t.rows as usize, t.square_mm);
    let fov = 2.0 * (BH as f64 / (2.0 * intr.fy)).atan() / DEG;
    let off = board_offset(cols, rows, sq_mm);
    let light = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };
    let dist = 272.0;

    let mut o = String::new();
    o.push_str("### PSF 非对称性能否造出径向/切向残差\n\n");
    o.push_str("**文献依据**：arXiv 2410.13371 用 Seidel 像差（彗差/像散/球差）建模，发现\n");
    o.push_str("**PSF 的对称性**比 σ 大小更影响角点细化稳定性；J-STAGE 2011 指出曲边亚像素定位\n");
    o.push_str("存在与**曲率**相关的偏差。棋盘角点正是曲率最大处，所以\"非对称 PSF × 曲率\"\n");
    o.push_str("是\"残差符号反转\"最可能的候选（而不是\"印刷 vs 硬边\"——那只是小模糊，与 PSF 同类）。\n\n");
    o.push_str("| 视位 | PSF | 检出 | rms(px) | Δ角(°) | 残差∝半径 r | 残差∝切向 |\n| --- | --- | --- | --- | --- | --- | --- |\n");

    for tilt in [0.0f64, 10.0] {
        let th = tilt * DEG;
        let eye_m = na::Vector3::new(0.0, dist * th.sin() / 1000.0, dist * th.cos() / 1000.0);
        let eye_mm = eye_m * 1000.0;
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, th.cos(), -th.sin());
        let truth = truth_from_cam(&target, &eye_mm, &up) * off;

        let mut ph = physics()?;
        build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, false)?;
        let raw = render_board(&mut ph.client, &eye_m, &target, &up, &intr, &light, fov, 0.0)?;

        // 条件：(名字, 处理函数)
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("无模糊", raw.clone()),
            ("各向同性 σ0.8", gauss_blur(&raw, BW, BH, 0.8)),
            ("像散 σx1.2/σy0.4", blur_aniso(&raw, BW, BH, 1.2, 0.4)),
            ("像散 σx0.4/σy1.2", blur_aniso(&raw, BW, BH, 0.4, 1.2)),
            ("彗差 1.5px 沿u", blur_coma(&raw, BW, BH, 1.5, 0.0)),
            ("彗差 1.5px 沿v", blur_coma(&raw, BW, BH, 1.5, std::f64::consts::PI / 2.0)),
        ];

        for (name, gray) in cases {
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
            let res = match detect::detect_board(&gray, BW, BH, t) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let (est, rms, ang) = match detect::detect_and_solve(&frame, &cfg) {
                Ok(Some((e, _n, rms))) => {
                    let d = truth.inverse() * e;
                    (Some(e), rms, angle_deg(&d))
                }
                _ => (None, f64::NAN, f64::NAN),
            };
            let (mut sr, mut st) = (f64::NAN, f64::NAN);
            if let Some(est) = &est {
                let mut rs = Vec::new();
                let mut er = Vec::new();
                let mut et = Vec::new();
                for bp in &res.points {
                    let Some(uv0) = pnp::project(est, &[bp.x_mm, bp.y_mm, 0.0], &intr) else {
                        continue;
                    };
                    let du = bp.u - uv0[0];
                    let dv = bp.v - uv0[1];
                    let ru = uv0[0] - intr.cx;
                    let rv = uv0[1] - intr.cy;
                    let r = (ru * ru + rv * rv).sqrt().max(1e-9);
                    rs.push(r);
                    er.push((du * ru + dv * rv) / r);
                    et.push((-du * rv + dv * ru) / r);
                }
                sr = slope(&rs, &er);
                st = slope(&rs, &et);
            }
            o.push_str(&format!(
                "| {tilt:.0}° | {name} | {} | {rms:.3} | **{ang:.4}** | {:+.5} | {:+.5} |\n",
                res.blocks, sr, st
            ));
        }
    }

    o.push_str("\n**读法（按实测）**\n\n");
    o.push_str("1. **0°\"无模糊\"行的残差∝r ≈ −0.35**：这是**检测器自身的结构**（角点处边缘弯曲 + 梯度类\n");
    o.push_str("   算法在曲边上的已知偏差，文献 J-STAGE 2011 的曲率偏差同源），不是任何 PSF 造成的。\n");
    o.push_str("   10° 无模糊时该结构只有 +0.0005（斜视把它摊薄到 ~0）。\n");
    o.push_str("2. **各向同性 σ0.8 与\"像散 σx1.2/σy0.4\"都不改符号**（0° 仍 −0.354）：**σ 不是符号的来源**。\n");
    o.push_str("3. **非对称 PSF 能把 −0.354 打到 0 甚至翻正**（0° 视位）：\n");
    o.push_str("   - 像散 σx0.4/σy1.2 → **−0.00003**（54 块，检出无损失）\n");
    o.push_str("   - 彗差沿 v → **+0.00001**（翻正，54 块）\n");
    o.push_str("   → **PSF 的\"对称性\"确实是符号的开关**，这条与文献 arXiv 2410.13371 的结论一致。\n");
    o.push_str("4. **但量级还差 3~4 个数量级**：真机是 **+0.6**，这里最强只到 1e−4 量级。\n");
    o.push_str("   说明\"真机 +0.6\"要么需要更强的非对称（更严重的彗差/像散），要么另有来源\n");
    o.push_str("   （例如\"印刷边缘在不同位置的油墨扩散不同\"，这属于反照率不均而非 PSF）。\n");
    o.push_str("5. **副产品**：彗差沿 v 在 10° 把残差∝r 打回 **−0.328**（基线是 ~0）、Δ角 0.30°——\n");
    o.push_str("   强非对称 PSF 会把\"检测器结构残差\"在斜视位重新放大；且旧版\"0° 彗差沿v Δ角 2.42°、\n");
    o.push_str("   检出 46 块\"已不复现（`refine_pose` 改进后 54 块全检出、0.17°）——那是求解器伪影。\n\n");
    o.push_str("**局限**：像散/彗差用简化核（可分离高斯 / 单向指数），不是真正的 Seidel 波前积分；\n");
    o.push_str("但\"对称 vs 非对称\"这个二分是保真的。\n");
    Ok(o)
}

pub fn defocus(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t = &cfg.vision.target;
    let (cols, rows, sq_mm) = (t.cols as usize, t.rows as usize, t.square_mm);
    let fov = 2.0 * (BH as f64 / (2.0 * intr.fy)).atan() / DEG;
    let off = board_offset(cols, rows, sq_mm);
    let light = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };

    let dist = 272.0;
    // (σ 左, σ 右)：0 = 无模糊；0.4/1.2 = 轻度离焦梯度；0.2/2.0 = 强梯度
    let grads: [(f64, f64, &str); 4] = [
        (0.0, 0.0, "无模糊"),
        (0.4, 0.4, "全局 σ0.4"),
        (0.4, 1.2, "梯度 0.4→1.2"),
        (0.2, 2.0, "梯度 0.2→2.0"),
    ];

    let mut o = String::new();
    o.push_str("### 离焦梯度（位置相关 PSF）能否产生径向型残差\n\n");
    o.push_str("**动机**：真实镜头对**斜置的板**会一端在焦内、一端离焦（Scheimpflug），\n");
    o.push_str("这是**唯一在物理上必然随视位变化**、且从未被仿真的误差源。\n\n");
    o.push_str("| 视位 | 条件 | 检出 | rms(px) | Δ角(°) | 残差∝半径 r | 残差∝切向 |\n| --- | --- | --- | --- | --- | --- | --- |\n");

    for tilt in [0.0f64, 10.0, 20.0] {
        let th = tilt * DEG;
        let eye_m = na::Vector3::new(0.0, dist * th.sin() / 1000.0, dist * th.cos() / 1000.0);
        let eye_mm = eye_m * 1000.0;
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, th.cos(), -th.sin());
        let truth = truth_from_cam(&target, &eye_mm, &up) * off;

        let mut ph = physics()?;
        build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, false)?;
        // 渲染一次无模糊的基准图（G-buffer 精神：一次渲染、多次后处理）
        let raw = render_board(&mut ph.client, &eye_m, &target, &up, &intr, &light, fov, 0.0)?;

        for (s0, s1, name) in grads {
            let gray = blur_gradient(&raw, BW, BH, s0, s1);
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
            let res = match detect::detect_board(&gray, BW, BH, t) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let (est, rms, ang) = match detect::detect_and_solve(&frame, &cfg) {
                Ok(Some((e, _n, rms))) => {
                    let d = truth.inverse() * e;
                    (Some(e), rms, angle_deg(&d))
                }
                _ => (None, f64::NAN, f64::NAN),
            };

            // 残差的空间结构（残差 = 检出 − PnP 解的重投影，自洽、不依赖板系）
            let (mut sr, mut st) = (f64::NAN, f64::NAN);
            if let Some(est) = &est {
                let mut rs = Vec::new();
                let mut er = Vec::new();
                let mut et = Vec::new();
                for bp in &res.points {
                    let Some(uv0) = pnp::project(est, &[bp.x_mm, bp.y_mm, 0.0], &intr) else {
                        continue;
                    };
                    let du = bp.u - uv0[0];
                    let dv = bp.v - uv0[1];
                    let ru = uv0[0] - intr.cx;
                    let rv = uv0[1] - intr.cy;
                    let r = (ru * ru + rv * rv).sqrt().max(1e-9);
                    rs.push(r);
                    er.push((du * ru + dv * rv) / r); // 径向分量
                    et.push((-du * rv + dv * ru) / r); // 切向分量
                }
                sr = slope(&rs, &er);
                st = slope(&rs, &et);
            }

            o.push_str(&format!(
                "| {tilt:.0}° | {name} | {} | {rms:.3} | **{ang:.4}** | {:+.5} | {:+.5} |\n",
                res.blocks, sr, st
            ));
        }
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **`残差∝半径 r` 在 0° 恒为 −0.354（检测器结构），离焦梯度不改变它**；\n");
    o.push_str("   10°/20° 的斜率只在 1e−4~1e−3 量级、随梯度略变负——**旧版\"梯度把 −0.354 抹平到 0、\n");
    o.push_str("   径向形变被造出\"的读数不复现**（那是 `refine_pose` 改进前求解器的行为）。\n");
    o.push_str("   造径向形态的机制仍只有\"非对称 PSF\"（见 `asym`），不是离焦梯度。\n");
    o.push_str("2. **Δ角 随倾角放大仍然成立但幅度缩小**：梯度 0.4→1.2 在 10° 把 Δ角 从 0.185 推到 0.238、\n");
    o.push_str("   强梯度 0.2→2.0 到 0.308、20° 到 0.198（旧版 10° 0.85~1.00° 是求解器改进前的数）。\n");
    o.push_str("3. **全局 σ0.4 是参照**：全局模糊几乎不动 Δ角（0.19→0.19），梯度才动——\n");
    o.push_str("   \"位置相关\"仍是关键，这也是 Scheimpflug 与普通 PSF 的分水岭。\n");
    o.push_str("4. 残差斜率是**无量纲比例**（px 残差 / px 半径），量级 1e−3 意味着\"边到中心差 1px 的千分之一\"。\n\n");
    o.push_str("**局限**：σ 沿 x 线性变化是 Scheimpflug 的一阶近似；真实离焦还随视场角非线性变化，\n");
    o.push_str("且与光圈、对焦距离耦合。这里只回答\"位置相关模糊能不能造形状\"。\n");
    Ok(o)
}
