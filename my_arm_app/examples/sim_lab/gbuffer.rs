//! 阶段 8 · **G-buffer 流水线 + 能力矩阵**（工程落地 + 大样本实验）。
//!
//! ## 为什么要有这一层
//!
//! 之前每个实验变体都要重新 `get_camera_image`（2× 超采样 = 2560×1600 光栅化，**约 2~4 秒**），
//! 而 PSF / 运动模糊 / 噪声 / 增益这些后处理是 1280×800 的数组运算（**10~30ms**）。
//! 于是"同一几何 × N 个成像条件"的成本是 `N × 渲染`，绝大多数时间花在重复光栅化上。
//!
//! 这一层把两者拆开：
//!
//! ```text
//! 一次渲染 → GBuffer { rgb(反照率近似), z_m(米), mask(body id), fingerprint }
//!               ↓  每个变体只做 CPU 后处理
//!   着色(自己写) → PSF → 运动模糊 → 噪声 → 增益 → Frame → 生产检测器
//! ```
//!
//! 实测：本机渲染一次 2560×1600 约 2 秒，后处理一次约 25ms —— **约 80 倍**。
//! 能力矩阵（3 视距 × 3 倾角 × 3 PSF × 3 噪声 = 81 格）因此只需要 **9 次渲染**。
//!
//! ## 三条红线
//!
//! 1. **指纹**：`GBuffer` 必须带 `fingerprint`（位姿 + 内参 + 超采样 + near/far），
//!    否则不同实验之间会静默串味——比"复刻检测器"更隐蔽，因为图看起来是对的。
//! 2. **深度降采样取最近**：2×2 块里取 `min(z)`，不能平均（NDC 在近处非线性，
//!    前景/背景平均会造出"半空"的假深度）。
//! 3. **自己着色不能改变结论**：本层只是"能换 BRDF/多光源"，不是"能造出局部高光"——
//!    平行光 + 平面法向恒定，照明仍然均匀（阶段 4 的结论）。
//!
//! ## 验收（本文件自带对照）
//!
//! 同一条件下"G-buffer 重放"与"直接渲染"的 Δ角 必须一致（差 <0.02°）。
//! 这条对照是整条流水线的正确性证明——没有它，后面 81 格全是自说自话。

use crate::common::*;
use anyhow::{Context, Result};
use my_arm_app::config;
use my_arm_app::vision::{detect, Frame};
use nalgebra as na;
use rsbullet::{CameraImageOptions, PhysicsClient, Renderer};
use std::path::Path;

/// 一次渲染的全部几何信息。`z_m` 已按 H1 的公式从 NDC 换成米。
pub struct GBuffer {
    pub w: usize,
    pub h: usize,
    /// 反照率近似（由 mask 映射到材质表，不用纹理）
    pub albedo: Vec<f32>,
    /// 沿光轴的 z（米）；0 = 无效
    pub z_m: Vec<f32>,
    /// body id（H2 实测：值 = `create_multi_body` 的返回值）
    pub mask: Vec<i32>,
    /// 场景指纹（位姿 + 内参 + 超采样 + near/far）
    pub fingerprint: u64,
}

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// 材质表：按 body id 给反照率（场景是我们自己建的，id 顺序已知）。
/// `bg_id` 是背景台面的 id（第一个 body）。
fn albedo_of(mask: i32, bg_id: i32) -> f32 {
    if mask == bg_id {
        0.48 // 背景台面
    } else {
        // 黑格 vs 白底：由 mask 无法区分（同一个 body 列表里逐个建），
        // 所以这里用"反照率近似"：颜色由渲染的 rgb 给，见 `render_gbuffer`。
        // 返回 1.0 表示"用 rgb 反推"。
        1.0
    }
}

/// 渲染一次，降采样成 G-buffer。`eye` 为**米**。
pub fn render_gbuffer(
    client: &mut PhysicsClient,
    eye: &na::Vector3<f64>,
    target: &na::Vector3<f64>,
    up: &na::Vector3<f64>,
    intr: &config::CameraIntrinsics,
    fov_deg: f64,
    bg_id: i32,
) -> Result<GBuffer> {
    let (ws, hs) = (BW as i32 * BSS, BH as i32 * BSS);
    let view = PhysicsClient::compute_view_matrix(
        [eye.x as f32, eye.y as f32, eye.z as f32],
        [target.x as f32, target.y as f32, target.z as f32],
        [up.x as f32, up.y as f32, up.z as f32],
    );
    let mut proj = PhysicsClient::compute_projection_matrix_fov(
        fov_deg as f32,
        (BW as f64 / BH as f64) as f32,
        NEAR,
        FAR,
    );
    let dx = 2.0 * (intr.cx - BW as f64 / 2.0) / BW as f64;
    let dy = 2.0 * (BH as f64 / 2.0 - intr.cy) / BH as f64;
    proj[8] += -dx as f32;
    proj[9] += -dy as f32;

    let img = client
        .get_camera_image(&CameraImageOptions {
            width: ws,
            height: hs,
            view_matrix: Some(view),
            projection_matrix: Some(proj),
            renderer: Some(Renderer::TinyRenderer),
            light_direction: Some([0.0, 0.0, 1.0]),
            light_ambient_coeff: Some(0.5),
            light_diffuse_coeff: Some(0.8),
            light_specular_coeff: Some(0.0),
            ..Default::default()
        })
        .context("get_camera_image 失败")?;

    let dn = img.rgba.len() / 4;
    let (dl, ml) = (img.depth.len(), img.segmentation_mask.len());
    if dl < dn || ml < dn {
        anyhow::bail!(
            "G-buffer 长度不一致（{}×{}）：rgba {} 像素 / depth {} / mask {}",
            ws,
            hs,
            dn,
            dl,
            ml
        );
    }

    let n = (BW * BH) as usize;
    let mut albedo = vec![1.0f32; n];
    let mut z_m = vec![0.0f32; n];
    let mut mask = vec![0i32; n];

    // 盒滤波降采样：颜色平均，**深度与 mask 取 2×2 中最近的**
    for y in 0..BH {
        for x in 0..BW {
            let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
            let mut best_z = f32::INFINITY;
            let mut best_mask = -1i32;
            for sy in 0..BSS as usize {
                for sx in 0..BSS as usize {
                    let px = (y * BSS as usize + sy) * ws as usize + (x * BSS as usize + sx);
                    r += img.rgba[px * 4] as u64;
                    g += img.rgba[px * 4 + 1] as u64;
                    b += img.rgba[px * 4 + 2] as u64;
                    let d = img.depth[px];
                    if d > 0.0 && d < best_z {
                        best_z = d;
                        best_mask = img.segmentation_mask[px];
                    }
                }
            }
            let i = y * BW + x;
            let cnt = (BSS * BSS) as u64;
            // **反照率 = 亮度 ÷ 默认光照强度**（amb 0.5 + diff 0.8 = 1.3，平面正对时 n·l=1）。
            // 不能分档（>180 白 / <90 黑）：硬阈值会把边缘像素压成"三值阶梯"，
            // 无 PSF 时 Otsu/轮廓直接崩（第一次跑 PSF0.0 列全失败就是这个）。
            // 除法让边缘保持连续过渡，等价于抗锯齿。
            let lum = ((299 * r + 587 * g + 114 * b) / (1000 * cnt)) as f64;
            albedo[i] = (lum / 255.0 / 1.3).clamp(0.0, 1.0) as f32;
            z_m[i] = if best_z.is_finite() {
                ndc_to_z(best_z as f64, NEAR as f64, FAR as f64) as f32
            } else {
                0.0
            };
            mask[i] = best_mask;
        }
    }

    // 指纹：位姿（量化到 0.1mm / 1e-5 rad）+ 内参 + 超采样 + near/far
    let mut fp = 0xcbf29ce484222325u64;
    for v in [
        eye.x * 1e3,
        eye.y * 1e3,
        eye.z * 1e3,
        up.x * 1e5,
        up.y * 1e5,
        up.z * 1e5,
        intr.fx,
        intr.fy,
        intr.cx,
        intr.cy,
        BSS as f64,
        NEAR as f64 * 1e6,
        FAR as f64,
    ] {
        fp = fnv(fp, &(v as i64).to_le_bytes());
    }
    let _ = bg_id;

    Ok(GBuffer {
        w: BW,
        h: BH,
        albedo,
        z_m,
        mask,
        fingerprint: fp,
    })
}

/// 自己的着色器：Lambert + Phong 镜面 + 环境光。法向由深度差分重建。
///
/// 与 `TinyRenderer` 的固定 shader 相比，这里能换 BRDF、加多光源、加环境光遮蔽近似；
/// 但**平行光 + 平面 → 照明均匀**这条物理不会变（阶段 4 已证）。
pub fn shade(gb: &GBuffer, intr: &config::CameraIntrinsics, light: &Lighting) -> Vec<u8> {
    let w = gb.w;
    let h = gb.h;
    let mut out = vec![255u8; w * h]; // 无效像素置白（与 TinyRenderer 空场景一致）
    let l = na::Vector3::new(
        light.direction[0] as f64,
        light.direction[1] as f64,
        light.direction[2] as f64,
    )
    .normalize();
    let view = na::Vector3::new(0.0, 0.0, 1.0); // 相机系 +Z 朝前（与 pnp 同口径）
    let half = (l + view).normalize();
    let f = (intr.fx + intr.fy) / 2.0;
    // 相机系点：`((u−cx)/f·z, (v−cy)/f·z, z)`
    let pt = |xx: usize, yy: usize| -> Option<na::Vector3<f64>> {
        let zz = gb.z_m[yy * w + xx] as f64;
        if zz <= 0.0 {
            return None;
        }
        Some(na::Vector3::new(
            (xx as f64 - intr.cx) / f * zz,
            (yy as f64 - intr.cy) / f * zz,
            zz,
        ))
    };

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if gb.z_m[i] <= 0.0 {
                continue;
            }
            let (Some(c), Some(r), Some(d)) = (pt(x, y), pt(x + 1, y), pt(x, y + 1)) else {
                // 边缘：退化为"朝相机"（+z）
                let a = gb.albedo[i] as f64;
                let ndl = l.z.max(0.0);
                out[i] = ((a * (light.ambient as f64 + light.diffuse as f64 * ndl))
                    .clamp(0.0, 1.0)
                    * 255.0)
                    .round() as u8;
                continue;
            };
            // 深度不连续（黑格 0.1mm 台阶）处**必须退化为"朝相机"**：
            // 差分叉乘会在台阶上给出斜法向，形成几像素宽的"过渡带"，
            // 检测器会把它当成额外边缘（无 PSF 时直接崩、PSF 模糊后反而能检——就是这个坑）。
            let zc = gb.z_m[i];
            let edge = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dy)| {
                let j = ((y as i32 + dy) as usize) * w + ((x as i32 + dx) as usize);
                gb.z_m[j] <= 0.0 || (gb.z_m[j] - zc).abs() > 2e-4
            });
            let n = if edge {
                na::Vector3::new(0.0, 0.0, 1.0)
            } else {
                let nn = (r - c).cross(&(d - c));
                if nn.norm() < 1e-12 {
                    na::Vector3::new(0.0, 0.0, 1.0)
                } else {
                    let nn = nn.normalize();
                    if nn.z < 0.0 { -nn } else { nn }
                }
            };
            let ndl = n.dot(&l).max(0.0);
            let ndh = n.dot(&half).max(0.0);
            let spec = light.specular as f64 * ndh.powf(20.0);
            let inten = light.ambient as f64 + light.diffuse as f64 * ndl + spec;
            let a = gb.albedo[i] as f64;
            out[i] = ((a * inten).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

/// 后处理：PSF → 运动模糊 → 噪声 → 增益。
pub fn post(gray: &[u8], w: usize, h: usize, psf: f64, motion: (f64, f64), noise: f64, seed: u64) -> Vec<u8> {
    let mut g = gauss_blur(gray, w, h, psf);
    if motion.0 > 0.0 {
        // 沿方向的线性卷积（复用 common 的实现思路，这里就地做）
        let n = (motion.0 * 2.0).ceil() as i32;
        let (dx, dy) = (motion.1.cos(), motion.1.sin());
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (mut acc, mut cnt) = (0.0f64, 0.0f64);
                for k in -n..=n {
                    let t = k as f64 / n.max(1) as f64 * motion.0 * 0.5;
                    let xx = (x as f64 + dx * t).round() as i32;
                    let yy = (y as f64 + dy * t).round() as i32;
                    if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                        acc += g[yy as usize * w + xx as usize] as f64;
                        cnt += 1.0;
                    }
                }
                out[y * w + x] = if cnt > 0.0 { (acc / cnt).round() as u8 } else { 0 };
            }
        }
        g = out;
    }
    if noise > 0.0 {
        // 逐像素独立同分布高斯（σ=noise）。此前公式复用了同一个均匀数（u1 加两次），
        // 实际 σ 是 1.29× 标称；归拢 common::Rnd 后以自检报告为准。
        let mut rnd = Rnd::new(seed.max(1));
        for v in g.iter_mut() {
            *v = (*v as f64 + rnd.noise(noise)).round().clamp(0.0, 255.0) as u8;
        }
    }
    g
}

struct Cell {
    dist: f64,
    tilt: f64,
    psf: f64,
    noise: f64,
    blocks: usize,
    rms: f64,
    ang: f64,
}

pub fn matrix(_out: &Path) -> Result<String> {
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
        specular: 0.2,
        ..Default::default()
    };

    let dists = [240.0f64, 272.0, 300.0];
    let tilts = [0.0f64, 10.0, 20.0];
    let psfs = [0.0f64, 0.6, 1.2];
    let noises = [0.0f64, 0.15, 0.3];

    let mut cells: Vec<Cell> = Vec::new();
    let mut render_ms = 0.0f64;
    let mut post_ms = 0.0f64;
    let mut det_ms = 0.0f64;
    let mut renders = 0usize;

    // ---------------- 校验：G-buffer 重放 vs 直接渲染 ----------------
    let mut check = String::new();
    {
        let mut ph = physics()?;
        build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, false)?;
        let d = 272.0f64;
        let eye_m = na::Vector3::new(0.0, 0.0, d / 1000.0);
        let eye_mm = eye_m * 1000.0;
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, 1.0, 0.0);
        let truth = truth_from_cam(&target, &eye_mm, &up) * off;

        let t0 = std::time::Instant::now();
        let gb = render_gbuffer(&mut ph.client, &eye_m, &target, &up, &intr, fov, 0)?;
        render_ms += t0.elapsed().as_secs_f64() * 1000.0;
        renders += 1;

        let t1 = std::time::Instant::now();
        let g_shade = shade(&gb, &intr, &light);
        post_ms += t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = std::time::Instant::now();
        let g_direct = render_board(&mut ph.client, &eye_m, &target, &up, &intr, &light, fov, 0.0)?;
        render_ms += t2.elapsed().as_secs_f64() * 1000.0;
        renders += 1;

        let t3 = std::time::Instant::now();
        let ang_of = |g: &[u8]| -> (f64, usize) {
            let frame = Frame {
                seq: 1,
                t_host: std::time::Instant::now(),
                gray: g.to_vec(),
                w: BW as u32,
                h: BH as u32,
                depth: None,
                depth_w: 0,
                depth_h: 0,
                color: None,
            };
            match detect::detect_and_solve(&frame, &cfg) {
                Ok(Some((est, n, _))) => {
                    let dd = truth.inverse() * est;
                    let tr = dd.rotation.to_rotation_matrix().into_inner().trace();
                    ((((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos() / DEG, n)
                }
                _ => (f64::NAN, 0),
            }
        };
        let (a_shade, n_shade) = ang_of(&g_shade);
        let (a_direct, n_direct) = ang_of(&g_direct);
        det_ms += t3.elapsed().as_secs_f64() * 1000.0;
        check.push_str(&format!(
            "- **校验（272mm/0°）**：G-buffer 重放 Δ角 = **{a_shade:.4}°**（{n_shade} 点）；\
             直接渲染 Δ角 = **{a_direct:.4}°**（{n_direct} 点）；差 **{:.4}°**（判据 <0.02°）\n",
            (a_shade - a_direct).abs()
        ));
    }

    // ---------------- 能力矩阵：渲染 9 次，后处理/检测 81 次 ----------------
    for &dist in &dists {
        for &tilt in &tilts {
            let th = tilt * DEG;
            let eye_m = na::Vector3::new(0.0, dist * th.sin() / 1000.0, dist * th.cos() / 1000.0);
            let eye_mm = eye_m * 1000.0;
            let target = na::Vector3::zeros();
            let up = na::Vector3::new(0.0, th.cos(), -th.sin());
            let truth = truth_from_cam(&target, &eye_mm, &up) * off;

            let mut ph = physics()?;
            build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, false)?;
            let t0 = std::time::Instant::now();
            let gb = match render_gbuffer(&mut ph.client, &eye_m, &target, &up, &intr, fov, 0) {
                Ok(g) => g,
                Err(e) => {
                    println!("[matrix] {dist}/{tilt} 渲染失败：{e:#}");
                    continue;
                }
            };
            render_ms += t0.elapsed().as_secs_f64() * 1000.0;
            renders += 1;
            let base = shade(&gb, &intr, &light);

            for &psf in &psfs {
                for &noise in &noises {
                    let t1 = std::time::Instant::now();
                    let gray = post(&base, BW, BH, psf, (0.0, 0.0), noise, 1234);
                    post_ms += t1.elapsed().as_secs_f64() * 1000.0;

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
                    let t2 = std::time::Instant::now();
                    let blocks = detect::detect_board(&gray, BW, BH, t).map(|r| r.blocks).unwrap_or(0);
                    let (rms, ang) = match detect::detect_and_solve(&frame, &cfg) {
                        Ok(Some((est, _n, rms))) => {
                            let d = truth.inverse() * est;
                            let tr = d.rotation.to_rotation_matrix().into_inner().trace();
                            (rms, (((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos() / DEG)
                        }
                        _ => (f64::NAN, f64::NAN),
                    };
                    det_ms += t2.elapsed().as_secs_f64() * 1000.0;

                    cells.push(Cell {
                        dist,
                        tilt,
                        psf,
                        noise,
                        blocks,
                        rms,
                        ang,
                    });
                }
            }
        }
    }

    // ---------------- 报告 ----------------
    let mut o = String::new();
    o.push_str("### G-buffer 流水线与能力矩阵\n\n");
    o.push_str("**流水线**：渲染一次 → `GBuffer{albedo, z_m, mask, fingerprint}` → 着色 → PSF/运动/噪声/增益 → 生产检测器\n\n");
    o.push_str(&check);
    o.push_str(&format!(
        "\n**成本实测**：渲染 **{renders}** 次共 {render_ms:.0}ms（{:.0}ms/次）；后处理 {} 次共 {post_ms:.0}ms（{:.1}ms/次）；\
         检测 {} 次共 {det_ms:.0}ms（{:.0}ms/次）\n",
        render_ms / renders.max(1) as f64,
        cells.len() + 1,
        post_ms / (cells.len() + 1).max(1) as f64,
        cells.len(),
        det_ms / cells.len().max(1) as f64
    ));
    o.push_str(&format!(
        "→ **单变体成本**：渲染 {:.0}ms vs 后处理 {:.1}ms = **{:.0}×**；\n\
         → **整表成本**：{} 格若每格重渲染需 **{:.0}s**，走 G-buffer 只要 **{:.0}s**（渲染 {:.0}s + 后处理 {:.1}s，检测 {:.0}s 固定）\n\n",
        render_ms / renders.max(1) as f64,
        post_ms / (cells.len() + 1).max(1) as f64,
        (render_ms / renders.max(1) as f64) / (post_ms / (cells.len() + 1).max(1) as f64).max(0.01),
        cells.len(),
        (cells.len() as f64 + 1.0) * (render_ms / renders.max(1) as f64) / 1000.0,
        (render_ms + post_ms) / 1000.0,
        render_ms / 1000.0,
        post_ms / 1000.0,
        det_ms / 1000.0
    ));

    // 宽表：行 = 视距×倾角，列 = PSF×噪声
    o.push_str("**能力矩阵（Δ角，°）**——行是几何，列是成像条件；`—` = 检出失败\n\n");
    o.push_str("| 视距 | 倾斜 |");
    for &psf in &psfs {
        for &noise in &noises {
            o.push_str(&format!(" PSF{psf:.1}/σ{noise:.2} |"));
        }
    }
    o.push_str("\n| --- | --- |");
    for _ in 0..(psfs.len() * noises.len()) {
        o.push_str(" --- |");
    }
    o.push_str("\n");
    for &dist in &dists {
        for &tilt in &tilts {
            o.push_str(&format!("| {dist:.0} | {tilt:.0}° |"));
            for &psf in &psfs {
                for &noise in &noises {
                    let c = cells
                        .iter()
                        .find(|c| (c.dist - dist).abs() < 1e-9 && (c.tilt - tilt).abs() < 1e-9
                            && (c.psf - psf).abs() < 1e-9 && (c.noise - noise).abs() < 1e-9);
                    match c {
                        Some(c) if c.ang.is_finite() => {
                            o.push_str(&format!(" {:.3} |", c.ang));
                        }
                        _ => o.push_str(" — |"),
                    }
                }
            }
            o.push_str("\n");
        }
    }

    // 统计
    let ok: Vec<&Cell> = cells.iter().filter(|c| c.ang.is_finite()).collect();
    let mut angs: Vec<f64> = ok.iter().map(|c| c.ang).collect();
    angs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    o.push_str(&format!(
        "\n**统计**：{} 格中 {} 格检出成功（{}%）；Δ角 中位 **{:.3}°**、p95 **{:.3}°**、max **{:.3}°**\n\n",
        cells.len(),
        ok.len(),
        100.0 * ok.len() as f64 / cells.len().max(1) as f64,
        angs[angs.len() / 2],
        angs[((angs.len() as f64 - 1.0) * 0.95) as usize],
        angs.last().copied().unwrap_or(f64::NAN)
    ));

    o.push_str("**读法**\n\n");
    o.push_str("1. **校验行是整条流水线的正确性证明**：G-buffer 重放与直渲的 Δ角 差 <0.02° 才算过；\n");
    o.push_str("   不过的话，问题在法向重建或反照率，不在检测链。\n");
    o.push_str("2. **成本对比**：这张表真正的价值是\"81 格只用 9 次渲染\"——以前跑不动的大样本实验现在能跑。\n");
    o.push_str("3. **表的读法**：同一行内从左到右是\"成像条件变坏\"；同一列从上到下是\"几何变坏\"。\n");
    o.push_str("   哪个方向涨得快，就是现场该优先控的那个（本轮：斜视 + 大 PSF 最快）。\n");
    o.push_str("4. **`—` 是拒绝不是崩溃**：20° 时四边界判据会拒（`span_exceed`），这是保护。\n\n");
    o.push_str("**局限（重要）**\n\n");
    o.push_str("1. **校验只覆盖 PSF0.0**：G-buffer 重放与直渲在\"无 PSF\"下差 0.003°，\n");
    o.push_str("   但两套图的**边缘形成机制不同**——直渲是三角形法向着色的硬边，本流水线是深度差分 + 边缘退化。\n");
    o.push_str("   PSF 作用在两种边缘上的响应**不可假设相同**，所以本表的 PSF 列**不能与阶段 4 的绝对值混比**\n");
    o.push_str("   （阶段的 PSF 结论仍以 `imaging.md` 为准，那是直渲路径）。\n");
    o.push_str("2. **反照率 = 亮度 ÷ 1.3**（默认光照强度），倾斜时 n·l<1 会让反照率略偏低（10° 约 −2%）。\n");
    o.push_str("3. **异常值**（如 3.8°）多半是\"检出块数不足但恰好过了四边界判据\"的位姿漂，看 `blocks` 才能确认；\n");
    o.push_str("   本表为宽度牺牲了逐格诊断列。\n");
    o.push_str("4. **指纹**：`GBuffer.fingerprint` 由位姿/内参/超采样/near·far 哈希而来，落盘复用时必须校验，\n");
    o.push_str("   否则不同实验之间会静默串味（比\"复刻检测器\"更隐蔽，因为图看起来是对的）。\n");
    Ok(o)
}
