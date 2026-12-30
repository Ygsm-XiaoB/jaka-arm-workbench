//! 仿真灰度图像渲染通道（替代相机原始灰度图，供 `vision::detect::detect_and_solve` 检测/PnP 使用）。
//!
//! 输出与实机彩色流同口径的 8 位灰度图（默认 1280×800，BMP 落盘时命名
//! `frame_NNN_gray.bmp`，与 `Data_Warehouse` 实机批次的灰度图契约一致）：
//!
//! - **棋盘标定板**：按当前相机位姿/内参（含 Brown–Conrady 畸变）把板面投影成黑白格
//!   （2×2 超采样抗锯齿），板外是桌面背景灰度，并可叠加桌面上的板投影阴影。
//!   黑格相位与现场板一致（左下/左上黑、右下/右上白，`i+j` 偶为黑）。
//! - **其他形状**：用高度场渲染的深度/轮廓做简化朗伯明暗（不含真实材质与孔洞纹理）。
//! - **成像链**：可选曝光抖动、径向渐晕、线性光照渐变、局部高斯高光、高斯 PSF、
//!   传感器高斯噪声、JPEG 重编码（模拟 MJPG 压缩）；黑白电平与背景灰度可配置。
//!   高光位置由 `highlight_seed` 决定（同一视位固定），`highlight_mask()` 可让
//!   批次深度帧在同一 1280×800 像素栅格上联动失效。
//!
//! 相机模型与深度渲染一致：像素 `(u,v)` 的射线方向先用 `Intr640::undistort_px`
//! 反解成理想归一化坐标 `(x,y,1)`（相机局部系），世界方向 `pose.r * dc`；
//! 内参用 [`Intr640`]（640×400 基准，内部按目标分辨率缩放）。

use anyhow::{Context, Result};
use nalgebra as na;
use std::path::Path;

use crate::sim_lab::field::{render_shape_par, Intr640, Pose, ShapeKind, ShapeSpec};
use crate::sim_lab::rng::Rnd;

/// 相机灰度流（彩色口径）的宽高：与 config `vision.camera.width/height` 及内参标定口径一致。
pub const GRAY_W: usize = 1280;
pub const GRAY_H: usize = 800;

/// 高光联动阈值：`highlight_mask >= 此值` 的像素在深度帧里置无效（0）。
pub const HIGHLIGHT_LINK_MASK_MIN: f32 = 0.5;

/// 灰度图成像参数（相机光学/传感器/压缩链的统计近似；默认值贴近当前场景）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrayOpts {
    /// 光学低通（高斯模糊）σ，单位 px；0 = 不模糊
    pub blur_sigma_px: f64,
    /// 传感器噪声 σ，单位灰度 DN；0 = 无噪声
    pub noise_sigma_dn: f64,
    /// 黑格灰度 DN
    pub black_dn: f64,
    /// 白格灰度 DN
    pub white_dn: f64,
    /// 桌面/背景灰度 DN
    pub background_dn: f64,
    /// 径向渐晕强度 0..1（边缘相对中心变暗比例）
    pub vignette: f64,
    /// 线性光照渐变幅度（沿 x 方向，中心到边缘 ±gradient/2 的相对变化）
    pub gradient: f64,
    /// 棋盘板落在桌面上的投影阴影暗化比例 0..1
    pub shadow: f64,
    /// 局部高光峰值（DN，高斯叠加）
    pub highlight_dn: f64,
    /// 高光高斯 σ（px，按 1280 口径；其他宽度等比缩放）
    pub highlight_sigma_px: f64,
    /// 高光中心/曝光的固定随机种子（同视位固定高光位置）
    pub highlight_seed: u64,
    /// JPEG 质量：0=不压缩，1..=100 用 JPEG 重编码模拟 MJPG 压缩
    pub jpeg_quality: u8,
    /// 每帧曝光增益随机抖动幅度（相对值，0=关；0.03 ≈ 高斯 σ=3%）
    pub exposure_jitter: f64,
    /// 高光区域联动深度失效（批次链路使用；渲染只提供 mask / 饱和像素）
    pub link_highlight_depth: bool,
}

impl Default for GrayOpts {
    fn default() -> Self {
        // 默认值依据 `vision_calib/` 实机灰度图统计（handeye/plane_auto 共 68 张 + capture 抽样）：
        // 标定图黑格 p10≈30~50、亮格/背景 p95≈202~220、无 ≥245 饱和点；mean≈137~157、
        // center 比 outer 亮约 15~20%（场景+暗角混合）、3×3 区块左右/上下亮度差明显。
        Self {
            blur_sigma_px: 0.5,
            noise_sigma_dn: 2.0,
            black_dn: 45.0,
            white_dn: 215.0,
            background_dn: 150.0,
            vignette: 0.12,
            gradient: 0.10,
            shadow: 0.35,
            highlight_dn: 20.0,
            highlight_sigma_px: 28.0,
            highlight_seed: 20_261_228,
            jpeg_quality: 90,
            exposure_jitter: 0.03,
            link_highlight_depth: true,
        }
    }
}

/// 一帧灰度图（行优先，长度 = `w * h`）。
#[derive(Clone, Debug)]
pub struct GrayImage {
    pub w: usize,
    pub h: usize,
    pub gray: Vec<u8>,
}

impl GrayImage {
    pub fn len(&self) -> usize {
        self.gray.len()
    }
    pub fn is_empty(&self) -> bool {
        self.gray.is_empty()
    }
}

/// 高光高斯掩膜（0..1，峰值 1）：位置由 `opts.highlight_seed` 决定，与帧无关。
/// 批次用它让同一视位的深度帧在相同像素位置联动失效。
pub fn highlight_mask(opts: &GrayOpts, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    if opts.highlight_dn <= 0.0 || opts.highlight_sigma_px <= 0.0 {
        return out;
    }
    let w = w.max(1);
    let h = h.max(1);
    let mut rng = Rnd::new(opts.highlight_seed ^ 0x4849_4748_4C49_5453);
    let cx = (0.15 + 0.70 * rng.unit()) * w as f64;
    let cy = (0.15 + 0.70 * rng.unit()) * h as f64;
    let sigma = (opts.highlight_sigma_px * w as f64 / GRAY_W as f64).max(0.5);
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            let m = (-(dx * dx + dy * dy) * inv2s2).exp();
            out[y * w + x] = m as f32;
        }
    }
    out
}

/// 渲染一帧灰度图。
///
/// `seed` 用于噪声与曝光抖动随机流；`highlight` 位置来自 `opts.highlight_seed`。
/// `threads` 用于棋盘板解析投影与高度场明暗渲染的行块并行。
pub fn render_gray(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    opts: &GrayOpts,
    seed: u64,
    threads: usize,
) -> GrayImage {
    let w = w.max(1);
    let h = h.max(1);
    let mut buf: Vec<f64> = if spec.kind == ShapeKind::Checkerboard {
        render_checkerboard(spec, pose, intr, w, h, threads, opts)
    } else {
        render_shaded(spec, pose, intr, w, h, threads, opts)
            .into_iter()
            .map(|v| v as f64)
            .collect()
    };

    let mut rng = Rnd::new(seed ^ 0x4752_4159_5F4E_4F49);
    // 每帧曝光增益抖动（模拟自动曝光/增益误差）
    let gain = if opts.exposure_jitter > 0.0 {
        (1.0 + rng.normal() * opts.exposure_jitter).clamp(0.2, 3.0)
    } else {
        1.0
    };
    // 光照：径向渐晕 + 线性渐变 + 局部高光
    let hl = highlight_mask(opts, w, h);
    let (_, _, cx, cy) = intr.at(w, h);
    let hx = (w as f64 * 0.5).max(1.0);
    let hy = (h as f64 * 0.5).max(1.0);
    for y in 0..h {
        let yn = (y as f64 - cy) / hy;
        for x in 0..w {
            let i = y * w + x;
            let xn = (x as f64 - cx) / hx;
            let r2 = xn * xn + yn * yn;
            let illum = (1.0 + opts.gradient * xn) * (1.0 - opts.vignette * (r2 / 2.0).min(1.0));
            buf[i] = buf[i] * gain * illum + hl[i] as f64 * opts.highlight_dn;
        }
    }
    if opts.blur_sigma_px > 0.0 {
        blur_in_place(&mut buf, w, h, opts.blur_sigma_px);
    }
    if opts.noise_sigma_dn > 0.0 {
        for v in buf.iter_mut() {
            *v += rng.normal() * opts.noise_sigma_dn;
        }
    }
    let mut gray: Vec<u8> = buf
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    if opts.jpeg_quality > 0 {
        if let Some(j) = jpeg_roundtrip(&gray, w, h, opts.jpeg_quality) {
            gray = j;
        }
    }
    GrayImage { w, h, gray }
}

/// 棋盘标定板单行渲染：观测像素先按相机畸变反解成理想射线，再与板面 `z=g0` 求交；
/// 板外按桌面 `z=0` 求交并判断是否落在板投影阴影内（沿 +x/+y 偏移的平行光近似）。
fn render_checker_rows(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    v0: usize,
    v1: usize,
    out: &mut [f64],
    opts: &GrayOpts,
) {
    let ax = spec.rx();
    let ay = spec.ry();
    let g0 = spec.g0_mm;
    // 平行光在 x/y 方向偏移 / z 方向分量（与 render_shaded 的光照方向同侧）
    const LIGHT_SLOPE_X: f64 = 0.35;
    const LIGHT_SLOPE_Y: f64 = 0.25;
    let shadow_off = (g0 * LIGHT_SLOPE_X, g0 * LIGHT_SLOPE_Y);
    let table_lit = opts.background_dn;
    let table_shadow = opts.background_dn * (1.0 - opts.shadow.clamp(0.0, 1.0));
    const SS: usize = 2;
    for v in v0..v1 {
        for u in 0..w {
            let mut acc = 0.0;
            for sy in 0..SS {
                for sx in 0..SS {
                    // 2×2 子像素中心，围绕输出像素中心 (u, v)
                    let uu = u as f64 + (sx as f64 + 0.5) / SS as f64 - 0.5;
                    let vv = v as f64 + (sy as f64 + 0.5) / SS as f64 - 0.5;
                    let (nx, ny) = intr.undistort_px(uu, vv, w, h);
                    let dc = na::Vector3::new(nx, ny, 1.0);
                    let d = pose.r * dc;
                    let mut val = table_lit;
                    if d.z.abs() > 1e-12 {
                        let t = (g0 - pose.c.z) / d.z;
                        if t > 1e-6 {
                            let hit = pose.c + t * d;
                            if hit.x.abs() <= ax && hit.y.abs() <= ay {
                                val = if spec.checker_is_black(hit.x, hit.y) {
                                    opts.black_dn
                                } else {
                                    opts.white_dn
                                };
                            } else {
                                // 桌面命中：检查是否落在板沿光方向的投影内
                                let tt = if d.z.is_sign_negative() && d.z.abs() > 1e-12 {
                                    (0.0 - pose.c.z) / d.z
                                } else {
                                    -1.0
                                };
                                if tt > 1e-6 {
                                    let th = pose.c + tt * d;
                                    if (th.x - shadow_off.0).abs() <= ax
                                        && (th.y - shadow_off.1).abs() <= ay
                                    {
                                        val = table_shadow;
                                    }
                                }
                            }
                        }
                    }
                    acc += val;
                }
            }
            out[(v - v0) * w + u] = acc / (SS * SS) as f64;
        }
    }
}

fn render_checkerboard(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    opts: &GrayOpts,
) -> Vec<f64> {
    let mut out = vec![opts.background_dn; w * h];
    let nt = threads.max(1).min(h.max(1));
    if nt <= 1 {
        render_checker_rows(spec, pose, intr, w, h, 0, h, &mut out, opts);
        return out;
    }
    let rows_per = h.div_ceil(nt);
    std::thread::scope(|s| {
        let mut chunks = out.chunks_mut(rows_per * w);
        let mut v0 = 0usize;
        let mut handles = Vec::new();
        while let Some(chunk) = chunks.next() {
            let rows = chunk.len() / w;
            let start = v0;
            let end = (v0 + rows).min(h);
            v0 = end;
            handles.push(s.spawn(move || {
                render_checker_rows(spec, pose, intr, w, h, start, end, chunk, opts);
            }));
        }
        for hd in handles {
            let _ = hd.join();
        }
    });
    out
}

/// 非棋盘工件：高度场深度 + 简化朗伯明暗（相机局部系法向，光照从相机方向偏置）。
fn render_shaded(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    opts: &GrayOpts,
) -> Vec<u8> {
    let (view, _) = render_shape_par(spec, pose, intr, w, h, threads);
    let light = na::Vector3::new(-0.35, -0.25, -1.0).normalize();
    let work_base = opts.white_dn * 0.85;
    let table = opts.background_dn;
    let work_pt = |u: usize, v: usize| -> Option<na::Vector3<f64>> {
        let i = v * w + u;
        if view.kind[i] != 2 {
            return None;
        }
        let z = view.z[i] as f64;
        if !(z.is_finite() && z > 1e-6) {
            return None;
        }
        let (nx, ny) = intr.undistort_px(u as f64, v as f64, w, h);
        Some(na::Vector3::new(nx * z, ny * z, z))
    };
    let mut out = vec![0u8; w * h];
    for v in 0..h {
        for u in 0..w {
            let i = v * w + u;
            match view.kind[i] {
                2 => {
                    let n = match (
                        work_pt(u, v),
                        work_pt((u + 1).min(w - 1), v),
                        work_pt(u, (v + 1).min(h - 1)),
                    ) {
                        (Some(p), Some(pr), Some(pd)) => {
                            let du = pr - p;
                            let dv = pd - p;
                            let mut n = du.cross(&dv);
                            if n.norm() < 1e-12 {
                                na::Vector3::new(0.0, 0.0, -1.0)
                            } else {
                                if n.z > 0.0 {
                                    n = -n;
                                }
                                n.normalize()
                            }
                        }
                        _ => na::Vector3::new(0.0, 0.0, -1.0),
                    };
                    let ndl = n.dot(&light).max(0.0);
                    let shade = 0.35 + 0.65 * ndl;
                    out[i] = (work_base * shade).round().clamp(0.0, 255.0) as u8;
                }
                1 => out[i] = table.round().clamp(0.0, 255.0) as u8,
                _ => out[i] = 0,
            }
        }
    }
    out
}

/// 可分离高斯模糊（边缘夹取）。
fn blur_in_place(buf: &mut [f64], w: usize, h: usize, sigma: f64) {
    let sigma = sigma.max(1e-3);
    let radius = (3.0 * sigma).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0;
    for k in -radius..=radius {
        let v = (-(k * k) as f64 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in kernel.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for k in -radius..=radius {
                let xx = (x as isize + k).clamp(0, (w - 1) as isize) as usize;
                acc += buf[y * w + xx] * kernel[(k + radius) as usize];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for k in -radius..=radius {
                let yy = (y as isize + k).clamp(0, (h - 1) as isize) as usize;
                acc += tmp[yy * w + x] * kernel[(k + radius) as usize];
            }
            buf[y * w + x] = acc;
        }
    }
}

/// JPEG 编码→解码回灰度（模拟 MJPG 压缩伪影；失败则返回 None 使用原图）。
fn jpeg_roundtrip(gray: &[u8], w: usize, h: usize, quality: u8) -> Option<Vec<u8>> {
    let mut jpg = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg, quality);
    enc.encode(gray, w as u32, h as u32, image::ExtendedColorType::L8)
        .ok()?;
    let dec = image::load_from_memory(&jpg).ok()?;
    Some(dec.to_luma8().into_raw())
}

/// 保存 8 位灰度 BMP（文件名沿用实机契约 `frame_NNN_gray.bmp`）。
pub fn save_gray_bmp(path: &Path, img: &GrayImage) -> Result<()> {
    let im = image::GrayImage::from_raw(img.w as u32, img.h as u32, img.gray.clone())
        .context("灰度图尺寸与像素数不符")?;
    im.save_with_format(path, image::ImageFormat::Bmp)
        .with_context(|| format!("保存灰度图 {} 失败", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_lab::field::{shape_of, Intr640, ShapeKind};

    #[test]
    fn checkerboard_center_and_edges() {
        let spec = shape_of(ShapeKind::Checkerboard, 100.0);
        let intr = Intr640 {
            fx: 320.0,
            fy: 320.0,
            cx: 320.0,
            cy: 200.0,
            ..Default::default()
        };
        let pose = crate::sim_lab::field::pose_aim(spec.g0_mm, 320.0, 0.0, 0.0);
        let opts = GrayOpts {
            vignette: 0.0,
            gradient: 0.0,
            shadow: 0.0,
            highlight_dn: 0.0,
            jpeg_quality: 0,
            exposure_jitter: 0.0,
            // 关闭传感器噪声与 PSF：断言的是“无噪声时的背景灰度”，
            // 默认 noise_sigma_dn=2.0 时单个像素的随机噪声本来就可能超过 ±2 DN。
            noise_sigma_dn: 0.0,
            blur_sigma_px: 0.0,
            ..Default::default()
        };
        let img = render_gray(&spec, &pose, &intr, 640, 400, &opts, 1, 1);
        assert_eq!(img.gray.len(), 640 * 400);
        // 中心 4 格（12×9 格的中心在 2×2 格交点）应既有黑也有白
        let center = (0..400)
            .flat_map(|v| (0..640).map(move |u| (u, v)))
            .filter(|&(u, v)| (u as i64 - 320).abs() < 25 && (v as i64 - 200).abs() < 25)
            .map(|(u, v)| img.gray[v * 640 + u])
            .collect::<Vec<_>>();
        assert!(center.iter().any(|&g| g < 60));
        assert!(center.iter().any(|&g| g > 200));
        // 远处应是桌面背景（已关闭噪声、PSF、暗角、渐变、阴影、高光、曝光抖动与压缩）
        assert!((img.gray[0] as i32 - opts.background_dn as i32).abs() <= 2);
    }
}
