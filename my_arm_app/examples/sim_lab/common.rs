//! 仿真实验工具的公共层：出图、区域统计、场景构件。
//!
//! **两条实验纪律**（踩过就废，见 `技术文档/附录L_仿真实验方法与能力边界.md`）：
//! 1. **空场景是纯白 255**：任何"全图统计"都会被背景掩盖，判据一律按
//!    `segmentation_mask` 分区。
//! 2. **`depth` 不是米**（本工具阶段 1 实测）：它是 **[0,1] 的 NDC 深度**，
//!    必须按 `near/far` 反算成沿光轴的 z。直接用当米会错 3~4 倍。

use anyhow::{Context, Result};
use nalgebra as na;
use robot_behavior::behavior::*;
use rsbullet::{
    CameraImageOptions, Mode, MultiBodyBase, MultiBodyCreateOptions, PhysicsClient, Renderer,
    RsBullet, VisualGeometry, VisualId, VisualShapeOptions,
};
use std::path::Path;

pub type Iso = na::Isometry3<f64>;

pub const NEAR: f32 = 0.001;
pub const FAR: f32 = 5.0;

// ==========================================================================
// 出图结果
// ==========================================================================

pub struct Shot {
    pub w: i32,
    pub h: i32,
    pub rgba: Vec<u8>,
    pub depth: Vec<f32>,
    pub mask: Vec<i32>,
}

impl Shot {
    /// 以 rgba 的长度为准（`w×h` 与三个缓冲长度**可能不一致**）。
    pub fn n(&self) -> usize {
        self.rgba.len() / 4
    }

    /// 三个缓冲的最小长度 —— 所有按下标的循环都只用它。
    pub fn safe_n(&self) -> usize {
        self.n().min(self.depth.len()).min(self.mask.len())
    }

    pub fn lens(&self) -> String {
        format!(
            "w×h = {}×{}（{}），rgba {} / depth {} / mask {}",
            self.w,
            self.h,
            (self.w as i64) * (self.h as i64),
            self.rgba.len(),
            self.depth.len(),
            self.mask.len()
        )
    }

    /// Rec.601 亮度 —— 与真机彩色流解码成灰度走的是同一档。
    pub fn gray(&self) -> Vec<u8> {
        let n = self.n();
        let mut g = vec![0u8; n];
        for i in 0..n {
            let (r, gg, b) = (
                self.rgba[i * 4] as u64,
                self.rgba[i * 4 + 1] as u64,
                self.rgba[i * 4 + 2] as u64,
            );
            g[i] = ((299 * r + 587 * gg + 114 * b) / 1000) as u8;
        }
        g
    }

    /// 按 `segmentation_mask` 分区统计（**所有判据都走这里**）。
    pub fn region(&self, g: &[u8], mask_val: i32) -> Region {
        let n = self.safe_n().min(g.len());
        let mut px = Vec::new();
        for i in 0..n {
            if self.mask[i] == mask_val {
                let x = if self.w > 0 { (i as i32) % self.w } else { 0 };
                let y = if self.w > 0 { (i as i32) / self.w } else { 0 };
                px.push(Px {
                    d: self.depth[i] as f64,
                    g: g[i] as f64,
                    x,
                    y,
                });
            }
        }
        Region::from_px(&px)
    }

    /// 全图深度统计（只看值域，不用于判据）。
    pub fn depth_global(&self) -> (f64, f64, f64, f64) {
        let mut v: Vec<f64> = self
            .depth
            .iter()
            .map(|&x| x as f64)
            .filter(|x| x.is_finite())
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if v.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        (v[0], *v.last().unwrap(), quantile(&v, 0.50), quantile(&v, 0.99))
    }

    pub fn mask_counts(&self) -> std::collections::BTreeMap<i32, usize> {
        let mut m = std::collections::BTreeMap::new();
        for &x in &self.mask {
            *m.entry(x).or_insert(0) += 1;
        }
        m
    }
}

struct Px {
    d: f64,
    g: f64,
    x: i32,
    y: i32,
}

pub struct Region {
    pub count: usize,
    pub depth_med: f64,
    pub depth_min: f64,
    pub depth_max: f64,
    pub gray_med: f64,
    pub gray_max: f64,
    pub gray_mean: f64,
    /// 高光像素数（灰度 > 200）
    pub hot: usize,
    /// 区域内最亮像素的质心（阈值 = 该区域 max×0.9）
    pub bright_centroid: (f64, f64),
}

impl Region {
    fn from_px(px: &[Px]) -> Self {
        if px.is_empty() {
            return Self {
                count: 0,
                depth_med: f64::NAN,
                depth_min: f64::NAN,
                depth_max: f64::NAN,
                gray_med: f64::NAN,
                gray_max: f64::NAN,
                gray_mean: f64::NAN,
                hot: 0,
                bright_centroid: (f64::NAN, f64::NAN),
            };
        }
        let mut ds: Vec<f64> = px.iter().map(|p| p.d).collect();
        let mut gs: Vec<f64> = px.iter().map(|p| p.g).collect();
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        gs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let gmax = *gs.last().unwrap();
        let thr = (gmax * 0.9).max(1.0);
        let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
        for p in px {
            if p.g >= thr {
                sw += p.g;
                sx += p.g * p.x as f64;
                sy += p.g * p.y as f64;
            }
        }
        let centroid = if sw > 0.0 {
            (sx / sw, sy / sw)
        } else {
            (f64::NAN, f64::NAN)
        };
        Self {
            count: px.len(),
            depth_med: quantile(&ds, 0.50),
            depth_min: ds[0],
            depth_max: *ds.last().unwrap(),
            gray_med: quantile(&gs, 0.50),
            gray_max: gmax,
            gray_mean: gs.iter().sum::<f64>() / gs.len() as f64,
            hot: gs.iter().filter(|&&x| x > 200.0).count(),
            bright_centroid: centroid,
        }
    }
}

pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

// ==========================================================================
// 随机源（全工具唯一一份实现，别在实验文件里再复制）
// ==========================================================================

/// 统一随机源：64 位 LCG（53 位均匀输出）+ Box-Muller 高斯。
///
/// **纪律**（两类事故换来的，都"看起来像真实系统效应"）：
/// - 取值范围曾写成 `[−1,0)`，均值 −0.5 → 每次加噪带 −2.6σ 恒定偏置且随 σ 线性增长；
/// - 噪声系数曾按"三项均匀和"想当然归一，实际注入 1.73×/0.58×/1.29×/0.71× 标称 σ。
/// 因此：**改任何一行后先跑 `sim_lab rn`**——1e6 样本实测均值/标准差/相关系数，
/// 全部过线才允许进实验；报告与判据写在 `rn_report`。
pub struct Rnd(pub u64);

impl Rnd {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// 均匀 `[0,1)`：取**高 53 位**（`>> 11`）。直接截低位当 `(u,v)` 有短周期相关。
    pub fn unit(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 标准正态（Box-Muller 的 cos 分量）。
    pub fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(1e-12);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// 零均值高斯噪声，**实际标准差 = `s`**。
    pub fn noise(&mut self, s: f64) -> f64 {
        self.normal() * s
    }

    /// 一次 Box-Muller 产出**相互独立**的 `(nx·s, ny·s)`——像素 `u/v` 注入专用：
    /// cos/sin 共轭对天然独立。此前用"双独立流"绕开单流相关性，现收敛到这一个入口。
    pub fn noise_uv(&mut self, s: f64) -> (f64, f64) {
        let u1 = self.unit().max(1e-12);
        let u2 = self.unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        (r * th.cos() * s, r * th.sin() * s)
    }
}

/// 随机源自检报告（`sim_lab rn`）：均值 / 标准差 / 极值 / 相关系数的**实测**。
pub fn rn_report() -> String {
    let n = 1_000_000usize;
    let mut r = Rnd::new(0x5EED_1234);
    let (mut s, mut s2, mut lo, mut hi) = (0.0f64, 0.0f64, f64::MAX, f64::MIN);
    for _ in 0..n {
        let x = r.noise(1.0);
        s += x;
        s2 += x * x;
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let mean = s / n as f64;
    let sd = (s2 / n as f64 - mean * mean).sqrt();

    let mut r2 = Rnd::new(0x5EED_1234);
    let (mut su, mut sv, mut suu, mut svv, mut suv) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for _ in 0..n {
        let (x, y) = r2.noise_uv(1.0);
        su += x;
        sv += y;
        suu += x * x;
        svv += y * y;
        suv += x * y;
    }
    let (mu, mv) = (su / n as f64, sv / n as f64);
    let vu = suu / n as f64 - mu * mu;
    let vv = svv / n as f64 - mv * mv;
    let corr = suv / n as f64 / (vu.sqrt() * vv.sqrt());

    let mut r3 = Rnd::new(99);
    let (mut sum_u, mut umin, mut umax) = (0.0f64, f64::MAX, f64::MIN);
    for _ in 0..n {
        let u = r3.unit();
        sum_u += u;
        umin = umin.min(u);
        umax = umax.max(u);
    }
    let um = sum_u / n as f64;
    let u_lo = umin.abs().min(1e-9);
    let u_hi_gap = (1.0 - umax).max(0.0);

    format!(
        "### 随机源自检（{n} 样本/项）\n\n\
         | 量 | 实测 | 判据 |\n| --- | --- | --- |\n\
         | `noise(1)` 均值 | {mean:+.5} | abs < 0.005 |\n\
         | `noise(1)` 标准差 | {sd:.5} | 1 ± 0.01 |\n\
         | `noise(1)` 极值 | {lo:.2} / {hi:.2} | 约 ±4.5~5.0 |\n\
         | `noise_uv` 分量相关系数 | {corr:+.5} | abs < 0.01 |\n\
         | `noise_uv` 分量标准差 | {:.5} / {:.5} | 1 ± 0.01 |\n\
         | `unit` 均值 | {um:.6} | 0.5 ± 0.005 |\n\
         | `unit` 极值 | {u_lo:.2e} / {u_hi_gap:.2e}（距 0 / 距 1） | 都 > 0 且 < 1 |\n\n\
         > 红线：改 `Rnd` 实现后先重跑本自检，全部过线才允许进实验。\n",
        vu.sqrt(),
        vv.sqrt()
    )
}

// ==========================================================================
// 深度换算：NDC [0,1] → 沿光轴 z（米）
// ==========================================================================

/// Bullet 的 `img.depth` 是 **NDC 深度映射到 [0,1]**，不是米。
///
/// 透视投影里 `z_ndc = (f+n)/(f-n) + 2fn/((f-n)·(−z))`，而缓冲里存的是
/// `d01 = (z_ndc + 1)/2`。反解：
///
/// ```text
/// z = 2·f·n / ( (f+n) − (2·d01 − 1)·(f−n) )
/// ```
pub fn ndc_to_z(d01: f64, near: f64, far: f64) -> f64 {
    let z_ndc = 2.0 * d01 - 1.0;
    let denom = (far + near) - z_ndc * (far - near);
    if denom.abs() < 1e-12 {
        f64::NAN
    } else {
        2.0 * far * near / denom
    }
}

/// 反过来：z（米）→ 缓冲里的 d01，用来验证换算。
pub fn z_to_ndc(z: f64, near: f64, far: f64) -> f64 {
    let z_ndc = (far + near) / (far - near) + 2.0 * far * near / ((far - near) * (-z));
    (z_ndc + 1.0) / 2.0
}

// ==========================================================================
// 场景构件
// ==========================================================================

pub fn physics() -> Result<RsBullet> {
    let mut physics = RsBullet::new(Mode::Direct)?;
    physics.set_gravity([0.0, 0.0, 0.0])?;
    Ok(physics)
}

pub fn pose(x: f64, y: f64, z: f64) -> Iso {
    let mut m = Iso::identity();
    m.translation.vector = na::Vector3::new(x, y, z);
    m
}

pub fn add_vis(
    client: &mut PhysicsClient,
    geo: &VisualGeometry,
    p: Iso,
    rgba: [f64; 4],
    material_specular: [f64; 3],
) -> Result<i32> {
    let vis = client.create_visual_shape(
        geo,
        Some(VisualShapeOptions {
            rgba,
            specular: material_specular,
            ..Default::default()
        }),
    )?;
    let body = client.create_multi_body(&MultiBodyCreateOptions {
        base: MultiBodyBase {
            mass: 0.0,
            pose: p,
            visual_shape: VisualId(vis),
            ..Default::default()
        },
        ..Default::default()
    })?;
    Ok(body)
}

pub struct Cam {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov_deg: f64,
}

impl Cam {
    pub fn front() -> Self {
        Self {
            eye: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 45.0,
        }
    }
}

#[derive(Clone)]
pub struct Lighting {
    pub direction: [f32; 3],
    pub ambient: f32,
    pub diffuse: f32,
    pub specular: f32,
    pub distance: Option<f32>,
    pub shadow: bool,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            direction: [0.0, 0.0, 1.0],
            ambient: 0.3,
            diffuse: 0.8,
            specular: 0.0,
            distance: None,
            shadow: false,
        }
    }
}

pub fn render(
    client: &mut PhysicsClient,
    cam: &Cam,
    w: i32,
    h: i32,
    light: &Lighting,
) -> Result<Shot> {
    let view = PhysicsClient::compute_view_matrix(
        [cam.eye[0] as f32, cam.eye[1] as f32, cam.eye[2] as f32],
        [cam.target[0] as f32, cam.target[1] as f32, cam.target[2] as f32],
        [cam.up[0] as f32, cam.up[1] as f32, cam.up[2] as f32],
    );
    let proj = PhysicsClient::compute_projection_matrix_fov(
        cam.fov_deg as f32,
        (w as f64 / h as f64) as f32,
        NEAR,
        FAR,
    );
    let img = client
        .get_camera_image(&CameraImageOptions {
            width: w,
            height: h,
            view_matrix: Some(view),
            projection_matrix: Some(proj),
            renderer: Some(Renderer::TinyRenderer),
            light_direction: Some(light.direction),
            light_ambient_coeff: Some(light.ambient),
            light_diffuse_coeff: Some(light.diffuse),
            light_specular_coeff: Some(light.specular),
            light_distance: light.distance,
            shadow: Some(light.shadow),
            ..Default::default()
        })
        .context("get_camera_image 失败")?;
    let (rgba, depth) = (img.rgba, img.depth);
    let mut mask = img.segmentation_mask;
    // mask 长度可能与 w×h 不一致；分区统计只需要它的前缀。
    let n = (rgba.len() / 4).min(depth.len());
    mask.truncate(n);
    Ok(Shot {
        w: img.width,
        h: img.height,
        rgba,
        depth,
        mask,
    })
}

// ==========================================================================
// 存图
// ==========================================================================

pub fn save_gray(path: &Path, g: &[u8], w: i32, h: i32) -> Result<()> {
    let need = (w as usize) * (h as usize);
    let g = &g[..need.min(g.len())];
    let img = image::GrayImage::from_raw(w as u32, h as u32, g.to_vec())
        .context("灰度缓冲尺寸与 w*h 不符")?;
    img.save(path)
        .with_context(|| format!("保存 {} 失败", path.display()))?;
    Ok(())
}

pub fn save_rgb(path: &Path, rgb: &[u8], w: i32, h: i32) -> Result<()> {
    let need = (w as usize) * (h as usize) * 3;
    let rgb = &rgb[..need.min(rgb.len())];
    let img = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec())
        .context("RGB 缓冲尺寸与 w*h 不符")?;
    img.save(path)
        .with_context(|| format!("保存 {} 失败", path.display()))?;
    Ok(())
}

/// 深度伪彩：红 = 近、蓝 = 远；`d<=0` 涂黑。
pub fn depth_color(s: &Shot) -> Vec<u8> {
    let (_, dmax, _, _) = s.depth_global();
    let hi = if dmax.is_finite() && dmax > 0.0 { dmax } else { 1.0 };
    let mut rgb = vec![0u8; s.n() * 3];
    for i in 0..s.n() {
        let d = s.depth[i] as f64;
        let (r, g, b) = if !(d > 0.0) {
            (0u8, 0, 0)
        } else {
            let t = (d / hi).clamp(0.0, 1.0);
            (
                (255.0 * (1.0 - t)) as u8,
                ((1.0 - (2.0 * t - 1.0).abs()) * 200.0) as u8,
                (255.0 * t) as u8,
            )
        };
        rgb[i * 3] = r;
        rgb[i * 3 + 1] = g;
        rgb[i * 3 + 2] = b;
    }
    rgb
}

pub fn mask_color(s: &Shot) -> Vec<u8> {
    let palette: [[u8; 3]; 8] = [
        [40, 40, 40],
        [220, 80, 60],
        [60, 160, 220],
        [240, 200, 60],
        [120, 200, 120],
        [200, 120, 220],
        [240, 160, 80],
        [120, 120, 200],
    ];
    let keys: Vec<i32> = s.mask_counts().keys().copied().collect();
    let mut rgb = vec![0u8; s.n() * 3];
    for i in 0..s.n() {
        let k = keys.iter().position(|&x| x == s.mask[i]).unwrap_or(0);
        let c = palette[k % palette.len()];
        rgb[i * 3] = c[0];
        rgb[i * 3 + 1] = c[1];
        rgb[i * 3 + 2] = c[2];
    }
    rgb
}

// ==========================================================================
// 标定板场景（图像级实验共用：imaging / source）
// ==========================================================================

pub const BW: usize = 1280;
pub const BH: usize = 800;
/// 2× 超采样（EXP-33：1× 的 0.4~0.8° 是光栅化伪影）
pub const BSS: i32 = 2;
pub const DEG: f64 = std::f64::consts::PI / 180.0;

/// 板系 → 相机系（**相机 +Z 朝前**，与 `pnp::project` 同口径；入参为**毫米**）。
///
/// 与 `compute_view_matrix`（OpenGL 口径、−z 朝前）是同一台相机的两种表达：
/// 前者给投影/真值，后者给渲染。实测姿态误差 0.0175°，两者一致。
pub fn truth_from_cam(center: &na::Vector3<f64>, eye: &na::Vector3<f64>, up: &na::Vector3<f64>) -> Iso {
    let z = (center - eye).normalize();
    let mut x = z.cross(up);
    if x.norm() < 1e-6 {
        x = z.cross(&na::Vector3::x_axis().into_inner());
    }
    let x = x.normalize();
    let y = z.cross(&x);
    let r_tc = na::Matrix3::from_columns(&[x, y, z]);
    let r = r_tc.transpose();
    let mut m = Iso::identity();
    m.rotation = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r));
    m.translation.vector = -(r * eye);
    m
}

pub struct RawShot {
    pub rgba: Vec<u8>,
}

pub fn render_raw(
    client: &mut PhysicsClient,
    w: i32,
    h: i32,
    view: [f32; 16],
    proj: [f32; 16],
    light: &Lighting,
) -> Result<RawShot> {
    use rsbullet::{CameraImageOptions, Renderer};
    let img = client
        .get_camera_image(&CameraImageOptions {
            width: w,
            height: h,
            view_matrix: Some(view),
            projection_matrix: Some(proj),
            renderer: Some(Renderer::TinyRenderer),
            light_direction: Some(light.direction),
            light_ambient_coeff: Some(light.ambient),
            light_diffuse_coeff: Some(light.diffuse),
            light_specular_coeff: Some(light.specular),
            light_distance: light.distance,
            shadow: Some(light.shadow),
            ..Default::default()
        })
        .context("get_camera_image 失败")?;
    Ok(RawShot { rgba: img.rgba })
}

/// 可分离高斯模糊（PSF 近似）。`sigma_px<=0` 时原样返回。
pub fn gauss_blur(gray: &[u8], w: usize, h: usize, sigma_px: f64) -> Vec<u8> {
    if sigma_px <= 0.0 {
        return gray.to_vec();
    }
    let r = (sigma_px * 3.0).ceil() as i32;
    let mut k: Vec<f64> = (-r..=r)
        .map(|i| (-((i * i) as f64) / (2.0 * sigma_px * sigma_px)).exp())
        .collect();
    let sum: f64 = k.iter().sum();
    for v in k.iter_mut() {
        *v /= sum;
    }
    let mut tmp = vec![0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, &kv) in k.iter().enumerate() {
                let xx = (x as i32 + i as i32 - r).clamp(0, w as i32 - 1) as usize;
                acc += gray[y * w + xx] as f64 * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (i, &kv) in k.iter().enumerate() {
                let yy = (y as i32 + i as i32 - r).clamp(0, h as i32 - 1) as usize;
                acc += tmp[yy * w + x] * kv;
            }
            out[y * w + x] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// 渲染标定板：2× 超采样 + 盒滤波降采样 + **主点对齐内参**（`eye` 为**米**）。
pub fn render_board(
    client: &mut PhysicsClient,
    eye: &na::Vector3<f64>,
    target: &na::Vector3<f64>,
    up: &na::Vector3<f64>,
    intr: &my_arm_app::config::CameraIntrinsics,
    light: &Lighting,
    fov_deg: f64,
    psf_sigma: f64,
) -> Result<Vec<u8>> {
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

    let s = render_raw(client, ws, hs, view, proj, light)?;
    let mut gray = vec![0u8; BW * BH];
    let n = (BSS * BSS) as u64;
    for y in 0..BH {
        for x in 0..BW {
            let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
            for sy in 0..BSS as usize {
                for sx in 0..BSS as usize {
                    let px = (y * BSS as usize + sy) * ws as usize + (x * BSS as usize + sx);
                    r += s.rgba[px * 4] as u64;
                    g += s.rgba[px * 4 + 1] as u64;
                    b += s.rgba[px * 4 + 2] as u64;
                }
            }
            gray[y * BW + x] = ((299 * r + 587 * g + 114 * b) / (1000 * n)) as u8;
        }
    }
    Ok(gauss_blur(&gray, BW, BH, psf_sigma))
}

/// 建棋盘：白底 + 54 个**满格**黑格 + 2000×2000 背景台面（+ 可选遮挡物）。
pub fn build_board(
    client: &mut PhysicsClient,
    cols: usize,
    rows: usize,
    sq_mm: f64,
    occluder: bool,
) -> Result<()> {
    let sq = sq_mm / 1000.0;
    let half_w = (cols as f64) * sq / 2.0;
    let half_h = (rows as f64) * sq / 2.0;
    add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [half_w, half_h, 0.00005],
        },
        pose(0.0, 0.0, -0.00005),
        [0.59, 0.59, 0.59, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    for j in 0..rows {
        for i in 0..cols {
            if (i + j) % 2 != 0 {
                continue;
            }
            let x = (i as f64 - (cols as f64 - 1.0) / 2.0) * sq;
            let y = (j as f64 - (rows as f64 - 1.0) / 2.0) * sq;
            add_vis(
                client,
                &VisualGeometry::Box {
                    half_extents: [sq / 2.0, sq / 2.0, 0.00005],
                },
                pose(x, y, 0.00005),
                [0.145, 0.145, 0.145, 1.0],
                [0.0, 0.0, 0.0],
            )?;
        }
    }
    add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [1.0, 1.0, 0.01],
        },
        pose(0.0, 0.0, -0.0145),
        [0.48, 0.48, 0.48, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    if occluder {
        add_vis(
            client,
            &VisualGeometry::Box {
                half_extents: [0.015, 0.015, 0.001],
            },
            pose(0.02, 0.01, 0.040),
            [0.25, 0.25, 0.25, 1.0],
            [0.0, 0.0, 0.0],
        )?;
    }
    Ok(())
}

/// 板系原点换算：生产板系原点在几何的**上方黑格**（实测：检出 v 比板中心原点小 187px = 8 格）。
pub fn board_offset(cols: usize, rows: usize, sq_mm: f64) -> Iso {
    board_offset_raw(cols, rows, sq_mm, 1)
}

/// 四个候选朝向（生产 `normalize_board_frame` 会按四角明暗翻 i/j，翻转后 `x_mm/y_mm`
/// 的物理含义也翻）。合成图上**不要猜** —— 用残差最小者自动识别（见各实验里的 `pick_truth`）。
pub fn board_offset_raw(cols: usize, rows: usize, sq_mm: f64, o: u8) -> Iso {
    let sx = if o == 1 || o == 3 { 1.0 } else { -1.0 };
    let sy = if o == 2 || o == 3 { -1.0 } else { 1.0 };
    let mut off = Iso::identity();
    off.translation.vector = na::Vector3::new(
        sx * cols as f64 * sq_mm / 2.0,
        sy * rows as f64 * sq_mm / 2.0,
        0.0,
    );
    off
}
