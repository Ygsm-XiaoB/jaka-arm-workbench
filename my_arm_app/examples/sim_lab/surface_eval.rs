//! 曲面滤波与拟合质量评价的**仿真实验环境**（外围工具，不进 `src/`、不改生产行为）。
//!
//! 三件事：
//! 1. **形状库**：平面 / 鞍面 / 凸球冠 / 凹球冠 / 圆柱脊 / 圆柱槽 / 波纹 / 台阶，
//!    每个形状有解析高度 `z(x,y)`、解析梯度（真值法向）与尺寸参数；
//! 2. **广义渲染**：任意解析高度场沿射线求交（行进 + 二分），得到与实机同口径的
//!    `Render`（`kind` 0/1/2），噪声仍走 [`super::depth_noise::NoiseEngine`]，
//!    所以"换个形状"不需要改噪声模型；
//! 3. **指标两套**：
//!    - **有真值**（只在仿真里成立）：绝对法向 RMS / P50 / P95 / P99 / Max / 偏置、
//!      垂直 RMS、法向角误差 MNE、归一化粗糙度比、曲率相关与相对曲率误差、梯度相关 EPI、
//!      残差块结构占比、边缘带/核心带残差比、相似变换（7 自由度）对齐残差与估计尺度、AICc/BIC；
//!    - **无真值**（实机可用）：`FitStat` 全家、σ̂ 分层残差、置信度加权残差、
//!      `hi_twist`（高置信度区被扭曲程度）、点集残差块结构占比、曲面高频能量。
//!    最后把"无真值指标"与"有真值指标"在形状×尺寸×噪声矩阵上做秩相关与成对判别力（AUC），
//!    回答"实机上到底该信哪几个数"。
//!
//! **能力边界**：本文件只做**高度场**（单值曲面 `z=f(x,y)`），悬垂、侧壁、封闭曲面不在此列；
//! 生产 `3.2` 的表示与此一致（见 `HANDOFF §4.4` 的"本链路的能力边界"）。
//!
//! 用法（cwd = `my_arm_app/`）：
//! ```text
//! cargo +nightly run --release --example sim_lab -- r36eval <产物目录>
//! ```

use anyhow::{anyhow, Result};
use my_arm_app::config;
use my_arm_app::planning::surface::{NurbsData, SurfPatch, Surface};
use my_arm_app::vision::surface_scan;
use nalgebra as na;
use serde_json::{json, Value};
use std::path::Path;

use super::depth_noise::*;

/// 每视位帧数：与生产默认 `3 段 × 5 帧` 一致。
const NFRAMES: usize = 15;
/// 真值评估网格（每个方向）。
const GRID: usize = 81;
/// 残差块结构的块数（每个方向）。
const BLOCKS: usize = 8;
/// 表格里"无有效值"的统一写法。
const NA: &str = "—";

// ==========================================================================
// 形状库：解析高度场 + 解析法向
// ==========================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShapeKind {
    /// 平面（零曲率基线）
    Plane,
    /// 双曲鞍面 `z=g0+(x²−y²)/R`（与实机 STL 同族）
    Saddle,
    /// 凸球冠（顶点最高）
    Dome,
    /// 凹球冠/碗（边缘最高）
    Bowl,
    /// 圆柱脊（沿 y 轴的凸圆柱面）
    CylRidge,
    /// 圆柱槽（凹圆柱面）
    CylGroove,
    /// 正弦波纹（中频起伏，检验过平滑最灵敏）
    Ripple,
    /// 台阶/棱边（`tanh` 圆角的抬升半平面）
    Step,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outline {
    /// 方形轮廓 `|x|≤a, |y|≤a`
    Rect,
    /// 圆盘轮廓 `x²+y²≤a²`
    Disk,
}

/// 一个工件的解析定义。`half_mm` 是轮廓半径（方形取半边长）。
#[derive(Clone, Debug)]
pub struct ShapeSpec {
    pub kind: ShapeKind,
    pub half_mm: f64,
    /// 曲面基准高度（p 系，桌面 z=0，z 指向相机）
    pub g0_mm: f64,
    /// 起伏幅值（球冠/圆柱/波纹/台阶的"高差"）
    pub amp_mm: f64,
    /// 波纹波长（仅 `Ripple`）
    pub wave_mm: f64,
    /// 台阶圆角宽度（仅 `Step`）
    pub step_w_mm: f64,
    pub outline: Outline,
}

impl ShapeSpec {
    /// 曲率半径（球冠/圆柱用；平面与波纹返回 0）。
    pub fn radius_mm(&self) -> f64 {
        match self.kind {
            ShapeKind::Dome | ShapeKind::Bowl => {
                (self.half_mm * self.half_mm + self.amp_mm * self.amp_mm) / (2.0 * self.amp_mm.max(1e-9))
            }
            ShapeKind::Saddle => 2.6 * self.half_mm,
            ShapeKind::CylRidge | ShapeKind::CylGroove => {
                (self.half_mm * self.half_mm + self.amp_mm * self.amp_mm) / (2.0 * self.amp_mm.max(1e-9))
            }
            _ => 0.0,
        }
    }

    /// 真值高度（**解析式延拓到轮廓外**，是否算"工件上"由 [`Self::inside`] 判）。
    pub fn z(&self, x: f64, y: f64) -> f64 {
        let a = self.half_mm.max(1e-6);
        match self.kind {
            ShapeKind::Plane => self.g0_mm,
            ShapeKind::Saddle => self.g0_mm + (x * x - y * y) / (2.6 * a),
            ShapeKind::Dome => {
                // 真球冠：球心在 zc = g0+amp−R，取上半球；边缘正好落回 g0
                let rc = self.radius_mm();
                let r2 = x * x + y * y;
                self.g0_mm + self.amp_mm + (rc * rc - r2).max(1e-12).sqrt() - rc
            }
            ShapeKind::Bowl => {
                // 凹球冠：球心在 zc = g0+R，取下半球；边缘抬到 g0+amp
                let rc = self.radius_mm();
                let r2 = x * x + y * y;
                self.g0_mm + rc - (rc * rc - r2).max(1e-12).sqrt()
            }
            ShapeKind::CylRidge => {
                let rc = self.radius_mm();
                self.g0_mm + self.amp_mm - rc + (rc * rc - x * x).max(1e-12).sqrt()
            }
            ShapeKind::CylGroove => {
                let rc = self.radius_mm();
                self.g0_mm + rc - (rc * rc - x * x).max(1e-12).sqrt()
            }
            ShapeKind::Ripple => {
                let k = std::f64::consts::TAU / self.wave_mm.max(1e-6);
                self.g0_mm + self.amp_mm * (k * x).sin() * (k * y).cos()
            }
            ShapeKind::Step => {
                let w = self.step_w_mm.max(0.5);
                self.g0_mm + 0.5 * self.amp_mm * (1.0 + (x / w).tanh())
            }
        }
    }

    /// 解析梯度 `(∂z/∂x, ∂z/∂y)`（单位 mm/mm）。
    pub fn grad(&self, x: f64, y: f64) -> (f64, f64) {
        let a = self.half_mm.max(1e-6);
        match self.kind {
            ShapeKind::Plane => (0.0, 0.0),
            ShapeKind::Saddle => (2.0 * x / (2.6 * a), -2.0 * y / (2.6 * a)),
            ShapeKind::Dome => {
                let rc = self.radius_mm();
                let s = (rc * rc - (x * x + y * y)).max(1e-12).sqrt();
                (-x / s, -y / s)
            }
            ShapeKind::Bowl => {
                let rc = self.radius_mm();
                let s = (rc * rc - (x * x + y * y)).max(1e-12).sqrt();
                (x / s, y / s)
            }
            ShapeKind::CylRidge => {
                let rc = self.radius_mm();
                let s = (rc * rc - x * x).max(1e-12).sqrt();
                (-x / s, 0.0)
            }
            ShapeKind::CylGroove => {
                let rc = self.radius_mm();
                let s = (rc * rc - x * x).max(1e-12).sqrt();
                (x / s, 0.0)
            }
            ShapeKind::Ripple => {
                let k = std::f64::consts::TAU / self.wave_mm.max(1e-6);
                (
                    self.amp_mm * k * (k * x).cos() * (k * y).cos(),
                    -self.amp_mm * k * (k * x).sin() * (k * y).sin(),
                )
            }
            ShapeKind::Step => {
                let w = self.step_w_mm.max(0.5);
                let th = (x / w).tanh();
                (0.5 * self.amp_mm / w * (1.0 - th * th), 0.0)
            }
        }
    }

    pub fn inside(&self, x: f64, y: f64) -> bool {
        let a = self.half_mm;
        match self.outline {
            Outline::Rect => x.abs() <= a && y.abs() <= a,
            Outline::Disk => x * x + y * y <= a * a,
        }
    }

    /// 归一化"到轮廓边界还差多少"：0=中心、1=边界（用于边缘带/核心带分区）。
    pub fn edge_frac(&self, x: f64, y: f64) -> f64 {
        let a = self.half_mm.max(1e-9);
        match self.outline {
            Outline::Rect => (x.abs().max(y.abs()) / a).min(1.0),
            Outline::Disk => ((x * x + y * y).sqrt() / a).min(1.0),
        }
    }

    /// 真值单位法向（朝相机侧，`nz>0`）。
    pub fn normal(&self, x: f64, y: f64) -> na::Vector3<f64> {
        let (zx, zy) = self.grad(x, y);
        na::Vector3::new(-zx, -zy, 1.0).normalize()
    }

    pub fn label(&self) -> String {
        match self.kind {
            ShapeKind::Plane => "平面".to_string(),
            ShapeKind::Saddle => format!("鞍面 R={:.0}mm", self.radius_mm()),
            ShapeKind::Dome => format!("凸球冠 R={:.0}mm", self.radius_mm()),
            ShapeKind::Bowl => format!("凹球冠 R={:.0}mm", self.radius_mm()),
            ShapeKind::CylRidge => format!("圆柱脊 R={:.0}mm", self.radius_mm()),
            ShapeKind::CylGroove => format!("圆柱槽 R={:.0}mm", self.radius_mm()),
            ShapeKind::Ripple => format!("波纹 λ={:.0}mm A={:.0}mm", self.wave_mm, self.amp_mm),
            ShapeKind::Step => format!("台阶 h={:.0}mm", self.amp_mm),
        }
    }
}

// ==========================================================================
// 视位与广义渲染
// ==========================================================================

/// 相机绕目标中心 (0,0,`center_z`) 倾斜 α（绕 p-X）/β（绕 p-Y），光心离目标 `dist_mm`。
/// 旋转基与 [`pose_of`] 完全一致，保证与既有 r33 实验可比。
pub(crate) fn pose_aim(center_z: f64, dist_mm: f64, alpha_deg: f64, beta_deg: f64) -> Pose {
    let a = alpha_deg.to_radians();
    let b = beta_deg.to_radians();
    let rx = na::Rotation3::from_euler_angles(a, 0.0, 0.0).into_inner();
    let ry = na::Rotation3::from_euler_angles(0.0, b, 0.0).into_inner();
    let rot = rx * ry;
    let r0 = na::Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let target = na::Vector3::new(0.0, 0.0, center_z);
    let c0 = na::Vector3::new(0.0, 0.0, center_z + dist_mm);
    let c = target + rot * (c0 - target);
    Pose { c, r: rot * r0 }
}

/// 射线在参数 γ 处与解析高度场的差 `z_ray − z_surface`，以及该处 (x,y)。
///
/// γ 是"沿相机 −Z 的倍数"：`p = c + d·γ`，其中 `d` 未单位化，故 γ 就是沿光轴的深度（mm）。
pub(crate) fn ray_gap(
    spec: &ShapeSpec,
    c: &na::Vector3<f64>,
    d: &na::Vector3<f64>,
    g: f64,
) -> (f64, f64, f64) {
    let p = c + d * g;
    (p.z - spec.z(p.x, p.y), p.x, p.y)
}

/// 广义解析渲染：任意高度场沿射线求交（96 段行进定位首个变号区间 + 60 次二分）。
///
/// **为什么不用解析闭式**：只有鞍面能化成 γ 的二次方程；球冠/波纹/台阶都得数值求交。
/// **为什么要限制在桌面以上**：`γ_table` 是射线打到桌面（z=0）的位置，工件在桌面上方，
/// 所以首个交点必在 `(0, γ_table)` 内；越过它就只剩桌面。
pub fn render_shape(spec: &ShapeSpec, pose: &Pose, intr: &Intr640) -> Render {
    render_shape_at(spec, pose, intr, LW, LH)
}

/// 同 [`render_shape`]，但分辨率由调用方给（预览分级用）。
///
/// `intr` 一律按 **640×400 口径**解释（与 [`Intr640::from_cfg`] 的语义一致），内部按
/// `w/640`、`h/400` 缩放焦距与主点；`w = LW`、`h = LH` 时与 [`render_shape`] 逐字节相同。
///
/// **降分辨率只改采样密度**：`MARCH` / `BISECT` 与求交逻辑一个字不动，
/// 所以粗档与细档的差别是"采样稀"，不是"几何精度变了"。
pub fn render_shape_at(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
) -> Render {
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let mut px = vec![0.0f32; w * h];
    let mut py = vec![0.0f32; w * h];
    render_rows(
        spec,
        pose,
        scaled_intr(intr, w, h),
        w,
        0,
        h,
        &mut z,
        &mut kind,
        &mut px,
        &mut py,
    );
    Render { z, kind, px, py }
}

/// 同 [`render_shape_at`]，但按行分块、多线程并行。
///
/// **为什么可以直接并行**：像素之间没有任何依赖——每个像素只读 `spec` / `pose` / 内参，
/// 只写自己那个下标；没有累加、没有共享可变状态、没有随机数。
/// 每个像素的运算序列与串行版**逐条相同**，所以浮点结果**逐位相同**，不是"近似"。
///
/// 这条与 `附录L §L.10.1(3)` 的"Bullet 是进程级共享世界"无关：解析求交不碰 Bullet，
/// 所以它能并行，而 Bullet 渲染不能。
///
/// `threads <= 1` 退化为串行。
pub fn render_shape_par(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
) -> Render {
    let nt = threads.max(1).min(h.max(1));
    if nt == 1 {
        return render_shape_at(spec, pose, intr, w, h);
    }
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let mut px = vec![0.0f32; w * h];
    let mut py = vec![0.0f32; w * h];
    let intr_s = scaled_intr(intr, w, h);
    let rows_per = h.div_ceil(nt);
    std::thread::scope(|s| {
        // 四份输出按同样的行块切开：每块只被一个线程写，互不重叠、无需加锁。
        let mut zc = z.chunks_mut(rows_per * w);
        let mut kc = kind.chunks_mut(rows_per * w);
        let mut xc = px.chunks_mut(rows_per * w);
        let mut yc = py.chunks_mut(rows_per * w);
        let mut v0 = 0usize;
        while let (Some(zz), Some(kk), Some(xx), Some(yy)) =
            (zc.next(), kc.next(), xc.next(), yc.next())
        {
            let rows = zz.len() / w;
            let start = v0;
            let end = (v0 + rows).min(h);
            v0 = end;
            s.spawn(move || {
                render_rows(spec, pose, intr_s, w, start, end, zz, kk, xx, yy);
            });
        }
    });
    Render { z, kind, px, py }
}

/// 内参按目标分辨率缩放（`intr` 恒按 640×400 口径解释）。
pub(crate) fn scaled_intr(intr: &Intr640, w: usize, h: usize) -> (f64, f64, f64, f64) {
    let sx = w as f64 / LW as f64;
    let sy = h as f64 / LH as f64;
    (intr.fx * sx, intr.fy * sy, intr.cx * sx, intr.cy * sy)
}

/// 渲染 `[v0, v1)` 行，写入长度 `(v1 - v0) * w` 的输出切片。
///
/// 串行与并行**共用这一段循环**：两份循环各写一遍，迟早会走偏。
#[allow(clippy::too_many_arguments)]
fn render_rows(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: (f64, f64, f64, f64),
    w: usize,
    v0: usize,
    v1: usize,
    z: &mut [f32],
    kind: &mut [u8],
    px: &mut [f32],
    py: &mut [f32],
) {
    let (fx, fy, cx, cy) = intr;
    const MARCH: usize = 96;
    const BISECT: usize = 60;
    for v in v0..v1 {
        let base = (v - v0) * w;
        for u in 0..w {
            let dc = na::Vector3::new(
                (u as f64 - cx) / fx,
                (v as f64 - cy) / fy,
                1.0,
            );
            let d = pose.r * dc;
            let idx = base + u;
            // 桌面（z=0）交点：工件一定在它之前
            let g_table = if d.z < -1e-9 { pose.c.z / (-d.z) } else { f64::INFINITY };
            if !g_table.is_finite() || g_table <= 1e-3 {
                continue;
            }
            let mut hit: Option<(f64, f64, f64)> = None;
            let g_lo = 1.0e-3;
            let mut g_prev = g_lo;
            let (mut h_prev, _, _) = ray_gap(spec, &pose.c, &d, g_prev);
            for i in 1..=MARCH {
                let g = g_lo + (g_table - g_lo) * (i as f64 / MARCH as f64);
                let (h, x, y) = ray_gap(spec, &pose.c, &d, g);
                if h <= 0.0 && h_prev > 0.0 {
                    // 二分：区间内 h 从正到负
                    let (mut a, mut b) = (g_prev, g);
                    for _ in 0..BISECT {
                        let m = 0.5 * (a + b);
                        let (hm, _, _) = ray_gap(spec, &pose.c, &d, m);
                        if hm > 0.0 {
                            a = m;
                        } else {
                            b = m;
                        }
                    }
                    let g_hit = 0.5 * (a + b);
                    let p = pose.c + d * g_hit;
                    if spec.inside(p.x, p.y) && p.z > 0.0 {
                        hit = Some((g_hit, p.x, p.y));
                        break;
                    }
                    // 轮廓外的延拓交点不算命中：凹面常有"外侧裙边先挡"，继续往前找真正的面
                }
                g_prev = g;
                h_prev = h;
                let _ = (x, y);
            }
            if let Some((g, x, y)) = hit {
                z[idx] = g as f32;
                kind[idx] = 2;
                px[idx] = x as f32;
                py[idx] = y as f32;
            } else {
                z[idx] = g_table as f32;
                kind[idx] = 1;
            }
        }
    }
}

// ==========================================================================
// 小工具：统计与格式化
// ==========================================================================

fn pct_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn mean(v: &[f64]) -> f64 {
    let s: f64 = v.iter().filter(|x| x.is_finite()).sum();
    let n = v.iter().filter(|x| x.is_finite()).count();
    if n == 0 { f64::NAN } else { s / n as f64 }
}

fn rms(v: &[f64]) -> f64 {
    let s: f64 = v.iter().filter(|x| x.is_finite()).map(|x| x * x).sum();
    let n = v.iter().filter(|x| x.is_finite()).count();
    if n == 0 { f64::NAN } else { (s / n as f64).sqrt() }
}

fn std_dev(v: &[f64]) -> f64 {
    let m = mean(v);
    let vals: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if vals.len() < 2 || !m.is_finite() {
        return f64::NAN;
    }
    let s: f64 = vals.iter().map(|x| (x - m) * (x - m)).sum();
    (s / (vals.len() - 1) as f64).sqrt()
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let pairs: Vec<(f64, f64)> = (0..n)
        .filter_map(|i| if x[i].is_finite() && y[i].is_finite() { Some((x[i], y[i])) } else { None })
        .collect();
    if pairs.len() < 3 {
        return f64::NAN;
    }
    let mx = pairs.iter().map(|p| p.0).sum::<f64>() / pairs.len() as f64;
    let my = pairs.iter().map(|p| p.1).sum::<f64>() / pairs.len() as f64;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (a, b) in &pairs {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx <= 1e-18 || syy <= 1e-18 {
        return f64::NAN;
    }
    sxy / (sxx * syy).sqrt()
}

/// 秩（平均秩处理并列），供 Spearman 用。
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut r = vec![0.0; v.len()];
    let n = v.len();
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        while j + 1 < n && (v[idx[j + 1]] - v[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    if x.len() != y.len() || x.len() < 3 {
        return f64::NAN;
    }
    pearson(&ranks(x), &ranks(y))
}

fn fmt(v: f64, d: usize) -> String {
    if v.is_finite() { format!("{:.*}", d, v) } else { NA.to_string() }
}

/// 标签 → 稳定种子（FNV-1a 64）。
fn seed_of(tag: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in tag.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// 二维网格上的二阶差分（拉普拉斯，单位 1/mm），不可算处为 NaN。
fn laplacian(z: &[f64], g: usize, dx: f64, dy: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; g * g];
    for j in 1..g - 1 {
        for i in 1..g - 1 {
            let (a, b, c, d, e) = (
                z[(j - 1) * g + i],
                z[j * g + i - 1],
                z[j * g + i],
                z[j * g + i + 1],
                z[(j + 1) * g + i],
            );
            if a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite() && e.is_finite() {
                out[j * g + i] = (d - 2.0 * c + b) / (dx * dx) + (e - 2.0 * c + a) / (dy * dy);
            }
        }
    }
    out
}

/// 梯度模长（中心差分，mm/mm），不可算处为 NaN。
fn grad_mag(z: &[f64], g: usize, dx: f64, dy: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; g * g];
    for j in 1..g - 1 {
        for i in 1..g - 1 {
            let (a, b, d, e) = (z[(j - 1) * g + i], z[j * g + i - 1], z[j * g + i + 1], z[(j + 1) * g + i]);
            if a.is_finite() && b.is_finite() && d.is_finite() && e.is_finite() {
                let gx = (d - b) / (2.0 * dx);
                let gy = (e - a) / (2.0 * dy);
                out[j * g + i] = (gx * gx + gy * gy).sqrt();
            }
        }
    }
    out
}

// ==========================================================================
// 生产拟合面的求值：覆盖"二次隐式"与"NURBS/Bézier"两条表示
// ==========================================================================

/// 二次隐式面在给定 `(x,y)` 处的高度根（mm），取离 `z_ref_mm` 最近的物理解。
///
/// 生产 `point_at(u,v)` 是从 `z=0` 沿局部 `−Z` 打射线，**只对 z≤0 的面成立**；
/// 高度场工件（本实验全部在 z≈g0>0）不能走那条，必须按 `(x,y)` 解二次方程。
fn quadric_z(params: &[f64; 10], x_mm: f64, y_mm: f64, z_ref_mm: f64) -> Option<f64> {
    let (a11, a22, a33) = (params[0], params[1], params[2]);
    let (a12, a13, a23) = (params[3], params[4], params[5]);
    let (b1, b2, b3) = (params[6], params[7], params[8]);
    let c = params[9];
    let x = x_mm * 0.001;
    let y = y_mm * 0.001;
    let qa = a33;
    let qb = 2.0 * a13 * x + 2.0 * a23 * y + b3;
    let qc = a11 * x * x + a22 * y * y + 2.0 * a12 * x * y + b1 * x + b2 * y + c;
    let mut roots: [f64; 2] = [f64::NAN; 2];
    let mut n = 0usize;
    if qa.abs() < 1e-12 {
        if qb.abs() > 1e-12 {
            roots[0] = -qc / qb;
            n = 1;
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            roots[0] = (-qb + sq) / (2.0 * qa);
            roots[1] = (-qb - sq) / (2.0 * qa);
            n = 2;
        }
    }
    let mut best: Option<f64> = None;
    for z in roots.iter().take(n) {
        let zm = z * 1000.0;
        if !zm.is_finite() || zm < -50.0 || zm > 200.0 {
            continue;
        }
        if best.map(|b| (zm - z_ref_mm).abs() < (b - z_ref_mm).abs()).unwrap_or(true) {
            best = Some(zm);
        }
    }
    best
}

fn quadric_normal(params: &[f64; 10], x_mm: f64, y_mm: f64, z_mm: f64) -> Option<na::Vector3<f64>> {
    let p = na::Vector3::new(x_mm * 0.001, y_mm * 0.001, z_mm * 0.001);
    let n = my_arm_app::planning::surface::unit_normal(params, &p)?;
    Some(if n.z < 0.0 { -n } else { n })
}

/// 归一化参数 `(s,t)∈[0,1]²` → 曲面点（mm，p 系）。控制点是齐次坐标，按 `w` 除。
fn nurbs_surf(nb: &NurbsData, s: f64, t: f64) -> (f64, f64, f64) {
    let (u0, u1) = nb.u_range();
    let (v0, v1) = nb.v_range();
    let u = u0 + (u1 - u0) * s.clamp(0.0, 1.0);
    let v = v0 + (v1 - v0) * t.clamp(0.0, 1.0);
    // 直接走生产求值（内部处理齐次除法与权重），避免另写一份基函数展开
    let p = my_arm_app::planning::surface::nurbs_eval(nb, u, v);
    (p.x * 1000.0, p.y * 1000.0, p.z * 1000.0)
}

/// NURBS 片的 xy 包围盒（mm），用于牛顿迭代的初值。
fn nurbs_xy_bbox(nb: &NurbsData) -> [f64; 4] {
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let n = 9;
    for j in 0..n {
        for i in 0..n {
            let (x, y, _) = nurbs_surf(nb, i as f64 / (n - 1) as f64, j as f64 / (n - 1) as f64);
            if x.is_finite() && y.is_finite() {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    [x0, x1, y0, y1]
}

/// `(x,y)`（mm）→ NURBS 参数 `(s,t)`：二维牛顿，初值用 xy 包围盒的线性映射。
fn nurbs_xy_to_st(nb: &NurbsData, x_mm: f64, y_mm: f64, bbox: &[f64; 4]) -> Option<(f64, f64)> {
    let (x0, x1, y0, y1) = (bbox[0], bbox[1], bbox[2], bbox[3]);
    if !x0.is_finite() || !x1.is_finite() || x1 - x0 < 1e-9 || y1 - y0 < 1e-9 {
        return None;
    }
    let mut s = ((x_mm - x0) / (x1 - x0)).clamp(0.0, 1.0);
    let mut t = ((y_mm - y0) / (y1 - y0)).clamp(0.0, 1.0);
    let h = 1.0e-4;
    for _ in 0..30 {
        let (fx0, fy0, _) = nurbs_surf(nb, s, t);
        if !fx0.is_finite() || !fy0.is_finite() {
            return None;
        }
        let (ex, ey) = (fx0 - x_mm, fy0 - y_mm);
        if ex.abs() < 1e-3 && ey.abs() < 1e-3 {
            return Some((s, t));
        }
        let (xs1, ys1, _) = nurbs_surf(nb, (s + h).min(1.0), t);
        let (xs0, ys0, _) = nurbs_surf(nb, (s - h).max(0.0), t);
        let (xt1, yt1, _) = nurbs_surf(nb, s, (t + h).min(1.0));
        let (xt0, yt0, _) = nurbs_surf(nb, s, (t - h).max(0.0));
        let ds_den = ((s + h).min(1.0) - (s - h).max(0.0)).max(1e-9);
        let dt_den = ((t + h).min(1.0) - (t - h).max(0.0)).max(1e-9);
        let xs = (xs1 - xs0) / ds_den;
        let ys = (ys1 - ys0) / ds_den;
        let xt = (xt1 - xt0) / dt_den;
        let yt = (yt1 - yt0) / dt_den;
        let det = xs * yt - xt * ys;
        if det.abs() < 1e-12 {
            return None;
        }
        let ds = (-ex * yt + xt * ey) / det;
        let dt = (-xs * ey + ex * ys) / det;
        if !ds.is_finite() || !dt.is_finite() {
            return None;
        }
        s = (s + ds.clamp(-0.2, 0.2)).clamp(0.0, 1.0);
        t = (t + dt.clamp(-0.2, 0.2)).clamp(0.0, 1.0);
    }
    None
}

fn nurbs_normal(nb: &NurbsData, s: f64, t: f64) -> Option<na::Vector3<f64>> {
    let h = 1.0e-3;
    let (x1, y1, z1) = nurbs_surf(nb, (s + h).min(1.0), t);
    let (x0, y0, z0) = nurbs_surf(nb, (s - h).max(0.0), t);
    let (x3, y3, z3) = nurbs_surf(nb, s, (t + h).min(1.0));
    let (x2, y2, z2) = nurbs_surf(nb, s, (t - h).max(0.0));
    let ds = ((s + h).min(1.0) - (s - h).max(0.0)).max(1e-9);
    let dt = ((t + h).min(1.0) - (t - h).max(0.0)).max(1e-9);
    let su = na::Vector3::new((x1 - x0) / ds, (y1 - y0) / ds, (z1 - z0) / ds);
    let sv = na::Vector3::new((x3 - x2) / dt, (y3 - y2) / dt, (z3 - z2) / dt);
    let n = su.cross(&sv);
    if n.norm() < 1e-12 {
        return None;
    }
    let n = n.normalize();
    Some(if n.z < 0.0 { -n } else { n })
}

/// 拟合面在 `(x,y)` 处的高度与法向（两条表示统一入口）。
fn fit_z_normal(patch: &SurfPatch, x: f64, y: f64, z_ref: f64, bbox: &[f64; 4]) -> Option<(f64, na::Vector3<f64>)> {
    if let Some(nb) = &patch.nurbs {
        let (s, t) = nurbs_xy_to_st(nb, x, y, bbox)?;
        let (xx, yy, zz) = nurbs_surf(nb, s, t);
        let n = nurbs_normal(nb, s, t)?;
        let _ = (xx, yy);
        Some((zz, n))
    } else {
        let z = quadric_z(&patch.params, x, y, z_ref)?;
        let n = quadric_normal(&patch.params, x, y, z)?;
        Some((z, n))
    }
}

// ==========================================================================
// 有真值指标（仿真专用）
// ==========================================================================

/// 拟合曲面在公共网格上的真值对比结果。
struct GridEval {
    /// 有符号法向残差（拟合 − 真值，mm）
    res: Vec<f64>,
    /// 拟合面高度 / 真值高度（同网格索引，NaN=无效）
    z_fit: Vec<f64>,
    z_true: Vec<f64>,
    /// 法向夹角（度）
    ang: Vec<f64>,
    /// 归一化到边界的距离（0 中心，1 边界）
    edge: Vec<f64>,
    /// 相似变换对齐用的成对点（mm）
    fit_pts: Vec<na::Vector3<f64>>,
    truth_pts: Vec<na::Vector3<f64>>,
    /// 网格上有真值且拟合求值成功的比例
    fill: f64,
    dx: f64,
    dy: f64,
    g: usize,
}

fn eval_grid(spec: &ShapeSpec, patch: &SurfPatch, window: [f64; 4], z_ref: f64) -> GridEval {
    let (x0, x1, y0, y1) = (window[0], window[1], window[2], window[3]);
    let g = GRID;
    let dx = (x1 - x0) / (g - 1).max(1) as f64;
    let dy = (y1 - y0) / (g - 1).max(1) as f64;
    let bbox = match &patch.nurbs {
        Some(nb) => nurbs_xy_bbox(nb),
        None => [x0, x1, y0, y1],
    };
    let mut out = GridEval {
        res: Vec::with_capacity(g * g),
        z_fit: vec![f64::NAN; g * g],
        z_true: vec![f64::NAN; g * g],
        ang: Vec::with_capacity(g * g),
        edge: Vec::with_capacity(g * g),
        fit_pts: Vec::new(),
        truth_pts: Vec::new(),
        fill: 0.0,
        dx,
        dy,
        g,
    };
    let mut inside_n = 0usize;
    for j in 0..g {
        for i in 0..g {
            let x = x0 + dx * i as f64;
            let y = y0 + dy * j as f64;
            if !spec.inside(x, y) {
                continue;
            }
            inside_n += 1;
            let zt = spec.z(x, y);
            let Some((zf, nf)) = fit_z_normal(patch, x, y, z_ref, &bbox) else { continue };
            if !zf.is_finite() || (zf - zt).abs() > 150.0 {
                continue;
            }
            let (zx, zy) = spec.grad(x, y);
            let nt = spec.normal(x, y);
            let d = (zf - zt) / (1.0 + zx * zx + zy * zy).sqrt();
            let ang = nf.dot(&nt).clamp(-1.0, 1.0).acos().to_degrees();
            out.res.push(d);
            out.z_fit[j * g + i] = zf;
            out.z_true[j * g + i] = zt;
            out.ang.push(ang);
            out.edge.push(spec.edge_frac(x, y));
            out.fit_pts.push(na::Vector3::new(x, y, zf));
            out.truth_pts.push(na::Vector3::new(x, y, zt));
        }
    }
    out.fill = if inside_n == 0 { 0.0 } else { out.res.len() as f64 / inside_n as f64 };
    out
}

/// 相似变换（旋转 + 平移 + 均匀尺度）最小二乘对齐，返回 `(s, R, t)`。
fn umeyama(src: &[na::Vector3<f64>], dst: &[na::Vector3<f64>]) -> Option<(f64, na::Matrix3<f64>, na::Vector3<f64>)> {
    let n = src.len().min(dst.len());
    if n < 3 {
        return None;
    }
    let mu_s = src.iter().take(n).sum::<na::Vector3<f64>>() / n as f64;
    let mu_d = dst.iter().take(n).sum::<na::Vector3<f64>>() / n as f64;
    let mut var_s = 0.0;
    let mut sigma = na::Matrix3::<f64>::zeros();
    for i in 0..n {
        let ps = src[i] - mu_s;
        let pd = dst[i] - mu_d;
        var_s += ps.norm_squared();
        sigma += pd * ps.transpose();
    }
    var_s /= n as f64;
    sigma /= n as f64;
    if var_s < 1e-15 {
        return None;
    }
    let svd = sigma.svd(true, true);
    let u = svd.u?;
    let v_t = svd.v_t?;
    let d = svd.singular_values;
    let mut sm = na::Matrix3::<f64>::identity();
    if u.determinant() * v_t.determinant() < 0.0 {
        sm[(2, 2)] = -1.0;
    }
    let rot = u * sm * v_t;
    let trace = d[0] * sm[(0, 0)] + d[1] * sm[(1, 1)] + d[2] * sm[(2, 2)];
    let s = trace / var_s;
    let t = mu_d - rot * mu_s * s;
    Some((s, rot, t))
}

/// 一次拟合的"有真值"指标集合（网格采样 + 成对对齐）。
struct TruthMetrics {
    abs_rms: f64,
    abs_p50: f64,
    abs_p95: f64,
    abs_p99: f64,
    abs_max: f64,
    abs_bias: f64,
    vert_rms: f64,
    mne_deg: f64,
    mne_p95: f64,
    rough_ratio: f64,
    curv_corr: f64,
    rel_curv: f64,
    epi_grad: f64,
    struct_ratio: f64,
    edge_core: f64,
    fill: f64,
    sim7_rms: f64,
    sim7_scale: f64,
    hf_mm_inv: f64,
}

fn truth_metrics(gv: &GridEval) -> TruthMetrics {
    let mut abs: Vec<f64> = gv.res.iter().map(|x| x.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let vert: Vec<f64> = gv
        .z_fit
        .iter()
        .zip(gv.z_true.iter())
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| a - b)
        .collect();
    let lap_fit = laplacian(&gv.z_fit, gv.g, gv.dx, gv.dy);
    let lap_true = laplacian(&gv.z_true, gv.g, gv.dx, gv.dy);
    let mag_fit = grad_mag(&gv.z_fit, gv.g, gv.dx, gv.dy);
    let mag_true = grad_mag(&gv.z_true, gv.g, gv.dx, gv.dy);
    let rough_fit = rms(&lap_fit);
    let rough_true = rms(&lap_true);
    let mut dk = 0.0;
    let mut kt = 0.0;
    for (a, b) in lap_fit.iter().zip(lap_true.iter()) {
        if a.is_finite() && b.is_finite() {
            dk += (a - b).abs();
            kt += b.abs();
        }
    }
    // 残差块结构：块均值标准差 / 整体 RMS（随机残差 → ~1/√块内点数；系统性 → 接近 1）
    let struct_ratio = block_ratio_grid(gv, &vert);
    let mut core = Vec::new();
    let mut edge = Vec::new();
    for (r, e) in gv.res.iter().zip(gv.edge.iter()) {
        if *e <= 0.70 {
            core.push(*r);
        } else if *e >= 0.85 {
            edge.push(*r);
        }
    }
    let edge_core = match (rms(&edge), rms(&core)) {
        (a, b) if a.is_finite() && b.is_finite() && b > 1e-9 => a / b,
        _ => f64::NAN,
    };
    let (sim7_rms, sim7_scale) = match umeyama(&gv.fit_pts, &gv.truth_pts) {
        Some((s, rot, t)) => {
            let mut e = Vec::with_capacity(gv.fit_pts.len());
            for (i, p) in gv.fit_pts.iter().enumerate() {
                e.push((rot * *p * s + t - gv.truth_pts[i]).norm());
            }
            (rms(&e), s)
        }
        None => (f64::NAN, f64::NAN),
    };
    TruthMetrics {
        abs_rms: rms(&gv.res),
        abs_p50: pct_sorted(&abs, 0.50),
        abs_p95: pct_sorted(&abs, 0.95),
        abs_p99: pct_sorted(&abs, 0.99),
        abs_max: abs.last().copied().unwrap_or(f64::NAN),
        abs_bias: mean(&gv.res),
        vert_rms: rms(&vert),
        mne_deg: mean(&gv.ang),
        mne_p95: {
            let mut a = gv.ang.clone();
            a.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            pct_sorted(&a, 0.95)
        },
        // 真值 ∇²≈0（纯平面、鞍面是调和曲面）时比值没有意义，直接置空
        rough_ratio: if rough_true > 1e-4 { rough_fit / rough_true } else { f64::NAN },
        curv_corr: pearson(&lap_fit, &lap_true),
        rel_curv: if kt > 1e-4 { dk / kt } else { f64::NAN },
        epi_grad: pearson(&mag_fit, &mag_true),
        struct_ratio,
        edge_core,
        fill: gv.fill,
        sim7_rms,
        sim7_scale,
        hf_mm_inv: rough_fit,
    }
}

/// 网格残差的块结构占比：块均值标准差 / 整体 RMS。
fn block_ratio_grid(gv: &GridEval, vert: &[f64]) -> f64 {
    let g = gv.g;
    let mut sums = vec![0.0f64; BLOCKS * BLOCKS];
    let mut cnts = vec![0usize; BLOCKS * BLOCKS];
    for j in 0..g {
        for i in 0..g {
            let idx = j * g + i;
            let a = gv.z_fit[idx];
            let b = gv.z_true[idx];
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            let bj = (j * BLOCKS / g).min(BLOCKS - 1);
            let bi = (i * BLOCKS / g).min(BLOCKS - 1);
            sums[bj * BLOCKS + bi] += a - b;
            cnts[bj * BLOCKS + bi] += 1;
        }
    }
    let mut means = Vec::new();
    for k in 0..BLOCKS * BLOCKS {
        if cnts[k] >= 3 {
            means.push(sums[k] / cnts[k] as f64);
        }
    }
    let base = rms(vert);
    if means.len() < 4 || !base.is_finite() || base < 1e-9 {
        return f64::NAN;
    }
    std_dev(&means) / base
}

// ==========================================================================
// 滤波质量：生产 `depth_cloud_from_frames` 的滤波后深度 vs 解析真值
// ==========================================================================

struct FilterEval {
    raw_rmse: f64,
    f_rmse: f64,
    f_p50: f64,
    f_p95: f64,
    f_bias: f64,
    valid_frac: f64,
    /// 残差与真值曲率的相关系数：>0 表示"峰值被压平"（过平滑）
    over_corr: f64,
    mne_deg: f64,
}

fn backproject(pose: &Pose, intr: &Intr640, u: usize, v: usize, z_mm: f64) -> na::Vector3<f64> {
    let dc = na::Vector3::new(
        (u as f64 - intr.cx) / intr.fx,
        (v as f64 - intr.cy) / intr.fy,
        1.0,
    );
    pose.c + pose.r * dc * z_mm
}

fn eval_filter(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    render: &Render,
    frames: &[Vec<u16>],
    quality: &surface_scan::DepthQuality,
) -> FilterEval {
    // 工作分辨率必须与分析口径一致（实机 2×2 复制会被生产链降到 640×400）
    if quality.width * quality.height != LW * LH {
        return FilterEval {
            raw_rmse: f64::NAN,
            f_rmse: f64::NAN,
            f_p50: f64::NAN,
            f_p95: f64::NAN,
            f_bias: f64::NAN,
            valid_frac: f64::NAN,
            over_corr: f64::NAN,
            mne_deg: f64::NAN,
        };
    }
    let raw = frames.first();
    let mut e_raw = Vec::new();
    let mut e_f = Vec::new();
    let mut n_obj = 0usize;
    let mut n_valid = 0usize;
    let mut err_map = vec![f64::NAN; LW * LH];
    for idx in 0..LW * LH {
        if render.kind[idx] != 2 {
            continue;
        }
        let zt = render.z[idx] as f64;
        if zt <= 0.0 {
            continue;
        }
        n_obj += 1;
        if let Some(r) = raw {
            let c = r[idx];
            if c > 0 {
                e_raw.push(c as f64 * 0.1 - zt);
            }
        }
        let zf = quality.z_filtered_mm[idx] as f64;
        if zf > 0.0 {
            n_valid += 1;
            let e = zf - zt;
            e_f.push(e);
            err_map[idx] = e;
        }
    }
    // 真值曲率（像素网格上的拉普拉斯）与残差的相关：过平滑会使残差跟着曲率走
    let mut lap = vec![f64::NAN; LW * LH];
    for v in 1..LH - 1 {
        for u in 1..LW - 1 {
            let idx = v * LW + u;
            if render.kind[idx] != 2
                || render.kind[idx - 1] != 2
                || render.kind[idx + 1] != 2
                || render.kind[idx - LW] != 2
                || render.kind[idx + LW] != 2
            {
                continue;
            }
            let (a, b, c, d, e) = (
                render.z[idx - LW] as f64,
                render.z[idx - 1] as f64,
                render.z[idx] as f64,
                render.z[idx + 1] as f64,
                render.z[idx + LW] as f64,
            );
            if a > 0.0 && b > 0.0 && c > 0.0 && d > 0.0 && e > 0.0 {
                lap[idx] = d - 2.0 * c + b + e - 2.0 * c + a;
            }
        }
    }
    let over_corr = pearson(&lap, &err_map);
    // 滤波后法向 vs 真值法向（3D 邻域叉积，尺度无关）
    let mut ang = Vec::new();
    for v in 1..LH - 1 {
        for u in 1..LW - 1 {
            let idx = v * LW + u;
            if render.kind[idx] != 2 {
                continue;
            }
            let zc = quality.z_filtered_mm[idx] as f64;
            let zl = quality.z_filtered_mm[idx - 1] as f64;
            let zr = quality.z_filtered_mm[idx + 1] as f64;
            let zu = quality.z_filtered_mm[idx - LW] as f64;
            let zd = quality.z_filtered_mm[idx + LW] as f64;
            if zc <= 0.0 || zl <= 0.0 || zr <= 0.0 || zu <= 0.0 || zd <= 0.0 {
                continue;
            }
            let pc = backproject(pose, intr, u, v, zc);
            let pl = backproject(pose, intr, u - 1, v, zl);
            let pr = backproject(pose, intr, u + 1, v, zr);
            let pu = backproject(pose, intr, u, v - 1, zu);
            let pd = backproject(pose, intr, u, v + 1, zd);
            let n = (pr - pl).cross(&(pd - pu));
            if n.norm() < 1e-9 {
                continue;
            }
            let mut n = n.normalize();
            if n.z < 0.0 {
                n = -n;
            }
            if !spec.inside(pc.x, pc.y) {
                continue;
            }
            let nt = spec.normal(pc.x, pc.y);
            ang.push(n.dot(&nt).clamp(-1.0, 1.0).acos().to_degrees());
        }
    }
    let mut abs: Vec<f64> = e_f.iter().map(|x| x.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    FilterEval {
        raw_rmse: rms(&e_raw),
        f_rmse: rms(&e_f),
        f_p50: pct_sorted(&abs, 0.50),
        f_p95: pct_sorted(&abs, 0.95),
        f_bias: mean(&e_f),
        valid_frac: if n_obj == 0 { f64::NAN } else { n_valid as f64 / n_obj as f64 },
        over_corr,
        mne_deg: mean(&ang),
    }
}

// ==========================================================================
// 无真值指标：只用点云 + `FitStat` + σ̂ 质量图
// ==========================================================================

struct NoTruth {
    wrms: f64,
    hi_rms: f64,
    lo_rms: f64,
    /// 高置信度区的残差 RMS / 该区 σ̂ 中位（≤1 表示"没有扭曲可靠数据"）
    hi_twist: f64,
    /// 点集残差的块结构占比（块均值标准差 / 整体 RMS）
    struct_pts: f64,
}

fn point_metrics(
    scan: &surface_scan::DepthScan,
    patch: &SurfPatch,
    z_ref: f64,
    bbox: &[f64; 4],
) -> NoTruth {
    let mut res = Vec::with_capacity(scan.points.len());
    let mut sig = Vec::with_capacity(scan.points.len());
    let mut nx = Vec::with_capacity(scan.points.len());
    let mut ny = Vec::with_capacity(scan.points.len());
    let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for (i, p) in scan.points.iter().enumerate() {
        let (x, y, z) = (p.x * 1000.0, p.y * 1000.0, p.z * 1000.0);
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
        let Some((zf, nf)) = fit_z_normal(patch, x, y, z_ref, bbox) else { continue };
        // 数据点相对拟合面的法向残差（一阶投影；高度场在 (x,y) 上对齐，只有 z 分量进法向）
        let e = (z - zf) * nf.z;
        if !e.is_finite() {
            continue;
        }
        res.push(e);
        sig.push(scan.point_sigma_mm.get(i).copied().unwrap_or(0.0) as f64);
        nx.push(x);
        ny.push(y);
    }
    if res.is_empty() {
        return NoTruth { wrms: f64::NAN, hi_rms: f64::NAN, lo_rms: f64::NAN, hi_twist: f64::NAN, struct_pts: f64::NAN };
    }
    let mut s_sorted: Vec<f64> = sig.iter().copied().filter(|x| x.is_finite()).collect();
    s_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let s_med = pct_sorted(&s_sorted, 0.5);
    let mut wsum = 0.0;
    let mut w = 0.0;
    let mut hi = Vec::new();
    let mut lo = Vec::new();
    let mut hi_sig = Vec::new();
    for i in 0..res.len() {
        let s2 = sig[i] * sig[i];
        let wi = 1.0 / (s2 + 0.25);
        wsum += wi * res[i] * res[i];
        w += wi;
        if sig[i] <= s_med {
            hi.push(res[i]);
            hi_sig.push(sig[i]);
        } else {
            lo.push(res[i]);
        }
    }
    let wrms = if w > 1e-12 { (wsum / w).sqrt() } else { f64::NAN };
    hi_sig.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let hi_sig_med = pct_sorted(&hi_sig, 0.5);
    let hi_rms = rms(&hi);
    // 分母设 0.2mm 地板（约 2 倍量化步长）：Clean 档 σ̂ 只有量化噪声量级，不能除出天文数字
    let hi_twist = if hi_sig_med.is_finite() { hi_rms / hi_sig_med.max(0.2) } else { f64::NAN };
    let base = rms(&res);
    let struct_pts = block_ratio_points(&res, &nx, &ny, x0, x1, y0, y1, base);
    NoTruth { wrms, hi_rms, lo_rms: rms(&lo), hi_twist, struct_pts }
}

fn block_ratio_points(
    res: &[f64],
    xs: &[f64],
    ys: &[f64],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    base: f64,
) -> f64 {
    let (ex, ey) = ((x1 - x0).max(1e-9), (y1 - y0).max(1e-9));
    let mut sums = vec![0.0f64; BLOCKS * BLOCKS];
    let mut cnts = vec![0usize; BLOCKS * BLOCKS];
    for i in 0..res.len() {
        let bx = (((xs[i] - x0) / ex) * BLOCKS as f64).floor() as i64;
        let by = (((ys[i] - y0) / ey) * BLOCKS as f64).floor() as i64;
        let bx = bx.clamp(0, BLOCKS as i64 - 1) as usize;
        let by = by.clamp(0, BLOCKS as i64 - 1) as usize;
        sums[by * BLOCKS + bx] += res[i];
        cnts[by * BLOCKS + bx] += 1;
    }
    let mut means = Vec::new();
    for k in 0..BLOCKS * BLOCKS {
        if cnts[k] >= 3 {
            means.push(sums[k] / cnts[k] as f64);
        }
    }
    if means.len() < 4 || !base.is_finite() || base < 1e-9 {
        return f64::NAN;
    }
    std_dev(&means) / base
}

// ==========================================================================
// 一行实验记录
// ==========================================================================

#[derive(Clone)]
struct Row {
    group: String,
    series: String,
    shape: String,
    size_mm: f64,
    noise: String,
    view: String,
    curv: f64,
    ok: bool,
    note: String,
    n_fit: usize,
    is_nurbs: bool,
    // 滤波（无真值不可得，只有仿真里有）
    filt_raw: f64,
    filt_rmse: f64,
    filt_p50: f64,
    filt_p95: f64,
    filt_bias: f64,
    filt_valid: f64,
    filt_over: f64,
    filt_mne: f64,
    // 拟合 · 无真值
    fit_rms: f64,
    fit_body: f64,
    fit_p50: f64,
    fit_p95: f64,
    fit_max: f64,
    fit_bias: f64,
    outlier: f64,
    wrms: f64,
    hi_rms: f64,
    lo_rms: f64,
    hi_twist: f64,
    struct_pts: f64,
    // 拟合 · 有真值
    abs_rms: f64,
    abs_p50: f64,
    abs_p95: f64,
    abs_p99: f64,
    abs_max: f64,
    abs_bias: f64,
    vert_rms: f64,
    mne: f64,
    mne_p95: f64,
    rough: f64,
    cur_corr: f64,
    rel_curv: f64,
    epi: f64,
    struct_ratio: f64,
    edge_core: f64,
    fill: f64,
    sim7: f64,
    sim7_s: f64,
    hf: f64,
    aic: f64,
    aicc: f64,
    bic: f64,
    k_params: usize,
}

impl Row {
    fn failed(
        group: &str,
        series: &str,
        shape: &str,
        size_mm: f64,
        noise: &str,
        view: &str,
        curv: f64,
        note: String,
    ) -> Self {
        Self {
            group: group.to_string(),
            series: series.to_string(),
            shape: shape.to_string(),
            size_mm,
            noise: noise.to_string(),
            view: view.to_string(),
            curv,
            ok: false,
            note,
            n_fit: 0,
            is_nurbs: false,
            filt_raw: f64::NAN,
            filt_rmse: f64::NAN,
            filt_p50: f64::NAN,
            filt_p95: f64::NAN,
            filt_bias: f64::NAN,
            filt_valid: f64::NAN,
            filt_over: f64::NAN,
            filt_mne: f64::NAN,
            fit_rms: f64::NAN,
            fit_body: f64::NAN,
            fit_p50: f64::NAN,
            fit_p95: f64::NAN,
            fit_max: f64::NAN,
            fit_bias: f64::NAN,
            outlier: f64::NAN,
            wrms: f64::NAN,
            hi_rms: f64::NAN,
            lo_rms: f64::NAN,
            hi_twist: f64::NAN,
            struct_pts: f64::NAN,
            abs_rms: f64::NAN,
            abs_p50: f64::NAN,
            abs_p95: f64::NAN,
            abs_p99: f64::NAN,
            abs_max: f64::NAN,
            abs_bias: f64::NAN,
            vert_rms: f64::NAN,
            mne: f64::NAN,
            mne_p95: f64::NAN,
            rough: f64::NAN,
            cur_corr: f64::NAN,
            rel_curv: f64::NAN,
            epi: f64::NAN,
            struct_ratio: f64::NAN,
            edge_core: f64::NAN,
            fill: f64::NAN,
            sim7: f64::NAN,
            sim7_s: f64::NAN,
            hf: f64::NAN,
            aic: f64::NAN,
            aicc: f64::NAN,
            bic: f64::NAN,
            k_params: 0,
        }
    }

    fn representation(&self) -> &'static str {
        if !self.ok {
            "失败"
        } else if self.is_nurbs {
            "NURBS"
        } else {
            "二次面"
        }
    }
}

struct CaseMeta<'a> {
    group: &'a str,
    series: &'a str,
    noise: &'a str,
    view: &'a str,
    curv: f64,
    alpha: f64,
    beta: f64,
    shape: &'a ShapeSpec,
    model: &'a NoiseModel,
    size_mm: f64,
}

/// 跑一个场景：解析渲染 → 噪声 → 生产链滤波 → 生产拟合 → 两套指标。
fn run_case(meta: &CaseMeta, cfg: &config::AppConfig, intr: &Intr640) -> Row {
    let spec = meta.shape;
    let label = spec.label();
    let res = (|| -> Result<Row> {
        let dist = (TABLE_Z_MM - meta.shape.g0_mm).max(80.0);
        let pose = pose_aim(meta.shape.g0_mm, dist, meta.alpha, meta.beta);
        let render = render_shape(meta.shape, &pose, intr);
        let seed = seed_of(&format!(
            "{}|{}|{}|{}|{}|{}|{:.1}",
            meta.series, meta.noise, meta.view, meta.curv, label, meta.size_mm, meta.alpha
        ));
        let mut eng = NoiseEngine::new(meta.model.clone(), &render.z, &render.kind, seed);
        let frames: Vec<Vec<u16>> = (0..NFRAMES).map(|_| eng.next_depth()).collect();

        let mut cfg2 = cfg.clone();
        cfg2.vision.screw.mask_enable = false;
        surface_scan::set_nurbs_curv_lambda(meta.curv);
        surface_scan::set_nurbs_ctrl_mm(20.0);
        surface_scan::set_nurbs_tik0(1e-3);

        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let iso = pose_to_iso(&pose);
        let mut k = 0usize;
        let scan = surface_scan::depth_cloud_from_frames(
            &cfg2,
            iso,
            t_b_p,
            None,
            || {
                if k >= frames.len() {
                    return None;
                }
                let f = frame_from_latent(&frames[k], k);
                k += 1;
                Some(f)
            },
            || {},
        )?;
        if scan.points.len() < 9 {
            return Err(anyhow!(
                "生产链有效点只有 {} 个（域选择或深度有效率不足）",
                scan.points.len()
            ));
        }
        // `depth_cloud_from_frames` 内部按 `cfg.depth.nurbs_curv_k` 重设过曲率惩罚，
        // 拟合前要按本场景的 λ 再设一次（NURBS 另有自适应上限，见附录 N §6.4）。
        surface_scan::set_nurbs_curv_lambda(meta.curv);
        surface_scan::set_nurbs_ctrl_mm(20.0);
        surface_scan::set_nurbs_tik0(1e-3);
        let surf: Surface = surface_scan::from_points(&scan.points, t_b_p, "r36_sim", &label, "depth")?;
        let patch = surf.patches.first().ok_or_else(|| anyhow!("拟合结果没有面片"))?;
        let fs = &patch.fit;

        // 数据点 bbox（p 系 mm）→ 真值评估窗口（内缩 2%，避开边缘外推区）
        let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        let mut zs = Vec::with_capacity(scan.points.len());
        for p in &scan.points {
            let (x, y, z) = (p.x * 1000.0, p.y * 1000.0, p.z * 1000.0);
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            zs.push(z);
        }
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let z_ref = pct_sorted(&zs, 0.5);
        let ix = 0.02 * (x1 - x0).max(1.0);
        let iy = 0.02 * (y1 - y0).max(1.0);
        let window = [x0 + ix, x1 - ix, y0 + iy, y1 - iy];
        if window[1] - window[0] < 5.0 || window[3] - window[2] < 5.0 {
            return Err(anyhow!("有效数据范围过小（{:.1}×{:.1}mm）", window[1] - window[0], window[3] - window[2]));
        }

        let fv = eval_filter(meta.shape, &pose, intr, &render, &frames, &scan.quality);
        let bbox = match &patch.nurbs {
            Some(nb) => nurbs_xy_bbox(nb),
            None => window,
        };
        let nv = point_metrics(&scan, patch, z_ref, &bbox);
        let gv = eval_grid(meta.shape, patch, window, z_ref);
        let tm = truth_metrics(&gv);

        let k_params = match &patch.nurbs {
            Some(nb) => nb.nu() * nb.nv() * 3,
            None => 10,
        };
        let n = fs.n.max(1) as f64;
        let kf = k_params as f64;
        let rss = (n * fs.rms_mm * fs.rms_mm).max(1e-12);
        let aic = n * (rss / n).ln() + 2.0 * kf;
        let aicc = if n > kf + 1.0 {
            aic + 2.0 * kf * (kf + 1.0) / (n - kf - 1.0)
        } else {
            f64::NAN
        };
        let bic = n * (rss / n).ln() + kf * n.ln();

        Ok(Row {
            group: meta.group.to_string(),
            series: meta.series.to_string(),
            shape: label.clone(),
            size_mm: meta.size_mm,
            noise: meta.noise.to_string(),
            view: meta.view.to_string(),
            curv: meta.curv,
            ok: true,
            note: String::new(),
            n_fit: fs.n,
            is_nurbs: patch.nurbs.is_some(),
            filt_raw: fv.raw_rmse,
            filt_rmse: fv.f_rmse,
            filt_p50: fv.f_p50,
            filt_p95: fv.f_p95,
            filt_bias: fv.f_bias,
            filt_valid: fv.valid_frac,
            filt_over: fv.over_corr,
            filt_mne: fv.mne_deg,
            fit_rms: fs.rms_mm,
            fit_body: fs.rms_body_mm,
            fit_p50: fs.p50_mm,
            fit_p95: fs.p95_mm,
            fit_max: fs.max_mm,
            fit_bias: fs.mean_signed_mm,
            outlier: fs.outlier_frac,
            wrms: nv.wrms,
            hi_rms: nv.hi_rms,
            lo_rms: nv.lo_rms,
            hi_twist: nv.hi_twist,
            struct_pts: nv.struct_pts,
            abs_rms: tm.abs_rms,
            abs_p50: tm.abs_p50,
            abs_p95: tm.abs_p95,
            abs_p99: tm.abs_p99,
            abs_max: tm.abs_max,
            abs_bias: tm.abs_bias,
            vert_rms: tm.vert_rms,
            mne: tm.mne_deg,
            mne_p95: tm.mne_p95,
            rough: tm.rough_ratio,
            cur_corr: tm.curv_corr,
            rel_curv: tm.rel_curv,
            epi: tm.epi_grad,
            struct_ratio: tm.struct_ratio,
            edge_core: tm.edge_core,
            fill: tm.fill,
            sim7: tm.sim7_rms,
            sim7_s: tm.sim7_scale,
            hf: tm.hf_mm_inv,
            aic,
            aicc,
            bic,
            k_params,
        })
    })();
    match res {
        Ok(r) => r,
        Err(e) => Row::failed(
            meta.group,
            meta.series,
            &label,
            meta.size_mm,
            meta.noise,
            meta.view,
            meta.curv,
            format!("{e:#}"),
        ),
    }
}

// ==========================================================================
// 场景矩阵与产物
// ==========================================================================

pub(crate) fn shape_of(kind: ShapeKind, half_mm: f64) -> ShapeSpec {
    let amp = match kind {
        ShapeKind::Plane | ShapeKind::Saddle => 0.0,
        ShapeKind::Dome | ShapeKind::Bowl => 0.30 * half_mm,
        ShapeKind::CylRidge | ShapeKind::CylGroove => 0.30 * half_mm,
        ShapeKind::Ripple => 0.10 * half_mm,
        ShapeKind::Step => 0.40 * half_mm,
    };
    let outline = match kind {
        ShapeKind::Dome | ShapeKind::Bowl => Outline::Disk,
        _ => Outline::Rect,
    };
    ShapeSpec {
        kind,
        half_mm,
        g0_mm: SADDLE_G0_MM,
        amp_mm: amp,
        wave_mm: 1.6 * half_mm,
        step_w_mm: 3.0,
        outline,
    }
}

fn j(v: f64) -> Value {
    if v.is_finite() { Value::from(v) } else { Value::Null }
}

fn row_json(r: &Row) -> Value {
    json!({
        "group": r.group, "series": r.series, "shape": r.shape, "size_mm": j(r.size_mm),
        "noise": r.noise, "view": r.view, "curv": j(r.curv), "ok": r.ok, "note": r.note,
        "n_fit": r.n_fit, "representation": r.representation(),
        "filter_raw_rmse_mm": j(r.filt_raw), "filter_rmse_mm": j(r.filt_rmse),
        "filter_p50_mm": j(r.filt_p50), "filter_p95_mm": j(r.filt_p95),
        "filter_bias_mm": j(r.filt_bias), "filter_valid_frac": j(r.filt_valid),
        "filter_oversmooth_corr": j(r.filt_over), "filter_mne_deg": j(r.filt_mne),
        "fit_rms_mm": j(r.fit_rms), "fit_body_rms_mm": j(r.fit_body),
        "fit_p50_mm": j(r.fit_p50), "fit_p95_mm": j(r.fit_p95), "fit_max_mm": j(r.fit_max),
        "fit_bias_mm": j(r.fit_bias), "fit_outlier_frac": j(r.outlier),
        "wrms_mm": j(r.wrms), "hi_rms_mm": j(r.hi_rms), "lo_rms_mm": j(r.lo_rms),
        "hi_twist": j(r.hi_twist), "struct_pts": j(r.struct_pts),
        "abs_rms_mm": j(r.abs_rms), "abs_p50_mm": j(r.abs_p50), "abs_p95_mm": j(r.abs_p95),
        "abs_p99_mm": j(r.abs_p99), "abs_max_mm": j(r.abs_max), "abs_bias_mm": j(r.abs_bias),
        "vert_rms_mm": j(r.vert_rms), "mne_deg": j(r.mne), "mne_p95_deg": j(r.mne_p95),
        "rough_ratio": j(r.rough), "curv_corr": j(r.cur_corr), "rel_curv_err": j(r.rel_curv),
        "epi_grad": j(r.epi), "struct_ratio": j(r.struct_ratio), "edge_core_ratio": j(r.edge_core),
        "grid_fill": j(r.fill), "sim7_rms_mm": j(r.sim7), "sim7_scale": j(r.sim7_s),
        "hf_mm_inv": j(r.hf), "aic": j(r.aic), "aicc": j(r.aicc), "bic": j(r.bic),
        "k_params": r.k_params,
    })
}

/// 无真值候选指标（名字 → 取值；方向均为"越小越好"，用于与真值误差做秩相关与成对判别）。
const CANDIDATES: [&str; 12] = [
    "FitStat.rms",
    "FitStat.主体rms",
    "FitStat.p95",
    "FitStat.max",
    "离群率",
    "偏置绝对值",
    "σ̂加权rms",
    "高置信度rms",
    "低置信度rms",
    "hi_twist",
    "点集结构占比",
    "曲面高频能量",
];

fn cand_value(name: &str, r: &Row) -> f64 {
    match name {
        "FitStat.rms" => r.fit_rms,
        "FitStat.主体rms" => r.fit_body,
        "FitStat.p95" => r.fit_p95,
        "FitStat.max" => r.fit_max,
        "离群率" => r.outlier,
        "偏置绝对值" => r.fit_bias.abs(),
        "σ̂加权rms" => r.wrms,
        "高置信度rms" => r.hi_rms,
        "低置信度rms" => r.lo_rms,
        "hi_twist" => r.hi_twist,
        "点集结构占比" => r.struct_pts,
        "曲面高频能量" => r.hf,
        _ => f64::NAN,
    }
}

/// 成对判别力：同一 series 内两两比较，"真值更差的那次"指标是否也更大。
fn auc_pair(m: &[f64], t: &[f64]) -> f64 {
    let mut win = 0.0;
    let mut n = 0.0;
    for i in 0..m.len() {
        for k in i + 1..m.len() {
            let dt = t[i] - t[k];
            if dt.abs() < 1e-9 {
                continue;
            }
            let dm = m[i] - m[k];
            n += 1.0;
            if dm.abs() < 1e-12 {
                win += 0.5;
            } else if dm * dt > 0.0 {
                win += 1.0;
            }
        }
    }
    if n < 1.0 { f64::NAN } else { win / n }
}

struct MetricScore {
    name: &'static str,
    rho: f64,
    auc: f64,
    groups: usize,
}

fn metric_scores(rows: &[Row]) -> Vec<MetricScore> {
    // 只在"同一 series 内只变一个因素"的行上做组内比较
    let mut series: Vec<String> = Vec::new();
    for r in rows {
        if !r.ok || !(r.group == "噪声档" || r.group == "材质/纹理" || r.group == "曲率正则") {
            continue;
        }
        if !series.contains(&r.series) {
            series.push(r.series.clone());
        }
    }
    let mut out = Vec::new();
    for name in CANDIDATES {
        let mut rhos = Vec::new();
        let mut aucs = Vec::new();
        for s in &series {
            let rr: Vec<&Row> = rows.iter().filter(|r| r.ok && &r.series == s).collect();
            if rr.len() < 3 {
                continue;
            }
            let x: Vec<f64> = rr.iter().map(|r| cand_value(name, *r)).collect();
            let y: Vec<f64> = rr.iter().map(|r| r.abs_rms).collect();
            if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let rho = spearman(&x, &y);
            if rho.is_finite() {
                rhos.push(rho);
            }
            let a = auc_pair(&x, &y);
            if a.is_finite() {
                aucs.push(a);
            }
        }
        out.push(MetricScore {
            name,
            rho: mean(&rhos),
            auc: mean(&aucs),
            groups: rhos.len().min(aucs.len()),
        });
    }
    out
}

fn md_table(head: &[&str], rows: &[Vec<String>]) -> String {
    let mut s = String::new();
    s.push_str("| ");
    s.push_str(&head.join(" | "));
    s.push_str(" |\n|");
    for _ in head {
        s.push_str(" --- |");
    }
    s.push('\n');
    for r in rows {
        s.push_str("| ");
        s.push_str(&r.join(" | "));
        s.push_str(" |\n");
    }
    s
}

fn common_cols(r: &Row) -> Vec<String> {
    vec![
        r.shape.clone(),
        fmt(r.size_mm, 0),
        r.noise.clone(),
        r.view.clone(),
        r.representation().to_string(),
    ]
}

/// `r36eval`：形状 × 尺寸 × 噪声 × 材质 × 视位 × 曲率正则的全矩阵，两套指标一起落盘。
pub fn r36eval(out: &Path) -> Result<String> {
    let cfg_arc = config::config();
    let cfg: config::AppConfig = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    let mut rows: Vec<Row> = Vec::new();

    // ---- 1) 形状 × 尺寸 × 噪声 ----
    let kinds = [
        ShapeKind::Plane,
        ShapeKind::Saddle,
        ShapeKind::Dome,
        ShapeKind::Bowl,
        ShapeKind::CylRidge,
        ShapeKind::CylGroove,
        ShapeKind::Ripple,
        ShapeKind::Step,
    ];
    let noises = [
        ("无噪声", NoiseMode::Clean),
        ("轻噪声（纸盒级）", NoiseMode::Mild),
        ("重噪声+视差层（本机工件级）", NoiseMode::SevereV3),
    ];
    for &half in &[50.0f64, 75.0, 100.0] {
        for &kind in &kinds {
            let spec = shape_of(kind, half);
            for &(nl, mode) in &noises {
                let model = NoiseModel::for_mode(mode);
                let size = half * 2.0;
                let series = format!("噪声|{}|{size:.0}", spec.label());
                eprintln!("[r36eval] 噪声 {} {size:.0}mm {nl}", spec.label());
                let meta = CaseMeta {
                    group: "噪声档",
                    series: series.as_str(),
                    noise: nl,
                    view: "正面(0°,0°)",
                    curv: 10.0,
                    alpha: 0.0,
                    beta: 0.0,
                    shape: &spec,
                    model: &model,
                    size_mm: size,
                };
                rows.push(run_case(&meta, &cfg, &intr));
            }
        }
    }

    // ---- 2) 材质 / 纹理（同一形状同一尺寸，只换噪声档与增益） ----
    {
        let spec = shape_of(ShapeKind::Saddle, 100.0);
        let mats: [(&str, NoiseMode, f64, f64, f64); 5] = [
            ("喷哑光显影剂（判决实验有效分支）", NoiseMode::Baseline, 1.0, 1.0, 1.0),
            ("纸盒/普通哑光", NoiseMode::Mild, 1.0, 1.0, 1.0),
            ("白树脂（无纹理）", NoiseMode::SevereV2, 1.0, 1.0, 1.0),
            ("高光/视差层", NoiseMode::SevereV3, 1.0, 1.0, 1.0),
            ("无纹理且缺测加重", NoiseMode::SevereV2, 1.1, 1.6, 1.1),
        ];
        let series = format!("材质|{}|200", spec.label());
        for (name, mode, pg, mg, cg) in mats {
            let mut model = NoiseModel::for_mode(mode);
            model.p_span *= pg;
            model.miss_span = (model.miss_span * mg).min(0.5);
            model.obj_core_scale *= cg;
            eprintln!("[r36eval] 材质 {name}");
            let meta = CaseMeta {
                group: "材质/纹理",
                series: series.as_str(),
                noise: name,
                view: "正面(0°,0°)",
                curv: 10.0,
                alpha: 0.0,
                beta: 0.0,
                shape: &spec,
                model: &model,
                size_mm: 200.0,
            };
            rows.push(run_case(&meta, &cfg, &intr));
        }
    }

    // ---- 3) 倾斜视位（检验指标是否随入射角退化） ----
    for &kind in &[ShapeKind::Saddle, ShapeKind::Dome] {
        let spec = shape_of(kind, 100.0);
        let model = NoiseModel::for_mode(NoiseMode::Mild);
        let series = format!("视位|{}|200", spec.label());
        for (a, b, vl) in [(25.0, 0.0, "绕p-X+25°"), (0.0, 25.0, "绕p-Y+25°")] {
            eprintln!("[r36eval] 视位 {} {vl}", spec.label());
            let meta = CaseMeta {
                group: "倾斜视位",
                series: series.as_str(),
                noise: "轻噪声（纸盒级）",
                view: vl,
                curv: 10.0,
                alpha: a,
                beta: b,
                shape: &spec,
                model: &model,
                size_mm: 200.0,
            };
            rows.push(run_case(&meta, &cfg, &intr));
        }
    }

    // ---- 4) 曲率正则 λ 扫描（过平滑 / 过拟合的方向性检验） ----
    for &kind in &[ShapeKind::Ripple, ShapeKind::Step, ShapeKind::Dome] {
        let spec = shape_of(kind, 100.0);
        let model = NoiseModel::for_mode(NoiseMode::Mild);
        let series = format!("正则|{}|200|轻", spec.label());
        for k in [0.0f64, 1.0, 10.0, 50.0] {
            eprintln!("[r36eval] 正则 {} k={k}", spec.label());
            let nlabel = format!("k={k}");
            let meta = CaseMeta {
                group: "曲率正则",
                series: series.as_str(),
                noise: nlabel.as_str(),
                view: "正面(0°,0°)",
                curv: k,
                alpha: 0.0,
                beta: 0.0,
                shape: &spec,
                model: &model,
                size_mm: 200.0,
            };
            rows.push(run_case(&meta, &cfg, &intr));
        }
    }

    // ---- 5) 能力边界探针：小件（域面积 5% 门槛） ----
    for &kind in &[ShapeKind::Plane, ShapeKind::Bowl] {
        let spec = shape_of(kind, 30.0);
        let model = NoiseModel::for_mode(NoiseMode::Clean);
        let series = format!("小件|{}|60", spec.label());
        eprintln!("[r36eval] 小件 {} 60mm", spec.label());
        let meta = CaseMeta {
            group: "小件边界",
            series: series.as_str(),
            noise: "无噪声",
            view: "正面(0°,0°)",
            curv: 10.0,
            alpha: 0.0,
            beta: 0.0,
            shape: &spec,
            model: &model,
            size_mm: 60.0,
        };
        rows.push(run_case(&meta, &cfg, &intr));
    }

    // ---- 落盘 ----
    let arr: Vec<Value> = rows.iter().map(row_json).collect();
    std::fs::write(
        out.join("metrics.json"),
        serde_json::to_string_pretty(&json!({ "rows": arr, "grid": GRID, "blocks": BLOCKS, "frames": NFRAMES }))?,
    )?;
    let scores = metric_scores(&rows);
    Ok(render_report(out, &rows, &scores))
}

fn render_report(out: &Path, rows: &[Row], scores: &[MetricScore]) -> String {
    let mut o = String::new();
    o.push_str("### R36 · 曲面滤波与拟合质量指标：多形状 / 多尺寸 / 多材质仿真评估\n\n");
    o.push_str(&format!(
        "> 产物：`{}`（`metrics.json` 为逐行原始数）。\n\
         > 指标定义与选型依据见 `技术文档/附录L_仿真实验方法与能力边界.md` §L.5；\n\
         > 每视位 {} 帧、评估网格 {}×{}、残差块 {}×{}；高度场为单值曲面（悬垂/侧壁不在此列）。\n\n",
        out.display(), NFRAMES, GRID, GRID, BLOCKS, BLOCKS
    ));
    o.push_str("**列名口径**：`absRMS`=拟合曲面在数据支撑域内 81×81 均匀采样到解析真值的法向 RMS（有真值，仅仿真）；\n");
    o.push_str("`FitStr.rms`=生产 `FitStat.rms_mm`（数据点上的内残差，无真值可得）；");
    o.push_str("`MNE`=平均法向夹角；`粗糙比`=∇²z 的 RMS 比（拟合/真值，1 为理想）；`曲率相关`=∇² 图相关；\n");
    o.push_str("`结构占比`=残差块均值标准差 / 整体 RMS（≈0.1 为随机底噪，→1 为系统性偏差）；`边/核`=边缘带 RMS / 核心带 RMS。\n\n");

    // 1) 噪声矩阵
    let noise_rows: Vec<&Row> = rows.iter().filter(|r| r.group == "噪声档").collect();
    let mut t = Vec::new();
    for &r in &noise_rows {
        let mut c = common_cols(r);
        c.push(r.n_fit.to_string());
        c.push(fmt(r.abs_rms, 3));
        c.push(fmt(r.abs_p95, 3));
        c.push(fmt(r.mne, 2));
        c.push(fmt(r.rough, 3));
        c.push(fmt(r.cur_corr, 3));
        c.push(fmt(r.struct_ratio, 3));
        c.push(fmt(r.edge_core, 2));
        c.push(fmt(r.fit_rms, 3));
        c.push(fmt(r.hi_twist, 2));
        t.push(c);
    }
    o.push_str("#### 1. 形状 × 尺寸 × 噪声（滤波器与拟合链同一条生产链）\n\n");
    o.push_str(&md_table(
        &[
            "形状", "尺寸mm", "噪声", "视位", "表示", "点n", "absRMS", "absP95", "MNE°", "粗糙比", "曲率相关",
            "结构占比", "边/核", "FitStr.rms", "hi_twist",
        ],
        &t,
    ));
    o.push('\n');

    // 2) 指标判别力
    let mut t = Vec::new();
    for s in scores {
        let verdict = if !s.auc.is_finite() {
            "样本不足"
        } else if s.auc >= 0.90 {
            "可用（几乎总能分出更差的那次）"
        } else if s.auc >= 0.75 {
            "有条件（组内多数可分，需配合其它指标）"
        } else {
            "不可单独用"
        };
        t.push(vec![
            s.name.to_string(),
            fmt(s.rho, 3),
            fmt(s.auc, 3),
            s.groups.to_string(),
            verdict.to_string(),
        ]);
    }
    o.push_str("#### 2. 无真值指标的判别力（对标 absRMS）\n\n");
    o.push_str("> 只列**实机可得**的指标（滤波层误差与 `edge_core` 需要真值，不在此列）。ρ=同一 series 内指标与 absRMS 的 Spearman 秩相关均值（正=同向）；AUC=成对比较中\"真值更差的那次指标也更大\"的比例，0.5=瞎猜。\n\n");
    o.push_str(&md_table(&["指标", "ρ均值", "AUC均值", "组数", "判读"], &t));
    o.push('\n');

    // 3) 材质
    let mut t = Vec::new();
    for r in rows.iter().filter(|r| r.group == "材质/纹理") {
        t.push(vec![
            r.noise.clone(),
            r.representation().to_string(),
            fmt(r.abs_rms, 3),
            fmt(r.mne, 2),
            fmt(r.rough, 3),
            fmt(r.outlier, 3),
            fmt(r.hi_twist, 2),
            fmt(r.filt_rmse, 3),
            fmt(r.filt_over, 3),
        ]);
    }
    o.push_str("#### 3. 材质 / 纹理（同一鞍面 200mm，只换噪声档与增益）\n\n");
    o.push_str(&md_table(
        &["材质/纹理", "表示", "absRMS", "MNE°", "粗糙比", "离群率", "hi_twist", "滤波RMSE", "过平滑相关"],
        &t,
    ));
    o.push('\n');

    // 4) 正则扫描
    let mut t = Vec::new();
    for r in rows.iter().filter(|r| r.group == "曲率正则") {
        t.push(vec![
            r.shape.clone(),
            fmt(r.curv, 0),
            r.representation().to_string(),
            fmt(r.abs_rms, 3),
            fmt(r.rough, 3),
            fmt(r.mne, 2),
            fmt(r.fit_rms, 3),
            fmt(r.hf, 5),
        ]);
    }
    o.push_str("#### 4. 曲率正则 λ 扫描（过平滑 / 过拟合的方向性）\n\n");
    o.push_str(&md_table(
        &["形状", "k", "表示", "absRMS", "粗糙比", "MNE°", "FitStr.rms", "高频能量(1/mm)"],
        &t,
    ));
    o.push('\n');

    // 5) 倾斜视位
    let mut t = Vec::new();
    for r in rows.iter().filter(|r| r.group == "倾斜视位") {
        t.push(vec![
            r.shape.clone(),
            r.view.clone(),
            fmt(r.abs_rms, 3),
            fmt(r.mne, 2),
            fmt(r.struct_ratio, 3),
            fmt(r.edge_core, 2),
            fmt(r.rough, 3),
        ]);
    }
    o.push_str("#### 5. 倾斜视位（同一形状，只改入射角）\n\n");
    o.push_str(&md_table(&["形状", "视位", "absRMS", "MNE°", "结构占比", "边/核", "粗糙比"], &t));
    o.push('\n');

    // 6) 小件边界
    let mut t = Vec::new();
    for r in rows.iter().filter(|r| r.group == "小件边界") {
        t.push(vec![
            r.shape.clone(),
            fmt(r.size_mm, 0),
            (if r.ok { "通过" } else { "失败" }).to_string(),
            if r.ok { format!("absRMS {}", fmt(r.abs_rms, 3)) } else { r.note.clone() },
        ]);
    }
    o.push_str("#### 6. 能力边界探针：60mm 小件（域面积 5% 门槛）\n\n");
    o.push_str(&md_table(&["形状", "尺寸mm", "结果", "说明"], &t));
    o.push('\n');

    // 7) 自动结论
    let mut usable: Vec<&MetricScore> = scores.iter().filter(|s| s.auc.is_finite() && s.auc >= 0.90).collect();
    usable.sort_by(|a, b| b.auc.partial_cmp(&a.auc).unwrap_or(std::cmp::Ordering::Equal));
    let mut poor: Vec<&MetricScore> = scores.iter().filter(|s| s.auc.is_finite() && s.auc < 0.75).collect();
    poor.sort_by(|a, b| a.auc.partial_cmp(&b.auc).unwrap_or(std::cmp::Ordering::Equal));
    o.push_str("#### 7. 本轮自动结论（由数据生成，勿脱离表格引用）\n\n");
    if usable.is_empty() {
        o.push_str("- 没有任何无真值指标的组内 AUC ≥ 0.90：**不能**用单一内部指标替代真值精度判断。\n");
    } else {
        let names: Vec<String> = usable.iter().take(4).map(|s| format!("{}（AUC {:.2}）", s.name, s.auc)).collect();
        o.push_str(&format!("- 组内判别力最好的无真值指标：{}。\n", names.join("、")));
    }
    if !poor.is_empty() {
        let names: Vec<String> = poor.iter().take(5).map(|s| format!("{}（AUC {:.2}）", s.name, s.auc)).collect();
        o.push_str(&format!("- 明确不可单独使用：{}。\n", names.join("、")));
    }
    let best_rho = scores
        .iter()
        .filter(|s| s.rho.is_finite())
        .max_by(|a, b| a.rho.partial_cmp(&b.rho).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(b) = best_rho {
        o.push_str(&format!("- 与 absRMS 秩相关最高：{}（ρ {:.3}）。\n", b.name, b.rho));
    }
    o.push_str("- `曲面高频能量` 与 `粗糙比` 只在有真值时可比；无真值时它只反映\"平滑程度\"，方向不唯一（既可能过平滑也可能残留噪声），不能当质量分。\n");
    o.push_str("- 滤波层误差（RMSE/法向）与最终曲面误差**不是同一件事**：前者只管深度图这一层，后者还受域选择、剔点与模型竞争影响；实机两样都拿不到真值，只能靠本表 AUC 高的那几个内部量。\n");
    o.push_str("- 小件失败与算法无关：生产 `pick_work_domain` 要域面积 ≥5%，60mm 件在 247.7mm 视距下只占约 2.3% 画面（阈值约 89mm 边长）。\n");
    o
}
