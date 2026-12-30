//! 仿真实验环境的**几何与深度渲染内核**（唯一实现）。
//!
//! 这份代码从 `examples/sim_lab/{surface_eval,preview_bench}.rs` 下沉而来。下沉的唯一理由是
//! UI 要用它：`examples/` 里的代码不能被 `src/` 引用，而"点按钮生成深度图"必须在进程内算完。
//!
//! # 能力边界
//!
//! 只做**高度场**（单值曲面 `z = f(x,y)`）。悬垂、侧壁、封闭曲面不在此列；
//! 倾倒类振动也不行（同一个 `(x,y)` 会有两个 `z`）。
//!
//! # 渲染主路径
//!
//! `A1（轮廓外 O(1) 出局）+ 相干（左邻 8 段）+ 并行（按行块）+ 二分 20`。
//! 实测（848×530，16 线程）最慢形状 44 ms、平面 9.6 ms，`kind` 与全搜索完全相同、
//! 工件像素 `max|Δz| ≤ 3.05×10⁻⁵ mm`。依据见 `_analysis/R36_analyze_20261228_02/README.md` §3.7。
//!
//! # 三条不许破的约束
//!
//! 1. **相干必须带回退**：小区域找不到变号就回退原区间。去掉它，轮廓边界会静默少一圈像素。
//! 2. **相干只许用左邻**：跨行传提示会破坏行块并行（输出地址不连续、要加锁）。
//! 3. **逐像素循环只许有一份**：串行/并行共用 [`render_rows`]，不许为并行另写一段。

use anyhow::Result;
use nalgebra as na;

/// 实机新视位空场时间中位深度（光轴 Z，mm）——正面视位的桌面深度。
pub const TABLE_Z_MM: f64 = 281.7;
/// 鞍面中心离桌面的高度（mm）。
pub const SADDLE_G0_MM: f64 = 34.0;
/// 640×400 分析口径（`EXP-79` 的标定口径）。
pub const LW: usize = 640;
pub const LH: usize = 400;

/// 搜索区间下界（mm，沿射线的 γ）。太靠近光心会退化成"相机内部求交"。
const G_LO: f64 = 1.0e-3;
/// 全区间段数（参考真值用）。
const MARCH: usize = 96;
/// 相干小区域的段数下限（再小就漏薄特征）。
///
/// **必须与 examples 的 S3 路径一致取 4**：纯相干版取 8、全量消融版取 4，
/// 差这 4 段会让二分起点不同，结果差 ~3×10⁻⁵ mm（远小于码值，但破坏"逐位相同"的回归判据）。
const SEG_MIN: usize = 4;
/// 二分次数。相干把区间收到几 mm 后，20 次远超 0.1 mm 码值量化。
const BISECT: usize = 20;

// ==========================================================================
// 内参与位姿
// ==========================================================================

/// 640×400 口径的内参（含 Brown–Conrady 畸变系数）。
///
/// 畸变系数 `k1/k2/k3/p1/p2` 作用在归一化坐标上，与分辨率无关；`fx/fy/cx/cy`
/// 按 640×400 口径存，内部按目标分辨率缩放（与生产 `config.vision.camera.intrinsics`
/// 同一口径：config 是 1280×800，`from_cfg` 除 2）。畸变公式与 `vision::pnp` 完全一致，
/// 射线先 `undistort_px` 反解再求交，保证仿真深度/灰度与生产反投影同一相机模型。
#[derive(Clone, Copy, Debug, Default)]
pub struct Intr640 {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub p1: f64,
    pub p2: f64,
}

impl Intr640 {
    /// 从 config 取内参并折算到 640×400 口径。
    ///
    /// config 里的内参是**相机输出栅格**口径（1280×800），所以除 2。
    pub fn from_cfg(cfg: &crate::config::AppConfig) -> Result<Self> {
        let i = cfg
            .vision
            .camera
            .intrinsics
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("config 缺 `vision.camera.intrinsics`"))?;
        Ok(Self {
            fx: i.fx / 2.0,
            fy: i.fy / 2.0,
            cx: i.cx / 2.0,
            cy: i.cy / 2.0,
            k1: i.k1,
            k2: i.k2,
            k3: i.k3,
            p1: i.p1,
            p2: i.p2,
        })
    }

    /// 按目标分辨率缩放（与 [`Intr640`] 的语义一致：先还原到 640 口径再放大）。
    pub fn at(&self, w: usize, h: usize) -> (f64, f64, f64, f64) {
        let sx = w as f64 / LW as f64;
        let sy = h as f64 / LH as f64;
        (self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)
    }

    /// 是否有非零畸变。
    pub fn has_distortion(&self) -> bool {
        self.k1 != 0.0 || self.k2 != 0.0 || self.k3 != 0.0 || self.p1 != 0.0 || self.p2 != 0.0
    }

    /// 正向 Brown–Conrady：理想归一化坐标 `(x, y)` → 目标分辨率 `w×h` 下的像素坐标。
    /// 与生产 `vision::pnp::project` 的 `distort_norm` 公式逐项一致。
    pub fn project_px(&self, x: f64, y: f64, w: usize, h: usize) -> (f64, f64) {
        let (fx, fy, cx, cy) = self.at(w, h);
        let (xd, yd) = distort_norm_px(x, y, self.k1, self.k2, self.k3, self.p1, self.p2);
        (fx * xd + cx, fy * yd + cy)
    }

    /// 反向（不动点迭代）：观测像素 `(u, v)` → 理想归一化坐标 `(x, y)`；
    /// 相机射线方向为 `(x, y, 1)`。与生产 `vision::pnp::undistort_pixel` 同一模型、同一迭代
    /// （30 次或残差 < 1e-12 停止；系数全 0 直接返回 `(u−cx)/fx, (v−cy)/fy`）。
    pub fn undistort_px(&self, u: f64, v: f64, w: usize, h: usize) -> (f64, f64) {
        let (fx, fy, cx, cy) = self.at(w, h);
        let xd = (u - cx) / fx;
        let yd = (v - cy) / fy;
        if !self.has_distortion() {
            return (xd, yd);
        }
        undistort_norm_px(xd, yd, self.k1, self.k2, self.k3, self.p1, self.p2)
    }
}

/// 已按目标分辨率缩放的内参 + 畸变系数（渲染逐像素循环用，避免每像素重复缩放）。
#[derive(Clone, Copy, Debug)]
struct IntrPx {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
}

impl IntrPx {
    fn new(intr: &Intr640, w: usize, h: usize) -> Self {
        let (fx, fy, cx, cy) = intr.at(w, h);
        Self {
            fx,
            fy,
            cx,
            cy,
            k1: intr.k1,
            k2: intr.k2,
            k3: intr.k3,
            p1: intr.p1,
            p2: intr.p2,
        }
    }

    /// 像素中心 `(u, v)` → 理想归一化射线坐标（含去畸变反解）。
    #[inline]
    fn ray(&self, u: f64, v: f64) -> (f64, f64) {
        let xd = (u - self.cx) / self.fx;
        let yd = (v - self.cy) / self.fy;
        undistort_norm_px(xd, yd, self.k1, self.k2, self.k3, self.p1, self.p2)
    }
}

/// 正向 Brown–Conrady 归一化畸变（与 `vision::pnp::distort_norm_scalar` 同一算式/顺序）。
#[inline]
pub(crate) fn distort_norm_px(
    x: f64,
    y: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
) -> (f64, f64) {
    let r2 = x * x + y * y;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    (xd, yd)
}

/// 畸变归一化坐标 `(xd, yd)` → 理想归一化坐标 `(x, y)`（不动点迭代，同生产 `undistort_pixel`）。
#[inline]
pub(crate) fn undistort_norm_px(
    xd: f64,
    yd: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
) -> (f64, f64) {
    if k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && p1 == 0.0 && p2 == 0.0 {
        return (xd, yd);
    }
    let mut x = xd;
    let mut y = yd;
    for _ in 0..30 {
        let (bx, by) = distort_norm_px(x, y, k1, k2, k3, p1, p2);
        let ex = xd - bx;
        let ey = yd - by;
        x += ex;
        y += ey;
        if ex.abs() < 1e-12 && ey.abs() < 1e-12 {
            break;
        }
    }
    (x, y)
}

/// 相机位姿：光心 `c`（p 系，mm）与"相机系 → p 系"的旋转 `r`。
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub c: na::Vector3<f64>,
    pub r: na::Matrix3<f64>,
}

/// 相机绕目标中心 `(0,0,center_z)` 倾斜 α（绕 p-X）/β（绕 p-Y），光心离目标 `dist_mm`。
///
/// 旋转基与 `examples/sim_lab/depth_noise.rs` 的 `pose_of` **完全一致**，
/// 所以这条渲染链与既有 `r33/r36` 实验逐字节可比。
pub fn pose_aim(center_z: f64, dist_mm: f64, alpha_deg: f64, beta_deg: f64) -> Pose {
    let a = alpha_deg.to_radians();
    let b = beta_deg.to_radians();
    let rx = na::Rotation3::from_euler_angles(a, 0.0, 0.0).into_inner();
    let ry = na::Rotation3::from_euler_angles(0.0, b, 0.0).into_inner();
    let rot = rx * ry;
    let r0 = na::Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let target = na::Vector3::new(0.0, 0.0, center_z);
    // 正面视位（α=β=0）时光心在 `center_z + dist_mm`。调用点常传
    // `dist = TABLE_Z_MM − g0`，于是它恰好等于桌面深度；但**不要依赖这个巧合**，
    // 否则一旦有人传别的 dist，视位就静默错掉。
    let c0 = na::Vector3::new(0.0, 0.0, center_z + dist_mm);
    let c = target + rot * (c0 - target);
    Pose { c, r: rot * r0 }
}

// ==========================================================================
// 形状族
// ==========================================================================

/// 形状种类。前 8 种来自 `r36eval` 的既有形状库。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShapeKind {
    /// 平面（零曲率基线）
    Plane,
    /// 双曲鞍面 `z = g0 + (x²−y²)/R`
    Saddle,
    /// 凸球冠（顶点最高）
    Dome,
    /// 凹球冠/碗（边缘最高）
    Bowl,
    /// 圆柱脊（沿 y 轴的凸圆柱面）
    CylRidge,
    /// 圆柱槽（凹圆柱面）
    CylGroove,
    /// 正弦波纹
    Ripple,
    /// 台阶/棱边（`tanh` 圆角的抬升半平面）
    Step,
    /// **导入的 STL**：三角网格压成高度场（[`crate::sim_lab::stl::StlField`]）。
    /// 必须先把 STL 挂到 [`ShapeSpec::stl`] 上，否则按平面处理。
    Stl,
    /// **棋盘标定板**：平面标定板；棋盘格列数/行数/格边长见 `checker_*` 字段。
    /// 高度场深度渲染只呈现平板几何（棋盘图案不改变深度）。
    Checkerboard,
}

impl ShapeKind {
    /// 中文短名（UI 下拉用）。与 [`ShapeSpec::label`] 不同：这里**不带参数**，
    /// 因为下拉框只列种类，半径要等选中之后再单独调。
    pub fn label_zh(&self) -> &'static str {
        match self {
            ShapeKind::Plane => "平面",
            ShapeKind::Saddle => "鞍面",
            ShapeKind::Dome => "凸球冠",
            ShapeKind::Bowl => "凹球冠",
            ShapeKind::CylRidge => "圆柱脊",
            ShapeKind::CylGroove => "圆柱槽",
            ShapeKind::Ripple => "波纹",
            ShapeKind::Step => "台阶",
            ShapeKind::Stl => "STL 导入",
            ShapeKind::Checkerboard => "棋盘标定板",
        }
    }
    /// 全部种类（UI 下拉用）。
    pub const ALL: [ShapeKind; 10] = [
        ShapeKind::Plane,
        ShapeKind::Saddle,
        ShapeKind::Dome,
        ShapeKind::Bowl,
        ShapeKind::CylRidge,
        ShapeKind::CylGroove,
        ShapeKind::Ripple,
        ShapeKind::Step,
        ShapeKind::Stl,
        ShapeKind::Checkerboard,
    ];
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outline {
    /// 方形轮廓 `|x|≤a, |y|≤a`
    Rect,
    /// 圆盘轮廓 `x²+y²≤a²`
    Disk,
}

/// 一个工件的定义：解析形状 + 可选 STL 高度场。
///
/// # 长、宽、高、曲率各自独立
///
/// `half_mm` 是**方形轮廓的半边长**（历史字段，等价于 `lx = ly = half_mm`）。
/// `lx_mm` / `ly_mm` 为 0 时退回 `half_mm`，所以老调用方的行为逐位不变。
/// 要让工件是 240×160 的矩形，就设 `lx = 120, ly = 80`。
///
/// # 两个"高度"必须分清
///
/// | 字段 | 语义 |
/// | --- | --- |
/// | `g0_mm` | **基准面**高度。各形状的 `z(x,y)` 从它起算 |
/// | `amp_mm` | **自身起伏幅值**（球冠抬高、台阶高、波纹振幅） |
///
/// 用户要的"离台面高度 = 最低点离台面"，由 [`Self::z_bounds`] 得到的 `zmin`
/// 反算 `g0` 实现（见 [`Self::align_floor`]）；"自身高度 = 最低点到最高点"
/// 由 `z_bounds` 的 `zmax − zmin` 给出（[`Self::self_height`]）。
#[derive(Clone, Debug)]
pub struct ShapeSpec {
    pub kind: ShapeKind,
    /// 方形轮廓的半边长（`lx`/`ly` 为 0 时作为两者的默认）
    pub half_mm: f64,
    /// x 方向的半宽（mm）。0 = 用 `half_mm`
    pub lx_mm: f64,
    /// y 方向的半高（mm）。0 = 用 `half_mm`
    pub ly_mm: f64,
    /// 曲面基准高度（p 系，桌面 `z=0`，`z` 指向相机）
    pub g0_mm: f64,
    /// 起伏幅值（球冠/圆柱/波纹/台阶的高差）
    pub amp_mm: f64,
    /// 波纹波长（仅 `Ripple`）
    pub wave_mm: f64,
    /// 台阶圆角宽度（仅 `Step`）
    pub step_w_mm: f64,
    /// 曲率 / 球面半径（mm）。0 = 按形状与 `amp` 推导（老行为）
    pub r_mm: f64,
    pub outline: Outline,
    /// 导入的 STL 高度场（仅 `ShapeKind::Stl` 用）。`None` 时按平面处理。
    pub stl: Option<std::sync::Arc<crate::sim_lab::stl::StlField>>,
    /// 棋盘标定板：x 向方格列数（横竖交替的黑白格总数；仅 `Checkerboard` 用）
    pub checker_cols: u32,
    /// 棋盘标定板：y 向方格行数（仅 `Checkerboard` 用）
    pub checker_rows: u32,
    /// 棋盘标定板：单个方格的边长（mm；仅 `Checkerboard` 用）
    pub checker_square_mm: f64,
}

impl ShapeSpec {
    /// x 方向半宽（`lx_mm` 优先，0 则退回 `half_mm`）。
    #[inline]
    pub fn rx(&self) -> f64 {
        if self.lx_mm > 0.0 {
            self.lx_mm
        } else {
            self.half_mm.max(1e-6)
        }
    }

    /// y 方向半高（`ly_mm` 优先，0 则退回 `half_mm`）。
    #[inline]
    pub fn ry(&self) -> f64 {
        if self.ly_mm > 0.0 {
            self.ly_mm
        } else {
            self.half_mm.max(1e-6)
        }
    }

    /// `lx == ly`（方形轮廓）。走这条分支时保持与老代码**逐位相同**的公式。
    #[inline]
    fn is_square(&self) -> bool {
        (self.rx() - self.ry()).abs() < 1e-12
    }

    /// 曲率半径（球冠/圆柱用；平面与波纹返回 0）。
    ///
    /// `r_mm > 0` 时**直接返回它**（用户手填的曲率半径），否则按老公式从
    /// 半径与幅值反推。默认调用方不设 `r_mm`，所以结果与改造前逐位相同。
    pub fn radius_mm(&self) -> f64 {
        if self.r_mm > 0.0 {
            return self.r_mm;
        }
        match self.kind {
            ShapeKind::Dome | ShapeKind::Bowl => {
                (self.half_mm * self.half_mm + self.amp_mm * self.amp_mm)
                    / (2.0 * self.amp_mm.max(1e-9))
            }
            ShapeKind::Saddle => 2.6 * self.half_mm,
            ShapeKind::CylRidge | ShapeKind::CylGroove => {
                (self.half_mm * self.half_mm + self.amp_mm * self.amp_mm)
                    / (2.0 * self.amp_mm.max(1e-9))
            }
            _ => 0.0,
        }
    }

    /// 真值高度（**解析式延拓到轮廓外**；是否算"工件上"由 [`Self::inside`] 判）。
    pub fn z(&self, x: f64, y: f64) -> f64 {
        if let Some(stl) = &self.stl {
            if self.kind == ShapeKind::Stl {
                // STL 高度场：无数据处返回 NaN，由 `inside` 先过滤
                let v = stl.sample(x, y);
                return v + self.g0_mm;
            }
        }
        match self.kind {
            ShapeKind::Plane => self.g0_mm,
            ShapeKind::Saddle => self.g0_mm + (x * x - y * y) / self.radius_mm().max(1e-9),
            ShapeKind::Dome => {
                let rc = self.radius_mm();
                let r2 = x * x + y * y;
                self.g0_mm + self.amp_mm + (rc * rc - r2).max(1e-12).sqrt() - rc
            }
            ShapeKind::Bowl => {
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
            // 没挂 STL 时按平面；上面已处理挂了的情况。
            // 棋盘标定板是平板：棋盘图案不影响高度场深度。
            ShapeKind::Stl | ShapeKind::Checkerboard => self.g0_mm,
        }
    }

    /// 解析梯度 `(∂z/∂x, ∂z/∂y)`（单位 mm/mm）。
    pub fn grad(&self, x: f64, y: f64) -> (f64, f64) {
        if self.kind == ShapeKind::Stl && self.stl.is_some() {
            // STL 没有解析梯度，用中央差分。步长 0.1 mm 与深度码值同量级：
            // 再小会被双线性插值的台阶卡住，再大就把细节抹平了。
            let h = 0.1;
            let (zx, zy) = (self.z(x + h, y), self.z(x - h, y));
            let (zw, ze) = (self.z(x, y + h), self.z(x, y - h));
            let gx = if zx.is_finite() && zy.is_finite() {
                (zx - zy) / (2.0 * h)
            } else {
                0.0
            };
            let gy = if zw.is_finite() && ze.is_finite() {
                (zw - ze) / (2.0 * h)
            } else {
                0.0
            };
            return (gx, gy);
        }
        match self.kind {
            ShapeKind::Plane => (0.0, 0.0),
            ShapeKind::Saddle => {
                let r = self.radius_mm().max(1e-9);
                (2.0 * x / r, -2.0 * y / r)
            }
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
            ShapeKind::Stl | ShapeKind::Checkerboard => (0.0, 0.0),
        }
    }

    pub fn inside(&self, x: f64, y: f64) -> bool {
        if self.kind == ShapeKind::Stl {
            if let Some(stl) = &self.stl {
                return stl.inside(x, y);
            }
            // 没导入 STL 就**没有工件**（不是"按平面"）：返回 false 让 A1 直接
            // 把这些像素判成桌面，目录里不会出现"平面的 STL 批次"这种误导产物。
            return false;
        }
        let (ax, ay) = (self.rx(), self.ry());
        let a = self.half_mm;
        match self.outline {
            Outline::Rect => x.abs() <= ax && y.abs() <= ay,
            // 方形轮廓时**保持原公式**：`(x/ax)²+(y/ay)² ≤ 1` 与 `x²+y² ≤ a²`
            // 在浮点上不等价（差 1 ulp 就能让边缘像素的 kind 翻转），
            // 而 `fieldcheck` 要对 S3 判逐位相同。
            Outline::Disk => {
                if self.is_square() {
                    let a = a.max(1e-6);
                    x * x + y * y <= a * a
                } else {
                    let (u, v) = (x / ax, y / ay);
                    u * u + v * v <= 1.0
                }
            }
        }
    }

    /// 归一化"到轮廓边界还差多少"：0=中心、1=边界。
    pub fn edge_frac(&self, x: f64, y: f64) -> f64 {
        let (ax, ay) = (self.rx().max(1e-9), self.ry().max(1e-9));
        if self.kind == ShapeKind::Stl {
            // STL 用椭圆度量近似（无解析轮廓）
            return (((x / ax).powi(2) + (y / ay).powi(2)).sqrt()).min(1.0);
        }
        let a = self.half_mm.max(1e-9);
        match self.outline {
            Outline::Rect => {
                if self.is_square() {
                    (x.abs().max(y.abs()) / a).min(1.0)
                } else {
                    (x.abs() / ax).max(y.abs() / ay).min(1.0)
                }
            }
            Outline::Disk => {
                if self.is_square() {
                    ((x * x + y * y).sqrt() / a).min(1.0)
                } else {
                    (((x / ax).powi(2) + (y / ay).powi(2)).sqrt()).min(1.0)
                }
            }
        }
    }

    /// 真值单位法向（朝相机侧，`nz > 0`）。
    pub fn normal(&self, x: f64, y: f64) -> na::Vector3<f64> {
        let (zx, zy) = self.grad(x, y);
        na::Vector3::new(-zx, -zy, 1.0).normalize()
    }

    /// 轮廓内 `z` 的 `(最低, 最高)`，mm。
    ///
    /// 这是"离台面高度"与"自身高度"两个量的**唯一来源**：
    /// - 离台面高度 = `最低 − 台面(0)`；
    /// - 自身高度   = `最高 − 最低`。
    ///
    /// STL 用其自身 bbox 采样，其余形状用 `±rx / ±ry` 的矩形域（圆盘由 `inside` 过滤）。
    /// 采样 `n × n` 网格：`n=81` 对 200 mm 工件是 2.5 mm 步长，
    /// 比球冠顶点的曲率尺度小得多，够用；要更准就把 `n` 调大。
    pub fn z_bounds(&self, n: usize) -> (f64, f64) {
        let n = n.max(9);
        let (x0, x1, y0, y1) = match (&self.stl, self.kind) {
            (Some(s), ShapeKind::Stl) => (s.x_range.0, s.x_range.1, s.y_range.0, s.y_range.1),
            _ => {
                let (ax, ay) = (self.rx(), self.ry());
                (-ax, ax, -ay, ay)
            }
        };
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for j in 0..n {
            let y = y0 + (y1 - y0) * j as f64 / (n - 1) as f64;
            for i in 0..n {
                let x = x0 + (x1 - x0) * i as f64 / (n - 1) as f64;
                if !self.inside(x, y) {
                    continue;
                }
                let z = self.z(x, y);
                if z.is_finite() {
                    lo = lo.min(z);
                    hi = hi.max(z);
                }
            }
        }
        if lo > hi {
            (self.g0_mm, self.g0_mm)
        } else {
            (lo, hi)
        }
    }

    /// 自身高度 = 最高点 − 最低点（mm）。平面为 0。
    pub fn self_height(&self, n: usize) -> f64 {
        let (lo, hi) = self.z_bounds(n);
        (hi - lo).max(0.0)
    }

    /// 平移 `g0`，使**最低点**落在 `floor_mm`（离台面高度）。
    ///
    /// 这是"离台面高度"的正确实现方式：不是改 `g0 = floor`，而是让
    /// `min(z) = floor`。鞍面、凹球冠、圆柱槽的最低点都不在 `g0` 平面上，
    /// 直接设 `g0 = floor` 会让工件**沉进台面**。
    pub fn align_floor(&mut self, floor_mm: f64, n: usize) {
        let (lo, hi) = self.z_bounds(n);
        if lo.is_finite() && hi.is_finite() {
            self.g0_mm += floor_mm - lo;
        }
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
            ShapeKind::Stl => match &self.stl {
                Some(s) => format!(
                    "STL {}（{} 面，压平 {:.0}%）",
                    s.name,
                    s.tris,
                    s.flatten_frac * 100.0
                ),
                None => "STL（未导入）".to_string(),
            },
            ShapeKind::Checkerboard => format!(
                "棋盘标定板 {}×{} 格（格距 {:.1}mm）",
                self.checker_cols, self.checker_rows, self.checker_square_mm
            ),
        }
    }

    /// 棋盘格判定：板面坐标 `(x, y)`（mm，板心为原点）是否落在黑格内。
    /// 仅 `ShapeKind::Checkerboard` 有意义；其余形状返回 `false`。
    pub fn checker_is_black(&self, x: f64, y: f64) -> bool {
        if self.kind != ShapeKind::Checkerboard {
            return false;
        }
        let sq = self.checker_square_mm.max(1e-9);
        let cols = self.checker_cols.max(1) as i64;
        let rows = self.checker_rows.max(1) as i64;
        let i = ((x / sq) + cols as f64 / 2.0).floor() as i64;
        let j = ((y / sq) + rows as f64 / 2.0).floor() as i64;
        i >= 0 && i < cols && j >= 0 && j < rows && ((i + j) & 1 == 0)
    }
}

/// 按形状种类给出一组默认参数（与 `r36eval` 的 `shape_of` 一致）。
pub fn shape_of(kind: ShapeKind, half_mm: f64) -> ShapeSpec {
    let amp = match kind {
        ShapeKind::Plane | ShapeKind::Saddle => 0.0,
        ShapeKind::Dome | ShapeKind::Bowl => 0.30 * half_mm,
        ShapeKind::CylRidge | ShapeKind::CylGroove => 0.30 * half_mm,
        ShapeKind::Ripple => 0.10 * half_mm,
        ShapeKind::Step => 0.40 * half_mm,
        // 没有 STL 数据时按平面；幅值由 STL 自己决定
        ShapeKind::Stl => 0.0,
        // 棋盘标定板是平板
        ShapeKind::Checkerboard => 0.0,
    };
    let outline = match kind {
        ShapeKind::Dome | ShapeKind::Bowl => Outline::Disk,
        _ => Outline::Rect,
    };
    // 棋盘标定板默认与现场标定板同族：12×9 格、格距 10 mm（板面 120×90 mm）。
    let (checker_cols, checker_rows, checker_square_mm, lx_mm, ly_mm) =
        if kind == ShapeKind::Checkerboard {
            (12u32, 9u32, 10.0f64, 60.0, 45.0)
        } else {
            (0u32, 0u32, 0.0f64, 0.0, 0.0)
        };
    let half_mm = if kind == ShapeKind::Checkerboard { lx_mm } else { half_mm };
    ShapeSpec {
        kind,
        half_mm,
        // 0 = 退回 `half_mm`，所以老调用方（只传 half）行为逐位不变
        lx_mm,
        ly_mm,
        g0_mm: SADDLE_G0_MM,
        amp_mm: amp,
        wave_mm: 1.6 * half_mm,
        step_w_mm: 3.0,
        // 0 = 按形状与 `amp` 推导（老公式）
        r_mm: 0.0,
        outline,
        stl: None,
        checker_cols,
        checker_rows,
        checker_square_mm,
    }
}

// ==========================================================================
// 渲染
// ==========================================================================

/// 一视位的几何渲染结果（无噪声）。
pub struct RenderView {
    /// 沿光轴的真值深度（mm）
    pub z: Vec<f32>,
    /// 0=无表面；1=桌面；2=工件上表面
    pub kind: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

/// 路径统计（用来在 UI 上显示"钱花在哪"，也是回归判据）。
#[derive(Clone, Copy, Default, Debug)]
pub struct RenderStat {
    /// A1 一次出局（桌面）
    pub desk: usize,
    /// 相干小区域命中
    pub hint: usize,
    /// 相干失败回退
    pub fallback: usize,
    /// 全区间搜索
    pub full: usize,
}

impl RenderStat {
    fn total(&self) -> usize {
        self.desk + self.hint + self.fallback + self.full
    }
    pub fn desk_frac(&self) -> f64 {
        let n = self.total();
        if n == 0 { 0.0 } else { self.desk as f64 / n as f64 }
    }
    pub fn hint_frac(&self) -> f64 {
        let n = self.total();
        if n == 0 { 0.0 } else { self.hint as f64 / n as f64 }
    }
}

/// 射线在 `γ` 处的"高度差"与工件坐标：`h = z_ray − f(x,y)`。
#[inline]
fn ray_gap(
    spec: &ShapeSpec,
    c: &na::Vector3<f64>,
    d: &na::Vector3<f64>,
    g: f64,
) -> (f64, f64, f64) {
    let p = c + d * g;
    (p.z - spec.z(p.x, p.y), p.x, p.y)
}

/// 射线在 xy 平面上落在工件轮廓内的参数区间（γ 口径）。
///
/// 返回 `None` = 整条射线不进入轮廓。这是 A1 的全部依据：轮廓外不可能有工件实体，
/// 那些像素的深度就是桌面，不需要任何求交。
fn outline_span(
    spec: &ShapeSpec,
    c: &na::Vector3<f64>,
    d: &na::Vector3<f64>,
) -> Option<(f64, f64)> {
    let a = spec.half_mm.max(1e-9);
    match spec.outline {
        Outline::Rect => {
            let span_axis = |c0: f64, d0: f64| -> Option<(f64, f64)> {
                if d0.abs() < 1e-12 {
                    if c0.abs() <= a {
                        Some((f64::NEG_INFINITY, f64::INFINITY))
                    } else {
                        None
                    }
                } else {
                    let t1 = (-a - c0) / d0;
                    let t2 = (a - c0) / d0;
                    Some((t1.min(t2), t1.max(t2)))
                }
            };
            let sx = span_axis(c.x, d.x)?;
            let sy = span_axis(c.y, d.y)?;
            let lo = sx.0.max(sy.0);
            let hi = sx.1.min(sy.1);
            if hi <= lo { None } else { Some((lo, hi)) }
        }
        Outline::Disk => {
            let dd = d.x * d.x + d.y * d.y;
            let cc = c.x * c.x + c.y * c.y;
            if dd < 1e-18 {
                if cc <= a * a {
                    Some((f64::NEG_INFINITY, f64::INFINITY))
                } else {
                    None
                }
            } else {
                let b = 2.0 * (c.x * d.x + c.y * d.y);
                let disc = b * b - 4.0 * dd * (cc - a * a);
                if disc < 0.0 {
                    None
                } else {
                    let sq = disc.sqrt();
                    Some(((-b - sq) / (2.0 * dd), (-b + sq) / (2.0 * dd)))
                }
            }
        }
    }
}

/// 在 `[lo, hi]` 上等分 `segs` 段找第一个"正 → 负"变号，再二分 `bisect` 次。
///
/// 变号点若落在轮廓外（延拓高度场的"裙边"）或桌面下方，**不返回、继续往前扫**——
/// "找到的第一个变号"不等于"命中的交点"，这两件事必须分开判。
fn march_bisect(
    spec: &ShapeSpec,
    pose: &Pose,
    d: &na::Vector3<f64>,
    lo: f64,
    hi: f64,
    segs: usize,
    bisect: usize,
) -> Option<(f64, f64, f64)> {
    if hi <= lo || segs == 0 {
        return None;
    }
    let mut g_prev = lo;
    let (mut h_prev, _, _) = ray_gap(spec, &pose.c, d, g_prev);
    for i in 1..=segs {
        let g = lo + (hi - lo) * (i as f64 / segs as f64);
        let (h, _, _) = ray_gap(spec, &pose.c, d, g);
        if h <= 0.0 && h_prev > 0.0 {
            let (mut a, mut b) = (g_prev, g);
            for _ in 0..bisect {
                let m = 0.5 * (a + b);
                let (hm, _, _) = ray_gap(spec, &pose.c, d, m);
                if hm > 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            let gh = 0.5 * (a + b);
            let p = pose.c + d * gh;
            if spec.inside(p.x, p.y) && p.z > 0.0 {
                return Some((gh, p.x, p.y));
            }
        }
        g_prev = g;
        h_prev = h;
    }
    None
}

/// 逐行渲染（**串行与并行共用的唯一一份逐像素循环**）。
#[allow(clippy::too_many_arguments)]
fn render_rows(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: IntrPx,
    w: usize,
    v0: usize,
    v1: usize,
    foot_mm: f64,
    z: &mut [f32],
    kind: &mut [u8],
    st: &mut RenderStat,
) {
    for v in v0..v1 {
        let base = (v - v0) * w;
        // 行内相干：左邻的命中深度与工件坐标。**每行开头清空**——跨行传会破坏行块并行。
        let mut g_hint: Option<f64> = None;
        let mut xy_hint: Option<(f64, f64)> = None;
        for u in 0..w {
            let (nx, ny) = intr.ray(u as f64, v as f64);
            let dc = na::Vector3::new(nx, ny, 1.0);
            let d = pose.r * dc;
            let idx = base + u;
            let g_table = if d.z < -1e-9 { pose.c.z / (-d.z) } else { f64::INFINITY };
            if !g_table.is_finite() || g_table <= G_LO {
                g_hint = None;
                xy_hint = None;
                continue;
            }

            // ---- A1：整条射线都在轮廓外 → 桌面，O(1) ----
            let mut lo = G_LO;
            let mut hi = g_table;
            match outline_span(spec, &pose.c, &d) {
                None => {
                    z[idx] = g_table as f32;
                    kind[idx] = 1;
                    st.desk += 1;
                    g_hint = None;
                    xy_hint = None;
                    continue;
                }
                Some((t_in, t_out)) => {
                    if t_in > g_table {
                        z[idx] = g_table as f32;
                        kind[idx] = 1;
                        st.desk += 1;
                        g_hint = None;
                        xy_hint = None;
                        continue;
                    }
                    lo = lo.max(t_in);
                    hi = hi.min(t_out);
                }
            }

            // ---- 相干：用左邻命中深度把区间收窄 ----
            let (slo, shi, segs, has_hint) = match (g_hint, xy_hint) {
                (Some(gp), Some((xh, yh))) => {
                    let (gx, gy) = spec.grad(xh, yh);
                    let slope = (gx * gx + gy * gy).sqrt();
                    // 一个像素足迹上的高度变化；安全系数 4（实测回退率 0.3%）
                    let delta =
                        ((slope + 1.0) * foot_mm * 4.0).clamp(0.5, (0.5 * g_table).max(0.5));
                    let a = (gp - delta).max(lo);
                    let b = (gp + delta).min(hi);
                    if b <= a {
                        (lo, hi, MARCH, false)
                    } else {
                        // 段数随区间缩短，**但步长不放宽**（否则会跳过薄特征）
                        let step_ref = ((hi - lo).max(1e-6)) / MARCH as f64;
                        let seg = (((b - a) / step_ref).ceil() as usize).clamp(SEG_MIN, MARCH);
                        (a, b, seg, true)
                    }
                }
                _ => (lo, hi, MARCH, false),
            };

            let mut hit = if has_hint {
                march_bisect(spec, pose, &d, slo, shi, segs, BISECT)
            } else {
                None
            };
            if hit.is_some() {
                st.hint += 1;
            } else {
                if has_hint {
                    st.fallback += 1;
                }
                // 回退：小区域没找到就回原区间重找。**没有这一行，轮廓边界会静默少一圈像素。**
                hit = march_bisect(spec, pose, &d, lo, hi, MARCH, BISECT);
                if hit.is_some() {
                    st.full += 1;
                }
            }

            match hit {
                Some((g, x, y)) => {
                    z[idx] = g as f32;
                    kind[idx] = 2;
                    // 把命中深度与工件坐标留给下一个像素当提示（只在行内传）
                    g_hint = Some(g);
                    xy_hint = Some((x, y));
                }
                None => {
                    z[idx] = g_table as f32;
                    kind[idx] = 1;
                    st.desk += 1;
                    // 桌面不给提示：桌面深度沿行变化快，且桌面本该由 A1 一次出局
                    g_hint = None;
                    xy_hint = None;
                }
            }
        }
    }
}

/// 任意分辨率渲染（单线程）。`w = LW, h = LH` 时与 [`render_shape`] 逐字节相同。
pub fn render_shape_at(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
) -> (RenderView, RenderStat) {
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let intr_s = IntrPx::new(intr, w, h);
    // 一个像素在物面上的足迹（mm）：用视距除以焦距
    let foot_mm = (pose.c.z / intr_s.fx).abs().max(1e-3);
    let mut st = RenderStat::default();
    render_rows(spec, pose, intr_s, w, 0, h, foot_mm, &mut z, &mut kind, &mut st);
    (RenderView { z, kind, w, h }, st)
}

/// 任意分辨率渲染（按行块并行）。
///
/// **必须与 [`render_shape_at`] 位一致**：每个像素的运算序列逐条相同（共用 [`render_rows`]），
/// 只是分给不同线程。任何一次不一致都说明有共享状态混进来了。
pub fn render_shape_par(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
) -> (RenderView, RenderStat) {
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let intr_s = IntrPx::new(intr, w, h);
    let foot_mm = (pose.c.z / intr_s.fx).abs().max(1e-3);
    let mut st = RenderStat::default();
    let nt = threads.max(1).min(h.max(1));
    if nt == 1 {
        render_rows(spec, pose, intr_s, w, 0, h, foot_mm, &mut z, &mut kind, &mut st);
        return (RenderView { z, kind, w, h }, st);
    }
    let rows_per = h.div_ceil(nt);
    std::thread::scope(|s| {
        // 四路一起切，零锁、输出连续（这也是选"横条"而不是竖条/tile 的原因）
        let mut zc = z.chunks_mut(rows_per * w);
        let mut kc = kind.chunks_mut(rows_per * w);
        let mut v0 = 0usize;
        let mut handles = Vec::new();
        while let (Some(zz), Some(kk)) = (zc.next(), kc.next()) {
            let rows = zz.len() / w;
            let start = v0;
            let end = (v0 + rows).min(h);
            v0 = end;
            handles.push(s.spawn(move || {
                let mut st2 = RenderStat::default();
                render_rows(spec, pose, intr_s, w, start, end, foot_mm, zz, kk, &mut st2);
                st2
            }));
        }
        for hd in handles {
            let s2 = hd.join().unwrap_or_default();
            st.desk += s2.desk;
            st.hint += s2.hint;
            st.fallback += s2.fallback;
            st.full += s2.full;
        }
    });
    (RenderView { z, kind, w, h }, st)
}

/// 640×400 渲染（回归参考口径）。
pub fn render_shape(spec: &ShapeSpec, pose: &Pose, intr: &Intr640) -> RenderView {
    render_shape_at(spec, pose, intr, LW, LH).0
}
