//! 视位与站位生成器（几何唯一实现）。
//!
//! # 什么是"视位"，什么是"站位"
//!
//! 两个正交的东西，混在一起就说不清了：
//!
//! | | 视位（view） | 站位（station） |
//! | --- | --- | --- |
//! | 变的是什么 | 相机**怎么看**（方位角、倾角、视距） | 工件**摆在哪**（台面上的 x/y） |
//! | 为什么变 | 融合需要不同观察方向的激励 | 工件比视场大，一次看不全 |
//! | 生产侧对应 | `multiview_observe::orbital_targets` | `cyl_sweep` / `blocksw` 的分块 |
//!
//! 一个批次的视位总数 = 站位 × 每站视位数。
//!
//! # 环形几何必须与生产一致
//!
//! [`ViewPattern::Ring`] 复刻的是 `src/vision/multiview_observe.rs:1387 orbital_targets`：
//!
//! - 相机绕**工件域中心**做球面转动（不是绕光轴交点，那会让视位甩到背景上）；
//! - 方位角 8 × 45°，倾角统一 15°；
//! - 位置与朝向**一起**转，光轴始终指向该中心 ⇒ 视距不变、看的是同一个位置。
//!
//! 改这里的公式必须同步改 `orbital_targets`，并重跑 [`ring_pose_compare`] 的位姿比对。
//! 判据见方案 §3.3：同球心/同视距/同倾角下位姿差 < 0.5 mm、< 0.1°。
//!
//! # 为什么不用 `pose_aim(α, β)`
//!
//! [`crate::sim_lab::field::pose_aim`] 用欧拉角 `Rx(α)·Ry(β)`，适合"手工微调两轴"。
//! 环形需要的是"方位 φ + 倾角 t"的球坐标，两者在小角度下接近、大角度下不等价
//! （欧拉角有万向锁与顺序依赖，φ=90° 时 Ry 与 Rx 换序结果不同）。
//! 所以这里**直接用球坐标构造位姿**，并与 `pose_aim(0,0)` 在 t=0 处对齐。

use nalgebra as na;

use crate::sim_lab::field::Pose;

/// 生产侧的环形参数（与 `multiview_observe.rs` 的 `ORBITAL_RING_COUNT` / `ORBITAL_TILT_DEG` 对齐）。
///
/// **这两条不是随便定的**：8 × 45° 让相邻视位只差 45°（机械臂调整路径最短），
/// 15° 倾角是"够产生视差激励、又不会让工件侧壁遮挡中心"的折中。
pub const RING_COUNT: usize = 8;
pub const RING_TILT_DEG: f64 = 15.0;

/// 一个视位的"怎么看"：球坐标三个量 + 一个人读的标签。
#[derive(Clone, Debug, PartialEq)]
pub struct ViewSpec {
    /// 方位角（度，p 系 xy 平面，0 = +x，逆时针）
    pub az_deg: f64,
    /// 倾角（度）：光轴与工件中心法线的夹角。0 = 正对
    pub tilt_deg: f64,
    /// 视距（mm）：相机光心到工件域中心的距离
    pub dist_mm: f64,
    /// 标签（日志/批次目录名用）
    pub label: String,
}

impl ViewSpec {
    pub fn new(az_deg: f64, tilt_deg: f64, dist_mm: f64) -> Self {
        Self {
            az_deg,
            tilt_deg,
            dist_mm,
            label: format!("az{az_deg:.0}_tilt{tilt_deg:.0}"),
        }
    }
}

/// 视位布置方式。
#[derive(Clone, Debug, PartialEq)]
pub enum ViewPattern {
    /// **环形均布**（与生产一致）：`count` 个方位 × 固定倾角。默认 8 × 15°。
    Ring {
        count: usize,
        tilt_deg: f64,
        dist_mm: f64,
    },
    /// **球面分层**：多个倾角环，适合"想覆盖更多入射角"的离轴实验。
    ///
    /// 倾角从 `tilt_min` 到 `tilt_max` 均分 `n_tilt` 层，每层 `n_az` 个方位。
    Sphere {
        n_az: usize,
        n_tilt: usize,
        tilt_min_deg: f64,
        tilt_max_deg: f64,
        dist_mm: f64,
    },
    /// **随机**：方位/倾角各自在区间内均匀抽样。固定种子可复现。
    Random {
        count: usize,
        az_lo: f64,
        az_hi: f64,
        tilt_lo: f64,
        tilt_hi: f64,
        dist_mm: f64,
        seed: u64,
    },
    /// **手工**：UI 上逐个填。
    Manual { views: Vec<ViewSpec> },
}

impl ViewPattern {
    /// 生产同款：8 × 45° × 15°，视距由调用方给。
    pub fn ring_production(dist_mm: f64) -> Self {
        Self::Ring {
            count: RING_COUNT,
            tilt_deg: RING_TILT_DEG,
            dist_mm,
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Ring { count, tilt_deg, .. } => {
                format!("环形 {count} 位 × {tilt_deg:.0}°")
            }
            Self::Sphere {
                n_az,
                n_tilt,
                tilt_min_deg,
                tilt_max_deg,
                ..
            } => format!(
                "球面 {n_az}×{n_tilt} 层（{tilt_min_deg:.0}°~{tilt_max_deg:.0}°）"
            ),
            Self::Random { count, .. } => format!("随机 {count} 位"),
            Self::Manual { views } => format!("手工 {} 位", views.len()),
        }
    }

    /// 展开成一个个视位。**顺序有意义**：按方位角递增，机械臂调整路径最短。
    pub fn views(&self) -> Vec<ViewSpec> {
        match self {
            Self::Ring {
                count,
                tilt_deg,
                dist_mm,
            } => {
                let n = (*count).max(1);
                (0..n)
                    .map(|k| {
                        let az = 360.0 * k as f64 / n as f64;
                        ViewSpec::new(az, *tilt_deg, *dist_mm)
                    })
                    .collect()
            }
            Self::Sphere {
                n_az,
                n_tilt,
                tilt_min_deg,
                tilt_max_deg,
                dist_mm,
            } => {
                let (na_, nt) = ((*n_az).max(1), (*n_tilt).max(1));
                let mut out = Vec::with_capacity(na_ * nt);
                // 外层倾角：先看小倾角（接近正视，最容易对上），再逐层倾斜。
                // 生产端历史上把"最容易解 IK 的"排前面，这里沿用同样的直觉。
                for i in 0..nt {
                    let t = if nt == 1 {
                        *tilt_min_deg
                    } else {
                        tilt_min_deg + (tilt_max_deg - tilt_min_deg) * i as f64 / (nt - 1) as f64
                    };
                    for k in 0..na_ {
                        let az = 360.0 * k as f64 / na_ as f64;
                        out.push(ViewSpec::new(az, t, *dist_mm));
                    }
                }
                out
            }
            Self::Random {
                count,
                az_lo,
                az_hi,
                tilt_lo,
                tilt_hi,
                dist_mm,
                seed,
            } => {
                let mut rng = crate::sim_lab::rng::Rnd::new(*seed);
                (0..(*count).max(1))
                    .map(|_| {
                        let az = az_lo + (az_hi - az_lo) * rng.unit();
                        let t = tilt_lo + (tilt_hi - tilt_lo) * rng.unit();
                        ViewSpec::new(az, t, *dist_mm)
                    })
                    .collect()
            }
            Self::Manual { views } => views.clone(),
        }
    }
}

/// 站位布置方式：工件在台面上摆在哪。
#[derive(Clone, Debug, PartialEq)]
pub enum StationLayout {
    /// **单站**：工件在原点（大多数实验就是这种）。
    Single,
    /// **弧线**：工件沿一段圆弧摆 `n` 个站位（大回转体分块用）。
    ///
    /// `radius_mm` 是弧半径、`span_deg` 是弧的张角。站位沿弧等分。
    Arc {
        radius_mm: f64,
        n: usize,
        span_deg: f64,
    },
    /// **栅格**：`nx × ny` 个站位，间距 `pitch_mm`，以原点为中心。
    Raster {
        nx: usize,
        ny: usize,
        pitch_mm: f64,
    },
}

impl StationLayout {
    /// 站位中心在台面（p 系 xy）上的偏移。**z 恒为 0**——工件都放在桌面上。
    pub fn offsets(&self) -> Vec<(f64, f64)> {
        match self {
            Self::Single => vec![(0.0, 0.0)],
            Self::Arc { radius_mm, n, span_deg } => {
                let n = (*n).max(1);
                if n == 1 {
                    return vec![(0.0, 0.0)];
                }
                let half = span_deg.to_radians() / 2.0;
                (0..n)
                    .map(|k| {
                        // 从 −span/2 到 +span/2；k=0 在弧的左端
                        let th = -half + 2.0 * half * k as f64 / (n - 1) as f64;
                        (radius_mm * th.sin(), radius_mm * (th.cos() - 1.0))
                    })
                    .collect()
            }
            Self::Raster { nx, ny, pitch_mm } => {
                let (nx, ny) = ((*nx).max(1), (*ny).max(1));
                let mut out = Vec::with_capacity(nx * ny);
                // y 外层、x 内层：与图像扫描顺序一致，日志读起来顺
                for j in 0..ny {
                    for i in 0..nx {
                        let x = (i as f64 - (nx as f64 - 1.0) / 2.0) * pitch_mm;
                        let y = (j as f64 - (ny as f64 - 1.0) / 2.0) * pitch_mm;
                        out.push((x, y));
                    }
                }
                out
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Single => "单站".to_string(),
            Self::Arc { radius_mm, n, span_deg } => {
                format!("弧线 {n} 站（R{radius_mm:.0} × {span_deg:.0}°）")
            }
            Self::Raster { nx, ny, pitch_mm } => {
                format!("栅格 {nx}×{ny}（间距 {pitch_mm:.0}mm）")
            }
        }
    }
}

/// 计划里的一个采集点：站位偏移 + 视位参数 + 标签。
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedView {
    /// 站位序号（从 0 起）
    pub station: usize,
    /// 该站位下的视位序号（从 0 起）
    pub view: usize,
    /// 站位中心在台面上的偏移（mm）
    pub station_xy: (f64, f64),
    /// 视位参数
    pub spec: ViewSpec,
}

impl PlannedView {
    /// 批次目录名/日志用的短标签，例如 `s0_v2_az90_tilt15`。
    pub fn tag(&self) -> String {
        format!("s{}_{}", self.station, self.spec.label)
    }
}

/// 一次采集的完整计划。
#[derive(Clone, Debug)]
pub struct Plan {
    pub pattern: ViewPattern,
    pub stations: StationLayout,
    pub views: Vec<PlannedView>,
}

impl Plan {
    /// 按"站位 × 视位"组合展开。**站位在外层**——同一站位连续采完再看下一站，
    /// 这样机械臂/台面只需移动一次就能采完整套环形，路径最短。
    pub fn build(pattern: ViewPattern, stations: StationLayout) -> Self {
        let vs = pattern.views();
        let offs = stations.offsets();
        let mut views = Vec::with_capacity(vs.len() * offs.len());
        for (si, xy) in offs.iter().enumerate() {
            for (vi, spec) in vs.iter().enumerate() {
                views.push(PlannedView {
                    station: si,
                    view: vi,
                    station_xy: *xy,
                    spec: spec.clone(),
                });
            }
        }
        Self {
            pattern,
            stations,
            views,
        }
    }

    pub fn len(&self) -> usize {
        self.views.len()
    }

    pub fn is_empty(&self) -> bool {
        self.views.is_empty()
    }

    /// 摘要（UI 上显示一行）。
    pub fn summary(&self) -> String {
        format!(
            "{} × {} = **{} 个视位**",
            self.stations.label(),
            self.pattern.label(),
            self.views.len()
        )
    }
}

/// 把球坐标视位换成 [`Pose`]（p 系）。
///
/// # 构造
///
/// ```text
/// offset = R · (sin t·cos φ, sin t·sin φ, cos t)      // R = dist_mm
/// c      = center + offset                             // 相机光心
/// z_cam  = −offset / R                                 // 光轴朝中心
/// x_cam  = normalize(z_cam × up)   up = (0,1,0)        // p 系 y 向上
/// y_cam  = z_cam × x_cam
/// ```
///
/// `t = 0` 时退化成 `c = center + (0,0,R)`、`x_cam = (1,0,0)`、`y_cam = (0,-1,0)`，
/// 与 [`crate::sim_lab::field::pose_aim`]`(0,0)` 的 `r0 = diag(1,−1,−1)` 完全一致。
///
/// `up` 取 p 系 y 而不是 z：球坐标在 `t = 90°` 时 `offset` 竖直，
/// 用 z 做 up 会退化（叉积为 0）。
pub fn to_pose(spec: &ViewSpec, center_z: f64, station_xy: (f64, f64)) -> Pose {
    let t = spec.tilt_deg.to_radians();
    let p = spec.az_deg.to_radians();
    let center = na::Vector3::new(station_xy.0, station_xy.1, center_z);

    // **与 `orbital_targets` 逐字对应**：
    // 轴取相机系 xy 平面内的 `(cosφ, sinφ, 0)`；相机 y 轴朝下、p 系 y 朝上，
    // 换到 p 系是 `(cosφ, −sinφ, 0)`。绕它转 `t` 度 = "把相机沿方位 φ 抬起 t 度"，
    // 光轴仍指向 `center`。
    //
    // **不要用 `z × up` 反推 x 轴**：那会引入生产上没有的**滚转**——
    // 光轴方向一致、但绕光轴转了一个角度。覆盖统计看不出来（它只用光轴），
    // 但与实机位姿差 21°，只有位姿比对能发现（`ring_pose_compare` 抓到的就是这个）。
    let axis_p = na::Vector3::new(p.cos(), -p.sin(), 0.0);
    let rot = na::UnitQuaternion::from_axis_angle(&na::Unit::new_normalize(axis_p), t);
    let rot_m = rot.to_rotation_matrix().into_inner();

    // 正面视位的相机朝向：X→p.x、Y→−p.y、Z→−p.z
    let r0 = na::Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    // 光心：正面位置绕 `center` 一起转（位置与朝向同步转，视距因此不变）
    let cam0 = center + na::Vector3::new(0.0, 0.0, spec.dist_mm);
    let c = center + rot * (cam0 - center);
    Pose { c, r: rot_m * r0 }
}
/// 环形几何与生产 `orbital_targets` 的比对结果。
#[derive(Clone, Debug)]
pub struct RingCompare {
    /// 逐个方位的位姿差（mm）
    pub pos_err_mm: Vec<f64>,
    /// 逐个方位的朝向差（度）
    pub rot_err_deg: Vec<f64>,
    /// 视距（mm）
    pub radius_mm: f64,
}

impl RingCompare {
    pub fn max_pos_mm(&self) -> f64 {
        self.pos_err_mm.iter().cloned().fold(0.0, f64::max)
    }
    pub fn max_rot_deg(&self) -> f64 {
        self.rot_err_deg.iter().cloned().fold(0.0, f64::max)
    }
}

/// **自检**：把 [`ViewPattern::Ring`] 生成的位置与朝向，和生产 `orbital_targets` 的
/// 解析式（绕 `center` 转 15°，方位每 45°）逐位比一遍。
///
/// 生产侧没有可直接调用的纯几何函数（它要连控制器解 IK），所以这里复刻它的**数学**：
/// 轴 `axis = rot0 · (cosφ, sinφ, 0)`、`rot = axis_angle(axis, 15°)`、
/// `c' = center + rot·(c0 − center)`、`r' = rot·r0`。
///
/// 判据（方案 §3.3）：`max_pos_mm < 0.5`、`max_rot_deg < 0.1`。
pub fn ring_pose_compare(center_z: f64, dist_mm: f64) -> RingCompare {
    // 正面视位作为基准（与 orbital_targets 的"初始位姿"同角色）
    let base = to_pose(&ViewSpec::new(0.0, 0.0, dist_mm), center_z, (0.0, 0.0));
    let center = na::Vector3::new(0.0, 0.0, center_z);
    let cam0 = base.c;
    let r0 = base.r;

    let ours = ViewPattern::ring_production(dist_mm).views();
    let mut pos_err_mm = Vec::with_capacity(ours.len());
    let mut rot_err_deg = Vec::with_capacity(ours.len());

    for (k, v) in ours.iter().enumerate() {
        // ---- 生产解析式 ----
        let phi = 360.0 * k as f64 / RING_COUNT as f64;
        let (sp, cp) = phi.to_radians().sin_cos();
        // 相机系 xy 平面内的轴，变换到 p 系
        let axis = (r0 * na::Vector3::new(cp, sp, 0.0)).normalize();
        let rot =
            na::UnitQuaternion::from_axis_angle(&na::Unit::new_normalize(axis), RING_TILT_DEG.to_radians());
        let rot_m = rot.to_rotation_matrix().into_inner();
        let c_prod = center + rot * (cam0 - center);
        let r_prod = rot_m * r0;

        // ---- 我们的球坐标版 ----
        let p = to_pose(v, center_z, (0.0, 0.0));

        pos_err_mm.push((p.c - c_prod).norm());
        // 朝向差：两个旋转矩阵之差的 Frobenius 范数 → 角度
        // trace(Ra^T·Rb) = 1 + 2cosθ
        let rel = r_prod.transpose() * p.r;
        let tr = rel.trace();
        let cos = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0);
        rot_err_deg.push(cos.acos().to_degrees());
    }

    RingCompare {
        pos_err_mm,
        rot_err_deg,
        radius_mm: (cam0 - center).norm(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 环形与生产解析式一致() {
        let c = ring_pose_compare(281.7, 200.0);
        assert!(c.max_pos_mm() < 0.5, "位置差 {} mm", c.max_pos_mm());
        assert!(c.max_rot_deg() < 0.1, "朝向差 {} 度", c.max_rot_deg());
    }

    #[test]
    fn 零倾角与正面视位一致() {
        let a = to_pose(&ViewSpec::new(0.0, 0.0, 150.0), 30.0, (0.0, 0.0));
        let b = crate::sim_lab::field::pose_aim(30.0, 150.0, 0.0, 0.0);
        assert!((a.c - b.c).norm() < 1e-9, "位置不一致");
        assert!((a.r - b.r).norm() < 1e-9, "朝向不一致");
    }

    #[test]
    fn 站位数量对() {
        let p = Plan::build(
            ViewPattern::ring_production(200.0),
            StationLayout::Raster {
                nx: 3,
                ny: 2,
                pitch_mm: 50.0,
            },
        );
        assert_eq!(p.len(), 6 * RING_COUNT);
        // 栅格以原点为中心
        let offs = StationLayout::Raster {
            nx: 3,
            ny: 2,
            pitch_mm: 50.0,
        }
        .offsets();
        assert_eq!(offs[0], (-50.0, -25.0));
        assert_eq!(offs[5], (50.0, 25.0));
    }
}
