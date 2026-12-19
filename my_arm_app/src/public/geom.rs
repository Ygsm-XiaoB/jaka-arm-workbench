//! 位姿与几何的公共语言：`Iso`（**平移单位 mm**）与它在几种表示之间的转换。
//!
//! 放在 `public` 而不是 `vision`：规划端（工序文件的 `T_b_p`）、视觉端、执行端都要用，
//! 而规划端不能反过来依赖视觉端（否则 `planning ↔ vision` 成环）。
//!
//! 单位口径（与附录 E §2 一致，必须严格遵守）：
//! - **接口一律 mm**：`Iso`、工序文件、日志、菜单输入输出、`(u,v)`、`domain` 全是毫米。
//! - **米只活在两类地方**：①外部数据源（Orbbec 点云、STL 顶点、JAKA 驱动的 `Vector3`）；
//!   ②几何/运动内核（`FkSolver`、`KinematicsSolver`、`generate_trajectory`、`Surface` 的
//!   `params`/求交/距离场、`ToolFrame` 内部）。内核进出一律各换算一次，**不跨越模块边界泄漏**。
//! - mm → 米的出口只有：`public::utils::pose_jaka_from_mm_deg`（下发驱动）、
//!   `ToolFrame::tool_pose_from_mm_deg`（工具内核）、`KinematicsSolver::solve_ik` 的调用方（各乘 0.001）、
//!   `Surface`/`fit_patch` 的点云入口。
//! - mm/deg ↔ `Iso` 的唯一换算在本文： [`iso_from_mm_deg`] / [`iso_to_mm_deg`]
//!   （轨迹文件、配置、日志都用这套口径）。
//! - 米 → mm 的出口只有：`iso_from_fk`（视觉链路）、`public::utils::fk_mm_deg`（记录写入）、
//!   `analysis::{cartesian,io}`（出图前统一）、`ToolFrame::tool_pose_to_mm_deg`（工具模块）。
//!   新增出口请先在这里登记，别再写"唯一做这件事的地方"这类会过期的注释。
//! - 姿态一律四元数 `[qx, qy, qz, qw]`（**x,y,z,w 顺序**，与 nalgebra 的
//!   `Quaternion::new(w,i,j,k)` 参数顺序相反），落盘/读盘都走 [`pose7_to_iso`] / [`iso_to_pose7`]。
//! - 角度：配置里写"度"，内部计算用 rad。

use anyhow::ensure;
use nalgebra as na;

/// 位姿载体：`Isometry3`，**平移单位 mm**。
///
/// 这是**未加单位标记**的底层类型：接口用它、内核也用它，编译器分不出两者。
/// 凡是"跨口径"的边界（`Surface` 的位姿、`ToolFrame` 的变换），一律用下面两个
/// 强类型包装 `IsoMm` / `IsoM`，让单位错在编译期报出来，而不是等实机跑出 1000 倍偏差。
pub type Iso = na::Isometry3<f64>;

/// **毫米口径**的位姿（接口 / 文件 / 日志）。
///
/// 不给 `Deref`：一能自动退化成 `Iso`，类型保护就没了。要用底层值请显式 `into_inner()`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoMm(pub Iso);

/// **米口径**的位姿（外部数据源 / 几何与运动内核）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsoM(pub Iso);

impl IsoMm {
    pub fn new(iso: Iso) -> Self {
        Self(iso)
    }
    /// 取出底层位姿（**数值仍是毫米**）。
    pub fn into_inner(self) -> Iso {
        self.0
    }
    /// 毫米 → 米：只缩放平移，旋转不动。
    pub fn to_m(self) -> IsoM {
        IsoM(scaled_translation(self.0, 0.001))
    }
    pub fn translation(&self) -> na::Vector3<f64> {
        self.0.translation.vector
    }
    pub fn rotation(&self) -> na::UnitQuaternion<f64> {
        self.0.rotation
    }
}

impl IsoM {
    pub fn new(iso: Iso) -> Self {
        Self(iso)
    }
    /// 取出底层位姿（**数值仍是米**）。
    pub fn into_inner(self) -> Iso {
        self.0
    }
    /// 米 → 毫米：只缩放平移，旋转不动。
    pub fn to_mm(self) -> IsoMm {
        IsoMm(scaled_translation(self.0, 1000.0))
    }
    pub fn translation(&self) -> na::Vector3<f64> {
        self.0.translation.vector
    }
    pub fn rotation(&self) -> na::UnitQuaternion<f64> {
        self.0.rotation
    }
}

fn scaled_translation(mut iso: Iso, k: f64) -> Iso {
    iso.translation.vector *= k;
    iso
}

/// 把 `[x,y,z(mm), qx,qy,qz,qw]` 转成 `Isometry3`。
///
/// **四元数模长校验**：`1 ± 0.01` 之外直接报错。全 0 四元数在数学上非法，
/// 静默归一化会得到一个"看起来能用"的旋转，比报错危险得多。
pub fn pose7_to_iso(p: &[f64; 7]) -> anyhow::Result<Iso> {
    ensure!(p.iter().all(|v| v.is_finite()), "位姿含非有限值: {:?}", p);
    let n = (p[3] * p[3] + p[4] * p[4] + p[5] * p[5] + p[6] * p[6]).sqrt();
    ensure!(
        (n - 1.0).abs() <= 0.01,
        "四元数模长 {:.4} 不在 1±0.01 内（[qx,qy,qz,qw] 顺序，全 0 非法）",
        n
    );
    let q = na::UnitQuaternion::from_quaternion(na::Quaternion::new(p[6] / n, p[3] / n, p[4] / n, p[5] / n));
    Ok(Iso::from_parts(
        na::Translation3::from(na::Vector3::new(p[0], p[1], p[2])),
        q,
    ))
}

/// `Isometry3` → `[x,y,z(mm), qx,qy,qz,qw]`。
pub fn iso_to_pose7(iso: &Iso) -> [f64; 7] {
    let t = iso.translation.vector;
    let q = iso.rotation;
    [t.x, t.y, t.z, q.coords.x, q.coords.y, q.coords.z, q.w]
}

/// 只用位置 + 四元数拼一个 `Isometry3`（mm）。
pub fn iso_from_parts(t: [f64; 3], q: na::UnitQuaternion<f64>) -> Iso {
    Iso::from_parts(na::Translation3::from(na::Vector3::new(t[0], t[1], t[2])), q)
}

/// `[X,Y,Z(mm), RX,RY,RZ(deg)]`（轨迹文件 / 配置 / 日志口径）→ `Iso`（**平移 mm**）。
///
/// 全项目"mm + 度"进 `Iso` 的唯一换算：欧拉角按 XYZ 顺序（与驱动的
/// `libjaka::Pose::Euler` 同序，只是这里不经过驱动类型，见
/// `public::utils::pose_jaka_from_mm_deg`）。
pub fn iso_from_mm_deg(v: [f64; 6]) -> Iso {
    iso_from_parts(
        [v[0], v[1], v[2]],
        na::UnitQuaternion::from_euler_angles(
            v[3].to_radians(),
            v[4].to_radians(),
            v[5].to_radians(),
        ),
    )
}

/// `Iso`（**平移 mm**）→ `[X,Y,Z(mm), RX,RY,RZ(deg)]`。
pub fn iso_to_mm_deg(iso: &Iso) -> [f64; 6] {
    let (roll, pitch, yaw) = iso.rotation.euler_angles();
    let t = iso.translation.vector;
    [
        t.x,
        t.y,
        t.z,
        roll.to_degrees(),
        pitch.to_degrees(),
        yaw.to_degrees(),
    ]
}

/// 从 JAKA 驱动给的（`Vector3` **米**，四元数）转成 mm 口径的 `Isometry3`。
///
/// **视觉链路上把"米"换成"毫米"的唯一入口**：FK/驱动给的是米，视觉与工序文件一律毫米。
/// （规划端内部还有自己的米/毫米换算，见 `planning` 模块头的单位口径说明；
/// 驱动只读路径如 `execution::read_flange_pose7` 也各乘一次 1000——那是不同链路，
/// 不要再从这里"统一"过去，否则等于把两套坐标系搅在一起。）
pub fn iso_from_fk(translation_m: &na::Vector3<f64>, rotation: na::UnitQuaternion<f64>) -> Iso {
    iso_from_parts(
        [translation_m.x * 1000.0, translation_m.y * 1000.0, translation_m.z * 1000.0],
        rotation,
    )
}

/// 位置误差（mm）。
pub fn pos_err_mm(a: &Iso, b: &Iso) -> f64 {
    (a.translation.vector - b.translation.vector).norm()
}

/// 姿态误差（度）。
pub fn rot_err_deg(a: &Iso, b: &Iso) -> f64 {
    a.rotation.angle_to(&b.rotation).to_degrees()
}

/// `a⁻¹ · b`（都在同一坐标系下时，得到 b 相对 a 的增量位姿）。
pub fn relative(a: &Iso, b: &Iso) -> Iso {
    a.inverse() * b
}

/// 把位姿分解成"位置 mm + 轴角 rad"，用于限幅与插值。
pub fn iso_to_trans_rotvec(iso: &Iso) -> ([f64; 3], [f64; 3]) {
    let t = iso.translation.vector;
    let rv = iso.rotation.scaled_axis();
    ([t.x, t.y, t.z], [rv.x, rv.y, rv.z])
}

/// 由"位置 mm + 轴角 rad"拼回位姿。
pub fn iso_from_trans_rotvec(t: [f64; 3], rv: [f64; 3]) -> Iso {
    let axis_angle = na::Vector3::new(rv[0], rv[1], rv[2]);
    let angle = axis_angle.norm();
    let q = if angle < 1e-12 {
        na::UnitQuaternion::identity()
    } else {
        na::UnitQuaternion::from_axis_angle(&na::Unit::new_normalize(axis_angle), angle)
    };
    iso_from_parts(t, q)
}

/// 增量限幅：单步平动 ≤ `max_mm`、转动 ≤ `max_deg`，超限时按比例整体缩放
/// （**同时缩放平移与旋转**，保持运动方向；分别夹会把"绕远点转"变成"平移+原地转"）。
pub fn clamp_delta(iso: &Iso, max_mm: f64, max_deg: f64) -> Iso {
    let (t, rv) = iso_to_trans_rotvec(iso);
    let pos = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let rot_deg = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]).sqrt().to_degrees();
    let mut k = 1.0_f64;
    if max_mm > 0.0 && pos > max_mm {
        k = k.min(max_mm / pos);
    }
    if max_deg > 0.0 && rot_deg > max_deg {
        k = k.min(max_deg / rot_deg);
    }
    if k >= 1.0 {
        return *iso;
    }
    iso_from_trans_rotvec([t[0] * k, t[1] * k, t[2] * k], [rv[0] * k, rv[1] * k, rv[2] * k])
}

/// 残差是否已在判据内（位置 mm / 姿态度）。
pub fn within(err: &Iso, tol_mm: f64, tol_deg: f64) -> bool {
    pos_err_mm(&Iso::identity(), err) < tol_mm && rot_err_deg(&Iso::identity(), err) < tol_deg
}
