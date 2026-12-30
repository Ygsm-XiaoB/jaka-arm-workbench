//! 仿真相机参数：相机位姿误差（模拟机械臂定位误差与手眼标定误差的组合）。
//!
//! # 误差模型
//!
//! 每个视位的真实相机位姿与名义位姿的关系为：
//!
//! ```text
//! T_true(i) = T_nom(i) · E_handeye · E_robot(i)
//! ```
//!
//! - `E_handeye`：**手眼误差**，各视位相同（固定偏置，模拟 `T_f_c` 标定偏差）；
//! - `E_robot(i)`：**机械臂定位误差**，逐视位独立（模拟 `T_b_f(i)` 的定位偏差）；
//! - 两者均以相机局部系右乘给出：旋转绕相机光心、平移沿相机三轴；
//!   平移幅值单位 mm、旋转幅值单位度，方向由种子随机决定（同一视位可复现）。
//!
//! `T_nom` 是机器人/算法以为的相机位姿，写入 `meta.json` 的 `t_b_ci_pose7_mm`；
//! `T_true` 是渲染深度图所用的真值位姿，写入 `true_t_b_ci_pose7_mm`。两者之差
//! 就是注入的位姿误差，下游按名义位姿反投影时显形。参数全 0 时不做任何变换，
//! 与无位姿误差路径逐位一致。

use nalgebra as na;

use crate::sim_lab::field::Pose;
use crate::sim_lab::rng::Rnd;

/// 相机位姿误差参数（手眼固定偏置 + 机械臂逐视位独立误差）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseErrSpec {
    /// 手眼误差：平移幅值（mm，各视位相同）
    pub handeye_trans_mm: f64,
    /// 手眼误差：旋转幅值（度，各视位相同）
    pub handeye_rot_deg: f64,
    /// 机械臂定位误差：平移幅值（mm，逐视位独立）
    pub robot_trans_mm: f64,
    /// 机械臂定位误差：旋转幅值（度，逐视位独立）
    pub robot_rot_deg: f64,
    /// 误差方向随机种子（与噪声种子相互独立）
    pub seed: u64,
}

impl Default for PoseErrSpec {
    fn default() -> Self {
        Self {
            handeye_trans_mm: 0.0,
            handeye_rot_deg: 0.0,
            robot_trans_mm: 0.0,
            robot_rot_deg: 0.0,
            seed: 20_261_228,
        }
    }
}

impl PoseErrSpec {
    /// 是否没有任何位姿误差。
    pub fn is_zero(&self) -> bool {
        self.handeye_trans_mm == 0.0
            && self.handeye_rot_deg == 0.0
            && self.robot_trans_mm == 0.0
            && self.robot_rot_deg == 0.0
    }
}

/// 一个视位实际叠加的位姿误差采样（相机局部系，mm / 度）。
#[derive(Clone, Debug, Default)]
pub struct PoseErrSample {
    /// 手眼误差平移（三轴分量，mm）
    pub handeye_t_mm: [f64; 3],
    /// 手眼误差旋转矢量（三轴分量，度）
    pub handeye_r_deg: [f64; 3],
    /// 机械臂定位误差平移（三轴分量，mm）
    pub robot_t_mm: [f64; 3],
    /// 机械臂定位误差旋转矢量（三轴分量，度）
    pub robot_r_deg: [f64; 3],
}

/// 单位球面上的均匀随机方向（三个独立正态归一化）。
fn rand_dir(rng: &mut Rnd) -> na::Vector3<f64> {
    loop {
        let v = na::Vector3::new(rng.normal(), rng.normal(), rng.normal());
        if v.norm() > 1e-9 {
            return v.normalize();
        }
    }
}

/// 按给定幅值抽一组平移/旋转误差：方向随机、模长固定为幅值；幅值为 0 则返回零。
fn sample_part(rng: &mut Rnd, trans_mm: f64, rot_deg: f64) -> ([f64; 3], [f64; 3]) {
    let t = if trans_mm > 0.0 {
        let v = rand_dir(rng) * trans_mm;
        [v.x, v.y, v.z]
    } else {
        [0.0; 3]
    };
    let r = if rot_deg > 0.0 {
        let v = rand_dir(rng) * rot_deg;
        [v.x, v.y, v.z]
    } else {
        [0.0; 3]
    };
    (t, r)
}

/// 由名义相机位姿与误差参数生成真值位姿（同时返回该视位的误差采样）。
///
/// `view_idx` 是视位在本次采集计划里的序号：同一视位重复调用结果相同；
/// 手眼误差分量与 `view_idx` 无关，机械臂定位误差分量逐视位独立。
pub fn true_pose(nominal: &Pose, err: &PoseErrSpec, view_idx: usize) -> (Pose, PoseErrSample) {
    if err.is_zero() {
        return (*nominal, PoseErrSample::default());
    }

    // 手眼误差：固定种子，各视位共用同一组平移/旋转。
    let mut he_rng = Rnd::new(err.seed ^ 0x4845_5945_0000_0001);
    let (he_t, he_r) = sample_part(&mut he_rng, err.handeye_trans_mm, err.handeye_rot_deg);
    // 机械臂定位误差：按视位序号派生独立随机流。
    let mut rb_rng = Rnd::new(
        err.seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (view_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ 0x524F_424F_5400_0001,
    );
    let (rb_t, rb_r) = sample_part(&mut rb_rng, err.robot_trans_mm, err.robot_rot_deg);

    let q_he = na::UnitQuaternion::from_scaled_axis(na::Vector3::new(
        he_r[0].to_radians(),
        he_r[1].to_radians(),
        he_r[2].to_radians(),
    ));
    let q_rb = na::UnitQuaternion::from_scaled_axis(na::Vector3::new(
        rb_r[0].to_radians(),
        rb_r[1].to_radians(),
        rb_r[2].to_radians(),
    ));
    let r_he = q_he.to_rotation_matrix().into_inner();
    let r_rb = q_rb.to_rotation_matrix().into_inner();
    let t_he = na::Vector3::new(he_t[0], he_t[1], he_t[2]);
    let t_rb = na::Vector3::new(rb_t[0], rb_t[1], rb_t[2]);

    // T_true = T_nom · E_handeye · E_robot（均在相机局部系）。
    let r1 = nominal.r * r_he;
    let c1 = nominal.c + nominal.r * t_he;
    let r_true = r1 * r_rb;
    let c_true = c1 + r1 * t_rb;

    (
        Pose {
            c: c_true,
            r: r_true,
        },
        PoseErrSample {
            handeye_t_mm: he_t,
            handeye_r_deg: he_r,
            robot_t_mm: rb_t,
            robot_r_deg: rb_r,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra as na;

    fn base_pose() -> Pose {
        Pose {
            c: na::Vector3::new(10.0, -20.0, 300.0),
            r: na::Matrix3::identity(),
        }
    }

    #[test]
    fn zero_error_returns_input_pose() {
        let p = base_pose();
        let (q, s) = true_pose(&p, &PoseErrSpec::default(), 3);
        assert_eq!(p.c, q.c);
        assert_eq!(p.r, q.r);
        assert_eq!(s.handeye_t_mm, [0.0; 3]);
        assert_eq!(s.robot_r_deg, [0.0; 3]);
    }

    #[test]
    fn handeye_is_fixed_and_robot_is_per_view() {
        let p = base_pose();
        let only_he = PoseErrSpec {
            handeye_trans_mm: 2.0,
            handeye_rot_deg: 0.5,
            ..Default::default()
        };
        let (q0, s0) = true_pose(&p, &only_he, 0);
        let (q1, s1) = true_pose(&p, &only_he, 1);
        assert_eq!(q0.c, q1.c);
        assert_eq!(q0.r, q1.r);
        assert_eq!(s0.handeye_t_mm, s1.handeye_t_mm);

        let only_robot = PoseErrSpec {
            robot_trans_mm: 2.0,
            robot_rot_deg: 0.5,
            ..Default::default()
        };
        let (_, a) = true_pose(&p, &only_robot, 0);
        let (_, b) = true_pose(&p, &only_robot, 1);
        assert_ne!(a.robot_t_mm, b.robot_t_mm);
    }

    #[test]
    fn magnitude_is_bounded_by_spec() {
        let p = base_pose();
        let spec = PoseErrSpec {
            handeye_trans_mm: 1.5,
            handeye_rot_deg: 0.4,
            robot_trans_mm: 2.5,
            robot_rot_deg: 0.6,
            seed: 7,
        };
        let (_, s) = true_pose(&p, &spec, 0);
        let norm = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        assert!((norm(s.handeye_t_mm) - 1.5).abs() < 1e-9);
        assert!((norm(s.handeye_r_deg) - 0.4).abs() < 1e-9);
        assert!((norm(s.robot_t_mm) - 2.5).abs() < 1e-9);
        assert!((norm(s.robot_r_deg) - 0.6).abs() < 1e-9);
    }
}
