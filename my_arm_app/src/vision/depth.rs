//! 深度增强：用深度图修正板位姿的**倾斜**（绕面内轴）。
//!
//! **为什么只修倾斜**：平面 PnP 在小张角、近正对时"深度 ↔ 倾斜"强耦合，重投影 RMS 看
//! 不出来（实测跨视位倾斜漂移 0.75°，重投影只有 0.1px）；而孔位对倾斜只有二阶灵敏度，
//! 倾斜主要是通过"板中心到坐标系原点的杠杆"放大成面内平移（实测 5.7mm 里约七成是
//! 这条杠杆）。所以修倾斜 = 间接修平移，面内 3 参数仍交给 PnP / 孔通道。
//!
//! **开关**：`config.vision.camera.depth`。`enable=false` 时调用方根本不会进这里，
//! 行为与"只用彩色"完全一致。
//!
//! **依赖方向**：`depth → {frame, pnp, config}`；`detect` / `observe` 都调它，它不依赖
//! `detect`（采样点用像素元组传进来），否则 `detect ↔ depth` 会成环。

use nalgebra as na;

use crate::config::{CameraDepthConfig, CameraIntrinsics, VisionTargetConfig};

use super::pnp;
use super::{Frame, Iso};

/// 深度判读**被跳过**的原因。
///
/// 深度是"锦上添花"：质量门不过就整段退回 PnP / 基准面口径。但**退让必须看得见**——
/// 否则现场把 `enable` 打开却毫无变化，分不清是"开关没生效""深度没数据"还是"数据不可信"。
/// 调用方按帧收集、最后汇总打一行；**别逐帧打印**（建系 20 帧、`3.2` 每帧每孔都会刷屏）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DepthMiss {
    /// 开关没开：`enable` / `apply_pose` 为假，或 `blend = 0`
    SwitchOff,
    /// 帧里没有深度图（`stream = false` 或 `local`/`network` 回放源）
    NoDepth,
    /// 孔在像素上太小：环带只有几像素，判读没有意义
    TooSmall,
    /// 有效深度点不足（`min_points` / `min_ring_points`）
    FewPoints,
    /// 平面拟合残差超 `max_rms_mm`（板面不平、或深度噪声大）
    BadPlane,
    /// 深度法向与 PnP 法向的夹角超 `max_tilt_deg`
    TiltGap,
    /// 孔心射线与局部平面平行，或交在相机背后（退化/背面）
    NoIntersect,
}

impl DepthMiss {
    /// 一句话原因，直接进终端日志。
    pub fn why(self) -> &'static str {
        match self {
            DepthMiss::SwitchOff => "深度开关未开",
            DepthMiss::NoDepth => "帧里没有深度图",
            DepthMiss::TooSmall => "孔在像素上太小",
            DepthMiss::FewPoints => "有效深度点不足",
            DepthMiss::BadPlane => "平面残差超限",
            DepthMiss::TiltGap => "与 PnP 法向差超限",
            DepthMiss::NoIntersect => "孔心射线与局部平面无交点",
        }
    }
}

/// 用深度图修正板位姿的倾斜，面内旋转与平移保持 PnP 的结果。
///
/// `px` 是**板上采样点的像素坐标**（通常直接拿棋盘格角点：角点一定在板面上、
/// 棋盘格有纹理，比黑孔可靠）。
///
/// 质量门（任一不过就返回 `None`，调用方原样用 PnP，行为与没有深度时一致）：
/// 有效深度点 ≥ `min_points`、平面拟合 rms ≤ `max_rms_mm`、深度法向与 PnP 法向夹角
/// ≤ `max_tilt_deg`（超了说明深度不可信：板被挡、反光、或 D2C 对齐坏了）。
///
/// 返回 `(修正后的 T_ci_p, 深度法向与 PnP 法向的夹角°)`。
pub(crate) fn refine_tilt_with_depth(
    f: &Frame,
    px: &[(f64, f64)],
    intr: &CameraIntrinsics,
    target: &VisionTargetConfig,
    iso: &Iso,
    depth: &CameraDepthConfig,
) -> Result<(Iso, f64), DepthMiss> {
    if !depth.enable || !depth.apply_pose || depth.blend <= 0.0 {
        return Err(DepthMiss::SwitchOff);
    }
    if f.depth.is_none() {
        return Err(DepthMiss::NoDepth);
    }

    // 逐点取中位深度（自适应扩窗 3→15），避开边缘跳变与反光空洞。
    let mut pts: Vec<na::Point3<f64>> = Vec::with_capacity(px.len());
    for &(u, v) in px {
        let Some(z) = f.depth_at_color_median(u, v, 3) else {
            continue;
        };
        if !(50.0..=3000.0).contains(&z) {
            continue;
        }
        pts.push(na::Point3::from(pnp::unproject(u, v, z, intr)));
    }
    if pts.len() < depth.min_points {
        return Err(DepthMiss::FewPoints);
    }

    // 最小二乘平面：质心 + 协方差最小特征向量（法向）。
    let c = pts.iter().fold(na::Vector3::zeros(), |a, p| a + p.coords) / pts.len() as f64;
    let mut cov = na::Matrix3::zeros();
    for p in &pts {
        let d = p.coords - c;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    // `symmetric_eigen` **不保证特征值有序**（nalgebra 自己的注释就是 "unsorted"），
    // 所以要显式取**最小**特征值那一列：它才是平面法向。取 `column(0)` 会拿到任意方向，
    // 平面残差随之爆掉、质量门永远不过，深度修正就静默失效了。
    let mut n = eig.eigenvectors.column(eig.eigenvalues.argmin().0).into_owned();
    let rms = (pts
        .iter()
        .map(|p| (p.coords - c).dot(&n).powi(2))
        .sum::<f64>()
        / pts.len() as f64)
        .sqrt();
    if rms > depth.max_rms_mm {
        return Err(DepthMiss::BadPlane);
    }
    // 板法向朝相机：取 z 为负的那一支（与 `solve_pnp_front_facing` 的物理先验一致）。
    if n.z > 0.0 {
        n = -n;
    }
    let n = n / n.norm();
    let n_pnp = (iso.rotation * na::Vector3::z_axis()).into_inner();
    let n_pnp = n_pnp / n_pnp.norm();
    let ang = n.angle(&n_pnp).to_degrees();
    if ang > depth.max_tilt_deg {
        return Err(DepthMiss::TiltGap);
    }

    // 最小旋转 + 权重：把 PnP 法向转到深度法向，绕**板中心**转（不绕原点，避免整体平移）。
    let q_corr = na::UnitQuaternion::rotation_between(&n_pnp, &n).ok_or(DepthMiss::TiltGap)?;
    let q_use = na::UnitQuaternion::from_scaled_axis(q_corr.scaled_axis() * depth.blend);
    let q_new = q_use * iso.rotation;
    let cc = na::Point3::new(
        target.cols as f64 * target.square_mm / 2.0,
        target.rows as f64 * target.square_mm / 2.0,
        0.0,
    );
    let center = (*iso) * cc;
    let t_new = center - q_new * cc;
    Ok((
        Iso::from_parts(na::Translation3::from(t_new), q_new),
        ang,
    ))
}

/// 孔周围局部平面的深度判读结果（全部在**工作面 p 系**）。
#[derive(Debug, Clone, Copy)]
pub struct HoleDepth {
    /// 孔心（像素射线与局部平面求交后）在 p 系的 3D 坐标 `[u, v, z]`（mm）。
    /// 局平面与基准面平行时 `z = 0`，`u/v` 与"投到基准面"的口径一致。
    pub p_p: [f64; 3],
    /// 孔处局部法向（p 系、单位向量、朝外）。`[0,0,1]` = 与基准面平行。
    pub normal_p: [f64; 3],
    /// 孔心在 p 系的 `z`（mm）= `p_p[2]`，日志用。
    pub z_p_mm: f64,
    /// 局部法向与 p 系 `+z` 的夹角（°）。理想 = 0；孔在斜面/大倒角上会变大。
    pub tilt_deg: f64,
    /// 参与拟合的深度点数
    pub points: usize,
    /// 平面拟合残差（mm）
    pub rms_mm: f64,
}

/// 在**孔边缘到 `ring_outer` 倍的环形范围**取深度，拟合局部平面，给出孔心 `z` 与法向倾斜。
///
/// 为什么取环形而不是孔心：黑孔在结构光/双目下通常**没有深度**（吸光 + 孔壁），
/// 孔外一圈才是可靠的材料面；同时环形也能把"孔在倒角/台阶上"这件事暴露出来。
///
/// 返回 `None`：开关关、深度缺失、有效点 < `min_ring_points`、平面残差超 `max_rms_mm`。
pub(crate) fn hole_local_plane(
    f: &Frame,
    u_px: f64,
    v_px: f64,
    r_px: f64,
    intr: &CameraIntrinsics,
    t_ci_p: &Iso,
    depth: &CameraDepthConfig,
) -> Result<HoleDepth, DepthMiss> {
    if !depth.enable || !depth.apply_hole {
        return Err(DepthMiss::SwitchOff);
    }
    if !(r_px > 0.5) {
        return Err(DepthMiss::TooSmall);
    }
    if f.depth.is_none() {
        return Err(DepthMiss::NoDepth);
    }
    let r1 = r_px * depth.ring_inner;
    let r2 = r_px * depth.ring_outer;
    if !(r2 > r1) {
        return Err(DepthMiss::TooSmall);
    }
    let dirs = depth.ring_dirs.max(8);
    // 三圈（内 1/3、中 2/3、外缘）+ 每圈 `ring_dirs` 个方向：近似均匀铺满环带。
    let mut pts: Vec<na::Point3<f64>> = Vec::with_capacity(dirs * 3);
    for k in 0..dirs {
        let th = k as f64 * std::f64::consts::TAU / dirs as f64;
        for frac in [0.33_f64, 0.66, 1.0] {
            let r = r1 + (r2 - r1) * frac;
            let u = u_px + r * th.cos();
            let v = v_px + r * th.sin();
            if u < 0.0 || v < 0.0 || u >= f.w as f64 || v >= f.h as f64 {
                continue;
            }
            if let Some(z) = f.depth_at_color_median(u, v, 2) {
                if (50.0..=3000.0).contains(&z) {
                    pts.push(na::Point3::from(pnp::unproject(u, v, z, intr)));
                }
            }
        }
    }
    if pts.len() < depth.min_ring_points {
        return Err(DepthMiss::FewPoints);
    }

    // 局部平面（相机系）：质心 + 协方差最小特征向量。
    let c = pts.iter().fold(na::Vector3::zeros(), |a, p| a + p.coords) / pts.len() as f64;
    let mut cov = na::Matrix3::zeros();
    for p in &pts {
        let d = p.coords - c;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    // 同上：`symmetric_eigen` 不排序，必须取最小特征值那一列才是局部平面法向。
    let n = eig.eigenvectors.column(eig.eigenvalues.argmin().0).into_owned();
    let rms = (pts
        .iter()
        .map(|p| (p.coords - c).dot(&n).powi(2))
        .sum::<f64>()
        / pts.len() as f64)
        .sqrt();
    if rms > depth.max_rms_mm {
        return Err(DepthMiss::BadPlane);
    }

    // 孔心射线（去畸变后方向，z=1）与局部平面求交：`n·(d·s − c) = 0`。
    let d_cam = pnp::unproject(u_px, v_px, 1.0, intr);
    let denom = d_cam.dot(&n);
    if denom.abs() < 1e-9 {
        return Err(DepthMiss::NoIntersect);
    }
    let s = c.dot(&n) / denom;
    if s <= 0.0 {
        return Err(DepthMiss::NoIntersect);
    }
    let p_cam = na::Point3::from(d_cam * s);

    // 相机系 → p 系：z 是离工作面的距离，法向统一朝外（p 系 +z）。
    let t_p_ci = t_ci_p.inverse();
    let p_p = t_p_ci.transform_point(&p_cam);
    let mut n_p = t_p_ci.rotation * n;
    if n_p.norm() < 1e-9 {
        return Err(DepthMiss::NoIntersect);
    }
    n_p /= n_p.norm();
    if n_p.z < 0.0 {
        n_p = -n_p;
    }
    let tilt_deg = n_p.z.clamp(-1.0, 1.0).acos().to_degrees();
    Ok(HoleDepth {
        p_p: [p_p.x, p_p.y, p_p.z],
        normal_p: [n_p.x, n_p.y, n_p.z],
        z_p_mm: p_p.z,
        tilt_deg,
        points: pts.len(),
        rms_mm: rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::frame::DEPTH_UNIT_MM;
    use crate::public::geom::iso_from_parts;
    use nalgebra as na;
    use std::time::Instant;

    const W: u32 = 64;
    const H: u32 = 64;

    /// 无畸变、光轴穿过图像中心（`(32,32)` 正好是主点）的内参：
    /// 这样"像素 → 射线"的关系能用纸笔算，断言的数值才有意义。
    fn intr() -> CameraIntrinsics {
        CameraIntrinsics { fx: 500.0, fy: 500.0, cx: 32.0, cy: 32.0, ..Default::default() }
    }

    fn target() -> VisionTargetConfig {
        VisionTargetConfig {
            cols: 9,
            rows: 6,
            square_mm: 20.0,
            board_thickness_mm: 0.0,
            board_margin_mm: 15.0,
        }
    }

    /// 只打开 `enable`，质量门（`min_points=60` 等）与 `config.json` 的默认值一致。
    fn depth_cfg() -> CameraDepthConfig {
        CameraDepthConfig { enable: true, ..Default::default() }
    }

    /// 造一帧**理想平面**的深度图：相机系平面 `n·X = d`，`n` 已归一。
    ///
    /// 每个深度像素取该像素中心方向的平面交点，`z = s`（`dir.z = 1`）；
    /// 背面与超量程记 `0`（`depth_at_color` 视为无效）。
    fn plane_frame(n: na::Vector3<f64>, d: f64) -> Frame {
        let it = intr();
        let n = n.normalize();
        let mut depth = vec![0u16; (W * H) as usize];
        for v in 0..H {
            for u in 0..W {
                let dir = pnp::unproject(u as f64, v as f64, 1.0, &it);
                let den = n.dot(&dir);
                if den.abs() < 1e-12 {
                    continue;
                }
                let s = d / den;
                if !(50.0..=3000.0).contains(&s) {
                    continue;
                }
                depth[(v * W + u) as usize] = (s / DEPTH_UNIT_MM).round() as u16;
            }
        }
        Frame {
            seq: 0,
            t_host: Instant::now(),
            gray: vec![0; (W * H) as usize],
            w: W,
            h: H,
            depth: Some(depth),
            depth_w: W,
            depth_h: H,
            color: None,
        }
    }

    /// 板上的采样像素：8×8 网格，全部落在图像内、离边界 10px 以上。
    fn board_px() -> Vec<(f64, f64)> {
        let mut px = Vec::with_capacity(64);
        for i in 0..8 {
            for j in 0..8 {
                px.push((10.0 + 6.0 * i as f64, 10.0 + 6.0 * j as f64));
            }
        }
        px
    }

    /// 板正对相机时的姿态，`deg` 是按"绕 x 轴偏多少度"给的偏差（正 = 朝 +y 偏）。
    ///
    /// **相机系里板正面朝相机**（`solve_pnp_front_facing` 的物理先验）：法向的 z 分量必须为
    /// 负，所以"正对"是绕 x 转 π 而不是单位姿态——这里统一口径，免得测试自己把符号写反。
    fn facing(deg: f64) -> na::UnitQuaternion<f64> {
        na::UnitQuaternion::from_axis_angle(
            &na::Vector3::<f64>::x_axis(),
            std::f64::consts::PI + deg.to_radians(),
        )
    }

    /// `facing(deg)` 对应的板法向（相机系、朝相机 = −z 一侧）。
    fn normal_toward_camera(deg: f64) -> na::Vector3<f64> {
        (facing(deg) * na::Vector3::z_axis()).into_inner()
    }

    /// 过 `z = z0`、法向 `n` 的平面深度帧（自动算平面距离项 `d = n·(0,0,z0)`）。
    fn plane_at(n: na::Vector3<f64>, z0: f64) -> Frame {
        plane_frame(n, n.dot(&na::Vector3::new(0.0, 0.0, z0)))
    }

    /// 板几何中心在 p 系的坐标（与 `refine_tilt_with_depth` 内部同一个式子）。
    fn board_center_local(tg: &VisionTargetConfig) -> na::Vector3<f64> {
        na::Vector3::new(
            tg.cols as f64 * tg.square_mm / 2.0,
            tg.rows as f64 * tg.square_mm / 2.0,
            0.0,
        )
    }

    /// 孔环带判读：斜面 5° 时 `z` 必须是"射线 ∩ 局部平面"的解析解、倾斜回读到 5°。
    /// 守的是"环带采点 → 协方差拟合 → 射线求交"这条链的**口径自洽**（z 与法向不能各算各的）。
    #[test]
    fn hole_local_plane_reads_slanted_plane() {
        let it = intr();
        let cfg = depth_cfg();
        let tilt = 5f64.to_radians();
        // 平面绕 x 轴倾斜 5°，法向朝 +z 一侧。
        let f = plane_frame(na::Vector3::new(0.0, tilt.sin(), tilt.cos()), 600.0);
        let hd = hole_local_plane(&f, 32.0, 32.0, 10.0, &it, &Iso::identity(), &cfg)
            .expect("斜面深度应当能判读出局部平面");

        // 孔心在主点：射线 = (0,0,1) → z = d / n_z。
        let z_want = 600.0 / tilt.cos();
        assert!(
            (hd.z_p_mm - z_want).abs() < 0.3,
            "孔心 z = {}，解析解 {}",
            hd.z_p_mm,
            z_want
        );
        assert!((hd.tilt_deg - 5.0).abs() < 0.2, "局部倾斜 = {}°，期望 5°", hd.tilt_deg);
        assert!(
            (hd.normal_p[2] - tilt.cos()).abs() < 1e-3,
            "法向 z 分量 {}，期望 {}",
            hd.normal_p[2],
            tilt.cos()
        );
        // 法向朝外（p 系 +z），不是朝里。
        assert!(hd.normal_p[2] > 0.0, "法向必须朝外：{:?}", hd.normal_p);
        assert!(hd.points >= 24, "参与拟合的点太少：{}", hd.points);
        assert!(hd.rms_mm < 0.5, "平面残差过大：{} mm", hd.rms_mm);
    }

    /// 深度法向若落在 `-z` 侧（朝相机），判读结果必须翻成 p 系 `+z` 朝外——
    /// 否则 `tilt_deg` 会回读成 180°，`z` 也会取到平面背面。
    #[test]
    fn hole_local_plane_flips_inward_normal() {
        let it = intr();
        let cfg = depth_cfg();
        // 同样的 z=600 正对平面，但深度图给出的是朝相机的法向。
        let f = plane_frame(na::Vector3::new(0.0, 0.0, -1.0), -600.0);
        let hd = hole_local_plane(&f, 32.0, 32.0, 10.0, &it, &Iso::identity(), &cfg)
            .expect("朝相机法向也应能判读");
        assert!((hd.z_p_mm - 600.0).abs() < 0.3, "孔心 z = {}", hd.z_p_mm);
        assert!(hd.tilt_deg < 0.2, "正对平面倾斜应≈0°，实得 {}°", hd.tilt_deg);
        assert!(hd.normal_p[2] > 0.0, "法向必须翻成朝外：{:?}", hd.normal_p);
    }

    /// 环带没有有效深度（点数不足）时必须返回 `None`，调用方才会退回基准面口径。
    #[test]
    fn hole_local_plane_needs_enough_points() {
        let it = intr();
        let cfg = depth_cfg();
        // 深度全 0 = 该点无效。
        let mut zero = plane_frame(na::Vector3::new(0.0, 0.0, 1.0), 600.0);
        zero.depth = Some(vec![0u16; (W * H) as usize]);
        assert!(hole_local_plane(&zero, 32.0, 32.0, 10.0, &it, &Iso::identity(), &cfg).is_err());

        // 连深度图都没有（local/network 回放源）。
        let mut none = plane_frame(na::Vector3::new(0.0, 0.0, 1.0), 600.0);
        none.depth = None;
        assert!(hole_local_plane(&none, 32.0, 32.0, 10.0, &it, &Iso::identity(), &cfg).is_err());

        // 三圈环带落在图像外（孔心贴着边界）也要退回。
        let f = plane_frame(na::Vector3::new(0.0, 0.0, 1.0), 600.0);
        assert!(hole_local_plane(&f, 1.0, 1.0, 40.0, &it, &Iso::identity(), &cfg).is_err());
    }

    /// `t_ci_p` 不是单位阵时，孔心必须落到 p 系 `z ≈ 0`（孔就在基准面上）。
    /// 守的是"相机系 → p 系"的变换方向——反过来写会把孔心甩到几十毫米外，
    /// 而日志里 `z` 只差一个符号，很难当场看出来。
    #[test]
    fn hole_local_plane_transforms_to_p_frame() {
        let it = intr();
        let cfg = depth_cfg();
        // 板正对相机、在 z = 600（法向朝相机 = −z 一侧）。
        let f = plane_at(normal_toward_camera(0.0), 600.0);
        // p 系 = 相机系绕 x 转 180°、原点平移到板面：p 系 +z 朝外（朝相机）。
        let t_ci_p = iso_from_parts([0.0, 0.0, 600.0], facing(0.0));

        let hd = hole_local_plane(&f, 32.0, 32.0, 10.0, &it, &t_ci_p, &cfg)
            .expect("板在视野内应能判读");
        assert!(hd.z_p_mm.abs() < 0.5, "孔心应在基准面上，z = {}", hd.z_p_mm);
        assert!(hd.tilt_deg < 0.2, "正对板倾斜应≈0°，实得 {}°", hd.tilt_deg);
        assert!(
            (hd.normal_p[2] - 1.0).abs() < 1e-3,
            "p 系法向应朝 +z：{:?}",
            hd.normal_p
        );
    }

    /// 板位姿修正只绕**板几何中心**转：修正前后板中心的相机坐标必须不变。
    /// 绕原点转会把这 6° 的倾斜放大成几十毫米的面内平移，这条单测守的就是别退回去
    /// （附录 E §21 的取舍：只修倾斜、面内参数仍归 PnP）。
    #[test]
    fn refine_keeps_board_center() {
        let it = intr();
        let tg = target();
        let cfg = depth_cfg();
        let cc = board_center_local(&tg);

        // PnP 给 3°，深度给 6°：差 3° 在 `max_tilt_deg = 8` 内。
        let iso = iso_from_parts([0.0, 0.0, 600.0], facing(3.0));
        let center_before = iso * na::Point3::from(cc);
        let n_depth = normal_toward_camera(6.0);
        let f = plane_at(n_depth, 600.0);

        let (iso2, ang) = refine_tilt_with_depth(&f, &board_px(), &it, &tg, &iso, &cfg)
            .expect("3° 与 6° 的差在容差内，应当修正");
        assert!((ang - 3.0).abs() < 0.2, "回读的平均法向差 = {}°，期望 3°", ang);

        let center_after = iso2 * na::Point3::from(cc);
        assert!(
            (center_after - center_before).norm() < 1e-6,
            "板中心被挪动了：{:?} → {:?}",
            center_before,
            center_after
        );

        // blend = 1 → 法向完全采用深度。
        let n_after = (iso2.rotation * na::Vector3::z_axis()).into_inner();
        assert!(
            n_after.angle(&n_depth).to_degrees() < 0.2,
            "修正后法向与深度法向差 {}°",
            n_after.angle(&n_depth).to_degrees()
        );
    }

    /// `blend` 是法向的真实权重：0.5 时修正后法向落在 PnP(3°) 与深度(6°) 之间（≈4.5°）。
    #[test]
    fn refine_blend_weights_normal() {
        let it = intr();
        let tg = target();
        let mut cfg = depth_cfg();
        cfg.blend = 0.5;
        let iso = iso_from_parts([0.0, 0.0, 600.0], facing(3.0));
        let f = plane_at(normal_toward_camera(6.0), 600.0);

        let (iso2, _) = refine_tilt_with_depth(&f, &board_px(), &it, &tg, &iso, &cfg)
            .expect("blend = 0.5 也应修正");
        let n_after = (iso2.rotation * na::Vector3::z_axis()).into_inner();
        // 法向朝相机（−z 一侧），所以倾斜角相对 −z 量。
        let tilt_after = n_after
            .angle(&na::Vector3::new(0.0, 0.0, -1.0))
            .to_degrees();
        assert!(
            (tilt_after - 4.5).abs() < 0.2,
            "blend = 0.5 的倾斜 = {}°，期望 4.5°",
            tilt_after
        );
    }

    /// 三个开关与"无深度"都必须原样退回 PnP（返回 `None`）。
    ///
    /// 这里故意让 PnP 与深度的夹角**只有 3°**（能修正的情况）：开关一旦失效就会返回 `Some`，
    /// 测试立刻红——否则拿一个本来就超容差的角度去测，开关坏了也看不出来。
    #[test]
    fn refine_respects_switches() {
        let it = intr();
        let tg = target();
        let iso = iso_from_parts([0.0, 0.0, 600.0], facing(3.0));
        let f = plane_at(normal_toward_camera(6.0), 600.0);
        let px = board_px();

        let mut cfg = depth_cfg();
        cfg.enable = false;
        assert!(refine_tilt_with_depth(&f, &px, &it, &tg, &iso, &cfg).is_err());

        let mut cfg = depth_cfg();
        cfg.apply_pose = false;
        assert!(refine_tilt_with_depth(&f, &px, &it, &tg, &iso, &cfg).is_err());

        let mut cfg = depth_cfg();
        cfg.blend = 0.0;
        assert!(refine_tilt_with_depth(&f, &px, &it, &tg, &iso, &cfg).is_err());

        let mut no_depth = plane_at(normal_toward_camera(6.0), 600.0);
        no_depth.depth = None;
        assert!(refine_tilt_with_depth(&no_depth, &px, &it, &tg, &iso, &depth_cfg()).is_err());
    }

    /// 深度法向与 PnP 法向差超过 `max_tilt_deg` 说明深度不可信（板被挡、反光、D2C 对齐坏了），
    /// 必须拒修而不是硬转——这条是"深度只做锦上添花"的安全阀。
    #[test]
    fn refine_rejects_normal_gap() {
        let it = intr();
        let tg = target();
        let iso = iso_from_parts([0.0, 0.0, 600.0], facing(0.0));
        // 深度偏 20°，远超 `max_tilt_deg = 8`。
        let f = plane_at(normal_toward_camera(20.0), 600.0);
        assert!(
            refine_tilt_with_depth(&f, &board_px(), &it, &tg, &iso, &depth_cfg()).is_err(),
            "20° 远超 max_tilt_deg(8°)，应拒修"
        );
    }

    /// 被跳过时必须给出**可区分**的原因：现场就靠这句话判断"没开 / 没数据 / 数据不可信"。
    /// 六道门各对应一个 `DepthMiss`，退化成一句模糊打印就没有排查价值了。
    #[test]
    fn depth_miss_reports_the_actual_gate() {
        let it = intr();
        let tg = target();
        let iso = iso_from_parts([0.0, 0.0, 600.0], facing(0.0));
        let f = plane_at(normal_toward_camera(0.0), 600.0);
        let px = board_px();

        // ① 开关没开：`enable` 与 `apply_pose` 都要拦住
        let mut cfg = depth_cfg();
        cfg.enable = false;
        assert_eq!(
            refine_tilt_with_depth(&f, &px, &it, &tg, &iso, &cfg).unwrap_err(),
            DepthMiss::SwitchOff
        );
        cfg.enable = true;
        cfg.apply_pose = false;
        assert_eq!(
            refine_tilt_with_depth(&f, &px, &it, &tg, &iso, &cfg).unwrap_err(),
            DepthMiss::SwitchOff
        );

        // ② 帧里没有深度图（`stream=false` 或回放源）
        let mut no_depth = plane_at(normal_toward_camera(0.0), 600.0);
        no_depth.depth = None;
        assert_eq!(
            refine_tilt_with_depth(&no_depth, &px, &it, &tg, &iso, &depth_cfg()).unwrap_err(),
            DepthMiss::NoDepth
        );

        // ③ 有效点不足（深度全 0）
        let mut zero = plane_at(normal_toward_camera(0.0), 600.0);
        zero.depth = Some(vec![0u16; (W * H) as usize]);
        assert_eq!(
            refine_tilt_with_depth(&zero, &px, &it, &tg, &iso, &depth_cfg()).unwrap_err(),
            DepthMiss::FewPoints
        );

        // ④ 与 PnP 法向差超限
        let f20 = plane_at(normal_toward_camera(20.0), 600.0);
        assert_eq!(
            refine_tilt_with_depth(&f20, &px, &it, &tg, &iso, &depth_cfg()).unwrap_err(),
            DepthMiss::TiltGap
        );

        // ⑤ 孔环带：开关关 / 孔在像素上太小
        let mut cfg = depth_cfg();
        cfg.apply_hole = false;
        assert_eq!(
            hole_local_plane(&f, 32.0, 32.0, 10.0, &it, &Iso::identity(), &cfg).unwrap_err(),
            DepthMiss::SwitchOff
        );
        assert_eq!(
            hole_local_plane(&f, 32.0, 32.0, 0.4, &it, &Iso::identity(), &depth_cfg()).unwrap_err(),
            DepthMiss::TooSmall
        );
    }
}
