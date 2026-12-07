//! 阶段 20 · **跨视位刚体误差 `Δ` 补偿工作点识别**（重做阶段 19 的补偿作用面）。
//!
//! 与阶段 19（`carry`）问同一个问题、只换**补偿作用在哪一层**：
//!
//! ```text
//! 识别：  q0 = ray(px) ∩ surf(t_b_p_0)          p_est = t_b_p_0·q0      ← 落盘 (u,v) 在 p 系
//! 刚体差：Δ  = t_b_p_now · t_b_p_0⁻¹                                     ← 板可见时当场重解的差
//! ```
//!
//! 阶段 19 把 `Δ` 作用在 **`(u,v)` 二维**上：换系要过 `π_xy`（投影到切平面，丢掉 z），
//! 于是"面的倾斜/高度误差"被压掉再被 `point_at` 放回来，只剩 2~6% 收益。
//! 本阶段把 `Δ` 作用在 **基座系 3D 工作点**上：完整 6 自由度，法向分量保留。
//!
//! | 策略 | 反投影 `X` | 补偿作用面 | 说明 |
//! |---|---|---|---|
//! | A | `t_b_p_0` | 无 | 现状（板不在视野） |
//! | B | `t_b_p_0` | `(u,v)` 乘 `Δ⁻¹` | 旧 ① 级（已判无效） |
//! | D0 | `t_b_p_0` | `(u,v)` 乘 `t_b_p_0⁻¹·now` | 换系，求交**不重做** |
//! | D | `t_b_p_now` | `(u,v)` 乘 `t_b_p_0⁻¹·now` | 换系 + 用新面重求交（阶段 19 的 D） |
//! | **E** | `t_b_p_0` | **3D 点 / 位姿乘 `Δ`** | 本阶段主张 |
//! | F | `t_b_p_now` | 无（直接用 now 解释） | 上界，等价"板可见就重建面" |
//!
//! **E 与 F 是结构性差距，不是参数问题**：`q0` 是"射线 ∩ 旧面"的交点，`Δ` 把点刚体搬正，
//! 搬不出"这条射线在真实面上该命中哪一点"——沿视线的分量在求交时就定了。所以
//! `E ≥ F` 恒成立；E 的价值只在于"不动 `(u,v)` 契约、不动 `t_b_p`"就能吃掉 `Δ` 的横向与倾斜部分。
//!
//! **D 与 D0 只差"换系前要不要用新面重新求交"**：D 多一次 `hit_ray`，D0 直接复用 `q0`。
//! 两者都用 `t_b_p_0` 解释，所以 z 分量同样被 `π_xy` 丢掉。
//!
//! 误差一律按**基座系 3D 点**算（与阶段 16/19 同口径）；姿态另给一列法向夹角。
//!
//! 位姿列的口径（`project_to_surface` 的入参与 `pnp::project` 方向相反，别再写反）：
//!
//! ```text
//! pnp::project(tc, ...)               tc = T_c_w（世界 → 相机）
//! project_to_surface(.., t_ci_p, ..)  t_ci_p = T_c_p = tc · t_b_p（p → 相机，p_c = R·p_p + t）
//! ```
//!
//! 写成 `tc.inverse() · t_b_p` 会得到 `T_w_c·T_w_p`，**只有"相机位姿自逆"（正对且光心在轴上）时才对**——
//! 阶段 19 的相机恰好是 `Rx(π)+(0,0,320)`，`tc = tc⁻¹`，所以那个坑没暴露。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::planning::surface::{self, Surface, PARAM_LEN};
use my_arm_app::public::geom::iso_to_pose7;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::{pnp, stitch, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::{truth_from_cam, Rnd, DEG};

/// 一个工作点在六种策略下的结果（全部为基座系，单位 mm）
struct Probe {
    a: na::Vector3<f64>,
    b: na::Vector3<f64>,
    d0: na::Vector3<f64>,
    d: na::Vector3<f64>,
    e: na::Vector3<f64>,
    f: na::Vector3<f64>,
    /// 法向与真值的夹角（度）：A 用 `t_b_p_0`、E 用 `Δ·n`、F 用 `t_b_p_now`
    n_a: f64,
    n_e: f64,
    n_f: f64,
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
    }
}

fn pose_t(t: [f64; 3], rv: [f64; 3]) -> Iso {
    Iso::from_parts(
        na::Translation3::from(na::Vector3::new(t[0], t[1], t[2])),
        na::UnitQuaternion::from_scaled_axis(na::Vector3::new(rv[0], rv[1], rv[2])),
    )
}

/// 工作面：`a = 0` 是平面，`a > 0` 是二次曲面（`sag@100 ≈ 100²·a/200` mm）。
fn make_surface(a: f64, t_b_p: &Iso) -> Result<Surface> {
    let p7 = iso_to_pose7(t_b_p);
    let mut s = Surface::plane(p7, 0.0, "sim", "sim");
    s.patches[0].domain = [-260.0, 260.0, -260.0, 260.0];
    if a > 0.0 {
        let mut params = [0.0f64; PARAM_LEN];
        params[0] = a;
        params[1] = a;
        params[8] = 1.0;
        surface::normalize(&mut params)?;
        s.patches[0].params = params;
    }
    Ok(s)
}

#[derive(Clone, Copy)]
struct View {
    tilt: f64,
    off_px: f64,
    dist: f64,
}

impl View {
    /// 相机位姿 `T_c_w`（世界 → 相机；`pnp::project` 同口径）。
    fn tc(&self, fx: f64) -> Iso {
        let th = self.tilt * DEG;
        let off_mm = self.off_px * self.dist / fx;
        let eye = na::Vector3::new(off_mm, self.dist * th.sin(), self.dist * th.cos());
        let axis = na::Vector3::new(0.0, -th.sin(), -th.cos());
        let center = eye + axis * 1000.0;
        let up = na::Vector3::new(0.0, th.cos(), -th.sin());
        truth_from_cam(&center, &eye, &up)
    }
}

/// 建系误差：倾斜 `k·amp`（°/mm）+ 沿法向朝下 `amp`（`hit_uv` 只向下打射线）。
fn xi(amp: f64, k_deg_per_mm: f64) -> Iso {
    pose_t([0.0, 0.0, -amp], [amp * k_deg_per_mm * DEG, 0.0, 0.0])
}

fn angle_deg(a: &na::Vector3<f64>, b: &na::Vector3<f64>) -> f64 {
    a.dot(b).clamp(-1.0, 1.0).acos() / DEG
}

#[allow(clippy::too_many_arguments)]
fn probe_at(
    tc: &Iso,
    t_b_p_0: &Iso,
    t_b_p_now: &Iso,
    surf_true: &Surface,
    surf0: &Surface,
    surf_now: &Surface,
    intr: &config::CameraIntrinsics,
    uv: (f64, f64),
) -> Option<Probe> {
    // 真值面 = I，所以 `hit.point`（米）×1000 就是基座系毫米
    let h = surf_true.point_at(uv.0, uv.1).ok()?;
    let p_true = h.point * 1000.0;
    let px = pnp::project(tc, &[p_true.x, p_true.y, p_true.z], intr)?;

    // 用 0 面反投影（现状求交）与用 now 面反投影（板可见时重求交）。
    // 第三个返回值是**面上命中点**（p 系、米）——曲面上不能拿 `(u,v,0)` 当点用，
    // 那是"切平面里的参数对"，z 向面高在 `point_at` 里。
    let (u0, v0, hit0) = project_to_surface(px[0], px[1], intr, &(tc * t_b_p_0), surf0, 0.0)?;
    let (un, vn, hitn) = project_to_surface(px[0], px[1], intr, &(tc * t_b_p_now), surf_now, 0.0)?;

    let delta = t_b_p_now * t_b_p_0.inverse();
    // 换系：now 系坐标 → 0 系（`Δ⁻¹` 是"在 0 系里挪点"，不是换系）
    let m_swap = t_b_p_0.inverse() * t_b_p_now;
    let q0 = na::Point3::new(u0, v0, 0.0);
    let qn = na::Point3::new(un, vn, 0.0);
    let l0 = na::Point3::from(hit0 * 1000.0);
    let ln = na::Point3::from(hitn * 1000.0);
    // 参数域改写后必须回到面上取点（平面时与 `(u,v,0)` 逐位一致）
    let on_surf0 = |u: f64, v: f64| -> Option<na::Vector3<f64>> {
        Some(surf0.point_at(u, v).ok()?.point * 1000.0)
    };

    // A：0 面反投影，不处理
    let p_a = t_b_p_0.transform_point(&l0).coords;
    // B：0 面反投影 + `(u,v)` 乘 `Δ⁻¹`
    let qb = delta.inverse().transform_point(&q0);
    let p_b = t_b_p_0
        .transform_point(&na::Point3::from(on_surf0(qb.x, qb.y)?))
        .coords;
    // D0：0 面反投影 + 换系（不重求交）
    let qs0 = m_swap.transform_point(&q0);
    let p_d0 = t_b_p_0
        .transform_point(&na::Point3::from(on_surf0(qs0.x, qs0.y)?))
        .coords;
    // D：now 面反投影 + 换系
    let qsn = m_swap.transform_point(&qn);
    let p_d = t_b_p_0
        .transform_point(&na::Point3::from(on_surf0(qsn.x, qsn.y)?))
        .coords;
    // E：3D 点整块乘 `Δ`（点位与姿态一起，法向分量保留）
    let p_e = delta.transform_point(&t_b_p_0.transform_point(&l0)).coords;
    // F：用 now 解释（上界；不改 `(u,v)` 契约）
    let p_f = t_b_p_now.transform_point(&ln).coords;

    // 姿态：法向必须取**该点所在面片的法向**，不是 `t_b_p` 的 +Z
    // （曲面上 +Z 只是参考方向，局部法向偏 11°，拿它当真值会把口径当成误差）
    let nt = h.normal;
    let n0 = surf0.point_at(uv.0, uv.1).ok()?.normal;
    let nn = surf_now.point_at(uv.0, uv.1).ok()?.normal;
    Some(Probe {
        a: p_a,
        b: p_b,
        d0: p_d0,
        d: p_d,
        e: p_e,
        f: p_f,
        n_a: angle_deg(&(t_b_p_0.rotation * n0), &nt),
        n_e: angle_deg(&(delta.rotation * t_b_p_0.rotation * n0), &nt),
        n_f: angle_deg(&(t_b_p_now.rotation * nn), &nt),
    })
}

fn table(head: &str, rows: &[(String, [f64; 6])], mut o: String) -> String {
    o.push_str(head);
    o.push_str("| 扫变量 | A 无补偿 | B `(u,v)`×`Δ⁻¹` | D0 0面+换系 | D now面+换系 | **E 3D×`Δ`** | F 用 now 当面对 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
    for (label, v) in rows {
        o.push_str(&format!(
            "| {label} | {:.3} | {:.3} | {:.3} | {:.3} | **{:.3}** | {:.3} |\n",
            v[0], v[1], v[2], v[3], v[4], v[5]
        ));
    }
    o.push('\n');
    o
}

pub fn carry3d(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;

    let uv_true: [(f64, f64); 6] = [
        (-90.0, 40.0),
        (40.0, -70.0),
        (95.0, 20.0),
        (-20.0, 75.0),
        (60.0, -10.0),
        (-60.0, -45.0),
    ];

    let v_same = View { tilt: 0.0, off_px: 0.0, dist: 300.0 };
    let v_tilt12 = View { tilt: 12.0, off_px: 120.0, dist: 300.0 };
    let v_tilt20 = View { tilt: 20.0, off_px: -140.0, dist: 260.0 };

    let tc1 = v_tilt12.tc(intr.fx);
    let mut o = String::new();
    o.push_str("#### 定义\n\n```text\n");
    o.push_str("识别   q0 = ray(px) ∩ surf(t_b_p_0)，p_est = t_b_p_0·q0      （落盘 (u,v) 在 p 系）\n");
    o.push_str("刚体差 Δ  = t_b_p_now · t_b_p_0⁻¹                            （板可见时当场重解）\n");
    o.push_str("E      p = Δ · p_est                        （3D 补偿，法向保留）\n");
    o.push_str("D0/D   p = t_b_p_0 · π_xy(t_b_p_0⁻¹·t_b_p_now·q)  （二维换系，π_xy 丢 z）\n");
    o.push_str("```\n\n");
    o.push_str("误差口径 = **基座系 3D 点**（`|p_used − p_true|`），不是 `(u,v)` 差；姿态单列法向夹角。\n");
    o.push_str("每格是 6 个工作点的 RMS（mm）。\n\n");

    // ---------------- 表 1：建系误差扫描 ----------------
    for (a, tag) in [(0.0f64, "平面"), (1.2f64, "曲面 sag@100≈12mm")] {
        let surf_true = make_surface(a, &Iso::identity())?;
        let mut rnd_i = Rnd(20261207);
        let xi_now = pose_t(
            [rnd_i.noise(0.15), rnd_i.noise(0.15), rnd_i.noise(0.10)],
            [rnd_i.noise(0.04 * DEG), rnd_i.noise(0.04 * DEG), 0.0],
        );
        let t_b_p_now = xi_now;

        let mut rows: Vec<(String, [f64; 6])> = Vec::new();
        for a0 in [0.0f64, 0.5, 1.0, 2.0, 3.0] {
            let t_b_p_0 = xi(a0, 0.25);
            let surf0 = make_surface(a, &t_b_p_0)?;
            let surf_now = make_surface(a, &t_b_p_now)?;
            let delta = t_b_p_now * t_b_p_0.inverse();
            let (dt, dr) = stitch::describe(&delta);

            let mut v: [Vec<f64>; 6] = Default::default();
            for &uv in &uv_true {
                if let Some(pr) =
                    probe_at(&tc1, &t_b_p_0, &t_b_p_now, &surf_true, &surf0, &surf_now, &intr, uv)
                {
                    let Ok(h) = surf_true.point_at(uv.0, uv.1) else { continue };
                    let pt = h.point * 1000.0;
                    v[0].push((pr.a - pt).norm());
                    v[1].push((pr.b - pt).norm());
                    v[2].push((pr.d0 - pt).norm());
                    v[3].push((pr.d - pt).norm());
                    v[4].push((pr.e - pt).norm());
                    v[5].push((pr.f - pt).norm());
                }
            }
            rows.push((
                format!("{a0:.2}mm（`|Δ|`={dt:.2}mm/{dr:.3}°）"),
                [rms(&v[0]), rms(&v[1]), rms(&v[2]), rms(&v[3]), rms(&v[4]), rms(&v[5])],
            ));
        }
        o = table(
            &format!(
                "#### 表 1 · **{tag}**（识别视位：斜 12°、像移 120px、300mm；重解误差 0.15mm/0.04°）\n\n"
            ),
            &rows,
            o,
        );
        o.push_str(
            "> `a0 = 0` 行是「补偿有代价」的基线：此时 A 必须为 0，而 E 会把重解误差 `ξi` 当补偿量搬进去。\n\n",
        );
    }

    // ---------------- 表 2：重解误差敏感性 ----------------
    {
        let a = 1.2f64;
        let surf_true = make_surface(a, &Iso::identity())?;
        let t_b_p_0 = xi(2.0, 0.25);
        let surf0 = make_surface(a, &t_b_p_0)?;
        let mut rows: Vec<(String, [f64; 6])> = Vec::new();
        for (ai, rot, tag) in [
            (0.05f64, 0.01f64, "0.05mm/0.01°"),
            (0.15, 0.04, "0.15mm/0.04°"),
            (0.35, 0.10, "0.35mm/0.10°"),
            (0.60, 0.18, "0.60mm/0.18°"),
        ] {
            let mut rnd = Rnd(900 + (ai * 1000.0) as u64);
            let xi_now = pose_t(
                [rnd.noise(ai), rnd.noise(ai), rnd.noise(ai * 0.6)],
                [rnd.noise(rot * DEG), rnd.noise(rot * DEG), 0.0],
            );
            let t_b_p_now = xi_now;
            let surf_now = make_surface(a, &t_b_p_now)?;
            let delta = t_b_p_now * t_b_p_0.inverse();
            let (dt, dr) = stitch::describe(&delta);

            let mut v: [Vec<f64>; 6] = Default::default();
            for &uv in &uv_true {
                if let Some(pr) =
                    probe_at(&tc1, &t_b_p_0, &t_b_p_now, &surf_true, &surf0, &surf_now, &intr, uv)
                {
                    let Ok(h) = surf_true.point_at(uv.0, uv.1) else { continue };
                    let pt = h.point * 1000.0;
                    v[0].push((pr.a - pt).norm());
                    v[1].push((pr.b - pt).norm());
                    v[2].push((pr.d0 - pt).norm());
                    v[3].push((pr.d - pt).norm());
                    v[4].push((pr.e - pt).norm());
                    v[5].push((pr.f - pt).norm());
                }
            }
            let _ = (dt, dr);
            rows.push((
                format!("{tag}（`|Δ|`={dt:.2}mm/{dr:.3}°）"),
                [rms(&v[0]), rms(&v[1]), rms(&v[2]), rms(&v[3]), rms(&v[4]), rms(&v[5])],
            ));
        }
        o = table(
            &format!(
                "#### 表 2 · **重解误差 `ξi` 的敏感性**（曲面 sag@100≈12mm；建系误差固定 `a0=2.0mm`）\n\n"
            ),
            &rows,
            o,
        );
    }

    // ---------------- 表 3：视位对 ----------------
    {
        let surf_true = make_surface(0.0, &Iso::identity())?;
        let t_b_p_0 = xi(2.0, 0.25);
        let surf0 = make_surface(0.0, &t_b_p_0)?;
        let mut rnd = Rnd(4321);
        let xi_now = pose_t(
            [rnd.noise(0.15), rnd.noise(0.15), rnd.noise(0.10)],
            [rnd.noise(0.04 * DEG), rnd.noise(0.04 * DEG), 0.0],
        );
        let t_b_p_now = xi_now;
        let surf_now = make_surface(0.0, &t_b_p_now)?;
        let mut rows: Vec<(String, [f64; 6])> = Vec::new();
        for (name, vv) in [
            ("同视位（0°/正视）", v_same),
            ("跨 12°/像移 120px", v_tilt12),
            ("跨 20°/像移 −140px", v_tilt20),
        ] {
            let tc = vv.tc(intr.fx);
            let mut v: [Vec<f64>; 6] = Default::default();
            for &uv in &uv_true {
                if let Some(pr) =
                    probe_at(&tc, &t_b_p_0, &t_b_p_now, &surf_true, &surf0, &surf_now, &intr, uv)
                {
                    let Ok(h) = surf_true.point_at(uv.0, uv.1) else { continue };
                    let pt = h.point * 1000.0;
                    v[0].push((pr.a - pt).norm());
                    v[1].push((pr.b - pt).norm());
                    v[2].push((pr.d0 - pt).norm());
                    v[3].push((pr.d - pt).norm());
                    v[4].push((pr.e - pt).norm());
                    v[5].push((pr.f - pt).norm());
                }
            }
            rows.push((
                name.to_string(),
                [rms(&v[0]), rms(&v[1]), rms(&v[2]), rms(&v[3]), rms(&v[4]), rms(&v[5])],
            ));
        }
        o = table(
            "#### 表 3 · **视位对**（平面；建系误差 `a0=2.0mm`；重解误差 0.15mm/0.04°）\n\n",
            &rows,
            o,
        );
    }

    // ---------------- 表 4：姿态分量 ----------------
    {
        o.push_str("#### 表 4 · **姿态分量**（法向与真值夹角，度；建系误差 `a0=2.0mm`）\n\n");
        o.push_str("| 工作面 | A / B / D0 / D（`t_b_p_0` 上的面片法向） | **E（`Δ` 转过）** | F（now 面法向） |\n");
        o.push_str("| --- | --- | --- | --- |\n");
        let t_b_p_0 = xi(2.0, 0.25);
        let mut rnd = Rnd(4321);
        let xi_now = pose_t(
            [rnd.noise(0.15), rnd.noise(0.15), rnd.noise(0.10)],
            [rnd.noise(0.04 * DEG), rnd.noise(0.04 * DEG), 0.0],
        );
        let t_b_p_now = xi_now;
        for (aa, tag) in [(0.0f64, "平面"), (1.2f64, "曲面 12mm")] {
            let st = make_surface(aa, &Iso::identity())?;
            let s0 = make_surface(aa, &t_b_p_0)?;
            let sn = make_surface(aa, &t_b_p_now)?;
            let (mut na_v, mut ne_v, mut nf_v) = (Vec::new(), Vec::new(), Vec::new());
            for &uv in &uv_true {
                if let Some(pr) = probe_at(&tc1, &t_b_p_0, &t_b_p_now, &st, &s0, &sn, &intr, uv) {
                    na_v.push(pr.n_a);
                    ne_v.push(pr.n_e);
                    nf_v.push(pr.n_f);
                }
            }
            o.push_str(&format!(
                "| {tag} | {:.3} | **{:.3}** | {:.3} |\n",
                rms(&na_v),
                rms(&ne_v),
                rms(&nf_v)
            ));
        }
        o.push('\n');
    }

    Ok(o)
}
