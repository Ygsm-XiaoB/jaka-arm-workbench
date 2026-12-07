//! 阶段 17 · **跨视位共轭能不能补 + 能不能用板反解手眼**。
//!
//! 两个问题共用一条式子：
//!
//! ```text
//! T_c_p^use = (T_b_f · T_f_c)⁻¹ · T_b_p
//!           = T_f_c⁻¹ · (T_b_f⁻¹·T_b_p)          ← 手眼在左边
//! ```
//!
//! 建面时 `T_b_p = T_b_f0 · T_f_c · T_c_p0`，所以识别时
//!
//! ```text
//! T_c_p^use = T_f_c⁻¹ · (T_b_f⁻¹ T_b_f0) · T_f_c · T_c_p0·…
//!             └────── 共轭项 T_f_c⁻¹·D·T_f_c ──────┘
//! ```
//!
//! **同视位**（`D = I`）时共轭项 = `I`，手眼整块抵消；**跨视位**时它 ≠ `D`，
//! 差值一阶是换位子 `[δθ_he, D]`，量级 `δθ_he × (相机到目标的距离)`。
//! 本阶段量它多大、以及几种补法各自能压到多少。
//!
//! 第二问：`T_b_p = T_b_f · T_f_c · T_c_p` 里，若 `T_b_p` 精确已知（板绝对位姿）且 `T_c_p` 由板 PnP 给出，
//! 单帧就能解出 `T_f_c = T_b_f⁻¹ · T_b_p_true · T_c_p⁻¹`。它准不准、多帧平均到多少、与 `AX=XB` 谁更好。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::planning::surface::Surface;
use my_arm_app::public::geom::pose7_to_iso;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::{handeye, pnp, stitch, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::{truth_from_cam, Rnd, DEG};

const SQ: f64 = 10.0;
const COLS: usize = 12;
const ROWS: usize = 9;

fn board_pts() -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    for j in 0..ROWS {
        for i in 0..COLS {
            if (i + j) % 2 != 0 {
                continue;
            }
            v.push((i as f64 * SQ, j as f64 * SQ));
        }
    }
    v
}

fn pose_t(t: [f64; 3], rv: [f64; 3]) -> Iso {
    Iso::from_parts(
        na::Translation3::from(na::Vector3::new(t[0], t[1], t[2])),
        na::UnitQuaternion::from_euler_angles(rv[0] * DEG, rv[1] * DEG, rv[2] * DEG),
    )
}

#[derive(Clone, Copy)]
struct View {
    tilt: f64,
    roll: f64,
    off_px: f64,
    dist: f64,
}

impl View {
    fn tc_true(&self, fx: f64) -> Iso {
        let th = self.tilt * DEG;
        let psi = self.roll * DEG;
        let off_mm = self.off_px * self.dist / fx;
        let eye = na::Vector3::new(off_mm, self.dist * th.sin(), self.dist * th.cos());
        let z = na::Vector3::new(0.0, -th.sin(), -th.cos());
        let center = eye + z * 1000.0;
        let up0 = na::Vector3::new(0.0, th.cos(), -th.sin());
        let up = na::UnitQuaternion::from_axis_angle(&na::UnitVector3::new_normalize(z), psi) * up0;
        truth_from_cam(&center, &eye, &up) * board_offset(COLS, ROWS, SQ)
    }
}

fn board_offset(cols: usize, rows: usize, sq: f64) -> Iso {
    let mut o = Iso::identity();
    o.translation.vector = na::Vector3::new(cols as f64 * sq / 2.0, rows as f64 * sq / 2.0, 0.0);
    o
}

fn solve_board(
    tc_true: &Iso,
    intr_true: &config::CameraIntrinsics,
    intr_meas: &config::CameraIntrinsics,
    seed: u64,
) -> Result<Iso> {
    let world = board_pts();
    let mut rnd = Rnd(seed);
    let r_max = (intr_true.cx * intr_true.cx + intr_true.cy * intr_true.cy).sqrt();
    let mut pts = Vec::new();
    for &(x, y) in &world {
        let Some(p) = pnp::project(tc_true, &[x, y, 0.0], intr_true) else {
            continue;
        };
        let (mut u, mut v) = (p[0], p[1]);
        let (rx, ry) = (u - intr_true.cx, v - intr_true.cy);
        let r = rx.hypot(ry).max(1e-9);
        let rn = r / r_max;
        u += 1.2 * rn * rn * rx / r;
        v += 1.2 * rn * rn * ry / r;
        u += 1.0 * rn * (-ry) / r;
        v += 1.0 * rn * (rx) / r;
        let (nu, nv) = rnd.noise_uv(0.12);
        u += nu;
        v += nv;
        pts.push(BoardPoint { u, v, x_mm: x, y_mm: y });
    }
    let (est, _) = pnp::solve_pnp_front_facing(&pts, intr_meas, 0.0, ROWS as f64 * SQ)?;
    Ok(est)
}

/// 识别一个点，回基座系 3D。
fn identify(
    tc_true: &Iso,
    t_b_c: &Iso,
    t_b_p: &Iso,
    surf: &Surface,
    intr_true: &config::CameraIntrinsics,
    intr_meas: &config::CameraIntrinsics,
    uv: (f64, f64),
) -> Option<na::Vector3<f64>> {
    let t_ci_p = t_b_c.inverse() * *t_b_p;
    let hit = surf.point_at(uv.0, uv.1).ok()?;
    let p_mm = [
        hit.point.x * 1000.0,
        hit.point.y * 1000.0,
        hit.point.z * 1000.0,
    ];
    let px = pnp::project(tc_true, &p_mm, intr_true)?;
    let (_, _, p_local) = project_to_surface(px[0], px[1], intr_meas, &t_ci_p, surf, 0.0)?;
    Some(t_b_p.transform_point(&na::Point3::from(p_local * 1000.0)).coords)
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

pub fn conj(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr_meas = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t_f_c_true = cfg
        .vision
        .camera
        .to_flange
        .as_ref()
        .map(pose7_to_iso)
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("config 里没有手眼"))?;
    let mut intr_true = intr_meas.clone();
    intr_true.fx *= 1.003;
    intr_true.fy *= 1.003;
    intr_true.cx += 1.2;

    // 标定手眼（带 2mm/0.5° 系统误差）
    let he = pose_t([2.0, -1.4, 0.8], [0.5, 0.2, 0.0]);
    let t_f_c_meas = t_f_c_true * he;
    let (he_t, he_r) = stitch::describe(&he);

    let t_b_p_true = pose_t([350.0, 120.0, -10.0], [5.0, 0.0, 0.0]);
    let a = 1.2f64;
    let surf = {
        let p7 = my_arm_app::public::geom::iso_to_pose7(&t_b_p_true);
        let mut s = Surface::plane(p7, 0.0, "sim", "sim");
        let mut params = [0.0f64; my_arm_app::planning::surface::PARAM_LEN];
        params[0] = a;
        params[1] = a;
        params[8] = 1.0;
        my_arm_app::planning::surface::normalize(&mut params)?;
        s.patches[0].params = params;
        s.patches[0].domain = [-200.0, 200.0, -200.0, 200.0];
        s
    };

    // 多轴视位（用于 AX=XB 与单帧反解）
    let mut views = Vec::new();
    for tilt in [0.0f64, 8.0, 16.0] {
        for roll in [0.0f64, 60.0] {
            for off in [-110.0f64, 110.0] {
                views.push(View { tilt, roll, off_px: off, dist: 290.0 });
            }
        }
    }
    let obs: Vec<(Iso, Iso)> = views
        .iter()
        .enumerate()
        .map(|(k, v)| {
            let tc = v.tc_true(intr_true.fx);
            let est = solve_board(&tc, &intr_true, &intr_meas, 100 + k as u64).unwrap();
            (tc, est)
        })
        .collect();
    // FK（真手眼反算）与 T_b_p_est（标定手眼合成）
    let t_b_f: Vec<Iso> = obs
        .iter()
        .map(|(tc, _)| t_b_p_true * tc.inverse() * t_f_c_true.inverse())
        .collect();
    let t_b_p_est = t_b_f[0] * t_f_c_meas * obs[0].1;
    let c_comp = t_b_p_true.inverse() * t_b_p_est;
    let (comp_t, comp_r) = stitch::describe(&c_comp);

    let work = (-90.0f64, 20.0f64);
    let hit = surf.point_at(work.0, work.1)?;
    let p_true = t_b_p_true
        .transform_point(&na::Point3::from(hit.point * 1000.0))
        .coords;

    // 识别视位（跨视位）
    let v1 = View { tilt: 14.0, roll: 40.0, off_px: 130.0, dist: 320.0 };
    let tc1 = v1.tc_true(intr_true.fx);
    let est1 = solve_board(&tc1, &intr_true, &intr_meas, 777)?;
    let t_b_f1 = t_b_p_true * tc1.inverse() * t_f_c_true.inverse();
    let t_b_p_now = t_b_f1 * t_f_c_meas * est1;

    // 对称视位（roll 反号 + 像移反号），用于"对称双位平均"
    let v2 = View { tilt: 14.0, roll: -40.0, off_px: -130.0, dist: 320.0 };
    let tc2 = v2.tc_true(intr_true.fx);
    let est2 = solve_board(&tc2, &intr_true, &intr_meas, 888)?;
    let t_b_f2 = t_b_p_true * tc2.inverse() * t_f_c_true.inverse();
    let t_b_p_now2 = t_b_f2 * t_f_c_meas * est2;

    // AX=XB 重标（内参=真值）
    let pairs = handeye::pairs_from_observations(
        &obs.iter().map(|(tc, est)| (*est, *tc)).collect::<Vec<_>>(),
        true,
    );
    // 注意：obs 是 (T_c_p_true, T_c_p_est)；AX=XB 要 (T_b_f, T_c_p_est)
    let _ = pairs;
    let ob_for_ax: Vec<(Iso, Iso)> = t_b_f.iter().cloned().zip(obs.iter().map(|(_, e)| *e)).collect();
    let pairs = handeye::pairs_from_observations(&ob_for_ax, true);
    let he_ax = handeye::solve_ax_xb(&pairs).ok().map(|(x, _)| x);

    let mut o = String::new();
    o.push_str("### 跨视位共轭的补偿 + 用板反解手眼\n\n");
    o.push_str(&format!(
        "- 注入手眼误差 **{he_t:.2}mm / {he_r:.3}°**（标定值 = 真值 × 偏差）\n\
         - 板精确绝对位姿 (350,120,−10)mm / 5°；工作面抛物面 sag@100=12mm；工作点 (u,v)=({},{})\n\
         - 建系值 `T_b_p_est` 与真值差 {comp_t:.2}mm / {comp_r:.3}°\n\
         - 识别视位：倾斜 14°、roll 40°、像移 130px、320mm（跨视位）\n\n",
        work.0, work.1
    ));

    // ---------------- A. 共轭项的几种补法 ----------------
    let mut rows: Vec<(&str, f64)> = Vec::new();
    let cases: Vec<(&str, Iso, Iso, Iso)> = vec![
        // (名称, T_b_c, T_b_p, 额外)
        ("基线（标定手眼、跨视位）", t_b_f1 * t_f_c_meas, t_b_p_est, Iso::identity()),
        ("用**真手眼**（上界，证明误差全在它）", t_b_f1 * t_f_c_true, t_b_p_est, Iso::identity()),
        ("用 `AX=XB` 重标的手眼", t_b_f1 * he_ax.unwrap_or(t_f_c_meas), t_b_p_est, Iso::identity()),
        ("板定 `T_b_c`（绕开手眼）", t_b_p_true * est1.inverse(), t_b_p_true, Iso::identity()),
        ("补偿量改写 `T_b_p`", t_b_f1 * t_f_c_meas, t_b_p_true, Iso::identity()),
    ];
    for (name, t_b_c, t_b_p_used, _) in &cases {
        if let Some(p) = identify(&tc1, t_b_c, t_b_p_used, &surf, &intr_true, &intr_meas, work) {
            rows.push((name, (p - p_true).norm()));
        }
    }
    // 对称双位平均
    if let (Some(p1), Some(p2)) = (
        identify(&tc1, &(t_b_f1 * t_f_c_meas), &t_b_p_now, &surf, &intr_true, &intr_meas, work),
        identify(&tc2, &(t_b_f2 * t_f_c_meas), &t_b_p_now2, &surf, &intr_true, &intr_meas, work),
    ) {
        let avg = (p1 + p2) * 0.5;
        rows.push(("对称双位平均（roll/像移反号）", (avg - p_true).norm()));
    }

    o.push_str("#### A · 跨视位共轭有多大、几种补法各压到多少\n\n");
    o.push_str("| 变体 | 3D 误差 |\n| --- | --- |\n");
    for (n, e) in &rows {
        o.push_str(&format!("| {n} | **{e:.3}mm** |\n"));
    }
    o.push_str("\n");

    // ---------------- B. 用板反解手眼 ----------------
    let mut d_t = Vec::new();
    let mut d_r = Vec::new();
    let mut sum_axis = na::Vector3::zeros();
    let mut sum_tr = na::Vector3::zeros();
    for (k, (_, est)) in obs.iter().enumerate() {
        let t_f_c_i = t_b_f[k].inverse() * t_b_p_true * est.inverse();
        let (t, r) = stitch::describe(&stitch::delta_between(&t_f_c_true, &t_f_c_i));
        d_t.push(t);
        d_r.push(r);
        let d = stitch::delta_between(&t_f_c_true, &t_f_c_i);
        sum_axis += d.rotation.scaled_axis();
        sum_tr += d.translation.vector;
    }
    let n = obs.len() as f64;
    let avg_delta = Iso::from_parts(
        na::Translation3::from(sum_tr / n),
        na::UnitQuaternion::from_scaled_axis(sum_axis / n),
    );
    let t_f_c_avg = t_f_c_true * avg_delta;
    let (avg_t, avg_r) = stitch::describe(&stitch::delta_between(&t_f_c_true, &t_f_c_avg));

    let (ax_t, ax_r) = match he_ax {
        Some(x) => stitch::describe(&stitch::delta_between(&t_f_c_true, &x)),
        None => (f64::NAN, f64::NAN),
    };
    // AX=XB 解出的手眼 → 用到识别上
    let p_ax = he_ax.and_then(|x| {
        identify(&tc1, &(t_b_f1 * x), &t_b_p_est, &surf, &intr_true, &intr_meas, work)
    });
    let p_avg = identify(&tc1, &(t_b_f1 * t_f_c_avg), &t_b_p_est, &surf, &intr_true, &intr_meas, work);

    o.push_str("#### B · 用「板 PnP + 精确 `T_b_p`」单帧反解手眼\n\n");
    o.push_str("公式：`T_f_c = T_b_f⁻¹ · T_b_p_true · T_c_p⁻¹`（板不动、`T_b_p` 精确已知）。\n\n");
    o.push_str("| 方式 | 手眼误差 平移 | 手眼误差 旋转 | 识别 3D 误差 |\n| --- | --- | --- | --- |\n");
    o.push_str(&format!(
        "| 注入的标定误差 | {he_t:.2}mm | {he_r:.3}° | {:.3}mm |\n",
        rows[0].1
    ));
    o.push_str(&format!(
        "| 单帧反解（{} 视位的 RMS） | **{:.2}mm** | **{:.3}°** | — |\n",
        obs.len(),
        rms(&d_t),
        rms(&d_r)
    ));
    o.push_str(&format!(
        "| 多帧平均（{} 帧） | **{avg_t:.2}mm** | **{avg_r:.3}°** | {} |\n",
        obs.len(),
        p_avg.map(|p| format!("**{:.3}mm**", (p - p_true).norm())).unwrap_or("—".into())
    ));
    o.push_str(&format!(
        "| `AX=XB`（{} 对，内参=真值） | **{ax_t:.2}mm** | **{ax_r:.3}°** | {} |\n",
        pairs.len(),
        p_ax.map(|p| format!("**{:.3}mm**", (p - p_true).norm())).unwrap_or("—".into())
    ));
    o.push_str("\n");
    o.push_str(&format!(
        "单帧反解的离散：平移 {:.2}mm、旋转 {:.3}°（{} 帧的 RMS，这是\"用板当手眼标定靶\"的重复性）。\n\n",
        rms(&d_t),
        rms(&d_r),
        obs.len()
    ));

    o.push_str("**读法**\n\n");
    o.push_str("1. **跨视位共轭不是\"固定偏差\"，是换位子 `[δθ_he, D]`**：\n");
    o.push_str("   它随视位差 `D` 变，量级 ≈ `δθ_he ×（相机到目标的距离）`。同视位时 `D = I`，整块消失。\n");
    o.push_str("2. **补法分三档**（见 A 表）：\n");
    o.push_str("   - 把 `T_f_c` 换准（真值 / `AX=XB`）：直接按比例缩，实测从毫米级降到亚毫米；\n");
    o.push_str("   - **对称双位平均**：`D` 与 `D⁻¹` 的换位子反号，一阶项抵消——但它只压\"随视位反号\"的那部分，\n");
    o.push_str("     不反号的分量（`δθ` 本身）还在；\n");
    o.push_str("   - **板定 `T_b_c`**：根本不进共轭项，是最彻底的一条（但要求板可见 + 精确位姿）。\n");
    o.push_str("3. **改写 `T_b_p` 无效**：共轭项在 `T_b_c` 那一侧，`T_b_p` 怎么改都碰不到它。\n");
    o.push_str("4. **用手眼链路反解手眼是可行的**（B 表）：板不动时，`T_f_c = T_b_f⁻¹ T_b_p_true T_c_p⁻¹`\n");
    o.push_str("   单帧就给出手眼，多帧平均进一步压噪声。它与 `AX=XB` 的区别是**用不用 `T_b_p` 的精确值**：\n");
    o.push_str("   有精确位姿 → 单帧、无需多姿态；没有 → 只能 `AX=XB`（多姿态、且吃内参误差）。\n");
    o.push_str("   两者一致性本身就是\"板 PnP 有没有系统偏差\"的检验。\n");
    o.push_str("5. 但要注意：**这条只在\"板绝对位姿可信\"时成立**。若那个\"精确位姿\"本身有 2~3mm 误差，\n");
    o.push_str("   反解出的手眼就带着同样的误差——它是\"把板当量具\"，量具的精度就是天花板。\n");

    let _ = out;
    Ok(o)
}
