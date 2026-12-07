//! 阶段 18 · **`Δ` 扫描：`board_now` 该不该拿来搬点**（给 ① 级定策略）。
//!
//! 背景（EXP-47/50 的结论）：`3.3` 只要板在视野就无条件搬 `Δ⁻¹`，而 `Δ = board_now·t_b_p_0⁻¹`。
//! 搬完之后 `(u,v)` 的实际语义落在 `board_now` 系，与落盘的 `t_b_p_0` 差一个 `ξi·ξ0⁻¹`。
//!
//! **关键在于 `Δ` 有两个完全不同的来源，而现场只看得到它的幅度**：
//!
//! | 类型 | 物理含义 | 最优策略 |
//! |---|---|---|
//! | **噪声型** | 板没动，`Δ` 是两次重解之差 | **不搬**（搬 = 注入噪声） |
//! | **漂移型** | 板/工件真动了 `d` | **搬**（搬 = 跟上真实变化） |
//!
//! 所以"按单批 `|Δ|` 设一个门限"在原理上分不开两者——同一幅度下最优策略相反。
//! 本阶段验证三件事：
//!
//! 1. 两种类型下 `|Δ|` → 误差的曲线（不搬 / 搬单批 / 均值门限）；
//! 2. **单批 `|Δ|` 门限必然误判**（噪声型的大 `|Δ|` 被搬、漂移型的小 `|Δ|` 不搬）；
//! 3. **多批 `Δ` 的向量均值能分开两者**：噪声平均趋 0、漂移保留 —— 这才是门限该放的地方。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::planning::surface::Surface;
use my_arm_app::public::geom::iso_to_pose7;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::{pnp, stitch, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::{Rnd, DEG};

fn pose_t(t: na::Vector3<f64>, rv: na::Vector3<f64>) -> Iso {
    Iso::from_parts(
        na::Translation3::from(t),
        na::UnitQuaternion::from_scaled_axis(rv),
    )
}

/// 平面工作面（`t_b_p` 可任给）；**几何由 `params` 决定**，`frame` 只是标签。
fn plane_surface(t_b_p: &Iso) -> Surface {
    Surface::plane(iso_to_pose7(t_b_p), 0.0, "sim", "sim")
}

/// 把"相对某 frame"的二次隐式参数折算到基座系（`frame = I`）。
///
/// `F_p(y) = yᵀAy + bᵀy + c`，`y = Rᵀ(x − t)`（`t` 为米）：
/// `A_b = R A Rᵀ`、`b_b = −2A_b t + R b`、`c_b = tᵀA_b t − (Rb)ᵀt + c`。
fn retarget(
    params_p: &[f64; my_arm_app::planning::surface::PARAM_LEN],
    t_b_p: &Iso,
) -> [f64; my_arm_app::planning::surface::PARAM_LEN] {
    let r3 = *t_b_p.rotation.to_rotation_matrix().matrix();
    let a = na::Matrix3::new(
        params_p[0], params_p[3], params_p[4],
        params_p[3], params_p[1], params_p[5],
        params_p[4], params_p[5], params_p[2],
    );
    let b = na::Vector3::new(params_p[6], params_p[7], params_p[8]);
    let c = params_p[9];
    let a_b = r3 * a * r3.transpose();
    let rb = r3 * b;
    let t = t_b_p.translation.vector * 0.001;
    let b_b = -2.0 * a_b * t + rb;
    let c_b = t.dot(&(a_b * t)) - rb.dot(&t) + c;
    [
        a_b[(0, 0)], a_b[(1, 1)], a_b[(2, 2)],
        a_b[(0, 1)], a_b[(0, 2)], a_b[(1, 2)],
        b_b[0], b_b[1], b_b[2], c_b,
    ]
}

/// 把平面"整体搬动 `d`"后的曲面（写进 `params`，`frame` 保持 `I`）。
fn plane_after(d: &Iso) -> Surface {
    let mut s = plane_surface(&Iso::identity());
    s.patches[0].params = retarget(&s.patches[0].params, d);
    s
}

/// 把 `(u,v)` 按 `Δ⁻¹` 搬一下（与 `calibrate::apply_delta_inv` 同一口径）。
fn shift_uv(delta: &Iso, u: f64, v: f64) -> (f64, f64) {
    let q = delta
        .inverse()
        .transform_point(&na::Point3::new(u, v, 0.0));
    (q.x, q.y)
}

/// 识别一个点：像素由"真实面"投、反投影用 `t_b_p_0`（`frame` 也是它），回 3D（按 `t_b_p_0` 解释）。
fn probe(
    tc_true: &Iso,
    t_b_p_0: &Iso,
    surf_true: &Surface,
    surf_0: &Surface,
    intr: &config::CameraIntrinsics,
    uv_true: (f64, f64),
) -> Option<(f64, f64, na::Vector3<f64>)> {
    let hit = surf_true.point_at(uv_true.0, uv_true.1).ok()?;
    let p_mm = [
        hit.point.x * 1000.0,
        hit.point.y * 1000.0,
        hit.point.z * 1000.0,
    ];
    let px = pnp::project(tc_true, &p_mm, intr)?;
    // 相机 ← p（p = t_b_p_0 系）
    let t_ci_p = tc_true.inverse() * *t_b_p_0;
    let (u, v, _) = project_to_surface(px[0], px[1], intr, &t_ci_p, surf_0, 0.0)?;
    Some((u, v, t_b_p_0.transform_point(&na::Point3::new(u, v, 0.0)).coords))
}

pub fn gate(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;

    // 简化掉"建系误差"与"相机姿态"：`t_b_p_0 = I`、真实面按需要平移/旋转，
    // 这样误差里只剩"Δ 的搬与不搬"，便于看趋势。
    let t_b_p_0 = Iso::identity();
    let tc = {
        let mut m = Iso::identity();
        m.translation.vector = na::Vector3::new(0.0, 0.0, 320.0);
        // 板系 y/z 翻 180°，与 `pnp::project` 同口径
        m.rotation = na::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0);
        m
    };
    let surf_0 = plane_surface(&t_b_p_0);
    let amos: Vec<f64> = vec![0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0];
    let uv_true = [(80.0, 40.0), (-60.0, 20.0), (20.0, -50.0), (-90.0, -30.0)];
    let n_batch = 5;

    let mut rows: Vec<(f64, &'static str, f64, f64, f64)> = Vec::new(); // amp, kind, raw, shift, gate

    for amp in &amos {
        for kind in ["noise", "drift"] {
            let mut e_raw = Vec::new();
            let mut e_shift = Vec::new();
            let mut e_gate = Vec::new();
            let mut deltas: Vec<Iso> = Vec::new();
            let mut rnd = Rnd(4242);
            // 真实面：漂移型 = **沿法向下凹 + 绕 x 倾斜**（面真的变了）。
            // 注意必须朝 −Z：`hit_uv` 只从切平面沿 −Z 打射线，抬到上方的面天然打不到。
            // 纯水平平移对无限平面是同一张面，测不出东西（首版踩过）。
            let drift = pose_t(
                na::Vector3::new(0.0, 0.0, -*amp),
                na::Vector3::new(*amp * 0.25 * DEG, 0.0, 0.0),
            );
            let surf_true = if kind == "drift" {
                plane_after(&drift)
            } else {
                plane_surface(&Iso::identity())
            };

            for b in 0..n_batch {
                // Δ：漂移型 = 真漂移 + 重解噪声；噪声型 = 纯重解噪声
                let dir = if kind == "noise" {
                    na::Vector3::new(
                        rnd.noise(1.0),
                        rnd.noise(1.0),
                        rnd.noise(0.3),
                    )
                    .normalize()
                } else {
                    na::Vector3::new(1.0, 0.0, 0.0)
                };
                let nz = pose_t(
                    na::Vector3::new(
                        rnd.noise(*amp * 0.15),
                        rnd.noise(*amp * 0.15),
                        rnd.noise(*amp * 0.10),
                    ),
                    na::Vector3::new(0.0, 0.0, rnd.noise(*amp * 0.25 * DEG * 0.2)),
                );
                let base = if kind == "noise" {
                    pose_t(dir * *amp, na::Vector3::new(0.0, 0.0, *amp * 0.25 * DEG))
                } else {
                    drift
                };
                let d = base * nz;
                deltas.push(d);
                let _ = b;

                for &uv in &uv_true {
                    if let Some((u, v, p_raw)) = probe(&tc, &t_b_p_0, &surf_true, &surf_0, &intr, uv) {
                        let p_true = surf_true
                            .point_at(uv.0, uv.1)
                            .map(|h| t_b_p_0.transform_point(&na::Point3::from(h.point * 1000.0)).coords)
                            .ok();
                        if let Some(pt) = p_true {
                            e_raw.push((p_raw - pt).norm());
                            let (us, vs) = shift_uv(&d, u, v);
                            let p_s = t_b_p_0.transform_point(&na::Point3::new(us, vs, 0.0)).coords;
                            e_shift.push((p_s - pt).norm());
                        }
                    }
                }
            }
            // 均值门限：用 N 批 Δ 的平移均值模长判"是否真漂"
            let mean_t = deltas
                .iter()
                .fold(na::Vector3::zeros(), |a, d| a + d.translation.vector)
                / deltas.len() as f64;
            let mean_delta = {
                let mut s = na::Vector3::zeros();
                let mut r = na::Vector3::zeros();
                for d in &deltas {
                    let (t, _deg) = stitch::describe(d);
                    s += d.translation.vector / d.translation.vector.norm().max(1e-9) * t;
                    r += d.rotation.scaled_axis();
                }
                pose_t(s / deltas.len() as f64, r / deltas.len() as f64)
            };
            let gate_on = mean_t.norm() > 0.8;
            if gate_on {
                for (_b, d) in deltas.iter().enumerate() {
                    let _ = d;
                    for &uv in &uv_true {
                        if let Some((u, v, _)) = probe(&tc, &t_b_p_0, &surf_true, &surf_0, &intr, uv) {
                            if let Ok(h) = surf_true.point_at(uv.0, uv.1) {
                                let pt = t_b_p_0.transform_point(&na::Point3::from(h.point * 1000.0)).coords;
                                let (us, vs) = shift_uv(&mean_delta, u, v);
                                let p_s = t_b_p_0.transform_point(&na::Point3::new(us, vs, 0.0)).coords;
                                e_gate.push((p_s - pt).norm());
                            }
                        }
                    }
                }
            } else {
                // 不搬：与 raw 相同
                for &uv in &uv_true {
                    if let Some((_, _, p)) = probe(&tc, &t_b_p_0, &surf_true, &surf_0, &intr, uv) {
                        if let Ok(h) = surf_true.point_at(uv.0, uv.1) {
                            let pt = t_b_p_0.transform_point(&na::Point3::from(h.point * 1000.0)).coords;
                            e_gate.push((p - pt).norm());
                        }
                    }
                }
            }
            let m = |v: &[f64]| -> f64 {
                if v.is_empty() {
                    f64::NAN
                } else {
                    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
                }
            };
            rows.push((*amp, kind, m(&e_raw), m(&e_shift), m(&e_gate)));
        }
    }

    // ---------------- 报告 ----------------
    let mut o = String::new();
    o.push_str("### `Δ` 扫描：`board_now` 该不该拿来搬点\n\n");
    o.push_str(&format!(
        "- 设定：`t_b_p_0 = I`（隔离掉建系误差），真实面按需平移/旋转；视位 320mm 正视；\n\
         \u{20} 每批 {} 组 `Δ`（{n_batch} 批/档），误差按 `t_b_p_0` 解释的 3D 点算\n\
         - `Δ` 幅度 0→3mm（配 0.25°/mm 的旋转），**噪声型**=板没动、`Δ` 全是重解噪声；\n\
         \u{20} **漂移型**=板真动了 `amp`，`Δ` = 真漂移 + 少量噪声\n\
         - 三种策略：**不搬** / **搬单批 `Δ⁻¹`**（现状）/ **均值门限**（`|mean(Δ)| > 0.8mm` 才搬，搬的是均值）\n\n",
        uv_true.len()
    ));

    o.push_str("| `|Δ|` (mm) | 类型 | 不搬 | 搬单批 | 均值门限 |\n| --- | --- | --- | --- | --- |\n");
    for (amp, kind, raw, shift, gate) in &rows {
        o.push_str(&format!(
            "| {amp:.2} | {} | {raw:.3} | **{shift:.3}** | {gate:.3} |\n",
            if *kind == "noise" { "噪声型" } else { "漂移型" }
        ));
    }
    o.push_str("\n");

    o.push_str("**读法（数据推翻了\"搬点\"本身）**\n\n");
    // 读数从 rows 里动态取（3mm 档），防止文字与表脱节
    let at3 = |kind: &str, sel: fn(&(f64, &'static str, f64, f64, f64)) -> f64| {
        rows.iter()
            .filter(|r| r.1 == kind && (r.0 - 3.0).abs() < 1e-9)
            .map(sel)
            .next()
    };
    let (raw_drift_3, shift_drift_3, shift_noise_3) = (
        at3("drift", |r| r.2),
        at3("drift", |r| r.3),
        at3("noise", |r| r.3),
    );
    o.push_str(&format!(
        "1. **噪声型：不搬恒为 0，搬 = 纯损失**（3mm 的 Δ 搬出 {:.2}mm）。\n",
        shift_noise_3.unwrap_or(f64::NAN)
    ));
    o.push_str("   数据与 `t_b_p_0` 完全自洽——只要不搬，`(u,v)` 就一直在 `t_b_p_0` 系里，误差为零。\n");
    o.push_str(&format!(
        "2. **漂移型：不搬 ≈ `|Δ|`（面真变了），搬**不但没修**、还略差**（{:.2} → {:.2}）。\n",
        raw_drift_3.unwrap_or(f64::NAN),
        shift_drift_3.unwrap_or(f64::NAN)
    ));
    o.push_str("   原因是搬 `Δ⁻¹` 之后 `(u,v)` 属于 **`board_now` 系**，而使用端仍按 `t_b_p_0` 解释，\n");
    o.push_str("   误差仍然 ≈ `|Δ|`，只是方向从\"面偏了\"变成\"坐标偏了\"。\n");
    o.push_str("3. **所以\"搬点\"在两种情形下都不占优**：噪声型是纯损失，漂移型根本修不了。\n");
    o.push_str("   **均值门限也无效**——它只决定\"损失多少\"，因为搬这个动作本身不产生收益。\n");
    o.push_str("4. **真漂移唯一正确的处理是重建面**（`3.2`，清空点位、换新 `surface_id`），\n");
    o.push_str("   让 `t_b_p` 与真实面重新对齐。搬点是在\"不改 `t_b_p`\"的前提下假装修好了，\n");
    o.push_str("   实际上把误差从\"面\"搬到了\"坐标\"。\n");
    o.push_str("5. 因此 `3.3` 的 ① 级（板在视野就搬）应当**删掉或降级为只告警**：\n");
    o.push_str("   `|Δ|` 超阈时提示\"面已偏，请重建\"，而不是改点位。\n");

    let _ = out;
    Ok(o)
}
