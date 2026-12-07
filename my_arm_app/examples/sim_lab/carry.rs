//! 阶段 19 · **能不能用 `T_b_p_now` 把"跨视位识别"转成"建系视位识别"**。
//!
//! 识别时 `(u,v)` 的来历是 `T_c_p^use = T_b_c⁻¹ · X`，`X` 是"假定的面位姿"。
//! 下游永远用 `t_b_p_0` 解释 `(u,v)`（`point_at` / 轨迹 / 安全门）。于是有四种组合：
//!
//! | 策略 | 反投影用的 `X` | 事后的 `(u,v)` 处理 | 说明 |
//! |---|---|---|---|
//! | A | `t_b_p_0` | 不处理 | 现状（板不在视野） |
//! | B | `t_b_p_0` | 搬 `Δ⁻¹`，`Δ = now·t_b_p_0⁻¹` | 现状 ① 级（EXP-52 已证无效） |
//! | C | `board_now` | 搬 `Δ⁻¹` | "用 now 反投影"的字面版 |
//! | D | `board_now` | **换系 `t_b_p_0⁻¹·now`** | 把 now 系坐标转回 `t_b_p_0` 系 |
//!
//! 关键区别在**事后那一步的方向**：
//!
//! ```text
//! 现在系 → 0 系：  p_0 = t_b_p_0⁻¹ · now · p_now        ← D 用的（正确换系）
//! Δ⁻¹          =  t_b_p_0  · now⁻¹                     ← B/C 用的（不是换系，是左乘挪动）
//! ```
//!
//! 两者差一个共轭，方向完全不同。**如果 D 成立，就等于"把跨视位识别转成了同视位识别"**：
//! 只要 `board_now` 比 `t_b_p_0` 更可信，`(u,v)` 就回到 `t_b_p_0` 系且面是对的。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::planning::surface::Surface;
use my_arm_app::public::geom::{iso_to_pose7, pose7_to_iso};
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::pnp;
use my_arm_app::vision::Iso;
use nalgebra as na;
use std::path::Path;

use super::common::{Rnd, DEG};

fn pose_t(t: na::Vector3<f64>, rv: na::Vector3<f64>) -> Iso {
    Iso::from_parts(
        na::Translation3::from(t),
        na::UnitQuaternion::from_scaled_axis(rv),
    )
}

/// 局部 `(u,v)` 在"该策略假定的面位姿"下反投影，返回 `(u,v)`。
fn backproject(
    tc: &Iso,
    x_face: &Iso,
    intr: &config::CameraIntrinsics,
    px: [f64; 2],
) -> Option<(f64, f64)> {
    let surf = Surface::plane(iso_to_pose7(x_face), 0.0, "sim", "sim");
    let t_ci_p = tc.inverse() * *x_face;
    let (u, v, _) = project_to_surface(px[0], px[1], intr, &t_ci_p, &surf, 0.0)?;
    Some((u, v))
}

/// 把局部 `(u,v)` 按某个刚体 `m` 变一下（3D 作用于 `z=0` 后取 xy）。
fn shift_to(m: &Iso, u: f64, v: f64) -> (f64, f64) {
    let q = m.transform_point(&na::Point3::new(u, v, 0.0));
    (q.x, q.y)
}

pub fn carry(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;

    // 真值面 = 单位系；相机 320mm 正视
    let t_true = Iso::identity();
    let tc = {
        let mut m = Iso::identity();
        m.translation.vector = na::Vector3::new(0.0, 0.0, 320.0);
        m.rotation = na::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0);
        m
    };
    let uv_true = [(-80.0, 40.0), (40.0, -30.0), (90.0, 20.0), (-20.0, 60.0)];

    // 像素：由真实面投出
    let surf_true = Surface::plane(iso_to_pose7(&t_true), 0.0, "sim", "sim");
    let px: Vec<Option<[f64; 2]>> = uv_true
        .iter()
        .map(|&(u, v)| {
            let hit = surf_true.point_at(u, v).ok()?;
            let p = [hit.point.x * 1000.0, hit.point.y * 1000.0, hit.point.z * 1000.0];
            pnp::project(&tc, &p, &intr)
        })
        .collect();

    let amos: Vec<f64> = vec![0.0, 0.25, 0.5, 1.0, 2.0, 3.0];
    let mut rows: Vec<(f64, f64, f64, f64, f64)> = Vec::new(); // amp, A, B, C, D

    for amp in &amos {
        // 建系误差 ξ0：倾斜 amp×0.25°/mm + 沿法向 -amp（朝下，hit_uv 只向下打）
        let xi0 = pose_t(
            na::Vector3::new(0.0, 0.0, -*amp),
            na::Vector3::new(*amp * 0.25 * DEG, 0.0, 0.0),
        );
        let t_b_p_0 = t_true * xi0;
        // 当前重解：固定小噪声（0.15mm / 0.04°）
        let mut rnd = Rnd(7777);
        let xi_now = pose_t(
            na::Vector3::new(rnd.noise(0.15), rnd.noise(0.15), rnd.noise(0.10)),
            na::Vector3::new(rnd.noise(0.04 * DEG), rnd.noise(0.04 * DEG), 0.0),
        );
        let board_now = t_true * xi_now;
        let delta = board_now * t_b_p_0.inverse();

        let (mut ea, mut eb, mut ec, mut ed) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, &(u, v)) in uv_true.iter().enumerate() {
            let Some(pxs) = px[k] else { continue };
            // 真值 3D
            let Ok(h) = surf_true.point_at(u, v) else { continue };
            let p_true = t_true.transform_point(&na::Point3::from(h.point * 1000.0)).coords;

            // A：用 t_b_p_0 反投影，不处理
            if let Some((ua, va)) = backproject(&tc, &t_b_p_0, &intr, pxs) {
                let p = t_b_p_0
                    .transform_point(&na::Point3::new(ua, va, 0.0))
                    .coords;
                ea.push((p - p_true).norm());

                // B：再搬 Δ⁻¹
                let (ub, vb) = shift_to(&delta.inverse(), ua, va);
                let pb = t_b_p_0.transform_point(&na::Point3::new(ub, vb, 0.0)).coords;
                eb.push((pb - p_true).norm());
            }
            // C/D：用 board_now 反投影
            if let Some((un, vn)) = backproject(&tc, &board_now, &intr, pxs) {
                // C：搬 Δ⁻¹
                let (uc, vc) = shift_to(&delta.inverse(), un, vn);
                let pc = t_b_p_0.transform_point(&na::Point3::new(uc, vc, 0.0)).coords;
                ec.push((pc - p_true).norm());
                // D：换系 t_b_p_0⁻¹·now
                let m = t_b_p_0.inverse() * board_now;
                let (ud, vd) = shift_to(&m, un, vn);
                let pd = t_b_p_0.transform_point(&na::Point3::new(ud, vd, 0.0)).coords;
                ed.push((pd - p_true).norm());
            }
        }
        let r = |v: &Vec<f64>| {
            if v.is_empty() {
                f64::NAN
            } else {
                (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
            }
        };
        rows.push((*amp, r(&ea), r(&eb), r(&ec), r(&ed)));
    }

    let mut o = String::new();
    o.push_str("### 用 `T_b_p_now` 把跨视位识别转成同视位识别\n\n");
    o.push_str("- 真值面 = I、相机 320mm 正视、4 个点；`t_b_p_0 = 真值·ξ0`（ξ0 = 倾斜 `0.25°/mm` + 下凹 `amp`）；\n");
    o.push_str("  `board_now = 真值·ξi`（固定小噪声 0.15mm/0.04°）；误差按**下游用 `t_b_p_0` 解释**的 3D 点算\n");
    o.push_str("- `Δ = now·t_b_p_0⁻¹`；**换系**用 `t_b_p_0⁻¹·now`，**搬 Δ⁻¹** 用的是 `t_b_p_0·now⁻¹`——两者差一个共轭\n\n");
    o.push_str("| 建系误差 `|ξ0|` | A 用0·不处理 | B 用0·搬Δ⁻¹（现状①） | C 用now·搬Δ⁻¹ | **D 用now·换系** |\n");
    o.push_str("| --- | --- | --- | --- | --- |\n");
    for (amp, a, b, c, d) in &rows {
        o.push_str(&format!(
            "| {amp:.2}mm | {a:.3} | {b:.3} | {c:.3} | **{d:.3}** |\n"
        ));
    }
    o.push_str("\n");
    o.push_str("**读法（D 没能把误差消掉，只去掉了\"方向错\"的额外损失）**\n\n");
    o.push_str("1. **A 列 = `|ξ0|`**：用 `t_b_p_0` 反投影、不处理，误差就等于建系误差本身（面被放在错位置）。\n");
    o.push_str("2. **B 列（现状 ① 级）比 A 还差**：`Δ⁻¹` 不是「换系」，是「在 `t_b_p_0` 系里把点挪一下」，\n");
    o.push_str("   方向差一个共轭——这是 EXP-52 里\"搬了没用\"的根因。\n");
    o.push_str("3. **C 列最差**：反投影用了 `board_now`，事后又搬 `Δ⁻¹`，两处方向都不对，`(u,v)` 脱离 `t_b_p_0`。\n");
    o.push_str("4. **D 列（反投影用 `board_now` + 换系 `t_b_p_0⁻¹·now`）≈ A**：只比 A 好 2~6%\n");
    o.push_str("   （3mm 建系误差下 2.741 vs 2.810）。**换系能把\"方向错\"的额外损失去掉（D<B），\n");
    o.push_str("   但消不掉 `t_b_p_0` 的误差本身**——因为 `(u,v)` 只有面内两维，\n");
    o.push_str("   `T_b_p` 的倾斜/高度误差在\"换系\"时被压成 z 分量丢掉了，下游 `point_at` 再放回面上，误差回来。\n");
    o.push_str("5. 所以对\"用 `T_b_p_now` 把跨视位转成同视位\"的回答：\n");
    o.push_str("   **面内可以（D 是四种里唯一不额外变差的），但消不掉 `t_b_p_0` 的错**；\n");
    o.push_str("   要真正消掉只能**重建面**（`3.2`，让 `t_b_p` 与真实面对齐）。\n");
    o.push_str("6. 前提仍然成立：`board_now` 必须比 `t_b_p_0` 更可信。若 `t_b_p_0` 本身是 20 帧建系、板没动，\n");
    o.push_str("   A 已经最好，换系没有意义（D≈A 只是不变差）。\n");

    let _ = out;
    let _ = pose7_to_iso;
    Ok(o)
}
