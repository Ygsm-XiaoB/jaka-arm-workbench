//! 阶段 13 · **曲面工作面上：视野内有板 / 无板，识别出的工作点准不准**。
//!
//! 不考虑重叠孔校准（那一路只解面内 3 参数、且要历史批），只保留点位识别的两条通路：
//!
//! ```text
//! 像素 → (u,v)          project_to_surface       与曲面求交（不是投到切平面）
//! 有板 → ① 级校准        calibrate::calibrate     当场重解 T_b_p，Δ⁻¹ 搬点（3D 刚体）
//! 无板 → ⑤ 锚批         不搬，落盘 T_b_p 直接固化
//! ```
//!
//! 记 `T_b_p = T_b_p_true · ξ`（`ξ` = 该次解算的总偏差）。一阶展开下：
//!
//! ```text
//! 无板：P_est = ξ0⁻¹ · P_true     误差 = ξ0（落盘那次解算的偏差被整体固化）
//! 有板：Δ = ξ0⁻¹ξi，搬 Δ⁻¹ 后     误差 = ξi（本视位这次解算的偏差）
//! 曲面：额外 δθ·h 项（h = 该点相对基准面的 sag）
//! ```
//!
//! 所以"有板更准"只在 `|ξ0| > |ξi|` 时成立。四档把 `ξ` 的四类成分分开注入：
//!
//! | 档 | 注入 | 预期 |
//! |---|---|---|
//! | 几何本底 | 只有 σ=0.15px 像素噪声 | 两条通路都 0.1~0.3mm |
//! | 检测偏差 | 再叠 EXP-44 的三项确定性偏差（∝r² / 倾斜型 / 切向） | `ξ` 抬到真机量级，但两条通路仍同阶 |
//! | 手眼系统 | 手眼 `T_f_c` 偏 2mm/0.5°（两次解算共用同一个错） | **共享偏差，①级消不掉**，两条通路都剩 2mm 级 |
//! | 过期 | 落盘平面偏 2.5mm/0.5°（板被碰、未重建系） | 无板跳到毫米级，有板救回 |

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::planning::surface::{self, Surface, PARAM_LEN};
use my_arm_app::public::geom::pose7_to_iso;
use my_arm_app::vision::calibrate::UvR;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::stitch;
use my_arm_app::vision::{pnp, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::{truth_from_cam, Rnd, DEG};

const SQ_MM: f64 = 10.0;
/// 曲率档：`sag@100mm` = 0 / 12 / 30mm
const CURV: [f64; 3] = [0.0, 1.2, 3.0];

fn sag_mm(a: f64, u: f64, v: f64) -> f64 {
    a * (u * u + v * v) / 1000.0
}

fn make_surface(a: f64) -> Result<Surface> {
    let mut s = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "sim", "sim");
    s.patches[0].domain = [-160.0, 160.0, -160.0, 160.0];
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

fn board_pts() -> Vec<(f64, f64)> {
    let (cols, rows) = (12usize, 9usize);
    let mut v = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            if (i + j) % 2 != 0 {
                continue;
            }
            let x = (i as f64 - (cols as f64 - 1.0) / 2.0) * SQ_MM;
            let y = (j as f64 - (rows as f64 - 1.0) / 2.0) * SQ_MM;
            v.push((x, y));
        }
    }
    v
}

#[derive(Clone, Copy)]
struct View {
    dx: f64,
    dy: f64,
    dist: f64,
    name: &'static str,
}

impl View {
    fn tc_true(&self) -> Iso {
        let eye = na::Vector3::new(self.dx, self.dy, self.dist);
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, 1.0, 0.0);
        truth_from_cam(&target, &eye, &up)
    }
    fn sin_tilt(&self) -> f64 {
        let d = self.dx.hypot(self.dy);
        d / (d * d + self.dist * self.dist).sqrt()
    }
}

/// 确定性检测偏差（EXP-44 B 组的三种，单位 px）。
#[derive(Clone, Copy)]
struct Bias {
    /// `∝r²` 径向（边缘大、中心不动）
    kr: f64,
    /// 倾斜型：`∝ sinθ·(v−cy)`
    kt: f64,
    /// 切向：`∝r`、绕光轴（EXP-44：1px → 0.54°）
    ktan: f64,
}

impl Bias {
    fn geo() -> Self {
        Self { kr: 0.0, kt: 0.0, ktan: 0.0 }
    }
    fn det() -> Self {
        Self { kr: 1.2, kt: 1.5, ktan: 1.0 }
    }
}

fn solve_board(
    tc_true: &Iso,
    intr: &config::CameraIntrinsics,
    sigma_px: f64,
    bias: Bias,
    sin_tilt: f64,
    seed: u64,
) -> Result<(Iso, f64)> {
    let world = board_pts();
    let mut rnd = Rnd(seed);
    let (cx, cy) = (intr.cx, intr.cy);
    let r_max = (cx * cx + cy * cy).sqrt();
    let hh = 400.0;
    let mut uv = Vec::with_capacity(world.len());
    for &(x, y) in &world {
        let px = pnp::project(tc_true, &[x, y, 0.0], intr)
            .ok_or_else(|| anyhow::anyhow!("板角点投影失败"))?;
        let (mut u, mut v) = (px[0], px[1]);
        let (rx, ry) = (u - cx, v - cy);
        let r = rx.hypot(ry).max(1e-9);
        let rn = r / r_max;
        u += bias.kr * rn * rn * rx / r;
        v += bias.kr * rn * rn * ry / r;
        v += bias.kt * sin_tilt * (v - cy) / hh;
        u += bias.ktan * rn * (-ry) / r;
        v += bias.ktan * rn * (rx) / r;
        if sigma_px > 0.0 {
            let (nu, nv) = rnd.noise_uv(sigma_px);
            u += nu;
            v += nv;
        }
        uv.push([u, v]);
    }
    let bp: Vec<BoardPoint> = world
        .iter()
        .zip(&uv)
        .map(|(&(x, y), &[u, v])| BoardPoint { u, v, x_mm: x, y_mm: y })
        .collect();
    let (est, rms) = pnp::solve_pnp_front_facing(&bp, intr, 0.0, 9.0 * SQ_MM)?;
    Ok((est, rms))
}

struct Row {
    curv: f64,
    case: &'static str,
    view: &'static str,
    mode: &'static str,
    xi_t: f64,
    xi_rot: f64,
    x0_t: f64,
    x0_rot: f64,
    duv_mean: f64,
    duv_max: f64,
    d3_mean: f64,
    rms: f64,
}

pub fn surface_pts(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t_f_c = cfg
        .vision
        .camera
        .to_flange
        .as_ref()
        .map(pose7_to_iso)
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("config 里没有手眼 to_flange"))?;

    // 手眼系统偏差：法兰系右乘 2mm / 0.5°（真机实测 max 2.73mm / 0.75°）
    let he_err = {
        let mut m = Iso::identity();
        m.translation.vector = na::Vector3::new(1.5, -1.0, 0.8);
        m.rotation = na::UnitQuaternion::from_euler_angles(0.5 * DEG, 0.2 * DEG, 0.0);
        m
    };
    // 落盘平面过期：板被碰过、没有重做建系
    let expire = {
        let mut m = Iso::identity();
        m.translation.vector = na::Vector3::new(2.0, -1.5, 0.0);
        m.rotation = na::UnitQuaternion::from_euler_angles(0.5 * DEG, 0.0, 0.0);
        m
    };

    let holes: Vec<(f64, f64)> = [-100.0, -50.0, 0.0, 50.0, 100.0]
        .iter()
        .map(|&u| (u, 0.0))
        .collect();

    let views = [
        View { dx: 0.0, dy: 0.0, dist: 272.0, name: "同视位" },
        View { dx: 60.0, dy: 0.0, dist: 300.0, name: "跨视位A" },
        View { dx: -80.0, dy: 30.0, dist: 330.0, name: "跨视位B" },
    ];
    let v0 = View { dx: 0.0, dy: 0.0, dist: 272.0, name: "建面" };

    // (档名, 检测偏差, 手眼是否带系统误差, 落盘是否过期)
    let cases: [(&'static str, Bias, bool, bool); 4] = [
        ("几何本底", Bias::geo(), false, false),
        ("检测偏差", Bias::det(), false, false),
        ("手眼系统", Bias::det(), true, false),
        ("过期", Bias::det(), false, true),
    ];

    let mut rows: Vec<Row> = Vec::new();
    for a in CURV {
        let surf = make_surface(a)?;
        for (case, bias, he_on, exp_on) in cases {
            let t_f_c_use = if he_on { t_f_c * he_err } else { t_f_c };
            // 建面视位
            let tc0 = v0.tc_true();
            let (tc0_est, _) = solve_board(&tc0, &intr, 0.15, bias, v0.sin_tilt(), 7)?;
            let t_b_f0 = tc0.inverse() * t_f_c.inverse();
            let mut t_b_p0 = t_b_f0 * t_f_c_use * tc0_est;
            if exp_on {
                t_b_p0 = t_b_p0 * expire;
            }

            for view in views.iter().copied() {
                let tc = view.tc_true();
                // 真值链：FK 由真手眼反算（不含手眼误差）
                let t_b_c_true = tc.inverse();
                let t_b_f_now = t_b_c_true * t_f_c.inverse();
                // 现场链：相机位姿 = FK × **标定手眼**（与建面时同一个，可能带系统误差）
                let t_b_c_now = t_b_f_now * t_f_c_use;
                let seed = 1000 + (a * 10.0) as u64 * 17 + view.dist as u64;
                let (tc_est, rms) = solve_board(&tc, &intr, 0.15, bias, view.sin_tilt(), seed)?;
                let t_b_p_now = t_b_f_now * t_f_c_use * tc_est;

                let (xi_t, xi_rot) =
                    stitch::describe(&stitch::delta_between(&Iso::identity(), &t_b_p_now));
                let (x0_t, x0_rot) =
                    stitch::describe(&stitch::delta_between(&Iso::identity(), &t_b_p0));

                for (mode, has_board) in [("无板", false), ("有板", true)] {
                    let t_ci_p_use = t_b_c_now.inverse() * t_b_p0;

                    let mut pts = Vec::new();
                    let mut idx = Vec::new();
                    let mut tru = Vec::new();
                    for (k, &(u, v)) in holes.iter().enumerate() {
                        let hit = surf
                            .point_at(u, v)
                            .map_err(|e| anyhow::anyhow!("point_at({u},{v}) 失败：{e:#}"))?;
                        let p_mm = na::Vector3::new(
                            hit.point.x * 1000.0,
                            hit.point.y * 1000.0,
                            hit.point.z * 1000.0,
                        );
                        tru.push((u, v, p_mm));
                        let Some(px) = pnp::project(&tc, &[p_mm.x, p_mm.y, p_mm.z], &intr) else {
                            continue;
                        };
                        let Some((ue, ve, _)) =
                            project_to_surface(px[0], px[1], &intr, &t_ci_p_use, &surf, 0.0)
                        else {
                            continue;
                        };
                        pts.push(UvR { u_mm: ue, v_mm: ve, r_mm: 5.0 });
                        idx.push(k);
                    }

                    if has_board {
                        // **实验内模拟 ① 级**：`Δ = t_b_p_now·t_b_p0⁻¹`，把 `(u,v)` 按 `Δ⁻¹` 搬。
                        //
                        // 生产已在 `R30-26` 删掉这条（`EXP-52/53` 证明：下游 `(u,v)` 恒在 `t_b_p_0`
                        // 系解释，搬点只会把误差从"面偏了"变成"坐标偏了"，任何情形都不占优）。
                        // 但本实验要回答的是**物理问题**——"若板在视野且搬点这条路成立，
                        // 有板比分板能好多少"，所以这里保留模拟。
                        // **本节的"有板"列只在"假设搬点有效"时成立**，与生产行为无关。
                        let delta = t_b_p_now * t_b_p0.inverse();
                        let dinv = delta.inverse();
                        for p in pts.iter_mut() {
                            let q = dinv.transform_point(&na::Point3::new(p.u_mm, p.v_mm, 0.0));
                            p.u_mm = q.x;
                            p.v_mm = q.y;
                        }
                    }

                    let mut d2: Vec<f64> = Vec::new();
                    let mut d3: Vec<f64> = Vec::new();
                    for (j, p) in pts.iter().enumerate() {
                        let (u, v, p_true) = tru[idx[j]];
                        let duv = (p.u_mm - u).hypot(p.v_mm - v);
                        d2.push(duv);
                        let d = surf
                            .point_at(p.u_mm, p.v_mm)
                            .map(|h| {
                                let q = h.point * 1000.0;
                                na::Vector3::new(q.x, q.y, q.z).metric_distance(&p_true)
                            })
                            .unwrap_or(duv);
                        d3.push(d);
                    }
                    let n = d2.len().max(1) as f64;
                    rows.push(Row {
                        curv: a,
                        case,
                        view: view.name,
                        mode,
                        xi_t,
                        xi_rot,
                        x0_t,
                        x0_rot,
                        duv_mean: d2.iter().sum::<f64>() / n,
                        duv_max: d2.iter().cloned().fold(0.0, f64::max),
                        d3_mean: d3.iter().sum::<f64>() / n,
                        rms,
                    });
                }
            }
        }
    }

    // ---------------- 报告 ----------------
    let mut o = String::new();
    o.push_str("### 曲面工作面：有板 / 无板，识别出的工作点准不准\n\n");
    o.push_str(&format!(
        "- 内参 fx={:.2}；手眼 `to_flange` 平移 = [{:.2},{:.2},{:.2}]mm\n",
        intr.fx, t_f_c.translation.vector.x, t_f_c.translation.vector.y, t_f_c.translation.vector.z
    ));
    o.push_str("- 曲面：抛物面 `z = −a(u²+v²)`（凹面，`p` 系 `z` 朝外），`sag@100mm` = 0 / 12 / 30mm\n");
    o.push_str("- 孔真值：面内 5 点 `u = −100…+100`、`v = 0`；误差分 `(u,v)` 2D 距离与曲面上的 3D 距离\n");
    o.push_str("- **不看** ③ 重叠孔与 ④ `G(T)`：有板 = ① 级命中，无板 = ⑤ 锚批\n\n");

    for (case, desc) in [
        ("几何本底", "只注入 σ=0.15px 像素噪声"),
        ("检测偏差", "再叠 ∝r² 径向 1.2px + 倾斜型 1.5px + 切向 1.0px（EXP-44 B 组）"),
        ("手眼系统", "检测偏差 + 手眼 `T_f_c` 偏 2mm/0.5°（**两次解算共用同一个错**）"),
        ("过期", "检测偏差 + 落盘 `T_b_p` 偏 2.5mm/0.5°（板被碰、未重建系）"),
    ] {
        o.push_str(&format!("**表 · {case}**（{desc}）\n\n"));
        o.push_str("| sag@100 | 视位 | 模式 | \\|ξi\\| | ∠ξi | \\|ξ0\\| | ∠ξ0 | Δuv 均值 | Δuv max | Δ3D 均值 | PnP rms |\n");
        o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for r in rows.iter().filter(|r| r.case == case) {
            o.push_str(&format!(
                "| {:.0}mm | {} | {} | {:.2}mm | {:.3}° | {:.2}mm | {:.3}° | **{:.3}** | {:.3} | {:.3} | {:.3} |\n",
                sag_mm(r.curv, 100.0, 0.0),
                r.view,
                r.mode,
                r.xi_t,
                r.xi_rot,
                r.x0_t,
                r.x0_rot,
                r.duv_mean,
                r.duv_max,
                r.d3_mean,
                r.rms
            ));
        }
        o.push_str("\n");
    }

    // 横向对照：四档 × 有板/无板，只看跨视位B（最差视位）+ 最深曲面
    o.push_str("**横向对照：四类误差成分分别能不能被「有板」消掉**（`sag@100=30mm`、跨视位B）\n\n");
    o.push_str("| 档 | 无板 Δuv | 有板 Δuv | 有板改善 | 结论 |\n| --- | --- | --- | --- | --- |\n");
    for r in rows
        .iter()
        .filter(|r| r.view == "跨视位B" && (r.curv - 3.0).abs() < 1e-9 && r.mode == "无板")
    {
        if let Some(b) = rows.iter().find(|x| {
            x.view == "跨视位B"
                && (x.curv - 3.0).abs() < 1e-9
                && x.mode == "有板"
                && x.case == r.case
        }) {
            let ratio = if b.duv_mean > 1e-12 { r.duv_mean / b.duv_mean } else { f64::NAN };
            let verdict = if ratio > 1.3 {
                "有板明显更好"
            } else if ratio < 0.77 {
                "**无板更好**（ξ0 更小）"
            } else {
                "同量级，消不掉"
            };
            o.push_str(&format!(
                "| {} | {:.3}mm | {:.3}mm | {:.2}× | {} |\n",
                r.case, r.duv_mean, b.duv_mean, ratio, verdict
            ));
        }
    }

    o.push_str("\n**曲面放大项 `δθ·h` 核对**（检测偏差档、未过期、有板，h = 孔处 sag）\n\n");
    o.push_str("| sag@100 | 视位 | Δ角 | 预测 δθ·h | 实测 Δuv | 判定 |\n| --- | --- | --- | --- | --- | --- |\n");
    for r in rows
        .iter()
        .filter(|r| r.case == "检测偏差" && r.mode == "有板" && r.view != "同视位")
    {
        let pred = r.xi_rot * DEG * sag_mm(r.curv, 100.0, 0.0);
        let verdict = if pred < 0.02 {
            "h 太小，淹没在平移项里"
        } else if (r.duv_mean - pred).abs() < 0.6 * r.duv_mean {
            "与 `δθ·h` 同量级"
        } else {
            "平移项主导"
        };
        o.push_str(&format!(
            "| {:.0}mm | {} | {:.3}° | {:.3}mm | {:.3}mm | {} |\n",
            sag_mm(r.curv, 100.0, 0.0),
            r.view,
            r.xi_rot,
            pred,
            r.duv_mean,
            verdict
        ));
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **理想几何（表 1）两条通路都只有 0.1~0.3mm**：像素噪声下 `|ξ|` 只有 0.1~0.2°，\n");
    o.push_str("   曲面 `δθ·h` 在 `h=30mm` 时也只 0.05~0.1mm。**没有\"有板就一定更准\"这回事。**\n");
    o.push_str("2. **检测偏差档（表 2）两条通路都被抬到同一量级**（0.3~0.5mm）：`ξ0` 与 `ξi` 同源\n");
    o.push_str("   （同一套检测器 + 同一块板），差别只在\"哪个视位的偏差更小\"。建面视位在中心正视时\n");
    o.push_str("   `|ξ0|` 反而更小，**有板会把本视位的偏差搬进去**。这是 `①` 级的固有代价。\n");
    o.push_str("3. **手眼系统档（表 3）两条通路都消不掉**：手眼偏差是两次解算**共用**的（同一个 `T_f_c`），\n");
    o.push_str("   `Δ = ξ0⁻¹ξi` 里它是共轭项、不约掉 → 有板也剩 2mm 级。\n");
    o.push_str("   **这就是现场\"跨视位 2.8mm\"的主要成分，只能靠标记/工具尖或外部基准，校准救不了。**\n");
    o.push_str("4. **过期档（表 4）是有板唯一决定性领先的场合**：落盘平面偏 2.5mm/0.5° 时无板误差\n");
    o.push_str("   直接跳到毫米级且**不报警**；有板当场重解立刻拉回 `|ξi|`（0.3~0.5mm），约 5~8 倍。\n");
    o.push_str("   曲面下过期量还被 `δθ·h` 再放大（深曲面 +0.1~0.3mm）。\n");
    o.push_str("5. **曲面新增的确定项 = `δθ·h`**：`h=30mm`、`δθ=0.45°` → 0.24mm；`h=100mm` → 0.79mm。\n");
    o.push_str("   它与平移项不同源：深曲面件优先压倾斜，浅曲面件优先压平移。\n");
    o.push_str("6. **`①` 级把点当平面点搬**（`apply_delta_inv` 作用在 `(u,v,0)` 再取 xy）：曲面点真实\n");
    o.push_str("   `z≠0`，倾斜只保证一阶正确，残差 `O(δθ²·h)`——`δθ=0.5°`、`h=30mm` 时 2e−4mm，可忽略。\n");
    o.push_str("7. **板在视野里的非精度代价**：`3.3` 会排掉板区窗口（`u∈[−20,130]`、`v∈[−20,100]`）内\n");
    o.push_str("   的检出；板**不满四边**时 `R30-01` 判 `Ok(None)`，等价于无板——自动降级到 ⑤。\n");

    let _ = out;
    Ok(o)
}
