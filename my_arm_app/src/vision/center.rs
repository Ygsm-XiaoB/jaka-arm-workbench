//! 板居中：把小范围内的板挪到画面中央、并尽量摆正。
//!
//! 自动内参 / 自动手眼 / 2.5 视位样本之前都先跑它。**粗居中由人工摆放完成**——这里只做小幅精修：
//! 单步与累计位移都有预算（`vision.center.step_cap_*` / `total_cap_*`），超了就停手并提示人工重摆，
//! 不会为了追大误差把臂和相机拖出视野。
//!
//! 两个档位：
//!
//! - **有内参**：走 PnP，位置与倾斜一起修（板中心投到主点、板面与光轴夹角压到 ≤ `tol_deg`）；
//! - **无内参**（自动内参阶段）：只用角点质心与板的已知尺寸反推尺度 `mm/px`，只修位置。
//!
//! 位移在**相机系**里算，再转到基座系。**相机系 → 法兰系固定按单位阵处理**：
//! 手眼与当前装夹一致时偏差只有几度；不一致时（实测 roll 差 138°）用它反而把方向带偏，
//! 所以这里不引入手眼——精修只走几次小位移，残余误差由闭环自己吸收。
//!
//! # 为什么不用"把板中心对准图像中心"的像素闭环就完事
//! 像素误差到毫米要一个尺度：有内参时是 `z/f`，没有时是"板已知跨度 / 角点跨度"。
//! 前者还要 `z`（PnP 给），后者不需要任何标定——这就是内参阶段也能用的原因。

use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use nalgebra as na;

use crate::config::{AppConfig, CameraIntrinsics};
use crate::planning::KinematicsSolver;
use crate::vision::detect;
use crate::vision::frame::SrcSlot;
use crate::vision::{average_observation, iso_from_fk, Iso};

/// 居中闭环。返回 `true` = 已进入容差（或本来就在容差内）；超预算或没检出板时返回 `false`。
///
/// - `intr` 为 `None`：只修位置（角点质心 + 板尺寸），给**自动内参**用；
/// - 相机系 → 法兰系**固定用单位阵**（不接手眼），理由见模块说明；
/// - `tol_px` 给 `15`、`tol_deg` 给 `2.0` 是现场可用的起点；`max_iters` 一般 5~6 次足够；
/// - 累计位移超过 `total_cap_mm` / `total_cap_deg` 会提前停手，并提示人工把板摆正。
pub fn auto_center(
    cfg: &AppConfig,
    robot: &Arc<Mutex<libjaka::JakaA5>>,
    src: &SrcSlot,
    intr: Option<&CameraIntrinsics>,
    tol_px: f64,
    tol_deg: f64,
    max_iters: usize,
) -> Result<bool> {
    // 精修预算：粗居中靠人工摆放，这里只允许小范围修正（值见 `vision.center`）。
    let step_cap_mm = cfg.vision.center.step_cap_mm.max(1.0);
    let total_cap_mm = cfg.vision.center.total_cap_mm.max(step_cap_mm);
    let step_cap_deg = cfg.vision.center.step_cap_deg.max(0.5);
    let total_cap_deg = cfg.vision.center.total_cap_deg.max(step_cap_deg);
    let mut moved_mm = 0.0_f64;
    let mut moved_deg = 0.0_f64;
    // 在线映射：`Jac` 是"基座平面位移(mm) → 像素误差变化"的 2×2，存逆矩阵求下一步位移。
    let mut jac_inv: Option<na::Matrix2<f64>> = None;
    let mut hist: Vec<(na::Vector2<f64>, na::Vector2<f64>)> = Vec::new();
    let mut last_step: Option<(na::Vector2<f64>, na::Vector2<f64>)> = None;
    let sq = cfg.vision.target.square_mm;
    let cols = cfg.vision.target.cols as f64;
    let rows = cfg.vision.target.rows as f64;
    // 板中心在 p 系：p 系原点是图像左下黑格中心，+X 朝右、+Y 朝上
    let center_p = na::Point3::new(cols * sq / 2.0, rows * sq / 2.0, 0.0);
    // 理想姿态：板 +Z 朝相机，即相机系里的理想法向 = −z。倾斜按它算，roll 不参与。
    let mut solver = KinematicsSolver::new()?;
    println!("[居中] 开始（{} 档：{}）", if intr.is_some() { "PnP" } else { "角点" }, max_iters);

    for it in 0..max_iters {
        // ---- 一次观测：有内参走 PnP（位置 + 姿态），没有走角点（只位置）----
        let (eu, ev, scale_u, scale_v, d_rot_ci, ang, pc) = if let Some(intr) = intr {
            let obs = {
                let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
                let s = g.as_mut().context("相机被占用（来源未就绪）")?;
                average_observation(
                    &mut **s,
                    &cfg.vision.target,
                    intr,
                    1,
                    None,
                    &cfg.vision.camera.depth,
                )?
            };
            let Some((t_ci_p, _used, _rms)) = obs else {
                println!("[居中 {}/{}] 没检出板——板要大致在视野里、补光", it + 1, max_iters);
                return Ok(false);
            };
            let pc = t_ci_p.transform_point(&center_p).coords;
            if pc.z.abs() < 1e-6 {
                return Ok(false);
            }
            let u = intr.fx * pc.x / pc.z + intr.cx;
            let v = intr.fy * pc.y / pc.z + intr.cy;
            let r_cur = t_ci_p.rotation.to_rotation_matrix();
            // 相机自身要施加的旋转：相机转 Δ 之后，板在相机系里变成 Δᵀ·R_cur，
            // 所以要 Δᵀ·R_cur = R_ideal → Δ = R_cur·R_idealᵀ。
            // 写成 R_ideal·R_cur⁻¹ 是"把板转正"的旋转，加到相机上方向正好相反。
            // 倾斜 = **板法向**（R_cur 的第三列）与相机光轴（−z）的夹角；roll 根本不进这个角。
            // 不要拿 `R_cur·R_idealᵀ` 再分解：那个 Δ 里混着"板系 z 与相机 z 反号"的 180° 分量，
            // 当成旋转分解会算出 130° 级的假倾斜。
            let n_b = (r_cur * na::Vector3::z()).normalize();
            let n_ideal = -na::Vector3::z();
            let cos_t = n_b.dot(&n_ideal).clamp(-1.0, 1.0);
            let tilt_rad = cos_t.acos();
            let ang = tilt_rad.to_degrees();
            if it == 0 {
                println!(
                    "[居中] 板法向(相机系)=({:.3},{:.3},{:.3})，倾斜 {:.2}°",
                    n_b.x, n_b.y, n_b.z, ang
                );
            }
            // 相机要施加的旋转：把理想法向转到当前法向（相机转 Δ 后，板在相机系里反向转 Δᵀ）。
            let axis = n_ideal.cross(&n_b);
            let d_rot = if axis.norm() > 1e-9 {
                na::Rotation3::from_axis_angle(&na::Unit::new_normalize(axis), tilt_rad)
            } else {
                na::Rotation3::identity()
            };
            (
                u - intr.cx,
                v - intr.cy,
                pc.z / intr.fx,
                pc.z / intr.fy,
                Some(d_rot),
                ang,
                pc,
            )
        } else {
            // 无内参：角点质心 + 板**已知尺寸**反推 mm/px（不需要任何标定）
            let (cu, cv, w, h, mm_per_px) = {
                let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
                let s = g.as_mut().context("相机被占用（来源未就绪）")?;
                let Some(frame) = s.grab()? else {
                    println!("[居中 {}/{}] 没取到帧", it + 1, max_iters);
                    return Ok(false);
                };
                let r = detect::detect_board(
                    &frame.gray,
                    frame.w as usize,
                    frame.h as usize,
                    &cfg.vision.target,
                )?;
                if let Some(why) = r.reject {
                    println!("[居中 {}/{}] 板检测失败：{why}", it + 1, max_iters);
                    return Ok(false);
                }
                let n = r.points.len() as f64;
                if n < 4.0 {
                    return Ok(false);
                }
                let cu = r.points.iter().map(|p| p.u).sum::<f64>() / n;
                let cv = r.points.iter().map(|p| p.v).sum::<f64>() / n;
                let (mut umin, mut umax) = (f64::MAX, f64::MIN);
                let (mut xmin, mut xmax) = (f64::MAX, f64::MIN);
                for p in r.points.iter() {
                    umin = umin.min(p.u);
                    umax = umax.max(p.u);
                    xmin = xmin.min(p.x_mm);
                    xmax = xmax.max(p.x_mm);
                }
                let span_mm = (xmax - xmin).abs().max(1.0);
                let span_px = (umax - umin).abs().max(1.0);
                (cu, cv, frame.w as f64, frame.h as f64, span_mm / span_px)
            };
            (
                cu - w / 2.0,
                cv - h / 2.0,
                mm_per_px,
                mm_per_px,
                None,
                0.0,
                na::Vector3::zeros(),
            )
        };

        println!(
            "[居中 {}/{}] 像素误差 ({eu:+.0},{ev:+.0})，尺度 {:.3}mm/px，姿态差 {ang:.2}°",
            it + 1,
            max_iters,
            scale_u
        );
        if eu.hypot(ev) <= tol_px && ang <= tol_deg {
            println!(
                "[居中] 已到位（{:.1}px，{:.2}°）",
                eu.hypot(ev),
                ang
            );
            return Ok(true);
        }

        // ---- 位移需求：在线估计"像素误差 → 基座平面位移"的 2×2 映射 ----
        // 手眼不可用（或与装夹不符）时，只按单位阵把像素误差换成位移，方向会整体偏掉
        // （实测绕光轴差 138°，越走越远）。这里用前两步的**实际位移**与**观测到的误差变化**
        // 解出映射，之后按它的逆走，方向由闭环自己纠正。
        // **先摆正、后对中**：姿态没到位时只转（带补偿），不主动平移——转动本身就会把板挪走，
        // 边转边平移只会互相打。
        let want_rot = ang > tol_deg;
        let e_now = na::Vector2::new(eu, ev);
        if let Some((p_prev, e_prev)) = last_step {
            let de = e_now - e_prev;
            if p_prev.norm() > 1e-6 && de.norm() > 1e-3 {
                hist.push((p_prev, de));
                if hist.len() >= 2 {
                    let (p0, e0) = hist[hist.len() - 2];
                    let (p1, e1) = hist[hist.len() - 1];
                    let pm = na::Matrix2::new(p0.x, p1.x, p0.y, p1.y);
                    if pm.determinant().abs() > 1e-3 {
                        let em = na::Matrix2::new(e0.x, e1.x, e0.y, e1.y);
                        if let Some(inv) = pm.try_inverse() {
                            if let Some(ji) = (em * inv).try_inverse() {
                                if ji.iter().all(|v| v.is_finite()) {
                                    jac_inv = Some(ji);
                                }
                            }
                        }
                    }
                }
            }
        }
        let probe_cap = step_cap_mm * 0.5;
        let p2 = if want_rot {
            na::Vector2::zeros()
        } else if let Some(ji) = jac_inv {
            -(ji * e_now)
        } else if let Some((p_prev, _)) = last_step {
            // 第二步必须与第一步**正交**：两步平行时 `det≈0`，2×2 映射永远解不出来，
            // 闭环就会一直按错方向的初值走（越走越远）。
            let base = na::Vector2::new(-p_prev.y, p_prev.x);
            let base = if base.norm() > 1e-6 {
                base.normalize()
            } else {
                na::Vector2::x()
            };
            base * probe_cap
        } else {
            // 第一步只是**小步试探**（最多半步长）：方向可能偏，但幅度小、离不远；
            // 第二步正交试探后就能解出映射，第三步起按映射走。
            let v = na::Vector2::new(eu * scale_u, ev * scale_v);
            let n = v.norm();
            if n > probe_cap {
                v * (probe_cap / n)
            } else {
                v
            }
        };
        let raw_mm = p2.norm();
        let step_mm = raw_mm.min(step_cap_mm);
        if moved_mm + step_mm > total_cap_mm {
            println!(
                "[居中] 还要移动 {step_mm:.1}mm（累计 {moved_mm:.1} / {total_cap_mm:.0}mm）——超出精修范围，请手工把板摆到画面中央附近后重来"
            );
            return Ok(false);
        }

        // ---- 当前法兰位姿；基座平面基按"光轴 ≈ 法兰 z"构造（绕光轴的 roll 不影响光轴方向）----
        let q = crate::execution::read_robot_state(robot)?;
        let fk = solver.solve_fk(&q)?;
        let t_b_f = iso_from_fk(&fk.translation.vector, fk.rotation);
        let z_b = (t_b_f.rotation * na::Vector3::z()).normalize();
        let mut x_b = na::Vector3::x() - z_b * na::Vector3::x().dot(&z_b);
        if x_b.norm() < 1e-6 {
            x_b = na::Vector3::y() - z_b * na::Vector3::y().dot(&z_b);
        }
        let x_b = x_b.normalize();
        let y_b = z_b.cross(&x_b);
        let used = if raw_mm > 1e-9 { step_mm / raw_mm } else { 0.0 };
        let d_b = (x_b * p2.x + y_b * p2.y) * used;
        let r_f_ci = na::UnitQuaternion::identity();

        // ---- 姿态修正（只在 PnP 档，只追倾斜）----
        let q_adj = match d_rot_ci {
            Some(dr) if want_rot => {
                // 共轭到法兰自身坐标系（`R_f_ci` 的列就是相机轴在法兰系里的方向）。
                let d_rot_f = r_f_ci * dr * r_f_ci.inverse();
                let mut axis = d_rot_f.scaled_axis();
                let cap = step_cap_deg.to_radians();
                if axis.norm() > cap {
                    axis *= cap / axis.norm();
                }
                na::UnitQuaternion::from_scaled_axis(axis)
            }
            _ => na::UnitQuaternion::identity(),
        };
        // 旋转补偿：转动 `q_adj` 会让板在画面里整体位移（实测转 5° 约 47px ≈ 20mm），
        // 加一个 `−ω×p` 的平移把它抵掉；否则刚对好的位置立刻被打偏。
        let omega = q_adj.scaled_axis();
        let comp = -(omega.cross(&pc));
        let d_b = d_b + (x_b * comp.x + y_b * comp.y);
        let step_deg = q_adj.angle().to_degrees();
        if moved_deg + step_deg > total_cap_deg {
            println!(
                "[居中] 还要转 {step_deg:.1}°（累计 {moved_deg:.1} / {total_cap_deg:.0}°）——超出精修范围，请手工把板摆正后重来"
            );
            return Ok(false);
        }
        moved_mm += step_mm;
        moved_deg += step_deg;
        println!(
            "[居中] 移动 {:.1}mm / {:.2}°（累计 {moved_mm:.1}mm / {moved_deg:.1}°）",
            d_b.norm(),
            step_deg
        );
        // `solve_ik` 的平移口径是**米**（与 `solve_fk` 同）；这里的位姿全是 mm，
        // 必须除 1000 再交出去——直接传 mm 会让求解器去够 700 多米外的点，回验报
        // "位置误差 68 万 mm"，居中每次都当失败跳过。
        // 姿态是**右乘**：`q_adj` 已经在法兰自身系里，右乘才表示"绕法兰自身轴转"；
        // 左乘会把它当成基座系旋转，方向差一层 `R_b_f` 共轭。
        let t_b_f_new_m = Iso::from_parts(
            na::Translation3::from((t_b_f.translation.vector + d_b) * 1e-3),
            t_b_f.rotation * q_adj,
        );
        let q_new = solver.solve_ik(&t_b_f_new_m, &q)?;
        crate::execution::wait_until_target_reached(robot, q_new, &cfg.execution)?;
        std::thread::sleep(Duration::from_millis(300));
        // 记下这一步的**实际**位移（mm，平面 2D）与观测误差，供下一步解映射。
        last_step = Some((p2 * used, e_now));
    }
    println!("[居中] 达到迭代上限仍未进容差（{tol_px:.0}px / {tol_deg:.1}°），按当前位置继续");
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 理想板姿态：绕相机 x 轴 180°（板 +X→+X、+Y→−Y、+Z→−Z）。
    ///
    /// **不要用 `from_matrix_eps(&diag(1,-1,-1))` 构造**：实测它收敛到第三列 (0,−0.597,0.802)
    /// 这种别的东西，后面所有倾斜角都会算错。
    fn r_ideal() -> na::Rotation3<f64> {
        na::Rotation3::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI)
    }

    fn tilt_of(r_cur: &na::Rotation3<f64>) -> f64 {
        let n_b = (r_cur * na::Vector3::z()).normalize();
        n_b.dot(&-na::Vector3::z()).clamp(-1.0, 1.0).acos().to_degrees()
    }

    /// 板正对相机、只绕光轴转了 137°：倾斜必须是 0（roll 不参与）。
    #[test]
    fn tilt_ignores_roll() {
        let r_cur = na::Rotation3::from_axis_angle(&na::Vector3::z_axis(), 137.0_f64.to_radians())
            * r_ideal();
        let ang = tilt_of(&r_cur);
        assert!(ang < 1e-6, "倾斜应为 0，实得 {ang}°");
    }

    /// 板面真的斜 7°：倾斜必须是 7°。
    #[test]
    fn tilt_reports_inclination() {
        let r_cur = na::Rotation3::from_axis_angle(&na::Vector3::x_axis(), 7.0_f64.to_radians())
            * r_ideal();
        let ang = tilt_of(&r_cur);
        assert!((6.9..7.1).contains(&ang), "倾斜应约 7°，实得 {ang}°");
    }
}
