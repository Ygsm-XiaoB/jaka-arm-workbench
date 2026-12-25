//! 跨批面内校准：把一批点搬到"建面时的基准面 `p` 系"。
//!
//! # 四级优先级（每一级命中就停）
//!
//! | 级 | 依据 | 修什么 |
//! |---|---|---|
//! | ② 基准孔锚 | `anchors[]` 真值表 | 面内 3 参数，门限比普通重叠更严（锚错了整批都偏） |
//! | ③ 历史批重叠 | `surface.batches` 里最近一批有孔的样本 | 面内 3 参数（鲁棒配准，能捞毫米级错位） |
//! | ④ `G(T)` 外推 | `surface.calib`（≥6 参数且 `usable`） | 面内 + 倾斜，但**只在边界内**才用 |
//! | ⑤ 锚批 | 以上都没有 | 不改，只告警——本批成为整条链的基准 |
//!
//! # 板不在这里处理（`file.board_abs`）
//!
//! **板在视野内**时，只有 `board_abs`（板的精确绝对位姿）**已知**才用它当绝对锚——
//! 用"板观测 + 绝对位姿"直接锁定相机位姿，这一步在 [`crate::vision::obs_session`]
//! 的反投影**之前**完成（改了 `T_b_c`，`(u,v)` 自然落在 `t_b_p` 系且面是对的）。
//! 它与 `anchors` 同功能、同判据（看字段有没有人填），但锚的是**面位姿**（6 自由度）。
//!
//! `board_abs` 未知时**不做任何操作**。原先的"板在场就搬 `Δ⁻¹`"已删除：
//! `(u,v)` 恒在 `t_b_p` 系，搬点会让它脱离该系；实测（EXP-52 搬点 / EXP-53 换系）
//! 噪声档 0 → 4.7mm、漂移档也不降反升，纯负收益。真发现面偏了只能重建面（`3.2`）。
//!
//! # 口径（别弄反）
//!
//! **输入必须是基准面 `p` 系的 `(u,v)`**。曲面工作面的点位可能落在 **patch 局部**坐标里，
//! 不能直接喂进来：调用方先判"**每一片**的 `frame` 都 = `t_b_p`"（单平面、点云、STL、
//! 分块 Bézier 全部满足；只有 CAD NURBS 显式给了别的 `frame` 才不满足），
//! 否则跳过校准并告警——按错的坐标系搬点比不搬更糟。
//!
//! 倾斜只信平面通道（板重解 / `2.5` 视位样本），孔通道只解面内 3 参数：倾斜对孔坐标的
//! 灵敏度只有 `D·δθ·tanφ`，噪声下不可信。
//!
//! # 与旧圆孔链路的关系
//!
//! 这份实现就是旧 `vision::hole::run_detect` 里那段内联校准，抽出来给 `3.3`（`obs_session`）用。
//! 那段内联代码已随圆孔链路一起删除（`3.2` 现在只建面），`hole.rs` 只留下板区判据与
//! `observations[]` 合并两件小工具。

use nalgebra as na;

use crate::config::AppConfig;
use crate::kernel::work::ProcessFile;
use crate::public::geom::pose7_to_iso;
use crate::vision::Iso;
use crate::vision::stitch;

/// 一个面内点：校准只动 `u`/`v`，半径只用于"是不是同一个孔"的配对判据。
#[derive(Debug, Clone, Copy)]
pub struct UvR {
    pub u_mm: f64,
    pub v_mm: f64,
    pub r_mm: f64,
}

/// 一次校准需要的上下文。
///
/// 所有位姿都是 **mm 口径**：`t_b_p` 是建面时的基准面，`t_b_f_now` 是**本批**的。
///
/// **没有 `board_now`**：板不再是"在校准阶段搬点"的一级。
/// 已知板绝对位姿（`file.board_abs`）时，锚在反投影阶段就生效了（见模块头）。
pub struct Ctx<'a> {
    pub cfg: &'a AppConfig,
    pub file: &'a ProcessFile,
    /// 建面时的基准面 `p → b`（校准的"基准"）
    pub t_b_p: &'a Iso,
    /// 本批的法兰位姿（`G(T)` 外推要用）。
    /// **`None` = 没有法兰位姿**（手外相机 / 手眼未标定）：`G(T)` 那一级自动跳过，
    /// 其余各级不受影响——相机不装在法兰上时 `G(T)` 本来也不适用。
    pub t_b_f_now: Option<&'a Iso>,
}

/// 跑四**级**链，就地修正 `pts`，返回**是否真的校准过**（`false` = 本批成了锚批）。
pub(crate) fn calibrate(ctx: &Ctx, pts: &mut [UvR]) -> bool {
    if pts.is_empty() {
        return false;
    }
    let sc = &ctx.cfg.vision.stitch;

    // ① 板绝对锚不在这里：它要求 `file.board_abs` 已知，且必须在**反投影之前**
    //    用板观测锁定相机位姿（见 `obs_session::run_detect` 与模块头）。
    //    `board_abs` 未知时板在场也不做任何操作。

    // ② 基准孔锚：锚表非空时用真值定绝对，门限比普通重叠更严。
    if let Some(fit) = anchor_fit(ctx.cfg, &ctx.file.anchors, pts) {
        for p in pts.iter_mut() {
            let (u, v) = stitch::apply(&fit, p.u_mm, p.v_mm);
            p.u_mm = u;
            p.v_mm = v;
        }
        println!(
            "[校准] 基准孔锚：{} 孔，θ={:.3}°，平移({:.2},{:.2})mm，留一 {:.3}mm",
            fit.matched,
            fit.theta_rad.to_degrees(),
            fit.tx,
            fit.ty,
            fit.lomo_mm
        );
        return true;
    }

    // ③ 历史批重叠（孔通道，只校面内）。用**鲁棒配准**而不是硬阈值最近邻——
    // 无板无锚的批次之间系统性错位会到毫米级（现场实测 5.42mm），硬阈值一个也配不上。
    if let Some(surface) = ctx.file.plane.as_ref() {
        let src_uv: Vec<(f64, f64)> = pts.iter().map(|p| (p.u_mm, p.v_mm)).collect();
        let src_r: Vec<f64> = pts.iter().map(|p| p.r_mm).collect();
        let mut overlap_done = false;
        if let Some(hist) = surface.batches.iter().rev().find(|b| !b.holes.is_empty()) {
            let dst_uv: Vec<(f64, f64)> = hist.holes.iter().map(|g| (g.u_mm, g.v_mm)).collect();
            let dst_r: Vec<f64> = hist.holes.iter().map(|g| g.r_mm).collect();
            if let Some(of) = stitch::fit_overlap(
                &src_uv,
                &dst_uv,
                &src_r,
                &dst_r,
                stitch::OVERLAP_SEARCH_MM,
                sc.radius_tol_ratio,
                sc.min_overlap,
            ) {
                for p in pts.iter_mut() {
                    let (u, v) = stitch::apply(&of.fit, p.u_mm, p.v_mm);
                    p.u_mm = u;
                    p.v_mm = v;
                }
                overlap_done = true;
                println!(
                    "[校准] 孔通道：重叠 {} 孔（粗平移 {:.2}mm → 精配准 θ={:.3}°、平移 ({:.2}, {:.2})mm），rms {:.3}mm、最大 {:.3}mm、留一 {:.3}mm",
                    of.matched,
                    of.coarse_mm,
                    of.fit.theta_rad.to_degrees(),
                    of.fit.tx,
                    of.fit.ty,
                    of.rms_mm,
                    of.max_mm,
                    of.fit.lomo_mm
                );
                if of.fit.lomo_mm > sc.warn_mm {
                    println!(
                        "[校准] 警告：留一残差 {:.3}mm 超过报警线 {:.2}mm——配对可能有错（斜视/反光会让半径与位置一起偏），建议换回同一视位重拍",
                        of.fit.lomo_mm, sc.warn_mm
                    );
                } else if of.fit.lomo_mm > sc.ok_mm {
                    println!(
                        "[校准] 提示：留一残差 {:.3}mm 在放行线 {:.2} 与报警线 {:.2} 之间，可用但建议复测",
                        of.fit.lomo_mm, sc.ok_mm, sc.warn_mm
                    );
                }
            }
        }
        if overlap_done {
            return true;
        }
        if !surface.batches.is_empty() {
            println!(
                "[校准] 重叠孔匹配失败（本批 {} 孔、搜索窗 {:.1}mm、需 ≥{} 对），本批不做重叠校准",
                src_uv.len(),
                stitch::OVERLAP_SEARCH_MM,
                sc.min_overlap
            );
        }
        // 平面通道报一次：最近一个视位样本相对基准差多少，倾斜以它为准。
        if let (Some(fk0), Some(last)) = (surface.t_b_f.as_ref(), surface.batches.last()) {
            if let (Ok(base), Ok(bi)) = (pose7_to_iso(fk0), pose7_to_iso(&last.t_b_f)) {
                let d = stitch::delta_between(&base, &bi);
                let (dm, dd) = stitch::describe(&d);
                println!(
                    "[校准] 平面通道（最近样本）：相对基准平移 {dm:.2}mm、旋转 {dd:.3}°；倾斜/approach 以它为准"
                );
            }
        }
    }

    // ④ G(T) 外推：只有 ≥6 参数且 `usable` 才允许；超出外推边界就只提示、不修。
    if let Some(surface) = ctx.file.plane.as_ref() {
        // 三个都齐才做 `G(T)`：缺法兰位姿（手外相机）就跳过这一级
        if let (Some(calib), Some(fk0), Some(f_now)) =
            (surface.calib.as_ref(), surface.t_b_f, ctx.t_b_f_now)
        {
            if calib.usable && calib.mode >= 6 {
                if let Ok(base_fk) = pose7_to_iso(&fk0) {
                    let q = na::UnitQuaternion::from_scaled_axis(na::Vector3::new(
                        calib.rot_deg[0].to_radians(),
                        calib.rot_deg[1].to_radians(),
                        calib.rot_deg[2].to_radians(),
                    ));
                    let t = na::Vector3::new(
                        calib.trans_mm[0],
                        calib.trans_mm[1],
                        calib.trans_mm[2],
                    );
                    let c_iso = Iso::from_parts(na::Translation3::from(t), q);
                    let g_now = *f_now * c_iso * f_now.inverse();
                    let g_f0 = base_fk * c_iso * base_fk.inverse();
                    let d = g_now * g_f0.inverse();
                    let (dm, dd) = stitch::describe(&d);
                    if dm <= sc.extrap_max_mm && dd <= sc.extrap_max_deg {
                        apply_delta_inv(pts, &d);
                        println!(
                            "[校准] G(T) 外推（{} 参数）：本批相对基准 {dm:.2}mm / {dd:.3}°（在边界内，已修正）",
                            calib.mode
                        );
                        return true;
                    } else {
                        println!(
                            "[校准] G(T) 只能提示：预测偏差 {dm:.2}mm / {dd:.3}° 超出外推边界（≤{:.0}mm / ≤{:.0}°），不参与修正",
                            sc.extrap_max_mm, sc.extrap_max_deg
                        );
                    }
                }
            }
        }
    }

    // ⑤ 锚批：所有参照都没有时，本批就是整条链的基准。
    println!("[校准] 本批为**锚批**：无板、无基准孔、无历史孔、G(T) 不可用——整条链的基准就是它。");
    println!("[校准] 若当前视位 ≠ 建系视位，跨视位偏差（几毫米级）会被固化，后续批次无法发现。");
    false
}

/// 把一批点按 `Δ⁻¹` 搬回基准系：`p_new = Δ⁻¹ · (u, v, 0)` 的前两维。
///
/// 用 3D 刚体变换（而不是面内 2D）的好处是**倾斜分量也参与**：倾斜会让点离开 `z = 0`，
/// 再投影回平面时自然带上"倾斜引起的面内位移"——这正是孔通道单独做不到的那一维。
fn apply_delta_inv(pts: &mut [UvR], delta: &Iso) {
    let inv = delta.inverse();
    for p in pts.iter_mut() {
        let q = inv.transform_point(&na::Point3::new(p.u_mm, p.v_mm, 0.0));
        p.u_mm = q.x;
        p.v_mm = q.y;
    }
}

/// 用基准孔真值表做面内锚定：`src` 是本批点、`dst` 是锚表真值。
///
/// 门限比普通重叠更严（`anchor_tol_mm` / `anchor_radius_ratio`）：锚错了整批都偏。
/// 锚表为空、或匹配数不足时返回 `None`，由调用方继续降级。
fn anchor_fit(
    cfg: &AppConfig,
    anchors: &[crate::kernel::work::AnchorHole],
    pts: &[UvR],
) -> Option<stitch::PlanarFit> {
    if anchors.is_empty() {
        return None;
    }
    let sc = &cfg.vision.stitch;
    let mut src: Vec<(f64, f64)> = Vec::new();
    let mut dst: Vec<(f64, f64)> = Vec::new();
    for p in pts.iter() {
        let mut best = None;
        let mut best_d = f64::INFINITY;
        for a in anchors.iter() {
            let d = ((a.u_mm - p.u_mm).powi(2) + (a.v_mm - p.v_mm).powi(2)).sqrt();
            if d > sc.anchor_tol_mm {
                continue;
            }
            if a.r_mm > 1e-6 && (p.r_mm - a.r_mm).abs() / a.r_mm > sc.anchor_radius_ratio {
                continue;
            }
            if d < best_d {
                best_d = d;
                best = Some(a);
            }
        }
        if let Some(a) = best {
            src.push((p.u_mm, p.v_mm));
            dst.push((a.u_mm, a.v_mm));
        }
    }
    if src.len() < sc.min_overlap {
        return None;
    }
    stitch::fit_planar(&src, &dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts() -> Vec<UvR> {
        vec![
            UvR { u_mm: 0.0, v_mm: 0.0, r_mm: 2.0 },
            UvR { u_mm: 20.0, v_mm: 0.0, r_mm: 2.0 },
            UvR { u_mm: 20.0, v_mm: 20.0, r_mm: 2.0 },
        ]
    }

    /// `Δ⁻¹` 命中纯平移时，点整体反向平移。
    #[test]
    fn delta_inv_moves_points_back() {
        let mut p = pts();
        let d = Iso::from_parts(
            na::Translation3::new(5.0, -3.0, 0.0),
            na::UnitQuaternion::identity(),
        );
        apply_delta_inv(&mut p, &d);
        assert!((p[0].u_mm + 5.0).abs() < 1e-9);
        assert!((p[0].v_mm - 3.0).abs() < 1e-9);
        assert!((p[1].u_mm - 15.0).abs() < 1e-9);
    }

    /// 锚表为空时直接降级（返回 None），不 panic。
    #[test]
    fn anchor_fit_without_anchors_is_none() {
        let cfg = AppConfig::default();
        assert!(anchor_fit(&cfg, &[], &pts()).is_none());
    }
}
