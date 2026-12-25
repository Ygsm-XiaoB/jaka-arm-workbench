//! 落位：识别出来的像素 → 与新面求交 → 物方工作点（`PointRecord`）。
//!
//! 两个入口只差"输入是什么"：
//!
//! - [`refine_landed`]：收**粗识别结果**（`LandedObs`，已经带物方半径）——它是"两次定位"
//!   的第二遍，用刚建好的面把同一批像素重投影成精确 `(u,v)`；
//! - [`land_pixels`]：收**未投影的像素检出**（`FeatureObs`）——多视位流程用它，各视位只负责
//!   挖洞，工作点等融合出面之后再投。
//!
//! 共同链在 [`land_dets`]：射线与面求交（[`crate::vision::obs_session::project_to_surface`]）
//! → 针孔近似把像素半径换成物方半径 → 组 `PointRecord`。求交失败只计数、不报错——
//! 打不到面通常是"检出在面域之外"，那是识别问题不是故障。

use anyhow::Result;

use crate::kernel::surface::Surface;
use crate::kernel::work::PointRecord;
use crate::vision::Iso;

/// 两个 `land` 入口的共同链：像素 → 新面求交 → 物方半径 → `PointRecord`。
///
/// `pick` 从输入元素取 `(u_px, v_px, 像素半径, 兜底半径 mm, kind)`：
/// 粗识别结果两者都有像素半径与物方半径；像素域检出只有像素半径（兜底给 0）。
/// 返回 `(记录, 求交失败数)`。
fn land_dets<T>(
    cfg: &crate::config::AppConfig,
    items: &[T],
    pick: impl Fn(&T) -> (f64, f64, f64, f64, String),
    surface: &Surface,
    t_ci_p: &Iso,
    note: &str,
) -> (Vec<PointRecord>, usize) {
    let Some(intr) = cfg.vision.camera.intrinsics.as_ref() else {
        return (Vec::new(), 0);
    };
    // 光心在 `p` 系（mm）：`t_ci_p.translation` 是 `−Rᵀ·eye`，逆变换的平移才是光心。
    let cam_mm = t_ci_p.inverse().translation.vector;
    let mut out = Vec::new();
    let mut miss = 0usize;
    for (i, item) in items.iter().enumerate() {
        let (u_px, v_px, r_px, r_fallback, kind) = pick(item);
        let Some((u, v, p_p_m)) = crate::vision::obs_session::project_to_surface(
            u_px, v_px, intr, t_ci_p, surface, 0.0,
        ) else {
            // 丢弃原因：射线与面求交失败——打不到面（无交点），或交点落在面域之外。
            miss += 1;
            continue;
        };
        // 物方半径 ≈ 像素半径 / fx × 相机到该点的距离（针孔近似，与 3.3 同口径）
        let dist_mm = (p_p_m * 1000.0 - cam_mm).norm();
        let r_mm = if r_px > 0.0 {
            r_px / intr.fx * dist_mm
        } else {
            r_fallback
        };
        out.push(PointRecord {
            id: format!("f{}", i + 1),
            u_mm: u,
            v_mm: v,
            kind: kind.clone(),
            r_mm,
            source: format!("3.2:{kind}"),
            note: note.to_string(),
            ..Default::default()
        });
    }
    (out, miss)
}

/// 用**刚建好的面**把粗识别的像素重投影成精确 `(u,v)`。
///
/// 这是"两次定位"的第二遍：粗定位用 `2.4` 的**基准面**（只需要"大致在哪"），
/// 建完面以后同一批像素换新面再投一次，得到落在真实曲面上的 `(u,v)`。
/// 像素、视位都不变，所以不需要重新取帧。
pub(super) fn refine_landed(
    cfg: &crate::config::AppConfig,
    rough: &[crate::vision::obs_session::LandedObs],
    surface: &Surface,
    t_ci_p: &Iso,
) -> Result<Vec<PointRecord>> {
    let (out, _) = land_dets(
        cfg,
        rough,
        |o| (o.u_px, o.v_px, o.radius_px, o.radius_mm, o.kind.clone()),
        surface,
        t_ci_p,
        "3.2 建面时一并识别（新面精定位）",
    );
    Ok(out)
}

/// 用**像素域检出** + 指定面求交，生成工作点（`(u,v)` 是面坐标，mm）。
///
/// 与 [`refine_landed`] 同一个求交口径（`project_to_surface`），区别只在输入：
/// 这里收的是**未投影**的像素坐标，所以可以喂刚融合出来的新面。
/// 多视位流程就靠它——各视位的识别只负责挖洞，工作点等融合出面之后再投，
/// 投的时候用的就是新面，不会再出现"按旧面投影、成片落在域外"。
pub(crate) fn land_pixels(
    cfg: &crate::config::AppConfig,
    dets: &[crate::vision::feature_detect::FeatureObs],
    surface: &Surface,
    t_ci_p: &Iso,
) -> Vec<PointRecord> {
    let (out, miss) = land_dets(
        cfg,
        dets,
        |o| (o.u_px, o.v_px, o.radius_px.unwrap_or(0.0), 0.0, o.kind.clone()),
        surface,
        t_ci_p,
        "3.2 融合建面后按新面重投影",
    );
    if miss > 0 {
        println!(
            "[多视位] land_pixels：丢弃 {miss}/{} 个检出——射线打不到融合面（无交点，或交点落在面域外）",
            dets.len()
        );
    }
    out
}
