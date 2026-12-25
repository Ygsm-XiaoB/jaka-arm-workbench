//! 面拟合：单片二次面（平面/柱/球/锥）→ 降级决策 → 双模型竞争。
//!
//! ## 这一层在做什么
//!
//! 输入是一批 `b` 系点（米），输出一个 [`Surface`]。核心是"先试最简的，不行才降级"：
//!
//! 1. **单片二次隐式面**（[`fit_depth_chain`] 里 `fit_patch`）：闭式解 + GN 精修，参数少、
//!    逐位可验。10 个参数，3 点就能定；
//! 2. 描述不了（残差超限 / 留出集不过）→ **全局 NURBS**（[`super::nurbs`]）；
//! 3. 深度来源再走**双模型竞争**（[`depth_fit_compete`]）：二次面与稳健 NURBS 在同一批点上
//!    评分选优，只在"较差模型的残差呈视差层块"时才交叉剔点。
//!
//! ## 三道门
//!
//! 二次面要被接受，得同时过：全场 rms ≤0.5mm、离群率 ≤5%、两折留出集各 ≤0.5mm
//! （[`quadric_holdout_ok`]）。只报一个数会被"主体紧、全场偏"的面骗过。
//!
//! ## 进程级状态的串行化
//!
//! [`crate::vision::fit_tuning`] 的四个量是进程级 `static`，没有随配置走的参数通道。
//! [`planarity_lambda_guard`] 会临时改写 λ，所以"读 λ → 改 → 拟合 → 恢复"整段必须由
//! [`LAMBDA_LOCK`] 圈住——UI 拟合、单视位、多视位三条调用都会经过 [`fit_depth_chain`]，
//! 天然被同一把锁串行化。

use anyhow::{Result, ensure};
use nalgebra as na;

use crate::kernel::surface::{Surface, SurfPatch, fit_patch};

use super::nurbs::{
    from_global_nurbs, from_global_nurbs_robust, nurbs_residuals, pick_ctrl_mm,
};
use super::stat::cmp_f64;
use super::{MAX_FIT_POINTS, MIN_KEEP_FRAC, new_surface_id};

/// 单片平面：`2.4` 建完基准面后调用，`z_mm` 是工作面相对基准面的高度（工件在基准面下方时为负）。
///
/// 这条路径覆盖"平板工件"：面模型就是一张平面，`(u,v)` 与基准面坐标逐位一致。
pub(crate) fn from_plane(t_b_p: [f64; 7], plane_id: &str, z_mm: f64) -> Surface {
    let mut s = Surface::plane(t_b_p, z_mm, &new_surface_id(), plane_id);
    s.basis = "plane".to_string();
    // 平板工件没有"多帧重解"的概念：`frames` 描述的是建面时重解的帧数，这里写 0
    s.stats.frames = 0;
    s
}

/// 点云**平面度**（mm）：到最佳拟合平面的 RMS = 协方差矩阵最小特征值的平方根。
///
/// 平面件（纸盒）≈0.5mm 量级，泡沫块 ≈1~2mm，马鞍面（38mm 跨度）几十毫米。
/// 用于"平面件自动降 λ"（`planar_planarity_mm`）——曲率惩罚会把平件上真实存在的
/// 微小起伏当成"不该有的曲率"磨平（纸盒 λ=3 的 body 0.727mm vs λ=0 的 0.598mm）。
fn planarity_rms_mm(pts: &[na::Vector3<f64>]) -> f64 {
    if pts.len() < 16 {
        return f64::INFINITY;
    }
    let n = pts.len() as f64;
    let mean = pts.iter().fold(na::Vector3::zeros(), |a, p| a + p) / n;
    let mut c = na::Matrix3::zeros();
    for p in pts {
        let d = p - mean;
        c += d * d.transpose();
    }
    c /= n;
    let ev = c.symmetric_eigenvalues();
    let lam_min = ev[0].min(ev[1]).min(ev[2]);
    (lam_min.max(0.0)).sqrt() * 1000.0
}

/// 临时覆盖曲率惩罚的 RAII guard：离开作用域（含 `?` 提前返回）时恢复全局 static。
struct LambdaGuard {
    prev: f64,
}

impl Drop for LambdaGuard {
    fn drop(&mut self) {
        super::set_nurbs_curv_lambda(self.prev);
    }
}

/// 串行化"读 λ → 按需临时改写 → 拟合 → 恢复 λ"的整段（见 [`fit_depth_chain`]）。
///
/// [`crate::vision::fit_tuning`] 里的四个量是进程级状态，没有"随配置走"的参数通道，
/// 所以只能用一把锁把这段临界区圈起来：UI 拟合、单视位、多视位三条调用都会经过
/// [`fit_depth_chain`]，因此天然被这一把锁串行化。
///
/// 中毒（`PoisonError`）时取回内部值继续跑：λ 只是一个拟合参数，前一个线程 panic 不应该把
/// 后续所有建面都变成 panic。
static LAMBDA_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// 平面件自动降 λ；判定成立时设置 `planar_curv_k` 并返回 guard，作用域结束（含 `?` 提前
/// 返回）时由 guard 恢复原来的 λ。
///
/// 曲率惩罚会磨掉近平面件上真实存在的微小起伏（纸盒实测 body 0.598→0.727mm），所以按
/// 点云平面度判：低于 `planar_planarity_mm` 就临时改用更弱的 `planar_curv_k`。
fn planarity_lambda_guard(pts: &[na::Vector3<f64>]) -> Option<LambdaGuard> {
    let d = crate::config::config().vision.camera.depth.clone();
    let p = planarity_rms_mm(pts);
    let prev = crate::vision::fit_tuning::curv_k();
    if d.planar_planarity_mm > 0.0
        && p.is_finite()
        && p < d.planar_planarity_mm
        && (prev - d.planar_curv_k).abs() > 1e-9
    {
        println!(
            "[面] 平面件判定（点云平面度 {:.2}mm < {:.2}mm）：λ {:.1} → {:.1}",
            p, d.planar_planarity_mm, prev, d.planar_curv_k
        );
        super::set_nurbs_curv_lambda(d.planar_curv_k);
        Some(LambdaGuard { prev })
    } else {
        None
    }
}

/// 用一批**基座系（`b`）点**（米）拟合单片，产出完整 [`Surface`]。
///
/// 参数名沿用历史的 `points_w_m`，但入参是 `b` 系点：`fit_patch` 用 `t_b_p` 把它搬进 `p` 系，
/// 所以调用方直接传 `t_b_ci` 反投影出来的点即可，不需要自己换系。
///
/// `source` 写进 `FitStat`：`probe`（示教/探针）/ `cad`（STL）/ `depth`（点云）。
///
/// **不在这里挖洞**：洞由上游（`depth_cloud_from_camera` 的 RGB 特征掩膜）在**像素域**挖好，
/// 到这一步点云已经是"干净的面"。拿**旧面的障碍**在这里挖洞是错的——
/// `3.2` 建的是新工作面，旧 `(u,v)` 描述的不是当前这张面（换件后更不代表螺钉位置）。
///
/// **深度来源先过一道迭代剔除**（[`reject_residual_outliers`]）：这是整条链上**唯一**
/// 按残差剔点的地方。`probe`/`cad` 的点本身可信（示教点是人给的、STL 是模型），
/// 只有相机深度会带着成片的反光飞点进来。
///
/// 实际拟合链在 [`fit_depth_chain`] 里，与 [`from_points_weighted`] 共用同一份。
pub fn from_points(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
) -> Result<Surface> {
    // 3 点是**单片二次面**（10 个参数、闭式解）的下限。二次面描述不了而必须降级到全局
    // NURBS 时要求 16 点（4×4 控制网，见 `from_global_nurbs`），所以只给 3~7 点时能建面、
    // 但降级一定失败——把话写在报错里，免得现场按"3 点够"的预期用。
    ensure!(
        points_w_m.len() >= 3,
        "拟合工作面至少要 3 点可拟合二次面（给了 {}）；若二次面描述不了要降级到全局 NURBS，\
         需要至少 16 点（见 from_global_nurbs）。示教一般给 8~12 点，或导入点云/STL",
        points_w_m.len()
    );
    // 控制点间距按点云点数选一次；默认配置是固定 20mm（`fit_tuning::FitTuning::ctrl_mm`），与抽稀无关
    let ctrl_mm = pick_ctrl_mm(points_w_m);
    fit_depth_chain(points_w_m, None, t_b_p, plane_id, model_id, source, ctrl_mm)
}

/// 带逐点质量的深度点云拟合：`weights` 与 `points_w_m` 同序，通常取 `1/(σ̂²+0.25)` 并归一到均值 1。
///
/// 与 [`from_points`] 走**同一条** [`fit_depth_chain`]——抽稀、残差剔除、三道接受门与降级决策
/// 都只有一份，区别只是降级到 NURBS 时把 σ̂ 逆方差权重一起带上（`from_global_nurbs` 的
/// `weights` 接口，剔点后子集权重同步保留）。
///
/// 权重缺失、长度不匹配或 `source != "depth"` 时回退 [`from_points`]。
pub(crate) fn from_points_weighted(
    points_w_m: &[na::Vector3<f64>],
    weights: Option<&[f64]>,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
) -> Result<Surface> {
    let Some(w) = weights else {
        return from_points(points_w_m, t_b_p, plane_id, model_id, source);
    };
    if w.len() != points_w_m.len() || source != "depth" || !w.iter().all(|x| x.is_finite() && *x > 0.0) {
        return from_points(points_w_m, t_b_p, plane_id, model_id, source);
    }
    ensure!(points_w_m.len() >= 3, "拟合工作面至少要 3 个点（给了 {}）", points_w_m.len());
    let ctrl_mm = pick_ctrl_mm(points_w_m);
    fit_depth_chain(points_w_m, Some(w), t_b_p, plane_id, model_id, source, ctrl_mm)
}

/// 按 [`thin`] 的步长同时抽稀点与（可选）同序权重，返回的点与权重严格逐点对齐。
fn thin_with_weights(
    points: &[na::Vector3<f64>],
    weights: Option<&[f64]>,
    max: usize,
) -> (Vec<na::Vector3<f64>>, Option<Vec<f64>>) {
    if points.len() <= max {
        return (points.to_vec(), weights.map(|w| w.to_vec()));
    }
    let step = points.len() as f64 / max as f64;
    let idx: Vec<usize> = (0..max).map(|i| ((i as f64) * step) as usize).collect();
    let pts: Vec<na::Vector3<f64>> = idx.iter().map(|&i| points[i]).collect();
    let w: Option<Vec<f64>> = weights.map(|w| idx.iter().map(|&i| w[i]).collect());
    (pts, w)
}

/// 两个拟合入口的共同链：**抽稀 → trace 埋点 → 拟合 → 接受门 → 降级决策 → 收尾埋点**。
///
/// 只有这一处的原因：两个入口曾各抄一份，结果单视位生产路径（恒走加权入口）丢掉了
/// 平面件降 λ、残差剔除与二次面留出集检验三道门。现在三道门都在这里：
///
/// 1. 平面件降 λ：`planarity_lambda_guard`（按点云平面度临时改用 `planar_curv_k`）；
/// 2. 残差剔除：`reject_residual_outliers`（仅 `source == "depth"`，权重按同一批下标同步裁）；
/// 3. 二次面留出集检验：`quadric_holdout_ok`（两折，留出集全场 rms 均 ≤0.5mm）。
///
/// `w` 给了就按含权路径降级（σ̂ 逆方差权重）；否则 depth 走双模型竞争、非 depth 走普通 NURBS。
///
/// **本函数内部不得再调用 [`from_points`] / [`from_points_weighted`]**：它会取 [`LAMBDA_LOCK`]，
/// 同线程重入 `std::sync::Mutex` 会直接死锁。需要复用拟合链时把代码搬进来，不要回头调入口。
fn fit_depth_chain(
    pts_in: &[na::Vector3<f64>],
    w_in: Option<&[f64]>,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
    ctrl_mm: f64,
) -> Result<Surface> {
    // 曲率惩罚（λ / 自适应上限）是进程级 `static`，`planarity_lambda_guard` 会在拟合期间
    // 临时改写它。两个线程同时拟合时，A 的"降 λ"会被 B 恢复成全局值、B 又会用着 A 的降 λ，
    // 所以"改 λ → 拟合 → 恢复"整段必须串行。guard 也在本函数作用域内，离开即恢复原值，
    // 随后才释放锁——这正是我们要的原子区间。
    //
    // 入口（`depth_cloud_from_frames`）只按配置写一次值、不加锁：写的是配置值，各线程相同，
    // 从"入口写值"到"这里拿到锁"之间那个窗口即使被别的线程覆盖，覆盖进去的也是同一份配置值。
    let _lock = LAMBDA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 平面件自动降 λ：guard 必须活到拟合结束（含降级与竞争），所以绑在这里
    let _lambda_guard = planarity_lambda_guard(pts_in);
    let (mut pts, mut w) = thin_with_weights(pts_in, w_in, MAX_FIT_POINTS);
    // 深度的不可信点占比能到 30~57%，不剔的话全量最小二乘会被它们拉歪：报告口径下
    // 全场 rms 5.03mm / 主体 1.54mm，差 3 倍多。
    if source == "depth" {
        let (kept, keep_idx) = reject_residual_outliers(&pts, t_b_p);
        // 剔点后权重按**同一批下标**裁一遍：`from_global_nurbs` 要求权重与点逐点对齐
        w = w.map(|w| keep_idx.iter().map(|&i| w[i]).collect());
        pts = kept;
    }
    // 拟合用点（抽稀 + 残差剔除后）落盘，单位米、b 系
    {
        let v: Vec<[f64; 3]> = pts.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_14_fit_thin", &v);
    }
    // 13（二次面）/17（双模型竞争）所依据的点云：进入拟合的这份抽稀后点云
    {
        crate::trace::stage_json(
            "step_13_views_fuse",
            serde_json::json!({"skipped": true, "note": "单视位拟合：没有多视位点云融合（多视位流程由 finish 覆盖本文件）"}),
        );
        let v: Vec<[f64; 3]> = pts.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_13_quadric", &v);
        crate::trace::stage_cloud("step_17_compete", &v);
    }
    // 先试单片二次面（平面/柱/球/锥：闭式、逐位可验、参数少）；描述不了就降级为
    // **全局 NURBS**（存 NURBS、算 Bézier），与 `from_stl` 同一条策略。
    let downgrade = |quad: Option<crate::kernel::surface::Fitted>,
                     pts: &[na::Vector3<f64>]|
     -> Result<Surface> {
        if let Some(w) = w.as_deref() {
            return from_global_nurbs_robust(pts, t_b_p, plane_id, model_id, ctrl_mm, source, Some(w));
        }
        if source == "depth" {
            return depth_fit_compete(quad, pts, t_b_p, plane_id, model_id, ctrl_mm, source);
        }
        from_global_nurbs(pts, t_b_p, plane_id, model_id, ctrl_mm, source, None)
    };
    let fit_res = match fit_patch(&pts, t_b_p, source) {
        // 二次隐式接受门：全场 RMS ≤0.5mm，且离群率 ≤5%（防止少数大残差被 RMS 稀释后误走二次面），
        // 并通过两折留出集检验：训练/评估各半，留出点全场 rms 均 ≤0.5mm 才接受。
        Ok(fitted) if fitted.fit.rms_mm <= 0.5
            && fitted.fit.outlier_frac <= 0.05
            && quadric_holdout_ok(&pts, t_b_p, source) =>
        {
            crate::trace::stage_json(
                "step_13_quadric",
                serde_json::json!({"n_points": pts.len(), "rms_mm": fitted.fit.rms_mm, "outlier_frac": fitted.fit.outlier_frac, "note": "单片二次面（接受门通过）"}),
            );
            crate::trace::stage_json(
                "step_17_compete",
                serde_json::json!({"skipped": true, "note": "二次面接受门通过，未进入双模型竞争"}),
            );
            // 最终面（二次面）：用全部拟合点（thin 后），写 20_final 的点云
            {
                let v: Vec<[f64; 3]> = pts.iter().map(|p| [p.x, p.y, p.z]).collect();
                crate::trace::stage_cloud("step_18_fused", &v);
            }
            Ok(build_quadric(fitted, &pts, t_b_p, plane_id, model_id, source))
        }
        Ok(fitted) => {
            crate::trace::stage_json(
                "step_13_quadric",
                serde_json::json!({"n_points": pts.len(), "rms_mm": fitted.fit.rms_mm, "outlier_frac": fitted.fit.outlier_frac, "note": "单片二次面超限（门限 0.5mm）→ 降级全局 NURBS"}),
            );
            println!(
                "[面] 单片二次面残差 {:.2}mm 超限（门限 0.5mm）→ 降级为**全局 NURBS**（一次拟合、C² 连续）",
                fitted.fit.rms_mm
            );
            // 上面的 `reject_residual_outliers` 在二次面不可信时是主动跳过的，那种场合
            // 真正的剔点发生在降级之后（依据是 NURBS 面，见 `from_global_nurbs_robust` 的函数头）
            downgrade(Some(fitted), pts.as_slice())
        }
        Err(e) => {
            crate::trace::stage_json(
                "step_13_quadric",
                serde_json::json!({"ok": false, "error": format!("{e:#}"), "note": "二次面拟合不成立 → 降级全局 NURBS"}),
            );
            println!("[面] 二次面拟合不成立（{e}）→ 降级为**全局 NURBS**（一次拟合、C² 连续）");
            downgrade(None, pts.as_slice())
        }
    };
    // 13-18 阶段：从拟合入口的角度记录（14-16 的逐点残差/精炼统计在
    // `from_global_nurbs*` 内，这里只记阶段完成与最终面统计）
    if source == "depth" {
        let note = if w.is_some() {
            "加权稳健 NURBS（σ̂ 逆方差权重），未做双模型竞争"
        } else {
            "双模型竞争（depth_fit_compete）完成"
        };
        crate::trace::stage_json(
            "step_17_compete",
            serde_json::json!({"n_points": pts.len(), "note": note}),
        );
    } else {
        crate::trace::stage_json(
            "step_14_nurbs_init",
            serde_json::json!({"n_points": pts.len(), "note": "全局 NURBS 初拟（from_global_nurbs）"}),
        );
        crate::trace::stage_json(
            "step_15_residual",
            serde_json::json!({"skipped": true, "note": "残差剔除在 from_global_nurbs_robust 内（非 depth 路径未走）"}),
        );
        crate::trace::stage_json(
            "step_16_refine",
            serde_json::json!({"skipped": true, "note": "精炼在 from_global_nurbs_robust 内（非 depth 路径未走）"}),
        );
    }
    if let Ok(s) = &fit_res {
        crate::trace::stage_json(
            "step_18_fused",
            serde_json::json!({"n_points": pts.len(), "model_id": s.model_id, "note": "最终面（融合完成），rms 见打印的 [面] 行"}),
        );
    }
    fit_res
}

/// 点云到二次隐式面的逐点残差（mm，与 pts 同序）。
/// Tukey 双权迭代稳健二次面：每轮用当前面残差的 MAD 定尺度，权重双权平方
/// w=(1−(e/(4.685·σ))²)²（|e|≤4.685σ），这里以“只保留 w>0 内点再重拟合”的硬内点近似实现，
/// 最多 4 轮；内点须 ≥12 且 ≥45% 原始点，否则停止并返回当前面。不改变非 depth 路径。
fn fit_quadric_tukey(
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    source: &str,
) -> Option<crate::kernel::surface::Fitted> {
    if pts.len() < 12 {
        return fit_patch(pts, t_b_p, source).ok();
    }
    let mut cur: Vec<na::Vector3<f64>> = pts.to_vec();
    let mut fit = fit_patch(&cur, t_b_p, source).ok()?;
    for _ in 0..4 {
        let res = quadric_residuals_mm(&fit, &cur, t_b_p)?;
        let mut abs: Vec<f64> = res.iter().map(|e| e.abs()).collect();
        abs.sort_by(cmp_f64);
        let med = abs[abs.len() / 2];
        let sigma = (1.4826 * med).max(1e-4);
        let c = 4.685 * sigma;
        let keep_idx: Vec<usize> = res.iter().enumerate().filter(|(_, e)| e.abs() <= c).map(|(i, _)| i).collect();
        if keep_idx.len() < 12 || (keep_idx.len() as f64) < 0.45 * (cur.len() as f64) || keep_idx.len() == cur.len() {
            break;
        }
        let next: Vec<na::Vector3<f64>> = keep_idx.iter().map(|&i| cur[i]).collect();
        let Ok(nf) = fit_patch(&next, t_b_p, source) else { break };
        cur = next;
        fit = nf;
    }
    Some(fit)
}

/// 两折留出集验证：偶/奇索引各作为训练折，另一半作留出集；两折留出集全场 rms 均 ≤0.5mm 才通过。
/// 点数太少（<40）时不做留出集分裂，直接通过（由 RMS/离群率门负责）。
fn quadric_holdout_ok(pts: &[na::Vector3<f64>], t_b_p: [f64; 7], source: &str) -> bool {
    const LIM_MM: f64 = 0.5;
    if pts.len() < 40 {
        return true;
    }
    for parity in 0..2usize {
        let train: Vec<na::Vector3<f64>> = pts.iter().enumerate().filter(|(i, _)| i % 2 == parity).map(|(_, p)| *p).collect();
        let val: Vec<na::Vector3<f64>> = pts.iter().enumerate().filter(|(i, _)| i % 2 != parity).map(|(_, p)| *p).collect();
        if train.len() < 9 || val.is_empty() {
            return true;
        }
        let Ok(f) = fit_patch(&train, t_b_p, source) else { return false };
        let Some(res) = quadric_residuals_mm(&f, &val, t_b_p) else { return false };
        let rms = (res.iter().map(|e| e * e).sum::<f64>() / res.len() as f64).sqrt();
        if !(rms <= LIM_MM) {
            return false;
        }
    }
    true
}

/// 点云到二次隐式面的逐点残差（mm，与 pts 同序）。
fn quadric_residuals_mm(
    fitted: &crate::kernel::surface::Fitted,
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
) -> Option<Vec<f64>> {
    let iso = crate::public::geom::pose7_to_iso(&t_b_p).ok()?;
    let inv = iso.inverse();
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let l = inv.transform_point(&na::Point3::from(*p)).coords;
        out.push(crate::kernel::surface::signed_distance(&fitted.params, &l)? * 1000.0);
    }
    Some(out)
}

/// 同一组点上的残差统计：(综合评分, 主体rms, 全场rms, 离群率)。
/// 综合评分 = 主体 rms + 0.5×全场 rms + 3.0×离群率(mm 当量)，避免只看 body 被“主体紧、全场偏”的二次面骗过。
fn resid_score(res: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if res.is_empty() {
        return None;
    }
    let n = res.len() as f64;
    let full = (res.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
    let mut inl_sq = 0.0f64;
    let mut n_inl = 0usize;
    let mut n_out = 0usize;
    for &e in res {
        if e.abs() <= 3.0 {
            inl_sq += e * e;
            n_inl += 1;
        } else {
            n_out += 1;
        }
    }
    let body = if n_inl > 0 { (inl_sq / n_inl as f64).sqrt() } else { f64::INFINITY };
    let outl = n_out as f64 / n;
    Some((body + 0.5 * full + 3.0 * outl, body, full, outl))
}

/// 视差层块迹象：|e|>6mm 的残差落在 k·9mm±1.2mm 格点附近的比例明显高于均匀期望 0.267。
fn layer_like_residuals(res: &[f64]) -> bool {
    let mut n = 0usize;
    let mut hit = 0usize;
    for &e in res {
        let a = e.abs();
        if a > 6.0 {
            n += 1;
            let k = (a / 9.0).round().max(1.0);
            if (a - k * 9.0).abs() <= 1.2 {
                hit += 1;
            }
        }
    }
    n >= 30 && (hit as f64 / n as f64) > 0.267 * 1.15
}

/// P2-13 视差层块：在**相对参考面的残差**上按 (层号, 符号) 做二维连通块标记。
///
/// 只检查 |e|≥L/2 且落在 k·L±0.30L 内的点（L=9mm）；按 `cell_mm` 栅格化，每格内
/// 同 (符号,层号) 票数须≥2 且占优，再对相同标签做 8 邻域 BFS；块点数≥`min_pts` 且
/// 块点数/总点数≤`max_frac`（保护主体，防误伤光滑曲面/斜面——它们被参考面吸收后残差
/// 达不到层位富集，也不会形成同层同号连通块）。
#[derive(Clone, Debug)]
pub struct LayerBlock {
    pub layer: i32,
    pub sign: i8,
    pub cells: usize,
    pub points: Vec<usize>,
    pub area_mm2: f64,
}

pub(crate) fn detect_layer_blocks(
    pts: &[na::Vector3<f64>],
    residuals_mm: &[f64],
    t_b_p: [f64; 7],
) -> Vec<LayerBlock> {
    const L: f64 = 9.0;
    const CELL: f64 = 3.0;
    const MIN_VOTES: u32 = 2;
    const MIN_POINTS: usize = 9;
    const MAX_FRAC: f64 = 0.35;
    if pts.len() != residuals_mm.len() || pts.len() < 12 {
        return Vec::new();
    }
    let Ok(mut fr) = crate::public::geom::pose7_to_iso(&t_b_p) else { return Vec::new() };
    fr.translation.vector *= 0.001;
    let inv = fr.inverse();
    let mut blocks: Vec<LayerBlock> = Vec::new();
    // 按 (符号, 层号) 分组的格点图：`(gx, gy) → 落在该格的点的下标`。
    // 每层的格数/点数统计都在下面 BFS 里从这张表直接数出来（`LayerBlock::cells/points`），
    // 不再单独维护一张按层计数的表。
    let mut labels: std::collections::HashMap<(i32, i32), std::collections::HashMap<(i32, i32), Vec<usize>>> =
        std::collections::HashMap::new();
    for (i, &e) in residuals_mm.iter().enumerate() {
        let a = e.abs();
        if !(a >= 0.5 * L && a.is_finite()) {
            continue;
        }
        let k = (a / L).round();
        if k < 1.0 || (a - k * L).abs() > 0.30 * L {
            continue;
        }
        let sign = if e > 0.0 { 1i32 } else { -1i32 };
        let l = inv.transform_point(&na::Point3::from(pts[i])).coords * 1000.0;
        let gx = (l.x / CELL).floor() as i32;
        let gy = (l.y / CELL).floor() as i32;
        labels.entry((sign, k as i32)).or_default().entry((gx, gy)).or_default().push(i);
    }
    for ((sign, layer), cells) in labels {
        let mut visited: std::collections::HashSet<(i32, i32)> = std::collections::HashSet::new();
        let keys: Vec<(i32, i32)> = cells.keys().copied().collect();
        for start in keys {
            if visited.contains(&start) {
                continue;
            }
            let mut stack = vec![start];
            let mut comp_cells = 0usize;
            let mut comp_points: Vec<usize> = Vec::new();
            visited.insert(start);
            while let Some((x, y)) = stack.pop() {
                if let Some(ps) = cells.get(&(x, y)) {
                    if ps.len() < MIN_VOTES as usize {
                        continue;
                    }
                    comp_cells += 1;
                    comp_points.extend_from_slice(ps);
                    for dx in -1i32..=1 {
                        for dy in -1i32..=1 {
                            let nb = (x + dx, y + dy);
                            if cells.contains_key(&nb) && visited.insert(nb) {
                                stack.push(nb);
                            }
                        }
                    }
                }
            }
            if comp_cells >= 3 && comp_points.len() >= MIN_POINTS && (comp_points.len() as f64) <= MAX_FRAC * pts.len() as f64 {
                blocks.push(LayerBlock {
                    layer,
                    sign: sign as i8,
                    cells: comp_cells,
                    area_mm2: comp_cells as f64 * CELL * CELL,
                    points: comp_points,
                });
            }
        }
    }
    blocks.sort_by(|a, b| b.points.len().cmp(&a.points.len()));
    blocks
}

/// 深度拟合的双模型竞争 + 条件交叉剔点（P0-4/P0-5）。
///
/// 先同时得到二次隐式与稳健 NURBS，在**同一组点**上按综合残差评分选优；仅当较差模型的残差呈现
/// “视差层块”迹象（|e|>6mm 样本明显富集在 k·9mm 层位）时，才用该较差模型的残差做稳健剔点
/// （τ=clamp(3·1.4826·median|e|, 2, 8)mm，保留≥35%），两模型重拟合、重选，最多 2 轮。
/// 最终候选必须在**原始点云**上综合评分优于基线才接受，否则回退基线结果。
fn depth_fit_compete(
    quad0: Option<crate::kernel::surface::Fitted>,
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
) -> Result<Surface> {
    let n0 = from_global_nurbs_robust(pts, t_b_p, plane_id, model_id, ctrl_mm, source, None)?;
    let q0 = quad0.or_else(|| fit_quadric_tukey(pts, t_b_p, source));
    crate::trace::stage_json(
        "step_17_compete",
        serde_json::json!({
            "n_points": pts.len(),
            "nurbs_rms_mm": n0.patches[0].fit.rms_mm,
            "nurbs_rms_body_mm": n0.patches[0].fit.rms_body_mm,
            "quadric_present": q0.is_some(),
            "note": "双模型竞争候选（NURBS 稳健基线 + 二次面 Tukey）",
        }),
    );
    let rn0 = nurbs_residuals(&n0, pts, t_b_p);
    let rq0 = q0.as_ref().and_then(|f| quadric_residuals_mm(f, pts, t_b_p));
    let sn = rn0.as_ref().and_then(|r| resid_score(r));
    let sq = rq0.as_ref().and_then(|r| resid_score(r));
    let (best_is_quad, baseline_score) = match (sq, sn) {
        (Some(q), Some(n)) => {
            // 二次面只有在**全部点**上满足原接受尺度（全场 rms≤0.5mm 且离群≤5%）才有资格作为基线；
            // 否则即使其综合评分略低也强制 NURBS，避免“主体紧、全场被拉偏”的二次面压过 NURBS。
            let quad_eligible = q.2 <= 0.5 && q.3 <= 0.05;
            println!(
                "[面] 双模型竞争（同一 {} 点）：二次面 主体 {:.3}/全场 {:.3}mm/离群 {:.1}% 评分 {:.3}（{}资格）；NURBS 主体 {:.3}/全场 {:.3}mm/离群 {:.1}% 评分 {:.3} → 基线选 {}",
                pts.len(), q.1, q.2, 100.0 * q.3, q.0, if quad_eligible { "有" } else { "无" }, n.1, n.2, 100.0 * n.3, n.0, if quad_eligible && q.0 <= n.0 { "二次面" } else { "NURBS" }
            );
            (quad_eligible && q.0 <= n.0, if quad_eligible && q.0 <= n.0 { q.0 } else { n.0 })
        }
        (Some(q), None) => (q.2 <= 0.5 && q.3 <= 0.05, q.0),
        _ => (false, sn.map(|n| n.0).unwrap_or(f64::INFINITY)),
    };
    // P2-13：在基线面的去趋势残差上做二维视差层块标记；先硬剔/后降权分级。
    // **以“当前最佳的残差剔除精炼面”为起点和比较对象**：NURBS 基线时当前最佳 = `n0`
    // （`from_global_nurbs_robust`：先剔残差再重拟的稳健面，不是 k_eff 封顶的初拟差面）。
    // 候选改用 `from_global_nurbs_robust`（内部同样先剔残差再重拟），接受门与当前最佳面的
    // 拟合统计比较（`fit.rms_mm` 必须严格改善）；未改善就保持当前最佳面。
    // 旧逻辑从单次 `from_global_nurbs` 的差面起步、并用“全部点上非块点评分”比较——
    // λ=10 时会把残差剔除已得到的精炼好面（rms≈1.7）覆盖成差面（rms≈5.7、离群≈47%）。
    let best_surface_now: Option<Surface> = if best_is_quad { None } else { Some(n0.clone()) };
    if let Some(best_now) = &best_surface_now {
        if pts.len() >= 64 {
            if let Some(br) = rn0.as_ref() {
                let blocks = detect_layer_blocks(pts, br, t_b_p);
                if !blocks.is_empty() {
                    let bad: std::collections::HashSet<usize> = blocks.iter().flat_map(|b| b.points.iter().copied()).collect();
                    let biggest = &blocks[0];
                    println!(
                        "[面] 视差层块(P2-13)：检测到 {} 块，计 {} 点（{:.1}%）；最大块 层号 {}{}×9mm、{} 点、{} 格、{:.0}mm²",
                        blocks.len(),
                        bad.len(),
                        100.0 * bad.len() as f64 / pts.len() as f64,
                        if biggest.sign > 0 { "+" } else { "-" },
                        biggest.layer,
                        biggest.points.len(),
                        biggest.cells,
                        biggest.area_mm2
                    );
                    let good_idx: Vec<usize> = (0..pts.len()).filter(|i| !bad.contains(i)).collect();
                    if good_idx.len() >= 16 {
                        let cur_fit = |s: &Surface| -> Option<(f64, f64, f64)> {
                            s.patches.first().map(|p| (p.fit.rms_mm, p.fit.rms_body_mm, p.fit.outlier_frac))
                        };
                        let base_fit = cur_fit(best_now);
                        let mut accepted: Option<Surface> = None;
                        // 一级：整块硬剔除后**稳健**重拟
                        let kept_pts: Vec<na::Vector3<f64>> = good_idx.iter().map(|&i| pts[i]).collect();
                        if let Ok(cand) = from_global_nurbs_robust(&kept_pts, t_b_p, plane_id, model_id, ctrl_mm, source, None) {
                            if let (Some(b), Some(c)) = (base_fit, cur_fit(&cand)) {
                                println!(
                                    "[面] 视差层块整块硬剔除后稳健重拟：当前最佳 rms {:.3}/主体 {:.3}/离群 {:.1}% → 候选 rms {:.3}/主体 {:.3}/离群 {:.1}%",
                                    b.0, b.1, 100.0 * b.2, c.0, c.1, 100.0 * c.2
                                );
                                if c.0 + 1e-9 < b.0 {
                                    accepted = Some(cand);
                                }
                            }
                        }
                        // 二级：降权(w=0.1) 稳健重拟
                        if accepted.is_none() {
                            let mut w = vec![1.0f64; pts.len()];
                            for &i in &bad {
                                w[i] = 0.1;
                            }
                            if let Ok(cand) = from_global_nurbs_robust(pts, t_b_p, plane_id, model_id, ctrl_mm, source, Some(&w)) {
                                if let (Some(b), Some(c)) = (base_fit, cur_fit(&cand)) {
                                    println!(
                                        "[面] 视差层块降权(w=0.1)稳健重拟：当前最佳 rms {:.3}/主体 {:.3}/离群 {:.1}% → 候选 rms {:.3}/主体 {:.3}/离群 {:.1}%",
                                        b.0, b.1, 100.0 * b.2, c.0, c.1, 100.0 * c.2
                                    );
                                    if c.0 + 1e-9 < b.0 {
                                        accepted = Some(cand);
                                    }
                                }
                            }
                        }
                        if let Some(c) = accepted {
                            println!("[面] 视差层块分级处理被接受（{} 个块，{} 点）", blocks.len(), bad.len());
                            return Ok(c);
                        }
                        println!("[面] 视差层块分级处理后 rms 未优于当前最佳精炼面 → 保持当前最佳结果（不误伤真实曲面）");
                        return Ok(best_now.clone());
                    }
                }
            }
        }
    }
    // 较差模型的残差（用于判断层块与剔点）
    let other = if best_is_quad { rn0 } else { rq0 };
    let Some(other) = other else {
        return if best_is_quad {
            Ok(build_quadric(q0.unwrap(), pts, t_b_p, plane_id, model_id, source))
        } else {
            Ok(n0.clone())
        };
    };
    // **较差模型自身完全失配时不能拿它剔点**：它的残差是"错误模型的残差"，既不呈真实层块、
    // 又会让 τ=min(3.5×MAD, 8mm) 保留 0 点，随后精炼面取代稳健面。
    // 实测（200803，新默认配置）：二次面全场 6529mm/离群 100% → 交叉剔点"保留 0 点" →
    // 接受了 rms 3.196mm 的面，而正常路径（稳健 NURBS + 残差剔除）是 1.523mm。
    let mut abs_other: Vec<f64> = other.iter().map(|e| e.abs()).filter(|v| v.is_finite()).collect();
    abs_other.sort_by(cmp_f64);
    let bad_frac = if abs_other.is_empty() {
        1.0
    } else {
        abs_other.iter().filter(|v| **v > 3.0).count() as f64 / abs_other.len() as f64
    };
    let med_other = abs_other.get(abs_other.len() / 2).copied().unwrap_or(f64::INFINITY);
    if !(med_other.is_finite()) || med_other > 3.0 || bad_frac > 0.9 {
        println!(
            "[面] 较差模型完全失配（残差中位 {:.2}mm / >3mm 占比 {:.0}%）→ 不做交叉剔点，直接用稳健 NURBS 结果",
            med_other,
            100.0 * bad_frac
        );
        return if best_is_quad {
            Ok(build_quadric(q0.unwrap(), pts, t_b_p, plane_id, model_id, source))
        } else {
            Ok(n0.clone())
        };
    }
    if pts.len() < 64 || !layer_like_residuals(&other) {
        return if best_is_quad {
            Ok(build_quadric(q0.unwrap(), pts, t_b_p, plane_id, model_id, source))
        } else {
            Ok(n0.clone())
        };
    }
    println!("[面] 较差模型残差呈视差层块迹象（|e|>6mm 样本富集于 k·9mm 层位）→ 启用交叉剔点精炼");
    let mut cur: Vec<na::Vector3<f64>> = pts.to_vec();
    let mut final_surface: Option<Surface> = None;
    for round in 0..2 {
        // 在当前点集上重新拟合两模型
        let q = fit_quadric_tukey(&cur, t_b_p, source);
        // 与基线同一个口径：稳健版（内部先按残差剔点再重拟），不是 k_eff 封顶的初拟面
        let n = from_global_nurbs_robust(&cur, t_b_p, plane_id, model_id, ctrl_mm, source, None).ok();
        let rq = q.as_ref().and_then(|f| quadric_residuals_mm(f, &cur, t_b_p));
        let rn = n.as_ref().and_then(|s| nurbs_residuals(s, &cur, t_b_p));
        let sq = rq.as_ref().and_then(|r| resid_score(r));
        let sn = rn.as_ref().and_then(|r| resid_score(r));
        let q_better = match (sq, sn) {
            (Some(a), Some(b)) => a.0 <= b.0,
            (Some(_), None) => true,
            _ => false,
        };
        // 较差模型残差（若本次只有一模型可用则无法交叉剔点）
        let loser_res = if q_better { rn.clone() } else { rq.clone() };
        if q_better {
            if let Some(f) = q {
                final_surface = Some(build_quadric(f, &cur, t_b_p, plane_id, model_id, source));
            } else if let Some(ns) = n.clone() {
                final_surface = Some(ns);
            }
        } else if let Some(ns) = n.clone() {
            final_surface = Some(ns);
        }
        let Some(lr) = loser_res else { break };
        let mut abs: Vec<f64> = lr.iter().map(|e| e.abs()).collect();
        abs.sort_by(cmp_f64);
        let med = abs[abs.len() / 2];
        let tau = (3.0 * 1.4826 * med).max(2.0).min(8.0);
        let keep: Vec<usize> = lr.iter().enumerate().filter(|(_, e)| e.abs() <= tau).map(|(i, _)| i).collect();
        let frac = keep.len() as f64 / cur.len() as f64;
        println!(
            "[面] 交叉剔点第{}轮：{} 点，较差模型为{}，τ={:.2}mm，保留 {} 点（{:.1}%）",
            round + 1,
            cur.len(),
            if q_better { "NURBS" } else { "二次面" },
            tau,
            keep.len(),
            100.0 * frac
        );
        if keep.len() < 16 || frac < 0.35 {
            break;
        }
        cur = keep.iter().map(|&i| cur[i]).collect();
    }
    // 接受准则：最终候选在原始点云上的综合评分必须严格优于基线
    let Some(cand) = final_surface else {
        return if best_is_quad {
            Ok(build_quadric(q0.unwrap(), pts, t_b_p, plane_id, model_id, source))
        } else {
            Ok(n0.clone())
        };
    };
    // 候选可能是 NURBS 也可能是二次面（精炼阶段哪个模型更优就选哪个），两种都要能在
    // **原始点云**上评分，否则"接受/不接受"无从判断。
    let cand_kind = cand
        .patches
        .first()
        .map(|p| if p.nurbs.is_some() { "NURBS" } else { "二次面" })
        .unwrap_or("（无面片）");
    let cand_score = match cand.patches.first() {
        Some(p) if p.nurbs.is_some() => nurbs_residuals(&cand, pts, t_b_p)
            .as_ref()
            .and_then(|r| resid_score(r))
            .map(|s| s.0),
        // 二次面候选：用它的隐式参数在原始点云上重算残差（与上面 `rq0` 同一算法、同一口径）
        Some(p) => {
            let f = crate::kernel::surface::Fitted { params: p.params, fit: p.fit.clone() };
            quadric_residuals_mm(&f, pts, t_b_p).as_ref().and_then(|r| resid_score(r)).map(|s| s.0)
        }
        None => None,
    };
    match cand_score {
        Some(cs) if cs + 1e-9 < baseline_score => {
            println!(
                "[面] 交叉剔点精炼被接受（候选是{cand_kind}）：原始点云综合评分 {:.3} → {:.3}",
                baseline_score, cs
            );
            return Ok(cand);
        }
        Some(cs) => println!(
            "[面] 交叉剔点精炼未优于基线（候选是{cand_kind}，{:.3} vs {:.3}），保留基线结果",
            cs, baseline_score
        ),
        None => println!(
            "[面] 交叉剔点精炼候选（{cand_kind}）在原始点云上算不出残差（无面片或参数退化），\
             无法与基线评分比较，保留基线结果"
        ),
    }
    if best_is_quad {
        Ok(build_quadric(q0.unwrap(), pts, t_b_p, plane_id, model_id, source))
    } else {
        Ok(n0.clone())
    }
}

/// 二次面参数 + 点云范围 → 一个可直接求值的 [`Surface`]（单片、`nurbs: None`、`bezier` 空）。
///
/// `domain` 取点云在 `p` 系的 xy 外接框，再各向外扩 10%（至少 1mm）——外扩是为了让
/// 边缘工作点也能落在定义域内，`hit_uv` 不会因为"刚好在框边上"被判到域外。
pub(super) fn build_quadric(
    fitted: crate::kernel::surface::Fitted,
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
) -> Surface {
    if fitted.fit.cond > 1e3 {
        println!(
            "[面] 注意：法方程条件数 {:.0e}（>1e3）——点位分布太集中，面参数不可辨识，\
             只可用于预演",
            fitted.fit.cond
        );
    }
    let (mut u0, mut u1, mut v0, mut v1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    // 点云 `pts` 是米、`t_b_p` 是毫米：位姿先换到米再求逆，投影结果**一次**换成毫米。
    // 后面的范围、外扩、`domain` 全在毫米域算——别再"米算范围再乘回"，那种双跳改一侧即差 1000 倍。
    let inv = crate::public::geom::pose7_to_iso(&t_b_p)
        .map(|mut iso| {
            iso.translation.vector *= 0.001;
            iso.inverse()
        });
    if let Ok(inv) = inv {
        for p in pts {
            let local_mm = inv.transform_point(&na::Point3::from(*p)).coords * 1000.0;
            u0 = u0.min(local_mm.x);
            u1 = u1.max(local_mm.x);
            v0 = v0.min(local_mm.y);
            v1 = v1.max(local_mm.y);
        }
    }
    if !u0.is_finite() {
        (u0, u1, v0, v1) = (-100.0, 100.0, -100.0, 100.0);
    }
    let (du, dv) = ((u1 - u0).abs() * 0.1 + 1.0, (v1 - v0).abs() * 0.1 + 1.0);
    let patch = SurfPatch {
        params: fitted.params,
        frame: t_b_p,
        domain: [u0 - du, u1 + du, v0 - dv, v1 + dv],
        nurbs: None,
        bezier: Vec::new(),
        fit: fitted.fit,
    };
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    // 单片二次面没有"帧"的概念（点数在 `patches[].fit.n` 里），帧数写 0
    s.stats.frames = 0;
    s.patches = vec![patch];
    s
}

/// 均匀抽稀到 `max` 个点（保持空间分布，不要只取前 N 个）。
pub(super) fn thin(points: &[na::Vector3<f64>], max: usize) -> Vec<na::Vector3<f64>> {
    if points.len() <= max {
        return points.to_vec();
    }
    let step = points.len() as f64 / max as f64;
    (0..max)
        .map(|i| points[((i as f64) * step) as usize])
        .collect()
}

/// **迭代剔除**：拟合一次 → 按残差剔掉不可信点 → 返回剩下的点（供正式拟合用）。
///
/// 第二个返回值是**保留点在入参里的下标**（升序）。调用方有点权重要同步裁时按它取子集，
/// 这样一次剔除同时决定"哪些点、哪些权重"，不会出现点剔了权重没剔的对齐错位。
///
/// 这是全链路上**唯一**按残差剔点的地方。上游只做"量程过滤"（`z` 必须落在 100~3000mm）
/// 与"掩膜跳过"（特征圆 / 静默的 `muted`），那两类都拦不住"在量程内、位置也对，
/// 但深度值偏了几十毫米"的反光飞点——它们会被台阶判据的窗口累积差骗过，
/// 一路进点云，然后被最小二乘当成真实形状拉歪整个面。
///
/// # 阈值
///
/// **固定 3mm**（与离线实验同口径），不做 `3σ` 自适应。
///
/// 为什么不自适应：坏点率过半时 MAD 本身就被撑大（现场实测离群率 52%），
/// `3σ` 会算出 10~20mm——那等于什么都不剔，剔除功能形同虚设。
/// 实测把这个上限放到 8mm 时，剔除后剩下的点里仍混着 3~8mm 的坏点，
/// 重拟合反而更差（4.0 → 8.35mm），功能只能自己撤销自己。
///
/// 固定 3mm 的风险是"噪声小时误杀"？不会：拟合正确时残差就是噪声量级，
/// 3mm 之外的本来就不是这张面。真遇到"面形起伏本身就过 3mm 且拟合不住"的场合，
/// 下面的 50% 保护与"重拟合更差则撤销"两道闸会把它挡掉。
///
/// # 为什么剔除而不是加权
///
/// 加权最小二乘只降低坏点在**参数估计**里的分量；而下游（分块拟合的最近邻、
/// ICP、Laplace 补洞的边界）都是**硬分配**，坏点照样参与。离线实验也证实：
/// 剔除 + 加权（2.77mm）比只剔除（2.35mm）更差——剔完剩下的点本来就都可信，
/// 再按 σ 降权等于白白浪费样本。
///
/// # 放弃剔除的三种情况
///
/// ① 剔除后剩余 < 50%（那种"面本身就碎"的场合，剔了反而只剩一块）；
/// ② 剩余 < 9 点（拟合不出来）；
/// ③ 重拟合的 rms **反而变大**（说明被剔掉的是真实形状，不是坏点）。
fn reject_residual_outliers(
    points: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
) -> (Vec<na::Vector3<f64>>, Vec<usize>) {
    use crate::kernel::surface::{REJECT_MM, signed_distance};
    // 放弃剔除时原样返回：点不动，下标就是全体
    let all = || (0..points.len()).collect::<Vec<usize>>();
    /// 二次面"贴得住数据"的门限（mm）。超过它，下面这套剔除**不该用**。
    ///
    /// 剔除的基准是 `first.params`——那是 SVD 代数初值 + GN 精修出来的最小二乘解，
    /// 对离群点零鲁棒：坏点过半时它会被拉到 7~9mm 的坏解（离线实测马鞍面工件正是如此）。
    /// 用这样一组参数算残差，等于按错误的基准筛点，剔掉的可能反而是好点。
    ///
    /// 这种场合的出路是降级到 NURBS：正则化（`λ = 1e-3·diag`）+ 局部支撑（每点只落在
    /// 4 个基上）让它对坏点鲁棒得多，离线实测同一批点主体 rms 1.58mm。
    const TRUST_MM: f64 = 3.0;

    // 点太少时先验拟合本身不可靠，剔除没有意义
    if points.len() < 20 {
        return (points.to_vec(), all());
    }
    let Ok(first) = fit_patch(points, t_b_p, "depth") else {
        return (points.to_vec(), all());
    };
    if first.fit.rms_mm > TRUST_MM {
        println!(
            "[面] 残差剔除已跳过：二次面本身残差 {:.2}mm > {TRUST_MM:.1}mm，这组参数不可信——\
             拿它算残差会筛错点。交给 NURBS 路径（正则化 + 局部支撑，对坏点更鲁棒）",
            first.fit.rms_mm
        );
        return (points.to_vec(), all());
    }
    let Ok(mut se3) = crate::public::geom::pose7_to_iso(&t_b_p) else {
        return (points.to_vec(), all());
    };
    // 与 `fit_patch` 内部同一换系（`frame` 是 mm、点是米）
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    // 逐点残差绝对值（mm）
    let mut res: Vec<(usize, f64)> = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let local = inv.transform_point(&na::Point3::from(*p)).coords;
        if let Some(d) = signed_distance(&first.params, &local) {
            res.push((i, (d * 1000.0).abs()));
        }
    }
    if res.len() < 20 {
        return (points.to_vec(), all());
    }
    // 固定阈值（见函数头"# 阈值"）：不做 3σ 自适应，否则坏点过半时门槛被撑到
    // 十几毫米，剔除等于没做。残差分布顺带打出来，便于核对阈值选得合不合适。
    let lim = REJECT_MM;
    let mut abs_e: Vec<f64> = res.iter().map(|&(_, e)| e).collect();
    abs_e.sort_by(cmp_f64);
    let med_e = abs_e[abs_e.len() / 2];
    let p90_e = abs_e[((abs_e.len() - 1) as f64 * 0.90) as usize];

    let keep_idx: Vec<usize> = res
        .iter()
        .filter(|&&(_, e)| e <= lim)
        .map(|&(i, _)| i)
        .collect();
    let keep: Vec<na::Vector3<f64>> = keep_idx.iter().map(|&i| points[i]).collect();
    let kept_frac = keep.len() as f64 / points.len() as f64;
    if keep.len() < 9 || kept_frac < MIN_KEEP_FRAC {
        println!(
            "[面] 残差剔除已跳过：按 {lim:.1}mm 会从 {} 点删到 {} 点（{:.0}%，低于 {:.0}% 保护）——\
             残差中位 {med_e:.2} / P90 {p90_e:.2}mm，说明这张二次面本身就没贴住数据，\
             不是「少数坏点」的情形，先查域与材质",
            points.len(),
            keep.len(),
            100.0 * kept_frac,
            100.0 * MIN_KEEP_FRAC
        );
        return (points.to_vec(), all());
    }
    // 核验必须比"**同一批点**上两个面谁更贴"，不能比"全场 rms 有没有下降"：
    // 全场 rms 由新点集重算，点少了、坏点没了，它自然会变小——那不说明模型变好。
    // 这里拿旧面在保留点上的 rms 与重拟合后在同一批点上的 rms 比，才回答"重拟合有没有改进"。
    let mut e_old_keep: Vec<f64> = Vec::with_capacity(keep.len());
    for &(_, e) in res.iter().filter(|&&(_, e)| e <= lim) {
        e_old_keep.push(e * e);
    }
    let rms_old_on_keep = (e_old_keep.iter().sum::<f64>() / e_old_keep.len() as f64).sqrt();
    match fit_patch(&keep, t_b_p, "depth") {
        Ok(f2) if f2.fit.rms_mm <= rms_old_on_keep + 1e-9 => {
            println!(
                "[面] 残差剔除：{} → {} 点（删 {:.1}%，阈值 {lim:.1}mm，残差 p50 {med_e:.2} / P90 {p90_e:.2}mm），\
                 保留点上 rms {:.3} → {:.3}mm，主体 {:.3}mm（偏置 {:+.3}）、离群率 {:.1}% → {:.1}%",
                points.len(),
                keep.len(),
                100.0 * (1.0 - kept_frac),
                rms_old_on_keep,
                f2.fit.rms_mm,
                f2.fit.rms_body_mm,
                f2.fit.mean_signed_mm,
                100.0 * first.fit.outlier_frac,
                100.0 * f2.fit.outlier_frac
            );
            (keep, keep_idx)
        }
        Ok(f2) => {
            // 重拟合在保留点上反而更差：说明剔掉的那批点承担了模型的形状，
            // 不是坏点。这种情况在"二次面描述不了这类曲面"时会出现，撤销剔除是对的。
            println!(
                "[面] 残差剔除已撤销：去掉 {} 点后，保留点上 rms 从 {:.3} 升到 {:.3}mm——\
                 被剔的是模型需要的形状（或第一次拟合落到了另一个解），按原始点云拟合",
                points.len() - keep.len(),
                rms_old_on_keep,
                f2.fit.rms_mm
            );
            (points.to_vec(), all())
        }
        Err(e) => {
            println!("[面] 残差剔除已撤销：剔除后重拟合失败（{e}），按原始点云继续");
            (points.to_vec(), all())
        }
    }
}
