//! 工作面识别的三条来源：示教/探针点、CAD 三角网格（STL）、深度点云。
//!
//! 三条来源的**唯一区别是"点从哪来"**，之后都走同一条链：
//!
//! ```text
//! 点云（w 系）──→ 分片 ──→ 代数初值 ──→ 几何精修 ──→ patches[]
//! ```
//!
//! 所以下游（求值 / 求交 / 安全门 / 姿态 / 生成）**一份代码、一套单测**。来源只留在
//! `patches[].fit.source` 里，供拒跑判据与诊断用。
//!
//! # 为什么不做在线深度
//!
//! 现硬件（Gemini 305，视距 ~225mm 贴下限）深度有效率 **39%**、孔间法向夹角 p50 **18.3°**。
//! 逐点深度定法向等于把 18.3° 的噪声直接送进 `L·δθ`（`L=50mm` → 16mm）。所以深度只以
//! **离线点云文件**的形式进来：点负责"在哪里"，法向永远由拟合出的面方程给。
//!
//! # CAD 只当样本，不当真相
//!
//! STL 的顶点是**拟合样本**，必须过 `rms ≤ 0.5mm` 的门。制造与装配偏差 0.5~2mm 是常态，
//! 若把网格当"几何真相"，这些偏差会被"看起来对"藏起来。STEP/IGES 需要 B-rep 内核
//! （OpenCASCADE 级），明确不支持——离线导出 STL 即可。

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::collections::VecDeque;

use anyhow::{Context, Result, ensure};
use nalgebra as na;

use crate::planning::surface::{BezierPatch, FitStat, NurbsData, Surface, SurfPatch, fit_patch};

/// 拟合时最多用多少个点（STL 动辄几十万顶点，全喂进去既慢又被密集区主导）。
const MAX_FIT_POINTS: usize = 5000;

/// 取帧硬上限（帧数护栏）：一帧深度按 640×480×f64 ≈ 2.5MB（若深度流给 1280×800 则约 8MB），
/// 取帧耗时也正比于帧数（30fps 下 32 帧约 1s）。配置写错时按它截断。
const MAX_TOTAL_FRAMES: usize = 32;

/// 缓存前多少**整帧**（gray + depth）供同批次的粗识别用。**不是降噪帧数**：
/// 降噪帧数由 `temporal_segments × frames_per_segment` 决定（默认 3×10 = 30 帧）。
const CACHE_N: usize = 15;

/// 残差剔除的**保留率保护**：剔完剩余点数低于这个比例就不剔（"面本身就碎"，剔了反而只剩一块）。
///
/// 二次面路径（[`reject_residual_outliers`]）与 NURBS 路径（[`from_global_nurbs_robust`]）
/// 共用同一口径，所以放模块级一份。
const MIN_KEEP_FRAC: f64 = 0.5;

/// 单片平面：`2.4` 建完基准面后调用，`z_mm` 是工作面相对基准面的高度（工件在基准面下方时为负）。
///
/// 这条路径覆盖"平板工件"：面模型就是一张平面，`(u,v)` 与基准面坐标逐位一致。
pub fn from_plane(t_b_p: [f64; 7], plane_id: &str, z_mm: f64) -> Surface {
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
        set_nurbs_curv_lambda(self.prev);
    }
}

/// 串行化"读 λ → 按需临时改写 → 拟合 → 恢复 λ"的整段（见 [`fit_depth_chain`]）。
///
/// `NURBS_CURV_K` / `NURBS_CURV_CAP` 是进程级 `AtomicU64`，没有"随配置走"的参数通道，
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
    let prev = nurbs_curv_lambda();
    if d.planar_planarity_mm > 0.0
        && p.is_finite()
        && p < d.planar_planarity_mm
        && (prev - d.planar_curv_k).abs() > 1e-9
    {
        println!(
            "[面] 平面件判定（点云平面度 {:.2}mm < {:.2}mm）：λ {:.1} → {:.1}",
            p, d.planar_planarity_mm, prev, d.planar_curv_k
        );
        set_nurbs_curv_lambda(d.planar_curv_k);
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
    // 控制点间距按点云点数选一次；默认配置是固定 20mm（`NURBS_CTRL_MM`），与抽稀无关
    let ctrl_mm = pick_ctrl_mm(points_w_m);
    fit_depth_chain(points_w_m, None, t_b_p, plane_id, model_id, source, ctrl_mm)
}

/// 一个视位的反投影元数据：工作分辨率、彩色分辨率、手眼位姿与内参。
///
/// 同一视位下有多张图（原始 / 段均值 / 平滑 / 高度 / 高度场），它们共用这一份；
/// 工作像素按比例映射到彩色像素，反投影一律用彩色内参。
#[derive(Clone, Copy)]
struct ViewMeta<'a> {
    dw: usize,
    dh: usize,
    fw: u32,
    fh: u32,
    t_b_ci: &'a crate::vision::Iso,
    intr: &'a crate::config::CameraIntrinsics,
}

/// 把某一步的深度图（mm，0/<=0 = 无效）按 4 px 网格反投影到 b 系（米）并写 trace 点云：
/// `step_NN_*.bin`（与同名的原始数值数组/统计 json 同一个 stem）。只用于 trace（关时直接返回）。
fn trace_cloud_from_depth(name: &str, z_mm: &[f64], m: &ViewMeta) {
    if !crate::trace::enabled() || m.dw == 0 || m.dh == 0 || z_mm.len() < m.dw * m.dh {
        return;
    }
    let mut out: Vec<[f64; 3]> = Vec::new();
    for dv in (0..m.dh).step_by(4) {
        for du in (0..m.dw).step_by(4) {
            let z = z_mm[dv * m.dw + du];
            if !(z > 0.0) || !z.is_finite() {
                continue;
            }
            let u = du as f64 * m.fw as f64 / m.dw as f64;
            let v = dv as f64 * m.fh as f64 / m.dh as f64;
            let p_cam_mm = crate::vision::pnp::unproject(u, v, z, m.intr);
            let pb = m.t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords * 0.001;
            out.push([pb.x, pb.y, pb.z]);
        }
    }
    crate::trace::stage_cloud(name, &out);
}

/// 带逐点质量的深度点云拟合：`weights` 与 `points_w_m` 同序，通常取 `1/(σ̂²+0.25)` 并归一到均值 1。
///
/// 与 [`from_points`] 走**同一条** [`fit_depth_chain`]——抽稀、残差剔除、三道接受门与降级决策
/// 都只有一份，区别只是降级到 NURBS 时把 σ̂ 逆方差权重一起带上（`from_global_nurbs` 的
/// `weights` 接口，剔点后子集权重同步保留）。
///
/// 权重缺失、长度不匹配或 `source != "depth"` 时回退 [`from_points`]。
pub fn from_points_weighted(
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
///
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
    let downgrade = |quad: Option<crate::planning::surface::Fitted>,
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
) -> Option<crate::planning::surface::Fitted> {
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
    fitted: &crate::planning::surface::Fitted,
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
) -> Option<Vec<f64>> {
    let iso = crate::public::geom::pose7_to_iso(&t_b_p).ok()?;
    let inv = iso.inverse();
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let l = inv.transform_point(&na::Point3::from(*p)).coords;
        out.push(crate::planning::surface::signed_distance(&fitted.params, &l)? * 1000.0);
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

pub fn detect_layer_blocks(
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
    quad0: Option<crate::planning::surface::Fitted>,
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
    // λ=10 时会把残差剔除已得到的精炼好面（rms≈1.7）覆盖成差面（rms≈5.7、离群≈47%），见 R33-34。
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
            let f = crate::planning::surface::Fitted { params: p.params, fit: p.fit.clone() };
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

/// 从相机**实时深度**取一帧点云（基座系，米），供 3.2 直接拟合面。
///
/// 链路：深度图（`0.1mm` 原始值）→ 按宽高比映射到彩色像素 → `pnp::unproject` 去畸变反投影
/// （彩色内参）→ 乘手眼 `T_b_ci` → 基座系毫米 → 米。**不读任何文件**。
///
/// 与"点云文件"路径的区别只是"点从哪来"，之后同样进 [`from_points`] 拟合、同样过
/// `rms ≤ 0.5mm` 的门。深度有效率在现场约 39%（Gemini 305、视距 225mm），所以：
/// 按 `step` 抽稀、丢掉 `0`（无效）与量程外的点，并在终端报有效率。
/// `3.2` 深度建面的产物：点云 + 建面时的相机位姿。
pub struct DepthScan {
    /// 点云（**`p` 系**，基准面系，米；已按粗识别的圆掩膜挖过洞）。
    ///
    /// 识别链（融合分格、一致性门、剔除、拟合）与落盘（离线 CSV）统一用它；
    /// 需要基座系坐标时用 `t_b_p` 换算（`b` 系只保留给执行链）。
    pub points: Vec<na::Vector3<f64>>,
    /// 构建本点云时的基准面位姿（`b ← p`，mm + 四元数）：`points = t_b_p⁻¹ · (b 系点云)`。
    pub t_b_p: [f64; 7],
    /// 建面时的相机位姿（`b` 系，mm）
    pub t_b_ci: crate::vision::Iso,
    /// **同一批帧**上跑出的粗识别结果（`3.3` 的流程，面用 `2.4` 的基准面）。
    /// 建完面后用它精定位，不再重新取帧。
    pub rough: Vec<crate::vision::obs_session::LandedObs>,
    /// 同一批帧上的**像素域**检出（未投影）。多视位融合后用它按**新面**重投影成工作点：
    /// 融合前还没有面，按旧面投出来的 `(u,v)` 会成片落在域外。
    pub pixel_dets: Vec<crate::vision::feature_detect::FeatureObs>,
    /// 粗识别那一步的 `t_ci_p`（相机 ← `p`，mm）；精定位必须用同一个视位
    pub t_ci_p: crate::vision::Iso,
    /// 逐像素时域质量图与滤波后深度（工作分辨率，供下游门控/权重/诊断使用）。
    pub quality: DepthQuality,
    /// 与 `points` 同序的逐点时域尺度 σ̂（mm）：来自采样块内被选中像素的 σ̂。
    pub point_sigma_mm: Vec<f32>,
}

/// 逐像素时域质量图（工作分辨率 `width × height`，行优先）。
#[derive(Clone, Debug)]
pub struct DepthQuality {
    pub width: usize,
    pub height: usize,
    /// 时域稳健尺度 σ̂（mm）：段内去离群样本方差与段间均值离散度的合成。
    pub sigma_mm: Vec<f32>,
    /// 飞点比例：|v − 中位| > 5mm 的有效帧占比 ∈[0,1]。
    pub flyer_frac: Vec<f32>,
    /// 时域合并后的深度（mm，未做 3×3 空间平滑；0 = 无效）。
    pub z_temporal_mm: Vec<f32>,
    /// 时域 + 3×3 中值后的深度（mm；0 = 无效），即后续分带/反投影使用的深度。
    pub z_filtered_mm: Vec<f32>,
    /// 逐帧有效像素数（量程内，按采集顺序）。
    pub frame_valid_px: Vec<u32>,
    /// 逐帧有效像素平均深度（mm），用于帧级质量反馈/异常亮暗帧识别。
    pub frame_mean_z_mm: Vec<f32>,
    /// 逐帧有效像素深度标准差（mm），帧级公共噪声强度/异常帧的粗指标。
    pub frame_std_z_mm: Vec<f32>,
}

/// 一段（`frames_per_segment` 帧）的逐像素时域统计。
struct SegmentStats {
    /// 段内鲁棒均值（mm，0 = 该像素本段无效）
    map: Vec<f64>,
    /// 段内时域尺度（mm）
    sigma: Vec<f32>,
    /// 段内有效帧数（量程内的帧）
    valid: Vec<u16>,
    /// 段内飞点数（落在段内门限外的帧）
    fly: Vec<u16>,
}

/// 阶段"采集帧序列 + 时域中值/Huber"的产物：分辨率、各段统计、缓存帧与帧级质量。
struct CapturedFrames {
    /// **工作**分辨率（深度图是 2×2 复制放大时这里是真实独立样本数）
    dw: usize,
    dh: usize,
    /// 彩色分辨率（反投影用彩色内参，工作像素按比例映射过去）
    fw: u32,
    fh: u32,
    /// **源**深度分辨率（相机实际吐出的尺寸）
    fdw: u32,
    fdh: u32,
    /// 实际用到的段数（首帧没取到时该段整段跳过）
    n_seg: usize,
    /// 各段的逐像素时域统计（段数 = `n_seg`）
    stats: Vec<SegmentStats>,
    /// 前 `CACHE_N` 帧整帧（gray + depth），供同批次的粗识别
    cached_frames: Vec<crate::vision::Frame>,
    frame_valid_px: Vec<u32>,
    frame_mean_z_mm: Vec<f32>,
    frame_std_z_mm: Vec<f32>,
}

/// 阶段"射线取域 + 域内分层"的工作域：标签图 + 定案那次的墙图与调参诊断量。
struct WorkDomain {
    /// 像素标签；`best_label` 那一片就是工作面
    label: Vec<u32>,
    best_label: u32,
    /// 工作面像素数
    best_n: usize,
    /// 定案那次的**全量**墙图（分层判据看的是它，不是早停的边界）
    wall: Vec<bool>,
    /// 实际使用的跳变量
    jump_used: f64,
    /// 跳变量初值（用来判断有没有回退过）
    jump0: f64,
    /// 配置里的跳变量上限
    jump_cap: f64,
    /// 窗口累积差的窗口（px）
    win: usize,
    /// 定案那次的墙像素数
    n_wall: usize,
}

/// 阶段"掩膜挖洞"的产物：挖洞掩膜与同一批帧上的粗识别结果。
struct FeatureMask {
    /// 被挖掉的像素：**只在反投影阶段跳过**，不改原始深度与高度图
    muted: Vec<bool>,
    /// 粗识别结果（按旧面投影到 `p` 系）
    rough: Vec<crate::vision::obs_session::LandedObs>,
    /// 像素域检出（不过面；多视位融合后按新面重投影用它）
    pixel_dets: Vec<crate::vision::feature_detect::FeatureObs>,
    /// 粗识别那一步的 `t_ci_p`
    t_ci_p: crate::vision::Iso,
}

/// **纯计算入口**：吃"按调用顺序给帧"的闭包，产出建面用的点云。
///
/// 与 [`depth_cloud_from_camera`] 的关系：本函数**不碰相机、不碰机器人**（相机位姿由调用方
/// 给、帧由闭包给），所以既能给现场用（薄壳把相机 `grab` 塞进来），也能给离线/仿真用
/// （把预先录好或合成的帧序列一个个吐出来）。算法主体在两者之间**只有一份**。
///
/// **为什么必须由调用方给 `t_b_ci`**：相机是手内相机，深度像素要先反投影到相机系、
/// 再乘 `T_b_ci` 才落到基座系。降噪 + 扫描 + 挖洞要几十~几百毫秒，臂在动时**两次读位姿会错位**，
/// 所以整批帧必须共用**取帧那一刻**的一个位姿（`surface_scan` 与 `3.3` 的粗识别同源）。
///
/// **为什么还要 `t_b_p`**：分带与选域在"到基准面的高度"上做，不在相机深度上做——斜视时
/// 深度图里那条线性倾斜会被基准面吸收掉，判据的单位也变成物理毫米。反投影仍用相机深度。
///
/// `robot` 只给"粗识别掩膜"用：`run_detect` 在**已给位姿**时不会读它，所以离线/仿真
/// 传 `None` 也能跑**完整**链（掩膜照常，读的是工序文件里的 `surface` 与板区）。
///
/// `grab` 返回 `None` 表示这一帧没取到（相机没起来 / 丢帧），与现场路径的"跳过该帧"一致。
/// `release` 在"帧取齐、段内鲁棒均值压完"那一刻调用一次——现场用它把相机源还回去，离线传 `|| {}`。
///
/// 本体只做编排与错误包装（`?` / `ensure!`），各阶段是紧随其后的私有函数：
/// `capture_depth_segments`（取帧 + 时域）→ `temporal_average` → `spatial_denoise` →
/// `plane_height_field` → `find_work_domain` → `apply_domain_layers` → `mask_feature_circles` →
/// `pick_sigma_min_pixels` + `unproject_picked` → `report_roi_efficiency` → `build_depth_quality`。
pub fn depth_cloud_from_frames<F, R>(
    cfg: &crate::config::AppConfig,
    t_b_ci: crate::vision::Iso,
    t_b_p: [f64; 7],
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    mut grab: F,
    release: R,
) -> Result<DepthScan>
where
    F: FnMut() -> Option<crate::vision::Frame>,
    R: FnOnce(),
{
    crate::vision::ensure_calibrated(cfg)?;
    // trace 目录按视位命名；多视位入口会用 `trace::set_tag` 覆盖成 `视位{i}_{label}`
    crate::trace::begin("视位_单视位相机");
    // 基准面位姿也记到 trace 目录（前端「拟合 NURBS 曲面」叠加与采样用）
    crate::trace::stage_json(
        "plane_t_bp",
        serde_json::json!({"t_b_p": t_b_p, "note": "基准面位姿（mm+四元数），前端拟合/叠加用"}),
    );
    // 曲率惩罚是 `from_global_nurbs` 的内部开关（`&self` 之外没有配置通道，见
    // `NURBS_CURV_K` 的说明），在这里按本次调用的配置设一次。
    //
    // 这里**不加锁**：写进去的是配置值，各线程相同，重复写是幂等的；真正的临界区是
    // "临时改写 → 拟合 → 恢复"，它由 `fit_depth_chain` 里的 `LAMBDA_LOCK` 覆盖。
    // 所以"设置与使用之间"的窗口即使被别的线程覆盖，覆盖进去的也是同一份配置值。
    set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .context("内参未标定（先做 2.1 内参标定）")?;
    // 阶段顺序就是数据流顺序：取帧 → 时域合并 → 空间降噪 → 高度场 → 取域 → 域内分层
    // → 掩膜挖洞 → 选点/反投影 → 有效率 → 质量图。各阶段的实现是紧随其后的私有函数，
    // 这里只做编排与错误包装（`?` 与 `ensure!` 的报错文字属于对应阶段）。
    let cap = capture_depth_segments(cfg, t_b_ci, intr, &mut grab, release)?;
    let (dw, dh) = (cap.dw, cap.dh);
    let view = ViewMeta {
        dw,
        dh,
        fw: cap.fw,
        fh: cap.fh,
        t_b_ci: &t_b_ci,
        intr,
    };
    let (z_mm, valid_n) = temporal_average(&cap.stats, cap.n_seg, dw, dh)?;
    let (z_median, z_smooth) = spatial_denoise(&z_mm, dw, dh);
    let (h_plane, below) = plane_height_field(
        &z_smooth,
        &view,
        &t_b_p,
        cfg.vision.camera.depth.below_base_exclude_mm,
    );
    trace_depth_stages(&cap.stats, &z_mm, &z_median, &z_smooth, &view);
    let dom = find_work_domain(cfg, &h_plane, &z_smooth, dw, dh)?;
    let dom = apply_domain_layers(cfg, &z_mm, &z_smooth, dom, dw, dh);
    let mask = mask_feature_circles(
        cfg,
        robot,
        &z_smooth,
        &view,
        &cap.cached_frames,
    );
    let (picks, sampled) = pick_sigma_min_pixels(
        &dom.label,
        dom.best_label,
        &z_mm,
        &mask.muted,
        &below,
        &cap.stats,
        &view,
    );
    let (out, out_sigma, samp_mask) = unproject_picked(
        &picks,
        &z_mm,
        &view,
        &t_b_p,
        cfg.vision.camera.depth.below_base_exclude_mm,
    );
    report_roi_efficiency(
        &out,
        &samp_mask,
        &mask.muted,
        &dom.label,
        dom.best_label,
        dom.best_n,
        sampled,
        dw,
        dh,
        cap.fw,
        cap.fh,
        cap.fdw,
        cap.fdh,
        valid_n,
    );
    ensure!(
        out.len() >= 3,
        "最大连通面抽稀后只剩 {} 个点，拟合不了面：把相机正对工件、避开反光/超量程区再试",
        out.len()
    );
    let quality = build_depth_quality(&cap, &z_mm, &z_smooth, dw, dh);
    // `unproject_picked` 已直接产出 `p` 系点云（识别链的唯一坐标系）
    Ok(DepthScan {
        points: out,
        t_b_p,
        t_b_ci,
        rough: mask.rough,
        pixel_dets: mask.pixel_dets,
        t_ci_p: mask.t_ci_p,
        quality,
        point_sigma_mm: out_sigma,
    })
}

/// 阶段 1：取帧 + 段内鲁棒均值（**流式**：一段取完就压成一张图）。
///
/// 白色板面的单帧深度噪声大（深度图上可见云状纹理）。降噪分两级，都在时域：
/// **段内鲁棒均值**剔飞点（MAD 剔离群后再平均），**段间平均**压随机噪声（√n）。
/// 帧数与分段数取 `vision.camera.depth.temporal_segments / frames_per_segment`。
fn capture_depth_segments<F, R>(
    cfg: &crate::config::AppConfig,
    t_b_ci: crate::vision::Iso,
    intr: &crate::config::CameraIntrinsics,
    grab: &mut F,
    release: R,
) -> Result<CapturedFrames>
where
    F: FnMut() -> Option<crate::vision::Frame>,
    R: FnOnce(),
{
    // ---- 取帧 + 段内鲁棒均值（**流式**：一段取完就压成一张图）----
    //
    // **流式**：不在内存里攒 n×m 帧，而是一段 m 帧取完就地做逐像素鲁棒均值，
    // 只保留这一张段结果图（约 8MB），原始帧随作用域释放。峰值内存从 `n×m` 帧降到 `m+n` 帧，
    // 帧数上限因此只受"取帧耗时"约束，不受内存约束。
    // 相机源按需打开，取完立刻还回去（预览线程还要用）。
    let n_seg_want = cfg.vision.camera.depth.temporal_segments.max(1);
    let m_seg_want = cfg.vision.camera.depth.frames_per_segment.max(1);
    // MAD 倍数阈值：`<= 0` 按 3.0（正态下约留 99.7%），配错时不至于把样本全剔光
    let mad_k = if cfg.vision.camera.depth.mad_k > 0.0 {
        cfg.vision.camera.depth.mad_k
    } else {
        3.0
    };
    // 配置写错（比如 100×100）按 `MAX_TOTAL_FRAMES` 上限截断，段数一起截，保证每段至少 1 帧。
    let total_want_cfg = n_seg_want * m_seg_want;
    if total_want_cfg > MAX_TOTAL_FRAMES {
        println!(
            "[深度] ⚠ 配置 {n_seg_want}×{m_seg_want} = {total_want_cfg} 帧超过上限 {MAX_TOTAL_FRAMES}\
             （取帧耗时护栏），本次按不超过 {MAX_TOTAL_FRAMES} 帧取（段内均分）"
        );
    }
    let total_want = total_want_cfg.min(MAX_TOTAL_FRAMES);
    // 段数、每段帧数：段数不超过总帧数，每段至少 1 帧（`m=1` 时段内没有中值，退化成单帧取样）
    let n_seg = n_seg_want.min(total_want).max(1);
    let m_seg = (total_want / n_seg).max(1);
    // 缓存前 `CACHE_N` 帧（整帧：gray + depth），供同批次的粗识别用；
    // 超过它的帧只服务降噪，不缓存（流式）。`CACHE_N` 不是降噪帧数——降噪帧数由
    // `temporal_segments × frames_per_segment` 决定（默认 3×10 = 30 帧）。
    let mut cached_frames: Vec<crate::vision::Frame> = Vec::with_capacity(CACHE_N);
    let mut meta: Option<(u32, u32, u32, u32)> = None; // w,h,dw,dh
    let mut dw = 0usize;
    let mut dh = 0usize;
    // **源**分辨率（相机实际吐出的深度图尺寸）；`(dw, dh)` 是**工作**分辨率。
    // 两者只在"深度图是 2×2 复制放大"时不同（见下面的 `dup2x`）。
    let mut src_w = 0usize;
    let mut src_h = 0usize;
    // 深度图是否为 2×2 复制放大：命中时 `(dw, dh) = (src_w/2, src_h/2)`，逐帧先降采样再进降噪。
    let mut dup2x = false;
    // 每段的逐像素时域统计（鲁棒均值 / 尺度 / 有效帧 / 飞点帧）
    let mut stats: Vec<SegmentStats> = Vec::with_capacity(n_seg);
    let mut got_total = 0usize;
    let mut trace_raw_written = false;
    // 帧级质量统计（逐帧有效点数/均值/标准差），写入 DepthQuality 供帧级反馈使用
    let mut frame_valid_px: Vec<u32> = Vec::with_capacity(CACHE_N);
    let mut frame_mean_z: Vec<f32> = Vec::with_capacity(CACHE_N);
    let mut frame_std_z: Vec<f32> = Vec::with_capacity(CACHE_N);
    for _seg in 0..n_seg {
        let mut frames: Vec<Vec<f64>> = Vec::with_capacity(m_seg);
        for _ in 0..m_seg {
            let Some(f) = grab() else { continue };
            if cached_frames.len() < CACHE_N && !f.gray.is_empty() {
                cached_frames.push(f.clone());
            }
            let Some(d) = &f.depth else { continue };
            let (fdw, fdh) = (f.depth_w as usize, f.depth_h as usize);
            if fdw == 0 || fdh == 0 || d.len() < fdw * fdh {
                continue;
            }
            if !trace_raw_written {
                trace_raw_written = true;
                let d_f: Vec<f64> = d.iter().map(|&v| v as f64).collect();
    crate::trace::stage_raw_u16("step_01_raw", &d_f, fdw, fdh, true);
                // 01 原始帧的 3D 点云（原始深度 0.1mm → mm，4 px 网格反投影）
                {
                    let d_mm: Vec<f64> = d_f.iter().map(|&v| v * 0.1).collect();
                    let (fw0, fh0) = if f.w == 0 || f.h == 0 { (fdw as u32, fdh as u32) } else { (f.w, f.h) };
                    let raw_view = ViewMeta {
                        dw: fdw,
                        dh: fdh,
                        fw: fw0,
                        fh: fh0,
                        t_b_ci: &t_b_ci,
                        intr,
                    };
                    trace_cloud_from_depth("step_01_raw", &d_mm, &raw_view);
                }
            }
            if meta.is_none() {
                meta = Some((f.w, f.h, f.depth_w, f.depth_h));
                src_w = fdw;
                src_h = fdh;
                dw = fdw;
                dh = fdh;
                // 用**第一帧**判一次就锁住：相机不会中途改变放大方式。
                // 判出来是复制品就一路按真实像素走（`win`/`STEP` 的 px 口径随之变成真实像素）。
                if let Some((nw, nh)) = detect_2x2_dup(d, fdw, fdh) {
                    println!(
                        "[深度] ⚠ 深度图是 **2×2 复制放大**（{fdw}×{fdh} 的四相位同值率 ≥{:.0}%）：\
                         真实独立样本只有 {nw}×{nh}。后续按真实分辨率处理——\
                         `scan_step_window_px` / 抽稀步长的 px 口径因此都指**真实像素**",
                        100.0 * DUP2X_HIT
                    );
                    dup2x = true;
                    dw = nw;
                    dh = nh;
                }
            }
            // 尺寸与首帧不一致的帧直接丢：相机不支持中途改流，真变了说明配置被动过
            if fdw != src_w || fdh != src_h {
                continue;
            }
            let raw: std::borrow::Cow<'_, [u16]> = if dup2x {
                std::borrow::Cow::Owned(downsample_2x(d, fdw, fdh))
            } else {
                std::borrow::Cow::Borrowed(&d[..])
            };
            let mapped: Vec<f64> = raw
                .iter()
                .map(|&r| {
                    let z = r as f64 * crate::vision::frame::DEPTH_UNIT_MM;
                    if (100.0..=3000.0).contains(&z) { z } else { 0.0 }
                })
                .collect();
            {
                let mut n = 0u32;
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                for &z in &mapped {
                    if z > 0.0 {
                        n += 1;
                        s += z;
                        s2 += z * z;
                    }
                }
                let mean = if n > 0 { s / n as f64 } else { 0.0 };
                let var = if n > 1 { (s2 / n as f64 - mean * mean).max(0.0) } else { 0.0 };
                frame_valid_px.push(n);
                frame_mean_z.push(mean as f32);
                frame_std_z.push(var.sqrt() as f32);
            }
            frames.push(mapped);
        }
        got_total += frames.len();
        // 首帧还没取到（相机没起来）时连尺寸都没有，这一段直接跳过；正常情况第一段就能锁尺寸
        if dw == 0 || dh == 0 {
            continue;
        }
        // 段内逐像素**鲁棒均值**（MAD 剔除离群后再平均）。**过半判据用计划帧数 `m_seg`**
        // （不是实际取到的帧数）：丢帧时这一段的可信度就该先掉下来，而不是"只取到两帧也照样算"。
        let seg = segment_robust_stats(&frames, m_seg, mad_k, dw, dh);
        crate::trace::stage_raw_u16("step_02_seg", &seg.map, dw, dh, true);
        stats.push(seg);
        // `frames` 在这里离开作用域 —— 本段 m 帧原始深度立刻释放，不累积到整条链路
    }
    // 帧取齐、段内鲁棒均值压完 → 立刻把相机源还回去（后面全是纯计算，不占相机；
    // 预览线程与 `run_detect` 都不会被这段计算挡住）。离线调用传的是空闭包。
    release();
    // 彩色/深度分辨率只用于下面那行统计打印；`dw`/`dh` 是首帧锁定后的 usize 版本。
    let (fw, fh, fdw, fdh) =
        meta.context("相机的深度流没有出帧：检查 `vision.camera.depth` 是否启用、相机是否被占用")?;
    // 兜底：没有彩色分辨率（w/h 为 0，如只有深度的源）时按深度分辨率等比例，避免
    // `u = bx * fw / dw` 恒等 0 → 所有点沿同一条射线退化成一条直线
    let (fw, fh) = if fw == 0 || fh == 0 { (fdw, fdh) } else { (fw, fh) };
    ensure!(got_total > 0, "没有取到任何带深度的帧");
    // 计划取帧数是 `n_seg × m_seg`（`total_want` 可能除不尽，例如 32/3 → 每段 10 帧 = 30），
    // 判据不能拿 `total_want` 比，否则每次都会误报"相机丢帧"。
    let planned_frames = n_seg * m_seg;
    if got_total < planned_frames {
        println!(
            "[深度] ⚠ 只取到 {got_total}/{planned_frames} 帧（相机丢帧），仍按 {n_seg} 段 × {m_seg} 帧降噪"
        );
    }
    println!(
        "[深度] 时域降噪（流式）：{n_seg} 段 × {m_seg} 帧（配置 {n_seg_want}×{m_seg_want}，\
         实取 {got_total} 帧、{}/{} 段可用）—— 段内 MAD 定尺度(k={mad_k:.1}) → Huber 加权平均 → 段间平均 → 3×3 空间中值",
        stats.len(),
        n_seg
    );
    Ok(CapturedFrames {
        dw,
        dh,
        fw,
        fh,
        fdw,
        fdh,
        n_seg,
        stats,
        cached_frames,
        frame_valid_px,
        frame_mean_z_mm: frame_mean_z,
        frame_std_z_mm: frame_std_z,
    })
}

/// 阶段 1 的一半：**段内**逐像素时域统计（中位/MAD 定尺度 → Huber IRLS 位置估计）。
///
/// 过半判据用**计划帧数** `m_seg` 而不是实际取到的帧数：丢帧时这一段的可信度就该先掉下来，
/// 而不是"只取到两帧也照样算"。`map` 为 0 表示该像素本段无效。
fn segment_robust_stats(
    frames: &[Vec<f64>],
    m_seg: usize,
    mad_k: f64,
    dw: usize,
    dh: usize,
) -> SegmentStats {
    let mut seg = SegmentStats {
        map: vec![0.0f64; dw * dh],
        sigma: vec![0.0f32; dw * dh],
        valid: vec![0u16; dw * dh],
        fly: vec![0u16; dw * dh],
    };
    let mut buf: Vec<f64> = Vec::with_capacity(frames.len());
    for idx in 0..dw * dh {
        buf.clear();
        for f in frames {
            let v = f[idx];
            if v > 0.0 {
                buf.push(v);
            }
        }
        seg.valid[idx] = buf.len() as u16;
        if buf.len() * 2 >= m_seg {
            // 生产中位/MAD 定尺度 → Huber IRLS 位置估计；同时输出内点尺度、内点数、飞点数
            let est = robust_estimate(&mut buf, mad_k, crate::vision::frame::DEPTH_UNIT_MM, true);
            seg.map[idx] = est.mean;
            seg.sigma[idx] = est.sigma as f32;
            seg.fly[idx] = est.n_fly as u16;
        }
    }
    seg
}

/// 阶段 2：段间逐像素平均 → 基础深度图（`0` = 无效 / 超量程）。
fn temporal_average(
    stats: &[SegmentStats],
    n_seg: usize,
    dw: usize,
    dh: usize,
) -> Result<(Vec<f64>, usize)> {
    // ---- 1.4) 段间逐像素平均 → 基础深度图（`0` = 无效 / 超量程）----
    //
    // 段内鲁棒均值只留下"每段一个代表值"，随机噪声已经在段内压过 √m；把 n 段代表值平均
    // 再压 √n。**顺序不能倒**：平均不是鲁棒估计，先平均会被单个飞点把整段拉偏。
    // 段间同样过半数：`n=3` 至少 2 段有效；`n=1` 退化成"这一帧有值就用"（老行为）。
    let mut z_mm = vec![0.0f64; dw * dh];
    let mut valid_n = 0usize;
    let mut buf: Vec<f64> = Vec::with_capacity(stats.len());
    for idx in 0..dw * dh {
        buf.clear();
        for st in stats {
            let v = st.map[idx];
            if v > 0.0 {
                buf.push(v);
            }
        }
        if buf.len() * 2 >= n_seg {
            z_mm[idx] = buf.iter().sum::<f64>() / buf.len() as f64;
            valid_n += 1;
        }
    }
    ensure!(
        valid_n > 0,
        "这一帧没有任何有效深度（检查 `vision.camera.depth`、视距与反光）"
    );
    crate::trace::stage_raw_u16("step_03_avg", &z_mm, dw, dh, true);
    Ok((z_mm, valid_n))
}

/// 阶段 3：**空间**降噪——中值去孤立飞点 + 半径 2px 的保边双边。
fn spatial_denoise(z_mm: &[f64], dw: usize, dh: usize) -> (Vec<f64>, Vec<f64>) {
    // ---- 1.5) 只做 3×3 中值去噪（**不补洞**）----
    //
    // 顺序很重要：先补洞再判边缘，等于拿"填出来的高度"去判断边界——背景会被填成工件面高度、
    // 整幅画面连成一片（现场网格铺满全屏就是这么来的）。补洞放到最大域确定之后（第 3 步）。
    // 先 3×3 中值去孤立飞点，再做半径 2px 的保边双边加权（空间 σ=1.5px、值域 σ=2.5mm），
    // 对跨台阶边界用值域核截断，避免把背景/桌面深度混到工件面上。
    let z_median = median_fill(z_mm, dw, dh);
    crate::trace::stage_raw_u16("step_04_median", &z_median, dw, dh, true);
    let z_smooth = depth_bilateral(&z_median, dw, dh);
    crate::trace::stage_raw_u16("step_05_bilateral", &z_smooth, dw, dh, true);
    (z_median, z_smooth)
}

/// 单位位姿的 7 元写法（`x,y,z,qx,qy,qz,qw`）：点云已在 `p` 系时，拟合链用它在 `p` 系里建参数域，
/// `Surface.t_b_p` 由调用方覆写成真实基准面位姿。
pub const IDENTITY_POSE7: [f64; 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// 阶段 4：把平滑深度图转到基准面——`h` = 到基准面的有符号高度（mm，0 = 无深度）。
///
/// 返回 `(h_plane, below)`：`h_plane` 是高度场（基准面下 >10mm 的像素已置 0，供台阶墙/域识别用）；
/// `below[i] == true` 表示该像素原始高度 `h < −5mm`（地面、远处背景、负向飞点），
/// 下游**点云反投影**用它把这批像素排除（`pick_sigma_min_pixels`），否则 `z_mm` 仍有效，
/// 会以 b 系 z≈−16mm 的形态混进融合点云。
fn plane_height_field(
    z_smooth: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
    below_mm: f64,
) -> (Vec<f64>, Vec<bool>) {

    // ---- 2) 转到基准面：`h` = 到基准面的有符号高度 ----
    //
    // 分带与选域一律在 `h` 上做，不在相机深度上做：斜视时深度图里那条线性倾斜被基准面
    // 吸收掉，判据的单位也变成物理毫米（与视距、分辨率无关）。反投影仍用原始相机深度。
    let mut h_plane = height_above_plane(z_smooth, m, t_b_p);
    // **工件不可能低于基准面**：h < −5mm 的点（地面、远处背景、负向飞点）先当无效，
    // 不进入后面的台阶/域识别。它们会把自适应跳变量里的 P2 拉到几百毫米外，
    // `0.4×跨度` 直接撞配置上限，自适应等于失效（R33-13 实测 h P2=−679mm → jump 永远是 15mm）。
    // 留 10mm 余量给基准面噪声与工件负向起伏；置 0 即"无深度"，`adaptive_jump_traced`
    // 与 `depth_step_wall` 都会跳过它。
    let mut below = vec![false; m.dw * m.dh];
    let mut below_n = 0usize;
    for (i, v) in h_plane.iter_mut().enumerate() {
        if *v < below_mm {
            *v = 0.0;
            below[i] = true;
            below_n += 1;
        }
    }
    if below_n > 0 {
        println!(
            "[深度] 剔除低于基准面 {below_mm:.0}mm 的点：{below_n} 个（占全帧 {:.1}%，置为无深度、不参与域识别）",
            100.0 * below_n as f64 / (m.dw * m.dh).max(1) as f64
        );
    }
    {
        let mut hv: Vec<f64> = h_plane.iter().copied().filter(|&v| v != 0.0).collect();
        if !hv.is_empty() {
            hv.sort_by(cmp_f64);
            println!(
                "[深度] 基准面高度（已剔 h<{below_mm:.0}mm）：有效 {n} 点，h {lo:.1}~{hi:.1}mm（P2 {p2:.1} / P50 {p50:.1} / P98 {p98:.1}）",
                n = hv.len(),
                lo = hv[0],
                hi = hv[hv.len() - 1],
                p2 = hv[((hv.len() - 1) as f64 * 0.02) as usize],
                p50 = hv[hv.len() / 2],
                p98 = hv[((hv.len() - 1) as f64 * 0.98) as usize],
            );
        }
    }

    crate::trace::stage_raw_u16("step_06_height", &h_plane, m.dw, m.dh, true);
    (h_plane, below)
}

/// 阶段 4 的收尾：02–06 每步的 3D 点云埋点（同 4 px 网格反投影到 `b` 系米；
/// 06 高度图不是深度值，沿用 `z_smooth` 反投影）。
fn trace_depth_stages(
    stats: &[SegmentStats],
    z_mm: &[f64],
    z_median: &[f64],
    z_smooth: &[f64],
    m: &ViewMeta,
) {
    // 02–06 每步的 3D 点云（同 4 px 网格反投影到 b 系米；06 高度图不是深度值，沿用 z_smooth 反投影）
    if let Some(last) = stats.last() {
        trace_cloud_from_depth("step_02_seg", &last.map, m);
    }
    trace_cloud_from_depth("step_03_avg", z_mm, m);
    trace_cloud_from_depth("step_04_median", z_median, m);
    trace_cloud_from_depth("step_05_bilateral", z_smooth, m);
    trace_cloud_from_depth("step_06_height", z_smooth, m);
}

/// 阶段 5：台阶墙 + 四方向射线扫描取域（域选不出来时按 `3/4 → 2/4 → 1/4` 逐档收紧重扫，
/// 连同初值一共 4 次尝试）。
fn find_work_domain(
    cfg: &crate::config::AppConfig,
    h_plane: &[f64],
    z_smooth: &[f64],
    dw: usize,
    dh: usize,
) -> Result<WorkDomain> {
    // ---- 2.3) 窗口累积差找台阶（墙）----
    //
    // 判据是 `|h(i+W) − h(i)| > 跳变量`，不是相邻像素差：深度边缘的过渡被相机飞点与
    // D2C 对齐摊开到 5~20 像素，相邻一阶差只剩 1~4mm，固定阈值抓不住；窗口累积差判的是
    // "这一段总共跨了多少"，与过渡带多宽无关，陡台阶与缓过渡都能触发。
    //
    // 窗口只负责**判定**，落点是窗口内梯度最大处的 **1px**；外面再套 1px 膨胀把锯齿缝补上
    // （落点逐行独立，噪声会让相邻行差 2px 以上，不补就闭合不了、域选空）。
    //
    // **跳变量自适应**：固定值只对"工件高出背景 ≥ 该值"的场合成立。工件自身起伏 20mm 时，
    // 15mm 会把曲面切出假墙、把完整工件劈成两块（离线实测 22492 → 6377px，跌破 5% 面积门槛）。
    // 自适应把初值绑在**本帧实际落差**上：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置值之间。
    // 域选择失败时把跳变按 `× 3/4 → × 2/4 → × 1/4` 逐档收紧再扫（含初值共 4 次尝试），
    // 见下面的重扫循环。
    let win = cfg.vision.camera.depth.scan_step_window_px.max(1);
    let jump_cap = cfg.vision.camera.depth.scan_step_jump_mm;
    let (jump0, jump_how) = if cfg.vision.camera.depth.scan_step_jump_auto {
        adaptive_jump_traced(h_plane, jump_cap)
    } else {
        (jump_cap, format!("自适应已关（`scan_step_jump_auto=false`），固定取配置值 {jump_cap:.1}mm"))
    };
    println!("[深度] 跳变量：{jump0:.1}mm —— {jump_how}");
    let shrink = cfg.vision.camera.depth.domain_shrink_frac;

    // ---- 2.4) 内部区域：**四方向射线扫描 + 选域** ----
    //
    // 每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
    //
    // **为什么不用 flood fill**：那要求墙连成闭环。工件表面噪声大时（σ_z 十几毫米）判据会在
    // 工件内部制造大量假墙，把内部切成几百个碎块，flood fill 拿到的内部只剩画面的一两个百分点。
    // 射线扫描**根本不看内部**——它只找每行/列最外侧那道墙，假墙都在内侧，不参与判断。
    //
    // **边界沿外轮廓走**：每行的落点取该行最外侧的墙，随行连续变化，所以得到的是轮廓而不是矩形；
    // 深度图清晰时贴着工件边缘，噪声只会让边界带锯齿。
    //
    // **唯一的形状失真在凹处**：工件有凹口时，只要该行左右、该列上下都有实体，凹口内仍会满足
    // 四方向约束而被算进来——结果近似凸包。凸形工件不受影响。
    //
    // **整段放在特征预检之前**：域选不出来，后面的挖洞、反投影、拟合全都没有意义，而特征
    // 检测要跑一遍 3.3 的流程（现场约 6 秒）。先确认域合格再跑，不合格立刻退出。
    //
    // **域收缩在扫描内部一次做完**（`shrink`）：逐行把 `left/right`、逐列把 `top/bottom`
    // 各内缩同样多的像素，所以拿到的域**天生不含墙两侧那圈过渡带**，下游（反投影、ROI
    // 有效率、补细缝、拟合）一次全部受益，且不额外遍历。边界处一个像素同时收到前景与背景
    // 的反射，是飞点最密的地方；把它排除掉改善的是**常数偏置**（离线：1.05 → 0.04mm），
    // 不是 rms——所以别指望它把 rms 压下去。
    //
    // **失败回退**：`jump` 定得太高墙就太稀、太低就假墙太多，两头都会让域选不出来。
    // 所以判失败（没围出内部 / 无满足面积门槛的域）时把 `jump` 按 `3/4`、`2/4`、`1/4`
    // 逐档收紧重扫（含初值共 4 次），并把每次的墙占比一起打出来——单看一次的失败信息
    // 分不清"墙太稀"还是"墙太碎"。逐档收紧而不是一次跳到底：跳变越低墙越密（假墙越多），
    // 但越能抓住被噪声摊开的缓过渡台阶，先看紧一档够不够，再决定要不要继续降。
    let mut tries: Vec<DomainTry> = Vec::with_capacity(4);
    let mut jump_used = jump0;
    let mut picked: Option<DomainPick> = None;
    // 定案那次的墙图，给域内分层用（"两层交界是否落在台阶墙上"是它的核心判据）
    let mut wall_used: Option<Vec<bool>> = None;
    for k in 0..4 {
        // k=0 原值、k=1 ×3/4、k=2 ×2/4、k=3 ×1/4
        let jump_try = jump0 * (4 - k) as f64 / 4.0;
        // 本档与初值相同时（`jump0` 极小）省掉后续尝试却仍要报告，所以用 `> 1e-9` 判重
        if k > 0 && (jump_try - jump0).abs() <= 1e-9 {
            break;
        }
        // 台阶墙**判断**（1px 落点）与**剔除修补**分两步留 trace：前端页签 A 能直接对比
        // "判出来的墙"和"修完的墙"，缺口在原始图上一眼可见，不用猜是哪一步动的手。
        let wall_judged = depth_step_wall(h_plane, dw, dh, win, jump_try);
        // 修复直接从 **1px 落点**开始：内部先 8 邻域扩张到 3px、再细化剪枝，
        // 扩张这一步就是用来吸掉"逐行独立落点"之间的 1~2px 缝，不需要外面先膨胀一次。
        let (wall, rep) = repair_walls(h_plane, &wall_judged, dw, dh, jump_try, win);
        let n_wall = wall.iter().filter(|&&b| b).count();
        let (inside, margin) = ray_scan_domain(&wall, dw, dh, shrink);
        let n_inside = inside.iter().filter(|&&b| b).count();
        let (label, _max_label, _max_n) = label_components(&inside, dw, dh);
        let n_dom = label.iter().copied().max().unwrap_or(0);
        let (best_label, best_n) = pick_work_domain(&label, z_smooth, dw * dh, n_dom);
        let ok = n_inside > 0 && best_n >= 9;
        println!(
            "[深度] 台阶/域（第 {} 次）：窗口 {win}px、跳变 >{jump_try:.1}mm、收缩 {shrink_pct:.1}%\
             （{mx}×{my}px）→ 墙 {n_wall} 像素（{wpct:.1}%）、内部 {n_inside} 像素、域 {n_dom} 个、\
             最大 {best_n} 像素（{bpct:.1}% 全帧）{verdict}",
            k + 1,
            shrink_pct = 100.0 * shrink,
            mx = margin[0],
            my = margin[1],
            wpct = 100.0 * n_wall as f64 / (dw * dh).max(1) as f64,
            bpct = 100.0 * best_n as f64 / (dw * dh).max(1) as f64,
            verdict = if ok { "" } else { " → 判失败" }
        );
        if rep.dropped > 0 || rep.links > 0 {
            println!(
                "[深度] 墙修复（第 {} 次）：段 {}（剔假墙 {} = 无落差 {} + 太短 {}）、端点 {}、\
                 补缺口 {} 处、仍悬空 {}",
                k + 1,
                rep.segs,
                rep.dropped,
                rep.dropped_flat,
                rep.dropped_short,
                rep.ends,
                rep.links,
                rep.dangling
            );
        }
        tries.push(DomainTry { jump: jump_try, n_wall, n_inside, n_dom, best_n });
        if ok {
            jump_used = jump_try;
            // 分层判据看的仍是**全量**墙：早停墙只剩最外侧边界，内部两层交界不在墙上。
            wall_used = Some(wall.clone());
            picked = Some(DomainPick { label, best_label, best_n });
            trace_domain_stages(dw, dh, &wall_judged, &wall, &inside, &rep);
            break;
        }
        if k + 1 < 4 {
            println!(
                "[深度] 跳变 {jump_try:.1}mm 选不出工作面 → 降到 {:.1}mm（× {}/4）再扫一次",
                jump0 * (3 - k) as f64 / 4.0,
                3 - k
            );
        }
    }
    let picked = match picked {
        Some(p) => p,
        None => {
            // 四档都失败：把每次的四个指标并排打出来，这样才能判断往哪个方向调。
            let detail = tries
                .iter()
                .map(|t| {
                    format!(
                        "jump {:.1}mm → 墙 {:.2}% / 内部 {} / 域 {} / 最大域 {}px",
                        t.jump,
                        100.0 * t.n_wall as f64 / (dw * dh).max(1) as f64,
                        t.n_inside,
                        t.n_dom,
                        t.best_n
                    )
                })
                .collect::<Vec<_>>()
                .join("；");
            anyhow::bail!(
                "{} 档台阶判据都选不出工作面（窗口 {win}px、收缩 {:.1}%，全帧 {dw}×{dh}）：\n        \
                 {detail}\n        \
                 判据：① 必须围出内部区域（每行/每列都得有墙）；② 最大域面积 ≥ 5% 全帧、≥ 9 像素。\n        \
                 排查：墙占比 < 0.5% 说明跳变量太高（判据跨不过去）——把 `scan_step_jump_mm` 调小，\
                 或确认 `scan_step_jump_auto` 是开的；墙占比 > 8% 但域碎成几百块说明假墙太多\
                 （工件表面噪声主导），先解决材质/照明而不是继续调判据；\
                 域贴到画面四边说明工件没被相机覆盖完。",
                tries.len(),
                100.0 * shrink
            )
        }
    };
    let n_wall = tries.last().map(|t| t.n_wall).unwrap_or(0);
    Ok(WorkDomain {
        label: picked.label,
        best_label: picked.best_label,
        best_n: picked.best_n,
        wall: wall_used.unwrap_or_else(|| vec![false; dw * dh]),
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
    })
}

/// 阶段 5 的三组埋点：台阶墙原始落点（`07a`）→ 剔除修补后（`07b`）→ 射线域掩膜（`08`）。
fn trace_domain_stages(
    dw: usize,
    dh: usize,
    wall_judged: &[bool],
    wall: &[bool],
    inside: &[bool],
    rep: &WallRepair,
) {
    let n = |m: &[bool]| m.iter().filter(|&&b| b).count();
    crate::trace::stage_mask_raw("step_07a_wall", wall_judged, dw, dh);
    crate::trace::stage_json(
        "step_07a_wall",
        serde_json::json!({
            "n_wall": n(wall_judged),
            "width": dw, "height": dh,
            "note": "台阶墙判据的原始 1px 落点（未膨胀、未修补；缺口在这一步就能看到）"
        }),
    );
    crate::trace::stage_mask_raw("step_07b_wall_fix", wall, dw, dh);
    crate::trace::stage_json(
        "step_07b_wall_fix",
        serde_json::json!({
            "n_wall": n(wall),
            "segments": rep.segs, "dropped": rep.dropped,
            "dropped_flat": rep.dropped_flat, "dropped_short": rep.dropped_short,
            "ends": rep.ends, "links": rep.links, "dangling": rep.dangling,
            "width": dw, "height": dh,
            "note": "剔除假墙（无落差/太短）后把端点按最短距离连回闭环，再膨胀到 2px"
        }),
    );
    crate::trace::stage_mask_raw("step_08_domain", inside, dw, dh);
    crate::trace::stage_json(
        "step_08_domain",
        serde_json::json!({"n_domain": n(inside), "width": dw, "height": dh, "note": "射线域掩膜（原始 0/1 u8 见同名 .u8）"}),
    );
}

/// 阶段 6：域内分层（剔掉混进域内的背景/桌面）+ 细缝补齐，并打印"外轮廓定案"。
fn apply_domain_layers(
    cfg: &crate::config::AppConfig,
    z_mm: &[f64],
    z_smooth: &[f64],
    dom: WorkDomain,
    dw: usize,
    dh: usize,
) -> WorkDomain {
    let WorkDomain {
        mut label,
        mut best_label,
        wall,
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
        ..
    } = dom;
    // 域内分层：域选择只保证"墙之间"，不保证"墙之间只有工件"。这里把混进来的
    // 背景/桌面按 z 分层剔掉（判据与取舍见 `split_domain_layers` 的函数头）。
    let wall_used = wall;
    let (bl, best_n, n_dom, layer_note) = split_domain_layers(
        z_smooth,
        &wall_used,
        &mut label,
        best_label,
        dw,
        dh,
        cfg.vision.camera.depth.domain_layer_gap_mm,
        cfg.vision.camera.depth.domain_layer_min_keep,
    );
    best_label = bl;
    if let Some(note) = &layer_note {
        println!("[深度] 域内分层：{note}");
    }
    crate::trace::stage_json(
        "step_09_layers",
        serde_json::json!({
            "n_dom": n_dom,
            "best_n": best_n,
            "layer_note": layer_note.clone().unwrap_or_default(),
            "note": "域内分层后的最终域（label==best_label，掩膜见 step_09_layers.png）",
        }),
    );
    // 内部仍可能有 1~2 像素的窄缝，按 8 邻域再补一遍
    let filled_seam = fill_domain_holes(z_mm, &mut label, best_label, dw, dh);
    // 真正用于抽稀/反投影的域掩膜（`label == best_label`，分层与补缝之后）
    {
        let m: Vec<bool> = label.iter().map(|&v| v == best_label).collect();
        crate::trace::stage_mask_raw("step_09_layers", &m, dw, dh);
    }
    println!(
        "[深度] 外轮廓定案：jump {jump_used:.1}mm（配置上限 {jump_cap:.1}）、墙 {n_wall} 像素、\
         域 {n_dom} 个、最大 {best_n} 像素（{:.1}% 全帧）、细缝补 {filled_seam} 像素{}",
        100.0 * best_n as f64 / (dw * dh).max(1) as f64,
        if (jump_used - jump0).abs() > 1e-9 {
            format!("——**已回退**（初值 {jump0:.1}mm 失败）")
        } else {
            String::new()
        }
    );
    // 调试落图：域掩膜（`DSH_DOMAIN_DUMP=<目录>`，格式同 `dump_mask`）
    if std::env::var_os("DSH_DOMAIN_DUMP").is_some() {
        let m: Vec<bool> = label.iter().map(|&l| l == best_label).collect();
        dump_mask_to("DSH_DOMAIN_DUMP", "dom_workface", &m, dw, dh, None);
    }
    WorkDomain {
        label,
        best_label,
        best_n,
        wall: wall_used,
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
    }
}

/// 阶段 7：用**同一批帧**的粗识别结果做像素域掩膜，把螺钉头/凸台整圈挖掉。
fn mask_feature_circles(
    cfg: &crate::config::AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    z_smooth: &[f64],
    m: &ViewMeta,
    cached_frames: &[crate::vision::Frame],
) -> FeatureMask {
    // ---- 2.5) RGB 特征掩膜：检出的小块整块挖掉 ----
    //
    // 螺钉头/凸台比工作面近 ~3mm，但**现有判据拦不住**：台阶判据的跳变量远大于 3mm，
    // 它们会一路进到点云里把面顶起来。
    //
    // 这里用**像素域**的检出（不需要面，没有循环依赖，首件就能用）：把那一圈深度置 0，
    // 后续连通/反投影自然跳过，等于在面上留个洞，交给 NURBS 的 Laplace 去补。
    //
    // 掩膜一律**包成圆**（不是原始六边形/十字轮廓）：轮廓边缘常有飞点与无效像素，
    // 贴着形状挖会把残留留在点云里。半径 = `外接圆(等效半径×1.5) + 外扩`。
    //
    // **不用深度自己做凸起检测**：深度噪声会让"不该挖的地方"被挖；而识不出特征的位置
    // 本来也没有障碍可言，直接当工作面的一部分更安全。
    let mut masked_px = 0usize;
    // 被掩膜挖掉的像素：**只在反投影阶段跳过**。单独一张表，不改动原始深度与高度图。
    // 分带（2.3）与连通域（2.4）都在掩膜之前就算完了，所以域选择不受掩膜影响。
    let mut muted = vec![false; m.dw * m.dh];
    // ---- 2.6) 用**同一批帧**的粗识别结果挖洞 ----
    //
    // 全局只有这一次取帧：灰度帧已经缓存下来，这里交给 `3.3` 的识别流程
    // （多帧 + 板区排除 + 帧数/尺寸筛查）拿圆，再按圆挖深度像素。
    //
    // 掩膜排在**域选择之后**：`muted` 只在反投影阶段生效，不参与墙与连通域，所以域选择
    // 不依赖它；放这里是为了域不合格时能更早退出，不必先等这 6 秒的检测跑完。
    let mut rough = Vec::new();
    // 像素域检出：与 `rough` 同源，但**不过面**。多视位融合后按新面重投影用它，
    // 单视位仍用 `rough`（旧面 → 新面重投一次即可）。
    let mut pixel_dets = Vec::new();
    let mut t_ci_p = na::Isometry3::identity();
    if !cached_frames.is_empty() {
        // 粗识别要读"工序文件 + 板区 + 3.3 的筛查"，走 `run_detect`；它只在**没给位姿**时才用
        // 机器人句柄。这里一律把取帧时刻的 `t_b_ci` 传下去，所以句柄只做参数占位——
        // 离线/仿真调用（`robot = None`）因此可以跳过掩膜而其余步骤完全一致。
        match crate::vision::obs_session::run_detect(
            cfg,
            robot,
            &crate::vision::feature_detect::FeatureKind::ALL,
            crate::vision::obs_session::DetectMode::DryRun,
            // 3.2 用 `config.vision.detect.backend` 的默认后端（默认神经网络）
            None,
            Some(cached_frames),
            // 位姿与深度点云同一个（取帧时刻），不再让 `run_detect` 另读一次：
            // 降噪/落 trace/扫描要几十~几百毫秒，臂在动时两次读会错位。
            Some(*m.t_b_ci),
        ) {
            Ok((obs, pose, pix)) => {
                rough = obs;
                t_ci_p = pose;
                pixel_dets = pix;
            }
            Err(e) => println!("[面] 粗识别失败（{e:#}）：本批不做掩膜，按裸点云建面"),
        }
    }
    // 尺度兜底：个别检出没有可信的物方半径时，用本帧有效深度的**中位数**反推 px/mm。
    // 固定常数（2.5）只在视距约 225mm 时接近；换视距后掩膜半径会整体偏大/偏小。
    let z_ref_mm = {
        let mut vals: Vec<f64> = z_smooth.iter().filter(|&&v| v > 0.0).copied().collect();
        vals.sort_by(cmp_f64);
        if vals.is_empty() { 0.0 } else { vals[vals.len() / 2] }
    };
    // 掩膜用**像素域检出**，不用投影后的 `rough`：`rough` 是按旧面投出来的，
    // 面过期时整片落在域外被丢弃（现场日志"丢弃 197 个"），挖洞就一起失效了。
    // 挖洞只关心"这一帧图像上哪里有螺钉/孔"，与面无关。
    let circles: Vec<(f64, f64, f64)> = pixel_dets
        .iter()
        .map(|o| {
            let r_px = o.radius_px.unwrap_or(0.0);
            let px_per_mm = if z_ref_mm > 0.0 { m.intr.fx / z_ref_mm } else { 2.5 };
            let r_min = cfg.vision.screw.mask_min_radius_mm * px_per_mm;
            let dilate = cfg.vision.screw.mask_dilate_mm * px_per_mm;
            (o.u_px, o.v_px, r_px.max(r_min) * 1.5 + dilate)
        })
        .collect();
    if !cfg.vision.screw.mask_enable && !circles.is_empty() {
        println!(
            "[深度] 掩膜已关闭（`vision.screw.mask_enable=false`）：{} 个检出不做挖洞，按裸点云建面",
            circles.len()
        );
    }
    if cfg.vision.screw.mask_enable && !circles.is_empty() {
        let sx = m.dw as f64 / m.fw.max(1) as f64;
        let sy = m.dh as f64 / m.fh.max(1) as f64;
        for &(cu_c, cv_c, r_c) in &circles {
            let cu = cu_c * sx;
            let cv = cv_c * sy;
            let rx = (r_c * sx).max(1.0);
            let ry = (r_c * sy).max(1.0);
            let x0 = ((cu - rx).floor().max(0.0)) as usize;
            let x1 = ((cu + rx).ceil() as i64).clamp(0, m.dw as i64 - 1) as usize;
            let y0 = ((cv - ry).floor().max(0.0)) as usize;
            let y1 = ((cv + ry).ceil() as i64).clamp(0, m.dh as i64 - 1) as usize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let nx = (x as f64 - cu) / rx;
                    let ny = (y as f64 - cv) / ry;
                    if nx * nx + ny * ny <= 1.0 && z_smooth[y * m.dw + x] > 0.0 && !muted[y * m.dw + x] {
                        muted[y * m.dw + x] = true;
                        masked_px += 1;
                    }
                }
            }
        }
        println!(
            "[深度] 掩膜挖洞：{} 个检出（多帧同一特征会重复计入，重复挖是幂等的），\
             累计挖掉 {masked_px} 个深度像素",
            circles.len()
        );
    }
    FeatureMask { muted, rough, pixel_dets, t_ci_p }
}

/// 阶段 8：4×4 块内按 σ̂ 最小选一个代表像素（覆盖优先，质量择优）。
///
/// 返回 `(选中的像素下标, 采样块数)`；`sampled` 是**块数**（每个 4×4 块都计一个，
/// 无论块内有没有合格像素），用于报告"抽稀 N → 反投影 M"。
fn pick_sigma_min_pixels(
    label: &[u32],
    best_label: u32,
    z_mm: &[f64],
    muted: &[bool],
    below_base: &[bool],
    stats: &[SegmentStats],
    m: &ViewMeta,
) -> (Vec<(usize, f32)>, usize) {
    // ---- 3) 只反投影外轮廓内的真实深度点（保覆盖的质量优先抽稀）----
    // 4×4 块覆盖不变（640×400 上最多约 1.6 万个采样块），但块内不再固定取左上角：
    // 在该块属于最大连通域、有真实深度且未被掩膜的像素里，取时域尺度 σ̂ 最小的那个点。
    // 块内 σ̂ 计算与该块实际使用的段内内点方差/段间离散度一致。
    let pix_sigma = |idx: usize| -> f32 {
        let mut n_ok = 0usize;
        let mut within = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut sum_m2 = 0.0f64;
        for st in stats {
            let v = st.map[idx];
            if v > 0.0 {
                n_ok += 1;
                within += (st.sigma[idx] as f64) * (st.sigma[idx] as f64);
                sum_m += v;
                sum_m2 += v * v;
            }
        }
        if n_ok == 0 {
            return f32::INFINITY;
        }
        let mean_m = sum_m / n_ok as f64;
        let between = (sum_m2 / n_ok as f64 - mean_m * mean_m).max(0.0);
        (within / n_ok as f64 + between).sqrt() as f32
    };
    const STEP: usize = 4;
    let mut picks: Vec<(usize, f32)> = Vec::new();
    let mut sampled = 0usize;
    for dv in (0..m.dh).step_by(STEP) {
        for du in (0..m.dw).step_by(STEP) {
            sampled += 1;
            // 块内选 σ̂ 最小的有效像素；覆盖与采样块数不变
            let mut best: Option<(usize, usize, f32)> = None;
            for yy in dv..(dv + STEP).min(m.dh) {
                for xx in du..(du + STEP).min(m.dw) {
                    let idx = yy * m.dw + xx;
                    // 只取真实深度点：孔洞填充进来的像素（无深度）、被掩膜挖掉的点、
                    // 以及基准面下 >10mm 的点（`below_base`，h 已被置 0 但 z_mm 仍有效）都不反投影
                    if label[idx] != best_label || z_mm[idx] <= 0.0 || muted[idx] || below_base[idx] {
                        continue;
                    }
                    let sig = pix_sigma(idx);
                    if best.map_or(true, |b| sig < b.2) {
                        best = Some((xx, yy, sig));
                    }
                }
            }
            let Some((bx, by, sig)) = best else { continue };
            picks.push((by * m.dw + bx, sig));
        }
    }
    (picks, sampled)
}

/// 阶段 9：把选中的工作像素反投影到 `p` 系（基准面系，米），顺带产出抽样掩膜与逐点 σ̂。
fn unproject_picked(
    picks: &[(usize, f32)],
    z_mm: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
    below_mm: f64,
) -> (Vec<na::Vector3<f64>>, Vec<f32>, Vec<bool>) {
    let mut out: Vec<na::Vector3<f64>> = Vec::with_capacity(picks.len());
    let mut out_sigma: Vec<f32> = Vec::with_capacity(picks.len());
    let mut samp_mask = vec![false; m.dw * m.dh];
    // `b` 系 → `p` 系（米）：反投影直接落到基准面系，`p` 系 z 就是到基准面的有符号高度 `h`，
    // 省掉"先算 b 系点、再点乘平面法向判 h"的二次换算。
    let b_to_p_m = match crate::public::geom::pose7_to_iso(t_b_p) {
        Ok(iso) => {
            let mut m = iso.inverse();
            m.translation.vector *= 0.001;
            m
        }
        Err(_) => na::Isometry3::identity(),
    };
    for &(idx, sig) in picks {
        let (bx, by) = (idx % m.dw, idx / m.dw);
        // 工作像素 → 彩色像素：`dw`/`dh` 是**工作**分辨率，`fw`/`fh` 是彩色。
        // 两者相等（无复制、深度=彩色）时系数为 1；归一化后为 2，仍落在彩色坐标系上，
        // 所以下面的 `unproject` 用彩色内参是对的，不需要缩放 `intr`。
        let u = bx as f64 * m.fw as f64 / m.dw as f64;
        let v = by as f64 * m.fh as f64 / m.dh as f64;
        let p_cam_mm = crate::vision::pnp::unproject(u, v, z_mm[idx], m.intr);
        let p_b_mm = m.t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords;
        let p_p_m = b_to_p_m.transform_point(&na::Point3::from(p_b_mm * 0.001)).coords;
        // 两层判据的第二层：点云自身的 `z_mm` 反投影后仍在基准面下 >10mm 的不进点云
        if p_p_m.z * 1000.0 < below_mm {
            continue;
        }
        out.push(p_p_m);
        samp_mask[by * m.dw + bx] = true;
        out_sigma.push(sig);
    }
    (out, out_sigma, samp_mask)
}

/// 阶段 9 的报告：抽稀点云/掩膜落盘 + ROI（最大连通域外接矩形）内有效率。
///
/// 整帧有效率会被大面积的台面/背景稀释：视野里工件只占 1/4 时，"全帧 39%" 并不代表
/// 工作面质量，所以按外接矩形算相对有效率，孔洞/反光/超量程造成的缺失都会如实反映出来。
#[allow(clippy::too_many_arguments)]
fn report_roi_efficiency(
    out: &[na::Vector3<f64>],
    samp_mask: &[bool],
    muted: &[bool],
    label: &[u32],
    best_label: u32,
    best_n: usize,
    sampled: usize,
    dw: usize,
    dh: usize,
    fw: u32,
    fh: u32,
    fdw: u32,
    fdh: u32,
    valid_n: usize,
) {
    // ---- 4) 有效率在**工作面 ROI 内**算（不是整帧）----
    {
        let pts3: Vec<[f64; 3]> = out.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_10_cloud", &pts3);
        // step_12（送进拟合的同一份抽稀点云）也落点云，便于单独查看该阶段
        crate::trace::stage_cloud("step_12_thin", &pts3);
        // 抽稀实际选中的像素位置（诊断：它是否铺满 2D 域）
        crate::trace::stage_mask_raw("step_10_sampled", samp_mask, dw, dh);
        crate::trace::stage_mask_raw("step_11_muted", muted, dw, dh);
        crate::trace::stage_json(
            "step_10_sampled",
            serde_json::json!({"n_sampled_pixels": samp_mask.iter().filter(|&&b| b).count(), "width": dw, "height": dh, "note": "抽稀实际选中的像素（0/1 u8 见同名 .u8）"}),
        );
        crate::trace::stage_json(
            "step_11_muted",
            serde_json::json!({"n_muted": muted.iter().filter(|&&b| b).count(), "width": dw, "height": dh, "note": "粗识别挖洞掩膜（0/1 u8 见同名 .u8）"}),
        );
        crate::trace::stage_json(
            "step_12_thin",
            serde_json::json!({
                "n_points": out.len(),
                "sampled": sampled,
                "note": "4x4 块质量优先抽稀后的点云（与 step_10 同一份）",
            }),
        );
    }
    //
    // 整帧有效率会被大面积的台面/背景稀释：视野里工件只占 1/4 时，"全帧 39%" 并不代表
    // 工作面质量。这里取最大连通域的外接矩形当 ROI：矩形内有效像素 / 矩形像素数，
    // 孔洞、反光、超量程造成的缺失都会如实反映出来。
    let (mut rx0, mut ry0, mut rx1, mut ry1) = (dw, dh, 0usize, 0usize);
    for idx in 0..dw * dh {
        if label[idx] == best_label {
            let (x, y) = (idx % dw, idx / dw);
            rx0 = rx0.min(x);
            rx1 = rx1.max(x);
            ry0 = ry0.min(y);
            ry1 = ry1.max(y);
        }
    }
    let roi_w = rx1.saturating_sub(rx0) + 1;
    let roi_h = ry1.saturating_sub(ry0) + 1;
    let roi_px = roi_w * roi_h;
    let eff = if roi_px > 0 {
        100.0 * best_n as f64 / roi_px as f64
    } else {
        0.0
    };
    println!(
        "[深度] 一帧 {}x{} / 深度 {}x{}：全帧有效 {valid_n} 点；工作面 ROI {}x{}（{roi_px} 像素）\
         内有效率 {eff:.1}%；抽稀 {sampled} → 反投影 {} 点",
        fw,
        fh,
        fdw,
        fdh,
        roi_w,
        roi_h,
        out.len()
    );
    if eff < 40.0 {
        println!(
            "[深度] 注意：工作面 ROI 内有效率只有 {eff:.1}%（孔洞 / 反光 / 超量程偏多），\
             拟合残差可能偏大；可调整视角或补光后重来"
        );
    }
}

/// 阶段 10：逐像素质量图（有效帧数 / 被拒帧数 / 飞点比例 / 合成尺度 σ̂ / 滤波后深度）。
fn build_depth_quality(
    cap: &CapturedFrames,
    z_mm: &[f64],
    z_smooth: &[f64],
    dw: usize,
    dh: usize,
) -> DepthQuality {
    let stats = &cap.stats;
    let frame_valid_px = cap.frame_valid_px.clone();
    let frame_mean_z = cap.frame_mean_z_mm.clone();
    let frame_std_z = cap.frame_std_z_mm.clone();
    // ---- 5) 逐像素质量图：飞点比例 / 合成尺度 σ̂ / 滤波后深度 ----
    let npix = dw * dh;
    let mut q_sigma = vec![0.0f32; npix];
    let mut q_fly = vec![0.0f32; npix];
    let mut q_temporal = vec![0.0f32; npix];
    for idx in 0..npix {
        let mut n_valid = 0usize;
        let mut n_fly = 0usize;
        let mut n_seg_ok = 0usize;
        let mut within = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut sum_m2 = 0.0f64;
        for st in stats {
            n_valid += st.valid[idx] as usize;
            n_fly += st.fly[idx] as usize;
            let m = st.map[idx];
            if m > 0.0 {
                n_seg_ok += 1;
                within += (st.sigma[idx] as f64) * (st.sigma[idx] as f64);
                sum_m += m;
                sum_m2 += m * m;
            }
        }
        if n_seg_ok == 0 {
            continue;
        }
        let mean_m = sum_m / n_seg_ok as f64;
        let between = (sum_m2 / n_seg_ok as f64 - mean_m * mean_m).max(0.0);
        q_sigma[idx] = (within / n_seg_ok as f64 + between).sqrt() as f32;
        q_fly[idx] = if n_valid > 0 { n_fly as f32 / n_valid as f32 } else { 0.0 };
        q_temporal[idx] = z_mm[idx] as f32;
    }
    DepthQuality {
        width: dw,
        height: dh,
        sigma_mm: q_sigma,
        flyer_frac: q_fly,
        z_temporal_mm: q_temporal,
        z_filtered_mm: z_smooth.iter().map(|&v| v as f32).collect(),
        frame_valid_px,
        frame_mean_z_mm: frame_mean_z,
        frame_std_z_mm: frame_std_z,
    }
}

/// 现场入口：读机械臂当前位姿 → 打开相机 → 交给 [`depth_cloud_from_frames`]。
///
/// 这里只做三件事（其余全在纯函数里）：①读 `T_b_f` 并与手眼乘出 `T_b_ci`；
/// ②按需打开相机源、取完即还（预览线程还要用）；③把 `grab` 闭包与机器人句柄传下去。
/// 行为与拆分前逐位一致：取帧顺序、丢帧处理、位姿读取时机都没变。
pub fn depth_cloud_from_camera(
    cfg: &crate::config::AppConfig,
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
    t_b_p: [f64; 7],
) -> Result<DepthScan> {
    crate::vision::ensure_calibrated(cfg)?;
    // 手眼 `T_f_ci`（mm）：与 2.4 建系同一份配置
    let f_c = crate::vision::pose7_to_iso(
        &cfg.vision
            .camera
            .to_flange
            .context("手眼未标定（先做 2.2 手眼标定）")?,
    )?;

    // 法兰位姿（**毫米**）：与 2.4/2.5 同源，优先用控制器上报值
    let q = crate::execution::read_robot_state(robot)?;
    let mut solver = crate::planning::KinematicsSolver::new()?;
    let (t_b_f, _from_ctrl) = crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)?;
    let t_b_ci = t_b_f * f_c; // mm

    // 相机源按需打开、**取完即还**（预览线程还要用）。用 `Rc<RefCell<..>>` 让"取帧"与
    // "归还"两个闭包共用同一个源，同时保证归还时机与拆分前一致：帧取齐就还，不等到算完。
    crate::vision::camera::ensure_preview_source(cfg);
    let src = std::rc::Rc::new(std::cell::RefCell::new(crate::vision::camera::take_source()));
    let grab_src = std::rc::Rc::clone(&src);
    let put_src = std::rc::Rc::clone(&src);
    depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        Some(robot),
        move || {
            grab_src
                .borrow_mut()
                .as_mut()
                .and_then(|s| s.grab().ok().flatten())
        },
        move || {
            if let Some(s) = put_src.borrow_mut().take() {
                crate::vision::camera::put_source(s);
            }
        },
    )
}


/// 判"深度图是 2×2 复制放大"的命中阈值（2×2 块内四值全等的比例）。
///
/// 真实图像上这个比例远低于它：两个相邻像素恰好量化到同一档很常见（实测 65%），
/// 但**四个**同时相等且每次都在偶数相位上，只有"先算 640×400、再复制成 1280×800"能做到。
/// 实测四相位 100% 相同，留 0.95 的余量防个别噪声像素。
const DUP2X_HIT: f64 = 0.95;

/// 检测深度图是不是 **2×2 复制放大**（Gemini 305 的 D2C 硬件对齐会这么干）。
///
/// 命中返回真实分辨率 `(w/2, h/2)`；不是复制品返回 `None`（此时不需要任何处理）。
///
/// 为什么必须归一化：复制品里"1280×800"上一半像素是重复值，独立空间样本只有 640×400。
/// 若仍按 1280 跑，`scan_step_window_px=10` 实际只跨 5 个独立样本（判据变松一半），
/// 抽稀 `STEP=4` 只覆盖 2 个独立像素（同一测量被四个采样点重复计权），
/// `rms` 统计因此偏乐观——三个后果全是清单里没写的隐性偏差。
fn detect_2x2_dup(d: &[u16], w: usize, h: usize) -> Option<(usize, usize)> {
    // 尺寸必须是偶数才谈得上 2×2 对齐；奇数尺寸说明这条流没走复制路径
    if w < 8 || h < 8 || w % 2 != 0 || h % 2 != 0 {
        return None;
    }
    let (mut same, mut tot) = (0usize, 0usize);
    for y in (0..h - 1).step_by(2) {
        for x in (0..w - 1).step_by(2) {
            let (a, b) = (d[y * w + x], d[y * w + x + 1]);
            let (c, e) = (d[(y + 1) * w + x], d[(y + 1) * w + x + 1]);
            // 全 0 = 该块无深度（反光/超量程），不参与判定
            if a == 0 && b == 0 && c == 0 && e == 0 {
                continue;
            }
            tot += 1;
            if a == b && a == c && a == e {
                same += 1;
            }
        }
    }
    // 样本太少（大片无深度）时不下结论：宁可当"不是复制品"，也不要在无效帧上误降采样
    if tot < 200 {
        return None;
    }
    if same as f64 / tot as f64 >= DUP2X_HIT {
        Some((w / 2, h / 2))
    } else {
        None
    }
}

/// 2×2 降采样：取每块**左上角**像素。
///
/// 与 [`detect_2x2_dup`] 同源：命中判据就是"四相位同值"，所以取哪一个相位都等价；
/// 固定取左上角保证逐帧口径一致（不同相位取值会让同一像素在两帧间差一个量化级）。
fn downsample_2x(d: &[u16], w: usize, h: usize) -> Vec<u16> {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let row = (2 * y) * w;
        for x in 0..nw {
            out.push(d[row + 2 * x]);
        }
    }
    out
}

/// 一组深度样本的**鲁棒均值**：按 MAD 剔掉离群帧，再对剩下的求平均。
///
/// `k` 是 MAD 倍数（配 `vision.camera.depth.mad_k`，`<= 0` 时按 3.0）。
/// `floor` 是尺度下限（传深度量化单位），避免同类值占多数时 `MAD` 算成 0 而把样本全剔光。
///
/// 为什么不用中值：中值只留一个样本，抗离群的上限是"离群帧少于一半"。现场实测工件侧
/// 飞点率 51.6%（`_r33_depth_noise` 实测，27 帧），中值取到的那个样本本身可能就是飞点；
/// 而剔除后求平均既保住了离群免疫，又让剩下的 `n` 帧按 `√n` 压噪声——这是中值给不了的。
///
/// 样本少于 3 帧时无从估计尺度，直接平均（退化到原来的"只压随机噪声"）。
/// 一组样本的段内时域估计：位置、尺度与有效性计数（供质量图使用）。
#[derive(Clone, Copy, Default)]
struct RobustEstimate {
    mean: f64,
    sigma: f64,
    n_fly: u32,
}

/// 时域鲁棒估计：中位/MAD 定尺度 → Huber 加权位置（IRLS）→ 内点标准差与飞点计数。
///
/// `k_mad` 是 MAD 倍数门限（配 `vision.camera.depth.mad_k`）；`use_huber=false` 时位置取
/// “MAD 截尾后的算术平均”。Huber 的拐点取 1.5×MAD 尺度：对宽重尾平滑降权而不是一刀切截断。
fn robust_estimate(buf: &mut [f64], k_mad: f64, floor: f64, use_huber: bool) -> RobustEstimate {
    if buf.is_empty() {
        return RobustEstimate::default();
    }
    if buf.len() < 3 {
        let n = buf.len() as f64;
        let mean = buf.iter().sum::<f64>() / n;
        let var = buf.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0).max(1.0);
        return RobustEstimate { mean, sigma: var.sqrt(), n_fly: 0 };
    }
    buf.sort_by(cmp_f64);
    let med = buf[buf.len() / 2];
    let mut dev: Vec<f64> = buf.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(cmp_f64);
    let scale = (dev[dev.len() / 2] * 1.4826).max(floor);
    let lim = k_mad * scale;
    let mut n_kept = 0usize;
    let mut sum = 0.0f64;
    for &v in buf.iter() {
        if (v - med).abs() <= lim {
            sum += v;
            n_kept += 1;
        }
    }
    let n_fly = buf.iter().filter(|v| (**v - med).abs() > 5.0).count() as u32;
    let inlier_mean = if n_kept == 0 { med } else { sum / n_kept as f64 };
    let mut sum_sq = 0.0f64;
    for &v in buf.iter() {
        if (v - med).abs() <= lim {
            let d = v - inlier_mean;
            sum_sq += d * d;
        }
    }
    let sigma = if n_kept > 1 { (sum_sq / (n_kept as f64 - 1.0)).sqrt() } else { 0.0 };
    let mean = if use_huber {
        let delta = 1.5 * scale;
        let mut mu = med;
        for _ in 0..6 {
            let mut sw = 0.0f64;
            let mut sx = 0.0f64;
            for &v in buf.iter() {
                let r = (v - mu).abs();
                let w = if r <= delta { 1.0 } else { delta / r.max(1e-12) };
                sw += w;
                sx += w * v;
            }
            if sw <= 0.0 {
                break;
            }
            let next = sx / sw;
            if (next - mu).abs() < 1e-9 {
                mu = next;
                break;
            }
            mu = next;
        }
        mu
    } else {
        inlier_mean
    };
    RobustEstimate { mean, sigma, n_fly }
}

/// 5×5 中值去噪（返回的数组只用于**判连通**，不参与反投影）。
///
/// 对有效像素做 **5×5 中值**（25 格里至少 9 格有效才处理，否则保留原值）：抑制椒盐 +
/// 压掉工件表面的深度起伏。R33-14 实机复采显示 3×3 下工件表面相邻像素差 >15mm 仍占 1.0%，
/// 噪声被台阶判据当假墙把域切成 92/45 块——用户定改为 5×5。
///
/// 保边双边滤波（半径 2px、空间 σ=1.5px、值域 σ=2.5mm，本来就是 5×5 窗口）：只对有效像素（>0）求加权平均，
/// 值域核抑制跨台阶/大飞点的混合，作为 5×5 中值后的空间精修；空地/边缘保持原值。
fn depth_bilateral(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    const RAD: isize = 2;
    const SIG_S: f64 = 1.5;
    const SIG_R: f64 = 2.5;
    let mut out = z_mm.to_vec();
    if w < 5 || h < 5 {
        return out;
    }
    let inv_ss = 1.0 / (2.0 * SIG_S * SIG_S);
    let inv_sr = 1.0 / (2.0 * SIG_R * SIG_R);
    for y in (RAD as usize)..(h - RAD as usize) {
        for x in (RAD as usize)..(w - RAD as usize) {
            let idx = y * w + x;
            let c = z_mm[idx];
            if c <= 0.0 {
                continue;
            }
            let mut sw = 0.0f64;
            let mut sz = 0.0f64;
            for dy in -RAD..=RAD {
                for dx in -RAD..=RAD {
                    let v = z_mm[((y as isize + dy) as usize) * w + (x as isize + dx) as usize];
                    if v <= 0.0 {
                        continue;
                    }
                    let ds2 = (dx * dx + dy * dy) as f64;
                    let dv = v - c;
                    let wt = (-ds2 * inv_ss - dv * dv * inv_sr).exp();
                    sw += wt;
                    sz += wt * v;
                }
            }
            if sw > 0.0 {
                out[idx] = sz / sw;
            }
        }
    }
    out
}

fn median_fill(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut smooth = z_mm.to_vec();
    if w < 5 || h < 5 {
        return smooth;
    }
    // 5×5 半径 2：25 格至少 9 格有效才处理（与原 3×3 的 3/9 同口径），否则保留原值
    const R: isize = 2;
    let mut nb: Vec<f64> = Vec::with_capacity(25);
    for y in (R as usize)..(h - R as usize) {
        for x in (R as usize)..(w - R as usize) {
            let idx = y * w + x;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            nb.clear();
            for dy in -R..=R {
                for dx in -R..=R {
                    let v = z_mm[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if v > 0.0 {
                        nb.push(v);
                    }
                }
            }
            if nb.len() >= 9 {
                nb.sort_by(cmp_f64);
                smooth[idx] = nb[nb.len() / 2];
            }
        }
    }
    smooth
}

/// 在**已确定的工件域内部**补细缝（无深度像素若 8 邻域里 ≥6 个属于最大域，就归入它）。
///
/// 这一步必须放在**边缘判断之后**：先补再判边缘，等于拿"填出来的高度"去判断哪里是边界，
/// 背景会被填成工件面高度、整幅画面连成一片（现场网格铺满全屏就是它）。
/// 补进来的像素只用于 ROI/连续性统计，**不参与反投影**（原始深度为 0）。
fn fill_domain_holes(z_mm: &[f64], label: &mut [u32], best: u32, w: usize, h: usize) -> usize {
    let mut filled = 0usize;
    if w < 3 || h < 3 {
        return filled;
    }
    loop {
        let mut changed = false;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                // 只填"无深度"像素；有效深度但属于别的域（台面）不填
                if label[idx] == best || z_mm[idx] > 0.0 {
                    continue;
                }
                let mut n = 0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if label[(y as isize + dy) as usize * w + (x as isize + dx) as usize] == best {
                            n += 1;
                        }
                    }
                }
                if n >= 6 {
                    label[idx] = best;
                    filled += 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    filled
}

/// 把相机深度图换成**到基准面的有符号高度**（mm），供分带与选域使用。
///
/// 逐像素反投影到相机系，再点乘基准面法向得到到面的距离；`0` 表示该像素没有深度。
/// 符号取决于 `t_b_p` 的 z 轴朝向，只用于相对比较（分带只看高度差，不看绝对值）。
///
/// 为什么不在相机深度上分带：斜视时深度图里有一条线性倾斜，工件与背景的落差会随位置
/// 变化，阈值没法定；转成高度后倾斜被基准面吸收，判据的单位也变成物理毫米。
/// 反投影仍用原始相机深度，两者互不影响。
fn height_above_plane(
    z_mm: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
) -> Vec<f64> {
    let mut out = vec![0.0f64; m.dw * m.dh];
    let Ok(t_b_p) = crate::public::geom::pose7_to_iso(t_b_p) else {
        return out;
    };
    // 基准面在**相机系**下的法向与过点偏移：逐像素只剩一次点乘
    let t_ci_p = m.t_b_ci.inverse() * t_b_p;
    let n_ci = t_ci_p.rotation * na::Vector3::z();
    let d_ci = n_ci.dot(&t_ci_p.translation.vector);
    for dv in 0..m.dh {
        for du in 0..m.dw {
            let idx = dv * m.dw + du;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            // 深度像素 → 彩色像素（两路分辨率不同，与反投影同一换算）
            let u = du as f64 * m.fw as f64 / m.dw as f64;
            let v = dv as f64 * m.fh as f64 / m.dh as f64;
            let p_cam = crate::vision::pnp::unproject(u, v, z_mm[idx], m.intr);
            out[idx] = n_ci.dot(&p_cam) - d_ci;
        }
    }
    out
}

/// 窗口累积差找台阶（**全量**：行、列各扫一遍，所有满足的台阶都标出），返回"墙"掩膜。
///
/// 行方向与列方向各扫一遍：`|h(i+W) − h(i)| > jump` 且两端有效时，在窗口内相邻差最大处标 1px 墙。
/// 为什么不用相邻像素差：深度边缘的过渡被相机的飞点（一个像素同时收到前景与背景的反射）
/// 和 D2C 对齐上采样摊开到 5~20 像素，逐像素只剩 1~4mm，任何固定阈值都跨不过去；
/// 而窗口累积差判的是"这一段总共跨了多少"，与过渡带多宽无关。
fn depth_step_wall(h: &[f64], w: usize, hh: usize, win: usize, jump: f64) -> Vec<bool> {
    let mut wall = vec![false; w * hh];
    let win = win.max(1);
    // 行方向
    if w > win {
        for y in 0..hh {
            let row = &h[y * w..(y + 1) * w];
            for i in 0..w - win {
                let (a, b) = (row[i], row[i + win]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    // 窗口只用来"判定这里有没有台阶"，落点取窗口内**相邻差最大**的那一处，
                    // 只标 1px —— 两端都标会在墙上摊出一条 `win` 宽的空带，把过渡带整片吃进墙里。
                    let mut best = i;
                    let mut best_d = -1.0;
                    for k in i..(i + win) {
                        let (p, q) = (row[k], row[k + 1]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[y * w + best] = true;
                }
            }
        }
    }
    // 列方向
    if hh > win {
        for x in 0..w {
            for j in 0..hh - win {
                let (a, b) = (h[j * w + x], h[(j + win) * w + x]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    let mut best = j;
                    let mut best_d = -1.0;
                    for k in j..(j + win) {
                        let (p, q) = (h[k * w + x], h[(k + 1) * w + x]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[best * w + x] = true;
                }
            }
        }
    }

    // 诊断开关：设 `DSH_STEP_NO_RULE=1` 跳过下面两条规则，用于对照基线
    if std::env::var_os("DSH_STEP_NO_RULE").is_some() {
        return wall;
    }

    // ---- 规则 1：墙像素**贴着主要无效连通区**→ 不判为墙 ----
    //
    // 先对无信息点（`h == 0`）做连通标记，"主要"= 面积 **≥ 100px** 的无效连通块
    // （约 45×45）。墙像素半径 5px 内只要碰到这样的块就剔除：
    // - 零星无效点（单点丢帧、毛刺）不触发——它们不成块，属于噪声；
    // - 成片的无效区（阴影、深孔、超量程、背景）才说明这一片的台阶判断跨过了
    //   无效数据，位置不可信。
    // 比"半径 5 内数 3 个无效点"精准：台面与背景交界处常有零星无效点，计数法会
    // 把整段边界误剔（view_00 域 22.6%→8.9%），按连通块面积筛就只剔真正的无效区。
    const NOINFO_R: isize = 5;
    const NOINFO_MIN_AREA: usize = 2000;
    let invalid: Vec<bool> = h.iter().map(|&v| v == 0.0).collect();
    let (ilabel, _ibest, _ibn) = label_components(&invalid, w, hh);
    let n_labels = ilabel.iter().copied().max().unwrap_or(0) as usize;
    let mut label_area = vec![0usize; n_labels + 1];
    for &l in &ilabel {
        label_area[l as usize] += 1;
    }
    let mut filtered = wall.clone();
    for y in 0..hh {
        for x in 0..w {
            if !wall[y * w + x] {
                continue;
            }
            let mut hit = false;
            'scan: for dy in -NOINFO_R..=NOINFO_R {
                for dx in -NOINFO_R..=NOINFO_R {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= hh as isize {
                        continue;
                    }
                    let l = ilabel[ny as usize * w + nx as usize] as usize;
                    if l != 0 && label_area[l] >= NOINFO_MIN_AREA {
                        hit = true;
                        break 'scan;
                    }
                }
            }
            if hit {
                filtered[y * w + x] = false;
            }
        }
    }

    // ---- 规则 2：孤立的墙像素（8 邻域没有墙邻居）→ 剔除 ----
    //
    // 飞点（单像素深度尖刺）会单独判出一个墙像素，它不跟任何相邻落点连成线；真正的
    // 边界是逐行落点连成的曲线，至少会有一个 8 邻域邻居。
    let mut out = vec![false; w * hh];
    for y in 0..hh {
        for x in 0..w {
            if !filtered[y * w + x] {
                continue;
            }
            let mut near = false;
            'nb: for dy in -1..=1isize {
                for dx in -1..=1isize {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= hh as isize {
                        continue;
                    }
                    if filtered[ny as usize * w + nx as usize] {
                        near = true;
                        break 'nb;
                    }
                }
            }
            if near {
                out[y * w + x] = true;
            }
        }
    }
    out
}

/// 3×3 膨胀（边界 clamp）。
///
/// 存在理由：台阶墙落点是**逐行独立的**，深度噪声会让每行选出的边界位置左右漂，
/// 相邻行的落点可能差 2px 以上，墙就断成锯齿、轮廓不闭合，[`fill_enclosed_holes`]
/// 会从缺口灌进内部区域、判定为"没有工作面"。1px 膨胀把 1px 的缝补上，墙总宽 2px——
/// 这是保证闭合的**最小值**，不是过渡带（旧版两端各标 1px 时墙带宽 `win+2`，W=20 时约 22px，
/// 那才是把边缘过渡区整片吃掉的过渡带）。
fn dilate(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    // **孤立单点（8 邻域没有任何墙邻居）不作为膨胀种子**：它多半是飞点，让它膨胀会
    // 撑成 3×3 的假墙块，细化后还会变成一小段骨架。保持 1px，交给剔除规则处理。
    let mut isolated = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut n = 0usize;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if (xx != x || yy != y) && mask[yy * w + xx] {
                        n += 1;
                    }
                }
            }
            isolated[y * w + x] = n == 0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut any = false;
            'nb: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if mask[yy * w + xx] && !isolated[yy * w + xx] {
                        any = true;
                        break 'nb;
                    }
                }
            }
            if any {
                out[y * w + x] = true;
            }
        }
    }
    out
}

/// 墙修复的统计（打给现场看：到底是墙太碎、还是缺口没配上）。
#[derive(Debug, Default, Clone, Copy)]
struct WallRepair {
    /// 剔除前的墙段数（8 邻域连通）
    segs: usize,
    /// 当假墙剔掉的段数
    dropped: usize,
    /// 其中：两侧没有台阶落差（h 差 < jump/2）的段数
    dropped_flat: usize,
    /// 其中：短段类（太短 / 贴真墙的毛刺 / 小段无落差证据）
    dropped_short: usize,
    /// 剩余端点（骨架度 1、且不触边）
    ends: usize,
    /// 补上的缺口数（每次连线算一处）
    links: usize,
    /// 配对后仍悬空的端点数（奇偶对不上 / 方向都不同向 / 连线穿墙）
    dangling: usize,
}

/// **墙修复**：把台阶墙补成"每行都有墙"的连续轮廓。
///
/// 台阶落点是逐行独立的 1px 标记，相邻行差 2px 以上就 8 邻域不连通，墙碎成几十上百段；
/// 射线扫描会在碎口处取到内侧的墙（域被切小）或取不到墙（域缺一条）。修复分四步：
///
/// 1. **1px → 3px 扩张**：把 1~2px 的缝填上，碎点并成整段。
/// 2. **细化后只留主干**：每个连通分量取"沿墙最远两端点之间的最短路径"，其余枝全剔。
///    剪枝靠阈值猜毛刺（实测无条件剪最短支会把真轮廓的 T 形分叉剪断），主干路径是
///    结构上唯一的那条，不需要任何阈值。
/// 3. **剔除假墙**：① 短段（<30px）整段剔；② 30~75px 端墙按 15px 内有更长且平行剔；③ 小段（<15px）贴着长段
///    （≥50px）的毛刺剔（它们的落差采样会"借"隔壁真墙的落差，单看落差删不掉）；
///    ③ 两侧落差 < `jump/2` 的剔。落差在中心线上采样、跨墙 ±`off` 取两侧中位差，
///    是唯一与轮廓长短无关的物理判据。
/// 4. **端点配对**：度 1 的骨架像素（触边的不算——触边 = 工件被画面截断、本身算闭环），
///    按距离从短到长贪心配对；只要**一端**与连线相向（夹角 > 100°）即可（尖角的两个臂
///    是同向的，两端都要求会漏掉尖角缺口），且连线不许穿过已有墙。
///
/// 出口膨胀一次到 2px：射线扫描与 `shrink` 的口径都按 2px。`off` 是跨墙取 `h` 的采样
/// 半宽（调用方传台阶窗口 `win`）——过渡带宽 5~20px，采样点必须落在过渡带之外。
fn repair_walls(
    h: &[f64],
    wall: &[bool],
    w: usize,
    hh: usize,
    jump: f64,
    off: usize,
) -> (Vec<bool>, WallRepair) {
    let n = w * hh;
    let mut rep = WallRepair::default();
    let dbg = std::env::var_os("DSH_WALL_DEBUG").is_some();

    // 0) **膨胀前先剔一次 <10px 的短段**。
    //
    // 1px 落点上那些只有几个像素的碎点/毛刺，膨胀后会连成"看起来像墙"的短块，再经细化
    // 就带出零碎骨架，后面剔除时很难干净地处理。这一步在膨胀前按 8 邻域连通分段、把
    // 长度 <10px 的整段去掉——真正的台阶边界至少也要有十几像素长。
    let mut wall0 = wall.to_vec();
    {
        let (lbl0, n0) = label_segments8(&wall0, w, hh);
        if n0 > 0 {
            let mut len0 = vec![0usize; n0 as usize + 1];
            for &l in &lbl0 {
                len0[l as usize] += 1;
            }
            let mut cut = 0usize;
            for i in 0..n {
                let l = lbl0[i] as usize;
                if l != 0 && len0[l] < 10 {
                    wall0[i] = false;
                    cut += 1;
                }
            }
            if dbg && cut > 0 {
                eprintln!("[墙] 膨胀前剔除短段 {cut} px（<10px）");
            }
        }
    }

    // 1) 1px → 5px（两次 3×3 膨胀：1→3→5）。
    //    3px 只是"把逐行落点的 1~2px 缝补上"的下限，实测 5px 更稳：台阶墙在凹角、
    //    弱边界处常有 2~3px 的断口，5px 宽才能保证细化后骨架不断。
    dump_mask("stage_1_wall_初始", &wall0, w, hh, None);
    let thick = dilate(&dilate(&wall0, w, hh), w, hh);
    dump_mask("stage_2_thick_膨胀5px", &thick, w, hh, None);

    // 2) 细化 + 只留主干
    let skel_dense = thin_zhang_suen(&thick, w, hh);
    dump_mask("stage_3_skel_骨架", &skel_dense, w, hh, None);
    let mut skel = keep_longest_paths(&skel_dense, w, hh);
    dump_mask("stage_4_mainpath_主干", &skel, w, hh, None);

    // 3) 分段 + 剔除
    let (label, n_seg) = label_segments8(&skel, w, hh);
    rep.segs = n_seg as usize;
    if n_seg == 0 {
        return (dilate(&skel, w, hh), rep);
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_seg as usize + 1];
    for i in 0..n {
        let l = label[i] as usize;
        if l > 0 {
            members[l].push(i);
        }
    }
    // 太短整段剔：12px 只够剔一两个像素的碎片，实测 12~50px 的段仍是背景纹理、
    // 桌面接缝那种不成形的碎墙（会把四方向射线切碎），提到 50px 一刀切。
    // **端墙阈值**（R33-101 再调：30 / 75）：
    // - `<30px` 直接剔（短到没有台阶边界的可信度）；
    // - `30..75px` 是端墙：只有在**两侧 15px 内存在更长的墙**、且两段 **PCA 主轴方向
    //   夹角 <30°**（平行、贴在一起）时才剔——那是同一条边界的重复落点/毛刺。
    //   "更长的墙"必须是**另一个段**（`t != seg`；`label_segments8` 按 8 邻域划分，
    //   同一段不会跟自己比），确保不是自比/自生。
    // - `>=75px` 一律保留。
    let gap_floor = jump * 0.5;
    // 每段的 PCA 主轴方向（单位向量），供"平行重复"判据用
    let seg_dirs: Vec<(f64, f64)> = (0..=n_seg as usize)
        .map(|s| {
            let px = &members[s];
            if px.len() < 2 {
                return (1.0, 0.0);
            }
            let npx = px.len() as f64;
            let (mut mx, mut my) = (0.0f64, 0.0f64);
            for &i in px {
                mx += (i % w) as f64;
                my += (i / w) as f64;
            }
            mx /= npx;
            my /= npx;
            let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
            for &i in px {
                let dx = (i % w) as f64 - mx;
                let dy = (i / w) as f64 - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            (theta.cos(), theta.sin())
        })
        .collect();
    let mut keep_seg = vec![false; n_seg as usize + 1];
    for seg in 1..=n_seg as usize {
        let px = &members[seg];
        if px.is_empty() {
            continue;
        }
        let len = px.len();
        let why = if len < 30 {
            Some("太短")
        } else if len < 75 {
            // 平行重复端墙：15px 内有更长的墙、且方向夹角 <30°
            const NEAR: f64 = 15.0;
            const COS30: f64 = 0.866_025_4;
            let ds = seg_dirs[seg];
            let mut dup = false;
            for t in 1..=n_seg as usize {
                if t == seg || members[t].len() <= len {
                    continue;
                }
                let mut near = f64::INFINITY;
                'px: for &i in px {
                    let (ax, ay) = ((i % w) as f64, (i / w) as f64);
                    for &j in &members[t] {
                        let d = ((ax - (j % w) as f64).powi(2) + (ay - (j / w) as f64).powi(2)).sqrt();
                        if d < near {
                            near = d;
                        }
                        if near <= NEAR {
                            break 'px;
                        }
                    }
                }
                if near > NEAR {
                    continue;
                }
                let dt = seg_dirs[t];
                if (ds.0 * dt.0 + ds.1 * dt.1).abs() > COS30 {
                    dup = true;
                    break;
                }
            }
            if dup {
                Some("平行重复端墙")
            } else {
                match wall_height_gap(h, w, hh, px, off) {
                    Some(g) if g < gap_floor => Some("无落差"),
                    _ => None,
                }
            }
        } else {
            match wall_height_gap(h, w, hh, px, off) {
                Some(g) if g < gap_floor => Some("无落差"),
                _ => None,
            }
        };
        match why {
            Some(reason) => {
                rep.dropped += 1;
                if reason == "无落差" {
                    rep.dropped_flat += 1;
                } else {
                    rep.dropped_short += 1;
                }
                if dbg {
                    eprintln!("[墙] 段{seg}: 骨架 {}px → 剔（{reason}）", px.len());
                }
            }
            None => keep_seg[seg] = true,
        }
    }
    let mut kept = vec![false; n];
    for seg in 1..=n_seg as usize {
        if keep_seg[seg] {
            for &i in &members[seg] {
                kept[i] = true;
            }
        }
    }
    skel = kept.clone();

    // 4) 端点
    let mut ends: Vec<(usize, usize)> = Vec::new();
    for y in 1..hh.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            if skel[y * w + x] && skel_degree(&skel, w, hh, x, y) == 1 {
                ends.push((x, y));
            }
        }
    }
    rep.ends = ends.len();
    dump_mask("stage_5_kept_剔除", &kept, w, hh, Some(&ends));
    if ends.len() < 2 {
        return (dilate(&kept, w, hh), rep);
    }

    // 端点朝向：缺口两侧的墙端点相向（连线与走向夹角 > 100°），L 形拐角的两个臂同向
    const COS100: f64 = -0.17365;
    let dirs: Vec<(f64, f64)> = ends
        .iter()
        .map(|&(x, y)| walk_dir(&skel, w, hh, x, y, 4))
        .collect();
    // **距离限制分方向**：连线在 x、y 方向的跨度都不得超过画面的一半（各向同性半径会把
    // 横向的长边缺口（dx 大 dy 小）误拒，而斜向的长线又该拒——分开限才两头兼顾）。
    let max_dx = (w / 2) as f64;
    let max_dy = (hh / 2) as f64;
    let dist = |a: (usize, usize), b: (usize, usize)| {
        let dx = b.0 as f64 - a.0 as f64;
        let dy = b.1 as f64 - a.1 as f64;
        (dx * dx + dy * dy).sqrt()
    };
    let dir_ok = |i: usize, j: usize| {
        let (x0, y0) = ends[i];
        let (x1, y1) = ends[j];
        let d = dist(ends[i], ends[j]);
        if d < 1e-9 {
            return false;
        }
        let (ux, uy) = ((x1 as f64 - x0 as f64) / d, (y1 as f64 - y0 as f64) / d);
        let cos_a = dirs[i].0 * ux + dirs[i].1 * uy;
        let cos_b = dirs[j].0 * -ux + dirs[j].1 * -uy;
        cos_a < COS100 || cos_b < COS100
    };
    let in_reach = |i: usize, j: usize| {
        let (x0, y0) = ends[i];
        let (x1, y1) = ends[j];
        (x1 as f64 - x0 as f64).abs() <= max_dx && (y1 as f64 - y0 as f64).abs() <= max_dy
    };

    let mut cand: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..ends.len() {
        for j in (i + 1)..ends.len() {
            if in_reach(i, j) && dir_ok(i, j) {
                cand.push((dist(ends[i], ends[j]), i, j));
            }
        }
    }
    cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    // 第一轮：贪心配对（距离最短优先、端点互斥、连线不穿墙）
    let mut used = vec![false; ends.len()];
    let mut linked = vec![vec![false; ends.len()]; ends.len()];
    let mut deg = vec![0usize; ends.len()];
    let no_link = std::env::var_os("DSH_WALL_NO_LINK").is_some();
    for (d, i, j) in cand {
        if no_link || used[i] || used[j] {
            continue;
        }
        let (a, b) = (ends[i], ends[j]);
        if crosses_wall(&kept, w, a, b) {
            if dbg {
                eprintln!("[墙] 拒 d={d:.1} ({},{})->({},{}):穿墙", a.0, a.1, b.0, b.1);
            }
            continue;
        }
        used[i] = true;
        used[j] = true;
        linked[i][j] = true;
        linked[j][i] = true;
        deg[i] += 1;
        deg[j] += 1;
        draw_line(&mut kept, w, hh, a, b);
        rep.links += 1;
        if dbg {
            eprintln!("[墙] 配 d={d:.1}px ({},{})->({},{})", a.0, a.1, b.0, b.1);
        }
    }

    rep.dangling = deg.iter().filter(|&&d| d == 0).count();

    // 出口膨胀一次到 2px（射线扫描与 shrink 的口径）
    let out = dilate(&kept, w, hh);
    dump_mask("stage_6_final_最终墙", &out, w, hh, Some(&ends));
    (out, rep)
}

/// 调试落图：`DSH_WALL_DUMP` 指向目录时，把某阶段的掩膜写成 `.u8`（墙修复流水线用）。
fn dump_mask(tag: &str, mask: &[bool], w: usize, h: usize, ends: Option<&[(usize, usize)]>) {
    dump_mask_to("DSH_WALL_DUMP", tag, mask, w, h, ends);
}

/// 调试落图（通用）：`env` 指定的环境变量是目录时，把掩膜写成 `.u8`
/// （8 字节头 `w:u32 LE | h:u32 LE`，之后每像素 1 字节：**0 背景 / 1 墙 / 2 端点**）。
///
/// 只用于离线看流程，不设环境变量时是空操作（生产路径零影响）。
fn dump_mask_to(
    env: &str,
    tag: &str,
    mask: &[bool],
    w: usize,
    h: usize,
    ends: Option<&[(usize, usize)]>,
) {
    let Some(dir) = std::env::var_os(env) else {
        return;
    };
    let mut px: Vec<u8> = mask.iter().map(|&b| if b { 1 } else { 0 }).collect();
    if let Some(ends) = ends {
        for &(x, y) in ends {
            if x < w && y < h {
                px[y * w + x] = 2;
            }
        }
    }
    let mut buf = Vec::with_capacity(8 + w * h);
    buf.extend_from_slice(&(w as u32).to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&px);
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join(format!("{tag}.u8")), buf).ok();
}

/// 一段墙两侧的 `h` 落差中位数（mm）：沿"像素 → 法向两侧各 `off` 像素"采样。
///
/// 每个墙像素**水平和垂直各采一次、取较大者**：墙的走向未知（上边框是横的、右边框是竖的），
/// 只沿一个方向采会撞上"沿墙方向"——同一侧平台上采样，落差恒为 0，整段真台阶都会被误删。
/// 取较大者的依据是"跨过墙的那一方向才有台阶"，走反方向的那次采样本身就没有落差。
/// 返回 `None` 表示整段都采不到有效对（贴边 / 两侧无效深度）——调用方按"无法判断、保留"处理。
fn wall_height_gap(h: &[f64], w: usize, hh: usize, px: &[usize], off: usize) -> Option<f64> {
    let off = off.max(2);
    let mut diffs: Vec<f64> = Vec::new();
    for &i in px {
        let (x, y) = (i % w, i / w);
        let mut best: Option<f64> = None;
        if x >= off && x + off < w {
            let a = h[y * w + (x - off)];
            let b = h[y * w + (x + off)];
            if a != 0.0 && b != 0.0 {
                best = Some((a - b).abs());
            }
        }
        if y >= off && y + off < hh {
            let a = h[(y - off) * w + x];
            let b = h[(y + off) * w + x];
            if a != 0.0 && b != 0.0 {
                let d = (a - b).abs();
                best = Some(best.map_or(d, |v: f64| v.max(d)));
            }
        }
        if let Some(d) = best {
            diffs.push(d);
        }
    }
    if diffs.is_empty() {
        return None;
    }
    diffs.sort_by(cmp_f64);
    Some(diffs[diffs.len() / 2])
}

/// 像素 `i` 的邻域下标（`eight` 为真走 8 邻域，否则 4 邻域），自动跳过越界与自身。
fn neighbors(i: usize, w: usize, h: usize, eight: bool) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    let mut buf = [usize::MAX; 8];
    let mut n = 0;
    for dy in -1..=1isize {
        for dx in -1..=1isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            if !eight && dx != 0 && dy != 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            buf[n] = ny as usize * w + nx as usize;
            n += 1;
        }
    }
    buf.into_iter().take(n)
}

/// 连通域标号（栈 DFS）：`eight` 为真走 8 邻域，否则 4 邻域。
///
/// 掩膜外像素标签为 0；返回 `(label, 段数, 最大段标签, 最大段像素数)`。
fn label_impl(mask: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, u32, u32, usize) {
    let n = w * h;
    let mut label = vec![0u32; n];
    let mut next = 0u32;
    let mut sizes: Vec<usize> = vec![0];
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        let mut cnt = 0usize;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            cnt += 1;
            for ni in neighbors(i, w, h, eight) {
                if mask[ni] && label[ni] == 0 {
                    label[ni] = next;
                    stack.push(ni);
                }
            }
        }
        sizes.push(cnt);
    }
    let (mut best, mut best_n) = (0u32, 0usize);
    for l in 1..=next {
        if sizes[l as usize] > best_n {
            best_n = sizes[l as usize];
            best = l;
        }
    }
    (label, next, best, best_n)
}

/// 4 邻域连通标记（域是实心块，斜接不算连通）。返回 `(label, best_label, best_n)`。
fn label_components(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32, usize) {
    let (label, _, best, best_n) = label_impl(mask, w, h, false);
    (label, best, best_n)
}

/// 8 邻域连通标记（墙是斜线，4 邻域会把对角相邻的两点拆成两段）。返回 `(label, 段数)`。
fn label_segments8(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32) {
    let (label, n, _, _) = label_impl(mask, w, h, true);
    (label, n)
}

/// Zhang-Suen 细化：2px 宽的墙 → 1px 骨架。
///
/// 只在墙的 bbox 内迭代（全帧 1280×800 每轮百万像素，四档 jump 各跑一遍太浪费），
/// 上限 300 轮兜底（正常 10~30 轮收敛）。
fn thin_zhang_suen(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    if w < 3 || h < 3 {
        return mask.to_vec();
    }
    let mut img: Vec<u8> = mask.iter().map(|&b| b as u8).collect();
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if img[y * w + x] == 1 {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    if !any {
        return vec![false; w * h];
    }
    let xs = bx0.saturating_sub(1).max(1);
    let xe = (bx1 + 1).min(w - 2);
    let ys = by0.saturating_sub(1).max(1);
    let ye = (by1 + 1).min(h - 2);
    if xs > xe || ys > ye {
        return img.iter().map(|&v| v == 1).collect();
    }
    let mut guard = 0;
    loop {
        guard += 1;
        if guard > 300 {
            break;
        }
        let mut changed = false;
        for phase in 0..2 {
            let mut del: Vec<usize> = Vec::new();
            for y in ys..=ye {
                for x in xs..=xe {
                    let i = y * w + x;
                    if img[i] == 0 {
                        continue;
                    }
                    let p2 = img[i - w];
                    let p3 = img[i - w + 1];
                    let p4 = img[i + 1];
                    let p5 = img[i + w + 1];
                    let p6 = img[i + w];
                    let p7 = img[i + w - 1];
                    let p8 = img[i - 1];
                    let p9 = img[i - w - 1];
                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = u8::from(p2 == 0 && p3 == 1)
                        + u8::from(p3 == 0 && p4 == 1)
                        + u8::from(p4 == 0 && p5 == 1)
                        + u8::from(p5 == 0 && p6 == 1)
                        + u8::from(p6 == 0 && p7 == 1)
                        + u8::from(p7 == 0 && p8 == 1)
                        + u8::from(p8 == 0 && p9 == 1)
                        + u8::from(p9 == 0 && p2 == 1);
                    if a != 1 {
                        continue;
                    }
                    let ok = if phase == 0 {
                        p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0
                    } else {
                        p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0
                    };
                    if ok {
                        del.push(i);
                    }
                }
            }
            if del.is_empty() {
                continue;
            }
            changed = true;
            for i in del {
                img[i] = 0;
            }
        }
        if !changed {
            break;
        }
    }
    img.iter().map(|&v| v == 1).collect()
}
/// **只留主干**：每个连通分量取"沿墙最远的一对端点"，只保留它们之间的最短路径，其余分支全剔。
///
/// 不用剪枝：剪枝靠阈值猜哪条是毛刺（绝对长度/长度比都会误判，实测无条件剪最短支会把真轮廓的
/// T 形分叉剪断），主干路径是结构上唯一的那条，不需要阈值。
///
/// 闭环（无端点）和端点不足两个的分量整段保留——没有"最远两端点"可选，也没有岔路可剔。
fn keep_longest_paths(skel: &[bool], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let (label, n_seg) = label_segments8(skel, w, h);
    let mut out = vec![false; n];
    for seg in 1..=n_seg {
        let mut px: Vec<usize> = Vec::new();
        let mut ends: Vec<usize> = Vec::new();
        for i in 0..n {
            if label[i] != seg {
                continue;
            }
            px.push(i);
            if skel_degree(skel, w, h, i % w, i / w) == 1 {
                ends.push(i);
            }
        }
        if ends.len() < 2 {
            for i in px {
                out[i] = true;
            }
            continue;
        }
        // 找"沿墙最远"的端点对：对每个端点做 BFS，取距离最大的那一对
        let mut best = (0u32, ends[0], ends[0]);
        for &a in &ends {
            let dist = bfs_dist(skel, &label, seg, w, h, a);
            for &b in &ends {
                let d = dist[b];
                if d != u32::MAX && d > best.0 {
                    best = (d, a, b);
                }
            }
        }
        // 回溯最佳对之间的最短路径
        let (_, parent) = bfs_parent(skel, &label, seg, w, h, best.1);
        let mut cur = best.2;
        loop {
            out[cur] = true;
            if cur == best.1 {
                break;
            }
            let p = parent[cur];
            if p == usize::MAX {
                break;
            }
            cur = p;
        }
    }
    out
}

/// 分量内 8 邻域 BFS：返回逐像素距离；`want_parent` 为真时同时回溯父指针。
fn bfs(
    skel: &[bool],
    label: &[u32],
    seg: u32,
    w: usize,
    h: usize,
    start: usize,
    want_parent: bool,
) -> (Vec<u32>, Vec<usize>) {
    let mut dist = vec![u32::MAX; w * h];
    let mut parent: Vec<usize> = if want_parent {
        vec![usize::MAX; w * h]
    } else {
        Vec::new()
    };
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(i) = q.pop_front() {
        for j in neighbors(i, w, h, true) {
            if !skel[j] || label[j] != seg || dist[j] != u32::MAX {
                continue;
            }
            dist[j] = dist[i] + 1;
            if want_parent {
                parent[j] = i;
            }
            q.push_back(j);
        }
    }
    (dist, parent)
}

/// 分量内 BFS 距离（只返回距离，不回溯）。
fn bfs_dist(skel: &[bool], label: &[u32], seg: u32, w: usize, h: usize, start: usize) -> Vec<u32> {
    bfs(skel, label, seg, w, h, start, false).0
}

/// 分量内 BFS 距离 + 父指针（用于回溯最短路径）。
fn bfs_parent(
    skel: &[bool],
    label: &[u32],
    seg: u32,
    w: usize,
    h: usize,
    start: usize,
) -> (Vec<u32>, Vec<usize>) {
    bfs(skel, label, seg, w, h, start, true)
}

/// 从端点沿骨架往墙内走 `steps` 步，返回**单位方向**（走不动时返回零向量）。
///
/// 用来判"端点朝向"：缺口两侧的墙端点应该**相向**（走向与连线夹角 > 100°），而 L 形
/// 拐角的两个臂是同向的（夹角小）——不靠这个区分就会把拐角当缺口连掉。
fn walk_dir(skel: &[bool], w: usize, h: usize, x0: usize, y0: usize, steps: usize) -> (f64, f64) {
    let (mut px, mut py) = (x0 as isize, y0 as isize);
    let (mut x, mut y) = (x0 as isize, y0 as isize);
    let mut walked = 0usize;
    for _ in 0..steps {
        let mut nxt: Option<(isize, isize)> = None;
        for dy in -1..=1isize {
            for dx in -1..=1isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                if skel[ny as usize * w + nx as usize] && (nx, ny) != (px, py) {
                    nxt = Some((nx, ny));
                }
            }
        }
        match nxt {
            Some(n) => {
                px = x;
                py = y;
                x = n.0;
                y = n.1;
                walked += 1;
            }
            None => break,
        }
    }
    if walked == 0 {
        return (0.0, 0.0);
    }
    let dx = (x - x0 as isize) as f64;
    let dy = (y - y0 as isize) as f64;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-9 {
        (0.0, 0.0)
    } else {
        (dx / len, dy / len)
    }
}

/// 骨架像素的 8 邻域度（只数骨架像素）。
fn skel_degree(skel: &[bool], w: usize, h: usize, x: usize, y: usize) -> usize {
    let mut d = 0;
    for dy in -1..=1isize {
        for dx in -1..=1isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            if skel[ny as usize * w + nx as usize] {
                d += 1;
            }
        }
    }
    d
}

/// 两点间的 Bresenham 线段（含两端）。
fn bresenham(a: (usize, usize), b: (usize, usize)) -> Vec<(usize, usize)> {
    let (mut x0, mut y0) = (a.0 as isize, a.1 as isize);
    let (x1, y1) = (b.0 as isize, b.1 as isize);
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut out = Vec::with_capacity((dx - dy).unsigned_abs() as usize + 1);
    loop {
        out.push((x0 as usize, y0 as usize));
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
    out
}

/// 线段是否穿过已有墙（端点自身不算）。用来拒绝"跨过工件把两段轮廓连起来"的误配。
fn crosses_wall(wall: &[bool], w: usize, a: (usize, usize), b: (usize, usize)) -> bool {
    let line = bresenham(a, b);
    // 跳过两端各 2px：端点来自**骨架**，细化会把墙端头削掉 1~2px，所以端点旁边那一两格
    // 本来就在墙上；只跳 1px 会把它们当成"穿墙"，缺口反而一个都配不上。
    if line.len() <= 7 {
        return false;
    }
    // 跳过两端各 3px：新流程先把 1px 落点扩到 3px 再细化，骨架端头比墙端缩进 2~3px，
    // 只跳 2px 会把端点旁边那段本来就在的墙当成"穿墙"。
    for &(x, y) in line.iter().skip(3).take(line.len() - 6) {
        if wall[y * w + x] {
            return true;
        }
    }
    false
}

/// 画一条 **1px** 的线（补缺口用，落到骨架上）。
///
/// 不在这里画粗：骨架就是墙，函数出口统一 `dilate` 一次到 2px。在这里画 2px 会让补出来
/// 的那几段膨胀后变成 4px，比周围墙粗一圈，`shrink` 与"交界落在墙上"的判据都会偏。
fn draw_line(mask: &mut [bool], w: usize, h: usize, a: (usize, usize), b: (usize, usize)) {
    for (x, y) in bresenham(a, b) {
        if x < w && y < h {
            mask[y * w + x] = true;
        }
    }
}

/// 把**被墙围住的内部区域**整块标出来（孔洞填充）。
///
/// **当前产线不再调用**——2.4 已换成 [`ray_scan_domain`]，因为它不要求墙闭环。这个实现保留
/// 下来作为对照（离线实验里 A 方案就是它），也留着那组单测证明两种判据的差异；改回 flood fill
/// 时直接用即可。
///
/// 从图像四边出发，只在 `!wall` 的像素上做 4 邻域扩散——扩散到的是**外面**（背景），
/// 扩散不到的（被墙环围住的一切，含墙本身、沟槽、无深度的洞）算内部。
/// 返回 `(内部掩膜, 被填进来的像素数)`；填充数 = 内部里属于墙的像素数。
///
/// 为什么障碍是**墙**而不是"无效深度"：背景本身有深度、也是可通行像素，若把它当障碍，
/// 外面就进不来，整个画面会被判成内部（现场实测：最大域 800167 像素 = 78% 全帧）。
///
/// 为什么要填：工件内部的沟槽、沉孔、无深度的小洞同样会被台阶判据围住。若只取
/// `z > 0 && !wall` 的连通域，工件会被这些内部结构切成几块，拿到的只是其中一块。
///
/// **当前只被单测驱动**：选域已改用 [`ray_scan_domain`]（不要求墙连成闭环），这里留作
/// "要求闭环"的对照实现。
#[allow(dead_code)]
fn fill_enclosed_holes(wall: &[bool], w: usize, h: usize) -> (Vec<bool>, usize) {
    let n = w * h;
    let mut outside = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    // 四边入栈：边缘上的非墙像素都算外面
    for x in 0..w {
        for &y in &[0usize, h.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        let (x, y) = (idx % w, idx / w);
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if wall[ni] || outside[ni] {
                continue;
            }
            outside[ni] = true;
            stack.push(ni);
        }
    }
    let mut filled = 0usize;
    let inside: Vec<bool> = (0..n)
        .map(|i| {
            let v = !outside[i];
            if v && wall[i] {
                filled += 1;
            }
            v
        })
        .collect();
    (inside, filled)
}

/// 一次"台阶判据 + 域选择"尝试的结果（失败回退时并排打印，见调用点）。
struct DomainTry {
    jump: f64,
    n_wall: usize,
    n_inside: usize,
    n_dom: u32,
    best_n: usize,
}

/// 定案的那一次尝试：连通域标签图 + 选中的域。
///
/// `n_dom` 不在这里存：域内分层会重建标签图（只剩一个域），所以域数由
/// [`split_domain_layers`] 的返回值决定，存在调用点的 `n_dom` 里。
struct DomainPick {
    label: Vec<u32>,
    best_label: u32,
    best_n: usize,
}

/// 台阶跳变量的**自适应初值**：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置上限之间。
///
/// 为什么取 `0.4`：背景到工件是一个满量程落差 `Δh`，而台阶判据真正要越过的是
/// "背景高度"与"工件边缘高度"之间的过渡；实测 0.4Δh 对 15~30mm 的落差都落在
/// 6~12mm 的合理区间，既不切不出墙，也不会把曲面起伏当台阶。
///
/// 为什么用 P2/P98 而不是 min/max：边缘飞点会把极值拉到几十毫米（现场见过 −598mm），
/// 用极值等于让一个坏像素决定整帧的判据。P2/P98 稳得多，代价是"工件只占画面 2% 以下"
/// 时 P98 仍落在背景上、跨度算不出来——那种情况本来就过不了 5% 面积门槛。
///
/// `cap_mm` 是配置里的 `scan_step_jump_mm`，作为**上限**：现场证明过 15mm 能用的场合，
/// 自适应不该反而往上走。
/// 只看数值的薄封装（生产走 [`adaptive_jump_traced`]，它还要生成日志）。
#[cfg(test)]
fn adaptive_jump(h: &[f64], cap_mm: f64) -> f64 {
    adaptive_jump_traced(h, cap_mm).0
}

/// 与 [`adaptive_jump`] 同一条算法，额外返回"这个值是怎么来的"，供日志直接打印。
///
/// 必须把"撞上限"和"真是自适应算出来的"分开报：现场 49mm 的 `h` 跨度会算出 19.6mm，
/// 被上限 15mm 夹住——日志里如果只写 `jump 15.0mm`，读者会以为自适应在起作用，
/// 实际上它一直等于配置值，改了参数也不会变。
fn adaptive_jump_traced(h: &[f64], cap_mm: f64) -> (f64, String) {
    const MIN_MM: f64 = 6.0;
    let cap = cap_mm.max(MIN_MM);
    let mut v: Vec<f64> = h.iter().copied().filter(|&x| x != 0.0).collect();
    if v.len() < 1000 {
        return (cap, format!("有效点只有 {} 个（<1000），不估分位、直接用配置值", v.len()));
    }
    v.sort_by(cmp_f64);
    let (p2, p98) = (quantile_sorted(&v, 0.02), quantile_sorted(&v, 0.98));
    let span = (p98 - p2).abs();
    let raw = 0.4 * span;
    let jump = raw.clamp(MIN_MM, cap);
    let how = if raw > cap {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞上限 {cap:.1}**，取上限"
        )
    } else if raw < MIN_MM {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞下限 {MIN_MM:.1}**，取下限"
        )
    } else {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm")
    };
    (jump, how)
}

/// **四方向射线扫描**：每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
///
/// 相比 [`fill_enclosed_holes`]：**不要求墙连成闭环**。它只找每条扫描线上**最外侧**的那道墙，
/// 内部区域 = 「各行左右墙之间」∩「各列上下墙之间」。工件表面被噪声切出的碎墙全都在最外侧墙
/// 的内侧，射线根本不看它们——这正是它能在 σ_z 十几毫米的深度图上仍然选出完整域的原因。
///
/// **边界沿外轮廓走**：`left[y]`/`right[y]` 取的是第 y 行的最外侧墙，随行连续变化（实测该工件
/// 的 `left` 从 486 一路走到 463 再回来），不会退化成常数，所以拿到的是轮廓而不是矩形。
/// 噪声只会让边界出现锯齿，不会把形状改掉。
///
/// **唯一的形状失真在凹处**：工件若有凹口，只要该行左右两侧都有实体、该列上下两侧都有实体，
/// 凹口内的点仍会同时满足行、列约束而被包含进来——结果**近似凸包**，凹处被填平。凸形工件则
/// 严格贴轮廓。这个工件接近凸形，实测填充率 0.93 是它本身截面接近方形导致的，不是算法矩形化。
///
/// 某一行/列完全没有墙时，那一行/列不参与判断、整行整列都判为外部——那说明工件没被相机覆盖到，
/// 属于该失败的情形。
///
/// `shrink_frac` 是按**墙的 bbox 边长**向内收缩的比例（0 = 不收缩），见调用点
/// （`domain_shrink_frac`）的说明。返回值第二项是实际用上的 `[mx, my]`（像素），
/// 供日志核对"配置的比例到底落成了几个像素"。
fn ray_scan_domain(wall: &[bool], w: usize, h: usize, shrink_frac: f64) -> (Vec<bool>, [usize; 2]) {
    // 每行最左/最右的墙；每列最上/最下的墙。`usize::MAX` 表示该行/列没有墙。
    let mut left = vec![usize::MAX; h];
    let mut right = vec![usize::MAX; h];
    let mut top = vec![usize::MAX; w];
    let mut bottom = vec![usize::MAX; w];

    // **射线宽度 5px**（半宽 2）：
    // - 行方向的射线是水平的，宽在垂直方向：行 y 的射线覆盖 y−2..=y+2 共 5 行；
    // - 列方向的射线是竖直的，宽在水平方向：列 x 的射线覆盖 x−2..=x+2 共 5 列。
    // 带内任一像素是墙就算该方向碰到墙——单行的孤立落点/锯齿会被 5 行（列）的带吸收，
    // 边界比"只看 1 行/1 列"更稳；代价是域边界取的是带内最外侧，会比单行版外扩最多 2px。
    const RAY_HALF: usize = 2;
    for y in 0..h {
        let y0 = y.saturating_sub(RAY_HALF);
        let y1 = (y + RAY_HALF).min(h - 1);
        for x in 0..w {
            if (y0..=y1).any(|yy| wall[yy * w + x]) {
                if left[y] == usize::MAX {
                    left[y] = x;
                }
                right[y] = x;
            }
        }
    }
    for x in 0..w {
        let x0 = x.saturating_sub(RAY_HALF);
        let x1 = (x + RAY_HALF).min(w - 1);
        for y in 0..h {
            if (x0..=x1).any(|xx| wall[y * w + xx]) {
                if top[x] == usize::MAX {
                    top[x] = y;
                }
                bottom[x] = y;
            }
        }
    }

    // 墙的 bbox：收缩量按它的边长算（与离线实验"掩膜按 bbox 收缩 5%"同口径）。
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if wall[y * w + x] {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    // 一面墙都没有：直接返回空域（调用方按"没围出内部"处理，不再算收缩）
    if !any {
        return (vec![false; w * h], [0, 0]);
    }
    let f = shrink_frac.clamp(0.0, 0.45);
    let mx = (((bx1 - bx0 + 1) as f64) * f).round() as usize;
    let my = (((by1 - by0 + 1) as f64) * f).round() as usize;

    // 按 `[mx, my]` 生成内部区域：逐行把左右各内缩 `mx`，逐列把上下各内缩 `my`。
    let build = |mx: usize, my: usize| -> Vec<bool> {
        let mut inside = vec![false; w * h];
        for y in 0..h {
            if left[y] == usize::MAX {
                continue;
            }
            // `+1` 是原来"两端墙之间不含墙"的那 1px，再往内收 `mx`
            let lo = left[y].saturating_add(1 + mx);
            let hi = right[y].saturating_sub(mx);
            if lo >= hi {
                continue;
            }
            for x in lo..hi {
                if top[x] == usize::MAX {
                    continue;
                }
                if y > top[x].saturating_add(my) && y < bottom[x].saturating_sub(my) {
                    inside[y * w + x] = true;
                }
            }
        }
        inside
    };

    let inside = build(mx, my);
    if (mx > 0 || my > 0) && !inside.iter().any(|&b| b) {
        // 收缩把域吃没了（工件很小 / 贴边）：宁可多含一圈边缘，也不要在能出域时直接失败。
        // 这只在极小工件上发生，正常工件（域占 20% 左右）收缩 2% 不会到这里。
        println!(
            "[深度] 收缩 {:.1}%（{mx}×{my}px，按墙 bbox {}×{}）把域吃没了 → 本次按不收缩处理",
            100.0 * f,
            bx1 - bx0 + 1,
            by1 - by0 + 1
        );
        return (build(0, 0), [0, 0]);
    }
    (inside, [mx, my])
}/// 从外轮廓里挑**工件工作面**：面积 ≥ 全帧 5%，且域内 z 均值**最小**（离相机最近）。
///
/// 输入是[`fill_enclosed_holes`]填完孔洞的标签图，所以每个候选域已经是完整外轮廓，
/// 内部的沟槽/沉孔不会再把它切开。
///
/// 面积门槛必须够高：1% 时现场选中了 19248px/251.4mm 的小块（标定板/板面凸起），
/// 而真正的白板是 287589px/276.5mm。5%（约 5 万像素）能把这类小块全部滤掉。
/// 剩下多个候选时按 z 均值最小取——工件立在背景上，是画面里离相机最近的那一层。
fn pick_work_domain(label: &[u32], z: &[f64], total: usize, n_dom: u32) -> (u32, usize) {
    let n = n_dom as usize;
    let mut sum = vec![0.0f64; n + 1];
    let mut cnt = vec![0usize; n + 1];
    // 面积按**域内全部像素**算（孔洞填充进来的像素也算面积），z 均值只对真实深度点求
    let mut zc = vec![0usize; n + 1];
    for (idx, &l) in label.iter().enumerate() {
        let l = l as usize;
        if l == 0 {
            continue;
        }
        cnt[l] += 1;
        if z[idx] > 0.0 {
            sum[l] += z[idx];
            zc[l] += 1;
        }
    }
    let mut cands: Vec<(u32, usize, f64)> = (1..=n)
        .filter(|&l| cnt[l] * 20 >= total) // 面积 ≥ 5% 全帧
        .map(|l| {
            let zm = if zc[l] > 0 { sum[l] / zc[l] as f64 } else { f64::INFINITY };
            (l as u32, cnt[l], zm)
        })
        .collect();
    cands.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    if cands.len() > 1 {
        println!(
            "[深度] 候选域（像素/z均值，最近的在前）：{}",
            cands
                .iter()
                .take(5)
                .map(|c| format!("{}px/{:.1}mm", c.1, c.2))
                .collect::<Vec<_>>()
                .join("  ")
        );
    }
    if cands.is_empty() {
        // 没有候选是最难排查的一种：调用方只会拿到 0，看不出"是面积不够还是根本切太碎"。
        // 这里把**实际最大的域**和门槛一起报出来，一眼就能判断差多少。
        let (best_c, best_l) = (1..=n)
            .map(|l| (cnt[l], l))
            .max_by_key(|&(c, _)| c)
            .unwrap_or((0, 0));
        println!(
            "[深度] 无满足面积门槛的域：最大域 {} 像素（{:.2}% 全帧，门槛 {:.2}% = {} 像素），\
             共 {n} 个域；最大域 mean z = {:.1}mm",
            best_c,
            100.0 * best_c as f64 / total.max(1) as f64,
            100.0 * 0.05,
            total / 20,
            if best_l > 0 && zc[best_l] > 0 { sum[best_l] / zc[best_l] as f64 } else { f64::NAN }
        );
    }
    cands.first().map(|c| (c.0, c.1)).unwrap_or((0, 0))
}

/// Otsu 阈值：在 `vals` 的等宽直方图上找**最大类间方差**的分割点。
///
/// 用等宽直方图而不是对所有候选值逐一试：`z` 的有效位数只有 0.1mm，
/// 但取值可达几十万种；256 个 bin 在这个量程上分 bin 宽约 0.2mm，比量化步长还细。
///
/// 全等（`max == min`）时返回该值——调用方靠"两层均值差"判断值不值得分层，
/// 这里不需要为退化情形单独设计。
fn otsu_threshold(vals: &[f64]) -> f64 {
    const BINS: usize = 256;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(hi > lo) {
        return lo;
    }
    let scale = (BINS as f64 - 1.0) / (hi - lo);
    let mut hist = vec![0usize; BINS];
    for &v in vals {
        hist[(((v - lo) * scale).round() as usize).min(BINS - 1)] += 1;
    }
    let total = vals.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let (mut w0, mut sum0, mut best_var, mut best_i) = (0.0_f64, 0.0_f64, -1.0_f64, 0usize);
    for (i, &c) in hist.iter().enumerate() {
        w0 += c as f64;
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 <= 0.0 {
            break;
        }
        sum0 += i as f64 * c as f64;
        let (m0, m1) = (sum0 / w0, (sum_all - sum0) / w1);
        let var = w0 * w1 * (m0 - m1) * (m0 - m1);
        if var > best_var {
            best_var = var;
            best_i = i;
        }
    }
    lo + best_i as f64 / scale
}

/// 域内**分层清理**：把混进工作面域的背景/桌面剔出去，只留下离相机最近的那层工件。
///
/// # 为什么需要
///
/// [`ray_scan_domain`] 只保证"每行/列最外侧墙之间"，不保证"墙之间只有工件"。画面里若还有
/// 桌面边缘、反光假墙、画面边界这些**更外侧的墙**，域会一路扩到它们那里，于是域内同时含
/// 工件与桌面两层。离线 5 组实测（`R32-59`）：域里混进 **20%~34%** 的桌面、两层相差
/// **12.7~18.7mm**。后果是二次面/ NURBS 面对的是"两个面拼一张面"——全场 `rms` 3.3~8.9mm，
/// 而主体 `rms` 只有 1.5mm。**加帧、加控制点密度、收缩、残差剔除都压不掉它**：
/// 收缩只动边缘（污染在域内部），剔除解决不了"两个面拼一张面"。
///
/// # 判据（四道，缺一不可）
///
/// 1. 对域内有效 `z` 做 [`otsu_threshold`]，一分二；
/// 2. 两层**均值差 ≥ `gap_mm`**——否则域内本就单峰，没有可分的；
/// 3. **两层的交界必须落在台阶墙上**（`frac_on_wall ≥ 0.35`）。这是"真两层"与
///    "连续曲面被 Otsu 硬切"的分水岭：工件立在桌面上，两者的交界就是台阶墙本身；
///    而马鞍面/抛物面这类连续曲面，Otsu 会把等值线切在曲面中间，那里根本没有墙。
///
///    **这一条是必须的**：马鞍面工件 z 跨度 19mm、Otsu 两层差 12.6mm，只按 1+2 判
///    就会把工件的远侧一半当成"桌面"剔掉——域从 200×200 缩成 200×130，点云缺一块，
///    配准后误差凭空翻倍。离线实测踩过这个坑。
///
///    统计交界时**无深度像素（`z <= 0`）不参与**：域是按墙几何圈的，里面的空洞/反光
///    失效像素同样属于本域，但它们既不在近层也不在远层，算进分母只会把比例稀释掉。
/// 4. 近层面积 ≥ `min_keep_frac` × 原面积，且只保留**最大连通域**（防反光把工件切碎）。
///
/// # 为什么取"离相机近"的那层
///
/// 这是本链路一直在用的物理先验（[`pick_work_domain`] 按域内 `z` 均值最小选域）：
/// 工件立在桌面上，它的工作面一定比周围的背景更靠近相机。例外是"工件在凹槽里"，
/// 那种场合第 4 条保护会挡住。
///
/// # 为什么不用"相邻像素差"分层
///
/// 台阶过渡带被噪声摊到 5~20px 宽（`R32-35` 观测），相邻像素的差只有 1~4mm，
/// 用相邻差当判据永远跨不过那道坎。Otsu 看的是**整域分布**，不受过渡带宽影响。
///
/// 返回 `(新 best, 新面积, 新域数, 诊断说明)`；不做分层时原样返回前三个。
#[allow(clippy::too_many_arguments)]
fn split_domain_layers(
    z: &[f64],
    wall: &[bool],
    label: &mut [u32],
    best: u32,
    w: usize,
    h: usize,
    gap_mm: f64,
    min_keep_frac: f64,
) -> (u32, usize, u32, Option<String>) {
    let count = |label: &[u32], l: u32| label.iter().filter(|&&x| x == l).count();
    let area0 = count(label, best);
    if best == 0 || gap_mm <= 0.0 || area0 == 0 {
        return (best, area0, label.iter().copied().max().unwrap_or(0), None);
    }
    let n_dom_now = label.iter().copied().max().unwrap_or(0);
    // 域内有效的 z
    let mut zv: Vec<f64> = Vec::with_capacity(area0);
    for (i, &l) in label.iter().enumerate() {
        if l == best && z[i] > 0.0 {
            zv.push(z[i]);
        }
    }
    if zv.len() < 100 {
        return (best, area0, n_dom_now, None);
    }
    let thr = otsu_threshold(&zv);
    let (mut n_near, mut s_near, mut n_far, mut s_far) = (0usize, 0.0_f64, 0usize, 0.0_f64);
    for &v in &zv {
        if v <= thr {
            n_near += 1;
            s_near += v;
        } else {
            n_far += 1;
            s_far += v;
        }
    }
    if n_near == 0 || n_far == 0 {
        return (best, area0, n_dom_now, None);
    }
    let (m_near, m_far) = (s_near / n_near as f64, s_far / n_far as f64);
    let gap = m_far - m_near; // z 小 = 离相机近，所以"远层减近层"为正
    if gap.abs() < gap_mm {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm < {gap_mm:.0}mm（近层 {:.1}mm 占 {:.0}%），不分层",
                gap.abs(),
                m_near,
                100.0 * n_near as f64 / zv.len() as f64
            )),
        );
    }
    // 近层 mask
    let near: Vec<bool> = (0..label.len())
        .map(|i| label[i] == best && z[i] > 0.0 && z[i] <= thr)
        .collect();
    // 交界处有多少落在台阶墙上——真两层 vs 连续曲面的分水岭。
    //
    // **无深度像素不参与交界统计**：`label` 是墙几何圈出来的域，域内的空洞、反光失效、
    // 超量程像素（`z <= 0`）同样是 `label == best`，但它们既不在近层也不在远层，只是
    // 没测到。把它们算进分母会让 `frac_on_wall` 按"域内有效率"直接打折（现场有效率
    // 40%~60% → 分母翻倍），0.35 这道门几乎不可能通过，域内分层事实上是关着的。
    // 所以只统计**两端都有深度**的相邻对（近层像素本身已由 `near` 保证 `z > 0`）。
    let (mut n_border, mut n_on_wall) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if label[i] != best || !near[i] {
                continue;
            }
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if label[j] != best || near[j] || z[j] <= 0.0 {
                    continue;
                }
                n_border += 1;
                if wall[j] {
                    n_on_wall += 1;
                }
            }
        }
    }
    let frac_on_wall = if n_border > 0 {
        n_on_wall as f64 / n_border as f64
    } else {
        0.0
    };
    if frac_on_wall < 0.35 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm，但交界只有 {:.0}% 落在台阶墙上（{} 像素交界）→ \
                 这是**连续曲面**被 Otsu 硬切（马鞍面/抛物面本身就跨十几毫米），不分层",
                gap.abs(),
                100.0 * frac_on_wall,
                n_border
            )),
        );
    }
    let area_near = near.iter().filter(|&&b| b).count();
    if (area_near as f64) < min_keep_frac * area0 as f64 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm 且交界在墙上（{:.0}%），但近层只剩 {:.0}%（<{:.0}% 保护）——\
                 可能工件本身就在远侧，剔近层会删错",
                gap.abs(),
                100.0 * frac_on_wall,
                100.0 * area_near as f64 / area0 as f64,
                100.0 * min_keep_frac
            )),
        );
    }
    let (nl, nl_best, nl_n) = label_components(&near, w, h);
    if nl_best == 0 || nl_n < 9 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!("域内两层差 {:.1}mm 但近层连通域不足（最大 {nl_n}px），不分层", gap.abs())),
        );
    }
    // 重建 label：只留近层的最大连通域（编号统一成 1，其它域清掉——下游只用 best）
    for (i, &l) in nl.iter().enumerate() {
        label[i] = if l == nl_best { 1 } else { 0 };
    }
    (
        1,
        nl_n,
        1,
        Some(format!(
            "两层差 {:.1}mm（近层 {:.1}mm / 远层 {:.1}mm，阈值 {thr:.1}mm）、\
             交界 {:.0}% 落在台阶墙上 → **剔掉远层**：域 {}px → {}px（保留 {:.0}%），\
             剔掉的 {}px 是背景",
            gap.abs(),
            m_near,
            m_far,
            100.0 * frac_on_wall,
            area0,
            nl_n,
            100.0 * nl_n as f64 / area0 as f64,
            area0 - nl_n
        )),
    )
}

/// 把已拟合的二次面组装成 `Surface`（域按点云在基准面上的投影范围外扩 10%）。
fn build_quadric(
    fitted: crate::planning::surface::Fitted,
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

/// 从 STL 拟合面（二进制与 ASCII 都支持）。
///
/// **两段式**：先试单片二次面（平面/柱/球/锥够用时最准最省）；残差超限再降级为
/// **分块双二次 Bézier**（自由曲面），即"算在 Bézier"。
pub fn from_stl(
    path: &str,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
) -> Result<Surface> {
    let verts = stl_vertices(path)?;
    ensure!(!verts.is_empty(), "STL 里没有顶点：{path}");
    let pts = thin(&verts, MAX_FIT_POINTS);
    if let Ok(f) = fit_patch(&pts, t_b_p, "cad") {
        if f.fit.rms_mm <= 0.5 {
            println!("[面] CAD(STL)：单片二次面残差 {:.3}mm → 按二次面处理", f.fit.rms_mm);
            return Ok(build_quadric(f, &pts, t_b_p, plane_id, model_id, "cad"));
        }
        println!(
            "[面] CAD(STL)：单片二次面残差 {:.2}mm 超限 → 降级为分块 Bézier（自由曲面）",
            f.fit.rms_mm
        );
    }
    from_bezier_cloud(&pts, t_b_p, plane_id, model_id, 20.0)
}

/// `.nurbs.json`：CAD 导出的 NURBS 面（**存储形式**）。
///
/// 格式（单位 mm，控制点在 `frame` 局部系）：
/// ```jsonc
/// { "deg": [3,3],
///   "knots_u": [...], "knots_v": [...],
///   "ctrl": [[x,y,z,w], ...],        // 行主序，nv × nu
///   "domain": [u0,u1,v0,v1],         // 仅兼容旧文件：现在用控制点 xy 范围，不再读它
///   "frame": [x,y,z,qx,qy,qz,qw] }   // 可选；缺省 = t_b_p
/// ```
///
/// **控制点会被折算到 `p` 系**（`t_p_b · frame`），`patch.frame` 统一写成 `t_b_p`：
/// `(u,v)` 从此恒在 `p` 系，与 `points[]` 同一口径（见 `Surface::compile` 的校验）。
///
/// 加载后立刻 `compile()` 成 Bézier：之后所有求值/求交/距离都走 Bézier，不再读 NURBS。
pub fn from_nurbs(
    path: &str,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
) -> Result<Surface> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NurbsFile {
        deg: [usize; 2],
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        ctrl: Vec<[f64; 4]>,
        #[serde(default)]
        domain: Option<[f64; 4]>,
        #[serde(default)]
        frame: Option<[f64; 7]>,
    }
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读 NURBS 文件失败：{path}"))?;
    let nf: NurbsFile = serde_json::from_str(&text)
        .with_context(|| format!("NURBS 文件不是合法 JSON 或含未知字段：{path}"))?;
    let frame = nf.frame.unwrap_or(t_b_p);
    if let Some(d) = nf.domain {
        println!(
            "[面] 文件里的 domain [{:.1}..{:.1}]×[{:.1}..{:.1}] 已忽略：定义域改用控制点的 xy 范围（`p` 系）",
            d[0], d[1], d[2], d[3]
        );
    }
    // 控制点：先按 `frame` → `p` 折算（mm），再 mm → m（w 不动）
    let mut ctrl = nf.ctrl;
    {
        let fr = crate::public::geom::pose7_to_iso(&frame)?; // 局部 → b（mm）
        let t_p_b = crate::public::geom::pose7_to_iso(&t_b_p)?.inverse(); // b → p（mm）
        let m = t_p_b * fr;
        for c in &mut ctrl {
            let q = m.transform_point(&na::Point3::new(c[0], c[1], c[2]));
            c[0] = q.x;
            c[1] = q.y;
            c[2] = q.z;
        }
    }
    for c in &mut ctrl {
        c[0] *= 0.001;
        c[1] *= 0.001;
        c[2] *= 0.001;
    }
    // 定义域必须**先**定好再编译：`SurfPatch::compile` 用 `domain` 的长度把节点参数界
    // 线性映射成毫米。给全开 `±1000` 再回来改 domain，映射已经按 2000mm 展开了——
    // `(u,v)` 与物理 xy 差一个比例，板区判据与跨面比较全部失效（且不报错）。
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &ctrl {
        x0 = x0.min(c[0] * 1000.0);
        x1 = x1.max(c[0] * 1000.0);
        y0 = y0.min(c[1] * 1000.0);
        y1 = y1.max(c[1] * 1000.0);
    }
    ensure!(
        x1 > x0 && y1 > y0,
        "CAD NURBS 的控制点在 xy 上退化成一条线（x 跨 {:.2}mm、y 跨 {:.2}mm）：\
         检查控制点是否落在 `p` 系 xy 平面上",
        (x1 - x0),
        (y1 - y0)
    );
    let nurbs = crate::planning::surface::NurbsData {
        deg: nf.deg,
        knots_u: nf.knots_u,
        knots_v: nf.knots_v,
        ctrl,
    };
    let mut patch = SurfPatch {
        params: [0.0; 10],
        frame: t_b_p,
        domain: [x0, x1, y0, y1],
        nurbs: Some(nurbs),
        bezier: Vec::new(),
        fit: FitStat {
            rms_mm: 0.0,
            max_mm: 0.0,
            n: 0,
            cond: 0.0,
            source: "cad".to_string(),
            fitted: true,
            ..Default::default()
        },
    };
    patch.compile()?;
    println!(
        "[面] CAD(NURBS)：{} 阶 × {} 阶，编译成 {} 段 Bézier（已折算到 `p` 系）",
        patch.nurbs.as_ref().map(|n| n.deg[0]).unwrap_or(0),
        patch.nurbs.as_ref().map(|n| n.deg[1]).unwrap_or(0),
        patch.bezier.len()
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = "cad".to_string();
    // CAD NURBS 是文件导入，没有"帧"的概念；控制点数在 `patches[].nurbs.ctrl` 里，帧数写 0
    s.stats.frames = 0;
    s.patches = vec![patch];
    Ok(s)
}

/// 自由曲面降级：把点云按 `block_mm` 分块，每块拟一张**双二次 Bézier 高度场**。
///
/// 控制点的 `x,y` 取等参位置（`Σ B_i(s)·i/2 = s/2` 精确线性），只有 `z` 是拟合量——
/// 所以曲面在参数域上是"高度场"，`(u,v)` 与工作点一一对应，`sweep`/`raster` 不用改。
/// 分块双二次 **Bézier**（只算不存）：`from_stl` 的自由曲面降级用。
pub fn from_bezier_cloud(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    block_mm: f64,
) -> Result<Surface> {
    from_cloud_impl(points_w_m, t_b_p, plane_id, model_id, block_mm, "cad", false)
}

/// **全局单张 NURBS（B 方案）**：一次最小二乘拟合整片，面片之间天然 C² 连续。
/// 与分块方案的区别：分块各自最优、块边界只是近似连续；这里整片是**同一个模型**，
/// 不存在块边界，误差在最小二乘意义下全局最优。
///
/// 参数化 `s=(x-x0)/(x1-x0)`、`t=(y-y0)/(y1-y0)`，`z(s,t)=Σ Nᵢ(s)Nⱼ(t)cᵢⱼ`，
/// `N` 为三阶 clamped 均匀 B 样条基。每个点每方向只落在 4 个基上，所以正规方程稀疏累积
/// （上万点也不会爆），控制网规模由 `ctrl_mm` 决定（控制点间距）。
///
/// `weights[i]` 给第 `i` 个点一个 < 1 的权重，由 [`from_global_nurbs_robust`] 透传：
/// 常规降级路径传 `None`；P2-13 视差层块的"降权重拟"会传 `Some(&w)`（坏块 `w = 0.1`）。
/// 保留参数是为了让"洞内虚拟点"这条可选路径能随时接回来。
pub fn from_global_nurbs(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
    weights: Option<&[f64]>,
) -> Result<Surface> {
    const DEG: usize = 3;
    // 16 = (DEG+1)²，是全局双三次 NURBS 控制网（4×4）能定出初值的下限。
    // 这是**降级路径**的下限，不是整面入口的下限：`from_points` 只要 3 点（单片二次面），
    // 示教只给 8~12 点时二次面描述不了就会卡在这里——那种场合请改用平面/二次面来源。
    ensure!(
        points_w_m.len() >= (DEG + 1) * (DEG + 1),
        "全局 NURBS 至少要 {} 个点（4×4 控制网，给了 {}）：这是降级路径的下限，\
         示教 8~12 点的场合请改用平面/二次面来源（`from_points` 只要 3 点）",
        (DEG + 1) * (DEG + 1),
        points_w_m.len()
    );
    ensure!(
        weights.map_or(true, |w| w.len() == points_w_m.len()),
        "权重条数必须与点数一致（点 {} 个、权重 {} 条）",
        points_w_m.len(),
        weights.map_or(0, |w| w.len())
    );
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p)?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let local: Vec<na::Vector3<f64>> = points_w_m
        .iter()
        .map(|p| inv.transform_point(&na::Point3::from(*p)).coords)
        .collect();
    // xy 范围用 **2%/98% 分位数**，不用 min/max：板边到布面的过渡带常混进零星点，
    // 用极值会把 `domain` 撑到布面上——预览里就表现为"板外那几条线"。
    let mut xs: Vec<f64> = local.iter().map(|p| p.x).collect();
    let mut ys: Vec<f64> = local.iter().map(|p| p.y).collect();
    xs.sort_by(cmp_f64);
    ys.sort_by(cmp_f64);
    let (x0, x1) = (quantile_sorted(&xs, 0.02), quantile_sorted(&xs, 0.98));
    let (y0, y1) = (quantile_sorted(&ys, 0.02), quantile_sorted(&ys, 0.98));
    ensure!(
        x1 > x0 && y1 > y0,
        "点云在基准面内退化成一条线（x 范围 {:.1}mm、y 范围 {:.1}mm）",
        (x1 - x0) * 1000.0,
        (y1 - y0) * 1000.0
    );
    let step = (ctrl_mm.max(2.0) * 0.001).max(0.002);
    let nu = (((x1 - x0) / step).ceil() as usize + 1).clamp(DEG + 1, 40);
    let nv = (((y1 - y0) / step).ceil() as usize + 1).clamp(DEG + 1, 40);
    let knots_u = clamped_knots(nu, DEG);
    let knots_v = clamped_knots(nv, DEG);
    let n = nu * nv;

    // 正规方程：AᵀA·c = Aᵀz（A 每行 16 个非零）。`weights` 给洞内虚拟点一个小于 1 的权重：
    // 它们在洞内没有真实数据竞争，只在"正则想把它拉向邻居"时起一个温和的定位作用。
    //
    // `support[k]` 同时记下每个控制点"被多少数据碰到"——没有数据碰到的控制点就是洞，
    // 解 Laplace 时作为未知量（见 `laplacian_fill`）。
    let mut ata = na::DMatrix::<f64>::zeros(n, n);
    let mut atz = na::DVector::<f64>::zeros(n);
    let mut support = vec![0.0f64; n];
    for (pi, p) in local.iter().enumerate() {
        let wp = weights.map_or(1.0, |w| w[pi]);
        let s = ((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let t = ((p.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&knots_u, DEG, nu, s);
        let bv = basis_at(&knots_v, DEG, nv, t);
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                let idx = j * nu + i;
                atz[idx] += wp * wi * wj * p.z;
                // 只统计"真实数据"的支撑：虚拟点（wp<1）不应把一个洞标成"有数据"
                if wp >= 0.999 {
                    support[idx] += wi * wj;
                }
                for &(i2, wi2) in &bu {
                    for &(j2, wj2) in &bv {
                        ata[(idx, j2 * nu + i2)] += wp * wi * wj * wi2 * wj2;
                    }
                }
            }
        }
    }
    // 正则：λ 取正规方程对角均值的 1e-3。原来的绝对量 1e-9 对几万量级的数据项形同虚设，
    // 边缘覆盖不足时 SVD 解会爆炸——现场控制点 z 出现过 −5.3m ~ +24.8m，面在板角翘起，
    // 预览网格乱飞、边缘判据也跟着乱。
    let diag_mean = (0..n).map(|k| ata[(k, k)]).sum::<f64>() / n as f64;
    let lambda = (diag_mean * nurbs_tik0()).max(1e-12);
    // 零阶 Tikhonov 以数据高度稳健中位为参考面：惩罚 (c−c_ref) 而不是 c 的绝对值。
    // 这样对整面常数平移不再有偏（原点平移不变），但仍保留对高频控制点起伏的收缩。
    let mut z_sorted: Vec<f64> = local.iter().map(|p| p.z).collect();
    z_sorted.sort_by(cmp_f64);
    let z_ref = if z_sorted.is_empty() { 0.0 } else { z_sorted[z_sorted.len() / 2] };
    for k in 0..n {
        ata[(k, k)] += lambda;
        atz[k] += lambda * z_ref;
    }
    // **曲率惩罚（可选，默认关）**：二阶差分正则化。
    //
    // 与上面那条零阶 Tikhonov 的区别是本质的：`ata[k,k] += λ` 惩罚的是**控制点的值**，
    // 而 0 是基准面原点，等于"把面往平面上拉"——对马鞍面本身就带偏，且压不住局部尖峰
    // （尖峰是高频，零阶对它的约束和对整体倾斜一样弱）。
    // 二阶差分 `c[i−1] − 2c[i] + c[i+1]` 才是**曲率**，对常数项与线性项（整体平移/倾斜）
    // 严格无偏，只惩罚"不该有的起伏"。
    //
    // 用 `(1, −2, 1)` 的 3×3 外积累加，等价于 `RᵀR`（R 是二阶差分算子）。
    let curv_k = nurbs_curv_lambda();
    // 曲率惩罚自适应（P1-10）：先用当前只含零阶居中 Tikhonov 的系统解一次初审面 c0，
    // 在内点上统计其逐点高度残差 σ_body；数据越干净（σ_body 小）曲率惩罚越弱，噪声越大越强。
    // 公式 k_eff = curv_k · clamp((σ_body/1.2mm)^1.5, 0.15, 上限)；curv_k<=0 时保持显式关闭。
    //
    // **上限来自配置**（`vision.camera.depth.curv_factor_cap`，默认 1.5 = 原有行为）：它决定
    // 自适应倍数能抬到多高，设 1.0 即"噪声大时不加强、只在干净数据上减弱"。入口已按本次调用的
    // 配置设过全局值，这里直接读——不做环境变量覆盖，免得出现"配置里写的是一个数、跑出来是另一个"。
    let factor_cap: f64 = nurbs_curv_factor_cap();
    let mut k_eff = curv_k;
    if curv_k > 0.0 {
        let svd0 = ata.clone().svd(true, true);
        if let Some(c0) = svd0.solve(&atz, 1e-12).ok() {
            let mut res2 = 0.0f64;
            let mut n_in = 0usize;
            for p in &local {
                let s = ((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let t = ((p.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let bu = basis_at(&knots_u, DEG, nu, s);
                let bv = basis_at(&knots_v, DEG, nv, t);
                let mut zf = 0.0f64;
                for &(i, wi) in &bu {
                    for &(j, wj) in &bv {
                        zf += wi * wj * c0[j * nu + i];
                    }
                }
                let e = (p.z - zf) * 1000.0;
                if e.abs() <= 3.0 {
                    res2 += e * e;
                    n_in += 1;
                }
            }
            if n_in > 0 {
                let sigma_body = (res2 / n_in as f64).sqrt();
                if sigma_body > 1e-6 {
                    let factor = ((sigma_body / 1.2).powf(1.5)).clamp(0.15, factor_cap);
                    k_eff = curv_k * factor;
                    println!(
                        "[面] 曲率惩罚自适应：初审主体残差 {:.3}mm，基础 k={:.2} → 本次 k_eff={:.2}{}",
                        sigma_body,
                        curv_k,
                        k_eff,
                        if factor_cap < 1.5 {
                            format!("（上限配置为 {factor_cap:.2} 倍）")
                        } else {
                            String::new()
                        }
                    );
                }
            }
        }
    }
    if curv_k > 0.0 {
        let l2 = diag_mean * k_eff;
        for j in 0..nv {
            for i in 0..nu {
                let m = j * nu + i;
                for (a, b) in [
                    (i.checked_sub(1).map(|ii| j * nu + ii), (i + 1 < nu).then(|| j * nu + i + 1)),
                    (j.checked_sub(1).map(|jj| jj * nu + i), (j + 1 < nv).then(|| (j + 1) * nu + i)),
                ] {
                    let (Some(a), Some(b)) = (a, b) else { continue };
                    let terms = [(a, 1.0f64), (m, -2.0), (b, 1.0)];
                    for &(p1, c1) in &terms {
                        for &(p2, c2) in &terms {
                            ata[(p1, p2)] += l2 * c1 * c2;
                        }
                    }
                }
            }
        }
    }
    let svd = ata.svd(true, true);
    let mut c = svd
        .solve(&atz, 1e-12)
        .map_err(|e| anyhow::anyhow!("全局 NURBS 正规方程求解失败（{e}）：点太少或分布太集中"))?;
    ensure!(
        c.iter().all(|v| v.is_finite()),
        "全局 NURBS 解出非法值：点云覆盖不足"
    );
    // 控制点补洞：**没有任何真实数据碰到**的控制点，改成解 Laplace（邻域四点的平均）。
    // 这比"在洞里猜虚拟点"干净——不用猜洞内真值、不用权重；边界由有数据的控制点钉住，
    // 解出来的是"最平滑的过渡"，对几毫米的螺钉洞与 R≥100mm 的工件误差在微米级。
    let n_fill = laplacian_fill(&mut c, &support, nu, nv, 400);
    if n_fill > 0 {
        println!("[面] NURBS 控制点补洞：{n_fill} 个无数据控制点按 Laplace 平滑填充");
    }
    // 控制点 z 必须在"工件厚度量级"内：超过 500mm 说明边缘失控（数据覆盖不足/噪声太大）
    let z_max_mm = c.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) * 1000.0;
    ensure!(
        z_max_mm < 500.0,
        "全局 NURBS 边缘失控（控制点 |z| 最大 {z_max_mm:.0}mm > 500mm）：点云在边缘覆盖不足或有飞点，\
         请补采边缘或增大 `ctrl_mm`（降低控制网密度）"
    );

    // 残差（用同一套基重算拟合值）
    //
    // 这里的残差是 **`z` 差**（`|zf − p.z|`）而不是点到面距离：NURBS 是高度场表示，
    // 法向偏差要除以 `√(1+|∇z|²)` 才是真距离。两者在 `|∇z| ≪ 1` 时等价，
    // 而 `3.2` 的面（工件平面/缓曲面）都满足；统计口径靠 `ResidSummary` 与二次面路径对齐，
    // 所以两种来源的 `rms_body_mm` / `outlier_frac` 可以横向比。
    let mut res: Vec<f64> = Vec::with_capacity(local.len());
    for p in &local {
        let s = ((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let t = ((p.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&knots_u, DEG, nu, s);
        let bv = basis_at(&knots_v, DEG, nv, t);
        let mut zf = 0.0;
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                zf += wi * wj * c[j * nu + i];
            }
        }
        res.push((zf - p.z) * 1000.0);
    }
    let summary = crate::planning::surface::ResidSummary::from_signed(
        res,
        crate::planning::surface::REJECT_MM,
    );
    let (rms, max) = (summary.rms_mm, summary.max_mm);

    // 控制点 xy 必须取 **Greville 横坐标**（`t_i = Σknots/(deg)`），不能取等距 `i/(nu-1)`：
    // Greville 满足 `Σ Nᵢ(u)·tᵢ = u`，所以当 `x_i = x0+(x1-x0)·t_i` 时曲线满足 `x(u) = x0+(x1-x0)·u`
    // —— xy 与参数**严格线性**。等距则不然：各 Bézier 段的 xy 范围会互相重叠，
    // `hit_uv` 按段范围过滤时会命中错的段，预览就出现跳变的斜线。
    let gu = greville(&knots_u, DEG, nu);
    let gv = greville(&knots_v, DEG, nv);
    let mut ctrl = Vec::with_capacity(n);
    for j in 0..nv {
        for i in 0..nu {
            let px = x0 + (x1 - x0) * gu[i];
            let py = y0 + (y1 - y0) * gv[j];
            ctrl.push([px, py, c[j * nu + i], 1.0]);
        }
    }
    let mut patch = SurfPatch {
        params: [0.0; crate::planning::surface::PARAM_LEN],
        frame: t_b_p,
        domain: [x0 * 1000.0, x1 * 1000.0, y0 * 1000.0, y1 * 1000.0],
        nurbs: Some(NurbsData {
            deg: [DEG, DEG],
            knots_u,
            knots_v,
            ctrl,
        }),
        bezier: Vec::new(),
        fit: FitStat {
            rms_mm: rms,
            max_mm: max,
            n: local.len(),
            cond: 0.0,
            source: source.to_string(),
            fitted: true,
            rms_body_mm: summary.rms_body_mm,
            p50_mm: summary.p50_mm,
            p95_mm: summary.p95_mm,
            mean_signed_mm: summary.mean_signed_mm,
            outlier_frac: summary.outlier_frac,
        },
    };
    patch.compile()?;
    println!(
        "[面] 全局 NURBS：控制网 {nu}×{nv}（间距 {ctrl_mm:.0}mm），编译成 {} 段 Bézier，\
         rms {rms:.3}mm（主体 {body:.3}，偏置 {bias:+.3}）、p95 {p95:.3}、max {max:.3}mm、离群率 {of:.1}%",
        patch.bezier.len(),
        body = summary.rms_body_mm,
        bias = summary.mean_signed_mm,
        p95 = summary.p95_mm,
        of = 100.0 * summary.outlier_frac
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    // 全局 NURBS 拟合没有"帧"的概念（点数在 `patches[].fit.n` 里），帧数写 0
    s.stats.frames = 0;
    s.patches = vec![patch];
    Ok(s)
}

/// NURBS 全局拟合的**曲率惩罚系数**（相对正规方程对角均值的倍数）。
///
/// **默认 3.0**（配置项 `vision.camera.depth.nurbs_curv_k`），由取帧入口
/// （`depth_cloud_from_frames`）每次按本次配置写入——拟合函数本身没有配置通道，
/// 所以这一项是进程级 `static` 而不是参数。
///
/// `0` 即关闭本项，拟合路径退化到只含零阶 Tikhonov 的形式。平面件上会被
/// [`planarity_lambda_guard`] 临时改成 `planar_curv_k`（guard 离开作用域即恢复），
/// 离线实验也可以用 [`set_nurbs_curv_lambda`] 直接改。静态量自身的初值是 `0`，
/// 只有经过取帧入口调用时才会变成配置值——不经过入口的单测/离线工具默认是关的。
static NURBS_CURV_K: AtomicU64 = AtomicU64::new(0);

/// 设置曲率惩罚系数（0 关闭）。见 [`NURBS_CURV_K`] 的说明。
pub fn set_nurbs_curv_lambda(k: f64) {
    NURBS_CURV_K.store(k.to_bits(), Ordering::Relaxed);
}

fn nurbs_curv_lambda() -> f64 {
    f64::from_bits(NURBS_CURV_K.load(Ordering::Relaxed))
}

/// **曲率惩罚自适应倍率上限**（`k_eff / curv_k` 的上界）。默认 `1.5`，与历史行为一致。
///
/// 自适应按初审主体残差 `σ_body` 缩放 `k`，本值限制它能抬多高：设 `1.0` 就是"噪声大时不加强、
/// 只在干净数据上减弱"；下限 `0.15`（再低等于关掉惩罚）由读取处夹住。
/// 与 [`NURBS_CURV_K`] 一样是进程级状态，由入口按本次调用的配置设一次（见 `depth_scan` 里
/// `depth_cloud_from_frames` 里 `set_nurbs_curv_factor_cap` 那一行）。
static NURBS_CURV_CAP: AtomicU64 = AtomicU64::new(0x3FF8000000000000); // 1.5 的位模式

/// 设置曲率自适应倍率上限（见 [`NURBS_CURV_CAP`]）。
pub fn set_nurbs_curv_factor_cap(c: f64) {
    NURBS_CURV_CAP.store(c.to_bits(), Ordering::Relaxed);
}

fn nurbs_curv_factor_cap() -> f64 {
    f64::from_bits(NURBS_CURV_CAP.load(Ordering::Relaxed)).clamp(0.15, 1.5)
}

/// **零阶 Tikhonov 系数**（相对正规方程对角均值）。默认 `1e-3`，与历史行为一致。
///
/// 正则项加在**居中于 `z_ref`** 的位置上：`ata[k,k] += λ; atz[k] += λ·z_ref`，其中 `z_ref`
/// 取本批点 `z` 的稳健中位（基准面局部系）。所以它惩罚的是 `(c − z_ref)`——控制点相对
/// **数据高度**的偏离，而不是相对基准面原点的绝对高度。
///
/// 这一点决定了它的偏置性质：整面的常数平移**不再有偏**（原点平移不变），抬得高的工件
/// 不会被"拉得越狠"；它只收缩偏离数据中位的**高频起伏**。偏置量级约
/// `λ / (AᵀA 的特征值 + λ)`，对角方向约 `1e-3`，但 `AᵀA` 的最小特征值可远小于对角均值，
/// 那些弱约束方向（边缘、覆盖不足处）仍会被压得更狠。
///
/// 它本来的职责是让 `AᵀA + λI` 可逆（原来用绝对量 `1e-9`，对几万量级的数据项形同
/// 虚设，边缘覆盖不足时 SVD 解会爆炸——现场控制点 z 出现过 −5.3m ~ +24.8m）。
///
/// **不要随便调大**：它和曲率惩罚 [`NURBS_CURV_K`] 是两回事，后者对常数/线性项严格无偏。
/// 调大只会让面整体向数据中位收缩，不解决过拟合。
static NURBS_TIK0: AtomicU64 = AtomicU64::new(0x3F50624DD2F1A9FC); // 1e-3 的位模式

/// 设置零阶 Tikhonov 系数（相对对角均值）。见 [`NURBS_TIK0`] 的说明。
pub fn set_nurbs_tik0(k: f64) {
    NURBS_TIK0.store(k.to_bits(), Ordering::Relaxed);
}

fn nurbs_tik0() -> f64 {
    f64::from_bits(NURBS_TIK0.load(Ordering::Relaxed))
}

/// **控制点间距（mm）**。`> 0` 用定值（默认 20），`<= 0` 表示**按数据自适应**。
///
/// 现状是硬编码 `20.0`：控制网 `nu = ceil(span_x / ctrl_mm) + 1`、`nv` 同理，各自夹到
/// `[4, 40]`。这个值对 200mm 见方的工件（11×10 控制点、约 2200 个数据点，即**每个控制点
/// 约 20 个点支撑**）刚好，但对尺度差很多的工件就不合适：
/// - **小工件**（span 50mm）→ `nu = 4`（撞下限），16 个控制点拟合几百个点，模型自由度过剩；
/// - **大工件**（span 500mm）→ `nu = 26`，676 个控制点拟合几千个点，**每点支撑不足 →
///   过拟合**，而且 `[4, 40]` 的上限还会在 span 超过 780mm 时截断。
///
/// 自适应取「每个控制点约 15~20 个点支撑」：`ctrl_mm = sqrt(span_x·span_y / (n / 15))`，
/// 夹到 `[5, 50]`。这样控制网规模随**数据量**走，而不是随**物理尺寸**走。
static NURBS_CTRL_MM: AtomicU64 = AtomicU64::new(0x4034000000000000); // 20.0 的位模式

/// 设置控制点间距（mm）。`<= 0` 表示按数据自适应。见 [`NURBS_CTRL_MM`] 的说明。
pub fn set_nurbs_ctrl_mm(v: f64) {
    NURBS_CTRL_MM.store(v.to_bits(), Ordering::Relaxed);
}

fn nurbs_ctrl_mm() -> f64 {
    f64::from_bits(NURBS_CTRL_MM.load(Ordering::Relaxed))
}

/// 按当前设置与控制点云规模决定控制点间距（mm）。
fn pick_ctrl_mm(points: &[na::Vector3<f64>]) -> f64 {
    let fixed = nurbs_ctrl_mm();
    if fixed > 0.0 {
        return fixed;
    }
    if points.is_empty() {
        return 20.0;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in points {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let sx = (x1 - x0).max(1e-3);
    let sy = (y1 - y0).max(1e-3);
    let n = points.len() as f64;
    // 每个控制点约 15 个数据点支撑；下限 16 个控制点（4×4，刚好是 DEG+1 的平方）
    let target = (n / 15.0).max(16.0);
    ((sx * sy / target).sqrt() * 1000.0).clamp(5.0, 50.0)
}

/// 用已拟合的 NURBS 面重算逐点残差（mm，**带符号**：`zf - z`，正 = 面比点高）。
/// 参数化与 [`from_global_nurbs`] 内部完全一致（`s`/`t` 由 `patch.domain` 归一并夹到 `[0,1]`），
/// 否则重算出来的残差与拟合时用的不是一回事，剔除依据就错了。
///
/// 对外可见是给离线工具用的（`_stl_icp_check`，现已归档到
/// `_test_artifacts/oneoff_scripts/r33_probes_20261219/`）：它要拿"干净点"去跟 STL 配准——
/// 用原始反投影点配准等于让坏点参与姿态估计，实测会把误差从 1.7mm 抬到 4.8mm。
pub fn nurbs_residuals(
    s: &Surface,
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
) -> Option<Vec<f64>> {
    let patch = s.patches.first()?;
    let nurbs = patch.nurbs.as_ref()?;
    let (pu, pv) = (nurbs.deg[0], nurbs.deg[1]);
    let nu = nurbs.knots_u.len().checked_sub(pu + 1)?;
    let nv = nurbs.knots_v.len().checked_sub(pv + 1)?;
    if nu * nv != nurbs.ctrl.len() {
        return None;
    }
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p).ok()?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let d = patch.domain;
    let (x0, x1) = (d[0] * 0.001, d[1] * 0.001);
    let (y0, y1) = (d[2] * 0.001, d[3] * 0.001);
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let mut out = Vec::with_capacity(points_w_m.len());
    for p in points_w_m {
        let l = inv.transform_point(&na::Point3::from(*p)).coords;
        let su = ((l.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let tv = ((l.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&nurbs.knots_u, pu, nu, su);
        let bv = basis_at(&nurbs.knots_v, pv, nv, tv);
        let mut zf = 0.0;
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                zf += wi * wj * nurbs.ctrl[j * nu + i][2];
            }
        }
        out.push((zf - l.z) * 1000.0);
    }
    Some(out)
}

/// 点云 → 全局单张 NURBS，**带残差剔除**（`source == "depth"` 时用这条）。
///
/// # 为什么剔除要放在 NURBS 这一层
///
/// [`from_points`] 里的那次剔除建立在**二次面**的残差上。二次面是 SVD 代数初值 + GN
/// 精修的最小二乘解，对离群点零鲁棒：坏点过半时它会被拉到 7~9mm 的坏解（离线实测
/// 马鞍面工件正是如此），此时"拿它算残差"等于按错误的基准筛点，剔掉的可能反而是好点。
/// 所以那里有 `TRUST_MM` 闸，二次面超过 3mm 就直接跳过剔除。
///
/// NURBS 不一样：正则化（`λ = 1e-3·diag`）+ 局部支撑（每点只落在 4×4 个基上）让单个坏点
/// 的影响被限制在局部，解本身是稳的。所以"按 NURBS 面的残差剔点、再重拟合一次"是
/// 有意义的——剔除的基准可信，重拟合才能真正改进。
///
/// # 三道闸（与二次面那条同口径）
///
/// ① 保留点数 < 50% 放弃（"面本身就碎"的场合）；② 保留 < 16 点放弃（`4×4` 控制点都不够）；
/// ③ 重拟合后**主体 rms** 反而变大则撤销——比主体 rms（`|e| ≤ 3mm` 那部分）而不是全场 rms：
/// 剔点后点集变小，全场 rms 必然跟着动，那个数不能用来判断"模型变好没有"。
fn from_global_nurbs_robust(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
    weights: Option<&[f64]>,
) -> Result<Surface> {
    use crate::planning::surface::REJECT_MM;

    let first = from_global_nurbs(points_w_m, t_b_p, plane_id, model_id, ctrl_mm, source, weights)?;
    {
        let v: Vec<[f64; 3]> = points_w_m.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_14_nurbs_init", &v);
        // 20_final 的默认点云：若精炼被撤销/回退 first，最终面用的就是这份全量点；
        // 成功精炼时由函数末尾的 sub 版本后写覆盖。
        crate::trace::stage_cloud("step_18_fused", &v);
    }
    // 14：NURBS 初拟统计（放在最前，即使后续残差剔除提前返回也留有初拟数据）
    crate::trace::stage_json(
        "step_14_nurbs_init",
        serde_json::json!({"n_points": points_w_m.len(), "rms_mm": first.patches[0].fit.rms_mm, "rms_body_mm": first.patches[0].fit.rms_body_mm, "outlier_frac": first.patches[0].fit.outlier_frac, "note": "全局 NURBS 初拟"}),
    );
    if points_w_m.len() < 32 {
        return Ok(first);
    }
    let Some(res) = nurbs_residuals(&first, points_w_m, t_b_p) else {
        return Ok(first);
    };
    let keep: Vec<usize> = res
        .iter()
        .enumerate()
        .filter(|(_, e)| e.abs() <= REJECT_MM)
        .map(|(i, _)| i)
        .collect();
    let frac = keep.len() as f64 / points_w_m.len() as f64;
    // 15-16 阶段（NURBS 路径的逐点统计）
    crate::trace::stage_json(
        "step_15_residual",
        serde_json::json!({"n_points": points_w_m.len(), "n_keep": keep.len(), "keep_frac": frac, "threshold": REJECT_MM, "note": "残差剔除掩膜（|e|<=阈值）"}),
    );
    let mut abs: Vec<f64> = res.iter().map(|e| e.abs()).collect();
    abs.sort_by(cmp_f64);
    if keep.len() < 16 || frac < MIN_KEEP_FRAC {
        println!(
            "[面] NURBS 残差剔除已跳过：按 {REJECT_MM:.1}mm 会从 {} 点删到 {} 点（{:.0}%，低于 {:.0}% 保护）——\
             残差 p50 {:.2} / P90 {:.2}mm。这说明这张面本身没贴住数据，剔点救不回来，\
             根因在域（是否只含工件）与材质，不在剔除",
            points_w_m.len(),
            keep.len(),
            100.0 * frac,
            100.0 * MIN_KEEP_FRAC,
            quantile_sorted(&abs, 0.5),
            quantile_sorted(&abs, 0.90)
        );
        return Ok(first);
    }
    let sub: Vec<na::Vector3<f64>> = keep.iter().map(|&i| points_w_m[i]).collect();
    // 残差剔除后保留的点（精炼重拟用的输入）
    {
        let v: Vec<[f64; 3]> = sub.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_15_residual", &v);
        crate::trace::stage_cloud("step_16_refine", &v);
    }
    let w_sub: Option<Vec<f64>> = weights.map(|w| keep.iter().map(|&i| w[i]).collect());
    let Ok(second) = from_global_nurbs(&sub, t_b_p, plane_id, model_id, ctrl_mm, source, w_sub.as_deref()) else {
        println!("[面] NURBS 残差剔除已撤销：剔除后重拟合失败，用第一次的结果");
        return Ok(first);
    };
    let (f1, f2) = (&first.patches[0].fit, &second.patches[0].fit);
    if f2.rms_body_mm > f1.rms_body_mm + 1e-9 {
        println!(
            "[面] NURBS 残差剔除已撤销：主体 rms 从 {:.3} 反而升到 {:.3}mm——\
             被剔的是贴合曲面的真实点，按原始点云拟合",
            f1.rms_body_mm, f2.rms_body_mm
        );
        return Ok(first);
    }
    println!(
        "[面] NURBS 残差剔除：{} → {} 点（删 {:.1}%，阈值 {REJECT_MM:.1}mm），\
         主体 rms {:.3} → **{:.3}mm**、全场 {:.3} → {:.3}mm、离群率 {:.1}% → {:.1}%、偏置 {:+.3} → {:+.3}mm",
        points_w_m.len(),
        keep.len(),
        100.0 * (1.0 - frac),
        f1.rms_body_mm,
        f2.rms_body_mm,
        f1.rms_mm,
        f2.rms_mm,
        100.0 * f1.outlier_frac,
        100.0 * f2.outlier_frac,
        f1.mean_signed_mm,
        f2.mean_signed_mm
    );
    crate::trace::stage_json(
        "step_16_refine",
        serde_json::json!({"n_points": sub.len(), "rms_mm": f2.rms_mm, "rms_body_mm": f2.rms_body_mm, "outlier_frac": f2.outlier_frac, "note": "残差剔除后重拟（精炼）"}),
    );
    // 最终面（NURBS 精炼）：用的是残差剔除后保留的子集 sub（< thin 后的全量）
    {
        let v: Vec<[f64; 3]> = sub.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_18_fused", &v);
    }
    Ok(second)
}

/// 控制点补洞：把**没有真实数据支撑**的控制点解成 Laplace 方程（邻域四点的平均）。
///
/// 为什么这样补而不是"在洞里生成虚拟点再拟合"：
/// - 虚拟点要**猜洞内的真值**，猜错就毫无补救——洞内没有真实数据与它竞争，权重再低也压不住
///   （实测平面外推的虚拟点把洞心误差从 0.013mm 推到 9.2mm）；
/// - Laplace 只要求"过渡最平滑"，不问洞内应该多高，边界由有数据的控制点钉死，
///   对几毫米的洞与 R≥100mm 的工件误差在微米级，而且**不需要任何权重**。
///
/// 迭代用 Gauss-Seidel（就地更新，收敛比 Jacobi 快一倍），边界（有支撑的控制点）保持不动。
/// 返回补了多少个点。
fn laplacian_fill(
    c: &mut na::DVector<f64>,
    support: &[f64],
    nu: usize,
    nv: usize,
    iters: usize,
) -> usize {
    // 支撑阈值：一个控制点被 4 个基函数覆盖，正常至少收到 O(点数/N) 的权重。
    // 1e-6 只排掉"完全没碰到"的（洞），不会误伤边缘弱覆盖的点。
    let hole: Vec<bool> = support.iter().map(|s| *s < 1e-6).collect();
    let n_hole = hole.iter().filter(|h| **h).count();
    if n_hole == 0 {
        return 0;
    }
    for _ in 0..iters {
        let mut max_step = 0.0f64;
        for j in 0..nv {
            for i in 0..nu {
                let k = j * nu + i;
                if !hole[k] {
                    continue;
                }
                let (mut sum, mut cnt) = (0.0f64, 0.0f64);
                if i > 0 {
                    sum += c[k - 1];
                    cnt += 1.0;
                }
                if i + 1 < nu {
                    sum += c[k + 1];
                    cnt += 1.0;
                }
                if j > 0 {
                    sum += c[k - nu];
                    cnt += 1.0;
                }
                if j + 1 < nv {
                    sum += c[k + nu];
                    cnt += 1.0;
                }
                if cnt > 0.0 {
                    let v = sum / cnt;
                    max_step = max_step.max((v - c[k]).abs());
                    c[k] = v;
                }
            }
        }
        // 收敛判据按毫米：步长 < 0.001mm 就停（再迭代没有物理意义）
        if max_step * 1000.0 < 1e-3 {
            break;
        }
    }
    n_hole
}

/// 三阶 clamped 均匀节点向量（长度 = `n_ctrl + deg + 1`）。
fn clamped_knots(n_ctrl: usize, deg: usize) -> Vec<f64> {    let inner = n_ctrl.saturating_sub(deg + 1);
    let mut k = vec![0.0; deg + 1];
    for i in 1..=inner {
        k.push(i as f64 / (inner + 1) as f64);
    }
    k.extend(std::iter::repeat_n(1.0, deg + 1));
    k
}

/// Greville 横坐标：`t_i = (knots[i+1] + … + knots[i+deg]) / deg`。
///
/// 满足 `Σ Nᵢ(u)·tᵢ = u`，所以控制点 xy 取 `x0+(x1-x0)·tᵢ` 时，曲线 xy 与参数严格线性，
/// 各 Bézier 段的 xy 范围首尾相接、不重叠。
fn greville(knots: &[f64], deg: usize, n_ctrl: usize) -> Vec<f64> {
    (0..n_ctrl)
        .map(|i| {
            let sum: f64 = (1..=deg).map(|k| knots.get(i + k).copied().unwrap_or(0.0)).sum();
            sum / deg.max(1) as f64
        })
        .collect()
}

/// `u` 落在哪个节点区间（B 样条 de Boor 的 `span`）。
fn find_span(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> usize {
    let n = n_ctrl - 1;
    if u >= knots[n + 1] {
        return n;
    }
    if u <= knots[deg] {
        return deg;
    }
    let mut span = deg;
    while span < n && knots[span + 1] <= u {
        span += 1;
    }
    span
}

/// de Boor：`span` 处非零的 `deg+1` 个基函数值（对应控制点下标 `span-deg ..= span`）。
fn local_basis(knots: &[f64], deg: usize, span: usize, u: f64) -> Vec<f64> {
    let mut n = vec![0.0; deg + 1];
    let mut left = vec![0.0; deg + 1];
    let mut right = vec![0.0; deg + 1];
    n[0] = 1.0;
    for j in 1..=deg {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 1e-12 { n[r] / denom } else { 0.0 };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

/// `(控制点下标, 基函数值)`，只返回非零项。
///
/// 对外可见是给离线工具用的（`_stl_icp_check`，现已归档）：它要在**拟合曲面上**（而不是只在数据点上）
/// 均匀采样来评估绝对精度。只在数据点上评估会漏掉过拟合——NURBS 在数据点之间摆动时，
/// 数据点上的残差完全看不出来。
pub fn basis_at(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> Vec<(usize, f64)> {
    let span = find_span(knots, deg, n_ctrl, u);
    let vals = local_basis(knots, deg, span, u);
    (0..=deg).map(|r| (span - deg + r, vals[r])).collect()
}

/// 分块面的一块：控制网（9 个齐次控制点，`p` 系米）、块范围（mm）与**本块自己的**拟合统计。
///
/// 统计必须按块给：`print_fit` 逐片打印"片N：X 点"，把全局统计塞进每一片会让分块
/// 面的逐片精度诊断退化成同一串数字。
struct CloudBlock {
    ctrl: Vec<[f64; 4]>,
    dom: [f64; 4],
    fit: FitStat,
}

/// 点云 → 分块双二次面：每块只塞 Bézier 段（不落 NURBS 存储）。
///
/// `fill_gaps = true` 时顺带做"剔除孤立块 + 补被包围的空块"（当前只有单测走这条；
/// 生产入口 [`from_bezier_cloud`] 传 `false`）。
fn from_cloud_impl(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    block_mm: f64,
    source: &str,
    fill_gaps: bool,
) -> Result<Surface> {
    ensure!(
        points_w_m.len() >= 9,
        "分块曲面至少要 9 个点（给了 {}）",
        points_w_m.len()
    );
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p)?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let local: Vec<na::Vector3<f64>> = points_w_m
        .iter()
        .map(|p| inv.transform_point(&na::Point3::from(*p)).coords)
        .collect();
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in &local {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    ensure!(
        x1 > x0 && y1 > y0,
        "点云在基准面内退化成一条线（x 范围 {:.1}mm、y 范围 {:.1}mm）",
        (x1 - x0) * 1000.0,
        (y1 - y0) * 1000.0
    );
    let block = block_mm.max(2.0) * 0.001; // 毫米域给下限（2 mm），再统一换米
    let nx = (((x1 - x0) / block).ceil() as usize).max(1);
    let ny = (((y1 - y0) / block).ceil() as usize).max(1);
    // 每块：控制网（9 个齐次点，米）+ 块范围（mm）+ **本块自己的**拟合统计；保留行列位置，便于判连通
    let mut grid: Vec<Option<CloudBlock>> = (0..nx * ny).map(|_| None).collect();
    let (mut sum2, mut cnt, mut zmax) = (0.0_f64, 0usize, 0.0_f64);
    for j in 0..ny {
        for i in 0..nx {
            let bx0 = x0 + (x1 - x0) * i as f64 / nx as f64;
            let bx1 = x0 + (x1 - x0) * (i + 1) as f64 / nx as f64;
            let by0 = y0 + (y1 - y0) * j as f64 / ny as f64;
            let by1 = y0 + (y1 - y0) * (j + 1) as f64 / ny as f64;
            let mut smp: Vec<(f64, f64, f64)> = Vec::new();
            for p in &local {
                if p.x >= bx0 && p.x <= bx1 && p.y >= by0 && p.y <= by1 {
                    let s = ((p.x - bx0) / (bx1 - bx0)).clamp(0.0, 1.0);
                    let t = ((p.y - by0) / (by1 - by0)).clamp(0.0, 1.0);
                    smp.push((s, t, p.z));
                }
            }
            if smp.len() < 9 {
                continue;
            }
            let Some(c) = fit_bez_quad(&smp) else { continue };
            // 逐点残差（mm，带符号），只在本块内概括——分块面的精度必须按片给，
            // 拿全局统计塞进每一片会让 `print_fit` 打印出一串相同的数字
            let mut block_res: Vec<f64> = Vec::with_capacity(smp.len());
            for &(s, t, z) in &smp {
                let e = (eval_bez_quad(&c, s, t) - z).abs();
                block_res.push((eval_bez_quad(&c, s, t) - z) * 1000.0); // 米 → mm，带符号
                sum2 += e * e;
                zmax = zmax.max(e);
                cnt += 1;
            }
            let blk = crate::planning::surface::ResidSummary::from_signed(
                block_res,
                crate::planning::surface::REJECT_MM,
            );
            let mut ctrl = Vec::with_capacity(9);
            for jj in 0..3 {
                for ii in 0..3 {
                    let px = bx0 + (bx1 - bx0) * (ii as f64 / 2.0);
                    let py = by0 + (by1 - by0) * (jj as f64 / 2.0);
                    ctrl.push([px, py, c[jj * 3 + ii], 1.0]);
                }
            }
            grid[j * nx + i] = Some(CloudBlock {
                ctrl,
                dom: [bx0 * 1000.0, bx1 * 1000.0, by0 * 1000.0, by1 * 1000.0],
                fit: FitStat {
                    rms_mm: blk.rms_mm,
                    max_mm: blk.max_mm,
                    n: smp.len(),
                    cond: 0.0,
                    source: source.to_string(),
                    fitted: true,
                    rms_body_mm: blk.rms_body_mm,
                    p50_mm: blk.p50_mm,
                    p95_mm: blk.p95_mm,
                    mean_signed_mm: blk.mean_signed_mm,
                    outlier_frac: blk.outlier_frac,
                },
            });
        }
    }

    // ---- 连续性：工作面在视野里应当是连成一片的 ----
    if fill_gaps {
        let mut valid: Vec<bool> = grid.iter().map(|g| g.is_some()).collect();
        let total = valid.iter().filter(|&&v| v).count();

        // 1) **剔除离散块**：8 邻域里一个有效块都没有 = 孤立的噪声岛，不参与建面。
        //    保护：如果会删掉一半以上的有效块，说明面本来就碎（或工件很小），不删。
        let mut keep = valid.clone();
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                if valid[idx] && count_neighbors(&valid, nx, ny, i, j, true) == 0 {
                    keep[idx] = false;
                }
            }
        }
        let kept = keep.iter().filter(|&&v| v).count();
        if kept == 0 || kept * 2 < total {
            println!("[面] 离散块剔除已跳过（会把 {total} 个有效块删到 {kept} 个，面本身就碎）");
        } else if kept < total {
            // 标记之外还要**真的从 grid 里清掉**，否则 flatten 时孤立块会原样回来。
            let mut removed = 0usize;
            for (idx, k) in keep.iter().enumerate() {
                if !*k {
                    grid[idx] = None;
                    removed += 1;
                }
            }
            valid = keep;
            println!("[面] 连续性：剔除 {removed} 个离散块（孤立、无相邻面片）");
        }

        // 2) **补空洞**：只补"被包住"的空块（4 邻域 ≥3 且 8 邻域 ≥5），
        //    用周围一圈原始点做反距离加权（IDW）给 3×3 控制点定 z——
        //    边缘外扩的空块不补，否则面会越补越大。
        let mut filled = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                if valid[idx] {
                    continue;
                }
                if count_neighbors(&valid, nx, ny, i, j, false) < 3
                    || count_neighbors(&valid, nx, ny, i, j, true) < 5
                {
                    continue;
                }
                let bx0 = x0 + (x1 - x0) * i as f64 / nx as f64;
                let bx1 = x0 + (x1 - x0) * (i + 1) as f64 / nx as f64;
                let by0 = y0 + (y1 - y0) * j as f64 / ny as f64;
                let by1 = y0 + (y1 - y0) * (j + 1) as f64 / ny as f64;
                let Some(ctrl) = idw_ctrl(&local, bx0, bx1, by0, by1, block) else {
                    continue;
                };
                // 补洞块没有实测点：统计全 0（`n = 0`）。它不是"拟合出来的片"，
                // 质量只能由周围被 IDW 借用的块代表
                grid[idx] = Some(CloudBlock {
                    ctrl,
                    dom: [bx0 * 1000.0, bx1 * 1000.0, by0 * 1000.0, by1 * 1000.0],
                    fit: FitStat { source: source.to_string(), ..Default::default() },
                });
                filled += 1;
            }
        }
        if filled > 0 {
            println!("[面] 连续性：补 {filled} 个空洞（被相邻面片包围、中间缺块）");
        }
    }

    let blocks: Vec<CloudBlock> = grid.into_iter().flatten().collect();
    ensure!(
        !blocks.is_empty(),
        "分块曲面没拟出任何片：每块至少 9 个点——把 `block_mm` 调大或补采点"
    );
    // 全局 rms / max 只用于这一行汇总打印；逐片精度在 `patches[].fit` 里，按片各自统计
    let rms = if cnt > 0 { (sum2 / cnt as f64).sqrt() * 1000.0 } else { 0.0 };
    let mut patches: Vec<SurfPatch> = Vec::with_capacity(blocks.len());
    for CloudBlock { ctrl, dom, fit } in blocks {
        patches.push(SurfPatch {
            params: [0.0; crate::planning::surface::PARAM_LEN],
            frame: t_b_p,
            domain: dom,
            nurbs: None,
            bezier: vec![BezierPatch {
                deg: [2, 2],
                ctrl,
                ub: [dom[0], dom[1]],
                vb: [dom[2], dom[3]],
            }],
            fit,
        });
    }
    println!(
        "[面] 分块 Bézier：{} 片（块 {block_mm:.0}mm），rms {rms:.3}mm，max {:.3}mm",
        patches.len(),
        zmax * 1000.0
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    // 分块面没有"帧"的概念（这一层是点云/网格采样，不是多帧重解），帧数写 0
    s.stats.frames = 0;
    s.patches = patches;
    Ok(s)
}

/// 双二次 Bernstein 基。
fn bern2(s: f64) -> [f64; 3] {
    let m = 1.0 - s;
    [m * m, 2.0 * m * s, s * s]
}

/// 8/4 邻域里有效块的个数（`eight = true` 数 8 邻域，`false` 只数上下左右）。
fn count_neighbors(valid: &[bool], nx: usize, ny: usize, i: usize, j: usize, eight: bool) -> usize {
    let mut n = 0;
    for dj in -1i32..=1 {
        for di in -1i32..=1 {
            if di == 0 && dj == 0 {
                continue;
            }
            if !eight && di.abs() + dj.abs() != 1 {
                continue;
            }
            let (ii, jj) = (i as i32 + di, j as i32 + dj);
            if ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < ny
                && valid[jj as usize * nx + ii as usize]
            {
                n += 1;
            }
        }
    }
    n
}

/// 空洞补块：用空块周围（含外扩 `pad`）的原始点做**反距离加权**，给 3×3 控制点的 `z` 定值。
///
/// 只补"被相邻面片包围"的空块（调用方已判 4/8 邻域），所以这里是**内插**而非外推；
/// 控制点的 `x/y` 仍取该块的等参位置，保证与相邻块边界严格对接。
fn idw_ctrl(
    local: &[na::Vector3<f64>],
    bx0: f64,
    bx1: f64,
    by0: f64,
    by1: f64,
    pad: f64,
) -> Option<Vec<[f64; 4]>> {
    let mut near: Vec<(f64, f64, f64)> = Vec::new();
    for p in local {
        if p.x >= bx0 - pad && p.x <= bx1 + pad && p.y >= by0 - pad && p.y <= by1 + pad {
            near.push((p.x, p.y, p.z));
        }
    }
    if near.len() < 3 {
        return None;
    }
    let mut ctrl = Vec::with_capacity(9);
    for jj in 0..3 {
        for ii in 0..3 {
            let px = bx0 + (bx1 - bx0) * (ii as f64 / 2.0);
            let py = by0 + (by1 - by0) * (jj as f64 / 2.0);
            let (mut sw, mut sz) = (0.0_f64, 0.0_f64);
            for &(x, y, z) in &near {
                let w = 1.0 / ((x - px).powi(2) + (y - py).powi(2) + 1e-12);
                sw += w;
                sz += w * z;
            }
            ctrl.push([px, py, sz / sw, 1.0]);
        }
    }
    Some(ctrl)
}


/// 最小二乘拟合双二次 Bézier 高度场：`z(s,t) = Σ B_i(s)B_j(t) c_ij`（9 个未知量，线性）。
fn fit_bez_quad(smp: &[(f64, f64, f64)]) -> Option<[f64; 9]> {
    let n = smp.len();
    if n < 9 {
        return None;
    }
    let mut a = na::DMatrix::<f64>::zeros(n, 9);
    let mut b = na::DVector::<f64>::zeros(n);
    for (k, &(s, t, z)) in smp.iter().enumerate() {
        let (bs, bt) = (bern2(s), bern2(t));
        for jj in 0..3 {
            for ii in 0..3 {
                a[(k, jj * 3 + ii)] = bs[ii] * bt[jj];
            }
        }
        b[k] = z;
    }
    let at = a.transpose();
    let ata = &at * &a;
    let atb = at * b;
    let sol = ata.lu().solve(&atb)?;
    let mut c = [0.0_f64; 9];
    for i in 0..9 {
        c[i] = sol[i];
    }
    Some(c)
}

/// 双二次 Bézier 求值（`z` 分量）。
fn eval_bez_quad(c: &[f64; 9], s: f64, t: f64) -> f64 {
    let (bs, bt) = (bern2(s), bern2(t));
    let mut z = 0.0;
    for jj in 0..3 {
        for ii in 0..3 {
            z += bs[ii] * bt[jj] * c[jj * 3 + ii];
        }
    }
    z
}

/// 读 STL 的顶点（米）。二进制与 ASCII 自动判。
pub fn stl_vertices(path: &str) -> Result<Vec<na::Vector3<f64>>> {
    let mut f = std::fs::File::open(path).with_context(|| format!("打开 STL 失败：{path}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .with_context(|| format!("读 STL 失败：{path}"))?;
    ensure!(buf.len() >= 15, "STL 文件太短：{path}");

    // 二进制判据：84 + 50·n == 文件长度（这是唯一可靠的分辨方式；
    // 只看开头 "solid" 会把二进制 STL 误判成 ASCII，某些导出器会写这个头）。
    if buf.len() >= 84 {
        let n = u32::from_le_bytes([buf[80], buf[81], buf[82], buf[83]]) as usize;
        if 84 + n * 50 == buf.len() {
            // 每个三角形 50B：法向 3×f32(12B) + 顶点 3×12B + 属性 2B。
            // 顶点必须**按顶点**跨 12B、顶点内跨 4B —— 之前这里是
            // `base + k*12` 配 `v[k]`，等于把三个顶点的 x 分量当成一个点的 xyz，
            // 二进制 STL 的所有三角面因此全是垃圾（ASCII 路径有单测、二进制没有，所以一直没暴露）。
            let rd = |o: usize| -> f64 {
                f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) as f64
            };
            let mut out = Vec::with_capacity(n * 3);
            for i in 0..n {
                let base = 84 + i * 50 + 12; // 跳过法向
                for j in 0..3 {
                    let o = base + j * 12;
                    out.push(na::Vector3::new(rd(o) * 0.001, rd(o + 4) * 0.001, rd(o + 8) * 0.001));
                }
            }
            return Ok(out);
        }
    }
    // ASCII：抓所有 "vertex x y z"
    let text = String::from_utf8_lossy(&buf);
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            ensure!(nums.len() >= 3, "ASCII STL 的 vertex 行解析失败：`{t}`");
            out.push(na::Vector3::new(nums[0] * 0.001, nums[1] * 0.001, nums[2] * 0.001));
        }
    }
    ensure!(!out.is_empty(), "STL 既不是合法二进制、也没有 vertex 行：{path}");
    Ok(out)
}

/// 均匀抽稀到 `max` 个点（保持空间分布，不要只取前 N 个）。
fn thin(points: &[na::Vector3<f64>], max: usize) -> Vec<na::Vector3<f64>> {
    if points.len() <= max {
        return points.to_vec();
    }
    let step = points.len() as f64 / max as f64;
    (0..max)
        .map(|i| points[((i as f64) * step) as usize])
        .collect()
}

/// 已排序切片的经验分位（`q ∈ [0,1]`，取最近秩）。空切片返回 0。
fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let i = (((v.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    v[i.min(v.len() - 1)]
}

/// `sort_by` 的浮点比较：`NaN` 归为相等，避免每处都写 `partial_cmp(..).unwrap_or(..)`。
fn cmp_f64(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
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
    use crate::planning::surface::{REJECT_MM, signed_distance};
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

/// 新面模型 id（本地时间）。
fn new_surface_id() -> String {
    format!("s{}", crate::public::utils::now_stamp())
}

/// 打印一次拟合摘要（三来源共用）。
///
/// **必须同时报"全场"与"主体"两个 rms**：深度来源的面，全场 rms 里混着边缘飞点、
/// 主体 rms 才是识别与加工真正拿到的精度，两者能差 3 倍以上（离线实测 5.03 vs 1.54mm）。
/// 只报一个数会让人在两个方向上误判——看到 5mm 以为算法不行，看到 1.5mm 以为已经够用。
pub fn print_fit(s: &Surface) {
    for (i, p) in s.patches.iter().enumerate() {
        println!(
            "[面] 片{}：{} 点，rms {:.3}mm（**主体 {:.3}**，|e|>{:.0}mm 的占 {:.1}%）、\
             p50 {:.3} / p95 {:.3} / max {:.3}mm，偏置 {:+.3}mm，cond {:.1e}，domain u[{:.0},{:.0}] v[{:.0},{:.0}]",
            i + 1,
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            crate::planning::surface::REJECT_MM,
            100.0 * p.fit.outlier_frac,
            p.fit.p50_mm,
            p.fit.p95_mm,
            p.fit.max_mm,
            p.fit.mean_signed_mm,
            p.fit.cond,
            p.domain[0],
            p.domain[1],
            p.domain[2],
            p.domain[3]
        );
    }
    // 主体 rms 与全场差 2 倍以上时点一句：这是"面形被坏点淹没"的典型形态，
    // 不是拟合算法的问题，加密度/加帧都压不下去（离线实验的结论）。
    if let Some(p) = s.patches.iter().find(|p| p.fit.rms_mm > 0.0) {
        if p.fit.rms_mm > 2.0 * p.fit.rms_body_mm.max(1e-9) && p.fit.outlier_frac > 0.2 {
            println!(
                "[面] 注意：全场 rms 是主体 rms 的 {:.1} 倍、离群率 {:.0}%——\
                 面形被不可信点主导。这一档加控制点密度 / 加帧都压不下来，\
                 要先解决材质与照明（喷哑光、改入射角），或换视位重拍",
                p.fit.rms_mm / p.fit.rms_body_mm.max(1e-9),
                100.0 * p.fit.outlier_frac
            );
        }
    }
    println!(
        "[面] surface_id={} model_id={}（{}）",
        s.surface_id,
        if s.model_id.is_empty() { "（一次性）" } else { s.model_id.as_str() },
        s.basis
    );
}

/// 判断一个路径是不是 STL（给菜单用）。
pub fn is_stl(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("stl"))
        .unwrap_or(false)
}

/// 把 `surface.patches` 的 `(u,v)` 定义域边界投到实时预览（可选显示件）。
///
/// **位姿用"识别那一刻的当前视位"**：调用方把识别时的控制器法兰位姿（`t_b_f`，mm）传进来；
/// 只有拿不到实时位姿时才退回 `current_state.json` 里最近一次记录（臂挪过会整体偏，仅兜底）。
/// 工件系用 `t_b_p_now()`：换件后自动跟着 `t_b_w_now` 走，不画在建面时的旧位置上。
/// 没内参 / 没手眼时静默返回，不阻断建面。
pub fn show_patch_borders(
    cfg: &crate::config::AppConfig,
    surface: &Surface,
    t_b_f_mm: Option<&crate::public::geom::Iso>,
) {
    let (Some(intr), Some(f_c)) = (
        cfg.vision.camera.intrinsics.as_ref(),
        cfg.vision.camera.to_flange.as_ref(),
    ) else {
        return;
    };
    let Ok(f_c) = crate::vision::pose7_to_iso(f_c) else { return };
    // 相机位姿：识别时读到的实时法兰位姿优先
    let t_b_f = match t_b_f_mm {
        Some(t) => *t,
        None => {
            let Ok(state) = crate::execution::load_state_file(&cfg.paths.current_state_json) else {
                return;
            };
            // 全 0 的关节角 = "还没读过状态"（不是真的停在零位），按它 FK 出来的框没有意义
            if !state.current.iter().any(|v| v.abs() > 1e-9) {
                return;
            }
            let Ok(mut solver) = crate::planning::KinematicsSolver::new() else { return };
            let Ok(fk) = solver.solve_fk(&state.current) else { return };
            crate::vision::iso_from_fk(&fk.translation.vector, fk.rotation)
        }
    };
    // 当前工件位置下的 `p` 系 → 基座（首件 = `t_b_p`，换件后 = `t_b_w_now · t_b_w⁻¹ · t_b_p`）
    let Ok(t_b_p_now) = surface.t_b_p_now() else { return };
    let t_b_p_now = t_b_p_now.into_inner();
    // 局部（= `p`）系 → 相机：`t_ci_b · t_b_p_now`（平移都是 mm，与内参同一口径）。
    //
    // **不要再乘 `patch.frame`**：`frame` 恒等于 `t_b_p`（`Surface::compile` 加载时校验），
    // 而 `t_b_p_now` 已经把"建面时的 p 系"搬到了当前工件位置；再乘一次 frame 等于把 p→b
    // 套两遍，边界会整体飞出视野（这就是"叠加位置对不上"的来源）。
    let t_ci_b = (t_b_f * f_c).inverse();
    let t_ci_local = t_ci_b * t_b_p_now;

    // 边界与网格都取**曲面上的点**（`hit_uv` 给的是 `p` 系米点），不是切平面上的 `(u,v,0)`——
    // 曲面越陡，切平面近似偏得越多。每条线 8mm 一段采样，网格间距 10mm。
    const SAMPLE_MM: f64 = 8.0;
    const GRID_MM: f64 = 10.0;
    const MAX_GRID_LINES: usize = 20; // 每方向上限，避免大面把预览画糊
    /// 相邻采样点允许的屏幕跳变（像素）。8mm 采样在 225mm 视距、fx≈632 下约 22px；
    /// 35px 留 1.5 倍余量，再大就是投影/段命中出了问题——宁可断线，也不要拉一条短而乱的线。
    const MAX_JUMP_PX: f64 = 35.0;

    let mut segments = Vec::new();
    for patch in &surface.patches {
        let project = |u: f64, v: f64| -> Option<[f64; 2]> {
            let (p, _n, _s, _t) = patch.hit_uv(u, v)?;
            let p_mm = p * 1000.0;
            super::pnp::project(&t_ci_local, &[p_mm.x, p_mm.y, p_mm.z], intr)
        };
        // 沿 (a → b) 采样成折线；投影断掉的地方不连线（别把相机后面的点连进来）。
        // 另外：相邻 8mm 采样点在画面上不可能跳很远——**跳变就断线**，否则一次段命中错位
        // 会在画面上拉出一条贯穿全图的斜线。
        let draw = |segments: &mut Vec<[crate::vision::overlay::Px; 2]>,
                    a: (f64, f64),
                    b: (f64, f64)| {
            let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
            let n = ((len / SAMPLE_MM).ceil() as usize).clamp(1, 64);
            let mut prev: Option<[f64; 2]> = None;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                match project(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t) {
                    Some(px) => {
                        if let Some(q) = prev {
                            if (px[0] - q[0]).hypot(px[1] - q[1]) <= MAX_JUMP_PX {
                                segments.push([
                                    crate::vision::overlay::Px::new(q[0], q[1]),
                                    crate::vision::overlay::Px::new(px[0], px[1]),
                                ]);
                            }
                        }
                        prev = Some(px);
                    }
                    None => prev = None,
                }
            }
        };
        let [u0, u1, v0, v1] = patch.domain;

        // 1) 定义域边界
        draw(&mut segments, (u0, v0), (u1, v0));
        draw(&mut segments, (u1, v0), (u1, v1));
        draw(&mut segments, (u1, v1), (u0, v1));
        draw(&mut segments, (u0, v1), (u0, v0));

        // 2) 内部曲面网格：u 方向等参线（固定 u，v 走一遍）与 v 方向等参线（固定 v）
        let nu = (((u1 - u0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nu {
            let u = u0 + (u1 - u0) * k as f64 / (nu + 1) as f64;
            draw(&mut segments, (u, v0), (u, v1));
        }
        let nv = (((v1 - v0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nv {
            let v = v0 + (v1 - v0) * k as f64 / (nv + 1) as f64;
            draw(&mut segments, (u0, v), (u1, v));
        }
    }

    if segments.is_empty() {
        println!("[预览] 面片边界不在当前视野里（定义域覆盖全视野时没有边界可画）");
        return;
    }
    let n_seg = segments.len();
    let mut ov = crate::vision::overlay::Overlay::new();
    ov.segments = segments;
    crate::vision::overlay::set(ov);
    println!(
        "[预览] 面片边界 + 内部网格已叠加到 http://127.0.0.1:8080（{} 片、{n_seg} 段线；按识别时的当前视位）",
        surface.patches.len()
    );
}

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
    t_ci_p: &crate::vision::Iso,
    note: &str,
) -> (Vec<crate::planning::work::PointRecord>, usize) {
    use crate::planning::work::PointRecord;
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
fn refine_landed(
    cfg: &crate::config::AppConfig,
    rough: &[crate::vision::obs_session::LandedObs],
    surface: &Surface,
    t_ci_p: &crate::vision::Iso,
) -> Result<Vec<crate::planning::work::PointRecord>> {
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
pub fn land_pixels(
    cfg: &crate::config::AppConfig,
    dets: &[crate::vision::feature_detect::FeatureObs],
    surface: &Surface,
    t_ci_p: &crate::vision::Iso,
) -> Vec<crate::planning::work::PointRecord> {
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

/// 3.2 工作面识别：选来源 → 拟合 → **清点确认** → 写 `surface`。
///
/// 面形一变，`points[]` 的 `(u,v)` 就不再对应同一张面，所以与 `2.4` 同一条铁律：
/// **重建即清点**（`steps[]` 一并清，否则它引用的 id 会指向错孔）。
pub fn run_menu(
    cfg: &crate::config::AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
) -> Result<()> {
    use crate::public::prompt;

    let mut file = crate::planning::work::load_for_update(cfg)?;
    let base = file
        .plane
        .clone()
        .context("工序文件里还没有基准面：请先做 2.4 基准面标定")?;
    let (t_b_p, plane_id) = (base.t_b_p, base.plane_id.clone());
    // "2 相机深度" 分支会在这里收下建面时一并识别出的候选点，清空旧点之后落盘
    let mut landed: Vec<crate::planning::work::PointRecord> = Vec::new();

    // 走 `Menu` 框架：`=== 块` + `  1 | ...` 形式，前端才有按钮、日志也完整。
    let mut choice = String::from("1");
    crate::public::menu::Menu::new("3.2 工作面识别（面从哪来）")
        .hint("来源优先级：**CAD > 视觉深度**（同一工件不要混用：精度与分布不同，会互相拉扯）")
        .item("1", "CAD：`.nurbs.json`（NURBS，推荐）或 `.stl`（网格 → 二次面/分块 Bézier）")
        .item("2", "视觉深度：**相机实时深度**（当场取一帧点云，不读文件）")
        .hint("⚠ 板区排除按「板仍在 2.4 建系位置」算；板挪过位置就先移出视野，否则板上的黑格会被当特征挖掉")
        .item("3", "基准面：无数据时兜底（平面 z=0，或指定 z_mm）")
        .run(|key, _args| {
            choice = key.to_string();
            Ok(true)
        })?;

    // 选「视觉深度」时先把相机深度选完、再问模型标识——否则用户先看到
    // 「模型标识:」提示，下一级菜单要等回车后才出来。
    let mut cam_mode = String::from("1");
    // 单视位自己再分在线/离线（与多视位菜单里的「3 离线」对称）
    let mut single_offline = false;
    if choice == "2" {
        crate::public::menu::Menu::new("相机深度")
            .item("1", "单视位识别（原流程，逐位取一轮 3×5 帧建面）")
            .item("2", "多视位识别（9 视位：手动 / 自动 / 离线）")
            .run(|key, _args| {
                cam_mode = key.to_string();
                Ok(true)
            })?;
        if cam_mode == "1" {
            crate::public::menu::Menu::new("单视位识别")
                .item("1", "在线：连机械臂 + 相机，取一轮 3×5 帧建面")
                .item(
                    "2",
                    "离线：读本地 mv_raw_* 目录里的一个视位（不连机械臂、不写工序文件）",
                )
                .run(|key, _args| {
                    single_offline = key == "2";
                    Ok(true)
                })?;
        }
    }

    // 模型标识推迟到各分支真正需要时再问：多视位要先选「手动/自动/离线」菜单，
    // 选完才问模型标识——否则用户先看到「模型标识:」还要回车才见到多视位菜单。
    let ask_mid = || -> String {
        prompt::line("模型标识（同形状工件复用；回车 = 一次性）: ")
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let mut model_id = String::new();

    let surface = match choice.as_str() {
        "1" => {
            model_id = ask_mid();
            let path = prompt::line("CAD 文件（.nurbs.json / .stl）: ").unwrap_or_default().trim().to_string();
            ensure!(!path.is_empty(), "没给路径");
            let s = if is_stl(&path) {
                from_stl(&path, t_b_p, &plane_id, &model_id)?
            } else {
                ensure!(
                    path.to_ascii_lowercase().ends_with(".json"),
                    "CAD 文件只认 `.nurbs.json` 或 `.stl`（STEP/IGES 请先离线导出）"
                );
                from_nurbs(&path, t_b_p, &plane_id, &model_id)?
            };
            print_fit(&s);
            s
        }
        "2" => {
            // 相机深度已在选完来源后立即选过（cam_mode 在外层）
            if cam_mode == "2" {
                // 多视位：各视位只取裸点云（识别仅用于挖洞），融合出面之后才按新面投工作点
                let (mut s, pts) = crate::vision::multiview_observe::menu(cfg, robot, t_b_p)?
                    .ok_or_else(|| anyhow::anyhow!("多视位识别未得到有效融合面"))?;
                landed = pts;
                model_id = ask_mid();
                s.model_id = model_id.clone();
                print_fit(&s);
                s
            } else if single_offline {
                // 离线单视位：与「多视位 → 3 离线」同一定位——复算、落 trace、打印统计，
                // 不写 process_targets（面与点位保持现场那一份）
                let def = crate::public::path::latest_data_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let d = prompt::line(&format!(
                    "离线数据目录（回车 = {}）: ",
                    if def.is_empty() {
                        "手动输入（Data_Warehouse 下没找到带 meta.json 的批次）"
                    } else {
                        &def
                    }
                ))
                .unwrap_or_default();
                let d = if d.trim().is_empty() { def } else { d.trim().to_string() };
                ensure!(
                    !d.trim().is_empty(),
                    "没有可用的离线数据目录：把 `mv_raw_*` / `mv_sim_*` 批次放进 `Data_Warehouse/`，\
                     或直接输入/选择目录"
                );
                let mut ds = crate::vision::offline::load(std::path::Path::new(&d))?;
                let n = ds.views.len();
                ensure!(n > 0, "{} 里没有视位", d);
                for (i, v) in ds.views.iter().enumerate() {
                    println!(
                        "[离线单视位] #{}/{} {}（{} 帧，{}×{}）",
                        i + 1,
                        n,
                        v.label,
                        v.frames.len(),
                        v.depth_w,
                        v.depth_h
                    );
                }
                let pick =
                    prompt::line(&format!("视位序号（1~{n}，回车 = 1）: ")).unwrap_or_default();
                let view = pick
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|v| (1..=n).contains(v))
                    .unwrap_or(1);
                crate::vision::offline::run_single(cfg, &mut ds, view)?;
                println!("[离线单视位] 只做复算与对照，不写工序文件（surface / points 保持原样）");
                return Ok(());
            } else {
            model_id = ask_mid();
            // **一次取帧**：灰度与深度都来自同一批 `Frame`——`depth_cloud_from_camera` 内部
            // 先降噪、再用缓存的灰度帧跑粗识别（`3.3` 的流程，面用 `2.4` 基准面）拿圆、
            // 挖洞、反投影；粗识别结果也从它带出来。
            let rb = match robot {
                Some(r) => r.clone(),
                None => crate::public::session::robot()?,
            };
            let scan = depth_cloud_from_camera(cfg, &rb, t_b_p)?;
            // P1-9：单视位深度拟合把逐点时域 σ̂ 作为逆方差权重（归一到均值 1）交给加权 NURBS；
            // 权重长度异常时由 from_points_weighted 内部回退普通 from_points。
            // 识别链统一在 `p` 系：点云用 `scan.points`，拟合参数域取单位位姿（点已在 p 系）；
            // `Surface.t_b_p` 仍写真实基准面位姿，下游据此把面片搬回 b 系。
            let id = IDENTITY_POSE7;
            let mut s = if scan.point_sigma_mm.len() == scan.points.len() && !scan.points.is_empty() {
                let raw_w: Vec<f64> = scan
                    .point_sigma_mm
                    .iter()
                    .map(|&sg| {
                        let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                        1.0 / (sg * sg + 0.25)
                    })
                    .collect();
                let mean_w = raw_w.iter().sum::<f64>() / raw_w.len() as f64;
                let w: Vec<f64> = raw_w.iter().map(|x| x / mean_w.max(1e-12)).collect();
                from_points_weighted(&scan.points, Some(&w), id, &plane_id, &model_id, "depth")?
            } else {
                from_points(&scan.points, id, &plane_id, &model_id, "depth")?
            };
            s.t_b_p = t_b_p;
            print_fit(&s);
            // ---- 第二遍：同一批像素，换**新面**重投影 → 精确 (u,v) ----
            landed = refine_landed(cfg, &scan.rough, &s, &scan.t_ci_p)?;
            s
            }
        }
        "3" => {
            let z = prompt::line("z_mm（负 = 工作面在基准面下方；回车=0）: ")
                .unwrap_or_default()
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0);
            let mut s = from_plane(t_b_p, &plane_id, z);
            s.model_id = model_id.clone();
            println!("[面] 平面 z={z:.2}mm（domain 全开；凸起/倾斜请改用 1/2）");
            s
        }
        _ => {
            let mut s = from_plane(t_b_p, &plane_id, 0.0);
            s.model_id = model_id.clone();
            println!("[面] 按基准面（平面 z=0）");
            s
        }
    };

    // 面形变了 → 清点（与 2.4 同一条铁律）：点位、工序、观测、**紧固件障碍**一起清。
    //
    // 观测（字段 `holes`，落盘键 `observations`）存的也是 `p` 系 `(u,v)`；面一换，
    // 它们就不在同一张面上，却会被 `merge_into_holes` 当成候选继续参与 2mm 判重——
    // 旧面的坐标与新观测永远差几毫米到几十毫米，结果是"同一个孔每批都新增一个点"。
    // 判据里必须带上 `holes`：否则"点位/工序已空、只剩观测"这种状态下整段被跳过，
    // 观测永远清不掉（这正是恢复前留下孤儿观测的路径）。
    //
    // **障碍也必须算进判据**：它在 `ProcessFile` 顶层，与 `points[]` 同生命周期；
    // 如果判据只看点/工序/观测，就会出现"只标了障碍、没标点"时静默丢弃
    // （用户不知道自己的标注没了），而清空后留下的单边障碍会让 `check_obstacle_ids`
    // 直接拒读整个文件。同 `R29-35` 的孤儿观测，属于同一类漏判。
    let n_obs = file.obstacles.len();
    if !file.points.is_empty()
        || !file.steps.is_empty()
        || !file.holes.is_empty()
        || n_obs > 0
    {
        println!(
            "[面] 注意：现有 {} 个工作点 / {} 条工序 / {} 条观测 / {} 个紧固件障碍将作废\
             （(u,v) 不再对应同一张面）",
            file.points.len(),
            file.steps.len(),
            file.holes.len(),
            n_obs
        );
        if !prompt::confirm("确认清空旧工作点、工序、观测与紧固件障碍？", false, prompt::Eof::Fallback)
            .unwrap_or(false)
        {
            println!("[面] 已取消，旧面保持不变");
            return Ok(());
        }
        file.points.clear();
        file.steps.clear();
        file.holes.clear();
        // 障碍现在在顶层（`R29-51`）：与点位同生命周期，一起清。
        // 它存的是 `p` 系 `(u,v)`，面一换就不再对应当前工作面。
        file.obstacles.clear();
    }
    file.schema = 4;
    // 建面时一并识别出的候选点：**在清空之后**写入（清空是"面换了，旧点作废"，
    // 这批是刚在**新面**上投出来的，与旧点无关）。
    if !landed.is_empty() {
        println!(
            "[面] 一并识别：{} 个候选工作点已写入（未标注——`points[].obstacle` 为空）",
            landed.len()
        );
        for p in &landed {
            println!(
                "    {:<4} {:<6} u={:8.2} v={:8.2} r={:.2}mm",
                p.id, p.kind, p.u_mm, p.v_mm, p.r_mm
            );
        }
        println!(
            "    标注方式：编辑 {}，给对应点加 `\"obstacle\": {{\"std\":\"GB/T 70.1\",\"spec\":\"M4\"}}`，\n\
             并在顶层 `obstacles[]` 补同 `id` 的几何（`kind/u_mm/v_mm/r_mm/r_mask_mm/h_mm/h_eff_mm/frames/std/spec/head`；\n\
             **没有 `plane_id`**——清空铁律保证旧障碍留不下来）；\n\
             或下次进入本菜单时先标注再重建面。",
            cfg.paths.process_targets_json
        );
        file.points = landed;
    }
    file.plane = Some(surface);
    crate::planning::work::save_for(cfg, &file)?;
    println!(
        "[面] 已写入 {}（surface_id={}）",
        cfg.paths.process_targets_json,
        file.plane.as_ref().map(|s| s.surface_id.as_str()).unwrap_or("")
    );
    // 面片边界叠加：只画在预览上，不影响 `surface` 与落盘结果。
    // **必须用识别这一刻的视位**（实时控制器法兰位姿），不能用 current_state 里的旧记录。
    if let Some(s) = file.plane.as_ref() {
        // 离线（没连机械臂）不画预览叠加：没有当前视位
        if let Some(rb) = robot {
            let t_b_f = current_flange_pose(rb);
            show_patch_borders(cfg, s, t_b_f.as_ref());
        }
    }
    println!("[面] 下一步：3.3 识别工作点位（同一批帧里点与面同源）");
    Ok(())
}

/// 读一次**当前**法兰位姿（mm）：控制器上报优先，自算 FK 兜底；失败返回 `None`。
///
/// 与 2.4 建系、3.2 深度取帧同源（`flange_pose_prefer_controller`），保证
/// "识别 → 叠加"用的是同一个位姿。
fn current_flange_pose(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
) -> Option<crate::public::geom::Iso> {
    let q = crate::execution::read_robot_state(robot).ok()?;
    let mut solver = crate::planning::KinematicsSolver::new().ok()?;
    crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)
        .ok()
        .map(|(t, _)| t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ASCII STL：抓 vertex 行并转米。
    #[test]
    fn parse_ascii_stl() {
        let dir = std::env::temp_dir().join("dsh_surface_scan_stl");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.stl");
        std::fs::write(
            &p,
            "solid t\nfacet normal 0 0 1\nouter loop\n\
             vertex 0 0 0\nvertex 10 0 0\nvertex 0 10 0\nendloop\nendfacet\nendsolid t\n",
        )
        .unwrap();
        let v = stl_vertices(p.to_str().unwrap()).unwrap();
        assert_eq!(v.len(), 3);
        assert!((v[1].x - 0.01).abs() < 1e-12);
        std::fs::remove_file(&p).ok();
    }

    /// 二进制 STL：每个三角形 50B，顶点必须按顶点跨 12B、顶点内跨 4B。
    ///
    /// 这条单测是补的：ASCII 路径一直有测、二进制没有，所以"把三个顶点的 x 分量当成
    /// 一个点的 xyz"这个错误活了很久——所有二进制 STL（绝大多数导出器的默认格式）
    /// 读出来都是垃圾，只有跟 STL 配准才会暴露。
    #[test]
    fn parse_binary_stl() {
        // 两个三角形、共 6 个顶点，坐标故意让 x/y/z 各不相同：
        // 一旦按错误的步长读，z 会等于另一个顶点的 x，断言立刻失败。
        let tri: [[[f32; 3]; 3]; 2] = [
            [[0.0, 0.0, 1.0], [10.0, 0.0, 2.0], [0.0, 20.0, 3.0]],
            [[100.0, 0.0, 4.0], [110.0, 200.0, 5.0], [100.0, 220.0, 6.0]],
        ];
        let mut buf: Vec<u8> = vec![0u8; 80];
        buf.extend_from_slice(&2u32.to_le_bytes());
        for t in &tri {
            for _ in 0..3 {
                buf.extend_from_slice(&0f32.to_le_bytes()); // 法向
            }
            for v in t {
                for c in v {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            buf.extend_from_slice(&0u16.to_le_bytes()); // 属性
        }
        let dir = std::env::temp_dir().join("dsh_surface_scan_stl_bin");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t_bin.stl");
        std::fs::write(&p, &buf).unwrap();
        let v = stl_vertices(p.to_str().unwrap()).unwrap();
        assert_eq!(v.len(), 6, "两个三角形应有 6 个顶点");
        // 顶点 1 = (10, 0, 2) mm → (0.010, 0.0, 0.002) m
        assert!((v[1].x - 0.010).abs() < 1e-9, "v1.x={}", v[1].x);
        assert!((v[1].y - 0.0).abs() < 1e-9, "v1.y={}", v[1].y);
        assert!((v[1].z - 0.002).abs() < 1e-9, "v1.z={}（错误步长会读到 0.020）", v[1].z);
        // 顶点 4 = (110, 200, 5) mm
        assert!((v[4].x - 0.110).abs() < 1e-9, "v4.x={}", v[4].x);
        assert!((v[4].y - 0.200).abs() < 1e-9, "v4.y={}", v[4].y);
        assert!((v[4].z - 0.005).abs() < 1e-9, "v4.z={}", v[4].z);
        std::fs::remove_file(&p).ok();
    }

    /// 平面拟合：三个不共线的点应给出 `rms ≈ 0` 的平面，域覆盖这三点。
    #[test]
    fn fit_from_three_points() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let pts = [
            na::Vector3::new(0.0, 0.0, 0.0),
            na::Vector3::new(0.05, 0.0, 0.0),
            na::Vector3::new(0.0, 0.05, 0.0),
            na::Vector3::new(0.05, 0.05, 0.0),
        ];
        let s = from_points(&pts, t_b_p, "p1", "m1", "probe").expect("拟合应成功");
        assert_eq!(s.patches.len(), 1);
        assert!(s.patches[0].fit.rms_mm < 1e-9);
        assert!(s.patches[0].domain[1] >= 50.0, "domain 应覆盖 u=50mm");
    }

    /// 连续性：3×3 块里挖掉中心块 → 应被补上；远处的孤立块 → 应被剔除。
    #[test]
    fn fills_interior_gap_and_drops_isolated_block() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let block = 0.02; // 20 mm
        let mut pts = Vec::new();
        // 3×3 网格（60×60mm），中心块 (1,1) 留空
        for i in 0..3 {
            for j in 0..3 {
                if i == 1 && j == 1 {
                    continue;
                }
                for k in 0..4 {
                    for l in 0..4 {
                        let x = i as f64 * block + k as f64 * block / 3.0;
                        let y = j as f64 * block + l as f64 * block / 3.0;
                        pts.push(na::Vector3::new(x, y, 0.0));
                    }
                }
            }
        }
        // 远处孤立的一小块（没有任何相邻块）
        for k in 0..4 {
            for l in 0..4 {
                pts.push(na::Vector3::new(
                    0.2 + k as f64 * 0.005,
                    0.2 + l as f64 * 0.005,
                    0.0,
                ));
            }
        }
        let s = from_cloud_impl(&pts, t_b_p, "p1", "m1", 20.0, "depth", true).expect("应能建面");
        // 中心空洞被补出来（3×3 内 8 个有效 + 1 个补）
        assert!(
            s.patches.len() >= 9,
            "中心空洞应被补上：实际 {} 片",
            s.patches.len()
        );
        // 孤立块被剔除：不应出现 x 起点在 190mm 以上的面片
        assert!(
            s.patches.iter().all(|p| p.domain[0] < 190.0),
            "远处孤立块应被剔除"
        );
    }

    /// Laplace 补洞对**线性边界精确**：洞里解出来的必须是同一个线性面。
    /// Laplace 补洞：对**线性边界精确**（洞内解出同一个线性面），且支撑全正时是空操作。
    #[test]
    fn laplacian_fill_exact_and_noop() {
        // 1) 线性面：中心 3×3 无数据 → 补 9 个点，值必须落回同一个线性面
        let (nu, nv) = (7usize, 7usize);
        let mut c = na::DVector::<f64>::zeros(nu * nv);
        let mut support = vec![1.0f64; nu * nv];
        for j in 0..nv {
            for i in 0..nu {
                c[j * nu + i] = i as f64 + 2.0 * j as f64;
                if (2..=4).contains(&i) && (2..=4).contains(&j) {
                    support[j * nu + i] = 0.0;
                }
            }
        }
        let n = laplacian_fill(&mut c, &support, nu, nv, 4000);
        assert_eq!(n, 9, "应补 9 个无数据控制点");
        for j in 2..=4 {
            for i in 2..=4 {
                let want = i as f64 + 2.0 * j as f64;
                let got = c[j * nu + i];
                assert!((got - want).abs() < 1e-6, "({i},{j}) got {got} want {want}");
            }
        }
        // 2) 无洞：支撑全正 → 不动任何控制点
        let mut c = na::DVector::<f64>::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let before = c.clone();
        assert_eq!(laplacian_fill(&mut c, &[1.0; 4], 2, 2, 10), 0);
        assert_eq!(c, before);
    }

    /// 支撑全是正数时不该动任何控制点。

    /// B 方案：全局单张 NURBS——一次拟合、单片存 NURBS、编译出 Bézier。
    #[test]
    fn global_nurbs_fits_plane_and_paraboloid() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // 1) 平面：z=0，拟合残差应≈0，面心命中且 z≈0
        let mut flat = Vec::new();
        for i in 0..21 {
            for j in 0..21 {
                let x = (i as f64 - 10.0) / 10.0 * 0.02;
                let y = (j as f64 - 10.0) / 10.0 * 0.02;
                flat.push(na::Vector3::new(x, y, 0.0));
            }
        }
        let s = from_global_nurbs(&flat, t_b_p, "p1", "m1", 10.0, "depth", None).expect("全局 NURBS 应成功");
        assert_eq!(s.patches.len(), 1, "全局方案只有一片");
        assert!(s.patches[0].nurbs.is_some(), "应存 NURBS");
        assert!(s.patches[0].is_bezier(), "应编译出 Bézier");
        assert!(s.patches[0].fit.rms_mm < 1e-6, "平面残差应≈0：{}", s.patches[0].fit.rms_mm);
        let hit = s.point_at(0.0, 0.0).expect("面心应命中");
        assert!(hit.point.z.abs() < 1e-6, "平面中心 z 应为 0：{}", hit.point.z);

        // 2) 非对称曲面：z = -5(x²+y²) + 0.3x —— 用 x 的一次项把"左右"区分开，
        //    `point_at` 若把段参数映射错了（用物理 xy 当参数），符号会反，z 差几个 mm。
        let mut bowl = Vec::new();
        for i in 0..21 {
            for j in 0..21 {
                let x = (i as f64 - 10.0) / 10.0 * 0.02;
                let y = (j as f64 - 10.0) / 10.0 * 0.02;
                bowl.push(na::Vector3::new(x, y, -5.0 * (x * x + y * y) + 0.3 * x));
            }
        }
        let s2 = from_global_nurbs(&bowl, t_b_p, "p1", "m1", 10.0, "depth", None).expect("曲面应成功");
        assert!(s2.patches[0].fit.rms_mm < 0.05, "曲面残差应小：{}", s2.patches[0].fit.rms_mm);
        let h2 = s2.point_at(20.0, 0.0).expect("边缘应命中");
        let z20 = -5.0 * 0.02f64.powi(2) + 0.3 * 0.02; // ≈ -1.4mm
        assert!(
            (h2.point.z - z20).abs() < 5e-4,
            "20mm 处 z 应 ≈ {z20:.4}，实际 {}",
            h2.point.z
        );
        // 中间点：这一处最能暴露"段参数域映射错位"（端点常会碰巧对上）
        let h5 = s2.point_at(5.0, 0.0).expect("中间点应命中");
        let z5 = -5.0 * 0.005f64.powi(2) + 0.3 * 0.005; // ≈ +1.375mm
        assert!(
            (h5.point.z - z5).abs() < 3e-4,
            "5mm 处 z 应 ≈ {z5:.4}，实际 {}（段参数映射错位会让符号反）",
            h5.point.z
        );
        // 各 Bézier 段的参数域必须首尾相接、**不重叠**：重叠会让 `hit_uv` 命中错的段，
        // 预览里表现为跳变的斜线。同向多段在另一个方向有副本，先按 (ub, vb) 去重。
        let mut ub: Vec<[f64; 2]> = s2.patches[0].bezier.iter().map(|b| b.ub).collect();
        ub.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        ub.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
        for w in ub.windows(2) {
            assert!(
                w[0][1] <= w[1][0] + 1e-9,
                "段参数域重叠：{:?} 与 {:?}",
                w[0],
                w[1]
            );
        }
    }

    /// 域内补洞：只填被最大域包围的缺失像素，域外不动（补洞在边缘判断之后）。
    #[test]
    fn fill_holes_only_inside_domain() {
        let (w, h) = (5usize, 5usize);
        let mut z = vec![200.0f64; w * h];
        z[2 * w + 2] = 0.0; // 中心缺失，被域包围
        z[0] = 0.0; // 角落缺失，不在域内
        let mut label = vec![1u32; w * h];
        label[2 * w + 2] = 0;
        label[0] = 0;
        let filled = fill_domain_holes(&z, &mut label, 1, w, h);
        assert_eq!(filled, 1, "只应补中心那一个");
        assert_eq!(label[2 * w + 2], 1);
        assert_eq!(label[0], 0, "角落没被包围，不补");
    }

    /// 窗口累积差：跨 10mm 台阶时，**只在梯度最大处标 1px**，远处与另一侧都不标。
    #[test]
    fn depth_step_wall_marks_single_boundary() {
        // 5×4：前 3 行 z=200、最后一行 z=210（台阶 10mm > 3mm）
        let (w, h) = (5usize, 4usize);
        let mut z = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                z[y * w + x] = if y < 3 { 200.0 } else { 210.0 };
            }
        }
        let wall = depth_step_wall(&z, w, h, 1, 3.0);
        assert!(wall[2 * w], "台阶上侧（梯度最大处）是墙");
        assert!(!wall[3 * w], "墙不带过渡带：下侧不再另标一行");
        assert!(!wall[0], "离台阶远的那行不是墙");

        // 窗口比台阶宽时同样能跨出来（缓过渡也能触发），落点仍是梯度最大处
        let wall_w = depth_step_wall(&z, w, h, 3, 3.0);
        assert!(!wall_w[0], "窗口起点不标，只标真实边界");
        assert!(wall_w[2 * w], "窗口 3px 跨到第 3 行，边界落在第 2 行");
    }

    /// 孔洞填充：被墙环围住的算内部，能通到画面边缘的不算。
    /// 四方向射线：只看每行/列最外侧的墙，内部碎墙不参与——这正是它抗噪声的原因。
    #[test]
    fn ray_scan_ignores_inner_walls() {
        let (w, h) = (9usize, 7usize);
        let mut wall = vec![false; w * h];
        // 外框：行 2/6、列 2/6
        for i in 2..=6 {
            wall[2 * w + i] = true;
            wall[6 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 6] = true;
        }
        // 工件内部一道"噪声墙"
        wall[4 * w + 4] = true;

        let (inside, margin) = ray_scan_domain(&wall, w, h, 0.0);
        assert_eq!(margin, [0, 0], "不收缩时 margin 必须是 0（老行为逐位不变）");
        assert!(inside[4 * w + 4], "内部碎墙也在域内（射线只认最外侧）");
        assert!(inside[3 * w + 3], "碎墙左侧仍是内部");
        assert!(inside[4 * w + 5], "碎墙右侧仍是内部");
        assert!(!inside[1 * w + 1], "外框之外不算内部");
        assert!(!inside[2 * w + 2], "最外侧墙本身不算内部（边界内缩 1px）");

        // 某一行**连同它的 5px 射线带**都没有墙 → 该行整行判为外部（工件没被覆盖到）。
        // 注意不能只清这一行：射线带覆盖 y±2，上下行还有外框墙时该行仍会被判成内部
        // （这正是 5px 带宽要吸收单行锯齿的副作用，见 `ray_scan_domain` 的注释）。
        let mut partial = wall.clone();
        for y in 1..=5 {
            for x in 0..w {
                partial[y * w + x] = false;
            }
        }
        let (inside2, _) = ray_scan_domain(&partial, w, h, 0.0);
        assert!(!inside2[3 * w + 4], "该行连同射线带都没有墙，不能凭空判成内部");
    }

    /// 域收缩：按墙 bbox 边长内缩，收缩后原边缘带必须落在域外；
    /// 收缩把域吃没时必须退回不收缩（而不是直接判失败）。
    #[test]
    fn ray_scan_domain_shrinks_by_bbox_frac() {
        let (w, h) = (21usize, 21usize);
        let mut wall = vec![false; w * h];
        // 外框：行 2/18、列 2/18 → bbox 17×17
        for i in 2..=18 {
            wall[2 * w + i] = true;
            wall[18 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 18] = true;
        }
        let (base, m0) = ray_scan_domain(&wall, w, h, 0.0);
        assert_eq!(m0, [0, 0]);
        assert!(base[10 * w + 10], "中心在域内");
        assert!(base[3 * w + 3], "不收缩时贴边（墙内第 1px）也在域内");

        // 17px × 0.2 ≈ 3px 内缩
        let (shrunk, m) = ray_scan_domain(&wall, w, h, 0.2);
        assert_eq!(m, [3, 3], "17px bbox × 0.2 = 3.4 → 四舍五入 3");
        assert!(shrunk[10 * w + 10], "中心仍在域内");
        assert!(!shrunk[5 * w + 5], "收缩后原边缘带（墙内第 3px）落在域外");
        assert!(shrunk[6 * w + 6], "再往里 1px 就回到域内");

        // 收缩把域吃没：极小工件（5×5 墙环，内空 3×3，**环跨画面中线**）
        // 注意环必须跨中线：扫描是"从边缘向中线"，墙全在中线一侧时会被判成该方向缺口
        let mut tiny = vec![false; w * h];
        for i in 8..=12 {
            tiny[8 * w + i] = true;
            tiny[12 * w + i] = true;
            tiny[i * w + 8] = true;
            tiny[i * w + 12] = true;
        }
        let (t0, _) = ray_scan_domain(&tiny, w, h, 0.0);
        assert!(t0[10 * w + 10], "不收缩时 3×3 内空有域");
        let (t1, mt) = ray_scan_domain(&tiny, w, h, 0.45);
        assert_eq!(mt, [0, 0], "收缩吃没域时必须退回不收缩");
        assert!(t1[10 * w + 10], "退回后与本收缩一致，不至于直接失败");
    }

    /// 2×2 复制检测：四相位全等的合成图必须命中并按半分辨率返回；
    /// 只有两两相同（水平复制）的图不算——那说明是图像内部的真实结构。
    /// 2×2 复制检测与降采样：判据同源、逐帧口径一致。
    #[test]
    fn dup_detect_and_downsample_2x() {
        let (w, h) = (64usize, 48usize);
        // 真值：每个 2×2 块取同一个"底层"值，模拟相机先算 32×24 再复制放大
        let mut dup = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = ((y / 2 * 7 + x / 2 * 3) % 250) as u16 + 5;
                dup[y * w + x] = v;
            }
        }
        assert_eq!(detect_2x2_dup(&dup, w, h), Some((w / 2, h / 2)));

        // 只有水平方向复制（每行 x 与 x+1 相同，但上下行独立）→ 不是 2×2 复制
        let mut hdup = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                hdup[y * w + x] = ((y * 13 + x / 2 * 5) % 250) as u16 + 5;
            }
        }
        assert_eq!(detect_2x2_dup(&hdup, w, h), None);

        // 大片无深度（有效块不足 200）时不下结论
        let mut sparse = vec![0u16; w * h];
        for y in 0..8 {
            for x in 0..8 {
                sparse[y * w + x] = 120;
            }
        }
        assert_eq!(detect_2x2_dup(&sparse, w, h), None, "样本太少不应误判");

        let (w, h) = (4usize, 4usize);
        let d: Vec<u16> = (0..16).collect();
        let s = downsample_2x(&d, w, h);
        assert_eq!(s.len(), 4);
        // 2×2 块左上角：(0,0)=0、(0,2)=2、(2,0)=8、(2,2)=10
        assert_eq!(s, vec![0, 2, 8, 10]);
    }

    /// 降采样取左上角：与检测判据同源，逐帧口径一致。

    /// 自适应 jump：跨度大 → 0.4Δh；跨度小 → 不下探到噪声，夹在 6mm；
    /// 配置值始终是上限；有效点太少时退回配置值。
    ///
    /// 注意用**非零**基准高度：`h = 0.0` 是 `height_above_plane` 的"无深度"哨兵，
    /// 真实场景里 `h` 恰好等于 0.0 的概率可忽略，自适应会把它当无效点过滤掉。
    #[test]
    fn adaptive_jump_follows_span() {
        // 80% 在 5mm、20% 在 30mm → P2=5、P98=30，跨度 25 → 0.4×25=10
        let mut h: Vec<f64> = vec![5.0; 2000];
        for v in h.iter_mut().skip(1600) {
            *v = 30.0;
        }
        assert!((adaptive_jump(&h, 15.0) - 10.0).abs() < 0.5, "{}", adaptive_jump(&h, 15.0));

        // 跨度只有 8mm → 0.4×8=3.2，被 6mm 下限夹住
        let mut h2: Vec<f64> = vec![5.0; 2000];
        for v in h2.iter_mut().skip(1600) {
            *v = 13.0;
        }
        assert!((adaptive_jump(&h2, 15.0) - 6.0).abs() < 1e-9);

        // 跨度 60mm → 0.4×60=24，被配置上限 15mm 夹住
        let mut h3: Vec<f64> = vec![5.0; 2000];
        for v in h3.iter_mut().skip(1600) {
            *v = 65.0;
        }
        assert!((adaptive_jump(&h3, 15.0) - 15.0).abs() < 1e-9, "配置值是上限");

        // 有效点不足 1000 → 直接用配置值（样本不够时分位数没意义）
        let h4 = vec![5.0; 500];
        assert!((adaptive_jump(&h4, 15.0) - 15.0).abs() < 1e-9);
    }

    #[test]
    fn fill_enclosed_holes_fills_interior_only() {
        let (w, h) = (7usize, 7usize);
        // 3×3 的墙环（行 2/4、列 2/4），中心 (3,3) 被围住
        let mut wall = vec![false; w * h];
        for i in 2..=4 {
            wall[2 * w + i] = true;
            wall[4 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 4] = true;
        }
        let (inside, filled) = fill_enclosed_holes(&wall, w, h);
        assert!(inside[3 * w + 3], "环心被围住，算内部");
        assert!(!inside[0], "环外通到画面边缘，算外部");
        assert_eq!(filled, 8, "被填的墙像素 = 环本身 8 个");

        // 墙不闭合（只有一行），外面能绕过去，不算孔洞
        let mut open_wall = vec![false; w * h];
        for i in 2..=4 {
            open_wall[2 * w + i] = true;
        }
        let (inside2, filled2) = fill_enclosed_holes(&open_wall, w, h);
        assert_eq!(filled2, 3, "只有那 3 个墙像素落在内部（它们本身不通到边缘）");
        assert!(inside2[2 * w + 3], "墙像素永远算内部");
        assert!(!inside2[3 * w + 3], "墙后面的空地仍通到边缘，算外部");
    }

    /// 连通标记：只在掩膜内做 4 邻域连通，掩膜外的像素标签为 0。
    #[test]
    fn label_components_marks_mask_only() {
        let (w, h) = (4usize, 3usize);
        let mut mask = vec![false; w * h];
        for x in 0..3 {
            mask[x] = true; // 第 0 行前 3 个像素
        }
        mask[2 * w + 3] = true; // 第 2 行最后 1 个，独立
        let (label, best, n) = label_components(&mask, w, h);
        assert_eq!(n, 3, "最大域 3 像素");
        assert_eq!(best, 1, "先标到的那片编号为 1");
        assert_eq!(label[0], 1);
        assert_eq!(label[1 * w], 0, "掩膜外不标记");
    }

    /// 鲁棒均值：飞点被 MAD 剔掉，剩下的样本按平均降噪（`use_huber = false` 走的就是这条）。
    #[test]
    fn robust_estimate_drops_outlier() {
        // 4 帧在 240 附近 + 1 帧飞点在 260：飞点应被剔除
        let mut v = vec![240.0, 239.8, 260.0, 240.2, 240.1];
        let r = robust_estimate(&mut v, 3.0, 1.0, false).mean;
        assert!(r < 241.0, "飞点 260 应被剔除，实际得到 {r}");
        assert!((r - 240.025).abs() < 1e-6, "剩下 4 帧的平均应为 240.025，得到 {r}");

        // 全部相同：MAD = 0，靠尺度下限兜底，不能把样本剔光
        let mut same = vec![240.0; 5];
        assert!((robust_estimate(&mut same, 3.0, 1.0, false).mean - 240.0).abs() < 1e-9);

        // 少于 3 帧：无从估计尺度，直接平均
        let mut two = vec![240.0, 250.0];
        assert!((robust_estimate(&mut two, 3.0, 1.0, false).mean - 245.0).abs() < 1e-9);

        // 空输入：返回 0（调用方用 0 表示"这一段该像素无效"）
        assert_eq!(robust_estimate(&mut [], 3.0, 1.0, false).mean, 0.0);
    }

    /// 墙修复：真轮廓（两侧有 25mm 落差）保留、无落差的假墙剔除、
    /// 边框上的 8px 缺口被端点配对补上。
    #[test]
    fn repair_walls_drops_flat_and_closes_gap() {
        let (w, hh) = (160usize, 120usize);
        let mut wall = vec![false; w * hh];
        let mut height = vec![0.0f64; w * hh];
        // 内区高 30mm、外区 5mm（台阶 25mm）
        for y in 0..hh {
            for x in 0..w {
                height[y * w + x] = if x > 30 && x < 130 && y > 30 && y < 90 {
                    30.0
                } else {
                    5.0
                };
            }
        }
        // 矩形边框（**1px** 宽，与新流程的输入口径一致），右边中间留 8px 缺口
        for x in 30..=130 {
            wall[30 * w + x] = true;
            wall[89 * w + x] = true;
        }
        for y in 30..=90 {
            wall[y * w + 30] = true;
            if !(55..63).contains(&y) {
                wall[y * w + 129] = true;
            }
        }
        // 一段无落差的假墙（横线，整段都在 5mm 外区里）
        for x in 5..70 {
            wall[110 * w + x] = true;
        }

        let (out, rep) = repair_walls(&height, &wall, w, hh, 10.0, 3);
        assert!(
            rep.dropped_flat >= 1,
            "无落差的假墙必须被剔除：{rep:?}"
        );
        assert!(rep.links >= 1, "缺口必须被补上：{rep:?}");

        // 缺口中点附近应出现墙（补的线）
        let (cx, cy) = (130usize, 58usize);
        let mut hit = false;
        for yy in cy.saturating_sub(3)..=(cy + 3).min(hh - 1) {
            for xx in cx.saturating_sub(3)..=(cx + 3).min(w - 1) {
                if out[yy * w + xx] {
                    hit = true;
                }
            }
        }
        assert!(hit, "缺口处应补上墙");

        // 假墙所在位置应已被清掉
        assert!(!out[110 * w + 40], "无落差的假墙不该留在墙里");
    }

}
