//! 跨视位校准：平面通道（多次重解 `T_b_p`）与孔通道（重叠孔）的联合修正。
//!
//! 两条通道估计的是同一个量——**第 i 批相对基准面的刚体偏移** `Δ_i`，只是观测不同：
//!
//! | 通道 | 观测量 | 自由度 | 需要什么 |
//! |---|---|---|---|
//! | 平面 | 本批重解出来的 `T_b_p(i)` | 6（含倾斜） | 标定板在该视位可见、过四项判据 |
//! | 孔 | 本批的 `u/v` 与历史批的同一批孔 | 面内 3（平移 2 + 旋转 1） | 已落盘的工作面 |
//!
//! 孔对倾斜的灵敏度只有 `D·δθ·tan φ` 量级（200mm 跨度上 0.2° 只让坐标动 0.4mm），
//! 噪声下不可信，所以**孔只拟合面内 3 参数**，倾斜一律取平面通道。这就是"按维度加权"的落地：
//! 面内信孔（不受 PnP 法向误差污染），倾斜信平面（孔看不见那一维）。
//!
//! # 方向约定（别弄反）
//! `Δ` = **本批相对基准的偏移**（`cur · base⁻¹`）。修正时把本批观测**退回基准系**，即乘 `Δ⁻¹`。
//! 平面通道直接给出 `Δ`；孔通道拟合的是"把本批坐标映射到基准坐标"的面内变换 `M`，
//! 等价于 `Δ⁻¹` 的面内部分。
//!
//! # 为什么不用单应
//! `Δ` 是刚体（6 参数），与误差机制同构；单应多两个参数，会把噪声也拟合进去、外推更差。
//! 只有在"残差压不下去且不是匹配错误"时才值得升级，那通常说明还有别的误差源
//! （内参局部畸变、板面不平），不是拟合阶数不够。

use nalgebra as na;

use crate::vision::Iso;

/// 面内 2D 刚体拟合结果：`dst ≈ R(θ)·src + t`。
#[derive(Debug, Clone, Copy)]
pub struct PlanarFit {
    /// 面内旋转角（rad）
    pub theta_rad: f64,
    /// 平移（mm），作用在 `p` 系的 `u/v` 上
    pub tx: f64,
    pub ty: f64,
    /// 参与拟合的点数
    pub matched: usize,
    /// 拟合残差 RMS（mm）
    pub rms_mm: f64,
    /// 拟合残差最大（mm）
    pub max_mm: f64,
    /// 留一验证的最大残差（mm）：每个点都用**其余点**拟合后再预测它。
    /// 它才是"新点能有多准"的指标——直接看 `max_mm` 会被拟合本身吸收噪声而偏小。
    pub lomo_mm: f64,
}

/// 本批相对基准的刚体偏移：`Δ = cur · base⁻¹`（修正时用 `Δ⁻¹`）。
pub fn delta_between(base: &Iso, cur: &Iso) -> Iso {
    cur * base.inverse()
}

/// `Δ` 的量级：`(平移 mm, 旋转角 deg)`，只用于打印与验收。
pub fn describe(delta: &Iso) -> (f64, f64) {
    (
        delta.translation.vector.norm(),
        delta.rotation.angle().to_degrees(),
    )
}

/// 重叠孔粗配准的搜索窗（mm）。
///
/// 孔间距通常 ≥ 20mm，取 10mm 既能捞回毫米级错位，又不会连到隔壁孔。
/// 半径还单独卡一道（相对差 ≤ `vision.stitch.radius_tol_ratio`），所以放宽窗不会乱配。
pub const OVERLAP_SEARCH_MM: f64 = 10.0;

/// 重叠孔鲁棒配准的结果。
pub struct OverlapFit {
    /// 面内刚体变换（把**本批**孔映射到历史批坐标系）
    pub fit: PlanarFit,
    /// 参与拟合的孔对数
    pub matched: usize,
    /// 最近邻投票得到的粗平移（mm）：反映两批之间的系统性错位
    pub coarse_mm: f64,
    /// 配准后的残差中位数（mm）
    pub rms_mm: f64,
    /// 配准后的最大残差（mm）
    pub max_mm: f64,
}

/// 重叠孔鲁棒配准：最近邻投票估粗平移 → 放宽窗配对 → 面内刚体拟合。
///
/// **为什么不能只靠硬阈值**：无板无锚的批次之间系统性错位会到毫米级
/// （现场实测两批锚批之间 **5.42mm**），而 `overlap_tol_mm` 默认只有 2mm ——
/// 一旦超过就一个孔也配不上，只打出"重叠孔只有 0 个"，错位便只能固化进孔表。
///
/// 分三步：
/// 1. 每个本批孔找历史孔最近邻，**取位移向量的中位数**当粗平移（对离群点稳健）；
/// 2. 按粗平移搬过去，在 `win_mm` 窗内重新配对（同时卡半径，半径是"同一个孔"的强判据）；
/// 3. 用配好的点对做面内刚体拟合，回报配对数、粗平移与残差，由调用方按门限决定是否采用。
///
/// **只解面内 3 参数**：倾斜对孔坐标的灵敏度只有 `D·δθ·tanφ`（200mm 跨度上 0.2° 才动
/// 0.4mm），噪声下不可信；倾斜一律以平面通道（2.5 视位样本）为准。
pub fn fit_overlap(
    src: &[(f64, f64)],
    dst: &[(f64, f64)],
    r_src: &[f64],
    r_dst: &[f64],
    win_mm: f64,
    radius_tol: f64,
    min_pairs: usize,
) -> Option<OverlapFit> {
    if src.len() < min_pairs || dst.len() < min_pairs {
        return None;
    }
    // ① 粗平移：每个 src 找最近 dst，取位移中位数
    let mut dus: Vec<f64> = Vec::with_capacity(src.len());
    let mut dvs: Vec<f64> = Vec::with_capacity(src.len());
    for (u, v) in src {
        let mut best = f64::INFINITY;
        let (mut bu, mut bv) = (0.0, 0.0);
        for (u2, v2) in dst {
            let d = (u - u2).hypot(v - v2);
            if d < best {
                best = d;
                bu = *u2;
                bv = *v2;
            }
        }
        if best.is_finite() && best <= win_mm {
            dus.push(bu - u);
            dvs.push(bv - v);
        }
    }
    if dus.len() < min_pairs {
        return None;
    }
    let ord = |x: &f64, y: &f64| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal);
    dus.sort_by(ord);
    dvs.sort_by(ord);
    let tu = dus[dus.len() / 2];
    let tv = dvs[dvs.len() / 2];
    let coarse_mm = tu.hypot(tv);

    // ② 按粗平移搬过去再配对：几何窗 + 半径相对差双约束
    let mut a: Vec<(f64, f64)> = Vec::new();
    let mut b: Vec<(f64, f64)> = Vec::new();
    for (i, (u, v)) in src.iter().enumerate() {
        let (mu, mv) = (u + tu, v + tv);
        let mut best = f64::INFINITY;
        let mut bi = usize::MAX;
        for (j, (u2, v2)) in dst.iter().enumerate() {
            let d = (mu - u2).hypot(mv - v2);
            if d > win_mm {
                continue;
            }
            if r_src[i] > 1e-6 && (r_src[i] - r_dst[j]).abs() / r_src[i] > radius_tol {
                continue;
            }
            if d < best {
                best = d;
                bi = j;
            }
        }
        if bi != usize::MAX {
            a.push((*u, *v));
            b.push(dst[bi]);
        }
    }
    if a.len() < min_pairs {
        return None;
    }

    // ③ 面内刚体拟合 + 残差
    let fit = fit_planar(&a, &b)?;
    let mut res: Vec<f64> = a
        .iter()
        .zip(b.iter())
        .map(|((u, v), (u2, v2))| {
            let (pu, pv) = apply(&fit, *u, *v);
            (pu - u2).hypot(pv - v2)
        })
        .collect();
    res.sort_by(ord);
    let n = res.len();
    Some(OverlapFit { fit, matched: n, coarse_mm, rms_mm: res[n / 2], max_mm: res[n - 1] })
}

/// 面内 2D 刚体闭式拟合（Procrustes）。
///
/// 只解 3 个参数：`θ`、`tx`、`ty`。倾斜不在这里解——孔坐标对倾斜的灵敏度太低。
/// 至少 3 个点才返回（2 点能定刚体但没有冗余，判不了残差）。
pub(crate) fn fit_planar(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Option<PlanarFit> {
    if src.len() != dst.len() || src.len() < 3 {
        return None;
    }
    let (theta, tx, ty) = fit_core(src, dst)?;
    let mut sum = 0.0;
    let mut worst: f64 = 0.0;
    for (a, b) in src.iter().zip(dst.iter()) {
        let r = residual(theta, tx, ty, *a, *b);
        sum += r * r;
        worst = worst.max(r);
    }
    let n = src.len() as f64;
    // 留一：每个点都用其余点重拟合，再预测它自己
    let mut lomo: f64 = 0.0;
    if src.len() >= 4 {
        for k in 0..src.len() {
            let s: Vec<(f64, f64)> = src
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, p)| *p)
                .collect();
            let d: Vec<(f64, f64)> = dst
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, p)| *p)
                .collect();
            if let Some((t2, x2, y2)) = fit_core(&s, &d) {
                lomo = lomo.max(residual(t2, x2, y2, src[k], dst[k]));
            }
        }
    }
    Some(PlanarFit {
        theta_rad: theta,
        tx,
        ty,
        matched: src.len(),
        rms_mm: (sum / n).sqrt(),
        max_mm: worst,
        lomo_mm: lomo,
    })
}

/// 用拟合结果把本批坐标映射到基准坐标（`u/v` → `u'/v'`，单位 mm）。
pub fn apply(fit: &PlanarFit, u: f64, v: f64) -> (f64, f64) {
    let (s, c) = fit.theta_rad.sin_cos();
    (c * u - s * v + fit.tx, s * u + c * v + fit.ty)
}

/// 闭式解 `dst ≈ R(θ)·src + t`：去质心后 `θ = atan2(Σ p×q, Σ p·q)`。
fn fit_core(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = src.len();
    if n < 2 || dst.len() != n {
        return None;
    }
    let nf = n as f64;
    let (mut su, mut sv) = (0.0, 0.0);
    let (mut du, mut dv) = (0.0, 0.0);
    for (a, b) in src.iter().zip(dst.iter()) {
        su += a.0;
        sv += a.1;
        du += b.0;
        dv += b.1;
    }
    let (su, sv, du, dv) = (su / nf, sv / nf, du / nf, dv / nf);
    let (mut sa, mut sb) = (0.0, 0.0); // a = Σ p·q，b = Σ p×q
    for (a, b) in src.iter().zip(dst.iter()) {
        let (pu, pv) = (a.0 - su, a.1 - sv);
        let (qu, qv) = (b.0 - du, b.1 - dv);
        sa += pu * qu + pv * qv;
        sb += pu * qv - pv * qu;
    }
    if sa.abs() < 1e-12 && sb.abs() < 1e-12 {
        return None; // 退化：所有点同位置
    }
    let theta = sb.atan2(sa);
    let (s, c) = theta.sin_cos();
    Some((theta, du - (c * su - s * sv), dv - (s * su + c * sv)))
}

fn residual(theta: f64, tx: f64, ty: f64, a: (f64, f64), b: (f64, f64)) -> f64 {
    let (s, c) = theta.sin_cos();
    let (pu, pv) = (c * a.0 - s * a.1 + tx, s * a.0 + c * a.1 + ty);
    ((pu - b.0).powi(2) + (pv - b.1).powi(2)).sqrt()
}

/// 手眼误差的**旋转分量**估计（法兰系，`C = T_f_ci·E·T_f_ci⁻¹` 的 `SO(3)` 部分）。
///
/// 观测模型：`M_i = T_b_p(i)·T_b_p(0)⁻¹ = G_i·G_0⁻¹`，`G = T_b_f·C·T_b_f⁻¹`。
/// 换到建系视位的基座系后 `W_i = D_i·C·D_i⁻¹·C⁻¹`（`D_i = T_b_f(0)⁻¹·T_b_f(i)`），
/// 小量下 `log(W_i) ≈ (I − R_Di)·δ`，对 `δ` 做 3×3 法方程最小二乘。
///
/// 只解旋转：平移与旋转在李代数里耦合，单解旋转得到的 `δ` 是"等效旋转"，用来判断
/// "手眼漂了没有、往哪边漂"足够；要完整 6 参数得在 SE(3) 上迭代，不在本函数范围内。
///
/// **可观测性**：`(I − R_Di)` 的零空间是 `D_i` 的旋转轴，所以视位组必须绕不同轴变化。
/// 返回里的 `cond` 是法方程最小/最大特征值之比，`cond` 太小（<1e-3）说明某个方向没被约束住，
/// 此时结果只能当"参考"，不能当标定值用。`blind_axis` 是那个最弱方向本身（基准视位法兰系），
/// 由同一次对称特征分解的最小特征向量给出——与对 `AᵀA` 做 SVD 取最小右奇异向量等价。
pub struct HandeyeRot {
    /// 有效视位样本数（含基准）
    pub n: usize,
    /// 旋转误差的 `SO(3)` 向量（deg）：方向 = 等效转轴，模长 = 转角
    pub rot_deg: [f64; 3],
    /// 法方程条件数（最小/最大特征值），越小越不可信
    pub cond: f64,
    /// 约束最弱的方向（基准视位法兰系单位向量）：视位组若绕它没转过，该方向的误差不可观测
    pub blind_axis: [f64; 3],
    /// 拟合残差 RMS（deg）
    pub residual_deg: f64,
}

/// 见 [`HandeyeRot`] 的说明。`samples` 是 `(T_b_f, T_b_p)`，第 0 个作基准。
pub(crate) fn estimate_handeye_rot(samples: &[(Iso, Iso)]) -> Option<HandeyeRot> {    if samples.len() < 3 {
        return None;
    }
    let (t_b_f0, t_b_p0) = samples[0];
    let mut at_a = na::Matrix3::<f64>::zeros();
    let mut at_b = na::Vector3::<f64>::zeros();
    for (t_b_f, t_b_p) in samples.iter() {
        let m = *t_b_p * t_b_p0.inverse();
        let w = t_b_f0.inverse() * m * t_b_f0;
        let d = t_b_f0.inverse() * *t_b_f;
        let rd: na::Matrix3<f64> = *d.rotation.to_rotation_matrix().matrix();
        let a = na::Matrix3::<f64>::identity() - rd;
        let omega = w.rotation.scaled_axis();
        at_a += a.transpose() * a;
        at_b += a.transpose() * omega;
    }
    let eig = at_a.symmetric_eigen();
    let mut lo = f64::INFINITY;
    let mut hi: f64 = 0.0;
    let mut k_min = 0usize;
    for (k, v) in eig.eigenvalues.iter().enumerate() {
        if *v < lo {
            lo = *v;
            k_min = k;
        }
        hi = hi.max(*v);
    }
    let cond = if hi > 0.0 { lo / hi } else { 0.0 };
    // 最小特征值对应的方向 = 视位组"几乎没转过"的那根轴，也就是误差不可观测的方向。
    let ax = eig.eigenvectors.column(k_min);
    let blind_axis = [ax[0], ax[1], ax[2]];
    let inv = at_a.try_inverse()?;
    let x = inv * at_b;

    let mut sum = 0.0;
    let nfit = samples.len() as f64;
    for (t_b_f, t_b_p) in samples.iter() {
        let m = *t_b_p * t_b_p0.inverse();
        let w = t_b_f0.inverse() * m * t_b_f0;
        let d = t_b_f0.inverse() * *t_b_f;
        let rd: na::Matrix3<f64> = *d.rotation.to_rotation_matrix().matrix();
        let a = na::Matrix3::<f64>::identity() - rd;
        let r = a * x - w.rotation.scaled_axis();
        sum += r.norm_squared();
    }
    Some(HandeyeRot {
        n: samples.len(),
        rot_deg: [
            x[0].to_degrees(),
            x[1].to_degrees(),
            x[2].to_degrees(),
        ],
        cond,
        blind_axis,
        residual_deg: (sum / nfit).sqrt().to_degrees(),
    })
}

// ==========================================================================
// 6 参数：刚体（旋转 + 平移）
// ==========================================================================

/// 6 参数刚体误差 `C = (R_C, t_C)`：法兰系下的等效误差，用来预测任意视位的偏差。
///
/// 拟合分两步（避免写 SE(3) 雅可比）：
/// 1. 旋转：`(I − R_Di)·δ = log(W_i)` 的旋转部分，3×3 法方程；
/// 2. 平移：固定 `R_C` 后，每个样本满足 `K_i·t_C = t_Wi − (I − R_Gi)·t_Di`，
///    其中 `K_i = R_Di − R_Gi·R_C⁻¹`、`R_Gi = R_Di·R_C·R_Diᵀ`，再堆一个 3×3 法方程。
///
/// 这是**小量下的线性化**，不是严格 SE(3) 迭代——对本项目的量级（0.3°/2mm）够用，
/// 误差落在二阶项上（与观测噪声同量级）。要更高精度再上李代数迭代。
#[derive(Debug, Clone, Copy)]
pub struct C6 {
    pub r_c: na::Matrix3<f64>,
    pub t_c: na::Vector3<f64>,
    pub cond: f64,
    pub residual_deg: f64,
    pub residual_mm: f64,
    pub n: usize,
}

impl C6 {
    /// 转成 `Iso`（`C` 是法兰 ← 法兰的等效误差）。
    ///
    /// `from_matrix_eps` 会做一次正交化：拟合出来的 `R_C` 有数值误差，
    /// 直接当旋转矩阵用会让 `T·C·T⁻¹` 不再是等距变换。
    pub fn as_iso(&self) -> Option<Iso> {
        let r = na::Rotation3::from_matrix_eps(
            &self.r_c,
            1e-9,
            10,
            na::Rotation3::identity(),
        );
        let q = na::UnitQuaternion::from_rotation_matrix(&r);
        Some(Iso::from_parts(na::Translation3::from(self.t_c), q))
    }
}

/// 留一交叉验证的结果：模型对"没参与拟合的视位"的预测误差，与"不修正"（`Δ = I`）的对比。
///
/// 残差小只说明模型能拟合已有样本；能不能外推要看留一：预测误差**不大于**基线才算有收益。
#[derive(Debug, Clone, Copy)]
pub struct LooScore {
    /// 留一预测的旋转 RMS（deg）
    pub pred_deg: f64,
    /// 留一预测的平移 RMS（mm）
    pub pred_mm: f64,
    /// "不修正"的旋转 RMS（deg）
    pub base_deg: f64,
    /// "不修正"的平移 RMS（mm）
    pub base_mm: f64,
    /// 实际做成的折数（每次留一个视位）
    pub n: usize,
}

/// 稳健过滤：以 `T_b_p` 的**平移中位数**为中心剔除离群样本。
///
/// 判据与现场 `2.5` 采集端的软门同源（`vision.plane.outlier_mm / outlier_deg` 的默认值）：
/// - 平移：到"各轴中位数"的距离 > 6mm；
/// - 旋转：与**平移最接近中位的那个样本**的角度 > 1.2°（用一次参考即可，样本量小；
///   实测正常样本 Δ角 ≤0.78°、坏帧 1.27°，取 1.2° 卡在两者之间）。
///
/// 少于 4 个样本原样返回（过滤会把小样本削到拟合不了，宁可不动）。
pub(crate) fn robust_filter(samples: &[(Iso, Iso)]) -> Vec<(Iso, Iso)> {
    let n = samples.len();
    if n < 4 {
        return samples.to_vec();
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    };
    let mx = median(samples.iter().map(|(_, p)| p.translation.x).collect());
    let my = median(samples.iter().map(|(_, p)| p.translation.y).collect());
    let mz = median(samples.iter().map(|(_, p)| p.translation.z).collect());
    let med = na::Vector3::new(mx, my, mz);
    // 参考姿态：平移最接近中位的样本
    let mut ref_i = 0usize;
    let mut best = f64::MAX;
    for (i, (_, p)) in samples.iter().enumerate() {
        let d = (p.translation.vector - med).norm();
        if d < best {
            best = d;
            ref_i = i;
        }
    }
    let ref_rot = samples[ref_i].1.rotation;
    samples
        .iter()
        .filter(|(_, p)| {
            if (p.translation.vector - med).norm() > 6.0 {
                return false;
            }
            let d = p.rotation * ref_rot.inverse();
            d.angle().to_degrees() <= 1.2
        })
        .cloned()
        .collect()
}

/// 留一交叉验证：逐视位留出，用其余样本拟合 `C6`，预测被留出者的 `Δ = T_b_p(i)·T_b_p(base)⁻¹`，
/// 与"不修正"（`Δ = I`，误差就是实测 `Δ` 的模）比较。
///
/// 每次留出后基准换成训练集的第 0 个，预测与实测都相对同一个基准算，避免基准漂移污染比值。
/// 少于 4 个样本（训练集不足 3 个）返回 `None`。
pub(crate) fn loo_c6(samples: &[(Iso, Iso)]) -> Option<LooScore> {
    if samples.len() < 4 {
        return None;
    }
    let mut pred_r = Vec::new();
    let mut pred_t = Vec::new();
    let mut base_r = Vec::new();
    let mut base_t = Vec::new();
    for i in 0..samples.len() {
        let train: Vec<(Iso, Iso)> = samples
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, s)| *s)
            .collect();
        let Some(c) = fit_c6(&train) else {
            continue;
        };
        let (t_b_f_base, t_b_p_base) = train[0];
        let (t_b_f_i, t_b_p_i) = samples[i];
        let Some(pred) = predict_delta(&c, &t_b_f_i, &t_b_f_base) else {
            continue;
        };
        let actual = t_b_p_i * t_b_p_base.inverse();
        let err = actual * pred.inverse();
        pred_r.push(err.rotation.scaled_axis().norm().to_degrees());
        pred_t.push(err.translation.vector.norm());
        base_r.push(actual.rotation.scaled_axis().norm().to_degrees());
        base_t.push(actual.translation.vector.norm());
    }
    if pred_r.is_empty() {
        return None;
    }
    let n = pred_r.len() as f64;
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / n).sqrt();
    Some(LooScore {
        pred_deg: rms(&pred_r),
        pred_mm: rms(&pred_t),
        base_deg: rms(&base_r),
        base_mm: rms(&base_t),
        n: pred_r.len(),
    })
}

/// 拟合 6 参数刚体。`samples` 是 `(T_b_f, T_b_p)`，第 0 个作基准；少于 3 个返回 `None`。
///
/// **入口先做稳健过滤**（[`robust_filter`]）：板在采集期间固定，所以 `T_b_p` 应集中在
/// 一个很小的邻域里；偏离平移中位数 > 6mm 或相对参考姿态 > 0.6° 的样本会被剔除。
/// 实测（EXP-42/45）个别坏帧（`img_010`：rms 0.695px、平移偏 10mm）能把残差从 0.5° 抬到 1.3°。
/// 剔除只影响**拟合**，不改调用方持有的原始样本；`loo_c6` 通过内部调用同样受益。
pub fn fit_c6(samples: &[(Iso, Iso)]) -> Option<C6> {
    if samples.len() < 3 {
        return None;
    }
    let filtered = robust_filter(samples);
    let samples = filtered.as_slice();
    if samples.len() < 3 {
        return None;
    }
    let (t_b_f0, t_b_p0) = samples[0];
    let mut at_a = na::Matrix3::<f64>::zeros();
    let mut at_b = na::Vector3::<f64>::zeros();
    let mut rows: Vec<(na::Matrix3<f64>, na::Vector3<f64>, na::Vector3<f64>)> = Vec::new();
    let mut wrows: Vec<(na::Vector3<f64>, na::Vector3<f64>)> = Vec::new();
    for (t_b_f, t_b_p) in samples.iter() {
        let m = *t_b_p * t_b_p0.inverse();
        let w = t_b_f0.inverse() * m * t_b_f0;
        let d = t_b_f0.inverse() * *t_b_f;
        let rd: na::Matrix3<f64> = *d.rotation.to_rotation_matrix().matrix();
        // 面内 6 参数（3 平移 + 3 旋转）的一阶近似：`(I − R_d)` 在小角度下就是 `[θ]×`，
        // 对**面内**自由度这一步是精确线性化（绕面法向转与面内平移同量级，不会被缩放）。
        // ⚠ 别把这条照搬到 `fit_c9`：那里的方程同时含空间旋转与形状项，用 `(I − R_d)`
        // 会把解整体缩放并旋转 90°（`fit_c9` 里有专门注释）。跨视位外推也已按附录 H
        // §10.10 封口（`usable = false`），这条路径只服务"面内 2D 对齐"。
        let a = na::Matrix3::<f64>::identity() - rd;
        let omega = w.rotation.scaled_axis();
        at_a += a.transpose() * a;
        at_b += a.transpose() * omega;
        rows.push((rd, d.translation.vector, w.translation.vector));
        wrows.push((omega, w.translation.vector));
    }
    let eig = at_a.symmetric_eigen();
    let mut lo = f64::INFINITY;
    let mut hi: f64 = 0.0;
    for v in eig.eigenvalues.iter() {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let cond = if hi > 0.0 { lo / hi } else { 0.0 };
    let x = at_a.try_inverse()? * at_b;
    let rc: na::Matrix3<f64> = *na::Rotation3::from_scaled_axis(x).matrix();
    let rc_inv = rc.transpose();

    // 给定 R_C 后，平移是线性的
    let mut ata_t = na::Matrix3::<f64>::zeros();
    let mut atb_t = na::Vector3::<f64>::zeros();
    for (rd, td, tw) in rows.iter() {
        let r_g = rd * rc * rd.clone().transpose();
        let k = rd - r_g * rc_inv;
        let rhs = tw - (na::Matrix3::<f64>::identity() - r_g) * td;
        ata_t += k.transpose() * k;
        atb_t += k.transpose() * rhs;
    }
    let t_c = match ata_t.try_inverse() {
        Some(inv) => inv * atb_t,
        None => na::Vector3::<f64>::zeros(),
    };

    // 残差（旋转 / 平移分开报）
    let mut sum_r = 0.0;
    let mut sum_t = 0.0;
    for ((rd, td, tw), (omega, _)) in rows.iter().zip(wrows.iter()) {
        let r_g = rd * rc * rd.clone().transpose();
        let k = rd - r_g * rc_inv;
        let rhs = tw - (na::Matrix3::<f64>::identity() - r_g) * td;
        let rr = na::Matrix3::<f64>::identity() - rd;
        sum_r += (rr * x - omega).norm_squared();
        sum_t += (k * t_c - rhs).norm_squared();
    }
    let nfit = samples.len() as f64;
    Some(C6 {
        r_c: rc,
        t_c,
        cond,
        residual_deg: (sum_r / nfit).sqrt().to_degrees(),
        residual_mm: (sum_t / nfit).sqrt(),
        n: samples.len(),
    })
}

/// 用 6 参数 `C` 预测"本批相对基准"的偏差：`Δ = G(now)·G(f0)⁻¹`，`G(T) = T·C·T⁻¹`。
pub(crate) fn predict_delta(c: &C6, t_b_f_now: &Iso, t_b_f0: &Iso) -> Option<Iso> {
    let ci = c.as_iso()?;
    let g_now = *t_b_f_now * ci * t_b_f_now.inverse();
    let g_f0 = *t_b_f0 * ci * t_b_f0.inverse();
    Some(g_now * g_f0.inverse())
}

/// 模型分级：返回 `(mode, usable)`。
///
/// - `mode = 6`：刚体（6 参数），可观测性够、残差小 → 允许用于"没实测时外推"；
/// - `mode = 3`：只解到旋转（或刚体不达标）→ 只作诊断，**不允许**用于点位修正。
///
/// `usable` 有两道关：① 结构判据（样本数 / `cond` / 拟合残差）；② 留一判据——给了
/// [`LooScore`] 时，预测误差必须**不大于**"不修正"的基线，否则残差再小也只是把已有样本
/// 拟合得更贴，不能当外推用（残差与留一可以背离，实测见过 `C6` 判 usable 而留一反而更差）。
pub(crate) fn grade(
    n: usize,
    cond: f64,
    residual_deg: f64,
    residual_max_deg: f64,
    loo: Option<&LooScore>,
) -> (u8, bool) {
    let structural = n >= 3 && cond >= 0.05 && residual_deg <= residual_max_deg.max(1e-6);
    if !structural {
        return (3, false);
    }
    if let Some(l) = loo {
        if l.pred_deg > l.base_deg || l.pred_mm > l.base_mm {
            return (6, false);
        }
    }
    (6, true)
}

// ==========================================================================
// 9 参数：刚体 + 三个非刚体形状项
// ==========================================================================

/// C9 的三个形状函数与方向（每个样本一份，全部在**法兰系**）。
///
/// `C(T) = C6 · Δ_nr(T)`，`Δ_nr` 是法兰系右乘项，所以这里的三个方向也都表达在法兰系。
/// 它们全部由"本视位的 `T_b_f`、板的 `T_b_p`、手眼 `T_f_ci`、内参"解析算出，不需要新传感器
/// （与附录 H §10.9.3 三个形状函数一一对应）。
#[derive(Debug, Clone)]
pub struct ShapeTerms {
    /// `1/cos φ − 1`：板法向与视线夹角越大，平面 PnP 的法向误差越被放大。
    pub phi_t: f64,
    /// `(z − z̄)/z̄`：本视位到板的距离相对平均值（焦距/尺度残差）。
    pub phi_s: f64,
    /// `r²`：板心在图像里的归一化径向距离平方（未建模畸变与内参残差）。
    pub phi_e: f64,
    /// `dirs[0]` = 板法向、`[1]` = 视线方向、`[2]` = 图像径向在板面内的投影（单位向量）。
    pub dirs: [na::Vector3<f64>; 3],
}

impl ShapeTerms {
    /// 第 `k` 项的形状值（0=法向、1=深度、2=径向）。
    pub fn phi(&self, k: usize) -> f64 {
        [self.phi_t, self.phi_s, self.phi_e][k.min(2)]
    }
}

/// 归一化一个向量；退化时返回 +X（调用方随后还会做正交化，不会因此带偏方向）。
fn unit(v: na::Vector3<f64>) -> na::Vector3<f64> {
    let n = v.norm();
    if n > 1e-12 {
        v / n
    } else {
        na::Vector3::new(1.0, 0.0, 0.0)
    }
}

/// 逐样本算形状函数。返回的数组与 `samples` 一一对应（第 0 个是基准）。
///
/// 返回 `None`：几何退化（板心在相机后方、径向与法向共线等），此时调用方应退回 6 参数。
pub(crate) fn shape_terms(
    samples: &[(Iso, Iso)],
    f_c: &Iso,
    intr: &crate::config::CameraIntrinsics,
) -> Option<Vec<ShapeTerms>> {
    if samples.is_empty() || intr.fx <= 0.0 || intr.fy <= 0.0 {
        return None;
    }
    let f_mean = 0.5 * (intr.fx + intr.fy);
    let mut z_all = Vec::with_capacity(samples.len());
    for (t_b_f, t_b_p) in samples {
        let c = (*t_b_f * *f_c).translation.vector;
        z_all.push((t_b_p.translation.vector - c).norm());
    }
    let z_bar = z_all.iter().sum::<f64>() / z_all.len() as f64;
    if z_bar < 1e-6 {
        return None;
    }

    let mut out = Vec::with_capacity(samples.len());
    for ((t_b_f, t_b_p), z) in samples.iter().zip(z_all.iter()) {
        let t_b_ci = *t_b_f * *f_c;
        let c = t_b_ci.translation.vector;
        let d = t_b_p.translation.vector - c;
        let zt = d.norm();
        if zt < 1e-6 {
            return None;
        }
        let s = d / zt;
        let n = unit(t_b_p.rotation.transform_vector(&na::Vector3::new(0.0, 0.0, 1.0)));
        let cos_phi = n.dot(&s).abs().clamp(1e-4, 1.0);
        let phi_t = 1.0 / cos_phi - 1.0;
        let phi_s = (z - z_bar) / z_bar;

        // 板心在相机系 → 图像径向（只用位置，不重新解 PnP）
        let t_ci_p = t_b_ci.inverse() * *t_b_p;
        let pc = t_ci_p.translation.vector;
        if pc.z.abs() < 1e-6 {
            return None;
        }
        let u = intr.fx * pc.x / pc.z + intr.cx;
        let v = intr.fy * pc.y / pc.z + intr.cy;
        let du = u - intr.cx;
        let dv = v - intr.cy;
        let r_px = (du * du + dv * dv).sqrt();
        let phi_e = (r_px / f_mean).powi(2);

        let mut dir_ci = na::Vector3::new(du / f_mean, dv / f_mean, 0.0);
        if dir_ci.norm() < 1e-9 {
            dir_ci = na::Vector3::new(1.0, 0.0, 0.0);
        }
        let dir_b = t_b_ci.rotation.transform_vector(&unit(dir_ci));
        let mut e_e = dir_b - n * dir_b.dot(&n);
        if e_e.norm() < 1e-9 {
            // 板心几乎在光轴上：径向方向不可辨，取任意与法向垂直的方向
            let hint = if n.x.abs() < 0.9 {
                na::Vector3::new(1.0, 0.0, 0.0)
            } else {
                na::Vector3::new(0.0, 1.0, 0.0)
            };
            e_e = hint - n * hint.dot(&n);
        }
        let e_e = unit(e_e);

        let r_f_b = t_b_f.rotation.inverse();
        out.push(ShapeTerms {
            phi_t,
            phi_s,
            phi_e,
            dirs: [
                r_f_b.transform_vector(&n),
                r_f_b.transform_vector(&s),
                r_f_b.transform_vector(&e_e),
            ],
        });
    }
    Some(out)
}

/// 9 参数模型：在 `C6` 上叠三个非刚体项，`k = [k_t, k_s, k_e]`。
#[derive(Debug, Clone)]
pub struct C9 {
    pub c6: C6,
    /// 三个非刚体系数：法向（mm）、尺度（比例）、径向（无量纲）。
    pub k: [f64; 3],
    pub residual_deg: f64,
    pub n: usize,
}

impl C9 {
    /// 某视位的等效误差 `C(T) = C6 · exp(Σ k·φ·ê)`（法兰 ← 法兰）。
    pub fn c_at(&self, terms: &ShapeTerms) -> Option<Iso> {
        let c6 = self.c6.as_iso()?;
        let mut v = na::Vector3::zeros();
        for kk in 0..3 {
            v += terms.dirs[kk] * (self.k[kk] * terms.phi(kk));
        }
        let dn = na::UnitQuaternion::from_scaled_axis(v);
        Some(Iso::from_parts(
            na::Translation3::from(c6.translation.vector),
            c6.rotation * dn,
        ))
    }
}

type Row36 = na::Matrix3x6<f64>;

fn cond6(a: &na::Matrix6<f64>) -> f64 {
    let eig = a.symmetric_eigen();
    let lo = eig.eigenvalues.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = eig.eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
    if hi > 0.0 {
        lo / hi
    } else {
        0.0
    }
}

/// 拟合 9 参数：旋转部分把三个形状项与 `x6` **一起**放进同一个线性系统求解；
/// 平移沿用 6 参数的解法（给定 `R_C` 后线性解 `t_c`）。
///
/// 观测方程（一阶，与 `fit_c6` 同一套线性化）：
///
/// ```text
/// (I − R_di)·( x6 + Σ_k k_k·φ_k,i·ê_k,i ) = ω_wi
/// ```
///
/// 于是每个样本给出 3 行、6 个未知量的方程；三个 `k` 由"形状项在各视位上的差异"约束住。
pub(crate) fn fit_c9(samples: &[(Iso, Iso)], terms: &[ShapeTerms]) -> Option<C9> {
    if samples.len() < 6 || samples.len() != terms.len() {
        return None;
    }
    let (t_b_f0, t_b_p0) = samples[0];
    let mut ata = na::Matrix6::<f64>::zeros();
    let mut atb = na::Vector6::<f64>::zeros();
    let mut rows: Vec<(na::Matrix3<f64>, na::Vector3<f64>, na::Vector3<f64>, Row36, na::Vector3<f64>)> =
        Vec::new();
    for ((t_b_f, t_b_p), sh) in samples.iter().zip(terms) {
        let m = *t_b_p * t_b_p0.inverse();
        let w = t_b_f0.inverse() * m * t_b_f0;
        let d = t_b_f0.inverse() * *t_b_f;
        let rd: na::Matrix3<f64> = *d.rotation.to_rotation_matrix().matrix();
        // 旋转方程的正确一阶形式：`ω_w,i = R_di·(x6 + Σ k·φ·ê)`；左乘 `R_diᵀ` 后左边是恒等，
        // 未知量直接就是 `x6 + Σ k·φ·ê`。（**不要**用 `(I − R_di)`：小角度下它只有 `[θ]×` 量级，
        // 会把解整体缩放并旋转 90°。）
        let a = na::Matrix3::<f64>::identity();
        let omega = rd.transpose() * w.rotation.scaled_axis();
        let mut row = Row36::zeros();
        row.columns_mut(0, 3).copy_from(&a);
        for kk in 0..3 {
            let col = a * (sh.dirs[kk] * sh.phi(kk));
            row.column_mut(3 + kk).copy_from(&col);
        }
        ata += row.transpose() * row;
        atb += row.transpose() * omega;
        rows.push((rd, d.translation.vector, w.translation.vector, row, omega));
    }
    let x = ata.try_inverse()? * atb;
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let x6 = na::Vector3::new(x[0], x[1], x[2]);
    let k = [x[3], x[4], x[5]];
    let rc: na::Matrix3<f64> = *na::Rotation3::from_scaled_axis(x6).matrix();
    let rc_inv = rc.transpose();

    let mut ata_t = na::Matrix3::<f64>::zeros();
    let mut atb_t = na::Vector3::<f64>::zeros();
    for (rd, td, tw, _, _) in rows.iter() {
        let r_g = rd * rc * rd.clone().transpose();
        let kk = rd - r_g * rc_inv;
        let rhs = tw - (na::Matrix3::<f64>::identity() - r_g) * td;
        ata_t += kk.transpose() * kk;
        atb_t += kk.transpose() * rhs;
    }
    let t_c = match ata_t.try_inverse() {
        Some(inv) => inv * atb_t,
        None => na::Vector3::<f64>::zeros(),
    };

    let mut sum_r = 0.0;
    let mut sum_t = 0.0;
    for (rd, td, tw, row, omega) in rows.iter() {
        sum_r += (row * x - omega).norm_squared();
        let r_g = rd * rc * rd.clone().transpose();
        let kk = rd - r_g * rc_inv;
        let rhs = tw - (na::Matrix3::<f64>::identity() - r_g) * td;
        sum_t += (kk * t_c - rhs).norm_squared();
    }
    let nfit = samples.len() as f64;
    let residual_deg = (sum_r / nfit).sqrt().to_degrees();
    Some(C9 {
        c6: C6 {
            r_c: rc,
            t_c,
            cond: cond6(&ata),
            residual_deg,
            residual_mm: (sum_t / nfit).sqrt(),
            n: samples.len(),
        },
        k,
        residual_deg,
        n: samples.len(),
    })
}

/// 9 参数分级：残差达标**且**三个系数都在物理范围内才判 9，否则退回 6 的判定。
///
/// 系数范围按附录 H §10.9.3 的典型量级给（法向 mm、尺度比例、径向无量纲）；超界说明
/// 形状项在拟合噪声或病态视位组，宁可不用。
pub(crate) fn grade9(n: usize, cond: f64, residual_deg: f64, k: [f64; 3], residual_max_deg: f64) -> (u8, bool) {
    let sane = n >= 6
        && cond >= 0.05
        && residual_deg <= residual_max_deg.max(1e-6)
        && k[0].abs() <= 30.0
        && k[1].abs() <= 0.5
        && k[2].abs() <= 5.0;
    if sane {
        (9, true)
    } else {
        (3, false)
    }
}

#[cfg(test)]
mod c9_tests {
    use super::*;

    fn iso(t: [f64; 3], axis: [f64; 3], deg: f64) -> Iso {
        let a = na::Vector3::new(axis[0], axis[1], axis[2]);
        let u = a / a.norm();
        let q = na::UnitQuaternion::from_scaled_axis(u * deg.to_radians());
        Iso::from_parts(na::Translation3::from(na::Vector3::new(t[0], t[1], t[2])), q)
    }

    fn st(phi_t: f64, phi_s: f64, phi_e: f64) -> ShapeTerms {
        ShapeTerms {
            phi_t,
            phi_s,
            phi_e,
            dirs: [
                na::Vector3::new(1.0, 0.0, 0.0),
                na::Vector3::new(0.0, 1.0, 0.0),
                na::Vector3::new(0.0, 0.0, 1.0),
            ],
        }
    }

    /// 合成数据：已知 `C6 + k`，检查 `fit_c9` 能不能把 k 解回来（线性化误差允许 15%）。
    #[test]
    fn fit_c9_recovers_synthetic_coefficients() {
        let x_true = na::Vector3::new(0.0008, -0.0012, 0.0006);
        let t_true = na::Vector3::new(1.5, -2.0, 3.0);
        let k_true = [2.5, 0.08, 0.6];
        let c6_true = Iso::from_parts(
            na::Translation3::from(t_true),
            na::UnitQuaternion::from_scaled_axis(x_true),
        );

        let ds = [
            iso([40.0, 10.0, 0.0], [1.0, 0.0, 0.0], 6.0),
            iso([-30.0, 25.0, 0.0], [0.0, 1.0, 0.0], 8.0),
            iso([15.0, -35.0, 0.0], [0.0, 0.0, 1.0], 10.0),
            iso([25.0, 25.0, 0.0], [0.0, 0.0, 1.0], 14.0),
            iso([-20.0, -20.0, 0.0], [1.0, 0.0, 0.0], -6.0),
        ];
        let terms = vec![
            st(0.0, 0.0, 0.0),
            st(0.05, 0.10, 0.02),
            st(0.02, -0.08, 0.05),
            st(0.08, 0.04, -0.03),
            st(0.01, 0.12, 0.06),
            st(0.06, -0.02, 0.04),
        ];

        let t_b_f0 = iso([400.0, 300.0, 350.0], [1.0, 0.0, 0.0], 30.0);
        let t_b_p0 = iso([360.0, 390.0, 35.0], [0.0, 0.0, 1.0], 137.0);
        let mut samples = vec![(t_b_f0, t_b_p0)];
        for (d, sh) in ds.iter().zip(terms.iter().skip(1)) {
            let mut v = na::Vector3::zeros();
            for kk in 0..3 {
                v += sh.dirs[kk] * (k_true[kk] * sh.phi(kk));
            }
            let c_i = Iso::from_parts(
                na::Translation3::from(c6_true.translation.vector),
                c6_true.rotation * na::UnitQuaternion::from_scaled_axis(v),
            );
            let w = *d * c_i * d.inverse();
            let m = t_b_f0 * w * t_b_f0.inverse();
            samples.push((t_b_f0 * *d, m * t_b_p0));
        }

        let c9 = fit_c9(&samples, &terms).expect("合成数据应能解出 9 参数");
        println!("k = {:?}（真值 {:?}）", c9.k, k_true);
        for kk in 0..3 {
            let rel = (c9.k[kk] - k_true[kk]).abs() / k_true[kk].abs();
            assert!(rel < 0.15, "k[{kk}] 恢复偏差 {:.1}%（{:?} vs {:?}）", rel * 100.0, c9.k, k_true);
        }
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    /// 5×4 的 25mm 网格（20 点）。
    fn grid() -> Vec<(f64, f64)> {
        let mut v = Vec::new();
        for i in 0..5 {
            for j in 0..4 {
                v.push((i as f64 * 25.0, j as f64 * 25.0));
            }
        }
        v
    }

    fn rot_t(p: (f64, f64), deg: f64, t: (f64, f64)) -> (f64, f64) {
        let th = deg.to_radians();
        let (c, s) = (th.cos(), th.sin());
        (c * p.0 - s * p.1 + t.0, s * p.0 + c * p.1 + t.1)
    }

    /// 现场那个真实场景：两批之间整体错位 **5.42mm**（实测），远超 `overlap_tol_mm` 的 2mm。
    /// 硬阈值最近邻一个孔都配不上；鲁棒配准必须先把粗平移估出来、再把残差压到亚毫米。
    #[test]
    fn recovers_millimeter_offset_beyond_hard_threshold() {
        let src = grid();
        let dst: Vec<(f64, f64)> = src.iter().map(|&p| rot_t(p, 2.0, (3.0, -4.0))).collect();
        let r = vec![2.0; src.len()];
        let of = fit_overlap(&src, &dst, &r, &r, OVERLAP_SEARCH_MM, 0.35, 4)
            .expect("5mm 量级错位应能配准");
        assert_eq!(of.matched, 20, "20 个点应全部配上");
        // 粗平移的绝对值不能当真值断言：旋转会让位移随位置变化，中位数只是配对初值。
        // 真正要守住的是"它已经超过 `overlap_tol_mm`（2mm）"——即硬阈值一定配不上、鲁棒配准能。
        assert!(of.coarse_mm > 2.0, "粗平移 {:.2}mm 应超过硬阈值 2mm", of.coarse_mm);
        assert!((of.fit.theta_rad.to_degrees() - 2.0).abs() < 0.05, "θ {:.3}°", of.fit.theta_rad.to_degrees());
        assert!((of.fit.tx - 3.0).abs() < 0.5, "tx {:.2}", of.fit.tx);
        assert!((of.fit.ty + 4.0).abs() < 0.5, "ty {:.2}", of.fit.ty);
        assert!(of.max_mm < 0.2, "最大残差 {:.3}mm", of.max_mm);
    }

    /// 离群点不能把粗平移带偏：中位数投票的意义就在这里。
    /// （现场表现为"某一批里混进了两三个反光误检"）
    #[test]
    fn outlier_pairs_do_not_skew_the_offset() {
        let src = grid();
        let mut dst: Vec<(f64, f64)> = src.iter().map(|&p| rot_t(p, 0.0, (2.0, 1.0))).collect();
        // 两个离群对应点，位移完全不同
        dst.push((400.0, 400.0));
        dst.push((-300.0, 250.0));
        let r_src = vec![2.0; src.len()];
        let r_dst = vec![2.0; dst.len()];
        let of = fit_overlap(&src, &dst, &r_src, &r_dst, OVERLAP_SEARCH_MM, 0.35, 4)
            .expect("应配准成功");
        assert_eq!(of.matched, 20, "离群点不应被配进来");
        assert!((of.coarse_mm - 5f64.sqrt()).abs() < 1.0, "粗平移 {:.2}", of.coarse_mm);
        assert!(of.fit.lomo_mm < 0.05, "留一 {:.3}mm", of.fit.lomo_mm);
    }

    /// 半径是"同一个孔"的强判据：位置能对上但半径差一倍的，不该被当成同一个孔。
    #[test]
    fn radius_mismatch_is_rejected() {
        let src = grid();
        let dst = grid();
        let r_src = vec![2.0; src.len()];
        let r_dst = vec![5.0; dst.len()];
        assert!(
            fit_overlap(&src, &dst, &r_src, &r_dst, OVERLAP_SEARCH_MM, 0.35, 4).is_none(),
            "半径差 150% 不应配上"
        );
    }

    /// 完全不重叠（相距远超搜索窗）时返回 `None`，由调用方退回"本批不做校准"。
    #[test]
    fn no_overlap_returns_none() {
        let src = grid();
        let dst: Vec<(f64, f64)> = grid().iter().map(|(x, y)| (x + 300.0, y + 300.0)).collect();
        let r = vec![2.0; src.len()];
        assert!(fit_overlap(&src, &dst, &r, &r, OVERLAP_SEARCH_MM, 0.35, 4).is_none());
    }

    /// 配对数不足 `min_overlap` 时不硬凑（宁可这一批不校准，也不要用 2 个点定刚体）。
    #[test]
    fn too_few_pairs_returns_none() {
        let src = grid();
        let dst: Vec<(f64, f64)> = grid().iter().map(|&p| rot_t(p, 0.0, (1.0, 1.0))).collect();
        let r = vec![2.0; src.len()];
        assert!(fit_overlap(&src, &dst, &r, &r, OVERLAP_SEARCH_MM, 0.35, 21).is_none());
    }
}
