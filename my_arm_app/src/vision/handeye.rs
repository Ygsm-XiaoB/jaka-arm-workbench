//! 手眼标定 AX = XB（Tsai-Lenz）。
//!
//! # 标定方程
//! 目标是固定的，法兰动的时候 `T_b_p` 不变：
//! ```text
//! T_b_p = T_b_f(i) · X · T_ci_p(i) = T_b_f(j) · X · T_ci_p(j)        X = T_f_ci
//! →  A X = X B
//!    A = T_b_f(i)⁻¹ · T_b_f(j)          法兰的运动
//!    B = T_ci_p(i)  · T_ci_p(j)⁻¹       目标在相机系里看到的"反向运动"
//! ```text
//! # 两步解
//! 1. **旋转**：`R_A R_X = R_X R_B`。把它写成 `vec` 形式
//!    `(I ⊗ R_A − R_Bᵀ ⊗ I)·vec(R_X) = 0`，堆成 `9n×9` 取零空间，
//!    归一化、定符号后正交化得到 `R_X`。
//! 2. **平移**：`(R_A − I)·t_X = R_X·t_B − t_A`，同样是线性最小二乘。
//! 两步都是线性的；解完之后再以线性解为初值做一段 Levenberg–Marquardt 精修
//! （线性零空间解的平移被观测噪声拉偏，留一法位置误差在 4mm 量级），最后用"每对
//! `|A X − X B|`"做一致性检查——这是附录 E §5.1 要求的验收手段（<1mm / <0.5°）。
//!
//! 所有 `Iso` 平移单位 **mm**（vision 模块的全局约定），`X = T_f_ci` 是相机 → 法兰。

use anyhow::{ensure, Context};
use nalgebra as na;

use super::Iso;
use super::pnp;

/// 手眼标定诊断量。
#[derive(Debug, Clone, Copy, Default)]
pub struct HandEyeDiag {
    pub pairs: usize,       // 参与标定的运动对数
    pub max_trans_mm: f64,  // 每对 `A X − X B` 的平移残差最大值（mm）
    pub max_rot_deg: f64,   // 每对 `A X − X B` 的旋转残差最大值（度）
    pub mean_trans_mm: f64, // 平均值
    pub mean_rot_deg: f64,
}

/// 解 `A X = X B`。
///
/// `pairs` 是 `(A, B)`；调用方负责把位姿对转成这两个增量（见 [`crate::vision::handeye::pairs_from_observations`]）。
pub fn solve_ax_xb(pairs: &[(Iso, Iso)]) -> anyhow::Result<(Iso, HandEyeDiag)> {
    ensure!(pairs.len() >= 3, "手眼标定至少需要 3 对运动（建议 10~15）",);
    let n = pairs.len();

    // ---------------- 步骤 1：旋转 ----------------
    //
    // `A X = X B` 在旋转上就是 `R_A R_X = R_X R_B`。把它按分量展开成关于
    // `R_X` 九个元素的齐次线性方程组：对每个 `(i,j)`
    //
    //   Σ_k R_A[i,k]·R_X[k,j] − Σ_k R_X[i,k]·R_B[k,j] = 0
    //
    // 未知量按 nalgebra 的**列主序**排（`vec(R)` 的形状就是列主序），
    // 于是 `R_X[k,l]` 落在第 `l*3+k` 列。堆成 `9n × 9`，取最小奇异值的
    // 右奇异向量就是 `vec(R_X)`，再正交化成最近的正交矩阵。
    //
    // 用 Kronecker 形式，索引只在一处按定义写：
    //
    //   vec(R_A·R_X) = (I ⊗ R_A)·vec(R_X)
    //   vec(R_X·R_B) = (R_Bᵀ ⊗ I)·vec(R_X)
    //
    // 两者相减为零 → 9×9 矩阵的零空间。`vec` 取**列主序**，
    // `Matrix3::from_column_slice` 正是它的逆。nalgebra 0.34 没有导出的 `kronecker`
    // （0.35 才有），这里自己按定义写。
    //
    // 不要手写分量索引：行主序/列主序一混用，解出的旋转与真值差 180°
    // （实测平移差 139.93mm）；Tsai-Lenz 的 Rodriguez 两步法符号约定也容易错。
    let i3 = na::Matrix3::<f64>::identity();
    let mut m = na::DMatrix::<f64>::zeros(9 * n, 9);
    for (k, (a, b)) in pairs.iter().enumerate() {
        let ra = a.rotation.to_rotation_matrix().into_inner();
        let rb = b.rotation.to_rotation_matrix().into_inner();
        let blk = kron3(&i3, &ra) - kron3(&rb.transpose(), &i3);
        for r in 0..9 {
            for c in 0..9 {
                m[(9 * k + r, c)] = blk[(r, c)];
            }
        }
    }
    let svd = m.svd(false, true);
    let v_t = svd
        .v_t
        .as_ref()
        .context("旋转零空间 SVD 未返回 V^T")?;
    let col = v_t.row(8).transpose();
    // 零空间给的是 `±R_X / √3` 这种**未归一化**的矩阵（齐次方程的解可以任意
    // 缩放，SVD 还额外给了单位化向量）。不先归一化、不先定符号就做正交化，
    // 会得到一个完全不同的旋转（实测差 180°）。顺序固定为：先归一化，再选 det=+1 的那一支
    // （`-R_X` 也是齐次方程的解，但不是旋转），最后才做正交化。少一步差 180°。
    let nrm = col.norm();
    ensure!(
        nrm > 1e-12,
        "旋转零空间退化（所有运动几乎同向？请让法兰的转动方向更多样）"
    );
    let mut rx = na::Matrix3::from_column_slice((&col / nrm).as_slice());
    if rx.determinant() < 0.0 {
        rx = -rx;
    }
    let rx = orthonormalize(&rx);

    // ---------------- 步骤 2：平移 ----------------
    let mut mt = na::DMatrix::<f64>::zeros(3 * n, 3);
    let mut yt = na::DVector::<f64>::zeros(3 * n);
    for (k, (a, b)) in pairs.iter().enumerate() {
        let ra = a.rotation.to_rotation_matrix().into_inner();
        let diff = ra - na::Matrix3::identity();
        let rhs = rx * b.translation.vector - a.translation.vector;
        let r = 3 * k;
        for i in 0..3 {
            for j in 0..3 {
                mt[(r + i, j)] = diff[(i, j)];
            }
            yt[r + i] = rhs[i];
        }
    }
    let svd_t = mt.svd(true, true);
    let tx = svd_t
        .solve(&yt, 1e-12)
        .map_err(|e| {
            anyhow::anyhow!("平移最小二乘求解失败（法兰运动方向太单一？请包含多个方向的平动）: {e}")
        })?;
    let t = na::Vector3::new(tx[0], tx[1], tx[2]);

    let x_lin = Iso::from_parts(
        na::Translation3::from(t),
        na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(rx)),
    );

    // 线性解只当**初值**。现场三批数据（11/12/13 位姿）的留一法位置误差
    // 都在 4mm 量级、而旋转已到 0.9°，说明线性零空间解的平移被观测噪声拉偏了。
    // 这里接一段 Levenberg–Marquardt，直接最小化全体配对的 ‖A·X − X·B‖²（见 `refine_ax_xb`）；
    // 数值不稳时它原样返回线性解，不会比线性解更差。
    let x = refine_ax_xb(&x_lin, pairs);

    // ---------------- 一致性检查 ----------------
    let diag = residual_diag(&x, pairs);
    Ok((x, diag))
}

// ==========================================================================
// 非线性精修
// ==========================================================================

/// 6 维参数 `[tx,ty,tz, rx,ry,rz]`（mm / 轴角 rad）→ `Iso`。
fn iso_from_params(p: &[f64; 6]) -> Iso {
    Iso::from_parts(
        na::Translation3::from(na::Vector3::new(p[0], p[1], p[2])),
        na::UnitQuaternion::from_scaled_axis(na::Vector3::new(p[3], p[4], p[5])),
    )
}

/// `Iso` → 6 维参数（旋转取轴角，`scaled_axis` 在 ±π 内唯一）。
fn params_from_iso(x: &Iso) -> [f64; 6] {
    let t = x.translation.vector;
    let a = x.rotation.scaled_axis();
    [t.x, t.y, t.z, a.x, a.y, a.z]
}

/// 以线性解为初值做 Levenberg–Marquardt 精修。
///
/// 残差（每对 6 维）：`[Δt (mm), W·Δθ (mm 当量)]`，其中 `Δt = t(A·X) − t(X·B)`、
/// `Δθ = log(R(A·X)ᵀ·R(X·B))`。`W = 100` 把弧度换成 mm 当量（0.01 rad ≈ 1 mm），
/// 让平移与旋转在法方程里量级相当，避免旋转项（数值 ~1e-2）被平移项（~1e0）压掉。
///
/// 雅可比用**中心差分**（6 参数，每轮 12 次残差求值）；阻尼 `λ` 按成败缩放。
/// 失败（不收敛 / 法方程奇异）时返回最后一次可用的参数——至少不差于线性解。
pub(crate) fn refine_ax_xb(x0: &Iso, pairs: &[(Iso, Iso)]) -> Iso {
    /// 旋转残差的"mm 当量"权重。
    const W_ROT: f64 = 100.0;
    if pairs.is_empty() {
        return *x0;
    }
    let resid = |p: &[f64; 6]| -> Vec<f64> {
        let x = iso_from_params(p);
        let mut r = Vec::with_capacity(6 * pairs.len());
        for (a, b) in pairs {
            let l = a * x;
            let rr = x * b;
            let dt = l.translation.vector - rr.translation.vector;
            let da = (l.rotation.inverse() * rr.rotation).scaled_axis();
            r.push(dt.x);
            r.push(dt.y);
            r.push(dt.z);
            r.push(da.x * W_ROT);
            r.push(da.y * W_ROT);
            r.push(da.z * W_ROT);
        }
        r
    };

    let mut p = params_from_iso(x0);
    let mut r = resid(&p);
    let mut cost: f64 = r.iter().map(|v| v * v).sum();
    let m = r.len();
    let mut lambda = 1e-3f64;

    for _ in 0..60 {
        // ---- 中心差分雅可比（6 列）----
        let mut j = na::DMatrix::<f64>::zeros(m, 6);
        for k in 0..6 {
            let eps = if k < 3 { 1e-4 } else { 1e-6 };
            let mut pp = p;
            pp[k] += eps;
            let mut pm = p;
            pm[k] -= eps;
            let rp = resid(&pp);
            let rm = resid(&pm);
            for i in 0..m {
                j[(i, k)] = (rp[i] - rm[i]) / (2.0 * eps);
            }
        }
        let jt = j.transpose();
        let jtj = &jt * &j;
        let g = &jt * na::DVector::from_column_slice(&r);
        let mut aug = jtj.clone();
        for i in 0..6 {
            aug[(i, i)] += lambda * (1.0 + jtj[(i, i)]);
        }
        let Some(delta) = aug.lu().solve(&(-&g)) else {
            break;
        };
        let mut pn = p;
        for i in 0..6 {
            pn[i] += delta[i];
        }
        let rn = resid(&pn);
        let costn: f64 = rn.iter().map(|v| v * v).sum();
        if costn.is_finite() && costn < cost {
            let step = delta.norm();
            p = pn;
            r = rn;
            cost = costn;
            lambda = (lambda * 0.3).max(1e-9);
            if step < 1e-10 {
                break;
            }
        } else {
            lambda *= 10.0;
            if lambda > 1e9 {
                break;
            }
        }
    }
    iso_from_params(&p)
}


/// 计算 `A X` 与 `X B` 的不一致程度。
///
/// **公式**（每对）：
/// ```text
/// Δt = ‖ t(A·X) − t(X·B) ‖                    （mm）
/// ΔR = angle( R(A·X) · R(X·B)ᵀ )              （度）
/// ```
/// 只作验收：残差大说明这一对位姿的视觉/关节数据不一致（或 near/far 混入）。
pub(crate) fn residual_diag(x: &Iso, pairs: &[(Iso, Iso)]) -> HandEyeDiag {
    let mut d = HandEyeDiag {
        pairs: pairs.len(),
        ..Default::default()
    };
    if pairs.is_empty() {
        return d;
    }
    let mut sum_t = 0.0;
    let mut sum_r = 0.0;
    for (a, b) in pairs {
        let left = a * x;
        let right = x * b;
        let dt = (left.translation.vector - right.translation.vector).norm();
        let dr = left.rotation.angle_to(&right.rotation).to_degrees();
        d.max_trans_mm = d.max_trans_mm.max(dt);
        d.max_rot_deg = d.max_rot_deg.max(dr);
        sum_t += dt;
        sum_r += dr;
    }
    let n = pairs.len() as f64;
    d.mean_trans_mm = sum_t / n;
    d.mean_rot_deg = sum_r / n;
    d
}

/// 从一组观测对 `(T_b_f, T_ci_p)` 生成 `(A, B)`。
///
/// 相邻对两两组合（i,i+1）而不是全组合：全组合时相距很远的位姿对会让
/// "目标不动的假设"对检测噪声放大，相邻对更接近真实误差水平。
/// 但也保留全组合做复核（`all_pairs`）。
///
/// 返回的 `A = T_b_f(i)⁻¹·T_b_f(j)`、`B = T_ci_p(i)·T_ci_p(j)⁻¹`，平移 mm。
pub fn pairs_from_observations(obs: &[(Iso, Iso)], all_pairs: bool) -> Vec<(Iso, Iso)> {
    let mut out = Vec::new();
    let n = obs.len();
    if n < 2 {
        return out;
    }
    if all_pairs {
        for i in 0..n {
            for j in (i + 1)..n {
                out.push(make_pair(&obs[i], &obs[j]));
            }
        }
    } else {
        for i in 1..n {
            out.push(make_pair(&obs[i - 1], &obs[i]));
        }
    }
    out
}

fn make_pair(a: &(Iso, Iso), b: &(Iso, Iso)) -> (Iso, Iso) {
    let (tbf_a, tct_a) = a;
    let (tbf_b, tct_b) = b;
    let ia = tbf_a.inverse() * tbf_b;
    let ib = *tct_a * tct_b.inverse();
    (ia, ib)
}

// ==========================================================================
// 小工具
// ==========================================================================

/// 3×3 的 Kronecker 积：`(A ⊗ B)[i*3+k, j*3+l] = A[i,j]·B[k,l]`。
///
/// 这个索引公式与"列主序 vec"配套，满足 `vec(A·X·B) = (Bᵀ ⊗ A)·vec(X)`。
fn kron3(a: &na::Matrix3<f64>, b: &na::Matrix3<f64>) -> na::DMatrix<f64> {
    let mut out = na::DMatrix::<f64>::zeros(9, 9);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    out[(i * 3 + k, j * 3 + l)] = a[(i, j)] * b[(k, l)];
                }
            }
        }
    }
    out
}

/// 投影到最近的本征旋转：与 PnP 的单应分解共用 `pnp::orthonormalize_rotation`。
///
/// SVD 失败（矩阵含非有限值）时**退回原矩阵**而不是报错：手眼这条路径的 `R_X` 来自
/// 线性零空间解，这里只是最后一次整形，前面的 `ensure` 已挡住维度/对数不足；
/// 退回去最多是姿态略非正交，不会像 PnP 那样把病态四元数写进 `to_flange`。
fn orthonormalize(m: &na::Matrix3<f64>) -> na::Matrix3<f64> {
    pnp::orthonormalize_rotation(m).unwrap_or(*m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 合成一组观测（目标固定），验证 AX=XB 能解回来。
    #[test]
    fn ax_xb_roundtrip() {
        // 真值：相机相对法兰
        let x_true = Iso::from_parts(
            na::Translation3::from(na::Vector3::new(30.0, -10.0, 120.0)),
            na::UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
        );
        // 目标相对基座：固定
        let t_b_p = Iso::from_parts(
            na::Translation3::from(na::Vector3::new(400.0, 50.0, 300.0)),
            na::UnitQuaternion::from_euler_angles(0.2, 0.1, -0.15),
        );

        let mut obs = Vec::new();
        let poses = [
            (0.0, 0.0, 0.0),
            (0.15, 0.05, -0.1),
            (-0.12, 0.2, 0.05),
            (0.05, -0.18, 0.22),
            (0.2, 0.1, 0.03),
        ];
        for (rx, ry, rz) in poses {
            let t_b_f = Iso::from_parts(
                na::Translation3::from(na::Vector3::new(300.0, 100.0, 400.0)),
                na::UnitQuaternion::from_euler_angles(0.3 + rx, 0.0 + ry, 0.1 + rz),
            );
            // T_ci_p = (T_b_f · X)⁻¹ · T_b_p
            let t_c_t = (t_b_f * x_true).inverse() * t_b_p;
            obs.push((t_b_f, t_c_t));
        }

        let pairs = pairs_from_observations(&obs, false);
        let (x, diag) = solve_ax_xb(&pairs).unwrap();
        let dt = (x.translation.vector - x_true.translation.vector).norm();
        let dr = x.rotation.angle_to(&x_true.rotation).to_degrees();
        assert!(dt < 1e-6, "平移误差 {dt} mm");
        assert!(dr < 1e-6, "姿态误差 {dr} deg");
        assert!(diag.max_trans_mm < 1e-6, "残差应该为 0，实际 {}", diag.max_trans_mm);
    }
}
