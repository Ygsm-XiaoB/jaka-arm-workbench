//! B 样条 / NURBS / Bézier 的**纯数值**部分。
//!
//! 这里只收"输入输出都是普通数值"的函数：节点向量、Greville 横坐标、节点区间、
//! 非零基函数、双二次 Bernstein 基与最小二乘拟合。曲面模型本身（`Surface` /
//! `NurbsData` / `BezierPatch`）**不在这里**——它们带业务语义与落盘契约，属领域层。
//!
//! # 为什么独立成模块
//!
//! `find_span` 原本在 `planning/surface.rs` 与 `vision/surface_scan.rs` 各有一份：
//! 同一算法（NURBS Book A2.1），一份写二分、一份写线性扫描。两份都对，但改一处漏一处
//! **不会报错**，只会在节点区间边界上算错一格——这类偏差的特征是"大部分点对、边界附近偶发"。
//! 收成一份之后，边界行为只有一处可改。
//!
//! # 参数口径（两份旧签名的唯一差别）
//!
//! 控制点数一律传**个数** `n_ctrl`，不是 `n_ctrl - 1`。
//! `planning/surface.rs` 的旧签名第 1 参是 `n = ctrl.len() - 1`，那里的调用点已按
//! `n + 1` 折算过来；`vision/surface_scan.rs` 的旧签名本来就收个数，调用点不用改。
//!
//! # 没有合并的部分
//!
//! `planning/surface.rs` 的 `basis_funs`（写入定长 `[f64; MAX_DEG + 1]`，阈值 `1e-15`）
//! 与这里的 [`local_basis`]（返回 `Vec`，阈值 `1e-12`）是同一算法的两种形态：
//! 前者在 NURBS 求值的热路径上、后者只在拟合里用。阈值不同会改变极端分母下的行为，
//! 合成一份必须同时统一阈值并重新验证曲面数值——这件事单独做，不在本次收拢范围内。

/// 三阶 clamped 均匀节点向量（长度 = `n_ctrl + deg + 1`）。
pub fn clamped_knots(n_ctrl: usize, deg: usize) -> Vec<f64> {
    let inner = n_ctrl.saturating_sub(deg + 1);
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
pub fn greville(knots: &[f64], deg: usize, n_ctrl: usize) -> Vec<f64> {
    (0..n_ctrl)
        .map(|i| {
            let sum: f64 = (1..=deg).map(|k| knots.get(i + k).copied().unwrap_or(0.0)).sum();
            sum / deg.max(1) as f64
        })
        .collect()
}

/// `u` 落在哪个节点区间（B 样条 de Boor 的 `span`，NURBS Book A2.1）。
///
/// `n_ctrl` 是控制点**个数**；区间下标的有效范围是 `deg ..= n_ctrl - 1`。
pub fn find_span(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> usize {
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
pub fn local_basis(knots: &[f64], deg: usize, span: usize, u: f64) -> Vec<f64> {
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
/// 对外可见是给离线工具用的：在**拟合曲面上**（而不是只在数据点上）均匀采样来评估
/// 绝对精度。只在数据点上评估会漏掉过拟合——NURBS 在数据点之间摆动时，数据点上的
/// 残差完全看不出来。
pub fn basis_at(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> Vec<(usize, f64)> {
    let span = find_span(knots, deg, n_ctrl, u);
    let vals = local_basis(knots, deg, span, u);
    (0..=deg).map(|r| (span - deg + r, vals[r])).collect()
}

/// 双二次 Bernstein 基。
pub fn bern2(s: f64) -> [f64; 3] {
    let m = 1.0 - s;
    [m * m, 2.0 * m * s, s * s]
}

/// 最小二乘拟合双二次 Bézier 高度场：`z(s,t) = Σ B_i(s)B_j(t) c_ij`（9 个未知量，线性）。
///
/// 采样点少于 9 个时返回 `None`（欠定，无法唯一确定 9 个控制量）。
pub fn fit_bez_quad(smp: &[(f64, f64, f64)]) -> Option<[f64; 9]> {
    let n = smp.len();
    if n < 9 {
        return None;
    }
    let mut a = nalgebra::DMatrix::<f64>::zeros(n, 9);
    let mut b = nalgebra::DVector::<f64>::zeros(n);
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
pub fn eval_bez_quad(c: &[f64; 9], s: f64, t: f64) -> f64 {
    let (bs, bt) = (bern2(s), bern2(t));
    let mut z = 0.0;
    for jj in 0..3 {
        for ii in 0..3 {
            z += bs[ii] * bt[jj] * c[jj * 3 + ii];
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 节点区间在边界上的行为：`u` 恰好落在节点上、落在首末端点外，
    /// 三种情况都要稳定。这份实现是两份旧实现合并后的唯一一份，
    /// 边界算错不会 panic、只会让拟合偏一格，所以必须有测试盯着。
    #[test]
    fn span_covers_boundaries() {
        // 4 个控制点、2 次 → clamped 节点 [0,0,0,0.5,1,1,1]
        let knots = clamped_knots(4, 2);
        assert_eq!(knots.len(), 4 + 2 + 1);
        assert_eq!(find_span(&knots, 2, 4, -1.0), 2, "低于首端 → 压到 deg");
        assert_eq!(find_span(&knots, 2, 4, 2.0), 3, "超出末端 → 压到 n_ctrl-1");
        // 落在内部节点 0.5 上：应归入右区间（span=3）
        assert_eq!(find_span(&knots, 2, 4, 0.5), 3);
    }

    /// 基函数在区间内和为 1（单位分解）；`basis_at` 只给非零项。
    #[test]
    fn basis_partition_of_unity() {
        let knots = clamped_knots(6, 2);
        for u in [0.0, 0.1, 0.35, 0.5, 0.9, 1.0] {
            let sum: f64 = basis_at(&knots, 2, 6, u).iter().map(|(_, v)| v).sum();
            assert!((sum - 1.0).abs() < 1e-9, "u={u} 基函数和 {sum}");
        }
    }

    /// 双二次 Bézier 拟合能精确还原一个二次高度场。
    #[test]
    fn bez_quad_fits_quadratic_exactly() {
        // z = s² + t² 在 Bernstein 基下是精确可表示的
        let mut smp = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                let (s, t) = (i as f64 / 4.0, j as f64 / 4.0);
                smp.push((s, t, s * s + t * t));
            }
        }
        let c = fit_bez_quad(&smp).expect("25 点应可拟合");
        for (s, t) in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.25, 0.75)] {
            let z = eval_bez_quad(&c, s, t);
            let want = s * s + t * t;
            assert!((z - want).abs() < 1e-9, "(s={s},t={t}) 得 {z}，应 {want}");
        }
    }

    /// 欠定时明确返回 `None`，不悄悄给一个残差巨大的解。
    #[test]
    fn bez_quad_needs_nine_samples() {
        let smp: Vec<(f64, f64, f64)> = (0..8).map(|i| (i as f64, 0.0, 0.0)).collect();
        assert!(fit_bez_quad(&smp).is_none());
    }
}
