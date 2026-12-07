//! 采样清洗与差分工具（去重 / 重采样 / 平滑 / 中心差分 / 包络降采样）。
//!
//! 三个边界约定在这里统一：去重阈值用记录自身的中位间隔；平滑与 SG 求导都用**反射填充**
//! 处理两端（否则端点附近两条曲线对不上）；包络降采样按时间顺序输出 lo/hi。
//! 朴素中心差分只用于"参考峰值"，所有判据用的导数都走 SG（见 [`savgol_first_second`]）。



/// 去掉重复/过密帧（只看时间戳）
/// 同一帧被读两次、时间戳只差 1ms 的样本会让 `Δq/Δt` 出现 8 倍级的假尖峰，
/// 加速度/jerk 曲线因此能被夸大到 300~3000 倍。
pub(crate) fn dedupe(t: &[f64], min_dt: f64) -> Vec<usize> {
    let mut keep = Vec::with_capacity(t.len());
    let mut last_t = f64::NEG_INFINITY;
    for (i, &ti) in t.iter().enumerate() {
        if ti - last_t >= min_dt {
            keep.push(i);
            last_t = ti;
        }
    }
    keep
}

/// 把不等间隔的样本线性插值到均匀网格上
pub(crate) fn resample_uniform(t: &[f64], q: &[[f64; 6]], step: f64) -> (Vec<f64>, Vec<[f64; 6]>) {
    let mut grid_t = Vec::new();
    let mut grid_q = Vec::new();
    if t.len() < 2 || step <= 0.0 {
        return (t.to_vec(), q.to_vec());
    }
    let start = t[0];
    let end = *t.last().unwrap();
    let mut cursor = 0usize;
    let mut time = start;
    while time <= end {
        while cursor + 1 < t.len() && t[cursor + 1] < time {
            cursor += 1;
        }
        if cursor + 1 >= t.len() {
            grid_t.push(t[t.len() - 1]);
            grid_q.push(q[t.len() - 1]);
            break;
        }
        let t0 = t[cursor];
        let t1 = t[cursor + 1];
        let ratio = if t1 - t0 > 1e-12 {
            ((time - t0) / (t1 - t0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut point = [0.0; 6];
        for j in 0..6 {
            point[j] = q[cursor][j] + ratio * (q[cursor + 1][j] - q[cursor][j]);
        }
        grid_t.push(time);
        grid_q.push(point);
        time += step;
    }
    (grid_t, grid_q)
}

/// 反射边界的一维滑动平均（等价于三角窗低通）
/// 原实现对两端自动缩小窗口，导致启停处的导数被系统性低估/放大；
/// 反射填充能保住端点趋势。连续做两次 = 三角核，比单次矩形核更平滑。
pub(crate) fn smooth_reflect(q: &[[f64; 6]], window: usize) -> Vec<[f64; 6]> {
    if window <= 1 || q.len() < 3 {
        return q.to_vec();
    }
    let width = if window % 2 == 0 { window + 1 } else { window };
    let half = width / 2;
    let n = q.len();
    let mut out = q.to_vec();
    for _ in 0..2 {
        let src = out.clone();
        for i in 0..n {
            let mut acc = [0.0; 6];
            for k in 0..width {
                // 反射索引：i-half+k 映射到 [0, n-1]
                let raw = i as isize + k as isize - half as isize;
                let idx = if raw < 0 {
                    (-raw) as usize
                } else if raw >= n as isize {
                    (2 * (n as isize - 1) - raw) as usize
                } else {
                    raw as usize
                };
                let idx = idx.min(n - 1);
                for j in 0..6 {
                    acc[j] += src[idx][j];
                }
            }
            for j in 0..6 {
                out[i][j] = acc[j] / width as f64;
            }
        }
    }
    out
}

/// 均匀步长下的中心差分（一/二/三阶）
pub(crate) fn central_difference(q: &[[f64; 6]], step: f64, order: usize) -> Vec<[f64; 6]> {
    let n = q.len();
    let mut out = vec![[0.0; 6]; n];
    if n < 2 * order + 1 {
        return out;
    }
    for i in order..n - order {
        for j in 0..6 {
            out[i][j] = match order {
                1 => (q[i + 1][j] - q[i - 1][j]) / (2.0 * step),
                2 => (q[i + 1][j] - 2.0 * q[i][j] + q[i - 1][j]) / (step * step),
                3 => {
                    (q[i + 2][j] - 2.0 * q[i + 1][j] + 2.0 * q[i - 1][j] - q[i - 2][j])
                        / (2.0 * step * step * step)
                }
                _ => 0.0,
            };
        }
    }
    out
}

/// 反射索引：把越界的窗口下标折回 `[0, n-1]`（与 [`smooth_reflect`] 同一种边界约定）。
/// SG 求导与平滑必须用同一种边界处理，否则端点附近两条曲线会对不上。
fn reflect_index(raw: isize, n: usize) -> usize {
    let n_i = n as isize;
    let mut r = raw;
    // 窗口比序列还长时要反射多次（SG 窗口 ≤ 11，n ≥ 7，一般一两轮就收敛）
    let mut guard = 0;
    while (r < 0 || r >= n_i) && guard < 8 {
        r = if r < 0 { -r } else { 2 * (n_i - 1) - r };
        guard += 1;
    }
    r.clamp(0, n_i - 1) as usize
}

/// SG 求导参数（窗宽与多项式阶数），关节通道与笛卡尔通道共用同一套。
#[derive(Debug, Clone, Copy)]
pub(crate) struct SgSpec {
    /// 窗口半宽（点）
    pub(crate) half: usize,
    /// 二阶导的拟合阶数
    pub(crate) poly_acc: usize,
    /// 三阶导的拟合阶数
    pub(crate) poly_jerk: usize,
}

impl SgSpec {
    /// 按**记录自身的中位采样间隔**自适应：`half = ceil(记录间隔 / 网格步长)`，夹到 [2, 5]。
    ///
    /// 这样窗宽总覆盖约 1 个原始采样间隔（2·half+1 ≈ 5~11 个 8ms 网格点 = 40~88ms），
    /// 恰好把"插值折点"平均掉，又不会把真实的加速度峰值抹平。
    pub(crate) fn from_dt(record_dt: f64, step: f64) -> Self {
        let half = if step > 0.0 {
            (record_dt / step).ceil() as usize
        } else {
            3
        }
        .clamp(2, 5);
        // 多项式阶数至少不低于求导阶数（否则最低阶项被约束成 0，导数恒为 0）
        Self {
            half,
            poly_acc: 3usize.min(2 * half),
            poly_jerk: 4usize.min(2 * half),
        }
    }
}

/// 解小规模稠密线性方程组 `A·x = B`（列主元高斯消元）。
/// 只用于 SG 的正规方程（最多 5×5），不值得引第三方库。
fn solve_small<const N: usize>(a: &[Vec<f64>], b: &[[f64; N]]) -> Vec<[f64; N]> {
    let m = a.len();
    let mut ma = a.to_vec();
    let mut mb = b.to_vec();
    // 主元下界取"矩阵元素最大绝对值"的相对量：整数幂基下量级稳定（~1e2~1e5），
    // 用绝对的 1e-18 在别的量纲下要么太松要么太紧。
    let scale = ma
        .iter()
        .flat_map(|r| r.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let eps = scale * 1e-12;
    for col in 0..m {
        let mut piv = col;
        for r in col + 1..m {
            if ma[r][col].abs() > ma[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            ma.swap(col, piv);
            mb.swap(col, piv);
        }
        let d = ma[col][col];
        if d.abs() < eps {
            continue;
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let f = ma[r][col] / d;
            if f == 0.0 {
                continue;
            }
            for c in col..m {
                ma[r][c] -= f * ma[col][c];
            }
            for j in 0..N {
                mb[r][j] -= f * mb[col][j];
            }
        }
    }
    let mut out = vec![[0.0; N]; m];
    for i in 0..m {
        let d = ma[i][i];
        if d.abs() < eps {
            continue;
        }
        for j in 0..N {
            out[i][j] = mb[i][j] / d;
        }
    }
    out
}

/// SG 正规矩阵 `AᵀA`（**整数幂基**）：只与窗宽、多项式阶数有关，与步长、数据都无关。
///
/// 基函数用"窗口内的整数下标" `u = k − half`，而不是按秒计的 `t = u·step`：
/// - 矩阵元素是 `Σu^(a+b)`，全是**整数**（w=11、poly=4 时最大约 4e5），条件数量级
///   从"秒制幂基"的 ~1e13 降到 ~1e2；
/// - 步长只在最后一步用 `step^order` 除掉（见两个求导函数），所以
///   `step = 8ms` 还是 `1e-6`，矩阵本身一模一样，不会因为幂基太小而病态。
///
/// 因为与步长无关，同一组 (half, poly) 的矩阵可以被所有序列复用；
/// 每个求导函数已经把它算在**点循环之外**，这里不再加额外的查表缓存。
fn sg_ata(half: usize, poly: usize) -> Vec<Vec<f64>> {
    let w = 2 * half + 1;
    let mut ata = vec![vec![0.0; poly + 1]; poly + 1];
    for k in 0..w {
        let u = k as f64 - half as f64;
        let mut pw = vec![1.0; poly + 1];
        for p in 1..=poly {
            pw[p] = pw[p - 1] * u;
        }
        for a in 0..=poly {
            for b in 0..=poly {
                ata[a][b] += pw[a] * pw[b];
            }
        }
    }
    ata
}

/// 汇总 SG 正规方程的右端项 `Aᵀ·y`：`aty[a][j]` 是窗口内第 `j` 个通道在
/// 第 `a` 阶**整数幂基**（`u^a`，`u = k − half`）上的加权和（不带步长——步长在求导时除）。
///
/// `i` 是当前点，窗口是以它为中心的 `2·half+1` 个点；越界下标用
/// [`reflect_index`] 折回，与 [`smooth_reflect`] 保持同一种边界约定。
///
/// 累加顺序**不能改**：先扫点、再扫阶、最后扫通道。换成别的顺序不改变数学结果，
/// 但会改变浮点舍入，同一份数据画出来的曲线会在末位上有差异。
fn sg_aty<const N: usize>(
    q: &[[f64; N]],
    i: usize,
    half: usize,
    poly: usize,
) -> Vec<[f64; N]> {
    let n = q.len();
    let w = 2 * half + 1;
    let mut aty = vec![[0.0; N]; poly + 1];
    for k in 0..w {
        let idx = reflect_index(i as isize + k as isize - half as isize, n);
        let u = k as f64 - half as f64;
        let mut pw = 1.0;
        for a in 0..=poly {
            for j in 0..N {
                aty[a][j] += pw * q[idx][j];
            }
            pw *= u;
        }
    }
    aty
}

/// Savitzky–Golay 局部多项式求导（阶数 1/2/3）。
///
/// 替代 `central_difference` 求二阶/三阶导，专治"把折点当信号"：
/// 记录端 18~25ms 才有一帧，插值到 8ms 网格后每个真实样本都被摊成 2~3 段折线，
/// 折点处的一阶导连续、二阶导是脉冲，三点/四点差分会把脉冲放大成 `Δq/h²`、`Δq/h³`
/// 的假尖峰（实测 jerk 冲到 1e4~1e5 rad/s³，全是采样伪影）。
///
/// SG 的做法：在每个点周围取 `w = 2·half+1` 个点，用 `poly` 阶多项式最小二乘拟合，
/// 再对拟合结果解析求导。折点被"平均"进多项式里，不会留下脉冲；而真实的曲率
/// （多项式本来就拟合得住的部分）保留下来。
///
/// - `half`：窗口半宽（点），总窗宽 `2·half+1`。应与**原始采样间隔**匹配：
///   窗宽 ≳ 2 个原始采样间隔才有平滑作用，太宽会把真实加速度抹平。
/// - `poly`：拟合阶数，要求 `poly ≥ order` 且 `poly + 1 ≤ 2·half+1`（超定才有意义）。
///
/// 边界用反射填充（与 [`smooth_reflect`] 一致）；调用方还会再裁掉首尾若干点。
pub(crate) fn savgol_derivative<const N: usize>(
    q: &[[f64; N]],
    step: f64,
    order: usize,
    half: usize,
    poly: usize,
) -> Vec<[f64; N]> {
    let n = q.len();
    let mut out = vec![[0.0; N]; n];
    if step <= 0.0 || poly < order || poly + 1 > 2 * half + 1 || n < 2 * half + 1 {
        return out;
    }
    // 正规矩阵 AᵀA 只与 (窗宽, 阶数) 有关（整数基，与步长无关）→ 循环外算一次
    let ata = sg_ata(half, poly);
    // 第 order 阶导 = order! · c_order（c 为多项式系数）
    let fact = match order {
        1 => 1.0,
        2 => 2.0,
        3 => 6.0,
        _ => 0.0,
    };
    if fact == 0.0 {
        return out;
    }
    // 整数基拟合出的是"按网格下标 u"的多项式；第 order 阶导要除以 step^order 换回时间单位。
    let inv = 1.0 / step.powi(order as i32);
    for i in 0..n {
        let aty = sg_aty(q, i, half, poly);
        let coef = solve_small(&ata, &aty);
        for j in 0..N {
            out[i][j] = fact * coef[order][j] * inv;
        }
    }
    out
}

/// 同一次局部多项式拟合，同时给出 1 阶导与 2 阶导。
///
/// 为什么必须「同一次拟合」：
/// 若速度用三点中心差分、加速度用 SG，两者就不是同一条曲线的导数——
/// 速度峰与加速度过零点对不上，图上看着像"运动本身在抖"，其实是两套算子各算各的。
/// 解一次正规方程、取同一组系数求 1/2 阶，数学上严格满足 `a ≡ d(v)/dt`。
///
/// 三阶导（jerk）仍单独调用 [`savgol_derivative`]（拟合阶数取 `poly+1`）：
/// 三阶导对拟合阶数敏感，把它的阶数一起压到 `poly` 会把 jerk 抹成窗内常数。
///
/// 参数含义与 [`savgol_derivative`] 完全一致；非法参数返回全零。
pub(crate) fn savgol_first_second<const N: usize>(
    q: &[[f64; N]],
    step: f64,
    half: usize,
    poly: usize,
) -> (Vec<[f64; N]>, Vec<[f64; N]>) {
    let n = q.len();
    let mut d1 = vec![[0.0; N]; n];
    let mut d2 = vec![[0.0; N]; n];
    if step <= 0.0 || poly < 2 || poly + 1 > 2 * half + 1 || n < 2 * half + 1 {
        return (d1, d2);
    }
    let ata = sg_ata(half, poly);
    // 整数基的系数要换回时间单位：d/dt = (1/step)·d/du，d²/dt² = (1/step²)·d²/du²
    let inv1 = 1.0 / step;
    let inv2 = 1.0 / (step * step);
    for i in 0..n {
        let aty = sg_aty(q, i, half, poly);
        let coef = solve_small(&ata, &aty);
        for j in 0..N {
            // 1 阶导 = 1!·c₁/step，2 阶导 = 2!·c₂/step²
            d1[i][j] = coef[1][j] * inv1;
            d2[i][j] = 2.0 * coef[2][j] * inv2;
        }
    }
    (d1, d2)
}

/// 按列做 min/max 包络降采样（不先建全量 `(t, y)` 序列）。
///
/// 这是分析端唯一的包络实现。原始记录 8ms 一帧，跑 10 分钟就是 7.5 万点；
/// 24 条折线 × 7.5 万点会让 6000×8000 的图又大又慢，屏幕上又分辨不出来。
/// 若"先为每条线各建一个 N 点的 `(t,y)` Vec 再降采样"，8 万点的记录会先分配
/// 约 24 × 8 万 × 16B ≈ 30MB 的临时量；这里直接按桶扫原始数组，只产出
/// ≤ 2·max_points 个点。
pub(crate) fn envelope_cols<const N: usize>(
    t: &[f64],
    data: &[[f64; N]],
    col: usize,
    max_points: usize,
) -> Vec<(f64, f64)> {
    let n = data.len().min(t.len());
    if n == 0 {
        return Vec::new();
    }
    if n <= max_points {
        return (0..n).map(|i| (t[i], data[i][col])).collect();
    }
    let bucket = n.div_ceil(max_points);
    let mut out = Vec::with_capacity(max_points * 2);
    let mut start = 0usize;
    while start < n {
        let end = (start + bucket).min(n);
        let mut lo = start;
        let mut hi = start;
        for i in start..end {
            if data[i][col] < data[lo][col] {
                lo = i;
            }
            if data[i][col] > data[hi][col] {
                hi = i;
            }
        }
        // 按时间顺序输出：lo 的时刻不一定早于 hi，固定"先 lo 后 hi"会让折线向回画
        // （x 倒退），画面上表现为竖直短线甚至穿透到相邻面板。
        if lo <= hi {
            out.push((t[lo], data[lo][col]));
            out.push((t[hi], data[hi][col]));
        } else {
            out.push((t[hi], data[hi][col]));
            out.push((t[lo], data[lo][col]));
        }
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// y(t) = 3 + 2t + 5t² + 7t³，它的各阶导是已知的。
    fn y(t: f64) -> f64 {
        3.0 + 2.0 * t + 5.0 * t * t + 7.0 * t * t * t
    }
    fn dy(t: f64) -> f64 {
        2.0 + 10.0 * t + 21.0 * t * t
    }
    fn d2y(t: f64) -> f64 {
        10.0 + 42.0 * t
    }
    fn d3y(_t: f64) -> f64 {
        42.0
    }

    fn series(n: usize, dt: f64) -> Vec<[f64; 1]> {
        (0..n).map(|i| [y(i as f64 * dt)]).collect()
    }

    /// 整数幂基必须**逐阶复原解析导数**，且不随步长退化。
    ///
    /// 这条测试守的是"秒制幂基 → 整数幂基"这次改造：
    /// 旧实现里 `AᵀA` 的元素是 `step^(a+b)`，`step=8ms` 时量级只有 1e-5~1e-12，
    /// 条件数 ~1e13；步长再小两三个数量级就只剩浮点噪声。整数基下矩阵与步长无关，
    /// 只有最后除 `step^order` 一步，所以 `dt` 从 8ms 到 10µs 都能复原。
    #[test]
    fn savgol_integer_basis_recovers_analytic_derivatives() {
        let half = 5;
        for &dt in &[0.008_f64, 1e-3, 1e-5] {
            let q = series(80, dt);
            let (v, a) = savgol_first_second(&q, dt, half, 3);
            let j = savgol_derivative(&q, dt, 3, half, 4);
            for i in half..80 - half {
                let t = i as f64 * dt;
                // 一阶导：相对误差 1e-7
                let want = dy(t);
                assert!(
                    (v[i][0] - want).abs() <= 1e-7 * want.abs().max(1.0),
                    "dt={dt} i={i}: v={} want={want}",
                    v[i][0]
                );
                // 二阶导：绝对量级 ~10，容差 1e-6
                let want2 = d2y(t);
                assert!(
                    (a[i][0] - want2).abs() <= 1e-6 * want2.abs(),
                    "dt={dt} i={i}: a={} want={want2}",
                    a[i][0]
                );
                // 三阶导恒为 42。
                // 只在 dt ≥ 1ms 时判：jerk 的系数是 7·dt³，dt=10µs 时只有 7e-15，
                // 而数据本身是 ~3.0（双精度绝对分辨率 ~4e-16）——那是**数据精度**的地板，
                // 不是矩阵病态（一/二阶导在同一 dt 下仍然准确）。
                if dt >= 1e-3 {
                    assert!(
                        (j[i][0] - d3y(t)).abs() <= 1e-4 * d3y(t),
                        "dt={dt} i={i}: jerk={} want=42",
                        j[i][0]
                    );
                }
            }
        }
    }

    /// 参数非法时返回全零，不 panic（调用方按"这一列不可信"处理）。
    #[test]
    fn savgol_invalid_params_return_zero() {
        let q = series(10, 0.008);
        // half=1 → 窗宽 3，poly=3 时 poly+1 > 窗宽，超定条件不成立
        let (v, a) = savgol_first_second(&q, 0.008, 1, 3);
        assert!(v.iter().all(|x| x[0] == 0.0) && a.iter().all(|x| x[0] == 0.0));
        let j = savgol_derivative(&q, 0.0, 3, 5, 4); // step 非法
        assert!(j.iter().all(|x| x[0] == 0.0));
    }
}

