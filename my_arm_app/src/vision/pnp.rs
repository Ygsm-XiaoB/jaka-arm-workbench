//! 平面 PnP
//!
//! # 口径
//! 输入是板坐标系下的点（**毫米**，板面 z=0）与像素坐标，输出 `T_ci_p`：**板系 → 相机系**，
//! 平移分量单位 **mm**，相机 z 轴向前（`p_c.z > 0` 才可见）。所有 `Iso` 平移都按 mm 处理，
//! 与 FK 的米制位姿不同——跨模块传递必须走 `iso_from_fk` 之类的换算，不要混用。
//!
//! # 算法
//! 1. 像素 → 去畸变 → 归一化坐标（迭代反畸变，Brown-Conrady 正模型）。
//! 2. 单应 `H`（DLT + SVD），因为棋盘格是平面 `z = 0`。
//! 3. `H` 分解出初值 `R, t`：`H = λ[r1 r2 t]`，`r3 = r1 × r2`，
//!    再对 `[r1 r2 r3]` 做一次 SVD 正交化（DLT 解不是严格正交的）。
//! 4. **Gauss-Newton 精化**：最小化全部点的**重投影误差**（含畸变），
//!    数值雅可比（6 参数，中心差分）。点数 20~35，一次迭代几十次投影，μs 级。
//! 5. 板厚：`T_ci_p = T_c_plane · Trans(0,0,thickness)`。
//!
//! # 为什么不用 `K` 显式分解
//! 内参已知时，先用 `K⁻¹` 把像素搬到归一化平面再解 `H`，等价于"K 为单位阵"，
//! 分解步骤就退化成 `[r1 r2 t]` 的缩放归一化，代码少一半，也更不容易写出
//! `K` 行列式符号之类的老坑。畸变在这一步用迭代反变换处理掉。

use anyhow::{ensure, Context};
use nalgebra as na;

use super::Iso;
use super::detect::BoardPoint;
use crate::config::CameraIntrinsics;

/// 解 PnP。返回 `(T_ci_p, 重投影 RMS 像素)`。
///
/// `points` 里 `x_mm/y_mm` 是棋盘格上的坐标（黑格中心），`z = 0`；
/// `board_thickness_mm` 是棋盘格厚度（贴在目标表面时，板面与目标表面的距离）。
pub(crate) fn solve_pnp(
    points: &[BoardPoint],
    intr: &CameraIntrinsics,
    board_thickness_mm: f64,
) -> anyhow::Result<(Iso, f64)> {
    solve_pnp_with_init(points, intr, board_thickness_mm, None)
}

/// 带初值的 PnP。
///
/// 平面标定板有 near/far 两支解，重投影都很小。单凭单应分解挑初值，在斜视/低光下会
/// 在不同帧之间来回跳到不同的支上——手眼标定里表现为相邻位姿的 `T_ci_p` 跳几十厘米。
/// 给定初值（通常是上一帧的位姿）就能把迭代锁在同一条连续分支上。
pub fn solve_pnp_with_init(
    points: &[BoardPoint],
    intr: &CameraIntrinsics,
    board_thickness_mm: f64,
    init: Option<&Iso>,
) -> anyhow::Result<(Iso, f64)> {
    ensure!(points.len() >= 4, "PnP 至少需要 4 个点，当前 {}", points.len());
    ensure!(intr.is_valid(), "内参无效（fx/fy 必须 > 1）");

    // ---- 1. 归一化坐标（去畸变）----
    let mut wpts: Vec<[f64; 3]> = Vec::with_capacity(points.len());
    let mut npts: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for p in points {
        wpts.push([p.x_mm, p.y_mm, 0.0]);
        npts.push(undistort_pixel(p.u, p.v, intr));
    }

    // ---- 2/3. 初值：有 init 就用它，否则单应分解 ----
    let (r, t) = match init {
        Some(iso) => (
            iso.rotation.to_rotation_matrix().into_inner(),
            iso.translation.vector,
        ),
        None => {
            let h = estimate_homography(&wpts, &npts).context("单应估计失败（点太少或共线）")?;
            let (mut r, mut t) = decompose_homography(&h)?;
            // 符号：相机在板子 +z 一侧，所以板上的点变换到相机系后 z 必须为正
            // （OpenCV 约定：相机看 -z，但这里统一用"z 向前"的右手系，本项目全程如此）。
            // 翻号**不能**写 `r = -r`：3×3 整体取负是 det=−1 的反射阵而非旋转，
            // GN 从反射初值出发会被困在 det=−1 流形上，`from_matrix_unchecked`
            // 产出 qnorm≈1/√2 的非单位四元数、病态解静默流出（实测内参批 12/26=46%
            // 触发、rms 175~295px；分析见附录 E §13.3/13.6）。
            // DLT 的 SVD 奇异向量符号任意，h 整体反号相当于 λ<0，正确的另一支解是
            // (−r1, −r2, r3) + (−t)：右乘 Rz(π)（前两列反号、第三列不动、det=+1）恰好
            // 构造它——板 z 轴不变，near/far 判据 (R·e_z).z 不受影响。
            if t.z < 0.0 {
                let rz_pi = na::Matrix3::new(
                    -1.0, 0.0, 0.0,
                    0.0, -1.0, 0.0,
                    0.0, 0.0, 1.0,
                );
                r = r * rz_pi;
                t = -t;
            }
            (r, t)
        }
    };

    // ---- 4. Gauss-Newton 精化 ----
    let (r, t) = refine_pose(r, t, &wpts, points, intr);

    // 病态解兜底：R 必须是本征旋转（det=+1）。
    // `from_matrix_unchecked` 不校验矩阵合法性，反射阵/病态阵会产出 qnorm≈1/√2 的
    // 非单位四元数（附录 E §13.3 第 4 步），后续几何量全部失真且静默流出。
    // 翻号修复后正常解恒为旋转阵（GN 的 rodrigues 扰动保持正交性），此闸只防
    // 其他路径再流出病态解；触发时报 Err，上层按"本帧无观测"丢弃
    // （frame.rs 的 Err 分支只计数+告警不中断线程；detect.rs/mod.rs 的调用点同样安全跳过）。
    let det = r.determinant();
    ensure!(
        (det - 1.0).abs() < 1e-6,
        "PnP 解异常：旋转矩阵行列式 {det}（应为 +1），本帧丢弃"
    );

    // ---- 5. 板厚 ----
    let mut iso = Iso::from_parts(
        na::Translation3::from(t),
        na::UnitQuaternion::from_rotation_matrix(
            &na::Rotation3::from_matrix_unchecked(r),
        ),
    );
    if board_thickness_mm.abs() > 1e-9 {
        iso *= Iso::from_parts(
            na::Translation3::from(na::Vector3::new(0.0, 0.0, board_thickness_mm)),
            na::UnitQuaternion::identity(),
        );
    }

    // ---- RMS ----
    let rms = reprojection_rms(&iso, &wpts, points, intr);
    Ok((iso, rms))
}

/// 平面 PnP + near/far 分支选择：**板法向必须朝相机**。
///
/// 平面棋盘格有 near/far 两支解：板法向朝相机 / 背向相机，**两支的重投影残差完全相同**
/// （实测 `img_001`：0.89px vs 0.89px），单帧无法用 rms 判别。现场板正面朝相机，
/// 所以这里只解一次，取 `(R·e_z).z < 0` 的那一支：若板 z 轴背向相机，就把世界点 y 翻
/// 成 `(i,j)->(i,rows-j)`（等价 `T_ci_p` 右乘 `Rx(π)`），即取 `T·Fy⁻¹`（不重解，见下）。
///
/// 这是手眼"180° 歧义"的根因：`detect::orient_by_corners` 的四角明暗判据对 y 翻转
/// **数学上不变**（左上与左下同色、右上与右下同色），所以只能靠物理先验收口。
///
/// **关键：不重解 PnP**。翻 y 后的世界点 `W' = Fy·W` 与像素一一对应，精确解就是
/// `T' = T·Fy⁻¹`，两者重投影**完全相同**（`T'·W' = T·W`）。早先按"翻 y 后重解 DLT"
/// 实现，但 DLT 对平面板的两支解本身不确定，可能又选回背向相机那支 → 修不了。
///
/// `board_y_mm` = 棋盘 y 方向总长（`rows * square_mm`）。
pub fn solve_pnp_front_facing(
    points: &[BoardPoint],
    intr: &CameraIntrinsics,
    board_thickness_mm: f64,
    board_y_mm: f64,
) -> anyhow::Result<(Iso, f64)> {
    // 初值固定用 `None`：每帧 PnP 独立走 DLT + 物理先验，不接收上一帧位姿——
    // 那会把错支锁死（附录 E §13.5，实测 15 对里 10 对翻）。
    let (iso, rms) = solve_pnp(points, intr, board_thickness_mm)?;
    // near/far 选支只用**物理先验**：取板法向朝相机的那一支。板倾斜/偏画面时这个
    // 判据会判错，而一旦视觉线程选中错误的一支，会"连续地待在错误支上"（实测
    // `r <n>` 诊断帧 0.13mm、`reset_to` 里却 138mm，就是两次观测落在不同支）。
    // 也不改成"跟上一帧比"的连续性判据：那会把第一帧的错误锁死。纯物理先验实测
    // 15/15 对正常、残差 22.5mm。
    //
    // 不看深度、不看板中心：near/far 两支（`T` 与 `T·Fy`）重投影完全相同，板中心
    // 只差 ~10mm，而两支关于 `t.z` 对称——板中心像素处的深度分不开它们（见
    // `改动说明.md` ⑪）。深度噪声远大于两支的板中心间距，硬接只会把正确解翻到
    // 错支；要恢复深度选支，先证明两支在板中心处的三维间距大于深度噪声。
    let iso = if (iso.rotation * na::Vector3::z()).z < 0.0 {
        iso
    } else {
        // 板法向背向相机：取 near/far 的另一支 `T·Fy⁻¹`，板 z 轴必然翻向相机。
        iso * fy_board(board_y_mm)
    };
    Ok((iso, rms))
}

/// 世界点 y 翻转 `(i,j)->(i,rows-j)` 的 4×4 变换（**自逆**）：`p' = Rx(π)·p + (0, board_y, 0)`。
///
/// 自逆性：`Rx(π)⁻¹ = Rx(π)`，平移 `-Rx(π)·(0, board_y, 0) = (0, board_y, 0)`。
fn fy_board(board_y_mm: f64) -> Iso {
    Iso::from_parts(
        na::Translation3::from(na::Vector3::new(0.0, board_y_mm, 0.0)),
        na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI),
    )
}

/// 重投影 RMS（像素）：`√(Σ(du²+dv²)/N)`，投影失败（点在相机后面）的点不计入。
pub(crate) fn reprojection_rms(
    t_ci_p: &Iso,
    wpts: &[[f64; 3]],
    points: &[BoardPoint],
    intr: &CameraIntrinsics,
) -> f64 {
    let mut acc = 0.0;
    let mut n = 0usize;
    for (w, p) in wpts.iter().zip(points.iter()) {
        if let Some(uv) = project(t_ci_p, w, intr) {
            let du = uv[0] - p.u;
            let dv = uv[1] - p.v;
            acc += du * du + dv * dv;
            n += 1;
        }
    }
    if n == 0 {
        f64::INFINITY
    } else {
        (acc / n as f64).sqrt()
    }
}

/// **平面系点**（`p`）→ 相机系 → 归一化 → 畸变 → 像素。`None` 表示点在相机后面。
/// `p_p` 是"工作基准平面（标定板）坐标系下的点"（mm，板面上 z=0），不是"目标点"。
///
/// **公式**：`p_c = T_ci_p · p_p`（`p_c.z > 0` 才可见）→ `x = p_c.x/p_c.z, y = p_c.y/p_c.z`
/// → Brown-Conrady 畸变（见 [`distort_norm`]）→ `[fx·x_d+cx, fy·y_d+cy]`。
pub fn project(t_ci_p: &Iso, p_p: &[f64; 3], intr: &CameraIntrinsics) -> Option<[f64; 2]> {
    let p_c = t_ci_p.transform_point(&na::Point3::new(p_p[0], p_p[1], p_p[2]));
    if p_c.z <= 1e-6 {
        return None;
    }
    let x = p_c.x / p_c.z;
    let y = p_c.y / p_c.z;
    Some(distort_norm(x, y, intr))
}

/// 像素 + 深度 → 相机系三维点（`project` 的逆向，只在归一化坐标层面）。
///
/// 先用 [`undistort_pixel`] 把像素去畸变到归一化坐标 `(x, y)`，再乘上深度：
/// `p = (x·z, y·z, z)`。`z_mm` 来自深度图（**毫米**，沿相机 z 轴）。
pub(crate) fn unproject(u: f64, v: f64, z_mm: f64, intr: &CameraIntrinsics) -> na::Vector3<f64> {
    let [x, y] = undistort_pixel(u, v, intr);
    na::Vector3::new(x * z_mm, y * z_mm, z_mm)
}

/// Brown-Conrady 正模型：归一化坐标 → 畸变后归一化坐标 → 像素。
///
/// ```text
/// r² = x²+y²
/// radial = 1 + k1·r² + k2·r⁴ + k3·r⁶
/// x_d = x·radial + 2·p1·x·y + p2·(r²+2x²)
/// y_d = y·radial + p1·(r²+2y²) + 2·p2·x·y
/// u = fx·x_d + cx,   v = fy·y_d + cy
/// ```
///
/// 内参与畸变系数按**标量**传入，PnP（`distort_norm`）与内参标定（`calib::project_pc`，
/// 只有 `k1/k2`，`p1/p2/k3` 恒 0）共用这一份算式——两处口径必须逐项一致，否则同一个点
/// 在内参标定与 PnP 里投到不同像素，交替优化会把内参往错的方向拉。
/// `x_d` 的加法顺序固定为"径向 + 切向1 + 切向2"，换顺序会让末位漂移。
pub(crate) fn distort_norm_scalar(
    x: f64,
    y: f64,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    k1: f64,
    k2: f64,
    k3: f64,
    p1: f64,
    p2: f64,
) -> [f64; 2] {
    let r2 = x * x + y * y;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    [fx * xd + cx, fy * yd + cy]
}

/// `distort_norm_scalar` 的 `CameraIntrinsics` 版本（PnP 内部全部走这里）。
fn distort_norm(x: f64, y: f64, intr: &CameraIntrinsics) -> [f64; 2] {
    distort_norm_scalar(
        x, y, intr.fx, intr.fy, intr.cx, intr.cy, intr.k1, intr.k2, intr.k3, intr.p1, intr.p2,
    )
}

/// 像素 → 归一化坐标（迭代反畸变）。
///
/// 畸变是 `x_d = f(x)`，没有解析逆，这里用**不动点迭代**：
/// ```text
/// 初值 x₀ = (u−cx)/fx
/// 迭代 x_{k+1} = x_k + (x_d − f(x_k))   （x_d 为观测到的归一化坐标）
/// ```
/// 30 次或残差 <1e-12 停止；`k1=k2=k3=p1=p2=0` 时直接返回。
pub(crate) fn undistort_pixel(u: f64, v: f64, intr: &CameraIntrinsics) -> [f64; 2] {
    let xd = (u - intr.cx) / intr.fx;
    let yd = (v - intr.cy) / intr.fy;
    if intr.k1 == 0.0 && intr.k2 == 0.0 && intr.k3 == 0.0 && intr.p1 == 0.0 && intr.p2 == 0.0 {
        return [xd, yd];
    }
    let mut x = xd;
    let mut y = yd;
    for _ in 0..30 {
        let back = distort_norm(x, y, intr);
        let bx = (back[0] - intr.cx) / intr.fx;
        let by = (back[1] - intr.cy) / intr.fy;
        let ex = xd - bx;
        let ey = yd - by;
        x += ex;
        y += ey;
        if ex.abs() < 1e-12 && ey.abs() < 1e-12 {
            break;
        }
    }
    [x, y]
}

// ==========================================================================
// 单应
// ==========================================================================

/// DLT 求单应：`n ~ H · [X, Y, 1]`。
///
/// 输入是**拆开的**两套逐点对应的点：`wpts` 是世界点（板系，`z=0`，只取 `[0]/[1]`），
/// `npts` 是观测点。两处调用方口径不同——PnP 传**归一化平面**坐标（内参已用
/// `undistort_pixel` 消去），内参标定传**像素**坐标（不反畸变）——本函数只做线性
/// 求解，不做归一化、不碰内参与畸变，口径由调用方保证。
///
/// 每点两条方程（消去齐次系数）：
/// ```text
/// −X·h11 − Y·h12 − h13 + u·X·h31 + u·Y·h32 + u·h33 = 0
/// −X·h21 − Y·h22 − h23 + v·X·h31 + v·Y·h32 + v·h33 = 0
/// ```
/// 堆成 `2n×9`，取最小奇异值右奇异向量（尺度任意，最后按范数归一化）。
/// 方程组按 `2n×9` 稠密矩阵直接 SVD：点集只有几十个，精度优先于复杂度。
pub(crate) fn estimate_homography(
    wpts: &[[f64; 3]],
    npts: &[[f64; 2]],
) -> anyhow::Result<na::Matrix3<f64>> {
    let n = wpts.len();
    ensure!(n >= 4, "单应需要至少 4 点");
    let mut a = na::DMatrix::<f64>::zeros(2 * n, 9);
    for i in 0..n {
        let (x, y) = (wpts[i][0], wpts[i][1]);
        let (u, v) = (npts[i][0], npts[i][1]);
        let r0 = 2 * i;
        let r1 = 2 * i + 1;
        // -X, -Y, -1, 0, 0, 0, uX, uY, u
        a[(r0, 0)] = -x;
        a[(r0, 1)] = -y;
        a[(r0, 2)] = -1.0;
        a[(r0, 6)] = u * x;
        a[(r0, 7)] = u * y;
        a[(r0, 8)] = u;
        // 0, 0, 0, -X, -Y, -1, vX, vY, v
        a[(r1, 3)] = -x;
        a[(r1, 4)] = -y;
        a[(r1, 5)] = -1.0;
        a[(r1, 6)] = v * x;
        a[(r1, 7)] = v * y;
        a[(r1, 8)] = v;
    }
    let svd = a.svd(false, true);
    let v_t = svd.v_t.as_ref().context("SVD 未返回 V^T")?;
    let hcol = v_t.row(8).transpose();
    let h = na::Matrix3::new(
        hcol[(0, 0)], hcol[(1, 0)], hcol[(2, 0)],
        hcol[(3, 0)], hcol[(4, 0)], hcol[(5, 0)],
        hcol[(6, 0)], hcol[(7, 0)], hcol[(8, 0)],
    );
    let norm = h.norm();
    ensure!(norm > 1e-12, "单应退化（点共线或全部重合）");
    Ok(h / norm)
}

/// `H = λ[r1 r2 t]` → 正交化后的 `(R, t)`。
///
/// **公式**：`λ = 2/(|h1|+|h2|)`（`r1,r2` 都是单位向量时），
/// `r1 = λh1, r2 = λh2, t = λh3, r3 = r1×r2`。
/// DLT 解不是严格正交的，所以对 `[r1 r2 r3]` 再做一次 SVD 投影到最近的正交阵
/// （`det<0` 时翻第三列，避免反射）。
fn decompose_homography(
    h: &na::Matrix3<f64>,
) -> anyhow::Result<(na::Matrix3<f64>, na::Vector3<f64>)> {
    let h1 = h.column(0).into_owned();
    let h2 = h.column(1).into_owned();
    let h3 = h.column(2).into_owned();
    let n1 = h1.norm();
    let n2 = h2.norm();
    ensure!(n1 > 1e-12 && n2 > 1e-12, "单应前两列退化");
    // λ = 1 / 平均列范数（r1/r2 都是单位向量）
    let lambda = 1.0 / ((n1 + n2) * 0.5);
    let r1 = h1 * lambda;
    let r2 = h2 * lambda;
    let t = h3 * lambda;
    let r3 = r1.cross(&r2);

    let m = na::Matrix3::from_columns(&[r1, r2, r3]);
    let r = orthonormalize_rotation(&m).context("SVD 缺 U 或 V^T（矩阵含非有限值）")?;
    Ok((r, t))
}

/// 把 3×3 矩阵投影到**最近的本征旋转**（`det=+1` 的正交阵）。
///
/// `m = U·Σ·Vᵀ` 的 `U·Vᵀ` 就是最近正交阵，但可能是反射（`det=−1`）；此时把 `U` 的
/// 第三列取反再乘，得到 `det=+1` 的那一支——只翻最小奇异方向，不改变其余方向。
/// 返回反射阵是**不允许**的：`UnitQuaternion::from_rotation_matrix` 不校验，反射阵会
/// 产出 qnorm≈1/√2 的非单位四元数，后续几何量全部失真且静默流出。
///
/// SVD 未给出 `U`/`Vᵀ`（矩阵含 NaN 等非有限值）时返回 `None`，退化口径由调用方定：
/// PnP 报错（病态解不许流出），手眼标定退回原矩阵。
pub(crate) fn orthonormalize_rotation(m: &na::Matrix3<f64>) -> Option<na::Matrix3<f64>> {
    let svd = m.svd(true, true);
    let u = svd.u?;
    let vt = svd.v_t?;
    let mut uu = u;
    let mut r = &uu * &vt;
    if r.determinant() < 0.0 {
        uu.column_mut(2).scale_mut(-1.0);
        r = &uu * &vt;
    }
    Some(r)
}

// ==========================================================================
// Gauss-Newton 精化
// ==========================================================================

fn rodrigues(omega: &na::Vector3<f64>) -> na::Matrix3<f64> {
    let theta = omega.norm();
    if theta < 1e-12 {
        return na::Matrix3::identity();
    }
    let k = omega / theta;
    let kx = na::Matrix3::new(
        0.0, -k.z, k.y,
        k.z, 0.0, -k.x,
        -k.y, k.x, 0.0,
    );
    na::Matrix3::identity() + kx * theta.sin() + kx * kx * (1.0 - theta.cos())
}

/// 6 自由度最小二乘：参数 `[ω(3), t(3)]`，`R = R0·exp(ω̂)`（**右乘扰动**，理由见 [`perturb`]）。
///
/// **优化问题**：`min Σ ‖(π(R·X+t) − p)/scale‖²`，`scale=(fx+fy)/2` 把像素误差
/// 归一到与平移同量级。每轮**数值雅可比**（中心差分，旋转 `eps=1e-5`、平移 `1e-3`，
/// 分开取步长），列归一化后组正规方程并加 `1e-9` 对角阻尼，最多 50 轮；
/// 残差相对变化 `<1e-12` 即停；每轮带 10 次回溯线搜索（只接受让残差下降的步长，
/// 这是"镜像输入给出镜像解"的前提）。
fn refine_pose(
    r0: na::Matrix3<f64>,
    t0: na::Vector3<f64>,
    wpts: &[[f64; 3]],
    points: &[BoardPoint],
    intr: &CameraIntrinsics,
) -> (na::Matrix3<f64>, na::Vector3<f64>) {
    let mut r = r0;
    let mut t = t0;
    let scale = 0.5 * (intr.fx + intr.fy);
    let n_pts = points.len();

    // 残差（像素 → 归一化平面）与代价。`[0,0]` 表示该点在相机后，累加时跳过。
    let eval = |r: &na::Matrix3<f64>, t: &na::Vector3<f64>| -> (f64, Vec<[f64; 2]>) {
        let mut cost = 0.0;
        let mut res = Vec::with_capacity(n_pts);
        for (w, p) in wpts.iter().zip(points.iter()) {
            let pc = r * na::Vector3::new(w[0], w[1], w[2]) + t;
            if pc.z <= 1e-6 {
                res.push([0.0, 0.0]);
                continue;
            }
            let uv = distort_norm(pc.x / pc.z, pc.y / pc.z, intr);
            let rx = (uv[0] - p.u) / scale;
            let ry = (uv[1] - p.v) / scale;
            cost += rx * rx + ry * ry;
            res.push([rx, ry]);
        }
        (cost, res)
    };

    let mut prev_cost = f64::INFINITY;
    for _iter in 0..50 {
        let (cost, res) = eval(&r, &t);
        if !cost.is_finite() {
            break;
        }
        if cost < 1e-20 || (prev_cost - cost).abs() < 1e-12 * prev_cost.max(1e-30) {
            break;
        }
        prev_cost = cost;

        // 数值雅可比：**旋转与平移分开取步长**。旋转参数是 rad、平移是 mm，
        // 共用一个 `1e-7` 会让旋转的 `1 − cos(ε)` 掉进 f64 的舍入噪声里。
        let mut cols: [Vec<[f64; 2]>; 6] = Default::default();
        for k in 0..6 {
            let eps = if k < 3 { 1e-5 } else { 1e-3 };
            let mut dp = na::Vector6::<f64>::zeros();
            dp[k] = eps;
            let mut dm = na::Vector6::<f64>::zeros();
            dm[k] = -eps;
            let (rp, tp) = perturb(&r, &t, &dp);
            let (rm, tm) = perturb(&r, &t, &dm);
            let cp: Vec<[f64; 2]> = wpts
                .iter()
                .zip(points.iter())
                .map(|(w, p)| project_r(&rp, &tp, w, p, intr, scale))
                .collect();
            let cm: Vec<[f64; 2]> = wpts
                .iter()
                .zip(points.iter())
                .map(|(w, p)| project_r(&rm, &tm, w, p, intr, scale))
                .collect();
            cols[k] = cp
                .iter()
                .zip(cm.iter())
                .map(|(a, b)| [(a[0] - b[0]) / (2.0 * eps), (a[1] - b[1]) / (2.0 * eps)])
                .collect();
        }

        // **列归一化**：旋转列量级 ~1、平移列 ~1/z ≈ 3e-3，直接组 `JᵀJ` 会让对角元
        // 相差 1e5 量级，`lu()` 解出来的平移分量被数值噪声支配。先按列范数归一化，
        // 解完再把步长还原。
        let mut cnorm = [1.0f64; 6];
        for k in 0..6 {
            let mut s = 0.0;
            for c in &cols[k] {
                s += c[0] * c[0] + c[1] * c[1];
            }
            cnorm[k] = s.sqrt().max(1e-12);
        }

        let mut jtj = na::Matrix6::<f64>::zeros();
        let mut jtr = na::Vector6::<f64>::zeros();
        for i in 0..n_pts {
            let rr = res[i];
            if rr[0] == 0.0 && rr[1] == 0.0 {
                continue;
            }
            let mut ja = [[0.0f64; 2]; 6];
            for a in 0..6 {
                ja[a] = [cols[a][i][0] / cnorm[a], cols[a][i][1] / cnorm[a]];
                jtr[a] += ja[a][0] * rr[0] + ja[a][1] * rr[1];
            }
            for a in 0..6 {
                for b in a..6 {
                    let v = ja[a][0] * ja[b][0] + ja[a][1] * ja[b][1];
                    jtj[(a, b)] += v;
                    if a != b {
                        jtj[(b, a)] += v;
                    }
                }
            }
        }
        // 相对阻尼：归一化后对角≈1，`1e-6` 就是 1e-6 的相对阻尼。
        // 原写法 `1e-9 * jtj(k,k).max(1.0)` 对平移列实际只给 2e-6 的相对阻尼，等于无阻尼。
        for k in 0..6 {
            jtj[(k, k)] += 1e-6;
        }
        let Some(dn) = jtj.lu().solve(&(-jtr)) else {
            break;
        };

        let mut delta = na::Vector6::<f64>::zeros();
        for k in 0..6 {
            delta[k] = dn[k] / cnorm[k];
        }

        // **回溯线搜索**：只接受让残差下降的步长。
        // 这是"镜像输入给出镜像解"的前提——目标函数本身关于视位镜像对称，
        // 只要算法保证单调下降并收敛到同一个局部最优，结果必然对称；
        // 全步长接受会让两个镜像输入沿不同路径停在不同的点（实测 `t_z` 反号 ±0.08mm）。
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..10 {
            let step = delta * alpha;
            let (r2, t2) = perturb(&r, &t, &step);
            let (c2, _) = eval(&r2, &t2);
            if c2.is_finite() && c2 < cost {
                r = r2;
                t = t2;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    (r, t)
}

/// 位姿增量：`R ← R·exp(ω̂)`（**右乘，板系**）、`t ← t + δt`（相机系）。
///
/// **为什么右乘**：`ω` 是轴角、旋转轴是赝矢量，在镜像相机系里会额外翻号
/// （`x_cam(−θ) = −M·x_cam(+θ)`）。左乘 `exp(ω̂)·R` 让同一个 `ω` 增量在两个镜像视位里
/// 对应不同的物理旋转，GN 的收敛点随之不对称——实测表现为 `t_z` 随视位反号 ±0.08mm，
/// 且与迭代策略无关（改成列归一化 + 线搜索后数据一位没变）。
/// 右乘转到**板系**：板系与视位无关，镜像下 `ω` 的语义不变。
fn perturb(
    r: &na::Matrix3<f64>,
    t: &na::Vector3<f64>,
    d: &na::Vector6<f64>,
) -> (na::Matrix3<f64>, na::Vector3<f64>) {
    let omega = na::Vector3::new(d[0], d[1], d[2]);
    let dtr = na::Vector3::new(d[3], d[4], d[5]);
    (*r * rodrigues(&omega), t + dtr)
}

fn project_r(
    r: &na::Matrix3<f64>,
    t: &na::Vector3<f64>,
    w: &[f64; 3],
    p: &BoardPoint,
    intr: &CameraIntrinsics,
    scale: f64,
) -> [f64; 2] {
    let pc = r * na::Vector3::new(w[0], w[1], w[2]) + t;
    if pc.z <= 1e-6 {
        return [0.0, 0.0];
    }
    let uv = distort_norm(pc.x / pc.z, pc.y / pc.z, intr);
    [(uv[0] - p.u) / scale, (uv[1] - p.v) / scale]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_intr() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 800.0,
            fy: 800.0,
            cx: 640.0,
            cy: 360.0,
            ..Default::default()
        }
    }

    /// 板点在 `[0, cols·sq] × [0, rows·sq]`（左下黑格原点）时，PnP 解的平移必须落在**同一个原点**下。
    ///
    /// 守的是 `detect_and_solve` 的整条链：`normalize_board_frame` 把原点钉到左下黑格，
    /// PnP 若悄悄把原点挪到板中心，返回值就差 `(cols·sq/2, rows·sq/2)`——EXP-20/23 就是被这个坑卡住的。
    #[test]
    fn pnp_origin_is_board_corner() {
        let intr = default_intr();
        let mut truth = Iso::identity();
        truth.rotation = na::UnitQuaternion::from_rotation_matrix(
            &na::Rotation3::from_matrix_unchecked(na::Matrix3::from_diagonal(
                &na::Vector3::new(1.0, -1.0, -1.0),
            )),
        );
        truth.translation.vector = na::Vector3::new(0.0, 0.0, 300.0);
        let mut pts = Vec::new();
        for j in 0..=8 {
            for i in 0..=11 {
                let x = i as f64 * 10.0;
                let y = j as f64 * 10.0;
                let uv = project(&truth, &[x, y, 0.0], &intr).expect("板在相机前方");
                pts.push(BoardPoint { u: uv[0], v: uv[1], x_mm: x, y_mm: y });
            }
        }
        let (est, rms) = solve_pnp_front_facing(&pts, &intr, 0.0, 80.0).expect("PnP 解算");
        assert!(rms < 0.01, "rms={rms}");
        let dt = (est.translation.vector - truth.translation.vector).norm();
        let dr = (est.rotation * truth.rotation.inverse()).angle().to_degrees();
        assert!(dt < 0.05 && dr < 0.05, "原点错位：dt={dt}mm dr={dr}°");
    }

    /// 合成一个"已知位姿 + 已知棋盘"的观测，检查 PnP 能原样解回来。
    #[test]
    fn pnp_roundtrip_no_distortion() {
        let intr = default_intr();
        // 相机在板子正前方 400mm，稍微斜一点
        let r = rodrigues(&na::Vector3::new(0.05, -0.08, 0.12));
        let t = na::Vector3::new(-20.0, 15.0, 400.0);
        let iso = Iso::from_parts(
            na::Translation3::from(t),
            na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r)),
        );

        let mut pts = Vec::new();
        for i in 0..5 {
            for j in 0..4 {
                let x = i as f64 * 20.0;
                let y = j as f64 * 20.0;
                let uv = project(&iso, &[x, y, 0.0], &intr).unwrap();
                pts.push(BoardPoint {
                    u: uv[0],
                    v: uv[1],
                    x_mm: x,
                    y_mm: y,
                });
            }
        }
        let (solved, rms) = solve_pnp(&pts, &intr, 0.0).unwrap();
        assert!(rms < 1e-6, "RMS 应为 0，实际 {rms}");
        let dp = (solved.translation.vector - t).norm();
        assert!(dp < 1e-3, "平移误差 {dp} mm");
        let dq = solved.rotation.angle_to(&iso.rotation).to_degrees();
        assert!(dq < 1e-3, "姿态误差 {dq} deg");
    }

    #[test]
    fn undistort_roundtrip() {
        let intr = CameraIntrinsics {
            fx: 900.0,
            fy: 900.0,
            cx: 640.0,
            cy: 360.0,
            k1: -0.12,
            k2: 0.05,
            p1: 0.001,
            p2: -0.002,
            k3: 0.0,
        };
        let (x, y) = (0.35, -0.28);
        let px = distort_norm(x, y, &intr);
        let back = undistort_pixel(px[0], px[1], &intr);
        assert!((back[0] - x).abs() < 1e-9 && (back[1] - y).abs() < 1e-9);
    }

    /// 翻 y 的编号（near/far 的另一支）必须被拉回"板面朝相机"。
    ///
    /// 构造：真实位姿是板面朝相机（板 z = -z_cam），但喂进去的点集按 (i, rows-j) 翻过。
    /// `solve_pnp_front_facing` 应该识别出板 z 背向相机，翻回来，返回 rms≈0、z<0 的位姿。
    #[test]
    fn front_facing_picks_near_branch() {
        let intr = default_intr();
        let r = rodrigues(&na::Vector3::new(std::f64::consts::PI, 0.0, 0.0));
        let t = na::Vector3::new(0.0, 0.0, 400.0);
        let iso = Iso::from_parts(
            na::Translation3::from(t),
            na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r)),
        );
        let sq = 20.0;
        let mut pts = Vec::new();
        for i in 0..5 {
            for j in 0..4 {
                let x = i as f64 * sq;
                let y = j as f64 * sq;
                let uv = project(&iso, &[x, y, 0.0], &intr).unwrap();
                pts.push(BoardPoint { u: uv[0], v: uv[1], x_mm: x, y_mm: y });
            }
        }
        // 模拟"编号翻 y"的检测结果（点集 j 最大 3，板 y 总长 = 3*sq）
        let board_y = 3.0 * sq;
        let flipped: Vec<BoardPoint> = pts
            .iter()
            .map(|p| BoardPoint {
                u: p.u,
                v: p.v,
                x_mm: p.x_mm,
                y_mm: board_y - p.y_mm,
            })
            .collect();
        let (solved, rms) = solve_pnp_front_facing(&flipped, &intr, 0.0, board_y).unwrap();
        assert!(rms < 1e-3, "rms 应接近 0，实际 {rms}");
        let z = solved.rotation * na::Vector3::z();
        assert!(z.z < 0.0, "板 z 轴应朝相机（z<0），实际 {z}");
        // 翻 y 改变了世界系原点，`T_ci_p` 平移不再等于 `t`，所以这里不比较平移。
    }
}
