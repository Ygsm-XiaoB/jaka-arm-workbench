//! NURBS 与 Bézier：CAD 面导入、全局单张 NURBS 最小二乘、自由曲面降级。
//!
//! 三条来源最终都变成同一种东西：`Surface.patches[]`，每片 `compile()` 成 Bézier 段。
//! 编译之后所有求值/求交/距离都走 Bézier，不再读 NURBS——所以这一层的产出是"可求值的面"，
//! 不是"可编辑的模型"。
//!
//! ## 三条路径
//!
//! - [`from_nurbs`]：读 `.nurbs.json`（CAD 导出）。控制点折算到 `p` 系后直接编译。
//! - [`from_global_nurbs`]：点云 → **整片**最小二乘（B 方案）。控制网内正规方程稀疏累积，
//!   带零阶 Tikhonov 与可选曲率惩罚；无数据支撑的控制点解 Laplace（[`super::fit::laplacian_fill`]）。
//! - [`from_bezier_cloud`]：点云 → **分块**双二次 Bézier 高度场（自由曲面降级，转 [`super::fit::from_cloud_impl`]）。
//!
//! [`from_global_nurbs_robust`] 是深度来源专用的包装：先拟一遍 → 按残差剔点 → 再拟一遍，
//! 三道闸决定要不要采纳第二次的结果。

use anyhow::{Context, Result, ensure};
use nalgebra as na;

use crate::kernel::surface::{FitStat, NurbsData, Surface, SurfPatch};
use crate::public::nurbs::{basis_at, clamped_knots, greville};

use super::bezier_cloud::{from_cloud_impl, laplacian_fill};
use super::stat::{cmp_f64, quantile_sorted};
use super::{MIN_KEEP_FRAC, new_surface_id};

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
pub(crate) fn from_nurbs(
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
    let nurbs = NurbsData {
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
pub(crate) fn from_bezier_cloud(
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
    let lambda = (diag_mean * crate::vision::fit_tuning::tik0()).max(1e-12);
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
    let curv_k = crate::vision::fit_tuning::curv_k();
    // 曲率惩罚自适应（P1-10）：先用当前只含零阶居中 Tikhonov 的系统解一次初审面 c0，
    // 在内点上统计其逐点高度残差 σ_body；数据越干净（σ_body 小）曲率惩罚越弱，噪声越大越强。
    // 公式 k_eff = curv_k · clamp((σ_body/1.2mm)^1.5, 0.15, 上限)；curv_k<=0 时保持显式关闭。
    //
    // **上限来自配置**（`vision.camera.depth.curv_factor_cap`，默认 1.5 = 原有行为）：它决定
    // 自适应倍数能抬到多高，设 1.0 即"噪声大时不加强、只在干净数据上减弱"。入口已按本次调用的
    // 配置设过全局值，这里直接读——不做环境变量覆盖，免得出现"配置里写的是一个数、跑出来是另一个"。
    let factor_cap: f64 = crate::vision::fit_tuning::curv_cap();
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
    let summary = crate::kernel::surface::ResidSummary::from_signed(
        res,
        crate::kernel::surface::REJECT_MM,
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
        params: [0.0; crate::kernel::surface::PARAM_LEN],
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

/// 按当前设置与控制点云规模决定控制点间距（mm）。
pub(super) fn pick_ctrl_mm(points: &[na::Vector3<f64>]) -> f64 {
    let fixed = crate::vision::fit_tuning::ctrl_mm();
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
/// [`super::fit::from_points`] 里的那次剔除建立在**二次面**的残差上。二次面是 SVD 代数初值 + GN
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
pub(super) fn from_global_nurbs_robust(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
    weights: Option<&[f64]>,
) -> Result<Surface> {
    use crate::kernel::surface::REJECT_MM;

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
