//! 分块双二次 Bézier 高度场：自由曲面降级路径 + STL 导入 + 控制点补洞。
//!
//! ## 与全局 NURBS 的分工
//!
//! 同一批点云有两条路：
//!
//! - [`super::nurbs::from_global_nurbs`]：整片一个模型，C² 连续，适合缓曲面；
//! - 这里的 [`from_cloud_impl`]：按 `block_mm` 切格、每格独立拟 3×3 控制点。
//!   块边界只是**近似**连续，但每块 9 个自由度就能贴住局部起伏，适合自由曲面。
//!
//! 从 STL 导入（[`from_stl`]）走"先二次面、不成就这里"的两段式。
//!
//! ## 控制点补洞
//!
//! [`laplacian_fill`] 不猜洞内真值——只要求"过渡最平滑"，边界由有数据的控制点钉死。
//! 虚拟点外推的做法实测会把洞心误差从 0.013mm 推到 9.2mm。
//!
//! ## `fill_gaps`
//!
//! [`from_cloud_impl`] 的 `fill_gaps` 只在单测里为 `true`（剔孤立块 + 补被包围的空块）。
//! 生产入口 [`super::nurbs::from_bezier_cloud`] 传 `false`：现场的自由曲面连通性由
//! 域掩膜保证，补洞反而会越补越大。

use anyhow::{Result, ensure};
use nalgebra as na;

use crate::kernel::surface::{BezierPatch, FitStat, Surface, SurfPatch, fit_patch};
use crate::public::nurbs::{eval_bez_quad, fit_bez_quad};

use super::fit::{build_quadric, thin};
use super::nurbs::from_bezier_cloud;
use super::stl::stl_vertices;
use super::{MAX_FIT_POINTS, new_surface_id};

/// 从 STL 拟合面（二进制与 ASCII 都支持）。
///
/// **两段式**：先试单片二次面（平面/柱/球/锥够用时最准最省）；残差超限再降级为
/// **分块双二次 Bézier**（自由曲面），即"算在 Bézier"。
pub(crate) fn from_stl(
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
pub(super) fn laplacian_fill(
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
pub(super) fn from_cloud_impl(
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
            let blk = crate::kernel::surface::ResidSummary::from_signed(
                block_res,
                crate::kernel::surface::REJECT_MM,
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
            params: [0.0; crate::kernel::surface::PARAM_LEN],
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
