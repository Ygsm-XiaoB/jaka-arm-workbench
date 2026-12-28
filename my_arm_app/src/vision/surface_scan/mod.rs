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
//!
//! # 模块结构
//!
//! 这个门面只留常量、转发与单测，实现按数据流分在 12 个子文件里：
//!
//! | 文件 | 职责 |
//! | --- | --- |
//! | [`cloud`] | 深度取帧流水线：取帧 → 时域降噪 → 高度场 → 掩膜 → 抽稀反投影 → 质量图 |
//! | [`domain`] | 工作面取域：台阶墙 + 四方向射线扫描 + 域内分层 |
//! | [`fit`] | 单片二次面拟合链 + 双模型竞争（二次面 vs 稳健 NURBS） |
//! | [`nurbs`] | NURBS/Bézier：CAD 导入、全局单张最小二乘、自由曲面降级 |
//! | [`bezier_cloud`] | 分块双二次 Bézier 高度场 + STL 导入 + 控制点补洞 |
//! | [`wall`] | 台阶墙判据、墙修复（剔假墙 / 连缺口）、掩膜落盘 |
//! | [`skel`] | 掩膜形态学算子：连通域、细化、BFS、填补 |
//! | [`depth_img`] | 深度图算子：2×2 复制检测、降采样、中值/双边、高度场 |
//! | [`menu`] | `3.2` 菜单入口 |
//! | [`land`] | 落点精定位 |
//! | [`report`] | 拟合统计打印与面片边界可视化 |
//! | [`stl`] | STL 解析（ASCII + 二进制） |

// `basis_at` 对外仍以 `surface_scan::basis_at` 出现：离线工具按这个名字引用
pub use crate::public::nurbs::basis_at;

mod stl;

mod skel;

mod stat;

mod land;

mod report;

mod menu;

mod depth_img;

mod wall;

mod nurbs;

mod fit;

mod bezier_cloud;

mod cloud;

mod domain;

pub(crate) use stl::is_stl;

pub(crate) use land::land_pixels;

pub(crate) use report::{print_fit, show_patch_borders};

pub(crate) use nurbs::from_nurbs;

pub(crate) use fit::{from_plane, from_points_weighted};

pub(crate) use bezier_cloud::from_stl;

pub use menu::menu;

pub use nurbs::{from_global_nurbs, nurbs_residuals};

pub use fit::from_points;

pub use fit::LayerBlock;

pub use cloud::*;

// 单测直接用这几个（`mod tests` 靠 `use super::*` 取到），生产路径各自 import
#[cfg(test)]
use self::bezier_cloud::{from_cloud_impl, laplacian_fill};
#[cfg(test)]
use self::depth_img::*;
#[cfg(test)]
use self::domain::{adaptive_jump, ray_scan_domain};
#[cfg(test)]
use self::skel::*;
#[cfg(test)]
use self::stat::*;
#[cfg(test)]
use self::stl::stl_vertices;
#[cfg(test)]
use self::wall::*;
#[cfg(test)]
use nalgebra as na;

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
/// 二次面路径（`fit::reject_residual_outliers`）与 NURBS 路径（`nurbs::from_global_nurbs_robust`）
/// 共用同一口径，所以放模块级一份。
const MIN_KEEP_FRAC: f64 = 0.5;

// 四个 NURBS 调参量收在 `vision::fit_tuning`：含义、默认值、偏置性质与"谁可以写"
// 都在那里的模块文档里，本文件不再重复。
//
// 旧名字保留为转发：`examples/sim_lab/*` 与 `ui/trace_view` 都按
// `surface_scan::set_nurbs_*` 引用，不必改 import。
pub use crate::vision::fit_tuning::{
    set_ctrl_mm as set_nurbs_ctrl_mm, set_curv_factor_cap as set_nurbs_curv_factor_cap,
    set_curv_lambda as set_nurbs_curv_lambda, set_tik0 as set_nurbs_tik0,
};

/// 新面模型 id（本地时间）。
fn new_surface_id() -> String {
    format!("s{}", crate::public::utils::now_stamp())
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

        let (inside, margin) = ray_scan_domain(&wall, w, h, 0.0, 0);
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
        let (inside2, _) = ray_scan_domain(&partial, w, h, 0.0, 0);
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
        let (base, m0) = ray_scan_domain(&wall, w, h, 0.0, 0);
        assert_eq!(m0, [0, 0]);
        assert!(base[10 * w + 10], "中心在域内");
        assert!(base[3 * w + 3], "不收缩时贴边（墙内第 1px）也在域内");

        // 17px × 0.2 ≈ 3px 内缩
        let (shrunk, m) = ray_scan_domain(&wall, w, h, 0.2, 0);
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
        let (t0, _) = ray_scan_domain(&tiny, w, h, 0.0, 0);
        assert!(t0[10 * w + 10], "不收缩时 3×3 内空有域");
        let (t1, mt) = ray_scan_domain(&tiny, w, h, 0.45, 0);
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
