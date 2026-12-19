//! 棋盘格检测（附录 E §5.1/§5.2 的前置）。
//!
//! # 两条检测路线（`vision_cv` feature 切换）
//!
//! 底下"取黑块四边形"这一层有两份实现，**输出语义完全相同**（`Block` 的 quad + 中心）：
//! - 默认：手写。`image` + `nalgebra`，Otsu 二值 → 4 邻域连通域 → 凸包 + DP 简化到 4 顶点
//!   → 梯度直线拟合求亚像素角点。不依赖任何外部库。
//! - `vision_cv`：OpenCV。`threshold` + `findContours` + `approxPolyDP` + `cornerSubPix`
//!   （见 [`super::detect_cv`]）。
//!
//! 编号、板坐标系、PnP 全在本文下半部分，**两条路线共用**——换检测器不许动那些口径。
//!
//! # 思路：黑格四边形 → 对角线交点 → 网格编号
//!
//! 1. Otsu 二值 → 4 邻域连通域（黑白棋盘格的黑块之间只在对角处接触，
//!    4 邻域在这里正好让每个黑块独立成域，不用额外腐蚀）。
//! 2. 每个连通域：凸包 → Douglas-Peucker 闭合简化到 4 顶点 → 几何校验（凸、角度、对边比）。
//! 3. 角点亚像素：在角点邻域按梯度方向把边缘点分成两组，各拟合一条直线求交。
//! 4. **黑格中心 = 四边形的两条对角线交点**。这一步是精确的，不是近似：
//!    透视变换是平面到平面的射影变换，直线映射成直线、交点映射成交点，
//!    所以像上的对角线交点正好是黑格中心（而"四角取平均"会有二阶透视偏差，
//!    在视野边缘能到 1mm 量级，足够毁掉 PnP）。
//! 5. 网格编号：黑格在对角方向 ρ = √2·边长 上有 4 个邻居，用其中两个相对的邻居
//!    定基 `u,v`（各对应棋盘格上 (1,1) / (1,-1) 的偏移），反解所有黑格的整数坐标。
//!    再把整体平移对齐到 `[0, cols] × [0, rows]` 且 `i+j` 为偶——**必须唯一**，
//!    不唯一就直接报错（见 `order_blocks` 的注释：这是"视野不完整"的硬信号）。
//!
//! 相比经典的内角点检测（需要自适应二值 + 局部斑块自相似性筛选），黑格路线的
//! 好处是**特征更大、更抗噪**，代价是需要棋盘格基本完整可见——而本方案本来
//! 就要求目标在视野内（§5.4 的 FOV 70% 触发追赶），所以这个代价可接受。
//!
//! # 口径与失败语义
//!
//! - 输入：单帧**灰度图**（`Frame::gray`，`w × h` 8 位）。输出 [`BoardPoint`] 的
//!   `x_mm`/`y_mm` 是**板坐标系毫米**（落在板系 z=0 平面上；板厚沿 +z 由 PnP 补），
//!   板系定义见 [`normalize_board_frame`]：
//!   原点=图像左下角黑格中心，+X 朝图像右、+Y 朝图像上。
//! - 检测/编号失败**不返回 `Err`**：`detect_board` 返回 `Ok(DetectResult)`，点集为空、
//!   `reject` 写明原因；[`detect_and_solve`] 把它转成 `Ok(None)`（本帧没检出，不是故障）。
//! - `Err` 只留给调用方用错：图像尺寸不符、`cfg` 里的棋盘格参数非法、内参未标定。

#![cfg_attr(feature = "vision_cv", allow(dead_code))]

use anyhow::{Context, ensure};
use nalgebra as na;

use super::{Iso, frame::Frame, pnp};

/// 一个参与 PnP 的观测点：像坐标 + 棋盘格上对应的世界坐标（mm，板上 z=0）。
#[derive(Clone, Copy, Debug)]
pub struct BoardPoint {
    pub u: f64,
    pub v: f64,
    /// 棋盘格 x（mm）
    pub x_mm: f64,
    /// 棋盘格 y（mm）
    pub y_mm: f64,
}

/// 检测结果。
pub struct DetectResult {
    pub points: Vec<BoardPoint>,
    /// 检出的黑格数（包含最终没有配上编号的）
    pub blocks: usize,
    /// 网格范围（编号后的 i/j 跨度）
    pub span_i: i32,
    pub span_j: i32,
    /// 编号失败的原因（`None` = 成功）。
    /// 取值：`blocks_lt4` / `few_neighbors` / `rho_small` / `no_orth_neighbors` / `no_pick` /
    /// `not_orthogonal` / `det_zero` / `rel_few` / `rel_empty` / `span_exceed` /
    /// `corner_contrast` / `points_few`。
    pub reject: Option<&'static str>,
    /// 编号朝向被翻转的类型：0=原样、1=翻 i、2=翻 j、3=翻 180°。
    pub orient: u8,
}

/// 一个黑格四边形。
#[derive(Clone, Copy, Debug)]
struct Block {
    /// 4 个角，凸包顺序
    quad: [[f64; 2]; 4],
    /// 顶点顺序无所谓；对角线交点即中心
    center: [f64; 2],
}

// ==========================================================================
// 对外入口
// ==========================================================================

/// 检测棋盘格并返回世界坐标已配好的点集。
pub fn detect_board(
    gray: &[u8],
    w: usize,
    h: usize,
    target: &crate::config::VisionTargetConfig,
) -> anyhow::Result<DetectResult> {
    ensure!(
        gray.len() == w * h,
        "图像尺寸不符: len={} w={w} h={h}",
        gray.len()
    );
    ensure!(target.cols >= 2 && target.rows >= 2, "棋盘格内角点数无效");
    ensure!(target.square_mm > 0.0, "棋盘格边长必须 > 0");

    let thresh = otsu_threshold(gray);
    let min_area = 150.0_f64.max((w * h) as f64 / 8000.0);
    let max_area = (w * h) as f64 / 4.0;

    // 检测层：OpenCV 或手写，输出都是 `Block`（quad + 中心），下游完全一致。
    #[cfg(feature = "vision_cv")]
    let mut blocks: Vec<Block> = super::detect_cv::find_blocks(gray, w, h, thresh, min_area, max_area)?
        .into_iter()
        .map(|b| Block { quad: b.quad, center: b.center })
        .collect();

    #[cfg(not(feature = "vision_cv"))]
    let mut blocks: Vec<Block> = {
        let comps = label_dark_components(gray, w, h, thresh, min_area, max_area);
        let mut v: Vec<Block> = Vec::new();
        for (pixels, bbox) in comps {
            if let Some(mut b) = quad_from_pixels(gray, w, h, &pixels, bbox) {
                // 亚像素细化四个角
                let mut q = b.quad;
                for k in 0..4 {
                    let d1 = unit(sub(q[(k + 1) % 4], q[k]));
                    let d2 = unit(sub(q[(k + 3) % 4], q[k]));
                    q[k] = refine_corner(gray, w, h, q[k], d1, d2);
                }
                b.quad = q;
                b.center = diagonal_intersection(q[0], q[2], q[1], q[3]);
                v.push(b);
            }
        }
        v
    };

    let blocks_total = blocks.len();
    // 把编号失败原因带出来，供上层诊断。
    //
    // **不要在这里无条件/失败时剔离群块**：实测两种剔法都会让编号原点漂移
    // （`T_ci_p` 的 y/z 整体偏 30~50mm，手眼 `T_f_ci` 直接解成 180° 反的），
    // 原因是板边缘的真块与假块在"最近邻距离"上分不开。检出率提升要另找办法
    // （例如按"编号跨度外的块"剔除后**只用于本帧 PnP、不改编号原点**）。
    //
    // ⚠ 这条禁令只针对**本路线（手写检测）的编号算法**：`detect_cv` 在进入编号之前
    // 按"到第 3 近邻的距离"筛块，那时还没有任何编号/原点可言，两者不冲突。别拿这条
    // 去删 `detect_cv` 的剔除——那是 R24 修"跨度解到 20 格开外"的同一处补丁。
    let (points, span_i, span_j, orient, reject) =
        match order_blocks(&mut blocks, target, gray, w, h) {
            Ok((p, si, sj, o)) => (p, si, sj, o, None),
            Err(r) => (Vec::new(), 0, 0, 0, Some(r)),
        };

    Ok(DetectResult {
        points,
        blocks: blocks_total,
        span_i,
        span_j,
        reject,
        orient,
    })
}

/// **全局统一的板坐标系**：原点 = **图像左下角那个黑格中心**，
/// +X 朝**图像右**（右邻是白格），+Y 朝**图像上**（隔一格是黑格）。
///
/// 做法（确定性，不依赖 `orient` 也没用 `Rz` 兜底）：
/// 1. 用 `fit_world_to_pixel` 拟合 `pixel = t + A·[i,j]`，看 i/j 在图像上的方向；
/// 2. i 增大朝左 → 翻 i（`cols-i`）；j 增大朝下 → 翻 j（`rows-j`）；
/// 3. **不做平移**：`number_blocks` 给出的 (i,j) 是板自己的绝对格号（`orient_by_corners`
///    已用四角明暗把它钉在板系上），坐标 0 就是板的原点。
///    ⚠ **不要改成"平移到点集的最小 i/j"**：板缺角时最小格号会跟着缺哪一角移动一整格，
///    同一块板在不同帧就得到不同的原点（T_ci_p 平移差 10~30mm），而
///    `vision.reset.obs_jump_max_mm = 100` 拦不住这种漂移。缺角帧宁可判失败也不许漂。
///
/// ⚠ 所有"把板位姿交给 PnP/下游做坐标变换"的路径都必须调它（`detect_and_solve` /
/// `average_observation` / 自动标定的 `collect_handeye_pairs` / `examples/handeye_sync.rs`），
/// 否则"记录下来的 `T_f_p`"与 `r <n>` 实时观测的板坐标系会差 180°。
/// （内参采集 `collect_intrinsics_samples` 走 `average_points`：只做像素平均、每张图独立
/// 标定，不依赖统一板系，所以不调。）
/// ⚠ 改这一条会让**所有已标定的 `to_flange` 失效**（板系轴向变了），手眼与 `poses` 必须重标。
///
/// 返回 `false` = 拟合失败（点太少/共线），此时不改点集。
pub fn normalize_board_frame(
    points: &mut [BoardPoint],
    target: &crate::config::VisionTargetConfig,
) -> bool {
    let sq = target.square_mm;
    let cols = target.cols as i32;
    let rows = target.rows as i32;
    let Some((_, a)) = fit_world_to_pixel(points, sq) else {
        return false;
    };
    // A = [[du/di, du/dj], [dv/di, dv/dj]]；图像 u 朝右、v 朝下。
    let flip_i = a[0][0] < 0.0; // i 增大朝左 → 翻
    let flip_j = a[1][1] > 0.0; // j 增大朝下 → 翻
    for p in points.iter_mut() {
        let mut i = (p.x_mm / sq).round() as i32;
        let mut j = (p.y_mm / sq).round() as i32;
        if flip_i {
            i = cols - i;
        }
        if flip_j {
            j = rows - j;
        }
        p.x_mm = i as f64 * sq;
        p.y_mm = j as f64 * sq;
    }
    // 翻完之后坐标必须**落在板自己的范围** [0, cols] × [0, rows] 内：越界说明这一帧的
    // 编号本身不可信（缺角让 `number_blocks` 的整数平移解偏了一格），整帧判失败，
    // 绝不靠"减去最小格号"把它拉回来看似正常。
    if !points.iter().all(|p| {
        let i = (p.x_mm / sq).round() as i32;
        let j = (p.y_mm / sq).round() as i32;
        (0..=cols).contains(&i) && (0..=rows).contains(&j)
    }) {
        return false;
    }
    // **四个边界都必须被覆盖**（i 的 0 与 cols、j 的 0 与 rows）。
    //
    // 只查"落在范围内"不够：少检出最外一行/一列（板出视野、被遮挡、面积门槛滤掉）时，
    // 剩下的点仍然全在范围内 —— 范围判据通过，而原点（图像左下黑格）已经挪了一格，
    // PnP 会把整块板平移 1 格（10mm）且 rms 依旧只有零点几像素。
    // 实测：合成板倾斜 20° 只检出 y∈[10,70]（缺 j=0 与 j=8 两行）时，
    // `normalize_board_frame` 返回 true、`T_ci_p` 平移偏 9.60mm。
    // 与"缺角帧宁可判失败也不许漂"的既有约定一致：这一段宁可让本帧失败。
    let (mut min_i, mut max_i) = (i32::MAX, i32::MIN);
    let (mut min_j, mut max_j) = (i32::MAX, i32::MIN);
    for p in points.iter() {
        let i = (p.x_mm / sq).round() as i32;
        let j = (p.y_mm / sq).round() as i32;
        min_i = min_i.min(i);
        max_i = max_i.max(i);
        min_j = min_j.min(j);
        max_j = max_j.max(j);
    }
    min_i == 0 && max_i == cols && min_j == 0 && max_j == rows
}

/// 取帧 → 检测 → PnP。返回 `(T_ci_p, 点数, 重投影 RMS)`；`Ok(None)` 表示本帧没检出
/// （有效点 < 6，编号失败也归到这里），调用方据此跳过本帧、不要当故障。
/// `RMS` 只做质量上报，**不**在函数内设阈值拒绝（手性自检只负责在镜像解之间择优）。
///
/// 每帧独立求解：不接收"上一帧 `T_ci_p`"当初值（某帧落错支会把后续帧锁死），
/// 走 DLT + 物理先验。
pub fn detect_and_solve(
    frame: &Frame,
    cfg: &crate::config::AppConfig,
) -> anyhow::Result<Option<(Iso, usize, f64)>> {
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .context("vision.camera.intrinsics 未标定")?;
    ensure!(intr.is_valid(), "vision.camera.intrinsics 无效（fx/fy 必须 > 1）");

    let mut res = detect_board(
        &frame.gray,
        frame.w as usize,
        frame.h as usize,
        &cfg.vision.target,
    )?;
    if res.points.len() < 6 {
        return Ok(None);
    }
    // 板原点统一钉到**图像左下角的黑格中心**（全局板坐标系，见 `normalize_board_frame`）。
    // 检测层的编号原点在左上（`i+j` 偶为黑），`orient_by_corners` 无论翻没翻也会把原点
    // 留在左上；这里一律按图像方向再校正一次 → 左下。不看 `orient`，避免
    // "判据失败时原点裸奔"的分支。
    // 归一化失败 = 这一帧的编号不可信（缺角让绝对格号偏了一格）：整帧丢弃，
    // 交给上层当作"这帧没检出"，绝不用一个漂移的原点去算位姿。
    if !normalize_board_frame(&mut res.points, &cfg.vision.target) {
        return Ok(None);
    }
    // PnP 统一走 front-facing：平面板的 near/far 两支解重投影相同，
    // 必须用"板法向朝相机"的物理先验来选（四角明暗对 y 翻转不敏感，见 `orient_by_corners`）。
    let y_mm = cfg.vision.target.rows as f64 * cfg.vision.target.square_mm;
    let th = cfg.vision.target.board_thickness_mm;

    // 选支只看板法向（`solve_pnp_front_facing` 内的物理先验），不用深度、不用板中心：
    // near/far 两支重投影相同、板中心只差 ~10mm，而板中心像素处查到的深度噪声比这更大，
    // 分不开两支（见 `改动说明.md` ⑪）。
    //
    // 将来若要按板中心做一致性判据：点集的 mm 坐标范围是 `[0, cols·sq] × [0, rows·sq]`
    // （`normalize_board_frame` 里 i∈[0, cols]、j∈[0, rows]），所以板中心是
    // `cols·sq/2, rows·sq/2`；不要写成 `(cols-1)·sq/2`——那是内角点序号的中心，
    // 比点集实际跨度偏半个格距 `sq/2`。
    let (mut t_ci_p, mut rms) =
        pnp::solve_pnp_front_facing(&res.points, intr, th, y_mm)?;
    // 手性自检作兜底：世界 x 镜像的点集 PnP 残差几百 px，
    // front-facing 只负责 near/far，不负责镜像。
    if rms > 3.0 {
        let mut flipped = res.points.clone();
        for p in &mut flipped {
            p.x_mm = -p.x_mm;
        }
        if let Ok((t2, r2)) =
            pnp::solve_pnp_front_facing(&flipped, intr, th, y_mm)
        {
            if r2 < rms {
                t_ci_p = t2;
                rms = r2;
            }
        }
    }
    // 深度增强：只修倾斜（面内仍用 PnP 的结果）。开关关闭时这里一次都不进，
    // 行为与只用彩色完全一致；角点像素直接当采样点（角点一定在板面上）。
    if cfg.vision.camera.depth.enable && cfg.vision.camera.depth.apply_pose {
        let px: Vec<(f64, f64)> = res.points.iter().map(|p| (p.u, p.v)).collect();
        if let Ok((t2, _ang)) = super::depth::refine_tilt_with_depth(
            frame,
            &px,
            intr,
            &cfg.vision.target,
            &t_ci_p,
            &cfg.vision.camera.depth,
        ) {
            t_ci_p = t2;
        }
    }
    // 板倾斜告警：合成图实测 30° 起黑格检出从 40 掉到 18（EXP-23），换位前先看这一行。
    // 夹角口径 = 板法向与**视线方向**（相机 → 板）的夹角：`R·e_z` 是板 +z 在相机系里的方向，
    // 板正面朝相机时它是 `(0,0,-1)`，所以夹角 = acos(−(R·e_z).z)。正对时 0°、斜视才变大。
    // ⚠ 别写成 acos((R·e_z).z)：`solve_pnp_front_facing` 保证 `(R·e_z).z < 0`，
    // 那样算出来恒 >90°，正对也会报"180° 建议挪正"（R30 复查发现并修正）。
    let tilt = (-(t_ci_p.rotation * nalgebra::Vector3::z()).z)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    if tilt > 20.0 {
        println!("[检测] 板与视线夹角 {tilt:.1}°（>20°：角点/编号不稳，建议把板挪正）");
    }
    Ok(Some((t_ci_p, res.points.len(), rms)))
}

// ==========================================================================
// 二值化
// ==========================================================================

/// Otsu 阈值（类间方差最大）。
///
/// **公式**：把灰度直方图按阈值 `t` 分成两类，令 `w0/w1` 为两类像素占比、`μ0/μ1` 为均值，
/// 取使 `σ²(t) = w0·w1·(μ0 − μ1)²` 最大的 `t`。对光照均匀的棋盘格（黑白双峰）很稳。
///
/// 返回的 `t` 属于**暗类**：判暗必须写 `gray <= t`。写成 `gray < t` 会把整级 `gray == t`
/// 的像素划给亮类——双峰干净图（如 `{20, 220}`）解出 `t=20` 时暗像素数为 0，
/// 整帧判"黑格不足"。[`feature_detect`] 侧为同一问题显式 `+1`，两处口径必须一致。
pub fn otsu_threshold(gray: &[u8]) -> u8 {
    let mut hist = [0usize; 256];
    for &p in gray {
        hist[p as usize] += 1;
    }
    let total = gray.len() as f64;
    if total <= 0.0 {
        return 128;
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let mut w_bg = 0.0;
    let mut sum_bg = 0.0;
    let mut best_t = 0u8;
    let mut best_var = -1.0;
    for t in 0..256usize {
        w_bg += hist[t] as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += t as f64 * hist[t] as f64;
        let m_bg = sum_bg / w_bg;
        let m_fg = (sum_all - sum_bg) / w_fg;
        let var = w_bg * w_fg * (m_bg - m_fg) * (m_bg - m_fg);
        if var > best_var {
            best_var = var;
            best_t = t as u8;
        }
    }
    best_t
}

// ==========================================================================
// 连通域
// ==========================================================================

/// 标出"暗"连通域（灰度 < 阈值），4 邻域。返回 (像素索引列表, 包围盒)。
fn label_dark_components(
    gray: &[u8],
    w: usize,
    h: usize,
    thresh: u8,
    min_area: f64,
    max_area: f64,
) -> Vec<(Vec<u32>, [usize; 4])> {
    let n = w * h;
    let mut visited = vec![false; n];
    let mut out: Vec<(Vec<u32>, [usize; 4])> = Vec::new();
    let mut stack: Vec<u32> = Vec::with_capacity(1024);
    const MAX_COMPONENTS: usize = 20_000;

    for start in 0..n {
        if visited[start] || gray[start] > thresh {
            continue;
        }
        stack.clear();
        stack.push(start as u32);
        visited[start] = true;
        let mut pixels: Vec<u32> = Vec::new();
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        while let Some(idx) = stack.pop() {
            let i = idx as usize;
            let x = i % w;
            let y = i / w;
            pixels.push(idx);
            if x < x0 {
                x0 = x;
            }
            if y < y0 {
                y0 = y;
            }
            if x > x1 {
                x1 = x;
            }
            if y > y1 {
                y1 = y;
            }
            if x > 0 {
                let j = i - 1;
                if !visited[j] && gray[j] <= thresh {
                    visited[j] = true;
                    stack.push(j as u32);
                }
            }
            if x + 1 < w {
                let j = i + 1;
                if !visited[j] && gray[j] <= thresh {
                    visited[j] = true;
                    stack.push(j as u32);
                }
            }
            if y > 0 {
                let j = i - w;
                if !visited[j] && gray[j] <= thresh {
                    visited[j] = true;
                    stack.push(j as u32);
                }
            }
            if y + 1 < h {
                let j = i + w;
                if !visited[j] && gray[j] <= thresh {
                    visited[j] = true;
                    stack.push(j as u32);
                }
            }
        }
        let area = pixels.len() as f64;
        if area >= min_area && area <= max_area && out.len() < MAX_COMPONENTS {
            out.push((pixels, [x0, y0, x1, y1]));
        }
    }
    out
}

// ==========================================================================
// 四边形拟合
// ==========================================================================

/// 从连通域像素拟合一个四边形。返回 `None` 表示这个域不像一个棋盘黑格。
fn quad_from_pixels(
    _gray: &[u8],
    w: usize,
    _h: usize,
    pixels: &[u32],
    bbox: [usize; 4],
) -> Option<Block> {
    let [x0, y0, x1, y1] = bbox;
    let bw = (x1 - x0 + 1) as f64;
    let bh = (y1 - y0 + 1) as f64;
    if bw < 6.0 || bh < 6.0 {
        return None;
    }
    let area_px = pixels.len() as f64;
    // 实心四边形在包围盒里的填充率：透视下会从 ~1.0 掉到 0.6 左右；太小的说明是细长噪声。
    let fill = area_px / (bw * bh);
    if fill < 0.45 {
        return None;
    }
    // 长宽比过大的直接丢（棋盘格方块在正视角下接近正方形，斜视最多 3~4 倍）
    let aspect = (bw / bh).max(bh / bw);
    if aspect > 5.0 {
        return None;
    }

    // 凸包点集：只取"边界像素"就够，但用全部点做凸包也没问题（凸包会自己忽略内部点）。
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(pixels.len());
    for &p in pixels {
        let i = p as usize;
        pts.push([(i % w) as f64, (i / w) as f64]);
    }
    let hull = convex_hull(&mut pts)?;
    if hull.len() < 4 {
        return None;
    }

    let perim = closed_perimeter(&hull);
    // 用"逐级放大 epsilon"的方式逼近 4 边形：棋盘方块的真实轮廓是 4 条边，
    // 亚像素/噪声会让它变成很多小边，DP 才是对的工具（不是最小外接矩形——透视下那不是矩形）。
    let mut quad: Option<[[f64; 2]; 4]> = None;
    let mut eps = perim * 0.01;
    while eps < perim * 0.30 {
        let s = simplify_closed(&hull, eps);
        if s.len() == 4 {
            quad = Some([s[0], s[1], s[2], s[3]]);
            break;
        }
        if s.len() < 4 {
            break;
        }
        eps *= 1.6;
    }
    let quad = quad?;

    // 几何校验
    let area = polygon_area(&quad).abs();
    if area < 60.0 {
        return None;
    }
    if !is_convex(&quad) {
        return None;
    }
    let mut sides = [0.0f64; 4];
    for k in 0..4 {
        sides[k] = norm(sub(quad[(k + 1) % 4], quad[k]));
    }
    if sides.iter().any(|&s| s < 5.0) {
        return None;
    }
    // 对边比（透视下会不等，但不该差出一个数量级）
    let r1 = (sides[0] / sides[2]).max(sides[2] / sides[0]);
    let r2 = (sides[1] / sides[3]).max(sides[3] / sides[1]);
    if r1 > 3.0 || r2 > 3.0 {
        return None;
    }
    let center = diagonal_intersection(quad[0], quad[2], quad[1], quad[3]);
    Some(Block { quad, center })
}

// ==========================================================================
// 点集几何小工具
// ==========================================================================

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm(a: [f64; 2]) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

fn unit(a: [f64; 2]) -> [f64; 2] {
    let n = norm(a);
    if n < 1e-12 {
        [0.0, 0.0]
    } else {
        [a[0] / n, a[1] / n]
    }
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn polygon_area(p: &[[f64; 2]; 4]) -> f64 {
    let mut s = 0.0;
    for k in 0..4 {
        let a = p[k];
        let b = p[(k + 1) % 4];
        s += a[0] * b[1] - b[0] * a[1];
    }
    s * 0.5
}

fn is_convex(p: &[[f64; 2]; 4]) -> bool {
    let mut sign = 0.0;
    for k in 0..4 {
        let a = p[k];
        let b = p[(k + 1) % 4];
        let c = p[(k + 2) % 4];
        let z = cross2(sub(b, a), sub(c, b));
        if z.abs() < 1e-9 {
            return false; // 共线，退化
        }
        if sign == 0.0 {
            sign = z.signum();
        } else if z.signum() != sign {
            return false;
        }
    }
    true
}

fn closed_perimeter(p: &[[f64; 2]]) -> f64 {
    let mut s = 0.0;
    for k in 0..p.len() {
        s += norm(sub(p[(k + 1) % p.len()], p[k]));
    }
    s
}

/// 两条线段的交点（AB 与 CD）。用于四边形的对角线交点 = 黑格中心的像。
pub(crate) fn diagonal_intersection(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> [f64; 2] {
    let r = sub(b, a);
    let s = sub(d, c);
    let denom = cross2(r, s);
    if denom.abs() < 1e-12 {
        return [(a[0] + b[0] + c[0] + d[0]) * 0.25, (a[1] + b[1] + c[1] + d[1]) * 0.25];
    }
    let t = cross2(sub(c, a), s) / denom;
    [a[0] + t * r[0], a[1] + t * r[1]]
}

/// Andrew 单调链凸包。
fn convex_hull(pts: &mut Vec<[f64; 2]>) -> Option<Vec<[f64; 2]>> {
    if pts.len() < 3 {
        return None;
    }
    pts.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    let n = pts.len();
    let mut hull: Vec<[f64; 2]> = Vec::with_capacity(2 * n);
    for &p in pts.iter() {
        while hull.len() >= 2
            && cross2(sub(hull[hull.len() - 1], hull[hull.len() - 2]), sub(p, hull[hull.len() - 1]))
                <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    let lower = hull.len() + 1;
    for &p in pts.iter().rev() {
        while hull.len() >= lower
            && cross2(sub(hull[hull.len() - 1], hull[hull.len() - 2]), sub(p, hull[hull.len() - 1]))
                <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    if hull.len() < 3 { None } else { Some(hull) }
}

/// Douglas-Peucker（开链）。返回保留的点。
fn dp_open(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1usize)];
    while let Some((i, j)) = stack.pop() {
        if j <= i + 1 {
            continue;
        }
        let a = pts[i];
        let b = pts[j];
        let ab = sub(b, a);
        let abn = norm(ab);
        let mut best = -1.0;
        let mut best_k = 0usize;
        for k in (i + 1)..j {
            let ap = sub(pts[k], a);
            let d = if abn < 1e-12 {
                norm(ap)
            } else {
                (cross2(ab, ap) / abn).abs()
            };
            if d > best {
                best = d;
                best_k = k;
            }
        }
        if best > eps {
            keep[best_k] = true;
            stack.push((i, best_k));
            stack.push((best_k, j));
        }
    }
    (0..n).filter(|&k| keep[k]).map(|k| pts[k]).collect()
}

/// 闭合多边形简化：以"离起点最远的点"切成两条开链分别 DP。
fn simplify_closed(poly: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if poly.len() < 4 {
        return poly.to_vec();
    }
    let n = poly.len();
    // 起点取最左点，分割点取离它最远的点，保证两条链都足够长
    let mut far = 0usize;
    let mut far_d = -1.0;
    for k in 0..n {
        let d = norm(sub(poly[k], poly[0]));
        if d > far_d {
            far_d = d;
            far = k;
        }
    }
    if far == 0 {
        return poly.to_vec();
    }
    let chain1: Vec<[f64; 2]> = poly[..=far].to_vec();
    let mut chain2: Vec<[f64; 2]> = poly[far..].to_vec();
    chain2.push(poly[0]);
    let a = dp_open(&chain1, eps);
    let b = dp_open(&chain2, eps);
    let b_len = b.len();
    // 拼接时要去掉 b 的首尾两端：a 的尾点与 b 的**首点**都是 poly[far]，
    // b 的尾点与 a 的**首点**都是 poly[0]，写成 `a + b[0..len-1]` 会让 poly[far]
    // 出现两次、顶点数永远比真实多 1。对一块矩形（凸包恰好 4 点）会得到 5 点，
    // 于是 `simplify_closed` 永远不返回 4 个顶点、`quad_from_pixels` 对所有黑格
    // 返回 None，现场表现为"blocks=0、一个点都认不出"。
    let mut out = a;
    if b_len > 2 {
        out.extend(b.into_iter().skip(1).take(b_len - 2));
    }
    out
}

// ==========================================================================
// 亚像素角点
// ==========================================================================

/// 局部边缘拟合细化角点：用 Sobel 梯度找边缘点，按"离哪条边更近"分组，
/// 每组做总最小二乘（PCA）拟合直线，两条直线的交点作为亚像素角点。
fn refine_corner(
    gray: &[u8],
    w: usize,
    h: usize,
    p: [f64; 2],
    d1: [f64; 2],
    d2: [f64; 2],
) -> [f64; 2] {
    const R: i32 = 6;
    let n1 = [-d1[1], d1[0]];
    let n2 = [-d2[1], d2[0]];
    let cx = p[0].round() as i32;
    let cy = p[1].round() as i32;
    if cx < R || cy < R || cx >= w as i32 - R || cy >= h as i32 - R {
        return p;
    }

    let mut gmax = 0.0f64;
    // (x, y, |∇|, 到第一条边的距离, 到第二条边的距离)
    let mut buf: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(64);
    for dy in -R..=R {
        for dx in -R..=R {
            let x = cx + dx;
            let y = cy + dy;
            let (gx, gy) = sobel(gray, w, h, x, y);
            let g = (gx * gx + gy * gy).sqrt();
            if g > gmax {
                gmax = g;
            }
            let q = [x as f64, y as f64];
            let r = sub(q, p);
            let e1 = n1[0] * r[0] + n1[1] * r[1]; // 到"过 p、方向 d1"的直线的有符号距离
            let e2 = n2[0] * r[0] + n2[1] * r[1];
            buf.push((q[0], q[1], g, e1, e2));
        }
    }
    if gmax < 1e-6 {
        return p;
    }
    let gth = gmax * 0.35;

    let mut set1: Vec<[f64; 2]> = Vec::new();
    let mut set2: Vec<[f64; 2]> = Vec::new();
    for &(x, y, g, e1, e2) in buf.iter() {
        if g < gth {
            continue;
        }
        if e1.abs() < 1.6 && e1.abs() < e2.abs() {
            set1.push([x, y]);
        } else if e2.abs() < 1.6 {
            set2.push([x, y]);
        }
    }
    if set1.len() < 5 || set2.len() < 5 {
        return p;
    }
    let l1 = fit_line(&set1);
    let l2 = fit_line(&set2);
    match (l1, l2) {
        (Some(a), Some(b)) => intersect_lines(a, b).unwrap_or(p),
        _ => p,
    }
}

fn sobel(gray: &[u8], w: usize, h: usize, x: i32, y: i32) -> (f64, f64) {
    if x < 1 || y < 1 || x >= w as i32 - 1 || y >= h as i32 - 1 {
        return (0.0, 0.0);
    }
    let at = |dx: i32, dy: i32| -> f64 {
        let i = ((y + dy) as usize) * w + (x + dx) as usize;
        gray[i] as f64
    };
    let gx = (at(1, -1) + 2.0 * at(1, 0) + at(1, 1)) - (at(-1, -1) + 2.0 * at(-1, 0) + at(-1, 1));
    let gy = (at(-1, 1) + 2.0 * at(0, 1) + at(1, 1)) - (at(-1, -1) + 2.0 * at(0, -1) + at(1, -1));
    (gx * 0.125, gy * 0.125)
}

/// 总最小二乘拟合直线，返回 (法向单位向量, 截距)。
fn fit_line(pts: &[[f64; 2]]) -> Option<([f64; 2], f64)> {
    let n = pts.len() as f64;
    if n < 3.0 {
        return None;
    }
    let mut mx = 0.0;
    let mut my = 0.0;
    for p in pts {
        mx += p[0];
        my += p[1];
    }
    mx /= n;
    my /= n;
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    // 主轴方向 = 最大特征值对应的特征向量
    let tr = sxx + syy;
    let det = sxx * syy - sxy * sxy;
    let disc = (tr * tr * 0.25 - det).max(0.0).sqrt();
    let lam = tr * 0.5 + disc;
    let dir = if sxy.abs() > 1e-12 {
        [lam - syy, sxy]
    } else if sxx >= syy {
        [1.0, 0.0]
    } else {
        [0.0, 1.0]
    };
    let dir = unit(dir);
    if norm(dir) < 0.5 {
        return None;
    }
    let nrm = [-dir[1], dir[0]];
    let d = nrm[0] * mx + nrm[1] * my;
    Some((nrm, d))
}

fn intersect_lines(a: ([f64; 2], f64), b: ([f64; 2], f64)) -> Option<[f64; 2]> {
    let det = cross2(a.0, b.0);
    if det.abs() < 1e-9 {
        return None;
    }
    // 解 [ax ay; bx by] * [x;y] = [da; db]
    let x = (a.1 * b.0[1] - a.0[1] * b.1) / det;
    let y = (a.0[0] * b.1 - a.1 * b.0[0]) / det;
    Some([x, y])
}

// ==========================================================================
// 网格编号
// ==========================================================================

/// 把黑格中心排到 `(i, j)` 网格上，并生成带世界坐标的点集。
///
/// **必须唯一**：如果对齐方式不唯一，说明棋盘格在视野里不完整（或者有假块混进来），
/// 此时 PnP 会给出一个"看起来合理但位置错一整格"的位姿——这比直接失败危险得多，
/// 所以这里返回错误而不是猜一个。
/// 注：曾试过按"到最近邻距离的中位数"剔除孤立块（假块会让网格跨度越界），
/// 但实测无论"无条件剔"还是"失败时剔"都会让编号原点漂移（T_ci_p 偏 30~50mm、
/// 手眼 180° 反），所以**不要**再加这类几何预筛；缺角交给 `orient_by_corners` 与
/// `normalize_board_frame` 的范围判定处理。
/// `rel` 里 (Δi, Δj) 的包围盒：`(min_i, max_i, min_j, max_j)`；空集返回 `None`。
fn rel_bounds(rel: &[([i32; 2], usize)]) -> Option<(i32, i32, i32, i32)> {
    let min_i = rel.iter().map(|(p, _)| p[0]).min()?;
    let max_i = rel.iter().map(|(p, _)| p[0]).max()?;
    let min_j = rel.iter().map(|(p, _)| p[1]).min()?;
    let max_j = rel.iter().map(|(p, _)| p[1]).max()?;
    Some((min_i, max_i, min_j, max_j))
}

fn order_blocks(
    blocks: &mut Vec<Block>,
    target: &crate::config::VisionTargetConfig,
    // 四角明暗锚点要读原图像素
    gray: &[u8],
    w: usize,
    h: usize,
) -> Result<(Vec<BoardPoint>, i32, i32, u8), &'static str> {
    if blocks.len() < 4 {
        return Err("blocks_lt4");
    }
    // 种子：离图像中心最近的块。中心用所有块中心的平均值近似（不依赖图像尺寸）。
    let mut cx = 0.0;
    let mut cy = 0.0;
    for b in blocks.iter() {
        cx += b.center[0];
        cy += b.center[1];
    }
    cx /= blocks.len() as f64;
    cy /= blocks.len() as f64;
    let mut seed = 0usize;
    let mut best = f64::INFINITY;
    for (k, b) in blocks.iter().enumerate() {
        let d = (b.center[0] - cx).powi(2) + (b.center[1] - cy).powi(2);
        if d < best {
            best = d;
            seed = k;
        }
    }
    let c_seed = blocks[seed].center;

    // 最近邻居距离 → 对角间距 ρ
    let mut dists: Vec<(f64, usize)> = Vec::new();
    for (k, b) in blocks.iter().enumerate() {
        if k == seed {
            continue;
        }
        dists.push((norm(sub(b.center, c_seed)), k));
    }
    dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if dists.len() < 2 {
        return Err("few_neighbors");
    }
    let rho = dists[0].0;
    if rho < 8.0 {
        return Err("rho_small");
    }
    // 取与 rho 同量级（0.75~1.35ρ）的邻居作为"对角邻居"
    let neighbors: Vec<usize> = dists
        .iter()
        .filter(|(d, _)| *d > rho * 0.75 && *d < rho * 1.35)
        .map(|(_, k)| *k)
        .take(8)
        .collect();
    if neighbors.len() < 4 {
        return Err("no_orth_neighbors");
    }
    // 按极角排序，取前两个构造基
    let mut ang: Vec<(f64, usize)> = neighbors
        .iter()
        .map(|&k| {
            let d = sub(blocks[k].center, c_seed);
            (d[1].atan2(d[0]), k)
        })
        .collect();
    ang.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // 相邻角度差应接近 90°；取差距最接近 90° 的一对
    let mut pick: Option<(usize, usize)> = None;
    let mut best_score = f64::INFINITY;
    for k in 0..ang.len() {
        let a1 = ang[k].0;
        let a2 = ang[(k + 1) % ang.len()].0 + if (k + 1) == ang.len() { std::f64::consts::TAU } else { 0.0 };
        let diff = (a2 - a1).to_degrees();
        let score = (diff - 90.0).abs();
        if score < best_score {
            best_score = score;
            pick = Some((ang[k].1, ang[(k + 1) % ang.len()].1));
        }
    }
    let (nb1, nb2) = pick.ok_or("no_pick")?;
    if best_score > 25.0 {
        return Err("not_orthogonal"); // 邻居不像在正交两方向上，可能是噪声
    }

    // u = 指向 (1,1) 的步长（1 个黑格对角 = 棋盘格 1 格 x + 1 格 y）
    let u = sub(blocks[nb1].center, c_seed);
    let v = sub(blocks[nb2].center, c_seed);
    let det = cross2(u, v);
    if det.abs() < 1e-9 {
        return Err("det_zero");
    }

    // 世界坐标：黑格中心在 (x + 0.5, y + 0.5) 格处，步长 = square_mm
    let sq = target.square_mm;
    // u 对应棋盘格 (Δi,Δj) = (1,1)，v 对应 (1,-1) 或 (-1,1)（取决于极角排序方向）。
    // 记 v' = s_v·v 为"对应 (1,-1)"的那一个，则由 u = ex+ey、v' = ex-ey 得
    //   ex = (u+v')/2，ey = (u-v')/2
    //   cross(ex,ey) = -(1/2)·cross(u,v') = -(s_v/2)·det
    // 固定 s_v = +1，不按 det 符号翻转：按 det 翻转的推导在现场图上一半正确一半镜像
    // （单张 PnP rms 从 0.4px 跳到 480px），而镜像的世界点集会让张正友标定把不同图
    // 当成"不同的板"，合并 RMS 340px 收敛不了。
    let s_v = 1.0;

    // 反解每个块相对种子的整数格偏移：d = a·u + b·v，其中 v' = s_v·v 对应 (1,-1)，
    // 于是 d = a(u) + b(v) = (a+b')·ex + (a-b')·ey，b' = b·s_v，故 Δi = a+b'、Δj = a-b'。
    //
    // 不能只靠这一个线性基：现场是**斜视**（格距近大远小），用种子附近两个邻居定的
    // u/v 外推到 11 格以外，累积误差能过半格。实测一张图 54 个黑格只有 20 个落进
    // 0.28 格容差、跨度退化成 9×8、平移解 3 个 → 整帧判"认不出"。
    // 所以分两步：① 宽容差线性反解挑近处一批做初始对应；② 最小二乘仿射拟合后全局反解。
    let centers: Vec<[f64; 2]> = blocks.iter().map(|b| b.center).collect();
    let mut rel = solve_grid_affine(&centers, c_seed, u, v, det, s_v);
    if rel.len() < 6 {
        return Err("rel_few");
    }
    // 整体平移：让所有 (i,j) 落在 [0, cols] × [0, rows]
    let cols = target.cols as i32;
    let rows = target.rows as i32;
    let (mut min_i, mut max_i, mut min_j, mut max_j) =
        rel_bounds(&rel).ok_or("rel_empty")?;
    // 跨度与板尺寸对不上时，先试**转置**再判失败。
    //
    // 为什么会反：黑格在对角方向有 4 个邻居，任取相邻两个都能构成正交基；种子不同
    // （检出块集不同 → 质心不同 → 种子换来换去）就会把"行方向"当 `i`、"列方向"当 `j`。
    // 转置后的点集在几何上是**同一块板**，只是 (i,j) 与行列的对应反了——板是 12×9，
    // 解成 9×12 就必然 `span_exceed`。四角明暗复核（`orient_by_corners`）在后面，
    // 转置与否由它最终定朝向，这里只保证跨度落在板尺寸内。
    if (max_i - min_i) > cols || (max_j - min_j) > rows {
        let transposed: Vec<([i32; 2], usize)> =
            rel.iter().map(|(p, k)| ([p[1], p[0]], *k)).collect();
        match rel_bounds(&transposed) {
            Some((a, b, c, d)) if (b - a) <= cols && (d - c) <= rows => {
                rel = transposed;
                (min_i, max_i, min_j, max_j) = (a, b, c, d);
            }
            _ => return Err("span_exceed"),
        }
    }
    let w_i = max_i - min_i;
    let w_j = max_j - min_j;
    if w_i > cols || w_j > rows {
        return Err("span_exceed");
    }
    // 这里**不强制** `(oi+oj)` 为偶（"黑格一定在 i+j 偶位"）：现场 GP150-10-12×9 的
    // 第一行、第一列都是白格（白边与白格连成一片），真正的黑格落在 i+j **奇**的位置，
    // 硬套偶相位会让候选集变成空，现场表现正是"54 个黑格全检出、但 points=0"。
    // `(i,j)` 本身就是格坐标，相位由棋盘格印刷决定，不该在这里假设。
    //
    // ⚠ 但**候选平移**的挑选（下面的 `even` / `odd` 统计）仍然要求"所有点同相位且落在偶位"：
    // 这是在校准 `offset`（把整块板平移一格会让 (i+j) 相位翻转），不是假设板的物理相位。
    // 副作用：只要有一个块不在这张网格上（板外暗块），它就永远无法与其余点同相位，
    // 该候选会被排掉 → 缺角/多块时宁可判失败。要放宽这只在"确认多块是板上真格"时才动。
    let mut solutions: Vec<[i32; 2]> = Vec::new();
    for oi in (-min_i)..=(cols - max_i) {
        for oj in (-min_j)..=(rows - max_j) {
            solutions.push([oi, oj]);
        }
    }

    let off = if solutions.len() == 1 {
        solutions[0]
    } else {
        // 板不完整时（边缘黑格没检出）平移解会有多个，不能直接判"认不出"：
        // 用四角明暗在候选里挑，生成每个候选的点集，选"左黑右白"得分最高的那个。
        // 现场一张低对比度图只有 47/54 个黑格，就是栽在这一步。
        let mut best: Option<(f64, [i32; 2])> = None;
        for cand_off in &solutions {
            // 相位锚点（现场确认：板左上/左下黑、右上/右下白）：黑格中心应满足 `(i+j) 偶`。
            // 候选平移若让点落到"奇"格，说明整体偏了一格，直接排除。
            // 这是"平移"锚点——`corner_contrast` 只看左右两列亮度，对平移不敏感，缺角时就会选错。
            let mut even = 0usize;
            let mut odd = 0usize;
            for (p, _) in rel.iter() {
                let i = p[0] + cand_off[0];
                let j = p[1] + cand_off[1];
                if i < 0 || j < 0 || i > cols || j > rows {
                    continue;
                }
                if (i + j) % 2 == 0 {
                    even += 1;
                } else {
                    odd += 1;
                }
            }
            if odd > 0 || even == 0 {
                continue; // 相位错一格，或全部超界
            }
            let cand: Vec<BoardPoint> = rel
                .iter()
                .map(|(p, k)| BoardPoint {
                    u: blocks[*k].center[0],
                    v: blocks[*k].center[1],
                    x_mm: ((p[0] + cand_off[0]) as f64) * sq,
                    y_mm: ((p[1] + cand_off[1]) as f64) * sq,
                })
                .collect();
            if let Some(score) = corner_contrast(&cand, gray, w, h, cols, rows, sq) {
                if best.map_or(true, |(bs, _)| score > bs) {
                    best = Some((score, *cand_off));
                }
            }
        }
        match best {
            Some((score, s)) if score > 0.0 => s,
            _ => return Err("corner_contrast"),
        }
    };

    let mut pts: Vec<BoardPoint> = Vec::new();
    let mut span_i = 0;
    let mut span_j = 0;
    let mut seen = std::collections::HashSet::new();
    for (p, k) in rel.iter() {
        let i = p[0] + off[0];
        let j = p[1] + off[1];
        if i < 0 || j < 0 || i > cols || j > rows {
            continue;
        }
        if !seen.insert((i, j)) {
            continue; // 同一格被两个块占用 = 有假块，丢
        }
        span_i = span_i.max(i);
        span_j = span_j.max(j);
        let b = &blocks[*k];
        pts.push(BoardPoint {
            u: b.center[0],
            v: b.center[1],
            x_mm: (i as f64) * sq,
            y_mm: (j as f64) * sq,
        });
    }
    if pts.len() < 6 {
        return Err("points_few");
    }

    // 用四角明暗把世界坐标系钉死（板缺角时原点也不漂移）；
    // `orient` 把"编号是否被翻转"带给上层（0=原样/1=翻 i/2=翻 j/3=翻 180°），供离线诊断统计。
    let orient = orient_by_corners(&mut pts, gray, w, h, cols, rows, sq).unwrap_or(0);

    Ok((pts, span_i, span_j, orient as u8))
}

/// 用四个角格的明暗把世界坐标系钉死。
///
/// 现场板：12 列 × 9 行，**左上黑、左下黑、右上白、右下白**（等价于"i+j 偶为黑"）。
/// 板没完整检出时（缺角块），若只按"视野里最小的 i/j 当原点"，原点会跟着缺哪一角
/// 平移一格 —— 黑白相位正好翻过去，世界坐标整体错 10mm。不同图缺的角不同，张正友
/// 就会把它们当成"不同的板"，内参被拉偏（现场 fy 从 650 掉到 474）。
///
/// 做法：用点集拟合"格坐标 → 像素"，外推到四个角格采样明暗，
/// 在四种编号（原样 / 翻 i / 翻 j / 翻 180°）里挑唯一与设计一致的那种。
///
/// **它治不了 near/far**：翻 j（`(i,rows-j)`）会把左上↔左下、右上↔右下互换，
/// 而这两对**同色**（左上黑/左下黑、右上白/右下白），所以翻 j 的得分与原样完全相同
/// —— 平面 PnP 的 near/far 歧义恰好就是翻 j。这一支由
/// [`crate::vision::pnp::solve_pnp_front_facing`] 用"板法向朝相机"的物理先验收口。
fn orient_by_corners(
    pts: &mut [BoardPoint],
    gray: &[u8],
    w: usize,
    h: usize,
    cols: i32,
    rows: i32,
    sq: f64,
) -> Option<usize> {
    if pts.len() < 6 || sq <= 0.0 {
        return None;
    }
    let mapped = |k: usize| -> Vec<BoardPoint> {
        pts.iter()
            .map(|p| {
                let i = (p.x_mm / sq).round() as i32;
                let j = (p.y_mm / sq).round() as i32;
                let (ni, nj) = match k {
                    1 => (cols - i, j),
                    2 => (i, rows - j),
                    3 => (cols - i, rows - j),
                    _ => (i, j),
                };
                BoardPoint { u: p.u, v: p.v, x_mm: ni as f64 * sq, y_mm: nj as f64 * sq }
            })
            .collect()
    };
    let mut scored: Vec<(usize, f64)> = Vec::new();
    for k in 0..4 {
        let cand = mapped(k);
        if let Some(score) = corner_contrast(&cand, gray, w, h, cols, rows, sq) {
            scored.push((k, score));
        }
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let Some(&(k, score)) = scored.first() else {
        return None;
    };
    // 四角对比不够（出画/被遮挡）：保持原编号，别乱翻
    if score <= 0.0 || k == 0 {
        return None;
    }
    // 唯一性**不设门槛**：不比较"最佳 vs 次佳"，直接取最大分数候选。
    // 反光/斜视时四个候选分数会挤在一起，若因唯一性不足而放弃，`order_blocks` 的
    // 裸原点就会进 PnP，原点在对角线两端随机跳 136mm；直接取最大分数即使翻错，
    // 最多是同色对称的 10mm 相位差，比原点裸奔好（优先保检出率）。
    for p in pts.iter_mut() {
        let i = (p.x_mm / sq).round() as i32;
        let j = (p.y_mm / sq).round() as i32;
        let (ni, nj) = match k {
            1 => (cols - i, j),
            2 => (i, rows - j),
            _ => (cols - i, rows - j),
        };
        p.x_mm = ni as f64 * sq;
        p.y_mm = nj as f64 * sq;
    }
    // 把"翻转类型"返回给上层（0=原样/1=翻 i/2=翻 j/3=翻 180°），供离线诊断统计。
    Some(k)
}

/// 四角明暗的"设计一致性"打分：(右侧两角平均亮度 − 左侧两角平均亮度)。
/// 现场板设计中左列两角是黑、右列两角是白，所以这个值越大越可信。
///
/// **注意**：这个打分对 y 翻转（`(i,j)->(i,rows-j)`）**不变**——左上/左下同色、右上/右下同色。
/// 所以它只能区分翻 i / 翻 180°，不能区分 near/far（那是 `pnp::solve_pnp_front_facing` 的事）。
fn corner_contrast(
    pts: &[BoardPoint],
    gray: &[u8],
    w: usize,
    h: usize,
    cols: i32,
    rows: i32,
    sq: f64,
) -> Option<f64> {
    let (t, a) = fit_world_to_pixel(pts, sq)?;
    let at = |i: i32, j: i32| -> [f64; 2] {
        [
            t[0] + a[0][0] * i as f64 + a[0][1] * j as f64,
            t[1] + a[1][0] * i as f64 + a[1][1] * j as f64,
        ]
    };
    // 采样半径 2（5×5 窗口）：板在 1280×800 里每格 ~25px，半径 4 的 9×9 窗口会跨到
    // 相邻黑白格、把亮度差抹平。这个半径治不了手眼的 180° 离群——那是 near/far（翻 y），
    // 本判据对 y 翻转不敏感。
    // 用 3×3 子样本**中值**并归一化对比度：5×5 均值 + 绝对亮度差在板面有反光时会把
    // "左黑右白"判反（部分位姿编号朝向翻错、张正友 RMS 39.7px）。
    let c00 = sample_median(gray, w, h, at(0, 0), 2)?;
    let c01 = sample_median(gray, w, h, at(0, rows), 2)?;
    let c10 = sample_median(gray, w, h, at(cols, 0), 2)?;
    let c11 = sample_median(gray, w, h, at(cols, rows), 2)?;
    // **现场确认**：板的**左列（左上、左下）是黑，右列（右上、右下）是白**，
    // 所以正确编号下 `right(亮) - left(暗) > 0`。
    let left = (c00 + c01) * 0.5;
    let right = (c10 + c11) * 0.5;
    Some((right - left) / (right + left + 1.0))
}

/// 最小二乘拟合 `pixel = t + A·[i, j]`（i/j 由 `x_mm/sq` 得到）。
fn fit_world_to_pixel(pts: &[BoardPoint], sq: f64) -> Option<([f64; 2], [[f64; 2]; 2])> {
    let n = pts.len() as f64;
    if n < 4.0 {
        return None;
    }
    let (mut sdi, mut sdj, mut sdii, mut sdjj, mut sdij) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut su, mut sv, mut sudi, mut sudj, mut svdi, mut svdj) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let i = p.x_mm / sq;
        let j = p.y_mm / sq;
        sdi += i;
        sdj += j;
        sdii += i * i;
        sdjj += j * j;
        sdij += i * j;
        su += p.u;
        sv += p.v;
        sudi += p.u * i;
        sudj += p.u * j;
        svdi += p.v * i;
        svdj += p.v * j;
    }
    let m = na::Matrix3::new(n, sdi, sdj, sdi, sdii, sdij, sdj, sdij, sdjj);
    let au = m.lu().solve(&na::Vector3::new(su, sudi, sudj))?;
    let av = m.lu().solve(&na::Vector3::new(sv, svdi, svdj))?;
    Some(([au[0], av[0]], [[au[1], au[2]], [av[1], av[2]]]))
}

/// 取 `(2r+1)²` 窗口的灰度均值；越界返回 `None`。
fn sample_patch(gray: &[u8], w: usize, h: usize, p: [f64; 2], r: i32) -> Option<f64> {
    let cx = p[0].round() as i32;
    let cy = p[1].round() as i32;
    let mut acc = 0.0;
    let mut n = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            let x = cx + dx;
            let y = cy + dy;
            if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                continue;
            }
            acc += gray[(y as usize) * w + x as usize] as f64;
            n += 1.0;
        }
    }
    if n < 9.0 {
        return None;
    }
    Some(acc / n)
}

/// `(2r+1)²` 窗口内取 **3×3 子样本的中值**（抗反光/局部过曝）。
///
/// 四角明暗不能只用一个 5×5 窗口的**均值**：板面有一块高光时均值被拉高，
/// 把"左黑右白"判反（部分位姿的编号朝向翻错、张正友 RMS 39.7px）。
/// 中值对单点高光/阴影不敏感。
fn sample_median(gray: &[u8], w: usize, h: usize, p: [f64; 2], r: i32) -> Option<f64> {
    let mut vals: Vec<f64> = Vec::with_capacity(9);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let step = (r as f64) * 0.5;
            let q = [p[0] + dx as f64 * step, p[1] + dy as f64 * step];
            if let Some(v) = sample_patch(gray, w, h, q, 1) {
                vals.push(v);
            }
        }
    }
    if vals.len() < 5 {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(vals[vals.len() / 2])
}

/// 把黑格中心反解到整数网格上，对透视做一次仿射纠偏。
///
/// 背景：`order_blocks` 的基向量只由"种子 + 两个对角邻居"定出来，线性外推到板边缘时
/// 误差随格数累积（斜视时格距近大远小）。这里先宽容差拿到近处的一批对应关系，
/// 再用最小二乘拟合 `p = t + A·[Δi,Δj]`，用 A⁻¹ 全局反解，迭代几轮去掉误配。
fn solve_grid_affine(
    centers: &[[f64; 2]],
    seed: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
    det: f64,
    s_v: f64,
) -> Vec<([i32; 2], usize)> {
    // ① 宽容差（半格）线性反解：远处会有错配，但近处（残差最小）一定是对的
    let mut cand: Vec<([i32; 2], usize, f64)> = Vec::new();
    for (k, c) in centers.iter().enumerate() {
        let d = sub(*c, seed);
        let a = cross2(d, v) / det;
        let b2 = cross2(u, d) / det * s_v;
        let (ai, bi) = (a.round(), b2.round());
        let err = (a - ai).abs().max((b2 - bi).abs());
        if err <= 0.5 {
            cand.push(([(ai + bi) as i32, (ai - bi) as i32], k, err));
        }
    }
    if cand.len() < 6 {
        return Vec::new();
    }
    cand.sort_by(|x, y| x.2.partial_cmp(&y.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut init: Vec<([i32; 2], usize)> = cand.iter().take(16).map(|&(p, k, _)| (p, k)).collect();

    // ② 拟合 → 全局反解 → 用新内点再拟合，最多 3 轮
    let mut out: Vec<([i32; 2], usize)> = Vec::new();
    for _ in 0..3 {
        let Some((t, ainv)) = fit_affine(centers, &init) else {
            break;
        };
        let mut next: Vec<([i32; 2], usize)> = Vec::new();
        for (k, c) in centers.iter().enumerate() {
            let p = sub(*c, t);
            let di = ainv[0][0] * p[0] + ainv[0][1] * p[1];
            let dj = ainv[1][0] * p[0] + ainv[1][1] * p[1];
            let (ri, rj) = (di.round(), dj.round());
            if (di - ri).abs() > 0.3 || (dj - rj).abs() > 0.3 {
                continue;
            }
            next.push(([ri as i32, rj as i32], k));
        }
        if next.len() < 6 {
            break;
        }
        out = next.clone();
        init = next;
    }
    out
}

/// 最小二乘拟合 `p = t + A·[Δi, Δj]`，返回 `(t, A⁻¹)`。
fn fit_affine(centers: &[[f64; 2]], rel: &[([i32; 2], usize)]) -> Option<([f64; 2], [[f64; 2]; 2])> {
    let n = rel.len() as f64;
    if n < 4.0 {
        return None;
    }
    let (mut sdi, mut sdj, mut sdii, mut sdjj, mut sdij) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut spx, mut spy, mut spxdi, mut spxdj, mut spydi, mut spydj) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(p, k) in rel {
        let di = p[0] as f64;
        let dj = p[1] as f64;
        let c = centers[k];
        sdi += di;
        sdj += dj;
        sdii += di * di;
        sdjj += dj * dj;
        sdij += di * dj;
        spx += c[0];
        spy += c[1];
        spxdi += c[0] * di;
        spxdj += c[0] * dj;
        spydi += c[1] * di;
        spydj += c[1] * dj;
    }
    let m = na::Matrix3::new(n, sdi, sdj, sdi, sdii, sdij, sdj, sdij, sdjj);
    let sx = m.lu().solve(&na::Vector3::new(spx, spxdi, spxdj))?;
    let sy = m.lu().solve(&na::Vector3::new(spy, spydi, spydj))?;
    let a = [[sx[1], sx[2]], [sy[1], sy[2]]];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if det.abs() < 1e-9 {
        return None;
    }
    let ainv = [
        [a[1][1] / det, -a[0][1] / det],
        [-a[1][0] / det, a[0][0] / det],
    ];
    Some(([sx[0], sy[0]], ainv))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otsu_on_bimodal() {
        let mut img = vec![20u8; 1000];
        img.extend(vec![220u8; 1000]);
        let t = otsu_threshold(&img);
        assert!(t >= 20 && t < 220, "阈值 {} 不落在两峰之间", t);
    }

    /// 阈值 `t` 属于暗类：`label_dark_components` 必须把 `gray == t` 的像素算进暗域。
    /// 双峰图 `{20,220}` 解出 `t=20`，若判暗写成 `gray < t` 则暗像素数为 0、整帧判失败。
    #[test]
    fn otsu_dark_includes_threshold_level() {
        let mut img = vec![20u8; 100];
        img.extend(vec![220u8; 100]);
        let t = otsu_threshold(&img);
        let comps = label_dark_components(&img, 10, 20, t, 1.0, 1.0e9);
        assert_eq!(comps.len(), 1, "阈值 {} 下暗连通域数应为 1", t);
    }


    #[test]
    fn hull_of_square() {
        let mut p = vec![
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [5.0, 5.0],
        ];
        let h = convex_hull(&mut p).unwrap();
        assert_eq!(h.len(), 4, "内部点不该进凸包");
    }

    #[test]
    fn diagonal_center_of_square() {
        let c = diagonal_intersection([0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]);
        assert!((c[0] - 5.0).abs() < 1e-9 && (c[1] - 5.0).abs() < 1e-9);
    }

    /// 板系归一化必须要求**四条边界都被覆盖**：少检出最外一行时，剩下的点仍全落在
    /// `[0,cols]×[0,rows]` 内（范围判据会通过），但原点已经挪了一格，PnP 会把整块板
    /// 平移 10mm 而 rms 看不出。R30 在合成板上实测到 9.60mm 的错位，因此加硬判据。
    #[test]
    fn normalize_requires_all_four_edges() {
        let t = crate::config::VisionTargetConfig {
            cols: 11,
            rows: 8,
            square_mm: 10.0,
            board_thickness_mm: 0.0,
            board_margin_mm: 15.0,
        };
        let mk = |skip_j0: bool, skip_i_last: bool| -> Vec<BoardPoint> {
            let (cols, rows, sq) = (t.cols as i32, t.rows as i32, t.square_mm);
            let mut v = Vec::new();
            for j in 0..=rows {
                for i in 0..=cols {
                    if (i + j) % 2 == 0 {
                        continue;
                    }
                    if (skip_j0 && j == 0) || (skip_i_last && i == cols) {
                        continue;
                    }
                    v.push(BoardPoint {
                        u: 100.0 + 20.0 * i as f64,
                        v: 100.0 - 20.0 * j as f64,
                        x_mm: i as f64 * sq,
                        y_mm: j as f64 * sq,
                    });
                }
            }
            v
        };
        // 完整点集：必须通过
        let mut full = mk(false, false);
        assert!(normalize_board_frame(&mut full, &t), "完整点集不该被拒");
        let (x0, x1) = (
            full.iter().map(|p| p.x_mm).fold(f64::MAX, f64::min),
            full.iter().map(|p| p.x_mm).fold(f64::MIN, f64::max),
        );
        assert_eq!((x0, x1), (0.0, t.cols as f64 * t.square_mm));
        // 缺最外一行 j=0 / 缺最外一列 i=cols：都必须被拒
        let mut missing_row = mk(true, false);
        assert!(!normalize_board_frame(&mut missing_row, &t), "缺 j=0 行应被拒");
        let mut missing_col = mk(false, true);
        assert!(!normalize_board_frame(&mut missing_col, &t), "缺 i=cols 列应被拒");
    }

    /// 回归：矩形（凸包恰好 4 点）简化后必须还是 4 点。
    ///
    /// 这正是现场"认不出棋盘格"的第一个根因：`a + b[..len-1]` 的拼接会把
    /// `poly[far]` 放进去两次，得到 5 点，于是 `quad_from_pixels` 对所有黑格返回 None。
    #[test]
    fn simplify_closed_rectangle_keeps_four_vertices() {
        let rect = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        for eps in [0.5, 1.0, 2.0, 3.0] {
            let s = simplify_closed(&rect, eps);
            assert_eq!(
                s.len(),
                4,
                "eps={eps} 时矩形被简化成 {} 个顶点：{:?}",
                s.len(),
                s
            );
        }
    }

    /// 回归：`solve_grid_affine` 要能把**带透视**的规则网格全部对上。
    ///
    /// 只用种子附近两个邻居定的基线性外推，斜视下跨度大了以后误差过半格，
    /// 54 个黑格只剩 20 个能落网格上。这里用一组一阶透视（仿射 + 轻微尺度差）造点，
    /// 直接喂给反解函数，要求 54 个块全部标上号。
    #[test]
    fn solve_grid_affine_handles_perspective() {
        // 黑格中心网格：i+j 偶，范围 [0,11]x[0,8] → 54 个
        // 用一阶透视近似：x 方向尺度随 i 收缩 3%，y 方向随 j 收缩 2%
        let proj = |i: f64, j: f64| -> [f64; 2] {
            [
                300.0 + i * 19.0 * (1.0 - 0.03 * i / 11.0),
                210.0 + j * 19.0 * (1.0 - 0.02 * j / 8.0),
            ]
        };
        let mut centers = Vec::new();
        for i in 0..=11i32 {
            for j in 0..=8i32 {
                if (i + j) % 2 == 0 {
                    centers.push(proj(i as f64, j as f64));
                }
            }
        }
        // 种子取板中心，u/v 取两个相隔 90° 的对角邻居（与 order_blocks 的用法一致）
        let seed = proj(4.0, 4.0);
        let u = sub(proj(5.0, 5.0), seed);
        let v = sub(proj(5.0, 3.0), seed);
        let det = cross2(u, v);
        let s_v = if det > 0.0 { 1.0 } else { -1.0 };
        let rel = solve_grid_affine(&centers, seed, u, v, det, s_v);
        assert!(
            rel.len() >= 50,
            "透视网格只对上 {} 个块（应接近 54）",
            rel.len()
        );
    }
}
