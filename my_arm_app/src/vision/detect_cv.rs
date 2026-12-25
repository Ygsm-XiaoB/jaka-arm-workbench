//! OpenCV 承担图像检测（`vision_cv` feature）。
//!
//! 只放"从灰度图里取几何"这件事：棋盘格黑块四边形 + 亚像素角点。
//! （工作面圆孔的 OpenCV 版本已随旧圆孔链路删除；点识别走 `feature_detect` 的形状分类。）
//! **编号、板坐标系、PnP、板系归一化仍归 `detect.rs` / `pnp.rs`**——那些口径一旦变，
//! 所有已标定 `to_flange` 与 `poses` 就作废（见 `detect::normalize_board_frame` 的红线）。
//!
//! 与手写实现（`detect.rs` 默认路线）的分工是**严格的**：这里只决定"哪些像素构成一个
//! 黑块四边形、四个角在哪"，输出的 `quad`/`center` 交给同一套编号逻辑。
//!
//! 阈值由调用方给（`detect.rs` 的 Otsu），所以两条路线的明暗判据一致，切换 feature
//! 不会出现"同一张图检出数量差很多"这种不可解释的差异。

use anyhow::Context as _;
use opencv::core::{Mat, Point, Point2f, Size, TermCriteria, Vector};
use opencv::prelude::*;
use opencv::{imgproc, core};

/// 一个黑块四边形（凸包顺序）+ 中心。
pub(crate) struct CvBlock {
    pub quad: [[f64; 2]; 4],
    pub center: [f64; 2],
}

/// 构建/运行期探针：确认 OpenCV 链接与 `opencv_world*.dll` 都到位。
///
/// 菜单与诊断程序暂未接入，`allow(dead_code)` 只为保住这条可用的排障入口
/// （打印 OpenCV 版本即证明库已链接、DLL 已就位）。
#[allow(dead_code)]
pub(crate) fn probe() -> String {
    opencv::core::get_version_string().unwrap_or_default()
}

/// 找棋盘格黑块：Otsu 阈值二值 → 外轮廓 → 多边形逼近到 4 顶点 → 亚像素角点。
///
/// 过滤口径与手写路线对齐（面积、外接框最小边、填充率、长宽比），差异只在于
/// 填充率/长宽比用 OpenCV 的外接矩形算、凸性用 `is_contour_convex` 判。
pub(crate) fn find_blocks(
    gray: &[u8],
    w: usize,
    h: usize,
    thresh: crate::public::img::DarkCut,
    min_area: f64,
    max_area: f64,
) -> anyhow::Result<Vec<CvBlock>> {
    if w == 0 || h == 0 || gray.len() < w * h {
        return Ok(Vec::new());
    }
    // 1×N 的连续缓冲直接 reshape 成 h×w，不做额外拷贝。
    // 两段分开写：`from_slice` 返回的是借用 `gray` 的只读视图，串成一条链会让
    // 中间那个视图当场被 drop（E0716）。
    let base = Mat::from_slice(gray).context("OpenCV: Mat::from_slice 失败")?;
    let src = base
        .reshape(1, h as i32)
        .context("OpenCV: 灰度图 reshape 失败")?;

    // 黑点 → 前景 255
    // `THRESH_BINARY_INV` 的语义是 `src > t ? 0 : 255`，与 `DarkCut::is_dark` 的 `<=` 一致；
    // 这里把上界取出来交给 OpenCV，边界口径仍然只有 `DarkCut` 那一处定义。
    let mut bin = Mat::default();
    imgproc::threshold(&src, &mut bin, thresh.threshold() as f64, 255.0, imgproc::THRESH_BINARY_INV)
        .context("OpenCV: threshold 失败")?;

    // **必须腐蚀一次**：棋盘格黑块只在**对角**互相接触，而 `findContours` 用 8 邻域连通，
    // 不腐蚀的话整板黑块会连成一个巨大轮廓（正确性没问题但只能检出一个，实测 19 张图
    // 全判 `blocks_lt4`）。3×3 腐蚀恰好切断对角那一像素的连接，又不动块的几何大小量级。
    // 手写路线用 4 邻域连通域绕开这个问题，这里是等价的另一种做法。
    let kernel = imgproc::get_structuring_element(
        imgproc::MORPH_RECT,
        Size::new(3, 3),
        Point::new(-1, -1),
    )
    .context("OpenCV: 结构元素构造失败")?;
    let mut proc = Mat::default();
    imgproc::erode(&bin, &mut proc, &kernel, Point::new(-1, -1), 1, core::BORDER_CONSTANT, core::Scalar::all(0.0))
        .context("OpenCV: erode 失败")?;

    // RETR_EXTERNAL：只要黑块的外轮廓。黑块内部的亮斑（反光）不参与，
    // 与手写路线"一个黑块 = 一个连通域"的语义一致。
    let mut contours: Vector<Vector<Point>> = Vector::new();
    imgproc::find_contours(
        &proc,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
        Point::new(0, 0),
    )
    .context("OpenCV: findContours 失败")?;

    let mut out: Vec<CvBlock> = Vec::new();
    for c in contours.iter() {
        let area = imgproc::contour_area(&c, false).context("OpenCV: contourArea 失败")?;
        if area < min_area || area > max_area {
            continue;
        }
        let rect = imgproc::bounding_rect(&c).context("OpenCV: boundingRect 失败")?;
        let bw = rect.width as f64;
        let bh = rect.height as f64;
        if bw < 6.0 || bh < 6.0 {
            continue;
        }
        // 实心黑块在外接框里的填充率：透视下会从 ~1.0 掉到 0.6 左右
        if area / (bw * bh) < 0.45 {
            continue;
        }
        if (bw / bh).max(bh / bw) > 5.0 {
            continue;
        }
        // 注意：**不能**对原始像素轮廓调 `is_contour_convex`——黑块边界是 8 连通像素台阶，
        // 台阶本身就有局部凹陷，OpenCV 会一律判"不凸"（实测 0/54）。凸性只在
        // `approxPolyDP` 出来的 4 顶点上判（见下面的 `quad_is_convex`）。

        // 逐级放大 epsilon 逼近 4 顶点：棋盘方块的真实轮廓是 4 条边，
        // 亚像素/噪声会让它变成很多小边，DP 才对（不是 minAreaRect——透视下那不是矩形）。
        let perim = imgproc::arc_length(&c, true).context("OpenCV: arcLength 失败")?;
        if perim <= 0.0 {
            continue;
        }
        let mut four: Option<[Point; 4]> = None;
        let mut eps = perim * 0.01;
        while eps < perim * 0.30 {
            let mut approx = Vector::<Point>::new();
            imgproc::approx_poly_dp(&c, &mut approx, eps, true)
                .context("OpenCV: approxPolyDP 失败")?;
            match approx.len() {
                4 => {
                    four = Some([
                        approx.get(0)?,
                        approx.get(1)?,
                        approx.get(2)?,
                        approx.get(3)?,
                    ]);
                    break;
                }
                n if n < 4 => break,
                _ => {}
            }
            eps *= 1.6;
        }
        let Some(four) = four else { continue };

        // 亚像素角点：cornerSubPix 在原灰度图上把整数顶点拉到边缘的亚像素位置。
        //
        // 窗口按**格在图像里的最短边**自适应：倾斜/远距时格被透视压到十几像素，
        // 固定 11×11 会框进相邻格，梯度方向被邻格带偏（每个角点朝同一边偏一点点，
        // 重投影看不出来、姿态却能差 0.4°）。这里取最短边的 1/4，夹在 3~11（窗口 7~23px）。
        //
        // 用 `from_slice_mut` 让 Mat 直接**写回** `pts`：它产出的是借用原缓冲的可写视图，
        // 细化后的坐标不需要再读一遍 Mat（`from_slice` 是只读视图，不能当输出参数）。
        let mut pts: Vec<Point2f> = four
            .iter()
            .map(|p| Point2f::new(p.x as f32, p.y as f32))
            .collect();
        let mut quad0 = [[0.0f64; 2]; 4];
        for (k, q) in quad0.iter_mut().enumerate() {
            *q = [four[k].x as f64, four[k].y as f64];
        }
        let win = (quad_edge_min(&quad0) * 0.25).round().clamp(3.0, 11.0) as i32;
        let crit = TermCriteria::new(core::TermCriteria_EPS + core::TermCriteria_COUNT, 30, 0.01)
            .context("OpenCV: TermCriteria 构造失败")?;
        let mut corners = Mat::from_slice_mut(&mut pts).context("OpenCV: 角点 Mat 构造失败")?;
        // 细化失败不致命：退回 approxPolyDP 的整数顶点，几何照样可用
        let _ = imgproc::corner_sub_pix(&src, &mut corners, Size::new(win, win), Size::new(-1, -1), crit);

        let mut quad = [[0.0f64; 2]; 4];
        for (k, q) in quad.iter_mut().enumerate() {
            *q = [pts[k].x as f64, pts[k].y as f64];
        }

        // 几何校验：与手写路线同一套（凸性、边长、面积）
        if !quad_is_convex(&quad) {
            continue;
        }
        if quad_edge_min(&quad) < 3.0 {
            continue;
        }
        if quad_area(&quad) < 60.0 {
            continue;
        }
        let center = super::detect::diagonal_intersection(quad[0], quad[2], quad[1], quad[3]);
        out.push(CvBlock { quad, center });
    }
    // 离群剔除：板外孤立的暗块（桌面上的黑物 / 阴影 / 板边暗区）面积、填充率、凸性都合格，
    // 靠几何形状分不开，但**离其它黑块的距离**远大于网格间距。判据用"到第 3 近邻的距离"：
    // 板内块（含四角块）约 1~1.4 格，离群块通常 > 3 格。不做这一步的话，个别帧会多出
    // 1~2 个远处假块，让编号的整数跨度解到 20 格开外，整帧判 `span_exceed`。
    //
    // 这与 `detect.rs` 里"不要剔离群块"的禁令**不冲突**：那条针对的是手写路线在**编号之后**
    // 按最近邻剔块（会挪动编号原点）；这里是在**编号之前**按几何距离筛检测结果，
    // 此时还没有 `(i,j)` / 原点可言。两条路线各自的取舍见各自的注释。
    if out.len() >= 8 {
        let mut d3: Vec<f64> = Vec::with_capacity(out.len());
        for (i, a) in out.iter().enumerate() {
            let mut ds: Vec<f64> = out
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| (a.center[0] - b.center[0]).hypot(a.center[1] - b.center[1]))
                .collect();
            ds.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            d3.push(ds.get(2).copied().unwrap_or(f64::INFINITY));
        }
        let mut sorted = d3.clone();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        if med > 0.0 {
            out = out
                .into_iter()
                .zip(d3.iter())
                .filter(|(_, d)| **d <= med * 3.0)
                .map(|(b, _)| b)
                .collect();
        }
    }
    Ok(out)
}

/// 4 顶点是否凸（四个叉积同号）。顶点顺序由 `approxPolyDP` 给出的轮廓顺序保证。
fn quad_is_convex(q: &[[f64; 2]; 4]) -> bool {
    let mut sign = 0.0f64;
    for k in 0..4 {
        let a = q[k];
        let b = q[(k + 1) % 4];
        let c = q[(k + 2) % 4];
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cross.abs() < 1e-9 {
            return false;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return false;
        }
    }
    true
}

/// 四边形最短边（退化块 / 逼近跑偏的直接丢）。
fn quad_edge_min(q: &[[f64; 2]; 4]) -> f64 {    let mut m = f64::INFINITY;
    for k in 0..4 {
        let a = q[k];
        let b = q[(k + 1) % 4];
        m = m.min((a[0] - b[0]).hypot(a[1] - b[1]));
    }
    m
}

/// 鞋带公式面积（绝对值）。
fn quad_area(q: &[[f64; 2]; 4]) -> f64 {
    let mut s = 0.0;
    for k in 0..4 {
        let a = q[k];
        let b = q[(k + 1) % 4];
        s += a[0] * b[1] - b[0] * a[1];
    }
    (s * 0.5).abs()
}
