//! 2D 分析主图（三列：关节 / 平动 / 转动）。
//!
//! 画布 18000×8000，每列 6000 宽、4 行面板。单位都写在面板标题里
//! （`(mm)`、`(rad/s)`…），Y 轴不放文字标签，避免旋转 90° 的长文字与刻度重叠。
//!
//! 三列布局：
//! - 列 1 关节：角度 / 速度 / 加速度 / jerk（6 条线）
//! - 列 2 平动：位置 / 速度 / 加速度 / jerk（x,y,z 三条线，mm 系）
//! - 列 3 转动：姿态角（**相对起点的旋转向量**）/ 角速度 / 角加速度 / 角 jerk（rad 系）
//!
//! 位置与转动彻底分开（不用双 Y 轴混画），每列各自一个量纲，读数更直接。

use plotters::coord::Shift;
use plotters::prelude::*;

use super::cartesian::CartesianKinematics;
use super::metrics::quantile_y_range;
use super::plot_common::{font_name, save_png_rgb};
use super::types::{ArcProfile, Diagnostics, SegmentSpan};

/// 图例的统一规格（右上 / 半透明白底 / 细黑边 / 字号 62 / 边距 62）。
///
/// 单轴面板与双轴面板必须逐项相同，否则并排对照时两边的图例宽度不一样、绘图区被挤得不一样宽。
/// 用宏而不是函数：`configure_series_labels()` 的链式返回类型带着图表的泛型参数，
/// 写函数签名要比宏啰嗦得多。
macro_rules! style_legend {
    ($chart:expr, $font:expr) => {
        $chart
            .configure_series_labels()
            .position(SeriesLabelPosition::UpperRight)
            .background_style(&WHITE.mix(0.85))
            .border_style(&BLACK.mix(0.5))
            .label_font(($font, 62).into_font())
            .margin(62)
            .draw()?
    };
}

/// 画一个面板（法兰主图与工具空间图共用这一份实现）。
///
/// 面板画法：直接吃"时间轴 + 二维数组"，内部边扫边包络，不为每条线建全量
/// `Vec<Vec<(f64, f64)>>`：
/// - Y 轴分位数用**全量值**（读数口径不因先包络而变宽）；
/// - 画线用 [`envelope_cols`] 的 min/max 包络（保留尖峰）。
///
/// 两张图的差别只有两处，都通过参数表达：
/// - `title`：工具空间图在标题前加自己的空间标签，法兰主图用列标题原文；
/// - `overlay`：**叠加**在主曲线下面的底图（灰色细线）。法兰主图的关节角面板用它
///   叠出"未平滑的原始记录"，让实际记录到的运动与平滑后用于求导的运动能一眼对比；
///   工具空间图没有这条底图，直接传 `None`。
///
/// 其余规格（字号、边距、Y 轴分位数、包络桶数、图例位置）两张图必须逐项相同，
/// 否则并排对照时同一段运动会显得"一边高一边低"。
pub(crate) fn render_panel<const N: usize>(
    area: &DrawingArea<BitMapBackend<'_>, Shift>,
    t: &[f64],
    data: &[[f64; N]],
    names: &[&str],
    title: &str,
    colors: &[&RGBColor],
    is_last: bool,
    overlay: Option<&[[f64; N]]>,
    // 段起始时刻（s）：每个都在面板里画一条淡灰竖线；空切片 = 不画。
    // 用"段起点"而不是"段起止"两套线，避免 wait 区间两侧各一条线把图切得太碎。
    seg_starts: &[f64],
) -> anyhow::Result<()> {
    use super::filters::envelope_cols;

    // Y 轴 p0.5~p99.5，避免个别尖峰把量程拉爆
    let mut vals: Vec<f64> = Vec::with_capacity(data.len() * N);
    for row in data {
        vals.extend(row.iter().copied());
    }
    let (y_min, y_max) = quantile_y_range(&mut vals);

    let font = font_name();

    let t0 = t.first().copied().unwrap_or(0.0);
    let t1 = t.last().copied().unwrap_or(1.0);
    let mut chart = ChartBuilder::on(area)
        .caption(title, (font, 150).into_font().style(FontStyle::Bold))
        .margin(150)
        .x_label_area_size(225)
        .y_label_area_size(170)
        .build_cartesian_2d(t0..t1, y_min..y_max)?;
    chart
        .configure_mesh()
        .light_line_style(RGBColor(240, 240, 240).stroke_width(3))
        // "时间 (s)" 只在每列最下面的面板标，避免与下一面板标题重叠
        .x_desc(if is_last { "时间 (s)" } else { "" })
        // Y 轴不加标签（单位已写在标题里）
        .y_desc("")
        .axis_desc_style((font, 125).into_font())
        .label_style((font, 100).into_font())
        .draw()?;
    // 先铺段边界竖线（最底层，曲线压在上面）：只看"哪几段"用，颜色要淡
    if !seg_starts.is_empty() {
        let seg_line = RGBColor(206, 206, 206).stroke_width(2);
        chart.draw_series(
            seg_starts
                .iter()
                .filter(|&&x| x > t0 && x < t1)
                .map(|&x| PathElement::new(vec![(x, y_min), (x, y_max)], seg_line.clone())),
        )?;
    }
    // 先铺灰色底图（未平滑记录），再画彩色主曲线。
    if let Some(raw) = overlay {
        let gray = RGBColor(178, 178, 178);
        for k in 0..N {
            let points = envelope_cols(t, raw, k, 4000);
            let series = chart.draw_series(LineSeries::new(points, gray.stroke_width(2)))?;
            // 图例只给第一根灰线，否则 6 个关节会各留一个空图例项
            if k == 0 {
                series.label("灰线=原始记录").legend(move |(x, y)| {
                    PathElement::new(vec![(x - 30, y), (x + 30, y)], gray.stroke_width(4))
                });
            }
        }
    }
    for k in 0..N {
        let color = colors.get(k).copied().unwrap_or(&BLACK);
        let points = envelope_cols(t, data, k, 4000);
        chart
            .draw_series(LineSeries::new(points, color.stroke_width(3)))?
            .label(names[k])
            .legend(move |(x, y)| {
                PathElement::new(vec![(x - 30, y), (x + 30, y)], color.stroke_width(6))
            });
    }
    style_legend!(chart, font);
    Ok(())
}


/// 画一个"双 Y 轴、多线"面板：左轴一组线（同一量纲）、右轴另一组线。
///
/// 每组是 `(数据, 图例名, 颜色)` 的切片。用途：
/// - 法兰主图列 1：左轴关节弧长（rad，红）、右轴笛卡尔弧长（mm，绿）；
/// - 混合列 1 的速度/加速度/jerk 行：左轴"模 + 分量"（mm/s 系），右轴"模 + 分量"（rad/s 系）。
///
/// 为什么必须双轴：同一行里平动是 mm 系、转动是 rad 系，共用一根轴会让 rad 曲线贴地。
/// 组内多条线同量纲、可以直接比大小（例如 `|v|` 与它的径向/切向分解）。
///
/// 其余规格（字号、边距、包络桶数、图例位置）与 [`render_panel`] 逐项相同。
pub(crate) fn render_panel_dual(
    area: &DrawingArea<BitMapBackend<'_>, Shift>,
    t: &[f64],
    // 左轴线组：(数据, 图例名, 颜色)
    left: &[(&[f64], &str, &RGBColor)],
    // 右轴线组
    right: &[(&[f64], &str, &RGBColor)],
    title: &str,
    is_last: bool,
    // 段起始时刻（s）：与单轴面板同样的淡灰竖线
    seg_starts: &[f64],
) -> anyhow::Result<()> {
    use super::filters::envelope_cols;

    if left.is_empty() && right.is_empty() {
        anyhow::bail!("双轴面板没有数据：{}", title);
    }
    for (data, _, _) in left.iter().chain(right.iter()) {
        if data.len() != t.len() {
            anyhow::bail!(
                "双轴面板数据长度不一致（「{}」）：时间轴 {} 点，序列 {} 点",
                title,
                t.len(),
                data.len()
            );
        }
    }
    // 两组各自合并所有线的值取 p0.5~p99.5（组内同量纲，可以合在一起定范围）
    let mut left_vals: Vec<f64> = Vec::new();
    for (data, _, _) in left {
        left_vals.extend(data.iter().copied());
    }
    let mut right_vals: Vec<f64> = Vec::new();
    for (data, _, _) in right {
        right_vals.extend(data.iter().copied());
    }
    let (left_min, left_max) = quantile_y_range(&mut left_vals);
    let (right_min, right_max) = quantile_y_range(&mut right_vals);

    let font = font_name();
    let t0 = t.first().copied().unwrap_or(0.0);
    let t1 = t.last().copied().unwrap_or(1.0);
    let mut chart = ChartBuilder::on(area)
        .caption(title, (font, 150).into_font().style(FontStyle::Bold))
        .margin(150)
        .x_label_area_size(225)
        .y_label_area_size(170)
        // 右轴刻度区（副轴用）
        .right_y_label_area_size(170)
        .build_cartesian_2d(t0..t1, left_min..left_max)?
        .set_secondary_coord(t0..t1, right_min..right_max);
    // 主轴：左侧 Y 轴 + 网格线
    chart
        .configure_mesh()
        .light_line_style(RGBColor(240, 240, 240).stroke_width(3))
        .y_desc("")
        .axis_desc_style((font, 125).into_font())
        .label_style((font, 100).into_font())
        .draw()?;
    // 副轴：底部时间轴 + 右侧 Y 轴（网格线仍只由主轴画一份）
    chart
        .configure_secondary_axes()
        .x_desc(if is_last { "时间 (s)" } else { "" })
        .y_desc("")
        .axis_desc_style((font, 125).into_font())
        .label_style((font, 100).into_font())
        .draw()?;
    // 段边界竖线（最底层）。y 取左轴范围即可，竖线只表"位置"
    if !seg_starts.is_empty() {
        let seg_line = RGBColor(206, 206, 206).stroke_width(2);
        chart.draw_series(
            seg_starts
                .iter()
                .filter(|&&x| x > t0 && x < t1)
                .map(|&x| PathElement::new(vec![(x, left_min), (x, left_max)], seg_line.clone())),
        )?;
    }
    // 左轴线（主轴）
    for (data, name, color) in left {
        let rows: Vec<[f64; 1]> = data.iter().map(|v| [*v]).collect();
        chart
            .draw_series(LineSeries::new(
                envelope_cols(t, &rows, 0, 4000),
                color.stroke_width(3),
            ))?
            .label(*name)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x - 30, y), (x + 30, y)], color.stroke_width(6))
            });
    }
    // 右轴线（副轴）
    for (data, name, color) in right {
        let rows: Vec<[f64; 1]> = data.iter().map(|v| [*v]).collect();
        chart
            .draw_secondary_series(LineSeries::new(
                envelope_cols(t, &rows, 0, 4000),
                color.stroke_width(3),
            ))?
            .label(*name)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x - 30, y), (x + 30, y)], color.stroke_width(6))
            });
    }
    style_legend!(chart, font);
    Ok(())
}


pub(crate) fn render_segment_bands(
    area: &DrawingArea<BitMapBackend<'_>, Shift>,
    t0: f64,
    t1: f64,
    segments: &[SegmentSpan],
    with_label: bool,
    // 右侧留白：单轴面板 150、双轴面板 320（多出来的 170 是右轴刻度区）
    right_margin: u32,
) -> anyhow::Result<()> {
    let font = font_name();
    // `titled` 直接把标题画在 area 上，返回"标题下方余下区域"。
    // 三列都写标题（只差"数字=段号"这一句），这样三条带子的起点高度一致。
    let band = area.titled(
        if with_label {
            "段时序（青=运动 duration / 黄=wait，数字=段号）"
        } else {
            "段时序（青=运动 duration / 黄=wait）"
        },
        (font, 100).into_font(),
    )?;
    let mut chart = ChartBuilder::on(&band)
        .margin_top(2)
        .margin_bottom(2)
        .margin_left(320)
        .margin_right(right_margin)
        .build_cartesian_2d(t0..t1, 0.0..1.0)?;
    // 段号标签密度：每 ~120px 最多一个（标签宽约 40px，留 3 倍间隙才不重叠），
    // 4 段时每段都标、153 段时约每 4 段一个；首段与末段强制标。
    let (band_px, _) = band.dim_in_pixel();
    let plot_px = band_px.saturating_sub(320 + right_margin).max(1);
    let label_step = ((segments.len() as f64 * 120.0 / plot_px as f64).ceil() as usize).max(1);
    // 底板：让人一眼看出"这一段有运动"与"这一段在等"
    chart.draw_series(std::iter::once(Rectangle::new(
        [(t0, 0.10), (t1, 0.68)],
        RGBColor(248, 248, 248).filled(),
    )))?;
    for seg in segments {
        let (s, e) = seg.move_span;
        if e > t0 && s < t1 {
            chart.draw_series(std::iter::once(Rectangle::new(
                [(s.max(t0), 0.14), (e.min(t1), 0.64)],
                RGBColor(150, 210, 210).filled(),
            )))?;
        }
        if let Some((ws, we)) = seg.wait_span {
            if we > t0 && ws < t1 {
                chart.draw_series(std::iter::once(Rectangle::new(
                    [(ws.max(t0), 0.30), (we.min(t1), 0.48)],
                    RGBColor(240, 205, 120).filled(),
                )))?;
            }
        }
    }
    if with_label && !segments.is_empty() {
        // 段号 1-based（与终端"段 N"、与第 1 段=1 的读法一致）
        let n_seg = segments.len();
        chart.draw_series(
            segments
                .iter()
                .enumerate()
                .filter(|(i, _)| *i == 0 || *i + 1 == n_seg || i % label_step == 0)
                .map(|(_, seg)| {
                    let (s, e) = seg.move_span;
                    let mid = ((s + e) / 2.0).clamp(t0, t1);
                    Text::new(
                        format!("{}", seg.num + 1),
                        (mid, 0.82),
                        (font, 62).into_font().color(&BLACK),
                    )
                }),
        )?;
    }
    Ok(())
}


/// 一列的绘制上下文（数据都放在这里，避免每个列函数都传十几个参数）。
struct PlotCtx<'a> {
    t: &'a [f64],
    pos: &'a [[f64; 6]],
    pos_raw: &'a [[f64; 6]],
    vel: &'a [[f64; 6]],
    acc: &'a [[f64; 6]],
    jerk: &'a [[f64; 6]],
    arc: &'a ArcProfile,
    cart: &'a CartesianKinematics,
    diag: &'a Diagnostics,
    seg_starts: &'a [f64],
    tool_label: &'a str,
    r: std::ops::Range<usize>,
}

/// 数据列的序号与图名/文件名标签：0 弧长、1 关节、2 合成、3 平动、4 转动、5 诊断。
const DATA_COL_TAGS: [&str; 6] = ["arc", "joint", "blend", "lin", "rot", "diag"];

/// 画一列 4 幅（按列号分发）。
fn draw_column(
    idx: usize,
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    match idx {
        0 => draw_arc_column(areas, ctx),
        1 => draw_joint_column(areas, ctx),
        2 => draw_blend_column(areas, ctx),
        3 => draw_lin_column(areas, ctx),
        4 => draw_rot_column(areas, ctx),
        5 => draw_diag_column(areas, ctx),
        _ => anyhow::bail!("未知数据列 {idx}"),
    }
}

/// 列 1：关节空间弧长（红，rad）↔ 笛卡尔空间弧长（绿，mm），双 Y 轴。
fn draw_arc_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let c_red = RGBColor(200, 40, 40);
    let c_green = RGBColor(0, 150, 60);
    let take = |v: &[[f64; 1]]| -> Vec<f64> { v.iter().map(|x| x[0]).collect() };
    let r = ctx.r.clone();
    let rows = [
        (
            take(&ctx.arc.s[r.clone()]),
            take(&ctx.arc.cart_s[r.clone()]),
            "关节弧长 (rad) / 笛卡尔弧长 (mm)",
            "关节弧长",
            "笛卡尔弧长",
        ),
        (
            take(&ctx.arc.vel[r.clone()]),
            take(&ctx.arc.cart_vel[r.clone()]),
            "弧长速度 (rad/s) / 末端速度 (mm/s)",
            "关节弧长速度",
            "末端速度",
        ),
        (
            take(&ctx.arc.acc[r.clone()]),
            take(&ctx.arc.cart_acc[r.clone()]),
            "弧长加速度 (rad/s^2) / 末端切向加速度 (mm/s^2)",
            "关节弧长加速度",
            "末端切向加速度",
        ),
        (
            take(&ctx.arc.jerk[r.clone()]),
            take(&ctx.arc.cart_jerk[r.clone()]),
            "弧长加加速度 (rad/s^3) / 末端切向加加速度 (mm/s^3)",
            "关节弧长加加速度",
            "末端切向加加速度",
        ),
    ];
    for (i, (js, cs, title, jn, cn)) in rows.iter().enumerate() {
        render_panel_dual(
            &areas[i],
            ctx.t,
            &[(&js[..], jn, &c_red)],
            &[(&cs[..], cn, &c_green)],
            title,
            i == 3,
            ctx.seg_starts,
        )?;
    }
    Ok(())
}

/// 列 2：六关节角/速度/加速度/jerk（第一幅叠未平滑灰线）。
fn draw_joint_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let names = ["关节 1", "关节 2", "关节 3", "关节 4", "关节 5", "关节 6"];
    let colors = [&RED, &GREEN, &BLUE, &MAGENTA, &CYAN, &BLACK];
    let sets: [&[[f64; 6]]; 4] = [ctx.pos, ctx.vel, ctx.acc, ctx.jerk];
    let titles = [
        "关节角度 (rad)",
        "关节速度 (rad/s)",
        "关节加速度 (rad/s^2)",
        "关节加加速度 (rad/s^3)",
    ];
    for i in 0..4 {
        render_panel::<6>(
            &areas[i],
            ctx.t,
            sets[i],
            &names,
            titles[i],
            &colors,
            i == 3,
            if i == 0 { Some(ctx.pos_raw) } else { None },
            ctx.seg_starts,
        )?;
    }
    Ok(())
}

/// 列 3：工具合成——距离/合成角 + 速度/加速度/jerk 的**模 vs 投影**（双 Y 轴）。
fn draw_blend_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let norm3 = |v: &[[f64; 3]]| -> Vec<f64> {
        v.iter()
            .map(|a| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt())
            .collect()
    };
    let r = ctx.r.clone();
    let cart = ctx.cart;
    let lin_v = &cart.lin_vel[r.clone()];
    let lin_a = &cart.lin_acc[r.clone()];
    let lin_j = &cart.lin_jerk[r.clone()];
    let ang_v = &cart.ang_vel[r.clone()];
    let ang_a = &cart.ang_acc[r.clone()];
    let ang_j = &cart.ang_jerk[r.clone()];
    let mod_v = norm3(lin_v);
    let mod_a = norm3(lin_a);
    let mod_j = norm3(lin_j);
    let mod_w = norm3(ang_v);
    let mod_al = norm3(ang_a);
    let mod_wj = norm3(ang_j);
    let dist = &cart.dist_mm[r.clone()];
    let dr = &cart.dist_vel[r.clone()];
    let ddr = &cart.dist_acc[r.clone()];
    let dddr = &cart.dist_jerk[r.clone()];
    let theta = &cart.rot_abs_rad[r.clone()];
    let dth = &cart.rot_abs_vel[r.clone()];
    let ddth = &cart.rot_abs_acc[r.clone()];
    let dddth = &cart.rot_abs_jerk[r.clone()];

    let c_red = RGBColor(200, 40, 40);
    let c_blue = RGBColor(40, 60, 200);
    let c_orange = RGBColor(230, 120, 0);
    let c_cyan = RGBColor(0, 150, 160);
    let prefix = ctx.tool_label;

    // 行 1：距离 / 合成姿态角
    render_panel_dual(
        &areas[0],
        ctx.t,
        &[(dist, "到原点距离", &c_red)],
        &[(theta, "绝对姿态角合成", &c_blue)],
        &format!("{prefix} 到原点距离 (mm) + 绝对姿态角合成 (rad)"),
        false,
        ctx.seg_starts,
    )?;
    // 行 2：速度 —— 左轴 |v| / dr/dt，右轴 |ω| / dθ/dt
    render_panel_dual(
        &areas[1],
        ctx.t,
        &[(&mod_v[..], "速度模", &c_orange), (dr, "径向速度", &c_red)],
        &[(&mod_w[..], "角速度模", &c_cyan), (dth, "轴向角速度", &c_blue)],
        &format!("{prefix} 速度模/到原点径向 (mm/s) + 角速度模/轴向 (rad/s)"),
        false,
        ctx.seg_starts,
    )?;
    // 行 3：加速度
    render_panel_dual(
        &areas[2],
        ctx.t,
        &[(&mod_a[..], "加速度模", &c_orange), (ddr, "径向加速度", &c_red)],
        &[(&mod_al[..], "角加速度模", &c_cyan), (ddth, "轴向角加速度", &c_blue)],
        &format!("{prefix} 加速度模/到原点径向 (mm/s^2) + 角加速度 (rad/s^2)"),
        false,
        ctx.seg_starts,
    )?;
    // 行 4：jerk
    render_panel_dual(
        &areas[3],
        ctx.t,
        &[(&mod_j[..], "加加速度模", &c_orange), (dddr, "径向加加速度", &c_red)],
        &[(&mod_wj[..], "角加加速度模", &c_cyan), (dddth, "轴向角加加速度", &c_blue)],
        &format!("{prefix} 加加速度模/到原点径向 (mm/s^3) + 角加加速度 (rad/s^3)"),
        true,
        ctx.seg_starts,
    )?;
    Ok(())
}

/// 列 4：工具平动 x/y/z。
fn draw_lin_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let names = ["x", "y", "z"];
    let colors = [&RED, &GREEN, &BLUE];
    let r = ctx.r.clone();
    let cart = ctx.cart;
    let sets: [&[[f64; 3]]; 4] = [
        &cart.pos_mm[r.clone()],
        &cart.lin_vel[r.clone()],
        &cart.lin_acc[r.clone()],
        &cart.lin_jerk[r.clone()],
    ];
    let titles = [
        "平动位置 (mm)",
        "平动速度 (mm/s)",
        "平动加速度 (mm/s^2)",
        "平动加加速度 (mm/s^3)",
    ];
    for i in 0..4 {
        render_panel::<3>(
            &areas[i],
            ctx.t,
            sets[i],
            &names,
            &format!("{} {}", ctx.tool_label, titles[i]),
            &colors,
            i == 3,
            None,
            ctx.seg_starts,
        )?;
    }
    Ok(())
}

/// 列 5：工具转动（绝对 RPY / ω / α / jerk）。
fn draw_rot_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let names = ["x", "y", "z"];
    let euler = ["roll", "pitch", "yaw"];
    let colors = [
        &RGBColor(200, 60, 120),
        &RGBColor(120, 100, 0),
        &RGBColor(0, 140, 140),
    ];
    let r = ctx.r.clone();
    let cart = ctx.cart;
    let sets: [&[[f64; 3]]; 4] = [
        &cart.rot_euler_abs[r.clone()],
        &cart.ang_vel[r.clone()],
        &cart.ang_acc[r.clone()],
        &cart.ang_jerk[r.clone()],
    ];
    let titles = [
        "绝对姿态角 RPY (rad)",
        "角速度 (rad/s)",
        "角加速度 (rad/s^2)",
        "角加加速度 (rad/s^3)",
    ];
    for i in 0..4 {
        render_panel::<3>(
            &areas[i],
            ctx.t,
            sets[i],
            if i == 0 { &euler } else { &names },
            &format!("{} {}", ctx.tool_label, titles[i]),
            &colors,
            i == 3,
            None,
            ctx.seg_starts,
        )?;
    }
    Ok(())
}

/// 列 6：运动学诊断——可操作度/条件数、关节速度利用率、跟踪误差（第 4 幅留空）。
fn draw_diag_column(
    areas: &[DrawingArea<BitMapBackend<'_>, Shift>],
    ctx: &PlotCtx<'_>,
) -> anyhow::Result<()> {
    let r = ctx.r.clone();
    let d = ctx.diag;
    let c_orange = RGBColor(230, 120, 0);
    let c_blue = RGBColor(40, 60, 200);
    // 行 1：可操作度（左轴，混合量纲 mm³）/ 条件数（右轴，无量纲）
    let manip: Vec<f64> = d.manipulability[r.clone()].iter().map(|v| v[0]).collect();
    let cond: Vec<f64> = d.cond[r.clone()].iter().map(|v| v[0]).collect();
    render_panel_dual(
        &areas[0],
        ctx.t,
        &[(&manip[..], "可操作度", &c_orange)],
        &[(&cond[..], "条件数", &c_blue)],
        "可操作度 (m^3) / 条件数（无量纲）",
        false,
        ctx.seg_starts,
    )?;
    // 行 2：**限位归一化**（方案 C）的可操作度/条件数——完全无量纲
    let nmanip: Vec<f64> = d.norm_manip[r.clone()].iter().map(|v| v[0]).collect();
    let ncond: Vec<f64> = d.norm_cond[r.clone()].iter().map(|v| v[0]).collect();
    render_panel_dual(
        &areas[1],
        ctx.t,
        &[(&nmanip[..], "归一化可操作度", &c_orange)],
        &[(&ncond[..], "归一化条件数", &c_blue)],
        "归一化可操作度（无量纲，1=最灵巧）/ 归一化条件数",
        false,
        ctx.seg_starts,
    )?;
    // 行 3：关节速度利用率（6 条 0~1 + 100% 参考线）
    let util_names = ["关节 1", "关节 2", "关节 3", "关节 4", "关节 5", "关节 6", "100%"];
    let util_colors = [
        &RED,
        &GREEN,
        &BLUE,
        &MAGENTA,
        &CYAN,
        &BLACK,
        &RGBColor(210, 40, 40),
    ];
    render_panel::<7>(
        &areas[2],
        ctx.t,
        &d.vel_util[r.clone()],
        &util_names,
        "关节速度利用率 |q̇|/v_max（1.0 = 上限）",
        &util_colors,
        false,
        None,
        ctx.seg_starts,
    )?;
    // 行 4：跟踪误差（|q_cmd − q|；轨迹文件没有指令 → 全 0）
    let err_names = ["关节 1", "关节 2", "关节 3", "关节 4", "关节 5", "关节 6"];
    let err_colors = [&RED, &GREEN, &BLUE, &MAGENTA, &CYAN, &BLACK];
    render_panel::<6>(
        &areas[3],
        ctx.t,
        &d.track_err[r.clone()],
        &err_names,
        "跟踪误差 |q_cmd − q| (rad)",
        &err_colors,
        true,
        None,
        ctx.seg_starts,
    )?;
    Ok(())
}

/// 拼分列文件名：`xxx.png` + 序号 + 标签 → `xxx_2_arc.png`。
fn split_file_name(base: &str, idx: usize, tag: &str) -> String {
    match base.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}_{}_{}.{}", idx + 1, tag, ext),
        None => format!("{base}_{}_{}.png", idx + 1, tag),
    }
}

/// 画一次分析的**总图**（或按列拆开的 7 张图）。
///
/// `fuse_all = true`：一张 42000×8000 大图，7 列 = 1 列 3D 四视图 + 6 个数据列；
/// `fuse_all = false`：7 张独立的图（`xxx_1_3d.png` + `xxx_2_arc.png` …），逐列看更清楚。
/// 有规划段时每列顶部都有段时序带、面板叠段边界竖线。
pub(crate) fn draw_all_plots(
    t_vec: &[f64],
    pos: &[[f64; 6]],
    pos_raw: &[[f64; 6]],
    vel: &[[f64; 6]],
    acc: &[[f64; 6]],
    jerk: &[[f64; 6]],
    arc: &ArcProfile,
    cart: &CartesianKinematics,
    diag: &Diagnostics,
    segments: &[SegmentSpan],
    ref_positions: Option<&[[f64; 3]]>,
    caption: &str,
    range: &std::ops::Range<usize>,
    tool_label: &str,
    fuse_all: bool,
    filename: &str,
) -> anyhow::Result<()> {
    const COL_W: u32 = 6000;
    const PH: u32 = 8000;
    const BAND_H: u32 = 460;
    let t_begin = std::time::Instant::now();
    let timing = crate::config::config().analysis.png_timing;
    if t_vec.is_empty() {
        anyhow::bail!("绘图数据为空");
    }
    let seg_starts: Vec<f64> = segments.iter().map(|s| s.move_span.0).collect();
    let t0 = t_vec.first().copied().unwrap_or(0.0);
    let t1 = t_vec.last().copied().unwrap_or(1.0);
    let band_h = if segments.is_empty() { 1 } else { BAND_H };
    let ctx = PlotCtx {
        t: t_vec,
        pos,
        pos_raw,
        vel,
        acc,
        jerk,
        arc,
        cart,
        diag,
        seg_starts: &seg_starts,
        tool_label,
        r: range.clone(),
    };

    if fuse_all {
        // ---------------- 合成一张：3D + 6 个数据列 = 7 × COL_W = 42000×8000 ----------------
        const PW: u32 = 7 * COL_W;
        let mut buf = vec![0u8; PW as usize * PH as usize * 3];
        {
            let root = plotters::backend::BitMapBackend::with_buffer(&mut buf, (PW, PH))
                .into_drawing_area();
            root.fill(&WHITE)?;
            let (row_band, row_body) = root.split_vertically(band_h);
            let bands = row_band.split_evenly((1, 7));
            let cols = row_body.split_evenly((1, 7));
            if !segments.is_empty() {
                // 列 1（弧长）与列 3（合成）是双轴，右边距 320，其余 150
                for (i, band) in bands.iter().enumerate() {
                    if i == 0 {
                        continue; // 3D 列没有时间轴，不画段带
                    }
                    let right = if i == 1 || i == 3 { 320 } else { 150 };
                    render_segment_bands(band, t0, t1, segments, i == 1, right)?;
                }
            }
            // 列 0：3D 四视图
            crate::analysis::plot3d::render_trajectory_3d_views(
                &cols[0],
                cart,
                t_vec,
                range,
                ref_positions,
                caption,
                segments,
            )?;
            // 列 1..6：6 个数据列
            for i in 0..6 {
                let areas = cols[i + 1].split_evenly((4, 1));
                draw_column(i, &areas, &ctx)?;
            }
            root.present()?;
        }
        save_png_rgb(&buf, PW, PH, filename)?;
        if timing {
            eprintln!(
                "[plot] 总图 7 列（3D + 6）绘制+编码 {:.2}s → {}",
                t_begin.elapsed().as_secs_f64(),
                filename
            );
        }
    } else {
        // ---------------- 拆成 7 张：1 张 3D + 6 张数据列 ----------------
        let f3d = split_file_name(filename, 0, "3d");
        crate::analysis::plot3d::draw_trajectory_3d(
            cart,
            t_vec,
            range,
            ref_positions,
            caption,
            segments,
            &f3d,
        )?;
        println!("  分列 1/7 3D 四视图: {f3d}");
        for i in 0..6 {
            let mut buf = vec![0u8; COL_W as usize * PH as usize * 3];
            {
                let root = plotters::backend::BitMapBackend::with_buffer(&mut buf, (COL_W, PH))
                    .into_drawing_area();
                root.fill(&WHITE)?;
                let (band, body) = root.split_vertically(band_h);
                let areas = body.split_evenly((4, 1));
                if !segments.is_empty() {
                    let right = if i == 0 || i == 2 { 320 } else { 150 };
                    render_segment_bands(&band, t0, t1, segments, true, right)?;
                }
                draw_column(i, &areas, &ctx)?;
                root.present()?;
            }
            let f = split_file_name(filename, i + 1, DATA_COL_TAGS[i]);
            save_png_rgb(&buf, COL_W, PH, &f)?;
            println!("  分列 {}/7 {}: {}", i + 2, DATA_COL_TAGS[i], f);
        }
        if timing {
            eprintln!(
                "[plot] 分列 7 张 绘制+编码 {:.2}s",
                t_begin.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
