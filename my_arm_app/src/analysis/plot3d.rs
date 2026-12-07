//! 末端 3D 轨迹图（实机轨迹 + 理论轨迹虚线 + 姿态轴）。
//!
//! 画布 8000×8000，拆成**四个正交视图**（四象限，各块 4000×4000）：
//! - 左上：YX 投影（Z 朝上、Y 朝右）
//! - 左下：XY 投影（X 朝下、Y 朝右）
//! - 右上：XZ 投影（Z 朝上、X 朝右）
//! - 右下：(1,1,1) 方向看向原点的等轴测投影
//! 每个子视图独立按自己的包围盒做等比例适配。坐标轴用**投影后的实际尺寸（mm）**：
//! 轴刻度与轴描述都按 mm 显示，等比例由"按绘图区宽高比拉伸范围"保证。
//! 显示元素（**橙/青交替=按段着色的实机轨迹**、品红虚线=理论、绿圈起点/红圈终点、
//! 红绿蓝细轴=姿态方向、caption）与单视图版本一致。

use nalgebra as na;
use plotters::coord::Shift;
use plotters::prelude::*;

use super::cartesian::CartesianKinematics;
use super::plot_common::{font_name, save_png_rgb};
use super::types::SegmentSpan;

/// 3D 轨迹相机：给定 yaw/pitch/scale/offset，把世界坐标（mm）投到**投影平面坐标**。
///
/// **重要**：全部按 **mm** 计算：`pos_mm` 是毫米，所以 `scale` 的单位是 px/mm、
/// 姿态轴长用 `AXIS_LEN_MM`。若按 m 写（scale=3000 px/m、轴长 0.03 m），
/// 直接套到 mm 数据上会让整张图只剩 2.6mm 视野、姿态轴短到看不见。
///
/// 本图固定 `scale = 1.0, offset = (0, 0)`，即 `project`
/// 直接返回**投影平面的毫米坐标**（x/y 两轴以 mm 为单位交给 plotters）；
/// `scale`/`offset` 两个字段保留，留给以后需要"手动缩放/平移"的场合。
pub(crate) struct Camera3D {
    pub(crate) yaw: f64,
    pub(crate) pitch: f64,
    pub(crate) scale: f64,
    pub(crate) offset: (f64, f64),
}

impl Camera3D {
    /// 先绕 Z（yaw）再绕 X（pitch），最后正交投影到画布。
    /// 返回的 y 已按"画布 y 轴向下"处理过，但这里让**数学 y 向上**（plotters 的常规方向），
    /// 因此物理 z 越大在图里越靠上。
    pub(crate) fn project(&self, p: [f64; 3]) -> (f64, f64) {
        let (syaw, cyaw) = (self.yaw.sin(), self.yaw.cos());
        let (spit, cpit) = (self.pitch.sin(), self.pitch.cos());
        let x1 = p[0] * cyaw - p[1] * syaw;
        let y1 = p[0] * syaw + p[1] * cyaw;
        let z1 = p[2];
        let screen_x = x1;
        let screen_y = y1 * spit + z1 * cpit;
        (
            self.offset.0 + screen_x * self.scale,
            self.offset.1 + screen_y * self.scale,
        )
    }
}

/// 把一条已投影的折线切成"实线段 / 空白段"，供 plotters 逐段画虚线。
///
/// 为什么自己切：`LineSeries` 只画实线，而这张图的线宽（5~7px）相对画布（8000px）
/// 并不细；如果理论轨迹也是一条实线，一旦它和实机轨迹接近就会把后者整段盖住。
/// 虚线化的好处：重合处呈"黑实线 + 品红短划"交替，分离处两条线各自可见。
/// 虚线段长度按**图坐标**计算（图坐标是 mm，调用方传入已换算好的
/// `dash`/`gap`，屏幕上的虚实比例仍与缩放无关）。
pub(crate) fn dashed_segments(points: &[(f64, f64)], dash: f64, gap: f64) -> Vec<Vec<(f64, f64)>> {
    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    if points.len() < 2 || dash <= 0.0 || gap <= 0.0 {
        return segments;
    }
    let mut current: Vec<(f64, f64)> = vec![points[0]];
    let mut drawing = true;
    let mut remain = dash;
    for pair in points.windows(2) {
        let mut from = pair[0];
        let to = pair[1];
        let mut seg_len = ((to.0 - from.0).powi(2) + (to.1 - from.1).powi(2)).sqrt();
        if seg_len <= f64::EPSILON {
            continue;
        }
        while seg_len > 1e-9 {
            let take = seg_len.min(remain);
            let ratio = take / seg_len;
            let next = (
                from.0 + (to.0 - from.0) * ratio,
                from.1 + (to.1 - from.1) * ratio,
            );
            from = next;
            seg_len -= take;
            remain -= take;
            if drawing {
                current.push(next);
            }
            if remain <= 1e-9 {
                if drawing && current.len() >= 2 {
                    segments.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
                drawing = !drawing;
                if drawing {
                    current.push(next);
                }
                remain = if drawing { dash } else { gap };
            }
        }
    }
    if drawing && current.len() >= 2 {
        segments.push(current);
    }
    segments
}

/// 单个正交视图的相机参数与轴说明。
struct ViewSpec {
    /// 子图标题前缀（含视角说明）
    title: &'static str,
    cam: Camera3D,
    /// 横/纵轴描述（都是"投影后的毫米坐标"）
    x_desc: &'static str,
    y_desc: &'static str,
    /// 纵轴刻度是否取反显示（XY 视图的纵轴是 −X，取反后刻度显示为正 X，向下增大）
    flip_y: bool,
}

/// 3D 轨迹图（末端轨迹 + 姿态轴 + 可选的理论轨迹），画布固定 8000×8000，四象限四视图。
///
/// `cart` 可以是**法兰**或**工具**空间的笛卡尔量，`caption` 由调用方给，
/// 这样同一张图既能画"法兰轨迹"也能画"工具轨迹 + 理论轨迹叠加"（分析端现在用后者）。
///
/// # 怎么看这张图
/// - **四个子图分别是四个正交投影**，同一段轨迹从四个方向看：
///   - 左上 **YX**：Z 朝上、Y 朝右（沿 −X 看过去的正视图）
///   - 左下 **XY**：X 朝下、Y 朝右（从 +Z 俯视，世界 X 朝屏幕下方）
///   - 右上 **XZ**：Z 朝上、X 朝右（沿 −Y 看过去的正视图）
///   - 右下 **(1,1,1) 等轴测**：从 +X+Y+Z 象限看向原点，三轴等角；屏幕上 Y 偏右、X 偏左
///     （即 X 朝左下、Y 朝右下、Z 朝上，与常见三维软件一致）
/// - **橙 / 青交替**的粗实线：**实机轨迹**，按规划段交替换色（相邻段一眼分开；
///   没有段信息时退回黑色单线）
/// - **品红虚线**：**理论（参考）轨迹**的位置，不含姿态；来源是 `--ref <轨迹文件>`，
///   或同目录自动找到的 `output_traj.json`（`--no-ref` 可关闭）。
/// - 细短轴（红=X 绿=Y 蓝=Z）：实机轨迹上的姿态轴，每根长 10mm，只表示**方向**
///   （线宽 3px 比轨迹细，避免和橙/青轨迹混在一起）
/// - 绿圈=起点，红圈=终点
///
/// # 怎么调观察视角（手动改这里即可）
/// 每个视图就是一个 `Camera3D { yaw, pitch, .. }`（单位弧度）：
/// - **yaw**：绕世界 Z 轴转（左右环绕）。`0.0` = 正对 XZ 平面；`−π/2` = 正对 YZ 平面。
/// - **pitch**：俯仰角。`0.0` = 水平侧视；`π/2` = 纯俯视（只看 XY）；
///   等轴测视图用 `+atan(1/√2) ≈ +0.6155`（配合 yaw = −3π/4），视线正好沿 (1,1,1)。
/// - `scale`/`offset` 由代码按包围盒自动算，一般不用手动改。
/// - 想把"姿态轴"换成更短/更长：改 `AXIS_LEN_MM`（当前 10mm）。
/// - 想多画/少画姿态轴：改 `pose_step`（当前约 20 个，见 `n / 20`）。
pub(crate) fn render_trajectory_3d_views(
    area: &DrawingArea<BitMapBackend<'_>, Shift>,
    cart: &CartesianKinematics,
    // trim 后的时间轴（与 `range` 切出来的 pos 逐点对齐），按段着色时用它定位段起点
    t_vec: &[f64],
    range: &std::ops::Range<usize>,
    ref_positions: Option<&[[f64; 3]]>,
    caption: &str,
    // 规划段时序（轨迹文件才有）：相邻段用两种颜色交替，实机记录为空 → 退回单色黑线
    segments: &[SegmentSpan],
) -> anyhow::Result<()> {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

    let r = range.clone();
    let pos = &cart.pos_mm[r.clone()];
    let quat = &cart.quat[r.clone()];
    let n = pos.len();
    if n < 2 {
        anyhow::bail!("3D 轨迹点不足（{} 点）", n);
    }
    // 姿态轴长度（mm）：10mm 在 700mm 臂展上够看清，又不会盖住轨迹
    const AXIS_LEN_MM: f64 = 10.0;
    // 理论轨迹虚线的"实 / 空"长度（原图像素，按每块绘图区的 px_per_mm 换算成 mm）
    const DASH_ON_PX: f64 = 90.0;
    const DASH_OFF_PX: f64 = 70.0;
    // 四象限子图布局参数（四个子图共用；探测与正式构建必须完全一致）
    const SUB_MARGIN: u32 = 90;
    const SUB_AXIS_AREA: u32 = 260;
    const SUB_CAPTION_FONT: u32 = 120;

    // 四个正交视图的相机。
    // project 的公式：screen_x = x·cosY − y·sinY；screen_y = (x·sinY + y·cosY)·sinP + z·cosP
    //  - YX（Z↑ Y→）：yaw=−π/2, pitch=0   → screen_x = y, screen_y = z
    //  - XY（X↓ Y→）：yaw=−π/2, pitch=π/2 → screen_x = y, screen_y = −x
    //  - XZ（Z↑ X→）：yaw=0,    pitch=0   → screen_x = x, screen_y = z
    //  - 等轴测（从 (1,1,1) 看向原点）：yaw=−3π/4, pitch=+atan(1/√2)
    //    此时 (1,1,1) 投影成原点；屏幕右 = +Y 分量、屏幕上是 +Z 分量，
    //    X 轴朝左下、Y 轴朝右下、Z 轴朝上——与常见三维软件的等轴测视角一致。
    let iso_pitch = (1.0f64 / 2.0f64.sqrt()).atan();
    let views: [ViewSpec; 4] = [
        ViewSpec {
            title: "1 YX 投影（Z↑ Y→）",
            cam: Camera3D {
                yaw: -FRAC_PI_2,
                pitch: 0.0,
                scale: 1.0,
                offset: (0.0, 0.0),
            },
            x_desc: "投影 Y (mm)",
            y_desc: "投影 Z (mm)",
            flip_y: false,
        },
        ViewSpec {
            title: "2 XZ 投影（Z↑ X→）",
            cam: Camera3D {
                yaw: 0.0,
                pitch: 0.0,
                scale: 1.0,
                offset: (0.0, 0.0),
            },
            x_desc: "投影 X (mm)",
            y_desc: "投影 Z (mm)",
            flip_y: false,
        },
        ViewSpec {
            title: "3 XY 投影（X↓ Y→）",
            cam: Camera3D {
                yaw: -FRAC_PI_2,
                pitch: FRAC_PI_2,
                scale: 1.0,
                offset: (0.0, 0.0),
            },
            x_desc: "投影 Y (mm)",
            y_desc: "投影 X (mm，朝下)",
            flip_y: true,
        },
        ViewSpec {
            title: "4 (1,1,1) 等轴测",
            cam: Camera3D {
                yaw: -3.0 * FRAC_PI_4,
                pitch: iso_pitch,
                scale: 1.0,
                offset: (0.0, 0.0),
            },
            x_desc: "投影 U (mm)",
            y_desc: "投影 V (mm)",
            flip_y: false,
        },
    ];
    // split_evenly 的行优先顺序是 0=左上、1=右上、2=左下、3=右下。
    // views 就按这个顺序排列：左上 YX、右上 XZ、左下 XY、右下等轴测，
    // 因此下面直接按序 zip，不再需要下标映射表。

    let panels = area.split_evenly((2, 2));

    // 段起点 → 切片下标（`t_vec` 单调增，二分查找）。
    // `cuts = [0, n]` 表示没有段信息（实机记录），退回一条黑色单线。
    let n_pos = pos.len();
    let mut cuts: Vec<usize> = vec![0];
    for seg in segments {
        let idx = t_vec.partition_point(|&x| x < seg.move_span.0);
        if idx > *cuts.last().unwrap() && idx < n_pos {
            cuts.push(idx);
        }
    }
    cuts.push(n_pos);

    // 每个视图：独立包围盒 → 独立等比例适配 → 自己的图表
    let draw_view =
        |area: &DrawingArea<_, Shift>, view: &ViewSpec| -> anyhow::Result<()> {
            let cam = &view.cam;
            // 1) 先用单位 scale 投影，把**实机 + 理论**都算进包围盒（`scale=1` 时输出就是 mm）
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            for p in pos.iter().chain(ref_positions.into_iter().flatten()) {
                let (x, y) = cam.project(*p);
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
            }
            if !(x_min.is_finite() && x_max.is_finite() && y_min.is_finite() && y_max.is_finite()) {
                anyhow::bail!("3D 轨迹坐标无效（全为 NaN/Inf？）");
            }
            let title = format!("{}  {}", view.title, caption);

            // 2) 探测本子图的绘图区像素尺寸（与正式图表**完全相同**的布局参数），
            //    等比例缩放要靠它：x/y 的 mm 跨度必须与绘图区宽高比一致，否则图形被拉扁。
            let (plot_w, plot_h) = {
                let probe = ChartBuilder::on(area)
                    .caption(
                        title.clone(),
                        (font_name(), SUB_CAPTION_FONT).into_font().style(FontStyle::Bold),
                    )
                    .margin(SUB_MARGIN)
                    .x_label_area_size(SUB_AXIS_AREA)
                    .y_label_area_size(SUB_AXIS_AREA)
                    .build_cartesian_2d(0.0..1.0_f64, 0.0..1.0_f64)?;
                probe.plotting_area().dim_in_pixel()
            };

            // 3) 坐标轴用投影后的**实际尺寸（mm）**；四周留 8% 边距，再按宽高比补较短一边
            // 下限取 1 mm（毫米域）：1e-3 是"米式"写法，放在 mm 轴上等于 1 µm，退化时会画出零尺寸轴。
            let pad = 0.08;
            let mut span_x = (x_max - x_min).max(1.0) * (1.0 + 2.0 * pad);
            let mut span_y = (y_max - y_min).max(1.0) * (1.0 + 2.0 * pad);
            let aspect = plot_w as f64 / plot_h.max(1) as f64;
            if span_x / span_y < aspect {
                span_x = span_y * aspect;
            } else {
                span_y = span_x / aspect;
            }
            let cx = (x_min + x_max) / 2.0;
            let cy = (y_min + y_max) / 2.0;
            let x_lo = cx - span_x / 2.0;
            let x_hi = cx + span_x / 2.0;
            let y_lo = cy - span_y / 2.0;
            let y_hi = cy + span_y / 2.0;
            // 虚线"实 / 空"长度按屏幕像素给，换算到 mm（各子图 px_per_mm 不同，屏幕观感一致）
            let px_per_mm = plot_w as f64 / span_x;
            let dash_on = DASH_ON_PX / px_per_mm;
            let dash_off = DASH_OFF_PX / px_per_mm;

            let projected: Vec<(f64, f64)> = pos.iter().map(|p| cam.project(*p)).collect();

            let mut chart = ChartBuilder::on(area)
                .caption(
                    title,
                    (font_name(), SUB_CAPTION_FONT).into_font().style(FontStyle::Bold),
                )
                .margin(SUB_MARGIN)
                .x_label_area_size(SUB_AXIS_AREA)
                .y_label_area_size(SUB_AXIS_AREA)
                .build_cartesian_2d(x_lo..x_hi, y_lo..y_hi)?;
            let mut mesh = chart.configure_mesh();
            mesh.light_line_style(RGBColor(240, 240, 240).stroke_width(2))
                .x_desc(view.x_desc)
                .y_desc(view.y_desc)
                .axis_desc_style((font_name(), 100).into_font())
                .label_style((font_name(), 80).into_font());
            // XY 视图的纵轴是 −X，刻度取反后显示为正 X（向下增大，符合"X 朝下"的读图习惯）
            if view.flip_y {
                mesh.y_label_formatter(&|v| format!("{:.0}", -v));
            }
            mesh.draw()?;

            // 实机轨迹主线：保持原始顺序等间隔步进采样。
            // 这里**不能用** min/max 包络降采样（`envelope_cols`）：投影后同一 x 上会出现
            // 多个 y，包络只留极值会把轨迹走向抹成竖线，看不出空间路径。
            // 有规划段时按段交替两色（橙 / 青：避开 xyz 姿态轴的红绿蓝、也避开理论线的品红），
            // 每段独立抽稀到约 400 点，段与段之间多带一个前一点、接缝不留空隙。
            let seg_colors = [&RGBColor(230, 120, 0), &RGBColor(0, 150, 160)];
            if cuts.len() <= 2 {
                let main_step = (projected.len() / 4000).max(1);
                let main_line: Vec<(f64, f64)> =
                    projected.iter().step_by(main_step).copied().collect();
                chart.draw_series(LineSeries::new(main_line, BLACK.stroke_width(5)))?;
            } else {
                for (k, w) in cuts.windows(2).enumerate() {
                    let (a, b) = (w[0], w[1]);
                    if b <= a {
                        continue;
                    }
                    let a = if k > 0 { a - 1 } else { a };
                    let step = ((b - a) / 400).max(1);
                    let pts: Vec<(f64, f64)> =
                        projected[a..b].iter().step_by(step).copied().collect();
                    if pts.len() < 2 {
                        continue;
                    }
                    chart.draw_series(LineSeries::new(pts, seg_colors[k % 2].stroke_width(6)))?;
                }
            }

            // 理论轨迹（只画位置，不画姿态）：品红虚线、画在实机轨迹之后（上层）
            if let Some(reference) = ref_positions {
                if reference.len() >= 2 {
                    let ref_proj: Vec<(f64, f64)> =
                        reference.iter().map(|p| cam.project(*p)).collect();
                    // 同一条 3D 轨迹在投影后会在同一 x 上往返多次，必须保持原始顺序采样
                    let ref_step = (ref_proj.len() / 4000).max(1);
                    let ref_line: Vec<(f64, f64)> =
                        ref_proj.iter().step_by(ref_step).copied().collect();
                    for segment in dashed_segments(&ref_line, dash_on, dash_off) {
                        chart.draw_series(LineSeries::new(segment, MAGENTA.stroke_width(6)))?;
                    }
                }
            }

            // 起点（绿圈）/终点（红圈）。文字偏移按 mm 给（图坐标是 mm）
            let label_off = 30.0 / px_per_mm;
            if let (Some(p0), Some(p1)) = (projected.first(), projected.last()) {
                chart.draw_series(std::iter::once(Circle::new(*p0, 16, GREEN.filled())))?;
                chart.draw_series(std::iter::once(Circle::new(*p1, 16, RED.filled())))?;
                chart.draw_series(std::iter::once(Text::new(
                    "起点",
                    (p0.0 + label_off, p0.1 + label_off),
                    (font_name(), 90).into_font(),
                )))?;
                chart.draw_series(std::iter::once(Text::new(
                    "终点",
                    (p1.0 + label_off, p1.1 + label_off),
                    (font_name(), 90).into_font(),
                )))?;
            }

            // 姿态轴：约 20 个（太密反而看不清轨迹走向）
            let axis_colors = [&RED, &GREEN, &BLUE];
            let pose_step = (n / 20).max(1);
            for i in (0..n).step_by(pose_step) {
                let base = pos[i];
                let (x0, y0) = cam.project(base);
                for axis in 0..3 {
                    let unit = match axis {
                        0 => na::Vector3::x(),
                        1 => na::Vector3::y(),
                        _ => na::Vector3::z(),
                    };
                    let dir = quat[i] * unit;
                    let end = [
                        base[0] + dir.x * AXIS_LEN_MM,
                        base[1] + dir.y * AXIS_LEN_MM,
                        base[2] + dir.z * AXIS_LEN_MM * 1.5,
                    ];
                    let (x1, y1) = cam.project(end);
                    chart.draw_series(LineSeries::new(
                        vec![(x0, y0), (x1, y1)],
                        axis_colors[axis].stroke_width(3),
                    ))?;
                }
            }
            Ok(())
        };

    for (view, panel) in views.iter().zip(panels.iter()) {
        draw_view(panel, view)?;
    }

    Ok(())
}

/// 独立文件版：8000×8000 画布 + 存 PNG（`analysis.fuse_all = false` 时用）。
pub(crate) fn draw_trajectory_3d(
    cart: &CartesianKinematics,
    t_vec: &[f64],
    range: &std::ops::Range<usize>,
    ref_positions: Option<&[[f64; 3]]>,
    caption: &str,
    segments: &[SegmentSpan],
    filename: &str,
) -> anyhow::Result<()> {
    let t_begin = std::time::Instant::now();
    let timing = crate::config::config().analysis.png_timing;
    let (pw, ph) = (8000u32, 8000u32);
    let mut buf = vec![0u8; pw as usize * ph as usize * 3];
    {
        let root =
            plotters::backend::BitMapBackend::with_buffer(&mut buf, (pw, ph)).into_drawing_area();
        root.fill(&WHITE)?;
        render_trajectory_3d_views(&root, cart, t_vec, range, ref_positions, caption, segments)?;
        root.present()?;
    }
    save_png_rgb(&buf, pw, ph, filename)?;
    if timing {
        eprintln!(
            "[plot] 3D 四视图 绘制+编码 {:.2}s → {}",
            t_begin.elapsed().as_secs_f64(),
            filename
        );
    }
    Ok(())
}
