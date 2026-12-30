//! 自绘 3D 画布：正交投影 + 轨道相机，用来画轨迹折线 / 工作面网格 / 工作点。
//!
//! # 为什么不复用「仿真」页签的 Bullet 窗口
//!
//! Bullet 是**外部进程 + 自带渲染器**：它整份加载场景（URDF 机器人、地面、障碍、工作面），
//! 刷新只能重启子进程，也没法只画某几样东西。规划页签要的是"看完轨迹长什么样"，
//! 以及在同一画面里叠加工作面与工作点——这些数据都在 JSON 里，用 egui 直接画更轻，
//! 而且能跟着文件变化即时重画（不必重启任何进程）。
//!
//! # 投影口径
//!
//! 与「视觉过程」页签的点云 3D 一致：绕 Z 轴偏航 → 绕 X 轴俯仰的**正交投影**。
//! `pitch = 0` 是俯视（屏幕纵轴 = 世界 y），`pitch = π/2` 是前视（屏幕纵轴 = 世界 z）。
//! 正交投影没有近大远小，所以绘制顺序就是遮挡顺序：面 → 线 → 点 → 坐标轴。
//!
//! # 定标由调用方给
//!
//! `center` / `radius` 不由这里算：轨迹只占工作面的一小块，用整份数据的包围球会把
//! 轨迹缩成一团。调用方按"以轨迹为主、没有轨迹才用面"的口径定标，这里只负责画。

use eframe::egui;

/// 世界坐标轴的臂长（mm）：固定值，不随定标半径缩放。
const WORLD_AXIS_MM: f32 = 120.0;

/// 一条折线（基座系，mm）。
pub struct Polyline {
    pub pts: Vec<[f32; 3]>,
    pub color: egui::Color32,
    pub width: f32,
}

/// 网格面：行优先 `nx × ny`（基座系 mm），`NaN` 表示该格无效（域外或求面失败）。
pub struct MeshGrid {
    pub nx: usize,
    pub ny: usize,
    pub pts: Vec<[f32; 3]>,
    pub color: egui::Color32,
}

/// 一个标记点（基座系，mm）。
pub struct Marker {
    pub p: [f32; 3],
    pub color: egui::Color32,
    pub radius: f32,
    pub label: Option<String>,
}

/// 点云（基座系，mm）。**逐点色**：仿真深度图按深度着色，与深度图配色一致，
/// 这样"图上看哪里红、3D 里也红"，不用记两套色标。
///
/// 为什么不用 `mesh`：点云是整个视位的可见面，行优先网格会在无效像素处
/// 拉出跨越整幅图的假三角形（背景被连成一片）。点云没有这个问题。
#[derive(Clone)]
pub struct PointCloud {
    pub pts: Vec<[f32; 3]>,
    /// 与 `pts` 等长；空表示统一用 `color`
    pub colors: Vec<egui::Color32>,
    pub color: egui::Color32,
    /// 屏幕上的点边长（px）。1.5~2.5 之间看起来最像"点云"。
    pub size_px: f32,
}

/// 轨道相机：偏航 / 俯仰 / 缩放 / 平移。左键拖动改前两个、中键拖动平移、滚轮改缩放、双击复位。
pub struct View3d {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    /// 屏幕像素平移偏移（中键拖动累加；随画布一起投影，不影响旋转与缩放中心）。
    pub pan: egui::Vec2,
}

impl Default for View3d {
    fn default() -> Self {
        // 斜俯视：既能看出轨迹走向，也能看出它在工作面上的高低
        Self {
            yaw: 0.6,
            pitch: 0.55,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
        }
    }
}

impl View3d {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// 画一帧。返回画布响应（调用方用它判断是否被点过）。
    pub fn draw(
        &mut self,
        ui: &mut egui::Ui,
        center: [f32; 3],
        radius: f32,
        polylines: &[Polyline],
        mesh: Option<&MeshGrid>,
        markers: &[Marker],
        points: Option<&PointCloud>,
    ) -> egui::Response {
        let size = ui.available_size().max(egui::vec2(80.0, 80.0));
        let (rect, resp) =
            ui.allocate_exact_size(size, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 20, 24));

        // ---- 交互 ----
        // 左键拖动旋转；中键拖动平移视图（屏幕像素偏移累加）。只认中键，避免中键拖动时误旋转。
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            self.yaw -= d.x * 0.008;
            // 俯仰不夹持：上下可以连续转满 360°（sin/cos 天然周期，越过顶底会翻面，
            // 这是有意的——看工件的底部与背面不必再绕偏航）
            self.pitch += d.y * 0.008;
            if self.pitch > std::f32::consts::TAU {
                self.pitch -= std::f32::consts::TAU;
            } else if self.pitch < -std::f32::consts::TAU {
                self.pitch += std::f32::consts::TAU;
            }
        }
        // 中键平移直接读指针状态：中键保持按下、且按下位置在画布内时，累加本帧鼠标位移。
        // （不依赖 Response 的 drag 判定，鼠标拖出画布后仍可继续平移。）
        let (middle_down, press_origin, pointer_delta) = ui.input(|i| {
            (
                i.pointer.button_down(egui::PointerButton::Middle),
                i.pointer.press_origin(),
                i.pointer.delta(),
            )
        });
        if middle_down {
            if let Some(origin) = press_origin {
                if rect.contains(origin) {
                    self.pan += pointer_delta;
                }
            }
        }
        if resp.double_clicked() {
            self.reset();
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                self.zoom = (self.zoom * (1.0 + scroll * 0.0015)).clamp(0.05, 60.0);
            }
        }

        // ---- 定标与投影 ----
        let (sy_, cy_) = (self.yaw.sin(), self.yaw.cos());
        let (sp, cp) = (self.pitch.sin(), self.pitch.cos());
        let scale = rect.width().min(rect.height()) * 0.45 / radius.max(1e-3) * self.zoom;
        let c = rect.center();
        let project = |p: [f32; 3]| -> Option<egui::Pos2> {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return None;
            }
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            // 绕 Z 偏航 → 绕 X 俯仰
            let x1 = dx * cy_ - dy * sy_;
            let y1 = dx * sy_ + dy * cy_;
            let z2 = dz * sp - y1 * cp;
            Some(egui::pos2(
                c.x + x1 * scale + self.pan.x,
                c.y - z2 * scale + self.pan.y,
            ))
        };

        // ---- 面（线框：每行一条、每列一条） ----
        if let Some(m) = mesh {
            if m.nx >= 2 && m.ny >= 2 && m.pts.len() == m.nx * m.ny {
                let stroke =
                    egui::Stroke::new(1.0f32, m.color.gamma_multiply(0.55));
                for j in 0..m.ny {
                    let mut run: Vec<egui::Pos2> = Vec::new();
                    for i in 0..m.nx {
                        push_run(&mut run, project(m.pts[j * m.nx + i]));
                    }
                    stroke_run(&painter, &mut run, stroke);
                }
                for i in 0..m.nx {
                    let mut run: Vec<egui::Pos2> = Vec::new();
                    for j in 0..m.ny {
                        push_run(&mut run, project(m.pts[j * m.nx + i]));
                    }
                    stroke_run(&painter, &mut run, stroke);
                }
            }
        }

        // ---- 点云（画在折线之前：点云是"底图"，轨迹要压在它上面） ----
        if let Some(pc) = points {
            let s = pc.size_px.max(1.0);
            let half = s * 0.5;
            for (i, p) in pc.pts.iter().enumerate() {
                let Some(q) = project(*p) else { continue };
                if !rect.contains(q) {
                    continue;
                }
                let col = pc.colors.get(i).copied().unwrap_or(pc.color);
                painter.rect_filled(egui::Rect::from_min_max(
                    egui::pos2(q.x - half, q.y - half),
                    egui::pos2(q.x + half, q.y + half),
                ), 0.0, col);
            }
        }

        // ---- 轨迹折线 ----
        for line in polylines {
            if line.pts.len() < 2 {
                continue;
            }
            let stroke = egui::Stroke::new(line.width, line.color);
            let mut run: Vec<egui::Pos2> = Vec::new();
            for p in &line.pts {
                push_run(&mut run, project(*p));
            }
            stroke_run(&painter, &mut run, stroke);
        }

        // ---- 标记点 ----
        for m in markers {
            if let Some(s) = project(m.p) {
                painter.circle_filled(s, m.radius, m.color);
                painter.circle_stroke(
                    s,
                    m.radius,
                    egui::Stroke::new(1.0f32, egui::Color32::BLACK),
                );
                if let Some(label) = &m.label {
                    painter.text(
                        s + egui::vec2(m.radius + 3.0, -m.radius - 3.0),
                        egui::Align2::LEFT_BOTTOM,
                        label,
                        egui::FontId::monospace(11.0),
                        egui::Color32::from_gray(210),
                    );
                }
            }
        }

        // ---- 世界坐标轴（基座系原点，固定长度，不随定标缩放） ----
        // 位置与长度都不跟着 `center` / `radius` 走：它表示的是机器人基座系本身，
        // 缩放它会让"这轴有多长"变成一个随数据变化的量。
        let origin = [0.0f32, 0.0, 0.0];
        if let Some(o) = project(origin) {
            for (dir, color, label) in [
                (
                    [WORLD_AXIS_MM, 0.0, 0.0],
                    egui::Color32::from_rgb(235, 90, 90),
                    "X",
                ),
                (
                    [0.0, WORLD_AXIS_MM, 0.0],
                    egui::Color32::from_rgb(90, 210, 130),
                    "Y",
                ),
                (
                    [0.0, 0.0, WORLD_AXIS_MM],
                    egui::Color32::from_rgb(100, 160, 245),
                    "Z",
                ),
            ] {
                if let Some(b) = project([origin[0] + dir[0], origin[1] + dir[1], origin[2] + dir[2]])
                {
                    painter.line_segment([o, b], egui::Stroke::new(1.8f32, color));
                    painter.text(
                        b + egui::vec2(2.0, -2.0),
                        egui::Align2::LEFT_BOTTOM,
                        label,
                        egui::FontId::monospace(11.0),
                        color,
                    );
                }
            }
            painter.circle_filled(o, 2.0, egui::Color32::from_gray(200));
        }

        // ---- 提示 ----
        painter.text(
            rect.right_bottom() + egui::vec2(-6.0, -4.0),
            egui::Align2::RIGHT_BOTTOM,
            "左键拖动旋转 · 中键拖动平移 · 滚轮缩放 · 双击复位",
            egui::FontId::proportional(11.0),
            egui::Color32::from_gray(120),
        );
        resp
    }
}

/// 加一个投影点；`None` 表示该点无效（NaN 或投影失败），要断开当前折线。
fn push_run(run: &mut Vec<egui::Pos2>, p: Option<egui::Pos2>) {
    match p {
        Some(q) => run.push(q),
        None => {
            // 遇到无效点就断开：不在这里立刻画，交给调用方在段尾统一收
            if run.len() >= 2 {
                run.push(egui::Pos2::new(f32::NAN, f32::NAN));
            } else {
                run.clear();
            }
        }
    }
}

/// 把累积的点画成线，遇 `NaN` 分隔符断开。
fn stroke_run(painter: &egui::Painter, run: &mut Vec<egui::Pos2>, stroke: egui::Stroke) {
    let mut start = 0usize;
    for i in 0..=run.len() {
        let brk = i == run.len() || !run[i].x.is_finite();
        if brk {
            if i - start >= 2 {
                let seg: Vec<egui::Pos2> = run[start..i].to_vec();
                painter.add(egui::Shape::line(seg, stroke));
            }
            start = i + 1;
        }
    }
    run.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_breaks_the_polyline() {
        let ctx = egui::Context::default();
        let mut v = View3d::default();
        let mut mesh = MeshGrid {
            nx: 2,
            ny: 2,
            pts: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [f32::NAN; 3],
                [1.0, 1.0, 0.0],
            ],
            color: egui::Color32::WHITE,
        };
        mesh.pts[2] = [f32::NAN; 3];
        let lines = vec![Polyline {
            pts: vec![[0.0; 3], [10.0, 0.0, 0.0], [f32::NAN; 3], [20.0, 0.0, 0.0]],
            color: egui::Color32::RED,
            width: 2.0,
        }];
        let markers = vec![Marker {
            p: [1.0, 2.0, 3.0],
            color: egui::Color32::GREEN,
            radius: 3.0,
            label: Some("P1".to_string()),
        }];
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.draw(ui, [0.0; 3], 100.0, &lines, Some(&mesh), &markers, None);
                });
            });
        }
    }

    /// 有数据时确实画出了折线（`Shape::Path`）：背景色块与文字不算。
    #[test]
    fn draws_polylines_for_data() {
        let ctx = egui::Context::default();
        let mut v = View3d::default();
        let lines = vec![
            Polyline {
                pts: (0..40)
                    .map(|i| [i as f32, (i as f32 * 0.2).sin() * 20.0, 0.0])
                    .collect(),
                color: egui::Color32::RED,
                width: 2.0,
            },
            Polyline {
                pts: vec![[0.0, 0.0, 10.0], [40.0, 0.0, 10.0]],
                color: egui::Color32::GREEN,
                width: 2.0,
            },
        ];
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                v.draw(ui, [0.0; 3], 50.0, &lines, None, &[], None);
            });
        });
        let paths = out
            .shapes
            .iter()
            .filter(|s| matches!(s.shape, egui::Shape::Path(_)))
            .count();
        assert!(paths >= 2, "两条折线都该画出来，实际 Path 数 = {paths}");
    }

    /// 俯仰能连续转满 360°，且世界坐标轴始终画在基座系原点（3 条线段）。
    #[test]
    fn pitch_goes_full_circle_and_axes_are_drawn() {
        let ctx = egui::Context::default();
        let mut v = View3d::default();
        for pitch in [0.0f32, 1.2, 1.7, 3.0, 4.5, 6.0, -1.7, -4.5] {
            v.pitch = pitch;
            let out = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.draw(ui, [120.0, 80.0, 400.0], 60.0, &[], None, &[], None);
                });
            });
            let segs = out
                .shapes
                .iter()
                .filter(|s| matches!(s.shape, egui::Shape::LineSegment { .. }))
                .count();
            assert!(segs >= 3, "pitch={pitch} 时世界坐标轴应有 3 条线段，实际 {segs}");
        }
    }

    /// 中键拖动平移视图（pan 累加 drag_delta）且不旋转；左键拖动旋转但不改平移；reset 清零平移。
    #[test]
    fn middle_drag_pans_view_and_left_drag_rotates() {
        let ctx = egui::Context::default();
        let mut v = View3d::default();
        let run = |v: &mut View3d, events: Vec<egui::Event>| {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                egui::vec2(800.0, 600.0),
            ));
            input.events = events;
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.draw(ui, [0.0; 3], 100.0, &[], None, &[], None);
                });
            });
        };
        let btn = |pos: egui::Pos2, button: egui::PointerButton, pressed: bool| {
            egui::Event::PointerButton {
                pos,
                button,
                pressed,
                modifiers: egui::Modifiers::NONE,
            }
        };
        // 中键在画布内按下
        run(&mut v, vec![
            egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
            btn(egui::pos2(400.0, 300.0), egui::PointerButton::Middle, true),
        ]);
        // 中键拖动 (+60, +25)
        run(&mut v, vec![egui::Event::PointerMoved(egui::pos2(460.0, 325.0))]);
        let default = View3d::default();
        assert!(
            (v.pan.x - 60.0).abs() < 1e-3 && (v.pan.y - 25.0).abs() < 1e-3,
            "中键拖动应平移 (60,25)，实际 pan={:?}",
            v.pan
        );
        assert!(
            (v.yaw - default.yaw).abs() < 1e-6 && (v.pitch - default.pitch).abs() < 1e-6,
            "中键拖动不应旋转视角：yaw={} pitch={}",
            v.yaw,
            v.pitch
        );
        let pan_before = v.pan;
        let yaw_before = v.yaw;
        // 释放中键并回到起点
        run(&mut v, vec![
            btn(egui::pos2(460.0, 325.0), egui::PointerButton::Middle, false),
            egui::Event::PointerMoved(egui::pos2(400.0, 300.0)),
        ]);
        // 左键按下后拖动 (-30, -20)：应旋转，不该平移
        run(&mut v, vec![btn(
            egui::pos2(400.0, 300.0),
            egui::PointerButton::Primary,
            true,
        )]);
        run(&mut v, vec![egui::Event::PointerMoved(egui::pos2(370.0, 280.0))]);
        assert!(
            (v.yaw - yaw_before).abs() > 1e-4,
            "左键拖动应旋转视角：yaw {} → {}",
            yaw_before,
            v.yaw
        );
        assert_eq!(v.pan, pan_before, "左键拖动不应改变平移量");
        // 复位（双击同路径）清零平移
        v.reset();
        assert_eq!(v.pan, egui::Vec2::ZERO);
    }
}
