//! 预览叠加层：给 MJPEG 预览画「坐标系轴 / 工作面网格 / 圆孔」，**不参与任何控制与检测**。
//!
//! # 分工：写入侧算像素，绘制侧只画图元
//!
//! 写入侧（`plane`、`hole` 这些命令）手上才有内参与位姿，所以它负责把 3D 点投影成
//! **全分辨率像素坐标**再交给本模块；绘制侧（`preview` 的 HTTP 线程）只按 `scale`
//! 缩放并画图元，摸不到相机、内参、机械臂。
//!
//! 这样分层的原因：叠加层是**可选的显示件**，它的任何问题（没数据、过期、投影异常）
//! 都不该反向影响命令路径。绘制侧一旦要自己去查内参/位姿，就等于把预览线程和视觉
//! 主线耦合在一起了。
//!
//! # 三条红线
//!
//! 1. **没有浏览器连着预览时没有彩色帧**（见 `preview::wants_color`），`Frame.color`
//!    恒为 `None` —— 取帧、检测、标定、伺服的耗时与引入本模块之前完全一致。
//! 2. 写入用 `try_lock`：抢不到就丢这一次，**绝不阻塞**命令。
//! 3. 数据自带时效（[`MAX_AGE`]）：命令结束很久以后不再画，免得把旧结果当当前画面。

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::config::CameraIntrinsics;
use crate::public::geom::Iso;

/// 叠加数据的有效期：超过这么久没有新写入就不再画（预览照常出图）。
///
/// 标定/识别这类命令一次只跑十几秒，30s 足够覆盖"跑完还想看一会儿"的现场习惯；
/// 再久就不该显示了——那时画面里的板/孔可能早就被挪动过。
pub const MAX_AGE: Duration = Duration::from_secs(30);

/// 全分辨率下的像素坐标（y 向下，与图像缓冲一致）。
#[derive(Clone, Copy, Debug, Default)]
pub struct Px {
    pub u: f64,
    pub v: f64,
}

impl Px {
    pub fn new(u: f64, v: f64) -> Self {
        Self { u, v }
    }
}

/// 一组坐标轴：原点 + 沿三个轴各一个端点（像素）。
#[derive(Clone, Debug)]
pub struct Axes {
    pub origin: Px,
    pub x: Px,
    pub y: Px,
    pub z: Px,
}

/// 一个圆孔：圆心像素 + 半径像素 + 是否通过质量阈值。
#[derive(Clone, Debug)]
pub struct Circle {
    pub center: Px,
    pub r: f64,
    pub ok: bool,
}

/// 一帧的叠加内容。`segments` 是通用线段（工作面网格用它）。
#[derive(Clone, Debug)]
pub struct Overlay {
    pub stamp: Instant,
    pub axes: Option<Axes>,
    pub circles: Vec<Circle>,
    pub segments: Vec<[Px; 2]>,
}

impl Default for Overlay {
    fn default() -> Self {
        Self {
            stamp: Instant::now(),
            axes: None,
            circles: Vec::new(),
            segments: Vec::new(),
        }
    }
}

impl Overlay {
    pub fn new() -> Self {
        Self::default()
    }

    /// 是否还在有效期内。
    pub fn fresh(&self) -> bool {
        self.stamp.elapsed() < MAX_AGE
    }

    /// 有没有东西可画（全空就不必走彩色绘制路径）。
    pub fn is_empty(&self) -> bool {
        self.axes.is_none() && self.circles.is_empty() && self.segments.is_empty()
    }
}

static SLOT: OnceLock<Mutex<Option<Overlay>>> = OnceLock::new();

fn slot() -> &'static Mutex<Option<Overlay>> {
    SLOT.get_or_init(|| Mutex::new(None))
}

/// 写入最近一次叠加结果（命令侧调用）。抢不到锁就丢弃，不影响调用方。
pub(crate) fn set(o: Overlay) {
    if let Ok(mut g) = slot().try_lock() {
        *g = Some(o);
    }
}

/// 取一份**仍在有效期内**的叠加内容（绘制侧调用）。过期或抢不到锁都返回 `None`。
pub(crate) fn get_fresh() -> Option<Overlay> {
    let g = slot().try_lock().ok()?;
    let o = g.as_ref()?;
    if o.fresh() {
        Some(o.clone())
    } else {
        None
    }
}

/// 清空（命令失败/取消时用，避免画上一次的残留）。
pub(crate) fn clear() {
    if let Ok(mut g) = slot().try_lock() {
        *g = None;
    }
}

// ==========================================================================
// 写入侧的投影辅助（用 `pnp::project`，与检测/标定同一个投影口径）
// ==========================================================================

/// 平面坐标系三轴：原点 + 沿各轴 `len_mm` 的端点，全部投到像素。
///
/// 任一轴投影失败（跑到相机后面）就返回 `None`——**半截坐标轴比没有更误导**。
pub(crate) fn axes_from(t_ci_p: &Iso, len_mm: f64, intr: &CameraIntrinsics) -> Option<Axes> {
    let p = |p_p: [f64; 3]| super::pnp::project(t_ci_p, &p_p, intr);
    let origin = p([0.0, 0.0, 0.0])?;
    let x = p([len_mm, 0.0, 0.0])?;
    let y = p([0.0, len_mm, 0.0])?;
    let z = p([0.0, 0.0, len_mm])?;
    Some(Axes {
        origin: Px::new(origin[0], origin[1]),
        x: Px::new(x[0], x[1]),
        y: Px::new(y[0], y[1]),
        z: Px::new(z[0], z[1]),
    })
}

/// 平面网格：在 `t_ci_p` 的 z=0 平面上，`[u0,u1]×[v0,v1]` 范围内每 `step_mm` 一条线。
///
/// 线数有上限（每个方向最多 40 条），防止范围填错时一次投上千条线。
/// 投影失败的单条线直接跳过，不影响其它线。
pub(crate) fn grid_from(
    t_ci_p: &Iso,
    u_range: (f64, f64),
    v_range: (f64, f64),
    step_mm: f64,
    intr: &CameraIntrinsics,
) -> Vec<[Px; 2]> {
    let mut out = Vec::new();
    if !(step_mm.is_finite() && step_mm > 0.0) {
        return out;
    }
    let (u0, u1) = (u_range.0.min(u_range.1), u_range.0.max(u_range.1));
    let (v0, v1) = (v_range.0.min(v_range.1), v_range.0.max(v_range.1));
    let line_at_u = |u: f64| -> Option<[Px; 2]> {
        let a = super::pnp::project(t_ci_p, &[u, v0, 0.0], intr)?;
        let b = super::pnp::project(t_ci_p, &[u, v1, 0.0], intr)?;
        Some([Px::new(a[0], a[1]), Px::new(b[0], b[1])])
    };
    let line_at_v = |v: f64| -> Option<[Px; 2]> {
        let a = super::pnp::project(t_ci_p, &[u0, v, 0.0], intr)?;
        let b = super::pnp::project(t_ci_p, &[u1, v, 0.0], intr)?;
        Some([Px::new(a[0], a[1]), Px::new(b[0], b[1])])
    };
    let count = |lo: f64, hi: f64| (((hi - lo) / step_mm).floor() as i64 + 1).clamp(0, 40);
    for k in 0..count(u0, u1) {
        if let Some(s) = line_at_u(u0 + k as f64 * step_mm) {
            out.push(s);
        }
    }
    for k in 0..count(v0, v1) {
        if let Some(s) = line_at_v(v0 + k as f64 * step_mm) {
            out.push(s);
        }
    }
    out
}

// ==========================================================================
// 绘制侧：在 RGB 缓冲上画图元
// ==========================================================================

const AXIS_X: [u8; 3] = [255, 70, 70];
const AXIS_Y: [u8; 3] = [80, 235, 80];
const AXIS_Z: [u8; 3] = [90, 150, 255];
const GRID: [u8; 3] = [0, 190, 190];
const CIRCLE_OK: [u8; 3] = [255, 220, 0];
const CIRCLE_BAD: [u8; 3] = [255, 0, 210];

/// 把当前叠加内容画进 RGB 缓冲（`w × h`，行优先，`scale` = 绘制图 / 全分辨率）。
///
/// 返回是否真的画了东西（供调用方决定要不要走彩色路径）。
pub(crate) fn draw_rgb(buf: &mut [u8], w: usize, h: usize, scale: f64) -> bool {
    let Some(ov) = get_fresh() else {
        return false;
    };
    if buf.len() < w * h * 3 || ov.is_empty() {
        return false;
    }
    let s = |x: f64| x * scale;
    let px = |p: Px| Px::new(s(p.u), s(p.v));

    for seg in &ov.segments {
        line(buf, w, h, px(seg[0]), px(seg[1]), GRID);
    }
    if let Some(a) = &ov.axes {
        let o = px(a.origin);
        line(buf, w, h, o, px(a.x), AXIS_X);
        line(buf, w, h, o, px(a.y), AXIS_Y);
        line(buf, w, h, o, px(a.z), AXIS_Z);
        // 原点再打一个小十字，方便看清轴的实际起点
        cross(buf, w, h, o, 4, [255, 255, 255]);
    }
    for c in &ov.circles {
        let col = if c.ok { CIRCLE_OK } else { CIRCLE_BAD };
        circle(buf, w, h, px(c.center), s(c.r), col);
    }
    true
}

/// DDA 画线（浮点步进，自带边界裁剪）。
fn line(buf: &mut [u8], w: usize, h: usize, a: Px, b: Px, c: [u8; 3]) {
    let dx = b.u - a.u;
    let dy = b.v - a.v;
    let steps = dx.abs().max(dy.abs()).ceil();
    if !steps.is_finite() || steps > 8192.0 {
        return; // 投影异常（点跑到极远处）时宁可不画
    }
    let n = steps.max(1.0) as usize;
    for i in 0..=n {
        let t = i as f64 / n as f64;
        put(buf, w, h, a.u + dx * t, a.v + dy * t, c);
    }
}

/// 圆轮廓（折线近似；半径很小就画十字，避免退化成几个点）。
fn circle(buf: &mut [u8], w: usize, h: usize, c: Px, r: f64, col: [u8; 3]) {
    if !(r.is_finite() && r > 0.0) || r > 2000.0 {
        return;
    }
    if r < 2.0 {
        cross(buf, w, h, c, 3, col);
        return;
    }
    let n = 72.max((r * 3.0) as usize).min(360);
    let mut prev: Option<Px> = None;
    for i in 0..=n {
        let a = i as f64 / n as f64 * std::f64::consts::TAU;
        let p = Px::new(c.u + r * a.cos(), c.v + r * a.sin());
        if let Some(q) = prev {
            line(buf, w, h, q, p, col);
        }
        prev = Some(p);
    }
}

fn cross(buf: &mut [u8], w: usize, h: usize, c: Px, half: i32, col: [u8; 3]) {
    for d in -half..=half {
        put(buf, w, h, c.u + d as f64, c.v, col);
        put(buf, w, h, c.u, c.v + d as f64, col);
    }
}

fn put(buf: &mut [u8], w: usize, h: usize, u: f64, v: f64, c: [u8; 3]) {
    if !(u.is_finite() && v.is_finite()) {
        return;
    }
    if u < 0.0 || v < 0.0 {
        return;
    }
    let (x, y) = (u as usize, v as usize);
    if x >= w || y >= h {
        return;
    }
    let i = (y * w + x) * 3;
    if i + 2 < buf.len() {
        buf[i] = c[0];
        buf[i + 1] = c[1];
        buf[i + 2] = c[2];
    }
}
