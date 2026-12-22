//! 工作点位特征检测：从灰度图里找出**多种类型**的标记，输出像素级观测。
//!
//! 与 [`super::hole`] 的分工：`hole` 只剩"板区判据 + `observations[]` 累计合并"两件小工具
//! （圆孔检测本身也在这里）；本模块只做**纯像素的形状分类**——给它一张灰度图，它回答
//! "这里有什么、中心在哪、朝向如何"。落到 `(u,v)` 与 `points[]` 由 [`super::obs_session`] 负责。
//!
//! # 支持的类型与判据（矩特征，启发式）
//!
//! | 类型 | 判据 | 精度（相对像素） |
//! |---|---|---|
//! | `hole` 圆 | `4πA/P² > 0.82`、长宽比 < 1.25 | 0.05~0.15（质心） |
//! | `slot` 腰形槽 | 长宽比 > 2.0、填充率 > 0.75 | 0.2~0.5 |
//! | `rect` 矩形/方孔 | 填充率 > 0.88、长宽比 ≤ 2.0 | 0.15~0.3 |
//! | `hex` 六边形 | 填充率 0.70~0.88、长宽比 < 1.5 | 0.15~0.3 |
//! | `cross` 十字 | 填充率 0.15~0.45、长宽比 < 1.6 | 0.1~0.2（两线交点） |
//!
//! 阈值是**几何启发式**：真实标记的填充率会随线宽/圆角/抗锯齿漂。现场第一次用某种标记时，
//! 先跑 `4.5` 的点位预览看分类对不对，再决定要不要调 [`KindCfg`]。
//!
//! `corner`（自由角点）与 `aruco` **不在本模块**：
//! - 自由角点没有稳定的形状判据，只靠 Harris 会挑到反光与纹理点，误检率远高于收益；
//! - ArUco 需要 opencv_contrib（现场预编译包是否含它未确认，见附录 J §7.4）。
//!
//! 两者都在 [`FeatureKind::detect`] 里明确拒绝，不静默返回空表。
//!
//! # 单位与坐标系
//! 输出全是**像素**（`u_px` 向右、`v_px` 向下）；转到工作面 `(u,v)` 由调用方做——
//! 本模块不碰内参/手眼/面模型，换检测器也不该改那三样（与 `hole` 同一条红线）。

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// 特征类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureKind {
    Hole,
    Slot,
    Rect,
    Hex,
    Cross,
    Corner,
    Aruco,
}

impl FeatureKind {
    /// 所有可识别的类型（`All` 按这张表逐个跑）。
    pub const ALL: [Self; 5] = [Self::Hole, Self::Cross, Self::Hex, Self::Rect, Self::Slot];

    pub fn token(&self) -> &'static str {
        match self {
            Self::Hole => "hole",
            Self::Slot => "slot",
            Self::Rect => "rect",
            Self::Hex => "hex",
            Self::Cross => "cross",
            Self::Corner => "corner",
            Self::Aruco => "aruco",
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::Hole => "圆孔",
            Self::Slot => "腰形槽",
            Self::Rect => "矩形/方孔",
            Self::Hex => "六边形",
            Self::Cross => "十字标记",
            Self::Corner => "自由角点",
            Self::Aruco => "ArUco 标记",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hole" | "circle" | "圆" | "圆孔" | "1" => Some(Self::Hole),
            "slot" | "槽" | "腰形槽" | "2" => Some(Self::Slot),
            "rect" | "square" | "矩形" | "方孔" | "3" => Some(Self::Rect),
            "hex" | "hexagon" | "六边形" | "4" => Some(Self::Hex),
            "cross" | "十字" | "5" => Some(Self::Cross),
            "corner" | "角点" | "6" => Some(Self::Corner),
            "aruco" | "标签" | "7" => Some(Self::Aruco),
            _ => None,
        }
    }

    /// 该类型能不能用当前的检测器。
    pub fn supported(&self) -> Result<()> {
        match self {
            Self::Corner => bail!(
                "自由角点没有稳定的形状判据（会挑到反光与纹理点）：请改用十字/六边形标记，\
                 或在工件上贴 ArUco"
            ),
            Self::Aruco => bail!(
                "ArUco 需要 opencv_contrib（`cv::aruco`）；现场预编译的 `opencv_world` 未确认\
                 是否含 contrib。确认后按附录 J §7.4 接入"
            ),
            _ => Ok(()),
        }
    }

    /// 用到的是"细长中心线"还是"块状中心"——决定 `axis_px` 有没有意义。
    pub fn has_axis(&self) -> bool {
        matches!(self, Self::Slot | Self::Rect | Self::Hex | Self::Cross)
    }
}

/// 分类阈值（现场按标记实际形状调）。
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KindCfg {
    /// 二值化阈值（0 = Otsu 自动）
    pub threshold: u8,
    /// 最小面积（像素）
    pub min_area_px: usize,
    /// 最大面积（像素）
    pub max_area_px: usize,
    /// 圆孔判据的圆度下限 `4πA/P²`（1.0 = 完美圆）；取自 `vision.hole.min_roundness`。
    ///
    /// 0.82 是现场调出来的值（低于它会把六边形/椭圆的标记也算成孔），改它要连带看
    /// `vision.hole` 的其余门槛——孔是"最严判据"，被误判成孔就不会再落到别的类型上。
    pub min_roundness: f64,
    /// 最小质量分（轮廓圆度 × 填充率的几何平均）
    pub min_quality: f64,
}

impl Default for KindCfg {
    fn default() -> Self {
        Self {
            threshold: 0,
            min_area_px: 40,
            max_area_px: 400_000,
            min_roundness: 0.82,
            min_quality: 0.15,
        }
    }
}

/// 一次检出（像素域）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureObs {
    pub kind: String,
    pub u_px: f64,
    pub v_px: f64,
    pub quality: f64,
    pub frames: u32,
    /// ArUco ID / 角点序号；本检测器恒为 `None`
    pub id_hint: Option<String>,
    /// 主轴方向（像素域，弧度，`[-π/2, π/2]`）：槽/矩形/六边形的长边、十字的一条臂
    pub axis_px: Option<f64>,
    /// 等效半径（像素，圆孔用）
    pub radius_px: Option<f64>,
}

/// 连通域统计（内部用）。
struct Blob {
    area: usize,
    sx: f64,
    sy: f64,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
    border: usize,
    mu20: f64,
    mu02: f64,
    mu11: f64,
}

/// 在一张灰度图里检出指定类型（`kinds` 为空 = 全部支持的类型）。
///
/// 每个连通域只归入**一类**（取判据最贴近的那个），避免同一次检出被重复计数。
pub fn detect(
    gray: &[u8],
    w: u32,
    h: u32,
    kinds: &[FeatureKind],
    cfg: &KindCfg,
) -> Result<Vec<FeatureObs>> {
    ensure!(w > 0 && h > 0, "图像尺寸为零");
    ensure!(
        gray.len() >= (w as usize) * (h as usize),
        "灰度缓冲长度 {} 小于 {}×{}",
        gray.len(),
        w,
        h
    );
    let want_all = kinds.is_empty();
    let want: Vec<FeatureKind> = if want_all { FeatureKind::ALL.to_vec() } else { kinds.to_vec() };
    for k in &want {
        k.supported()?;
    }

    // Otsu 给出的是"前景最大灰度"（本例里正好是黑像素的值），判据用的是严格小于，
    // 所以这里 +1：否则 `gray == thr` 的前景会被整片判成背景。
    let thr = if cfg.threshold == 0 {
        otsu(gray).saturating_add(1)
    } else {
        cfg.threshold
    };
    let blobs = blobs_of(gray, w, h, thr);

    let mut out = Vec::new();
    for b in blobs {
        let a = b.area as f64;
        if b.area < cfg.min_area_px || b.area > cfg.max_area_px {
            continue;
        }
        let perimeter = b.border.max(1) as f64;
        let roundness = 4.0 * std::f64::consts::PI * a / (perimeter * perimeter);
        let bw = (b.max_x - b.min_x + 1) as f64;
        let bh = (b.max_y - b.min_y + 1) as f64;
        if bw <= 0.0 || bh <= 0.0 {
            continue;
        }
        let aspect = bw.max(bh) / bw.min(bh);
        let fill = a / (bw * bh);
        let quality = (roundness.clamp(0.0, 1.0) * fill.clamp(0.0, 1.0)).sqrt();
        if quality < cfg.min_quality {
            continue;
        }
        let (u_px, v_px) = (b.sx / a, b.sy / a);
        // 主轴：二阶中心矩的取向（atan2(2μ11, μ20−μ02)/2）
        let axis = 0.5 * (2.0 * b.mu11).atan2(b.mu20 - b.mu02);

        let Some(kind) = classify(roundness, fill, aspect, cfg.min_roundness, &want) else { continue };
        out.push(FeatureObs {
            kind: kind.token().to_string(),
            u_px,
            v_px,
            quality,
            frames: 1,
            id_hint: None,
            axis_px: kind.has_axis().then_some(axis),
            // 等效半径：圆 / 六边形 / 十字 / 矩形一律取**面积等效圆**，槽取半短边。
            // 非圆特征也必须给一个尺度——缺了它，掩膜只能退回"固定 px/mm + 最小半径"，
            // 大规格紧固件（M6 以上）挖不干净，残留飞点会把工作面顶起来。
            radius_px: Some(if kind == FeatureKind::Slot {
                bw.min(bh) * 0.5
            } else {
                (a / std::f64::consts::PI).sqrt()
            }),
        });
    }
    Ok(out)
}

/// 按矩特征归类；`want` 里没有的类型不返回。
///
/// `min_roundness` 只作用于圆孔（`roundness > 0.82` 那一档）：它是"最严判据"，
/// 低于它的椭圆会被后面的矩形/六边形档接走，所以这个门槛放宽的代价是**别的类型变少**。
fn classify(
    roundness: f64,
    fill: f64,
    aspect: f64,
    min_roundness: f64,
    want: &[FeatureKind],
) -> Option<FeatureKind> {
    let has = |k: FeatureKind| want.contains(&k);
    // 圆：最严的判据放最前，免得被后面的宽判据抢走
    if has(FeatureKind::Hole) && roundness > min_roundness && aspect < 1.25 {
        return Some(FeatureKind::Hole);
    }
    if has(FeatureKind::Slot) && aspect > 2.0 && fill > 0.75 {
        return Some(FeatureKind::Slot);
    }
    if has(FeatureKind::Rect) && fill > 0.88 && aspect <= 2.0 {
        return Some(FeatureKind::Rect);
    }
    if has(FeatureKind::Hex) && (0.70..=0.88).contains(&fill) && aspect < 1.5 {
        return Some(FeatureKind::Hex);
    }
    if has(FeatureKind::Cross) && (0.15..0.45).contains(&fill) && aspect < 1.6 {
        return Some(FeatureKind::Cross);
    }
    None
}

/// 二值化 + 8 连通域，返回每个域的面积/质心/包围盒/边界像素数/二阶矩。
fn blobs_of(gray: &[u8], w: u32, h: u32, thr: u8) -> Vec<Blob> {
    let (wu, hu) = (w as usize, h as usize);
    let mut seen = vec![false; wu * hu];
    let mut out = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..wu * hu {
        if seen[start] || gray[start] >= thr {
            continue;
        }
        // 洪水填充（显式栈，避免递归爆栈）
        stack.clear();
        stack.push(start);
        seen[start] = true;
        let mut area = 0usize;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (u32::MAX, 0u32, u32::MAX, 0u32);
        let mut border = 0usize;
        let (mut sx2, mut sy2, mut sxy) = (0.0_f64, 0.0_f64, 0.0_f64);
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % wu) as u32, (i / wu) as u32);
            area += 1;
            sx += x as f64;
            sy += y as f64;
            sx2 += (x as f64) * (x as f64);
            sy2 += (y as f64) * (y as f64);
            sxy += (x as f64) * (y as f64);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            let mut is_border = false;
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                    is_border = true;
                    continue;
                }
                let ni = ny as usize * wu + nx as usize;
                if gray[ni] >= thr {
                    is_border = true;
                } else if !seen[ni] {
                    seen[ni] = true;
                    stack.push(ni);
                }
            }
            if is_border {
                border += 1;
            }
        }
        // 中心矩由一阶/二阶矩直接算（不二次扫图：bbox 重叠时不会串到隔壁连通域）
        let n = area as f64;
        let (cx, cy) = (sx / n, sy / n);
        out.push(Blob {
            area,
            sx,
            sy,
            min_x,
            max_x,
            min_y,
            max_y,
            border,
            mu20: (sx2 / n - cx * cx).max(0.0),
            mu02: (sy2 / n - cy * cy).max(0.0),
            mu11: sxy / n - cx * cy,
        });
    }
    out
}

/// Otsu 阈值（前景 = 暗）。
fn otsu(gray: &[u8]) -> u8 {
    let mut hist = [0u32; 256];
    for &v in gray {
        hist[v as usize] += 1;
    }
    let total: u32 = gray.len() as u32;
    if total == 0 {
        return 128;
    }
    let sum: f64 = (0..256).map(|i| i as f64 * hist[i] as f64).sum();
    let (mut sum_b, mut w_b, mut best, mut thr) = (0.0_f64, 0u32, -1.0_f64, 128u8);
    for t in 0..256 {
        w_b += hist[t];
        if w_b == 0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0 {
            break;
        }
        sum_b += t as f64 * hist[t] as f64;
        let m_b = sum_b / w_b as f64;
        let m_f = (sum - sum_b) / w_f as f64;
        let between = w_b as f64 * w_f as f64 * (m_b - m_f) * (m_b - m_f);
        if between > best {
            best = between;
            thr = t as u8;
        }
    }
    thr
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 合成一张图：白底 + 一个黑圆，应被认成 `hole`，质心在圆心。
    #[test]
    fn detect_circle_center() {
        let (w, h) = (120u32, 120u32);
        let mut img = vec![230u8; (w * h) as usize];
        let (cx, cy, r) = (60.0_f64, 55.0_f64, 12.0_f64);
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt();
                if d <= r {
                    img[(y * w + x) as usize] = 20;
                }
            }
        }
        let out = detect(&img, w, h, &[], &KindCfg::default()).expect("检测应成功");
        assert_eq!(out.len(), 1, "应只检出一个");
        assert_eq!(out[0].kind, "hole");
        assert!((out[0].u_px - cx).abs() < 1.0, "u={}", out[0].u_px);
        assert!((out[0].v_px - cy).abs() < 1.0, "v={}", out[0].v_px);
        assert!(out[0].radius_px.unwrap() > 9.0);
    }

    /// 合成一个细长条：应被认成 `slot`（长宽比 > 2），且给出轴向。
    #[test]
    fn detect_slot_axis() {
        let (w, h) = (160u32, 120u32);
        let mut img = vec![230u8; (w * h) as usize];
        for y in 55..65u32 {
            for x in 30..130u32 {
                img[(y * w + x) as usize] = 20;
            }
        }
        let out = detect(&img, w, h, &[FeatureKind::Slot], &KindCfg::default()).expect("检测应成功");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].kind, "slot");
        let axis = out[0].axis_px.expect("槽应给轴向");
        assert!(axis.abs() < 0.2, "水平长条主轴应接近 0，实际 {axis}");
    }

    /// 十字：填充率低，应被认成 `cross`，不被圆/矩形抢走。
    #[test]
    fn detect_cross_not_circle() {
        let (w, h) = (120u32, 120u32);
        let mut img = vec![230u8; (w * h) as usize];
        for y in 56..64u32 {
            for x in 30..90u32 {
                img[(y * w + x) as usize] = 20;
            }
        }
        for y in 30..90u32 {
            for x in 56..64u32 {
                img[(y * w + x) as usize] = 20;
            }
        }
        let out = detect(&img, w, h, &[], &KindCfg::default()).expect("检测应成功");
        assert_eq!(out.len(), 1, "十字是一个连通域");
        assert_eq!(out[0].kind, "cross", "fill={}", out[0].quality);
    }

    /// 不支持的两种类型必须显式报错，不能静默返回空表。
    #[test]
    fn unsupported_kinds_are_loud() {
        let img = vec![255u8; 100];
        assert!(detect(&img, 10, 10, &[FeatureKind::Corner], &KindCfg::default()).is_err());
        assert!(detect(&img, 10, 10, &[FeatureKind::Aruco], &KindCfg::default()).is_err());
    }
}
