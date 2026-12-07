//! 常用位姿方程库（位置方程 / 姿态方程）+ 终端交互式选择。
//!
//! 只被 free_pose 模式使用（`interactive::plan_free_pose`），对外路径是
//! `crate::planning::trajectory_lib`。
//!
//! 理论轨迹拆成"位置方程"和"姿态方程"两套**可选闭包**：
//! - 用户在终端里选方程类型、填参数（不占用命令行参数）；
//! - 生成的闭包交给 `generate_trajectory(steps, pos_fn, rot_fn)` 采样；
//! - 采样之后的 IK / 弧长等距 / 限位 / 抽稀 / 重采样 / 滤波 / 校验管线完全不用改。
//!
//! # 设计约定（必须与 `super::generate::generate_trajectory` 一致）
//!
//! - 参数化 `t ∈ [0, 1]`：`t = 0` 必须是**当前起点**，`t = 1` 是方程终点；
//! - 位置方程返回**绝对**世界坐标，单位**米**（与 `Isometry3` 一致）；
//! - 姿态方程接收 `(t, 当前设计位置)`，返回绝对姿态；
//! - 终端里输入的坐标/半径统一用 **mm**（与轨迹文件里的 `pose_mm_deg` 同单位），内部除以 1000；
//! - 角度统一用**度**输入，内部转弧度。
//!
//! # 方程一览
//!
//! - 位置方程：`0` 位置不动（无参数）/ `1` 直线（**方向向量 + 距离**）/
//!   `2` 折线（**逐段方向向量 + 距离**）/ `3` 圆弧（切向+径向+半径+角度）
//! - 姿态方程：`0` 姿态不动（无参数）/ `1` 绕定轴旋转
//!
//! # 扩展方式（新增一种方程只要三步，其余流程完全不动）
//!
//! 1. 给 [`PosEquation`] / [`RotEquation`] 加一个变体；
//! 2. 在 [`PosEquation::ALL`] / [`RotEquation::ALL`] 里加上它，并实现 `title()/token()`；
//! 3. 在 [`select_position_equation`] / [`select_rotation_equation`] 的 `match` 里加一个
//!    "读参数 → 构造闭包" 分支（照抄现有分支的写法即可）。
//!
//! 终端交互、幅值/自旋放缩、采样、IK 之后的所有环节都不需要改。

use anyhow::{Context, bail};
use nalgebra as na;

// 终端输入用 crate 公共辅助（`src/prompt.rs`）。
// 方程选择没有合理默认值，EOF 一律按"取消"处理（`Eof::Cancel`）。
use crate::public::prompt::{self, Eof};

/// 位置方程闭包：`t ∈ [0,1]` → 绝对位置（米）。
pub type PositionFn = Box<dyn Fn(f64) -> na::Vector3<f64>>;
/// 姿态方程闭包：`(t, pos)` → 绝对姿态。
pub type RotationFn = Box<dyn Fn(f64, na::Vector3<f64>) -> na::UnitQuaternion<f64>>;

/// 起点锚定：所有方程都以"规划起点"为基准，保证 `t = 0` 落在当前位姿上。
#[derive(Debug, Clone, Copy)]
pub struct PoseAnchor {
    /// 起点位置（米）
    pub start_pos: na::Vector3<f64>,
    /// 起点姿态
    pub start_rot: na::UnitQuaternion<f64>,
}

impl PoseAnchor {
    pub fn new(start_pos: na::Vector3<f64>, start_rot: na::UnitQuaternion<f64>) -> Self {
        Self { start_pos, start_rot }
    }
}

/// 位置方程种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PosEquation {
    Hold,       // 位置不动：保持起点位置恒定（无参数）
    Line,       // 直线：输入方向向量 + 距离（mm），方向不用归一化，距离带符号（负 = 反向）
    Polyline,   // 折线：逐段输入方向向量 + 距离（mm），每段从上一段的终点出发、段段相接
    Arc,        // 圆弧：输入切向向量（起点前进方向）+ 径向向量（起点指向圆心）+ 半径（mm）+ 圆弧角度（度）
    Goto,       // 绝对点位：输入终点 X,Y,Z（mm），起点 → 终点线性插值（t=1 精确落在该点）
    Helix,      // 螺旋：轴 + 径向 + 半径（mm）+ 螺距（mm/圈）+ 圈数（t=0 落在起点）
}

impl PosEquation {
    pub const ALL: [Self; 6] = [Self::Hold, Self::Line, Self::Polyline, Self::Arc, Self::Goto, Self::Helix];

    /// 终端菜单里的序号（也是 `token()` 的默认值）
    pub fn index(&self) -> usize {
        match self {
            Self::Hold => 0,
            Self::Line => 1,
            Self::Polyline => 2,
            Self::Arc => 3,
            Self::Goto => 4,
            Self::Helix => 5,
        }
    }

    /// 终端里可接受的输入（序号 / 英文 / 中文，大小写不敏感）
    pub fn token(&self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::Line => "line",
            Self::Polyline => "polyline",
            Self::Arc => "arc",
            Self::Goto => "goto",
            Self::Helix => "helix",
        }
    }

    /// 菜单描述（含参数单位）
    pub fn title(&self) -> &'static str {
        match self {
            Self::Hold => "位置不动：保持起点位置恒定（无参数）",
            Self::Line => "直线：输入方向向量 + 距离（mm，正=沿方向，负=反向）",
            Self::Polyline => "折线：逐段输入方向向量 + 距离（mm），段段相接",
            Self::Arc => {
                "圆弧：输入切向向量（起点前进方向）+ 径向向量（起点指向圆心）+ 半径（mm）+ 圆弧角度（度）"
            }
            Self::Goto => "绝对点位：输入终点 X,Y,Z（mm），t=1 精确落在该点（点位硬约束）",
            Self::Helix => {
                "螺旋：输入轴方向 + 径向向量（起点指向圆心）+ 半径（mm）+ 螺距（mm/圈）+ 圈数"
            }
        }
    }

    /// 解析用户输入；不认识返回 `None`（由调用方重新询问或报错）
    pub fn from_input(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "0" | "hold" | "none" | "fixed" | "不动" | "位置不动" | "固定" => Some(Self::Hold),
            "1" | "line" | "直线" => Some(Self::Line),
            "2" | "polyline" | "折线" | "poly" => Some(Self::Polyline),
            "3" | "arc" | "circle" | "圆弧" => Some(Self::Arc),
            "4" | "goto" | "point" | "点位" | "绝对点位" => Some(Self::Goto),
            "5" | "helix" | "螺旋" | "螺旋线" => Some(Self::Helix),
            _ => None,
        }
    }
}

/// 姿态方程种类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotEquation {
    /// 姿态不动：保持起点姿态恒定（无参数）
    Hold,
    /// 绕定轴旋转：输入旋转轴方向向量 + 旋转角度（度）
    AxisAngle,
    /// 绝对姿态：输入终点 R,P,Y（度），起点 → 终点球面插值（t=1 精确落在该姿态）
    Goto,
}

impl RotEquation {
    pub const ALL: [Self; 3] = [Self::Hold, Self::AxisAngle, Self::Goto];

    pub fn index(&self) -> usize {
        match self {
            Self::Hold => 0,
            Self::AxisAngle => 1,
            Self::Goto => 2,
        }
    }

    pub fn token(&self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::AxisAngle => "axis_angle",
            Self::Goto => "goto",
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::Hold => "姿态不动：保持起点姿态恒定（无参数）",
            Self::AxisAngle => "绕定轴旋转：输入旋转轴方向向量 + 旋转角度（度，正值为绕轴逆时针）",
            Self::Goto => "绝对姿态：输入终点 R,P,Y（度），起点 → 终点球面插值（姿态硬约束）",
        }
    }

    pub fn from_input(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "0" | "hold" | "none" | "fixed" | "不动" | "姿态不动" | "固定" => Some(Self::Hold),
            "1" | "axis_angle" | "axis" | "定轴" | "绕定轴旋转" => Some(Self::AxisAngle),
            "2" | "goto" | "姿态点位" | "绝对姿态" => Some(Self::Goto),
            _ => None,
        }
    }
}

fn m_to_mm(v: &na::Vector3<f64>) -> [f64; 3] {
    [v.x * 1000.0, v.y * 1000.0, v.z * 1000.0]
}

// ==========================================================================
// 纯构造器（不读终端）：交互模式与工序展开共用同一套方程
// ==========================================================================

/// 点对点位姿函数：**位置线性插值（lerp）+ 姿态球面插值（slerp）**，`t ∈ [0,1]`。
///
/// `t=0` 恰好是起点位姿、`t=1` 恰好是终点位姿。物理含义：
/// - **位置走直线**（笛卡尔），不是关节空间直线——后者 TCP 会画弧；
/// - **姿态匀角速度转过去**（slerp 保证单位四元数不离开球面、角速度均匀）。
///
/// 这是所有"两点之间走一段"的**唯一**实现：`Goto` 方程、工序的过渡段
/// （`op::straight_poses`）都调它。以前这两处各写了一遍 lerp/slerp（结果相同、容易改歪一处）。
pub fn goto_fn(
    start_pos: na::Vector3<f64>,
    start_rot: na::UnitQuaternion<f64>,
    end_pos: na::Vector3<f64>,
    end_rot: na::UnitQuaternion<f64>,
) -> impl Fn(f64) -> na::Isometry3<f64> {
    move |t: f64| {
        let s = t.clamp(0.0, 1.0);
        na::Isometry3::from_parts(
            na::Translation3::from(start_pos + (end_pos - start_pos) * s),
            start_rot.slerp(&end_rot, s),
        )
    }
}

/// 圆弧方程（纯构造器）：圆心 = `start + radial·r`，沿切向前进 `angle`（rad）。
///
/// - `radial_in`：**起点指向圆心**（不必单位化）；
/// - `tangent_in`：起点前进方向（与径向不垂直时自动投影）；
/// - `t=0` 落在起点，`t=1` 扫过 `angle`。
///
/// 与 [`select_position_equation`] 的 `Arc` 分支是**同一个数学式**，
/// 只是参数由调用方给（工序展开用这个，不走终端问询）。
pub fn arc_fn(
    start: na::Vector3<f64>,
    radial_in: na::Vector3<f64>,
    tangent_in: na::Vector3<f64>,
    radius: f64,
    angle: f64,
) -> anyhow::Result<PositionFn> {
    if radius.abs() < 1e-9 {
        bail!("圆弧半径为 0");
    }
    if angle.abs() < 1e-12 {
        bail!("圆弧角度为 0");
    }
    let radial = radial_in.try_normalize(1e-9).context("圆弧：径向向量长度为 0")?;
    let tangent_in = tangent_in.try_normalize(1e-9).context("圆弧：切向向量长度为 0")?;
    let cos = tangent_in.dot(&radial).clamp(-1.0, 1.0);
    let tangent = (tangent_in - radial * cos)
        .try_normalize(1e-9)
        .context("圆弧：切向与径向平行，无法确定圆弧平面")?;
    let center = start + radial * radius;
    let u = -radial;
    Ok(Box::new(move |t: f64| {
        let th = angle * t.clamp(0.0, 1.0);
        center + u * (radius * th.cos()) + tangent * (radius * th.sin())
    }))
}

/// 螺旋方程（纯构造器）：绕轴前进，每圈沿轴走 `pitch`。
///
/// - `axis_in`：螺旋轴方向（过起点）；
/// - `radial_in`：**起点指向圆心**（会被投影到垂直于轴的平面）；
/// - `t=0` 落在起点，`t=1` 走完 `turns` 圈，轴向位移 = `pitch · turns`。
pub fn helix_fn(
    start: na::Vector3<f64>,
    axis_in: na::Vector3<f64>,
    radial_in: na::Vector3<f64>,
    radius: f64,
    pitch: f64,
    turns: f64,
) -> anyhow::Result<PositionFn> {
    if radius.abs() < 1e-9 {
        bail!("螺旋半径为 0");
    }
    if turns.abs() < 1e-12 {
        bail!("螺旋圈数为 0");
    }
    let axis = na::Unit::try_new(axis_in, 1e-9).context("螺旋：轴方向长度为 0")?;
    let axial_unit = *axis.as_ref();
    // 径向必须垂直于轴（用户给的径向不垂直时投影过去）
    let radial_raw = radial_in - axial_unit * radial_in.dot(&axial_unit);
    let radial = radial_raw
        .try_normalize(1e-9)
        .context("螺旋：径向与轴平行，无法确定起点方位")?;
    let center = start + radial * radius;
    let u = -radial;
    let v = axial_unit.cross(&u);
    let theta = std::f64::consts::TAU * turns;
    let axial = axial_unit * (pitch * turns);
    Ok(Box::new(move |t: f64| {
        let t = t.clamp(0.0, 1.0);
        let th = theta * t;
        center + u * (radius * th.cos()) + v * (radius * th.sin()) + axial * t
    }))
}

/// 三点圆弧（纯构造器）：过 `start → mid → end` 的圆弧，`t = 1` **精确落在 `end`**。
///
/// 与 [`arc_fn`] 的分工：`arc_fn` 用"切向 + 径向 + 半径 + 角度"描述形状（端点由参数算出），
/// 这里直接由三个点定圆——适合"顶点必须落在给定点上"的场合（轮廓圆角、安全绕行）。
/// 三点近共线时报错（那种情形用两段直线代替，不要用大半径去逼近）。
pub fn arc3_fn(
    start: na::Vector3<f64>,
    mid: na::Vector3<f64>,
    end: na::Vector3<f64>,
) -> anyhow::Result<PositionFn> {
    let ab = mid - start;
    let ac = end - start;
    let n0 = ab
        .cross(&ac)
        .try_normalize(1e-9)
        .context("三点圆弧：三点近共线，无法确定圆弧平面")?;
    // 圆心：解 (o−a)·ab = |ab|²/2、(o−a)·ac = |ac|²/2
    let (aa, bb, cc) = (ab.dot(&ab), ab.dot(&ac), ac.dot(&ac));
    let det = aa * cc - bb * bb;
    if det.abs() < 1e-18 {
        bail!("三点圆弧：三点近共线（行列式 {det:.3e}）");
    }
    let alpha = cc * (aa - bb) / (2.0 * det);
    let beta = aa * (cc - bb) / (2.0 * det);
    let center = start + ab * alpha + ac * beta;
    let radius = (start - center).norm();
    if radius < 1e-9 {
        bail!("三点圆弧：半径为 0");
    }
    let u = (start - center) / radius;
    let w = (mid - center) / radius;
    let v0 = (end - center) / radius;
    // 以 n0 为正向的角度（0..TAU）
    let ang = |x: &na::Vector3<f64>, y: &na::Vector3<f64>| -> f64 {
        let s = n0.dot(&x.cross(y));
        let c = x.dot(y).clamp(-1.0, 1.0);
        let t = s.atan2(c);
        if t <= 0.0 { t + std::f64::consts::TAU } else { t }
    };
    let theta0 = ang(&u, &v0);
    let phi0 = ang(&u, &w);
    // mid 必须落在 (0, theta) 里；落在后面说明三点绕向与 n0 相反 → 翻法向
    let (n, theta) = if phi0 > theta0 {
        (-n0, std::f64::consts::TAU - theta0)
    } else {
        (n0, theta0)
    };
    let v = n.cross(&u);
    Ok(Box::new(move |t: f64| {
        let th = theta * t.clamp(0.0, 1.0);
        center + u * (radius * th.cos()) + v * (radius * th.sin())
    }))
}

/// 折线 + 圆角复合路径（纯构造器）：按**总弧长**参数化，`t = 0` 起点、`t = 1` 终点。
///
/// - `points`：折线顶点（米）；
/// - `fillet`：圆角上限（米）。每个内部顶点用圆弧倒角，切点距离受相邻段长限制（最多吃掉 45%），
///   所以实际半径 = 切点距离 × tan(夹角/2)，不会超过相邻段长的一半。
///
/// 圆角与直线**切向连续**（C1），整条路径可以一段走完、不在拐角停车；
/// 近共线的顶点不做圆角（直接连直线）。
///
/// 返回 `(位置闭包, 段边界处的 t 值)`：第二位给采样器用——把顶点插进等距采样里，
/// 否则折角落在两个采样点之间时会被弦切掉最多 `step/2`。
pub fn path_fn(
    points: &[na::Vector3<f64>],
    fillet: f64,
) -> anyhow::Result<(PositionFn, Vec<f64>)> {
    if points.len() < 2 {
        bail!("复合路径至少要 2 个点（给了 {} 个）", points.len());
    }
    let fillet = fillet.max(0.0);

    /// 路径段（直线 / 圆弧），闭包按弧长在其中查找。
    #[derive(Clone)]
    enum Piece {
        Line {
            a: na::Vector3<f64>,
            b: na::Vector3<f64>,
            len: f64,
        },
        Arc {
            center: na::Vector3<f64>,
            u: na::Vector3<f64>,
            n: na::Vector3<f64>,
            r: f64,
            theta: f64,
            len: f64,
        },
    }

    let mut pieces: Vec<Piece> = Vec::new();
    let mut acc = 0.0_f64;
    let mut cursor = points[0];
    let mut marks: Vec<f64> = Vec::new(); // 段边界（顶点）处的累积弧长

    // 单个顶点的圆角参数：算不出来（近共线 / 切点退化）就返回 None，退回尖角直连
    let corner = |p: na::Vector3<f64>, prev: na::Vector3<f64>, next: na::Vector3<f64>| -> Option<(
        na::Vector3<f64>,
        na::Vector3<f64>,
        na::Vector3<f64>,
        na::Vector3<f64>,
        na::Vector3<f64>,
        f64,
        f64,
    )> {
        let u = (prev - p).try_normalize(1e-9)?;
        let w = (next - p).try_normalize(1e-9)?;
        if fillet < 1e-12 {
            return None; // 没有圆角要求：按尖角直连
        }
        let phi = u.dot(&w).clamp(-1.0, 1.0).acos();
        if (std::f64::consts::PI - phi).abs() < 1e-6 {
            return None;
        }
        let d = fillet
            .min(0.45 * (prev - p).norm())
            .min(0.45 * (next - p).norm());
        if d < 1e-12 {
            return None;
        }
        let r = d * (phi * 0.5).tan();
        let q1 = p + u * d;
        let q2 = p + w * d;
        let bis = (u + w).try_normalize(1e-9)?;
        let center = p + bis * (d / (phi * 0.5).cos());
        let theta = std::f64::consts::PI - phi;
        let mut n = u.cross(&w).try_normalize(1e-9)?;
        let u_arc = (q1 - center) / r;
        let check = center + (u_arc * theta.cos() + n.cross(&u_arc) * theta.sin()) * r;
        if (check - q2).norm() > 1e-6 {
            n = -n;
        }
        Some((q1, q2, center, u_arc, n, r, theta))
    };

    for i in 1..points.len() - 1 {
        let p = points[i];
        match corner(p, points[i - 1], points[i + 1]) {
            Some((q1, q2, center, u_arc, n, r, theta)) => {
                // 直线：cursor → 切点 q1
                let l1 = (q1 - cursor).norm();
                if l1 > 1e-12 {
                    pieces.push(Piece::Line {
                        a: cursor,
                        b: q1,
                        len: l1,
                    });
                    acc += l1;
                    marks.push(acc);
                }
                // 圆弧：q1 → 切点 q2
                let l_arc = r * theta;
                if l_arc > 1e-12 {
                    pieces.push(Piece::Arc {
                        center,
                        u: u_arc,
                        n,
                        r,
                        theta,
                        len: l_arc,
                    });
                    acc += l_arc;
                    marks.push(acc);
                }
                cursor = q2;
            }
            None => {
                // 尖角：直接从 cursor 连到本顶点（不能跳过它，否则折线会被拉直）
                let l = (p - cursor).norm();
                if l > 1e-12 {
                    pieces.push(Piece::Line {
                        a: cursor,
                        b: p,
                        len: l,
                    });
                    acc += l;
                    marks.push(acc);
                }
                cursor = p;
            }
        }
    }
    // 收尾直线：cursor → 末点
    let last = *points.last().unwrap();
    let l_end = (last - cursor).norm();
    if l_end > 1e-12 {
        pieces.push(Piece::Line {
            a: cursor,
            b: last,
            len: l_end,
        });
        acc += l_end;
        marks.push(acc);
    }
    if pieces.is_empty() {
        bail!("复合路径长度为 0（所有点重合）");
    }
    let total = acc.max(1e-12);
    let keys: Vec<f64> = marks.iter().map(|s| (s / total).clamp(0.0, 1.0)).collect();

    Ok((
        Box::new(move |t: f64| {
            let s = t.clamp(0.0, 1.0) * total;
            let mut base = 0.0_f64;
            for pc in &pieces {
                let len = match pc {
                    Piece::Line { len, .. } => *len,
                    Piece::Arc { len, .. } => *len,
                };
                if s <= base + len + 1e-12 {
                    let f = ((s - base) / len).clamp(0.0, 1.0);
                    return match pc {
                        Piece::Line { a, b, .. } => *a + (*b - *a) * f,
                        Piece::Arc {
                            center,
                            u,
                            n,
                            r,
                            theta,
                            ..
                        } => {
                            let th = *theta * f;
                            *center + (*u * th.cos() + n.cross(u) * th.sin()) * *r
                        }
                    };
                }
                base += len;
            }
            last
        }),
        keys,
    ))
}

// ==========================================================================
// 位置方程
// ==========================================================================

/// 交互式选择位置方程，返回可直接交给 `generate_trajectory` 的闭包。
///
/// 流程：选方程类型 → 填方程参数 → 填"位置幅值放缩"（默认 1.0）→ 构造闭包。
/// 序号 0（位置不动）没有参数、也不询问幅值放缩。
///
/// **位置幅值放缩**是相对"起点 → 方程点"的位移缩放（`t=0` 恒等于起点），
pub fn select_position_equation(anchor: &PoseAnchor) -> anyhow::Result<PositionFn> {
    let start_mm = m_to_mm(&anchor.start_pos);
    println!("当前位置（起点）：X={:.1}mm, Y={:.1}mm, Z={:.1}mm", start_mm[0], start_mm[1], start_mm[2]);

    let kind = prompt::choice(
        "请选择【位置方程】：",
        &PosEquation::ALL,
        PosEquation::from_input,
        |e| e.index(),
        |e| e.title(),
    )?;

    let start = anchor.start_pos;
    let anchor_rot = anchor.start_rot;
    // 每个分支只做两件事：读参数、返回闭包。新增方程照抄一个分支即可。
    match kind {
        PosEquation::Hold => {
            println!(
                "  位置方程：位置不动（恒定 = 起点 X={:.2}mm, Y={:.2}mm, Z={:.2}mm，无参数）",
                start_mm[0], start_mm[1], start_mm[2]
            );
            return Ok(Box::new(move |_t: f64| start));
        }
        PosEquation::Line => {
            // 输入是"方向向量 + 距离"：方向向量只取单位方向（无需归一化），距离带符号（负 = 沿反方向）。
            let dir = prompt::vec3(
                "直线方向向量（起点前进方向，无需归一化，如 1,0,0）",
                [1.0, 0.0, 0.0], Eof::Cancel,
            )?;
            let distance_mm = prompt::number("直线距离（mm，正 = 沿方向，负 = 反向）", 100.0, Eof::Cancel)?;
            let dir_raw = na::Vector3::new(dir[0], dir[1], dir[2]);
            let Some(dir_unit) = dir_raw.try_normalize(1e-9) else {
                bail!("方向向量长度为 0，无法确定直线的前进方向");
            };
            if distance_mm.abs() < 1e-6 {
                bail!("直线距离为 0，无法生成轨迹（若想位置不动，请选择位置方程 0）");
            }
            // 终点只用于打印与幅值放缩的基准，实际闭包沿 `delta` 线性推进
            let delta_raw = dir_unit * (distance_mm / 1000.0);
            let end = start + delta_raw;
            println!(
                "  直线：方向 ({:.3}, {:.3}, {:.3})，距离 {:.1}mm → 终点 X={:.1}mm, Y={:.1}mm, Z={:.1}mm",
                dir_unit.x,
                dir_unit.y,
                dir_unit.z,
                distance_mm,
                end.x * 1000.0,
                end.y * 1000.0,
                end.z * 1000.0
            );
            // 幅值放缩放在参数之后询问
            let scale = prompt::number("位置幅值放缩", 1.0, Eof::Cancel)?;
            let delta = delta_raw * scale;
            if delta.norm() < 1e-9 {
                bail!("位置幅值放缩后的位移为 0（放缩 {:.3}），无法生成轨迹", scale);
            }
            println!(
                "  实际位移 {:.1}mm（距离 {:.1}mm × 放缩 {:.3}）",
                delta.norm() * 1000.0,
                distance_mm,
                scale
            );
            return Ok(Box::new(move |t: f64| start + delta * t.clamp(0.0, 1.0)));
        }
        PosEquation::Polyline => {
            // 输入是"每段方向向量 + 距离"：每段从上一段的终点出发，方向向量只取单位方向，距离带符号。
            let count = prompt::positive_int("折线段数（每段：方向向量 + 距离）", 3, Eof::Cancel)?;
            let mut pts: Vec<na::Vector3<f64>> = Vec::with_capacity(count + 1);
            pts.push(start);
            let mut total_mm = 0.0_f64;
            for i in 0..count {
                let dir = prompt::vec3(
                    &format!("第 {} 段方向向量（无需归一化）", i + 1),
                    [1.0, 0.0, 0.0], Eof::Cancel,
                )?;
                let distance_mm = prompt::number(
                    &format!("第 {} 段距离（mm，正 = 沿方向，负 = 反向）", i + 1),
                    50.0, Eof::Cancel,
                )?;
                let dir_raw = na::Vector3::new(dir[0], dir[1], dir[2]);
                let Some(dir_unit) = dir_raw.try_normalize(1e-9) else {
                    bail!("第 {} 段方向向量长度为 0，无法确定前进方向", i + 1);
                };
                if distance_mm.abs() < 1e-6 {
                    bail!("第 {} 段距离为 0，无法生成轨迹", i + 1);
                }
                let from = *pts.last().expect("pts 至少有起点");
                let to = from + dir_unit * (distance_mm / 1000.0);
                println!(
                    "    第 {} 段：({:.1}, {:.1}, {:.1})mm → ({:.1}, {:.1}, {:.1})mm，段长 {:.1}mm",
                    i + 1,
                    from.x * 1000.0,
                    from.y * 1000.0,
                    from.z * 1000.0,
                    to.x * 1000.0,
                    to.y * 1000.0,
                    to.z * 1000.0,
                    distance_mm.abs()
                );
                total_mm += distance_mm.abs();
                pts.push(to);
            }
            let scale = prompt::number("位置幅值放缩", 1.0, Eof::Cancel)?;
            let segs = pts.len() - 1;
            println!(
                "  折线共 {} 段，总长 {:.1}mm（{} 个点，含起点）",
                segs,
                total_mm,
                pts.len()
            );
            return Ok(Box::new(move |t: f64| {
                if segs == 0 {
                    return start;
                }
                // t ∈ [0,1] 均分到各段（等参，不按段长；弧长均距由后续 resample_poses_by_arc 负责）
                let u = (t.clamp(0.0, 1.0) * segs as f64).min(segs as f64);
                let mut i = u.floor() as usize;
                if i >= segs {
                    i = segs - 1;
                }
                let r = u - i as f64;
                // `pts[0]` 就是起点，所以第 i 段是 pts[i] → pts[i + 1]
                let p0 = pts[i];
                let p1 = pts[i + 1];
                let p = p0 + (p1 - p0) * r;
                start + (p - start) * scale
            }));
        }
        // 圆弧由"切向向量 + 径向向量 + 半径 + 圆弧角度"四参数描述：
        // - 切向向量：起点处的前进方向（圆上一点的速度方向，必与半径垂直）；
        // - 径向向量：起点指向圆心（决定圆心方位：圆心 = 起点 + 径向单位向量 × 半径）；
        // - 半径（mm）：起点到圆心的距离；
        // - 圆弧角度（度）：沿切向前进方向扫过的圆心角（正值见下方参数化）。
        // 参数化 P(t) = C + u·(r·cosθ) + t̂·(r·sinθ)，θ = 圆弧角度 × t，u = -径向单位向量，
        // 于是 P(0) = 起点，且 dP/dθ|₀ = t̂（切线方向 = 用户给的切向），角度为正即沿切向前进。
        PosEquation::Arc => {
            let tangent_mm = prompt::vec3(
                "切向向量（起点前进方向，无需归一化，如 0,1,0）",
                [0.0, 1.0, 0.0], Eof::Cancel,
            )?;
            let radial_mm = prompt::vec3(
                "径向向量（起点指向圆心，无需归一化，如 -1,0,0）",
                [-1.0, 0.0, 0.0], Eof::Cancel,
            )?;
            let radius_mm = prompt::number("半径（mm）", 100.0, Eof::Cancel)?;
            let angle_deg = prompt::number("圆弧角度（度，正值沿切向前进方向）", 90.0, Eof::Cancel)?;
            if radius_mm.abs() < 1e-3 {
                bail!("圆弧半径为 0，无法生成轨迹");
            }
            if angle_deg.abs() < 1e-6 {
                bail!("圆弧角度为 0，轨迹退化为一个点（若想位置不动，请选择位置方程 0）");
            }
            if radius_mm < 0.0 {
                println!("  ! 半径输入为负（{:.1}mm），已按绝对值处理", radius_mm);
            }
            let radius = radius_mm.abs() / 1000.0;
            let angle = angle_deg.to_radians();

            let tangent_raw = na::Vector3::new(tangent_mm[0], tangent_mm[1], tangent_mm[2]);
            let radial_raw = na::Vector3::new(radial_mm[0], radial_mm[1], radial_mm[2]);
            let Some(radial_dir) = radial_raw.try_normalize(1e-9) else {
                bail!("径向向量长度为 0，无法确定圆心方向");
            };
            let Some(tangent_in) = tangent_raw.try_normalize(1e-9) else {
                bail!("切向向量长度为 0，无法确定圆弧的前进方向");
            };
            // 圆上一点的速度与半径垂直：切向与径向不垂直时，把切向投影到垂直于径向的平面。
            let cos_angle = tangent_in.dot(&radial_dir).clamp(-1.0, 1.0);
            let Some(tangent) = (tangent_in - radial_dir * cos_angle).try_normalize(1e-9) else {
                bail!("切向向量与径向向量平行（夹角 0° 或 180°），无法确定圆弧所在平面");
            };
            if cos_angle.abs() > 1e-3 {
                println!(
                    "  ! 切向与径向夹角 {:.2}°（并非 90°），已把切向投影到垂直于径向的平面",
                    cos_angle.acos().to_degrees()
                );
            }

            // 圆心 = 起点 + 径向方向 × 半径；径向向量本身就是"起点指向圆心"
            let center = start + radial_dir * radius;
            // 起点相对圆心的方向（径向的反方向），即圆弧参数化在 t=0 的相位
            let u = -radial_dir;
            // 圆弧平面法向（右手定则：角度为正时绕该轴向前进）
            let axis = u.cross(&tangent);
            println!(
                "  圆心 ({:.1}, {:.1}, {:.1})mm | 半径 {:.1}mm | 圆弧角度 {:.1}° | 弧长 {:.1}mm",
                center.x * 1000.0,
                center.y * 1000.0,
                center.z * 1000.0,
                radius * 1000.0,
                angle_deg,
                radius * angle.abs() * 1000.0
            );
            println!(
                "  圆弧平面：径向 ({:.3}, {:.3}, {:.3})，切向 ({:.3}, {:.3}, {:.3})，法向 ({:.3}, {:.3}, {:.3})",
                radial_dir.x, radial_dir.y, radial_dir.z,
                tangent.x, tangent.y, tangent.z,
                axis.x, axis.y, axis.z
            );
            let scale = prompt::number("位置幅值放缩", 1.0, Eof::Cancel)?;
            // 与纯构造器共用同一个数学式（`arc_fn`），交互层只多做一次幅值放缩
            let f = arc_fn(start, radial_dir, tangent, radius, angle)?;
            return Ok(Box::new(move |t: f64| {
                let raw = f(t);
                start + (raw - start) * scale
            }));
        }
        // 绝对点位：t=1 **精确**落在给定点，不做幅值放缩（点位是硬约束）。
        // 这是"点位驱动"的方程，与上面四种"形状驱动"的方程互补：
        // 工序/装配这类必须落到具体坐标的场合只能用这个。
        PosEquation::Goto => {
            let xyz = prompt::vec3(
                "终点位置 X,Y,Z（绝对坐标，mm）",
                start_mm,
                Eof::Cancel,
            )?;
            let end = na::Vector3::new(xyz[0] / 1000.0, xyz[1] / 1000.0, xyz[2] / 1000.0);
            let delta = end - start;
            if delta.norm() < 1e-9 {
                bail!("终点与起点重合（X={:.2}, Y={:.2}, Z={:.2} mm），无法生成轨迹", xyz[0], xyz[1], xyz[2]);
            }
            println!(
                "  绝对点位：起点 → ({:.1}, {:.1}, {:.1}) mm，位移 {:.1} mm",
                xyz[0],
                xyz[1],
                xyz[2],
                delta.norm() * 1000.0
            );
            // 姿态不变（姿态由**姿态方程**单独决定），所以这里起终姿态都传起点姿态
            let f = goto_fn(start, anchor_rot, end, anchor_rot);
            return Ok(Box::new(move |t: f64| f(t).translation.vector));
        }
        // 螺旋：绕轴前进，每圈沿轴走 `pitch`（与 `arc_fn` 同一套参数化，多一个轴向分量）
        PosEquation::Helix => {
            let axis_mm = prompt::vec3(
                "螺旋轴方向向量（过起点，无需归一化，如 0,0,1）",
                [0.0, 0.0, 1.0],
                Eof::Cancel,
            )?;
            let radial_mm = prompt::vec3(
                "径向向量（起点指向圆心，无需归一化，如 -1,0,0）",
                [-1.0, 0.0, 0.0],
                Eof::Cancel,
            )?;
            let radius_mm = prompt::number("半径（mm）", 10.0, Eof::Cancel)?;
            let pitch_mm = prompt::number("螺距（mm/圈，正 = 沿轴前进）", 2.0, Eof::Cancel)?;
            let turns = prompt::number("圈数（正数 = 绕轴正向）", 3.0, Eof::Cancel)?;
            if radius_mm.abs() < 1e-3 {
                bail!("螺旋半径为 0，无法生成轨迹");
            }
            if turns.abs() < 1e-6 {
                bail!("螺旋圈数为 0，轨迹退化为一点（若想位置不动，请选择方程 0）");
            }
            println!(
                "  螺旋：半径 {:.1}mm，螺距 {:.1}mm/圈，{:.2} 圈，轴向 {:.1}mm",
                radius_mm,
                pitch_mm,
                turns,
                pitch_mm * turns
            );
            return helix_fn(
                start,
                na::Vector3::new(axis_mm[0], axis_mm[1], axis_mm[2]),
                na::Vector3::new(radial_mm[0], radial_mm[1], radial_mm[2]),
                radius_mm.abs() / 1000.0,
                pitch_mm / 1000.0,
                turns,
            );
        }
    }
}

// ==========================================================================
// 姿态方程
// ==========================================================================

/// 交互式选择姿态方程，返回可直接交给 `generate_trajectory` 的闭包。
/// 流程：选方程类型 → 填方程参数 → 填"姿态自旋放缩"（默认 1.0）→ 构造闭包。
/// 序号 0（姿态不动）没有参数、也不询问自旋放缩。
/// **姿态自旋放缩**乘在用户给定的旋转角度上。
pub fn select_rotation_equation(anchor: &PoseAnchor) -> anyhow::Result<RotationFn> {
    let start_rot = anchor.start_rot;

    let kind = prompt::choice(
        "请选择【姿态方程】：",
        &RotEquation::ALL,
        RotEquation::from_input,
        |e| e.index(),
        |e| e.title(),
    )?;

    match kind {
        // 姿态不动：恒定返回起点姿态，无参数、也不问自旋放缩
        RotEquation::Hold => {
            println!("  姿态方程：姿态不动（恒定 = 起点姿态，无参数）");
            Ok(Box::new(move |_t: f64, _pos: na::Vector3<f64>| start_rot))
        }
        RotEquation::AxisAngle => {
            let axis_mm = prompt::vec3("旋转轴方向向量（无需归一化，如 0,0,1）", [0.0, 0.0, 1.0], Eof::Cancel)?;
            let angle_deg = prompt::number("旋转角度（度）", 90.0, Eof::Cancel)?;
            let axis_raw = na::Vector3::new(axis_mm[0], axis_mm[1], axis_mm[2]);
            let Some(axis_unit) = na::Unit::try_new(axis_raw, 1e-9) else {
                bail!("旋转轴方向向量长度为 0，无法确定旋转");
            };
            let spin = prompt::number("姿态自旋放缩", 1.0, Eof::Cancel)?;
            let total = angle_deg.to_radians() * spin;
            println!(
                "  姿态：绕 ({:.3}, {:.3}, {:.3}) 旋转 {:.2}°（角度 {}° × 自旋放缩 {}）",
                axis_unit.x,
                axis_unit.y,
                axis_unit.z,
                total.to_degrees(),
                angle_deg,
                spin
            );
            Ok(Box::new(move |t: f64, _pos: na::Vector3<f64>| {
                start_rot * na::UnitQuaternion::from_axis_angle(&axis_unit, total * t.clamp(0.0, 1.0))
            }))
        }
        // 绝对姿态：t=1 精确落在给定 R,P,Y（与轨迹文件 `pose_mm_deg` 同一口径）。
        RotEquation::Goto => {
            // 起点的 R,P,Y 只作默认值显示（`euler_angles` 是 ZYX 外旋，与工具表同口径）
            let (roll0, pitch0, yaw0) = start_rot.euler_angles();
            let rpy = prompt::vec3(
                "终点姿态 R,P,Y（度，ZYX 欧拉角，与轨迹文件 pose_mm_deg 同口径）",
                [roll0.to_degrees(), pitch0.to_degrees(), yaw0.to_degrees()],
                Eof::Cancel,
            )?;
            let end_rot = na::UnitQuaternion::from_euler_angles(
                rpy[0].to_radians(),
                rpy[1].to_radians(),
                rpy[2].to_radians(),
            );
            println!(
                "  绝对姿态：({:.2}, {:.2}, {:.2})°，转角 {:.2}°",
                rpy[0],
                rpy[1],
                rpy[2],
                (end_rot * start_rot.inverse()).angle().to_degrees()
            );
            Ok(Box::new(move |t: f64, _pos: na::Vector3<f64>| {
                start_rot.slerp(&end_rot, t.clamp(0.0, 1.0))
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 直线方程在 `t=0/1` 处必须等于起点/终点，且幅值放缩只是缩放相对位移
    #[test]
    fn line_equation_endpoints() {
        let start = na::Vector3::new(0.3, 0.0, 0.4);
        let end = na::Vector3::new(0.5, 0.0, 0.4);
        let delta = end - start;
        let f = move |t: f64| start + delta * t;
        assert!((f(0.0) - start).norm() < 1e-12);
        assert!((f(1.0) - end).norm() < 1e-12);
        assert!(((f(1.0) - start).norm() - 0.2).abs() < 1e-12);
    }

    /// 圆弧方程 `t=0` 必须落在起点（径向距离等于半径时），且 `t=1` 的转角等于给定圆心角
    #[test]
    fn arc_equation_start_and_angle() {
        let start = na::Vector3::new(0.4, 0.0, 0.3);
        let center = na::Vector3::new(0.3, 0.0, 0.3);
        let n_hat = na::Vector3::new(0.0, 0.0, 1.0);
        let v = start - center;
        let radial = v - n_hat * v.dot(&n_hat);
        let u_hat = radial.try_normalize(1e-12).unwrap();
        let w_hat = n_hat.cross(&u_hat);
        let radius = 0.1_f64;
        let angle = std::f64::consts::FRAC_PI_2;
        let f = move |t: f64| {
            let theta = angle * t;
            center + u_hat * (radius * theta.cos()) + w_hat * (radius * theta.sin())
        };
        assert!((f(0.0) - start).norm() < 1e-12);
        // 90° 之后应到 (center.x, start.y + 0.1, z)
        assert!((f(1.0) - na::Vector3::new(0.3, 0.1, 0.3)).norm() < 1e-9);
    }

    /// 三点圆弧：`t=0/1` 精确落在起终点，半程落在中点上
    #[test]
    fn arc3_hits_three_points() {
        let start = na::Vector3::new(0.1, 0.0, 0.2);
        let mid = na::Vector3::new(0.0, 0.1, 0.2);
        let end = na::Vector3::new(-0.1, 0.0, 0.2);
        let f = arc3_fn(start, mid, end).expect("三点应能定圆");
        assert!((f(0.0) - start).norm() < 1e-12, "t=0 必须是起点");
        assert!((f(1.0) - end).norm() < 1e-9, "t=1 必须是终点");
        assert!((f(0.5) - mid).norm() < 1e-9, "半程必须是中点");
        let center = na::Vector3::new(0.0, 0.0, 0.2);
        assert!(((f(0.25) - center).norm() - 0.1).abs() < 1e-9, "必须共圆");
    }

    /// 复合路径：端点精确、段边界落在拐点附近、无圆角时退化成折线（不跳过顶点）
    #[test]
    fn path_fn_hits_vertices() {
        let pts = vec![
            na::Vector3::new(0.0, 0.0, 0.0),
            na::Vector3::new(0.1, 0.0, 0.0),
            na::Vector3::new(0.1, 0.1, 0.0),
        ];
        let (f, keys) = path_fn(&pts, 0.01).expect("应能构造圆角路径");
        assert!((f(0.0) - pts[0]).norm() < 1e-12);
        assert!((f(1.0) - pts[2]).norm() < 1e-9);
        assert!(!keys.is_empty(), "圆角应产出段边界 t");
        for &k in keys.iter().filter(|k| **k < 0.999) {
            let d = (f(k) - pts[1]).norm();
            assert!(d < 0.02, "段边界应靠近拐点（{d:.4}）");
        }
        // fillet = 0 → 尖角折线：中间顶点必须真的被经过
        let (g, _) = path_fn(&pts, 0.0).expect("尖角路径");
        let best = (0..=200)
            .map(|i| (g(i as f64 / 200.0) - pts[1]).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(best < 0.01, "尖角路径必须经过中间顶点（最近 {best:.4}）");
    }
}
