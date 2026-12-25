//! 自碰撞检查（简化几何）。
//!
//! 几何模型：
//! - **工具**：沿工具 Z 轴、半径 **100 mm** 的圆柱；轴线 = 法兰原点 → 工具原点
//!   （Z 偏移就是 `ToolFrame` 的平移，XY 不单独建模，统一按半径 100mm 的圆柱）；
//! - **机械臂连杆**：相邻 joint 原点连线的胶囊，半径 `ARM_RADIUS_M`（60 mm，保守）；
//! - 只查**工具 vs 非末端连杆**：工具与最后两段连杆共享腕部/法兰，天然重叠不算碰撞。
//!
//! 判据：两胶囊轴线的最短距离 `< r1 + r2` → 侵入；`clearance = 距离 − r1 − r2`（米）。
//! 轨迹按 `stride` 抽样（每点一次 FK 会慢，stride=10 已能发现大范围碰撞）。
//!
//! **注意**：这是几何近似，不是 Bullet 的真实碰撞检测。半径取保守值，
//! 命中时先按"降速 / 改姿态 / 改工具"处理，再考虑细化模型（如从 URDF 读碰撞形状）。

use nalgebra as na;

use crate::kernel::kinematics::KinematicsSolver;
use crate::tool::frame::ToolFrame;

/// 工具圆柱半径：XY 简单抽象为 100mm（用户指定）。
pub const TOOL_RADIUS_M: f64 = 0.1;
/// 机械臂连杆胶囊半径（保守值）。
pub const ARM_RADIUS_M: f64 = 0.06;

/// 胶囊：线段 `a→b` + 半径。
#[derive(Debug, Clone, Copy)]
pub struct Capsule {
    pub a: na::Vector3<f64>,
    pub b: na::Vector3<f64>,
    pub radius: f64,
}

impl Capsule {
    pub fn new(a: na::Vector3<f64>, b: na::Vector3<f64>, radius: f64) -> Self {
        Self { a, b, radius }
    }

    /// 两胶囊的间隙（米）。**负值 = 侵入深度**。
    pub fn clearance(&self, other: &Capsule) -> f64 {
        segment_distance(self.a, self.b, other.a, other.b) - self.radius - other.radius
    }
}

/// 两线段的最短距离（Ericson《Real-Time Collision Detection》§5.1.9，参数夹紧到 [0,1]）。
pub fn segment_distance(
    p1: na::Vector3<f64>,
    q1: na::Vector3<f64>,
    p2: na::Vector3<f64>,
    q2: na::Vector3<f64>,
) -> f64 {
    const EPS: f64 = 1e-12;
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(&d1);
    let e = d2.dot(&d2);
    let f = d2.dot(&r);
    if a <= EPS && e <= EPS {
        return r.norm();
    }
    let mut s: f64;
    let mut t: f64;
    if a <= EPS {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(&r);
        if e <= EPS {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(&d2);
            let denom = a * e - b * b;
            s = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    (c1 - c2).norm()
}

/// 抽样检查自碰撞（工具 vs 非末端连杆）。返回每个命中点的描述（空 = 无碰撞）。
///
/// `traj` 是关节序列（rad），`stride` 是抽样步长（≥1）。
/// 返回的是**人类可读的明细**，不做失败判定：命中只说明"几何上侵入"，
/// 由调用方（`interactive::verify_segment`）决定继续还是重新生成。
/// 命中累计到 20 处即停止扫描，末条会带"停止扫描"提示。
pub fn inspect_self_collision(
    traj: &[[f64; 6]],
    tool: &ToolFrame,
    solver: &mut KinematicsSolver,
    stride: usize,
) -> Vec<String> {
    // 工具坐标系 = 法兰（不加载工具）时没有"工具圆柱"，跳过——否则半径 100mm 的球
    // 会与腕部连杆天然重叠，全是误报。
    if tool.is_identity() {
        return Vec::new();
    }
    let stride = stride.max(1);
    let mut hits = Vec::new();
    // 连杆胶囊表在循环外分配一次、每点 `clear()` 复用：一次检查有几百个采样点，
    // 每点重建一个 `Vec` 只是给分配器添堵。
    let mut caps: Vec<Capsule> = Vec::with_capacity(16);
    for (k, q) in traj.iter().enumerate().step_by(stride) {
        let (frames, ee) = match solver.link_frames(q) {
            Ok(v) => v,
            Err(e) => {
                hits.push(format!("第 {} 点：FK 失败（{e}）", k + 1));
                continue;
            }
        };
        // 工具圆柱：法兰原点 → 工具原点（沿工具 Z 轴偏移）
        let flange = crate::public::geom::IsoM(frames[ee]);
        let tool_origin = tool.to_tool(&flange).translation();
        let tool_cap = Capsule::new(flange.translation(), tool_origin, TOOL_RADIUS_M);

        // 连杆胶囊：基座原点 → link0 → … → 法兰
        caps.clear();
        let mut prev = na::Vector3::zeros();
        for f in frames.iter() {
            let p = f.translation.vector;
            caps.push(Capsule::new(prev, p, ARM_RADIUS_M));
            prev = p;
        }
        // 只查非末端连杆：腕部 2 段（caps[ee-2..]）与工具天然重叠——法兰处的工具球 R100
        // 与腕部连杆本来就只有百毫米级距离，固定会"侵入"几毫米；从肘部往前才是有意义的检查。
        let wrist_from = ee.saturating_sub(2);
        for (li, cap) in caps.iter().enumerate() {
            if li >= wrist_from {
                continue;
            }
            let clearance = tool_cap.clearance(cap);
            if clearance < 0.0 {
                hits.push(format!(
                    "第 {} 点：工具圆柱(R=100mm) 与连杆 {} 侵入 {:.1}mm",
                    k + 1,
                    li + 1,
                    -clearance * 1000.0
                ));
            }
        }
        if hits.len() >= 20 {
            hits.push(format!("……命中已超过 20 处，停止扫描（stride={stride}）"));
            break;
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_distance_parallel() {
        let a = na::Vector3::new(0.0, 0.0, 0.0);
        let b = na::Vector3::new(1.0, 0.0, 0.0);
        let c = na::Vector3::new(0.0, 0.5, 0.0);
        let d = na::Vector3::new(1.0, 0.5, 0.0);
        let dist = segment_distance(a, b, c, d);
        assert!((dist - 0.5).abs() < 1e-9, "dist = {dist}");
    }

    #[test]
    fn segment_distance_crossing() {
        let dist = segment_distance(
            na::Vector3::new(-1.0, 0.0, 0.0),
            na::Vector3::new(1.0, 0.0, 0.0),
            na::Vector3::new(0.0, -1.0, 0.0),
            na::Vector3::new(0.0, 1.0, 0.0),
        );
        assert!(dist < 1e-9, "dist = {dist}");
    }

    #[test]
    fn capsule_clearance_zero_at_touch() {
        let a = Capsule::new(na::Vector3::zeros(), na::Vector3::new(0.0, 0.0, 0.1), 0.05);
        let b = Capsule::new(
            na::Vector3::new(0.0, 0.1, 0.0),
            na::Vector3::new(0.0, 0.1, 0.1),
            0.05,
        );
        assert!((a.clearance(&b)).abs() < 1e-9);
    }
}
