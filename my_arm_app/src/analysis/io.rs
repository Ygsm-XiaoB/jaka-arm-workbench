//! 输入/参考轨迹的 JSON 读取。
//!
//! 只读 schema 3 的 `segments[].points[].q`（参考轨迹没有顶层 points）；点位一律经 FK
//! 换算成末端位置（mm），不做姿态叠加。

use std::fs::File;
use std::io::BufReader;

use anyhow::Context;

use super::cartesian::FkSolver;

/// 从 JSON 节点里取 `q`（6 关节角，rad）。
pub(crate) fn joint_of_value(value: &serde_json::Value) -> Option<[f64; 6]> {
    let arr = value.get("q")?.as_array()?;
    if arr.len() < 6 {
        return None;
    }
    let mut q = [0.0_f64; 6];
    for (k, slot) in q.iter_mut().enumerate() {
        *slot = arr[k].as_f64()?;
    }
    Some(q)
}

/// 读参考（理论）轨迹的 `segments[].points[].q`（schema 3 的参考轨迹没有顶层 `points`，
/// 也没有 `keys` 回落分支），逐点 FK 得到末端位置（mm）。
///
/// 只取位置：3D 图里叠加两套姿态短轴会互相遮挡、反而看不清；位置才是"走得对不对"的主判据。
/// 给了 `tool` 就把参考轨迹的正变换也做到工具空间，
/// 否则"工具轨迹 vs 理论轨迹"会差一个工具偏移、两条线对不上。
pub(crate) fn load_reference_positions(
    path: &str,
    tool: Option<&crate::tool::ToolFrame>,
    fk: &mut FkSolver,
) -> anyhow::Result<Vec<[f64; 3]>> {
    let file = File::open(path).with_context(|| format!("打开参考轨迹失败: {}", path))?;
    let value: serde_json::Value = serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("解析参考轨迹失败: {}", path))?;
    // schema 3：参考轨迹的点在 `segments[i].points`（没有顶层 points）
    let mut raw_jsons: Vec<&serde_json::Value> = Vec::new();
    if let Some(segs) = value.get("segments").and_then(|v| v.as_array()) {
        for seg in segs {
            if let Some(arr) = seg.get("points").and_then(|v| v.as_array()) {
                raw_jsons.extend(arr.iter());
            }
        }
    }
    if raw_jsons.is_empty() {
        anyhow::bail!(
            "参考轨迹没有可用点：需要 schema 3 的 segments[].points（文件 {:?}）",
            path
        );
    }
    let mut out = Vec::with_capacity(raw_jsons.len());
    for item in raw_jsons {
        let Some(q) = joint_of_value(item) else {
            continue;
        };
        let (pos, rot) = fk.solve(&q)?;
        let p = match tool {
            Some(t) => {
                let flange = nalgebra::Isometry3::from_parts(nalgebra::Translation3::from(pos), rot);
                t.to_tool(&crate::public::geom::IsoM(flange)).translation()
            }
            None => pos,
        };
        out.push([p.x * 1000.0, p.y * 1000.0, p.z * 1000.0]);
    }
    anyhow::ensure!(
        out.len() >= 2,
        "参考轨迹可用点不足（{} 个），无法叠加",
        out.len()
    );
    println!(
        "参考轨迹：{} 个位置点（逐点 FK，不含姿态{}）",
        out.len(),
        if tool.is_some() { "，已变换到工具空间" } else { "" }
    );
    Ok(out)
}
