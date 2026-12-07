//! 工具参数表与法兰↔工具的正/逆变换。
//!
//! 方案 A 的核心：只在这里定义"工具相对法兰的固定变换"，
//! 规划端与分析端各自调用一次正/逆变换，控制链（方案 1~3、伺服、记录）完全不感知工具。

use nalgebra as na;

use crate::config::AppConfig;
use crate::public::geom::IsoM;

/// 不加载工具的工具编号（工具坐标系 = 法兰盘中心）。
pub const TOOL_NONE: u8 = 0;

/// 一个工具坐标系：`flange_to_tool` 即 `${}^{F}T_{T}$`。
#[derive(Debug, Clone)]
pub struct ToolFrame {
    /// 工具编号（从 0 开始，0 = 不加载工具）
    pub id: u8,
    /// 显示用名称（终端打印、图标题）
    pub name: String,
    /// 工具坐标系在**法兰坐标系**下的位姿（**米** / 弧度）。
    ///
    /// 用 `IsoM` 而不是裸 `Isometry3`：毫米口径的位姿传进来会**编译报错**，
    /// 而不是在实机上偏 1000 倍（这里出过 `frame_iso` 的事故）。
    flange_to_tool: IsoM,
}

impl ToolFrame {
    /// 单位变换：工具坐标系与法兰重合。
    pub fn identity(id: u8, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            flange_to_tool: IsoM(na::Isometry3::identity()),
        }
    }

    /// 按 `[x, y, z(mm), rx, ry, rz(deg)]` 构造（与轨迹文件的 `pose_mm_deg` 同一口径）。
    pub fn from_mm_deg(id: u8, name: impl Into<String>, offset_mm_deg: [f64; 6]) -> Self {
        Self {
            id,
            name: name.into(),
            flange_to_tool: Self::pose_from_mm_deg(offset_mm_deg),
        }
    }

    /// 直接由齐次位姿构造（标定结果走这条）。**入参必须是米口径**（`IsoM`）。
    pub fn from_isometry(id: u8, name: impl Into<String>, flange_to_tool: IsoM) -> Self {
        Self {
            id,
            name: name.into(),
            flange_to_tool,
        }
    }

    /// `${}^{F}T_{T}$` 本身（**米**）。
    pub fn transform(&self) -> &IsoM {
        &self.flange_to_tool
    }

    /// 工具参数（mm / 度），与 `config`、轨迹文件同一口径。
    pub fn offset_mm_deg(&self) -> [f64; 6] {
        Self::pose_to_mm_deg(&self.flange_to_tool)
    }

    /// 是否为单位变换（编号 0 / 标定成零偏移）。
    pub fn is_identity(&self) -> bool {
        self.flange_to_tool.0.translation.vector.norm() < 1e-12
            && self.flange_to_tool.0.rotation.angle().abs() < 1e-12
    }

    /// 法兰位姿 → 工具位姿：`T_B_T = T_B_F · T_F_T`（入参与返回都**米口径**）。
    pub fn to_tool(&self, flange: &IsoM) -> IsoM {
        IsoM(flange.0 * self.flange_to_tool.0)
    }

    /// 工具位姿 → 法兰位姿：`T_B_F = T_B_T · (T_F_T)^{-1}`（入参与返回都**米口径**）。
    pub fn to_flange(&self, tool: &IsoM) -> IsoM {
        IsoM(tool.0 * self.flange_to_tool.0.inverse())
    }

    /// `IsoM`（米 / 弧度）→ `[x, y, z(mm), rx, ry, rz(deg)]`。
    pub fn pose_to_mm_deg(pose: &IsoM) -> [f64; 6] {
        let (roll, pitch, yaw) = pose.0.rotation.euler_angles();
        let t = pose.0.translation.vector;
        [
            t.x * 1000.0,
            t.y * 1000.0,
            t.z * 1000.0,
            roll.to_degrees(),
            pitch.to_degrees(),
            yaw.to_degrees(),
        ]
    }

    /// `[x, y, z(mm), rx, ry, rz(deg)]`（与轨迹文件同一口径）→ `IsoM`（米）。
    pub fn pose_from_mm_deg(v: [f64; 6]) -> IsoM {
        IsoM(na::Isometry3::from_parts(
            na::Translation3::new(v[0] / 1000.0, v[1] / 1000.0, v[2] / 1000.0),
            na::UnitQuaternion::from_euler_angles(
                v[3].to_radians(),
                v[4].to_radians(),
                v[5].to_radians(),
            ),
        ))
    }
}

/// 内置工具表。**新增工具在这里加一行即可**（编号递增、永不复用）。
///
/// 约定：
/// - `0` = 不加载工具（单位变换，与改造前完全一致）；
/// - `1` = 沿法兰 **Z 轴** 偏移 **200 mm**（姿态与法兰同向）；
/// - 现场标定出来的工具（见 [`super::calibrate`]）可以 `ToolFrame::from_isometry` 直接构造，
///   不必回写到这张表。
pub fn builtin_tools() -> Vec<ToolFrame> {
    vec![
        ToolFrame::identity(TOOL_NONE, "不加载工具（法兰中心）"),
        ToolFrame::from_mm_deg(1, "法兰 Z 轴 +200 mm", [0.0, 0.0, 200.0, 0.0, 0.0, 0.0]),
    ]
}

/// 按编号查内置工具；找不到时报错并列出可用编号（不静默退回 0，避免"以为加载了工具"）。
pub fn find_tool(id: u8) -> anyhow::Result<ToolFrame> {
    let tools = builtin_tools();
    match tools.iter().find(|t| t.id == id) {
        Some(t) => Ok(t.clone()),
        None => {
            let ids: Vec<String> = tools.iter().map(|t| t.id.to_string()).collect();
            anyhow::bail!(
                "未知工具编号 {}：内置工具只有 [{}]（0 = 不加载工具）；\
                 新增工具请改 src/tool/frame.rs 的 builtin_tools()",
                id,
                ids.join(", ")
            )
        }
    }
}

/// 按编号取工具：`tool_calibration.json` 的现场标定结果优先，其次内置标称参数。
pub fn load_tool(id: u8) -> anyhow::Result<ToolFrame> {
    if id != TOOL_NONE {
        if let Some(t) = super::calibrate::calibrated_tool(id) {
            return Ok(t);
        }
    }
    find_tool(id)
}

/// 取当前生效工具（`config.json` 的 `tool.active_id`，缺省 0）。
///
/// 优先级：`tool_calibration.json` 里同编号的**现场标定结果** > 内置标称参数。
/// 编号 0 永远表示"不加载工具"，不会被标定文件覆盖。
pub fn active_tool(cfg: &AppConfig) -> anyhow::Result<ToolFrame> {
    load_tool(cfg.tool.active_id)
}

/// 容错版：未知编号只告警、按 0 处理。
///
/// 分析端用的是**轨迹/记录文件里带的工具编号**；旧文件没有该字段（默认 0）、
/// 或文件里写了一个当前程序不认识的新编号时，分析不应直接失败。
pub fn resolve_tool(id: u8) -> ToolFrame {
    match load_tool(id) {
        Ok(tool) => tool,
        Err(err) => {
            eprintln!("[工具] 警告：{}；按 0（不加载工具）处理", err);
            find_tool(TOOL_NONE).expect("工具 0 必须存在")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_0_is_identity_and_roundtrips() {
        let tool = find_tool(0).expect("工具 0 必须存在");
        assert!(tool.is_identity());
        let flange = IsoM(na::Isometry3::new(
            na::Vector3::new(0.3, -0.1, 0.5),
            na::Vector3::new(0.2, -0.1, 0.4),
        ));
        let back = tool.to_flange(&tool.to_tool(&flange));
        assert!((back.0.translation.vector - flange.0.translation.vector).norm() < 1e-12);
        assert!((back.0.rotation.angle_to(&flange.0.rotation)).abs() < 1e-12);
    }

    #[test]
    fn tool_1_offsets_along_flange_z_by_200mm() {
        let tool = find_tool(1).expect("工具 1 必须存在");
        // 法兰在原点、姿态单位 → 工具点在 (0, 0, 200mm)
        let flange = IsoM(na::Isometry3::identity());
        let tool_pose = tool.to_tool(&flange);
        let p = tool_pose.0.translation.vector;
        assert!((p.x).abs() < 1e-12 && (p.y).abs() < 1e-12);
        assert!((p.z - 0.2).abs() < 1e-12, "z = {}", p.z);

        // 工具原点 → 法兰原点
        let back = tool.to_flange(&tool_pose);
        assert!(back.0.translation.vector.norm() < 1e-12);
    }

    #[test]
    fn tool_roundtrip_matches_with_rotation() {
        let tool = find_tool(1).expect("工具 1 必须存在");
        let flange = IsoM(na::Isometry3::from_parts(
            na::Translation3::new(0.4, 0.2, 0.6),
            na::UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1),
        ));
        let tool_pose = tool.to_tool(&flange);
        let back = tool.to_flange(&tool_pose);
        assert!((back.0.translation.vector - flange.0.translation.vector).norm() < 1e-12);
        assert!((back.0.rotation.angle_to(&flange.0.rotation)).abs() < 1e-12);

        // 参数往返：mm/deg → IsoM → mm/deg
        let v = tool.offset_mm_deg();
        let again = ToolFrame::pose_from_mm_deg(v);
        assert!((again.0.translation.vector.z - 0.2).abs() < 1e-12);
        assert!(again.0.rotation.angle().abs() < 1e-12);
    }
}
