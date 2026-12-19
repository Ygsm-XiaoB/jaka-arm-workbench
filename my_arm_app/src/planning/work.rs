//! 工序文件：`process_targets.json`（**schema 4**）的结构与几何口径。
//!
//! **这个文件是唯一真源**：曲面工作面（`surface`）、工作点位（`points`）、工序序列（`steps`）
//! 与视觉原始观测（`observations`）全在这里，不另出 `work_plane.json` / `holes.json`——
//! 面一变，点必然一起作废。
//!
//! # schema 4 与 schema 3 的区别（**不兼容**）
//!
//! | | schema 3（已废弃） | schema 4（当前） |
//! |---|---|---|
//! | 面 | `plane`：一个平面位姿 | `surface`：**曲面模型**（面片数组 + 三个 id + 工件定位） |
//! | 点位几何 | `points[]` 自带 `z_mm` + `normal` | **只有面内 `(u,v)`**；面高与法向由 `surface` 给 |
//! | 点位类型 | 隐含"孔" | `kind`：孔 / 十字 / 六边形 / 矩形 / 腰形槽 / 角点 / ArUco |
//! | 姿态 | 只有绕法向的 `yaw` | `yaw` + 可选 `axis`（工具 X 沿它） |
//! | 原始检出 | `holes[]` | `observations[]`（同义，改名以体现"不只圆孔"） |
//! | 离面点 | 不可能（点都在面上） | `on_surface=false` + 必填 `z_mm`（示教点/复位点） |
//!
//! **schema ≤ 3 直接拒读**（不做迁移、不做运行时回落）：需要按附录 J §5 重建。
//!
//! # 两个面，别混
//!
//! - **基准面**（`T_b_p`，`2.4` 建）：建模坐标系 `p`，只用于视觉投影与 `(u,v)` 的定义域；
//! - **工作面**：工件实际表面，由 `surface.patches` 给出。
//!
//! 点位落在工作面上，所以**深度、上方高度一律相对工作面**。旧口径把"面高"存在每个点上
//! （`z_mm` 沿局部法向），与面模型的两个来源会打架；schema 4 起只在面模型里留一份。
//!
//! # 单位口径（改这里之前先看）
//! - **文件里全是毫米/度**：`t_b_p`/`t_b_w`、`u_mm`/`v_mm`/`z_mm`/`h`、`approach_mm`/`depth_mm`、`v_mm_s`。
//! - **进到几何计算必须换成米**：`solve_fk`/`solve_ik`、`ToolFrame::to_flange` 全按米。
//! - 落盘的 `keys[].pose_mm_deg` 由 FK（米）乘 1000 换回毫米。

use std::path::Path;

use anyhow::{Context, Result, ensure};
use nalgebra as na;
use serde::{Deserialize, Serialize};

use crate::config::config;
use crate::planning::surface::Surface;

// 建面元数据与曲面同源：定义在 `planning::surface`，这里只把旧路径转出去
// （`plane.rs` / `stitch.rs` 仍按 `work::PlaneBatch` 引用，不必改 import）。
pub use crate::planning::surface::{PlaneBatch, PlaneCalib, PlaneStats};

/// 建面结果的兼容别名：`plane.rs` 用这个名字构造写盘对象。
///
/// schema 4 起它不再是"一个平面"，而是**曲面面片集合 + 三个 id + 工件定位**；
/// 名字保留是为了让"2.4 建基准面"这条链的代码不必整体改写。
pub type PlaneRecord = Surface;

// ==========================================================================
// 文件结构（严格校验：未知字段直接报错）
// ==========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProcessFile {
    /// 必须是 4；≤ 3 一律拒读
    pub schema: u32,
    /// 曲面工作面。Rust 侧沿用 `plane` 这个名字（大量调用点），**JSON 键是 `surface`**。
    #[serde(rename = "surface")]
    pub plane: Option<Surface>,
    pub tool_id: u8,
    pub defaults: TargetDefaults,
    /// 工作点位表（唯一真源；`3.3` 从 `observations` 提拔，带稳定 id）
    pub points: Vec<PointRecord>,
    /// 有序工序序列
    pub steps: Vec<StepRecord>,
    /// 视觉原始观测（`3.3` 写入；与 `points` 同口径）。JSON 键是 `observations`。
    #[serde(rename = "observations")]
    pub holes: Vec<HoleRecord>,
    /// 基准孔真值表（绝对锚）。空 = 无绝对锚，本批只能用相对参照（重叠孔 / `G(T)` / 锚批）
    pub anchors: Vec<AnchorHole>,
    /// 标定板在基座系的**精确绝对位姿**（`[x,y,z,qx,qy,qz,qw]`，mm）。
    ///
    /// `Some` = 已知（外部计量 / 已知安装），板在视野时**直接当绝对锚**用——
    /// 与 `anchors` 同功能、同判据（有没有人填），只是锚的是**面位姿**（6 自由度）而不是孔坐标（面内 3 参数）。
    ///
    /// `None` = 未知：板在视野也**不做任何操作**（不当锚、不搬点）。
    /// 理由见 EXP-52/53：`(u,v)` 恒在 `t_b_p` 系，重解出的面位姿没有绝对基准，
    /// 拿它搬点或换系只会让 `(u,v)` 脱离 `t_b_p`，误差不降反升。
    pub board_abs: Option<[f64; 7]>,
    /// 紧固件障碍（螺钉/螺母/螺柱）：与 `points[]` 同编号，只做安全门与掩膜，**不做点位排除**。
    ///
    /// 放在**顶层而不是 `surface` 里**：它描述的是"工件上的附着物"，与面模型是两件事。
    /// 生命周期与 `points[]` 完全一致——`2.4`/`3.2` 重建面时整批清空重写，
    /// 所以不需要 `plane_id` 之类的一致性标记（旧数据在正常流程里留不下来）。
    pub obstacles: Vec<crate::planning::surface::Obstacle>,
}

impl Default for ProcessFile {
    fn default() -> Self {
        Self {
            schema: 4,
            plane: None,
            tool_id: 0,
            defaults: TargetDefaults::default(),
            points: Vec::new(),
            steps: Vec::new(),
            holes: Vec::new(),
            anchors: Vec::new(),
            board_abs: None,
            obstacles: Vec::new(),
        }
    }
}

/// 基准孔：工作面内一个**已知真值**的孔，给孔通道做绝对锚。
///
/// 表为空（或只有一条全 0 的记录）= **用标定板当锚**——那正是建面时 `T_b_p` 的来源。
/// 填了真值之后，第一批孔就能锚到"真值坐标"而不是"落盘平面"。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnchorHole {
    pub u_mm: f64,
    pub v_mm: f64,
    /// 已知半径（mm）；0 = 不参与半径一致性判断
    pub r_mm: f64,
    pub note: String,
}

/// 工序文件的全局默认（每条 `steps[]` 都可以逐项覆盖）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TargetDefaults {
    pub approach_mm: f64,
    pub lift_mm: f64,
    pub v_mm_s: f64,
    pub feed_v_mm_s: f64,
    pub settle_s: f64,
    pub fallback_mode: u8,
    /// `feed`（工具 +Z 沿进给方向）/ `normal`（沿 −n）。当前只被校验、不参与姿态计算。
    pub tool_axis_source: String,
}

impl Default for TargetDefaults {
    fn default() -> Self {
        Self {
            approach_mm: 20.0,
            lift_mm: 0.0,
            v_mm_s: 100.0,
            feed_v_mm_s: 10.0,
            settle_s: 0.2,
            fallback_mode: 3,
            tool_axis_source: "feed".to_string(),
        }
    }
}

/// 一个工作点位：**只放几何**（动作参数归 `steps[]`）。
///
/// 紧固件标注：这个点其实是螺钉/螺母/螺柱的中心。
///
/// 它**不改变**该点在 `points[]` 里的身份（工序照样可以引用），只是给生成端一个
/// 免查表的标签：看到它就知道"这里凸起 `h`、半径 `r`"，安全门按障碍处理。
/// 几何量在**顶层 `obstacles[]`** 里（与 `points[].id` 同编号），这里只存标准与规格。
/// 两个表**必须一一对应**：`check_obstacle_ids` 在加载时校验，单边存在直接拒读。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ScrewSpec {
    /// 标准号（如 `GB/T 70.1`）或 `manual`
    pub std: String,
    /// 规格（如 `M4`）
    pub spec: String,
    /// 头型（`socket_cap` / `pan_head` / `countersunk` / `hex_bolt` / `hex_nut`），可空
    pub head: String,
}

impl Default for ScrewSpec {
    fn default() -> Self {
        Self { std: String::new(), spec: String::new(), head: String::new() }
    }
}

/// 位置由面内 `(u,v)` 唯一确定：工作点 = `surface.point_at(u,v)`。
/// **不再自带 `z_mm` / `normal`**——面高与法向只有面模型一个来源（附录 J §5.3）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PointRecord {
    /// 稳定 id（`h1` / `x1` / `m1` …）。`steps[].point` 引用它，**只增不改、不回收**。
    pub id: String,
    /// 面内坐标（mm）：**patch 局部切平面**的两维（由 `surface.patches[].frame` 定义）。
    /// 单平面工作面（`2.4` / `3.2` 兜底）里 `frame = t_b_p`，此时与基准面 `p` 系逐位一致；
    /// 换件只改 `t_b_w`，这两个数不动。
    pub u_mm: f64,
    /// 面内第二维（mm），见 [`PointRecord::u_mm`] 的口径说明
    pub v_mm: f64,
    /// 特征类型：`hole` / `cross` / `hex` / `rect` / `slot` / `corner` / `aruco` / `point`
    pub kind: String,
    /// 半径（mm）：圆孔 / 腰形槽用；其余 0
    pub r_mm: f64,
    /// 方向约束（`w` 系单位向量）：工具 X 沿它。`None` = 只用 `yaw`
    pub axis: Option<[f64; 3]>,
    /// 绕面法向的转角（度）；给了 `axis` 时作为附加旋转
    pub yaw_deg: f64,
    /// 是否落在工作面上。`false` 时**必须**给 `z_mm`（离面点：示教点、复位点）
    pub on_surface: bool,
    /// 离面点在基准面法向上的高度（mm）。`on_surface = true` 时应为 `None`
    pub z_mm: Option<f64>,
    /// 来源：`hole:u,v` / `detect:cross` / `manual`
    pub source: String,
    pub note: String,
    /// 紧固件标注：`Some` = 该点其实是螺钉/螺母/螺柱的中心（几何量在
    /// `surface.obstacles[]` 里，同编号）。`None` = 普通工作点。
    pub obstacle: Option<ScrewSpec>,
    /// 该点落在紧固件足迹内时怎么办：`forbid`（默认，拒绝）/ `ask`（交互确认，
    /// 非交互直接中止）/ `allow`（显式声明就要在它上面作业，只做高度三档校验）。
    ///
    /// 只在 `obstacle` 为 `None`、但坐标恰好落进某个障碍足迹时起作用——
    /// 它让"我不小心把点打在螺钉上"与"我就要在螺钉上作业"能被区分开。
    pub obstacle_policy: Option<String>,
}

impl Default for PointRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            u_mm: 0.0,
            v_mm: 0.0,
            kind: "hole".to_string(),
            r_mm: 0.0,
            axis: None,
            yaw_deg: 0.0,
            on_surface: true,
            z_mm: None,
            source: String::new(),
            note: String::new(),
            obstacle: None,
            obstacle_policy: None,
        }
    }
}

impl PointRecord {
    /// `axis` 字段转成向量（`None` 或零向量都返回 `None`）。
    pub fn axis_vec(&self) -> Option<na::Vector3<f64>> {
        let a = self.axis?;
        na::Vector3::new(a[0], a[1], a[2]).try_normalize(1e-9)
    }

    /// 离面点必须有高度；面上点不该带高度。返回错误说明而不是静默忽略。
    pub fn check_z(&self) -> Result<()> {
        if self.on_surface {
            ensure!(
                self.z_mm.is_none(),
                "点 `{}` 标了 `on_surface: true` 却给了 `z_mm`：面上点的面高由 surface 决定，\
                 要指定高度请改用 `on_surface: false`",
                self.id
            );
        } else {
            ensure!(
                self.z_mm.is_some(),
                "点 `{}` 标了 `on_surface: false` 但没有 `z_mm`：离面点必须给基准面法向高度",
                self.id
            );
        }
        Ok(())
    }
}

/// 一条工序（`steps[]` 的元素）。
///
/// 用"扁平结构 + `op` 字符串"而不是 tagged enum：`deny_unknown_fields` 在结构体上稳定生效，
/// 而各 op 的参数集合不同、缺省很多。**该 op 用不到的字段由 `planning::op` 显式拒绝**，
/// 避免"写了 `height_mm` 却用在 approach 上"这类静默忽略。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepRecord {
    /// `approach` / `sweep` / `retract` / `arc` / `helix` / `raster` / `contour` / `home`
    pub op: String,
    #[serde(default)]
    pub point: Option<String>,
    // ---- approach ----
    #[serde(default)]
    pub depth_mm: Option<f64>,
    #[serde(default)]
    pub feed_dir: Option<[f64; 3]>,
    #[serde(default)]
    pub approach_mm: Option<f64>,
    #[serde(default)]
    pub approach_dir: Option<[f64; 3]>,
    #[serde(default)]
    pub feed_v_mm_s: Option<f64>,
    #[serde(default)]
    pub lift_mm: Option<f64>,
    #[serde(default)]
    pub dwell_above_s: Option<f64>,
    #[serde(default)]
    pub dwell_feed_s: Option<f64>,
    // ---- sweep / retract / 面内路径 ----
    #[serde(default)]
    pub height_mm: Option<f64>,
    #[serde(default)]
    pub v_mm_s: Option<f64>,
    #[serde(default)]
    pub dwell_end_s: Option<f64>,
    // ---- arc / helix ----
    #[serde(default)]
    pub radius_mm: Option<f64>,
    #[serde(default)]
    pub angle_deg: Option<f64>,
    #[serde(default)]
    pub pitch_mm: Option<f64>,
    #[serde(default)]
    pub turns: Option<f64>,
    // ---- raster / contour ----
    #[serde(default)]
    pub points: Option<Vec<String>>,
    #[serde(default)]
    pub fillet_mm: Option<f64>,
    /// `raster` 的区域生成：`[u0, u1, v0, v1]`（mm）。给了它就不必列 `points`
    #[serde(default)]
    pub region: Option<[f64; 4]>,
    // ---- 姿态 ----
    /// 姿态来源。**当前只实现 `tangent`**（逐点按路径切向定工具 X）；
    /// 不写就退回点自带的 `yaw_deg`（`op::point_geometry` 的唯一来源）。
    /// 写 `yaw` / `axis` / `fixed` 会在 `validate_step_fields` 里被拒——不留"看起来生效"的空壳。
    #[serde(default)]
    pub orient: Option<String>,
    /// **预留未实现**：本以为给 `orient = "axis"` 用，当前**不参与任何计算**（写了既不生效也不报错）。
    /// 要落地先补 `op::point_geometry` 的姿态分支，再把 `orient` 的白名单放开。
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    // ---- home ----
    #[serde(default)]
    pub pose_id: Option<u32>,
    // ---- 通用覆盖 ----
    /// **预留未实现**：只被 `validate_step_fields` 放行，不参与计算
    /// （同 [`TargetDefaults::tool_axis_source`]）。
    #[serde(default)]
    pub tool_axis_source: Option<String>,
}

impl Default for StepRecord {
    fn default() -> Self {
        Self {
            op: String::new(),
            point: None,
            depth_mm: None,
            feed_dir: None,
            approach_mm: None,
            approach_dir: None,
            feed_v_mm_s: None,
            lift_mm: None,
            dwell_above_s: None,
            dwell_feed_s: None,
            height_mm: None,
            v_mm_s: None,
            dwell_end_s: None,
            radius_mm: None,
            angle_deg: None,
            pitch_mm: None,
            turns: None,
            points: None,
            fillet_mm: None,
            region: None,
            orient: None,
            axis: None,
            pose_id: None,
            tool_axis_source: None,
        }
    }
}

/// 一条视觉观测（`3.3` 的原始检出）。
///
/// 它是 `points[]` 的来源，**不是几何真源**：`z_mm` / `normal` 只作诊断与深度判读留档，
/// 生成端一律用 `surface` 的面高与法向。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HoleRecord {
    pub u_mm: f64,
    pub v_mm: f64,
    pub r_mm: f64,
    pub quality: f64,
    pub frames: usize,
    /// 深度判读出的面高（mm，沿基准面 +Z）。深度流不可用时恒为 0（只作诊断）。
    pub z_mm: f64,
    /// 深度判读出的局部法向（`p` 系）。`normal_ok = false` 时不可信。
    pub normal: [f64; 3],
    /// 深度判读是否可信（`false` = `normal` 只是占位 `[0,0,1]`）
    pub normal_ok: bool,
}

impl Default for HoleRecord {
    fn default() -> Self {
        Self {
            u_mm: 0.0,
            v_mm: 0.0,
            r_mm: 0.0,
            quality: 0.0,
            frames: 0,
            z_mm: 0.0,
            normal: [0.0, 0.0, 1.0],
            normal_ok: false,
        }
    }
}

impl StepRecord {
    /// 当前非 `None` 的字段名（含 `op`）。
    ///
    /// `planning::op` 用它做"该 op 不该有的字段"校验：例如 `approach` 里写了 `height_mm`
    /// 会被拒绝，而不是静默忽略。新增字段时必须同时加进 [`StepRecord::present_fields`]
    /// 与 `op::validate_step_fields` 的允许表。
    pub fn present_fields(&self) -> Vec<&'static str> {
        let mut v = vec!["op"];
        macro_rules! push {
            ($($f:ident),* $(,)?) => {
                $( if self.$f.is_some() { v.push(stringify!($f)); } )*
            };
        }
        push!(
            point, depth_mm, feed_dir, approach_mm, approach_dir, feed_v_mm_s, lift_mm,
            dwell_above_s, dwell_feed_s, height_mm, v_mm_s, dwell_end_s, radius_mm,
            angle_deg, pitch_mm, turns, points, fillet_mm, region, orient, axis, pose_id,
            tool_axis_source,
        );
        v
    }
}

impl ProcessFile {
    /// 读工序文件并校验 schema。**schema ≤ 3 直接拒读**（不迁移、不回落）。
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("读取工序文件失败：{path}"))?;
        let mut file: ProcessFile = serde_json::from_str(&text)
            .with_context(|| format!("工序文件不是合法 JSON 或含未知字段：{path}"))?;
        ensure!(
            file.schema == 4,
            "工序文件 schema={} 不受支持。schema 3 及更早已废弃（points[] 自带 z_mm/normal、\
             plane 只有一个平面）：请按附录 J §5 重建——surface 由 3.2 识别、points 由 3.3 识别、\
             steps 手工填写",
            file.schema
        );
        // "存在 NURBS、算在 Bézier"：NX 段只在文件里；加载时编译一次，之后全走 Bézier。
        // 编译失败（节点向量/控制点数不匹配）就地报错，不带着半张面往下跑。
        if let Some(s) = file.plane.as_mut() {
            s.compile()?;
        }
        file.check_obstacle_ids()?;
        Ok(file)
    }

    /// `points[].obstacle` 与 `obstacles[].id` 必须一一对应。
    ///
    /// 两边都是"同一个识别结果"，允许一个都没有；但**不能只有一边**——
    /// 那说明标注与几何脱了同步（人工改了一侧、或跨批合并只更了一半）。
    /// 这种脱同步不报错的后果是安全门拿不到障碍高度、或者障碍悬空在没点的位置。
    pub fn check_obstacle_ids(&self) -> Result<()> {
        let tagged: Vec<&str> = self
            .points
            .iter()
            .filter(|p| p.obstacle.is_some())
            .map(|p| p.id.as_str())
            .collect();
        let geo: Vec<&str> = self.obstacles.iter().map(|o| o.id.as_str()).collect();
        for id in &tagged {
            ensure!(
                geo.contains(id),
                "点 `{id}` 标了紧固件，但 `obstacles[]` 里没有同编号的几何——\
                 请重新标注（尺寸与高度在障碍表里，标了不给几何就无法做安全校验）"
            );
        }
        for id in &geo {
            ensure!(
                tagged.contains(id),
                "`obstacles[]` 有 `{id}`，但 `points[]` 里没有对应的紧固件标注——\
                 两侧必须一一对应，否则障碍悬空在没点的位置"
            );
        }
        Ok(())
    }

    /// 写盘：**显式 UTF-8**（`serde_json` 不会转义中文）。
    ///
    /// 原子写：先写同目录的 `<path>.tmp`、`sync_all` 落盘，再 `rename` 覆盖正式文件。
    /// 直接 `fs::write` 会先截断再写，写盘期间掉电/磁盘满/进程被杀会留下半截 JSON，
    /// 而这个文件承载全部点位、工序、观测与障碍——丢一次就是整批标注不可恢复。
    pub fn save(&self, path: &str) -> Result<()> {
        if let Some(parent) = Path::new(path).parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("创建工序文件目录失败：{}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(self).context("序列化工序文件失败")?;
        let target = Path::new(path);
        let tmp = target.with_extension(format!(
            "{}tmp",
            target
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!("{e}."))
                .unwrap_or_default()
        ));
        {
            let mut file = std::fs::File::create(&tmp)
                .with_context(|| format!("创建临时文件失败：{}", tmp.display()))?;
            std::io::Write::write_all(&mut file, text.as_bytes())
                .with_context(|| format!("写入临时文件失败：{}", tmp.display()))?;
            file.sync_all()
                .with_context(|| format!("落盘临时文件失败：{}", tmp.display()))?;
        }
        std::fs::rename(&tmp, target).with_context(|| {
            format!(
                "替换工序文件失败：{} → {}（临时文件保留，可手工恢复）",
                tmp.display(),
                target.display()
            )
        })?;
        Ok(())
    }

    /// 曲面（没有时报错，带"先做 2.4/3.2"的提示）。
    pub fn surface(&self) -> Result<&Surface> {
        self.plane
            .as_ref()
            .context("工序文件里还没有曲面工作面：请先做 2.4 基准面标定，再做 3.2 工作面识别")
    }
}

/// 把 `observations` 里"尚无对应 point"的观测提拔成 `points`（命中则就地更新几何）。
///
/// **id 只增不改、不回收**：`steps[].point` 引用 id，所以多批识别重新算坐标时
/// `steps` 一行都不用改。返回 `(新增, 更新)`。
///
/// 匹配口径与观测合并口径一致：`uv` 距离 ≤ `overlap_tol_mm`。命中时**只更新面内坐标与半径**，
/// `kind` / `axis` / `yaw` / 手工备注一律不动（人工改过的语义不该被重识别冲掉）。
pub fn promote_points(file: &mut ProcessFile, overlap_tol_mm: f64) -> (usize, usize) {
    let mut added = 0usize;
    let mut updated = 0usize;
    let tol = overlap_tol_mm.max(0.1);
    let holes = file.holes.clone();
    for h in &holes {
        let hit = file
            .points
            .iter_mut()
            .find(|p| ((p.u_mm - h.u_mm).powi(2) + (p.v_mm - h.v_mm).powi(2)).sqrt() <= tol);
        match hit {
            Some(p) => {
                p.u_mm = h.u_mm;
                p.v_mm = h.v_mm;
                p.r_mm = h.r_mm;
                updated += 1;
            }
            None => {
                let id = next_point_id(&file.points);
                file.points.push(PointRecord {
                    id,
                    u_mm: h.u_mm,
                    v_mm: h.v_mm,
                    kind: "hole".to_string(),
                    r_mm: h.r_mm,
                    axis: None,
                    yaw_deg: 0.0,
                    on_surface: true,
                    z_mm: None,
                    source: format!("hole:{:.2},{:.2}", h.u_mm, h.v_mm),
                    note: format!("孔 r={:.2}mm", h.r_mm),
                    obstacle: None,
                    obstacle_policy: None,
                });
                added += 1;
            }
        }
    }
    (added, updated)
}

/// 下一个可用的点 id：`h<最大序号+1>`（解析已有 `hN`，不回收）。
fn next_point_id(points: &[PointRecord]) -> String {
    let max_no = points
        .iter()
        .filter_map(|p| p.id.strip_prefix('h'))
        .filter_map(|s| s.parse::<usize>().ok())
        .max()
        .unwrap_or(0);
    format!("h{}", max_no + 1)
}

/// 只读一次工序文件，供 `3.2`/`3.3` 追加观测用（文件不存在时返回 `Default`，不当失败）。
pub fn load_for_update(cfg: &crate::config::AppConfig) -> Result<ProcessFile> {
    let path = cfg.paths.process_targets_json.clone();
    if Path::new(&path).exists() {
        ProcessFile::load(&path)
    } else {
        Ok(ProcessFile::default())
    }
}

/// 保存工序文件（建面 / 识别网共用，UTF-8，会建父目录）。
pub fn save_for(cfg: &crate::config::AppConfig, file: &ProcessFile) -> Result<()> {
    file.save(&cfg.paths.process_targets_json)
}

/// 便于其它模块拿到"基准面 → 基座"（没有面时报错）。
///
/// **单位**：返回值是 **mm**（视觉/工序文件口径），不是本模块内部计算用的米。
pub fn plane_iso(file: &ProcessFile) -> Result<na::Isometry3<f64>> {
    let p = file
        .plane
        .as_ref()
        .context("工序文件里没有曲面工作面（先做 2.4）")?;
    crate::public::geom::pose7_to_iso(&p.t_b_p)
}

/// 打印一次摘要（面 / 点位 / 工序 / 观测数量；读不到文件只打印原因，不失败）。
pub fn print_summary(cfg: &crate::config::AppConfig) {
    match load_for_update(cfg) {
        Ok(f) => match &f.plane {
            Some(p) => println!(
                "[工序] plane_id={} surface_id={}（{}）面片 {} 片，点位 {} 个，工序 {} 条，观测 {} 个",
                p.plane_id,
                if p.surface_id.is_empty() { "（未建）" } else { p.surface_id.as_str() },
                p.basis,
                p.patches.len(),
                f.points.len(),
                f.steps.len(),
                f.holes.len()
            ),
            None => println!("[工序] 还没有曲面工作面（先做 2.4）"),
        },
        Err(e) => println!("[工序] 读取失败：{e:#}"),
    }
}

/// 工序文件路径（`paths.process_targets_json`），供菜单提示。
pub fn process_path() -> String {
    config().paths.process_targets_json.clone()
}

/// 工序生成入口：解析工序文件 → op 展开 → 段执行 → 写 `work_traj.json`。
///
/// 实现在 [`crate::planning::op::run_op`]（本模块只保留文件结构与几何口径）。
pub fn run(cfg: &crate::config::AppConfig) -> Result<()> {
    crate::planning::op::run_op(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `points[].obstacle` 与 `obstacles[]` 必须一一对应：单边存在直接报错。
    #[test]
    fn obstacle_ids_must_match() {
        let mut f = ProcessFile::default();
        let mut p = PointRecord { id: "p1".to_string(), ..Default::default() };
        p.obstacle = Some(ScrewSpec { std: "GB/T 70.1".into(), spec: "M4".into(), head: String::new() });
        f.points = vec![p];
        // 只有点、没有几何
        assert!(f.check_obstacle_ids().is_err());
        // 补上几何就通过
        f.obstacles = vec![crate::planning::surface::Obstacle {
            id: "p1".to_string(),
            ..Default::default()
        }];
        assert!(f.check_obstacle_ids().is_ok());
        // 反过来：只有几何、没有点
        f.points[0].obstacle = None;
        assert!(f.check_obstacle_ids().is_err());
    }

    /// schema 4 的点位只有面内坐标 + 类型；`z_mm`/`normal` 不再出现在点上。
    #[test]
    fn schema4_point_has_kind() {
        let text = r#"{
            "schema": 4,
            "surface": {"plane_id":"p1","patches":[{"params":[0,0,0,0,0,0,0,0,1,0]}]},
            "points": [
                {"id":"h1","u_mm":12.5,"v_mm":-8.0,"kind":"cross",
                 "r_mm":0.0,"yaw_deg":30.0,"axis":[1,0,0],
                 "source":"detect:cross","note":"x"}
            ],
            "steps": [
                {"op":"approach","point":"h1","depth_mm":0.5},
                {"op":"home"}
            ]
        }"#;
        let f: ProcessFile = serde_json::from_str(text).expect("schema 4 应能解析");
        assert_eq!(f.schema, 4);
        assert_eq!(f.points.len(), 1);
        assert_eq!(f.points[0].kind, "cross");
        assert_eq!(f.points[0].axis, Some([1.0, 0.0, 0.0]));
        assert!(f.points[0].on_surface, "缺省 = 在面上");
        assert!(f.points[0].z_mm.is_none());
        assert_eq!(f.steps.len(), 2);
        assert!(f.plane.is_some());
    }

    /// 未知键一律失败：工序文件必须逐字照 schema，拼错不能静默回落默认值。
    #[test]
    fn unknown_key_is_rejected() {
        let text = r#"{"schema":4,"points":[],"steps":[],"targts":[]}"#;
        assert!(serde_json::from_str::<ProcessFile>(text).is_err());
    }

    /// 离面点必须给 `z_mm`；面上点不许给。这条校验挡住"以为给了高度、其实被忽略"。
    #[test]
    fn off_surface_point_requires_z() {
        let mut p = PointRecord { id: "m1".to_string(), on_surface: false, ..Default::default() };
        assert!(p.check_z().is_err());
        p.z_mm = Some(-96.44);
        assert!(p.check_z().is_ok());
        let q = PointRecord {
            id: "h1".to_string(),
            on_surface: true,
            z_mm: Some(1.0),
            ..Default::default()
        };
        assert!(q.check_z().is_err(), "面上点不该带 z_mm");
    }

    /// `promote_points` 的 id 只增不改：同一批观测重复提拔不新增，坐标更新。
    #[test]
    fn promote_points_is_idempotent_on_ids() {
        let mut f = ProcessFile::default();
        f.holes.push(HoleRecord { u_mm: 10.0, v_mm: 20.0, r_mm: 2.0, ..Default::default() });
        f.holes.push(HoleRecord { u_mm: 50.0, v_mm: 60.0, r_mm: 2.0, ..Default::default() });
        let (a1, u1) = promote_points(&mut f, 2.0);
        assert_eq!((a1, u1), (2, 0));
        assert_eq!(f.points[0].id, "h1");
        assert_eq!(f.points[1].id, "h2");
        // 坐标微调后重复提拔：id 不变、只更新
        f.holes[0].u_mm = 10.3;
        let (a2, u2) = promote_points(&mut f, 2.0);
        assert_eq!((a2, u2), (0, 2));
        assert_eq!(f.points[0].id, "h1");
        assert!((f.points[0].u_mm - 10.3).abs() < 1e-9);
    }

    /// 命中时不覆盖人工语义（`kind` / `axis` / `yaw`）。
    #[test]
    fn promote_points_keeps_manual_semantics() {
        let mut f = ProcessFile::default();
        f.points.push(PointRecord {
            id: "h1".to_string(),
            u_mm: 10.0,
            v_mm: 20.0,
            kind: "cross".to_string(),
            axis: Some([0.0, 1.0, 0.0]),
            yaw_deg: 15.0,
            ..Default::default()
        });
        f.holes.push(HoleRecord { u_mm: 10.1, v_mm: 20.0, r_mm: 2.0, ..Default::default() });
        let (a, u) = promote_points(&mut f, 2.0);
        assert_eq!((a, u), (0, 1));
        assert_eq!(f.points[0].kind, "cross");
        assert_eq!(f.points[0].axis, Some([0.0, 1.0, 0.0]));
        assert!((f.points[0].yaw_deg - 15.0).abs() < 1e-12);
    }
}
