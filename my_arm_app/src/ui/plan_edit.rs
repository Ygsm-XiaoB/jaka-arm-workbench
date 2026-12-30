//! 规划页签的「工序文件编辑」面板：选择工序文件 → 逐点修改工序与参数 → 点位排序 → 校验写回。
//!
//! # 与工序生成的关系
//!
//! 只编辑输入文件 `process_targets.json`（schema 4）；`traj_process.json` 仍由后端「工序文件」入口
//! （`4 → 3`）重新生成。保存前做结构校验（op 字段白名单、点位引用、`home` 末尾、必填数值），
//! 校验通过后用 `ProcessFile::save` 原子写回，文件的其余字段（`surface`、`observations`、
//! `anchors`、`obstacles`、`board_abs`、`tool_id`）保持原样。
//!
//! # 点位顺序与工序序列
//!
//! 工序的执行顺序由 `steps[]` 的先后决定。点位排序作用于「工作点序列」：每个点位的整套工序
//! （`approach` / `sweep` / `retract` / `arc` / `helix` 且 `point` 指向该点）作为一个工序组，
//! 按点序整体移动；多点/区域路径（`raster` / `contour`）与无归属步骤不参与点位排序，
//! 原相对顺序排在点工序之后；`home` 固定在最后。只有执行排序动作（↑/↓ 或自动排序）才重排
//! `steps[]`，单纯改参数不会改变原有步骤顺序。
//!
//! # 自动排序
//!
//! 从「初始工作点」出发做最近邻：每次走到最近的未访问点；可选 2-opt 对得到的开放路径做
//! 区间反转优化（初始点保持首位）。距离用工作点的面坐标（曲面经 `surface.point_at`，缺面/域外
//! 退回 `(u, v, z)`），单位 mm。
//!
//! # 点位表本身
//!
//! 空工序文件（没有 `points`）起步时可展开「＋ 新增工作点位」填 `id / u / v / kind / r / yaw`
//! （留空自动编号 `mN`，追加到点序末尾）；已有点位可在卡片右上角「删点」，仍被工序、多点工序
//! 的 `points` 或紧固件标注/障碍引用时拒绝删除并说明原因。

use std::path::{Path, PathBuf};

use eframe::egui;

use crate::kernel::surface::Surface;
use crate::kernel::work::{PointRecord, ProcessFile, StepRecord, TargetDefaults};

/// 单点工序可选的 op（执行顺序即下拉顺序）。
const POINT_OPS: [&str; 5] = ["approach", "sweep", "retract", "arc", "helix"];

/// 点位类型（`kind`）选项：存储值仍是 schema 4 的英文代码，下拉与卡片只显示中文。
const KIND_OPTIONS: [(&str, &str); 8] = [
    ("hole", "圆孔"),
    ("cross", "十字"),
    ("hex", "六边形"),
    ("rect", "矩形"),
    ("slot", "腰形槽"),
    ("corner", "角点"),
    ("aruco", "ArUco 标记"),
    ("point", "普通点"),
];

/// 点位类型的中文名；未登记的值原样显示（不认识的值仍能看见原代码）。
fn kind_label(kind: &str) -> &str {
    KIND_OPTIONS
        .iter()
        .find(|(code, _)| *code == kind)
        .map(|(_, label)| *label)
        .unwrap_or(kind)
}

/// 工序类型（`op`）的中文名：存储值仍是 schema 4 的英文代码，界面只显示中文。
fn op_label(op: &str) -> &str {
    match op {
        "approach" => "接近（压入）",
        "sweep" => "扫掠",
        "retract" => "抬刀",
        "arc" => "圆周",
        "helix" => "螺旋",
        "raster" => "栅格",
        "contour" => "轮廓",
        "home" => "回位",
        other => other,
    }
}

/// 自动排序单轮最多迭代次数（2-opt 连续无改进即提前退出）。
const TWO_OPT_MAX_ROUNDS: usize = 64;

// ==========================================================================
// 纯逻辑（可单测）
// ==========================================================================

/// 一步是否归属于某个工作点的工序组。
///
/// 只有单点 op（`approach` / `sweep` / `retract` / `arc` / `helix`）且 `point` 命中点位表时
/// 才归属该点；`raster` / `contour` 是多点或区域路径、`home` 是收尾动作、未知 op 与悬空引用
/// 都返回 `None`（作为「其他工序」保留原状）。
pub fn step_owner<'a>(step: &'a StepRecord, point_ids: &[String]) -> Option<&'a str> {
    if !POINT_OPS.contains(&step.op.as_str()) {
        return None;
    }
    let p = step.point.as_deref()?;
    if point_ids.iter().any(|id| id == p) {
        Some(p)
    } else {
        None
    }
}

/// 工作点初始顺序：按 `steps[]` 中各点首次出现的顺序，再把点位表里未出现过工序的点按
/// `points[]` 原顺序追加在末尾。
pub fn initial_order(file: &ProcessFile) -> Vec<String> {
    let ids: Vec<String> = file.points.iter().map(|p| p.id.clone()).collect();
    let mut order: Vec<String> = Vec::new();
    for s in &file.steps {
        if let Some(id) = step_owner(s, &ids) {
            if !order.iter().any(|x| x == id) {
                order.push(id.to_string());
            }
        }
    }
    for p in &file.points {
        if !order.iter().any(|x| x == &p.id) {
            order.push(p.id.clone());
        }
    }
    order
}

/// 按点位顺序重排 `steps[]`：每个点的工序组按 `order` 依次排列（组内保持原顺序），
/// 「其他工序」保持原相对顺序跟在点工序之后，`home` 固定在最后。
pub fn regroup_steps(file: &ProcessFile, order: &[String]) -> Vec<StepRecord> {
    let ids: Vec<String> = file.points.iter().map(|p| p.id.clone()).collect();
    let mut groups: std::collections::BTreeMap<String, Vec<StepRecord>> =
        std::collections::BTreeMap::new();
    let mut extras: Vec<StepRecord> = Vec::new();
    let mut homes: Vec<StepRecord> = Vec::new();
    for s in &file.steps {
        if s.op == "home" {
            homes.push(s.clone());
            continue;
        }
        match step_owner(s, &ids) {
            Some(id) => groups.entry(id.to_string()).or_default().push(s.clone()),
            None => extras.push(s.clone()),
        }
    }
    let mut out = Vec::with_capacity(file.steps.len());
    for id in order {
        if let Some(g) = groups.remove(id) {
            out.extend(g);
        }
    }
    // order 未列到的点组（异常输入）仍要保留，BTreeMap 按 id 稳定输出
    for (_, g) in groups {
        out.extend(g);
    }
    out.extend(extras);
    out.extend(homes);
    out
}

/// 两步的字段内容是否相同（序列化成 JSON 值以后逐字段比较）。
fn step_eq(a: &StepRecord, b: &StepRecord) -> bool {
    serde_json::to_value(a).ok() == serde_json::to_value(b).ok()
}

/// 当前 `steps[]` 是否已经按 `order` 的工序组成组排列。
pub fn is_grouped(file: &ProcessFile, order: &[String]) -> bool {
    let regrouped = regroup_steps(file, order);
    regrouped.len() == file.steps.len()
        && regrouped
            .iter()
            .zip(&file.steps)
            .all(|(a, b)| step_eq(a, b))
}

/// 给某个点位插入一条新工序：已有该点工序则插在该组末尾；没有则按 `order` 的点位顺序
/// 插在相邻点组之间；该文件没有任何点工序时插在第一个「其他工序」/`home` 之前。
pub fn insert_step_for(
    file: &mut ProcessFile,
    order: &[String],
    point_id: &str,
    step: StepRecord,
) {
    let ids: Vec<String> = file.points.iter().map(|p| p.id.clone()).collect();
    let idx = if let Some(i) = file
        .steps
        .iter()
        .rposition(|s| step_owner(s, &ids) == Some(point_id))
    {
        i + 1
    } else {
        let mut idx: Option<usize> = None;
        if let Some(k) = order.iter().position(|x| x == point_id) {
            // 该点之后第一个已有工序的点：插在它的第一条工序之前
            for id in order.iter().skip(k + 1) {
                if let Some(i) = file
                    .steps
                    .iter()
                    .position(|s| step_owner(s, &ids) == Some(id.as_str()))
                {
                    idx = Some(i);
                    break;
                }
            }
            // 否则看在它之前最后一个已有工序的点：插在它的最后一条工序之后
            if idx.is_none() {
                for id in order[..k].iter().rev() {
                    if let Some(i) = file
                        .steps
                        .iter()
                        .rposition(|s| step_owner(s, &ids) == Some(id.as_str()))
                    {
                        idx = Some(i + 1);
                        break;
                    }
                }
            }
        }
        idx.unwrap_or_else(|| {
            file.steps
                .iter()
                .position(|s| step_owner(s, &ids).is_none())
                .unwrap_or(file.steps.len())
        })
    };
    file.steps.insert(idx, step);
}

/// 切换一条工序的 op：只保留新 op 白名单内的字段（`point` 在非 `home` 时保留），
/// 不兼容的字段清空，避免生成时被 `validate_step_fields` 拒绝。
pub fn with_step_op(old: &StepRecord, new_op: &str) -> StepRecord {
    let allowed: &[&str] = crate::planning::op::allowed_fields(new_op).unwrap_or(&[]);
    let mut n = StepRecord {
        op: new_op.to_string(),
        ..StepRecord::default()
    };
    if new_op != "home" && allowed.contains(&"point") {
        n.point = old.point.clone();
    }
    macro_rules! keep {
        ($($f:ident),* $(,)?) => {
            $(
                if allowed.contains(&stringify!($f)) {
                    n.$f = old.$f.clone();
                }
            )*
        };
    }
    keep!(
        depth_mm,
        feed_dir,
        approach_mm,
        approach_dir,
        feed_v_mm_s,
        lift_mm,
        dwell_above_s,
        dwell_feed_s,
        height_mm,
        v_mm_s,
        dwell_end_s,
        radius_mm,
        angle_deg,
        pitch_mm,
        turns,
        points,
        fillet_mm,
        region,
        orient,
        axis,
        pose_id,
        tool_axis_source,
    );
    n
}

/// 保存前校验：与生成端 `op.rs` 的字段/必填口径一致，加上点位引用、`home` 位置与点位自身
/// 的 `on_surface/z_mm` 约束。返回第一条错误原因。
pub fn validate_for_save(file: &ProcessFile) -> Result<(), String> {
    if !(1..=3).contains(&file.defaults.fallback_mode) {
        return Err(format!(
            "defaults.fallback_mode={} 非法（1~3：1 PTP / 2 笛卡尔 / 3 伺服）",
            file.defaults.fallback_mode
        ));
    }
    let mut ids: Vec<String> = Vec::with_capacity(file.points.len());
    for p in &file.points {
        if ids.iter().any(|id| id == &p.id) {
            return Err(format!("点位 id `{}` 重复", p.id));
        }
        p.check_z()
            .map_err(|e| format!("点位 `{}` 校验失败：{e:#}", p.id))?;
        ids.push(p.id.clone());
    }
    for (i, s) in file.steps.iter().enumerate() {
        let tag = format!(
            "第 {} 步（{}）",
            i + 1,
            if s.op.is_empty() { "未设 op" } else { s.op.as_str() }
        );
        crate::planning::op::validate_step_fields(s).map_err(|e| format!("{tag}：{e:#}"))?;
        match s.op.as_str() {
            "home" => {
                if i + 1 != file.steps.len() {
                    return Err(format!(
                        "{tag}：home 必须是最后一步（后面还有 {} 步）",
                        file.steps.len() - i - 1
                    ));
                }
            }
            "raster" | "contour" => {
                if let Some(pts) = &s.points {
                    for id in pts {
                        if !ids.contains(id) {
                            return Err(format!("{tag}：找不到 point `{id}`"));
                        }
                    }
                }
                let has_region = s.region.is_some();
                let has_points = s.points.as_ref().is_some_and(|v| v.len() >= 2);
                if !has_region {
                    if s.points.is_some() && !has_points {
                        return Err(format!(
                            "{tag}：{} 的 points 至少需要 2 个点（当前 {} 个）",
                            s.op,
                            s.points.as_ref().map(|v| v.len()).unwrap_or(0)
                        ));
                    }
                    if !has_points {
                        let pitch_only = s.op == "raster"
                            && s.points.is_none()
                            && s.pitch_mm.is_some();
                        if pitch_only {
                            if ids.len() < 2 {
                                return Err(format!(
                                    "{tag}：raster 用整张点位表自动排栅格时至少需要 2 个点"
                                ));
                            }
                        } else {
                            return Err(format!(
                                "{tag}：{} 需要 points（至少 2 个）或 region{}",
                                s.op,
                                if s.op == "raster" {
                                    "，raster 也可只给 pitch_mm 用整张点位表"
                                } else {
                                    ""
                                }
                            ));
                        }
                    }
                }
            }
            _ => {
                let Some(pid) = s.point.as_deref() else {
                    return Err(format!("{tag}：需要 point（点位 id）"));
                };
                if !ids.iter().any(|id| id == pid) {
                    return Err(format!(
                        "{tag}：找不到 point `{pid}`（请检查 points[] 与 steps[].point）"
                    ));
                }
                match s.op.as_str() {
                    "arc" => {
                        let Some(r) = s.radius_mm else {
                            return Err(format!("{tag}：arc 需要 radius_mm"));
                        };
                        if r.abs() < 1e-9 {
                            return Err(format!("{tag}：arc 的 radius_mm 不能为 0"));
                        }
                        if s.angle_deg.unwrap_or(360.0).abs() < 1e-9 {
                            return Err(format!("{tag}：arc 的 angle_deg 不能为 0"));
                        }
                    }
                    "helix" => {
                        let Some(r) = s.radius_mm else {
                            return Err(format!("{tag}：helix 需要 radius_mm"));
                        };
                        if r.abs() < 1e-9 {
                            return Err(format!("{tag}：helix 的 radius_mm 不能为 0"));
                        }
                        if s.pitch_mm.is_none() {
                            return Err(format!("{tag}：helix 需要 pitch_mm"));
                        }
                        if s.turns.unwrap_or(1.0).abs() < 1e-9 {
                            return Err(format!("{tag}：helix 的 turns 不能为 0"));
                        }
                    }
                    "approach" => {
                        if s.depth_mm.unwrap_or(0.0) < 0.0 {
                            return Err(format!("{tag}：depth_mm 不能为负（压入量请给正数）"));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// 工作点的排序坐标（mm）：在面上时取 `surface.point_at(u, v)` 的 `p` 系三维坐标；
/// 离面点或无面/域外时退回 `(u, v, z)`。
fn point_pos(p: &PointRecord, surface: Option<&Surface>) -> [f64; 3] {
    if p.on_surface {
        if let Some(s) = surface {
            if let Ok(hit) = s.point_at(p.u_mm, p.v_mm) {
                return [
                    hit.point.x * 1000.0,
                    hit.point.y * 1000.0,
                    hit.point.z * 1000.0,
                ];
            }
        }
    }
    [p.u_mm, p.v_mm, p.z_mm.unwrap_or(0.0)]
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// 按给定点位顺序估算的开放路径总长（mm），用于展示自动排序前后的对比。
pub fn path_length(order: &[String], points: &[PointRecord], surface: Option<&Surface>) -> f64 {
    let pos: Vec<Option<[f64; 3]>> = order
        .iter()
        .map(|id| {
            points
                .iter()
                .find(|p| &p.id == id)
                .map(|p| point_pos(p, surface))
        })
        .collect();
    pos.windows(2)
        .filter_map(|w| match (w[0], w[1]) {
            (Some(a), Some(b)) => Some(dist3(a, b)),
            _ => None,
        })
        .sum()
}

/// 从指定初始工作点出发做最近邻排序；`two_opt` 为真时再对开放路径做 2-opt 区间反转优化
/// （初始点保持首位）。返回排好的点位 id 序列（包含全部点位）。
pub fn sort_points(
    points: &[PointRecord],
    start: &str,
    surface: Option<&Surface>,
    two_opt: bool,
) -> Result<Vec<String>, String> {
    let mut ids: Vec<String> = Vec::new();
    let mut coords: Vec<[f64; 3]> = Vec::new();
    for p in points {
        if ids.iter().any(|x| x == &p.id) {
            continue;
        }
        ids.push(p.id.clone());
        coords.push(point_pos(p, surface));
    }
    let n = ids.len();
    if n == 0 {
        return Err("工序文件里没有工作点位，无法排序".to_string());
    }
    let start_idx = ids
        .iter()
        .position(|x| x == start)
        .ok_or_else(|| format!("初始工作点 `{start}` 不在点位表里"))?;
    let mut seq: Vec<usize> = Vec::with_capacity(n);
    let mut used = vec![false; n];
    seq.push(start_idx);
    used[start_idx] = true;
    while seq.len() < n {
        let cur = *seq.last().unwrap();
        let mut best: Option<usize> = None;
        let mut best_d = f64::INFINITY;
        for j in 0..n {
            if used[j] {
                continue;
            }
            let dd = dist3(coords[cur], coords[j]);
            if dd < best_d - 1e-12 {
                best_d = dd;
                best = Some(j);
            }
        }
        match best {
            Some(b) => {
                used[b] = true;
                seq.push(b);
            }
            // 坐标异常（NaN）时不会选出最近的：把剩余点按原点位表顺序补上
            None => break,
        }
    }
    for j in 0..n {
        if !used[j] {
            used[j] = true;
            seq.push(j);
        }
    }
    if two_opt && n >= 4 {
        let mut improved = true;
        let mut rounds = 0usize;
        while improved && rounds < TWO_OPT_MAX_ROUNDS {
            improved = false;
            rounds += 1;
            for i in 1..n - 1 {
                for j in i + 1..n {
                    let a = seq[i - 1];
                    let b = seq[i];
                    let c = seq[j];
                    let before = dist3(coords[a], coords[b])
                        + if j + 1 < n {
                            dist3(coords[c], coords[seq[j + 1]])
                        } else {
                            0.0
                        };
                    let after = dist3(coords[a], coords[c])
                        + if j + 1 < n {
                            dist3(coords[b], coords[seq[j + 1]])
                        } else {
                            0.0
                        };
                    if after + 1e-9 < before {
                        seq[i..=j].reverse();
                        improved = true;
                    }
                }
            }
        }
    }
    Ok(seq.into_iter().map(|i| ids[i].clone()).collect())
}

// ==========================================================================
// 面板状态
// ==========================================================================

/// 已加载并正在编辑的工序文件。
struct Doc {
    path: PathBuf,
    file: ProcessFile,
    /// 工作点顺序（含全部点位）。
    order: Vec<String>,
    /// `steps[]` 是否已经按 `order` 成组（未成组时界面提示排序会重排）。
    grouped: bool,
    /// 是否有未保存的修改。
    dirty: bool,
}

/// 面板的界面状态（与具体文件无关的偏好 + 最近一条状态提示）。
struct UiOpts {
    /// 自动排序的初始工作点（`None` = 取当前首位）。
    start_point: Option<String>,
    /// 自动排序后是否做 2-opt 优化。
    two_opt: bool,
    status: Option<(String, bool)>,
    /// 「新增工作点位」表单草稿。
    new_point: NewPoint,
}

/// 「新增工作点位」表单草稿（几何量口径与 `PointRecord` 相同：mm / 度）。
struct NewPoint {
    id: String,
    u: f64,
    v: f64,
    kind: String,
    r: f64,
    yaw: f64,
    on_surface: bool,
    z: f64,
}

impl Default for NewPoint {
    fn default() -> Self {
        Self {
            id: String::new(),
            u: 0.0,
            v: 0.0,
            kind: "hole".to_string(),
            r: 0.0,
            yaw: 0.0,
            on_surface: true,
            z: 0.0,
        }
    }
}

enum DocAction {
    None,
    Save,
    SaveAs,
    Reload,
}

/// 工序文件编辑面板。
pub struct ProcEditor {
    open: bool,
    cwd: PathBuf,
    path_input: String,
    doc: Option<Doc>,
    opts: UiOpts,
    /// 场景需要重建（加载/保存/收起时置位，由 `PlanView` 取走）。
    scene_changed: bool,
}

impl ProcEditor {
    pub fn new(cwd: PathBuf) -> Self {
        Self {
            open: false,
            cwd,
            path_input: String::new(),
            doc: None,
            opts: UiOpts {
                start_point: None,
                two_opt: true,
                status: None,
                new_point: NewPoint::default(),
            },
            scene_changed: false,
        }
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// 打开面板：首次打开（或上次未加载成功）时按默认工序文件路径加载。
    pub fn open(&mut self, default_path: &Path) {
        self.open = true;
        if self.doc.is_none() {
            let resolved = self.resolve_path(default_path.to_string_lossy().as_ref());
            self.path_input = resolved.display().to_string();
            self.load_current();
        }
    }

    /// 收起面板：3D 预览恢复默认工序文件。没有未保存修改时清掉当前文档，下次打开重新按默认
    /// 路径读盘；有未保存修改时保留编辑内容，重新打开可继续编辑（避免误丢改动）。
    pub fn close(&mut self) {
        self.open = false;
        if !self.doc.as_ref().is_some_and(|d| d.dirty) {
            self.doc = None;
            self.opts.start_point = None;
        }
        self.scene_changed = true;
    }

    /// 正在编辑的文件路径（面板打开且已加载时有效）；`PlanView` 用它决定 3D 预览读哪份工序文件。
    pub fn preview_path(&self) -> Option<&Path> {
        if !self.open {
            return None;
        }
        self.doc.as_ref().map(|d| d.path.as_path())
    }

    pub fn take_scene_changed(&mut self) -> bool {
        std::mem::take(&mut self.scene_changed)
    }

    fn resolve_path(&self, text: &str) -> PathBuf {
        let p = PathBuf::from(text.trim());
        if p.is_absolute() {
            p
        } else {
            self.cwd.join(p)
        }
    }

    fn dialog_dir(&self) -> PathBuf {
        if let Some(doc) = &self.doc {
            if let Some(p) = doc.path.parent() {
                if p.is_dir() {
                    return p.to_path_buf();
                }
            }
        }
        let p = self.resolve_path(&self.path_input);
        if let Some(d) = p.parent() {
            if d.is_dir() {
                return d.to_path_buf();
            }
        }
        if self.cwd.is_dir() {
            self.cwd.clone()
        } else {
            std::env::current_dir().unwrap_or_default()
        }
    }

    /// 重新读取路径框指向的工序文件，替换当前编辑内容（未保存修改丢弃）。
    fn load_current(&mut self) {
        let raw = self.path_input.trim().to_string();
        if raw.is_empty() {
            self.opts.status = Some(("请先填写或选择工序文件路径".into(), true));
            return;
        }
        let path = self.resolve_path(&raw);
        match load_doc(&path) {
            Ok(doc) => {
                self.path_input = path.display().to_string();
                self.opts.start_point = None;
                let tail = if doc.grouped {
                    String::new()
                } else {
                    "；当前工序未按点位成组，执行排序后按点位分组重排".to_string()
                };
                self.opts.status = Some((
                    format!(
                        "已加载 {}（{} 个点位 / {} 条工序）{}",
                        path.display(),
                        doc.file.points.len(),
                        doc.file.steps.len(),
                        tail
                    ),
                    false,
                ));
                self.doc = Some(doc);
                self.scene_changed = true;
            }
            Err(e) => {
                self.opts.status = Some((format!("加载失败：{e}"), true));
            }
        }
    }

    /// 校验并写回当前文件；成功后清脏标记、置场景刷新标志。
    fn save_current(&mut self) {
        let outcome: Result<String, String> = match self.doc.as_mut() {
            None => Err("还没有加载工序文件".to_string()),
            Some(doc) => {
                // 编辑面板只改点位/工序/默认参数。工作面（surface）可能已被 2.4 / 3.2 在后台
                // 重建，写盘前先取磁盘当前文件里的 surface 放进待写内容，不能用打开编辑器时的
                // 旧副本把它覆盖回去；目标文件读不出来时宁可不写。
                let mut to_save = doc.file.clone();
                match merge_surface_from_disk(&mut to_save, &doc.path) {
                    Err(msg) => Err(msg),
                    Ok(()) => {
                        // 内存里的面同步为磁盘最新版本（排序距离等也用最新的面）
                        doc.file.plane = to_save.plane.clone();
                        match validate_for_save(&to_save) {
                            Err(msg) => Err(format!("校验未通过，未写盘：{msg}")),
                            Ok(()) => match to_save.save(doc.path.to_string_lossy().as_ref()) {
                                Ok(()) => {
                                    doc.dirty = false;
                                    doc.grouped = is_grouped(&doc.file, &doc.order);
                                    Ok(format!(
                                        "已保存 {}（{} 个点位 / {} 条工序；工作面保留磁盘当前版本）；重新生成轨迹请走「工序文件」入口",
                                        doc.path.display(),
                                        doc.file.points.len(),
                                        doc.file.steps.len()
                                    ))
                                }
                                Err(e) => Err(format!("保存失败：{e:#}")),
                            },
                        }
                    }
                }
            }
        };
        match outcome {
            Ok(msg) => {
                self.scene_changed = true;
                self.opts.status = Some((msg, false));
            }
            Err(msg) => self.opts.status = Some((msg, true)),
        }
    }

    /// 另存为：先校验，选定新路径后写盘并把后续编辑目标切到新文件。
    fn save_as(&mut self) {
        let Some(doc) = self.doc.as_ref() else {
            self.opts.status = Some(("还没有加载工序文件".into(), true));
            return;
        };
        if let Err(msg) = validate_for_save(&doc.file) {
            self.opts.status = Some((format!("校验未通过，未另存：{msg}"), true));
            return;
        }
        let dir = self.dialog_dir();
        let name = doc
            .path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "process_targets.json".to_string());
        let dlg = rfd::FileDialog::new()
            .add_filter("工序文件（json）", &["json"])
            .set_directory(dir)
            .set_file_name(name);
        let Some(p) = dlg.save_file() else {
            return;
        };
        if let Some(d) = self.doc.as_mut() {
            d.path = p.clone();
        }
        self.path_input = p.display().to_string();
        self.save_current();
    }

    /// 渲染整个面板（放在左侧滚动区里）。
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("工序文件编辑");
            ui.weak("选文件 → 改点位工序/参数 → 排序 → 保存");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("收起").on_hover_text("收起编辑面板（3D 预览恢复默认工序文件）").clicked() {
                    self.close();
                }
            });
        });
        if !self.open {
            return;
        }
        ui.horizontal(|ui| {
            ui.label("文件");
            let w = ui.available_width().max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.path_input)
                    .desired_width(w)
                    .hint_text("工序文件路径（默认 JSON/process_targets.json）"),
            );
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("加载").on_hover_text("重新读取路径框里的工序文件（未保存修改丢弃）").clicked() {
                self.load_current();
            }
            if ui.button("选择文件…").on_hover_text("浏览选择一个 schema 4 工序文件并加载").clicked() {
                let dir = self.dialog_dir();
                let dlg = rfd::FileDialog::new()
                    .add_filter("工序文件（json）", &["json"])
                    .set_directory(dir);
                if let Some(p) = dlg.pick_file() {
                    self.path_input = p.display().to_string();
                    self.load_current();
                }
            }
        });
        ui.separator();
        if self.doc.is_some() {
            let action = match self.doc.as_mut() {
                Some(doc) => doc_ui(doc, ui, &mut self.opts),
                None => DocAction::None,
            };
            match action {
                DocAction::None => {}
                DocAction::Save => self.save_current(),
                DocAction::SaveAs => self.save_as(),
                DocAction::Reload => self.load_current(),
            }
        } else {
            ui.weak("尚未加载工序文件：输入路径后点「加载」，或点「选择文件…」浏览。");
            ui.weak("工序文件为 schema 4 的 process_targets.json（含 surface / points / steps）。");
        }
        ui.separator();
        if let Some((text, is_err)) = &self.opts.status {
            let color = if *is_err {
                egui::Color32::from_rgb(220, 90, 90)
            } else {
                egui::Color32::from_rgb(80, 170, 110)
            };
            ui.colored_label(color, text);
        }
    }
}

fn load_doc(path: &Path) -> Result<Doc, String> {
    let file = ProcessFile::load(path.to_string_lossy().as_ref()).map_err(|e| format!("{e:#}"))?;
    let order = initial_order(&file);
    let grouped = is_grouped(&file, &order);
    Ok(Doc {
        path: path.to_path_buf(),
        file,
        order,
        grouped,
        dirty: false,
    })
}

/// 保存前把待写内容的工作面换成磁盘当前版本的 `surface`（保护后台 2.4 / 3.2 重建的工作面）。
///
/// - 目标文件不存在（另存为到新路径）：沿用编辑中的面；
/// - 目标文件存在且能读：用它的 `surface` 替换待写内容里的 `surface`，其余字段仍写编辑结果；
/// - 目标文件存在但读不出来：返回 `Err`，**不写盘**（避免把损坏或半截文件覆盖成旧面）。
fn merge_surface_from_disk(to_save: &mut ProcessFile, path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Ok(());
    }
    let mut disk = ProcessFile::load(path.to_string_lossy().as_ref()).map_err(|e| {
        format!("保存前读取磁盘上的当前工序文件失败（为保护工作面，未写盘）：{e:#}")
    })?;
    to_save.plane = disk.plane.take();
    Ok(())
}

// ==========================================================================
// 面板正文
// ==========================================================================

struct PointBrief {
    id: String,
    kind: String,
    u: f64,
    v: f64,
    on_surface: bool,
}

fn doc_ui(doc: &mut Doc, ui: &mut egui::Ui, opts: &mut UiOpts) -> DocAction {
    let mut action = DocAction::None;

    ui.horizontal_wrapped(|ui| {
        if ui
            .button("保存到工序文件")
            .on_hover_text("先校验（op 字段白名单、点位引用、home 末尾、必填数值），通过后原子写回当前文件")
            .clicked()
        {
            action = DocAction::Save;
        }
        if ui.button("另存为…").clicked() {
            action = DocAction::SaveAs;
        }
        if ui
            .button("放弃修改并重载")
            .on_hover_text("丢弃未保存的编辑，重新读盘")
            .clicked()
        {
            action = DocAction::Reload;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.weak(format!(
            "点位 {} 个 · 工序 {} 条",
            doc.file.points.len(),
            doc.file.steps.len()
        ));
        if doc.dirty {
            ui.colored_label(egui::Color32::from_rgb(230, 170, 60), "● 有未保存的修改");
        } else {
            ui.weak("已与磁盘一致");
        }
    });
    ui.weak(format!("正在编辑：{}", doc.path.display()));
    ui.separator();

    // ---- 全局默认参数 ----
    egui::CollapsingHeader::new("全局默认参数 defaults（单条工序未覆盖时生效）")
        .default_open(false)
        .show(ui, |ui| {
            if defaults_ui(ui, &mut doc.file.defaults) {
                doc.dirty = true;
            }
        });

    // ---- 点位排序 ----
    let mut sort_clicked = false;
    egui::Frame::group(ui.style()).show(ui, |ui| {
        // 与点位卡片一样占满左侧栏宽度；左栏可拖宽，每帧按当前可用宽度重算
        ui.set_min_width(ui.available_width());
        ui.strong(format!("工作点位排序（{} 个）", doc.order.len()));
        if doc.order.is_empty() {
            ui.weak("工序文件里没有 points：先准备点位（3.3 识别或手工填写）后再排序");
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.label("初始工作点");
                let cur = opts
                    .start_point
                    .clone()
                    .filter(|s| doc.order.contains(s))
                    .unwrap_or_else(|| "（取当前首位）".to_string());
                egui::ComboBox::from_id_salt("proc_sort_start")
                    .selected_text(cur)
                    .width(130.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut opts.start_point, None, "（取当前首位）".to_string());
                        for id in &doc.order {
                            ui.selectable_value(&mut opts.start_point, Some(id.clone()), id.clone());
                        }
                    });
                ui.checkbox(&mut opts.two_opt, "2-opt 优化");
            });
            if ui
                .button("自动排序（初始点 → 最近邻）")
                .on_hover_text("从初始工作点出发，每次走到最近的未访问点；2-opt 再做路径区间反转优化（起点不变）")
                .clicked()
            {
                sort_clicked = true;
            }
            ui.weak("手动排序：点位卡片右上角 ↑ / ↓。排序会按点位把工序成组重排，保存后生效");
            ui.weak("多点/区域工序（raster / contour）不参与点位排序，固定在点工序之后；home 固定在末尾");
            if !doc.grouped {
                ui.colored_label(
                    egui::Color32::from_rgb(230, 170, 60),
                    "当前工序未按点位成组：执行任一排序（↑/↓ 或自动排序）后将重排工序序列",
                );
            }
        }
    });
    if sort_clicked && !doc.order.is_empty() {
        let start = opts
            .start_point
            .clone()
            .filter(|s| doc.order.contains(s))
            .unwrap_or_else(|| doc.order[0].clone());
        let before = path_length(&doc.order, &doc.file.points, doc.file.plane.as_ref());
        match sort_points(
            &doc.file.points,
            &start,
            doc.file.plane.as_ref(),
            opts.two_opt,
        ) {
            Ok(new_order) => {
                let after = path_length(&new_order, &doc.file.points, doc.file.plane.as_ref());
                doc.order = new_order;
                let new_steps = regroup_steps(&doc.file, &doc.order);
                doc.file.steps = new_steps;
                doc.grouped = true;
                doc.dirty = true;
                opts.status = Some((
                    format!(
                        "已从初始工作点 {start} 自动排序{}：路径长度 {before:.1} → {after:.1} mm；保存后写入文件",
                        if opts.two_opt { "（最近邻 + 2-opt）" } else { "（最近邻）" }
                    ),
                    false,
                ));
            }
            Err(e) => opts.status = Some((e, true)),
        }
    }

    // ---- 新增工作点位（空工序文件起步用） ----
    let points_empty = doc.file.points.is_empty();
    egui::CollapsingHeader::new("＋ 新增工作点位（填 id / u / v 等；id 留空自动编号 mN）")
        .default_open(points_empty)
        .show(ui, |ui| {
            new_point_ui(ui, opts, doc);
        });

    // ---- 点位卡片 + 逐点工序编辑 ----
    let ids: Vec<String> = doc.file.points.iter().map(|p| p.id.clone()).collect();
    let briefs: Vec<PointBrief> = doc
        .file
        .points
        .iter()
        .map(|p| PointBrief {
            id: p.id.clone(),
            kind: p.kind.clone(),
            u: p.u_mm,
            v: p.v_mm,
            on_surface: p.on_surface,
        })
        .collect();
    let defaults = doc.file.defaults.clone();
    let order_snapshot = doc.order.clone();
    let mut swap: Option<(usize, usize)> = None;
    let mut delete_step: Option<usize> = None;
    let mut delete_point: Option<String> = None;
    let mut add_point: Option<String> = None;
    let mut edited = false;
    {
        let steps = &mut doc.file.steps;
        for (pos, pid) in order_snapshot.iter().enumerate() {
            let Some(brief) = briefs.iter().find(|b| &b.id == pid) else {
                continue;
            };
            let step_ids: Vec<usize> = steps
                .iter()
                .enumerate()
                .filter(|(_, s)| step_owner(*s, &ids) == Some(pid.as_str()))
                .map(|(i, _)| i)
                .collect();
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("{}. {}", pos + 1, brief.id));
                    ui.weak(format!(
                        "{} · u={:.2} v={:.2} mm",
                        kind_label(&brief.kind),
                        brief.u,
                        brief.v
                    ));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(pos + 1 < order_snapshot.len(), egui::Button::new("↓"))
                            .on_hover_text("该点位下移一位")
                            .clicked()
                        {
                            swap = Some((pos, pos + 1));
                        }
                        if ui
                            .add_enabled(pos > 0, egui::Button::new("↑"))
                            .on_hover_text("该点位上移一位")
                            .clicked()
                        {
                            swap = Some((pos, pos - 1));
                        }
                        if ui
                            .small_button("删点")
                            .on_hover_text("删除该点位（要求：没有工序引用、未被多点/区域工序的 points 引用、无紧固件标注）")
                            .clicked()
                        {
                            delete_point = Some(pid.clone());
                        }
                    });
                });
                if !brief.on_surface {
                    ui.weak("离面点（on_surface=false）");
                }
                if step_ids.is_empty() {
                    ui.weak("暂无工序：点下方按钮添加，默认添加一条 approach");
                }
                for &si in &step_ids {
                    ui.separator();
                    let step = &mut steps[si];
                    ui.push_id(("pstep", si), |ui| {
                        let mut remove = false;
                        ui.horizontal_wrapped(|ui| {
                            ui.weak(format!("工序 #{}", si + 1));
                            let mut op_now = step.op.clone();
                            egui::ComboBox::from_id_salt("op")
                                .selected_text(op_label(&op_now))
                                .width(130.0)
                                .show_ui(ui, |ui| {
                                    for op in POINT_OPS {
                                        ui.selectable_value(&mut op_now, op.to_string(), op_label(op));
                                    }
                                });
                            if op_now != step.op {
                                let old_point = step.point.clone();
                                let mut new_step = with_step_op(step, &op_now);
                                if new_step.point.is_none() {
                                    new_step.point = old_point;
                                }
                                *step = new_step;
                                edited = true;
                            }
                            if ui.small_button("删除工序").clicked() {
                                remove = true;
                            }
                        });
                        if remove {
                            delete_step = Some(si);
                        }
                        edited |= step_params_ui(ui, step, &defaults);
                    });
                }
                ui.add_space(2.0);
                if ui
                    .button("＋ 添加工序（approach）")
                    .on_hover_text("在该点位工序组末尾添加一条默认 approach，可再改 op 与参数")
                    .clicked()
                {
                    add_point = Some(pid.clone());
                }
            });
        }
    }

    // ---- 其他工序（多点/区域/home，不参与点位排序） ----
    let extras: Vec<usize> = doc
        .file
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| step_owner(*s, &ids).is_none())
        .map(|(i, _)| i)
        .collect();
    if !extras.is_empty() {
        let title = format!(
            "其他工序（{} 条：多点/区域/home，不参与点位排序）",
            extras.len()
        );
        egui::CollapsingHeader::new(title)
            .default_open(true)
            .show(ui, |ui| {
                let steps = &mut doc.file.steps;
                for &si in &extras {
                    let step = &mut steps[si];
                    ui.push_id(("xstep", si), |ui| {
                        ui.separator();
                        let head = if step.op == "home" {
                            "回位（收尾）".to_string()
                        } else {
                            op_label(&step.op).to_string()
                        };
                        let readonly = if let Some(pts) = &step.points {
                            Some(format!("points: {}", pts.join(", ")))
                        } else if let Some(r) = &step.region {
                            Some(format!(
                                "region: [{:.1}, {:.1}, {:.1}, {:.1}]",
                                r[0], r[1], r[2], r[3]
                            ))
                        } else {
                            None
                        };
                        let mut remove = false;
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(format!("工序 #{} · {head}", si + 1));
                            if let Some(t) = &readonly {
                                ui.weak(t);
                            }
                            if ui.small_button("删除工序").clicked() {
                                remove = true;
                            }
                        });
                        if remove {
                            delete_step = Some(si);
                        }
                        edited |= step_params_ui(ui, step, &defaults);
                    });
                }
            });
    }

    // ---- 动作落地 ----
    if let Some((a, b)) = swap {
        doc.order.swap(a, b);
        let new_steps = regroup_steps(&doc.file, &doc.order);
        doc.file.steps = new_steps;
        doc.grouped = true;
        doc.dirty = true;
        opts.status = Some((
            format!(
                "已调整点位顺序：第 {} 位 ↔ 第 {} 位（保存后写入文件）",
                a + 1,
                b + 1
            ),
            false,
        ));
    } else if let Some(si) = delete_step {
        if si < doc.file.steps.len() {
            let op = doc.file.steps.remove(si).op;
            doc.grouped = is_grouped(&doc.file, &doc.order);
            doc.dirty = true;
            opts.status = Some((format!("已删除一条工序（{op}）；保存后生效"), false));
        }
    } else if let Some(pid) = add_point {
        let step = StepRecord {
            op: "approach".to_string(),
            point: Some(pid.clone()),
            ..StepRecord::default()
        };
        insert_step_for(&mut doc.file, &doc.order, &pid, step);
        doc.grouped = is_grouped(&doc.file, &doc.order);
        doc.dirty = true;
        opts.status = Some((
            format!("已为点位 {pid} 添加一条 approach 工序；保存后生效"),
            false,
        ));
    } else if let Some(pid) = delete_point {
        match point_delete_block_reason(&doc.file, &pid) {
            Some(why) => {
                opts.status = Some((
                    format!("未删除点位 {pid}：仍被{why}引用，请先删除相关工序或标注"),
                    true,
                ));
            }
            None => {
                doc.file.points.retain(|p| p.id != pid);
                doc.order.retain(|x| x != &pid);
                if opts.start_point.as_deref() == Some(pid.as_str()) {
                    opts.start_point = None;
                }
                doc.dirty = true;
                opts.status = Some((format!("已删除点位 {pid}；保存后写入文件"), false));
            }
        }
    } else if edited {
        doc.dirty = true;
    }

    action
}

// ==========================================================================
// 控件
// ==========================================================================

/// 新增点位的自动编号：`m<最小未用正整数>`（避开已有点位 id）。
fn new_point_id(existing: &[PointRecord]) -> String {
    let mut n = 1usize;
    loop {
        let cand = format!("m{n}");
        if !existing.iter().any(|p| p.id == cand) {
            return cand;
        }
        n += 1;
    }
}

/// 点位仍被引用而不能删除的原因；`None` = 可以删除。
fn point_delete_block_reason(file: &ProcessFile, id: &str) -> Option<String> {
    if file.steps.iter().any(|s| s.point.as_deref() == Some(id)) {
        return Some("该点位的工序".to_string());
    }
    if file
        .steps
        .iter()
        .any(|s| s.points.as_ref().is_some_and(|v| v.iter().any(|x| x == id)))
    {
        return Some("多点/区域工序的 points".to_string());
    }
    if file.obstacles.iter().any(|o| o.id == id)
        || file.points.iter().any(|p| p.id == id && p.obstacle.is_some())
    {
        return Some("紧固件标注/障碍".to_string());
    }
    None
}

/// 「新增工作点位」表单：点「新增点位」时把草稿转成 `PointRecord` 追加到 `points[]` 与点序末尾。
fn new_point_ui(ui: &mut egui::Ui, opts: &mut UiOpts, doc: &mut Doc) {
    let np = &mut opts.new_point;
    ui.horizontal_wrapped(|ui| {
        ui.label("编号 id");
        ui.add(
            egui::TextEdit::singleline(&mut np.id)
                .desired_width(70.0)
                .hint_text("留空自动 mN"),
        );
        ui.label("u(mm)");
        ui.add(egui::DragValue::new(&mut np.u).speed(0.5).max_decimals(3));
        ui.label("v(mm)");
        ui.add(egui::DragValue::new(&mut np.v).speed(0.5).max_decimals(3));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("kind");
        egui::ComboBox::from_id_salt("proc_new_kind")
            .selected_text(kind_label(&np.kind))
            .width(120.0)
            .show_ui(ui, |ui| {
                for (code, label) in KIND_OPTIONS {
                    ui.selectable_value(&mut np.kind, code.to_string(), label);
                }
            });
        ui.label("r(mm)");
        ui.add(
            egui::DragValue::new(&mut np.r)
                .speed(0.2)
                .max_decimals(3)
                .range(0.0..=1e6),
        );
        ui.label("yaw(°)");
        ui.add(egui::DragValue::new(&mut np.yaw).speed(1.0).max_decimals(3));
    });
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut np.on_surface, "在面上（on_surface）");
        if !np.on_surface {
            ui.label("z(mm，离面点的高度)");
            ui.add(egui::DragValue::new(&mut np.z).speed(0.5).max_decimals(3));
        }
    });
    if !ui.button("新增点位（追加到点序末尾）").clicked() {
        return;
    }
    let typed = np.id.trim().to_string();
    let final_id = if typed.is_empty() {
        new_point_id(&doc.file.points)
    } else {
        typed
    };
    if doc.file.points.iter().any(|p| p.id == final_id) {
        opts.status = Some((format!("点位 id `{final_id}` 已存在，请换一个编号"), true));
        return;
    }
    let (u, v) = (np.u, np.v);
    let p = PointRecord {
        id: final_id.clone(),
        u_mm: np.u,
        v_mm: np.v,
        kind: np.kind.clone(),
        r_mm: np.r.max(0.0),
        yaw_deg: np.yaw,
        on_surface: np.on_surface,
        z_mm: if np.on_surface { None } else { Some(np.z) },
        source: "manual".to_string(),
        note: "可视化终端·工序编辑新增".to_string(),
        ..PointRecord::default()
    };
    doc.file.points.push(p);
    doc.order.push(final_id.clone());
    doc.dirty = true;
    np.id.clear();
    opts.start_point = None;
    opts.status = Some((
        format!(
            "已新增点位 {final_id}（u={u:.2}, v={v:.2}）；保存后写入文件，可在下方给它添加工序或排序"
        ),
        false,
    ));
}

/// 可选数值覆盖：未设时显示默认值并标注「默认」；拖动即写入覆盖（`Some`），点「默认」清回 `None`。
fn opt_f64(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut Option<f64>,
    fallback: f64,
    speed: f64,
    range: Option<(f64, f64)>,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        let mut val = v.unwrap_or(fallback);
        let mut dv = egui::DragValue::new(&mut val).speed(speed).max_decimals(3);
        if let Some((lo, hi)) = range {
            dv = dv.range(lo..=hi);
        }
        if ui.add(dv).changed() {
            *v = Some(val);
            changed = true;
        }
        if v.is_some() {
            if ui
                .small_button("默认")
                .on_hover_text("清除本步覆盖，改用默认值")
                .clicked()
            {
                *v = None;
                changed = true;
            }
        } else {
            ui.weak(format!("默认 {fallback}"));
        }
    });
    changed
}

fn opt_vec3(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut Option<[f64; 3]>,
    on_value: [f64; 3],
    hint: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        let mut on = v.is_some();
        if ui.checkbox(&mut on, label).changed() {
            *v = if on { Some(on_value) } else { None };
            changed = true;
        }
        if let Some(arr) = v.as_mut() {
            for (k, x) in arr.iter_mut().enumerate() {
                let pre = match k {
                    0 => "X ",
                    1 => "Y ",
                    _ => "Z ",
                };
                if ui
                    .add(egui::DragValue::new(x).speed(0.05).max_decimals(4).prefix(pre))
                    .changed()
                {
                    changed = true;
                }
            }
        } else {
            ui.weak(hint);
        }
    });
    changed
}

fn opt_vec4(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut Option<[f64; 4]>,
    on_value: [f64; 4],
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        let mut on = v.is_some();
        if ui.checkbox(&mut on, label).changed() {
            *v = if on { Some(on_value) } else { None };
            changed = true;
        }
        if let Some(arr) = v.as_mut() {
            for (k, x) in arr.iter_mut().enumerate() {
                let pre = match k {
                    0 => "u0 ",
                    1 => "u1 ",
                    2 => "v0 ",
                    _ => "v1 ",
                };
                if ui
                    .add(egui::DragValue::new(x).speed(0.5).max_decimals(3).prefix(pre))
                    .changed()
                {
                    changed = true;
                }
            }
        } else {
            ui.weak("默认不使用区域");
        }
    });
    changed
}

fn opt_orient(ui: &mut egui::Ui, v: &mut Option<String>) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.label("orient 姿态");
        let cur = v
            .clone()
            .unwrap_or_else(|| "不写（用点位自带 yaw）".to_string());
        egui::ComboBox::from_id_salt("proc_orient")
            .selected_text(cur)
            .width(190.0)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_value(v, None, "不写（用点位自带 yaw）")
                    .changed()
                {
                    changed = true;
                }
                if ui
                    .selectable_value(v, Some("tangent".to_string()), "tangent（沿路径切向）")
                    .changed()
                {
                    changed = true;
                }
            });
    });
    changed
}

fn fallback_label(m: u8) -> &'static str {
    match m {
        1 => "1 PTP",
        2 => "2 笛卡尔",
        3 => "3 伺服",
        _ => "（非法值，请选 1~3）",
    }
}

fn defaults_ui(ui: &mut egui::Ui, d: &mut TargetDefaults) -> bool {
    let mut changed = false;
    egui::Grid::new("proc_defaults_grid")
        .num_columns(2)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.label("approach_mm 接近高度");
            changed |= ui
                .add(egui::DragValue::new(&mut d.approach_mm).speed(0.5).max_decimals(3).range(0.0..=1e6))
                .changed();
            ui.end_row();
            ui.label("lift_mm 抬起高度");
            changed |= ui
                .add(egui::DragValue::new(&mut d.lift_mm).speed(0.5).max_decimals(3).range(0.0..=1e6))
                .changed();
            ui.end_row();
            ui.label("v_mm_s 过渡速度");
            changed |= ui
                .add(egui::DragValue::new(&mut d.v_mm_s).speed(0.5).max_decimals(3).range(0.001..=1e6))
                .changed();
            ui.end_row();
            ui.label("feed_v_mm_s 进给速度");
            changed |= ui
                .add(egui::DragValue::new(&mut d.feed_v_mm_s).speed(0.5).max_decimals(3).range(0.001..=1e6))
                .changed();
            ui.end_row();
            ui.label("settle_s 段末停顿");
            changed |= ui
                .add(egui::DragValue::new(&mut d.settle_s).speed(0.05).max_decimals(3).range(0.0..=1e6))
                .changed();
            ui.end_row();
            ui.label("fallback_mode 回退方案");
            egui::ComboBox::from_id_salt("proc_fallback")
                .selected_text(fallback_label(d.fallback_mode))
                .width(160.0)
                .show_ui(ui, |ui| {
                    for m in 1u8..=3 {
                        if ui
                            .selectable_value(&mut d.fallback_mode, m, fallback_label(m))
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
            ui.end_row();
            ui.label("tool_axis_source 工具轴来源");
            egui::ComboBox::from_id_salt("proc_axis_src")
                .selected_text(d.tool_axis_source.clone())
                .width(160.0)
                .show_ui(ui, |ui| {
                    for s in ["feed", "normal"] {
                        if ui
                            .selectable_value(&mut d.tool_axis_source, s.to_string(), s)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
            ui.end_row();
        });
    changed
}

/// 一条工序的参数编辑（按 op 只显示该 op 白名单内的字段）；返回是否有修改。
fn step_params_ui(ui: &mut egui::Ui, step: &mut StepRecord, d: &TargetDefaults) -> bool {
    let mut changed = false;
    match step.op.as_str() {
        "approach" => {
            changed |= opt_f64(ui, "depth_mm 压入深度 mm", &mut step.depth_mm, 0.0, 0.1, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "approach_mm 上方高度 mm", &mut step.approach_mm, d.approach_mm, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "feed_v_mm_s 进给速度 mm/s", &mut step.feed_v_mm_s, d.feed_v_mm_s, 0.5, Some((0.001, 1e6)));
            changed |= opt_f64(ui, "lift_mm 进给后抬起 mm", &mut step.lift_mm, d.lift_mm, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_above_s 上方停顿 s", &mut step.dwell_above_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_feed_s 到位停顿 s", &mut step.dwell_feed_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_vec3(ui, "feed_dir 进给方向", &mut step.feed_dir, [0.0, 0.0, -1.0], "默认 −法向");
            changed |= opt_vec3(ui, "approach_dir 上方方向", &mut step.approach_dir, [0.0, 0.0, 1.0], "默认 −feed_dir");
            changed |= opt_orient(ui, &mut step.orient);
        }
        "sweep" => {
            changed |= opt_f64(ui, "height_mm 扫掠高度 mm", &mut step.height_mm, 0.0, 0.1, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "v_mm_s 扫掠速度 mm/s", &mut step.v_mm_s, d.v_mm_s, 0.5, Some((0.001, 1e6)));
            changed |= opt_f64(ui, "lift_mm 扫完抬起 mm", &mut step.lift_mm, 0.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_end_s 段末停顿 s", &mut step.dwell_end_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_orient(ui, &mut step.orient);
        }
        "retract" => {
            changed |= opt_f64(ui, "height_mm 抬到高度 mm", &mut step.height_mm, d.lift_mm, 0.5, Some((0.0, 1e6)));
        }
        "arc" => {
            changed |= opt_f64(ui, "radius_mm 半径 mm（必填）", &mut step.radius_mm, 1.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "angle_deg 角度 °", &mut step.angle_deg, 360.0, 1.0, None);
            changed |= opt_f64(ui, "v_mm_s 速度 mm/s", &mut step.v_mm_s, d.v_mm_s, 0.5, Some((0.001, 1e6)));
            changed |= opt_f64(ui, "lift_mm 走完抬起 mm", &mut step.lift_mm, 0.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_end_s 段末停顿 s", &mut step.dwell_end_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_orient(ui, &mut step.orient);
        }
        "helix" => {
            changed |= opt_f64(ui, "radius_mm 半径 mm（必填）", &mut step.radius_mm, 1.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "pitch_mm 螺距 mm/圈（必填）", &mut step.pitch_mm, 1.0, 0.1, None);
            changed |= opt_f64(ui, "turns 圈数", &mut step.turns, 1.0, 0.1, None);
            changed |= opt_f64(ui, "v_mm_s 速度 mm/s", &mut step.v_mm_s, d.v_mm_s, 0.5, Some((0.001, 1e6)));
            changed |= opt_f64(ui, "lift_mm 走完抬起 mm", &mut step.lift_mm, 0.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_end_s 段末停顿 s", &mut step.dwell_end_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_orient(ui, &mut step.orient);
        }
        "raster" | "contour" => {
            changed |= opt_vec4(ui, "region 区域 [u0,u1,v0,v1]", &mut step.region, [0.0, 100.0, 0.0, 100.0]);
            if step.op == "raster" {
                changed |= opt_f64(ui, "pitch_mm 行距 mm（自动排栅格）", &mut step.pitch_mm, 5.0, 0.5, None);
            }
            changed |= opt_f64(ui, "height_mm 路径高度 mm", &mut step.height_mm, d.lift_mm, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "fillet_mm 圆角 mm（contour 生效）", &mut step.fillet_mm, 5.0, 0.5, None);
            changed |= opt_f64(ui, "v_mm_s 速度 mm/s", &mut step.v_mm_s, d.v_mm_s, 0.5, Some((0.001, 1e6)));
            changed |= opt_f64(ui, "lift_mm 走完抬起 mm", &mut step.lift_mm, 0.0, 0.5, Some((0.0, 1e6)));
            changed |= opt_f64(ui, "dwell_end_s 段末停顿 s", &mut step.dwell_end_s, d.settle_s, 0.05, Some((0.0, 1e6)));
            changed |= opt_orient(ui, &mut step.orient);
        }
        "home" => {
            ui.weak("收尾动作：关节空间回到 JSON/current_state.json 的 current（固定在 steps 末尾）");
        }
        other => {
            ui.colored_label(
                egui::Color32::from_rgb(220, 90, 90),
                format!("未知 op `{other}`：保存校验会拒绝，请删除或修正"),
            );
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(id: &str, u: f64, v: f64) -> PointRecord {
        PointRecord {
            id: id.to_string(),
            u_mm: u,
            v_mm: v,
            ..PointRecord::default()
        }
    }

    fn step(op: &str, point: Option<&str>) -> StepRecord {
        StepRecord {
            op: op.to_string(),
            point: point.map(|s| s.to_string()),
            ..StepRecord::default()
        }
    }

    #[test]
    fn initial_order_prefers_step_appearance_then_points() {
        let mut f = ProcessFile::default();
        f.points = vec![pt("a", 0.0, 0.0), pt("b", 1.0, 0.0), pt("c", 2.0, 0.0)];
        f.steps = vec![step("approach", Some("b")), step("approach", Some("a"))];
        assert_eq!(
            initial_order(&f),
            vec!["b".to_string(), "a".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn regroup_moves_whole_point_groups_and_keeps_extras_home_last() {
        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 0.0, 0.0), pt("h2", 10.0, 0.0)];
        let mut c = step("contour", None);
        c.points = Some(vec!["h1".to_string(), "h2".to_string()]);
        f.steps = vec![
            step("approach", Some("h1")),
            step("approach", Some("h2")),
            step("retract", Some("h2")),
            c,
            step("retract", Some("h1")),
            step("home", None),
        ];
        let order = vec!["h2".to_string(), "h1".to_string()];
        assert!(!is_grouped(&f, &initial_order(&f)));
        let out = regroup_steps(&f, &order);
        let ops: Vec<(String, Option<String>)> = out
            .iter()
            .map(|s| (s.op.clone(), s.point.clone()))
            .collect();
        assert_eq!(ops[0], ("approach".into(), Some("h2".into())));
        assert_eq!(ops[1], ("retract".into(), Some("h2".into())));
        assert_eq!(ops[2], ("approach".into(), Some("h1".into())));
        assert_eq!(ops[3], ("retract".into(), Some("h1".into())));
        assert_eq!(ops[4].0, "contour");
        assert_eq!(ops[5].0, "home");
        let mut g = f.clone();
        g.steps = out;
        assert!(is_grouped(&g, &order));
    }

    #[test]
    fn auto_sort_starts_at_given_point_and_two_opt_does_not_worsen() {
        let mut f = ProcessFile::default();
        f.points = vec![
            pt("p1", 0.0, 0.0),
            pt("p2", 10.0, 0.0),
            pt("p3", 5.0, 5.0),
            pt("p4", 0.0, 10.0),
            pt("p5", 10.0, 10.0),
        ];
        let greedy = sort_points(&f.points, "p1", None, false).unwrap();
        assert_eq!(greedy[0], "p1");
        assert_eq!(greedy.len(), 5);
        let greedy_len = path_length(&greedy, &f.points, None);
        let opt = sort_points(&f.points, "p1", None, true).unwrap();
        assert_eq!(opt[0], "p1");
        assert_eq!(opt.len(), 5);
        for id in ["p1", "p2", "p3", "p4", "p5"] {
            assert_eq!(opt.iter().filter(|x| x.as_str() == id).count(), 1);
        }
        let opt_len = path_length(&opt, &f.points, None);
        assert!(
            opt_len <= greedy_len + 1e-9,
            "2-opt 不应增加路径长度：{greedy_len} → {opt_len}"
        );
        assert!(sort_points(&f.points, "nope", None, false).is_err());
    }

    #[test]
    fn switching_op_drops_fields_not_allowed_by_new_op() {
        let mut s = step("sweep", Some("h1"));
        s.height_mm = Some(2.0);
        s.feed_v_mm_s = Some(8.0);
        let a = with_step_op(&s, "approach");
        assert_eq!(a.op, "approach");
        assert_eq!(a.point.as_deref(), Some("h1"));
        assert!(a.height_mm.is_none(), "sweep 的 height_mm 不能带到 approach");
        assert_eq!(a.feed_v_mm_s, Some(8.0));
        assert!(crate::planning::op::validate_step_fields(&a).is_ok());

        let mut b = step("approach", Some("h1"));
        b.depth_mm = Some(0.5);
        let c = with_step_op(&b, "sweep");
        assert!(c.depth_mm.is_none());
        assert_eq!(c.point.as_deref(), Some("h1"));
        assert!(crate::planning::op::validate_step_fields(&c).is_ok());
    }

    #[test]
    fn validate_rejects_bad_home_and_missing_point() {
        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 0.0, 0.0), pt("h2", 1.0, 0.0)];
        f.steps = vec![step("home", None), step("approach", Some("h1"))];
        assert!(validate_for_save(&f).is_err());
        f.steps = vec![step("approach", Some("h1")), step("home", None)];
        assert!(validate_for_save(&f).is_ok());
        f.steps = vec![step("approach", Some("h9"))];
        assert!(validate_for_save(&f).is_err());
        let mut bad = step("approach", Some("h1"));
        bad.height_mm = Some(1.0);
        f.steps = vec![bad];
        assert!(validate_for_save(&f).is_err());
    }

    #[test]
    fn add_step_inserts_in_the_right_point_group() {
        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 0.0, 0.0), pt("h2", 10.0, 0.0), pt("h3", 20.0, 0.0)];
        f.steps = vec![
            step("approach", Some("h1")),
            step("approach", Some("h2")),
            step("home", None),
        ];
        let order = initial_order(&f);
        insert_step_for(&mut f, &order, "h3", step("approach", Some("h3")));
        let owners: Vec<Option<&str>> = f.steps.iter().map(|s| s.point.as_deref()).collect();
        assert_eq!(
            owners,
            vec![Some("h1"), Some("h2"), Some("h3"), None]
        );
        insert_step_for(&mut f, &order, "h1", step("retract", Some("h1")));
        let ops: Vec<&str> = f.steps.iter().map(|s| s.op.as_str()).collect();
        assert_eq!(
            ops,
            vec!["approach", "retract", "approach", "approach", "home"]
        );
    }

    #[test]
    fn kind_and_op_labels_are_chinese() {
        for (code, label) in KIND_OPTIONS {
            assert_ne!(label, code, "点位类型 {code} 的中文显示不能还是英文代码");
            assert_eq!(kind_label(code), label, "类型下拉应显示中文标签");
        }
        for op in POINT_OPS {
            assert_ne!(op_label(op), op, "工序 {op} 的中文显示不能还是英文代码");
        }
        assert_eq!(kind_label("hole"), "圆孔");
        assert_eq!(kind_label("aruco"), "ArUco 标记");
        assert_eq!(kind_label("自定义类型"), "自定义类型", "未登记的值原样显示");
        assert_eq!(op_label("approach"), "接近（压入）");
        assert_eq!(op_label("retract"), "抬刀");
        assert_eq!(op_label("raster"), "栅格");
        assert_eq!(op_label("home"), "回位");
        assert_eq!(op_label("未知op"), "未知op", "未登记的值原样显示");
    }

    #[test]
    fn editor_shows_chinese_kind_and_op_labels() {
        let dir = std::env::temp_dir().join(format!("plan_edit_labels_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("process_targets.json");
        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 10.0, 20.0)];
        f.steps = vec![step("approach", Some("h1"))];
        f.save(path.to_string_lossy().as_ref()).unwrap();
        let mut ed = ProcEditor::new(dir.clone());
        ed.open(&path);
        assert!(ed.doc.is_some(), "加载失败：{:?}", ed.opts.status);
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1200.0, 1400.0),
        ));
        let mut texts: Vec<String> = Vec::new();
        for _ in 0..2 {
            let out = ctx.run(input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ed.ui(ui);
                });
            });
            texts = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some(t.galley.text().to_string()),
                    _ => None,
                })
                .collect();
        }
        let joined = texts.join(" | ");
        assert!(joined.contains("圆孔"), "类型应显示中文「圆孔」：{joined}");
        assert!(
            joined.contains("接近（压入）"),
            "工序下拉应显示中文「接近（压入）」：{joined}"
        );
        assert!(joined.contains("工作点位排序（1 个）"), "排序栏应显示：{joined}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn new_point_id_skips_used_and_delete_requires_no_reference() {
        let existing = vec![pt("m1", 0.0, 0.0), pt("m2", 1.0, 0.0), pt("h9", 2.0, 0.0)];
        assert_eq!(new_point_id(&existing), "m3");

        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 0.0, 0.0), pt("h2", 10.0, 0.0)];
        let mut c = step("contour", None);
        c.points = Some(vec!["h1".into(), "h2".into()]);
        f.steps = vec![step("approach", Some("h1")), c];
        assert!(point_delete_block_reason(&f, "h1").is_some(), "被工序引用不能删");
        assert!(
            point_delete_block_reason(&f, "h2").is_some(),
            "被多点工序 points 引用不能删"
        );
        f.steps.clear();
        assert!(point_delete_block_reason(&f, "h1").is_none());
        assert!(point_delete_block_reason(&f, "h2").is_none());
    }

    /// 空工序文件（现场 process_targets.json 就是 0 点位 / 0 工序）也要能打开面板并渲染
    /// 展开的「新增工作点位」表单（不能 panic）。
    #[test]
    fn empty_process_file_editor_renders_new_point_form() {
        let dir = std::env::temp_dir().join(format!("plan_edit_empty_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("process_targets.json");
        ProcessFile::default()
            .save(path.to_string_lossy().as_ref())
            .unwrap();
        let mut ed = ProcEditor::new(dir.clone());
        ed.open(&path);
        assert!(ed.doc.is_some(), "空工序文件应能加载：{:?}", ed.opts.status);
        assert_eq!(ed.doc.as_ref().map(|d| d.file.points.len()), Some(0));
        let ctx = egui::Context::default();
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ed.ui(ui);
                });
            });
        }
        // 面板上确实画出了「新增点位」按钮（空文件时新增点位区默认展开）
        let out = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ed.ui(ui);
            });
        });
        let has_add_btn = out.shapes.iter().any(|s| match &s.shape {
            egui::Shape::Text(t) => t.galley.text().contains("新增点位（追加到点序末尾）"),
            _ => false,
        });
        assert!(has_add_btn, "空工序文件时「新增点位」按钮应可见");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn editor_loads_edits_sorts_and_saves_round_trip() {
        let dir = std::env::temp_dir().join(format!("plan_edit_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("process_targets.json");
        let mut f = ProcessFile::default();
        f.points = vec![pt("h1", 10.0, 20.0), pt("h2", 30.0, 40.0)];
        f.steps = vec![
            step("approach", Some("h1")),
            step("retract", Some("h1")),
            step("approach", Some("h2")),
            step("home", None),
        ];
        f.holes.push(crate::kernel::work::HoleRecord::default());
        f.save(path.to_string_lossy().as_ref()).unwrap();

        let mut ed = ProcEditor::new(dir.clone());
        ed.open(&path);
        assert!(ed.is_open());
        assert_eq!(ed.preview_path(), Some(path.as_path()));
        assert!(ed.doc.is_some(), "默认路径应能加载：{:?}", ed.opts.status);

        // headless 渲染两帧：不能 panic
        let ctx = egui::Context::default();
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ed.ui(ui);
                });
            });
        }

        // 模拟编辑：给 h1 加一条 sweep（高度 1.0），把 h2 调到首位，保存
        if let Some(doc) = ed.doc.as_mut() {
            let mut s = step("sweep", Some("h1"));
            s.height_mm = Some(1.0);
            insert_step_for(&mut doc.file, &doc.order, "h1", s);
            // 新增一个点位与一条工序（空点位文件起步的同一路径）
            doc.file.points.push(pt("m3", 50.0, 60.0));
            doc.order.push("m3".to_string());
            insert_step_for(&mut doc.file, &doc.order, "m3", step("approach", Some("m3")));
            doc.order.swap(0, 1);
            doc.file.steps = regroup_steps(&doc.file, &doc.order);
            doc.dirty = true;
        }
        ed.save_current();
        assert!(
            ed.opts.status.as_ref().is_some_and(|(_, e)| !*e),
            "保存应成功：{:?}",
            ed.opts.status
        );
        let back = ProcessFile::load(path.to_string_lossy().as_ref()).unwrap();
        let ops: Vec<&str> = back.steps.iter().map(|s| s.op.as_str()).collect();
        assert_eq!(
            ops,
            vec!["approach", "approach", "retract", "sweep", "approach", "home"]
        );
        assert_eq!(back.steps[0].point.as_deref(), Some("h2"));
        assert_eq!(back.steps[3].height_mm, Some(1.0));
        assert_eq!(back.steps[4].point.as_deref(), Some("m3"));
        assert_eq!(back.points.len(), 3);
        assert_eq!(back.holes.len(), 1, "非工序字段（observations）应原样保留");
        let _ = std::fs::remove_file(&path);
    }

    /// 保存时工作面以磁盘当前版本为准：编辑器打开后后台重建的面（surface 变了）不能被旧副本覆盖；
    /// 点位/工序/默认参数的编辑照常写入，内存里的面也同步为磁盘最新。
    #[test]
    fn save_keeps_disk_surface_and_updates_memory() {
        let dir = std::env::temp_dir().join(format!("plan_edit_surface_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("process_targets.json");
        let mut f = ProcessFile::default();
        f.plane = Some(Surface::plane(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            0.0,
            "s_old",
            "p_old",
        ));
        f.points = vec![pt("h1", 10.0, 20.0)];
        f.steps = vec![step("approach", Some("h1"))];
        f.save(path.to_string_lossy().as_ref()).unwrap();
        let mut ed = ProcEditor::new(dir.clone());
        ed.open(&path);
        assert!(ed.doc.is_some(), "加载失败：{:?}", ed.opts.status);
        // 打开编辑器后，把内存里的面模拟成旧/过期内容（还没有写盘）
        if let Some(doc) = ed.doc.as_mut() {
            if let Some(s) = doc.file.plane.as_mut() {
                s.surface_id = "s_stale_in_memory".to_string();
            }
        }
        // 外部（后台 2.4 / 3.2）重建工作面：磁盘上的 surface_id 改成 s_new
        let mut disk = ProcessFile::load(path.to_string_lossy().as_ref()).unwrap();
        disk.plane.as_mut().unwrap().surface_id = "s_new".to_string();
        disk.save(path.to_string_lossy().as_ref()).unwrap();
        // 用户继续编辑点位与默认参数
        if let Some(doc) = ed.doc.as_mut() {
            doc.file.points.push(pt("h2", 30.0, 40.0));
            doc.file.defaults.settle_s = 0.5;
            doc.dirty = true;
        }
        ed.save_current();
        assert!(
            ed.opts.status.as_ref().is_some_and(|(_, e)| !*e),
            "保存应成功：{:?}",
            ed.opts.status
        );
        let back = ProcessFile::load(path.to_string_lossy().as_ref()).unwrap();
        assert_eq!(
            back.plane.as_ref().unwrap().surface_id,
            "s_new",
            "保存不能把磁盘上的工作面覆盖回旧版本"
        );
        assert_eq!(back.points.len(), 2, "点位编辑要写入");
        assert_eq!(back.defaults.settle_s, 0.5, "默认参数编辑要写入");
        assert_eq!(
            ed.doc.as_ref().unwrap().file.plane.as_ref().unwrap().surface_id,
            "s_new",
            "内存里的工作面也应同步为磁盘最新"
        );
        let _ = std::fs::remove_file(&path);
    }
}
