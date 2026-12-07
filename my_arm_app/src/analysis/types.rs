//! 分析器读取的两种输入文件结构（实机记录 / 轨迹文件）。
//!
//! 单位：关节角 rad；位姿 mm + deg；时间秒（记录文件的 `t` 是相对第一个样本的时间）。
//! 记录文件是 schema 2 的对象格式，轨迹文件是 schema 3 的段数组。

use serde::Deserialize;

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct RecordPoint {
    pub(crate) t: f64,
    // 键名就是 `joint_rad` / `joint_cmd_rad`：没有 `serde(alias)`，即**不兼容**旧键名
    // `q` / `q_cmd`；旧记录会明确报缺字段，要分析就重新跑一次实机。
    pub(crate) joint_rad: [f64; 6],
    pub(crate) joint_cmd_rad: [f64; 6],
    // 执行端记录会带末端位姿；旧记录没有这个字段，用 default 兼容。
    // 注意：分析仍以近 `joint_rad`（关节角，弧度）经 FK 重算为准（重采样/平滑后的位姿才与关节曲线对齐），
    // 这个字段只用于"记录是否自包含位姿"的统计与人工对照。
    #[serde(default)]
    pub(crate) pose_mm_deg: Option<[f64; 6]>,

    // ======================================================================
    // 视觉字段（附录 E §6.3）。记录文件仍是 schema 2，
    // 只追加这些**可选**字段；不带视觉的实机记录照旧能读（全部 default = None）。
    // 时间轴约定：`t` 是记录线程的样本时间，`t_vis` 是该样本所用视觉观测的
    // **采集时刻**（同一时间轴），两者之差就是这条样本的视觉延迟。
    //
    // 分析端暂未消费这些字段（`analysis::pipeline` 仍只画位置/速度/示波），
    // 所以这里显式允许 dead_code：**字段的存在本身就是契约**，
    // 视觉录制写它们、分析端以后要用它们，不能因为"现在没人读"就删掉。
    // ======================================================================
    /// 视觉观测的时间戳（s，与 `t` 同一时间轴）
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) t_vis: Option<f64>,
    /// **工作基准平面（标定板）**在手内相机系下的位姿 `[x,y,z(mm), qx,qy,qz,qw]`（PnP 原始输出）。
    /// 落盘键为 `T_bp`/`T_fp`（旧 `T_bt`/`T_ft` 不再兼容）。
    /// 本字段目前没有任何写盘路径填充（`#[serde(default)]` 恒为 `None`）。
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) t_ci_p: Option<[f64; 7]>,
    /// 用**指令位姿**合成的目标在基座系位姿（录制主路径）
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) t_bp_cmd: Option<[f64; 7]>,
    /// 用**实测位姿**合成的目标在基座系位姿（`cmd_unreliable` 时的对照）
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) t_bp_meas: Option<[f64; 7]>,
    /// `|q_cmd − q_actual|` 超阈值，该样本的 `t_bp_cmd` 不可信
    #[allow(dead_code)]
    #[serde(default)]
    pub(crate) cmd_unreliable: bool,
}

/// 记录文件对象格式：`{"schema": 2, "points": [...]}`。
#[derive(Deserialize, Debug, Clone)]
pub(crate) struct RecordFile {
    pub(crate) schema: u32,
    // 执行时使用的工具编号；缺失该字段的记录按 0（法兰）处理
    #[serde(default)]
    pub(crate) tool_id: u8,
    pub(crate) points: Vec<RecordPoint>,
}

/// 轨迹文件的只读视图（schema 3：段数组）。
/// `{"schema":3, "dt":.., "scale":.., "planned_duration":.., "segments":[...]}`。
/// 只取分析需要的字段（`q` 与 `t`），`keys`/`pose` 只用于统计位姿。
/// 只支持 schema 3，schema 2 不再解析。
#[derive(Deserialize, Debug, Clone)]
pub(crate) struct TrajFileForAnalysis {
    #[serde(default)]
    pub(crate) schema: u32,
    #[serde(default)]
    pub(crate) dt: f64,
    // 轨迹文件带工具编号（规划端写入）
    #[serde(default)]
    pub(crate) tool_id: u8,
    /// 规划时的速度倍率（`global_scale`）；缺失按 `None`（不显示）
    #[serde(default)]
    pub(crate) scale: Option<f64>,
    /// 规划器给出的整条轨迹时长（秒，含 wait）；缺失按 `None`
    #[serde(default)]
    pub(crate) planned_duration: Option<f64>,
    #[serde(default)]
    pub(crate) segments: Vec<TrajSegmentForAnalysis>,
}

/// 轨迹文件里的一段。
#[derive(Deserialize, Debug, Clone)]
pub(crate) struct TrajSegmentForAnalysis {
    #[serde(default)]
    pub(crate) num: usize,
    /// 段内 points 时长（秒，不含 wait）
    #[serde(default)]
    pub(crate) duration: f64,
    /// 本段执行完后的停顿（秒）
    #[serde(default)]
    pub(crate) wait: f64,
    #[serde(default)]
    pub(crate) keys: Vec<TrajPointForAnalysis>,
    #[serde(default)]
    pub(crate) points: Vec<TrajPointForAnalysis>,
}

#[derive(Deserialize, Debug, Clone)]
pub(crate) struct TrajPointForAnalysis {
    pub(crate) q: [f64; 6],
    #[serde(default)]
    pub(crate) t: Option<f64>,
    // 轨迹文件的 keys 自带 `pose_mm_deg`，这里只用于统计是否带位姿
    #[serde(default)]
    pub(crate) pose_mm_deg: Option<[f64; 6]>,
}

/// 一个规划段的时序（拼接后的大时间轴，单位秒）。
///
/// 只对轨迹文件有值：分析端把各段按 `duration + wait` 顺序拼起来，
/// 段内的 `points[].t` 是相对该段起点的时刻。实机记录没有这些信息（记录文件不存段结构）。
#[derive(Clone, Debug)]
pub(crate) struct SegmentSpan {
    /// 段号（轨迹文件的 `num`）
    pub(crate) num: usize,
    /// 运动区间 `[起, 止]`（含首不含尾）
    pub(crate) move_span: (f64, f64),
    /// 段后等待区间；`wait = 0` 时为 `None`
    pub(crate) wait_span: Option<(f64, f64)>,
}

/// 轨迹文件头的时间规划摘要（实机记录没有 → `None`）。
#[derive(Clone, Debug, Default)]
pub(crate) struct PlanSummary {
    /// 段数
    pub(crate) segments: usize,
    /// 运动时长合计（秒）
    pub(crate) move_s: f64,
    /// 等待时长合计（秒）
    pub(crate) wait_s: f64,
    /// 速度倍率
    pub(crate) scale: Option<f64>,
    /// 规划器给出的总时长（秒）；缺失时用 `move_s + wait_s`
    pub(crate) planned_duration: Option<f64>,
}

/// 关节空间**弧长剖面**：6 维关节角的累积欧氏弧长 `s` 及其时间导数。
///
/// 时间规划就发生在这一维上（`joint_s_curve` 对"从 0 走到总弧长"的虚拟轴做
/// 梯形/S 曲线规划），所以它是**唯一能直接从曲线读出 `t_acc / t_cru / v_max`** 的量：
/// 末端笛卡尔量（工具图那三列）都是 `q` 经 FK、再过雅可比变的非线性映射，
/// 单段内形状会走样（匀速段可能画成斜降）。
///
/// 单位：`s` 是 rad（6 维欧氏弧长，不是单关节角），后面依次 rad/s、rad/s²、rad/s³。
///
/// 同时带一条**笛卡尔弧长**剖面（末端走过的路径长度 `s_c`，mm）：两条弧长并排看，
/// 等于"关节转 1 rad 末端走多少 mm"，能看出段内雅可比的变化（末端走得快/慢）。
#[derive(Clone, Debug, Default)]
pub(crate) struct ArcProfile {
    /// 累积弧长 `s`（首点恒为 0）
    pub(crate) s: Vec<[f64; 1]>,
    /// 弧长速度 `s' = |q̇|`
    pub(crate) vel: Vec<[f64; 1]>,
    /// 弧长加速度 `s'' = d|q̇|/dt`
    pub(crate) acc: Vec<[f64; 1]>,
    /// 弧长加加速度 `s'''`
    pub(crate) jerk: Vec<[f64; 1]>,
    /// 笛卡尔累积路径长度 `s_c`（mm，首点恒为 0）
    pub(crate) cart_s: Vec<[f64; 1]>,
    /// 笛卡尔弧长速度 `s_c' = |v|`（mm/s）
    pub(crate) cart_vel: Vec<[f64; 1]>,
    /// 笛卡尔弧长加速度 `s_c'' = d|v|/dt`（mm/s²）
    pub(crate) cart_acc: Vec<[f64; 1]>,
    /// 笛卡尔弧长加加速度（mm/s³）
    pub(crate) cart_jerk: Vec<[f64; 1]>,
}

/// 运动学诊断量（第 7 列用）：雅可比奇异度、关节限位利用率、跟踪误差。
///
/// 前两项来自**数值雅可比**（`q±δ` 各跑一次 FK，中心差分）：
/// 项目里 `JacobianModel` 只有 trait、`RsBullet` 没暴露解析雅可比，所以只能这样算。
/// 为了让 65035 点的记录也能跑，雅可比按 stride 降采样（约 800 点）算完再线性插值回全长度。
#[derive(Clone, Debug, Default)]
pub(crate) struct Diagnostics {
    /// 可操作度 `√det(J·Jᵀ)`：雅可比按 **SI 约定**（位置行 m/rad、姿态行 rad/rad），
    /// 所以单位是 **m³**；接近 0 = 接近奇异。想彻底无量纲要用归一化雅可比（除以关节限位）。
    pub(crate) manipulability: Vec<[f64; 1]>,
    /// 条件数 `σmax/σmin`（无量纲、≥1；越大越接近奇异）。**前提**：雅可比两块量级可比（SI 约定）
    pub(crate) cond: Vec<[f64; 1]>,
    /// **限位归一化**可操作度：`Jn = J·diag(v_max)`（列 = 该关节满速时的末端旋量），
    /// 再按整段最大奇异值把位置块/姿态块各自缩到 1 量级 → 数值 ∈ [0,1]，**完全无量纲**（1 = 最灵巧）
    pub(crate) norm_manip: Vec<[f64; 1]>,
    /// 限位归一化的条件数（无量纲、≥1，跨单位/跨机器人可比）
    pub(crate) norm_cond: Vec<[f64; 1]>,
    /// 6 关节速度利用率 `|q̇_j|/v_max_j` + 第 7 列恒 1.0（100% 参考线）
    pub(crate) vel_util: Vec<[f64; 7]>,
    /// 6 关节跟踪误差 `|q_cmd − q|`（rad）；轨迹文件没有指令 → 全 0
    pub(crate) track_err: Vec<[f64; 6]>,
}


