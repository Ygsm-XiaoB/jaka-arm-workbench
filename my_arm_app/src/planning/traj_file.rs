//! 轨迹文件的写出（段 + 接缝 + 段级 automode/wait）与欧拉角连续性修正。
//!
//! 轨迹结构与不变量：
//! - **拼接**产物合并为 **1 段**，段内 `seams` 记录每个拼接点的圆角与在伺服流中的起止帧号；
//! - **分段**产物为 N 段，每段独立 `keys`/`points`/`wait`/`automode`；
//! - `points[].t` 是**段内相对时间**（每段从 0 开始）——执行端逐段独立调度，
//!   且 `wait` 不占帧，全局时间会在段间出现空洞；
//! - `planned_duration = Σ(duration + wait)`；
//!
//! 写盘用"写临时文件 + `rename`"做原子替换，避免中途失败留下半截轨迹文件。

use std::fs::File;
use std::io::Write;
use anyhow::{Context, ensure};

use crate::kernel::kinematics::KinematicsSolver;
use crate::public::utils::continuous_euler_deg;

/// 一段可执行轨迹（schema 3 的元素）。
pub struct SegmentOut {
    /// 段号：从 0 起、文件内唯一（日志 / 记录 / 分析端都靠它对齐）
    pub num: usize,
    /// 该段的**生成方式链**：每拼接进来一段就追加一个元素，元素取值：`free_pose` / `joint`。
    /// 用于区分参与拼接的分段的生成类型，单段产物恒为长度 1。
    /// automode 的推荐规则要按整条链判（见 `automode::attach_automode`）。
    pub mode: Vec<String>,
    /// 段级推荐方案："1".."3" / "none"；执行端 `6 auto` 逐段读它
    pub automode: Option<String>,
    /// 本段执行完后的停顿（秒）。**只在段级**，不逐点写；拼接产物恒为 0；末段恒为 0
    pub wait: f64,
    /// 本段 `points` 的时长，**不含 wait**。
    /// 实际值是重采样算出的总时长 `D`，而 `points[].t` 写的是 `i × dt`
    /// （采样时刻也用 `i × dt` 取，两者同一坐标轴）；因为 `N = ceil(D/dt)`，
    /// 所以 `N×dt ≥ D`，实际回放时长等于 `N×dt`（比 `D` 多不到一帧，不累积）。
    pub duration: f64,
    /// 段内拼接记录（拼接产物 N-1 条；分段产物为空）
    pub seams: Vec<SeamRecord>,
    pub keys: Vec<TrajKeyPoint>,
    pub points: Vec<TrajServoPoint>,
}

/// 一个拼接点的校验与圆角结果。
#[derive(serde::Serialize, Clone, Debug)]
pub struct SeamRecord {
    pub radius_rad: f64,    // 实际采用的圆角半径（**关节空间弧长**，rad）
    pub turn_rad: f64,      // 接缝两侧关节空间速度方向夹角（rad，0 = 直行）
    pub trim_pts: usize,    // 接缝两侧各被圆角吃掉的点数
    pub max_dev_mm: f64,    // 圆角带来的末端几何偏差（mm，FK 实测）
    pub start_pt: usize,    // 圆角在合并后 `points` 中的起始帧号（含）
    pub end_pt: usize,      // 圆角在合并后 `points` 中的结束帧号（含）
    pub key_at: usize,      // 接缝落在合并后 `keys` 的下标（便于分析端定位）
}

#[derive(serde::Serialize)]
pub struct TrajKeyPoint {
    pub q: [f64; 6],
    /// 关键点带位姿；伺服流点没有
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pose_mm_deg: Option<[f64; 6]>,
}

#[derive(serde::Serialize)]
pub struct TrajServoPoint {
    pub q: [f64; 6],
    /// 段内相对时间（秒，从 0 开始，步长 dt）
    pub t: f64,
}

/// 逐帧步长预算校验：最大单步超过预算（含 5% 容差）直接拒绝写出。
/// 只统计相邻点的单轴最大增量（rad），不改变轨迹；返回实际的最大单步。
pub fn check_step_budget(traj: &[[f64; 6]], step_budget: f64) -> anyhow::Result<f64> {
    ensure!(!traj.is_empty(), "轨迹为空");
    let mut max_delta = 0.0_f64;
    for i in 1..traj.len() {
        for j in 0..6 {
            let delta = (traj[i][j] - traj[i - 1][j]).abs();
            if delta > max_delta {
                max_delta = delta;
            }
        }
    }
    println!(
        "轨迹统计: {} 个点, 最大单步关节增量: {:.5} rad",
        traj.len(),
        max_delta
    );
    ensure!(
        max_delta <= step_budget * 1.05,
        "最大单步 {:.5} rad 超过逐帧步长预算 {:.5} rad，已拒绝写出。请缩小运动幅度或降低 global_scale",
        max_delta,
        step_budget
    );
    println!("安全检查通过：增量平滑，适合直接下发实机。");
    Ok(max_delta)
}

/// 关键点 → 带位姿的 `keys`（只对关键点算 FK，并做欧拉角连续性修正）。
///
/// `pose_mm_deg` 是 `[X,Y,Z(mm), R,P,Y(度)]`，欧拉角为 ZYX 顺序，
/// 逐点做"翻转 ±180°/±360° 到离上一点最近"的连续性修正，避免同一个姿态在文件里
/// 出现 179° → −179° 的跳变（下游按角度差做判定的地方会直接误判）。
pub fn build_keys(
    solver: &mut KinematicsSolver,
    key_points: &[[f64; 6]],
) -> anyhow::Result<Vec<TrajKeyPoint>> {
    let mut keys = Vec::with_capacity(key_points.len());
    let mut prev_euler: Option<[f64; 3]> = None;
    let mut euler_jump_max = 0.0_f64;
    for q in key_points.iter() {
        let pose = solver.solve_fk(q)?;
        let (roll, pitch, yaw) = pose.rotation.euler_angles();
        let raw = [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()];
        let euler = continuous_euler_deg(prev_euler, raw);
        if let Some(prev) = prev_euler {
            for k in 0..3 {
                euler_jump_max = euler_jump_max.max((euler[k] - prev[k]).abs());
            }
        }
        prev_euler = Some(euler);
        let trans = pose.translation.vector;
        keys.push(TrajKeyPoint {
            q: *q,
            pose_mm_deg: Some([
                trans.x * 1000.0,
                trans.y * 1000.0,
                trans.z * 1000.0,
                euler[0],
                euler[1],
                euler[2],
            ]),
        });
    }
    println!(
        "关键点位姿欧拉角最大单步跳变: {:.3}°（已做连续性修正）",
        euler_jump_max
    );
    Ok(keys)
}

/// 伺服流 → `points`（时间戳是**段内相对时间**，从 0 起、步长 dt）。
pub fn build_points(traj: &[[f64; 6]], dt: f64) -> Vec<TrajServoPoint> {
    traj.iter()
        .enumerate()
        .map(|(i, q)| TrajServoPoint {
            q: *q,
            t: i as f64 * dt,
        })
        .collect()
}

/// 写 schema 3 轨迹文件（手工拼 JSON，保持"每个 key/point 一行"的竖排格式）。
///
/// 顶层 `source` 表示**这个文件从哪来**：
/// `planning`（生成端）/ `vision_record`（视觉录制端）/ 'process'（工序文件）；
/// 每段自己的生成方式看 `segments[].mode`。按"不兼容旧格式"的决定，**不加 `serde(alias)`**。
///
/// 入参：`dt` 伺服周期（秒）、`scale` 全局速度比例、`tool_id` 工具编号（0 = 法兰）、
/// `segments` 至少一段。失败即 `Err`（临时文件残留，目标文件保持原状）。
pub fn save_traj(
    path: &str,
    dt: f64,
    scale: f64,
    tool_id: u8,
    source: &str,
    segments: &[SegmentOut],
) -> anyhow::Result<()> {
    save_traj_full(path, dt, scale, tool_id, source, segments, None)
}

/// 带 `vision` 扩展段的写出（附录 E §6.2）。
///
/// 视觉录制产物除了标准 schema 3 内容外，还要多一个顶层 `vision` 段。
/// 执行端与分析端的 serde 结构里**不声明**这个字段，`serde_json` 会自动忽略，
/// 所以不带 `vision` 段的文件仍能被它们正常读取；反过来老的执行端读新文件也没问题。
pub fn save_traj_full(
    path: &str,
    dt: f64,
    scale: f64,
    tool_id: u8,
    source: &str,
    segments: &[SegmentOut],
    vision: Option<&serde_json::Value>,
) -> anyhow::Result<()> {
    ensure!(!segments.is_empty(), "没有可写出的分段");
    ensure!(
        matches!(source, "planning" | "vision_record" | "process"),
        "轨迹来源 source={:?} 非法（只能是 planning / vision_record / process）",
        source
    );
    let planned_duration: f64 = segments.iter().map(|s| s.duration + s.wait).sum();

    let tmp = format!("{}.tmp", path);
    {
        let handle =
            File::create(&tmp).with_context(|| format!("创建临时轨迹文件失败: {}", tmp))?;
        let mut writer = std::io::BufWriter::new(handle);

        writeln!(writer, "{{")?;
        writeln!(writer, "  \"schema\": 3,")?;
        writeln!(writer, "  \"dt\": {},", dt)?;
        writeln!(writer, "  \"scale\": {},", scale)?;
        writeln!(writer, "  \"tool_id\": {},", tool_id)?;
        writeln!(writer, "  \"source\": {},", serde_json::to_string(source)?)?;
        writeln!(writer, "  \"planned_duration\": {},", planned_duration)?;
        writeln!(writer, "  \"segments\": [")?;
        for (si, seg) in segments.iter().enumerate() {
            let seg_tail = if si + 1 < segments.len() { "," } else { "" };
            writeln!(writer, "    {{")?;
            writeln!(writer, "      \"num\": {},", seg.num)?;
            writeln!(writer, "      \"mode\": {},", serde_json::to_string(&seg.mode)?)?;
            match &seg.automode {
                Some(a) => writeln!(writer, "      \"automode\": {},", serde_json::to_string(a)?)?,
                None => writeln!(writer, "      \"automode\": null,")?,
            }
            writeln!(writer, "      \"wait\": {},", seg.wait)?;
            writeln!(writer, "      \"duration\": {},", seg.duration)?;

            writeln!(writer, "      \"seams\": [")?;
            for (ki, seam) in seg.seams.iter().enumerate() {
                let t = if ki + 1 < seg.seams.len() { "," } else { "" };
                writeln!(writer, "        {}{}", serde_json::to_string(seam)?, t)?;
            }
            writeln!(writer, "      ],")?;

            writeln!(writer, "      \"keys\": [")?;
            for (i, k) in seg.keys.iter().enumerate() {
                let tail = if i + 1 < seg.keys.len() { "," } else { "" };
                writeln!(writer, "        {}{}", serde_json::to_string(k)?, tail)?;
            }
            writeln!(writer, "      ],")?;

            writeln!(writer, "      \"points\": [")?;
            for (i, p) in seg.points.iter().enumerate() {
                let tail = if i + 1 < seg.points.len() { "," } else { "" };
                writeln!(writer, "        {}{}", serde_json::to_string(p)?, tail)?;
            }
            writeln!(writer, "      ]")?;
            writeln!(writer, "    }}{}", seg_tail)?;
        }
        match vision {
            Some(v) => {
                writeln!(writer, "  ],")?;
                // 缩进 2 空格后逐行写出，保持文件可读（vision 段可能有上万条采样）。
                // 先把"纯数字数组"压成一行再输出：`to_string_pretty` 会把 `T_bp`/`T_fp`（7 元组）
                // 拆成 7 行，每条采样占 20+ 行，整个 vision 段完全没法看。压平后与 `points` 的紧凑写法一致。
                let text = compact_numeric_arrays(&serde_json::to_string_pretty(v)?);
                let mut first = true;
                for line in text.lines() {
                    if first {
                        writeln!(writer, "  \"vision\": {}", line)?;
                        first = false;
                    } else {
                        writeln!(writer, "  {}", line)?;
                    }
                }
            }
            None => {
                writeln!(writer, "  ]")?;
            }
        }
        writeln!(writer, "}}")?;
        writer.flush()?;
    }
    std::fs::rename(&tmp, path)
        .with_context(|| format!("原子替换轨迹文件失败: {} -> {}", tmp, path))?;

    println!(
        "轨迹已保存至: {}（schema=3, 来源={}, {} 段, 计划总时长 {:.3}s）",
        path,
        source,
        segments.len(),
        planned_duration
    );
    for seg in segments {
        println!(
            "  段 {} [{}]：{} 关键点 / {} 伺服点 / 时长 {:.3}s / wait {:.2}s / automode {} / 接缝 {} 处{}",
            seg.num,
            seg.mode.join("+"),
            seg.keys.len(),
            seg.points.len(),
            seg.duration,
            seg.wait,
            seg.automode.as_deref().unwrap_or("未定"),
            seg.seams.len(),
            if seg.seams.is_empty() {
                String::new()
            } else {
                format!(
                    "（半径 {}）",
                    seg.seams
                        .iter()
                        .map(|s| format!("{:.3}rad", s.radius_rad))
                        .collect::<Vec<_>>()
                        .join(" / ")
                )
            }
        );
    }
    println!();
    Ok(())
}

/// 把 pretty JSON 里"只含数字的数组"压成一行。
///
/// `serde_json::to_string_pretty` 会把 `[1.0, 2.0, …]` 拆成每个元素一行；
/// `vision.target_traj` 每条采样都带 `T_bp`/`T_fp` 两个 7 元组，文件被撑到几万行没法看。
/// 这里只压纯数字数组（不碰对象数组、不碰字符串），压完与 `points` 的紧凑写法一致。
fn compact_numeric_arrays(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            // 数组里不会嵌套 `[`（数字数组 / 对象数组），所以第一个 `]` 一定是它的结尾
            if let Some(end) = (i + 1..chars.len()).find(|&j| chars[j] == ']') {
                let inner: String = chars[i + 1..end].iter().collect();
                let only_nums = !inner.trim().is_empty()
                    && inner.chars().all(|c| {
                        c.is_ascii_digit()
                            || c == '.'
                            || c == '-'
                            || c == '+'
                            || c == 'e'
                            || c == 'E'
                            || c == ','
                            || c.is_whitespace()
                    });
                if only_nums {
                    out.push('[');
                    out.push_str(&inner.split_whitespace().collect::<Vec<_>>().join(""));
                    out.push(']');
                    i = end + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

