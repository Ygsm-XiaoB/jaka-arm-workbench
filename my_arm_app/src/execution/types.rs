//! 轨迹文件（schema 3）结构与加载。
//!
//! - 文件是**段数组**，每段有自己的 keys/points/wait/automode；
//! - 拼接产物只有 1 段（段内 `seams` 记录圆角与在伺服流中的起止帧号）；
//! - `points[].t` 是**段内相对时间**，执行端逐段独立调度；
//!
//! 单位口径：关节角 rad、笛卡尔位姿 mm + deg，`wait` / `duration` 为秒。
//! 加载失败一律返回 `Err`（在任何运动开始之前就挡掉），不做部分加载。

use std::fs::File;
use std::io::BufReader;

/// 一个接缝（只解析执行端会用到的字段，供日志与分段核对）。
#[derive(Debug, Clone, Default)]
pub struct SeamInfo {
    pub radius_rad: f64,
    pub turn_rad: f64,
    pub max_dev_mm: f64,
    pub start_pt: usize,
    pub end_pt: usize,
}

/// 一段可执行轨迹。
#[derive(Debug, Clone, Default)]
pub struct LoadedSegment {
    pub num: usize,
    /// 生成方式链（见 `SegmentOut::mode`）；单段产物长度为 1
    pub mode: Vec<String>,
    /// 段级推荐方案："1".."3" / "none"（执行端只有三个方案）
    pub automode: Option<String>,
    /// 本段执行完后的停顿（秒）
    pub wait: f64,
    /// 本段 points 时长（不含 wait）
    pub duration: f64,
    pub seams: Vec<SeamInfo>,
    pub keys: Vec<TrajPoint>,
    pub points: Vec<TrajPoint>,
}

/// 整份轨迹文件。
#[derive(Debug, Clone, Default)]
pub struct LoadedTraj {
    pub dt: f64,
    pub scale: f64,
    pub schema: u32,
    pub tool_id: u8,
    /// 文件来源（附录 E §6.2）：只表示"文件从哪来"——`planning` / `vision_record`；生成方式看各段的 `mode`。
    pub source: String,
    /// 全部段时长 + 全部 wait
    pub planned_duration: f64,
    pub segments: Vec<LoadedSegment>,
}

/// 轨迹点：关节角 + 末端位姿+ 段内时间。
#[derive(Debug, Clone)]
pub struct TrajPoint {
    pub joints: [f64; 6],
    pub pose: Option<[f64; 6]>,
    pub t: Option<f64>,
}

#[derive(serde::Deserialize)]
struct V3Point {
    q: [f64; 6],
    #[serde(default)]
    pose_mm_deg: Option<[f64; 6]>,
    #[serde(default)]
    t: Option<f64>,
}

#[derive(serde::Deserialize)]
struct V3Seam {
    #[serde(default)]
    radius_rad: f64,
    #[serde(default)]
    turn_rad: f64,
    #[serde(default)]
    max_dev_mm: f64,
    #[serde(default)]
    start_pt: usize,
    #[serde(default)]
    end_pt: usize,
}

#[derive(serde::Deserialize)]
struct V3Segment {
    #[serde(default)]
    num: usize,
    #[serde(default)]
    mode: Vec<String>,
    #[serde(default)]
    automode: Option<String>,
    #[serde(default)]
    wait: f64,
    #[serde(default)]
    duration: f64,
    #[serde(default)]
    seams: Vec<V3Seam>,
    #[serde(default)]
    keys: Vec<V3Point>,
    points: Vec<V3Point>,
}

#[derive(serde::Deserialize)]
struct V3File {
    #[serde(default)]
    schema: u32,
    #[serde(default)]
    dt: f64,
    #[serde(default)]
    scale: f64,
    #[serde(default)]
    tool_id: u8,
    #[serde(default)]
    source: String,
    #[serde(default)]
    planned_duration: f64,
    #[serde(default)]
    segments: Vec<V3Segment>,
}

/// 加载阶段的完整校验（**只做检查，不改任何数据**）。
///
/// 逐点限位/有限值校验**只在这里**：执行端不再自己遍历一遍 `points`（那份重复实现已删），
/// 调用链是 `load_traj` → 本函数，任何下发都以"能通过本函数"为前提。
///
/// 判据都取"确定会导致执行出错或被控制器拒绝"的硬条件，历史轨迹必须能通过：
/// - `dt` / `scale` 必须是有限正数；`wait` / `duration` 非负有限；
/// - 每段 `points` 非空、每个关节数组 6 个有限值且在 A5 限位内；
/// - `keys`（若存在）同样校验（方案 1~4 用它下发）；
/// - `points[].t` 若存在：从 0 起、严格递增；
/// - 接缝帧号落在 `points` 范围内；`automode` 只能是 1~3 或 none。
fn validate_segments(file: &V3File) -> anyhow::Result<()> {
    use crate::config::{A5_JOINT_MAX, A5_JOINT_MIN};

    anyhow::ensure!(
        file.dt.is_finite() && file.dt > 0.0,
        "轨迹 dt={} 非法（必须是有限正数）",
        file.dt
    );
    anyhow::ensure!(
        file.scale.is_finite() && file.scale > 0.0,
        "轨迹 scale={} 非法（必须是有限正数）",
        file.scale
    );

    let check_q = |label: &str, q: &[f64; 6], which: &str| -> anyhow::Result<()> {
        anyhow::ensure!(
            q.iter().all(|v| v.is_finite()),
            "{label} 的{which}含非有限关节角: {:?}",
            q
        );
        for j in 0..6 {
            anyhow::ensure!(
                q[j] >= A5_JOINT_MIN[j] && q[j] <= A5_JOINT_MAX[j],
                "{label} 的{which} J{}={:.3} rad 超出 A5 限位 [{:.3}, {:.3}]",
                j + 1,
                q[j],
                A5_JOINT_MIN[j],
                A5_JOINT_MAX[j]
            );
        }
        Ok(())
    };

    for (idx, seg) in file.segments.iter().enumerate() {
        let label = format!("段 {}（第 {} 段）", seg.num, idx + 1);
        anyhow::ensure!(!seg.points.is_empty(), "{label} 没有任何伺服点（points 为空）");
        anyhow::ensure!(
            seg.wait.is_finite() && seg.wait >= 0.0,
            "{label} 的 wait={} 非法",
            seg.wait
        );
        anyhow::ensure!(
            seg.duration.is_finite() && seg.duration >= 0.0,
            "{label} 的 duration={} 非法",
            seg.duration
        );
        if let Some(a) = seg.automode.as_deref() {
            anyhow::ensure!(
                matches!(a, "none" | "1" | "2" | "3"),
                "{label} 的 automode={:?} 不是 1~3 / none",
                a
            );
        }

        for (k, p) in seg.points.iter().enumerate() {
            check_q(&label, &p.q, &format!("第 {} 个伺服点", k + 1))?;
        }
        for (k, p) in seg.keys.iter().enumerate() {
            check_q(&label, &p.q, &format!("第 {} 个关键点", k + 1))?;
        }

        // 时间戳：只要某段点了 `t`，就必须是"从 0 起、严格递增"的段内相对时间
        let ts: Vec<Option<f64>> = seg.points.iter().map(|p| p.t).collect();
        if ts.iter().any(|t| t.is_some()) {
            // 半截时间戳（一部分点带 `t`、一部分不带）必须先报错：执行端只在"全有"时才用
            // `t`，否则整段按 `i × dt` 补齐 —— 那样 `t` 会被静默丢弃、回放速度悄悄变了。
            if let Some(k) = ts.iter().position(|t| t.is_none()) {
                anyhow::bail!(
                    "{label} 的第 {} 个伺服点没有 `t`：时间戳要么每点都给、要么整段都不给",
                    k + 1
                );
            }
            let ts: Vec<f64> = ts.into_iter().flatten().collect();
            anyhow::ensure!(
                ts[0].abs() <= 1e-6,
                "{label} 的首个时间戳 {} 不是从 0 开始",
                ts[0]
            );
            for w in ts.windows(2) {
                anyhow::ensure!(
                    w[1] > w[0],
                    "{label} 的时间戳没有严格递增（{} → {}）",
                    w[0],
                    w[1]
                );
            }
        }

        for seam in &seg.seams {
            anyhow::ensure!(
                seam.start_pt <= seam.end_pt && seam.end_pt < seg.points.len(),
                "{label} 的接缝帧号 {}~{} 超出伺服点范围（共 {} 点）",
                seam.start_pt,
                seam.end_pt,
                seg.points.len()
            );
        }
    }
    println!("轨迹校验通过：{} 段、dt={}s、scale={}", file.segments.len(), file.dt, file.scale);
    Ok(())
}

/// 公共的轨迹加载：只负责读文件 + 解析，不掺任何仿真实机特有逻辑。
pub fn load_traj(path: &std::path::Path) -> anyhow::Result<LoadedTraj> {
    println!("加载轨迹文件: {}", path.display());
    let file = File::open(path)?;
    let value: serde_json::Value = serde_json::from_reader(BufReader::new(file))?;
    let parsed: V3File = serde_json::from_value(value)
        .map_err(|e| anyhow::anyhow!("解析 schema 3 轨迹失败: {}", e))?;
    if parsed.schema != 3 {
        anyhow::bail!(
            "不支持的轨迹 schema={}（本程序只接受 schema=3，请用 traj_planning 重新生成）",
            parsed.schema
        );
    }
    if parsed.segments.is_empty() {
        anyhow::bail!("轨迹文件没有任何分段（segments 为空）");
    }
    // 在**任何运动开始之前**把坏文件挡掉：关节值/时间戳/接缝帧号/automode 若等到执行中途才暴露，
    // 机械臂已经在动；空首段更会让后续"取首个路点"直接失败。
    validate_segments(&parsed)?;

    let mut segments = Vec::with_capacity(parsed.segments.len());
    for seg in parsed.segments {
        let points: Vec<TrajPoint> = seg
            .points
            .into_iter()
            .map(|p| TrajPoint {
                joints: p.q,
                pose: p.pose_mm_deg,
                t: p.t,
            })
            .collect();
        let keys: Vec<TrajPoint> = if seg.keys.is_empty() {
            points.clone()
        } else {
            seg.keys
                .into_iter()
                .map(|p| TrajPoint {
                    joints: p.q,
                    pose: p.pose_mm_deg,
                    t: p.t,
                })
                .collect()
        };
        let seams: Vec<SeamInfo> = seg
            .seams
            .into_iter()
            .map(|s| SeamInfo {
                radius_rad: s.radius_rad,
                turn_rad: s.turn_rad,
                max_dev_mm: s.max_dev_mm,
                start_pt: s.start_pt,
                end_pt: s.end_pt,
            })
            .collect();
        segments.push(LoadedSegment {
            num: seg.num,
            mode: seg.mode,
            automode: seg.automode,
            wait: seg.wait,
            duration: seg.duration,
            seams,
            keys,
            points,
        });
    }

    println!(
        "已加载 {} 段（schema=3, 来源={}, dt={}s, scale={}, 工具={}, 计划总时长={:.3}s）",
        segments.len(),
        if parsed.source.is_empty() { "?" } else { &parsed.source },
        parsed.dt,
        parsed.scale,
        parsed.tool_id,
        parsed.planned_duration
    );
    for seg in &segments {
        println!(
            "  段 {} [{}]：{} 关键点 / {} 伺服点 / 时长 {:.3}s / wait {:.2}s / automode {} / 接缝 {} 处",
            seg.num,
            seg.mode.join("+"),
            seg.keys.len(),
            seg.points.len(),
            seg.duration,
            seg.wait,
            seg.automode.as_deref().unwrap_or("未提供"),
            seg.seams.len()
        );
        for seam in &seg.seams {
            println!(
                "    接缝：转角 {:.1}°，半径 {:.4} rad，末端偏差 {:.2} mm，伺服帧 {}~{}",
                seam.turn_rad.to_degrees(),
                seam.radius_rad,
                seam.max_dev_mm,
                seam.start_pt,
                seam.end_pt
            );
        }
    }
    Ok(LoadedTraj {
        dt: parsed.dt,
        scale: parsed.scale,
        schema: 3,
        tool_id: parsed.tool_id,
        source: parsed.source,
        planned_duration: parsed.planned_duration,
        segments,
    })
}
