//! 段描述与执行层：手工规划与工序生成共用的一条"段 → 轨迹"通道。
//!
//! 两种入口只负责**产出** [`SegmentPlan`]：
//! - 手工规划（`interactive::run`）：终端问答 → 规划 → 得到每一段；
//! - 工序生成（`op::run_op`）：工序文件 v3 → op 展开 → 得到每一段。
//!
//! 执行层 [`execute_segments`] 负责"拼接 / 定稿 / 落盘"，与入口无关。这样
//! "后处理唯一一套"延伸成"段循环唯一一套"。
//!
//! # `SeamPolicy`
//!
//! 拼接失败时的两种态度：
//! - [`SeamPolicy::Degrade`]：改成本段独立、上一段停顿按默认 1.0s（**工序链与手工规划都用这个**）；
//! - [`SeamPolicy::Abort`]：直接报错，不产出轨迹（保留给"两段必须连续、不许降级"的调用方）。
//!
//! 工序链取 `Degrade`：接缝判据（接缝转角 / 可用过渡长度）不过时，宁可多一次停车与 1.0s 停顿，
//! 也要把整条工序跑完并落盘——否则现场一处接缝不过就得整份工序重来。
//! 降级后两段**几何仍首尾相接**（本段起点就是上一段末点的 FK 位姿），只是接缝处不圆滑。

use nalgebra as na;

use super::finalize::{FinalizeCfg, finalize};
use crate::kernel::kinematics::KinematicsSolver;
use super::{SeamParams, SegmentOut, TimeLaw, append_with_seam, check_seam};
use crate::tool::ToolFrame;

/// 本段与**下一段**的关系：由"本段结束时"的选择决定。
///
/// - `Merge`：下一段接到本段末尾（走接缝判据 + 关节空间圆角），本段末尾不停顿
/// - `Separate`：下一段独立成段，本段结束时要问停顿
///
/// 住在段描述层而不是交互层：`SegmentPlan::link` 是它的主要消费者，而交互层只是
/// 决定填哪个值。之前定义在 `interactive.rs` 里，让本文件反向依赖交互流程。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Link {Merge, Separate,}

/// 一段"待执行"的轨迹：已 IK 的关节点 + 设计与时间律。
pub struct SegmentPlan {
    /// 原始 IK 关节序列（rad），拼接时会被圆角改写
    pub raw: Vec<[f64; 6]>,
    /// 设计位姿曲线（free_pose 才有），用于定稿时的几何偏差统计
    pub design: Option<Vec<na::Isometry3<f64>>>,
    /// 生成方式链（单段恒为 1 个元素，拼接后 >1）
    pub modes: Vec<String>,
    /// 本段的时间律（关节弧长 / 笛卡尔等速）
    pub time_law: TimeLaw,
    /// 与**上一段**的关系：`Merge` = 拼接到上一段末尾；`Separate` = 独立成段
    pub link: Link,
    /// 段末停顿（秒）；`None` = 不设（拼接段恒为 0）
    pub wait: Option<f64>,
    /// 打印与错误定位用的标签（如 "op 3 进给段"）
    pub label: String,
}

impl SegmentPlan {
    /// 构造一个独立段的简写（`link = Separate`、无停顿、`free_pose` 模式）。
    pub fn free_pose(raw: Vec<[f64; 6]>, design: Option<Vec<na::Isometry3<f64>>>, law: TimeLaw) -> Self {
        Self {
            raw,
            design,
            modes: vec!["free_pose".to_string()],
            time_law: law,
            link: Link::Separate,
            wait: None,
            label: String::new(),
        }
    }
}

/// 拼接失败时的处理策略（见模块头）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamPolicy {
    /// 降级为独立段 + 默认停留（工序链与手工规划都用这个）
    Degrade,
    /// 直接报错，不产出轨迹（保留给要求严格连续的调用方）
    Abort,
}

/// 执行期的上下文（借用打包，避免参数爆炸）。
pub struct ExecCtx<'a> {
    pub solver: &'a mut KinematicsSolver,
    pub tool: &'a ToolFrame,
    pub fcfg: &'a FinalizeCfg<'a>,
    pub seam: &'a SeamParams,
    pub policy: SeamPolicy,
}

/// 降级时的默认停留时长（`Degrade` 补上，`Abort` 不用）
const DEGRADE_WAIT_S: f64 = 1.0;

/// 把一串段执行到底：拼接 → 定稿 → 返回 `segments`（不落盘）。
///
/// 与手工规划的段循环**共用** `append_with_seam` / `finalize` / 拼接与定稿校验；
/// **但不再跑 `verify_segment`（限位 / 奇异 / 自碰撞）**：工序链每段都由 `op` 从面模型 +
/// 位姿方程展开，`finalize` 里的限位、速度、加速度、步长检查已经覆盖；而"继续还是重新生成"
/// 这一问在工序链上没有应答来源（工序文件是手写/脚本生成的，没人能当场改参数），
/// 问了只会把批处理的输入序列吃掉。手工规划那条路径仍然每段都问（那里有人在终端）。
///
/// 区别只在于"拼接失败怎么办"（[`SeamPolicy`]）与"停顿从哪来"（这里直接取 `plan.wait`）。
///
/// 失败语义：
/// - `plan.raw` 少于 2 点 → 报错（带 `label`）；
/// - `Merge` 但 `check_seam` 不过 → `Abort` 报错 / `Degrade` 改为独立段；
/// - 任意段 `finalize` 失败（限位/速度/加速度/步长）→ 报错，不产出半份轨迹。
pub fn execute_segments(plans: Vec<SegmentPlan>, ctx: ExecCtx<'_>) -> anyhow::Result<Vec<SegmentOut>> {
    struct Acc {
        raw: Vec<[f64; 6]>,
        design: Option<Vec<na::Isometry3<f64>>>,
        modes: Vec<String>,
        merged: bool,
        seams: Vec<super::SeamRecord>,
        spans: Vec<(usize, usize)>,
        wait: Option<f64>,
        law: TimeLaw,
        label: String,
    }

    let mut parts: Vec<Acc> = Vec::with_capacity(plans.len());
    for plan in plans {
        anyhow::ensure!(
            plan.raw.len() >= 2,
            "{}：轨迹点太少（{} 点）",
            if plan.label.is_empty() { "段" } else { plan.label.as_str() },
            plan.raw.len()
        );
        let label = plan.label.clone();
        let acc = Acc {
            raw: plan.raw,
            design: plan.design,
            modes: plan.modes,
            merged: false,
            seams: Vec::new(),
            spans: Vec::new(),
            wait: plan.wait,
            law: plan.time_law,
            label,
        };

        // ---- 拼接：只在"要求拼接且已有上一段"时才试 ----
        if plan_was_merge(plan.link) && !parts.is_empty() {
            let last = parts.last_mut().expect("已判空");
            // 拼接失败**不改动上一段**：`check_seam` 在真正改写 `raw` 之前就返回错误
            match check_seam(&last.raw, &acc.raw, ctx.seam) {
                Ok(_) => {
                    let seam = append_with_seam(&mut last.raw, &acc.raw, ctx.seam, ctx.solver)?;
                    last.seams.push(seam.record);
                    last.spans.push(seam.raw_span);
                    if let (Some(a), Some(b)) = (last.design.as_mut(), acc.design.as_ref()) {
                        a.extend(b.iter().copied());
                    }
                    last.modes.extend(acc.modes.iter().cloned());
                    last.merged = true;
                    // 拼接本身不产生停顿，但**被拼接段的 dwell 不能丢**：`op` 给"过渡到上方"
                    // 这类段设的 `dwell_above_s` 就在 `acc.wait` 里，丢了会让机械臂到位即进给。
                    if let Some(wait) = acc.wait {
                        last.wait = Some(last.wait.unwrap_or(0.0) + wait);
                    }
                    println!("[拼接] {} 已并入上一段（累计 {} 点）", acc.label, last.raw.len());
                    continue;
                }
                Err(err) => match ctx.policy {
                    SeamPolicy::Abort => {
                        return Err(err.context(format!(
                            "{}：与上一段拼接失败（工序链不允许降级为独立段）",
                            acc.label
                        )));
                    }
                    SeamPolicy::Degrade => {
                        println!("{}", err);
                        println!("[分段] 拼接失败，本段（{}）改为独立成段", acc.label);
                        let last = parts.last_mut().expect("已判空");
                        if last.wait.is_none() {
                            last.wait = Some(DEGRADE_WAIT_S);
                        }
                    }
                },
            }
        }

        parts.push(acc);
    }

    // ---- 定稿：逐段 finalize（末段停顿强制 0，与手工规划同口径）----
    let mut segments: Vec<SegmentOut> = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let wait = if i + 1 == parts.len() {
            0.0
        } else {
            part.wait.unwrap_or(0.0)
        };
        if !part.label.is_empty() {
            println!("[段 {}] {}", i + 1, part.label);
        }
        let seg = finalize(
            &part.raw,
            part.design.as_deref(),
            &part.modes,
            i,
            wait,
            &part.spans,
            &part.seams,
            ctx.solver,
            ctx.fcfg,
            part.merged,
            part.law,
        )?;
        segments.push(seg);
    }
    Ok(segments)
}

/// `Link` → bool（只为让 `execute_segments` 的判读更直白）。
fn plan_was_merge(link: Link) -> bool {
    matches!(link, Link::Merge)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `plan_was_merge` 与 `Link` 的语义必须一致：只有 `Merge` 才走拼接分支。
    #[test]
    fn link_mapping() {
        assert!(plan_was_merge(Link::Merge));
        assert!(!plan_was_merge(Link::Separate));
    }

    /// `SegmentPlan::free_pose` 的默认值：独立成段、无停顿、`free_pose` 模式。
    #[test]
    fn free_pose_defaults() {
        let p = SegmentPlan::free_pose(vec![[0.0; 6], [0.1; 6]], None, TimeLaw::JointArc { v_cap: None });
        assert!(matches!(p.link, Link::Separate));
        assert!(p.wait.is_none());
        assert_eq!(p.modes, vec!["free_pose".to_string()]);
        assert!(p.design.is_none());
    }
}
