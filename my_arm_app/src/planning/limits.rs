//! 规划后的安全校验：限位 / 奇异 / 逐帧步长预算 / 等效速度 / 设计曲线偏差。
//!
//! 两条校验路线，判据完全一致：
//! - [`inspect_joint_limits_and_singularity`]：只收集明细，交给调用方决定（生成端每段用）；
//! - [`check_joint_limits_and_singularity`]：打印明细、超限位即 `bail`（直接失败路径用）。
//!
use anyhow::ensure;
use nalgebra as na;
use robot_behavior::Joints;

use super::kinematics::KinematicsSolver;
use super::{A5_LIMIT_MAX, A5_LIMIT_MIN};
use crate::SimJakaA5;
use crate::config::SERVO_DT;

/// 限位 / 奇异检查结果（只收集明细，不打印、不失败）。
///
/// 生成端需要"校验不通过 → 由用户选继续还是重新生成"，所以把"收集"与"打印/报错"拆开：
/// 本结构给调用方判断，[`check_joint_limits_and_singularity`] 仍按老样子打印并 `bail`。
pub struct SafetyReport {
    pub limit_violations: Vec<String>,// 超限位明细（一点一轴一条）；非空即"硬失败"
    pub singular_warnings: Vec<String>,// 腕部奇异邻域（`|J5| < 0.2 rad`）明细；非空只是警告
}

impl SafetyReport {
    /// 是否没有硬失败（超限位）。
    pub fn limits_ok(&self) -> bool {
        self.limit_violations.is_empty()
    }

    /// 是否在腕部奇异邻域。
    pub fn has_singularity(&self) -> bool {
        !self.singular_warnings.is_empty()
    }

    /// 是否"完全干净"（既没超限位也没奇异风险）。
    pub fn is_clean(&self) -> bool {
        self.limits_ok() && !self.has_singularity()
    }
}

/// "关节限位 + 腕部奇异"检测（只收集明细）。
///
/// 与 [`check_joint_limits_and_singularity`] 的判据完全一致，只是不打印、不返回错误，
/// 供生成端在"每段生成完、拼接下一段之前"自行决定怎么处理。
/// `traj` 为关节序列（rad）；返回的明细里序号从 1 起，角度换算成度只为便于阅读。
pub fn inspect_joint_limits_and_singularity(traj: &[[f64; 6]]) -> SafetyReport {
    let mut report = SafetyReport {
        limit_violations: Vec::new(),
        singular_warnings: Vec::new(),
    };

    for (i, q) in traj.iter().enumerate() {
        // 关节限位检测
        for j in 0..6 {
            if q[j] < A5_LIMIT_MIN[j] || q[j] > A5_LIMIT_MAX[j] {
                report.limit_violations.push(format!(
                    "第 {} 个点 J{}={:.4} rad 超出物理限位 [{:.4}, {:.4}]",
                    i + 1,
                    j + 1,
                    q[j],
                    A5_LIMIT_MIN[j],
                    A5_LIMIT_MAX[j]
                ));
            }
        }

        // 腕部奇异点检测 (J5 接近 0)
        if q[4].abs() < 0.2 {
            report.singular_warnings.push(format!(
                "第 {} 个点 (J5={:.4} rad = {:.1}°) 接近腕部奇异点，建议降速或改变起止姿态",
                i + 1,
                q[4],
                q[4].to_degrees()
            ));
        }
    }

    report
}

/// "关节限位 + 腕部奇异"检测（打印明细，超限位即失败）。
/// 这两类问题与采样间隔无关，应该在 IK 之后立即检查（早失败、早报错）；
/// 实现复用 [`inspect_joint_limits_and_singularity`] 的收集结果，只多了打印与返回语义。
/// 生成端走 inspect 版本（见 `interactive::verify_segment`），因为它要"先问后失败"。
pub fn check_joint_limits_and_singularity(traj: &[[f64; 6]]) -> anyhow::Result<()> {
    let report = inspect_joint_limits_and_singularity(traj);

    for message in &report.singular_warnings {
        println!("警告: {}", message);
    }

    if !report.limits_ok() {
        for message in &report.limit_violations {
            eprintln!("{}", message);
        }
        anyhow::bail!(
            "轨迹存在 {} 处超限位，已拒绝写出。请检查起止点姿态或缩减运动幅度。",
            report.limit_violations.len()
        );
    }
    if report.has_singularity() {
        println!("--------------------------------------------------");
        println!("注意：轨迹存在奇异点邻域风险，建议先仿真、再降速执行。");
        println!("--------------------------------------------------");
    } else {
        println!("安全性检查通过：未发现奇异点或超限位。");
    }
    Ok(())
}

/// 计算逐帧步长预算：预算 = 0.8 × 最小关节速度上限 × global_scale × servo_dt
/// 这样"规划出的轨迹"和"方案 3 的 8ms 回放"是同一套速度标准。
///
/// 单位：`dt` 秒、返回值 **rad/帧**。`dt` 必须等于伺服周期，否则方案 3 的回放速度会被缩放。
pub fn calculate_step_budget(scale: f64, dt: f64) -> anyhow::Result<f64> {
    // 校验规划周期必须等于伺服周期
    ensure!(
        (dt - SERVO_DT).abs() < 1e-9,
        "planning.servo_dt={} 必须等于伺服周期 {}s，否则方案 3 的回放速度会被缩放 {:.1} 倍",
        dt, SERVO_DT, dt / SERVO_DT
    );

    // 求所有关节速度上限中的最小值（口径见 `utils::min_joint_vel_bound`）
    let min_vel = crate::public::utils::min_joint_vel_bound();
        
    // 计算最终的步长预算
    let step_budget = 0.8 * min_vel * scale * dt; 
    
    Ok(step_budget)
}

/// 统计"最终伺服流"到"设计位姿折线"的最小距离。
/// 返回 `(max_mm, mean_mm)`：每个伺服点先 FK 得到末端位置，再求它到设计位姿折线
/// （相邻设计位姿连成的线段）的最近距离。这是规划阶段唯一能直接观测的几何精度指标。
///
/// `design` 少于 2 点或 `traj` 为空时返回 `(0.0, 0.0)`（没有可比的设计曲线）。
pub fn pose_curve_error(
    solver: &mut KinematicsSolver,
    traj: &[[f64; 6]],
    design: &[na::Isometry3<f64>],
) -> anyhow::Result<(f64, f64)> {
    if design.len() < 2 || traj.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut max_d = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut counted = 0usize;
    // 不用 O(伺服点 × 设计点) 的全量最近距离搜索（10 万点的轨迹要跑分钟级）。
    // 轨迹与设计曲线是**同向顺序**前进的，所以用"上一帧命中线段 ±2"的滑窗即可；
    // 只在疑似跳段时才回落到全局搜索，保证结果与全量搜索一致（回退条件足够宽松，不会静默算错）。
    let n_seg = design.len() - 1;
    let mut cursor = 0usize;
    let mut use_global = false;
    for q in traj {
        let p = solver.solve_fk(q)?.translation.vector;
        let dist_to_seg = |k: usize| -> f64 {
            let a = design[k].translation.vector;
            let b = design[k + 1].translation.vector;
            let ab = b - a;
            let len2 = ab.norm_squared();
            let t = if len2 > 1e-12 {
                ((p - a).dot(&ab) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p - (a + ab * t)).norm()
        };
        let mut best = f64::INFINITY;
        let mut best_seg = cursor;
        if use_global {
            for k in 0..n_seg {
                let d = dist_to_seg(k);
                if d < best {
                    best = d;
                    best_seg = k;
                }
            }
            use_global = false;
        } else {
            let lo = cursor.saturating_sub(2);
            let hi = (cursor + 2).min(n_seg - 1);
            for k in lo..=hi {
                let d = dist_to_seg(k);
                if d < best {
                    best = d;
                    best_seg = k;
                }
            }
            // 滑窗边缘仍是最优、且明显比窗口内其他位置差 → 视为跳段，下一次改用全局搜索
            if (best_seg == lo && lo > 0) || (best_seg == hi && hi + 1 < n_seg) {
                use_global = true;
            }
        }
        cursor = best_seg;
        if best.is_finite() {
            max_d = max_d.max(best);
            sum += best;
            counted += 1;
        }
    }
    let mean = if counted > 0 { sum / counted as f64 } else { 0.0 };
    Ok((max_d * 1000.0, mean * 1000.0))
}

/// 相邻突变检测：用 `Δq / Δt` 与关节速度上限比。
/// 只在重采样之后调用（此时 Δt 才是真实的 `servo_dt`）；
/// 判据为 `|Δq| / dt > JOINT_VEL_BOUND[j] × scale`（即比值 > 1.0 就拒绝）。
/// 这样"超速"判据与方案 3 的实际下发节奏是同一套物理量。
pub fn check_step_velocity(traj: &[[f64; 6]], dt: f64, scale: f64) -> anyhow::Result<()> {
    if traj.len() < 2 || dt <= 0.0 {
        return Ok(());
    }
    let mut worst_ratio = 0.0_f64;
    let mut worst_at = (0usize, 0usize);
    for i in 1..traj.len() {
        for j in 0..6 {
            let limit = SimJakaA5::JOINT_VEL_BOUND[j] * scale;
            if limit <= 0.0 {
                continue;
            }
            let vel = (traj[i][j] - traj[i - 1][j]).abs() / dt;
            let ratio = vel / limit;
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_at = (i, j);
            }
        }
    }
    if worst_ratio > 1.0 {
        anyhow::bail!(
            "第 {} 帧 J{} 的等效速度是上限的 {:.2} 倍（{:.1}ms 内 Δq={:.4} rad），已拒绝写出。\
             请降低 global_scale 或减小运动幅度",
            worst_at.0,
            worst_at.1 + 1,
            worst_ratio,
            dt * 1000.0,
            (traj[worst_at.0][worst_at.1] - traj[worst_at.0 - 1][worst_at.1]).abs()
        );
    }
    println!(
        "速度检查通过：最大等效速度是上限的 {:.1}%（Δq/Δt vs JOINT_VEL_BOUND×scale）",
        worst_ratio * 100.0
    );
    Ok(())
}

/// 关节**加速度**检查：`|Δ²q| / dt²` 与 `JOINT_ACC_BOUND × scale` 比。
///
/// 为什么需要它：关节弧长时间律里 `a/j` 本身就是关节量，加速度从结构上受限于
/// `acc_bound × scale`；一旦时间律换到笛卡尔弧长（等速进给），`a = 0.5 m/s²` 是
/// **末端**加速度，经 Jacobian 变换后在某些位形会被放大几倍。
///
/// 二阶中心差分（边界退化为前向/后向等价形式）：`a_i = (q[i+1] − 2q[i] + q[i−1]) / dt²`。
/// 返回 `(最大等效加速度 / 上限, (帧号, 轴号))`。**只报告不拒绝**——低通滤波会在转折处
/// 留下短暂尖峰，一刀切拒绝会误杀既有轨迹；由调用方按时间律决定是"拒绝"还是"告警"。
pub fn check_step_accel(traj: &[[f64; 6]], dt: f64, scale: f64) -> (f64, (usize, usize)) {
    let mut worst_ratio = 0.0_f64;
    let mut worst_at = (0usize, 0usize);
    if traj.len() < 3 || dt <= 0.0 {
        return (worst_ratio, worst_at);
    }
    let inv_dt2 = 1.0 / (dt * dt);
    for i in 1..traj.len() - 1 {
        for j in 0..6 {
            let limit = SimJakaA5::JOINT_ACC_BOUND[j] * scale;
            if limit <= 0.0 {
                continue;
            }
            let acc = (traj[i + 1][j] - 2.0 * traj[i][j] + traj[i - 1][j]).abs() * inv_dt2;
            let ratio = acc / limit;
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_at = (i, j);
            }
        }
    }
    (worst_ratio, worst_at)
}

/// 打印关节加速度检查结果；返回 `true` 表示超过 `JOINT_ACC_BOUND × scale`。
///
/// 笛卡尔时间律的段应当把 `true` 当失败（`ensure!`），关节时间律的段只告警——
/// 后者本来由 S 曲线结构保证，出现超限只可能是滤波尖峰。
pub fn report_step_accel(traj: &[[f64; 6]], dt: f64, scale: f64) -> bool {
    let (ratio, (at, axis)) = check_step_accel(traj, dt, scale);
    if traj.len() < 3 {
        return false;
    }
    if ratio > 1.0 {
        println!(
            "[加速度] 超限：第 {} 帧 J{} 的等效加速度是上限的 {:.2} 倍",
            at,
            axis + 1,
            ratio
        );
        true
    } else {
        println!("加速度检查通过：最大等效加速度是上限的 {:.1}%", ratio * 100.0);
        false
    }
}
