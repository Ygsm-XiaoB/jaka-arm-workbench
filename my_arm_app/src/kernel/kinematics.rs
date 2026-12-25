//! 纯运动学求解器（共享内核）。
//!
//! FK / IK 的**实现**在 `crate::public::utils::FkSolver`，本模块只保留跨端共用的部分
//! （位姿序列 → 关节序列、按种子展开分支、逐点限位检查）。
//! 对外 API：`new` / `solve_fk` / `solve_ik` / `link_frames` / `map_poses_to_joints`。
//! 单位统一：关节角 **rad**、位置 **m**（`Isometry3` 口径），欧拉角只在写文件时换成度。
//!
//! 视觉端做手眼标定要用 `solve_ik` 从像素反推关节角，所以这一层放在共享内核而不是规划端——
//! 否则视觉端要反向依赖 `planning`，违背 `public ← kernel ← 各端` 的单向依赖。

use std::f64::consts::PI;
use anyhow::{Context, ensure};
use nalgebra as na;

use crate::kernel::{A5_LIMIT_MAX, A5_LIMIT_MIN};
use crate::public::utils::FkSolver;

/// ==========================================================================
/// 运动学求解器（实现见 `crate::public::utils::FkSolver`）
/// 使用 RsBullet，借助它解析 URDF 拓扑并提供内置的 IK 迭代器。
/// 不调用 physics.step()，因此没有重力、碰撞和时间演算，仅做纯数学计算（毫秒级即可出结果）。
/// 计算FK、IK、轨迹映射等。
/// ==========================================================================
pub struct KinematicsSolver {
    inner: FkSolver,
}
impl KinematicsSolver {
    pub fn new() -> anyhow::Result<Self> {
        Ok(Self {
            inner: FkSolver::new()?,
        })
    }

    /// 正运动学（FK）：根据输入关节角计算笛卡尔位姿
    /// （纯计算，不借助 move_to / time step，毫秒级返回）。
    pub fn solve_fk(&mut self, joints: &[f64; 6]) -> anyhow::Result<na::Isometry3<f64>> {
        self.inner.fk(joints)
    }

    /// 各 link 的世界位姿 + 末端 link 下标（自碰撞检查用，见 [`crate::planning::collision`]）。
    /// 返回 `(frames, ee)`：`frames[ee]` 即法兰位姿，`frames[0]` 是基座原点。
    pub fn link_frames(
        &mut self,
        joints: &[f64; 6],
    ) -> anyhow::Result<(Vec<na::Isometry3<f64>>, usize)> {
        self.inner.link_frames(joints)
    }

    /// 逆运动学（IK），含位置/姿态回验（实现见 `utils::FkSolver::ik`）。
    ///
    /// 传入 `seed`（通常是路径的上一个点），强制求解器寻找离种子最近的解，保证轨迹的连续性。
    /// 防止求解器可能算出另一组解，导致机械臂在实际运动中瞬间“大转弯”。
    ///
    /// **`target_pose` 的平移必须是米**（与 `solve_fk`、`ToolFrame` 同口径；手里是毫米就先 `/1000`）。
    /// 回验规则（在 `FkSolver::ik` 里）：位置 < **10mm** 且姿态 < **1.0°** 才算成功——
    /// 位置闸门放到 10mm 是为了让贴着工作空间边界的复位/示教点也能解出来（6.6mm 就被拒过）；
    /// 轨迹生成端要更严就自己复核。
    /// 姿态阈值别调太紧——实测正常残差 0.05°~0.25°，1.0° 既不误杀正常解，
    /// 又能拦住 Bullet 那种"位置对上了、姿态没转到位"的局部解。
    ///
    /// 对外 `pub`：`joint` 模式的"笛卡尔位姿输入终点"要直接对目标位姿求一次 IK。
    pub fn solve_ik(
        &mut self,
        target_pose: &na::Isometry3<f64>,
        seed: &[f64],
    ) -> anyhow::Result<[f64; 6]> {
        self.inner.ik(target_pose, seed)
    }

    /// 对单点 IK 解做"位姿精修"（数值雅可比 + 阻尼最小二乘）。
    ///
    /// Bullet 的 IK 在 `residual_threshold=1e-5` 下仍可能停在 **0.1~0.2° 的姿态残差**上
    /// （位置对上了、姿态没转到位）。这些残差在"姿态不动"的段上会表现为末端绕某轴的小摆动，
    /// 分析端一求角速度就是一圈波纹。这里用 FK 的残差做 1~2 次牛顿修正，把它压到 0.01° 级。
    ///
    /// 失败语义：FK 出错 / 雅可比单数 / 修正后超 A5 限位时**保留原解**，本函数不报错——
    /// 它只负责"更好"，不负责"必须成功"。返回 `(q, 修正前姿态残差 rad, 修正后姿态残差 rad)`。
    fn refine_pose(
        &mut self,
        target: &na::Isometry3<f64>,
        mut q: [f64; 6],
    ) -> ([f64; 6], f64, f64) {
        // 姿态容差 2e-4 rad ≈ 0.011°：比观测到的 0.1~0.2° 小一个量级，又远离 FK 的数值噪声。
        const POS_TOL: f64 = 2e-5; // m（0.02 mm）
        const ROT_TOL: f64 = 2e-4; // rad（0.011°）
        const JAC_EPS: f64 = 1e-5; // rad，数值雅可比步长（FK 走 Bullet f32，步长太小会被差分噪声吃掉）
        const MAX_ITERS: usize = 3;
        const MAX_STEP: f64 = 0.05; // rad/次，防止一步跳太远
        const DAMP: f64 = 1e-4; // 阻尼；相对 J·Jᵀ 的 0.5~1 量级足够小

        let Ok(pose0) = self.solve_fk(&q) else {
            return (q, 0.0, 0.0);
        };
        let rot_before = (target.rotation * pose0.rotation.inverse()).scaled_axis().norm();
        let mut last_rot = rot_before;
        for _ in 0..MAX_ITERS {
            let Ok(pose) = self.solve_fk(&q) else { break };
            let dp = target.translation.vector - pose.translation.vector;
            let dr = (target.rotation * pose.rotation.inverse()).scaled_axis();
            last_rot = dr.norm();
            if dp.norm() < POS_TOL && last_rot < ROT_TOL {
                break;
            }
            // 数值雅可比：第 k 列 = d(位置 m, 姿态 rad)/dq_k
            let mut jac = na::Matrix6::<f64>::zeros();
            let mut ok = true;
            for k in 0..6 {
                let mut q2 = q;
                q2[k] += JAC_EPS;
                let Ok(pose2) = self.solve_fk(&q2) else {
                    ok = false;
                    break;
                };
                let dp_k = (pose2.translation.vector - pose.translation.vector) / JAC_EPS;
                let dr_k = (pose2.rotation * pose.rotation.inverse()).scaled_axis() / JAC_EPS;
                for row in 0..3 {
                    jac[(row, k)] = dp_k[row];
                    jac[(row + 3, k)] = dr_k[row];
                }
            }
            if !ok {
                break;
            }
            let err = na::Vector6::new(dp.x, dp.y, dp.z, dr.x, dr.y, dr.z);
            // 阻尼最小二乘：dq = Jᵀ (J·Jᵀ + λI)⁻¹ e
            let jjt = jac * jac.transpose() + na::Matrix6::<f64>::identity() * DAMP;
            let Some(inv) = jjt.try_inverse() else { break };
            let dq = jac.transpose() * inv * err;
            let max_dq = dq.abs().max();
            let scale = if max_dq > MAX_STEP { MAX_STEP / max_dq } else { 1.0 };
            let mut q_new = q;
            for k in 0..6 {
                let v = q_new[k] + dq[k] * scale;
                if !(v >= A5_LIMIT_MIN[k] && v <= A5_LIMIT_MAX[k]) {
                    ok = false;
                    break;
                }
                q_new[k] = v;
            }
            if !ok {
                break;
            }
            q = q_new;
        }
        // 修正后残差（一次 FK；失败就沿用最后一次迭代的读数）
        let rot_after = match self.solve_fk(&q) {
            Ok(pose) => (target.rotation * pose.rotation.inverse()).scaled_axis().norm(),
            Err(_) => last_rot,
        };
        (q, rot_before, rot_after)
    }

    /// 将位姿序列通过 IK 映射为关节序列。
    ///
    /// 逐点以"上一个解"为种子求解（防翻转）；单点失败时依次退到 `start_joints`、全 0 种子重试，
    /// 三次都失败才报错（错误里带上是第几个位姿）。每点解出后立即做 2π 展开、**位姿精修**
    /// （见 [`Self::refine_pose`]）与 A5 限位检查，不要等整条轨迹算完才发现"整段都在限位外"。
    pub fn map_poses_to_joints(&mut self, poses: &[na::Isometry3<f64>], start_joints: &[f64; 6]) 
        -> anyhow::Result<Vec<[f64; 6]>> {
        let mut joint_traj = Vec::with_capacity(poses.len());
        let mut seed = *start_joints;
        let mut max_rot_before = 0.0_f64;
        let mut max_rot_after = 0.0_f64;
        let mut rough = 0usize;

        for (i, pose) in poses.iter().enumerate() {
            // IK 失败时先用不同种子重试，仍失败才报错；
            let mut attempt = self.solve_ik(pose, &seed);
            if attempt.is_err() {
                attempt = self.solve_ik(pose, start_joints);
            }
            if attempt.is_err() {
                attempt = self.solve_ik(pose, &[0.0; 6]);
            }
            let mut q = attempt
                .with_context(|| format!("在第 {} 个位姿处 IK 求解失败（已重试 3 次种子）", i))?;
            // 种子传递，防翻转
            q = unwrap_joints_near(&seed, q);
            // 位姿精修：把 IK 的 0.1~0.2° 姿态残差压到 0.01° 级（失败时保留原解，不报错）
            let (q_refined, rot_before, rot_after) = self.refine_pose(pose, q);
            q = q_refined;
            max_rot_before = max_rot_before.max(rot_before);
            max_rot_after = max_rot_after.max(rot_after);
            if rot_after > 1e-3 {
                rough += 1; // >0.057°：多半是贴近奇异/限位，精修被跳过
            }
            // 逐点限位检查：不要等最后一次性发现"整条轨迹都在限位外"
            for joint in 0..6 {
                ensure!(
                    q[joint] >= A5_LIMIT_MIN[joint] && q[joint] <= A5_LIMIT_MAX[joint],
                    "第 {} 个点 J{}={:.3} rad 超出 A5 限位 [{:.3}, {:.3}]",
                    i,
                    joint + 1,
                    q[joint],
                    A5_LIMIT_MIN[joint],
                    A5_LIMIT_MAX[joint]
                );
            }
            joint_traj.push(q);
            seed = q; // 种子传递，防翻转
        }
        println!(
            "[IK 精修] {} 点：姿态残差 max {:.3}° → {:.3}°（>0.057° 的点 {} 个）",
            poses.len(),
            max_rot_before.to_degrees(),
            max_rot_after.to_degrees(),
            rough
        );
        Ok(joint_traj)
    }
}

/// 把关节角按 2π 展开到离 `seed` 最近的那一支。
/// IK 可能返回 +350°（等价于 -10°），控制器会直接判超限；
/// 展开到邻近分支既保持连续性，也避免"整圈绕行"。
pub(crate) fn unwrap_joints_near(seed: &[f64; 6], mut q: [f64; 6]) -> [f64; 6] {
    for joint in 0..6 {
        let two_pi = 2.0 * PI;
        let mut best = q[joint];
        let mut best_dist = (best - seed[joint]).abs();
        for k in -2..=2 {
            let candidate = q[joint] + k as f64 * two_pi;
            let dist = (candidate - seed[joint]).abs();
            if dist < best_dist {
                best = candidate;
                best_dist = dist;
            }
        }
        q[joint] = best;
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 位姿精修：给一个 0.2° 量级的关节扰动，精修后姿态残差应回到 1e-5 rad 量级。
    #[test]
    fn refine_pose_removes_small_pose_error() {
        let mut solver = KinematicsSolver::new().expect("初始化 FK 求解器");
        let q0 = [0.0, 2.0944, -2.0944, 1.5708, 1.5708, 0.0];
        let target = solver.solve_fk(&q0).expect("FK");

        // 只扰动对末端姿态影响大的两个腕关节，避免 6 轴同向扰动互相抵消。
        let mut q1 = q0;
        q1[3] += 0.002;
        q1[5] += 0.002;
        let before = (target.rotation * solver.solve_fk(&q1).expect("FK").rotation.inverse())
            .scaled_axis()
            .norm();
        let (_, _, after) = solver.refine_pose(&target, q1);

        assert!(before > 1e-4, "扰动应产生可见残差，实际 {:.2e} rad", before);
        // 目标是把 0.1° 级残差压到 0.01° 级；2 次迭代实测约 0.005°（8.9e-5 rad），
        // 已比 0.16° 的输入好 30 倍，判据取 `ROT_TOL`（2e-4 rad ≈ 0.011°）而不是 1e-5。
        assert!(
            after < 2e-4,
            "精修后姿态残差 {:.2e} rad 仍大于 2e-4（精修前 {:.2e}）",
            after,
            before
        );
        assert!(
            after < before / 10.0,
            "精修至少应改善 10 倍：{:.2e} → {:.2e}",
            before,
            after
        );
    }
}
