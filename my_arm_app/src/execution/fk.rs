//! 关节角 → 末端位姿（JAKA 报文口径）的便捷封装。
//!
//! 实现收敛在 `crate::public::utils::FkSolver`，本文件只保留"进程级静态缓存 + mm/度单位换算"
//! 这层薄封装，供记录线程按 8ms 逐帧调用。

use super::statics::FK_SOLVER;

pub(crate) use crate::public::utils::continuous_euler_deg;

/// 将关节角（rad）通过纯数学 FK 转换为笛卡尔位姿。
///
/// 报文格式：[X(mm), Y(mm), Z(mm), RX(deg), RY(deg), RZ(deg)]。
/// 求解器初始化失败会一直以 `Err` 返回（结果缓存在静态里，不 panic）。
pub fn calc_cartesian_for_jaka(q: &[f64; 6]) -> anyhow::Result<[f64; 6]> {
    anyhow::ensure!(
        q.iter().all(|v| v.is_finite()),
        "[正运动学] FK 输入包含非有限关节角: {:?}",
        q
    );

    // 初始化失败时把错误带回调用方（Result 缓存在静态里，不 panic）
    let solver = FK_SOLVER.get_or_init(|| {
        crate::public::utils::FkSolver::new()
            .map(std::sync::Mutex::new)
            .map_err(|e| format!("[正运动学] FK 求解器初始化失败: {e}"))
    });
    let mutex = solver
        .as_ref()
        .map_err(|err| anyhow::anyhow!("[正运动学] FK 求解器初始化失败: {}", err))?;
    let mut guard = mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.fk_mm_deg(q)
}
