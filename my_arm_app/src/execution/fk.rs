//! 关节角 → 末端位姿（JAKA 报文口径）。实现与进程级求解器缓存在
//! [`crate::public::utils::calc_cartesian_for_jaka`]，本文件只是重导出，让
//! `execution::calc_cartesian_for_jaka` 与 `super::fk::…` 两处引用都能取到。
//!
//! 实现在 `public` 而不在 `execution`：仿真端、视觉端标定、前端预览都要算法兰位姿，
//! 各自去依赖 `execution` 会让"记录端与比对端同源"变成跨端耦合。

pub(crate) use crate::public::utils::continuous_euler_deg;
pub use crate::public::utils::calc_cartesian_for_jaka;
