//! 实机执行端。
//!
//! 模块划分：
//! - [`types`]：轨迹文件（schema 3）结构与加载
//! - [`statics`] / [`cmd_channel`]：进程级共享量（FK 缓存、`q_cmd` 通道、落后统计）
//! - [`robot_io`]：容错加锁、关节角读取、状态保存、到位轮询
//! - [`fk`]：关节角 → 末端位姿（含欧拉角连续性）
//! - [`record`]：实机记录线程（schema=2 JSON）
//! - [`backpressure`] / [`push_fields`] / [`servo_diag`]：队列背压、推送裁剪、逐帧诊断
//! - [`schemes`]：三个执行方案各一文件（1 PTP 直达 / 2 笛卡尔过渡 / 3 伺服透传）
//!
//! 仿真（场景 + 回放）不在本模块：见 [`crate::sim`]。
//!
//! 对外只导出"可复用的实现"：菜单与流程在 src/app/，examples/ 里只有唯一入口。

mod backpressure;
mod cmd_channel;
mod fk;
mod push_fields;
mod record;
mod robot_io;
mod schemes;
mod servo_diag;
mod statics;
mod types;
// 轨迹执行内核（r 复位的编排在 app/reset.rs，视觉闭环在 vision::reset）
pub mod run;

pub use cmd_channel::reset_exec_state;
// 分段执行不一段一个 CSV：整条轨迹结束后统一落一个文件（见 `servo_diag`）
pub use servo_diag::flush_servo_diag;
// 视觉端「实时跟随 · 方案 2」复用执行端的队列背压与指令通道：
// 背压判据（控制器真实队列深度）与 q_cmd 记录都只此一份，不在 vision 模块里复制第二份。
pub(crate) use backpressure::wait_until_queue_ready;
pub(crate) use cmd_channel::set_cmd;
pub use fk::calc_cartesian_for_jaka;
pub use push_fields::{PushFieldGuard, set_push_fields};
pub use record::{RecordGuard, start_record_thread};
pub use robot_io::{
    LockExt, PoseEntry, StateFile, ask_keys, get_pose_entry, load_state_file, poll_until_arrived,
    print_and_save_state, read_flange_pose7, read_robot_state, save_pose_entry, save_state_file,
    wait_until_target_reached,
};
pub use schemes::{ExecCtx, exec_cartesian_blending, exec_ptp_direct, exec_servo_traj};
// 实时跟随的伺服流与轨迹方案 3 共用同一个滤波器设置入口（截止频率按 `global_scale` 折算）。
pub(crate) use schemes::apply_servo_filter;
pub use types::{LoadedSegment, LoadedTraj, SeamInfo, TrajPoint, load_traj};
