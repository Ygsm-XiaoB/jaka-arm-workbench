//! crate 根：汇总各端共用的模块，并提供仿真用的机器人模型与真机镜像。
//!
//! - [`SimJakaA5`]：JAKA A5 的 [`RobotDescription`] 实现，只把 jerk 边界换成仿真用的有限值；
//! - [`run_mirror`]：真机-仿真同步（真机是唯一运动来源，GUI 里的仿真模型被动跟随）。
//!
//! 子模块的分工见各自声明处的注释。终端交互（`prompt`）与零散工具（`utils`）都是
//! 公共层的一部分，放在 `public/` 下，统一用 `crate::public::{prompt,utils}` 引用。

pub mod config;     // 统一的配置加载模块：唯一入口与四端共用一份加载与校验逻辑。
pub mod public;     // 跨端公共层（输入中枢 / 菜单框架 / 会话 / 相机 / 路径 / 终端交互 / 零散工具）
pub mod kernel;     // 工序领域模型（曲面工作面 + 工序文件）。被五端共用，**不得 use 任何端模块**。
pub mod app;        // 一级菜单编排层（唯一入口 examples/arm_app.rs 调它）
pub mod analysis;   // 记录/轨迹分析模块：对外只导出 `analysis::run` 与 `analysis::AnalysisInput`。
// 仿真**可视化**端（与生成/执行/视觉/分析同级）：Bullet 场景（基准网格 / 工作面 / 障碍 / 工作点 / 工具）与轨迹回放。不连控制器。
// 名字与它的页签 `ui/sim_view.rs` 对齐；`sim_lab` 是另一个东西（仿真实验环境，只算数据、不开 Bullet）。
pub mod sim_view;
// 仿真实验环境（数据侧）：形状场 + 深度渲染 + 视位生成。**不开 Bullet**，所以与 `sim_view` 不互斥。
pub mod sim_lab;
pub mod execution;  // 实机执行端：三个方案（PTP / 笛卡尔 / 伺服）、记录线程、背压、FK、推送裁剪等。
pub mod planning;   // 轨迹规划端：运动学、生成器、重采样、抽稀、校验、轨迹文件写出、automode 推荐。
pub mod tool;       // 工具坐标系：工具参数表 + 正/逆变换、4/6 点标定与校验、实机标定菜单。规划端在工具空间采样后逆变换回法兰，分析端把法兰 FK 正变换到工具空间。
pub mod vision;     // 视觉伺服：取帧 / 棋盘格检测 / PnP / 手眼 / 标定 / 工作面记录与复位 / 轨迹录制后处理 / 实时跟随。执行端 `r n` 与 `app/` 共用这一套。

// 可视化前端（`ui` feature 门控）。**不进生产 exe**：`arm_app` 构建不开这个 feature，
// 也就不会编 eframe/rfd。入口是 `examples/arm_view.rs`，设计见《附录 N 可视化前端设计方案》。
pub mod trace;
#[cfg(feature = "ui")]
pub mod ui;

use std::sync::atomic::Ordering;
use std::time::Duration;
use anyhow::Context;

use libjaka::JakaA5;
use robot_behavior::{EndPoint, Joints, RobotDescription,behavior::*};
use rsbullet::{Mode, RsBullet};

use crate::public::utils::{asset_dir, stop_flag};

/// JAKA A5 模型，为 Bullet 轨迹规划使用有限的 jerk（加加速度）边界
///
/// robot_behavior 对短距离运动做归一化时，驱动默认的 jerk `f64::MAX` 会溢出。
/// 这里给 100 rad/s³，与 `config.planning.joint_jerk_bound` 的默认值一致；
/// 规划端（`planning::resample` / `planning::interactive`）运行时从配置读，
/// 这个常量只给不读配置的第三方调用方兜底（仿真、外部轨迹生成），保证拿到的不是 `f64::MAX`。
/// 100 是轨迹规划参数，不是硬件规格；其他所有模型常量都保持不变。
pub struct SimJakaA5;

impl RobotDescription for SimJakaA5 {
    const URDF: Option<&'static str> = JakaA5::URDF;
}

impl Joints<6> for SimJakaA5 {
    const JOINT_DEFAULT: [f64; 6] = JakaA5::JOINT_DEFAULT;
    const JOINT_PACKED: [f64; 6] = JakaA5::JOINT_PACKED;
    const JOINT_MIN: [f64; 6] = JakaA5::JOINT_MIN;
    const JOINT_MAX: [f64; 6] = JakaA5::JOINT_MAX;
    const JOINT_VEL_BOUND: [f64; 6] = JakaA5::JOINT_VEL_BOUND;
    const JOINT_ACC_BOUND: [f64; 6] = JakaA5::JOINT_ACC_BOUND;
    const JOINT_JERK_BOUND: [f64; 6] = [100.0; 6]; // 兜底，与 config.planning.joint_jerk_bound 默认值（100 rad/s³）一致；规划端运行时从配置读
    const TORQUE_BOUND: [f64; 6] = JakaA5::TORQUE_BOUND;
    const TORQUE_DOT_BOUND: [f64; 6] = JakaA5::TORQUE_DOT_BOUND;
}

impl EndPoint for SimJakaA5 {
    const CARTESIAN_VEL_BOUND: f64 = JakaA5::CARTESIAN_VEL_BOUND;
    const CARTESIAN_ACC_BOUND: f64 = JakaA5::CARTESIAN_ACC_BOUND;
    const CARTESIAN_JERK_BOUND: f64 = JakaA5::CARTESIAN_JERK_BOUND;
    const ROTATION_VEL_BOUND: f64 = JakaA5::ROTATION_VEL_BOUND;
    const ROTATION_ACC_BOUND: f64 = JakaA5::ROTATION_ACC_BOUND;
    const ROTATION_JERK_BOUND: f64 = JakaA5::ROTATION_JERK_BOUND;
}

/// 真机-仿真同步（使用rsbullet），真机是唯一运动来源，仿真模型被动跟随。
/// 调用方需已建立真机连接并完成上电、使能。`robot` 由调用方传入，
/// 复用已有连接，不重新连接真机。
/// rsbullet用 `move_to` 近似同步。
/// 真机慢时能跟上，快时仿真会滞后。跟随频率 20Hz，避免频繁查询真机状态。
pub fn run_mirror(robot: &mut JakaA5) -> anyhow::Result<()> {
    let running = stop_flag();
    // 每次进入镜像前重置为 true，否则上次停止后这次一进来就退出
    running.store(true, Ordering::SeqCst);
    
    // 建仿真引擎，GUI 模式方便看到仿真机器人跟随真机
    let mut physics = RsBullet::new(Mode::Gui)?;
    physics.add_search_path(asset_dir())?;

    let result = (|| -> anyhow::Result<()> {
        let mut virtual_robot = physics
            .robot_builder::<SimJakaA5>("virtual_robot")
            .base([0., 0., 0.])
            .base_fixed(true)
            .load()?;

        println!("开始镜像，真机是主、仿真是从，按 Ctrl+C 停止...");
        while running.load(Ordering::SeqCst) {
            let q = robot
                .state()?
                .joint
                .meas
                .q
                .context("真机关节角不可用")?;

            virtual_robot.move_to::<JointSpace<6>>(q)?;
            physics.step()?;

            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    })();

    // 返回前重置为 true，让调用方可继续运行
    running.store(true, Ordering::SeqCst);
    println!("镜像已停止，返回菜单。");
    result
}
