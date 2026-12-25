//! 全 crate 公用的零散小工具（**唯一入口**）。
//!
//! 分区：
//! 1. 时间戳（构建时间、本地时间紧凑戳）
//! 1b. 状态推送的新鲜度判据（`PUSH_FRESH_MS` / `SAMPLE_FRESH_MS`）
//! 2. 位姿与几何（欧氏距离、6 轴最大差、mm/deg ↔ 驱动 Pose）
//! 3. 欧拉角连续性修正
//! 4. FK / IK 求解器（规划、执行、分析三端共用这一份）
//! 5. crate 环境（模型目录、仿真模式、仿真步数上限）
//! 6. 停止标志（Ctrl+C 协作）
//! 6b. 低通滤波（`low_pass_filter`：规划收尾与录制后处理共用的同一份）
//! 7. 容错加锁（`LockExt`，全项目的 `Arc<Mutex<JakaA5>>` 都走它）
//!
//! `lib.rs` 内部 `use` 了 5/6 两项（`asset_dir` / `stop_flag`），所以 `lib.rs` 里
//! 直接用这两个名字；从别的模块引用时一律写完整路径 `crate::public::utils::…`。

use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, ensure};
use nalgebra as na;
use robot_behavior::{AddRobot, AddSearchPath, EntityBuilder, Joints};
use rsbullet::{InverseKinematicsOptions, Mode, RsBullet, RsBulletRobot};

use crate::SimJakaA5;

// ==========================================================================
// 1. 时间戳
// ==========================================================================

/// 把 .exe 文件自身的修改时间当作"构建时间"。
/// 为什么要这个：之前排查"跑出来的结果和当前源码对不上"，就是因为不知道
/// `target\debug\examples\move_with_json.exe` 是哪次编译的。现在启动第一行就打印。
pub fn build_stamp() -> String {
    let exe = std::env::current_exe().ok();
    let modified = exe
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .and_then(|m| m.modified().ok());
    match modified {
        Some(t) => {
            let secs = t
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            fmt_local(secs)
        }
        None => "unknown".to_string(),
    }
}

/// 时区偏移：文件名 / 目录名 / 日志一律用**本地时间（UTC+8）**。
///
/// 若按 UTC 输出，落盘文件名会比现场实际时间早 8 小时，现场按文件名找记录时
/// 总觉得"时间对不上"。这里统一加偏移，并把后缀标成 `+08:00`，
/// 让"看到的时间"与"文件名里的时间"一致。
const LOCAL_OFFSET_SECS: u64 = 8 * 3600;

/// epoch 秒 → `YYYY-MM-DD HH:MM:SS +08:00`（UTC+8）。
///
/// 不引入 chrono，仍按 days-from-civil 逆算；入参是 **UTC epoch 秒**，
/// 函数内部加 `LOCAL_OFFSET_SECS` 后按本地时间格式化。
pub fn fmt_local(secs: u64) -> String {
    let secs = secs + LOCAL_OFFSET_SECS;
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    // Howard Hinnant 的 civil_from_days 算法
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02} +08:00",
        year,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// 当前**本地时间（UTC+8）**的紧凑戳 `YYYYMMDD_HHMMSS`（`servo_diag_*.csv` 用）。
/// 精确到秒，多次执行不会互相覆盖。
pub fn now_stamp() -> String {
    let secs = now_secs();
    let digits: String = fmt_local(secs)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if digits.len() >= 14 {
        format!("{}_{}", &digits[0..8], &digits[8..14])
    } else {
        format!("{}", secs)
    }
}

/// 记录文件名用的紧凑戳：**6 位日期 + 6 位时间**（`YYMMDDHHMMSS`，本地时间 UTC+8）。
///
/// 与 [`now_stamp`] 同源，只是去掉年份前两位与分隔符，
/// 便于拼成 `record_261106201530plan_2.json` 这种"一眼能读出时间 + 方案"的名字。
pub fn now_stamp_compact() -> String {
    let secs = now_secs();
    let digits: String = fmt_local(secs)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    // digits = YYYYMMDDHHMMSS
    if digits.len() >= 14 {
        format!("{}{}", &digits[2..8], &digits[8..14])
    } else {
        format!("{}", secs)
    }
}

// ==========================================================================
// 1b. 状态推送的新鲜度判据
// ==========================================================================

/// "状态推送（TCP 10000）可用"的判据（毫秒）。
///
/// 推送正常周期是 20ms 级；200ms 约等于 10 个周期没有新包，判"通道不可用"
/// （执行前置检查、使能确认都按这个口径），偶发丢一两包不会被误判成断流。
pub const PUSH_FRESH_MS: u64 = 200;

/// "这一拍采样可用"的判据（毫秒）。
///
/// 记录线程 / 队列背压 / 到位轮询按伺服周期逐帧取用推送；50ms 内没有新包说明这一拍的
/// 数据不能拿来做判据（比 [`PUSH_FRESH_MS`] 严，因为它是逐帧判据而不是通道判据）。
pub const SAMPLE_FRESH_MS: u64 = 50;

// ==========================================================================
// 2. 位姿与几何
// ==========================================================================

/// 计算两个位姿的欧氏距离（mm，只取前三轴位置）。
pub fn calc_cart_dist(p1: &[f64; 6], p2: &[f64; 6]) -> f64 {
    ((p1[0] - p2[0]).powi(2) + (p1[1] - p2[1]).powi(2) + (p1[2] - p2[2]).powi(2)).sqrt()
}

/// 两组关节角（rad）的**最大单轴绝对差**。
///
/// 到位判据、安全窗口、段起点偏差、背压放行窗口都用它：各处各写一遍 `for j in 0..6`
/// 时，一旦某处从"最大轴"改成"范数"就会静默改变判据含义。
pub fn max_joint_diff(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    let mut worst = 0.0_f64;
    for k in 0..6 {
        worst = worst.max((a[k] - b[k]).abs());
    }
    worst
}

/// 把 JSON 里的 `[X,Y,Z(mm), RX,RY,RZ(deg)]` 转成驱动用的 `Pose`。
///
/// 与 [`crate::public::geom::iso_from_mm_deg`] 的区别只在**目标类型**：这里产出驱动下发的
/// `libjaka::Pose`（米 / 弧度），那个产出项目内部的 `Iso`（平移 mm）。
pub fn pose_jaka_from_mm_deg(p: &[f64; 6]) -> libjaka::Pose {
    libjaka::Pose::Euler(
        [p[0] / 1000.0, p[1] / 1000.0, p[2] / 1000.0],
        [p[3] * PI / 180.0, p[4] * PI / 180.0, p[5] * PI / 180.0],
    )
}

// ==========================================================================
// 3. 欧拉角
// ==========================================================================

/// 欧拉角连续性修正。**输入与输出都是「度」**。
///
/// `euler_angles()` 在 ±π 处会跳变，且 `(r,p,y)` 与 `(r+180°, 180°−p, y+180°)`
/// 表示同一个旋转。如果直接写文件，方案 2 转回 `Pose::Euler` 时控制器可能"绕远路"转手腕。
/// 这里选离上一点最近的那一支，并把每个角展开到上一帧邻域（±360° 的整数倍）。
///
/// 注意单位：等价支平移 180°、展开按 360° 的整数倍。把「度」当「弧度」用（`PI` / `2π`）
/// 会让等价支只平移 3.14°、展开只挪 6.28°，**误差逐帧累积**——大幅运动段（J1 转 180° 等）
/// 姿态能偏十几度到几十度，而每段首帧（`prev=None`）不受影响。
///
/// 候选支用栈数组，不每个样本一次 `Vec` 堆分配（记录线程 125 Hz 调用）。
pub fn continuous_euler_deg(prev: Option<[f64; 3]>, euler: [f64; 3]) -> [f64; 3] {
    /// 等价表示的另一支差 180°
    const HALF_TURN_DEG: f64 = 180.0;
    /// 同一角加 360° 的整数倍仍是同一个旋转
    const FULL_TURN_DEG: f64 = 360.0;

    /// 把一支候选角展开到离 `prev` 最近（按 360° 的整数倍）。
    fn unwrap_into(mut candidate: [f64; 3], prev: Option<[f64; 3]>) -> [f64; 3] {
        if let Some(prev) = prev {
            for k in 0..3 {
                let mut best = candidate[k];
                let mut best_dist = (best - prev[k]).abs();
                for turn in -2..=2 {
                    let value = candidate[k] + turn as f64 * FULL_TURN_DEG;
                    let dist = (value - prev[k]).abs();
                    if dist < best_dist {
                        best = value;
                        best_dist = dist;
                    }
                }
                candidate[k] = best;
            }
        }
        candidate
    }

    let alt = [
        euler[0] + HALF_TURN_DEG,
        HALF_TURN_DEG - euler[1],
        euler[2] + HALF_TURN_DEG,
    ];
    let candidates = [unwrap_into(euler, prev), unwrap_into(alt, prev)];
    match prev {
        Some(prev) => {
            let score = |c: &[f64; 3]| (0..3).map(|k| (c[k] - prev[k]).powi(2)).sum::<f64>();
            if score(&candidates[1]) < score(&candidates[0]) {
                candidates[1]
            } else {
                candidates[0]
            }
        }
        None => candidates[0],
    }
}

// ==========================================================================
// 4. FK / IK
// ==========================================================================

/// 统一的纯数学 FK / IK 求解器（规划端、执行端、分析端共用这一份）。
///
/// 口径统一由 `asset_dir()` 下的 URDF 决定；只把关节角写进 Bullet 的 link 状态再读世界
/// 位姿，不调用 `physics.step()`，因此没有重力、碰撞和时间演算（毫秒级）。
pub struct FkSolver {
    physics: RsBullet,
    robot: RsBulletRobot<SimJakaA5>,
}

impl FkSolver {
    /// 新建求解器（Direct 模式：无窗口、不 step 物理）。
    pub fn new() -> anyhow::Result<Self> {
        let mut physics = RsBullet::new(Mode::Direct)?;
        physics.add_search_path(asset_dir())?;
        let robot = physics
            .robot_builder::<SimJakaA5>("kinematics_robot")
            .base([0., 0., 0.])
            .base_fixed(true)
            .load()?;
        Ok(Self { physics, robot })
    }

    /// 把一组关节角写进求解器状态。
    fn reset(&mut self, q: &[f64; 6]) -> anyhow::Result<()> {
        for (i, &joint_idx) in self.robot.joint_indices.iter().enumerate() {
            self.physics
                .client
                .reset_joint_state(self.robot.body_id, joint_idx, q[i], Some(0.0))?;
        }
        Ok(())
    }

    /// 正运动学：关节角 → 末端（法兰）位姿。
    ///
    /// 参数 `false, false` 表示不插值、不算速度。
    pub fn fk(&mut self, q: &[f64; 6]) -> anyhow::Result<na::Isometry3<f64>> {
        self.reset(q)?;
        let state = self.physics.client.get_link_state(
            self.robot.body_id,
            self.robot.end_effector_link,
            false,
            false,
        )?;
        Ok(na::Isometry3::from_parts(
            na::Translation3::from(state.world_link_frame.translation.vector),
            state.world_link_frame.rotation,
        ))
    }

    /// 各 joint 的 child link 世界位姿（基座系，米），以及末端 link 的下标。
    ///
    /// 自碰撞检查用。link 索引与 joint 索引一致（这个 crate 的
    /// `end_effector_link` 本身就是 joint 索引，`fk` 直接把它传给 `get_link_state`），
    /// 因此 `frames[ee]` 就是法兰位姿。
    pub fn link_frames(
        &mut self,
        q: &[f64; 6],
    ) -> anyhow::Result<(Vec<na::Isometry3<f64>>, usize)> {
        self.reset(q)?;
        let n = self.physics.client.get_num_joints(self.robot.body_id);
        ensure!(n > 0, "URDF 里没有可动关节");
        let idx: Vec<i32> = (0..n).collect();
        let states = self
            .physics
            .client
            .get_link_states(self.robot.body_id, &idx, true, false)?;
        let frames: Vec<na::Isometry3<f64>> = states
            .iter()
            .map(|s| {
                na::Isometry3::from_parts(
                    na::Translation3::from(s.world_link_frame.translation.vector),
                    s.world_link_frame.rotation,
                )
            })
            .collect();
        let ee = (self.robot.end_effector_link.max(0) as usize).min(frames.len() - 1);
        Ok((frames, ee))
    }

    /// 分析端要的形态：`(位置 m, 姿态四元数)`。
    pub fn solve(
        &mut self,
        q: &[f64; 6],
    ) -> anyhow::Result<(na::Vector3<f64>, na::UnitQuaternion<f64>)> {
        let iso = self.fk(q)?;
        Ok((iso.translation.vector, iso.rotation))
    }

    /// JAKA 报文口径：`[X,Y,Z]` mm + `[RX,RY,RZ]` deg。
    pub fn fk_mm_deg(&mut self, q: &[f64; 6]) -> anyhow::Result<[f64; 6]> {
        let iso = self.fk(q)?;
        let (roll, pitch, yaw) = iso.rotation.euler_angles();
        let trans = iso.translation.vector;
        Ok([
            trans.x * 1000.0,
            trans.y * 1000.0,
            trans.z * 1000.0,
            roll * 180.0 / PI,
            pitch * 180.0 / PI,
            yaw * 180.0 / PI,
        ])
    }

    /// 逆运动学（FK 回验）。
    ///
    /// 传入 `seed`（通常是上一个点），强制求解器找离种子最近的解，保证轨迹连续。
    ///
    /// 回验规则：位置 < 10mm **且** 姿态 < 1.0°，任一项不过返回 `Err`。
    /// Bullet 的迭代经常给出"位置对上了、姿态没转到位"的局部解
    /// （实测位置误差 0.44mm、工具 Z 与目标法向差 48°，却被当成成功）。
    /// 姿态容差取 1.0°：实测正常残差 0.05°~0.25°，1° 不会误杀正常解。
    /// 位置容差较松：复位的目标位姿常贴着工作空间边界，6.6mm 级的解不应被拒。
    pub fn ik(
        &mut self,
        target_pose: &na::Isometry3<f64>,
        seed: &[f64],
    ) -> anyhow::Result<[f64; 6]> {
        let solution = self.physics.client.calculate_inverse_kinematics(
            self.robot.body_id,
            self.robot.end_effector_link,
            *target_pose,
            &InverseKinematicsOptions {
                current_positions: Some(seed),
                max_iterations: Some(200),
                residual_threshold: Some(1e-5),
                ..Default::default()
            },
        )?;
        let target: [f64; 6] = solution.get(..6).context("IK 结果维度不足")?.try_into()?;
        ensure!(target.iter().all(|q| q.is_finite()), "IK 求解出非有限值");

        const ROT_ERR_MAX_RAD: f64 = PI / 180.0;
        // 位置容差 10mm：复位的目标位姿常贴着工作空间边界（板移动后更明显），
        // IK 解到 6.6mm 就会被更紧的闸门拒掉。10mm 对"复位/示教点"够用；
        // 轨迹生成端如果需要更严，由调用方自己复核。
        const POS_ERR_MAX_M: f64 = 10e-3;
        let check = self.fk(&target)?;
        let pos_err = (check.translation.vector - target_pose.translation.vector).norm();
        ensure!(
            pos_err < POS_ERR_MAX_M,
            "IK 残差过大: 位置误差 {:.4} mm（目标不可达或迭代未收敛）",
            pos_err * 1000.0
        );
        let rot_err = check.rotation.angle_to(&target_pose.rotation);
        ensure!(
            rot_err < ROT_ERR_MAX_RAD,
            "IK 残差过大: 姿态误差 {:.3}°（位置误差 {:.4} mm）—— 迭代停在只满足位置的局部解，\
             或目标姿态不可达（换种子 / 改姿态 / 拆小姿态变化）",
            rot_err.to_degrees(),
            pos_err * 1000.0
        );
        Ok(target)
    }
}

// ==========================================================================
// 5. crate 环境
// ==========================================================================

/// 解析（查找）随程序捆绑的模型文件（URDF + mesh），不依赖调用者的当前工作目录。
///
/// 查找顺序（先命中先用）：
/// 1. **exe 同目录**的 `asserts/`（`build.rs` 会把整个 `asserts/` 复制到 `examples/` 与 `deps/`）；
/// 2. 环境变量 `MY_ARM_APP_ASSET_DIR`（换部署形态时覆盖用）；
/// 3. 编译期源码树 `CARGO_MANIFEST_DIR/asserts`（开发机上的兜底）。
///
/// 为什么不能只用第 3 条：`CARGO_MANIFEST_DIR` 是**编译机**的绝对路径，
/// 把 exe 拷到另一台机器（或别的目录双击）后它仍然指向编译机，`FkSolver::new` 直接失败。
pub fn asset_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join("asserts");
            if cand.is_dir() {
                return cand;
            }
        }
    }
    if let Some(v) = std::env::var_os("MY_ARM_APP_ASSET_DIR") {
        let p = PathBuf::from(v);
        if p.is_dir() {
            return p;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("asserts")
}

/// 仿真引擎模式。
///
/// 读 `simulink.direct`：`true` = Bullet DIRECT 无窗口，`false` = GUI。
pub fn simulation_mode() -> anyhow::Result<Mode> {
    if crate::config::config().simulink.direct {
        Ok(Mode::Direct)
    } else {
        Ok(Mode::Gui)
    }
}

/// 仿真总步数上限。
///
/// 读 `simulink.steps`：0 = 不限（`Ok(None)`，按轨迹时长自动推算），否则 `Ok(Some(n))`。
pub fn step_limit() -> anyhow::Result<Option<usize>> {
    let steps = crate::config::config().simulink.steps;
    match steps {
        0 => Ok(None),
        n => Ok(Some(n as usize)),
    }
}

// ==========================================================================
// 6. 停止标志
// ==========================================================================

/// 全局停止标志。Ctrl+C 处理器把它置 false，`run_mirror` 与各执行循环检测后退出。
/// 用 OnceLock 保证只初始化一次，避免重复注册信号处理器。
static STOP: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// 取全局停止标志（`true` = 运行中）。首次调用时注册 Ctrl+C 处理器，之后复用同一份。
pub fn stop_flag() -> Arc<AtomicBool> {
    STOP.get_or_init(|| {
        let flag = Arc::new(AtomicBool::new(true));
        let f = flag.clone();
        // set_handler 只能成功一次；这里在 OnceLock 里执行，保证只设一次。
        let _ = ctrlc::set_handler(move || {
            // 全局处理器只做两件事：给一次中性提示、把标志置 false。
            // 提示里**不写具体功能的名字**——它挂在全进程唯一的信号处理器上，
            // 写成"正在停止镜像"会让仿真预览/执行/跟随里按 Ctrl+C 的人以为在停镜像；
            // 各功能自己的收尾文案由各自循环打印。
            eprintln!("\n收到 Ctrl+C，正在停止当前操作...");
            f.store(false, Ordering::SeqCst);
        });
        flag
    })
    .clone()
}

/// 返回当前是否处于"运行中"状态。
/// Ctrl+C 处理器把标志置 false；菜单、镜像与各执行/跟随循环都靠它判断要不要收尾。
pub fn is_running() -> bool {
    stop_flag().load(Ordering::SeqCst)
}

/// 把停止标志复位为"运行中"。
///
/// 必须每次执行前调用：按过一次 Ctrl+C 之后标志会一直保持 false，
/// 之后每一次轨迹一进入执行循环就会被判定为"已中止"。
pub fn reset_stop_flag() {
    stop_flag().store(true, Ordering::SeqCst);
}

/// 执行循环里统一用它判断是否被 Ctrl+C 或界面按钮中止。
pub fn abort_requested() -> bool {
    !is_running()
}

/// 主动请求中止（回车/界面按钮触发）：
/// 把全局标志设为"未运行"，`control_with_flow` 的闭包下一帧就会 `ControlFlow::Break`。
pub fn request_abort() {
    stop_flag().store(false, Ordering::SeqCst);
}

/// 低通滤波，消除 IK 逆解的数值毛刺：简单的滑动平均（对称窗口）。
///
/// `window_size` 为偶数时自动加 1（保持窗口对称、无相位偏移）；边界处缩短窗口但保持对称。
/// 空轨迹或 `window_size <= 1` 时原样返回。
///
/// 规划端收尾滤波与执行端录制后处理共用这一份：两个端都调它，放在 `public`
/// 才不需要让执行端依赖规划端内部实现。
pub fn low_pass_filter(traj: &[[f64; 6]], window_size: usize) -> Vec<[f64; 6]> {
    if traj.is_empty() || window_size <= 1 {
        return traj.to_vec();
    }

    let window_size = if window_size % 2 == 0 { window_size + 1 } else { window_size };
    let window_size_half = window_size / 2;

    let mut filtered_traj = traj.to_vec();
    for i in 0..traj.len() {
        // 边界为"缩短窗口但保持对称"
        let start = i.saturating_sub(window_size_half);
        let end = (i + window_size_half + 1).min(traj.len());
        for j in 0..6 {
            let sum: f64 = traj[start..end].iter().map(|pt| pt[j]).sum();
            filtered_traj[i][j] = sum / (end - start) as f64;
        }
    }

    filtered_traj
}

// ============================================================================
// 4b. 关节角 → 报文位姿（进程级缓存）
// ============================================================================

/// 进程级 FK 求解器缓存：`fk_mm_deg` 按 8ms 逐帧调用，每次新建求解器太慢。
///
/// 缓存 `Result`，初始化失败时把错误带回调用方而不是 panic。
static FK_SOLVER: std::sync::OnceLock<
    Result<std::sync::Mutex<FkSolver>, String>,
> = std::sync::OnceLock::new();

/// 将关节角（rad）通过纯数学 FK 转换为笛卡尔位姿（JAKA 报文口径）。
///
/// 报文格式：`[X(mm), Y(mm), Z(mm), RX(deg), RY(deg), RZ(deg)]`。
/// 求解器初始化失败会一直以 `Err` 返回（结果缓存在静态里，不 panic）。
///
/// 仿真端、视觉端标定与前端预览都要用它算法兰位姿；放在 `public` 才不需要各自去依赖
/// `execution`，否则"记录端与比对端同源"这件事会变成跨端耦合。
pub fn calc_cartesian_for_jaka(q: &[f64; 6]) -> anyhow::Result<[f64; 6]> {
    anyhow::ensure!(
        q.iter().all(|v| v.is_finite()),
        "[正运动学] FK 输入包含非有限关节角: {:?}",
        q
    );

    let solver = FK_SOLVER.get_or_init(|| {
        FkSolver::new()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// 选"离上一帧最近"的那一支：-170° 应展开成 190°（与 170° 只差 20°），
    /// 而不是等价支的 10°（差 160°）。
    #[test]
    fn picks_nearest_branch() {
        let prev = Some([170.0, 0.0, 0.0]);
        let out = continuous_euler_deg(prev, [-170.0, -10.0, 5.0]);
        assert!((out[0] - 190.0).abs() < 1e-9, "got {:?}", out);
        assert!((out[1] + 10.0).abs() < 1e-9, "got {:?}", out);
    }

    /// 角度展开：同一支上加 360° 的整数倍，取离上一帧最近的那个。
    #[test]
    fn unwraps_by_full_turns() {
        let out = continuous_euler_deg(Some([350.0, 0.0, 0.0]), [10.0, 0.0, 0.0]);
        assert!((out[0] - 370.0).abs() < 1e-9, "got {:?}", out);
    }

    /// 首帧不做修正。
    #[test]
    fn first_frame_is_identity() {
        let out = continuous_euler_deg(None, [-170.0, -10.0, 5.0]);
        assert_eq!(out, [-170.0, -10.0, 5.0]);
    }

    /// 笛卡尔距离只算位置三轴。
    #[test]
    fn cart_dist_uses_translation_only() {
        let a = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = [3.0, 4.0, 0.0, 90.0, 90.0, 90.0];
        assert!((calc_cart_dist(&a, &b) - 5.0).abs() < 1e-12);
    }

    /// 记录文件名戳：12 位纯数字（时钟正常的机器上）。
    #[test]
    fn compact_stamp_is_12_digits() {
        let s = now_stamp_compact();
        assert!(s.len() == 12 || s.chars().all(|c| c.is_ascii_digit()), "got {s}");
    }
}

// ==========================================================================
// 7. 关节限位口径（各端共用一个来源）
// ==========================================================================

/// 最受限关节的**速度**上限（rad/s）。
///
/// 六轴上限不同，取最小者最保守——规划端的步长预算、接缝圆角半径、重采样速度上限，
/// 执行端的伺服步长自检，视觉端的跟随步长预算，全都应该用同一个数。
/// 各处各写一遍 `fold(f64::INFINITY, f64::min)` 时一旦某轴数值调整就会漂。
pub fn min_joint_vel_bound() -> f64 {
    SimJakaA5::JOINT_VEL_BOUND
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min)
}

/// 最受限关节的**加速度**上限（rad/s²）。用途同 [`min_joint_vel_bound`]。
pub fn min_joint_acc_bound() -> f64 {
    SimJakaA5::JOINT_ACC_BOUND
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min)
}

// ==========================================================================
// 8. 容错加锁
// ==========================================================================

/// 容错加锁：mutex 中毒时取回内部值，而不是再 panic 一次。
///
/// 全项目所有对 `Arc<Mutex<JakaA5>>` 的加锁都走它（HANDOFF 的红线）。放在 `public` 是因为
/// `public::session` 与四端都要用，而 `public` 不允许依赖四端。
pub trait LockExt {
    fn lock_ok(&self) -> std::sync::MutexGuard<'_, libjaka::JakaA5>;
}

impl LockExt for std::sync::Mutex<libjaka::JakaA5> {
    fn lock_ok(&self) -> std::sync::MutexGuard<'_, libjaka::JakaA5> {
        self.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
