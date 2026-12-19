//! 实机连接的通用读写：容错加锁、关节角读取、状态打印保存、到位轮询。
//!
//! 单位口径：控制器报文里关节角是 deg、法兰位置是 m，本模块只在打印时换算成
//! rad / mm；对外返回的关节角一律 rad。

use std::f64::consts::PI;
use std::fs::File;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use libjaka::JakaA5;
use libjaka::types::RobotState;
use robot_behavior::behavior::*;

use super::cmd_channel::set_cmd;
use crate::config::ExecutionConfig;
use crate::public::utils::{SAMPLE_FRESH_MS, max_joint_diff};

// `LockExt`（容错加锁）已下沉到 `public::utils`：`public::session` 也要用它，
// 而 public 不能反过来依赖执行端。这里只做一次转出，历史写法 `crate::execution::LockExt` 不变。
pub use crate::public::utils::LockExt;

/// 从 10000 推送的快照里取 6 轴关节角（**rad**）。
///
/// 三个消费点（到位轮询、队列背压、记录线程）共用这一份：判据是"推送新鲜 + 数值可用"，
/// 两条都在驱动层判（`is_fresh` / `has_valid_joints`）；不满足时返回 `None`，
/// 调用方自己决定降级（改用 TCP 或跳过这一拍），**不在这里兜底成旧值**。
///
/// 新鲜度只看 `recv_at`，不看数值：J1≈J2≈0 是合法姿态，按"关节角全 0"判无效会把
/// 零位附近的真实推送当成坏包丢掉。
pub fn push_joints_rad(state: &RobotState, max_age: Duration) -> Option<[f64; 6]> {
    if !state.is_fresh(max_age) || !state.has_valid_joints() {
        return None;
    }
    let q_deg: [f64; 6] = state.joint_actual_position[..6].try_into().ok()?;
    Some(q_deg.map(|f| f.to_radians()))
}

/// 读取关节角，返回 q:[f64; 6]，失败则返回错误（TCP 通道）。
pub fn read_robot_state(robot: &Arc<Mutex<JakaA5>>) -> anyhow::Result<[f64; 6]> {
    let mut r = robot.lock_ok(); // 先加锁
    match r.state() {
        Ok(s) => {
            if let Some(q) = s.joint.meas.q {
                Ok(q)
            } else {
                anyhow::bail!("[读取关节角] 无法获取关节角数据");
            }
        }
        Err(e) => anyhow::bail!("[读取关节角] 状态读取失败：{}", e),
    }
}

/// 读法兰**实测**位姿（控制器内部 FK 口径），返回 `[x,y,z(mm), qx,qy,qz,qw]`。
///
/// 用途：与项目自算的 bullet+URDF FK 对比，量出"自算 FK 的绝对偏差"（≈ DH 长度/零点误差）。
/// 手眼只用相对运动，但绝对偏差会顺着"相机刚性固定在法兰"的假设进入 `T_f_ci`。
pub fn read_flange_pose7(robot: &Arc<Mutex<JakaA5>>) -> anyhow::Result<Option<[f64; 7]>> {
    let mut r = robot.lock_ok();
    let st = r.state()?;
    let Some(p) = st.flange.meas.pose else {
        return Ok(None);
    };
    let (tran, rot) = p.euler();
    let q = nalgebra::UnitQuaternion::from_euler_angles(rot[0], rot[1], rot[2]);
    Ok(Some([
        tran[0] * 1000.0,
        tran[1] * 1000.0,
        tran[2] * 1000.0,
        q.coords.x,
        q.coords.y,
        q.coords.z,
        q.w,
    ]))
}

/// 打印机器人状态，同时写临时文件后 rename，保存到本地JSON 文件
pub fn print_and_save_state(robot: &Arc<Mutex<JakaA5>>, state_file: &str) -> anyhow::Result<()> {
    // 一次查询，同时拿到关节角与法兰位姿
    let state = {
        let mut r = robot.lock_ok(); // 先加锁
        r.state()?
    }; // 释放锁
    let q = state
        .joint
        .meas
        .q
        .ok_or_else(|| anyhow::anyhow!("[状态打印保存] 无法获取关节角数据"))?;
        println!("[状态打印保存] 当前关节位置（弧度）: {:.4?}", q);
        println!("               当前关节位置（角度）: {:.4?}",
        q.iter()
            .map(|&rad| rad * 180.0 / std::f64::consts::PI)
            .collect::<Vec<_>>()
    );

    // 从状态中提取法兰位姿 (flange.meas.pose)
    if let Some(pose) = state.flange.meas.pose {
        // 提取位置 [x, y, z] 和姿态欧拉角 [roll, pitch, yaw]
        let (tran, rot) = pose.euler();
        // JAKA 状态里的位置默认是 米m，为了直观，乘以 1000 转成毫米(mm)
        println!("               笛卡尔位姿(末端法兰): X={:.2}mm, Y={:.2}mm, Z={:.2}mm, R={:.2}°, P={:.2}°, Y={:.2}°",
            tran[0] * 1000.0, 
            tran[1] * 1000.0, 
            tran[2] * 1000.0,
            rot[0] * 180.0 / PI, 
            rot[1] * 180.0 / PI, 
            rot[2] * 180.0 / PI
        );
    } else {
        println!("[状态打印保存] 无法从实机状态中获取笛卡尔位姿");
    }

    // 保存到 current_state.json（路径来自 config，先写临时文件再原子替换）。
    // 格式见附录 E §6.1：**只覆盖 `current`，`poses` 原样保留**。
    // 旧格式是裸 6 元数组，没有任何可保留的信息，读不出来就按新格式重建（并明确告警）。
    let mut state_file_data = match load_state_file(state_file) {
        Ok(file) => file,
        Err(err) => {
            if std::path::Path::new(state_file).exists() {
                println!(
                    "[状态打印保存] {} 不是新格式（{}），按新格式重建；原有 poses 无法恢复",
                    state_file, err
                );
            }
            StateFile::default()
        }
    };
    state_file_data.current = q;
    save_state_file(state_file, &state_file_data)?;
    println!(
        "[状态打印保存] 当前关节状态已保存到 {}（保持 {} 个已记录目标位姿）",
        state_file,
        state_file_data.poses.len()
    );

    Ok(())
}

// ==========================================================================
// `current_state.json` 的格式（附录 E §6.1，**不兼容旧的裸 6 元数组**）
//
// ```json
// { "schema": 1, "current": [6], "poses": { "1": { name, joint, rel_pose, note, created } } }
// ```
// - `current`：每次运动后由 `print_and_save_state` 覆盖；
// - `poses`：**永不自动覆盖**。这是整个方案里唯一"手工标定结果"，任何一次运动的
//   `print_and_save_state` 都不能把它冲掉（坑：整体重写会让手工标定全部丢失）。
// ==========================================================================

/// 一个"记录下来的目标位置"（`poses[n]`）。
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PoseEntry {
    /// 人读的名字，如"拍照位"
    pub name: String,
    /// 记录当时的关节角（rad）：用于**盲复位 / 快速路径**
    pub joint: Option<[f64; 6]>,
    /// 目标在法兰系下的位姿 `[x,y,z(mm), qx,qy,qz,qw]`：用于**真正的相对位姿复位**
    pub rel_pose: Option<[f64; 7]>,
    /// 备注（如"由目标图像解算"）
    pub note: String,
    /// 创建时间（**本地时间 UTC+8**，`YYYYMMDD_HHMMSS`，人读）
    pub created: String,
}

/// `current_state.json` 的完整内容。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct StateFile {
    pub schema: u32,
    pub current: [f64; 6],
    pub poses: std::collections::BTreeMap<String, PoseEntry>,
}

impl Default for StateFile {
    fn default() -> Self {
        Self { schema: 1, current: [0.0; 6], poses: Default::default() }
    }
}

/// 读 `current_state.json`（新格式）。
///
/// 旧格式（裸 `[f64;6]`）会在这里被 serde 拒绝，错误信息里带上"请从实机重新读取状态"的指引，
/// 调用方（`traj_planning`）不许再静默当成全 0 起点。
pub fn load_state_file(path: &str) -> anyhow::Result<StateFile> {
    let file = File::open(path)
        .with_context(|| format!("[状态读取] 打不开 {}（请先从实机读取状态：执行端 `r`）", path))?;
    let text = std::io::read_to_string(file)
        .with_context(|| format!("[状态读取] 读取 {} 失败", path))?;
    let parsed: StateFile = serde_json::from_str(&text).with_context(|| {
        format!(
            "[状态读取] {} 不是新格式（schema 1：{{\"schema\":1,\"current\":[6],\"poses\":{{}}}}）；\
             旧格式的裸 6 元数组已废弃，请从实机重新读取状态",
            path
        )
    })?;
    anyhow::ensure!(
        parsed.current.iter().all(|v| v.is_finite()),
        "[状态读取] {} 的 current 含非有限值",
        path
    );
    Ok(parsed)
}

/// 写 `current_state.json`：先写临时文件再原子替换（与轨迹文件同口径）。
pub fn save_state_file(path: &str, state: &StateFile) -> anyhow::Result<()> {
    let tmp = format!("{}.tmp", path);
    {
        let file = File::create(&tmp)
            .with_context(|| format!("[状态保存] 创建临时状态文件失败 {}", tmp))?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, state)
            .with_context(|| format!("[状态保存] 序列化状态失败 {}", tmp))?;
        use std::io::Write;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    std::fs::rename(&tmp, path)
        .with_context(|| format!("[状态保存] 原子替换状态文件失败 {} -> {}", tmp, path))?;
    Ok(())
}

/// 写入/更新 `poses[key]`（`2.4` 建系写建系视位用）。
///
/// 与 `print_and_save_state` 的区别：**只动 `poses`，不动 `current`**。
/// 文件不存在时新建（`current` 全 0，仅作为占位；`traj_planning` 读到全 0 会另有提示）。
pub fn save_pose_entry(path: &str, key: &str, entry: PoseEntry) -> anyhow::Result<()> {
    let mut state = match std::path::Path::new(path).exists() {
        true => load_state_file(path)?,
        false => StateFile::default(),
    };
    state.schema = 1;
    state.poses.insert(key.to_string(), entry);
    save_state_file(path, &state)
}

/// 取 `poses[key]`。
pub fn get_pose_entry(path: &str, key: &str) -> anyhow::Result<Option<PoseEntry>> {
    if !std::path::Path::new(path).exists() {
        return Ok(None);
    }
    Ok(load_state_file(path)?.poses.get(key).cloned())
}

/// 列出已有的 `poses` 键。
///
/// 键是 `BTreeMap` 的字符串键：数字键按**字符串字典序**排（`"1"`、`"10"`、`"2"`…），不是数值序。
/// 文件不存在或读不出来时报错——调用方自己决定是按"还没有任何记录"处理，还是当成真错误。
pub fn ask_keys(path: &str) -> anyhow::Result<Vec<String>> {
    Ok(load_state_file(path)?.poses.keys().cloned().collect())
}

/// 运动到目标点位，并闭环等待机器人精准到达
pub fn wait_until_target_reached(robot: &Arc<Mutex<JakaA5>>, start: [f64; 6], cfg: &ExecutionConfig) -> anyhow::Result<()> {
    println!("[运动到目标点位] 目标点关节位置（弧度{:>9.4?}）", start);
    println!("                 目标点关节位置（角度{:>9.4?}）", start.iter().map(|&rad| rad * 180.0 / PI).collect::<Vec<_>>()); 
    
    // 下发运动指令
    {
        let mut r = robot.lock_ok(); 
        set_cmd(start); // 记录 q_cmd
        if let Err(e) = (&mut *r).move_to::<JointSpace<6>>(start) {
            println!("[运动到目标点位] TCP 报错:运动到目标点失败 {:?}", e);
            anyhow::bail!("运动到目标点失败"); 
        }
    } // 释放锁    
    
    // 轮询，（严格模式：如果起点没到，直接return Err 杀掉进程）
    poll_until_arrived(robot, &start, cfg, true)
}

/// 方案 1~3 共用的收尾：打印 → 闭环等待到位 → 打印完成。
///
/// `strict` 决定"没到位"的语义（与 [`poll_until_arrived`] 同义，**各方案保留自己的口径**）：
/// `true` = 报错终止（方案 2/3：中途点都是实打实下发的，没到位说明有问题）；
/// `false` = 只告警（方案 1：结构上只保证段末点，卡在公差边缘不该判整条失败）。
/// `label` 是打印前缀（如 `[PTP终点模式]`），让三处输出仍是各自方案的文案。
pub fn finish_and_wait(
    robot: &Arc<Mutex<JakaA5>>,
    last: [f64; 6],
    cfg: &ExecutionConfig,
    strict: bool,
    label: &str,
) -> anyhow::Result<()> {
    println!("{} 等待控制器执行完剩余轨迹...", label);
    poll_until_arrived(robot, &last, cfg, strict)?;
    println!("{} 轨迹执行完毕。", label);
    Ok(())
}

/// 纯粹的关节角闭环轮询，到达目标点前持续等待。
/// 核心逻辑：机械臂还在动（位置有变化）则等待；完全停止后，开始超时计算。
///
/// `is_strict` 决定超时语义：`true` 直接 `Err`（调用方是必须确认到位的单点运动），
/// `false` 只告警并返回 `Ok(())`（队列已结束、可能卡在公差边缘）。
/// 视觉跟随退出伺服后要等剩余动作走完，也复用这条等待逻辑。
pub fn poll_until_arrived(robot: &Arc<Mutex<JakaA5>>, target: &[f64; 6], cfg: &ExecutionConfig, is_strict: bool) -> anyhow::Result<()> {
    let max_retries = cfg.target_reached_max_retries; // 运动静止后最大静止次数
    let max_loop = cfg.poll_loop_max; // 最大轮询次数
    let tolerance = cfg.target_reached_tolerance; // 到位判断阈值
    let poll_interval = cfg.poll_interval_max;
    
    // 先拿共享状态
    let state_arc = { robot.lock_ok().get_shared_state() };
    
    let mut last_q: Option<[f64; 6]> = None; // 上一次的位置，用于判断是否运动
    let mut stopped_ticks = 0; // 连续静止的次数（用于计算超时）
    let motion_threshold = 0.001; // 处于“运动状态”的阈值：100ms 内关节变化超过 0.001 rad（约 0.05度）
    let mut loop_ticks = 0; // 轮询的次数（用于绝对超时兜底、防输出信息刷屏）
    let mut udp_fail_count = 0; // UDP失败次数
    let mut use_tcp = false; // UDP降级TCP标志
    // 用真实耗时判断超时
    let started = Instant::now();
    let total_timeout = Duration::from_millis(poll_interval)
        .saturating_mul(max_loop as u32)
        .max(Duration::from_secs(5));

    // 由内部状态决定何时退出
    loop {
        // 计数超时判断
        loop_ticks += 1;
        // 真实耗时判据：主线程被长时间阻塞（GC/调度/断网重连）时，次数判断会失准。
        if loop_ticks > max_loop || started.elapsed() > total_timeout {
            let message = format!(
                "[关节角轮询] 绝对超时（{:.1}s / {} 次，上限 {:.1}s）：通信可能异常，未能确认到位",
                started.elapsed().as_secs_f64(),
                max_loop,
                total_timeout.as_secs_f64()
            );
            if is_strict {
                anyhow::bail!("{}", message);
            }
            println!("{}", message);
            return Ok(());
        }
        // 让 Ctrl+C 生效
        if crate::public::utils::abort_requested() {
            anyhow::bail!("[关节角轮询] 收到 Ctrl+C 中止请求，停止等待");
        }
        
        let current_q = if use_tcp {
            // 降级走  TCP ，全量获取
            let mut r = robot.lock_ok();
            r.state().ok().and_then(|s| s.joint.meas.q)
        } else {
            // 走 UDP 共享内存
            // 用"新鲜度 + 数值可用性"判断 UDP 是否有效，判为无效就计入失败次数
            match state_arc.read() {
                Ok(state) => {
                    if let Some(q_rad) = push_joints_rad(&state, Duration::from_millis(SAMPLE_FRESH_MS)) {
                        udp_fail_count = 0;
                        Some(q_rad)
                    } else {
                        udp_fail_count += 1;
                        if udp_fail_count >= 5 {
                            println!("[关节角轮询] UDP 状态失效累计{} 次，自动降级 TCP...", udp_fail_count);
                            use_tcp = true;
                        }
                        None
                    }
                }
                Err(_) => {
                    udp_fail_count += 1;
                    None
                }
            }
        };
        // 防假数据陷阱，通信失败时跳过本次判断
        let Some(current_q) = current_q else {
            // 这一拍没有可用状态也必须睡满轮询间隔：否则循环以微秒级空转，
            // 一瞬间就把 `poll_loop_max` 的配额烧光，把"暂时读不到状态"判成"绝对超时"。
            std::thread::sleep(Duration::from_millis(poll_interval));
            continue;
        };
        let max_diff = max_joint_diff(&current_q, target);
        let mut all_diff = [0.0; 6];
        // 到位判断
        for j in 0..6 {
            all_diff[j] = (current_q[j] - target[j]).abs();
        }
        if max_diff < tolerance {
            println!("[关节角轮询] 已到达目标点 (最大误差: {:.4} rad)", max_diff);
            return Ok(());
        }
        // 判断机械臂是否还在运动
        if let Some(prev_q) = last_q {
            let mut max_delta = 0.0;
            for j in 0..6 {
                let delta = (current_q[j] - prev_q[j]).abs();
                if delta > max_delta { max_delta = delta; }
            }
            if max_delta > motion_threshold {
                stopped_ticks = 0;// 还在运动：重置静止计时器
            } else {         
                stopped_ticks += 1;// 已经停止：开始累计静止时间
            }
        }
        last_q = Some(current_q);

        // 超时判断根据"静止次数"来算
        if stopped_ticks >= max_retries {
            let stopped_seconds = Duration::from_millis(poll_interval)
                .saturating_mul(stopped_ticks as u32)
                .as_secs_f64();
            // 超时处理（严格模式：超时是否要报错中断）
            if is_strict {
                anyhow::bail!("[关节角轮询] 严格等待超时：机械臂已静止{:.1} 秒，但在期间未能运动到目标点\n  \
                               误差: J1 {:.4} rad, J2 {:.4} rad, J3 {:.4} rad, J4 {:.4} rad, J5 {:.4} rad, J6 {:.4} rad)", 
                               stopped_seconds, 
                               all_diff[0], all_diff[1], all_diff[2],
                               all_diff[3], all_diff[4], all_diff[5]
                );
            } else {
                println!("[关节角轮询] 等待超时：机械臂已静止{:.1} 秒，可能卡在公差边缘，但队列已结束\n \
                          误差: J1 {:.4} rad, J2 {:.4} rad, J3 {:.4} rad, J4 {:.4} rad, J5 {:.4} rad, J6 {:.4} rad)", 
                          stopped_seconds, 
                          all_diff[0], all_diff[1], all_diff[2],
                          all_diff[3], all_diff[4], all_diff[5]
                );
                return Ok(());
            }
        }
        
        // 防止刷屏，每 10 次（即 1 秒）打印一次
        if stopped_ticks > 0 && stopped_ticks % 10 == 0 {
            println!("[关节角轮询] 等待到位中... 当前误差: {:.4} rad (已静止 {} 拍)", max_diff, stopped_ticks);
        } else if stopped_ticks == 0 && loop_ticks % 10 == 0 && last_q.is_some() {
            // 运动中但未到位的提示
            println!("[关节角轮询] 机械臂运动中... 当前误差: {:.4} rad", max_diff); 
        }

        std::thread::sleep(Duration::from_millis(poll_interval)); // 轮询间隔
    }
}
