//! 仿真场景 + 回放（`5 仿真预览` 的唯一实现）。
//!
//! 把工序文件里的几何摆进 Bullet 场景，与 A5、工具一起回放轨迹。场景元素全部由
//! `process_targets.json` 现算，不碰相机、不碰控制器：
//!
//! - **基准面 `T_b_p`**：正交网格线（不是板），沿 −Z 下移 0.5mm 避免与面共面；
//! - **工作面**：逐面片按 `domain` 采样 `SurfPatch::hit_uv`，三角化后把顶点数组直接交给 Bullet
//!   （`VisualGeometry::MeshData`，不落 OBJ 文件）；每格写两套绕序（双面索引），否则从反侧看是空的；
//! - **障碍 `obstacles[]`**：圆柱，轴对齐面法向，**带碰撞形状**（可用 `get_closest_points` 量距离）；
//! - **工作点 `points[]`**：debug 点 + 文本；圆孔另画一圈 24 边形线，能看出孔的实际口径；
//! - **工具**：`MeshData` 圆柱 + 30° 锥尖，轴沿**法兰 +Z**，根部在法兰 xy 偏心处。
//!
//! 两条实现红线（`附录K` §4）：
//! 1. **关节走位置电机**（`seek` 里 `set_joint_motor_control_array`），不用 `reset_joint_state`
//!    ——后者每帧触发内部状态重算，观感就是抖；
//! 2. **逐面片求交**（`SurfPatch::hit_uv`），不用 `Surface::point_at`——多面片时后者会把
//!    A 片的点画到 B 片上。
//!
//! 单位口径：`(u,v)` 与 `T_b_p` 是毫米，`hit_uv` 返回的点是米，Bullet 场景也是米——
//! 换算只在 [`p_pose_m`] 里做一次（平移 ×0.001，旋转不动）。
//!
//! 回放：`ScenePlayback` 控制起点/倍率/暂停/循环/播完是否退出；`5 仿真预览` 走默认值，
//! 终端控制（`pause/play/next/prev/seek/rate/quit`）只在 `terminal_control = true` 时启用。

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use nalgebra as na;
use robot_behavior::behavior::*;

use rsbullet::{
    CollisionGeometry, CollisionId, CollisionShapeOptions, ControlModeArray, DebugLineOptions,
    DebugPointsOptions, DebugTextOptions, DebugVisualizerOptions, Mode, MultiBodyBase,
    MultiBodyCreateOptions, PhysicsClient, ResetDebugVisualizerCameraOptions, RsBullet,
    VisualGeometry, VisualId, VisualShapeFlags, VisualShapeOptions,
};

use crate::SimJakaA5;
use crate::config::{SERVO_DT, config};
use crate::execution::load_traj;
use crate::planning::surface::{Surface, SurfPatch};
use crate::planning::work::ProcessFile;
use crate::public::utils::{abort_requested, asset_dir, simulation_mode, step_limit};
use crate::tool::active_tool;

/// 毫米 → 米。项目落盘口径是毫米，Bullet 与 URDF 都是米。
const MM: f64 = 0.001;

/// 工作面网格每边的采样数。91：三角面足够小，光照条纹看不出来（45 还有明显斜纹）。
const GRID: usize = 91;

/// 仿真步长（与 `sim::preview` 一致：240Hz）。
const STEP_SECS: f64 = 1.0 / 240.0;

/// 工具尖端锥角（度）。30° = 半角 15°，锥高由 `半径 / tan(15°)` 定。
const TOOL_TIP_DEG: f64 = 30.0;

/// 简化工具圆柱的半径（米）。工具真实锥度/刃形不建模，只要"看得出伸到哪"。
const TOOL_R_M: f64 = 0.006;

/// 工具跟随的刷新间隔（步）。取 1 = 每步都贴法兰：逐帧回放时机械臂每步都在动，
/// 隔几步才贴一次会让工具相对手腕来回错位，看着像在闪。
const TOOL_FOLLOW_EVERY: usize = 1;

/// 配色：白底场景，颜色都压深一档；改这里就等于改场景语义。
/// 基准面是**网格线**（不是板），所以它只要 3 元组。
const C_DATUM: [f64; 3] = [0.00, 0.50, 0.72];
/// 工作面：铜色，满 alpha。
const C_SURFACE: [f64; 4] = [0.80, 0.50, 0.22, 1.00];
/// 工作面高光（RGB 加权）：暖色高光让铜面有点金属感。
const C_SURFACE_SPECULAR: [f64; 3] = [0.3, 0.2, 0.2];
/// 等参线的颜色：深一档的灰，白底上能看清又不抢面。
const C_SURFACE_LINE: [f64; 3] = [0.30, 0.31, 0.33];
/// 基准网格沿 `p` 系 −Z 下移（毫米）：它和工作面都在 z=0，共面会打架出斜条纹。
const DATUM_DROP_MM: f64 = 0.5;
/// 等参线沿法向抬起（毫米）：同理，贴着面画会与三角面共面。
const WIRE_LIFT_MM: f64 = 0.3;
/// 工作点与孔圈沿面法向抬起（毫米）：它们和面在同一层，不抬会被面遮掉一部分。
const POINT_LIFT_MM: f64 = 2.0;
const C_OBSTACLE: [f64; 4] = [0.85, 0.15, 0.15, 0.95];
/// 工具颜色**不再写死**：运行时从引擎读机械臂的 `rgba_color` 再复用（见 `arm_material`），
/// 手抄 URDF 的值会和引擎实际用的不一致。
const C_POINT: [f64; 3] = [0.85, 0.10, 0.65];
const C_TEXT: [f64; 3] = [0.05, 0.05, 0.05];
const C_AXIS: [[f64; 3]; 3] = [
    [0.85, 0.10, 0.10],
    [0.10, 0.60, 0.10],
    [0.10, 0.30, 0.85],
];

/// 基准面网格的线间距（毫米）。
const DATUM_GRID_MM: f64 = 20.0;

/// 工作面等参线框的采样步长（每隔几个采样点画一条）。每方向 3~4 条：面要看着平，线只做骨架。
const SURFACE_LINE_STRIDE: usize = 13;

/// 回放选项：`5 仿真预览` 用默认值（从头播、播完退出）。
///
/// 场景元素全部来自 `process_targets.json`，与轨迹文件无关；`traj` 只决定播不播、播哪份。
pub struct ScenePlayback {
    pub traj: Option<String>,
    /// 起始帧
    pub start: usize,
    /// 倍率（0.05~4.0）
    pub rate: f64,
    /// 启动即暂停
    pub paused: bool,
    /// 播完回开头
    pub looping: bool,
    /// 播到最后一帧就返回（生产菜单用）；`false` = 停在末帧等用户操作（诊断用）
    pub exit_at_end: bool,
    /// 是否接管 stdin 做播放控制。**生产菜单必须传 `false`**：全进程唯一读 stdin 的是
    /// `public::input::input_hub`，这里再开一个线程会和它抢行。
    pub terminal_control: bool,
}

impl Default for ScenePlayback {
    fn default() -> Self {
        Self {
            traj: None,
            start: 0,
            rate: 1.0,
            paused: false,
            looping: false,
            exit_at_end: true,
            // 默认**不**接管 stdin：唯一合法的 stdin 读者是 `public::input::input_hub`。
            // 需要终端控制（`pause/play/seek/rate`）的调用方必须显式置 true，并自己保证
            // 用完把线程收掉。这里默认 true + 调用方写 `..Default::default()` 就等于
            // "每次进 `5 仿真预览` 都漏一个 detached 的 stdin 读线程"，播完之后它继续抢行。
            terminal_control: false,
        }
    }
}

pub fn run(opt: ScenePlayback) -> Result<()> {
    // 必须在窗口创建之前：声明按物理像素渲染，关掉系统对 125% 缩放的虚拟化
    enable_dpi_awareness();
    let cfg = config();
    let targets = cfg.paths.process_targets_json.clone();
    let traj_arg = opt.traj.clone();

    println!("[场景] 工序文件：{targets}");
    let file = ProcessFile::load(&targets)?;
    let surface = file
        .plane
        .as_ref()
        .context("工序文件没有 surface（先跑 2.4 建基准面或 3.2 建面）")?;
    // 换件后必须走 `t_b_p_now()`：面片与点位都在"建面时"的 p 系里。
    let t_p = p_pose_m(&surface.t_b_p_now()?.0);

    let mode = simulation_mode()?;
    let is_gui = matches!(&mode, Mode::Gui);

    let mut physics = RsBullet::new(mode)?;
    physics
        .add_search_path(asset_dir())?
        // 重力给 0：机器人是 `base_fixed` 且关节由 `seek()` 逐帧直设，没有 motor 力矩保持位置；
        // 留着 -10 的话每帧会先被重力拉下去一点再被拉回来，看起来就是机械臂在闪。
        // 场景里其余物体全是静态（`mass = 0`），也不需要重力。
        .set_gravity([0.0, 0.0, 0.0])?
        .set_step_time(Duration::from_secs_f64(STEP_SECS))?;

    // 视口对准**面片域中心**并默认俯视：这个诊断最常看的是"面片/点位/障碍在面上的位置"，
    // 斜视留给看机器人——需要时用鼠标把视角拉出去即可。
    let (u0, u1, v0, v1) = domain_union(surface);
    let center = t_p.transform_point(&na::Point3::new(
        0.5 * (u0 + u1) * MM,
        0.5 * (v0 + v1) * MM,
        0.0,
    ));
    let _ = physics.client.reset_debug_visualizer_camera(
        &ResetDebugVisualizerCameraOptions {
            distance: 1.3,
            yaw: 45.0,
            pitch: -70.0,
            // 视口目标点 = **基准面原点** `T_b_p`（不是面片域中心）
            target: [
                t_p.translation.x as f32,
                t_p.translation.y as f32,
                t_p.translation.z as f32,
            ],
        },
    );
    // 背景保持引擎默认（白），不设 `RgbBackground`。
    //
    // 阴影强度 0（无阴影）
    let _ = physics
        .client
        .configure_debug_visualizer(&DebugVisualizerOptions::ShadowMapIntensity(0.0));
    // 光源放到工作面正上方：漫反射 ∝ cos(法向, 光线)，光从正上方来时各点法向与光线接近，
    // 亮度趋同（代价是起伏会以"等高线"的形式出现）。
    let _ = physics
        .client
        .configure_debug_visualizer(&DebugVisualizerOptions::LightPosition([
            center.x as f32,
            center.y as f32,
            center.z as f32 + 5.0,
        ]));

    // ---------------- 场景 ----------------
    println!(
        "[场景] 面片 {} 片；域 u[{u0:.1}, {u1:.1}] v[{v0:.1}, {v1:.1}]mm；点位 {} 个；障碍 {} 个",
        surface.patches.len(),
        file.points.len(),
        file.obstacles.len()
    );

    let datum = add_datum(&mut physics.client, &t_p, u0, u1, v0, v1)?;
    let (faces, wires) = add_surface(&mut physics.client, surface, &t_p)?;
    let obstacles = add_obstacles(&mut physics.client, &file, surface, &t_p)?;
    let points = add_points(&mut physics.client, &file, surface, &t_p)?;
    add_axes(&mut physics.client, &t_p, 0.08)?;

    println!(
        "[场景] 基准面 {datum} 条网格线（间距 {DATUM_GRID_MM:.0}mm）、工作面 {faces} 个三角形（双面）+ {wires} 段等参线、障碍 {obstacles} 个、工作点 {points} 个"
    );

    // ---------------- 机器人 ----------------
    // 末端 link 必须按名字指定：builder 的默认值不是 J6，工具会挂到错的地方。
    let mut robot = physics
        .robot_builder::<SimJakaA5>("scene_robot")
        .base([0.0, 0.0, 0.0])
        .base_fixed(true)
        .end_effector_link_name("J6")
        .load()?;
    robot.move_to::<JointSpace<6>>(cfg.execution.default_joint)?;
    // 走到位再读 FK：`get_link_state` 读的是当前关节角，不先推几步会拿到加载时的姿态。
    for _ in 0..10 {
        if physics.step().is_err() {
            break;
        }
    }
    println!(
        "[场景] 机器人 body {}，末端 link {}",
        robot.body_id, robot.end_effector_link
    );

    // 机器人保持正常质量：关节点位由**位置电机**驱动（见 `seek`），kinematic（质量 0）会让电机失效。

    // ---------------- 工具（mesh 圆柱） ----------------
    let (tool_off, tip_local) = tool_offset(&cfg)?;
    let flange = physics
        .client
        .get_link_state(robot.body_id, robot.end_effector_link, true, false)
        .map(|ls| ls.world_link_frame)
        .context("读末端 link 位姿失败，工具无法定位")?;
    // 顶点给在法兰系里，所以建的时候位姿先用当前法兰，之后每帧贴法兰。
    // 颜色从引擎里读机械臂的 rgba——手抄 URDF 的值会和引擎实际用的不一致（有偏差）。
    let arm_rgba = arm_material(&mut physics.client, robot.body_id);
    println!(
        "[场景] 机械臂材质 rgba = ({:.3}, {:.3}, {:.3}, {:.2})，工具沿用同一份",
        arm_rgba[0], arm_rgba[1], arm_rgba[2], arm_rgba[3]
    );
    let tool_body = add_tool(&mut physics.client, tool_off, arm_rgba)?;
    let _ = physics.client.reset_base_position_and_orientation(
        tool_body,
        [flange.translation.x, flange.translation.y, flange.translation.z],
        {
            let q = flange.rotation.coords;
            [q.x, q.y, q.z, q.w]
        },
    );
    // 工具尖 = 法兰 ∘ (x, y, z)：轴沿法兰 +Z，根部在法兰 xy 偏移处
    let tip = flange * tip_local;
    println!(
        "[场景] 法兰 ({:.1}, {:.1}, {:.1})mm；工具尖 ({:.1}, {:.1}, {:.1})mm",
        flange.translation.x * 1000.0,
        flange.translation.y * 1000.0,
        flange.translation.z * 1000.0,
        tip.x * 1000.0,
        tip.y * 1000.0,
        tip.z * 1000.0
    );
    println!(
        "[场景] 工具：mesh 圆柱 R={:.0}mm / L={:.1}mm，根部在法兰 xy ({:.1}, {:.1})mm，轴沿法兰 +Z",
        TOOL_R_M * 1000.0,
        tool_off.z * 1000.0,
        tool_off.x * 1000.0,
        tool_off.y * 1000.0
    );

    // ---------------- 回放数据 ----------------
    // 逐帧 `reset_joint_state` 而不是 `move_traj`：只有自己按帧设角度，才能暂停 / 跳帧 / 拖时间轴。
    let joints: Vec<[f64; 6]> = match traj_arg {
        Some(path) => {
            let loaded = load_traj(&PathBuf::from(&path))?;
            let j: Vec<[f64; 6]> = loaded
                .segments
                .iter()
                .flat_map(|s| s.points.iter())
                .map(|p| p.joints)
                .collect();
            println!(
                "[场景] 回放 {path}：{} 段 / {} 点 / 计划 {:.2}s",
                loaded.segments.len(),
                j.len(),
                loaded.planned_duration
            );
            j
        }
        None => Vec::new(),
    };
    let total = joints.len();
    let start_q = joints.first().copied().unwrap_or(cfg.execution.default_joint);
    seek(&mut physics.client, robot.body_id, &robot.joint_indices, &start_q)?;

    // 只取窗口句柄（写标题栏状态用），并恢复最大化
    let hwnd = if is_gui { maximize_own_window() } else { 0 };

    // ---------------- 播放控制 ----------------
    let mut frame: usize = opt.start.min(total.saturating_sub(1));
    let mut playing = total > 0 && !opt.paused;
    let mut t_play: f64 = 0.0;
    // 播放倍率（终端 `rate` 或命令行 `--rate` 改）
    let mut speed: f64 = opt.rate;
    // 终端命令通道（stdin 不可用时线程自行结束，不影响运行）。
    // 生产菜单不开：全进程唯一读 stdin 的是 `input_hub`，这里再开线程会和它抢行。
    let rx = if opt.terminal_control {
        spawn_stdin_commands()
    } else {
        let (_dead, rx) = std::sync::mpsc::channel::<String>();
        rx
    };

    // 帧号没变就不重设目标：暂停时一帧不动，也就不会每帧重设一次
    let mut last_seek: usize = usize::MAX;
    // 标题栏状态只在变化时写一次（暂停分支不跑进度打印，否则标题会停在旧值）
    let mut title_playing: Option<bool> = None;
    if total > 0 {
        println!(
            "[回放] 共 {total} 帧（{:.2}s，{}Hz）",
            total as f64 * SERVO_DT,
            (1.0 / SERVO_DT).round()
        );
    } else {
        println!("[回放] 没给轨迹文件，只显示场景（机器人停在 default_joint）");
    }
    if opt.terminal_control {
        println!("[回放] 终端命令：pause/p · play/g · next [n] · prev [n] · seek N · rate X · quit");
        println!("[回放] 命令行：--start N  --rate X  --pause  --loop");
    }
    println!("[场景] Ctrl+C 或关窗口退出");

    let limit = step_limit()?.unwrap_or(240 * 60 * 5);
    let frame_dt = Duration::from_secs_f64(2.0 * STEP_SECS);
    let mut last = std::time::Instant::now();
    let mut steps = 0usize;
    let mut hud_at = 0usize;

    while steps < limit {
        // 用**真实经过时间**推进时间轴：每步固定加 `frame_dt` 会随渲染开销累积误差
        // （实测 8s 实际只走 6s 轨迹）。
        let dt = last.elapsed().as_secs_f64();
        last = std::time::Instant::now();
        if abort_requested() {
            println!("[场景] 收到中止，跑了 {steps} 步");
            return Ok(());
        }

        // 终端命令（非阻塞取出）。Bullet 的 GUI 在这台机器上既不上报键盘、
        // 也不渲染调试文字，交互只能走终端。命令：
        //   pause / p     暂停
        //   play  / g     继续
        //   next  [n]     前进 n 帧（默认 1）
        //   prev  [n]     后退 n 帧
        //   seek  <帧>    跳到第 N 帧（0 起）
        //   rate  <倍率>  0.05~4.0
        //   quit  / q     退出
        while let Ok(cmd) = rx.try_recv() {
            let mut it = cmd.split_whitespace();
            let op = it.next().unwrap_or("");
            let arg_num = || it.clone().next().and_then(|v| v.parse::<usize>().ok());
            let seek_to = |target: usize, frame: &mut usize, t_play: &mut f64| {
                *frame = target.min(total.saturating_sub(1));
                *t_play = *frame as f64 * SERVO_DT;
            };
            match op {
                "pause" | "p" => {
                    playing = false;
                    println!("[控制] 暂停 @ 帧 {frame}");
                }
                "play" | "g" => {
                    playing = total > 0;
                    last = std::time::Instant::now();
                    println!("[控制] 继续播放 @ 帧 {frame}");
                }
                "next" | "n" => {
                    let n = arg_num().unwrap_or(1).max(1);
                    playing = false;
                    seek_to(frame + n, &mut frame, &mut t_play);
                    last_seek = usize::MAX;
                    println!("[控制] 前进 {n} 帧 → {frame}（t={:.2}s）", frame as f64 * SERVO_DT);
                }
                "prev" | "b" => {
                    let n = arg_num().unwrap_or(1).max(1);
                    playing = false;
                    seek_to(frame.saturating_sub(n), &mut frame, &mut t_play);
                    last_seek = usize::MAX;
                    println!("[控制] 后退 {n} 帧 → {frame}（t={:.2}s）", frame as f64 * SERVO_DT);
                }
                "seek" => {
                    if let Some(n) = arg_num() {
                        playing = false;
                        seek_to(n, &mut frame, &mut t_play);
                        last_seek = usize::MAX;
                        println!("[控制] 跳到帧 {frame}（t={:.2}s）", frame as f64 * SERVO_DT);
                    }
                }
                "rate" => {
                    if let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()) {
                        speed = v.clamp(0.05, 4.0);
                        println!("[控制] 倍率 {speed}");
                    }
                }
                "quit" | "q" => {
                    println!("[控制] 退出");
                    return Ok(());
                }
                other => println!("[控制] 未知命令：{other}"),
            }
        }

        // 暂停：不推进、不重设目标，只睡一觉（画面冻结）。
        // 标题栏在这里也要刷一次——暂停分支不跑进度打印，否则标题会停在进入暂停前那一帧，
        // 让人以为"暂停没生效"。
        if total > 0 && !playing {
            if title_playing != Some(false) {
                set_window_title(
                    hwnd,
                    &format!(
                        "仿真预览  {frame}/{total}  {:.1}%  {:.2}s  x{speed}  暂停",
                        100.0 * frame as f64 / total as f64,
                        frame as f64 * SERVO_DT
                    ),
                );
                title_playing = Some(false);
            }
            last = std::time::Instant::now();
            std::thread::sleep(Duration::from_millis(8));
            continue;
        }

        // 按真实经过时间推进（乘倍率）。8ms 一帧 = 一个伺服点，与轨迹文件口径一致。
        if playing && total > 0 {
            t_play += dt * speed;
            let f = (t_play / SERVO_DT) as usize;
            if f + 1 >= total {
                if opt.looping {
                    // 循环回放：回到开头继续
                    frame = 0;
                    t_play = 0.0;
                    last_seek = usize::MAX;
                } else {
                    frame = total - 1;
                    playing = false;
                    println!("[回放] 到底了（{total} 帧）；`prev` 可回退，`seek 0` 回开头");
                    if opt.exit_at_end {
                        println!("[回放] 播完退出（5 仿真预览口径）");
                        return Ok(());
                    }
                }
            } else {
                frame = f;
            }
        }

        // 帧号变了才重设关节：暂停时完全不碰物理状态，才不会"原地抖"
        if total > 0 && frame != last_seek {
            seek(
                &mut physics.client,
                robot.body_id,
                &robot.joint_indices,
                &joints[frame],
            )?;
            last_seek = frame;
        }

        if let Err(err) = physics.step() {
            println!("[场景] 仿真结束（{err}），跑了 {steps} 步");
            return Ok(());
        }
        steps += 1;

        // 工具圆柱只做视觉，每 4 步贴一次法兰即可（60Hz，看不出拖影）
        if steps % TOOL_FOLLOW_EVERY == 0 {
            follow_tool(
                &mut physics.client,
                &robot,
                tool_body,
                &na::Isometry3::identity(),
            );
        }

        // 每半秒报一次进度：逐帧打印会把渲染拖垮。带法兰坐标，用来确认模型真的在动
        // （机器人设成 kinematic 之后，要靠 FK 结果验证 `reset_joint_state` 仍然生效）。
        if total > 0 && steps - hud_at >= 120 {
            hud_at = steps;
            let flange = physics
                .client
                .get_link_state(robot.body_id, robot.end_effector_link, true, false)
                .map(|ls| {
                    format!(
                        "({:.0},{:.0},{:.0})",
                        ls.world_link_frame.translation.x * 1000.0,
                        ls.world_link_frame.translation.y * 1000.0,
                        ls.world_link_frame.translation.z * 1000.0
                    )
                })
                .unwrap_or_else(|_| "?".to_string());
            println!(
                "[回放] {:.1}%  帧 {}/{}  t={:.2}s  法兰 {}  {}",
                100.0 * frame as f64 / total as f64,
                frame,
                total,
                frame as f64 * SERVO_DT,
                flange,
                if playing { "播放" } else { "暂停" }
            );
            // 同一个状态写进标题栏：窗口里唯一能看见的回显（调试文字画不出来）
            set_window_title(
                hwnd,
                &format!(
                    "仿真预览  {frame}/{total}  {:.1}%  {:.2}s  x{speed}  {}",
                    100.0 * frame as f64 / total as f64,
                    frame as f64 * SERVO_DT,
                    if playing { "播放" } else { "暂停" }
                ),
            );
            title_playing = Some(playing);
        }

        if is_gui {
            // 只做节流；`last` 留给下一轮开头算真实 dt（这里重置会把 sleep 时间丢掉）
            let spent = last.elapsed();
            if spent < frame_dt {
                std::thread::sleep(frame_dt - spent);
            }
        }
    }
    println!("[场景] 到达步数上限，跑了 {steps} 步");
    Ok(())
}

// ==========================================================================
// 单位与几何辅助
// ==========================================================================

/// 把毫米位姿折成米制位姿：平移 ×0.001，旋转不动。
///
/// `T_b_p` 的 7 元组是毫米口径；`hit_uv` 返回的点已经是米。两条口径混用时
/// 只允许在这里换算一次，别在别处再乘除 1000。
fn p_pose_m(t_b_p_mm: &na::Isometry3<f64>) -> na::Isometry3<f64> {
    let mut t = *t_b_p_mm;
    t.translation.vector *= MM;
    t
}

/// 所有面片 `domain` 的并集（`p` 系毫米）。
fn domain_union(surface: &Surface) -> (f64, f64, f64, f64) {
    let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for patch in &surface.patches {
        let [a, b, c, d] = patch.domain;
        u0 = u0.min(a);
        u1 = u1.max(b);
        v0 = v0.min(c);
        v1 = v1.max(d);
    }
    if !u0.is_finite() || u1 <= u0 || v1 <= v0 {
        // 没有面片（或域退化）：给一块 200×200mm 的兜底板，场景仍然能看
        return (-100.0, 100.0, -100.0, 100.0);
    }
    (u0, u1, v0, v1)
}

/// 在**本面片**内求交。不用 `Surface::point_at`：它会取所有面片里最近的入射根，
/// 多面片时可能把 A 片的点画到 B 片上。
fn hit_on(patch: &SurfPatch, u_mm: f64, v_mm: f64) -> Option<(na::Vector3<f64>, na::Vector3<f64>)> {
    if !patch.in_domain(u_mm, v_mm) {
        return None;
    }
    let (p, n, _s, _t) = patch.hit_uv(u_mm, v_mm)?;
    Some((p, n))
}

/// 跨面片找第一个命中的那个（点位/障碍用；它们本来就落在某一片上）。
fn hit_any(surface: &Surface, u_mm: f64, v_mm: f64) -> Option<(na::Vector3<f64>, na::Vector3<f64>)> {
    surface.patches.iter().find_map(|p| hit_on(p, u_mm, v_mm))
}

/// 把 `p` 系（米）点搬到 `b` 系（米）。
fn to_base(t_p: &na::Isometry3<f64>, p_p: &na::Vector3<f64>) -> na::Point3<f64> {
    t_p.transform_point(&na::Point3::from(*p_p))
}

/// 画一条调试线（世界系、米）。
fn line(
    client: &mut PhysicsClient,
    a: &na::Point3<f64>,
    b: &na::Point3<f64>,
    color: [f64; 3],
    width: f64,
) -> Result<()> {
    client.add_user_debug_line(&DebugLineOptions {
        from: [a.x, a.y, a.z],
        to: [b.x, b.y, b.z],
        color: Some(color),
        line_width: width,
        life_time: 0.0,
        ..Default::default()
    })?;
    Ok(())
}

/// 建一个静态体：`mass = 0`，只给视觉形状时**不参与碰撞**。
fn add_body(
    client: &mut PhysicsClient,
    vis: i32,
    col: Option<i32>,
    pose: na::Isometry3<f64>,
) -> Result<i32> {
    let body = client.create_multi_body(&MultiBodyCreateOptions {
        base: MultiBodyBase {
            mass: 0.0,
            pose,
            visual_shape: VisualId(vis),
            collision_shape: col.map(CollisionId).unwrap_or_default(),
            ..Default::default()
        },
        ..Default::default()
    })?;
    Ok(body)
}

// ==========================================================================
// 场景元素
// ==========================================================================

/// 基准面：在 `p` 系 z=0 平面上画**正交网格线**（不是薄板）。
///
/// 网格比薄板好判断位置：能看穿、能读坐标，也不会和半透明工作面抢深度与排序。
/// 间距 [`DATUM_GRID_MM`]，范围 = 面片域外扩 20mm。
fn add_datum(
    client: &mut PhysicsClient,
    t_p: &na::Isometry3<f64>,
    u0: f64,
    u1: f64,
    v0: f64,
    v1: f64,
) -> Result<usize> {
    let (u0, u1, v0, v1) = (u0 - 20.0, u1 + 20.0, v0 - 20.0, v1 + 20.0);
    let nu = ((u1 - u0) / DATUM_GRID_MM).ceil() as i32;
    let nv = ((v1 - v0) / DATUM_GRID_MM).ceil() as i32;
    let mut lines = 0usize;

    // 沿 v 走、u 固定的线
    for i in 0..=nu {
        let u = (u0 + i as f64 * DATUM_GRID_MM).min(u1) * MM;
        let a = to_base(t_p, &na::Vector3::new(u, v0 * MM, -DATUM_DROP_MM * MM));
        let b = to_base(t_p, &na::Vector3::new(u, v1 * MM, -DATUM_DROP_MM * MM));
        line(client, &a, &b, C_DATUM, 1.0)?;
        lines += 1;
    }
    // 沿 u 走、v 固定的线
    for j in 0..=nv {
        let v = (v0 + j as f64 * DATUM_GRID_MM).min(v1) * MM;
        let a = to_base(t_p, &na::Vector3::new(u0 * MM, v, -DATUM_DROP_MM * MM));
        let b = to_base(t_p, &na::Vector3::new(u1 * MM, v, -DATUM_DROP_MM * MM));
        line(client, &a, &b, C_DATUM, 1.0)?;
        lines += 1;
    }
    Ok(lines)
}

/// 工作面：逐面片按 `domain` 采样，三角化后交给 Bullet。
///
/// 顶点先换到 `b` 系，`body.pose` 用单位阵——这样"换件"只影响采样那一刻的变换，
/// 渲染期不会再套一层。
fn add_surface(
    client: &mut PhysicsClient,
    surface: &Surface,
    t_p: &na::Isometry3<f64>,
) -> Result<(usize, usize)> {
    let mut triangles = 0usize;
    let mut wires_total = 0usize;
    for patch in &surface.patches {
        let [u0, u1, v0, v1] = patch.domain;
        let n = GRID;
        let mut verts: Vec<[f64; 3]> = Vec::with_capacity(n * n);
        let mut norms: Vec<[f64; 3]> = Vec::with_capacity(n * n);
        let mut index_of: Vec<Option<usize>> = vec![None; n * n];

        for j in 0..n {
            let v = v0 + (v1 - v0) * (j as f64) / ((n - 1) as f64);
            for i in 0..n {
                let u = u0 + (u1 - u0) * (i as f64) / ((n - 1) as f64);
                let Some((p_p, n_p)) = hit_on(patch, u, v) else {
                    continue;
                };
                let p_b = to_base(t_p, &p_p);
                let n_b = t_p.rotation.transform_vector(&n_p);
                index_of[j * n + i] = Some(verts.len());
                verts.push([p_b.x, p_b.y, p_b.z]);
                norms.push([n_b.x, n_b.y, n_b.z]);
            }
        }

        // 一个格点失败就跳过整格：零面积三角形会让 Bullet 报错。
        let mut indices: Vec<i32> = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let (a, b) = (index_of[j * n + i], index_of[j * n + i + 1]);
                let (c, d) = (index_of[(j + 1) * n + i], index_of[(j + 1) * n + i + 1]);
                if let (Some(a), Some(b), Some(c), Some(d)) = (a, b, c, d) {
                    // 统一对角线。试过交错（奇数格换另一条），结果是：向光面仍是带状
                    // （明暗来自曲面起伏本身，与三角形边界无关），背光面反而多出锯齿纹。
                    // 所以退回统一对角线。
                    indices.extend([a as i32, b as i32, c as i32, b as i32, d as i32, c as i32]);
                    // 背面镜像：Bullet 的 debug drawer 会剔背面
                    indices.extend([a as i32, c as i32, b as i32, b as i32, c as i32, d as i32]);
                }
            }
        }
        if verts.is_empty() || indices.is_empty() {
            println!("[场景] 面片 {u0:.0}..{u1:.0} 没有可用的采样点，跳过");
            continue;
        }

        // 顶点法向用 `hit_uv` 给的原始值（用户要求先去掉统一法向看效果）。
        // 之前的实验结论供参考：统一法向前后画面**逐像素没变化**，说明 Bullet 的 mesh
        // 走平面着色、不吃顶点法向；真正影响明暗的是光源位置与曲面自身的斜率。

        // 等参线框：mesh 的颜色对光照/背面很敏感（实测俯视时整片被压暗、统计不到绿色），
        // 线框是"一定能看见"的兜底。用已算好的 `index_of` 反查顶点，不重复求交。
        let stride = SURFACE_LINE_STRIDE.max(1);
        let line_rgb = C_SURFACE_LINE;
        let mut wires = 0usize;
        for j in (0..n).step_by(stride) {
            let mut prev: Option<usize> = None;
            for i in 0..n {
                match index_of[j * n + i] {
                    Some(k) => {
                        if let Some(pk) = prev {
                            // 沿法向抬一点再画：线贴着三角面会共面打架，出现斜条纹
                            let a = na::Point3::from(verts[pk])
                                + na::Vector3::from(norms[pk]) * (WIRE_LIFT_MM * MM);
                            let b = na::Point3::from(verts[k])
                                + na::Vector3::from(norms[k]) * (WIRE_LIFT_MM * MM);
                            line(client, &a, &b, line_rgb, 1.0)?;
                            wires += 1;
                        }
                        prev = Some(k);
                    }
                    None => prev = None,
                }
            }
        }
        for i in (0..n).step_by(stride) {
            let mut prev: Option<usize> = None;
            for j in 0..n {
                match index_of[j * n + i] {
                    Some(k) => {
                        if let Some(pk) = prev {
                            // 沿法向抬一点再画：线贴着三角面会共面打架，出现斜条纹
                            let a = na::Point3::from(verts[pk])
                                + na::Vector3::from(norms[pk]) * (WIRE_LIFT_MM * MM);
                            let b = na::Point3::from(verts[k])
                                + na::Vector3::from(norms[k]) * (WIRE_LIFT_MM * MM);
                            line(client, &a, &b, line_rgb, 1.0)?;
                            wires += 1;
                        }
                        prev = Some(k);
                    }
                    None => prev = None,
                }
            }
        }

        // 域边框：等参线只有 4×4，边界单独描一道粗线，面片的范围才看得清。
        // 逐边画：某一角落空就跳过那一条边，不整框放弃。
        let corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)];
        for k in 0..4 {
            let (ua, va) = corners[k];
            let (ub, vb) = corners[(k + 1) % 4];
            // 边界同样沿法向抬起，否则与三角面共面
            let a = hit_on(patch, ua.clamp(u0, u1), va.clamp(v0, v1)).map(|(p, n)| {
                to_base(t_p, &p) + t_p.rotation.transform_vector(&n) * (WIRE_LIFT_MM * MM)
            });
            let b = hit_on(patch, ub.clamp(u0, u1), vb.clamp(v0, v1)).map(|(p, n)| {
                to_base(t_p, &p) + t_p.rotation.transform_vector(&n) * (WIRE_LIFT_MM * MM)
            });
            if let (Some(a), Some(b)) = (a, b) {
                line(client, &a, &b, line_rgb, 2.0)?;
                wires += 1;
            }
        }

        let vis = client.create_visual_shape(
            &VisualGeometry::MeshData {
                vertices: &verts[..],
                indices: Some(&indices[..]),
                normals: Some(&norms[..]),
                uvs: None,
                scale: [1.0, 1.0, 1.0],
            },
            Some(VisualShapeOptions {
                rgba: C_SURFACE,
                specular: C_SURFACE_SPECULAR,
                // 双面渲染：让引擎自己处理背面，不必靠镜像索引
                flags: Some(VisualShapeFlags::DOUBLE_SIDED),
                ..Default::default()
            }),
        )?;
        add_body(client, vis, None, na::Isometry3::identity())?;
        // 索引里正反各一套，除以 6 才是"实际面数"
        triangles += indices.len() / 6;
        wires_total += wires;
    }
    Ok((triangles, wires_total))
}

/// 障碍：圆柱，轴对齐面法向，带碰撞形状。
fn add_obstacles(
    client: &mut PhysicsClient,
    file: &ProcessFile,
    surface: &Surface,
    t_p: &na::Isometry3<f64>,
) -> Result<usize> {
    let z = na::Vector3::z();
    let mut count = 0usize;
    for ob in &file.obstacles {
        let Some((p_p, n_p)) = hit_any(surface, ob.u_mm, ob.v_mm) else {
            println!("[场景] 障碍 {} 的 (u,v)=({:.1}, {:.1}) 不在任何面片内，跳过", ob.id, ob.u_mm, ob.v_mm);
            continue;
        };
        let r = (0.5 * ob.r_mm.max(1.0)) * MM;
        let h = (ob.h_eff_mm.max(0.1)) * MM;
        // 底面贴在面上：中心点沿法向抬 h/2（`h` 已经是米，乘单位法向仍是米）
        let center = to_base(t_p, &(p_p + n_p * (0.5 * h)));
        let n_b = t_p.rotation.transform_vector(&n_p);
        // Bullet 的 Cylinder 沿自身 +Z，转过去对齐面法向
        let rot = na::UnitQuaternion::rotation_between(&z, &n_b).unwrap_or_else(|| {
            na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI)
        });
        let pose = na::Isometry3::from_parts(na::Translation3::from(center.coords), rot);

        let vis = client.create_visual_shape(
            &VisualGeometry::Cylinder { radius: r, height: h },
            Some(VisualShapeOptions {
                rgba: C_OBSTACLE,
                ..Default::default()
            }),
        )?;
        let col = client.create_collision_shape(
            &CollisionGeometry::Cylinder { radius: r, height: h },
            None::<CollisionShapeOptions>,
        )?;
        add_body(client, vis, Some(col), pose)?;
        count += 1;
    }
    Ok(count)
}

/// 工作点：debug 点 + 文本；圆孔另画一圈 24 边形线。
fn add_points(
    client: &mut PhysicsClient,
    file: &ProcessFile,
    surface: &Surface,
    t_p: &na::Isometry3<f64>,
) -> Result<usize> {
    let up = t_p.rotation.transform_vector(&na::Vector3::z());
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut colors: Vec<[f64; 3]> = Vec::new();
    let mut labels: Vec<(String, [f64; 3])> = Vec::new();

    for pt in &file.points {
        // `on_surface = false` 的离面点在基准面法向上抬 `z_mm`，不进面片求交。
        // 命中时一并拿出**局部法向**：圆孔圈与文字偏移都要沿它，不能用基准面 +Z 近似。
        let (p_b, n_b) = if pt.on_surface {
            match hit_any(surface, pt.u_mm, pt.v_mm) {
                Some((p_p, n_p)) => (
                    to_base(t_p, &p_p),
                    t_p.rotation.transform_vector(&n_p),
                ),
                None => {
                    println!(
                        "[场景] 点位 {} 的 (u,v)=({:.1}, {:.1}) 不在任何面片内，跳过",
                        pt.id, pt.u_mm, pt.v_mm
                    );
                    continue;
                }
            }
        } else {
            let z = pt.z_mm.unwrap_or(0.0);
            (
                to_base(t_p, &na::Vector3::new(pt.u_mm * MM, pt.v_mm * MM, z * MM)),
                up,
            )
        };

        // 工作点沿**面法向**抬起：点和面都在同一层，不抬就会被面糊掉一部分
        let lift = POINT_LIFT_MM * MM;
        let p_show = p_b + n_b * lift;
        positions.push([p_show.x, p_show.y, p_show.z]);
        colors.push(C_POINT);
        // 文字比点再高一些：3D 文字同样吃深度测试，贴太近会被面挡掉
        let tip = p_b + n_b * (0.010 + lift);
        labels.push((
            format!("{}  u={:.1} v={:.1}", pt.id, pt.u_mm, pt.v_mm),
            [tip.x, tip.y, tip.z],
        ));

        // 圆孔画一圈：比实心圆更能看清口径（同样沿法向抬起）
        if pt.r_mm > 0.1 {
            ring(client, &p_show, &n_b, pt.r_mm * MM)?;
        }
    }

    if !positions.is_empty() {
        client.add_user_debug_points(&DebugPointsOptions {
            positions: &positions[..],
            colors: &colors[..],
            point_size: 9.0,
            life_time: 0.0,
            ..Default::default()
        })?;
    }
    for (text, pos) in &labels {
        client.add_user_debug_text(&DebugTextOptions {
            text: text.as_str(),
            position: *pos,
            color: Some(C_TEXT),
            size: 1.1,
            life_time: 0.0,
            ..Default::default()
        })?;
    }
    Ok(positions.len())
}

/// 在工作点所在的面内平面上画一圈（24 边形）。
fn ring(client: &mut PhysicsClient, center: &na::Point3<f64>, normal: &na::Vector3<f64>, r: f64) -> Result<()> {
    let n = normal.normalize();
    // 面内任意正交基：取与 n 不平行的轴叉乘
    let seed = if n.x.abs() < 0.9 {
        na::Vector3::x()
    } else {
        na::Vector3::y()
    };
    let e1 = n.cross(&seed).normalize();
    let e2 = n.cross(&e1);
    let segs = 24;
    let mut prev = *center + e1 * r;
    for k in 1..=segs {
        let a = std::f64::consts::TAU * (k as f64) / (segs as f64);
        let cur = *center + e1 * (r * a.cos()) + e2 * (r * a.sin());
        line(client, &prev, &cur, C_POINT, 2.0)?;
        prev = cur;
    }
    Ok(())
}

/// `p` 系三轴：从基准面原点出发，长度 80mm，红/绿/蓝。
fn add_axes(client: &mut PhysicsClient, t_p: &na::Isometry3<f64>, len_m: f64) -> Result<()> {
    let o = na::Point3::from(t_p.translation.vector);
    for (axis, color) in [
        (na::Vector3::x(), C_AXIS[0]),
        (na::Vector3::y(), C_AXIS[1]),
        (na::Vector3::z(), C_AXIS[2]),
    ] {
        let dir = t_p.rotation.transform_vector(&axis);
        let e = o + dir * len_m;
        line(client, &o, &e, color, 3.0)?;
    }
    Ok(())
}

// ==========================================================================
// 工具
// ==========================================================================

/// 法兰系下的工具圆柱位姿：中心在"法兰原点 → 工具原点"的中点，+Z 对齐这段轴。
///
/// 偏移取自 `tool_calibration.json` 的 `active_id`（米制 `Isometry3`）。工具没标定（工具 0）时
/// 退回一根 60mm 的默认杆：场景里得能看见"工具大概伸到哪"，否则等于没建。
/// 工具在**法兰系**里的偏移与尖端。
///
/// 标定给的是 `offset_mm_deg = (x, y, z, 0, 0, 0)`——旋转全 0 意味着**工具轴就是法兰 +Z**，
/// 只是在法兰 xy 平面上偏心了 `(x, y)`。所以：
/// - 圆柱轴 = 法兰 +Z（不是 `off` 的方向）；
/// - 根部在 `(x, y, 0)`，尖端在 `(x, y, z)`，长度 = `z`。
///
/// 之前把 `off` 的方向当轴向，才会出现"工具与法兰有 12° 夹角"的观感——那是我算错了。
fn tool_offset(cfg: &crate::config::AppConfig) -> Result<(na::Vector3<f64>, na::Point3<f64>)> {
    let tool = active_tool(cfg).context("读工具参数失败（tool_calibration.json）")?;
    let off = tool.transform().0.translation.vector;
    if off.z.abs() < 1e-6 {
        println!("[场景] 工具 0（未标定），用 60mm 默认杆代替");
        return Ok((
            na::Vector3::new(0.0, 0.0, 0.06),
            na::Point3::new(0.0, 0.0, 0.06),
        ));
    }
    Ok((off, na::Point3::from(off)))
}

/// 建工具：**用 mesh**（不是 `Cylinder` 几何），这样它和机械臂走同一条渲染管线，
/// 颜色 / 高光 / 着色方式才会真正一致。顶点直接给在法兰系里，body 位姿每帧贴法兰即可。
///
/// 只给视觉形状：自碰撞由 `collision.rs` 的胶囊近似负责。
fn add_tool(client: &mut PhysicsClient, off: na::Vector3<f64>, rgba: [f64; 4]) -> Result<i32> {
    const SEGMENTS: usize = 48;
    let h = off.z;
    let (cx, cy) = (off.x, off.y);
    let r = TOOL_R_M;

    // 锥尖：尖端朝上（法兰 +Z），锥高 = r / tan(半角)，别超过总长的一半
    let half = (TOOL_TIP_DEG * 0.5).to_radians();
    let h_tip = (r / half.tan()).min(h * 0.5);
    let h_body = h - h_tip;
    // 锥面法向：径向分量 cos(半角)、轴向分量 sin(半角)
    let (sn, cs) = (half.sin(), half.cos());

    // 底环（z=0）+ 锥底环（z=h_body）
    let mut verts: Vec<[f64; 3]> = Vec::with_capacity(SEGMENTS * 2 + 2);
    let mut norms: Vec<[f64; 3]> = Vec::with_capacity(SEGMENTS * 2 + 2);
    for k in 0..=SEGMENTS {
        let a = std::f64::consts::TAU * (k as f64) / (SEGMENTS as f64);
        let (s, c) = (a.sin(), a.cos());
        // 底环
        verts.push([cx + r * c, cy + r * s, 0.0]);
        norms.push([c, s, 0.0]);
        // 锥底环
        verts.push([cx + r * c, cy + r * s, h_body]);
        norms.push([c, s, 0.0]);
    }
    let apex = verts.len();
    verts.push([cx, cy, h]);
    norms.push([0.0, 0.0, 1.0]);

    let mut indices: Vec<i32> = Vec::new();
    for k in 0..SEGMENTS {
        let i0 = 2 * k; // 底环
        let i1 = 2 * k + 1; // 锥底环
        let i2 = 2 * (k + 1);
        let i3 = 2 * (k + 1) + 1;
        // 侧面（双面）
        indices.extend([i0 as i32, i2 as i32, i1 as i32, i1 as i32, i2 as i32, i3 as i32]);
        indices.extend([i0 as i32, i1 as i32, i2 as i32, i1 as i32, i3 as i32, i2 as i32]);
        // 30° 锥尖（双面）
        indices.extend([i1 as i32, i3 as i32, apex as i32]);
        indices.extend([i1 as i32, apex as i32, i3 as i32]);
    }
    let _ = (sn, cs);

    let vis = client.create_visual_shape(
        &VisualGeometry::MeshData {
            vertices: &verts[..],
            indices: Some(&indices[..]),
            normals: Some(&norms[..]),
            uvs: None,
            scale: [1.0, 1.0, 1.0],
        },
        Some(VisualShapeOptions {
            // 与机械臂**同一个 rgba**：运行时从引擎读回来，不再手抄 URDF 的值
            rgba,
            specular: [1.0, 1.0, 1.0],
            ..Default::default()
        }),
    )?;
    // 顶点已在法兰系里，body 位姿 = 法兰位姿
    add_body(client, vis, None, na::Isometry3::identity())
}

/// 读机械臂实际使用的颜色（引擎里存的，可能就是 URDF 材质，也可能被引擎换成默认值）。
fn arm_material(client: &mut PhysicsClient, body_id: i32) -> [f64; 4] {
    client
        .get_visual_shape_data(body_id)
        .ok()
        .and_then(|shapes| {
            shapes
                .into_iter()
                .find(|s| s.rgba_color[3] > 0.0)
                .map(|s| s.rgba_color)
        })
        .unwrap_or([1.0, 1.0, 1.0, 1.0])
}

/// 把工具圆柱贴到法兰上。
///
/// 失败直接返回不打印：窗口关掉之后每帧都会失败，刷屏没有意义。
fn follow_tool(
    client: &mut PhysicsClient,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    body: i32,
    local: &na::Isometry3<f64>,
) {
    let Ok(ls) = client.get_link_state(robot.body_id, robot.end_effector_link, true, false) else {
        return;
    };
    let pose = ls.world_link_frame * local;
    let q = pose.rotation.coords;
    let _ = client.reset_base_position_and_orientation(
        body,
        [pose.translation.x, pose.translation.y, pose.translation.z],
        [q.x, q.y, q.z, q.w],
    );
}

// ==========================================================================
// 播放控制
// ==========================================================================

/// 终端命令通道：后台线程把 stdin 的行送进主循环。
///
/// Bullet 的 GUI 在这台机器上既不上报键盘、也不渲染调试文字，实时交互只能走终端。
/// stdin 不可用（没有控制台、或重定向到空文件）时 `read_line` 立刻返回 0，线程自行结束，
/// 主循环照常跑——所以从 `Start-Process` 启动也不会有副作用。
fn spawn_stdin_commands() -> std::sync::mpsc::Receiver<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        loop {
            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) => break, // EOF
                Ok(_) => {
                    let cmd = line.trim().to_string();
                    if cmd.is_empty() {
                        continue;
                    }
                    if tx.send(cmd).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    rx
}

/// 把机器人的各关节直接设到 `q`（逐帧回放用）。
///
/// 用 `reset_joint_state` 而不是 `move_to` / `move_traj`：后两者会把整条轨迹排进 Bullet 的
/// 插补队列，一旦排进去就没法跳帧——播放器要能拖时间轴，关节角就必须由这一帧现给。
fn seek(
    client: &mut PhysicsClient,
    body_id: i32,
    joint_indices: &[i32],
    q: &[f64; 6],
) -> Result<()> {
    // 与 `move_traj` 走**同一条通路**：位置电机（`set_joint_motor_control_array`）。
    //
    // 不能用 `reset_joint_state`：硬设关节位置每帧都会触发一次内部状态重算，
    // 视觉上就是抖——这正是"最初用 `move_traj` 不抖、改成逐帧 reset 之后才抖"的原因。
    // 电机让 Bullet 内部平滑追随目标，代价是几十毫秒滞后，肉眼比抖动舒服得多。
    client.set_joint_motor_control_array(
        body_id,
        &joint_indices[0..6],
        ControlModeArray::Position(&q[..]),
        None,
    )?;
    Ok(())
}

/// 把状态写到窗口标题栏。
///
/// Bullet 的 GUI 在这台机器上**不渲染调试文字**（`add_user_debug_text` 画不出来），
/// 标题栏是唯一能回显"当前帧 / 播放还是暂停"的地方。
fn set_window_title(hwnd: usize, text: &str) {
    #[cfg(windows)]
    {
        if hwnd == 0 {
            return;
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetWindowTextW(hwnd: usize, text: *const u16) -> i32;
        }
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            SetWindowTextW(hwnd, wide.as_ptr());
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (hwnd, text);
    }
}

/// 声明进程按物理像素渲染（Per-Monitor V2），必须在窗口创建之前调用。
///
/// 不声明的话 Windows 会对 125% 缩放做 DPI 虚拟化；Bullet 的 UI 用固定像素坐标，
/// 结果就是**文字左边缘被裁掉两三个字符**（"Synthetic…"→"thrtic…"、"Params"→"ams"、
/// "Status:OK"→"tus:OK"）。声明之后坐标不再被系统缩放，字就完整了（代价是字更小）。
fn enable_dpi_awareness() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetProcessDpiAwarenessContext(value: isize) -> i32;
        }
        // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        let _ = SetProcessDpiAwarenessContext(-4);
    }
}

/// 找**本进程**的顶层窗口句柄并最大化（普通最大化：保留标题栏与任务栏）。
///
/// Bullet 的 GUI 窗口由引擎创建，`DebugVisualizerOptions` 里没有尺寸接口，只能按 PID
/// 用 `EnumWindows` 认领（不依赖类名/标题）。
fn maximize_own_window() -> usize {
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

        static FOUND: AtomicUsize = AtomicUsize::new(0);
        static PID: AtomicU32 = AtomicU32::new(0);

        const SW_MAXIMIZE: i32 = 3;

        #[link(name = "user32")]
        unsafe extern "system" {
            fn EnumWindows(cb: extern "system" fn(usize, isize) -> i32, lparam: isize) -> i32;
            fn GetWindowThreadProcessId(hwnd: usize, pid: *mut u32) -> u32;
            fn IsWindowVisible(hwnd: usize) -> i32;
            fn ShowWindow(hwnd: usize, cmd: i32) -> i32;
        }
        unsafe extern "system" {
            fn GetCurrentProcessId() -> u32;
        }

        extern "system" fn pick(hwnd: usize, _param: isize) -> i32 {
            unsafe {
                let mut pid: u32 = 0;
                GetWindowThreadProcessId(hwnd, &mut pid);
                if pid == PID.load(Ordering::SeqCst) && IsWindowVisible(hwnd) != 0 {
                    FOUND.store(hwnd, Ordering::SeqCst);
                    return 0; // 找到就停
                }
            }
            1
        }

        unsafe {
            PID.store(GetCurrentProcessId(), Ordering::SeqCst);
            // 窗口可能还没建好：轮询 1 秒
            for _ in 0..20 {
                FOUND.store(0, Ordering::SeqCst);
                EnumWindows(pick, 0);
                let hwnd = FOUND.load(Ordering::SeqCst);
                if hwnd != 0 {
                    ShowWindow(hwnd, SW_MAXIMIZE);
                    println!("[场景] 窗口已最大化（DPI 感知已开启）");
                    return hwnd;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            eprintln!("[场景] 没找到本进程的窗口，跳过最大化");
        }
    }
    0
}
