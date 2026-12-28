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
use crate::public::utils::calc_cartesian_for_jaka;
use crate::execution::load_traj;
use crate::kernel::surface::{Surface, SurfPatch};
use crate::kernel::work::ProcessFile;
use crate::public::utils::{abort_requested, asset_dir, simulation_mode, step_limit};
use crate::tool::active_tool;

/// 毫米 → 米。项目落盘口径是毫米，Bullet 与 URDF 都是米。
const MM: f64 = 0.001;

/// 工作面网格每边的采样数。91：三角面足够小，光照条纹看不出来（45 还有明显斜纹）。
const GRID: usize = 91;

/// 物理步长（240Hz）。主循环按墙钟累计补步，物理时间与回放时间轴同源。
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
    /// 实机记录（`record_*.json`）：画实际轨迹线；没给 `traj` 时也用它回放关节。
    pub record: Option<String>,
    /// 起始帧。时间轴一并从该帧起算，所以直接播放（不配 `--pause`）也从这里开始。
    pub start: usize,
    /// 倍率（0.05~4.0）
    pub rate: f64,
    /// 启动即暂停
    pub paused: bool,
    /// 播完回开头
    pub looping: bool,
    /// 播到最后一帧就返回（生产菜单用）：末帧会先 seek + 推进物理再退出；
    /// `false` = 停在末帧等用户操作（诊断用）
    pub exit_at_end: bool,
    /// 是否接管 stdin 做播放控制。**生产菜单必须传 `false`**：全进程唯一读 stdin 的是
    /// `public::input::input_hub`，这里再开一个线程会和它抢行。
    pub terminal_control: bool,
    /// 窗口是否最大化。生产菜单 `5 仿真预览` 保持 `true`；前端遥控
    /// （`sim_preview`）传 `false`——否则一启动就全屏盖住终端。
    pub maximize: bool,
}

impl Default for ScenePlayback {
    fn default() -> Self {
        Self {
            traj: None,
            record: None,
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
            maximize: true,
        }
    }
}

pub fn run(opt: ScenePlayback) -> Result<()> {
    // 必须在窗口创建之前：声明按物理像素渲染，关掉系统对 125% 缩放的虚拟化
    enable_dpi_awareness();
    let cfg = config();
    let targets = cfg.paths.process_targets_json.clone();

    println!("[场景] 工序文件：{targets}");
    let file = ProcessFile::load(&targets)?;
    let surface = file
        .plane
        .as_ref()
        .context("工序文件没有 surface（先跑 2.4 建基准面或 3.2 建面）")?;
    // 换件后必须走 `t_b_p_now()`：面片与点位都在"建面时"的 p 系里。
    let t_p = p_pose_m(&surface.t_b_p_now()?.0);
    // 面片域：视口、基准面网格、工作面统计都用它，算一次传下去。
    let domain = domain_union(surface);

    let mode = simulation_mode()?;
    let is_gui = matches!(&mode, Mode::Gui);
    let mut physics = open_physics(mode)?;
    aim_camera(&mut physics.client, &t_p, domain)?;

    // ---------------- 场景 ----------------
    build_scene(&mut physics.client, &file, surface, &t_p, domain)?;

    // ---------------- 机器人 ----------------
    let robot = add_robot(&mut physics, &cfg)?;

    // ---------------- 工具（mesh 圆柱） ----------------
    let tool_body = setup_tool(&mut physics.client, &robot, &cfg)?;

    // ---------------- 回放数据 ----------------
    let (joints, seg_ranges) = load_playback(&opt, &cfg)?;
    let total = joints.len();
    let start_q = joints.first().copied().unwrap_or(cfg.execution.default_joint);
    seek(&mut physics.client, robot.body_id, &robot.joint_indices, &start_q)?;

    // ---------------- 轨迹线（期 3） ----------------
    draw_traj_lines(&mut physics.client, &joints, &seg_ranges, opt.record.as_deref())?;

    // 只取窗口句柄（写标题栏状态用），并恢复最大化
    let hwnd = if is_gui {
        maximize_own_window(opt.maximize)
    } else {
        0
    };

    // ---------------- 播放控制 ----------------
    // 终端命令通道（stdin 不可用时线程自行结束，不影响运行）。
    // 生产菜单不开：全进程唯一读 stdin 的是 `input_hub`，这里再开线程会和它抢行。
    let rx = if opt.terminal_control {
        spawn_stdin_commands()
    } else {
        let (_dead, rx) = std::sync::mpsc::channel::<String>();
        rx
    };
    print_playback_header(&opt, total);
    // 物理步上限：`240Hz × 10 分钟`。主循环现在按墙钟补步（每轮最多 4 步），
    // 上限对应约 10 分钟的真实回放时长，与"半速物理"时代的旧上限等效。
    let limit = step_limit()?.unwrap_or(240 * 60 * 10);
    playback_loop(
        &mut physics,
        &robot,
        &joints,
        total,
        &opt,
        hwnd,
        is_gui,
        tool_body,
        PlaybackState::new(&opt, total),
        rx,
        limit,
    )
}

// ==========================================================================
// run 的分段实现（场景装配 / 回放数据 / 轨迹线 / 播放循环）
// ==========================================================================

/// 打开物理引擎：无重力 + 240Hz 固定步长。
fn open_physics(mode: Mode) -> Result<RsBullet> {
    let mut physics = RsBullet::new(mode)?;
    physics
        .add_search_path(asset_dir())?
        // 重力给 0：机器人是 `base_fixed` 且关节由 `seek()` 逐帧直设，没有 motor 力矩保持位置；
        // 留着 -10 的话每帧会先被重力拉下去一点再被拉回来，看起来就是机械臂在闪。
        // 场景里其余物体全是静态（`mass = 0`），也不需要重力。
        .set_gravity([0.0, 0.0, 0.0])?
        .set_step_time(Duration::from_secs_f64(STEP_SECS))?;
    Ok(physics)
}

/// 视口对准**基准面原点**并默认俯视，光源放在工作面正上方。
///
/// 这个诊断最常看的是"面片/点位/障碍在面上的位置"，斜视留给看机器人——需要时用鼠标
/// 把视角拉出去即可。
fn aim_camera(
    client: &mut PhysicsClient,
    t_p: &na::Isometry3<f64>,
    domain: (f64, f64, f64, f64),
) -> Result<()> {
    let (u0, u1, v0, v1) = domain;
    let center = t_p.transform_point(&na::Point3::new(
        0.5 * (u0 + u1) * MM,
        0.5 * (v0 + v1) * MM,
        0.0,
    ));
    let _ = client.reset_debug_visualizer_camera(&ResetDebugVisualizerCameraOptions {
        distance: 1.3,
        yaw: 45.0,
        pitch: -70.0,
        // 视口目标点 = **基准面原点** `T_b_p`（不是面片域中心）
        target: [
            t_p.translation.x as f32,
            t_p.translation.y as f32,
            t_p.translation.z as f32,
        ],
    });
    // 背景保持引擎默认（白），不设 `RgbBackground`。
    //
    // 阴影强度 0（无阴影）
    let _ = client.configure_debug_visualizer(&DebugVisualizerOptions::ShadowMapIntensity(0.0));
    // 光源放到工作面正上方：漫反射 ∝ cos(法向, 光线)，光从正上方来时各点法向与光线接近，
    // 亮度趋同（代价是起伏会以"等高线"的形式出现）。
    let _ = client.configure_debug_visualizer(&DebugVisualizerOptions::LightPosition([
        center.x as f32,
        center.y as f32,
        center.z as f32 + 5.0,
    ]));
    Ok(())
}

/// 场景元素：基准面网格 / 工作面 / 障碍 / 工作点 / `p` 系三轴。
fn build_scene(
    client: &mut PhysicsClient,
    file: &ProcessFile,
    surface: &Surface,
    t_p: &na::Isometry3<f64>,
    domain: (f64, f64, f64, f64),
) -> Result<()> {
    let (u0, u1, v0, v1) = domain;
    println!(
        "[场景] 面片 {} 片；域 u[{u0:.1}, {u1:.1}] v[{v0:.1}, {v1:.1}]mm；点位 {} 个；障碍 {} 个",
        surface.patches.len(),
        file.points.len(),
        file.obstacles.len()
    );

    let datum = add_datum(client, t_p, u0, u1, v0, v1)?;
    let (faces, wires) = add_surface(client, surface, t_p)?;
    let obstacles = add_obstacles(client, file, surface, t_p)?;
    let points = add_points(client, file, surface, t_p)?;
    add_axes(client, t_p, 0.08)?;

    println!(
        "[场景] 基准面 {datum} 条网格线（间距 {DATUM_GRID_MM:.0}mm）、工作面 {faces} 个三角形（双面）+ {wires} 段等参线、障碍 {obstacles} 个、工作点 {points} 个"
    );
    Ok(())
}

/// 加载 A5 并走到 `default_joint`。
///
/// 末端 link 必须按名字指定：builder 的默认值不是 J6，工具会挂到错的地方。
fn add_robot(
    physics: &mut RsBullet,
    cfg: &crate::config::AppConfig,
) -> Result<rsbullet::RsBulletRobot<SimJakaA5>> {
    // 机器人保持正常质量：关节点位由**位置电机**驱动（见 `seek`），kinematic（质量 0）会让电机失效。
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
    Ok(robot)
}

/// 建工具 mesh，并先摆到当前法兰位姿上（之后每帧贴法兰）；返回工具 body。
fn setup_tool(
    client: &mut PhysicsClient,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    cfg: &crate::config::AppConfig,
) -> Result<i32> {
    let (tool_off, tip_local) = tool_offset(cfg)?;
    let flange = client
        .get_link_state(robot.body_id, robot.end_effector_link, true, false)
        .map(|ls| ls.world_link_frame)
        .context("读末端 link 位姿失败，工具无法定位")?;
    // 顶点给在法兰系里，所以建的时候位姿先用当前法兰，之后每帧贴法兰。
    // 颜色从引擎里读机械臂的 rgba——手抄 URDF 的值会和引擎实际用的不一致（有偏差）。
    let arm_rgba = arm_material(client, robot.body_id);
    println!(
        "[场景] 机械臂材质 rgba = ({:.3}, {:.3}, {:.3}, {:.2})，工具沿用同一份",
        arm_rgba[0], arm_rgba[1], arm_rgba[2], arm_rgba[3]
    );
    let tool_body = add_tool(client, tool_off, arm_rgba)?;
    let _ = client.reset_base_position_and_orientation(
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
    Ok(tool_body)
}

/// 回放数据：轨迹文件优先，其次实机记录，都没有就造一条"原地不动"的模拟轨迹。
///
/// 返回（逐帧关节角, 段范围）。关节角由主循环按帧现给（不是 `move_traj`），才能暂停 /
/// 跳帧 / 拖时间轴；段范围留着给计划线按段换色。
fn load_playback(
    opt: &ScenePlayback,
    cfg: &crate::config::AppConfig,
) -> Result<(Vec<[f64; 6]>, Vec<(usize, usize)>)> {
    let (mut joints, mut seg_ranges): (Vec<[f64; 6]>, Vec<(usize, usize)>) =
        match opt.traj.as_deref() {
            Some(path) => {
                let loaded = load_traj(&PathBuf::from(path))?;
                let mut j = Vec::new();
                let mut ranges = Vec::new();
                for s in &loaded.segments {
                    let start = j.len();
                    j.extend(s.points.iter().map(|p| p.joints));
                    ranges.push((start, j.len()));
                }
                println!(
                    "[场景] 回放 {path}：{} 段 / {} 点 / 计划 {:.2}s",
                    loaded.segments.len(),
                    j.len(),
                    loaded.planned_duration
                );
                (j, ranges)
            }
            None => (Vec::new(), Vec::new()),
        };
    // 只给了记录：用记录的关节角回放（实际运动，不是计划）
    if joints.is_empty() {
        if let Some(p) = opt.record.as_ref() {
            joints = load_record_joints(p)?;
            if !joints.is_empty() {
                seg_ranges.push((0, joints.len()));
                println!("[场景] 回放记录 {p}：{} 点", joints.len());
            }
        }
    }
    // 既没轨迹也没记录：造一条"原地不动"的模拟轨迹（default_joint 重复）。
    // 目的：让无轨迹启动走与有轨迹**完全相同**的路径——`total > 0`，暂停时进
    // `sleep(8ms)` 的暂停分支，bullet 的窗口消息（WM_SIZE）能被处理，GL viewport
    // 正常；`total == 0` 时循环全速 step 会把消息饿死（画面只占左下角）且很快
    // 撞到步数上限退出（"第一次启动窗口自动关闭"）。
    if joints.is_empty() {
        let q = cfg.execution.default_joint;
        let n = 100usize;
        joints = vec![q; n];
        seg_ranges.push((0, n));
        println!("[场景] 没给轨迹，用原地不动的模拟轨迹（{n} 帧）启动");
        // 模拟 `load_traj` 的耗时：有轨迹时这一段加载让窗口先稳定、把外部
        // `SetWindowPos` 排队的 WM_SIZE/WM_PAINT 处理完再进主循环；无轨迹若
        // 瞬间进循环，viewport 会停在初始尺寸（画面只在左下角）。
        std::thread::sleep(Duration::from_millis(1500));
    }
    Ok((joints, seg_ranges))
}

/// 每个回放点过 FK 得法兰 xyz（mm）——与 `record.pose_mm_deg` 同一口径
/// （记录端就是 `calc_cartesian_for_jaka`，不含工具变换），所以两条线可直接比。
fn plan_xyz_mm(joints: &[[f64; 6]]) -> Vec<[f64; 3]> {
    joints
        .iter()
        .map(|q| {
            calc_cartesian_for_jaka(q)
                .map(|p| [p[0], p[1], p[2]])
                .unwrap_or([f64::NAN; 3])
        })
        .collect()
}

/// 计划线按段换色（`life_time = 0` 是永久，所以只画一次，不能每帧重画）；返回画出的段数。
fn draw_plan_lines(
    client: &mut PhysicsClient,
    xyz: &[[f64; 3]],
    seg_ranges: &[(usize, usize)],
) -> Result<usize> {
    const SEG_COLORS: [[f64; 3]; 6] = [
        [0.90, 0.15, 0.15],
        [0.95, 0.55, 0.10],
        [0.15, 0.45, 0.90],
        [0.15, 0.75, 0.55],
        [0.65, 0.25, 0.80],
        [0.85, 0.20, 0.55],
    ];
    let mut drawn = 0usize;
    for (si, &(start, end)) in seg_ranges.iter().enumerate() {
        let c = SEG_COLORS[si % SEG_COLORS.len()];
        for i in start..end.saturating_sub(1) {
            let (a, b) = (xyz[i], xyz[i + 1]);
            if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
                continue;
            }
            line(
                client,
                &na::Point3::new(a[0] * MM, a[1] * MM, a[2] * MM),
                &na::Point3::new(b[0] * MM, b[1] * MM, b[2] * MM),
                c,
                2.5,
            )?;
            drawn += 1;
        }
    }
    Ok(drawn)
}

/// 实际线：蓝色细线，直接取记录里的末端 xyz；返回画出的段数。
fn draw_record_lines(client: &mut PhysicsClient, xyz: &[[f64; 3]]) -> Result<usize> {
    let mut drawn = 0usize;
    for i in 0..xyz.len().saturating_sub(1) {
        let (a, b) = (xyz[i], xyz[i + 1]);
        if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
            continue;
        }
        line(
            client,
            &na::Point3::new(a[0] * MM, a[1] * MM, a[2] * MM),
            &na::Point3::new(b[0] * MM, b[1] * MM, b[2] * MM),
            [0.10, 0.30, 0.95],
            1.6,
        )?;
        drawn += 1;
    }
    Ok(drawn)
}

/// 计划线 + 实际线 + 同序号偏差。
fn draw_traj_lines(
    client: &mut PhysicsClient,
    joints: &[[f64; 6]],
    seg_ranges: &[(usize, usize)],
    record: Option<&str>,
) -> Result<()> {
    let plan_xyz = plan_xyz_mm(joints);
    let plan_segments = draw_plan_lines(client, &plan_xyz, seg_ranges)?;
    let record_xyz = match record {
        Some(p) => load_record_xyz(p)?,
        None => Vec::new(),
    };
    let real_segments = draw_record_lines(client, &record_xyz)?;
    print_traj_diff(
        &plan_xyz,
        &record_xyz,
        plan_segments,
        real_segments,
        seg_ranges.len(),
    );
    Ok(())
}

/// 两条线同序号比（点数不同时比前 min 个）。回放画面是近似，
/// 数字以这里为准（与 `analysis` 同源同口径）。
fn print_traj_diff(
    plan: &[[f64; 3]],
    real: &[[f64; 3]],
    plan_segments: usize,
    real_segments: usize,
    seg_count: usize,
) {
    if !plan.is_empty() && !real.is_empty() {
        let n = plan.len().min(real.len());
        let (mut mx, mut sum, mut cnt) = (0.0f64, 0.0f64, 0usize);
        for i in 0..n {
            let (a, b) = (plan[i], real[i]);
            if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
                continue;
            }
            let d =
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            mx = mx.max(d);
            sum += d;
            cnt += 1;
        }
        println!(
            "[轨迹线] 计划 {plan_segments} 段（{seg_count} 段换色）、实际 {real_segments} 段、同序号最大偏差 {mx:.2}mm、均值 {:.2}mm（{cnt} 对）",
            if cnt > 0 { sum / cnt as f64 } else { 0.0 }
        );
    } else if plan_segments > 0 || real_segments > 0 {
        println!(
            "[轨迹线] 计划 {plan_segments} 段、实际 {real_segments} 段（缺另一条线，不算偏差）"
        );
    }
}

/// 回放循环的全部可变状态。
///
/// 帧号与时间轴是同一个东西的两种表示（`t_play = frame * SERVO_DT`），任何时候都一起改：
/// 只改帧号不改时间轴，下一轮播放分支会按旧时间轴把帧号拉回去。
struct PlaybackState {
    /// 当前帧（`joints` 下标）
    frame: usize,
    /// 时间轴（秒，1 帧 = `SERVO_DT`）
    t_play: f64,
    /// 倍率
    speed: f64,
    /// 是否在推进时间轴
    playing: bool,
    /// 已设过的帧号：没变就不重设目标（暂停时一帧不动，也就不会每轮重设一次）
    last_seek: usize,
    /// 标题栏状态只在变化时写一次（暂停分支不跑进度打印，否则标题会停在旧值）
    title_playing: Option<bool>,
    /// 已走的物理步数（步数上限按它算）
    steps: usize,
    /// 上次进度打印时的步数
    hud_at: usize,
    /// 还没走完的物理时间（秒）：按墙钟累计，攒够 `STEP_SECS` 才推一步
    acc: f64,
}

impl PlaybackState {
    /// 起点取自 `opt.start`（钳进有效帧范围），时间轴跟着起点走。
    fn new(opt: &ScenePlayback, total: usize) -> Self {
        let frame = opt.start.min(total.saturating_sub(1));
        Self {
            frame,
            // 时间轴必须与起始帧同步：从 0 起的话，播放分支第一轮就把帧号拉回 0
            t_play: frame as f64 * SERVO_DT,
            speed: opt.rate,
            playing: total > 0 && !opt.paused,
            last_seek: usize::MAX,
            title_playing: None,
            steps: 0,
            hud_at: 0,
            acc: 0.0,
        }
    }

    /// 跳帧：帧号钳进 `[0, total-1]`，时间轴同步到该帧。
    fn seek_to(&mut self, target: usize, total: usize) {
        self.frame = target.min(total.saturating_sub(1));
        self.t_play = self.frame as f64 * SERVO_DT;
    }

    /// 当前帧对应的时间（秒）
    fn t(&self) -> f64 {
        self.frame as f64 * SERVO_DT
    }
}

/// 回放开头的一次性提示：帧数/时长、终端命令清单。
fn print_playback_header(opt: &ScenePlayback, total: usize) {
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
}

/// 每轮主循环最多补的物理步数。
///
/// 物理步长 [`STEP_SECS`] 是 1/240s（4.17ms），而循环按 [`SERVO_DT`]（8ms，125Hz）节流，
/// 所以正常节奏下一轮正好补 2 步。卡顿（切窗口、读大文件）之后 `dt` 可能到几十毫秒，
/// 全额补齐会让这一轮更慢、`dt` 更大（雪崩），因此上限 4 步（≈16.7ms）：多出来的时间
/// 直接丢弃——宁可让时间轴跳一点，也不要把窗口拖死。
const MAX_PHYS_STEPS_PER_ROUND: usize = 4;

/// 按墙钟 `dt` 补物理步：攒够一个 [`STEP_SECS`] 才推一步。
///
/// `t_play` 走的是真实时间，物理也必须走同样多的真实时间，否则帧号与机器人位置会越走越偏
/// （原先一轮只推一步 = 物理只有一半速度）。
fn step_physics(physics: &mut RsBullet, state: &mut PlaybackState, dt: f64) -> Result<()> {
    state.acc += dt;
    let mut n = 0usize;
    while state.acc >= STEP_SECS && n < MAX_PHYS_STEPS_PER_ROUND {
        physics.step()?;
        state.acc -= STEP_SECS;
        n += 1;
        state.steps += 1;
    }
    // 积压不再往下一轮带：下一轮只会更慢
    if state.acc > STEP_SECS * MAX_PHYS_STEPS_PER_ROUND as f64 {
        state.acc = STEP_SECS * MAX_PHYS_STEPS_PER_ROUND as f64;
    }
    Ok(())
}

/// 主循环：命令 → 暂停跳帧 → 推进时间轴 → seek → 物理补步 → 工具/HUD → 节流。
fn playback_loop(
    physics: &mut RsBullet,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    joints: &[[f64; 6]],
    total: usize,
    opt: &ScenePlayback,
    hwnd: usize,
    is_gui: bool,
    tool_body: i32,
    mut state: PlaybackState,
    rx: std::sync::mpsc::Receiver<String>,
    limit: usize,
) -> Result<()> {
    // 节流目标 = 一个伺服点：帧号按 `SERVO_DT` 进一帧，循环也按这个间隔跑，两者才同源；
    // 物理（240Hz）由 `step_physics` 按真实 `dt` 补齐。
    let frame_dt = Duration::from_secs_f64(SERVO_DT);
    let mut last = std::time::Instant::now();

    while state.steps < limit {
        // 用**真实经过时间**推进时间轴：每步固定加 `frame_dt` 会随渲染开销累积误差
        // （实测 8s 实际只走 6s 轨迹）。
        let dt = last.elapsed().as_secs_f64();
        last = std::time::Instant::now();
        if abort_requested() {
            print_exit("收到中止", state.steps);
            return Ok(());
        }

        // 终端命令（非阻塞取出）。Bullet 的 GUI 在这台机器上既不上报键盘、也不渲染调试文字，
        // 交互只能走终端。
        if handle_commands(&rx, &mut state, total, &mut last) {
            return Ok(());
        }

        // 暂停时也要能跳帧：`seek`/`next`/`prev` 把 `frame` 改了，但下面的暂停分支
        // 会 `continue`，不在这里重设关节，模型就不会动（拖滑块后"要按播放才到位"就是这个）。
        if total > 0 && !state.playing && state.frame != state.last_seek {
            paused_seek(physics, robot, joints, &mut state, &mut last)?;
        }

        // 暂停：不推进、不重设目标，只睡一觉（画面冻结）。
        // 标题栏在这里也要刷一次——暂停分支不跑进度打印，否则标题会停在进入暂停前那一帧，
        // 让人以为"暂停没生效"。
        if total > 0 && !state.playing {
            show_paused_title(hwnd, &mut state, total);
            last = std::time::Instant::now();
            std::thread::sleep(Duration::from_millis(8));
            continue;
        }

        // 按真实经过时间推进（乘倍率）。8ms 一帧 = 一个伺服点，与轨迹文件口径一致。
        let exit_after_step = advance_playhead(&mut state, dt, total, opt);

        // 帧号变了才重设关节：暂停时完全不碰物理状态，才不会"原地抖"
        if total > 0 && state.frame != state.last_seek {
            seek(
                &mut physics.client,
                robot.body_id,
                &robot.joint_indices,
                &joints[state.frame],
            )?;
            state.last_seek = state.frame;
        }

        // 物理按墙钟补步：与上面推进的时间轴同源
        if let Err(err) = step_physics(physics, &mut state, dt) {
            print_exit(&format!("仿真结束（{err}）"), state.steps);
            return Ok(());
        }
        // 无轨迹（total == 0）时没有暂停分支的 sleep，循环全速 step 会把窗口消息
        // （WM_SIZE）饿死 → bullet 的 GL viewport 停在初始尺寸，画面只占左下角。
        // 每轮让一下 CPU，bullet 的窗口消息才有机会被处理。
        if total == 0 {
            std::thread::sleep(Duration::from_millis(8));
        }

        // 工具圆柱只做视觉：按 `TOOL_FOLLOW_EVERY` 贴法兰（1 = 每步都贴）
        follow_tool_step(&mut physics.client, robot, tool_body, state.steps);

        // 每半秒报一次进度：逐帧打印会把渲染拖垮。带法兰坐标，用来确认模型真的在动
        // （机器人设成 kinematic 之后，要靠 FK 结果验证关节目标仍然生效）。
        if total > 0 && state.steps - state.hud_at >= 120 {
            report_progress(&mut physics.client, robot, hwnd, total, &mut state);
        }

        // 末帧：上面的 seek 与物理步已经把它交给引擎，再按帧间隔歇一拍让渲染器画出来，
        // 然后才退出——否则"播完退出"永远少走最后一帧。
        if exit_after_step {
            throttle(is_gui, &last, frame_dt);
            println!("[回放] 播完退出（5 仿真预览口径）");
            return Ok(());
        }

        // 只做节流；`last` 留给下一轮开头算真实 dt（这里重置会把 sleep 时间丢掉）
        throttle(is_gui, &last, frame_dt);
    }
    print_exit("到达步数上限", state.steps);
    Ok(())
}

/// 取一批终端命令并执行；返回 `true` 表示这次要退出回放。
///
/// 命令：
///   pause / p     暂停
///   play  / g     继续
///   next  [n]     前进 n 帧（默认 1）
///   prev  [n]     后退 n 帧
///   seek  <帧>    跳到第 N 帧（0 起）
///   rate  <倍率>  0.05~4.0
///   quit  / q     退出
fn handle_commands(
    rx: &std::sync::mpsc::Receiver<String>,
    state: &mut PlaybackState,
    total: usize,
    last: &mut std::time::Instant,
) -> bool {
    let mut quit = false;
    while let Ok(cmd) = rx.try_recv() {
        let mut it = cmd.split_whitespace();
        let op = it.next().unwrap_or("");
        let arg_num = || it.clone().next().and_then(|v| v.parse::<usize>().ok());
        match op {
            "pause" | "p" => {
                state.playing = false;
                println!("[控制] 暂停 @ 帧 {}", state.frame);
            }
            "play" | "g" => {
                state.playing = total > 0;
                *last = std::time::Instant::now();
                println!("[控制] 继续播放 @ 帧 {}", state.frame);
            }
            "next" | "n" => {
                let n = arg_num().unwrap_or(1).max(1);
                state.playing = false;
                let target = state.frame + n;
                state.seek_to(target, total);
                state.last_seek = usize::MAX;
                println!("[控制] 前进 {n} 帧 → {}（t={:.2}s）", state.frame, state.t());
            }
            "prev" | "b" => {
                let n = arg_num().unwrap_or(1).max(1);
                state.playing = false;
                let target = state.frame.saturating_sub(n);
                state.seek_to(target, total);
                state.last_seek = usize::MAX;
                println!("[控制] 后退 {n} 帧 → {}（t={:.2}s）", state.frame, state.t());
            }
            "seek" => {
                if let Some(n) = arg_num() {
                    state.playing = false;
                    state.seek_to(n, total);
                    state.last_seek = usize::MAX;
                    println!("[控制] 跳到帧 {}（t={:.2}s）", state.frame, state.t());
                }
            }
            "rate" => {
                if let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()) {
                    state.speed = v.clamp(0.05, 4.0);
                    println!("[控制] 倍率 {}", state.speed);
                }
            }
            "quit" | "q" => {
                println!("[控制] 退出");
                quit = true;
            }
            other => println!("[控制] 未知命令：{other}"),
        }
    }
    quit
}

/// 暂停跳帧：把目标帧**硬设**到关节上（[`seek_instant`]，没有电机滞后），并报一次法兰位置。
fn paused_seek(
    physics: &mut RsBullet,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    joints: &[[f64; 6]],
    state: &mut PlaybackState,
    last: &mut std::time::Instant,
) -> Result<()> {
    seek_instant(
        &mut physics.client,
        robot.body_id,
        &robot.joint_indices,
        &joints[state.frame],
    )?;
    state.last_seek = state.frame;
    *last = std::time::Instant::now();
    // 暂停分支不跑主 step，但位姿变了必须推进一步，渲染器才会重画。
    let _ = physics.step();
    if let Ok(ls) = physics.client.get_link_state(
        robot.body_id,
        robot.end_effector_link,
        true,
        false,
    ) {
        let p = ls.world_link_frame.translation;
        println!(
            "[控制] 帧 {} 法兰 ({:.1}, {:.1}, {:.1})mm",
            state.frame,
            p.x * 1000.0,
            p.y * 1000.0,
            p.z * 1000.0
        );
    }
    Ok(())
}

/// 暂停时的标题栏（帧号/百分比/时间/倍率 + "暂停"），只在状态变化时写一次。
fn show_paused_title(hwnd: usize, state: &mut PlaybackState, total: usize) {
    if state.title_playing == Some(false) {
        return;
    }
    set_window_title(
        hwnd,
        &format!(
            "仿真预览  {}/{total}  {:.1}%  {:.2}s  x{}  暂停",
            state.frame,
            100.0 * state.frame as f64 / total as f64,
            state.t(),
            state.speed
        ),
    );
    state.title_playing = Some(false);
}

/// 推进时间轴；返回 `true` 表示"已到末帧且配置为播完退出"。
///
/// 末帧不能就地 `return`：`frame` 还没交给调用方的 seek，最后一帧就没被渲染/记录。
/// 所以这里只立标志，由调用方在 seek 与物理步之后退出。
fn advance_playhead(
    state: &mut PlaybackState,
    dt: f64,
    total: usize,
    opt: &ScenePlayback,
) -> bool {
    if !state.playing || total == 0 {
        return false;
    }
    state.t_play += dt * state.speed;
    let f = (state.t_play / SERVO_DT) as usize;
    if f + 1 < total {
        state.frame = f;
        return false;
    }
    if opt.looping {
        // 循环回放：回到开头继续
        state.frame = 0;
        state.t_play = 0.0;
        state.last_seek = usize::MAX;
        return false;
    }
    state.frame = total - 1;
    state.playing = false;
    println!("[回放] 到底了（{total} 帧）；`prev` 可回退，`seek 0` 回开头");
    opt.exit_at_end
}

/// 工具圆柱只做视觉：按 [`TOOL_FOLLOW_EVERY`] 贴法兰。
fn follow_tool_step(
    client: &mut PhysicsClient,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    tool_body: i32,
    steps: usize,
) {
    if steps % TOOL_FOLLOW_EVERY == 0 {
        follow_tool(client, robot, tool_body, &na::Isometry3::identity());
    }
}

/// 进度回显：终端一行 + 窗口标题栏（调试文字画不出来，标题栏是唯一能看见的回显）。
fn report_progress(
    client: &mut PhysicsClient,
    robot: &rsbullet::RsBulletRobot<SimJakaA5>,
    hwnd: usize,
    total: usize,
    state: &mut PlaybackState,
) {
    state.hud_at = state.steps;
    let flange = client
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
    let playing = if state.playing { "播放" } else { "暂停" };
    println!(
        "[回放] {:.1}%  帧 {}/{}  t={:.2}s  法兰 {}  {}",
        100.0 * state.frame as f64 / total as f64,
        state.frame,
        total,
        state.t(),
        flange,
        playing
    );
    set_window_title(
        hwnd,
        &format!(
            "仿真预览  {}/{total}  {:.1}%  {:.2}s  x{}  {}",
            state.frame,
            100.0 * state.frame as f64 / total as f64,
            state.t(),
            state.speed,
            playing
        ),
    );
    state.title_playing = Some(state.playing);
}

/// GUI 节流：把这一轮压到 `frame_dt`；`last` 不重置（下一轮开头要用它算真实 `dt`）。
fn throttle(is_gui: bool, last: &std::time::Instant, frame_dt: Duration) {
    if !is_gui {
        return;
    }
    let spent = last.elapsed();
    if spent < frame_dt {
        std::thread::sleep(frame_dt - spent);
    }
}

/// 退出时的统计行：中止 / 引擎报错 / 步数上限三条路径共用一句。
fn print_exit(reason: &str, steps: usize) {
    println!("[场景] {reason}，跑了 {steps} 步");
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

/// 从 `record_*.json` 取末端 xyz（mm）。
///
/// 记录端的 `pose_mm_deg` 就是 `calc_cartesian_for_jaka` 的结果（法兰，不含工具），
/// 与计划线同一口径，所以两条线可以直接相减。
fn load_record_xyz(path: &str) -> Result<Vec<[f64; 3]>> {
    let v = read_record(path)?;
    let pts = v
        .get("points")
        .and_then(|p| p.as_array())
        .context("记录文件缺 points")?;
    Ok(pts
        .iter()
        .filter_map(|p| {
            let a = p.get("pose_mm_deg")?.as_array()?;
            Some([
                a.first()?.as_f64()?,
                a.get(1)?.as_f64()?,
                a.get(2)?.as_f64()?,
            ])
        })
        .collect())
}

/// 从 `record_*.json` 取关节角（rad）：只给记录时也按实际运动回放。
fn load_record_joints(path: &str) -> Result<Vec<[f64; 6]>> {
    let v = read_record(path)?;
    let pts = v
        .get("points")
        .and_then(|p| p.as_array())
        .context("记录文件缺 points")?;
    let mut out = Vec::with_capacity(pts.len());
    for p in pts {
        let Some(a) = p.get("joint_rad").and_then(|x| x.as_array()) else {
            continue;
        };
        let mut q = [0.0f64; 6];
        let mut ok = true;
        for (k, slot) in q.iter_mut().enumerate() {
            match a.get(k).and_then(|x| x.as_f64()) {
                Some(v) => *slot = v,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out.push(q);
        }
    }
    Ok(out)
}

fn read_record(path: &str) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("读记录失败：{path}"))?;
    serde_json::from_str(&text).with_context(|| format!("解析记录失败：{path}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 口径验证：记录里的 `joint_rad` 过 FK，应与同一份记录的 `pose_mm_deg` 重合
    /// （记录端本来就是这么算的）。这条不成立，计划线与实际线就没法比。
    #[test]
    #[ignore = "需要 realtime_record 下有真实记录"]
    fn fk_matches_recorded_pose() {
        let p = "realtime_record/record_261203203317_plan_3.json";
        if !std::path::Path::new(p).exists() {
            println!("没有样本记录，跳过");
            return;
        }
        // 记录里的关节角（测试内联解析；生产不再有"只给记录回放"的入口）
        let v = read_record(p).unwrap();
        let joints: Vec<[f64; 6]> = v
            .get("points")
            .and_then(|x| x.as_array())
            .unwrap()
            .iter()
            .filter_map(|pt| {
                let a = pt.get("joint_rad")?.as_array()?;
                let mut q = [0.0f64; 6];
                for (k, slot) in q.iter_mut().enumerate() {
                    *slot = a.get(k)?.as_f64()?;
                }
                Some(q)
            })
            .collect();
        let xyz = load_record_xyz(p).unwrap();
        let mut mx = 0.0f64;
        let mut n = 0usize;
        for (q, x) in joints.iter().zip(xyz.iter()).take(300) {
            let fk = calc_cartesian_for_jaka(q).unwrap();
            let d = ((fk[0] - x[0]).powi(2) + (fk[1] - x[1]).powi(2) + (fk[2] - x[2]).powi(2))
                .sqrt();
            mx = mx.max(d);
            n += 1;
        }
        println!("前 {n} 点：FK vs 记录 pose 最大差 {mx:.4} mm");
        assert!(mx < 1.0, "FK 口径与记录不一致：{mx} mm");
    }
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

/// 暂停跳帧专用：把 6 个关节**硬设**到目标。
///
/// 播放时用 [`seek`]（位置电机）是为了平滑；但暂停时每帧只 step 一次，电机要几十毫秒
/// 才追上，表现就是"拖滑块后模型不动，点播放才到位"。硬设没有滞后，代价是不能每帧做
/// （会抖），而暂停跳帧本来就只做一次。
fn seek_instant(
    client: &mut PhysicsClient,
    body_id: i32,
    joint_indices: &[i32],
    q: &[f64; 6],
) -> Result<()> {
    for (k, &ji) in joint_indices[0..6].iter().enumerate() {
        client.reset_joint_state(body_id, ji, q[k], Some(0.0))?;
    }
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
fn maximize_own_window(maximize: bool) -> usize {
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
                    if maximize {
                        ShowWindow(hwnd, SW_MAXIMIZE);
                        println!("[场景] 窗口已最大化（DPI 感知已开启）");
                    }
                    return hwnd;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            eprintln!("[场景] 没找到本进程的窗口，跳过最大化");
        }
    }
    0
}
