//! 分析流水线编排。
//!
//! 顺序固定（每一步的产物都是下一步的输入）：
//! 1. `load_series`：读文件、判类型（实机记录 / 轨迹文件）、抽出 t / q / q_cmd；
//! 2. `check_timestamps`：时间戳必须单调；
//! 3. `report_sampling_quality`：采样体检，给出记录自身的中位间隔；
//! 4. `preprocess`：去重 → 重采样 → 平滑 → 一/二/三阶差分；
//! 5. `print_*` 指标：关节空间、跟踪误差、法兰与工具两套笛卡尔指标；
//! 6. 出图：法兰主图、工具空间 12 幅、3D 轨迹图。
//!
//! 重采样步长口径：`analysis.resample_step > 0` 用配置值；**`= 0` 表示自动**，
//! 取记录的中位采样间隔并夹到 [8, 40] ms，让分析网格 ≈ 实际采样间隔。
//!
//! 一次 FK 同时得到法兰与工具两套笛卡尔量，终端打印**两套指标**，出**三份图**：
//! 1. `*.<ext>`：法兰空间主图（关节 + 法兰笛卡尔）；
//! 2. `*_3d.<ext>`：**工具轨迹 + 理论轨迹**叠加（工具 0 时退化为法兰轨迹）；
//! 3. `*_tool.<ext>`：工具空间 12 幅图（合成 4 幅 + 平动 4 幅 + 转动 4 幅，面板规格与法兰主图一致）。

use std::fs::File;
use std::io::{BufReader, Write as _};

use anyhow::Context;
use nalgebra as na;
// `JOINT_VEL_BOUND`/`JOINT_ACC_BOUND` 是 `Joints` trait 的关联常量，必须显式引入。
use robot_behavior::Joints;

use crate::config::config;

use super::cartesian::{compute_cartesian_pair, CartesianKinematics, FkSolver};
use super::filters::{
    central_difference, dedupe, resample_uniform, savgol_derivative, savgol_first_second,
    smooth_reflect, SgSpec,
};
use super::io::load_reference_positions;
use super::metrics::print_cartesian_metrics;
use super::plot2d::draw_all_plots;
use super::types::{ArcProfile, Diagnostics, PlanSummary, RecordFile, SegmentSpan, TrajFileForAnalysis};
// 工具编号由输入文件携带（规划端写入），分析端不读 config
use crate::tool;

/// 一次分析的输入参数（由 example 解析命令行后传入）。
pub struct AnalysisInput {
    /// 待分析的记录文件或轨迹文件路径（按内容自动判类型，不按扩展名）
    pub file_path: String,
    /// 参考（理论）轨迹路径，只用于 3D 图的虚线叠加
    pub ref_arg: Option<String>,
    /// 显式输出名；`None` 时按输入记录名生成，并放到输入同目录
    pub explicit_out: Option<String>,
}

/// 载入后的原始序列（尚未去重/重采样）。
struct LoadedSeries {
    t: Vec<f64>,
    raw: Vec<[f64; 6]>,
    cmd: Vec<Option<[f64; 6]>>,
    has_cmd: bool,
    expected_dt: f64,
    servo_open_loop: bool,
    // 输入文件带工具编号（记录文件头 / 轨迹文件字段），缺失为 0
    tool_id: u8,
    /// 规划段时序（仅轨迹文件有；实机记录为空）
    segments: Vec<SegmentSpan>,
}

/// 预处理结果（去重 → 重采样 → 平滑 → 一/二/三阶差分）。
struct Preprocessed {
    grid_t: Vec<f64>,
    /// 重采样后**未平滑**的关节角（图上画它的细线，用来还原实际记录到的运动）。
    q_grid: Vec<[f64; 6]>,
    q_smooth: Vec<[f64; 6]>,
    vel: Vec<[f64; 6]>,
    acc: Vec<[f64; 6]>,
    jerk: Vec<[f64; 6]>,
    raw_max_step: f64,
    // SG 求导参数（笛卡尔通道复用同一套）
    sg: SgSpec,
}

/// 执行一次完整分析。任何一步失败都直接返回错误（与拆分前的 `?` 行为一致）。
/// 返回值是**建议退出码**：0 = 正常，2 = 有超限（供 CI / 批处理判定）。
///
/// 本函数不调用 `std::process::exit`：那会跳过所有析构（BufWriter、绘图缓冲区都没机会flush）。
/// 是否 `exit` 由 `app/analysis.rs` 按返回码决定。
pub fn run(input: AnalysisInput) -> anyhow::Result<i32> {
    let cfg = config();
    let window = cfg.analysis.smooth_window;
    let drop_edges = cfg.analysis.drop_edges;

    let loaded = load_series(&input)?;
    check_timestamps(&loaded.t)?;
    let record_dt = report_sampling_quality(&loaded);
    // `analysis.resample_step = 0` 表示**自动**：取记录的中位采样间隔
    // （夹到 [8, 40] ms），让"分析网格 ≈ 实际采样间隔"。
    //
    // 范围依据：记录端 UDP/推送分支按 8 ms 落盘时中位间隔就是 8 ms；TCP 降级 + 调度抖动时
    // 实测可到 40 ms 级。夹在这个区间里既能覆盖两端，又不会把异常值（如段间心跳 1 s）带进来。
    //
    // 依据（2026-11-11，同一份 24.8 ms 记录，段 4 J1 对理论速度）：
    //   8 ms 网格（3 倍过采样）→ 速度 RMS 6%、峰虚高 116%；
    //   20~24 ms 网格（≈采样间隔）→ RMS 2~3%、峰 102~103%。
    let resample_step = if cfg.analysis.resample_step > 0.0 {
        cfg.analysis.resample_step
    } else {
        record_dt.clamp(0.008, 0.040)
    };
    println!(
        "重采样步长: {:.3}s（{}）｜记录中位间隔 {:.1}ms",
        resample_step,
        if cfg.analysis.resample_step > 0.0 {
            "配置指定"
        } else {
            "自动 = 记录中位间隔"
        },
        record_dt * 1000.0
    );

    let prep = preprocess(&loaded, record_dt, resample_step, window)?;
    let n = prep.grid_t.len();

    // 工具编号来自输入文件（规划 → 执行记录 → 分析），读不到按 0；
    // 未知编号只告警并按 0 处理（旧文件/新编号不应让分析直接失败）。
    let tool = tool::resolve_tool(loaded.tool_id);
    let tool_used = !tool.is_identity();
    if tool_used {
        println!("工具坐标系: {}（{}）", tool.id, tool.name);
    } else {
        println!("工具坐标系: 0（不加载工具）→ 工具空间与法兰空间一致");
    }

    // 笛卡尔空间分析：对**平滑后的关节序列**逐点 FK，
    // 再对位置做向量中心差分、对姿态做"四元数中心差分 → 角速度 → 再线性差分"。
    // 一次 FK 同时算法兰与工具两套（避免重复求解）。
    print!("正在进行笛卡尔空间 FK（{} 点）...", prep.q_smooth.len());
    let _ = std::io::stdout().flush();
    // 一趟分析只建一套 FK 求解器（每建一个都是一整套 Bullet 世界）：笛卡尔量、
    // 运动学诊断、参考轨迹逐点 FK 都复用它。
    let mut fk = FkSolver::new().context("初始化 FK 求解器失败（URDF 未找到？）")?;
    let (cart, cart_tool) =
        compute_cartesian_pair(&prep.q_smooth, resample_step, tool_used.then_some(&tool), prep.sg, &mut fk)?;
    println!("完成");
    // 关节空间 + 笛卡尔空间弧长剖面（时间规划发生在关节弧长这一维上；笛卡尔弧长做对照）
    let arc = build_arc_profile(&prep, &cart, resample_step);
    // 运动学诊断（数值雅可比奇异度 / 限位利用率 / 跟踪误差），供第 7 列
    let diag = build_diagnostics(&loaded, &prep, resample_step, &mut fk)?;

    // 参考（理论）轨迹：只取位置（mm），供 3D 图叠加对比。
    // 加载时同步变换到当前工具空间，否则两条线差一个工具偏移。
    //
    // 路径**已由入口层（`app/analysis.rs`）解析成完整路径**（裸文件名 → 规划输出目录、
    // 含分隔符/绝对路径 → 原样），这里不再自己拼目录：硬编码本机源码树会让换机器时
    // 静默取不到，更糟的是取到同名的另一个文件（图上出现一条"看起来合理"的参考线）。
    let ref_positions: Option<Vec<[f64; 3]>> = match input.ref_arg.as_deref() {
        Some(path) => {
            println!("正在加载参考轨迹位置（{path}）...");
            match load_reference_positions(path, tool_used.then_some(&tool), &mut fk) {
                Ok(pos) => Some(pos),
                Err(e) => {
                    eprintln!("[警告] 参考轨迹加载失败，跳过 3D 叠加：{e:#}");
                    None
                }
            }
        }
        None => None,
    };

    // 丢弃两端（中心差分 + 边界效应）
    let trim = drop_edges.min(n / 4);
    let range = trim..n - trim;

    let (violations, max_v_ratio) = print_joint_metrics(
        &prep.vel,
        &prep.acc,
        &prep.jerk,
        &range,
        record_dt,
        prep.raw_max_step,
    );
    print_tracking_error(&loaded);

    let output_name = resolve_output_name(&input);
    // 笛卡尔指标（在出图之前打印，终端可直接读数），先法兰空间、再工具空间
    print_cartesian_metrics(&cart, &range, "末端法兰");
    let tool_label = if tool_used {
        format!("工具 TCP：{}", tool.name)
    } else {
        "工具 TCP（0 = 不加载，与法兰一致）".to_string()
    };
    if let Some(t) = &cart_tool {
        print_cartesian_metrics(t, &range, &tool_label);
    }

    // 法兰空间与工具空间并排画在同一张 5 列图里（省掉以前"主图 + 工具图"两份）
    let cart_3d = cart_tool.as_ref().unwrap_or(&cart);
    let tool_plot_label = if tool_used {
        format!("工具 TCP {}", tool.id)
    } else {
        "工具 TCP（0 不加载）".to_string()
    };
    // 全图合并 / 按列拆开（`analysis.fuse_all`）；合成时 3D 四视图占最左一列
    let fuse_all = crate::config::config().analysis.fuse_all;
    // 3D 子图只有 3000~4000px 宽/块，caption 必须是短句（长句会被裁掉）
    let caption = if tool_used {
        "工具轨迹（橙青交替=分段 品红虚=理论）"
    } else {
        "末端轨迹（橙青交替=分段 品红虚=理论）"
    };
    draw_all_plots(
        &prep.grid_t[range.clone()],
        &prep.q_smooth[range.clone()],
        // 关节角面板的灰色底图：未平滑的原始记录
        &prep.q_grid[range.clone()],
        &prep.vel[range.clone()],
        &prep.acc[range.clone()],
        &prep.jerk[range.clone()],
        &arc,
        cart_3d,
        &diag,
        &loaded.segments,
        ref_positions.as_deref(),
        caption,
        &range,
        &tool_plot_label,
        fuse_all,
        &output_name,
    )?;
    if fuse_all {
        println!("总图 7 列 × 4 行（3D + 弧长/关节/合成/平动/转动/诊断）: {output_name}");
    } else {
        println!("分列 7 张图（`<前缀>_1_3d` ~ `<前缀>_7_diag`），前缀: {output_name}");
    }
    println!(
        "    图例：列 1 3D=橙/青交替粗线（按规划段换色）+ 品红虚线（理论，仅位置）+ 细短轴（姿态方向 10mm）"
    );
    println!(
        "    列 7 诊断：可操作度(m^3)/条件数（数值雅可比，位置 m/rad、姿态 rad/rad 的 SI 约定）、关节速度利用率（1.0=上限）、跟踪误差（轨迹文件无指令→恒 0）"
    );

    // 越限时用非零退出码，方便批处理/CI 判定"这一趟合不合格"
    // （只有速度进判据；加速度见 `print_joint_metrics` 里的趋势提示）
    if violations > 0 || max_v_ratio > 1.0 {
        println!(
            "！！！有 {} 个关节的速度超出驱动侧限位，本次分析判定为不合格",
            violations
        );
        return Ok(2);
    }
    Ok(0)
}

/// 读文件 → 判类型（实机记录 / 轨迹文件）→ 抽出 t/q/q_cmd。
fn load_series(input: &AnalysisInput) -> anyhow::Result<LoadedSeries> {
    let mut expected_dt = config().analysis.dt;
    let file_path = input.file_path.as_str();

    println!("加载输入文件: {}", file_path);
    let file = File::open(file_path).context("找不到输入文件")?;
    let value: serde_json::Value = serde_json::from_reader(BufReader::new(file)).map_err(|e| {
        anyhow::anyhow!(
            "解析输入文件失败（{:?}）：本程序只接受 schema 2（实机记录）或 schema 3（轨迹文件）两种 JSON；\
             旧数组格式请用上一版程序分析",
            e
        )
    })?;

    // 自动识别两种输入：
    // 1) 实机记录 `{"schema":2,"points":[{t,joint_rad,joint_cmd_rad}]}` —— 有实际位置、可算跟踪误差；
    // 2) 轨迹文件 `{"schema":3,"dt":..,"segments":[..]}` —— 只有指令位置，
    //    没有"实际 vs 指令"之分，跟踪误差跳过，但速度/加速度/jerk 与几何检查照样适用。
    // 判据同时认新键 `joint_cmd_rad` 与旧键 `q_cmd`，只是为了让旧记录能被**识别**为实机记录；
    // 结构体本身只认新键名，旧记录解析时会明确报缺字段（要分析就重新跑一次实机）。
    let is_record = value
        .get("points")
        .and_then(|p| p.as_array())
        .and_then(|arr| arr.first())
        .map(|first| {
            first.get("joint_cmd_rad").is_some() || first.get("q_cmd").is_some()
        })
        .unwrap_or(false);
    // 在 `value` 被 `from_value` 消耗之前取出"方案 3 开环"标记
    let servo_open_loop = value
        .get("servo_open_loop")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let mut t_vec: Vec<f64> = Vec::new();
    let mut raw_traj: Vec<[f64; 6]> = Vec::new();
    let mut cmd_traj: Vec<Option<[f64; 6]>> = Vec::new();
    let mut has_cmd = false;
    // 输入文件里的工具编号（记录/轨迹都可能有，缺失为 0）
    let tool_id: u8;
    // 文件里自带位姿的样本数（记录/轨迹都可能带，仅作信息提示）
    let mut pose_in_file = 0usize;
    // 规划段时序与时间规划摘要（只有轨迹文件有）
    let mut segments: Vec<SegmentSpan> = Vec::new();
    let mut plan: Option<PlanSummary> = None;

    if is_record {
        let record: RecordFile = serde_json::from_value(value).map_err(|e| {
            anyhow::anyhow!(
                "解析实机记录失败（{:?}）：需要 {{\"schema\":2,\"points\":[{{t,joint_rad,joint_cmd_rad}}]}}\
                 （旧键名 q/q_cmd 的记录不再支持，请重录）",
                e
            )
        })?;
        if record.schema != 2 {
            anyhow::bail!("不支持的记录 schema={}（本程序只接受 2）", record.schema);
        }
        tool_id = record.tool_id;
        for rp in record.points {
            // 统计带位姿的样本数（执行端会写入 pose_mm_deg）
            if rp.pose_mm_deg.is_some() {
                pose_in_file += 1;
            }
            t_vec.push(rp.t);
            raw_traj.push(rp.joint_rad);
            cmd_traj.push(Some(rp.joint_cmd_rad));
        }
        has_cmd = true;
        println!("输入类型: 实机记录（含 joint_cmd_rad，可算跟踪误差）");
    } else {
        let traj: TrajFileForAnalysis = serde_json::from_value(value).map_err(|e| {
            anyhow::anyhow!(
                "既不是实机记录（缺 joint_cmd_rad / q_cmd），也不是轨迹文件（缺 q/t）：{:?}；\
                 旧数组格式已不再支持，请用新版 traj_planning 重新生成轨迹",
                e
            )
        })?;
        if traj.schema != 3 {
            anyhow::bail!("不支持的轨迹 schema={}（本程序只接受 3）", traj.schema);
        }
        if traj.dt > 0.0 {
            expected_dt = traj.dt;
        }
        // 轨迹文件自带工具编号（规划端写入）
        tool_id = traj.tool_id;
        // schema 3 是段数组：各段按顺序拼接，
        // 段间用 `wait` 在时间轴上留空（机器人确实静止，不是丢采样）。
        let mut offset = 0.0_f64;
        let mut move_s = 0.0_f64;
        let mut wait_s = 0.0_f64;
        for seg in &traj.segments {
            println!(
                "  段 {}：{} 个伺服点，时长 {:.3}s，wait {:.2}s",
                seg.num,
                seg.points.len(),
                seg.duration,
                seg.wait
            );
            for (i, p) in seg.points.iter().enumerate() {
                // 没有 `t` 时按 dt 均匀网格补齐，保证后续差分可算
                t_vec.push(offset + p.t.unwrap_or(i as f64 * expected_dt));
                raw_traj.push(p.q);
                cmd_traj.push(None);
            }
            // 段时序：运动区间 + 紧随其后的 wait（wait=0 时没有等待区间）
            let start = offset;
            let end = offset + seg.duration;
            segments.push(SegmentSpan {
                num: seg.num,
                move_span: (start, end),
                wait_span: (seg.wait > 0.0).then_some((end, end + seg.wait)),
            });
            move_s += seg.duration;
            wait_s += seg.wait;
            offset += seg.duration + seg.wait;
            pose_in_file += seg.keys.iter().filter(|k| k.pose_mm_deg.is_some()).count();
        }
        plan = Some(PlanSummary {
            segments: traj.segments.len(),
            move_s,
            wait_s,
            scale: traj.scale,
            planned_duration: traj.planned_duration,
        });
        println!(
            "输入类型: 轨迹文件（无实际位置，跟踪误差跳过；标称 dt={:.1}ms）",
            expected_dt * 1000.0
        );
    }

    let n_raw = raw_traj.len();
    if n_raw < 3 {
        anyhow::bail!("数据点太少，无法微分计算");
    }
    println!(
        "已加载 {} 个采样点，时间跨度 {:.3} 秒",
        n_raw,
        t_vec[n_raw - 1] - t_vec[0]
    );
    // 位姿来源说明：分析里的位姿是"q 经 FK 重算"，
    // 因为去重/重采样/平滑之后只有关节序列，重算才能与关节曲线逐点对齐。
    println!(
        "位姿来源: 由关节角记录经 FK 重算（文件内自带位姿的样本 {} 个，仅作对照）",
        pose_in_file
    );
    // 工具编号来源说明（分析端后续据此选工具变换）
    if tool_id == 0 {
        println!("工具编号: 0（文件未提供或明确为 0 → 不加载工具）");
    } else {
        println!("工具编号: {}（来自输入文件）", tool_id);
    }

    // 时间规划摘要：只有轨迹文件有段结构；实机记录不保存这些字段（图上只能靠停顿反推）
    match &plan {
        Some(p) if !segments.is_empty() => {
            let total = p.move_s + p.wait_s;
            let wait_pct = if total > 0.0 {
                p.wait_s / total * 100.0
            } else {
                0.0
            };
            let scale = p
                .scale
                .map(|s| format!("，scale={s}"))
                .unwrap_or_default();
            let planned = p
                .planned_duration
                .map(|d| format!("；文件头 planned_duration={:.2}s", d))
                .unwrap_or_default();
            println!(
                "时间规划: {} 段，运动 {:.2}s + wait {:.2}s = {:.2}s（wait 占 {:.1}%）{}{}",
                p.segments, p.move_s, p.wait_s, total, wait_pct, scale, planned
            );
        }
        _ => println!("时间规划: 无（实机记录不保存段结构，速度图上的停顿只能反推）"),
    }

    Ok(LoadedSeries {
        t: t_vec,
        raw: raw_traj,
        cmd: cmd_traj,
        has_cmd,
        expected_dt,
        servo_open_loop,
        tool_id,
        segments,
    })
}

/// 数据体检：时间戳必须单调；否则差分没有意义。
fn check_timestamps(t_vec: &[f64]) -> anyhow::Result<()> {
    for i in 1..t_vec.len() {
        if t_vec[i] <= t_vec[i - 1] {
            anyhow::bail!(
                "时间戳在第 {} 个点不再单调递增（{:.6} -> {:.6}），记录文件可能损坏",
                i,
                t_vec[i - 1],
                t_vec[i]
            );
        }
    }
    Ok(())
}

/// 统计并打印采样质量（丢包/抖动），返回用于去重与判定的中位间隔。
fn report_sampling_quality(loaded: &LoadedSeries) -> f64 {
    let t_vec = &loaded.t;
    let expected_dt = loaded.expected_dt;
    let n_raw = t_vec.len();
    let mut dts: Vec<f64> = (1..n_raw).map(|i| t_vec[i] - t_vec[i - 1]).collect();
    dts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = dts[dts.len() / 2];
    let p95 = dts[(dts.len() * 95 / 100).min(dts.len() - 1)];
    // 丢拍判定改用记录自身的中位 dt，
    // 而不是 config 里的标称 dt，用 8ms 当基准会把 100% 的帧都判成"丢拍"
    let record_dt = if median > 1e-9 { median } else { expected_dt };
    if (record_dt - expected_dt).abs() > expected_dt * 0.2 {
        println!(
            "[采样警告] 记录中位间隔 {:.1}ms 与 config.analysis.dt {:.1}ms 相差超过 20%：\
             丢拍判定已改用记录自身的间隔（说明实际采样周期与配置不一致）",
            record_dt * 1000.0,
            expected_dt * 1000.0
        );
    }
    let dropped = dts.iter().filter(|d| **d > record_dt * 1.5).count();
    println!(
        "采样质量: 中位 {:.2}ms, p95 {:.2}ms, 最大 {:.2}ms, 超过 1.5× 中位间隔的帧 {} ({:.1}%)",
        median * 1000.0,
        p95 * 1000.0,
        dts.last().copied().unwrap_or(0.0) * 1000.0,
        dropped,
        100.0 * dropped as f64 / dts.len() as f64
    );
    if loaded.servo_open_loop {
        println!("[提示] 该记录来自方案 3 开环执行：中间没有采样，速度/加速度仅代表首尾两点");
    }
    record_dt
}

/// 去重 → 重采样 → 平滑 → 一/二/三阶差分。
fn preprocess(
    loaded: &LoadedSeries,
    record_dt: f64,
    resample_step: f64,
    window: usize,
) -> anyhow::Result<Preprocessed> {
    let t_vec = &loaded.t;
    let raw_traj = &loaded.raw;
    let n_raw = raw_traj.len();

    // 去重
    // 去重阈值用记录自身的中位间隔。
    // 记录端**每包都落**（一个推送包一帧），正常情况下 `dedupe` 不会删点；
    // 它保留是为了吃掉同一时刻的重复帧（TCP 降级/补帧路径可能落出过密样本）。
    // 下面的 `resample_uniform` 本来就是为不等间隔设计的，插值到 analysis.resample_step 网格后再做差分。
    let keep = dedupe(t_vec, record_dt * 0.5);
    let n_dedup = keep.len();
    let t_dedup: Vec<f64> = keep.iter().map(|i| t_vec[*i]).collect();
    let q_dedup: Vec<[f64; 6]> = keep.iter().map(|i| raw_traj[*i]).collect();
    if n_dedup < n_raw {
        println!(
            "去除重复/过密帧 {} 个（dt < {:.1}ms）",
            n_raw - n_dedup,
            record_dt * 0.5 * 1000.0
        );
    }
    // 去重比例告警，超过 30% 就显式告警，避免把"采样问题"误读成"机器人跑得稳"。
    let removed = n_raw - n_dedup;
    if n_raw > 0 && removed as f64 / n_raw as f64 > 0.3 {
        println!(
            "[采样警告] 去重比例 {:.1}%（{} / {} 帧）：中位间隔 {:.1}ms 可能偏大或抖动严重，\
             速度/加速度指标会被低估，判读结论前请先确认采样质量",
            100.0 * removed as f64 / n_raw as f64,
            removed,
            n_raw,
            record_dt * 1000.0
        );
    }
    // 原始采样上的最大单步增量
    let mut raw_max_step = 0.0_f64;
    for i in 1..n_dedup {
        for j in 0..6 {
            raw_max_step = raw_max_step.max((q_dedup[i][j] - q_dedup[i - 1][j]).abs());
        }
    }
    // 均匀插值（重采样） + 反射边界的一维滑动平均（平滑）。
    let (grid_t, grid_q) = resample_uniform(&t_dedup, &q_dedup, resample_step);
    let q_smooth = smooth_reflect(&grid_q, window);
    let n = grid_t.len();
    if n < 7 {
        anyhow::bail!("重采样后只剩 {} 个点，无法计算三阶导", n);
    }

    // 计算一阶（速度）、二阶（加速度）、三阶（加加速度）。
    //
    // 一/二阶导由**同一次 SG 拟合**给出，三阶单独拟合：
    //   记录端 18~25ms 才落一帧，插值到 8ms 网格后真实样本被摊成 2~3 段折线，
    //   折点处二阶导是脉冲，朴素中心差分把它放大成 Δq/h²、Δq/h³ 的假尖峰
    //   （实测 jerk 约 1e4~1e5 rad/s³）。SG 用窗口内最小二乘拟合后解析求导，
    //   折点被平均掉，真实曲率保留。
    //   速度与加速度必须是同一条曲线的 1/2 阶导，否则速度峰与加速度过零点对不上
    //   （看着像"运动在抖"，其实是两套算子各算各的）；jerk 拟合阶数多一阶，否则会被抹平。
    // 窗口按**记录自身的中位采样间隔**自适应（不是按 8ms 网格）：
    //   半宽 = ceil(中位间隔 / 网格步长)，再夹到 [2, 5] → 窗宽 5~11 点（40~88ms）。
    //   同一个 `sg` 也传给笛卡尔通道，保证关节与末端两组导数用的是同一套算子。
    let sg = SgSpec::from_dt(record_dt, resample_step);
    println!(
        "导数算子: 一/二阶=Savitzky–Golay 同一次拟合（窗宽 {} 点= {:.0}ms，多项式 {} 阶）；\
         三阶=SG（同一窗宽，多项式 {} 阶）；按记录中位间隔 {:.1}ms 自适应",
        2 * sg.half + 1,
        (2 * sg.half + 1) as f64 * resample_step * 1000.0,
        sg.poly_acc,
        sg.poly_jerk,
        record_dt * 1000.0
    );
    // 速度与加速度取同一套 SG 拟合（1 阶与 2 阶导），保证 `a ≈ dv/dt` 严格成立。
    let (vel, acc) = savgol_first_second(&q_smooth, resample_step, sg.half, sg.poly_acc);
    let jerk = savgol_derivative(&q_smooth, resample_step, 3, sg.half, sg.poly_jerk);
    // 参考峰值：未平滑数据上的三点中心差分。只用来量化"平滑削掉了多少峰值"：
    // 不参与任何判据（含噪声，数值必然偏大）。
    let vel_raw = central_difference(&grid_q, resample_step, 1);
    // 报一下峰值衰减：让读者知道图上的速度峰离原始记录有多远。
    let edge = 7.min(n / 2);
    let (mut v_smooth, mut v_raw) = (0.0_f64, 0.0_f64);
    for i in edge..n.saturating_sub(edge) {
        for j in 0..6 {
            v_smooth = v_smooth.max(vel[i][j].abs());
            v_raw = v_raw.max(vel_raw[i][j].abs());
        }
    }
    if v_raw > 1e-9 {
        println!(
            "平滑强度: 未平滑三点差分的速度峰 {:.3} rad/s → 平滑后 {:.3} rad/s（保留 {:.0}%；\
             差额主要是采样抖动，不是真实运动）。如需更贴近原始峰值，可把 \
             config.analysis.smooth_window 调小（噪声会一起上来）",
            v_raw,
            v_smooth,
            100.0 * v_smooth / v_raw
        );
    }

    Ok(Preprocessed {
        grid_t,
        q_grid: grid_q,
        q_smooth,
        vel,
        acc,
        jerk,
        raw_max_step,
        sg,
    })
}

/// 关节空间指标报表，返回 (越限关节数, 最大速度占比)。
fn print_joint_metrics(
    vel: &[[f64; 6]],
    acc: &[[f64; 6]],
    jerk: &[[f64; 6]],
    range: &std::ops::Range<usize>,
    record_dt: f64,
    raw_max_step: f64,
) -> (usize, f64) {
    let vel_bound = libjaka::JakaA5::JOINT_VEL_BOUND;
    let acc_bound = libjaka::JakaA5::JOINT_ACC_BOUND;
    println!();
    println!("================ 指标汇总（已去重/重采样/平滑） ================");
    println!("关节   max|v|(rad/s)    占上限     max|a|(rad/s²)    实限位    max|jerk|(rad/s³)");
    let mut violations = 0usize;
    let mut acc_warns = 0usize;
    let mut max_v_ratio = 0.0_f64;
    for j in 0..6 {
        let mut v_max = 0.0_f64;
        let mut a_max = 0.0_f64;
        let mut j_max = 0.0_f64;
        for i in range.clone() {
            v_max = v_max.max(vel[i][j].abs());
            a_max = a_max.max(acc[i][j].abs());
            j_max = j_max.max(jerk[i][j].abs());
        }
        let v_ratio = v_max / vel_bound[j];
        max_v_ratio = max_v_ratio.max(v_ratio);
        // 速度超限是硬伤：超过驱动侧速度上限即判不合格。
        // 加速度**不进判据**：8ms 采样下它只能当"上界"，驱动侧限位还是占位值（4π）。
        // 超过占位限位 2 倍只打一条趋势提示，不改退出码。
        let over_speed = v_ratio > 1.0;
        let acc_trend = a_max > acc_bound[j] * 2.0;
        if over_speed {
            violations += 1;
        }
        if acc_trend {
            acc_warns += 1;
        }
        let mark = match (over_speed, acc_trend) {
            (true, _) => "<-- 超限",
            (false, true) => "<-- 加速度超 2× 占位限位（趋势）",
            (false, false) => "",
        };
        println!(
            "J{}     {:>10.3}      {:>6.1}%   {:>10.2}      {:>9.2}   {:>12.0}  {}",
            j + 1,
            v_max,
            v_ratio * 100.0,
            a_max,
            acc_bound[j],
            j_max,
            mark
        );
    }
    if acc_warns > 0 {
        println!(
            "加速度趋势提示：{acc_warns} 个关节的 max|a| 超过占位限位的 2 倍（已从不合格判据移除，仅趋势参考）"
        );
    }
    println!(
        "原始采样最大单步 Δq: {:.5} rad（{:.1}ms 内，对应 {:.2} rad/s）",
        raw_max_step,
        record_dt * 1000.0,
        raw_max_step / record_dt
    );
    println!(
        "驱动侧加速度限位 {:.2} rad/s² 是占位值（4π），实机可到 30+；加速度已从判据移除，仅趋势参考",
        acc_bound[0]
    );
    (violations, max_v_ratio)
}

/// 跟踪误差（指令 vs 实际）—— 输入是轨迹文件时跳过。
fn print_tracking_error(loaded: &LoadedSeries) {
    if loaded.has_cmd {
        let mut max_err = 0.0_f64;
        let mut max_err_at = 0usize;
        for (i, cmd) in loaded.cmd.iter().enumerate() {
            let cmd = cmd.unwrap();
            let mut err = 0.0_f64;
            for j in 0..6 {
                err = err.max((cmd[j] - loaded.raw[i][j]).abs());
            }
            if err > max_err {
                max_err = err;
                max_err_at = i;
            }
        }
        println!(
            "跟踪误差（指令 vs 实际）最大 {:.4} rad，出现在 t={:.3}s",
            max_err, loaded.t[max_err_at]
        );
    } else {
        println!("输入是轨迹文件（没有实际位置），跳过跟踪误差统计");
    }
}

/// 输出文件名：显式指定优先；否则按输入文件名生成 `record_<记录时间戳>_<说明>.png`，并放到输入同目录。
///
/// 命名统一到"记录名"（与输入记录同目录、同主干）：
/// - `record_261109111552_plan_5.json`        → `record_261109111552_plan_5.png`
/// - 旧格式 `realtime_record_plan_5_261109111552.json` → `record_261109111552_plan_5.png`
/// - 非记录输入（如 `output_traj.json`）     → `record_output_traj.png`
/// 分析图与记录文件同名、只差扩展名，同目录一眼能对上。
fn resolve_output_name(input: &AnalysisInput) -> String {
    let file_path = input.file_path.as_str();
    let file_stem = std::path::Path::new(file_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    if let Some(name) = input.explicit_out.clone() {
        return name;
    }
    let base = format!("{}.png", record_output_stem(file_stem));

    // 输出放到输入同目录（记录目录 `realtime_record_dir` 下分析完就地出图）
    match std::path::Path::new(file_path).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => {
            dir.join(base).to_string_lossy().to_string()
        }
        _ => base,
    }
}

/// 把输入文件主干换成 `record_<记录时间戳>_<说明>`。
///
/// 记录文件名里的 12 位数字就是**记录时间戳**（本地时间 UTC+8，`YYMMDDHHMMSS`），
/// 分析图沿用同一个时间戳，才能和记录一一对应。
fn record_output_stem(stem: &str) -> String {
    // 新格式：record_<ts>_plan_<n> —— 已经带 record_ 前缀，原样保留
    if let Some(rest) = stem.strip_prefix("record_") {
        return format!("record_{rest}");
    }
    // 旧格式：realtime_record_plan_<n>_<ts> —— 把末尾的时间戳挪到前面
    if let Some(rest) = stem.strip_prefix("realtime_record_") {
        if let Some((head, ts)) = split_trailing_timestamp(rest) {
            return format!("record_{ts}_{head}");
        }
        return format!("record_{rest}");
    }
    format!("record_{stem}")
}

/// 从 `xxx_<ts>` 里拆出末尾 12 位数字时间戳，返回 `(去掉时间戳的头部, 时间戳)`。
fn split_trailing_timestamp(text: &str) -> Option<(&str, &str)> {
    let (head, tail) = text.rsplit_once('_')?;
    (tail.len() == 12 && tail.bytes().all(|b| b.is_ascii_digit())).then_some((head, tail))
}

/// 关节空间 + 笛卡尔空间两条弧长剖面。
///
/// 关节侧：`s` 由 6 维关节角逐点累加（rad），`s'` 取关节速度向量的模长，
/// `s''` / `s'''` 再对 `s'` 求导（与转速通道同一套写法：加速度用同一次 SG 拟合的一阶导，
/// jerk 用二阶 SG，保证 `s''' ≡ d(s'')/dt`）。
///
/// 笛卡尔侧：`s_c` 是末端位置的累积路径长度（mm），`s_c'` 取 `|v|`，后面同样对 `s_c'` 求导。
/// 两条并排看等于"关节转 1 rad 末端走多少 mm"——段内雅可比变化一眼能看出来。
///
/// 为什么单独立这个量：时间规划是在"关节空间弧长"这一维上做的（`joint_s_curve` 让虚拟轴
/// 从 0 走到总弧长），所以 `s / s' / s'' / s'''` 才是能直接读出 `t_acc / t_cru / v_max`
/// 的曲线；末端笛卡尔量是 `q` 的非线性映射，单段内形状会走样。
fn build_arc_profile(prep: &Preprocessed, cart: &CartesianKinematics, step: f64) -> ArcProfile {
    let n = prep.q_smooth.len();
    let mut s: Vec<[f64; 1]> = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    s.push([0.0]);
    for i in 1..n {
        let mut d2 = 0.0_f64;
        for j in 0..6 {
            d2 += (prep.q_smooth[i][j] - prep.q_smooth[i - 1][j]).powi(2);
        }
        acc += d2.sqrt();
        s.push([acc]);
    }
    // 弧长速度 = 6 维关节速度的模（不是单轴分量）
    let vel: Vec<[f64; 1]> = prep
        .vel
        .iter()
        .map(|row| [(0..6).map(|j| row[j] * row[j]).sum::<f64>().sqrt()])
        .collect();
    let (s_acc, _) = savgol_first_second(&vel, step, prep.sg.half, prep.sg.poly_acc);
    let s_jerk = savgol_derivative(&vel, step, 2, prep.sg.half, prep.sg.poly_jerk);

    // ---------------- 笛卡尔弧长（末端位置累积路径长度） ----------------
    let pos = &cart.pos_mm;
    let mut cart_s: Vec<[f64; 1]> = Vec::with_capacity(n);
    let mut cart_len = 0.0_f64;
    cart_s.push([0.0]);
    for i in 1..n {
        let mut d2 = 0.0_f64;
        for k in 0..3 {
            d2 += (pos[i][k] - pos[i - 1][k]).powi(2);
        }
        cart_len += d2.sqrt();
        cart_s.push([cart_len]);
    }
    // 笛卡尔弧长速度 = 末端速度向量的模
    let cart_vel: Vec<[f64; 1]> = cart
        .lin_vel
        .iter()
        .map(|row| [(0..3).map(|k| row[k] * row[k]).sum::<f64>().sqrt()])
        .collect();
    let (cart_acc, _) = savgol_first_second(&cart_vel, step, prep.sg.half, prep.sg.poly_acc);
    let cart_jerk = savgol_derivative(&cart_vel, step, 2, prep.sg.half, prep.sg.poly_jerk);

    ArcProfile {
        s,
        vel,
        acc: s_acc,
        jerk: s_jerk,
        cart_s,
        cart_vel,
        cart_acc,
        cart_jerk,
    }
}

/// 运动学诊断（第 7 列用）：数值雅可比的奇异度、关节速度利用率、跟踪误差。
///
/// 雅可比用**中心差分**：`J[:,j] ≈ [FK(q+δe_j) − FK(q−δe_j)] / 2δ`（位置 mm/rad、姿态 rad/rad）。
/// 项目里没有解析雅可比（`JacobianModel` 只有 trait、`RsBullet` 未实现），只能这样算；
/// 65035 点的记录按 stride 降到约 800 点再线性插值回全长度，实测约 1.5s。
fn build_diagnostics(
    loaded: &LoadedSeries,
    prep: &Preprocessed,
    _step: f64,
    fk: &mut FkSolver,
) -> anyhow::Result<Diagnostics> {
    let n = prep.q_smooth.len();
    // ---------------- 1) 数值雅可比 ----------------
    // 先按 stride 收集雅可比矩阵，再分两遍算指标：
    //   ① SI 约定（位置 m/rad、姿态 rad/rad）的可操作度/条件数；
    //   ② **限位归一化**（列 = 该关节满速时的末端旋量，再按整段最大奇异值无量纲化）的可操作度/条件数。
    let stride = (n / 800).max(1);
    let delta = 1e-4_f64;
    let mut idxs: Vec<usize> = Vec::new();
    let mut jac_list: Vec<na::Matrix6<f64>> = Vec::new();
    for i in (0..n).step_by(stride) {
        let q = prep.q_smooth[i];
        let mut jac = na::Matrix6::<f64>::zeros();
        for j in 0..6 {
            let mut qp = q;
            qp[j] += delta;
            let (pp, rp) = fk.solve(&qp)?;
            let mut qm = q;
            qm[j] -= delta;
            let (pm, rm) = fk.solve(&qm)?;
            // SI 约定：位置行用 **m/rad**、姿态行 rad/rad，两块量级可比。
            // 若用 mm/rad，两块差 1000 倍，条件数/可操作度会被单位差主导（物理意义被淹）。
            let vp = [pp.x, pp.y, pp.z];
            let vm = [pm.x, pm.y, pm.z];
            let w = (rp * rm.inverse()).scaled_axis() / (2.0 * delta);
            for k in 0..3 {
                jac[(k, j)] = (vp[k] - vm[k]) / (2.0 * delta);
                jac[(k + 3, j)] = w[k];
            }
        }
        jac_list.push(jac);
        idxs.push(i);
    }

    // ① SI 版：可操作度 = √det(J·Jᵀ)（单位 m³）；条件数 = σmax/σmin
    let mut manip: Vec<f64> = Vec::with_capacity(jac_list.len());
    let mut conds: Vec<f64> = Vec::with_capacity(jac_list.len());
    for jac in &jac_list {
        let m = jac * jac.transpose();
        manip.push(m.lu().determinant().abs().max(0.0).sqrt());
        let svd = m.svd(true, true);
        let sv = &svd.singular_values;
        let s_min = sv.iter().cloned().fold(f64::INFINITY, f64::min).sqrt();
        let s_max = sv.iter().cloned().fold(0.0_f64, f64::max).sqrt();
        conds.push(if s_min > 1e-9 { s_max / s_min } else { 1e12 });
    }

    // ② 限位归一化版（方案 C）：
    //   关节速度用"限位比例"表示 u（q̇ = diag(v_max)·u，‖u‖∞ ≤ 1），则 v = [J·diag(v_max)]·u，
    //   所以 `Jn = J·diag(v_max)` 的第 j 列 = 第 j 关节满速时末端的旋量。
    //   再用整段最大奇异值把位置块/姿态块各自缩到 1 量级 → 可操作度 ∈ [0,1]、条件数 ≥ 1，**完全无量纲**。
    let v_max = crate::SimJakaA5::JOINT_VEL_BOUND;
    let mut jn_list: Vec<na::Matrix6<f64>> = Vec::with_capacity(jac_list.len());
    let mut sp_max = 0.0_f64;
    let mut so_max = 0.0_f64;
    for jac in &jac_list {
        let mut jn = *jac;
        for j in 0..6 {
            for k in 0..6 {
                jn[(k, j)] *= v_max[j];
            }
        }
        sp_max = sp_max.max(svd_max_of(&jn.fixed_rows::<3>(0).into_owned()));
        so_max = so_max.max(svd_max_of(&jn.fixed_rows::<3>(3).into_owned()));
        jn_list.push(jn);
    }
    let sp = sp_max.max(1e-12);
    let so = so_max.max(1e-12);
    let mut nmanip: Vec<f64> = Vec::with_capacity(jn_list.len());
    let mut nconds: Vec<f64> = Vec::with_capacity(jn_list.len());
    for jn in &jn_list {
        let mut m6 = *jn;
        for j in 0..6 {
            for k in 0..3 {
                m6[(k, j)] /= sp;
            }
            for k in 3..6 {
                m6[(k, j)] /= so;
            }
        }
        let m = m6 * m6.transpose();
        nmanip.push(m.lu().determinant().abs().max(0.0).sqrt());
        let svd = m.svd(true, true);
        let sv = &svd.singular_values;
        let s_min = sv.iter().cloned().fold(f64::INFINITY, f64::min).sqrt();
        let s_max = sv.iter().cloned().fold(0.0_f64, f64::max).sqrt();
        nconds.push(if s_min > 1e-9 { s_max / s_min } else { 1e12 });
    }

    let manipulability = interp_to_full(&idxs, &manip, n);
    let cond = interp_to_full(&idxs, &conds, n);
    let norm_manip = interp_to_full(&idxs, &nmanip, n);
    let norm_cond = interp_to_full(&idxs, &nconds, n);

    // ---------------- 2) 关节速度利用率（6 轴 + 100% 参考线） ----------------
    let v_max = crate::SimJakaA5::JOINT_VEL_BOUND;
    let vel_util: Vec<[f64; 7]> = prep
        .vel
        .iter()
        .map(|v| {
            let mut row = [0.0; 7];
            for j in 0..6 {
                row[j] = (v[j].abs() / v_max[j]).min(2.0);
            }
            row[6] = 1.0;
            row
        })
        .collect();

    // ---------------- 3) 跟踪误差（|q_cmd − q|，插值到显示网格） ----------------
    let track_err: Vec<[f64; 6]> = if loaded.has_cmd {
        let raw_err: Vec<[f64; 6]> = (0..loaded.t.len())
            .map(|i| {
                let cmd = loaded.cmd[i].unwrap_or(loaded.raw[i]);
                let mut e = [0.0; 6];
                for j in 0..6 {
                    e[j] = (cmd[j] - loaded.raw[i][j]).abs();
                }
                e
            })
            .collect();
        interp_time_to_grid(&loaded.t, &raw_err, &prep.grid_t)
    } else {
        vec![[0.0; 6]; n]
    };

    Ok(Diagnostics {
        manipulability,
        cond,
        norm_manip,
        norm_cond,
        vel_util,
        track_err,
    })
}

/// 3×N 矩阵的最大奇异值（用于把归一化雅可比的位置块/姿态块缩到 1 量级）。
fn svd_max_of(m: &na::OMatrix<f64, na::U3, na::U6>) -> f64 {
    let svd = m.svd(false, false);
    svd.singular_values.iter().cloned().fold(0.0_f64, f64::max)
}

/// 稀疏采样值（按索引）线性插值回全长度。
fn interp_to_full(idxs: &[usize], vals: &[f64], n: usize) -> Vec<[f64; 1]> {
    let mut out = vec![[0.0_f64]; n];
    if idxs.is_empty() || vals.is_empty() {
        return out;
    }
    let last = *idxs.last().unwrap();
    let mut k = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        if i <= idxs[0] {
            slot[0] = vals[0];
            continue;
        }
        if i >= last {
            slot[0] = *vals.last().unwrap();
            continue;
        }
        while k + 1 < idxs.len() && idxs[k + 1] < i {
            k += 1;
        }
        if idxs[k] == i {
            slot[0] = vals[k];
        } else {
            let i0 = idxs[k];
            let i1 = idxs[k + 1];
            let t = (i - i0) as f64 / (i1 - i0).max(1) as f64;
            slot[0] = vals[k] + t * (vals[k + 1] - vals[k]);
        }
    }
    out
}

/// 按时间轴把稀疏序列线性插值到目标网格（两者都单调增）。
fn interp_time_to_grid(t_src: &[f64], v_src: &[[f64; 6]], t_dst: &[f64]) -> Vec<[f64; 6]> {
    let mut out = vec![[0.0_f64; 6]; t_dst.len()];
    if t_src.is_empty() || v_src.is_empty() {
        return out;
    }
    let mut k = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = t_dst[i];
        if t <= t_src[0] {
            *slot = v_src[0];
            continue;
        }
        if t >= *t_src.last().unwrap() {
            *slot = *v_src.last().unwrap();
            continue;
        }
        while k + 1 < t_src.len() && t_src[k + 1] < t {
            k += 1;
        }
        let t0 = t_src[k];
        let t1 = t_src[(k + 1).min(t_src.len() - 1)];
        let ratio = if t1 - t0 > 1e-12 {
            (t - t0) / (t1 - t0)
        } else {
            0.0
        };
        for j in 0..6 {
            slot[j] = v_src[k][j] + ratio * (v_src[(k + 1).min(v_src.len() - 1)][j] - v_src[k][j]);
        }
    }
    out
}
