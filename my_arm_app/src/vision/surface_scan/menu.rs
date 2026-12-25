//! 3.2 工作面识别菜单：选来源（CAD / 实时深度 / 基准面）→ 拟合 → 清点确认 → 写 `surface`。
//!
//! 这里是整条"建面"流程的**编排**，不含任何算法：来源怎么选、什么时候问模型标识、
//! 面换了要清哪些旧数据，全在这一层。算法在 [`super::fit`]（二次面）、[`super::nurbs`]
//! （NURBS/Bézier）、[`super::cloud`]（取帧）、[`super::land`]（落位）。
//!
//! **清点铁律**：面形一变，`points[]` / `steps[]` / `holes[]` / `obstacles[]` 全部作废——
//! 它们存的都是 `p` 系 `(u,v)`，换面之后不再对应同一张面。四条一起清是判据的一部分，
//! 只清前三条会留下孤儿观测与单边障碍（会让 `check_obstacle_ids` 拒读整份文件）。

use anyhow::{Context, Result, ensure};

use super::land::refine_landed;
use super::*;

/// 3.2 工作面识别：选来源 → 拟合 → **清点确认** → 写 `surface`。
///
/// 面形一变，`points[]` 的 `(u,v)` 就不再对应同一张面，所以与 `2.4` 同一条铁律：
/// **重建即清点**（`steps[]` 一并清，否则它引用的 id 会指向错孔）。
pub fn menu(
    cfg: &crate::config::AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
) -> Result<()> {
    use crate::public::prompt;

    let mut file = crate::kernel::work::load_for_update(cfg)?;
    let base = file
        .plane
        .clone()
        .context("工序文件里还没有基准面：请先做 2.4 基准面标定")?;
    let (t_b_p, plane_id) = (base.t_b_p, base.plane_id.clone());
    // "2 相机深度" 分支会在这里收下建面时一并识别出的候选点，清空旧点之后落盘
    let mut landed: Vec<crate::kernel::work::PointRecord> = Vec::new();

    // 走 `Menu` 框架：`=== 块` + `  1 | ...` 形式，前端才有按钮、日志也完整。
    let mut choice = String::from("1");
    crate::public::menu::Menu::new("3.2 工作面识别（面从哪来）")
        .hint("来源优先级：**CAD > 视觉深度**（同一工件不要混用：精度与分布不同，会互相拉扯）")
        .item("1", "CAD：`.nurbs.json`（NURBS，推荐）或 `.stl`（网格 → 二次面/分块 Bézier）")
        .item("2", "视觉深度：**相机实时深度**（当场取一帧点云，不读文件）")
        .hint("⚠ 板区排除按「板仍在 2.4 建系位置」算；板挪过位置就先移出视野，否则板上的黑格会被当特征挖掉")
        .item("3", "基准面：无数据时兜底（平面 z=0，或指定 z_mm）")
        .run(|key, _args| {
            choice = key.to_string();
            Ok(true)
        })?;

    // 选「视觉深度」时先把相机深度选完、再问模型标识——否则用户先看到
    // 「模型标识:」提示，下一级菜单要等回车后才出来。
    let mut cam_mode = String::from("1");
    // 单视位自己再分在线/离线（与多视位菜单里的「3 离线」对称）
    let mut single_offline = false;
    if choice == "2" {
        crate::public::menu::Menu::new("相机深度")
            .item("1", "单视位识别（原流程，逐位取一轮 3×5 帧建面）")
            .item("2", "多视位识别（9 视位：手动 / 自动 / 离线）")
            .run(|key, _args| {
                cam_mode = key.to_string();
                Ok(true)
            })?;
        if cam_mode == "1" {
            crate::public::menu::Menu::new("单视位识别")
                .item("1", "在线：连机械臂 + 相机，取一轮 3×5 帧建面")
                .item(
                    "2",
                    "离线：读本地 mv_raw_* 目录里的一个视位（不连机械臂、不写工序文件）",
                )
                .run(|key, _args| {
                    single_offline = key == "2";
                    Ok(true)
                })?;
        }
    }

    // 模型标识推迟到各分支真正需要时再问：多视位要先选「手动/自动/离线」菜单，
    // 选完才问模型标识——否则用户先看到「模型标识:」还要回车才见到多视位菜单。
    let ask_mid = || -> String {
        prompt::line("模型标识（同形状工件复用；回车 = 一次性）: ")
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let mut model_id = String::new();

    let surface = match choice.as_str() {
        "1" => {
            model_id = ask_mid();
            let path = prompt::line("CAD 文件（.nurbs.json / .stl）: ").unwrap_or_default().trim().to_string();
            ensure!(!path.is_empty(), "没给路径");
            let s = if is_stl(&path) {
                from_stl(&path, t_b_p, &plane_id, &model_id)?
            } else {
                ensure!(
                    path.to_ascii_lowercase().ends_with(".json"),
                    "CAD 文件只认 `.nurbs.json` 或 `.stl`（STEP/IGES 请先离线导出）"
                );
                from_nurbs(&path, t_b_p, &plane_id, &model_id)?
            };
            print_fit(&s);
            s
        }
        "2" => {
            // 相机深度已在选完来源后立即选过（cam_mode 在外层）
            if cam_mode == "2" {
                // 多视位：各视位只取裸点云（识别仅用于挖洞），融合出面之后才按新面投工作点
                let (mut s, pts) = crate::vision::multiview_observe::menu(cfg, robot, t_b_p)?
                    .ok_or_else(|| anyhow::anyhow!("多视位识别未得到有效融合面"))?;
                landed = pts;
                model_id = ask_mid();
                s.model_id = model_id.clone();
                print_fit(&s);
                s
            } else if single_offline {
                // 离线单视位：与「多视位 → 3 离线」同一定位——复算、落 trace、打印统计，
                // 不写 process_targets（面与点位保持现场那一份）
                let def = crate::public::path::latest_data_dir()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                let d = prompt::line(&format!(
                    "离线数据目录（回车 = {}）: ",
                    if def.is_empty() {
                        "手动输入（Data_Warehouse 下没找到带 meta.json 的批次）"
                    } else {
                        &def
                    }
                ))
                .unwrap_or_default();
                let d = if d.trim().is_empty() { def } else { d.trim().to_string() };
                ensure!(
                    !d.trim().is_empty(),
                    "没有可用的离线数据目录：把 `mv_raw_*` / `mv_sim_*` 批次放进 `Data_Warehouse/`，\
                     或直接输入/选择目录"
                );
                let mut ds = crate::vision::offline::load(std::path::Path::new(&d))?;
                let n = ds.views.len();
                ensure!(n > 0, "{} 里没有视位", d);
                for (i, v) in ds.views.iter().enumerate() {
                    println!(
                        "[离线单视位] #{}/{} {}（{} 帧，{}×{}）",
                        i + 1,
                        n,
                        v.label,
                        v.frames.len(),
                        v.depth_w,
                        v.depth_h
                    );
                }
                let pick =
                    prompt::line(&format!("视位序号（1~{n}，回车 = 1）: ")).unwrap_or_default();
                let view = pick
                    .trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|v| (1..=n).contains(v))
                    .unwrap_or(1);
                crate::vision::offline::run_single(cfg, &mut ds, view)?;
                println!("[离线单视位] 只做复算与对照，不写工序文件（surface / points 保持原样）");
                return Ok(());
            } else {
            model_id = ask_mid();
            // **一次取帧**：灰度与深度都来自同一批 `Frame`——`depth_cloud_from_camera` 内部
            // 先降噪、再用缓存的灰度帧跑粗识别（`3.3` 的流程，面用 `2.4` 基准面）拿圆、
            // 挖洞、反投影；粗识别结果也从它带出来。
            let rb = match robot {
                Some(r) => r.clone(),
                None => crate::public::session::robot()?,
            };
            let scan = depth_cloud_from_camera(cfg, &rb, t_b_p)?;
            // P1-9：单视位深度拟合把逐点时域 σ̂ 作为逆方差权重（归一到均值 1）交给加权 NURBS；
            // 权重长度异常时由 from_points_weighted 内部回退普通 from_points。
            // 识别链统一在 `p` 系：点云用 `scan.points`，拟合参数域取单位位姿（点已在 p 系）；
            // `Surface.t_b_p` 仍写真实基准面位姿，下游据此把面片搬回 b 系。
            let id = IDENTITY_POSE7;
            let mut s = if scan.point_sigma_mm.len() == scan.points.len() && !scan.points.is_empty() {
                let raw_w: Vec<f64> = scan
                    .point_sigma_mm
                    .iter()
                    .map(|&sg| {
                        let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                        1.0 / (sg * sg + 0.25)
                    })
                    .collect();
                let mean_w = raw_w.iter().sum::<f64>() / raw_w.len() as f64;
                let w: Vec<f64> = raw_w.iter().map(|x| x / mean_w.max(1e-12)).collect();
                from_points_weighted(&scan.points, Some(&w), id, &plane_id, &model_id, "depth")?
            } else {
                from_points(&scan.points, id, &plane_id, &model_id, "depth")?
            };
            s.t_b_p = t_b_p;
            print_fit(&s);
            // ---- 第二遍：同一批像素，换**新面**重投影 → 精确 (u,v) ----
            landed = refine_landed(cfg, &scan.rough, &s, &scan.t_ci_p)?;
            s
            }
        }
        "3" => {
            let z = prompt::line("z_mm（负 = 工作面在基准面下方；回车=0）: ")
                .unwrap_or_default()
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0);
            let mut s = from_plane(t_b_p, &plane_id, z);
            s.model_id = model_id.clone();
            println!("[面] 平面 z={z:.2}mm（domain 全开；凸起/倾斜请改用 1/2）");
            s
        }
        _ => {
            let mut s = from_plane(t_b_p, &plane_id, 0.0);
            s.model_id = model_id.clone();
            println!("[面] 按基准面（平面 z=0）");
            s
        }
    };

    // 面形变了 → 清点（与 2.4 同一条铁律）：点位、工序、观测、**紧固件障碍**一起清。
    //
    // 观测（字段 `holes`，落盘键 `observations`）存的也是 `p` 系 `(u,v)`；面一换，
    // 它们就不在同一张面上，却会被 `merge_into_holes` 当成候选继续参与 2mm 判重——
    // 旧面的坐标与新观测永远差几毫米到几十毫米，结果是"同一个孔每批都新增一个点"。
    // 判据里必须带上 `holes`：否则"点位/工序已空、只剩观测"这种状态下整段被跳过，
    // 观测永远清不掉（这正是恢复前留下孤儿观测的路径）。
    //
    // **障碍也必须算进判据**：它在 `ProcessFile` 顶层，与 `points[]` 同生命周期；
    // 如果判据只看点/工序/观测，就会出现"只标了障碍、没标点"时静默丢弃
    // （用户不知道自己的标注没了），而清空后留下的单边障碍会让 `check_obstacle_ids`
    // 直接拒读整个文件。同孤儿观测，属于同一类漏判。
    let n_obs = file.obstacles.len();
    if !file.points.is_empty()
        || !file.steps.is_empty()
        || !file.holes.is_empty()
        || n_obs > 0
    {
        println!(
            "[面] 注意：现有 {} 个工作点 / {} 条工序 / {} 条观测 / {} 个紧固件障碍将作废\
             （(u,v) 不再对应同一张面）",
            file.points.len(),
            file.steps.len(),
            file.holes.len(),
            n_obs
        );
        if !prompt::confirm("确认清空旧工作点、工序、观测与紧固件障碍？", false, prompt::Eof::Fallback)
            .unwrap_or(false)
        {
            println!("[面] 已取消，旧面保持不变");
            return Ok(());
        }
        file.points.clear();
        file.steps.clear();
        file.holes.clear();
        // 障碍在顶层：与点位同生命周期，一起清。
        // 它存的是 `p` 系 `(u,v)`，面一换就不再对应当前工作面。
        file.obstacles.clear();
    }
    file.schema = 4;
    // 建面时一并识别出的候选点：**在清空之后**写入（清空是"面换了，旧点作废"，
    // 这批是刚在**新面**上投出来的，与旧点无关）。
    if !landed.is_empty() {
        println!(
            "[面] 一并识别：{} 个候选工作点已写入（未标注——`points[].obstacle` 为空）",
            landed.len()
        );
        for p in &landed {
            println!(
                "    {:<4} {:<6} u={:8.2} v={:8.2} r={:.2}mm",
                p.id, p.kind, p.u_mm, p.v_mm, p.r_mm
            );
        }
        println!(
            "    标注方式：编辑 {}，给对应点加 `\"obstacle\": {{\"std\":\"GB/T 70.1\",\"spec\":\"M4\"}}`，\n\
             并在顶层 `obstacles[]` 补同 `id` 的几何（`kind/u_mm/v_mm/r_mm/r_mask_mm/h_mm/h_eff_mm/frames/std/spec/head`；\n\
             **没有 `plane_id`**——清空铁律保证旧障碍留不下来）；\n\
             或下次进入本菜单时先标注再重建面。",
            cfg.paths.process_targets_json
        );
        file.points = landed;
    }
    file.plane = Some(surface);
    crate::kernel::work::save_for(cfg, &file)?;
    println!(
        "[面] 已写入 {}（surface_id={}）",
        cfg.paths.process_targets_json,
        file.plane.as_ref().map(|s| s.surface_id.as_str()).unwrap_or("")
    );
    // 面片边界叠加：只画在预览上，不影响 `surface` 与落盘结果。
    // **必须用识别这一刻的视位**（实时控制器法兰位姿），不能用 current_state 里的旧记录。
    if let Some(s) = file.plane.as_ref() {
        // 离线（没连机械臂）不画预览叠加：没有当前视位
        if let Some(rb) = robot {
            let t_b_f = current_flange_pose(rb);
            show_patch_borders(cfg, s, t_b_f.as_ref());
        }
    }
    println!("[面] 下一步：3.3 识别工作点位（同一批帧里点与面同源）");
    Ok(())
}

/// 读一次**当前**法兰位姿（mm）：控制器上报优先，自算 FK 兜底；失败返回 `None`。
///
/// 与 2.4 建系、3.2 深度取帧同源（`flange_pose_prefer_controller`），保证
/// "识别 → 叠加"用的是同一个位姿。
fn current_flange_pose(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
) -> Option<crate::public::geom::Iso> {
    let q = crate::execution::read_robot_state(robot).ok()?;
    let mut solver = crate::public::utils::FkSolver::new().ok()?;
    crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)
        .ok()
        .map(|(t, _)| t)
}
