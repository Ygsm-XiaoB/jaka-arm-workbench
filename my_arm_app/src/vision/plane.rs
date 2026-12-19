//! 工作面建系 `T_b_p`（2.4 工作面标定，附录 F §4）。
//!
//! 建系结果直接写进 `process_targets.json` 的 `plane`，**不落 `work_plane.json`**：
//! 面与工作点绑在同一个文件里（面一变，点必然一起作废）。
//!
//! 建系视位优先从 `current_state.json` 的 `poses` 里挑，挑中就先复位到那个位姿再采图，
//! 保证"同一个视位可复现"。
//!
//! 公式（手内相机）：`T_b_p = T_b_f(view) · T_f_ci · T_ci_p`，
//! 其中 `T_ci_p` 是**多帧平均**（与 `average_observation` 同一套口径：中位数剔野 + 四元数对齐平均）。
//!
//! # 四项稳定性判据（任一不过就不落盘）
//!
//! 帧数 ≥ `vision.plane.min_frames`、平移极差 ≤ `spread_mm`、姿态极差 ≤ `spread_deg`、
//! 重投影 rms ≤ `rms_px`。失败只打印原因并返回 `Ok(())`——建系只要十几秒，宁可重来，
//! 也不要把一个不可信的面写进工序文件。

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use libjaka::JakaA5;
use nalgebra as na;

use crate::config::AppConfig;
use crate::execution::LockExt;
use crate::planning::KinematicsSolver;
use crate::planning::work::{PlaneBatch, PlaneCalib, PlaneRecord, PlaneStats, ProcessFile};
use crate::public::prompt;
use crate::vision::camera;
use crate::vision::{Iso, detect, pose7_to_iso};

/// 建系主流程：选视位 → 连拍取帧 → 四项判据 → 算 `T_b_p` → 写入 `process_targets.json`。
///
/// 副作用：会开预览源、可能先做一次复位 PTP；重建工作面且已有旧面时，会清空 `targets` / `holes`
/// （要人确认，否则直接返回不动）。判据不过时**不写盘**。
pub fn run_calib(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    println!();
    println!("== 2.4 基准面标定（建 T_b_p，与工作点一起落 process_targets.json）==");
    let f_c = pose7_to_iso(
        &cfg.vision
            .camera
            .to_flange
            .context("手眼未标定：请先做 2.2")?,
    )?;

    // ---- 1) 选建系视位（"与关键点记录结合"的落点）----
    offer_reset_to_pose(cfg, robot)?;

    // ---- 2) 连拍 + 逐帧 PnP ----
    let want = cfg.vision.plane.frames.max(3);
    camera::ensure_preview_source(cfg);
    // 曝光自适应：基准面建系同样靠棋盘格检出，背景深/板反光时先扫一档能检出的曝光。
    // 扫不出来不中止——建系会因检不出板而自己报错，那时原因更具体。
    let _exposure_guard = crate::vision::exposure::best_effort(
        cfg,
        "——若建系时检不出棋盘格，请挪板/调光后重来",
    );
    let samples = {
        let mut src = camera::take_source().context("相机没打开（先做 2.1 内参，确保相机可用）")?;
        let r = collect_frames(&mut *src, cfg, want);
        camera::put_source(src);
        r?
    };
    ensure!(
        !samples.is_empty(),
        "一帧都没检出棋盘格：请把标定板放平、调光后再试"
    );

    // ---- 3) 四项稳定性判据（附录 F §4.4）----
    let (t_ci_p, stats) = average_and_stats(&samples);
    println!(
        "[建系] 帧数 {}（要求 ≥{}），平移极差 {:.3}mm（≤{:.3}），姿态极差 {:.3}°（≤{:.3}），rms {:.3}px（≤{:.3}）",
        stats.frames,
        cfg.vision.plane.min_frames,
        stats.spread_mm,
        cfg.vision.plane.spread_mm,
        stats.spread_deg,
        cfg.vision.plane.spread_deg,
        stats.rms_px,
        cfg.vision.plane.rms_px
    );
    let problems = check_stats(cfg, &stats);
    if !problems.is_empty() {
        // 判据不过：顺手把上一次的叠加清掉，免得网页上还留着"看起来像成功"的轴和网格
        crate::vision::overlay::clear();
        println!("[建系] 判据不过，**不落盘**：");
        for p in &problems {
            println!("  - {p}");
        }
        println!("[建系] 处理建议：把标定板放平、补光、机械臂静止 1s 后重来（建系只要十几秒，宁可重来）");
        return Ok(());
    }

    // ---- 4) T_b_p = T_b_f(view) · T_f_ci · T_ci_p ----
    let q_view = crate::execution::read_robot_state(robot)?;
    let mut solver = KinematicsSolver::new()?;
    // 用**控制器上报的法兰位姿**（真值）：自算 FK（bullet URDF）与它差约 1.6mm，且差随位姿变化，
    // 会给 `T_b_p` 引入一个与视位相关、与 C6/C9 形状函数都无关的偏差——那正是跨视位残差 0.4° 的来源。
    // 建系（2.4）与样本（2.5）必须同源，两处都用这一个函数。
    let (t_b_f, _from_ctrl) =
        crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q_view)?;
    let t_b_p = t_b_f * f_c * t_ci_p;
    let t_b_p7 = crate::vision::iso_to_pose7(&t_b_p);

    // 工作面 +Z 朝向：PnP 的 +Z 朝相机；现场相机在工件外侧，故 +Z 即"朝外"。
    // 刀具要朝工件压下去，方向翻转放在**生成端**（`planning::work::target_pose` 把工具系翻 180°，
    // 使工具 +Z = 工作面 −Z）。这里保持 +Z 朝外：孔投影与建系判据都按"朝外"口径。
    let n = t_b_p.rotation * na::Vector3::z_axis();
    println!(
        "[建系] T_b_p 位置 X={:.2} Y={:.2} Z={:.2} mm，法向（+Z）= ({:.3}, {:.3}, {:.3})",
        t_b_p7[0], t_b_p7[1], t_b_p7[2], n.x, n.y, n.z
    );

    // ---- 5) 写进 process_targets.json（面与点绑定）----
    let plane_id = format!("p{}", crate::public::utils::now_stamp());
    let mut file = crate::planning::work::load_for_update(cfg)?;
    if let Some(old) = &file.plane {
        if old.plane_id != plane_id {
            // 障碍也存 `p` 系、挂在 `surface.obstacles[]` 上：换基准面同样作废，
            // 所以提示里必须报出来，否则"只标了障碍、没标点"时会被静默丢掉。
            let n_obs = file.obstacles.len();
            println!(
                "[建系] 注意：这是**新工作面**（旧 plane_id={}），现有 {} 个工作点 / {} 个圆孔 / \
                 {} 个紧固件障碍会一并作废",
                old.plane_id,
                file.points.len(),
                file.holes.len(),
                n_obs
            );
            if !prompt::confirm(
                "确认重建工作面并清空旧工作点、观测与紧固件障碍？",
                false,
                prompt::Eof::Fallback,
            )
            .unwrap_or(false)
            {
                println!("[建系] 已取消，旧工作面保持不变");
                return Ok(());
            }
            // 面变了，点必然作废；`steps[]` 引用的是旧点位的 id，也一并清空
            // （生成时会因为"steps 引用了不存在的 point"而拒跑，不会静默用旧点）。
            file.points.clear();
            file.steps.clear();
            file.holes.clear();
            // 障碍在顶层（`R29-51`），与点位同生命周期一起清
            file.obstacles.clear();
        }
    }
    file.schema = 4;
    // 2.4 只建**基准面**：面模型暂时是一片"基准面本身"（z=0），`surface_id` 留空表示
    // "工作面还没识别"——3.2 建完面才会填 `surface_id` 与真正的面片。
    // `t_b_w` 取 `t_b_p`（首件：工件系与基准面系重合，换件时只改 `t_b_w`）。
    let mut surface = crate::planning::surface::Surface::plane(t_b_p7, 0.0, "", &plane_id);
    surface.basis = "board".to_string();
    surface.stats = stats;
    surface.created = crate::public::utils::fmt_local(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    );
    // 记下建系视位的 FK：跨视位反解要拿它当基准（2.5 只攒样本、用不上它也能跑）
    surface.t_b_f = Some(crate::vision::iso_to_pose7(&t_b_f));
    // 面重建 = 旧样本全部作废（面换了，样本描述的就不是同一张面）
    surface.batches = Vec::new();
    surface.calib = None;
    file.plane = Some(surface);
    crate::planning::work::save_for(cfg, &file)?;
    println!(
        "[建系] 已写入 {}（plane_id={}）",
        cfg.paths.process_targets_json, plane_id
    );

    // 建系视位同时记进 `current_state.json` 的 `poses`——这是 `poses` 唯一的自动写入点。
    // `rel_pose` 是板在法兰系下的 `T_f_p = T_f_ci · T_ci_p`，`joint` 是建系时的关节角。
    // 键由终端当场指定（与执行端 `r <n>` 对齐）：**回车 = 建议的空闲编号**（`free_key`），
    // 也可以填一个已有编号、确认后覆盖它；重做建系默认新增一条，旧视位仍能用 `r <旧编号>` 回。
    // 用途：`r <n>` 复现建系视位；`2.4` / `2.5` 开头的"可选建系视位"直接选它。
    let f_p = f_c * t_ci_p;
    let keys = crate::execution::ask_keys(&cfg.paths.current_state_json).unwrap_or_default();
    let free_key = (1..=999)
        .map(|i| i.to_string())
        .find(|k| !keys.contains(k))
        .unwrap_or_else(|| "999".to_string());
    let free_key: usize = free_key.parse().unwrap_or(999);
    if keys.is_empty() {
        println!("[建系] current_state.json 里还没有 poses 记录，建议用编号 {free_key}");
    } else {
        println!(
            "[建系] current_state.json 里已有的 poses 键：{}（新增请用没被占用的编号）",
            keys.join(", ")
        );
    }
    // 编号必须由人定：回车用建议值；填了已有编号要再确认一次，免得手滑冲掉现场点位。
    // EOF（无 stdin 的批处理）按建议值回落，保证自动化脚本不中途挂住。
    let key = loop {
        let n = prompt::positive_int(
            "建系视位写入 current_state.json 的 poses 编号",
            free_key,
            prompt::Eof::Fallback,
        )?;
        let k = n.to_string();
        if !keys.contains(&k) {
            break k;
        }
        let desc = crate::execution::get_pose_entry(&cfg.paths.current_state_json, &k)
            .ok()
            .flatten()
            .map(|e| if e.name.is_empty() { "未命名".to_string() } else { e.name })
            .unwrap_or_else(|| "读取不出来".to_string());
        println!("[建系] poses[{k}] 已存在（{desc}），覆盖后原来那条就没了");
        if prompt::confirm("确认覆盖这条记录？", false, prompt::Eof::Fallback)? {
            break k;
        }
        println!("[建系] 换一个没被占用的编号");
    };
    let entry = crate::execution::PoseEntry {
        name: "工作面建系视位".to_string(),
        joint: Some(q_view),
        rel_pose: Some(crate::vision::iso_to_pose7(&f_p)),
        note: format!("2.4 建系记录（rel_pose 为 T_f_p，plane_id={plane_id}）"),
        created: crate::public::utils::now_stamp(),
    };
    // 面已经落盘了，这一条失败只告警：不能让"记视位"把建系结果整体判失败。
    match crate::execution::save_pose_entry(&cfg.paths.current_state_json, &key, entry) {
        Ok(()) => println!(
            "[建系] 建系视位已写入 current_state.json 的 poses[\"{key}\"]（`r {key}` 可回到这个视位）"
        ),
        Err(e) => println!("[建系] 警告：建系视位没写进 current_state.json：{e:#}"),
    }

    // 预览叠加（可选显示件）：把新建的工作面坐标系与浅网格画到实时预览上。
    // 只影响网页画面，不影响建系结果；没内参或没人连着预览时静默跳过。
    if let Some(intr) = cfg.vision.camera.intrinsics.as_ref() {
        let mut ov = crate::vision::overlay::Overlay::new();
        ov.axes = crate::vision::overlay::axes_from(&t_ci_p, 30.0, intr);
        ov.segments =
            crate::vision::overlay::grid_from(&t_ci_p, (-60.0, 140.0), (-60.0, 140.0), 20.0, intr);
        crate::vision::overlay::set(ov);
    }
    println!("[建系] 下一步：3.2 工作面状态识别（把圆孔变成工作点）");
    Ok(())
}

/// 四项稳定性判据（附录 F §4.4）：返回不通过的项，空 = 通过。
///
/// 建系（2.4）与视位样本（2.5）共用这一份，避免两条线各写一套阈值。
fn check_stats(cfg: &AppConfig, stats: &PlaneStats) -> Vec<String> {
    let mut problems = Vec::new();
    if stats.frames < cfg.vision.plane.min_frames {
        problems.push(format!(
            "帧数不足（{} < {}）",
            stats.frames, cfg.vision.plane.min_frames
        ));
    }
    if stats.spread_mm > cfg.vision.plane.spread_mm {
        problems.push(format!(
            "平移极差过大（{:.3} > {:.3}mm）",
            stats.spread_mm, cfg.vision.plane.spread_mm
        ));
    }
    if stats.spread_deg > cfg.vision.plane.spread_deg {
        problems.push(format!(
            "姿态极差过大（{:.3} > {:.3}°）",
            stats.spread_deg, cfg.vision.plane.spread_deg
        ));
    }
    if stats.rms_px > cfg.vision.plane.rms_px {
        problems.push(format!(
            "重投影 rms 过大（{:.3} > {:.3}px）",
            stats.rms_px, cfg.vision.plane.rms_px
        ));
    }
    problems
}

/// 反解并写 `plane.calib`：优先 6 参数刚体，退化到 3 参数只旋转。
///
/// 分级口径（[`crate::vision::stitch::grade`]）：样本够、`cond` 达标、残差小 → `mode = 6, usable = true`；
/// 否则退回 `mode = 3, usable = false`，此时它只能当诊断，**不参与外推修正**。
/// 9 参数（刚体 + 非刚体项）本轮尚未实现拟合，`k_t` / `k_s` 先落 0。
fn refresh_calib(cfg: &AppConfig, plane: &mut PlaneRecord, ics: &[(Iso, Iso)]) {
    if ics.len() < cfg.vision.stitch.c_min_batches {
        return;
    }
    let now = crate::public::utils::fmt_local(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    );
    // 先试 9 参数（刚体 + 三个非刚体形状项）：形状函数要手眼与内参，缺一就跳过。
    if let (Some(intr), Some(f_c)) = (
        cfg.vision.camera.intrinsics.as_ref(),
        cfg.vision
            .camera
            .to_flange
            .as_ref()
            .and_then(|p| pose7_to_iso(p).ok()),
    ) {
        if let Some(terms) = crate::vision::stitch::shape_terms(ics, &f_c, intr) {
            if let Some(c9) = crate::vision::stitch::fit_c9(ics, &terms) {
                let (mode9, usable9) = crate::vision::stitch::grade9(
                    c9.n,
                    c9.c6.cond,
                    c9.residual_deg,
                    c9.k,
                    cfg.vision.stitch.grade_residual_deg,
                );
                if mode9 == 9 {
                    let rot = c9
                        .c6
                        .as_iso()
                        .map(|i| {
                            let a = i.rotation.scaled_axis();
                            [a.x.to_degrees(), a.y.to_degrees(), a.z.to_degrees()]
                        })
                        .unwrap_or([0.0; 3]);
                    println!(
                        "[样本] 反解：9 参数，旋转 ({:.3},{:.3},{:.3})°，平移 ({:.2},{:.2},{:.2})mm，k=({:.2}mm, {:.3}, {:.3})，cond {:.4}，残差 {:.3}°/{:.2}mm → 可外推",
                        rot[0],
                        rot[1],
                        rot[2],
                        c9.c6.t_c.x,
                        c9.c6.t_c.y,
                        c9.c6.t_c.z,
                        c9.k[0],
                        c9.k[1],
                        c9.k[2],
                        c9.c6.cond,
                        c9.residual_deg,
                        c9.c6.residual_mm
                    );
                    plane.calib = Some(PlaneCalib {
                        n: c9.n,
                        mode: 9,
                        usable: usable9,
                        rot_deg: rot,
                        trans_mm: [c9.c6.t_c.x, c9.c6.t_c.y, c9.c6.t_c.z],
                        cond: c9.c6.cond,
                        residual_deg: c9.residual_deg,
                        k_t: c9.k[0],
                        k_s: c9.k[1],
                        k_e: c9.k[2],
                        created: now.clone(),
                    });
                    return;
                }
                println!(
                    "[样本] 9 参数不达标（残差 {:.3}°，k=({:.2}, {:.3}, {:.3})）→ 退回 6 参数",
                    c9.residual_deg, c9.k[0], c9.k[1], c9.k[2]
                );
            }
        }
    }
    if let Some(c6) = crate::vision::stitch::fit_c6(ics) {
        let loo = crate::vision::stitch::loo_c6(ics);
        let (mode, usable) = crate::vision::stitch::grade(
            c6.n,
            c6.cond,
            c6.residual_deg,
            cfg.vision.stitch.grade_residual_deg,
            loo.as_ref(),
        );
        let rot = c6
            .as_iso()
            .map(|i| {
                let a = i.rotation.scaled_axis();
                [a.x.to_degrees(), a.y.to_degrees(), a.z.to_degrees()]
            })
            .unwrap_or([0.0; 3]);
        println!(
            "[样本] 反解：{} 参数，旋转 ({:.3},{:.3},{:.3})°，平移 ({:.2},{:.2},{:.2})mm，cond {:.4}，残差 {:.3}°/{:.2}mm → {}",
            mode,
            rot[0],
            rot[1],
            rot[2],
            c6.t_c.x,
            c6.t_c.y,
            c6.t_c.z,
            c6.cond,
            c6.residual_deg,
            c6.residual_mm,
            if usable { "可外推" } else { "只作诊断" }
        );
        if let Some(l) = loo.as_ref() {
            println!(
                "[样本] 留一验证（{} 折）：预测 {:.3}°/{:.2}mm vs 不修正 {:.3}°/{:.2}mm → {}",
                l.n,
                l.pred_deg,
                l.pred_mm,
                l.base_deg,
                l.base_mm,
                if l.pred_deg <= l.base_deg && l.pred_mm <= l.base_mm {
                    "优于基线"
                } else {
                    "不优于基线"
                }
            );
        }
        if !usable {
            let only_loo = loo
                .as_ref()
                .map(|l| l.pred_deg > l.base_deg || l.pred_mm > l.base_mm)
                .unwrap_or(false);
            if only_loo {
                println!("[样本] 不可外推：留一预测不优于基线（残差小只是拟合了已有样本）——按当前视位实测，别开外推。");
            } else {
                println!("[样本] 不可外推：样本数 / 可观测性 / 残差不达标——换更多姿态轴重采，别靠加样本数。");
            }
        }
        plane.calib = Some(PlaneCalib {
            n: c6.n,
            mode,
            usable,
            rot_deg: rot,
            trans_mm: [c6.t_c.x, c6.t_c.y, c6.t_c.z],
            cond: c6.cond,
            residual_deg: c6.residual_deg,
            k_t: 0.0,
            k_s: 0.0,
            k_e: 0.0,
            created: now.clone(),
        });
        return;
    }
    if let Some(c3) = crate::vision::stitch::estimate_handeye_rot(ics) {
        println!(
            "[样本] 反解：3 参数（只旋转），旋转 ({:.3},{:.3},{:.3})°，cond {:.4}，残差 {:.3}° → 只作诊断",
            c3.rot_deg[0], c3.rot_deg[1], c3.rot_deg[2], c3.cond, c3.residual_deg
        );
        println!(
            "[样本] 最弱约束方向（基准视位法兰系）({:.2},{:.2},{:.2})：视位组绕这根轴几乎没转过时，该方向的误差不可观测",
            c3.blind_axis[0], c3.blind_axis[1], c3.blind_axis[2]
        );
        if c3.cond < 1e-3 {
            println!(
                "[样本] cond {:.2e} < 1e-3：不可观测已成立，请让法兰绕这根轴多转几次再采。",
                c3.cond
            );
        }
        plane.calib = Some(PlaneCalib {
            n: c3.n,
            mode: 3,
            usable: false,
            rot_deg: c3.rot_deg,
            trans_mm: [0.0; 3],
            cond: c3.cond,
            residual_deg: c3.residual_deg,
            k_t: 0.0,
            k_s: 0.0,
            k_e: 0.0,
            created: now,
        });
    }
}

/// 2.5 工作面视位样本：换个视位再建一次面，**只记录、不覆盖**落盘的工作面。
///
/// 用途有两个：把"同一个面在不同视位看起来差多少"攒下来（`plane.batches`），
/// 以及在样本足够时反解手眼误差的旋转分量（`plane.calib`）。
///
/// 与 [`run_calib`] 的**唯一区别**是它不改 `plane_id`、不写 `t_b_p`——所以不会让点表作废，
/// 也不能用来"修面"：面真的偏了仍然要重做 2.4。
///
/// 判据与 2.4 完全同一套（[`check_stats`]），不过就不记录。
pub fn run_batch_sample(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    let (mut file, base) = require_plane(cfg)?;
    println!();
    println!("== 2.5 工作面视位样本（重解平面，只记录不覆盖）==");
    let (plane_id, base_fk, n_before) = {
        let p = file.plane.as_ref().context("工序文件里没有 plane")?;
        (p.plane_id.clone(), p.t_b_f, p.batches.len())
    };
    println!("[样本] 基准 plane_id={plane_id}，已有样本 {n_before} 个");
    if base_fk.is_none() {
        println!("[样本] 这条记录没有建系视位的 FK（旧版）：样本照样记，反解手眼要等重做一次 2.4。");
    }

    // ---- 采集与判据：与 2.4 同一套 ----
    let f_c = pose7_to_iso(
        &cfg.vision
            .camera
            .to_flange
            .context("手眼未标定：请先做 2.2")?,
    )?;
    offer_reset_to_pose(cfg, robot)?;
    let want = cfg.vision.plane.frames.max(3);
    camera::ensure_preview_source(cfg);
    // 曝光自适应：与 2.4 同一套判据（基准面建系同样靠棋盘格检出）。
    // 扫不出来不中止：手动模式下人就在旁边，可以自己换位姿或调光。
    let _exposure_guard = crate::vision::exposure::best_effort(
        cfg,
        "——若这一帧也检不出，请挪板/换位姿/调光后重来",
    );
    let samples = {
        let mut src = camera::take_source().context("相机没打开（先做 2.1 内参，确保相机可用）")?;
        let r = collect_frames(&mut *src, cfg, want);
        camera::put_source(src);
        r?
    };
    ensure!(
        !samples.is_empty(),
        "一帧都没检出棋盘格：请把标定板放平、调光后再试"
    );
    let (t_ci_p, stats) = average_and_stats(&samples);
    println!(
        "[样本] 帧数 {}（≥{}），平移极差 {:.3}mm（≤{:.3}），姿态极差 {:.3}°（≤{:.3}），rms {:.3}px（≤{:.3}）",
        stats.frames,
        cfg.vision.plane.min_frames,
        stats.spread_mm,
        cfg.vision.plane.spread_mm,
        stats.spread_deg,
        cfg.vision.plane.spread_deg,
        stats.rms_px,
        cfg.vision.plane.rms_px
    );
    let problems = check_stats(cfg, &stats);
    if !problems.is_empty() {
        crate::vision::overlay::clear();
        println!("[样本] 判据不过，**不记录**：");
        for p in &problems {
            println!("  - {p}");
        }
        println!("[样本] 换位姿时姿态要变、但幅度别太大；静止 1s 后重来。");
        return Ok(());
    }

    // ---- 本视位的平面与相对基准的差 ----
    let q_view = crate::execution::read_robot_state(robot)?;
    let mut solver = KinematicsSolver::new()?;
    // 与建系同源：都用控制器上报的法兰位姿（真值），不用自算 FK。
    let (t_b_f, _from_ctrl) =
        crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q_view)?;
    let t_b_p_i = t_b_f * f_c * t_ci_p;
    let delta = crate::vision::stitch::delta_between(&base, &t_b_p_i);
    let (d_mm, d_deg) = crate::vision::stitch::describe(&delta);
    println!("[样本] 本视位相对基准：平移 {d_mm:.2}mm、旋转 {d_deg:.3}°");
    if d_mm > 5.0 || d_deg > 1.0 {
        println!("[样本] 注意：这个差已超出小量假设，反解只能当参考；换位姿幅度收小一点更准。");
    }

    // ---- 追加样本 + 反解手眼旋转 ----
    let max_batches = cfg.vision.stitch.max_batches.max(1);
    let mut ics: Vec<(Iso, Iso)> = Vec::new();
    {
        let plane = file.plane.as_mut().context("工序文件里没有 plane")?;
        plane.batches.push(PlaneBatch {
            batch_id: format!("b{}", crate::public::utils::now_stamp()),
            t_b_p: crate::vision::iso_to_pose7(&t_b_p_i),
            t_b_f: crate::vision::iso_to_pose7(&t_b_f),
            frames: stats.frames,
            spread_mm: stats.spread_mm,
            spread_deg: stats.spread_deg,
            rms_px: stats.rms_px,
            created: crate::public::utils::fmt_local(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
            ),
            holes: Vec::new(),
        });
        while plane.batches.len() > max_batches {
            plane.batches.remove(0);
        }

        if let Some(fk0) = base_fk {
            if let Ok(f0) = pose7_to_iso(&fk0) {
                ics.push((f0, base));
            }
            // 拟合前按采集时的 rms 门过滤：`outlier_rms_px` 以上的批次（如 rms 0.695 的坏帧）不进 C6——
        // 实测它们能把残差从 0.5° 抬到 1.3°，而正常帧是 0.09~0.23px。
        for b in plane
            .batches
            .iter()
            .filter(|b| b.frames > 0 && b.rms_px <= cfg.vision.plane.outlier_rms_px)
        {
                if let (Ok(f), Ok(p)) = (pose7_to_iso(&b.t_b_f), pose7_to_iso(&b.t_b_p)) {
                    ics.push((f, p));
                }
            }
        }
        refresh_calib(cfg, plane, &ics);
    }
    crate::planning::work::save_for(cfg, &file)?;
    println!(
        "[样本] 已写入 {}（累计样本 {} 个）",
        cfg.paths.process_targets_json,
        file.plane.as_ref().map(|p| p.batches.len()).unwrap_or(0)
    );
    println!("[样本] 下一步：3.2 工作面状态识别（本批会自动与历史批做重叠校准）");
    Ok(())
}

/// 2.5（自动）工作面视位样本：按**视位样本表**走一圈，每个位姿重解一次面。
///
/// 与手动 [`run_batch_sample`] 的区别只在"谁来走位姿"：自动走
/// `auto_sample_deltas_rad()`（13 个手眼位姿 + 8 个深度 / roll / 径向激励，共 21 个，
/// 为 9 参 `G(T)` 预留可辨识档位），每个位姿停稳后取一组多帧平均观测，走完回起始位姿。
///
/// **判据比手动松一档**：自动模式只判"成帧数 ≥ 3 且重投影 rms ≤ `vision.plane.rms_px`"，
/// 不统计帧间极差（`average_observation` 只回平均后的位姿，没有逐帧样本），
/// 所以落盘的 `spread_*` 记 0。要严格的帧间极差就用手动 2.5。
///
/// 每采到一个位姿就落盘一次：中途出事，已采的样本不丢。
pub fn run_auto_samples(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    crate::vision::ensure_calibrated(cfg)?;
    let (mut file, base) = require_plane(cfg)?;
    println!();
    println!("== 2.5 工作面视位样本（自动遍历：位姿表同手眼自动标定）==");
    let (plane_id, base_fk, n_before) = {
        let p = file.plane.as_ref().context("工序文件里没有 plane")?;
        (p.plane_id.clone(), p.t_b_f, p.batches.len())
    };
    println!("[样本] 基准 plane_id={plane_id}，已有样本 {n_before} 个");
    if base_fk.is_none() {
        println!("[样本] 这条记录没有建系视位的 FK（旧版）：样本照样记，反解手眼要等重做一次 2.4。");
    }

    let f_c = pose7_to_iso(
        &cfg.vision
            .camera
            .to_flange
            .context("手眼未标定：请先做 2.2")?,
    )?;
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .context("内参未标定：请先做 2.1")?;
    let save_dir = crate::vision::evidence_dir(cfg, "plane_auto");
    // 取证目录建不出来不该挡住标定（标定结果本身会落盘到校准目录），但不能静默：
    // 现场复盘时"没有截图"必须能追到"目录建失败"而不是以为程序没拍。
    if let Err(e) = std::fs::create_dir_all(&save_dir) {
        println!(
            "[平面标定] 警告：取证目录 {} 创建失败（{}），本次不保存自动采样的截图",
            save_dir.display(),
            e
        );
    }

    let src = camera::src_slot();
    // 曝光自适应：自动遍历要走 21 个位姿，开跑前先保证"当前位姿能检出板"。
    // 扫不出来不中止——后面的位姿退让（退向起始位姿）会兜底。
    let _exposure_guard = crate::vision::exposure::best_effort(
        cfg,
        "，靠后续的位姿退让兜底",
    );
    // 先把板居中并摆正（有内参 + 手眼，走完整的 PnP 档）
    if let Err(e) = crate::vision::center::auto_center(
        cfg,
        robot,
        src,
        Some(&intr),
        15.0,
        2.0,
        cfg.vision.center.max_iters.max(1),
    ) {
        println!("[居中] 跳过：{e}");
    }
    let deltas = crate::vision::auto_calib::auto_sample_deltas_rad();
    let q0 = crate::execution::read_robot_state(robot)?;
    println!(
        "\n[样本] 起始关节（deg）：{}",
        crate::vision::auto_calib::joint_str(&q0)
    );
    println!("[样本] 开跑前请确认：板摆平、落在画面中央、不反光——自动遍历不会替你做这一步。");
    crate::vision::auto_calib::check_limits(&q0, &deltas)?;

    let mut solver = KinematicsSolver::new()?;
    let (mut ok, mut skipped) = (0usize, 0usize);
    for (k, dlt) in deltas.iter().enumerate() {
        let mut got: Option<((Iso, usize, f64), Iso)> = None;
        // 视野自适应：先按 100% 幅度走；看不到板就缩到 2/3，再不行 1/3，还不行放弃这个位姿。
        //
        // 缩的是**关节增量的幅度**（`dlt` 同时含平移与旋转），`div` 越小位置越贴近起始位姿
        // `q0`，所以这三档本质是**退向起点**——与"沿光轴后退"不是一回事：后者是把相机
        // 从工件上拉开、退到 `q0` 之外，那是复位流程 `reset::search_back_step` 的做法
        // （目标丢了才用）。这里板是固定不动的，退到起点就够了。
        for (stage, div) in [(0usize, 1.0f64), (1, 2.0 / 3.0), (2, 1.0 / 3.0)] {
            let mut target = q0;
            for j in 0..6 {
                target[j] += dlt[j] * div;
            }
            if stage > 0 {
                println!(
                    "  [退让 {}/3] 上一档看不到板，退回到起始位姿的 {}% 处",
                    stage,
                    (div * 100.0).round() as i32
                );
            }
            println!(
                "[位姿 {}/{}] 目标（deg）：{}",
                k + 1,
                deltas.len(),
                crate::vision::auto_calib::joint_str(&target)
            );
            crate::execution::wait_until_target_reached(robot, target, &cfg.execution)?;
            std::thread::sleep(std::time::Duration::from_millis(
                crate::vision::auto_calib::HANDEYE_SETTLE_MS,
            ));
            let q = crate::execution::read_robot_state(robot)?;
            // 与建系同源：都用控制器上报的法兰位姿（真值），不用自算 FK。
            let (t_b_f, _from_ctrl) =
                crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)?;
            let obs = {
                let mut g = src.lock().map_err(|_| anyhow::anyhow!("相机锁中毒"))?;
                let s = g.as_mut().context("相机被占用（来源未就绪）")?;
                crate::vision::average_observation(
                    &mut **s,
                    &cfg.vision.target,
                    &intr,
                    cfg.vision.plane.auto_frames.max(3),
                    Some((&save_dir, k + 1)),
                    &cfg.vision.camera.depth,
                )?
            };
            if let Some(o) = obs {
                got = Some((o, t_b_f));
                break;
            }
        }
        let Some(((t_ci_p, used, rms), t_b_f)) = got else {
            println!("  [放弃] 三档都检不出板（100% / 67% / 33%），跳过这个位姿");
            skipped += 1;
            continue;
        };
        if used < 3 || rms > cfg.vision.plane.rms_px {
            println!(
                "  [跳过] 判据不过：成帧 {used}，rms {rms:.2}px（≤{:.2}）",
                cfg.vision.plane.rms_px
            );
            skipped += 1;
            continue;
        }
        // **软门**：rms 没到硬失败（1.0px），但超过 `outlier_rms_px` 的帧足以污染 C6——
        // 实测（EXP-42/45）rms 0.5~0.7px 的坏帧会把 `fit_c6` 残差从 0.5° 抬到 1.3°，
        // 正常帧是 0.09~0.23px。这类帧不写入样本，只打印。
        if rms > cfg.vision.plane.outlier_rms_px {
            println!(
                "  [跳过] rms {rms:.2}px 超过软门 {:.2}px（能检出但会污染 C6，EXP-42/45）",
                cfg.vision.plane.outlier_rms_px
            );
            skipped += 1;
            continue;
        }
        let t_b_p_i = t_b_f * f_c * t_ci_p;
        let d = crate::vision::stitch::delta_between(&base, &t_b_p_i);
        let (dm, dd) = crate::vision::stitch::describe(&d);
        // **离群门**：板在采集期间固定，任何视位都该贴近建系基准。实测正常帧 0.9~4.9mm，
        // 坏帧（如 `img_010`）到 10mm——这类样本进 C6 会把残差与留一一起带坏。
        if dm > cfg.vision.plane.outlier_mm || dd > cfg.vision.plane.outlier_deg {
            println!(
                "  [跳过] 离群：相对基准 {dm:.2}mm / {dd:.3}°（门 {:.1}mm / {:.2}°）",
                cfg.vision.plane.outlier_mm, cfg.vision.plane.outlier_deg
            );
            skipped += 1;
            continue;
        }
        println!("  平面 OK（{used} 帧，rms {rms:.2}px），相对基准 {dm:.2}mm / {dd:.3}°");

        {
            let plane = file.plane.as_mut().context("工序文件里没有 plane")?;
            let max_batches = cfg.vision.stitch.max_batches.max(1);
            plane.batches.push(PlaneBatch {
                batch_id: format!("b{}", crate::public::utils::now_stamp()),
                t_b_p: crate::vision::iso_to_pose7(&t_b_p_i),
                t_b_f: crate::vision::iso_to_pose7(&t_b_f),
                frames: used,
                spread_mm: 0.0,
                spread_deg: 0.0,
                rms_px: rms,
                created: crate::public::utils::fmt_local(
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0),
                ),
                holes: Vec::new(),
            });
            while plane.batches.len() > max_batches {
                plane.batches.remove(0);
            }
        }
        crate::planning::work::save_for(cfg, &file)?;
        ok += 1;
    }

    println!("\n[回位] 回到起始位姿 ...");
    crate::execution::wait_until_target_reached(robot, q0, &cfg.execution)?;

    // ---- 反解手眼旋转：与手动 2.5 同一套 ----
    {
        let plane = file.plane.as_mut().context("工序文件里没有 plane")?;
        let mut ics: Vec<(Iso, Iso)> = Vec::new();
        if let Some(fk0) = base_fk {
            if let Ok(f0) = pose7_to_iso(&fk0) {
                ics.push((f0, base));
            }
        }
        // 拟合前按采集时的 rms 门过滤：`outlier_rms_px` 以上的批次（如 rms 0.695 的坏帧）不进 C6——
        // 实测它们能把残差从 0.5° 抬到 1.3°，而正常帧是 0.09~0.23px。
        for b in plane
            .batches
            .iter()
            .filter(|b| b.frames > 0 && b.rms_px <= cfg.vision.plane.outlier_rms_px)
        {
            if let (Ok(f), Ok(p)) = (pose7_to_iso(&b.t_b_f), pose7_to_iso(&b.t_b_p)) {
                ics.push((f, p));
            }
        }
        refresh_calib(cfg, plane, &ics);
    }
    crate::planning::work::save_for(cfg, &file)?;
    println!(
        "[样本] 完成：采集 {ok} 个、跳过 {skipped} 个；累计样本 {} 个",
        file.plane.as_ref().map(|p| p.batches.len()).unwrap_or(0)
    );
    println!("[样本] 下一步：3.2 工作面状态识别（本批会自动与历史批做重叠校准）");
    Ok(())
}

/// 列出 `poses`，问用户要不要先复位到某个建系视位。
fn offer_reset_to_pose(cfg: &AppConfig, robot: &Arc<Mutex<JakaA5>>) -> Result<()> {
    let state_file = &cfg.paths.current_state_json;
    let Ok(state) = crate::execution::load_state_file(state_file) else {
        return Ok(());
    };
    if state.poses.is_empty() {
        return Ok(());
    }
    let keys: Vec<String> = state.poses.keys().cloned().collect();
    println!("[建系] 可选建系视位（current_state.json 的 poses）：{}", keys.join(", "));
    let ans = prompt::line("先把机械臂复位到哪个视位？（回车 = 不动，直接在当前位姿建系）: ").unwrap_or_default();
    let ans = ans.trim();
    if ans.is_empty() {
        return Ok(());
    }
    let Some(entry) = crate::execution::get_pose_entry(state_file, ans)? else {
        println!("[建系] poses[\"{ans}\"] 不存在，改在当前位姿建系");
        return Ok(());
    };
    let Some(q) = entry.joint else {
        println!("[建系] poses[\"{ans}\"] 没有 joint，无法复现该视位；请在当前位姿建系");
        return Ok(());
    };
    println!("[建系] 运动到 poses[\"{ans}\"] ...");
    robot.lock_ok().set_scale(0.1);
    let r = crate::execution::wait_until_target_reached(robot, q, &cfg.execution);
    robot.lock_ok().set_scale(cfg.execution.global_scale);
    r?;
    println!("[建系] 已到位，静止 1s 后开始采图");
    std::thread::sleep(std::time::Duration::from_secs(1));
    Ok(())
}

/// 逐帧检测，返回 `(T_ci_p, rms)`。
fn collect_frames(
    src: &mut dyn crate::vision::frame::FrameSource,
    cfg: &AppConfig,
    want: usize,
) -> Result<Vec<(Iso, f64)>> {
    let mut out = Vec::with_capacity(want);
    let max_try = (want * 6).max(60);
    for _ in 0..max_try {
        let Some(frame) = src.grab()? else { continue };
        match detect::detect_and_solve(&frame, cfg)? {
            Some((t_ci_p, _n, rms)) => out.push((t_ci_p, rms)),
            None => continue,
        }
        if out.len() >= want {
            break;
        }
    }
    Ok(out)
}

/// 多帧平均 + 稳定性统计（与 `average_observation` 同口径）。
fn average_and_stats(samples: &[(Iso, f64)]) -> (Iso, PlaneStats) {
    let n = samples.len();
    // 平移：中位数剔野（>5mm）后算术平均
    let mut ts: Vec<na::Vector3<f64>> = samples.iter().map(|(s, _)| s.translation.vector).collect();
    let med = median_vec(&ts);
    ts.retain(|t| (t - med).norm() <= 5.0);
    if ts.is_empty() {
        ts.push(med);
    }
    let mean_t = ts.iter().fold(na::Vector3::zeros(), |a, b| a + b) / ts.len() as f64;

    // 姿态：按与首帧点积为正对齐后分量平均、归一化
    let base = samples[0].0.rotation.quaternion().coords;
    let mut acc = na::Vector4::zeros();
    for (s, _) in samples {
        let q = s.rotation.quaternion().coords;
        if q.dot(&base) < 0.0 {
            acc -= q;
        } else {
            acc += q;
        }
    }
    let rot = na::UnitQuaternion::from_quaternion(na::Quaternion::from(acc.normalize()));
    let avg = Iso::from_parts(na::Translation3::from(mean_t), rot);

    // 统计：平移极差（取最大轴）、姿态极差（相对首帧角度）、rms 平均
    let mut spread_mm = 0.0_f64;
    for k in 0..3 {
        let vals: Vec<f64> = samples.iter().map(|(s, _)| s.translation.vector[k]).collect();
        let (lo, hi) = vals
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
        spread_mm = spread_mm.max(hi - lo);
    }
    let mut spread_deg = 0.0_f64;
    for (s, _) in samples {
        let d = (base.dot(&s.rotation.quaternion().coords) / (base.norm() * s.rotation.quaternion().coords.norm()))
            .clamp(-1.0, 1.0);
        spread_deg = spread_deg.max(d.acos().to_degrees());
    }
    let rms_px = samples.iter().map(|(_, r)| *r).sum::<f64>() / n as f64;

    (
        avg,
        PlaneStats {
            frames: n,
            spread_mm,
            spread_deg,
            rms_px,
        },
    )
}

fn median_vec(v: &[na::Vector3<f64>]) -> na::Vector3<f64> {
    let mut out = na::Vector3::zeros();
    for k in 0..3 {
        let mut c: Vec<f64> = v.iter().map(|x| x[k]).collect();
        c.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[k] = c[c.len() / 2];
    }
    out
}

/// 供 3.2 / 4.3 复用：工序文件里已有工作面时，直接拿 `T_b_p`。
pub fn require_plane(cfg: &AppConfig) -> Result<(ProcessFile, Iso)> {
    let file = crate::planning::work::load_for_update(cfg)?;
    let iso = crate::planning::work::plane_iso(&file)?;
    Ok((file, iso))
}
