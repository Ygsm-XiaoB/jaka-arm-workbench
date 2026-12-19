//! `2 基础标定`：2.1 内参 / 2.2 手眼 / 2.3 工具 / 2.4 基准面 / 2.5 视位样本 / 2.6 工件定位。
//!
//! 2.4 只建**基准面** `T_b_p`（建模坐标系），不涉及工件实际形状；工件的表面形状由 `3.2`
//! 工作面识别给出，点位由 `3.3` 给出。三者分开是因为变更频率不同：
//! 基准面几乎不动、工件形状换型号才变、工件位置每换一件就变。
//!
//! 2.4 与 3.2 都**连同点位一起落 `process_targets.json`**，不单独出 `work_plane.json`：
//! `plane_id` / `surface_id` 一改，点表必然同步作废。
//!
//! 各项都要机械臂（入口都先取 `session::robot()`）；相机按需打开、命令后恢复。

use crate::config::config;
use crate::vision::camera;
use crate::public::menu::{Menu, back_hint};
use crate::public::prompt;
use crate::public::session;

pub fn menu() -> anyhow::Result<()> {
    Menu::new("基础标定")
        .item("1", "内参标定（手动 / 自动 / 从目录回放）")
        .item("2", "手眼标定（1 手动 / 2 自动）")
        .item("3", "工具标定（4/6 点 + 独立校验）")
        .item("4", "基准面标定（建 T_b_p，只定基准面；工作面由 3.2 建）")
        .item("5", "工作面视位样本（重解平面，只记录不覆盖；给跨视位校准攒数据）")
        .item("6", "工件定位（换件：按实测 (u,v) 搬点表；面与 t_b_p 不动）")
        .hint(back_hint())
        .run(|key, _args| match key {
            "1" => {
                intrinsics()?;
                Ok(false)
            }
            "2" => {
                handeye()?;
                Ok(false)
            }
            "3" => {
                tool_calib()?;
                Ok(false)
            }
            "4" => {
                work_plane()?;
                Ok(false)
            }
            "5" => {
                work_plane_sample()?;
                Ok(false)
            }
            "6" => {
                work_localize()?;
                Ok(false)
            }
            "0" | "q" | "quit" | "exit" => Ok(true),
            other => {
                println!("未知命令：{other}");
                Ok(false)
            }
        })
}

/// 2.1 内参：手动 / 自动 / 从目录回放（三条并列）。
///
/// 回放**默认取最新一次 `calib_*` 目录**：现场最常见的用法是"图早就拍好了，只是想换个参数
/// 再标一轮"，不该逼人重走一遍十几分钟的摆位；实测一份 14 张图回放只要一两秒。
fn intrinsics() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    let latest = crate::vision::calib_menu::latest_calib_dir(&cfg);
    println!();
    println!("内参标定：");
    println!("  1 手动（人工摆位，回车采集）");
    println!("  2 自动（机械臂自己遍历位姿表）");
    match &latest {
        Some(p) => println!("  3 从目录回放（默认最新：{}）", p.display()),
        None => println!("  3 从目录回放（vision_calib_dir 下还没有 calib_* 目录）"),
    }
    let choice = prompt::line("请选择 [1/2/3，回车=1]: ").unwrap_or_default().trim().to_string();
    camera::ensure_preview_source(&cfg);
    let result = match choice.as_str() {
        "2" => crate::vision::calib_menu::cmd_calib_intrinsics(
            &cfg,
            &robot,
            crate::vision::calib_menu::Drive::Auto,
        ),
        "3" => {
            // 默认最新目录，也允许当场输入别的路径（回放不需要相机，但要它从槽里让开）
            let dir = match &latest {
                Some(p) => prompt::line(&format!("  回放目录（回车 = {}）: ", p.display())),
                None => prompt::line("  回放目录: "),
            }
            .unwrap_or_default()
            .trim()
            .to_string();
            crate::vision::calib_menu::cmd_calib_replay(&cfg, &robot, &dir)
        }
        _ => crate::vision::calib_menu::cmd_calib_intrinsics(
            &cfg,
            &robot,
            crate::vision::calib_menu::Drive::Manual,
        ),
    };
    // 相机按需打开：命令前确保有源，命令后恢复（见 public/camera.rs）
    camera::ensure_preview_source(&cfg);
    result
}

/// 2.2 手眼：手动 / 自动（自动会顺带用上已标定的内参）。
fn handeye() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    println!();
    println!("手眼标定：1 手动（人工移动机械臂） / 2 自动（机械臂自己遍历位姿表）");
    let drive = crate::vision::calib_menu::ask_drive("标定方式");
    camera::ensure_preview_source(&cfg);
    let result = crate::vision::calib_menu::cmd_handeye_menu(&cfg, &robot, None, drive);
    camera::ensure_preview_source(&cfg);
    result
}

/// 2.3 工具：4/6 点标定 + 校验（实现早已在 `tool::menu`，这里只是搬入口）。
fn tool_calib() -> anyhow::Result<()> {
    let robot = session::robot()?;
    crate::tool::menu::run(&robot)
}

/// 2.4 基准面标定。
fn work_plane() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    crate::vision::plane::run_calib(&cfg, &robot)
}

/// 2.6 工件定位：同形状工件换件时，用若干特征点解**当前工件位姿** `t_b_w_now`。
///
/// 特征点 = 库里的 `points[]`（`(u,v)` 在建面时的 `p` 系）+ 现场实测的同一批 `(u,v)`。
/// 三点起做 **6 自由度 Kabsch**（位置 / 高度 / 倾斜一次解完），残差判"是不是同一件"。
///
/// **点位与面片一个数都不用改**：轨迹生成与识别都走 `Surface::t_b_p_now()`——
/// 它把"建面时那套点与面"整体搬到新工件位置（`t_b_w_now · t_b_w⁻¹ · t_b_p`）。
/// 这样换件不需要重识别全部点位，3 个特征点就够。
fn work_localize() -> anyhow::Result<()> {
    use anyhow::Context;
    use nalgebra as na;

    let cfg = config();
    let mut file = crate::planning::work::load_for_update(&cfg)?;
    let mut surface = file
        .plane
        .clone()
        .context("工序文件里还没有 surface：请先做 2.4（及 3.2）")?;
    if file.points.len() < 3 {
        anyhow::bail!(
            "点表里只有 {} 个点，配准至少要 3 个：请先跑 3.3 识别",
            file.points.len()
        );
    }
    println!();
    println!("== 2.6 工件定位（解当前工件位姿 t_b_w_now）==");
    println!(
        "现有面 surface_id={}（{} 片），点位 {} 个；本次只解工件位姿，点位与面片不动",
        if surface.surface_id.is_empty() { "（未建）" } else { surface.surface_id.as_str() },
        surface.patches.len(),
        file.points.len()
    );
    println!("点表示例（id / u / v / 类型）：");
    for p in file.points.iter().take(8) {
        println!("  {:<6} u={:>9.2} v={:>9.2} {}", p.id, p.u_mm, p.v_mm, p.kind);
    }

    // 两套点都在 `p` 系（米）：
    // - 库点 → 工件系 `w0`（建面时的工件系）：`T_w0_p · P_p`
    // - 实测点 → 基座：`T_b_p · P_p`
    // Kabsch 解出的 `T` 就是**当前工件位姿** `t_b_w_now`（`w0` 系 → `b`）。
    let t_b_p_m = surface.t_b_p_iso()?.to_m().into_inner();
    let t_b_w0_m = surface.t_b_w_iso()?.to_m().into_inner();
    let t_w0_p = t_b_w0_m.inverse() * t_b_p_m;
    let mut src: Vec<na::Vector3<f64>> = Vec::new();
    let mut dst: Vec<na::Vector3<f64>> = Vec::new();
    let mut used: Vec<String> = Vec::new();
    for k in 0..3 {
        let id = loop {
            let s = prompt::line(&format!("第 {} 个点的 id: ", k + 1))
                .unwrap_or_default()
                .trim()
                .to_string();
            if file.points.iter().any(|p| p.id == s) && !used.contains(&s) {
                break s;
            }
            println!("  找不到（或重复）`{s}`，请重输");
        };
        let p = file.points.iter().find(|q| q.id == id).expect("已校验存在");
        let (mu, mv) = (p.u_mm, p.v_mm);
        // 抄错一个数**不能静默回落旧值**：回落等于把"这次实测"变成"和建面时一模一样"，
        // 该点的观测差被抹成 0，Kabsch 照样解出一个残差很小的错误位姿。
        // 所以解析失败就重问（`prompt::number`），只有 EOF 才按取消返回。
        let mu_now = prompt::number(
            &format!("  第 {} 个点 `{id}` 当前实测 u（mm，从 3.3 日志抄）", k + 1),
            mu,
            prompt::Eof::Cancel,
        )?;
        let mv_now = prompt::number(
            &format!("  第 {} 个点 `{id}` 当前实测 v（mm，从 3.3 日志抄）", k + 1),
            mv,
            prompt::Eof::Cancel,
        )?;
        let p0 = surface.point_at(mu, mv)?.point;
        let p1 = surface.point_at(mu_now, mv_now)?.point;
        src.push(t_w0_p.transform_point(&na::Point3::from(p0)).coords);
        dst.push(t_b_p_m.transform_point(&na::Point3::from(p1)).coords);
        used.push(id);
    }

    let (t_b_w_now_m, rms_mm, rot_deg) = crate::planning::surface::register(&src, &dst)?;
    println!(
        "[定位] 当前工件位姿：残差 rms {rms_mm:.3}mm / 旋转 {rot_deg:.3}°（3 点定 6 自由度，第 4 点起超定）"
    );
    anyhow::ensure!(
        rms_mm <= 0.3 && rot_deg <= 1.0,
        "残差 rms {rms_mm:.3}mm / 旋转 {rot_deg:.3}° 超限（0.3mm / 1.0°）：这不是同形状工件，\
         或 (u,v) 抄错了。请重做 3.2 建面并重新识别点位"
    );
    if !prompt::confirm(
        "确认写入当前工件位姿？（点位与面片不会改动，4.3 生成时自动带上这个修正）",
        false,
        prompt::Eof::Fallback,
    )
    .unwrap_or(false)
    {
        println!("[定位] 已取消，文件未改动");
        return Ok(());
    }
    let mut iso_mm = t_b_w_now_m;
    iso_mm.translation.vector *= 1000.0;
    surface.t_b_w_now = Some(crate::vision::iso_to_pose7(&iso_mm));
    surface.datum = Some(crate::planning::surface::Datum {
        kind: "manual".to_string(),
        ids: used,
    });
    file.plane = Some(surface);
    crate::planning::work::save_for(&cfg, &file)?;
    println!(
        "[定位] 已写入 `t_b_w_now`（{}）；点位 / 观测 / 面片均未改动",
        cfg.paths.process_targets_json
    );
    Ok(())
}

/// 2.5 工作面视位样本：手动换位姿 / 自动遍历（位姿表同手眼自动标定）。
fn work_plane_sample() -> anyhow::Result<()> {
    let cfg = config();
    let robot = session::robot()?;
    println!();
    println!("视位样本：1 手动（自己换位姿，一次一个） / 2 自动（按位姿表走一圈 21 个位姿，~2 分钟）");
    let choice = prompt::line("请选择 [1/2，回车=1]: ")
        .unwrap_or_default()
        .trim()
        .to_string();
    camera::ensure_preview_source(&cfg);
    let result = match choice.as_str() {
        "2" => crate::vision::plane::run_auto_samples(&cfg, &robot),
        _ => crate::vision::plane::run_batch_sample(&cfg, &robot),
    };
    camera::ensure_preview_source(&cfg);
    result
}
