//! 多视位**原始深度**采集（一次性工具）：机械臂按球面视位表走位，每个视位落盘 `N` 帧
//! 相机原始 `uint16` 深度（不降噪、不裁剪、不缩放），供后续离线实验（单视位 / 多视位 /
//! STL 绝对精度）使用。
//!
//! # 视位表
//!
//! 直接复用生产 `multiview_observe::orbital_targets`：第 1 个视位 = 进入时的当前位姿（不动），
//! 之后 8 个 = 绕"第一视位点云域中心"按 **上→右→下→左、每方向先 10° 后 20°** 倾斜
//! （球心来自第一视位点云，先按生产 `depth_cloud_from_camera` 采一次算出）。
//!
//! # 用法
//!
//! ```text
//! _mv_raw_capture.exe [每视位帧数=60] [输出根目录] [场景标注]
//! ```
//!
//! 默认帧数 60；输出根目录默认 `E:\06.project_Code\_analysis\R33_analyze_20261217_04`；
//! 场景标注默认 "室内日光灯场景"。每个视位写一个子目录 `view_<k>_<label>/`：
//! `frame_000.bin..`（uint16 小端、行优先、`depth_w×depth_h`）、`frame_XXX_gray.bmp`（首/中/末帧灰度）、
//! `timestamps.csv`；根目录 `meta.json` 汇总：场景标注、内参、每视位的标签/关节/相机位姿/深度中位/帧数。
//!
//! 机械臂走完后无论成败都回到进入时的初始位姿。

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::json;

use my_arm_app::config::config;
use my_arm_app::execution::{read_robot_state, wait_until_target_reached};
use my_arm_app::planning::work::load_for_update;
use my_arm_app::planning::KinematicsSolver;
use my_arm_app::public::session;
use my_arm_app::vision::multiview_observe::{cloud_center_mm, orbital_targets};
use my_arm_app::vision::{flange_pose_prefer_controller, iso_to_pose7, pose7_to_iso};

/// 视位标签（orbital_targets 返回的顺序：上10、上20、右10、右20、下10、下20、左10、左20）。
const VIEW_LABELS: [&str; 9] = [
    "初始", "上10", "上20", "右10", "右20", "下10", "下20", "左10", "左20",
];

const WARMUP_FRAMES: usize = 10;

fn joint_str(q: &[f64; 6]) -> String {
    q.iter()
        .enumerate()
        .map(|(i, v)| format!("J{}={:.2}", i + 1, v.to_degrees()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_gray_bmp(path: &Path, src: &[u8], w: usize, h: usize) -> std::io::Result<()> {
    if src.len() < w * h || w == 0 || h == 0 {
        return Ok(());
    }
    let row = w.div_ceil(4) * 4;
    let data_size = row * h;
    let file_size = 14 + 40 + 1024 + data_size;
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(14u32 + 40 + 1024).to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&256u32.to_le_bytes());
    out.extend_from_slice(&256u32.to_le_bytes());
    for i in 0..256u32 {
        out.push(i as u8);
        out.push(i as u8);
        out.push(i as u8);
        out.push(0);
    }
    for y in (0..h).rev() {
        out.extend_from_slice(&src[y * w..y * w + w]);
        out.resize(out.len() + (row - w), 0);
    }
    std::fs::write(path, out)
}

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|x| x.as_millis())
        .unwrap_or(0)
}

/// 一帧深度打「中位视距」（只看 100~3000mm 的有效值），用于核对视距。
fn median_z(d: &[u16], n: usize) -> Option<f64> {
    let mut v: Vec<f64> = d
        .iter()
        .take(n)
        .map(|&r| r as f64 * my_arm_app::vision::frame::DEPTH_UNIT_MM)
        .filter(|&z| (100.0..=3000.0).contains(&z))
        .collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

/// 旧口径球心：初始光轴与工作面（`p` 系 z=0）的交点（空场/无工件时用）。
fn optical_axis_center(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
    q0: &[f64; 6],
    t_b_p: [f64; 7],
    f_c: &my_arm_app::vision::Iso,
) -> Result<nalgebra::Vector3<f64>> {
    let mut solver = KinematicsSolver::new()?;
    let (t_b_f0, _) = flange_pose_prefer_controller(robot, &mut solver, q0)?;
    let t_b_c0 = t_b_f0 * f_c;
    let cam0 = t_b_c0.translation.vector;
    let axis = t_b_c0.rotation * nalgebra::Vector3::z();
    let t_b_p_iso = pose7_to_iso(&t_b_p)?;
    let n = t_b_p_iso.rotation * nalgebra::Vector3::z();
    let denom = axis.dot(&n);
    if denom.abs() > 1e-6 {
        let s = (t_b_p_iso.translation.vector - cam0).dot(&n) / denom;
        if s > 0.0 {
            return Ok(cam0 + axis * s);
        }
    }
    Ok(t_b_p_iso.translation.vector)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want_frames: usize = args.first().and_then(|s| s.trim().parse().ok()).unwrap_or(60).max(1);
    let out_root = PathBuf::from(
        args.get(1)
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04".to_string()),
    );
    let scene_note = args
        .get(2)
        .cloned()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "室内日光灯场景".to_string());

    let cfg = config();
    let stamp = my_arm_app::public::utils::now_stamp();
    let outdir = out_root.join(format!("mv_raw_indoor_daylight_{stamp}"));
    std::fs::create_dir_all(&outdir)?;
    println!("[采集] 场景标注：{scene_note}");
    println!("[采集] 每视位帧数：{want_frames}");
    println!("[采集] 输出目录：{}", outdir.display());

    let robot = session::robot()?;
    let q0 = read_robot_state(&robot)?;
    println!("[采集] 初始关节（deg）：{}", joint_str(&q0));
    let work = load_for_update(&cfg)?;
    let base = work
        .plane
        .clone()
        .context("process_targets.json 里没有工作面（先做 2.4 建系 / 3.2 建面）")?;
    let t_b_p = base.t_b_p;
    let to_flange = cfg
        .vision
        .camera
        .to_flange
        .as_ref()
        .context("手眼未标定（config.json vision.camera.to_flange 为空）")?;
    let f_c = pose7_to_iso(to_flange)?;
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .context("config 里没有内参：请先做 2.1")?;

    // ---- 球心：优先用第一视位点云域中心（与生产 run_auto 同口径）；空场/无工件时退回
    //      「初始光轴与工作面（p 系 z=0）的交点」——空场没有工件，台阶判据选不出域，
    //      depth_cloud_from_camera 会直接报错，但球面视位表仍然需要一个转动中心。 ----
    println!("[采集] 先按生产口径取第一视位点云（算球心）…");
    let mut center_src = "第一视位点云域中心";
    let center = match my_arm_app::vision::surface_scan::depth_cloud_from_camera(&cfg, &robot, t_b_p) {
        Ok(scan0) => match cloud_center_mm(&scan0.points) {
            Some(c) => {
                println!(
                    "[采集] 球心（第一视位点云域中心，b 系 mm）：({:.1}, {:.1}, {:.1})，点云 {} 点",
                    c.x, c.y, c.z, scan0.points.len()
                );
                c
            }
            None => {
                println!("[采集] ⚠ 第一视位点云为空 → 球心退回『初始光轴与工作面交点』");
                center_src = "初始光轴与工作面交点（点云为空）";
                optical_axis_center(&robot, &q0, t_b_p, &f_c)?
            }
        },
        Err(e) => {
            println!(
                "[采集] ⚠ 第一视位取不到点云（{}）→ 球心退回『初始光轴与工作面交点』（空场/无工件属正常）",
                format!("{e:#}").lines().next().unwrap_or("")
            );
            center_src = "初始光轴与工作面交点（第一视位无点云）";
            optical_axis_center(&robot, &q0, t_b_p, &f_c)?
        }
    };
    println!(
        "[采集] 球心（{center_src}，b 系 mm）：({:.1}, {:.1}, {:.1})",
        center.x, center.y, center.z
    );

    let targets = orbital_targets(&cfg, &robot, &q0, &center)?;
    anyhow::ensure!(
        targets.len() == 8,
        "球面视位表只返回 {} 个（期望 8 个）：标签可能错位，停止采集（看上面被跳过的位姿原因）",
        targets.len()
    );

    let mut plan: Vec<(String, [f64; 6])> = vec![("初始".to_string(), q0)];
    for (i, &t) in targets.iter().enumerate() {
        plan.push((VIEW_LABELS[i + 1].to_string(), t));
    }

    // ---- 相机源 ----
    // 不能在这里 `open_source` 再开一次流：上面的 `depth_cloud_from_camera` 已通过
    // `camera::ensure_preview_source` 打开了流并归还到预览槽，重复开会报
    // `Hardware D2C cannot be toggled while any video sensor stream is active`。
    // 直接从槽位取回那一个已打开的源来采帧，采完原样还回槽位。
    my_arm_app::vision::camera::ensure_preview_source(&cfg);
    let mut src = my_arm_app::vision::camera::take_source()
        .context("相机源槽位为空：ensure_preview_source 之后仍拿不到源")?;
    println!("[采集] 相机：{}", src.describe());
    let mut warm = 0usize;
    for _ in 0..WARMUP_FRAMES {
        if src.grab()?.is_some() {
            warm += 1;
        }
    }
    println!("[采集] 预热丢弃前 {warm}/{WARMUP_FRAMES} 帧");

    let t_all = Instant::now();
    let mut views_json: Vec<serde_json::Value> = Vec::new();
    let mut result: Result<()> = Ok(());
    'views: for (k, (label, target)) in plan.iter().enumerate() {
        let step: Result<()> = (|| -> Result<()> {
            if k > 0 {
                println!(
                    "[采集] 移动到视位 {}/{}：{} → {}",
                    k + 1,
                    plan.len(),
                    label,
                    joint_str(target)
                );
                wait_until_target_reached(&robot, *target, &cfg.execution)?;
                std::thread::sleep(Duration::from_millis(1000));
            } else {
                println!("[采集] 视位 1/{}：初始（不动）", plan.len());
            }
            let q_now = read_robot_state(&robot)?;
            let mut solver = KinematicsSolver::new()?;
            let (t_b_f, _from_ctrl) = flange_pose_prefer_controller(&robot, &mut solver, &q_now)?;
            let t_b_ci = t_b_f * f_c;

            let vdir = outdir.join(format!("view_{k:02}_{label}"));
            std::fs::create_dir_all(&vdir)?;
            let t_view = Instant::now();
            let mut saved = 0usize;
            let mut dropped = 0usize;
            let mut rows: Vec<(usize, u128, f64)> = Vec::with_capacity(want_frames);
            let (mut dw, mut dh) = (0usize, 0usize);
            let mut p50s: Vec<f64> = Vec::new();
            for i in 0..want_frames {
                let Some(f) = src.grab()? else {
                    dropped += 1;
                    continue;
                };
                let Some(d) = &f.depth else {
                    dropped += 1;
                    continue;
                };
                let (fw, fh) = (f.depth_w as usize, f.depth_h as usize);
                if fw == 0 || fh == 0 || d.len() < fw * fh {
                    dropped += 1;
                    continue;
                }
                if dw == 0 {
                    dw = fw;
                    dh = fh;
                }
                if fw != dw || fh != dh {
                    dropped += 1;
                    continue;
                }
                // 原始 uint16 小端、行优先，逐位照抄（不做任何处理）
                let mut bytes = Vec::with_capacity(dw * dh * 2);
                for &v in d.iter().take(dw * dh) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                std::fs::write(vdir.join(format!("frame_{saved:03}.bin")), &bytes)?;
                // 首/中/末帧灰度图：核对深度图与场景的对应
                if saved == 0 || saved == want_frames / 2 || saved + 1 == want_frames {
                    let _ = write_gray_bmp(
                        &vdir.join(format!("frame_{saved:03}_gray.bmp")),
                        &f.gray,
                        f.w as usize,
                        f.h as usize,
                    );
                }
                rows.push((saved, unix_ms(), t_view.elapsed().as_secs_f64() * 1000.0));
                if saved % 10 == 0 || saved + 1 == want_frames {
                    if let Some(z) = median_z(d, dw * dh) {
                        p50s.push(z);
                    }
                }
                saved += 1;
                if (i + 1) % 10 == 0 || i + 1 == want_frames {
                    println!("    视位 {k}（{label}）：{}/{} 帧（丢弃 {dropped}）", i + 1, want_frames);
                }
            }
            anyhow::ensure!(saved > 0, "视位 {k}（{label}）一帧深度都没采到");
            // timestamps.csv
            let mut csv = String::from("frame_index,t_unix_ms,t_rel_ms\n");
            for (i, ms, rel) in &rows {
                csv.push_str(&format!("{i},{ms},{rel:.3}\n"));
            }
            std::fs::write(vdir.join("timestamps.csv"), csv)?;
            let p50 = if p50s.is_empty() {
                0.0
            } else {
                p50s.iter().sum::<f64>() / p50s.len() as f64
            };
            println!(
                "[采集] 视位 {k}（{label}）完成：深度 {dw}x{dh}，{saved} 帧（丢 {dropped}），耗时 {:.1}s，中位视距 {p50:.1}mm",
                t_view.elapsed().as_secs_f64()
            );
            views_json.push(json!({
                "view": k,
                "label": label,
                "dir": format!("view_{k:02}_{label}"),
                "target_joint_rad": target.to_vec(),
                "actual_joint_rad": q_now.to_vec(),
                "t_b_f_pose7_mm": iso_to_pose7(&t_b_f),
                "t_b_ci_pose7_mm": iso_to_pose7(&t_b_ci),
                "depth_w": dw,
                "depth_h": dh,
                "frames_saved": saved,
                "frames_dropped": dropped,
                "frames_requested": want_frames,
                "depth_median_mm": p50,
            }));
            Ok(())
        })();
        if let Err(e) = step {
            println!("[采集] ⚠ 视位 {k}（{label}）失败：{e:#}");
            result = Err(e);
            break 'views;
        }
    }
    // 源还回槽位（与生产 depth_cloud_from_camera 的归还口径一致）
    my_arm_app::vision::camera::put_source(src);

    // ---- 无论成败都回初始位姿 ----
    println!("[采集] 回到初始位姿：{}", joint_str(&q0));
    let back = wait_until_target_reached(&robot, q0, &cfg.execution);
    match &back {
        Ok(()) => println!("[采集] 已回到初始位姿"),
        Err(e) => println!("[采集] ⚠ 回初始位姿失败：{e:#}"),
    }

    // ---- 总 meta.json（即使中途失败也把已采到的视位写下来）----
    let meta = json!({
        "tag": "multiview_raw_indoor_daylight",
        "scene_note": scene_note,
        "captured_at_stamp": stamp,
        "captured_at_unix_ms": unix_ms(),
        "frames_per_view_requested": want_frames,
        "depth_format": "uint16 little-endian row-major, depth_w x depth_h, raw camera output (D2C aligned to color grid, no filtering); value unit = 0.1 mm (multiply by DEPTH_UNIT_MM=0.1), 0=invalid",
        "intrinsics": intr,
        "color_w": cfg.vision.camera.width,
        "color_h": cfg.vision.camera.height,
        "depth_stream_request_w": cfg.vision.camera.depth.stream_width,
        "depth_stream_request_h": cfg.vision.camera.depth.stream_height,
        "to_flange_pose7_mm": to_flange,
        "t_b_p_pose7_mm": t_b_p,
        "q0_initial_joint_rad": q0.to_vec(),
        "sphere_center_b_mm": [center.x, center.y, center.z],
        "sphere_center_note": "第一视位点云各轴中位数（生产 cloud_center_mm）；空场/无工件时退回初始光轴与工作面交点",
        "sphere_center_source": center_src,
        "view_order_note": "view_00=初始位姿(不动)；view_01..08=上10,上20,右10,右20,下10,下20,左10,左20（orbital_targets 顺序）",
        "elapsed_s": t_all.elapsed().as_secs_f64(),
        "views": views_json,
    });
    std::fs::write(outdir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    println!("[采集] meta 已写：{}", outdir.join("meta.json").display());
    println!("[采集] 完成 {} 个视位，总耗时 {:.1}s", views_json.len(), t_all.elapsed().as_secs_f64());
    result?;
    back?;
    Ok(())
}
