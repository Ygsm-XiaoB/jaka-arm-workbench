//! R34 实机离线模拟：把本机实机采集的深度帧按固定视位重复送入生产多视位流程
//! （`multiview_observe::summarize` / `fuse_views`），验证程序能否输出各视位与融合结果。
//! 仅用于仿真实验目录；不进入生产运行路径，也不使用真值。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::{multiview_observe, surface_scan, Frame};
use std::path::Path;
use std::time::Instant;

/// 本机两组实机工件采集（同一马鞍面工件的新/旧视位；数据目录仅有此工件实采 + 空场/白板）。
const DATASETS: [(&str, &str); 2] = [
    ("新视位", r"E:\98.大肥鱼工作室\信号分析与处理大作业\数据\depth_with_screw_20261212_164437"),
    ("旧视位", r"E:\98.大肥鱼工作室\信号分析与处理大数据作业\数据\depth_with_screw_20261212_154900"),
];

fn load_frames(root: &Path, n: usize) -> Result<(Vec<Vec<u16>>, usize, usize)> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("meta.json"))?)?;
    let w = meta["depth_width"].as_u64().unwrap_or(1280) as usize;
    let h = meta["depth_height"].as_u64().unwrap_or(800) as usize;
    let mut names: Vec<String> = std::fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string()))
        .filter(|n| n.starts_with("frame_") && n.ends_with(".bin"))
        .collect();
    names.sort();
    let mut frames = Vec::new();
    for name in names.iter().take(n) {
        let b = std::fs::read(root.join(name))?;
        let mut v = Vec::with_capacity(w * h);
        for c in b.chunks_exact(2) {
            v.push(u16::from_le_bytes([c[0], c[1]]));
        }
        if v.len() == w * h {
            frames.push(v);
        }
    }
    Ok((frames, w, h))
}

pub fn r34real(out: &Path) -> Result<String> {
    let cfg_arc = config::config();
    let mut cfg = (*cfg_arc).clone();
    cfg.vision.screw.mask_enable = false;
    let diag = out.join("diag");
    std::fs::create_dir_all(&diag)?;
    cfg.paths.vision_calib_dir = diag.to_string_lossy().to_string();
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let iso = my_arm_app::public::geom::pose7_to_iso(&t_b_p)?;
    let mut report = String::new();
    for (tag, root) in DATASETS {
        let root_fixed = root.replace("大数据作业", "大作业");
        let root = Path::new(&root_fixed);
        let (frames, w, h) = load_frames(root, 15)?;
        report.push_str(&format!("\n== {}：{}（{} 帧 {}×{}）==\n", tag, root.display(), frames.len(), w, h));
        let nframes = frames.len();
        let mut scans: Vec<surface_scan::DepthScan> = Vec::new();
        for slot in 0..multiview_observe::VIEW_COUNT {
            let mut k = 0usize;
            let scan = surface_scan::depth_cloud_from_frames(
                &cfg,
                iso,
                t_b_p,
                None,
                || {
                    if k >= nframes {
                        return None;
                    }
                    let f = Frame {
                        seq: k as u64,
                        t_host: Instant::now(),
                        gray: Vec::new(),
                        w: w as u32,
                        h: h as u32,
                        depth: Some(frames[k].clone()),
                        depth_w: w as u32,
                        depth_h: h as u32,
                        color: None,
                    };
                    k += 1;
                    Some(f)
                },
                || {},
            )?;
            let s = multiview_observe::summarize(&scan, slot, "固定视位(实机数据重复)", t_b_p);
            let line = format!(
                "  #{} {}：点 {}，σ̂ P50/P90 {:.2}/{:.2} mm，飞点 {:.1}%，有效 {:.1}%，拟合 {}（n={}，rms {:.3} / 主体 {:.3} mm，离群 {:.1}%）\n",
                s.index + 1, s.label, s.points, s.sigma_p50_mm, s.sigma_p90_mm, s.flyer_pct, s.valid_pct, s.fit_path, s.fit_n, s.fit_rms_mm, s.fit_body_mm, s.fit_outlier_pct
            );
            report.push_str(&line);
            scans.push(scan);
        }
        match multiview_observe::fuse_views_diag(&scans, t_b_p) {
            Ok((pts, surf, diag)) => {
                report.push_str(&format!("  [融合诊断-{}] {}\n", tag, diag));
                if let Some(p) = surf.patches.first() {
                    report.push_str(&format!(
                        "  [融合-{}] {} 视位（σ̂自适应硬剔除+等权网格融合）→ {} 点 → {} 拟合：n={}，rms {:.3} mm，主体 {:.3} mm，偏置 {:+.3} mm，离群 {:.1}%\n",
                        tag, scans.len(), pts.len(), if p.nurbs.is_some() { "全局NURBS" } else { "二次隐式" }, p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.mean_signed_mm, p.fit.outlier_frac * 100.0
                    ));
                }
            }
            Err(e) => report.push_str(&format!("  [融合-{}] 失败：{e:#}\n", tag)),
        }
    }
    std::fs::write(out.join("real_multiview_report.txt"), &report)?;
    Ok(report)
}
