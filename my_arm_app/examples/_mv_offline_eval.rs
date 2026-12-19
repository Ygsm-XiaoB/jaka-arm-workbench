//! 多视位**离线**对比实验（生产流程外）：读 `_mv_raw_capture` 落盘的原始深度数据，
//! 在生产函数之外重建各视位点云，并导出三组结果：
//!   组 1 `single`   —— 单视位（只取第一视位/初始视位）；
//!   组 2 `filtered` —— 多视位、**不合格视位不进融合**（与第一视位一致性超限的剔除）；
//!   组 3 `all`      —— 多视位、全部视位进融合。
//!
//! 每个视位用生产 `depth_cloud_from_frames`（时域降噪 → 基准面高度 → 台阶/域 → 反投影），
//! 数据来自 60 帧原始深度（时域段取前 `temporal_segments × frames_per_segment` 帧）。
//! 一致性口径与生产 `multiview_observe::check_view_consistency` 相同：
//! 中位中心距 ≤ 25mm 且 5%~95% 分位包围盒三轴跨度比 ∈ [1/2, 2]。
//!
//! 产物（输出目录）：
//!   before/view_XX_points.csv      各视位融合前点云（b 系 mm + σ̂ mm）
//!   before/consistency.csv         各视位一致性判定
//!   group1_single/ group2_filtered/ group3_all/：
//!     merged_points.csv / surface.json（NURBS 控制网+节点+域+fit 统计）/ diag.txt
//!   diag/                         各视位时域降噪诊断图（depth_smooth_*.png，生产函数写出）
//!
//! 用法：`_mv_offline_eval.exe <数据目录> [输出目录]`

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use my_arm_app::config::{config, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::multiview_observe::fuse_views_diag;
use my_arm_app::vision::surface_scan::{depth_cloud_from_frames, from_points_weighted, DepthScan};
use my_arm_app::vision::{pose7_to_iso, Frame};

const CONSIST_CENTROID_MM: f64 = 25.0;
const CONSIST_BBOX_RATIO: f64 = 2.0;

fn load_view(root: &Path, dir: &str) -> Result<Vec<Frame>> {
    let mut frames = Vec::new();
    for i in 0..600usize {
        let p = root.join(dir).join(format!("frame_{i:03}.bin"));
        if !p.exists() {
            break;
        }
        let bytes = std::fs::read(&p).with_context(|| format!("读 {}", p.display()))?;
        let n = bytes.len() / 2;
        let mut d = Vec::with_capacity(n);
        for ch in bytes.chunks_exact(2) {
            d.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        let (dw, dh) = ((n as f64).sqrt().round() as u32, 0u32);
        // 1280×800（宽度取文件头约定：先按 1280 算高度）
        let dw0 = 1280u32;
        let dh0 = (n as u32) / dw0;
        let _ = (dw, dh);
        frames.push(Frame {
            seq: i as u64,
            t_host: Instant::now(),
            gray: Vec::new(),
            w: 1280,
            h: 800,
            depth: Some(d),
            depth_w: dw0,
            depth_h: dh0,
            color: None,
        });
    }
    Ok(frames)
}

struct Stat {
    center: [f64; 3],
    span: [f64; 3],
}

fn cloud_stat(pts: &[nalgebra::Vector3<f64>]) -> Option<Stat> {
    if pts.is_empty() {
        return None;
    }
    let q = |mut v: Vec<f64>, f: f64| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let i = (((v.len() - 1) as f64) * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let axis = |get: fn(&nalgebra::Vector3<f64>) -> f64| -> (f64, f64, f64) {
        let v: Vec<f64> = pts.iter().map(|p| get(p) * 1000.0).collect();
        (q(v.clone(), 0.5), q(v.clone(), 0.05), q(v, 0.95))
    };
    let (cx, x0, x1) = axis(|p| p.x);
    let (cy, y0, y1) = axis(|p| p.y);
    let (cz, z0, z1) = axis(|p| p.z);
    Some(Stat {
        center: [cx, cy, cz],
        span: [x1 - x0, y1 - y0, z1 - z0],
    })
}

fn write_points(path: &Path, pts: &[nalgebra::Vector3<f64>], sigma: Option<&[f32]>) -> Result<()> {
    let mut s = String::from("x_mm,y_mm,z_mm,sigma_mm\n");
    for (i, p) in pts.iter().enumerate() {
        let sg = sigma.and_then(|v| v.get(i)).copied().unwrap_or(f32::NAN);
        s.push_str(&format!(
            "{:.3},{:.3},{:.3},{:.3}\n",
            p.x * 1000.0,
            p.y * 1000.0,
            p.z * 1000.0,
            sg
        ));
    }
    std::fs::write(path, s).with_context(|| format!("写 {}", path.display()))
}

fn surface_json(s: &Surface, views: &[String], diag: &str) -> Value {
    let p0 = s.patches.first();
    let fit = p0.map(|p| {
        json!({
            "n": p.fit.n,
            "rms_mm": p.fit.rms_mm,
            "rms_body_mm": p.fit.rms_body_mm,
            "mean_signed_mm": p.fit.mean_signed_mm,
            "outlier_frac": p.fit.outlier_frac,
        })
    });
    let nurbs = p0.and_then(|p| p.nurbs.as_ref()).map(|nb| {
        json!({
            "deg": nb.deg,
            "knots_u": nb.knots_u,
            "knots_v": nb.knots_v,
            "ctrl": nb.ctrl.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
        })
    });
    let pdom = p0.map(|p| json!({"domain": p.domain, "frame": p.frame}));
    json!({
        "views": views,
        "diag": diag,
        "n_patches": s.patches.len(),
        "fit": fit,
        "nurbs": nurbs,
        "patch_frame_domain": pdom,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(
        args.get(0)
            .cloned()
            .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803".to_string()),
    );
    let out = PathBuf::from(
        args.get(1)
            .cloned()
            .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803".to_string()),
    );
    let gate: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    my_arm_app::vision::multiview_observe::set_fuse_sigma_gate_mm(gate);
    println!("[离线] 融合低可信点 σ̂ 门限：{gate:.2} mm（0 = 关闭）");
    std::fs::create_dir_all(out.join("before"))?;
    std::fs::create_dir_all(out.join("diag"))?;
    for g in ["group1_single", "group2_filtered", "group3_all"] {
        std::fs::create_dir_all(out.join(g))?;
    }
    println!("[离线] 数据目录：{}", root.display());
    println!("[离线] 输出目录：{}", out.display());

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root.join("meta.json"))?)?;
    let scene = meta["scene_note"].as_str().unwrap_or("?").to_string();
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let mut cfg = (*config()).clone();
    cfg.vision.camera.intrinsics = Some(intr);
    cfg.paths.vision_calib_dir = out.join("diag").to_string_lossy().into_owned();
    println!("[离线] 场景：{scene}");

    let views = meta["views"].as_array().context("meta.views 非数组")?.clone();
    let mut scans: Vec<DepthScan> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    let mut stats: Vec<Stat> = Vec::new();
    for v in &views {
        let dir = v["dir"].as_str().context("view.dir")?.to_string();
        let label = v["label"].as_str().unwrap_or("?").to_string();
        let pose: [f64; 7] = serde_json::from_value(v["t_b_ci_pose7_mm"].clone())?;
        let t_b_ci = pose7_to_iso(&pose)?;
        let frames = load_view(&root, &dir)?;
        anyhow::ensure!(frames.len() >= 15, "视位 {dir} 只有 {} 帧（不足 15 帧时域段）", frames.len());
        let mut it = frames.into_iter();
        let t0 = Instant::now();
        let scan = depth_cloud_from_frames(&cfg, t_b_ci, t_b_p, None, move || it.next(), || {})
            .with_context(|| format!("视位 {dir} 重建点云失败"))?;
        let st = cloud_stat(&scan.points).context("点云为空")?;
        println!(
            "[离线] {dir}（{label}）：{} 点，σ̂ 长度 {}，用时 {:.1}s，中心 ({:.1},{:.1},{:.1})，跨度 {:.1}/{:.1}/{:.1}",
            scan.points.len(),
            scan.point_sigma_mm.len(),
            t0.elapsed().as_secs_f64(),
            st.center[0],
            st.center[1],
            st.center[2],
            st.span[0],
            st.span[1],
            st.span[2]
        );
        write_points(
            &out.join("before").join(format!("{dir}_points.csv")),
            &scan.points,
            Some(&scan.point_sigma_mm),
        )?;
        labels.push(format!("{dir}"));
        stats.push(st);
        scans.push(scan);
    }

    // ---- 一致性判定（与生产同口径：相对第一视位）----
    let mut csv = String::from("view,label,center_x_mm,center_y_mm,center_z_mm,span_x_mm,span_y_mm,span_z_mm,centroid_diff_mm,ratio_x,ratio_y,ratio_z,consistent\n");
    let mut consistent: Vec<bool> = vec![true; scans.len()];
    for i in 0..scans.len() {
        let s0 = &stats[0];
        let si = &stats[i];
        let dc = ((si.center[0] - s0.center[0]).powi(2)
            + (si.center[1] - s0.center[1]).powi(2)
            + (si.center[2] - s0.center[2]).powi(2))
        .sqrt();
        let r: Vec<f64> = (0..3)
            .map(|a| if s0.span[a] > 1e-6 { si.span[a] / s0.span[a] } else { 1.0 })
            .collect();
        let ok = dc <= CONSIST_CENTROID_MM
            && r.iter().all(|&x| x <= CONSIST_BBOX_RATIO && x >= 1.0 / CONSIST_BBOX_RATIO);
        consistent[i] = ok;
        csv.push_str(&format!(
            "{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{}\n",
            labels[i],
            views[i]["label"].as_str().unwrap_or("?"),
            si.center[0],
            si.center[1],
            si.center[2],
            si.span[0],
            si.span[1],
            si.span[2],
            dc,
            r[0],
            r[1],
            r[2],
            if ok { "yes" } else { "NO" }
        ));
    }
    std::fs::write(out.join("before").join("consistency.csv"), &csv)?;
    println!("[离线] 一致性判定：");
    print!("{csv}");

    // ---- 组 1：单视位（只取第一视位）----
    let s0 = &scans[0];
    let w0: Option<Vec<f64>> = if s0.point_sigma_mm.len() == s0.points.len() && !s0.points.is_empty() {
        let raw: Vec<f64> = s0
            .point_sigma_mm
            .iter()
            .map(|&sg| {
                let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                1.0 / (sg * sg + 0.25)
            })
            .collect();
        let m = raw.iter().sum::<f64>() / raw.len() as f64;
        Some(raw.into_iter().map(|x| x / m.max(1e-12)).collect())
    } else {
        None
    };
    let single = from_points_weighted(&scans[0].points, w0.as_deref(), t_b_p, "p_offline", "m_offline", "depth")
        .context("单视位拟合失败")?;
    write_points(&out.join("group1_single").join("merged_points.csv"), &scans[0].points, Some(&scans[0].point_sigma_mm))?;
    std::fs::write(
        out.join("group1_single").join("surface.json"),
        serde_json::to_string_pretty(&surface_json(&single, &labels[..1], "单视位（第一视位）"))?,
    )?;
    std::fs::write(out.join("group1_single").join("diag.txt"), "单视位（第一视位）\n")?;
    println!(
        "[离线] 组1 single：面片 {}，fit {:?}",
        single.patches.len(),
        single.patches.first().map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.outlier_frac))
    );

    // ---- 组 3：多视位（全部融合）----
    let (pts3, s3, diag3) = fuse_views_diag(&scans, t_b_p).context("组3 融合失败")?;
    write_points(&out.join("group3_all").join("merged_points.csv"), &pts3, None)?;
    std::fs::write(
        out.join("group3_all").join("surface.json"),
        serde_json::to_string_pretty(&surface_json(&s3, &labels, &diag3))?,
    )?;
    std::fs::write(out.join("group3_all").join("diag.txt"), &diag3)?;
    println!(
        "[离线] 组3 all（{} 视位）：融合点 {}，fit {:?}",
        scans.len(),
        pts3.len(),
        s3.patches.first().map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.outlier_frac))
    );

    // ---- 组 2：多视位（不合格视位不进融合）----
    let kept_labels: Vec<String> = (0..scans.len()).filter(|&i| consistent[i]).map(|i| labels[i].clone()).collect();
    let kept: Vec<DepthScan> = scans.into_iter().enumerate().filter(|(i, _)| consistent[*i]).map(|(_, x)| x).collect();
    let (pts2, s2, diag2) = fuse_views_diag(&kept, t_b_p).context("组2 融合失败")?;
    write_points(&out.join("group2_filtered").join("merged_points.csv"), &pts2, None)?;
    std::fs::write(
        out.join("group2_filtered").join("surface.json"),
        serde_json::to_string_pretty(&surface_json(&s2, &kept_labels, &diag2))?,
    )?;
    std::fs::write(out.join("group2_filtered").join("diag.txt"), &diag2)?;
    println!(
        "[离线] 组2 filtered（{} 视位：{:?}）：融合点 {}，fit {:?}",
        kept.len(),
        kept_labels,
        pts2.len(),
        s2.patches.first().map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.outlier_frac))
    );

    // ---- 汇总 json ----
    let summary = json!({
        "scene": scene,
        "data_dir": root.to_string_lossy(),
        "consistent": consistent,
        "fuse_sigma_gate_mm": gate,
        "views": labels,
        "consistency_rule": "centroid_diff <= 25mm and bbox span ratio in [1/2,2] vs view 0",
        "group1_single": {"views": [labels[0]], "fit": single.patches.first().map(|p| json!({"n":p.fit.n,"rms_mm":p.fit.rms_mm,"rms_body_mm":p.fit.rms_body_mm,"outlier_frac":p.fit.outlier_frac}))},
        "group2_filtered": {"views": kept_labels, "fit": s2.patches.first().map(|p| json!({"n":p.fit.n,"rms_mm":p.fit.rms_mm,"rms_body_mm":p.fit.rms_body_mm,"outlier_frac":p.fit.outlier_frac}))},
        "group3_all": {"views": labels, "fit": s3.patches.first().map(|p| json!({"n":p.fit.n,"rms_mm":p.fit.rms_mm,"rms_body_mm":p.fit.rms_body_mm,"outlier_frac":p.fit.outlier_frac}))},
    });
    std::fs::write(out.join("summary.json"), serde_json::to_string_pretty(&summary)?)?;
    println!("[离线] 完成：{}", out.display());
    Ok(())
}
