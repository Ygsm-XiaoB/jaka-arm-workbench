//! λ（NURBS 曲率正则化 `nurbs_curv_k`）的**在线代理指标**试验（生产 `src/` 不改）。
//!
//! 目标：不依赖 STL 真值，判断"λ 取多少"才不至于让面在域外失控。
//! 做法：一次进程内重建 9 个视位点云，然后对 λ ∈ {0, 3, 5, 10} 分别：
//!   - 全量融合 + 拟合 → `full.json`（内部 rms/body + NURBS）
//!   - 留一视位（LOVO）：留出第 i 个视位，用其余 8 个融合拟合 → `lovo_XX.json`
//! LOVO 的留出视位点到面残差由 `eval_lam_proxy.py` 用 NURBS 求值计算，作为"绝对精度代理"。
//!
//! 用法：`_lam_proxy.exe <数据目录> <输出目录>`
//! 产物：`proxy.json`、`lam{0,3,5,10}/full.json|merged_points.csv|lovo_XX.json`、`configs/*.json`

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use my_arm_app::config::CameraIntrinsics;
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::multiview_observe::{fuse_views_diag, set_fuse_sigma_gate_mm};
use my_arm_app::vision::surface_scan::{depth_cloud_from_frames, from_points, set_nurbs_curv_lambda, DepthScan};
use my_arm_app::vision::{pose7_to_iso, Frame};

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
        let dw0 = 1280u32;
        let dh0 = (n as u32) / dw0;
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

fn write_points(path: &Path, pts: &[nalgebra::Vector3<f64>]) -> Result<()> {
    let mut s = String::from("x_mm,y_mm,z_mm\n");
    for p in pts {
        s.push_str(&format!("{:.3},{:.3},{:.3}\n", p.x * 1000.0, p.y * 1000.0, p.z * 1000.0));
    }
    std::fs::write(path, s).with_context(|| format!("写 {}", path.display()))
}

fn surface_json(s: &Surface, views: &[String]) -> Value {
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
        "n_patches": s.patches.len(),
        "fit": fit,
        "nurbs": nurbs,
        "patch_frame_domain": pdom,
    })
}

fn clone_scan(s: &DepthScan) -> DepthScan {
    DepthScan {
        points: s.points.clone(),
        t_b_ci: s.t_b_ci,
        rough: Vec::new(),
        pixel_dets: Vec::new(),
        t_ci_p: s.t_ci_p,
        quality: s.quality.clone(),
        point_sigma_mm: s.point_sigma_mm.clone(),
    }
}

fn fit_of(s: &Surface) -> Value {
    s.patches
        .first()
        .map(|p| {
            json!({
                "n": p.fit.n,
                "rms_mm": p.fit.rms_mm,
                "rms_body_mm": p.fit.rms_body_mm,
                "outlier_frac": p.fit.outlier_frac,
            })
        })
        .unwrap_or(Value::Null)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = PathBuf::from(args.get(0).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803".to_string()
    }));
    let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261218_05\lam_proxy_200803".to_string()
    }));
    std::fs::create_dir_all(out.join("diag"))?;
    std::fs::create_dir_all(out.join("configs"))?;

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root.join("meta.json"))?)?;
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let mut cfg = (*my_arm_app::config::config()).clone();
    cfg.vision.camera.intrinsics = Some(intr);
    cfg.paths.vision_calib_dir = out.join("diag").to_string_lossy().into_owned();

    let views = meta["views"].as_array().context("meta.views 非数组")?.clone();
    let mut scans: Vec<DepthScan> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    for v in &views {
        let dir = v["dir"].as_str().context("view.dir")?.to_string();
        let pose: [f64; 7] = serde_json::from_value(v["t_b_ci_pose7_mm"].clone())?;
        let t_b_ci = pose7_to_iso(&pose)?;
        let frames = load_view(&root, &dir)?;
        let mut it = frames.into_iter();
        let scan = depth_cloud_from_frames(&cfg, t_b_ci, t_b_p, None, move || it.next(), || {})
            .with_context(|| format!("视位 {dir} 重建点云失败"))?;
        println!("[重建] {dir}：{} 点", scan.points.len());
        labels.push(dir);
        scans.push(scan);
    }

    let base: Value = serde_json::from_str(&std::fs::read_to_string("config.json")?)?;
    set_fuse_sigma_gate_mm(10.0);
    let mut summary: Vec<Value> = Vec::new();
    for lam in [0.0f64, 3.0, 5.0, 10.0] {
        let cpath = out.join("configs").join(format!("lam{lam:.0}.json"));
        let mut c = base.clone();
        c["vision"]["camera"]["depth"]["nurbs_curv_k"] = json!(lam);
        std::fs::write(&cpath, serde_json::to_string_pretty(&c)?)?;
        // λ 真正生效的点是 `depth_cloud_from_frames` 里写进全局 static 的 `set_nurbs_curv_lambda`，
        // 点云已经建好之后热重载 config 不会改它——所以这里按本次 λ 直接覆盖全局 static。
        set_nurbs_curv_lambda(lam);
        println!("[λ={lam}] λ 已切换（全局 static）");

        let d = out.join(format!("lam{lam:.0}"));
        std::fs::create_dir_all(&d)?;
        let (pts, _s, _diag) = fuse_views_diag(&scans, t_b_p).context("全量融合失败")?;
        let sf = from_points(&pts, t_b_p, "p", "m", "depth").context("全量拟合失败")?;
        write_points(&d.join("merged_points.csv"), &pts)?;
        std::fs::write(d.join("full.json"), serde_json::to_string_pretty(&surface_json(&sf, &labels))?)?;
        println!("[λ={lam}] 全量 {} 点 fit {:?}", pts.len(), fit_of(&sf));

        let mut lovo: Vec<Value> = Vec::new();
        for i in 0..scans.len() {
            let sub: Vec<DepthScan> = (0..scans.len()).filter(|j| *j != i).map(|j| clone_scan(&scans[j])).collect();
            let (p2, _s2, _d2) = fuse_views_diag(&sub, t_b_p).with_context(|| format!("LOVO {i} 融合失败"))?;
            let s2 = from_points(&p2, t_b_p, "p", "m", "depth").with_context(|| format!("LOVO {i} 拟合失败"))?;
            std::fs::write(d.join(format!("lovo_{i:02}.json")), serde_json::to_string_pretty(&surface_json(&s2, &labels))?)?;
            lovo.push(json!({"view": labels[i], "n_fused": p2.len(), "fit": fit_of(&s2)}));
        }
        summary.push(json!({"lambda": lam, "full": {"n_fused": pts.len(), "fit": fit_of(&sf)}, "lovo": lovo}));
    }
    std::fs::write(out.join("proxy.json"), serde_json::to_string_pretty(&json!({"views": labels, "runs": summary}))?)?;
    println!("[完成] {}", out.display());
    Ok(())
}
