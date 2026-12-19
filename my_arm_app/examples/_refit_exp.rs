//! 二次拟合实验（离线）：取 gate=10mm（200803 group3_all）的最终融合点云 12727 点，
//! 1) 先按生产 `from_points`（全局 λ=nurbs_curv_k、cap 同生产）拟合 = 第一次拟合；
//! 2) 用 `nurbs_residuals` 算每个融合点到第一次拟合面的带符号残差，打印 |e| 分位；
//! 3) 剔除 |e| > 3.0mm 的离群点，保留点做**二次拟合** `from_points`；
//! 4) 导出保留点 `refit/group3_all_keep_points.csv` 与二次拟合 `refit/group3_all/surface.json`（供 Python 绝对精度/叠加图）。

use anyhow::{Context, Result};
use nalgebra::Vector3;
use serde_json::{json, Value};
use std::fs;

use my_arm_app::vision::surface_scan::{from_points, nurbs_residuals};

fn surf_json(s: &my_arm_app::planning::surface::Surface) -> Value {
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
        "fit": fit,
        "nurbs": nurbs,
        "patch_frame_domain": pdom,
    })
}

fn main() -> Result<()> {
    let base = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04";
    let gate = format!("{base}\\gate_200803_g10");
    let src = format!("{gate}\\group3_all");
    let out = format!("{gate}\\refit");
    fs::create_dir_all(format!("{out}\\group3_all"))?;
    let meta: Value = serde_json::from_str(&fs::read_to_string(format!("{base}\\mv_raw_indoor_daylight_20261217_200803\\meta.json"))?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    // 与生产 depth_cloud_from_frames 一致的全局 NURBS 设置
    let cfg = my_arm_app::config::config();
    my_arm_app::vision::surface_scan::set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    my_arm_app::vision::surface_scan::set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    println!("[refit] 全局 NURBS：curv_lambda={} curv_factor_cap={}", cfg.vision.camera.depth.nurbs_curv_k, cfg.vision.camera.depth.curv_factor_cap);

    let text = fs::read_to_string(format!("{src}\\merged_points.csv"))?;
    let mut pts = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (f[0].parse::<f64>(), f[1].parse::<f64>(), f[2].parse::<f64>()) else { continue };
        pts.push(Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
    }
    println!("[refit] 输入融合点云 {} 点（gate=10mm group3_all，Hilbert 序）", pts.len());

    // ---- 1) 第一次拟合 ----
    let s1 = from_points(&pts, t_b_p, "p_refit1", "m_refit1", "depth").context("第一次拟合失败")?;
    let p1 = s1.patches.first().context("s1 无面片")?;
    println!(
        "[refit] 第一次拟合：n={} rms={:.4} body={:.4} bias={:+.4} outlier={:.2}% ctrl={}",
        p1.fit.n, p1.fit.rms_mm, p1.fit.rms_body_mm, p1.fit.mean_signed_mm, p1.fit.outlier_frac * 100.0,
        p1.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
    );

    // ---- 2) 融合点到第一次拟合面的残差 ----
    let res = nurbs_residuals(&s1, &pts, t_b_p).context("nurbs_residuals 返回 None")?;
    let mut abs: Vec<f64> = res.iter().map(|x| x.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |f: f64| abs[(((abs.len() - 1) as f64) * f).round() as usize];
    println!(
        "[refit] 融合点到第一次拟合面 |残差|：P50={:.3} P75={:.3} P90={:.3} P95={:.3} P99={:.3} max={:.3} mm；mean|e|={:.3}",
        q(0.5), q(0.75), q(0.9), q(0.95), q(0.99), abs[abs.len() - 1], abs.iter().sum::<f64>() / abs.len() as f64
    );
    for thr in [1.0f64, 2.0, 3.0, 5.0] {
        let k = abs.iter().filter(|&&e| e <= thr).count();
        println!("[refit]   |e|<={thr}mm：保留 {k}（{:.1}%），剔除 {}（{:.1}%）", 100.0 * k as f64 / abs.len() as f64, abs.len() - k, 100.0 * (abs.len() - k) as f64 / abs.len() as f64);
    }

    // ---- 3) 剔除 |e| > 3.0mm，保留点做二次拟合 ----
    let thr = 3.0f64;
    let mut keep_pts = Vec::new();
    let mut keep_res = Vec::new();
    for (p, r) in pts.iter().zip(res.iter()) {
        if r.abs() <= thr {
            keep_pts.push(*p);
            keep_res.push(*r);
        }
    }
    println!("[refit] 剔除 |e|>{thr}mm：{} 个；保留 {} 个", pts.len() - keep_pts.len(), keep_pts.len());
    let mut o = String::from("x_mm,y_mm,z_mm,resid_first_mm\n");
    for (p, r) in keep_pts.iter().zip(keep_res.iter()) {
        o.push_str(&format!("{:.3},{:.3},{:.3},{:.4}\n", p.x * 1000.0, p.y * 1000.0, p.z * 1000.0, r));
    }
    fs::write(format!("{out}\\group3_all_keep_points.csv"), &o)?;

    let s2 = from_points(&keep_pts, t_b_p, "p_refit2", "m_refit2", "depth").context("二次拟合失败")?;
    let p2 = s2.patches.first().context("s2 无面片")?;
    println!(
        "[refit] 二次拟合：n={} rms={:.4} body={:.4} bias={:+.4} outlier={:.2}% ctrl={}",
        p2.fit.n, p2.fit.rms_mm, p2.fit.rms_body_mm, p2.fit.mean_signed_mm, p2.fit.outlier_frac * 100.0,
        p2.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
    );
    // 二次面相对保留点的残差（参考）
    if let Some(r2) = nurbs_residuals(&s2, &keep_pts, t_b_p) {
        let mut a2: Vec<f64> = r2.iter().map(|x| x.abs()).collect();
        a2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q2 = |f: f64| a2[(((a2.len() - 1) as f64) * f).round() as usize];
        println!("[refit] 保留点到二次拟合面 |残差|：P50={:.3} P90={:.3} P95={:.3} P99={:.3} max={:.3}", q2(0.5), q2(0.9), q2(0.95), q2(0.99), a2[a2.len() - 1]);
    }

    fs::write(format!("{out}\\group3_all\\surface.json"), serde_json::to_string_pretty(&surf_json(&s2))?)?;
    let summary = json!({
        "thr_mm": thr,
        "fused_points": pts.len(),
        "kept_points": keep_pts.len(),
        "removed_points": pts.len() - keep_pts.len(),
        "abs_resid_percentiles_mm": {"p50": q(0.5), "p75": q(0.75), "p90": q(0.9), "p95": q(0.95), "p99": q(0.99), "max": abs[abs.len() - 1]},
        "first_fit": {"n": p1.fit.n, "rms_mm": p1.fit.rms_mm, "rms_body_mm": p1.fit.rms_body_mm, "outlier_frac": p1.fit.outlier_frac, "ctrl": p1.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)},
        "second_fit": {"n": p2.fit.n, "rms_mm": p2.fit.rms_mm, "rms_body_mm": p2.fit.rms_body_mm, "outlier_frac": p2.fit.outlier_frac, "ctrl": p2.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)},
    });
    fs::write(format!("{out}\\refit_summary.json"), serde_json::to_string_pretty(&summary)?)?;
    println!("[refit] 写出 {out}\\group3_all\\surface.json、group3_all_keep_points.csv、refit_summary.json");
    Ok(())
}
