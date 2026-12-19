//! 净化实验 第 1 步（离线）：对 200803 的 9 个视位点云（`exp_200803_fixed/before/view_*_points.csv`），
//! 各自用生产 `from_points_weighted`（σ̂ 权重）拟合单视位稳健面，再用 `nurbs_residuals` 算逐点带符号残差，
//! 导出 `purify/view_XX_<label>_resid.csv`（含 resid_mm）供后续融合验证。

use anyhow::{Context, Result};
use nalgebra::Vector3;
use serde_json::Value;
use std::path::PathBuf;

use my_arm_app::vision::surface_scan::{from_points_weighted, nurbs_residuals};

fn main() -> Result<()> {
    let base = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803_fixed";
    let before = PathBuf::from(base).join("before");
    let out = PathBuf::from(base).join("purify");
    std::fs::create_dir_all(&out)?;
    let meta_p = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803\meta.json";
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(meta_p)?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let mut entries: Vec<(String, PathBuf)> = std::fs::read_dir(&before)?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("view_") && name.ends_with("_points.csv") {
                Some((name, e.path()))
            } else {
                None
            }
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, path) in &entries {
        let text = std::fs::read_to_string(path).with_context(|| format!("读 {}", path.display()))?;
        let mut pts = Vec::new();
        let mut sig = Vec::new();
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split(',').collect();
            if f.len() < 3 {
                continue;
            }
            let (Ok(x), Ok(y), Ok(z)) = (f[0].parse::<f64>(), f[1].parse::<f64>(), f[2].parse::<f64>()) else { continue };
            pts.push(Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
            let sv = f.get(3).and_then(|s| s.parse::<f32>().ok()).unwrap_or(30.0);
            sig.push(sv);
        }
        let raw: Vec<f64> = sig
            .iter()
            .map(|&s| {
                let s = if s.is_finite() { s as f64 } else { 30.0 };
                1.0 / (s * s + 0.25)
            })
            .collect();
        let m = raw.iter().sum::<f64>() / raw.len() as f64;
        let w: Vec<f64> = raw.into_iter().map(|x| x / m.max(1e-12)).collect();
        let s = from_points_weighted(&pts, Some(&w), t_b_p, "p_purify", "m_purify", "depth")
            .with_context(|| format!("{name} 单视位加权拟合失败"))?;
        let res = nurbs_residuals(&s, &pts, t_b_p).context("nurbs_residuals 返回 None（无 NURBS）")?;
        let mut o = String::from("x_mm,y_mm,z_mm,sigma_mm,resid_mm\n");
        let mut inl = 0usize;
        for (i, p) in pts.iter().enumerate() {
            o.push_str(&format!("{:.4},{:.4},{:.4},{:.4},{:.4}\n", p.x * 1000.0, p.y * 1000.0, p.z * 1000.0, sig[i], res[i]));
            if res[i].abs() <= 3.0 {
                inl += 1;
            }
        }
        let outp = out.join(format!("{}_resid.csv", name.trim_end_matches("_points.csv")));
        std::fs::write(&outp, o)?;
        let fit = s.patches.first().map(|p| (p.fit.rms_mm, p.fit.rms_body_mm, p.fit.outlier_frac));
        println!(
            "[净化] {name}: {} 点，|残差|<=3mm 内点 {inl} ({:.1}%)，单视位加权面 fit {:?}",
            pts.len(),
            100.0 * inl as f64 / pts.len() as f64,
            fit
        );
    }
    println!("[净化] 残差导出到 {}", out.display());
    Ok(())
}
