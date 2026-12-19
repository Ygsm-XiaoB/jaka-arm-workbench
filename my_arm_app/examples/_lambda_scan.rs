//! λ × cap 扫描（离线，生产 `src/` 不改动逻辑，只调用 `set_nurbs_curv_lambda/factor_cap` + `from_points`）：
//! 对**同一 Hilbert 排序**的融合点集（group3_all 24770 点）遍历 NURBS 曲率惩罚 λ 与自适应倍率上限 cap，
//! 看拟合统计，复核 λ=10 + cap 1.5 是否过强、确定最优 λ。

use anyhow::{Context, Result};
use nalgebra::Vector3;
use serde_json::Value;

fn hilbert_d(x: u32, y: u32, bits: u32) -> u64 {
    let n: u64 = 1 << bits;
    let (mut x, mut y) = (x as u64, y as u64);
    let mut d: u64 = 0;
    let mut s = n / 2;
    while s > 0 {
        let rx = ((x & s) > 0) as u64;
        let ry = ((y & s) > 0) as u64;
        d += s * s * ((3 * rx) ^ ry);
        if ry == 0 {
            if rx == 1 {
                x = n - 1 - x;
                y = n - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}

fn main() -> Result<()> {
    let csv = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\group3_all\merged_points.csv";
    let meta_p = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803\meta.json";
    let out = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\lambda_scan.csv";
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(meta_p)?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    let text = std::fs::read_to_string(csv).with_context(|| format!("读 {csv} 失败"))?;
    let mut pts: Vec<Vector3<f64>> = Vec::new();
    for line in text.lines().skip(1) {
        let mut it = line.split(',');
        let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) else { continue };
        if let (Ok(x), Ok(y), Ok(z)) = (x.trim().parse::<f64>(), y.trim().parse::<f64>(), z.trim().parse::<f64>()) {
            pts.push(Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
        }
    }
    // Hilbert 排序（与生产 fuse_views_diag 修复后的输出顺序一致：12 位网格，z 作 tie-break）
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in &pts {
        xmin = xmin.min(p.x);
        xmax = xmax.max(p.x);
        ymin = ymin.min(p.y);
        ymax = ymax.max(p.y);
    }
    let bits = 12u32;
    let scale = ((1u32 << bits) - 1) as f64;
    let key = |p: &Vector3<f64>| -> u64 {
        let ux = (((p.x - xmin) / (xmax - xmin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        let uy = (((p.y - ymin) / (ymax - ymin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        hilbert_d(ux, uy, bits)
    };
    pts.sort_by(|a, b| key(a).cmp(&key(b)).then(a.z.partial_cmp(&b.z).unwrap_or(std::cmp::Ordering::Equal)));
    println!("[λ扫描] 输入 {} 点，Hilbert 排序", pts.len());

    let cases: Vec<(f64, f64)> = vec![
        (0.0, 1.5),
        (0.5, 1.5),
        (1.0, 1.5),
        (2.0, 1.5),
        (3.0, 1.5),
        (4.0, 1.5),
        (5.0, 1.5),
        (6.0, 1.5),
        (8.0, 1.5),
        (10.0, 1.5),
        (12.0, 1.5),
        (15.0, 1.5),
        (10.0, 1.0),
        (8.0, 1.0),
        (6.0, 1.0),
        (4.0, 1.0),
    ];
    let mut s_out = String::from("lambda,cap,patches,fit_n,rms_mm,rms_body_mm,mean_signed_mm,outlier_frac,ctrl\n");
    println!("{:<8} {:<6} {:>5} {:>7} {:>9} {:>9} {:>10} {:>8}", "λ", "cap", "n", "patches", "rms", "body", "outlier", "ctrl");
    for (lam, cap) in cases {
        my_arm_app::vision::surface_scan::set_nurbs_curv_lambda(lam);
        my_arm_app::vision::surface_scan::set_nurbs_curv_factor_cap(cap);
        match my_arm_app::vision::surface_scan::from_points(&pts, t_b_p, "p_lambda", "m_lambda", "depth") {
            Ok(s) => {
                let p = s.patches.first();
                let (n, rms, body, bias, outl) = p
                    .map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.mean_signed_mm, p.fit.outlier_frac))
                    .unwrap_or((0, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                let ctrl = p.and_then(|p| p.nurbs.as_ref()).map(|nb| nb.ctrl.len()).unwrap_or(0);
                println!("{:<8} {:<6} {:>5} {:>7} {:>9.4} {:>9.4} {:>9.2}% {:>8}", lam, cap, n, s.patches.len(), rms, body, outl * 100.0, ctrl);
                s_out.push_str(&format!("{lam},{cap},{},{n},{rms:.4},{body:.4},{bias:.4},{outl:.4},{ctrl}\n", s.patches.len()));
            }
            Err(e) => {
                println!("{:<8} {:<6} 拟合失败 {}", lam, cap, format!("{e:#}").lines().next().unwrap_or(""));
                s_out.push_str(&format!("{lam},{cap},ERR\n"));
            }
        }
    }
    std::fs::write(out, s_out)?;
    println!("[λ扫描] 写出 {out}");
    Ok(())
}
