//! 隔离实验（离线）：同进程里先调 `from_points_weighted`（组1 单视位带权重拟合），
//! 再对**同一固定顺序**的融合点集调 `from_points`，看后者是否从好结果变坏——
//! 验证"组2/组3 的坏结果来自前序调用的全局状态副作用"。
//!
//! 用法：`_isolate_exp.exe`（默认路径指向 exp_200803 与 200803/meta.json）

use anyhow::{Context, Result};
use nalgebra::Vector3;
use serde_json::Value;

fn read_pts(path: &str, want_sigma: bool) -> Result<(Vec<Vector3<f64>>, Vec<f32>)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("读 {path} 失败"))?;
    let mut pts = Vec::new();
    let mut sig = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (f[0].parse::<f64>(), f[1].parse::<f64>(), f[2].parse::<f64>()) else { continue };
        pts.push(Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
        if want_sigma && f.len() >= 4 {
            sig.push(f[3].parse::<f32>().unwrap_or(30.0));
        }
    }
    Ok((pts, sig))
}

fn show(tag: &str, s: &my_arm_app::planning::surface::Surface) {
    match s.patches.first() {
        Some(p) => println!(
            "[隔离] {tag}: patches={} n={} rms={:.4} body={:.4} bias={:+.4} outlier={:.2}% ctrl={}",
            s.patches.len(),
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            p.fit.mean_signed_mm,
            p.fit.outlier_frac * 100.0,
            p.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0)
        ),
        None => println!("[隔离] {tag}: 无面片"),
    }
}

fn main() -> Result<()> {
    let base = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803";
    let meta_p = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803\meta.json";
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(meta_p)?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;
    // 复现 _mv_offline_eval 的全局状态：那里在组1 之前调过 9 次 depth_cloud_from_frames，
    // 其开头会 set_nurbs_curv_lambda(cfg…nurbs_curv_k) 与 set_nurbs_curv_factor_cap(...)。
    let cfg = my_arm_app::config::config();
    my_arm_app::vision::surface_scan::set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    my_arm_app::vision::surface_scan::set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    println!(
        "[隔离] 全局 NURBS 设置：curv_lambda={} curv_factor_cap={}",
        cfg.vision.camera.depth.nurbs_curv_k, cfg.vision.camera.depth.curv_factor_cap
    );

    let (pts, _) = read_pts(&format!(r"{base}\group3_all\merged_points.csv"), false)?;
    let mut sorted = pts.clone();
    sorted.sort_by(|a, b| {
        a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()).then(a.z.partial_cmp(&b.z).unwrap())
    });
    let (p0, sig) = read_pts(&format!(r"{base}\before\view_00_初始_points.csv"), true)?;
    println!("[隔离] 组1 点数 {}（sigma {}），融合点数 {}（排序固定）", p0.len(), sig.len(), sorted.len());
    let w: Vec<f64> = {
        let raw: Vec<f64> = sig
            .iter()
            .map(|&sg| {
                let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                1.0 / (sg * sg + 0.25)
            })
            .collect();
        let m = raw.iter().sum::<f64>() / raw.len() as f64;
        raw.into_iter().map(|x| x / m.max(1e-12)).collect()
    };

    // 1) 基线：直接 from_points（同序）
    show("基线 from_points（未调 weighted）", &my_arm_app::vision::surface_scan::from_points(&sorted, t_b_p, "p_iso", "m_iso", "depth")?);
    // 1b) λ=10（当前全局状态）下：改用文件原序（= run1 组3 的 HashMap 顺序）→ 看是否重现 run1 组3 的好结果 1.709/4.88%
    show("λ=10 下 from_points（文件原序=run1 组3 顺序）", &my_arm_app::vision::surface_scan::from_points(&pts, t_b_p, "p_iso", "m_iso", "depth")?);
    // 1c) λ=10 下，再用 group2 文件原序（run1 组2 的 HashMap 顺序）
    if let Ok((p2, _)) = read_pts(r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\group2_filtered\merged_points.csv", false) {
        show("λ=10 下 from_points（group2 文件原序）", &my_arm_app::vision::surface_scan::from_points(&p2, t_b_p, "p_iso", "m_iso", "depth")?);
    }
    // 1d) λ=10 下，run2 组3 的顺序（group3 run2 的 merged_points.csv）
    if let Ok((p3, _)) = read_pts(r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803_run2\group3_all\merged_points.csv", false) {
        show("λ=10 下 from_points（run2 组3 文件原序）", &my_arm_app::vision::surface_scan::from_points(&p3, t_b_p, "p_iso", "m_iso", "depth")?);
    }
    // 2) 调一次 from_points_weighted（组1 的数据 + 权重）
    let s1 = my_arm_app::vision::surface_scan::from_points_weighted(&p0, Some(&w), t_b_p, "p_iso", "m_iso", "depth")?;
    show("组1 from_points_weighted", &s1);
    // 2b) 同一份输入（p0 + w）连续再调 3 次 weighted：看 weighted 自身是否稳定
    for k in 1..=3 {
        let sk = my_arm_app::vision::surface_scan::from_points_weighted(&p0, Some(&w), t_b_p, "p_iso", "m_iso", "depth")?;
        show(&format!("from_points_weighted 同输入重复 #{k}"), &sk);
    }
    // 2c) σ̂ 量化敏感性：σ 舍入到 0.01 / 0.1 / 1.0 mm 再按同式算权重
    for q in [0.01f32, 0.1f32, 1.0f32] {
        let sigq: Vec<f32> = sig.iter().map(|&s| (s / q).round() * q).collect();
        let wq: Vec<f64> = {
            let raw: Vec<f64> = sigq
                .iter()
                .map(|&sg| {
                    let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                    1.0 / (sg * sg + 0.25)
                })
                .collect();
            let m = raw.iter().sum::<f64>() / raw.len() as f64;
            raw.into_iter().map(|x| x / m.max(1e-12)).collect()
        };
        let sq = my_arm_app::vision::surface_scan::from_points_weighted(&p0, Some(&wq), t_b_p, "p_iso", "m_iso", "depth")?;
        show(&format!("σ̂ 量化到 {q}mm 后的 weighted"), &sq);
    }
    // 3) 之后再次 from_points（同一顺序、同一数据）×3
    for k in 1..=3 {
        show(
            &format!("调用 weighted 之后 from_points #{k}"),
            &my_arm_app::vision::surface_scan::from_points(&sorted, t_b_p, "p_iso", "m_iso", "depth")?,
        );
    }
    // 4) 再调一次 weighted，再 from_points
    let _ = my_arm_app::vision::surface_scan::from_points_weighted(&p0, Some(&w), t_b_p, "p_iso", "m_iso", "depth")?;
    show("第二次 weighted 之后 from_points", &my_arm_app::vision::surface_scan::from_points(&sorted, t_b_p, "p_iso", "m_iso", "depth")?);
    Ok(())
}
