//! 重复调用实验（离线）：**同一固定顺序**的点云，在**同一进程**里连续调 N 次生产 `from_points`，
//! 看拟合统计是否漂移（验证 R33-25/26 归因后剩下的"另一个波动源"）。
//!
//! 用法：`_repeat_exp.exe [merged_points.csv] [meta.json] [N=6]`

use anyhow::{Context, Result};
use serde_json::Value;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let csv = args
        .first()
        .cloned()
        .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\group3_all\merged_points.csv".to_string());
    let meta_p = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803\meta.json".to_string());
    let n_rep: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(&meta_p)?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;

    let text = std::fs::read_to_string(&csv).with_context(|| format!("读 {csv} 失败"))?;
    let mut pts: Vec<nalgebra::Vector3<f64>> = Vec::new();
    for line in text.lines().skip(1) {
        let mut it = line.split(',');
        let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) else { continue };
        if let (Ok(x), Ok(y), Ok(z)) = (x.trim().parse::<f64>(), y.trim().parse::<f64>(), z.trim().parse::<f64>()) {
            pts.push(nalgebra::Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
        }
    }
    // 固定顺序：按 (x, y, z) 字典序（确定、与输入顺序无关）
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()).then(a.z.partial_cmp(&b.z).unwrap())
    });
    println!("[重复实验] 输入 {} 个点，固定顺序=按 (x,y,z) 升序，同进程连续调用 {} 次", pts.len(), n_rep);

    let mut out = String::from("call,fit_n,rms_mm,rms_body_mm,mean_signed_mm,outlier_frac,ctrl_len,ctrl_sum\n");
    for k in 1..=n_rep {
        match my_arm_app::vision::surface_scan::from_points(&pts, t_b_p, "p_rep", "m_rep", "depth") {
            Ok(s) => {
                let p = s.patches.first();
                let (n, rms, body, bias, outl) = p
                    .map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.mean_signed_mm, p.fit.outlier_frac))
                    .unwrap_or((0, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                let (clen, csum) = p
                    .and_then(|p| p.nurbs.as_ref())
                    .map(|nb| (nb.ctrl.len(), nb.ctrl.iter().map(|c| c[0] + c[1] + c[2] + c[3]).sum::<f64>()))
                    .unwrap_or((0, f64::NAN));
                println!(
                    "[重复实验] call {k}: patches={} n={n} rms={rms:.4} body={body:.4} bias={bias:+.4} outlier={:.2}% ctrl_len={clen} ctrl_sum={csum:.6}",
                    s.patches.len(),
                    outl * 100.0
                );
                out.push_str(&format!("{k},{n},{rms:.4},{body:.4},{bias:.4},{outl:.4},{clen},{csum:.6}\n"));
            }
            Err(e) => {
                println!("[重复实验] call {k}: 失败 {}", format!("{e:#}").lines().next().unwrap_or(""));
                out.push_str(&format!("{k},ERR\n"));
            }
        }
    }
    let out_p = r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\repeat_exp.csv";
    std::fs::write(out_p, out)?;
    println!("[重复实验] 写出 {out_p}");
    Ok(())
}
