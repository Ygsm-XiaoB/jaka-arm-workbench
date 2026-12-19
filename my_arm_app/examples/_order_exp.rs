//! 点顺序实验（纯离线，生产 `src/` 不改）：读 `exp_200803` 的融合点云，按不同顺序重排后
//! 喂给生产 `from_points`，比较拟合统计——回答"什么样的点顺序能拟合出更高精度/更稳"。
//!
//! 用法：`_order_exp.exe [merged_points.csv] [meta.json] [输出 csv]`

use anyhow::{Context, Result};
use serde_json::Value;

fn hilbert_d(x: u32, y: u32, bits: u32) -> u64 {
    let n: u64 = 1u64 << bits;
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

/// 确定性 Fisher–Yates 洗牌（LCG）。
fn shuffled<T: Clone>(pts: &[T], seed: u64) -> Vec<T> {
    let mut v = pts.to_vec();
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as usize
    };
    for i in (1..v.len()).rev() {
        let j = next() % (i + 1);
        v.swap(i, j);
    }
    v
}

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
    let out = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803\order_exp.csv".to_string());

    let meta: Value = serde_json::from_str(&std::fs::read_to_string(&meta_p)?)?;
    let t_b_p: [f64; 7] = serde_json::from_value(meta["t_b_p_pose7_mm"].clone())?;

    // 读 CSV（x_mm,y_mm,z_mm[,sigma]）
    let text = std::fs::read_to_string(&csv).with_context(|| format!("读 {csv} 失败"))?;
    let mut pts: Vec<nalgebra::Vector3<f64>> = Vec::new();
    for line in text.lines().skip(1) {
        let mut it = line.split(',');
        let (Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next()) else { continue };
        if let (Ok(x), Ok(y), Ok(z)) = (x.trim().parse::<f64>(), y.trim().parse::<f64>(), z.trim().parse::<f64>()) {
            pts.push(nalgebra::Vector3::new(x / 1000.0, y / 1000.0, z / 1000.0));
        }
    }
    anyhow::ensure!(!pts.is_empty(), "CSV 无点");
    let n = pts.len();
    println!("[顺序实验] 输入 {} 个点（{}）", n, csv);

    let mut orders: Vec<(String, Vec<nalgebra::Vector3<f64>>)> = Vec::new();
    orders.push(("原序(文件顺序/HashMap随机)".into(), pts.clone()));

    let mut v = pts.clone();
    v.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    orders.push(("按 x 升序".into(), v));

    v = pts.clone();
    v.sort_by(|a, b| a.y.partial_cmp(&b.y).unwrap().then(a.x.partial_cmp(&b.x).unwrap()));
    orders.push(("按 y 升序（栅格行优先）".into(), v));

    v = pts.clone();
    v.sort_by(|a, b| a.z.partial_cmp(&b.z).unwrap());
    orders.push(("按 z 升序".into(), v));

    // Hilbert（xy 归一到 0..2^12）
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in &pts {
        xmin = xmin.min(p.x);
        xmax = xmax.max(p.x);
        ymin = ymin.min(p.y);
        ymax = ymax.max(p.y);
    }
    let bits = 12u32;
    let scale = ((1u32 << bits) - 1) as f64;
    let key = |p: &nalgebra::Vector3<f64>| -> u64 {
        let ux = (((p.x - xmin) / (xmax - xmin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        let uy = (((p.y - ymin) / (ymax - ymin).max(1e-12)) * scale).round().clamp(0.0, scale) as u32;
        hilbert_d(ux, uy, bits)
    };
    v = pts.clone();
    v.sort_by_key(key);
    orders.push(("Hilbert 曲线".into(), v));

    // 极角（绕质心）
    let c = pts.iter().fold(nalgebra::Vector3::zeros(), |a, p| a + p) / n as f64;
    v = pts.clone();
    v.sort_by(|a, b| {
        let fa = (a.y - c.y).atan2(a.x - c.x);
        let fb = (b.y - c.y).atan2(b.x - c.x);
        fa.partial_cmp(&fb).unwrap()
    });
    orders.push(("按极角（绕质心）".into(), v));

    for seed in 1..=5u64 {
        orders.push((format!("随机洗牌 seed={seed}"), shuffled(&pts, seed)));
    }

    let mut out_s = String::from("order,n_pts,patches,fit_n,rms_mm,rms_body_mm,mean_signed_mm,outlier_frac,ctrl_pts\n");
    println!("{:<30} {:>6} {:>8} {:>9} {:>10} {:>12}", "顺序", "面片", "fit_n", "rms", "body", "outlier");
    for (name, op) in &orders {
        match my_arm_app::vision::surface_scan::from_points(op, t_b_p, "p_order", "m_order", "depth") {
            Ok(s) => {
                let p = s.patches.first();
                let (pn, rms, body, bias, outl) = p
                    .map(|p| (p.fit.n, p.fit.rms_mm, p.fit.rms_body_mm, p.fit.mean_signed_mm, p.fit.outlier_frac))
                    .unwrap_or((0, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
                let ctrl = p.and_then(|p| p.nurbs.as_ref()).map(|nb| nb.ctrl.len()).unwrap_or(0);
                println!("{:<30} {:>6} {:>8} {:>9.3} {:>10.3} {:>11.1}%", name, s.patches.len(), pn, rms, body, outl * 100.0);
                out_s.push_str(&format!(
                    "{},{},{},{},{:.4},{:.4},{:.4},{:.4},{}\n",
                    name.replace(',', ";"),
                    op.len(),
                    s.patches.len(),
                    pn,
                    rms,
                    body,
                    bias,
                    outl,
                    ctrl
                ));
            }
            Err(e) => {
                println!("{:<30} 拟合失败：{}", name, format!("{e:#}").lines().next().unwrap_or(""));
                out_s.push_str(&format!("{},{},ERR,{},{},{},{},{},{}\n", name.replace(',', ";"), op.len(), 0, 0, 0, 0, 0, 0));
            }
        }
    }
    std::fs::write(&out, &out_s)?;
    println!("[顺序实验] 写出 {}", out);
    Ok(())
}
