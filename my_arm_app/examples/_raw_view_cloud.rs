//! 初始视位「原始点云」（离线）：从 `_mv_raw_capture` 的原始深度帧（uint16，0.1mm）直接反投影到基座系，
//! 不做任何时域/空间滤波——用于与滤波后点云（before CSV）对比展示。
//! 反投影与生产 `depth_cloud_from_frames` 同口径：`pnp::unproject(u,v,z_mm,intr)` → `t_b_ci·p_cam`（b 系 mm）。
//!
//! 用法：`_raw_view_cloud.exe [数据目录] [输出csv] [帧序号=0]`

use anyhow::{Context, Result};
use nalgebra::Point3;
use serde_json::Value;
use std::path::PathBuf;

use my_arm_app::config::CameraIntrinsics;
use my_arm_app::vision::pnp::unproject;
use my_arm_app::vision::pose7_to_iso;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data = PathBuf::from(args.get(0).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803".to_string()
    }));
    let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| {
        r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\exp_200803_3x10\matlab\view0_raw_frame000_full.csv".to_string()
    }));
    let frame_idx: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(data.join("meta.json"))?)?;
    let intr: CameraIntrinsics = serde_json::from_value(meta["intrinsics"].clone())?;
    let fw = meta["color_w"].as_u64().unwrap_or(1280) as f64;
    let fh = meta["color_h"].as_u64().unwrap_or(800) as f64;
    let views = meta["views"].as_array().context("meta.views")?;
    let v0 = &views[0];
    let dir = v0["dir"].as_str().unwrap_or("view_00_初始").to_string();
    let pose: [f64; 7] = serde_json::from_value(v0["t_b_ci_pose7_mm"].clone())?;
    let t_b_ci = pose7_to_iso(&pose)?;
    let dw = v0["depth_w"].as_u64().unwrap_or(1280) as usize;
    let dh = v0["depth_h"].as_u64().unwrap_or(800) as usize;
    let bytes = std::fs::read(data.join(&dir).join(format!("frame_{frame_idx:03}.bin")))
        .with_context(|| format!("读 {dir}/frame_{frame_idx:03}.bin 失败"))?;
    let n = bytes.len() / 2;
    let mut s = String::with_capacity(n * 22);
    s.push_str("x_mm,y_mm,z_mm\n");
    let mut cnt = 0usize;
    for i in 0..n {
        let raw = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        let z = raw as f64 * my_arm_app::vision::frame::DEPTH_UNIT_MM;
        if !(100.0..=3000.0).contains(&z) {
            continue;
        }
        let du = i % dw;
        let dv = i / dw;
        if dv >= dh {
            break;
        }
        let u = du as f64 * fw / dw as f64;
        let v = dv as f64 * fh / dh as f64;
        let p_cam = unproject(u, v, z, &intr);
        let p_b = t_b_ci.transform_point(&Point3::from(p_cam)).coords;
        s.push_str(&format!("{:.3},{:.3},{:.3}\n", p_b.x, p_b.y, p_b.z));
        cnt += 1;
    }
    std::fs::write(&out, s)?;
    println!(
        "[原始点云] {dir} frame_{frame_idx:03}：有效点 {cnt}（{dw}×{dh} 深度栅格，fw×fh={fw:.0}×{fh:.0}），写出 {}",
        out.display()
    );
    Ok(())
}
