//! 生产检测器离线评估：对目录里的 PNG 跑 `feature_detect::detect`，输出 JSONL。
//!
//! 用法：
//!   cargo +nightly run --release --example detect_bench -- <img_dir> <out.jsonl>
//!
//! 检测口径与生产 `3.3` 一致：默认 `KindCfg`（Otsu 阈值、面积 40~400000、质量 0.15）。
//! 只读图、只写一个 JSONL；不碰任何生产行为。

#![allow(dead_code)]

use anyhow::{Context, Result};
use image::GenericImageView;
use my_arm_app::vision::feature_detect::{self, KindCfg};
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().context("需要图片目录")?);
    let out = PathBuf::from(args.next().context("需要输出 jsonl")?);
    let cfg = KindCfg::default();

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("png"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();

    let f = std::fs::File::create(&out)?;
    let mut w = std::io::BufWriter::new(f);
    let mut n_ok = 0usize;
    let t0 = std::time::Instant::now();
    for p in &files {
        let img = match image::open(p) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("读图失败 {}: {e}", p.display());
                continue;
            }
        };
        let (w_, h_) = img.dimensions();
        let gray = img.to_luma8();
        let res = feature_detect::detect(gray.as_raw(), w_, h_, &[], &cfg).unwrap_or_default();
        let det: Vec<_> = res
            .into_iter()
            .map(|d| {
                json!({
                    "kind": d.kind,
                    "u": d.u_px,
                    "v": d.v_px,
                    "r_px": d.radius_px.unwrap_or(0.0),
                    "quality": d.quality,
                    "axis_deg": d.axis_px.map(|a| a * 180.0 / std::f64::consts::PI),
                })
            })
            .collect();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        writeln!(w, "{}", json!({"file": name, "det": det}))?;
        n_ok += 1;
    }
    w.flush()?;
    println!(
        "detect_bench: {} 张 ({} 文件)  {:.2} ms/张  -> {}",
        n_ok,
        files.len(),
        t0.elapsed().as_secs_f64() * 1000.0 / n_ok.max(1) as f64,
        out.display()
    );
    Ok(())
}
