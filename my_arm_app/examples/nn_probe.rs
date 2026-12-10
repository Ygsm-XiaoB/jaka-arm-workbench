//! 神经网络检测器冒烟测试：读一张 PNG，调 `vision::detect_nn::detect`，打印检出。
//!
//! 用法：`cargo +nightly run --release --example nn_probe --features vision_nn -- <png>`

#![allow(dead_code)]

use anyhow::Result;
use image::GenericImageView;
use my_arm_app::config;
use my_arm_app::vision::detect_nn;

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("需要 png 路径");
    let cfg = config::config();
    let img = image::open(&path)?;
    let (w, h) = img.dimensions();
    let gray = img.to_luma8();
    let det = detect_nn::detect(&cfg, gray.as_raw(), w, h)?;
    println!("{} × {}, 检出 {} 个", w, h, det.len());
    for d in &det {
        println!(
            "  {:<6} ({:.1},{:.1}) r={:.1} q={:.2} axis={:?}",
            d.kind,
            d.u_px,
            d.v_px,
            d.radius_px.unwrap_or(0.0),
            d.quality,
            d.axis_px
        );
    }
    Ok(())
}
