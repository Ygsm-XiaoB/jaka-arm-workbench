//! STL 读取（二进制与 ASCII 自动判）。
//!
//! 只做"文件 → 顶点（米）"这一件事；从顶点拟合面在 [`super::fit`]（二次面）与
//! [`super::nurbs`]（分块 Bézier）里。
//!
//! **二进制判据是长度而不是文件头**：只看开头 `solid` 会把某些导出器写的二进制 STL
//! 误判成 ASCII。这是本模块最容易踩的坑，两条单测（ASCII / 二进制）钉在 `mod.rs`。

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use nalgebra as na;

/// 读 STL 的顶点（米）。二进制与 ASCII 自动判。
pub(crate) fn stl_vertices(path: &str) -> Result<Vec<na::Vector3<f64>>> {
    let mut f = std::fs::File::open(path).with_context(|| format!("打开 STL 失败：{path}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .with_context(|| format!("读 STL 失败：{path}"))?;
    ensure!(buf.len() >= 15, "STL 文件太短：{path}");

    // 二进制判据：84 + 50·n == 文件长度（这是唯一可靠的分辨方式；
    // 只看开头 "solid" 会把二进制 STL 误判成 ASCII，某些导出器会写这个头）。
    if buf.len() >= 84 {
        let n = u32::from_le_bytes([buf[80], buf[81], buf[82], buf[83]]) as usize;
        if 84 + n * 50 == buf.len() {
            // 每个三角形 50B：法向 3×f32(12B) + 顶点 3×12B + 属性 2B。
            // 顶点必须**按顶点**跨 12B、顶点内跨 4B —— 之前这里是
            // `base + k*12` 配 `v[k]`，等于把三个顶点的 x 分量当成一个点的 xyz，
            // 二进制 STL 的所有三角面因此全是垃圾（ASCII 路径有单测、二进制没有，所以一直没暴露）。
            let rd = |o: usize| -> f64 {
                f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) as f64
            };
            let mut out = Vec::with_capacity(n * 3);
            for i in 0..n {
                let base = 84 + i * 50 + 12; // 跳过法向
                for j in 0..3 {
                    let o = base + j * 12;
                    out.push(na::Vector3::new(rd(o) * 0.001, rd(o + 4) * 0.001, rd(o + 8) * 0.001));
                }
            }
            return Ok(out);
        }
    }
    // ASCII：抓所有 "vertex x y z"
    let text = String::from_utf8_lossy(&buf);
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            ensure!(nums.len() >= 3, "ASCII STL 的 vertex 行解析失败：`{t}`");
            out.push(na::Vector3::new(nums[0] * 0.001, nums[1] * 0.001, nums[2] * 0.001));
        }
    }
    ensure!(!out.is_empty(), "STL 既不是合法二进制、也没有 vertex 行：{path}");
    Ok(out)
}

/// 判断一个路径是不是 STL（给菜单用）。
pub(crate) fn is_stl(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("stl"))
        .unwrap_or(false)
}
