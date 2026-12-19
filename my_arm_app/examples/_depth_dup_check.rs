//! 深度图的 2×2 复制复测：**按生产配置取流**，用与生产同参数的判据统计同值率。
//!
//! 生产取流口径（`vision::open_source` → `OrbbecFrameSource::new`）：
//! 彩色 `vision.camera.width × height @ fps`（MJPG）+ 深度 `depth.stream_width × stream_height`（Y16），
//! 并且**先设 `OB_ALIGN_D2C_HW` 再 enable 流**（顺序反了实测无效，见 `orbbec.rs` 的注释）。
//! 本工具直接调 `open_source(&cfg.vision.camera)`，参数全部来自 `config.json`，
//! 因此取流条件与生产逐项一致——这是它与 `_ir_probe depth` 的唯一区别。
//!
//! # 为什么单独测这一条
//!
//! 同一台相机在「只开深度流、不设对齐」时，2×2 四值同值率只有 **11%** 量级；
//! 而生产链路的历史记录是「四相位 100% 同值、独立样本仅 640×400」。
//! 两者配置不同（有无彩色流、有无 D2C 对齐），必须按生产配置重测，才知道该改哪一边。
//!
//! # 用法
//!
//! ```text
//! _depth_dup_check.exe          # 取 10 帧
//! _depth_dup_check.exe 30       # 取 30 帧
//! ```
//!
//! # 判据（与 `surface_scan::detect_2x2_dup` 一致）
//!
//! - 阈值 `0.95`：2×2 块内四值全等的比例 ≥ 95% 判为复制放大；
//! - **跳过四值全 0 的块**（该块无深度，不参与判定）；
//! - 有效块少于 200 时不下结论（大片无深度的帧不可信）。
//!
//! 另外顺带算「水平相邻同值率」与「垂直相邻同值率」：若只有水平方向高，
//! 说明是行内复制而不是 2×2 块复制，两者要分开判。

use my_arm_app::config;
use my_arm_app::vision::open_source;

/// 与 `surface_scan::detect_2x2_dup` 同值。
const DUP2X_HIT: f64 = 0.95;
/// 有效块少于这个数就不下结论（与生产一致）。
const MIN_BLOCKS: usize = 200;

/// 一帧的统计结果。
struct Stat {
    w: u32,
    h: u32,
    /// 有效像素率（排除 0 与 0xFFFF）。
    valid: f64,
    /// 2×2 块四值全等比例（跳过全 0 块）。
    dup: f64,
    /// 水平相邻（偶数 x）同值比例。
    hdup: f64,
    /// 垂直相邻（偶数 y）同值比例。
    vdup: f64,
    /// 参与判定的有效 2×2 块数。
    blocks: usize,
    /// 是否判为"2×2 复制放大"。
    hit: bool,
}

fn stat(d: &[u16], w: usize, h: usize) -> Stat {
    let total = w * h;

    // 有效像素：0 与 0xFFFF 都是"无效"。
    let mut n_valid = 0usize;
    for &z in d {
        if z != 0 && z != u16::MAX {
            n_valid += 1;
        }
    }

    // 2×2 块：与生产同口径，只跳过"四值全 0"，其它（含 0xFFFF）都参与判定。
    let mut same = 0usize;
    let mut tot = 0usize;
    let mut y = 0usize;
    while y + 1 < h {
        let mut x = 0usize;
        while x + 1 < w {
            let a = d[y * w + x];
            let b = d[y * w + x + 1];
            let c = d[(y + 1) * w + x];
            let e = d[(y + 1) * w + x + 1];
            if !(a == 0 && b == 0 && c == 0 && e == 0) {
                tot += 1;
                if a == b && a == c && a == e {
                    same += 1;
                }
            }
            x += 2;
        }
        y += 2;
    }

    // 水平 / 垂直相邻同值：用于区分"行内复制"与"块复制"。
    let (mut h_same, mut h_tot) = (0usize, 0usize);
    for y in 0..h {
        let row = y * w;
        let mut x = 0usize;
        while x + 1 < w {
            let (a, b) = (d[row + x], d[row + x + 1]);
            if !(a == 0 && b == 0) {
                h_tot += 1;
                if a == b {
                    h_same += 1;
                }
            }
            x += 1;
        }
    }
    let (mut v_same, mut v_tot) = (0usize, 0usize);
    for y in 0..h - 1 {
        let row = y * w;
        let next = (y + 1) * w;
        for x in 0..w {
            let (a, b) = (d[row + x], d[next + x]);
            if !(a == 0 && b == 0) {
                v_tot += 1;
                if a == b {
                    v_same += 1;
                }
            }
        }
    }

    let dup = if tot == 0 { 0.0 } else { same as f64 / tot as f64 };
    Stat {
        w: w as u32,
        h: h as u32,
        valid: if total == 0 { 0.0 } else { n_valid as f64 / total as f64 },
        dup,
        hdup: if h_tot == 0 { 0.0 } else { h_same as f64 / h_tot as f64 },
        vdup: if v_tot == 0 { 0.0 } else { v_same as f64 / v_tot as f64 },
        blocks: tot,
        hit: tot >= MIN_BLOCKS && dup >= DUP2X_HIT,
    }
}

fn main() -> anyhow::Result<()> {
    let want: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(10)
        .max(1);

    let cfg = config::config();
    let cam = &cfg.vision.camera;
    println!("==================================================================");
    println!(" 深度 2×2 复制复测（按生产配置取流）");
    println!("==================================================================");
    println!(
        "[配置] 源 {} / 彩色 {}×{}@{} / 深度请求 {}×{}（stream={}，enable={}）",
        cam.source,
        cam.width,
        cam.height,
        cam.fps,
        cam.depth.stream_width,
        cam.depth.stream_height,
        cam.depth.stream,
        cam.depth.enable
    );

    let mut src = open_source(cam)?;
    println!("[取流] 已按生产口径打开（D2C 硬件对齐 + 彩色 + 深度同 frameset）\n");

    let mut stats: Vec<Stat> = Vec::new();
    let mut tries = 0usize;
    while stats.len() < want && tries < want * 6 {
        tries += 1;
        match src.grab()? {
            Some(f) => {
                let (Some(depth), w, h) = (f.depth, f.depth_w, f.depth_h) else {
                    continue;
                };
                let s = stat(&depth, w as usize, h as usize);
                println!(
                    "帧 {:<2}：{}×{}  有效 {:>5.1}%  2×2 同值 {:>5.1}%  水平 {:>5.1}%  垂直 {:>5.1}%  块数 {}  → {}",
                    stats.len(),
                    s.w,
                    s.h,
                    s.valid * 100.0,
                    s.dup * 100.0,
                    s.hdup * 100.0,
                    s.vdup * 100.0,
                    s.blocks,
                    if s.hit { "**是 2×2 复制**" } else { "不是复制" }
                );
                stats.push(s);
            }
            None => continue,
        }
    }

    println!();
    if stats.is_empty() {
        anyhow::bail!("一帧深度都没取到：检查相机是否被占用、USB 是否 3.0");
    }

    let n = stats.len() as f64;
    let avg_dup = stats.iter().map(|s| s.dup).sum::<f64>() / n;
    let avg_valid = stats.iter().map(|s| s.valid).sum::<f64>() / n;
    let avg_h = stats.iter().map(|s| s.hdup).sum::<f64>() / n;
    let avg_v = stats.iter().map(|s| s.vdup).sum::<f64>() / n;
    let hits = stats.iter().filter(|s| s.hit).count();
    let (w, h) = (stats[0].w, stats[0].h);

    println!("---- 汇总（{} 帧） ----", stats.len());
    println!(
        "  实际尺寸 {w}×{h}；有效像素 {:.1}%；2×2 同值率平均 {:.1}%（阈值 {:.0}%）",
        avg_valid * 100.0,
        avg_dup * 100.0,
        DUP2X_HIT * 100.0
    );
    println!(
        "  水平相邻同值 {:.1}% / 垂直相邻同值 {:.1}%",
        avg_h * 100.0,
        avg_v * 100.0
    );
    println!("  命中帧数 {hits}/{}", stats.len());

    println!();
    if hits > 0 {
        println!(
            "  结论：**生产配置下确实是 2×2 复制放大**——独立空间样本只有 {}×{}，\
             生产入口会自动降采样再进降噪（`detect_2x2_dup` → `downsample_2x`）。",
            w / 2,
            h / 2
        );
        println!("  即 `R32-54` 的口径成立，`_ir_probe depth` 的 11% 是因为没开彩色/没设对齐。");
    } else if avg_dup < 0.5 {
        println!(
            "  结论：**生产配置下没有 2×2 复制**（同值率 {:.1}%，远低于阈值 {:.0}%）。\
             \n  注：`R32-54` 的「四相位 100% 同值」只出现在「`D2C_HW` + 深度请求 640×480」这一档\
             （用 `_depth_combo` 可复现），本档的重复来自 1.5 倍上采样，不触发降采样判据。",
            avg_dup * 100.0,
            DUP2X_HIT * 100.0
        );
    } else {
        println!(
            "  结论：**介于两者之间**（同值率 {:.1}%）：既不是纯复制，也不像全独立样本。\
             可能 SDK 做了平滑插值而非硬复制，需按 x/y 方向的自相关进一步判断。",
            avg_dup * 100.0
        );
    }

    Ok(())
}
