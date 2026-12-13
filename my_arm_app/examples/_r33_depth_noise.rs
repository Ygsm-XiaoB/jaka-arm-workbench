//! 静止多帧深度噪声实测（只读诊断：不动机械臂、不改 config、不写工程文件）。
//!
//! 给附录 H §8.2 与 EXP-38 提供实测值：现场面片 rms 3.31mm 里，**随机噪声**到底占多少。
//! 以前只有假设模型（单帧 σ_z≈2mm），没有同视位实测。
//!
//! # 用法
//!
//! ```text
//! target\release\examples\_r33_depth_noise.exe            # 默认 30 帧
//! target\release\examples\_r33_depth_noise.exe 60         # 60 帧
//! target\release\examples\_r33_depth_noise.exe 30 out.csv # 同时写逐像素统计
//! ```
//!
//! **机械臂必须静止**：所有帧共用一个位姿。**用 release 跑**：debug 的 JPEG 解码只有 1.6fps，
//! 帧间隔拉长后漂移会混进噪声统计。
//!
//! # 输出怎么读
//!
//! - `σ_z` 是**逐像素的时间标准差**，只反映随机噪声；它随 `√k` 下降，与拟合残差不是一回事；
//! - `飞点率` = 某帧该像素偏离自身时序中值超过 `JUMP_MM` 的比例，是**离群**的量，
//!   平均值不会把它压下去（中值对半数以内的离群免疫）；
//! - `空间相邻差` 是单帧内相邻像素的差，反映**表面形状 + 噪声**，与时间 σ 比较就能看出
//!   噪声是否已被空间平滑掉；
//! - 分区域统计按深度分位切开：`近端`取最靠前的 25%，`远端`取最靠后的 25%——
//!   工件比背景近，两边噪声特性常不一样（边缘飞点集中在近端）。
//!
//! 程序只读相机与 config：除你显式给的 CSV 外不写任何文件。

use std::time::Instant;

use my_arm_app::config;
use my_arm_app::vision::frame::DEPTH_UNIT_MM;

/// 判飞点的阈值（mm）：某帧偏离该像素的时序中值超过它就算一个飞点。
const JUMP_MM: f64 = 5.0;
/// 逐像素至少要这么多有效帧才参与 σ 统计（否则 1~2 个样本的 σ 没有意义）。
const MIN_SAMPLES: usize = 5;
/// 开流后先丢弃的帧数：首帧常是**未稳定帧**（自动曝光与深度收敛中）。
///
/// 实测首帧有效率只有 46%、`P98` 冲到 1053mm，而稳定后是 78% / 275mm。
/// 不预热就算 σ，这些帧会把时序统计整体拉大——本工具的数值会被误当成"传感器噪声"。
const WARMUP_FRAMES: usize = 10;

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    v[i.min(v.len() - 1)]
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30)
        .max(MIN_SAMPLES);
    let csv_path = args.get(1).cloned();

    let cfg = config::config();
    let mut src = my_arm_app::vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());
    println!("[提示] 机械臂必须静止、工件与背景都在视野内；本工具不改任何配置");

    // 预热：丢掉开流后最初几帧（自动曝光与深度收敛中，见 `WARMUP_FRAMES`）
    let mut warm = 0usize;
    for _ in 0..WARMUP_FRAMES {
        if src.grab()?.is_some() {
            warm += 1;
        }
    }
    println!("[预热] 丢弃前 {warm}/{WARMUP_FRAMES} 帧");

    // ---- 取帧 ----
    let mut w = 0usize;
    let mut h = 0usize;
    let mut frames: Vec<Vec<u16>> = Vec::with_capacity(n);
    let t0 = Instant::now();
    let mut dropped = 0usize;
    for _ in 0..n {
        let Some(f) = src.grab()? else {
            dropped += 1;
            continue;
        };
        let Some(d) = &f.depth else {
            dropped += 1;
            continue;
        };
        let (fw, fh) = (f.depth_w as usize, f.depth_h as usize);
        if fw == 0 || fh == 0 || d.len() < fw * fh {
            dropped += 1;
            continue;
        }
        if w == 0 {
            w = fw;
            h = fh;
            println!("[深度] {w}x{h}，计划 {} 帧", n);
        }
        if fw != w || fh != h {
            dropped += 1;
            continue;
        }
        frames.push(d.clone());
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let got = frames.len();
    anyhow::ensure!(
        got >= MIN_SAMPLES,
        "只取到 {got} 帧（丢 {dropped}）：相机没起来或尺寸不稳"
    );
    println!(
        "[取帧] {got}/{n} 帧，耗时 {elapsed:.2}s（{:.1} ms/帧，约 {:.1} fps）",
        1000.0 * elapsed / got as f64,
        got as f64 / elapsed
    );

    // ---- 逐像素时序统计 ----
    let npix = w * h;
    let mut buf: Vec<f64> = Vec::with_capacity(got);
    let mut sigma = vec![f64::NAN; npix];
    let mut median = vec![0.0f64; npix];
    let mut valid_ratio = vec![0.0f64; npix];
    let mut spike_cnt = vec![0usize; npix];
    let mut valid_frames = vec![0usize; npix];

    for i in 0..npix {
        buf.clear();
        let mut spikes = 0usize;
        // 先收有效值
        for f in &frames {
            let z = f[i] as f64 * DEPTH_UNIT_MM;
            if (100.0..=3000.0).contains(&z) {
                buf.push(z);
            }
        }
        valid_frames[i] = buf.len();
        valid_ratio[i] = buf.len() as f64 / got as f64;
        if buf.len() < MIN_SAMPLES {
            continue;
        }
        buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = buf[buf.len() / 2];
        median[i] = med;
        let mean = buf.iter().sum::<f64>() / buf.len() as f64;
        let var = buf.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (buf.len() - 1) as f64;
        sigma[i] = var.sqrt();
        // 飞点：逐帧偏离中值超过阈值（用原始帧，不只统计有效值）
        for f in &frames {
            let z = f[i] as f64 * DEPTH_UNIT_MM;
            if !(100.0..=3000.0).contains(&z) {
                continue;
            }
            if (z - med).abs() > JUMP_MM {
                spikes += 1;
            }
        }
        spike_cnt[i] = spikes;
    }

    // ---- 汇总 ----
    let sum_valid: usize = valid_frames.iter().sum();
    println!(
        "\n[有效率] 平均 {:.1}%（逐像素有效帧 / 总帧）",
        100.0 * sum_valid as f64 / (npix * got) as f64
    );

    let mut sg: Vec<f64> = sigma.iter().filter(|v| v.is_finite()).copied().collect();
    let mut valid_ratio_v: Vec<f64> = valid_ratio.to_vec();
    println!(
        "[有效率分布] P2 {:.1}%  P50 {:.1}%  P90 {:.1}%",
        100.0 * pct(&mut valid_ratio_v, 0.02),
        100.0 * pct(&mut valid_ratio_v.clone(), 0.5),
        100.0 * pct(&mut valid_ratio_v.clone(), 0.9)
    );
    println!(
        "\n[逐像素时序 σ_z]（{got} 帧，只统计有效帧 ≥{MIN_SAMPLES} 的 {} 像素）",
        sg.len()
    );
    if !sg.is_empty() {
        println!(
            "        P50 {:.3}  P90 {:.3}  P99 {:.3}  max {:.3} mm",
            pct(&mut sg.clone(), 0.5),
            pct(&mut sg.clone(), 0.9),
            pct(&mut sg.clone(), 0.99),
            pct(&mut sg, 0.999)
        );
        println!(
            "        平均 20 帧后预期 σ ≈ {:.3} mm（按 √20 压）",
            pct(&mut sigma.iter().filter(|v| v.is_finite()).copied().collect::<Vec<_>>(), 0.5)
                / 20f64.sqrt()
        );
    }

    let spikes: Vec<f64> = spike_cnt
        .iter()
        .zip(valid_frames.iter())
        .filter(|(_, vf)| **vf >= MIN_SAMPLES)
        .map(|(s, vf)| *s as f64 / *vf as f64)
        .collect();
    if !spikes.is_empty() {
        let mut s2 = spikes.clone();
        println!(
            "\n[飞点率]（偏离自身时序中值 > {JUMP_MM:.1}mm 的帧占比）\n        \
             平均 {:.3}%  P50 {:.3}%  P90 {:.3}%  P99 {:.3}%",
            100.0 * spikes.iter().sum::<f64>() / spikes.len() as f64,
            100.0 * pct(&mut s2.clone(), 0.5),
            100.0 * pct(&mut s2.clone(), 0.9),
            100.0 * pct(&mut s2, 0.99)
        );
    }

    // ---- 空间相邻差（用逐像素中值构成的"零噪声图"和单帧对比）----
    let mut med_img: Vec<f64> = vec![0.0; npix];
    for i in 0..npix {
        if median[i] > 0.0 {
            med_img[i] = median[i];
        }
    }
    let spat = |img: &[f64]| -> Vec<f64> {
        let mut v = Vec::with_capacity(npix * 2);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if img[i] <= 0.0 {
                    continue;
                }
                if x + 1 < w && img[i + 1] > 0.0 {
                    v.push((img[i] - img[i + 1]).abs());
                }
                if y + 1 < h && img[i + w] > 0.0 {
                    v.push((img[i] - img[i + w]).abs());
                }
            }
        }
        v
    };
    let s_med = spat(&med_img);
    let first: Vec<f64> = frames[0].iter().map(|&r| r as f64 * DEPTH_UNIT_MM).collect();
    let s_raw = spat(&first);
    let mut a = s_med.clone();
    let mut b = s_raw.clone();
    if !a.is_empty() && !b.is_empty() {
        println!(
            "\n[空间相邻差]（|z(i) − z(i+1)|，mm）\n        \
             时序中值图：P50 {:.2}  P90 {:.2}  P99 {:.2}\n        \
             单帧原图  ：P50 {:.2}  P90 {:.2}  P99 {:.2}",
            pct(&mut a.clone(), 0.5),
            pct(&mut a.clone(), 0.9),
            pct(&mut a, 0.99),
            pct(&mut b.clone(), 0.5),
            pct(&mut b.clone(), 0.9),
            pct(&mut b, 0.99)
        );
    }

    // ---- 分区域：近端 25% / 远端 25% ----
    let mut allz: Vec<f64> = med_img.iter().filter(|&&v| v > 0.0).copied().collect();
    if !allz.is_empty() {
        let z25 = pct(&mut allz.clone(), 0.25);
        let z75 = pct(&mut allz, 0.75);
        for (tag, keep_near) in [("近端 25%（工件侧）", true), ("远端 25%（背景侧）", false)] {
            let mut sv = Vec::new();
            let mut sp = Vec::new();
            for i in 0..npix {
                if median[i] <= 0.0 {
                    continue;
                }
                let inzone = if keep_near {
                    median[i] <= z25
                } else {
                    median[i] >= z75
                };
                if !inzone || !sigma[i].is_finite() || valid_frames[i] < MIN_SAMPLES {
                    continue;
                }
                sv.push(sigma[i]);
                sp.push(spike_cnt[i] as f64 / valid_frames[i] as f64);
            }
            if sv.is_empty() {
                continue;
            }
            let mut sv2 = sv.clone();
            let mut sp2 = sp.clone();
            println!(
                "\n[{tag}] {} 像素\n        σ_z  P50 {:.3}  P90 {:.3}  P99 {:.3} mm\n        \
                 飞点率 平均 {:.3}%  P90 {:.3}%",
                sv.len(),
                pct(&mut sv2.clone(), 0.5),
                pct(&mut sv2.clone(), 0.9),
                pct(&mut sv2, 0.99),
                100.0 * sp.iter().sum::<f64>() / sp.len() as f64,
                100.0 * pct(&mut sp2, 0.9)
            );
        }
    }

    // ---- CSV ----
    if let Some(path) = csv_path {
        let mut s = String::from("idx,x,y,median_mm,sigma_mm,valid_frames,valid_ratio,spike_ratio\n");
        for i in 0..npix {
            if median[i] <= 0.0 {
                continue;
            }
            s.push_str(&format!(
                "{i},{},{},{:.3},{:.4},{},{:.3},{:.4}\n",
                i % w,
                i / w,
                median[i],
                sigma[i],
                valid_frames[i],
                valid_ratio[i],
                if valid_frames[i] > 0 {
                    spike_cnt[i] as f64 / valid_frames[i] as f64
                } else {
                    0.0
                }
            ));
        }
        std::fs::write(&path, s)?;
        println!("\n[CSV] 已写入 {path}");
    }
    Ok(())
}
