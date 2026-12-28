//! 预览耗时基准（P0 实测）：分辨率 × 形状 × 视位，噪声单帧开销，以及像素级并行的加速比。
//!
//! 目的只有一个：给"拖动滑块时同步预览"定档位阈值。判据是**单帧耗时**，
//! 不是整次实验耗时——`r36eval` 只打印"95 次共多少秒"，平均到单帧没有意义
//! （不同形状差一个量级）。
//!
//! ```text
//! cargo +nightly run --release --example sim_lab -- previewbench <产物目录>
//! ```
//!
//! 只调 [`super::surface_eval::render_shape_at`] / [`super::surface_eval::render_shape_par`]
//! （与生产实验同一条求交代码），不复制算法。噪声走 [`super::depth_noise::NoiseEngine`]；
//! 该引擎当前按 `LW × LH` 写死（`depth_noise.rs:635`），所以噪声只测 640×400 口径。
//!
//! 两个注意点：
//! - 每个组合先跑 1 次预热再计时（首个 Render 的分配会把页表摸一遍，不预热会虚高）；
//! - 取中位数而不是均值：偶发一次被系统调度打断，均值就废了。

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde_json::{json, Value};

use super::depth_noise::{
    colored_field_wh, Intr640, LW, LH, NoiseEngine, NoiseMode, NoiseModel, Pose, Render,
    TABLE_Z_MM, V3_LAYER_FIELD_PX, V3_SIGN_FIELD_PX,
};
use super::common::Rnd;
use super::surface_eval::{
    pose_aim, ray_gap, render_shape_at, render_shape_par, scaled_intr, shape_of, Outline,
    ShapeKind, ShapeSpec,
};
use nalgebra as na;

/// 参与基准的形状：覆盖"最快（平面）/ 中等（鞍面、球冠）/ 最慢（波纹、台阶）"。
const KINDS: [ShapeKind; 5] = [
    ShapeKind::Plane,
    ShapeKind::Saddle,
    ShapeKind::Dome,
    ShapeKind::Ripple,
    ShapeKind::Step,
];

/// 分辨率档位：(宽, 高, 名字, 档位标签)
const SIZES: [(usize, usize, &str, &str); 5] = [
    (160, 100, "160×100", "粗档候选"),
    (320, 200, "320×200", "中档候选"),
    (640, 400, "640×400", "分析口径"),
    (848, 530, "848×530", "实机深度档"),
    (1280, 800, "1280×800", "实机全幅"),
];

const WARMUP: usize = 1;
const REPEAT: usize = 5;

pub fn previewbench(out: &Path) -> Result<String> {
    let cfg_arc = my_arm_app::config::config();
    let intr = Intr640::from_cfg(cfg_arc.as_ref())?;
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    // ---- 1) 渲染：分辨率 × 形状（正面视位） ----
    let mut render_rows: Vec<Value> = Vec::new();
    let mut table: Vec<Vec<f64>> = Vec::new(); // [形状][档位] 中位耗时 ms
    for &kind in &KINDS {
        let mut row = Vec::new();
        for &(w, h, name, tag) in &SIZES {
            let (ms, px) = bench_render(kind, w, h, &intr, 0.0, 0.0);
            println!(
                "[previewbench] 渲染 {} {}：{ms:.1} ms（{} 像素）",
                shape_label(kind),
                name,
                px
            );
            render_rows.push(json!({
                "shape": shape_label(kind), "w": w, "h": h, "size": name, "tier": tag,
                "ms": round1(ms), "px": px,
                "ns_per_px": round1(ms * 1.0e6 / px as f64),
            }));
            row.push(ms);
        }
        table.push(row);
    }

    // ---- 2) 视位影响：848×530 上正面 vs 15° 倾角 ----
    let mut view_rows: Vec<Value> = Vec::new();
    for &kind in &KINDS {
        let (ms0, _) = bench_render(kind, 848, 530, &intr, 0.0, 0.0);
        let (ms15, _) = bench_render(kind, 848, 530, &intr, 15.0, 0.0);
        println!(
            "[previewbench] 视位 {}：正面 {ms0:.1} ms / 倾角15° {ms15:.1} ms",
            shape_label(kind)
        );
        view_rows.push(json!({
            "shape": shape_label(kind),
            "ms_front": round1(ms0),
            "ms_tilt15": round1(ms15),
            "ratio": round3(if ms0 > 0.0 { ms15 / ms0 } else { 0.0 }),
        }));
    }

    // ---- 3) 噪声：640×400 口径（引擎当前能力） ----
    let mut noise_rows: Vec<Value> = Vec::new();
    for &(label, mode) in &[
        ("无噪声", NoiseMode::Clean),
        ("轻噪声（纸盒级）", NoiseMode::Mild),
        ("重噪声+视差层（本机工件级）", NoiseMode::SevereV3),
    ] {
        let (new_ms, frame_ms) = bench_noise(mode, &intr);
        // 一批 60 帧的口径：每视位 1 次 new + 60 次 next_depth
        let batch_ms = new_ms + 60.0 * frame_ms;
        println!(
            "[previewbench] 噪声 {label}：new {new_ms:.1} ms / 帧 {frame_ms:.1} ms / 60 帧合计 {batch_ms:.0} ms"
        );
        noise_rows.push(json!({
            "mode": label,
            "engine_new_ms": round1(new_ms),
            "per_frame_ms": round1(frame_ms),
            "batch_60f_ms": round1(batch_ms),
            "resolution": "640×400",
        }));
    }

    // ---- 4) 线性性自检：同形状下耗时 / 像素数是否大致恒定 ----
    let mut linearity: Vec<Value> = Vec::new();
    for (i, &kind) in KINDS.iter().enumerate() {
        let row = &table[i];
        let ref_ns = row[2] * 1.0e6 / (640.0 * 400.0); // 以 640×400 为基准
        let ratios: Vec<f64> = (0..SIZES.len())
            .map(|k| {
                let (w, h, ..) = SIZES[k];
                let ns = row[k] * 1.0e6 / (w * h) as f64;
                if ref_ns > 0.0 { ns / ref_ns } else { 0.0 }
            })
            .collect();
        println!(
            "[previewbench] 线性性 {}：{}",
            shape_label(kind),
            ratios
                .iter()
                .map(|v| format!("{v:.2}×"))
                .collect::<Vec<_>>()
                .join(" / ")
        );
        linearity.push(json!({
            "shape": shape_label(kind),
            "ns_per_px_ratio_vs_640x400": ratios.iter().map(|v| round3(*v)).collect::<Vec<_>>(),
        }));
    }

    // ---- 5) 像素级并行：加速比 + 位模式一致性 ----
    //
    // 像素之间无依赖，所以并行版与串行版的每个像素运算序列**逐条相同**，
    // 结果必须逐位相同（不是"近似"）。这一条同时是并行正确性的验收判据。
    println!("[previewbench] 可用并行度：{cores}");
    let mut par_rows: Vec<Value> = Vec::new();
    let mut par_best_worst = 0.0f64;
    // 线程档位：1 为基线，往上取 2 的幂；不超过可用并行度的 2 倍（超订本身也是观测项）
    let thread_set: Vec<usize> = [1usize, 2, 4, 8, 16, 32]
        .into_iter()
        .filter(|t| *t <= (cores * 2).max(2))
        .collect();
    for &kind in &[ShapeKind::Plane, ShapeKind::Ripple] {
        let spec = shape_of(kind, 100.0);
        let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
        let pose = pose_aim(spec.g0_mm, dist, 0.0, 0.0);

        // 位一致性：8 线程 vs 串行，逐位比较
        let a = render_shape_at(&spec, &pose, &intr, 848, 530);
        let b = render_shape_par(&spec, &pose, &intr, 848, 530, 8);
        let bitwise = a.z.len() == b.z.len()
            && a.z.iter().zip(&b.z).all(|(x, y)| x.to_bits() == y.to_bits())
            && a.kind == b.kind
            && a.px.iter().zip(&b.px).all(|(x, y)| x.to_bits() == y.to_bits());

        let mut base = 0.0f64;
        let mut best = f64::INFINITY;
        for &nt in thread_set.iter() {
            let ms = bench_render_par(&spec, &pose, &intr, 848, 530, nt);
            if nt == 1 {
                base = ms;
            }
            if ms < best {
                best = ms;
            }
            println!(
                "[previewbench] 并行 {} {nt} 线程：{ms:.1} ms（加速 {:.2}×，位一致 {bitwise}）",
                shape_label(kind),
                if base > 0.0 { base / ms } else { 0.0 }
            );
            par_rows.push(json!({
                "shape": shape_label(kind), "threads": nt, "ms": round1(ms),
                "speedup": round2(if ms > 0.0 { base / ms } else { 0.0 }),
                "bitwise_equal": bitwise,
            }));
        }
        par_best_worst = par_best_worst.max(best);
    }

    // ---- 6) 相干性：用左邻交点收紧搜索区间 ----
    //
    // 三个变体分离三个因素：
    //   (1, 60) 只缩区间、不动二分次数 → "区间变小"本身值多少
    //   (1, 20) 缩区间 + 减少二分       → "二分次数"值多少
    //   (8/16, 20) 再叠并行             → 三者合起来
    //
    // 一致性只对最终组合 (8 线程, 20 次二分) 核对：kind 必须完全一致，
    // 工件像素的 |Δz| 必须 < 1e-3 mm（0.1 mm 码值的百分之一）。
    let mut coh_rows: Vec<Value> = Vec::new();
    let mut coh_check: Vec<Value> = Vec::new();
    let coh_shapes = [
        ShapeKind::Plane,
        ShapeKind::Saddle,
        ShapeKind::Ripple,
        ShapeKind::Step,
    ];
    let mut coh_best_worst = 0.0f64;
    for &kind in &coh_shapes {
        let spec = shape_of(kind, 100.0);
        let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
        let pose = pose_aim(spec.g0_mm, dist, 0.0, 0.0);
        let (base_ms, _) = bench_render(kind, 848, 530, &intr, 0.0, 0.0);
        let mut best = f64::INFINITY;
        for &(thr, bis) in &[(1usize, 60usize), (1, 20), (8, 60), (8, 20), (16, 20)] {
            let (ms, st) = bench_coherent(&spec, &pose, &intr, 848, 530, thr, bis);
            if ms < best {
                best = ms;
            }
            println!(
                "[previewbench] 相干 {} 线程{thr}/二分{bis}：{ms:.1} ms（加速 {:.2}×，提示命中 {:.1}%，回退 {:.1}%，平均段 {:.1}）",
                shape_label(kind),
                base_ms / ms.max(1e-6),
                st.hint_rate() * 100.0,
                st.fallback_rate() * 100.0,
                st.avg_seg()
            );
            coh_rows.push(json!({
                "shape": shape_label(kind),
                "threads": thr,
                "bisect": bis,
                "ms": round1(ms),
                "speedup_vs_full_single": round2(base_ms / ms.max(1e-6)),
                "hint_rate": round3(st.hint_rate()),
                "fallback_rate": round3(st.fallback_rate()),
                "avg_seg": round1(st.avg_seg()),
            }));
        }
        coh_best_worst = coh_best_worst.max(best);

        // 一致性核对（最终组合）
        let full = render_shape_at(&spec, &pose, &intr, 848, 530);
        let (r, _) = render_shape_coherent_par(&spec, &pose, &intr, 848, 530, 8, 20);
        let mut kind_same = true;
        let mut max_dz = 0.0f64;
        for i in 0..r.z.len() {
            if r.kind[i] != full.kind[i] {
                kind_same = false;
            }
            if full.kind[i] == 2 && r.kind[i] == 2 {
                max_dz = max_dz.max((full.z[i] as f64 - r.z[i] as f64).abs());
            }
        }
        println!(
            "[previewbench] 相干一致性 {}：kind 一致={kind_same}，max|Δz|={max_dz:.2e} mm",
            shape_label(kind)
        );
        coh_check.push(json!({
            "shape": shape_label(kind),
            "kind_equal": kind_same,
            "max_abs_dz_mm": max_dz,
        }));
    }

    // ---- 7) 全量消融：多线程 + 相干 + A1 + A2 + A3 ----
    //
    // 逐项叠加，看每一步各自的贡献与副作用。参考真值 = 原全搜索（`render_shape_at`）。
    let mut ab_rows: Vec<Value> = Vec::new();
    let mut ab_check: Vec<Value> = Vec::new();
    let mut ab_full_worst = 0.0f64;
    let ab_shapes = [
        ShapeKind::Plane,
        ShapeKind::Saddle,
        ShapeKind::Dome,
        ShapeKind::Ripple,
        ShapeKind::Step,
    ];
    let combos: [(&str, Opts, usize); 7] = [
        ("S0 全搜索·1 线程", Opts::off(), 1),
        ("S1 +并行 16", Opts::off(), 16),
        (
            "S2 +相干",
            Opts { coherent: true, a1: false, a2: false, a3: false, bisect: 20 },
            16,
        ),
        (
            "S3 +A1",
            Opts { coherent: true, a1: true, a2: false, a3: false, bisect: 20 },
            16,
        ),
        (
            "S4 +A2",
            Opts { coherent: true, a1: true, a2: true, a3: false, bisect: 20 },
            16,
        ),
        (
            "S5 +A3（全量）",
            Opts { coherent: true, a1: true, a2: true, a3: true, bisect: 20 },
            16,
        ),
        // 对照：关掉 A1，让 A3 独自承担"桌面大区间跳空"。用来回答
        // "A3 能不能替代 A1"——能替代的话，将来接 STL/非解析轮廓时就不必为 A1 写轮廓求交。
        (
            "S6 相干+A2+A3（关 A1）",
            Opts { coherent: true, a1: false, a2: true, a3: true, bisect: 20 },
            16,
        ),
    ];
    for &kind in &ab_shapes {
        let spec = shape_of(kind, 100.0);
        let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
        let pose = pose_aim(spec.g0_mm, dist, 0.0, 0.0);
        let reference = render_shape_at(&spec, &pose, &intr, 848, 530);
        let mut checks: Vec<Value> = Vec::new();
        for &(label, opts, thr) in &combos {
            let (ms, st) = bench_full(&spec, &pose, &intr, 848, 530, thr, opts);
            if label.starts_with("S5") {
                ab_full_worst = ab_full_worst.max(ms);
            }
            let (r, _) = render_shape_full(&spec, &pose, &intr, 848, 530, thr, opts);
            let mut kind_same = true;
            let mut max_dz = 0.0f64;
            for i in 0..r.z.len() {
                if r.kind[i] != reference.kind[i] {
                    kind_same = false;
                }
                if reference.kind[i] == 2 && r.kind[i] == 2 {
                    max_dz = max_dz.max((reference.z[i] as f64 - r.z[i] as f64).abs());
                }
            }
            println!(
                "[previewbench] 消融 {} {label}：{ms:.1} ms（桌面 {:.1}%，A2 {:.1}%，A3 {:.1}%，相干 {:.1}%，回退 {:.1}%，全搜 {:.1}%）",
                shape_label(kind),
                st.ratio(st.desk) * 100.0,
                st.ratio(st.a2) * 100.0,
                st.ratio(st.a3) * 100.0,
                st.ratio(st.seg) * 100.0,
                st.ratio(st.fallback) * 100.0,
                st.ratio(st.full) * 100.0
            );
            ab_rows.push(json!({
                "shape": shape_label(kind),
                "combo": label,
                "threads": thr,
                "ms": round1(ms),
                "speedup_vs_S0": 0.0, // 下面统一填
                "desk_frac": round3(st.ratio(st.desk)),
                "a2_frac": round3(st.ratio(st.a2)),
                "a3_frac": round3(st.ratio(st.a3)),
                "coh_frac": round3(st.ratio(st.seg)),
                "fallback_frac": round3(st.ratio(st.fallback)),
                "full_frac": round3(st.ratio(st.full)),
            }));
            checks.push(json!({
                "combo": label, "kind_equal": kind_same, "max_abs_dz_mm": max_dz,
            }));
        }
        // 用 S0 填加速比
        let base = ab_rows[ab_rows.len() - combos.len()]["ms"].as_f64().unwrap_or(0.0);
        let n0 = ab_rows.len() - combos.len();
        for i in n0..ab_rows.len() {
            let ms = ab_rows[i]["ms"].as_f64().unwrap_or(0.0);
            if let Some(o) = ab_rows[i].as_object_mut() {
                o.insert("speedup_vs_S0".to_string(), json!(round2(base / ms.max(1e-6))));
            }
        }
        ab_check.push(json!({ "shape": shape_label(kind), "combos": checks }));
    }

    // ---- 8) 单帧噪声成本（按分辨率实测） ----
    let noise_frame_rows = bench_noise_frame(&intr);
    for v in &noise_frame_rows {
        println!(
            "[previewbench] 噪声单帧 {}（核{}缩放）：随机场 {:.1} ms + 逐像素 {:.1} ms = **{:.1} ms**",
            v["size"].as_str().unwrap_or(""),
            if v["kernel_scaled"].as_bool().unwrap_or(false) { "同比" } else { "不" },
            v["field_ms"].as_f64().unwrap_or(0.0),
            v["tail_ms"].as_f64().unwrap_or(0.0),
            v["frame_ms"].as_f64().unwrap_or(0.0)
        );
    }

    // ---- 9) 噪声分辨率迁移：640 上采样 vs 848 同比缩放 ----
    let (mig_rows, mig_verdict) = bench_noise_migration();

    // ---- 10) 振动：生成时"要不要逐帧渲染" ----
    let (vib_scan, vib_frames, vib_verdict) = bench_vibration(&intr, 16);

    // ---- 11) 汇总与判据 ----
    let verdict = verdict(&table, par_best_worst, coh_best_worst, ab_full_worst);
    let md = report_md(
        &table,
        &render_rows,
        &view_rows,
        &noise_rows,
        &linearity,
        &par_rows,
        &coh_rows,
        &coh_check,
        coh_best_worst,
        &ab_rows,
        &ab_check,
        &vib_scan,
        &vib_frames,
        &vib_verdict,
        &noise_frame_rows,
        &mig_rows,
        &mig_verdict,
        cores,
        &verdict,
    );

    std::fs::write(out.join("preview_bench.md"), &md)?;
    std::fs::write(
        out.join("preview_bench.json"),
        serde_json::to_string_pretty(&json!({
            "note": "单帧渲染耗时，中位数（预热 1 次 + 采样 5 次）；噪声为 640×400 口径",
            "repeat": REPEAT,
            "available_parallelism": cores,
            "sizes": SIZES.iter().map(|&(w,h,n,t)| json!({"w":w,"h":h,"size":n,"tier":t})).collect::<Vec<_>>(),
            "render": render_rows,
            "view": view_rows,
            "noise": noise_rows,
            "linearity": linearity,
            "parallel": par_rows,
            "coherent": coh_rows,
            "coherent_check": coh_check,
            "ablation": ab_rows,
            "ablation_check": ab_check,
            "vibration_scan": vib_scan,
            "vibration_frames": vib_frames,
            "vibration_verdict": vib_verdict,
            "noise_frame": noise_frame_rows,
            "noise_migration": mig_rows,
            "noise_migration_verdict": mig_verdict,
            "verdict": verdict,
        }))?,
    )?;

    Ok(format!(
        "产物：{}\n{}",
        out.join("preview_bench.md").display(),
        verdict.join("\n")
    ))
}

/// 单形状 × 单分辨率的渲染中位耗时（ms）与像素数。
fn bench_render(
    kind: ShapeKind,
    w: usize,
    h: usize,
    intr: &Intr640,
    alpha: f64,
    beta: f64,
) -> (f64, usize) {
    let spec = shape_of(kind, 100.0);
    let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
    let pose = pose_aim(spec.g0_mm, dist, alpha, beta);
    let mut samples = Vec::with_capacity(REPEAT);
    for i in 0..(WARMUP + REPEAT) {
        let t0 = Instant::now();
        let r = render_shape_at(&spec, &pose, intr, w, h);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&r);
        if i >= WARMUP {
            samples.push(dt);
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (samples[samples.len() / 2], w * h)
}

/// 并行版渲染中位耗时（ms）。
fn bench_render_par(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
) -> f64 {
    let mut samples = Vec::with_capacity(REPEAT);
    for i in 0..(WARMUP + REPEAT) {
        let t0 = Instant::now();
        let r = render_shape_par(spec, pose, intr, w, h, threads);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&r);
        if i >= WARMUP {
            samples.push(dt);
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    samples[samples.len() / 2]
}

// ==========================================================================
// 相干性实验（候选算法；验证有效后再迁入 surface_eval）
// ==========================================================================

/// 相干性渲染的统计量。
#[derive(Clone, Copy, Default, Debug)]
pub struct CoherentStat {
    /// 行首像素：没有左邻可用，走全区间。
    pub full: usize,
    /// 有左邻提示，且在小区域内就找到。
    pub hint_hit: usize,
    /// 有提示但小区域没找到，回退全区间。
    pub fallback: usize,
    /// 小区域段数之和（只统计 `hint_hit`，用来算平均段数）。
    pub seg_sum: usize,
}

impl CoherentStat {
    fn merge(&mut self, o: Self) {
        self.full += o.full;
        self.hint_hit += o.hint_hit;
        self.fallback += o.fallback;
        self.seg_sum += o.seg_sum;
    }
    /// 提示命中率（占全部像素）。
    fn hint_rate(&self) -> f64 {
        let n = self.full + self.hint_hit + self.fallback;
        if n == 0 { 0.0 } else { self.hint_hit as f64 / n as f64 }
    }
    /// 回退率（占"有提示"的像素）。
    fn fallback_rate(&self) -> f64 {
        let n = self.hint_hit + self.fallback;
        if n == 0 { 0.0 } else { self.fallback as f64 / n as f64 }
    }
    /// 小区域平均段数。
    fn avg_seg(&self) -> f64 {
        if self.hint_hit == 0 { 0.0 } else { self.seg_sum as f64 / self.hint_hit as f64 }
    }
}

/// 在一段区间里找第一个"从正到负"的交点，再二分 `bisect` 次。
fn march_bisect(
    spec: &ShapeSpec,
    pose: &Pose,
    d: &na::Vector3<f64>,
    lo: f64,
    hi: f64,
    segs: usize,
    bisect: usize,
) -> Option<(f64, f64, f64)> {
    if hi <= lo || segs == 0 {
        return None;
    }
    let mut g_prev = lo;
    let (mut h_prev, _, _) = ray_gap(spec, &pose.c, d, g_prev);
    for i in 1..=segs {
        let g = lo + (hi - lo) * (i as f64 / segs as f64);
        let (h, _, _) = ray_gap(spec, &pose.c, d, g);
        if h <= 0.0 && h_prev > 0.0 {
            let (mut a, mut b) = (g_prev, g);
            for _ in 0..bisect {
                let m = 0.5 * (a + b);
                let (hm, _, _) = ray_gap(spec, &pose.c, d, m);
                if hm > 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            let gh = 0.5 * (a + b);
            let p = pose.c + d * gh;
            if spec.inside(p.x, p.y) && p.z > 0.0 {
                return Some((gh, p.x, p.y));
            }
        }
        g_prev = g;
        h_prev = h;
    }
    None
}

/// 相干性渲染（按行分块并行；块内逐行、行内从左到右）。
///
/// **依据**：相邻像素的交点通常只差"一个像素足迹 × 表面斜率"。所以用左邻的命中深度 `g_hint`
/// 把搜索区间从 `[1e-3, g_table]`（可达数百 mm）收到 `[g_hint − Δ, g_hint + Δ]`（几 mm），
/// 段数随之减少；二分次数也不必再给 60 次——区间变小后 60 次远超 0.1 mm 的码值量化。
///
/// **正确性靠回退**：小区域里找不到变号就回退全区间重找，所以它不改变结果，
/// 只改变"大多数像素花多少次求值"。
///
/// `threads` 是行块数（= 线程数），`bisect` 是二分收敛次数。
pub fn render_shape_coherent_par(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    bisect: usize,
) -> (Render, CoherentStat) {
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let mut px = vec![0.0f32; w * h];
    let mut py = vec![0.0f32; w * h];
    let intr_s = scaled_intr(intr, w, h);
    let foot_mm = (pose.c.z / intr_s.0).abs().max(1e-3);
    let mut st = CoherentStat::default();
    let nt = threads.max(1).min(h.max(1));
    if nt == 1 {
        render_rows_coherent(
            spec, pose, intr_s, w, 0, h, bisect, foot_mm, &mut z, &mut kind, &mut px, &mut py,
            &mut st,
        );
        return (Render { z, kind, px, py }, st);
    }
    let rows_per = h.div_ceil(nt);
    std::thread::scope(|s| {
        let mut zc = z.chunks_mut(rows_per * w);
        let mut kc = kind.chunks_mut(rows_per * w);
        let mut xc = px.chunks_mut(rows_per * w);
        let mut yc = py.chunks_mut(rows_per * w);
        let mut v0 = 0usize;
        let mut handles = Vec::new();
        while let (Some(zz), Some(kk), Some(xx), Some(yy)) =
            (zc.next(), kc.next(), xc.next(), yc.next())
        {
            let rows = zz.len() / w;
            let start = v0;
            let end = (v0 + rows).min(h);
            v0 = end;
            handles.push(s.spawn(move || {
                let mut st2 = CoherentStat::default();
                render_rows_coherent(
                    spec, pose, intr_s, w, start, end, bisect, foot_mm, zz, kk, xx, yy, &mut st2,
                );
                st2
            }));
        }
        for hd in handles {
            st.merge(hd.join().unwrap_or_default());
        }
    });
    (Render { z, kind, px, py }, st)
}

#[allow(clippy::too_many_arguments)]
fn render_rows_coherent(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: (f64, f64, f64, f64),
    w: usize,
    v0: usize,
    v1: usize,
    bisect: usize,
    foot_mm: f64,
    z: &mut [f32],
    kind: &mut [u8],
    px: &mut [f32],
    py: &mut [f32],
    st: &mut CoherentStat,
) {
    let (fx, fy, cx, cy) = intr;
    const MARCH: usize = 96;
    const G_LO: f64 = 1.0e-3;
    for v in v0..v1 {
        let base = (v - v0) * w;
        // 行内相干：左邻的命中深度与工件坐标
        let mut g_hint: Option<f64> = None;
        let mut xy_hint: Option<(f64, f64)> = None;
        for u in 0..w {
            let dc = na::Vector3::new((u as f64 - cx) / fx, (v as f64 - cy) / fy, 1.0);
            let d = pose.r * dc;
            let idx = base + u;
            let g_table = if d.z < -1e-9 { pose.c.z / (-d.z) } else { f64::INFINITY };
            if !g_table.is_finite() || g_table <= G_LO {
                g_hint = None;
                xy_hint = None;
                continue;
            }
            // 用左邻提示收紧区间
            let (lo, hi, segs, has_hint) = match (g_hint, xy_hint) {
                (Some(gp), Some((xh, yh))) => {
                    let (gx, gy) = spec.grad(xh, yh);
                    let slope = (gx * gx + gy * gy).sqrt();
                    // 一个像素足迹上的高度变化，安全系数 4
                    let delta =
                        ((slope + 1.0) * foot_mm * 4.0).clamp(0.5, (0.5 * g_table).max(0.5));
                    let lo = (gp - delta).max(G_LO);
                    let hi = (gp + delta).min(g_table);
                    if hi <= lo {
                        (G_LO, g_table, MARCH, false)
                    } else {
                        let span_full = (g_table - G_LO).max(1e-6);
                        let step_ref = span_full / MARCH as f64;
                        let seg = (((hi - lo) / step_ref).ceil() as usize).clamp(8, MARCH);
                        (lo, hi, seg, true)
                    }
                }
                _ => (G_LO, g_table, MARCH, false),
            };
            let mut hit = march_bisect(spec, pose, &d, lo, hi, segs, bisect);
            if hit.is_none() && has_hint {
                // 小区域没找到 → 回退全区间（保证不漏）
                st.fallback += 1;
                hit = march_bisect(spec, pose, &d, G_LO, g_table, MARCH, bisect);
            } else if has_hint {
                st.hint_hit += 1;
                st.seg_sum += segs;
            } else {
                st.full += 1;
            }

            match hit {
                Some((g, x, y)) => {
                    z[idx] = g as f32;
                    kind[idx] = 2;
                    px[idx] = x as f32;
                    py[idx] = y as f32;
                    g_hint = Some(g);
                    xy_hint = Some((x, y));
                }
                None => {
                    z[idx] = g_table as f32;
                    kind[idx] = 1;
                    // 桌面像素不给下一个像素当提示：桌面深度沿行变化快，且桌面本应由 A1 一次出局
                    g_hint = None;
                    xy_hint = None;
                }
            }
        }
    }
}

/// 相干性渲染的中位耗时（ms）与统计量（统计取最后一次采样）。
fn bench_coherent(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    bisect: usize,
) -> (f64, CoherentStat) {
    let mut samples = Vec::with_capacity(REPEAT);
    let mut st = CoherentStat::default();
    for i in 0..(WARMUP + REPEAT) {
        let t0 = Instant::now();
        let (r, s2) = render_shape_coherent_par(spec, pose, intr, w, h, threads, bisect);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&r);
        if i >= WARMUP {
            samples.push(dt);
            st = s2;
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (samples[samples.len() / 2], st)
}

// ==========================================================================
// 全量实验：多线程 + 相干 + A1 + A2 + A3（消融）
// ==========================================================================

/// 渲染特性开关（消融实验用）。
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// 相干性：用左邻命中深度收紧区间。
    pub coherent: bool,
    /// A1：射线整段在轮廓外时，一次返回桌面深度。
    pub a1: bool,
    /// A2：解析求交（平面 / 鞍面 / 球冠 / 圆柱脊槽）。
    pub a2: bool,
    /// A3：Lipschitz 步进 + 二分收尾（替代固定 96 段）。
    pub a3: bool,
    /// 二分次数。
    pub bisect: usize,
}

impl Opts {
    fn off() -> Self {
        Self { coherent: false, a1: false, a2: false, a3: false, bisect: 60 }
    }
    fn label(&self) -> String {
        let mut v = Vec::new();
        if self.coherent { v.push("相干"); }
        if self.a1 { v.push("A1"); }
        if self.a2 { v.push("A2"); }
        if self.a3 { v.push("A3"); }
        if v.is_empty() { "全搜索".to_string() } else { v.join("+") }
    }
}

/// 每像素最终走了哪条路（用于说明收益从哪来）。
#[derive(Clone, Copy, Default, Debug)]
pub struct PathStat {
    pub desk: usize,
    pub a2: usize,
    pub a3: usize,
    pub seg: usize,
    pub fallback: usize,
    pub full: usize,
}

impl PathStat {
    fn merge(&mut self, o: Self) {
        self.desk += o.desk;
        self.a2 += o.a2;
        self.a3 += o.a3;
        self.seg += o.seg;
        self.fallback += o.fallback;
        self.full += o.full;
    }
    fn total(&self) -> usize {
        self.desk + self.a2 + self.a3 + self.seg + self.fallback + self.full
    }
    fn ratio(&self, v: usize) -> f64 {
        if self.total() == 0 { 0.0 } else { v as f64 / self.total() as f64 }
    }
}

/// 二次方程 `a γ² + b γ + c = 0` 的实根（升序），返回 `(根, 个数)`。
///
/// **不用 `Vec`**：这个函数每个像素调一次，堆分配会成为 A2 的全部开销
/// （实测：用 `Vec` 时平面 A2 比"相干 + 8 段"还慢 15%）。
fn quad_roots(a: f64, b: f64, c: f64) -> ([f64; 2], usize) {
    if a.abs() < 1e-12 {
        if b.abs() < 1e-12 {
            return ([0.0; 2], 0);
        }
        return ([-c / b, 0.0], 1);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return ([0.0; 2], 0);
    }
    let s = disc.sqrt();
    let r0 = (-b - s) / (2.0 * a);
    let r1 = (-b + s) / (2.0 * a);
    if r0 <= r1 { ([r0, r1], 2) } else { ([r1, r0], 2) }
}

/// 射线在 xy 平面上落在工件轮廓内的参数区间（γ 口径）。
///
/// 返回 `None` = 整条射线不进入轮廓。这是 A1 的全部依据：轮廓外不可能有工件实体，
/// 那些像素的深度就是桌面，不需要任何求交。
fn outline_span(
    spec: &ShapeSpec,
    c: &na::Vector3<f64>,
    d: &na::Vector3<f64>,
) -> Option<(f64, f64)> {
    let a = spec.half_mm.max(1e-9);
    match spec.outline {
        Outline::Rect => {
            let span_axis = |c0: f64, d0: f64| -> Option<(f64, f64)> {
                if d0.abs() < 1e-12 {
                    if c0.abs() <= a {
                        Some((f64::NEG_INFINITY, f64::INFINITY))
                    } else {
                        None
                    }
                } else {
                    let t1 = (-a - c0) / d0;
                    let t2 = (a - c0) / d0;
                    Some((t1.min(t2), t1.max(t2)))
                }
            };
            let sx = span_axis(c.x, d.x)?;
            let sy = span_axis(c.y, d.y)?;
            let lo = sx.0.max(sy.0);
            let hi = sx.1.min(sy.1);
            if hi <= lo { None } else { Some((lo, hi)) }
        }
        Outline::Disk => {
            let dd = d.x * d.x + d.y * d.y;
            let cc = c.x * c.x + c.y * c.y;
            if dd < 1e-18 {
                if cc <= a * a {
                    Some((f64::NEG_INFINITY, f64::INFINITY))
                } else {
                    None
                }
            } else {
                let b = 2.0 * (c.x * d.x + c.y * d.y);
                let disc = b * b - 4.0 * dd * (cc - a * a);
                if disc < 0.0 {
                    None
                } else {
                    let sq = disc.sqrt();
                    Some(((-b - sq) / (2.0 * dd), (-b + sq) / (2.0 * dd)))
                }
            }
        }
    }
}

/// A2：解析求交。只对能用隐式方程表达的形状生效；波纹/台阶返回 `None`（交给 A3）。
///
/// 与数值路径的语义完全一致：取**第一个**满足 `inside && z>0 && γ∈(g_lo, g_table)` 的根，
/// 所以轮廓外的延拓交点同样被跳过。
fn analytic_hit(
    spec: &ShapeSpec,
    pose: &Pose,
    d: &na::Vector3<f64>,
    g_table: f64,
) -> Option<(f64, f64, f64)> {
    const G_LO: f64 = 1.0e-3;
    let c = pose.c;
    let g0 = spec.g0_mm;
    let (roots, n) = match spec.kind {
        ShapeKind::Plane => {
            if d.z.abs() < 1e-12 {
                return None;
            }
            ([(g0 - c.z) / d.z, 0.0], 1)
        }
        ShapeKind::Saddle => {
            let k = 2.6 * spec.half_mm.max(1e-6);
            let qa = -(d.x * d.x - d.y * d.y);
            let qb = k * d.z - 2.0 * (c.x * d.x - c.y * d.y);
            let qc = k * (c.z - g0) - (c.x * c.x - c.y * c.y);
            quad_roots(qa, qb, qc)
        }
        ShapeKind::Dome | ShapeKind::Bowl => {
            let rc = spec.radius_mm();
            let zc = if matches!(spec.kind, ShapeKind::Dome) {
                g0 + spec.amp_mm - rc
            } else {
                g0 + rc
            };
            let dz = c.z - zc;
            let qa = d.x * d.x + d.y * d.y + d.z * d.z;
            let qb = 2.0 * (c.x * d.x + c.y * d.y + dz * d.z);
            let qc = c.x * c.x + c.y * c.y + dz * dz - rc * rc;
            quad_roots(qa, qb, qc)
        }
        ShapeKind::CylRidge | ShapeKind::CylGroove => {
            let rc = spec.radius_mm();
            let zc = if matches!(spec.kind, ShapeKind::CylRidge) {
                g0 + spec.amp_mm - rc
            } else {
                g0 + rc
            };
            let dz = c.z - zc;
            let qa = d.x * d.x + d.z * d.z;
            let qb = 2.0 * (c.x * d.x + dz * d.z);
            let qc = c.x * c.x + dz * dz - rc * rc;
            quad_roots(qa, qb, qc)
        }
        // 波纹与台阶没有闭式解
        _ => return None,
    };
    for i in 0..n {
        let g = roots[i];
        if !(g > G_LO && g < g_table) {
            continue;
        }
        let p = c + d * g;
        if spec.inside(p.x, p.y) && p.z > 0.0 {
            return Some((g, p.x, p.y));
        }
    }
    None
}

/// A3：Lipschitz 保守步进 + 二分收尾。
///
/// 步长取 `|h| / L`，其中 `L ≥ |dh/dγ|` 是局部上界；只要 `h > 0`（射线在工件上方），
/// 这一步就不可能跨过零点，所以不会漏面。找到变号区间后二分收尾。
///
/// **只处理第一个变号**：若命中点落在轮廓外（凹面的"外侧裙边"），返回 `None` 让上层回退到
/// 固定段搜索——宁可慢一点，也不接受"跳过裙边后找到的面其实不是最近的"。
fn march_lipschitz(
    spec: &ShapeSpec,
    pose: &Pose,
    d: &na::Vector3<f64>,
    lo: f64,
    hi: f64,
    bisect: usize,
) -> Option<(f64, f64, f64)> {
    if hi <= lo {
        return None;
    }
    let d_xy = (d.x * d.x + d.y * d.y).sqrt();
    let mut g = lo;
    let (mut h, mut x, mut y) = ray_gap(spec, &pose.c, d, g);
    let mut h_prev = h;
    let mut g_prev = g;
    // 上限：区间长度 / 最小步长，防止病态形状死循环
    let max_steps = 512usize;
    for _ in 0..max_steps {
        if g >= hi {
            break;
        }
        let (gx, gy) = spec.grad(x, y);
        let lip = d.z.abs() + (gx * gx + gy * gy).sqrt() * d_xy + 1e-9;
        let step = (h.abs() / lip).max(1e-4);
        let g_next = (g + step).min(hi);
        let (h_next, x_next, y_next) = ray_gap(spec, &pose.c, d, g_next);
        if h_next <= 0.0 && h > 0.0 {
            // 找到变号区间 [g, g_next]
            let (mut a, mut b) = (g, g_next);
            for _ in 0..bisect {
                let m = 0.5 * (a + b);
                let (hm, _, _) = ray_gap(spec, &pose.c, d, m);
                if hm > 0.0 {
                    a = m;
                } else {
                    b = m;
                }
            }
            let gh = 0.5 * (a + b);
            let p = pose.c + d * gh;
            if spec.inside(p.x, p.y) && p.z > 0.0 {
                return Some((gh, p.x, p.y));
            }
            // 轮廓外命中：交回上层兜底
            return None;
        }
        g_prev = g;
        h_prev = h;
        g = g_next;
        h = h_next;
        x = x_next;
        y = y_next;
        let _ = (g_prev, h_prev);
    }
    None
}

/// 全量渲染（按行块并行；块内逐行、行内相干）。返回渲染结果与路径统计。
pub fn render_shape_full(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    opts: Opts,
) -> (Render, PathStat) {
    let mut z = vec![0.0f32; w * h];
    let mut kind = vec![0u8; w * h];
    let mut px = vec![0.0f32; w * h];
    let mut py = vec![0.0f32; w * h];
    let intr_s = scaled_intr(intr, w, h);
    let foot_mm = (pose.c.z / intr_s.0).abs().max(1e-3);
    let mut st = PathStat::default();
    let nt = threads.max(1).min(h.max(1));
    if nt == 1 {
        render_rows_full(spec, pose, intr_s, w, 0, h, foot_mm, opts, &mut z, &mut kind,
            &mut px, &mut py, &mut st);
        return (Render { z, kind, px, py }, st);
    }
    let rows_per = h.div_ceil(nt);
    std::thread::scope(|s| {
        let mut zc = z.chunks_mut(rows_per * w);
        let mut kc = kind.chunks_mut(rows_per * w);
        let mut xc = px.chunks_mut(rows_per * w);
        let mut yc = py.chunks_mut(rows_per * w);
        let mut v0 = 0usize;
        let mut handles = Vec::new();
        while let (Some(zz), Some(kk), Some(xx), Some(yy)) =
            (zc.next(), kc.next(), xc.next(), yc.next())
        {
            let rows = zz.len() / w;
            let start = v0;
            let end = (v0 + rows).min(h);
            v0 = end;
            handles.push(s.spawn(move || {
                let mut st2 = PathStat::default();
                render_rows_full(spec, pose, intr_s, w, start, end, foot_mm, opts, zz, kk, xx, yy,
                    &mut st2);
                st2
            }));
        }
        for hd in handles {
            st.merge(hd.join().unwrap_or_default());
        }
    });
    (Render { z, kind, px, py }, st)
}

#[allow(clippy::too_many_arguments)]
fn render_rows_full(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: (f64, f64, f64, f64),
    w: usize,
    v0: usize,
    v1: usize,
    foot_mm: f64,
    opts: Opts,
    z: &mut [f32],
    kind: &mut [u8],
    px: &mut [f32],
    py: &mut [f32],
    st: &mut PathStat,
) {
    let (fx, fy, cx, cy) = intr;
    const MARCH: usize = 96;
    const G_LO: f64 = 1.0e-3;
    for v in v0..v1 {
        let base = (v - v0) * w;
        let mut g_hint: Option<f64> = None;
        let mut xy_hint: Option<(f64, f64)> = None;
        for u in 0..w {
            let dc = na::Vector3::new((u as f64 - cx) / fx, (v as f64 - cy) / fy, 1.0);
            let d = pose.r * dc;
            let idx = base + u;
            let g_table = if d.z < -1e-9 { pose.c.z / (-d.z) } else { f64::INFINITY };
            if !g_table.is_finite() || g_table <= G_LO {
                g_hint = None;
                xy_hint = None;
                continue;
            }

            // ---- A1：整条射线都在轮廓外 → 桌面，O(1) ----
            let mut lo = G_LO;
            let mut hi = g_table;
            if opts.a1 {
                match outline_span(spec, &pose.c, &d) {
                    None => {
                        z[idx] = g_table as f32;
                        kind[idx] = 1;
                        st.desk += 1;
                        g_hint = None;
                        xy_hint = None;
                        continue;
                    }
                    Some((t_in, t_out)) => {
                        if t_in > g_table {
                            z[idx] = g_table as f32;
                            kind[idx] = 1;
                            st.desk += 1;
                            g_hint = None;
                            xy_hint = None;
                            continue;
                        }
                        lo = lo.max(t_in);
                        hi = hi.min(t_out);
                    }
                }
            }

            // ---- A2：解析求交 ----
            let mut hit: Option<(f64, f64, f64)> = None;
            if opts.a2 {
                hit = analytic_hit(spec, pose, &d, g_table);
                if hit.is_some() {
                    st.a2 += 1;
                }
            }

            // ---- 数值：相干区间 + A3/段搜索 ----
            if hit.is_none() {
                let (slo, shi, segs, has_hint) = match (opts.coherent, g_hint, xy_hint) {
                    (true, Some(gp), Some((xh, yh))) => {
                        let (gx, gy) = spec.grad(xh, yh);
                        let slope = (gx * gx + gy * gy).sqrt();
                        let delta = ((slope + 1.0) * foot_mm * 4.0)
                            .clamp(0.5, (0.5 * g_table).max(0.5));
                        let a = (gp - delta).max(lo);
                        let b_in = (gp + delta).min(hi);
                        if b_in <= a {
                            (lo, hi, MARCH, false)
                        } else {
                            let span = (hi - lo).max(1e-6);
                            let step_ref = span / MARCH as f64;
                            let seg = (((b_in - a) / step_ref).ceil() as usize).clamp(4, MARCH);
                            (a, b_in, seg, true)
                        }
                    }
                    _ => (lo, hi, MARCH, false),
                };

                // 主路径：有相干提示 → 小区域段搜索。
                // 这条路上**不启用 A3**：区间已经收窄到 4~8 段，Lipschitz 的"大步跳空"
                // 没有可跳的空域，反而多付一次 `grad`（实测 S5 比 S3 慢 6~14%）。
                if has_hint {
                    hit = march_bisect(spec, pose, &d, slo, shi, segs, opts.bisect);
                    if hit.is_some() {
                        st.seg += 1;
                    }
                }
                // 兜底：无提示（行首 / 桌面侧 / 轮廓边界）或相干失败 →
                // 用 A3 在 [lo, hi] 上大步跳空，还不行才退固定 96 段。
                // 这里才是 A3 的用武之地：区间大、没有可信提示。
                if hit.is_none() {
                    if has_hint {
                        st.fallback += 1;
                    }
                    if opts.a3 {
                        hit = march_lipschitz(spec, pose, &d, lo, hi, opts.bisect);
                        if hit.is_some() {
                            st.a3 += 1;
                        }
                    }
                    if hit.is_none() {
                        hit = march_bisect(spec, pose, &d, lo, hi, MARCH, opts.bisect);
                        if hit.is_some() {
                            st.full += 1;
                        }
                    }
                }
            }

            match hit {
                Some((g, x, y)) => {
                    z[idx] = g as f32;
                    kind[idx] = 2;
                    px[idx] = x as f32;
                    py[idx] = y as f32;
                    g_hint = Some(g);
                    xy_hint = Some((x, y));
                }
                None => {
                    z[idx] = g_table as f32;
                    kind[idx] = 1;
                    st.desk += 1;
                    g_hint = None;
                    xy_hint = None;
                }
            }
        }
    }
}

/// 一次全量渲染的中位耗时（ms）与路径统计。
fn bench_full(
    spec: &ShapeSpec,
    pose: &Pose,
    intr: &Intr640,
    w: usize,
    h: usize,
    threads: usize,
    opts: Opts,
) -> (f64, PathStat) {
    let mut samples = Vec::with_capacity(REPEAT);
    let mut st = PathStat::default();
    for i in 0..(WARMUP + REPEAT) {
        let t0 = Instant::now();
        let (r, s2) = render_shape_full(spec, pose, intr, w, h, threads, opts);
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&r);
        if i >= WARMUP {
            samples.push(dt);
            st = s2;
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (samples[samples.len() / 2], st)
}

// ==========================================================================
// 工件微振动（生成时"要不要逐帧渲染"的判据）
// ==========================================================================

/// 实机深度流帧率（与 `R33-08` 一致）。
pub const FPS: f64 = 30.0;

/// 工件微振动模型：**只做 4 个自由度**（XY 平移、绕 Z 转、Z 抬升）。
///
/// **为什么不做倾斜**：本链路的能力边界是**高度场** `z = f(x,y)`（单值曲面）。
/// 绕 X/Y 倾斜会让同一个 `(x,y)` 出现两个 `z`，高度场表示立刻失效。
/// 倾倒类振动需要多值表示（STL + BVH），不在本链路范围内。
///
/// **为什么用"相机反向运动"实现**：工件平移 `t`、绕 Z 转 `θ`，等价于相机反向平移、反向旋转。
/// 这样形状库（`z` / `grad` / `inside`）一个字不用改，而轮廓、法向、深度会**一致地**跟着变。
/// 如果只平移高度场却忘了轮廓，会得到"影子还在原地"的假振动——这种错误在单帧上看不出来，
/// 只有跨帧比较或看轮廓边界才会暴露。
#[derive(Clone, Copy, Debug)]
pub struct Vibration {
    /// XY 平移峰值（mm，单轴）
    pub amp_xy_mm: f64,
    /// Z 抬升峰值（mm）
    pub amp_z_mm: f64,
    /// 绕 Z 转角峰值（度）
    pub amp_yaw_deg: f64,
    /// 低频主频（Hz）
    pub freq_hz: f64,
    /// 高频抖动占比 0..1（0 = 纯正弦，1 = 纯白噪声）
    pub jitter: f64,
    /// 随机相位种子
    pub seed: u64,
}

impl Vibration {
    /// 不振动：所有帧几何相同 → 只需渲染 1 次。
    pub fn none() -> Self {
        Self { amp_xy_mm: 0.0, amp_z_mm: 0.0, amp_yaw_deg: 0.0, freq_hz: 1.0, jitter: 0.0, seed: 0 }
    }

    /// 本机默认振动档：夹具微动 + 机械振动，位移亚像素级。
    pub fn typical(amp_xy_mm: f64) -> Self {
        Self {
            amp_xy_mm,
            amp_z_mm: 0.3 * amp_xy_mm,
            amp_yaw_deg: 0.2 * amp_xy_mm,
            freq_hz: 2.0,
            jitter: 0.3,
            seed: 0x5233_0000_0000_0BAD,
        }
    }

    /// 第 k 帧的 `(tx, ty, dz, yaw_rad)`（p 系，mm / rad）。
    pub fn at(&self, k: usize) -> (f64, f64, f64, f64) {
        let t = k as f64 / FPS;
        let w = std::f64::consts::TAU * self.freq_hz;
        let chan = |salt: u64| -> f64 {
            let phase = hash01(self.seed, salt) * std::f64::consts::TAU;
            let low = (w * t + phase).sin();
            let hi = 2.0 * hash01(k as u64 + 1, self.seed ^ salt.wrapping_mul(0x51ED_2701)) - 1.0;
            (1.0 - self.jitter) * low + self.jitter * hi
        };
        (
            self.amp_xy_mm * chan(1),
            self.amp_xy_mm * chan(2),
            self.amp_z_mm * chan(3),
            self.amp_yaw_deg.to_radians() * chan(4),
        )
    }

    /// 把这一帧的微动折算成"相机在工件坐标系里的位姿"，并给出工件 z 抬升（mm）。
    ///
    /// 推导：工件变换 `p_world = Rz(yaw)·p_work + t`，求逆得 `p_work = Rzᵀ·(p_world − t)`。
    /// 所以射线（光心 `c`、方向基 `r`）在工件系里变成 `Rzᵀ·(c − t)` 与 `Rzᵀ·r`。
    /// **Z 抬升不走这里**：工件抬高 `dz` 时桌面仍在 `z=0`，用 `g0_mm + dz` 表达才对；
    /// 若把 `dz` 折进 `pose.c.z`，桌面会跟着一起动，那是"整个台面下沉"而不是"工件跳动"。
    pub fn jitter_pose(&self, pose: &Pose, k: usize) -> (Pose, f64) {
        let (tx, ty, dz, yaw) = self.at(k);
        if tx == 0.0 && ty == 0.0 && yaw == 0.0 {
            return (*pose, dz);
        }
        let (cs, sn) = (yaw.cos(), yaw.sin());
        // Rzᵀ：工件绕 +Z 转 yaw → 相机在工件系里绕 −Z 转
        let rz_t = na::Matrix3::new(cs, sn, 0.0, -sn, cs, 0.0, 0.0, 0.0, 1.0);
        let c = rz_t * (pose.c - na::Vector3::new(tx, ty, 0.0));
        let r = rz_t * pose.r;
        (Pose { c, r }, dz)
    }
}

/// 整数哈希 → `[0,1)`。用于振动相位与高频抖动，保证**同种子同序列**（可复现）。
fn hash01(a: u64, b: u64) -> f64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    (x >> 11) as f64 / 9_007_199_254_740_992.0
}

/// 两帧几何的差异：`(kind 变化像素占比, p95|Δz| mm, max|Δz| mm)`。
///
/// `|Δz|` 只统计**两帧都命中工件**（`kind == 2`）的像素——轮廓边缘那些"一帧是工件、一帧是桌面"
/// 的像素已经算在 `kind` 变化率里，混进 `Δz` 会让统计量被轮廓位置主导。
fn diff_render(a: &Render, b: &Render) -> (f64, f64, f64) {
    let n = a.kind.len().min(b.kind.len());
    let mut kind_chg = 0usize;
    let mut dz: Vec<f64> = Vec::new();
    for i in 0..n {
        if a.kind[i] != b.kind[i] {
            kind_chg += 1;
            continue;
        }
        if a.kind[i] == 2 {
            dz.push((a.z[i] - b.z[i]).abs() as f64);
        }
    }
    dz.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let p95 = if dz.is_empty() {
        0.0
    } else {
        dz[((dz.len() - 1) as f64 * 0.95).round() as usize]
    };
    let mx = dz.last().copied().unwrap_or(0.0);
    (kind_chg as f64 / n.max(1) as f64, p95, mx)
}
fn bench_noise(mode: NoiseMode, intr: &Intr640) -> (f64, f64) {
    let spec = shape_of(ShapeKind::Saddle, 100.0);
    let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
    let pose = pose_aim(spec.g0_mm, dist, 0.0, 0.0);
    let render = render_shape_at(&spec, &pose, intr, LW, LH);

    let mut news = Vec::with_capacity(REPEAT);
    let mut frames = Vec::with_capacity(REPEAT);
    for i in 0..(WARMUP + REPEAT) {
        let model = NoiseModel::for_mode(mode);
        let t0 = Instant::now();
    let mut eng = NoiseEngine::new(model, &render.z, &render.kind, 20_261_228);
        let t_new = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let d = eng.next_depth();
        let t_frame = t1.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&d);

        if i >= WARMUP {
            news.push(t_new);
            frames.push(t_frame);
        }
    }
    news.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    frames.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (news[news.len() / 2], frames[frames.len() / 2])
}

/// 单帧噪声成本随分辨率的变化（实测随机场部分 + 按像素数补逐像素部分）。
///
/// **为什么不能按像素数外推**：`colored_field` 走可分离高斯卷积，成本是 `O(W·H·σ)`。
/// 换分辨率时若核尺寸同比缩放（噪声像素尺度迁移的正确做法），成本是**超线性**的：
/// 640×400 → 848×530 像素只多 1.76 倍，但 V3 的视差层场（σ = 9/14 px）缩放后要到 2.3 倍。
///
/// 两个变体：
/// - **核不缩放**：等价于「在 640 生成后上采样」路线（噪声尺度不变，只多一次上采样）；
/// - **核同比缩放**：等价于「参数缩放」路线（在目标分辨率直接生成、尺度同步放大）。
fn bench_noise_frame(intr: &Intr640) -> Vec<Value> {
    let m = NoiseModel::for_mode(NoiseMode::SevereV3);
    // 640×400 整帧实测做基准，用来反推"逐像素后半段"的每像素成本
    let (_, frame640) = bench_noise(NoiseMode::SevereV3, intr);
    let sizes = [(640usize, 400usize), (848, 530), (1280, 800)];
    let mut rows: Vec<Value> = Vec::new();
    let mut field640 = 0.0f64;

    for &(w, h) in &sizes {
        for &scale_kernel in &[false, true] {
            let k = if scale_kernel { w as f64 / LW as f64 } else { 1.0 };
            // 5 次取**中位数**（不是最小值）：本机单次波动可达 20%，min 会系统性偏低。
            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let mut rng = Rnd::new(20_261_228);
                let t0 = Instant::now();
                // V3 每帧重抽的五个分量，顺序与 `next_depth` 一致（`depth_noise.rs:758-778`）
                let g1 = colored_field_wh(&mut rng, w, h, m.sx1 * k, m.sy1 * k, true);
                let g2 = colored_field_wh(&mut rng, w, h, m.sx2 * k, m.sy2 * k, true);
                let mut iid = vec![0.0f32; w * h];
                for v in &mut iid {
                    *v = rng.normal() as f32;
                }
                let lk = colored_field_wh(
                    &mut rng, w, h, V3_LAYER_FIELD_PX * k, V3_LAYER_FIELD_PX * k, true,
                );
                let ls = colored_field_wh(
                    &mut rng, w, h, V3_SIGN_FIELD_PX * k, V3_SIGN_FIELD_PX * k, true,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                std::hint::black_box((&g1, &g2, &iid, &lk, &ls));
                samples.push(dt);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let best = samples[samples.len() / 2];
            if w == LW && h == LH && !scale_kernel {
                field640 = best;
            }
            rows.push(json!({
                "w": w, "h": h,
                "size": format!("{w}×{h}"),
                "kernel_scaled": scale_kernel,
                "field_ms": round1(best),
            }));
        }
    }

    // 后半段（逐像素噪声发射 + 量化）是 O(N)，用 640 整帧实测**同轮**反推后再补上。
    // 注意：这是两次独立测量的差，误差会在 ±20% 量级；**比值（相对 640）才稳定**。
    let px640 = (LW * LH) as f64;
    let tail_per_px = ((frame640 - field640) / px640).max(0.0);
    let base640 = rows
        .iter()
        .find(|v| v["w"].as_u64() == Some(640) && v["kernel_scaled"].as_bool() == Some(false))
        .and_then(|v| v["field_ms"].as_f64())
        .unwrap_or(0.0);
    for r in rows.iter_mut() {
        let w = r["w"].as_u64().unwrap_or(0) as f64;
        let h = r["h"].as_u64().unwrap_or(0) as f64;
        let field = r["field_ms"].as_f64().unwrap_or(0.0);
        let tail = tail_per_px * w * h;
        let ratio = if base640 > 0.0 { field / base640 } else { 0.0 };
        if let Some(o) = r.as_object_mut() {
            o.insert("tail_ms".to_string(), json!(round1(tail)));
            o.insert("frame_ms".to_string(), json!(round1(field + tail)));
            o.insert("frame640_ref".to_string(), json!(round1(frame640)));
            o.insert("field_ratio_vs_640".to_string(), json!(round2(ratio)));
        }
    }
    rows
}

/// 振动场景实测。返回 `(振幅扫描行, 60 帧行, 判据行)`。
///
/// 三个问题：
/// 1. **帧间几何差**：`amp` 的振动在 848×530 深度图上差多少（`p95|Δz|`、`kind` 变化率）；
/// 2. **成本**：逐帧渲染 60 帧 vs 只渲染 1 帧；
/// 3. **判据**：帧间差要大到什么程度，逐帧渲染才有意义。
///
/// 判据的基准是**噪声本身**：`NoiseEngine` 的深度 σ 中位数（本机工件档约 1.06 mm）。
/// 几何差远小于噪声时，逐帧渲染出来的 60 帧在统计上与"同一幅图加不同噪声"不可区分——
/// 那时逐帧渲染纯属浪费。60 帧融合后的噪声基准是 `σ/√60`，这才是"振动能否被平均掉"的对手。
// ==========================================================================
// 噪声分辨率迁移：640 上采样 vs 848 同比缩放（实测选一）
// ==========================================================================

/// 全桌面（空场）渲染输入。
fn table_render(w: usize, h: usize) -> Render {
    Render {
        z: vec![TABLE_Z_MM as f32; w * h],
        kind: vec![1u8; w * h],
        px: vec![0.0f32; w * h],
        py: vec![0.0f32; w * h],
    }
}

/// 逐像素跨帧 std 的分位 `(P50, P90, P99)`，mm。
fn sigma_pcts(stack: &[Vec<u16>], w: usize, h: usize) -> (f64, f64, f64) {
    let n = stack.len().max(2) as f64;
    let mut sd: Vec<f64> = Vec::with_capacity(w * h);
    for i in 0..w * h {
        let (mut s, mut s2, mut cnt) = (0.0f64, 0.0f64, 0.0f64);
        for f in stack {
            if f[i] == 0 {
                continue;
            }
            let v = f[i] as f64 * 0.1;
            s += v;
            s2 += v * v;
            cnt += 1.0;
        }
        if cnt < 0.75 * n {
            continue;
        }
        sd.push((s2 / cnt - (s / cnt).powi(2)).max(0.0).sqrt());
    }
    sd.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p = |q: f64| {
        if sd.is_empty() {
            0.0
        } else {
            sd[((sd.len() - 1) as f64 * q).round() as usize]
        }
    };
    (p(0.5), p(0.9), p(0.99))
}

/// 相邻有效像素同码率 `(x 方向, y 方向)`。
fn same_code_rate(f: &[u16], w: usize, h: usize) -> (f64, f64) {
    let (mut sx, mut nx, mut sy, mut ny) = (0u64, 0u64, 0u64, 0u64);
    for y in 0..h {
        for x in 0..w {
            let v = f[y * w + x];
            if v == 0 {
                continue;
            }
            if x + 1 < w && f[y * w + x + 1] != 0 {
                nx += 1;
                if f[y * w + x + 1] == v {
                    sx += 1;
                }
            }
            if y + 1 < h && f[(y + 1) * w + x] != 0 {
                ny += 1;
                if f[(y + 1) * w + x] == v {
                    sy += 1;
                }
            }
        }
    }
    (
        if nx == 0 { 0.0 } else { sx as f64 / nx as f64 },
        if ny == 0 { 0.0 } else { sy as f64 / ny as f64 },
    )
}

/// 在"帧间差"上算空间自相关，返回沿 x / y 的 1/e 相关长度（px）。
///
/// 用帧间差而不是单帧：单帧含**固定系统面形**（相关长度 200/160 px），
/// 会把相关长度拉到几十 px，看不出噪声本身的空间结构。
fn acf_len_1e(a: &[u16], b: &[u16], w: usize, h: usize) -> (f64, f64) {
    let n = (w * h) as f64;
    let diff: Vec<f64> = (0..w * h)
        .map(|i| {
            if a[i] == 0 || b[i] == 0 {
                0.0
            } else {
                (a[i] as f64 - b[i] as f64) * 0.1
            }
        })
        .collect();
    let mean = diff.iter().sum::<f64>() / n;
    let var = diff.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    if var <= 1e-12 {
        return (0.0, 0.0);
    }
    let maxlag = 32usize.min(w.min(h) / 2);
    let mut acf_x = vec![0.0f64; maxlag + 1];
    let mut acf_y = vec![0.0f64; maxlag + 1];
    acf_x[0] = 1.0;
    acf_y[0] = 1.0;
    for lag in 1..=maxlag {
        let (mut sx, mut cx, mut sy, mut cy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for y in 0..h {
            for x in 0..w - lag {
                sx += (diff[y * w + x] - mean) * (diff[y * w + x + lag] - mean);
                cx += 1.0;
            }
        }
        for y in 0..h - lag {
            for x in 0..w {
                sy += (diff[y * w + x] - mean) * (diff[(y + lag) * w + x] - mean);
                cy += 1.0;
            }
        }
        acf_x[lag] = if cx > 0.0 { sx / cx / var } else { 0.0 };
        acf_y[lag] = if cy > 0.0 { sy / cy / var } else { 0.0 };
    }
    let cross = |v: &[f64]| -> f64 {
        let th = 1.0 / std::f64::consts::E;
        for i in 1..v.len() {
            if v[i] <= th {
                let t = (v[i - 1] - th) / (v[i - 1] - v[i]).max(1e-12);
                return (i - 1) as f64 + t;
            }
        }
        v.len() as f64
    };
    (cross(&acf_x), cross(&acf_y))
}

/// 双线性上采样（uint16 码值 → 浮点插值 → 回码）。
fn bilinear_upsample(src: &[u16], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u16> {
    let mut out = vec![0u16; dw * dh];
    let kx = (sw as f64 - 1.0) / (dw as f64 - 1.0).max(1.0);
    let ky = (sh as f64 - 1.0) / (dh as f64 - 1.0).max(1.0);
    for y in 0..dh {
        let fy = y as f64 * ky;
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f64;
        for x in 0..dw {
            let fx = x as f64 * kx;
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f64;
            let v00 = src[y0 * sw + x0] as f64;
            let v10 = src[y0 * sw + x1] as f64;
            let v01 = src[y1 * sw + x0] as f64;
            let v11 = src[y1 * sw + x1] as f64;
            let v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty)
                + (v01 * (1.0 - tx) + v11 * tx) * ty;
            out[y * dw + x] = v.round().clamp(0.0, 65534.0) as u16;
        }
    }
    out
}

/// 一条路线的汇总统计：`(σ P50/P90/P99, 同码 x/y, 相关长度 x/y)`。
fn noise_stats(stack: &[Vec<u16>], w: usize, h: usize) -> (f64, f64, f64, f64, f64, f64, f64) {
    let (p50, p90, p99) = sigma_pcts(stack, w, h);
    let (sx, sy) = same_code_rate(&stack[0], w, h);
    let k = 1.min(stack.len().saturating_sub(1));
    let (lx, ly) = acf_len_1e(&stack[0], &stack[k], w, h);
    (p50, p90, p99, sx, sy, lx, ly)
}

/// 噪声分辨率迁移：三条路线实测。
///
/// - **M0** 640×400 基准（`EXP-79` 的原口径，`spatial_copy = 1`，2×2 硬复制）；
/// - **M1** 640×400 生成 → 双线性上采样到 848×530；
/// - **M2** 848×530 直接生成，全部 px 参数 × 1.325，**关掉 2×2 复制**。
///
/// **判据为什么是"相关长度 ≈ 6.41 px × 1.325 = 8.49 px"**：
/// `EXP-79` 的 6.41/5.62 px 是 640×400 口径标定的；生产档 848×530 与它视野相同、
/// 只是采样更密，所以同一个物理相关长度在 848 口径下应放大 1.325 倍。
/// 这是**唯一不依赖"848 档实机统计"的判据**（那个数还没有人标定过）。
/// 上采样会额外展宽，若 M1 明显超过 8.49，说明插值污染了空间结构。
fn bench_noise_migration() -> (Vec<Value>, Vec<String>) {
    const NF: usize = 30;
    const DW: usize = 848;
    const DH: usize = 530;
    let ps = DW as f64 / LW as f64;
    let base = NoiseModel::for_mode(NoiseMode::Baseline);

    // ---- M0 / M1 的源：640×400 ----
    let r640 = table_render(LW, LH);
    let mut eng = NoiseEngine::new(base.clone(), &r640.z, &r640.kind, 20_261_228);
    let t0 = Instant::now();
    let stack640: Vec<Vec<u16>> = (0..NF).map(|_| eng.next_depth()).collect();
    let ms640 = t0.elapsed().as_secs_f64() * 1000.0 / NF as f64;

    // ---- M2：848×530 直接生成，无 2×2 复制 ----
    let r848 = table_render(DW, DH);
    let mut m2 = base.clone();
    m2.spatial_copy = 0.0;
    let mut eng2 = NoiseEngine::new_at(m2, &r848.z, &r848.kind, 20_261_228, DW, DH, ps);
    let t0 = Instant::now();
    let stack848: Vec<Vec<u16>> = (0..NF).map(|_| eng2.next_depth()).collect();
    let ms848 = t0.elapsed().as_secs_f64() * 1000.0 / NF as f64;

    // ---- M1：640 帧上采样 ----
    let t0 = Instant::now();
    let stack_up: Vec<Vec<u16>> = stack640
        .iter()
        .map(|f| bilinear_upsample(f, LW, LH, DW, DH))
        .collect();
    let ms_up = t0.elapsed().as_secs_f64() * 1000.0 / NF as f64;

    let s0 = noise_stats(&stack640, LW, LH);
    let s1 = noise_stats(&stack_up, DW, DH);
    let s2 = noise_stats(&stack848, DW, DH);

    let target_x = 6.41 * ps;
    let target_y = 5.62 * ps;
    let mut rows = Vec::new();
    let mut push = |tag: &str, w: usize, h: usize, s: (f64, f64, f64, f64, f64, f64, f64), ms: f64| {
        let dev = if (tag.starts_with("M0")) {
            ((s.5 - 6.41).abs() / 6.41 + (s.6 - 5.62).abs() / 5.62) / 2.0
        } else {
            ((s.5 - target_x).abs() / target_x + (s.6 - target_y).abs() / target_y) / 2.0
        };
        println!(
            "[previewbench] 迁移 {tag} {w}×{h}：σP50/P90/P99 {:.3}/{:.3}/{:.3} mm、\
             同码 x/y {:.3}/{:.3}、相关长度 x/y {:.2}/{:.2} px、{ms:.1} ms/帧、相关长度偏差 {:.1}%",
            s.0, s.1, s.2, s.3, s.4, s.5, s.6, dev * 100.0
        );
        rows.push(json!({
            "tag": tag, "w": w, "h": h, "frames": NF,
            "sigma_p50": round3(s.0), "sigma_p90": round3(s.1), "sigma_p99": round3(s.2),
            "same_x": round3(s.3), "same_y": round3(s.4),
            "corr_len_x": round2(s.5), "corr_len_y": round2(s.6),
            "target_len_x": round2(if tag.starts_with("M0") { 6.41 } else { target_x }),
            "target_len_y": round2(if tag.starts_with("M0") { 5.62 } else { target_y }),
            "corr_len_dev": round3(dev),
            "ms_per_frame": round1(ms),
        }));
    };
    push("M0 640 基准（2×2 复制）", LW, LH, s0, ms640);
    push("M1 640 上采样到 848", DW, DH, s1, ms640 + ms_up);
    push("M2 848 同比缩放（无复制）", DW, DH, s2, ms848);

    let dev1 = ((s1.5 - target_x).abs() / target_x + (s1.6 - target_y).abs() / target_y) / 2.0;
    let dev2 = ((s2.5 - target_x).abs() / target_x + (s2.6 - target_y).abs() / target_y) / 2.0;
    // 判据二：相邻同码率的**相对变化**。
    // 实机 848 档 / 640 档 = 0.40 / 0.442 = 0.905（两个都是实机实测：848 档见 `R33_analyze_20261217_02`，
    // 640 档见 `EXP-79`）。这个比值比绝对值可靠，因为仿真的同码率绝对水平本身偏高约 22%。
    let real_ratio = 0.40 / 0.442;
    let r1 = s1.3 / s0.3.max(1e-6);
    let r2 = s2.3 / s0.3.max(1e-6);
    let sd1 = (r1 - real_ratio).abs() / real_ratio;
    let sd2 = (r2 - real_ratio).abs() / real_ratio;
    let score1 = 0.5 * dev1 + 0.5 * sd1;
    let score2 = 0.5 * dev2 + 0.5 * sd2;
    let mut verdict = Vec::new();
    verdict.push(format!(
        "**判据一（相关长度）**：848×530 口径应为 x/y ≈ **{target_x:.2} / {target_y:.2} px**\
         （= `EXP-79` 的 6.41/5.62 px × 1.325，物理尺度不变）。M1 偏差 {:.1}%、M2 偏差 {:.1}%。",
        dev1 * 100.0, dev2 * 100.0
    ));
    verdict.push(format!(
        "**判据二（相邻同码率，权重相同但更硬）**：实机 848/640 档同码率比 = **{real_ratio:.3}**\
         （0.40 / 0.442，两个都是实机实测）。M1 实测比 {r1:.3}（偏差 {:.0}%）、\
         M2 实测比 {r2:.3}（偏差 {:.0}%）。",
        sd1 * 100.0, sd2 * 100.0
    ));
    verdict.push(
        "**为什么同码率是更硬的判据**：实机 848 档的 39~40% 同值率来自相机内部 **1.5 倍重采样**\
         造成的部分重复，不是 2×2 硬复制。上采样（M1）天然复现这种结构；\
         在高分辨率直接生成独立噪声（M2）**根本没有重复结构**，同码率只剩量化巧合的 0.11。"
            .to_string(),
    );
    let pick = if score1 < score2 {
        "① 640 生成后上采样"
    } else {
        "② 848 直接生成、参数同比缩放"
    };
    verdict.push(format!(
        "**选定：{pick}**（综合分 M1 {score1:.3} vs M2 {score2:.3}；\
         成本 M1 {:.1} ms/帧 vs M2 {:.1} ms/帧，M2 是 {:.2} 倍）。",
        ms640 + ms_up,
        ms848,
        (ms848 / (ms640 + ms_up).max(1e-6))
    ));
    verdict.push(format!(
        "**M1 的两个已知副作用必须记下**：① σ P90/P99 从 {:.3}/{:.3} 降到 {:.3}/{:.3} mm\
         （插值把大误差像素平均掉了，降 {:.0}~{:.0}%）；\
         ② 同码率仍比实机低约 {:.0}%（仿真用 1.325 倍上采样，实机是 1.5 倍，重采样比例不同）。",
        s0.1, s0.2, s1.1, s1.2,
        (1.0 - s1.1 / s0.1.max(1e-9)) * 100.0,
        (1.0 - s1.2 / s0.2.max(1e-9)) * 100.0,
        sd1.max(0.0) * 100.0
    ));
    verdict.push(
        "**注意**：848×530 生产档的实机噪声统计（σ 分位、同码率、相关长度）**尚未标定**——\
         `EXP-79` 用的是 1280×800（D2C 硬件 + 640×480 请求、2×2 硬复制）档。\
         本实验只保证「物理尺度换算正确」，不等于「与 848 档实机一致」。\
         要做到后者，必须在 848×530 档重采空场与工件各一组，用 EXP-79 同口径脚本重标。"
            .to_string(),
    );
    (rows, verdict)
}

fn bench_vibration(intr: &Intr640, threads: usize) -> (Vec<Value>, Vec<Value>, Vec<String>) {
    const W: usize = 848;
    const H: usize = 530;
    const NF: usize = 60;
    let s3 = Opts { coherent: true, a1: true, a2: false, a3: false, bisect: 20 };
    let sigma = NoiseModel::for_mode(NoiseMode::SevereV3).sigma_med_mm;
    let sigma_mean = sigma / (NF as f64).sqrt();
    let shapes = [ShapeKind::Saddle, ShapeKind::Dome, ShapeKind::Ripple, ShapeKind::Step];
    let amps = [0.02f64, 0.05, 0.1, 0.2, 0.5];

    let mut scan: Vec<Value> = Vec::new();
    let mut frame_rows: Vec<Value> = Vec::new();
    let mut worst_need = 0.0f64;

    for &kind in &shapes {
        let spec = shape_of(kind, 100.0);
        let dist = (TABLE_Z_MM - spec.g0_mm).max(80.0);
        let pose = pose_aim(spec.g0_mm, dist, 0.0, 0.0);
        // "只渲染 1 次"的成本（不振动时整批只需这一次）
        let (once_ms, _) = bench_full(&spec, &pose, intr, W, H, threads, s3);
        let r0 = render_shape_full(&spec, &pose, intr, W, H, threads, s3).0;

        // ---- 振幅扫描：位移最大帧 vs 第 0 帧 ----
        for &amp in &amps {
            let vib = Vibration::typical(amp);
            let mut kbest = 0usize;
            let mut best = -1.0f64;
            for k in 0..NF {
                let (tx, ty, dz, yaw) = vib.at(k);
                // 位移合成本：平移 + z 抬升 + 转角在轮廓边缘的弧长（近似）
                let m = (tx * tx + ty * ty).sqrt() + dz.abs() + yaw.abs() * spec.half_mm;
                if m > best {
                    best = m;
                    kbest = k;
                }
            }
            let (pk, dz) = vib.jitter_pose(&pose, kbest);
            let sk = ShapeSpec { g0_mm: spec.g0_mm + dz, ..spec.clone() };
            let rk = render_shape_full(&sk, &pk, intr, W, H, threads, s3).0;
            let (kind_chg, p95, mx) = diff_render(&r0, &rk);
            let ratio = if sigma > 1e-9 { p95 / sigma } else { 0.0 };
            let max_ratio = if sigma > 1e-9 { mx / sigma } else { 0.0 };
            // 双判据：主体（p95）看得出，或**边缘带极值**看得出。台阶/陡壁的极值远大于 p95。
            let need = ratio >= 0.1 || max_ratio >= 0.5;
            if need {
                worst_need = if worst_need == 0.0 { amp } else { worst_need.min(amp) };
            }
            println!(
                "[previewbench] 振动 {} 幅值 {amp:.2} mm（第 {kbest} 帧，位移 {best:.3}）：\
                 p95|Δz|={p95:.4} mm（{ratio:.3}σ）、max={mx:.3} mm（{max_ratio:.2}σ）、kind 变化 {:.3}%",
                shape_label(kind),
                kind_chg * 100.0
            );
            scan.push(json!({
                "shape": shape_label(kind),
                "amp_mm": amp,
                "frame": kbest,
                "disp_mm": round3(best),
                "p95_dz_mm": round3(p95),
                "max_dz_mm": round3(mx),
                "kind_chg_frac": round3(kind_chg * 100.0),
                "sigma_mm": round2(sigma),
                "ratio_vs_sigma": round3(ratio),
                "max_ratio_vs_sigma": round3(max_ratio),
                "need_per_frame": need,
            }));
        }

        // ---- 60 帧实测（典型振幅 0.1 mm，逐帧渲染） ----
        let vib = Vibration::typical(0.1);
        let t0 = Instant::now();
        for k in 0..NF {
            let (pk, dz) = vib.jitter_pose(&pose, k);
            let sk = ShapeSpec { g0_mm: spec.g0_mm + dz, ..spec.clone() };
            let r = render_shape_full(&sk, &pk, intr, W, H, threads, s3).0;
            std::hint::black_box(&r);
        }
        let total = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[previewbench] 振动 {} 逐帧 60 帧：合计 {total:.0} ms（每帧 {:.1} ms）；\
             不振动只渲染 1 次 {once_ms:.1} ms → 省 {:.1}×",
            shape_label(kind),
            total / NF as f64,
            total / once_ms.max(1e-6)
        );
        frame_rows.push(json!({
            "shape": shape_label(kind),
            "frames": NF,
            "total_ms": round1(total),
            "per_frame_ms": round1(total / NF as f64),
            "render_once_ms": round1(once_ms),
            "save_ratio": round1(total / once_ms.max(1e-6)),
            "amp_mm": 0.1,
        }));
    }

    let mut verdict = Vec::new();
    verdict.push(format!(
        "噪声基准：工件档 σ 中位数 {sigma:.2} mm/帧；60 帧融合后 {sigma_mean:.3} mm。"
    ));
    verdict.push(
        "帧间 p95|Δz| 与振动幅值**近似正比且系数约等于 1**（幅值 0.10 mm → p95 0.05~0.10 mm）——\
         因为位移一个像素足迹，深度就跟着变「斜率×位移」，本机斜率 0.5~1.0。"
            .to_string(),
    );
    verdict.push(
        "**平滑件（平面/鞍面/球冠/波纹）**：0.1 mm 幅值只到 0.05~0.09σ，与逐帧噪声不可区分 → \
         按「渲染 1 次」处理即可，60 帧只换噪声。"
            .to_string(),
    );
    verdict.push(
        "**有陡壁的件（台阶）**：p95 同样小，但**边缘带极值**大得多（0.05 mm 幅值 max 0.40 mm、\
         0.10 mm 幅值 max 0.80 mm = 0.75σ）→ 台阶类工件从 **0.05 mm** 起就该逐帧渲染。"
            .to_string(),
    );
    if worst_need > 0.0 {
        verdict.push(format!(
            "综合双判据（p95 ≥ 0.1σ 或边缘 max ≥ 0.5σ）：**{worst_need:.2} mm 幅值起必须逐帧**。"
        ));
    }
    verdict.push(
        "**Clean / Mild 噪声档例外**：σ=0 或很小的时候，亚 0.1 mm 的几何差照样可见；\
         振动选项要能在低噪声档下启用。"
            .to_string(),
    );
    (scan, frame_rows, verdict)
}

fn shape_label(k: ShapeKind) -> &'static str {
    match k {
        ShapeKind::Plane => "平面",
        ShapeKind::Saddle => "鞍面",
        ShapeKind::Dome => "凸球冠",
        ShapeKind::Bowl => "凹球冠",
        ShapeKind::CylRidge => "圆柱脊",
        ShapeKind::CylGroove => "圆柱槽",
        ShapeKind::Ripple => "波纹",
        ShapeKind::Step => "台阶",
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// 按"拖动中 ≤ 80 ms、松手后 ≤ 400 ms、生成不限"的判据给结论。
fn verdict(
    table: &[Vec<f64>],
    par_best_worst: f64,
    coh_best_worst: f64,
    ab_full_worst: f64,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut worst_drag = 0.0f64;
    let mut worst_release = 0.0f64;
    for row in table {
        worst_drag = worst_drag.max(row[0]);
        worst_release = worst_release.max(row[1]);
    }
    out.push(format!(
        "160×100 最慢形状 {worst_drag:.0} ms（判据 ≤80 ms）→ {}",
        if worst_drag <= 80.0 { "可用于拖动中" } else { "拖动中也偏慢，需再降档或上快速算法" }
    ));
    out.push(format!(
        "320×200 最慢形状 {worst_release:.0} ms（判据 ≤400 ms）→ {}",
        if worst_release <= 400.0 { "可用于松手后" } else { "松手后仍偏慢" }
    ));
    for (k, name) in [(2usize, "640×400"), (3, "848×530"), (4, "1280×800")] {
        let worst = table.iter().map(|r| r[k]).fold(0.0f64, |a, b| a.max(b));
        out.push(format!(
            "{name} 最慢形状 {worst:.0} ms（单线程）→ {}",
            if worst <= 100.0 {
                "可直接实时"
            } else if worst <= 500.0 {
                "只适合松手后 / 生成"
            } else {
                "只适合生成（预览必须降档）"
            }
        ));
    }
    out.push(format!(
        "像素级并行后（848×530、各形状取最优线程数）最慢 {par_best_worst:.0} ms → {}",
        if par_best_worst <= 80.0 {
            "实机分辨率可直接拖动预览"
        } else if par_best_worst <= 150.0 {
            "实机分辨率可用于松手后 / 拖动略钝"
        } else {
            "实机分辨率仍需配合快速求交（A1~A3）"
        }
    ));
    out.push(format!(
        "相干性 + 并行后（848×530、各形状取最优组合）最慢 {coh_best_worst:.0} ms → {}",
        if coh_best_worst <= 33.0 {
            "实机分辨率可流畅拖动（30 fps 级）"
        } else if coh_best_worst <= 80.0 {
            "实机分辨率可拖动"
        } else if coh_best_worst <= 150.0 {
            "实机分辨率松手后即时、拖动略钝"
        } else {
            "相干性收益不足，需再叠 A2 解析解"
        }
    ));
    out.push(format!(
        "全量叠加（相干 + A1 + A2 + A3 + 16 线程）后最慢 {ab_full_worst:.0} ms → {}",
        if ab_full_worst <= 33.0 {
            "实机分辨率可流畅拖动（30 fps 级）"
        } else if ab_full_worst <= 80.0 {
            "实机分辨率可拖动（≥12 fps）"
        } else {
            "仍未过拖动判据，需要重新看瓶颈"
        }
    ));
    out
}

fn report_md(
    table: &[Vec<f64>],
    render_rows: &[Value],
    view_rows: &[Value],
    noise_rows: &[Value],
    linearity: &[Value],
    par_rows: &[Value],
    coh_rows: &[Value],
    coh_check: &[Value],
    coh_best_worst: f64,
    ab_rows: &[Value],
    ab_check: &[Value],
    vib_scan: &[Value],
    vib_frames: &[Value],
    vib_verdict: &[String],
    noise_frame_rows: &[Value],
    mig_rows: &[Value],
    mig_verdict: &[String],
    cores: usize,
    verdict: &[String],
) -> String {
    let mut s = String::new();
    s.push_str("# 预览耗时基准（P0）\n\n");
    s.push_str(
        "> 由 `sim_lab previewbench` 生成。单帧渲染耗时，中位数（预热 1 次 + 采样 5 次），\
         同一台机器、同一会话内连续测量。\n\
         > 求交代码与生产实验完全一致（`render_shape_at` / `render_shape_par`），分辨率只改采样密度，\
         `MARCH=96 / BISECT=60` 一个字没动。\n\n",
    );

    s.push_str("## 1. 渲染耗时（ms，正面视位 0°/0°，单线程）\n\n| 形状 |");
    for (_, _, name, _) in SIZES.iter() {
        s.push_str(&format!(" {name} |"));
    }
    s.push_str("\n| --- |");
    for _ in SIZES.iter() {
        s.push_str(" ---: |");
    }
    s.push('\n');
    for (i, &kind) in KINDS.iter().enumerate() {
        s.push_str(&format!("| {} |", shape_label(kind)));
        for v in &table[i] {
            s.push_str(&format!(" {v:.1} |"));
        }
        s.push('\n');
    }
    s.push('\n');

    s.push_str("## 2. 每像素耗时（ns/px）\n\n");
    s.push_str(
        "> 若这一列在各档之间基本恒定，说明耗时与像素数线性；否则说明某个分辨率下\
         有缓存/分支层面的非线性（例如小图全在 L2 里）。\n\n| 形状 |",
    );
    for (_, _, name, _) in SIZES.iter() {
        s.push_str(&format!(" {name} |"));
    }
    s.push_str("\n| --- |");
    for _ in SIZES.iter() {
        s.push_str(" ---: |");
    }
    s.push('\n');
    for row in render_rows.chunks(SIZES.len()) {
        s.push_str(&format!("| {} |", row[0]["shape"].as_str().unwrap_or("")));
        for v in row {
            s.push_str(&format!(" {:.2} |", v["ns_per_px"].as_f64().unwrap_or(0.0)));
        }
        s.push('\n');
    }
    s.push('\n');

    s.push_str("## 3. 视位影响（848×530）\n\n| 形状 | 正面 | 倾角 15° | 比值 |\n| --- | ---: | ---: | ---: |\n");
    for v in view_rows {
        s.push_str(&format!(
            "| {} | {:.1} | {:.1} | {:.2}× |\n",
            v["shape"].as_str().unwrap_or(""),
            v["ms_front"].as_f64().unwrap_or(0.0),
            v["ms_tilt15"].as_f64().unwrap_or(0.0),
            v["ratio"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');

    s.push_str("## 4. 噪声开销（640×400 口径）\n\n");
    s.push_str(
        "> 引擎当前按 `LW × LH` 写死（`depth_noise.rs:635`），扩到 848×530 要同时重标\
         像素尺度（相关长度 4px、16px 控制网格都是 640×400 标定的）。\n\n\
         | 噪声档 | `new`（每视位一次） | `next_depth`（每帧） | 60 帧合计 |\n| --- | ---: | ---: | ---: |\n",
    );
    for v in noise_rows {
        s.push_str(&format!(
            "| {} | {:.1} ms | {:.1} ms | {:.0} ms |\n",
            v["mode"].as_str().unwrap_or(""),
            v["engine_new_ms"].as_f64().unwrap_or(0.0),
            v["per_frame_ms"].as_f64().unwrap_or(0.0),
            v["batch_60f_ms"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');

    s.push_str("## 5. 线性性自检\n\n| 形状 |");
    for (_, _, name, _) in SIZES.iter() {
        s.push_str(&format!(" {name} |"));
    }
    s.push_str("\n| --- |");
    for _ in SIZES.iter() {
        s.push_str(" ---: |");
    }
    s.push('\n');
    for v in linearity {
        s.push_str(&format!("| {} |", v["shape"].as_str().unwrap_or("")));
        if let Some(arr) = v["ns_per_px_ratio_vs_640x400"].as_array() {
            for x in arr {
                s.push_str(&format!(" {:.2}× |", x.as_f64().unwrap_or(0.0)));
            }
        }
        s.push('\n');
    }
    s.push('\n');

    s.push_str("## 6. 像素级并行（848×530）\n\n");
    s.push_str(&format!(
        "> 可用并行度 `available_parallelism` = **{cores}**。串行与并行共用同一段逐像素循环，\
         每个像素的运算序列逐条相同，所以结果是**逐位相同**（见「位一致」列）——\
         这是并行而不是「近似优化」的证明。\n\n"
    ));
    s.push_str("| 形状 | 线程 | 耗时 ms | 加速比 | 位一致 |\n| --- | ---: | ---: | ---: | :--: |\n");
    for v in par_rows {
        s.push_str(&format!(
            "| {} | {} | {:.1} | {:.2}× | {} |\n",
            v["shape"].as_str().unwrap_or(""),
            v["threads"].as_u64().unwrap_or(0),
            v["ms"].as_f64().unwrap_or(0.0),
            v["speedup"].as_f64().unwrap_or(0.0),
            if v["bitwise_equal"].as_bool().unwrap_or(false) { "是" } else { "**否**" }
        ));
    }
    s.push('\n');

    s.push_str("## 7. 相干性（左邻交点收紧搜索区间）\n\n");
    s.push_str(
        "> 依据：相邻像素的交点通常只差「一个像素足迹 × 表面斜率」。用左邻的命中深度 `g_hint`\n\
         > 把搜索区间从 `[1e-3, g_table]`（可达数百 mm）收到 `[g_hint − Δ, g_hint + Δ]`（几 mm），\n\
         > 段数随之降到 8~96，二分次数降到 20。小区域找不到就回退全区间，所以结果不变。\n\
         > 三个变体分离三个因素：只缩区间（二分仍 60）、缩区间+少二分、再叠并行。\n\n",
    );
    s.push_str(
        "| 形状 | 线程 | 二分 | 耗时 ms | 相对全搜索单线程 | 提示命中率 | 回退率 | 平均段数 |\n\
         | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for v in coh_rows {
        s.push_str(&format!(
            "| {} | {} | {} | {:.1} | {:.2}× | {:.1}% | {:.1}% | {:.1} |\n",
            v["shape"].as_str().unwrap_or(""),
            v["threads"].as_u64().unwrap_or(0),
            v["bisect"].as_u64().unwrap_or(0),
            v["ms"].as_f64().unwrap_or(0.0),
            v["speedup_vs_full_single"].as_f64().unwrap_or(0.0),
            v["hint_rate"].as_f64().unwrap_or(0.0) * 100.0,
            v["fallback_rate"].as_f64().unwrap_or(0.0) * 100.0,
            v["avg_seg"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');
    s.push_str(
        "**一致性核对**（8 线程 / 20 次二分 对比 全搜索单线程）：\n\n\
         | 形状 | kind 一致 | max\\|Δz\\| mm |\n| --- | :--: | ---: |\n",
    );
    for v in coh_check {
        s.push_str(&format!(
            "| {} | {} | {:.2e} |\n",
            v["shape"].as_str().unwrap_or(""),
            if v["kind_equal"].as_bool().unwrap_or(false) { "是" } else { "**否**" },
            v["max_abs_dz_mm"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');
    s.push_str(&format!(
        "各形状取最优组合下的最慢耗时：**{coh_best_worst:.0} ms**。\n\n",
    ));

    s.push_str("## 8. 全量消融：多线程 + 相干 + A1 + A2 + A3（848×530）\n\n");
    s.push_str(
        "> 逐项叠加。参考真值 = 原全搜索（`render_shape_at`，96 段 + 60 二分、单线程）。\n\
         > 括号里是相对 S0 的加速比；百分比是各路径的像素占比。\n\n",
    );
    s.push_str(
        "| 形状 | 组合 | 耗时 ms | 相对 S0 | 桌面 | A2 | A3 | 相干 | 回退 | 全搜 |\n\
         | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for v in ab_rows {
        s.push_str(&format!(
            "| {} | {} | {:.1} | {:.2}× | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.1}% | {:.1}% |\n",
            v["shape"].as_str().unwrap_or(""),
            v["combo"].as_str().unwrap_or(""),
            v["ms"].as_f64().unwrap_or(0.0),
            v["speedup_vs_S0"].as_f64().unwrap_or(0.0),
            v["desk_frac"].as_f64().unwrap_or(0.0) * 100.0,
            v["a2_frac"].as_f64().unwrap_or(0.0) * 100.0,
            v["a3_frac"].as_f64().unwrap_or(0.0) * 100.0,
            v["coh_frac"].as_f64().unwrap_or(0.0) * 100.0,
            v["fallback_frac"].as_f64().unwrap_or(0.0) * 100.0,
            v["full_frac"].as_f64().unwrap_or(0.0) * 100.0
        ));
    }
    s.push('\n');
    s.push_str("**一致性**（每个组合对比全搜索参考）：\n\n");
    for v in ab_check {
        s.push_str(&format!("**{}**\n\n", v["shape"].as_str().unwrap_or("")));
        s.push_str("| 组合 | kind 一致 | max\\|Δz\\| mm |\n| --- | :--: | ---: |\n");
        if let Some(arr) = v["combos"].as_array() {
            for c in arr {
                s.push_str(&format!(
                    "| {} | {} | {:.2e} |\n",
                    c["combo"].as_str().unwrap_or(""),
                    if c["kind_equal"].as_bool().unwrap_or(false) { "是" } else { "**否**" },
                    c["max_abs_dz_mm"].as_f64().unwrap_or(0.0)
                ));
            }
        }
        s.push('\n');
    }

    s.push_str("## 9. 工件微振动：生成时要不要逐帧渲染（848×530）\n\n");
    s.push_str(
        "> **前提**：不振动时，同一视位的 60 帧**共用同一份几何**——`NoiseEngine::new` 已把\n\
         > `render.z` / `render.kind` 拷进引擎（`depth_noise.rs:724-725`），`next_depth` 每帧只重抽噪声。\n\
         > 所以不振动时渲染 **1 次**即可，60 帧只是「同一幅图 + 不同噪声」。\n\
         > 开启振动后每帧位姿不同，才需要逐帧渲染。\n\n",
    );
    s.push_str(
        "### 9.1 振幅扫描：帧间几何差 vs 噪声\n\n\
         > 每档取「位移最大帧」与第 0 帧比较；`p95|Δz|` 只统计两帧都命中工件的像素。\n\
         > `σ` 是工件档噪声中位数（1.06 mm/帧）。判据：`p95|Δz| ≥ 0.1σ` 才认为「数据里看得出来」。\n\n\
         | 形状 | 幅值 mm | 最大位移 mm | p95\\|Δz\\| mm | max\\|Δz\\| mm | kind 变化 | p95/σ | max/σ | 需逐帧 |\n\
         | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--: |\n",
    );
    for v in vib_scan {
        s.push_str(&format!(
            "| {} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3}% | {:.3} | {:.2} | {} |\n",
            v["shape"].as_str().unwrap_or(""),
            v["amp_mm"].as_f64().unwrap_or(0.0),
            v["disp_mm"].as_f64().unwrap_or(0.0),
            v["p95_dz_mm"].as_f64().unwrap_or(0.0),
            v["max_dz_mm"].as_f64().unwrap_or(0.0),
            v["kind_chg_frac"].as_f64().unwrap_or(0.0),
            v["ratio_vs_sigma"].as_f64().unwrap_or(0.0),
            v["max_ratio_vs_sigma"].as_f64().unwrap_or(0.0),
            if v["need_per_frame"].as_bool().unwrap_or(false) { "是" } else { "否" }
        ));
    }
    s.push('\n');

    s.push_str(
        "### 9.2 成本：逐帧 60 帧 vs 只渲染 1 次（振幅 0.1 mm，A1+相干+16 线程）\n\n\
         | 形状 | 60 帧合计 ms | 每帧 ms | 只渲染 1 次 ms | 逐帧代价 |\n\
         | --- | ---: | ---: | ---: | ---: |\n",
    );
    for v in vib_frames {
        s.push_str(&format!(
            "| {} | {:.0} | {:.1} | {:.1} | **{:.1}×** |\n",
            v["shape"].as_str().unwrap_or(""),
            v["total_ms"].as_f64().unwrap_or(0.0),
            v["per_frame_ms"].as_f64().unwrap_or(0.0),
            v["render_once_ms"].as_f64().unwrap_or(0.0),
            v["save_ratio"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');
    for line in vib_verdict {
        s.push_str(&format!("- {line}\n"));
    }
    s.push('\n');

    s.push_str("## 10. 单帧噪声成本（按分辨率实测）\n\n");
    s.push_str(
        "> **不能按像素数外推**：`colored_field` 是可分离高斯卷积，成本 `O(W·H·σ)`；\n\
         > 换分辨率时若核尺寸同比缩放（噪声像素尺度迁移的正确做法），成本是**超线性**的。\n\
         > 「随机场」= 每帧重抽的 5 个分量（两张颜色化场 + iid + 视差层号 + 符号场）实测；\n\
         > 「逐像素」= 噪声发射与量化，`O(N)`，由 640×400 整帧实测反推。\n\
         > 档位 SevereV3（本机工件级），单线程。\n\n",
    );
    s.push_str(
        "| 分辨率 | 核尺寸 | 随机场 ms | 逐像素 ms | **单帧合计 ms** | 相对 640 |\n\
         | --- | :--: | ---: | ---: | ---: | ---: |\n",
    );
    for v in noise_frame_rows {
        let ms = v["frame_ms"].as_f64().unwrap_or(0.0);
        s.push_str(&format!(
            "| {} | {} | {:.1} | {:.1} | **{:.1}** | {:.2}× |\n",
            v["size"].as_str().unwrap_or(""),
            if v["kernel_scaled"].as_bool().unwrap_or(false) { "同比缩放" } else { "不缩放" },
            v["field_ms"].as_f64().unwrap_or(0.0),
            v["tail_ms"].as_f64().unwrap_or(0.0),
            ms,
            v["field_ratio_vs_640"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');
    s.push_str(
        "**读法**：① 640×400 一行是整帧实测基准（与 §4 噪声档表同源）；\n\
         ② 848×530「同比缩放」一行才是实机档的真实成本，**比按像素数外推高 15%**\n\
         （149 ms → 176.8 ms）；分辨率越高错得越多，1280×800 达 1.9 倍；\n\
         ③ 1280×800 只作参考，不用于生成；\n\
         ④ **最后两列（相对 640）比绝对毫秒数更可信**：绝对秒数跨运行可差 20%（机器热状态），\n\
         比值在同轮内稳定在 2.0~2.1。\n\n",
    );

    s.push_str("## 11. 噪声分辨率迁移：640 上采样 vs 848 同比缩放（实测选一）\n\n");
    s.push_str(
        "> **背景**：`EXP-79` 的全部统计量（同码率 0.44、1/e 相关长度 6.41/5.62 px、\
         σ P50/90/99）都是在 **1280×800 档 → 640×400 潜分辨率**上标定的，\
         对应「D2C 硬件 + 640×480 请求、2×2 硬复制」这一档。\n\
         > 生产档 `R33-08` 已改成 **848×530 原生输出、无 2×2 复制**（同值率 39~40%，\
         是 1.5 倍重采样的部分重复，不是硬复制）。\n\
         > 所以迁移要做两件事：**关掉 2×2 复制** + **把全部 px 参数按 848/640 = 1.325 缩放**。\n\n",
    );
    s.push_str(
        "| 路线 | 分辨率 | σ P50/P90/P99 mm | 同码 x/y | 相关长度 x/y px | 目标 x/y | 偏差 | ms/帧 |\n\
         | --- | --- | --- | --- | --- | --- | ---: | ---: |\n",
    );
    for v in mig_rows {
        s.push_str(&format!(
            "| {} | {}×{} | {:.3}/{:.3}/{:.3} | {:.3}/{:.3} | **{:.2}/{:.2}** | {:.2}/{:.2} | {:.1}% | {:.1} |\n",
            v["tag"].as_str().unwrap_or(""),
            v["w"].as_u64().unwrap_or(0),
            v["h"].as_u64().unwrap_or(0),
            v["sigma_p50"].as_f64().unwrap_or(0.0),
            v["sigma_p90"].as_f64().unwrap_or(0.0),
            v["sigma_p99"].as_f64().unwrap_or(0.0),
            v["same_x"].as_f64().unwrap_or(0.0),
            v["same_y"].as_f64().unwrap_or(0.0),
            v["corr_len_x"].as_f64().unwrap_or(0.0),
            v["corr_len_y"].as_f64().unwrap_or(0.0),
            v["target_len_x"].as_f64().unwrap_or(0.0),
            v["target_len_y"].as_f64().unwrap_or(0.0),
            v["corr_len_dev"].as_f64().unwrap_or(0.0) * 100.0,
            v["ms_per_frame"].as_f64().unwrap_or(0.0)
        ));
    }
    s.push('\n');
    for line in mig_verdict {
        s.push_str(&format!("- {line}\n"));
    }
    s.push('\n');

    s.push_str("## 12. 结论（按判据自动给出）\n\n");
    for line in verdict {
        s.push_str(&format!("- {line}\n"));
    }
    s.push('\n');
    s.push_str(
        "判据：拖动中 ≤ 80 ms（约 12 fps，滑块不粘手）、松手后 ≤ 400 ms、\
         超过 500 ms 只用于生成。\n",
    );
    s
}
