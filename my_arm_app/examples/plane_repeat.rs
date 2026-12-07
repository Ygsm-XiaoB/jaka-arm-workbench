//! 同视位重复性判定：不动机械臂，只连续重解几次平面，看轮间散布。
//!
//! 回答的问题是：**跨视位那 0.4° 的差异，到底是"可重复的系统偏差"还是"时间上的漂移"**。
//!
//! 做法：同一视位、机械臂不动，连续做 `R` 轮，每轮 `F` 帧平均得 `T_ci_p`，比较各轮之间
//! 的平移/旋转。判读：
//!
//! - 轮间散布 ≈ 单帧重复性（`frame_stats` 实测 0.031°）→ 同视位测量**稳定**，
//!   跨视位差异是**视位相关的系统偏差**（值得继续查板/检测）；
//! - 轮间散布 ≈ 跨视位差异（0.4°）→ 是**时间上的漂移**（光照/热/相机），
//!   那"系统性"的说法要改，且加时间维度的校准才有意义。
//!
//! # 用法
//!
//! ```text
//! plane_repeat.exe                 默认 5 轮 × 20 帧，轮间隔 2s
//! plane_repeat.exe 8 20 3000       8 轮 × 20 帧，间隔 3s
//! ```
//!
//! 只读：不连机械臂、不改 config、不写文件。`T_ci_p` 本身就够用——`T_b_f` 在轮间不变，
//! 任何固定变换都不会改变"轮间散布"这个统计量。

use std::time::{Duration, Instant};

use my_arm_app::config;
use my_arm_app::vision::Iso;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn std(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rounds: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(5).max(2);
    let frames: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20).max(3);
    let gap_ms: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);

    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参：请先做 2.1 内参标定"))?;
    let mut src = my_arm_app::vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());
    println!("[计划] {rounds} 轮 × {frames} 帧，轮间隔 {gap_ms}ms（机械臂保持不动）");

    let mut cips: Vec<Iso> = Vec::new();
    let mut rms_all: Vec<f64> = Vec::new();
    let mut used_all: Vec<f64> = Vec::new();
    for r in 0..rounds {
        let t0 = Instant::now();
        let obs = my_arm_app::vision::average_observation(
            &mut *src,
            &cfg.vision.target,
            intr,
            frames,
            None,
            &cfg.vision.camera.depth,
        )?;
        match obs {
            Some((iso, used, rms)) => {
                println!(
                    "  轮 {:2}/{}：{used} 帧，rms {rms:.3}px，耗时 {:.1}s",
                    r + 1,
                    rounds,
                    t0.elapsed().as_secs_f64()
                );
                cips.push(iso);
                rms_all.push(rms);
                used_all.push(used as f64);
            }
            None => println!("  轮 {:2}/{}：这一轮没检出板", r + 1, rounds),
        }
        if r + 1 < rounds {
            std::thread::sleep(Duration::from_millis(gap_ms));
        }
    }

    if cips.len() < 2 {
        anyhow::bail!("有效轮数只有 {}，至少要 2 轮才能比", cips.len());
    }

    // 相对首轮的散布
    let first = cips[0];
    let mut dts: Vec<f64> = Vec::new();
    let mut drs: Vec<f64> = Vec::new();
    println!("\n[逐轮] 相对首轮的 `T_ci_p` 偏差：");
    for (i, iso) in cips.iter().enumerate().skip(1) {
        let d = first.inverse() * *iso;
        let dt = d.translation.vector.norm();
        let dr = d.rotation.angle().to_degrees();
        dts.push(dt);
        drs.push(dr);
        println!("  轮 {:2}：{:7.3} mm / {:6.3}°", i + 1, dt, dr);
    }

    let tx: Vec<f64> = cips.iter().map(|i| i.translation.vector.x).collect();
    let ty: Vec<f64> = cips.iter().map(|i| i.translation.vector.y).collect();
    let tz: Vec<f64> = cips.iter().map(|i| i.translation.vector.z).collect();
    println!("\n[汇总] 轮间散布（{:.0} 秒跨度）", {
        let secs = gap_ms as f64 / 1000.0 * (cips.len() - 1) as f64;
        secs
    });
    println!(
        "  平移：σ = ({:.3}, {:.3}, {:.3}) mm；相对首轮的最大偏差 {:.3} mm",
        std(&tx),
        std(&ty),
        std(&tz),
        dts.iter().cloned().fold(0.0_f64, f64::max)
    );
    println!(
        "  旋转：σ = {:.3}°；相对首轮的最大偏差 {:.3}°",
        std(&drs),
        drs.iter().cloned().fold(0.0_f64, f64::max)
    );
    println!(
        "  每轮 rms：{:.3} ~ {:.3} px（{} 帧）",
        rms_all.iter().cloned().fold(f64::MAX, f64::min),
        rms_all.iter().cloned().fold(0.0_f64, f64::max),
        used_all.iter().cloned().fold(0.0_f64, f64::max) as usize
    );

    // 结论提示
    let max_rot = drs.iter().cloned().fold(0.0_f64, f64::max);
    println!("\n[判读] 单帧重复性参考 0.031°、单批 20 帧平均 <0.01°；跨视位差异约 0.45°。");
    if max_rot <= 0.05 {
        println!(
            "  → 轮间 {max_rot:.3}° 远小于跨视位 0.45°：同视位测量**稳定**，跨视位差异是**视位相关的系统偏差**。"
        );
    } else if max_rot >= 0.30 {
        println!(
            "  → 轮间 {max_rot:.3}° 与跨视位同量级：是**时间/光照漂移**，要按时间维度做校准。"
        );
    } else {
        println!(
            "  → 轮间 {max_rot:.3}° 介于两者之间：有时间漂移成分，但不足以解释跨视位的 0.45°。"
        );
    }
    Ok(())
}
