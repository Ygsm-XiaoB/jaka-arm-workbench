//! 单帧 PnP 重复性统计（只读诊断：不动机械臂、不改 config）。
//!
//! 同一视位连拍 N 帧，每帧**独立**走 [`detect_and_solve`]（不做多帧平均），统计 `T_ci_p` 的散布：
//! 平移三轴、旋转角（相对首帧）、重投影 rms、点数、检出率。用来给附录 H §8.2 的
//! "PnP 单帧"预算取数——那个数以前只有经验值（约 1mm），没有同视位实测量。
//!
//! # 用法
//!
//! ```text
//! target\release\examples\frame_stats.exe               # 默认 60 帧，只打印
//! target\release\examples\frame_stats.exe 200           # 200 帧
//! target\release\examples\frame_stats.exe 60 out.csv    # 同时把每帧数据写成 CSV
//! ```
//!
//! **必须用 release 跑**：debug 的 JPEG 解码只有 1.6fps，帧间隔被拉长、样本不再独立，
//! 统计结果会偏乐观（帧间抖动被人为平滑）。
//!
//! # 判读
//!
//! - 平移 `σ` 是**单帧**的随机量；多帧平均按 `√k` 下降（20 帧 ≈ σ/4.5）；
//! - 旋转 `σ` 乘上板到相机的距离，就是平面内的位置抖动；
//! - `rms` 只反映重投影拟合质量，**不反映**位姿误差——它小不代表位姿稳。
//!
//! 程序只读相机与 config：不连机械臂、不写任何文件（除了你显式给的 CSV）。

use std::time::Instant;

use my_arm_app::config;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn std(v: &[f64]) -> f64 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn range(v: &[f64]) -> f64 {
    let hi = v.iter().cloned().fold(f64::MIN, f64::max);
    let lo = v.iter().cloned().fold(f64::MAX, f64::min);
    hi - lo
}

/// 两个四元数之间的夹角（度）。入参是 `[x, y, z, w]`。
fn quat_angle_deg(a: [f64; 4], b: [f64; 4]) -> f64 {
    let dot = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>().abs();
    let dot = dot.clamp(0.0, 1.0);
    2.0 * dot.acos().to_degrees()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60)
        .max(3);
    let csv_path = args.get(1).cloned();

    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参：请先做 2.1 内参标定"))?;
    println!(
        "[内参] fx={:.2} fy={:.2} cx={:.2} cy={:.2}，计划 {} 帧",
        intr.fx, intr.fy, intr.cx, intr.cy, n
    );

    let mut src = my_arm_app::vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());
    println!("[提示] 机械臂必须静止不动、板完整在视野内；建议先手动把板摆到画面中央");

    let mut ts: Vec<[f64; 3]> = Vec::new();
    let mut quats: Vec<[f64; 4]> = Vec::new();
    let mut rms_v: Vec<f64> = Vec::new();
    let mut npts: Vec<f64> = Vec::new();
    let mut fail = 0usize;
    let t0 = Instant::now();

    for i in 0..n {
        let Some(frame) = src.grab()? else {
            fail += 1;
            continue;
        };
        match my_arm_app::vision::detect::detect_and_solve(&frame, &cfg)? {
            Some((iso, np, rms)) => {
                let t = iso.translation.vector;
                let q = iso.rotation;
                ts.push([t.x, t.y, t.z]);
                quats.push([q.coords.x, q.coords.y, q.coords.z, q.w]);
                rms_v.push(rms);
                npts.push(np as f64);
                if (i + 1) % 20 == 0 {
                    println!("  ... {}/{} 帧", i + 1, n);
                }
            }
            None => fail += 1,
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();

    if ts.len() < 3 {
        anyhow::bail!(
            "有效帧只有 {}（失败 {}）：板要完整在视野里、别反光、补光后再试",
            ts.len(),
            fail
        );
    }

    let ok = ts.len();
    println!(
        "\n[结果] 成功 {ok} / {n}（检出率 {:.1}%），总耗时 {elapsed:.1}s（{:.1} ms/帧）",
        100.0 * ok as f64 / n as f64,
        1000.0 * elapsed / ok as f64
    );

    let x: Vec<f64> = ts.iter().map(|p| p[0]).collect();
    let y: Vec<f64> = ts.iter().map(|p| p[1]).collect();
    let z: Vec<f64> = ts.iter().map(|p| p[2]).collect();
    let norm: Vec<f64> = ts.iter().map(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()).collect();
    println!("\n[平移] (mm)        均值        标准差      极差");
    for (name, v) in [("x", &x), ("y", &y), ("z", &z), ("|t|", &norm)] {
        println!(
            "        {name:<3}  {:10.3}  {:10.3}  {:8.3}",
            mean(v),
            std(v),
            range(v)
        );
    }

    let q0 = quats[0];
    let ang: Vec<f64> = quats.iter().map(|q| quat_angle_deg(q0, *q)).collect();
    println!(
        "\n[旋转] 相对首帧：σ {:.3}°，极差 {:.3}°（首帧为参考，系统漂移也计入）",
        std(&ang),
        range(&ang)
    );
    println!(
        "[重投影] rms 均值 {:.3}px（{:.3}~{:.3}）",
        mean(&rms_v),
        rms_v.iter().cloned().fold(f64::MAX, f64::min),
        rms_v.iter().cloned().fold(f64::MIN, f64::max)
    );
    println!(
        "[点数] {:.0}~{:.0} 个",
        npts.iter().cloned().fold(f64::MAX, f64::min),
        npts.iter().cloned().fold(f64::MIN, f64::max)
    );

    // 给 §8.2 的预算口径：单帧 σ 与"平均 k 帧后"的预期。
    let sx = std(&x);
    let sy = std(&y);
    let sz = std(&z);
    println!(
        "\n[预算] 单帧平面内 σ ≈ ({sx:.3}, {sy:.3})mm、法向 σ ≈ {sz:.3}mm；\
         平均 20 帧后预期 ({:.3}, {:.3}) / {:.3}mm",
        sx / 20f64.sqrt(),
        sy / 20f64.sqrt(),
        sz / 20f64.sqrt()
    );

    if let Some(path) = csv_path {
        let mut out = String::from("i,tx_mm,ty_mm,tz_mm,qx,qy,qz,qw,rms_px,n_points\n");
        for i in 0..ok {
            let t = ts[i];
            let q = quats[i];
            out.push_str(&format!(
                "{i},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{:.6},{:.4},{:.0}\n",
                t[0], t[1], t[2], q[0], q[1], q[2], q[3], rms_v[i], npts[i]
            ));
        }
        std::fs::write(&path, out)?;
        println!("[CSV] 已写入 {path}（{ok} 行）");
    }
    Ok(())
}
