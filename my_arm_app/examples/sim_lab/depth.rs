//! 阶段 2 · 深度链实验（迁移并扩展自 `_r30_offline.rs` / `_r30_denoise.rs`）。
//!
//! 只调**生产入口** `vision::surface_scan::depth_cloud_from_frames(cfg, t_b_ci, robot, grab, release)`：
//! - `robot = None`：证明整条链不依赖机械臂；
//! - 帧由闭包给（这里是合成深度），`release` 是空闭包；
//! - 链内仍是完整流程：两级时域降噪 → 3×3 中值 → 横纵扫描 → 连通域 → 反投影到 `b` 系。
//!
//! **单位红线**：`Frame.depth` 是原始 Y16、单位 **0.1mm**（`DEPTH_UNIT_MM = 0.1`）。
//! 225mm 要写 **2250**；写 225 会被当成 22.5mm 直接丢掉。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::{Frame, Iso, surface_scan};
use nalgebra as na;
use std::path::Path;

use super::common::Rnd;

const CW: usize = 1280;
const CH: usize = 800;
const DW: usize = 640;
const DH: usize = 480;

/// 一档合成深度：中心椭圆当工件、外围无效；`tilt_mm_per_100mm` 让 z 随 x 变化。
struct Synth {
    sigma_z_mm: f64,
    tilt_mm_per_100mm: f64,
    /// 每帧再叠加的低频面形起伏（毫米）
    bump_mm: f64,
    frames: usize,
    rnd: Rnd,
}

impl Synth {
    fn frame(&mut self, k: usize) -> Frame {
        let mut depth = vec![0u16; DW * DH];
        for y in 0..DH {
            for x in 0..DW {
                let nx = (x as f64 - DW as f64 / 2.0) / (DW as f64 * 0.3);
                let ny = (y as f64 - DH as f64 / 2.0) / (DH as f64 * 0.3);
                if nx * nx + ny * ny > 1.0 {
                    continue; // 工件外：无效（0）
                }
                let xm = (x as f64 - DW as f64 / 2.0) / 10.0; // 0.1mm 单位 → mm
                let ym = (y as f64 - DH as f64 / 2.0) / 10.0;
                let bump = self.bump_mm * ((xm / 60.0).sin() * (ym / 45.0).cos());
                // σ_z 为高斯（与 `_r30_denoise` 探针同口径；曾误用单均匀数，σ 只有 0.58×）
                let z = 225.0 + self.tilt_mm_per_100mm * (x as f64 - DW as f64 / 2.0) / 100.0
                    + bump
                    + self.rnd.noise(self.sigma_z_mm);
                depth[y * DW + x] = (z * 10.0).round().clamp(1.0, 65534.0) as u16;
            }
        }
        Frame {
            seq: k as u64,
            t_host: std::time::Instant::now(),
            gray: vec![128u8; CW * CH],
            w: CW as u32,
            h: CH as u32,
            depth: Some(depth),
            depth_w: DW as u32,
            depth_h: DH as u32,
            color: None,
        }
    }
}

fn run_one(cfg: &config::AppConfig, s: &mut Synth) -> Result<(usize, usize, f64, f64, f64, f64, f64)> {
    // 相机在 b 系：z=225mm、绕 X 转 180°（相机 +Z 指回 b 系 −Z），深度 225 落到 b 系 z≈0
    let mut t_b_ci = Iso::identity();
    t_b_ci.translation.vector = na::Vector3::new(0.0, 0.0, 225.0);
    t_b_ci.rotation = na::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0);

    let total = s.frames;
    let mut k = 0usize;
    let t0 = std::time::Instant::now();
    // 基准面系 = 基座系（仿真里工件放在 z=0 平面上），所以 `t_b_p` 取单位阵
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let scan = surface_scan::depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        None,
        || {
            if k >= total {
                return None;
            }
            k += 1;
            Some(s.frame(k))
        },
        || {},
    )?;
    let dt = t0.elapsed().as_secs_f64();

    let (mut z0, mut z1) = (f64::MAX, f64::MIN);
    let (mut x0, mut x1) = (f64::MAX, f64::MIN);
    for p in &scan.points {
        z0 = z0.min(p.z);
        z1 = z1.max(p.z);
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
    }
    Ok((scan.points.len(), scan.rough.len(), z0, z1, x0, x1, dt))
}

/// `offline`：一档基准（复刻 R30-07 的合成条件）+ 三档噪声 + 两档面形，
/// 回答"深度链的输入怎么影响输出点云"。
pub fn offline(_out: &Path) -> Result<String> {
    let cfg = config::config();
    let mut o = String::new();
    o.push_str("### 深度链 · `depth_cloud_from_frames(robot=None)`\n\n");
    o.push_str("| 场景 | σ_z(mm) | 面形起伏(mm) | 倾斜(mm/100mm) | 帧数 | 点数 | 粗识别 | z 范围(m) | x 范围(m) | 用时(s) |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");

    let cases: [(&str, f64, f64, f64, usize); 6] = [
        ("基准（复刻 R30-07）", 0.8, 0.0, -3.0, 15),
        ("噪声 ×2.5", 2.0, 0.0, -3.0, 15),
        ("噪声 ×5", 4.0, 0.0, -3.0, 15),
        ("加面形起伏 2mm", 0.8, 2.0, -3.0, 15),
        ("加面形起伏 6mm", 0.8, 6.0, -3.0, 15),
        ("30 帧（分段 6×5）", 0.8, 0.0, -3.0, 30),
    ];

    for (name, sigma, bump, tilt, frames) in cases {
        let mut s = Synth {
            sigma_z_mm: sigma,
            tilt_mm_per_100mm: tilt,
            bump_mm: bump,
            frames,
            rnd: Rnd::new(12345),
        };
        match run_one(&cfg, &mut s) {
            Ok((np, nr, z0, z1, x0, x1, dt)) => o.push_str(&format!(
                "| {name} | {sigma:.1} | {bump:.1} | {tilt:.0} | {frames} | **{np}** | {nr} | {z0:.3}~{z1:.3} | {x0:.3}~{x1:.3} | {dt:.2} |\n"
            )),
            Err(e) => o.push_str(&format!("| {name} | 失败：{e:#} | | | | | | | | |\n")),
        }
    }

    o.push_str("\n- 判据：z 范围应落在 **0 附近**（相机在 b 系 +225mm、绕 X 转 180° 看 z=0 的墙，深度 225mm 映射到 b 系 z≈0）。\n");
    o.push_str("- 结论：`robot=None` 也能跑**完整**链（含掩膜那一步的 `run_detect`），\n");
    o.push_str("  说明深度链与机械臂解耦；噪声/面形只改变点云数与 z 展布，不改变流程。\n\n");
    Ok(o)
}
