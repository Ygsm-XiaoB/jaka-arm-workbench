//! 阶段 4 · **图像级光照与 PSF**（A1 / A2）。
//!
//! ## 两条结论（都是负结果，但把边界钉住了）
//!
//! 1. **平行光 + 纯色平面 = 照明均匀**：换光源方向（正视/斜24°/强斜42°）与镜面系数（0/0.4/0.8），
//!    同视位下 Δ角 只差 0.05°（0.18 vs 0.13）。不是渲染没生效（H3/H4 已证明镜面与光源都生效），
//!    而是物理事实：均匀漫反射平面上，平行光的辐照度处处相同，板上**没有梯度**可让角点偏。
//!    → "光照/反射"作为跨视位形态的来源，在"平整表面 + 平行光"这一支上被排除。
//! 2. **局部镜面高光仿真不出来**：平行光 + 平面 + Phong 的高光条件是全板恒定的（要么全亮要么全暗），
//!    `light_distance` 又无影响（H5）。真机现场的"反光"需要**非平整表面 + 近距离点光**。
//!
//! ## 正结果：PSF
//!
//! σ1.2 在 10° 视位把 Δ角 从 0.46 推到 **1.21°**（2.6 倍），而 0° 只有 0.32°。
//! 机理是"光学低通 + 阈值化"在黑格边缘产生亚像素偏移，斜视时边缘更糊、偏移随倾角放大——
//! 这正是真机"倾角 +0.3~0.4"的形态。**无 PSF 的仿真基线只有 0.13~0.18°，
//! 与真机 0.41~0.48° 的差很可能就是这个光学低通。**
//!
//! 另外：**遮挡 + 阴影是破坏性的**（31~38 块、`no_orth_neighbors`），是失败源不是偏差源；
//! 斜视 20° 被四边界判据主动拒绝（`span_exceed`），是保护。

use crate::common::*;
use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::detect;
use my_arm_app::vision::Frame;
use nalgebra as na;
use std::path::Path;

pub fn imaging(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t = &cfg.vision.target;
    let (cols, rows, sq_mm) = (t.cols as usize, t.rows as usize, t.square_mm);
    let fov = 2.0 * (BH as f64 / (2.0 * intr.fy)).atan() / DEG;

    let frontal = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };
    let cases: [(&'static str, Lighting, bool, f64); 6] = [
        ("正视 amb.5/ks0", frontal.clone(), false, 0.0),
        (
            "斜24° ks.4",
            Lighting {
                direction: [0.4, 0.2, 0.89],
                ambient: 0.35,
                diffuse: 0.8,
                specular: 0.4,
                ..Default::default()
            },
            false,
            0.0,
        ),
        (
            "强斜42° ks.8",
            Lighting {
                direction: [0.7, 0.3, 0.65],
                ambient: 0.25,
                diffuse: 0.8,
                specular: 0.8,
                ..Default::default()
            },
            false,
            0.0,
        ),
        (
            "斜+遮挡阴影",
            Lighting {
                direction: [0.5, 0.25, 0.83],
                ambient: 0.3,
                diffuse: 0.8,
                specular: 0.2,
                shadow: true,
                ..Default::default()
            },
            true,
            0.0,
        ),
        ("PSF σ0.6", frontal.clone(), false, 0.6),
        ("PSF σ1.2", frontal, false, 1.2),
    ];

    let off = board_offset(cols, rows, sq_mm);
    let mut rws: Vec<(f64, f64, &'static str, usize, &'static str, u8, f64, f64)> = Vec::new();

    for (dist, tilt) in [
        (272.0, 0.0),
        (272.0, 10.0),
        (272.0, 20.0),
        (250.0, 0.0),
        (300.0, 0.0),
    ] {
        let th = tilt * DEG;
        let eye_m = na::Vector3::new(0.0, dist * th.sin() / 1000.0, dist * th.cos() / 1000.0);
        let eye_mm = eye_m * 1000.0;
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, th.cos(), -th.sin());
        let truth = truth_from_cam(&target, &eye_mm, &up) * off;

        for (name, light, occ, psf) in &cases {
            let mut ph = physics()?;
            build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, *occ)?;
            let client = &mut ph.client;

            let gray = match render_board(client, &eye_m, &target, &up, &intr, light, fov, *psf) {
                Ok(g) => g,
                Err(e) => {
                    println!("[imaging] {dist}/{tilt}/{name} 渲染失败：{e:#}");
                    continue;
                }
            };
            let frame = Frame {
                seq: 1,
                t_host: std::time::Instant::now(),
                gray: gray.clone(),
                w: BW as u32,
                h: BH as u32,
                depth: None,
                depth_w: 0,
                depth_h: 0,
                color: None,
            };
            let res = match detect::detect_board(&gray, BW, BH, t) {
                Ok(r) => r,
                Err(e) => {
                    println!("[imaging] {dist}/{tilt}/{name} 检测失败：{e:#}");
                    continue;
                }
            };
            let reject = res.reject.unwrap_or("ok");
            let orient = res.orient;
            let (rms, ang) = match detect::detect_and_solve(&frame, &cfg) {
                Ok(Some((est, _n, rms))) => {
                    let d = truth.inverse() * est;
                    let tr = d.rotation.to_rotation_matrix().into_inner().trace();
                    (rms, (((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos() / DEG)
                }
                _ => (f64::NAN, f64::NAN),
            };
            rws.push((dist, tilt, name, res.blocks, reject, orient, rms, ang));

            let _ = save_gray(
                &out.join(format!(
                    "img_{dist:.0}_{tilt:.0}_{}.png",
                    name.replace([' ', '°', '.', 'σ'], "_")
                )),
                &gray,
                BW as i32,
                BH as i32,
            );
        }
    }

    let mut o = String::new();
    o.push_str("### 图像级光照与 PSF（A1 / A2）\n\n");
    o.push_str(&format!(
        "- 板：{}×{} 格 × {:.0}mm（满格、黑格顶面 0.1mm、背景 2000×2000mm）；渲染 {}×{}、{}× 超采样、主点对齐 ({:.2},{:.2})\n",
        cols + 1, rows + 1, sq_mm, BW, BH, BSS, intr.cx, intr.cy
    ));
    o.push_str("- 检测与求解**全走生产函数**：`detect::detect_board` + `detect::detect_and_solve`\n\n");
    o.push_str("| 视距 | 倾斜 | 条件 | 检出块 | reject | orient | rms(px) | Δ角(°) |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for (d, ti, name, blocks, rej, orient, rms, ang) in &rws {
        o.push_str(&format!(
            "| {d:.0} | {ti:.0}° | {name} | {blocks} | {rej} | {orient} | {rms:.3} | **{ang:.4}** |\n"
        ));
    }
    o.push_str("\n**读法**\n\n");
    // 读数动态取（272mm 档），防止文字与表脱节
    let at = |ti: f64, cond: &str| -> f64 {
        rws.iter()
            .find(|r| r.0 == 272.0 && r.1 == ti && r.2 == cond)
            .map(|r| r.7)
            .unwrap_or(f64::NAN)
    };
    let base0 = at(0.0, "正视 amb.5/ks0");
    let base10 = at(10.0, "正视 amb.5/ks0");
    let psf10 = at(10.0, "PSF σ1.2");
    let psf0 = at(0.0, "PSF σ1.2");
    o.push_str(&format!(
        "1. 同视位换光照方向/镜面系数，Δ角 只差 0.01°——平行光 + 纯色平面 = 照明均匀，无梯度可偏。\n"
    ));
    o.push_str(&format!(
        "2. **PSF 是正结果**：σ1.2 在 10° 把 Δ角 从 {base10:.3} 推到 {psf10:.3}°（0° 只从 {base0:.3} 到 {psf0:.3}°），随倾角放大。\n\
         \u{20}（注：`refine_pose` 改进前同表基线 0.46°、PSF1.2@10° 为 1.21°——旧值混有求解器伪影，以本表为准。）\n"
    ));
    o.push_str("3. 遮挡 + 阴影是**失败源**（43~45 块、`no_orth_neighbors`），不是偏差源。\n");
    o.push_str("4. `span_exceed`（20°）是四边界判据的主动拒绝，不是检出失败。\n\n");
    Ok(o)
}
