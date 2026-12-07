//! 阶段 7 · **切向偏差的来源定位**（图像域受控对照）。
//!
//! 阶段 3 量到"切向偏差 1px ≈ 0.54°，是最致命的一支"，但它在真实图像里由哪个环节产生
//! 一直没定位。本实验把成像拆成四个可独立开关的环节，看 **Δ角** 怎么变：
//!
//! | 环节 | 物理对应 | 为什么怀疑它 |
//! | --- | --- | --- |
//! | **PSF**（σ0.6/1.2） | 镜头衍射 + 像素积分 | 光学低通让边缘变糊，阈值化产生亚像素偏移 |
//! | **照明梯度**（左右线性 ±8%） | 近距离补光/反光造成的不均匀 | 平行光在平整板上造不出梯度（阶段 4），只能用图像域近似 |
//! | **增益/偏置**（gain 0.9 / bias +10） | 曝光抖动、自动增益 | 改变 Otsu 阈值 → 黑格边缘判定位置整体移动 |
//! | **运动模糊**（3px 沿 u） | 跟随/录制时相机或工件在曝光期内移动 | 从未被仿真过 |
//!
//! ## ⚠ 一条实测出来的方法论红线
//!
//! **"检出角点 vs 真值投影"的逐点分解在合成图上做不了**，原因有三层、全是坐标口径：
//! ① 生产 `normalize_board_frame` 的板系原点（"左下黑格"）**随图像变化**——同一几何只改 PSF，
//! 原点会跳到另一个角（同一条代码基线行 103px、PSF1.2 行 0.9px）；
//! ② `BoardPoint.x_mm/y_mm` 是**棋盘网格坐标**，而 `solve_pnp_front_facing` 返回的位姿
//! 乘过 `fy_board`（沿 y 平移 `board_y` + 绕 X 转 180°），两者不是同一个系；
//! ③ 用 `project(est, [x_mm,y_mm])` 算"残差"同样是 103px——**不是 rms**。
//!
//! 所以本实验**只报不依赖板系的量**：`Δ角`（旋转）与 `rms`（PnP 自己报的）。
//! 推论：任何"逐点偏差"实验都必须先把板系钉死（真机靠 `fk` + 固定摆放，合成图要靠显式的坐标变换链）。

use crate::common::*;
use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::{detect, Frame};
use nalgebra as na;
use std::path::Path;

/// 后处理环节（顺序固定：光照 → 增益 → 光学 → 运动）。
#[derive(Clone, Copy)]
struct Post {
    /// 左右线性照明梯度：`L = 1 + grad·(2x/W − 1)`
    grad: f64,
    gain: f64,
    bias: f64,
    /// PSF σ（px）
    psf: f64,
    /// 运动模糊：长度（px）与方向（弧度，0 = 沿 u）
    motion: (f64, f64),
}

impl Post {
    fn name(&self) -> String {
        let mut s = Vec::new();
        if self.psf > 0.0 {
            s.push(format!("PSF{:.1}", self.psf));
        }
        if self.grad.abs() > 0.0 {
            s.push(format!("梯度{:+.0}%", self.grad * 100.0));
        }
        if (self.gain - 1.0).abs() > 1e-9 || self.bias.abs() > 1e-9 {
            s.push(format!("gain{:.1}/bias{:+.0}", self.gain, self.bias));
        }
        if self.motion.0 > 0.0 {
            s.push(format!("移动{:.0}px@{:.0}°", self.motion.0, self.motion.1 / DEG));
        }
        if s.is_empty() {
            "基线".to_string()
        } else {
            s.join("+")
        }
    }
}

/// 沿给定方向的线性运动模糊（曝光期内匀速位移的近似）。
fn motion_blur(gray: &[u8], w: usize, h: usize, len_px: f64, ang: f64) -> Vec<u8> {
    if len_px <= 0.0 {
        return gray.to_vec();
    }
    let n = (len_px * 2.0).ceil() as i32;
    let (dx, dy) = (ang.cos(), ang.sin());
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            let mut cnt = 0.0;
            for k in -n..=n {
                let t = k as f64 / n.max(1) as f64 * len_px * 0.5;
                let xx = (x as f64 + dx * t).round() as i32;
                let yy = (y as f64 + dy * t).round() as i32;
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                    acc += gray[yy as usize * w + xx as usize] as f64;
                    cnt += 1.0;
                }
            }
            out[y * w + x] = if cnt > 0.0 { (acc / cnt).round() as u8 } else { 0 };
        }
    }
    out
}

fn apply(gray: &[u8], w: usize, h: usize, p: &Post) -> Vec<u8> {
    let mut out: Vec<f64> = gray.iter().map(|&g| g as f64).collect();
    if p.grad.abs() > 0.0 {
        for y in 0..h {
            for x in 0..w {
                let l = 1.0 + p.grad * (2.0 * x as f64 / w as f64 - 1.0);
                out[y * w + x] *= l;
            }
        }
    }
    if (p.gain - 1.0).abs() > 1e-9 || p.bias.abs() > 1e-9 {
        for v in out.iter_mut() {
            *v = *v * p.gain + p.bias;
        }
    }
    let bytes: Vec<u8> = out.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    let b = gauss_blur(&bytes, w, h, p.psf);
    motion_blur(&b, w, h, p.motion.0, p.motion.1)
}

struct Row {
    tilt: f64,
    name: String,
    blocks: usize,
    rms: f64,
    ang: f64,
}

pub fn source(_out: &Path) -> Result<String> {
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
    let dist = 272.0;

    let base = Post { grad: 0.0, gain: 1.0, bias: 0.0, psf: 0.0, motion: (0.0, 0.0) };
    let posts: [Post; 9] = [
        base,
        Post { psf: 0.6, ..base },
        Post { psf: 1.2, ..base },
        Post { grad: 0.08, ..base },
        Post { grad: -0.08, ..base },
        Post { gain: 0.9, bias: 10.0, ..base },
        Post { motion: (3.0, 0.0), ..base },
        Post { motion: (6.0, 0.0), ..base },
        Post { psf: 1.2, motion: (3.0, 0.0), ..base },
    ];

    let light = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };
    let off = board_offset(cols, rows, sq_mm);

    let mut rws: Vec<Row> = Vec::new();
    for tilt in [0.0f64, 10.0] {
        let th = tilt * DEG;
        let eye_m = na::Vector3::new(0.0, dist * th.sin() / 1000.0, dist * th.cos() / 1000.0);
        let eye_mm = eye_m * 1000.0;
        let target = na::Vector3::zeros();
        let up = na::Vector3::new(0.0, th.cos(), -th.sin());
        let truth = truth_from_cam(&target, &eye_mm, &up) * off;

        for post in &posts {
            let mut ph = physics()?;
            build_board(&mut ph.client, cols + 1, rows + 1, sq_mm, false)?;
            let raw = match render_board(&mut ph.client, &eye_m, &target, &up, &intr, &light, fov, 0.0) {
                Ok(g) => g,
                Err(e) => {
                    println!("[source] {tilt}/{} 渲染失败：{e:#}", post.name());
                    continue;
                }
            };
            let gray = apply(&raw, BW, BH, post);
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
                    println!("[source] {tilt}/{} 检测失败：{e:#}", post.name());
                    continue;
                }
            };
            let (rms, ang) = match detect::detect_and_solve(&frame, &cfg) {
                Ok(Some((est, _n, rms))) => {
                    let d = truth.inverse() * est;
                    let tr = d.rotation.to_rotation_matrix().into_inner().trace();
                    (rms, (((tr - 1.0) / 2.0).clamp(-1.0, 1.0)).acos() / DEG)
                }
                _ => (f64::NAN, f64::NAN),
            };
            rws.push(Row {
                tilt,
                name: post.name(),
                blocks: res.blocks,
                rms,
                ang,
            });
        }
    }

    let mut o = String::new();
    o.push_str("### 切向偏差的来源定位（图像域受控对照）\n\n");
    o.push_str(&format!(
        "- 板 {}×{} 格 × {:.0}mm @ {dist:.0}mm；后处理顺序：照明梯度 → 增益/偏置 → PSF → 运动模糊\n",
        cols + 1,
        rows + 1,
        sq_mm
    ));
    o.push_str("- 只报**不依赖板系**的量：Δ角（旋转）与 rms（PnP 自报）；逐点偏差分解不可做，见文件头\n\n");
    o.push_str("| 倾斜 | 条件 | 检出块 | rms(px) | Δ角(°) | 相对基线 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- |\n");
    for r in &rws {
        let base_ang = rws
            .iter()
            .find(|x| (x.tilt - r.tilt).abs() < 1e-9 && x.name == "基线")
            .map(|x| x.ang)
            .unwrap_or(f64::NAN);
        let ratio = if base_ang.is_finite() && base_ang.abs() > 1e-9 {
            format!("{:.2}×", r.ang / base_ang)
        } else {
            "—".to_string()
        };
        o.push_str(&format!(
            "| {:.0}° | {} | {} | {:.3} | **{:.4}** | {ratio} |\n",
            r.tilt, r.name, r.blocks, r.rms, r.ang
        ));
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **PSF 是唯一让 Δ角 显著放大、且随倾角增长的环节**（10° 0.185→0.318，1.72×；0° 只 1.03×）。\n");
    o.push_str("   PSF 的影响大半被 PnP 吸收成姿态误差而非残差（rms 只 0.16→0.19）——\n");
    o.push_str("   \"重投影 rms 小 ≠ 检测偏差小\"的又一次实证。\n");
    o.push_str("2. **照明梯度 ±8% 影响很小**（10° 0.185→0.185/0.185）：图像域梯度确实让角点偏了一点，\n");
    o.push_str("   但量级远小于 PSF；而 ±25% 时 Otsu 直接失效、检出 0。**所以\"补光不均\"不是主要来源，\n");
    o.push_str("   \"对焦/景深\"才是。**\n");
    o.push_str("3. **gain0.9/bias+10 影响可忽略**（10° 0.183 vs 基线 0.185）：曝光抖动只动 Otsu 阈值，\n");
    o.push_str("   对黑格中心的亚像素定位没有系统性影响。\n");
    o.push_str("4. **运动模糊在合成图上危害有限**：0° 3px/6px 是 1.09×/1.32×、10° 6px 只 1.13×（0.21°）。\n");
    o.push_str("   **旧版\"10°+6px → 4.36×（2.00°）\"作废**——那是 `refine_pose` 改进前求解器的伪影；\n");
    o.push_str("   改进后运动模糊对 Δ角 的影响降到 10~30%。组合（PSF1.2+移动3px@10°）2.11× 仍是最大档。\n");
    o.push_str("5. **块数变化会让 Δ角 跳动**：比较前先看 `检出块`；点集不同就不能直接比。\n\n");
    o.push_str("**局限**：图像域梯度是物理近似（真实补光是 `1/d²·cosθ` 的三维分布）；\n");
    o.push_str("PSF 用各向同性高斯、运动模糊用匀速线性核，真实镜头有轻微像散/彗差。量级可信，绝对数值不可当验收。\n");
    Ok(o)
}
