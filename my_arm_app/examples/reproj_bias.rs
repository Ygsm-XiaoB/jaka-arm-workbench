//! 角点 / 畸变残余诊断：对一组已保存的标定图重解 PnP，看重投影残差怎么随**图像位置**与**板倾斜**变化。
//!
//! 回答两个问题：
//!
//! - **角点亚像素偏差**：全场重投影 RMS 是多少（检测层与 PnP 拟合的合成噪声）；
//! - **畸变残余**：残差在画面边缘/四角是否系统性变大——如果是，说明内参的畸变模型没吃干净，
//!   而这正好会表现为"PnP 姿态随视位变化"的偏置（跨视位差 0.45° 的候选来源）。
//!
//! # 用法
//!
//! ```text
//! reproj_bias.exe                       默认取 vision_calib 下最新的 plane_auto_*
//! reproj_bias.exe vision_calib\calib_... 指定目录
//! ```
//!
//! 只读：不连机械臂、不连相机、不改 config。

use std::path::{Path, PathBuf};

fn latest_dir(root: &Path, prefix: &str) -> Option<PathBuf> {
    let mut best: Option<(String, PathBuf)> = None;
    for e in std::fs::read_dir(root).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with(prefix) && (best.as_ref().map(|(b, _)| name > *b).unwrap_or(true)) {
            best = Some((name, e.path()));
        }
    }
    best.map(|(_, p)| p)
}

fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = my_arm_app::config::config();
    let root = PathBuf::from(&cfg.paths.vision_calib_dir);
    let dir = match args.first() {
        Some(p) => PathBuf::from(p),
        None => latest_dir(&root, "plane_auto_")
            .or_else(|| latest_dir(&root, "calib_"))
            .ok_or_else(|| anyhow::anyhow!("vision_calib 下找不到 plane_auto_* 或 calib_*"))?,
    };
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参：请先做 2.1 内参标定"))?;
    let y_mm = cfg.vision.target.rows as f64 * cfg.vision.target.square_mm;
    println!("[目录] {}", dir.display());
    println!(
        "[内参] fx={:.2} fy={:.2} cx={:.2} cy={:.2}",
        intr.fx, intr.fy, intr.cx, intr.cy
    );

    // (u, v, du, dv, tilt_deg, w, h)
    let mut pts: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut imgs = 0usize;
    let mut fails = 0usize;
    let (mut w0, mut h0) = (0usize, 0usize);
    for e in std::fs::read_dir(&dir)?.flatten() {
        let p = e.path();
        if p.extension().map(|x| x != "png").unwrap_or(true) {
            continue;
        }
        let img = match image::open(&p) {
            Ok(i) => i.to_luma8(),
            Err(_) => continue,
        };
        let (w, h) = (img.width() as usize, img.height() as usize);
        w0 = w;
        h0 = h;
        let gray = img.into_raw();
        let mut d = match my_arm_app::vision::detect::detect_board(&gray, w, h, &cfg.vision.target) {
            Ok(d) => d,
            Err(_) => {
                fails += 1;
                continue;
            }
        };
        if d.reject.is_some() {
            fails += 1;
            continue;
        }
        my_arm_app::vision::detect::normalize_board_frame(&mut d.points, &cfg.vision.target);
        let Ok((iso, _rms)) = my_arm_app::vision::pnp::solve_pnp_front_facing(
            &d.points,
            intr,
            cfg.vision.target.board_thickness_mm,
            y_mm,
        ) else {
            fails += 1;
            continue;
        };
        let nv = iso.rotation * nalgebra::Vector3::z();
        let n = nv / nv.norm();
        let tilt = n
            .dot(&-nalgebra::Vector3::z())
            .abs()
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        for pt in &d.points {
            if let Some(uv) = my_arm_app::vision::pnp::project(&iso, &[pt.x_mm, pt.y_mm, 0.0], intr)
            {
                pts.push((uv[0], uv[1], uv[0] - pt.u, uv[1] - pt.v, tilt));
            }
        }
        imgs += 1;
    }

    if pts.is_empty() {
        anyhow::bail!("一张图都没解出（{} 张失败）", fails);
    }
    println!(
        "[样本] {} 张图、{} 个角点（失败 {} 张），画面 {}x{}",
        imgs,
        pts.len(),
        fails,
        w0,
        h0
    );

    let all: Vec<f64> = pts
        .iter()
        .map(|(_, _, du, dv, _)| (du * du + dv * dv).sqrt())
        .collect();
    println!(
        "\n[全场] 重投影 RMS {:.3}px，P95 {:.3}px，最大 {:.3}px",
        rms(&all),
        {
            let mut v = all.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[(v.len() as f64 * 0.95) as usize].min(*v.last().unwrap())
        },
        all.iter().cloned().fold(0.0, f64::max)
    );

    // 九宫格
    let (cw, ch) = (w0 as f64 / 3.0, h0 as f64 / 3.0);
    let mut cells: Vec<Vec<f64>> = vec![Vec::new(); 9];
    for (u, v, du, dv, _) in pts.iter() {
        let cu = ((*u / cw) as usize).min(2);
        let cv = ((*v / ch) as usize).min(2);
        cells[cv * 3 + cu].push((du * du + dv * dv).sqrt());
    }
    println!("\n[按位置] 九宫格重投影 RMS（px，左→右 / 上→下）：");
    for row in 0..3 {
        print!("  ");
        for col in 0..3 {
            print!(" {:6.3}", rms(&cells[row * 3 + col]));
        }
        println!();
    }

    // 径向
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); 3];
    let rmax = (w0 as f64 / 2.0).hypot(h0 as f64 / 2.0);
    for (u, v, du, dv, _) in pts.iter() {
        let r = ((u - intr.cx).powi(2) + (v - intr.cy).powi(2)).sqrt() / rmax;
        let b = if r < 0.5 {
            0
        } else if r < 0.8 {
            1
        } else {
            2
        };
        buckets[b].push((du * du + dv * dv).sqrt());
    }
    println!(
        "\n[按径向] 0~50%: {:.3}px（{} 点） / 50~80%: {:.3}px（{} 点） / 80~100%: {:.3}px（{} 点）",
        rms(&buckets[0]),
        buckets[0].len(),
        rms(&buckets[1]),
        buckets[1].len(),
        rms(&buckets[2]),
        buckets[2].len()
    );

    // 按倾斜
    let mut tb: Vec<Vec<f64>> = vec![Vec::new(); 3];
    for (_, _, du, dv, t) in pts.iter() {
        let b = if *t < 15.0 {
            0
        } else if *t < 30.0 {
            1
        } else {
            2
        };
        tb[b].push((du * du + dv * dv).sqrt());
    }
    println!(
        "[按倾斜] <15°: {:.3}px（{} 点） / 15~30°: {:.3}px（{} 点） / >30°: {:.3}px（{} 点）",
        rms(&tb[0]),
        tb[0].len(),
        rms(&tb[1]),
        tb[1].len(),
        rms(&tb[2]),
        tb[2].len()
    );

    println!(
        "\n[判读] 九宫格里四角明显大于中心（>1.5 倍）→ 畸变残余；\
         倾斜组随角度上升（>1.5 倍）→ PnP/检测对倾斜敏感；都很平 → 只剩随机噪声。"
    );
    Ok(())
}
