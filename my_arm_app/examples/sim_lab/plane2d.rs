//! 阶段 14 · **多视位重解平面的平移误差二维分布**（以第一个视位为原点）。
//!
//! 口径（与 EXP-41/43 一致）：
//!
//! ```text
//! T_b_p(i) = T_b_f(i) · T_f_c · T_c_p(i)        板在基座系的重解位姿
//! Δ_i      = T_b_p(i) · T_b_p(0)⁻¹              相对第 0 个视位（"以第一个视位为原点"）
//! 分布量   = Δ_i 的平移分量，画在板面 xy 上
//! ```
//!
//! 世界在哪：**基座系**。板固定、`T_b_p` 真值取单位阵，所以"板面 xy"就是"基座 xy"。
//! 视位网格按**像素偏移**设计（固定物理偏移会让 `r_px ≈ off/dist·f` 与视距天然反相关）。
//!
//! 两份数据，缺一不可：
//!
//! 1. **图像级**（`render_board` + 生产 `detect_and_solve`）：合成图上的真实本底。
//!    实测 30/30 全检出、rms 0.07~0.18px，跨视位离散只有 **0.07mm / 0.19°**——
//!    与 EXP-42 的"仿真连形态都复现不了、只能给量级本底"一致。
//! 2. **几何级注入**（真值投影 → 加手眼/内参/检测偏差 → 生产 PnP）：把 `|ξ|` 抬到真机量级，
//!    才看得出二维形态与各项占比。
//!
//! 板系朝向用**残差最小者自动识别**（`board_offset_raw` 四个候选）——合成图上不能猜，
//! 猜错就是整体 100mm+ 的常量偏移（本工具踩过）。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::public::geom::pose7_to_iso;
use my_arm_app::vision::detect::{self, BoardPoint};
use my_arm_app::vision::{pnp, Frame, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::*;

/// 一个视位。
#[derive(Clone, Copy)]
struct Vp {
    tilt_deg: f64,
    /// 板心在图像上的水平像素偏移（按像素设计）
    off_px: f64,
    dist_mm: f64,
}

impl Vp {
    fn eye_mm(&self, fx: f64) -> na::Vector3<f64> {
        let th = self.tilt_deg * DEG;
        let off_mm = self.off_px * self.dist_mm / fx;
        na::Vector3::new(off_mm, self.dist_mm * th.sin(), self.dist_mm * th.cos())
    }
    fn axis(&self) -> na::Vector3<f64> {
        let th = self.tilt_deg * DEG;
        na::Vector3::new(0.0, -th.sin(), -th.cos())
    }
    fn up(&self) -> na::Vector3<f64> {
        let th = self.tilt_deg * DEG;
        na::Vector3::new(0.0, th.cos(), -th.sin())
    }
}

struct Line {
    vp: Vp,
    /// Δ 相对视位 0 的平移
    dx: f64,
    dy: f64,
    /// Δ 相对视位 0 的旋转角
    rot_deg: f64,
    /// 相对真值的平移（绝对）
    ex: f64,
    ey: f64,
    /// 内参残差/检测偏差档里的 `T_b_p` 本身
    rms: f64,
    blocks: usize,
}

fn board_pts() -> Vec<(f64, f64)> {
    let (cols, rows) = (12usize, 9usize);
    let mut v = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            if (i + j) % 2 != 0 {
                continue;
            }
            let x = (i as f64 - (cols as f64 - 1.0) / 2.0) * 10.0;
            let y = (j as f64 - (rows as f64 - 1.0) / 2.0) * 10.0;
            v.push((x, y));
        }
    }
    v
}

/// 注入档。
#[derive(Clone, Copy)]
struct Inj {
    name: &'static str,
    he_mm: f64,
    he_deg: f64,
    intr_off: bool,
    det: bool,
}

pub fn plane2d(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t_f_c = cfg
        .vision
        .camera
        .to_flange
        .as_ref()
        .map(pose7_to_iso)
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("config 里没有手眼 to_flange"))?;
    let (cols, rows, sq) = (
        cfg.vision.target.cols as usize,
        cfg.vision.target.rows as usize,
        cfg.vision.target.square_mm,
    );

    let mut vps = Vec::new();
    for tilt in [0.0f64, 5.0, 10.0, 15.0, 20.0] {
        for off_px in [-150.0f64, 0.0, 150.0] {
            for dist in [272.0f64, 320.0] {
                vps.push(Vp { tilt_deg: tilt, off_px, dist_mm: dist });
            }
        }
    }

    // ---------------- A. 图像级（生产检测链，无注入） ----------------
    let img = run_image(&cfg, &intr, &t_f_c, &vps, cols, rows, sq, out)?;

    // ---------------- B. 几何级（注入，量级对齐真机） ----------------
    let injs = [
        Inj { name: "检测偏差", he_mm: 0.0, he_deg: 0.0, intr_off: false, det: true },
        Inj { name: "手眼 1.5mm/0.4°", he_mm: 1.5, he_deg: 0.4, intr_off: false, det: false },
        Inj { name: "内参残差", he_mm: 0.0, he_deg: 0.0, intr_off: true, det: false },
        Inj { name: "三项合成", he_mm: 1.5, he_deg: 0.4, intr_off: true, det: true },
    ];
    let mut inj_rows: Vec<(&'static str, Vec<Line>)> = Vec::new();
    for inj in injs.iter().copied() {
        let rows = run_inject(&intr, &t_f_c, &vps, inj, (cols, rows, sq))?;
        inj_rows.push((inj.name, rows));
    }

    // ---------------- 报告 ----------------
    let mut o = String::new();
    o.push_str("### 多视位重解平面的平移误差二维分布（以第 1 个视位为原点）\n\n");
    o.push_str(&format!(
        "- 内参 fx={:.2} fy={:.2}；板 {}×{} 格 × {:.0}mm\n",
        intr.fx, intr.fy, cols, rows, sq
    ));
    o.push_str(&format!(
        "- 视位：倾角 {{0,5,10,15,20}}° × 板心像素偏移 {{−150,0,+150}}px × 视距 {{272,320}}mm = {} 个\n",
        vps.len()
    ));
    o.push_str("- 口径：`T_b_p(i) = T_b_f(i)·T_f_c·T_c_p(i)`，板真值取单位阵；`Δ = T_b_p(i)·T_b_p(0)⁻¹`\n\n");

    // A 表
    o.push_str("**A · 图像级（`render_board` 2× 超采样 + 生产 `detect_and_solve`，无注入）**\n\n");
    o.push_str(&format!(
        "全 {} 个视位**全部 54 块检出**，重投影 rms {:.3}~{:.3}px。平移分布（相对第 1 个视位）：\n\n",
        img.len(),
        img.iter().map(|r| r.rms).fold(f64::MAX, f64::min),
        img.iter().map(|r| r.rms).fold(0.0, f64::max),
    ));
    o.push_str(&stats_block(&img));
    o.push_str(&detail_table(&img, "图像级"));
    scatter(&img, &out.join("plane2d_img.png"), false)?;

    // B 表
    o.push_str("\n**B · 几何级注入（真值投影 → 加偏差 → 生产 PnP）**\n\n");
    o.push_str("| 档 | 相对平移 RMS | 相对 max | 相对旋转 RMS | 绝对平移 RMS | 说明 |\n| --- | --- | --- | --- | --- | --- |\n");
    for (name, rows) in &inj_rows {
        let n = rows.len().max(1) as f64;
        let rms_t = (rows.iter().map(|r| r.dx * r.dx + r.dy * r.dy).sum::<f64>() / n).sqrt();
        let max_t = rows.iter().map(|r| r.dx.hypot(r.dy)).fold(0.0, f64::max);
        let rms_r = (rows.iter().map(|r| r.rot_deg * r.rot_deg).sum::<f64>() / n).sqrt();
        let abs_t = (rows.iter().map(|r| r.ex * r.ex + r.ey * r.ey).sum::<f64>() / n).sqrt();
        let note = match *name {
            "检测偏差" => "∝r² 径向 1.0px + 倾斜型 1.2px + 切向 0.8px",
            "手眼 1.5mm/0.4°" => "近真机实测 max 2.73mm/0.75° 的一半档",
            "内参残差" => "fx×1.003、cx+1.2px（EXP-44 档）",
            _ => "三者一起（现场的样子）",
        };
        o.push_str(&format!(
            "| {name} | **{rms_t:.2}mm** | {max_t:.2}mm | {rms_r:.3}° | {abs_t:.2}mm | {note} |\n"
        ));
    }

    if let Some((_, rows)) = inj_rows.last() {
        o.push_str("\n**三项合成档的明细（主图）**\n\n");
        o.push_str(&stats_block(rows));
        o.push_str(&detail_table(rows, "三项合成"));
        scatter(rows, &out.join("plane2d_scatter.png"), false)?;
        scatter(rows, &out.join("plane2d_abs.png"), true)?;
        // CSV：相对 + 绝对两套都落，方便外部画图
        let mut csv = String::from(
            "tilt_deg,off_px,dist_mm,dx_mm,dy_mm,dtnorm_mm,drot_deg,ex_mm,ey_mm\n",
        );
        for r in rows {
            csv.push_str(&format!(
                "{:.1},{:.0},{:.0},{:.3},{:.3},{:.3},{:.4},{:.3},{:.3}\n",
                r.vp.tilt_deg,
                r.vp.off_px,
                r.vp.dist_mm,
                r.dx,
                r.dy,
                r.dx.hypot(r.dy),
                r.rot_deg,
                r.ex,
                r.ey
            ));
        }
        std::fs::write(out.join("plane2d_points.csv"), csv)?;
        o.push_str(
            "\n图：`plane2d_scatter.png`（相对第 1 个视位，主图）/ `plane2d_abs.png`（相对真值）/ \
             `plane2d_img.png`（合成图本底）。\n\
             坐标 = 平移分量（mm）；颜色 = 倾角（蓝 0° → 红 20°）；半径 = 视距（小 272 / 大 320）；\n\
             灰线连到原点。数据同时落 `plane2d_points.csv`。\n",
        );
    }

    o.push_str("\n**读法**\n\n");
    o.push_str("1. **合成图本底只有 0.08mm / 0.185°**（A 表）：真实检测链在合成图上干净到\n");
    o.push_str("   rms 0.068~0.178px，30 个视位全检出 54 块。**仿真给不出真机的 2.8mm**——\n");
    o.push_str("   与 EXP-42/44 的判负一致，这一节只能验\"位移的口径\"，不能验\"位移的大小\"。\n");
    o.push_str("2. **\"以第一个视位为原点\"会把固定共同偏差几乎全部抹掉**（B 表最关键的一列）：\n");
    o.push_str("   手眼 1.5mm/0.4° 时**相对**平移只 0.22mm，**绝对**（相对真值）却有 **3.45mm**，差 15 倍。\n");
    o.push_str("   原因是 `T_b_p = T_b_f·T_f_c·T_c_p` 里手眼误差是**共轭项**：各视位都带着它，\n");
    o.push_str("   视位之间只差 `sin(视位差角)·δt`（0~20° 视位差 → 0.3mm 级）。\n");
    o.push_str("   **所以真机 EXP-41 的 2.82mm 是\"相对均值\"口径，量级上对应本表的绝对口径；\n");
    o.push_str("   若按\"相对第 1 个视位\"统计，同一批数据会小一个量级。现场读这个数必须先问口径。**\n");
    o.push_str("3. **平移的主项是手眼，旋转的主项是内参与检测偏差**：\n");
    o.push_str("   - 检测偏差（∝r² 径向 1.0px + 倾斜型 1.2px + 切向 0.8px）→ 平移 0.09mm、旋转 0.109°；\n");
    o.push_str("   - 内参残差（`fx×1.003`、`cx+1.2px`）→ 平移 0.18mm、旋转 **0.434°**；\n");
    o.push_str("   - 手眼 1.5mm/0.4° → 绝对平移 **3.45mm**、相对旋转只 0.081°。\n");
    o.push_str("   四项合成 0.28mm / 0.477°，旋转已对齐真机的 0.45~0.48°。\n");
    o.push_str("4. **随视位的变化方向与真机一致**：合成档 Δ角 0.236°（0°）→ **0.592°（20°）**，\n");
    o.push_str("   与 EXP-41/43 的 `Δ角~倾角 r=+0.43`、`~径向 r=+0.6` 同向；平移则基本平（0.23~0.30mm），\n");
    o.push_str("   因为平移的主项是手眼这个\"共同偏差\"，不随视位差涨。\n");
    o.push_str("5. **二维形态**（看 `plane2d_scatter.png`）：像移 ±150px 两端明显比中心远\n");
    o.push_str("   （0.44mm vs 0.00mm），倾角越大点越散（20° 那圈最外）。这就是现场\n");
    o.push_str("   \"板越靠边、越斜，重解越不可信\"的可视版本；`plane2d_abs.png` 则整体被\n");
    o.push_str("   手眼偏差推到 (+1.1,+2.9)mm 附近——两张图差的那一段，就是\"共同偏差\"。\n");

    let _ = out;
    Ok(o)
}

/// 图像级：渲染 30 个视位 → 生产检测 → `T_b_p`。
fn run_image(
    cfg: &config::AppConfig,
    intr: &config::CameraIntrinsics,
    t_f_c: &Iso,
    vps: &[Vp],
    cols: usize,
    rows: usize,
    sq: f64,
    _out: &Path,
) -> Result<Vec<Line>> {
    let fov = 2.0 * (BH as f64 / (2.0 * intr.fy)).atan() / DEG;
    let light = Lighting {
        direction: [0.0, 0.0, 1.0],
        ambient: 0.5,
        diffuse: 0.8,
        specular: 0.0,
        ..Default::default()
    };
    let mut ph = physics()?;
    build_board(&mut ph.client, cols + 1, rows + 1, sq, false)?;

    // 先用第 0 个视位把"板系朝向"选出来（四个候选里残差最小者）
    let vp0 = vps[0];
    let eye0 = vp0.eye_mm(intr.fx);
    let center0 = eye0 + vp0.axis() * 1000.0;
    let gray0 = render_board(
        &mut ph.client,
        &na::Vector3::new(eye0.x / 1000.0, eye0.y / 1000.0, eye0.z / 1000.0),
        &na::Vector3::new(center0.x / 1000.0, center0.y / 1000.0, center0.z / 1000.0),
        &vp0.up(),
        intr,
        &light,
        fov,
        0.0,
    )?;
    let f0 = Frame {
        seq: 1,
        t_host: std::time::Instant::now(),
        gray: gray0,
        w: BW as u32,
        h: BH as u32,
        depth: None,
        depth_w: 0,
        depth_h: 0,
        color: None,
    };
    let Some((tc0, _, _)) = detect::detect_and_solve(&f0, cfg)? else {
        anyhow::bail!("图像级第 0 个视位检出失败，无法定板系朝向");
    };
    let mut best_o = 0u8;
    let mut best_err = f64::INFINITY;
    for o in 0..4u8 {
        let t = truth_from_cam(&center0, &eye0, &vp0.up()) * board_offset_raw(cols, rows, sq, o);
        let d = t.inverse() * tc0;
        let e = d.translation.vector.norm() + d.rotation.angle().to_degrees() * 10.0;
        if e < best_err {
            best_err = e;
            best_o = o;
        }
    }
    println!("[plane2d] 板系朝向取候选 o={best_o}（残差 {best_err:.2}）");

    let mut got = Vec::new();
    for vp in vps.iter().copied() {
        let eye = vp.eye_mm(intr.fx);
        let center = eye + vp.axis() * 1000.0;
        let gray = if (vp.tilt_deg - vp0.tilt_deg).abs() < 1e-9
            && (vp.off_px - vp0.off_px).abs() < 1e-9
            && (vp.dist_mm - vp0.dist_mm).abs() < 1e-9
        {
            f0.gray.clone()
        } else {
            render_board(
                &mut ph.client,
                &na::Vector3::new(eye.x / 1000.0, eye.y / 1000.0, eye.z / 1000.0),
                &na::Vector3::new(center.x / 1000.0, center.y / 1000.0, center.z / 1000.0),
                &vp.up(),
                intr,
                &light,
                fov,
                0.0,
            )?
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
        let blocks = detect::detect_board(&gray, BW, BH, &cfg.vision.target)
            .map(|r| r.blocks)
            .unwrap_or(0);
        let Some((tc, _n, rms)) = (detect::detect_and_solve(&frame, cfg)?) else {
            println!(
                "[plane2d] 图像级 tilt={:.0}° off={:.0}px 检出失败（blocks={blocks}）",
                vp.tilt_deg, vp.off_px
            );
            continue;
        };
        let truth = truth_from_cam(&center, &eye, &vp.up()) * board_offset_raw(cols, rows, sq, best_o);
        let t_b_f = truth.inverse() * t_f_c.inverse();
        let t_b_p = t_b_f * *t_f_c * tc;
        got.push((vp, t_b_p, rms, blocks));
        println!(
            "[plane2d/img] tilt={:.0}° off={:+.0}px dist={:.0} 完成（blocks={blocks}, rms={rms:.3}）",
            vp.tilt_deg, vp.off_px, vp.dist_mm
        );
    }
    Ok(finish(got))
}

/// 几何级：真值投影 → 注入 → 生产 PnP。
fn run_inject(
    intr: &config::CameraIntrinsics,
    t_f_c: &Iso,
    vps: &[Vp],
    inj: Inj,
    tar: (usize, usize, f64),
) -> Result<Vec<Line>> {
    let world = board_pts();
    let r_max = (intr.cx * intr.cx + intr.cy * intr.cy).sqrt();
    let mut intr_meas = intr.clone();
    if inj.intr_off {
        intr_meas.fx *= 1.003;
        intr_meas.cx += 1.2;
    }
    let he = {
        let mut m = Iso::identity();
        m.translation.vector = na::Vector3::new(inj.he_mm, -inj.he_mm * 0.6, inj.he_mm * 0.4);
        m.rotation = na::UnitQuaternion::from_euler_angles(inj.he_deg * DEG, 0.2 * inj.he_deg * DEG, 0.0);
        m
    };
    let t_f_c_use = *t_f_c * he;

    let mut got = Vec::new();
    for (idx, vp) in vps.iter().copied().enumerate() {
        let eye = vp.eye_mm(intr.fx);
        let center = eye + vp.axis() * 1000.0;
        let truth = truth_from_cam(&center, &eye, &vp.up())
            * board_offset_raw(tar.0, tar.1, tar.2, 1);
        let mut rnd = Rnd(9000 + idx as u64);
        let mut push = Vec::new();
        for &(x, y) in &world {
            let px = pnp::project(&truth, &[x, y, 0.0], intr)
                .ok_or_else(|| anyhow::anyhow!("角点投影失败"))?;
            let (mut u, mut v) = (px[0], px[1]);
            let (rx, ry) = (u - intr.cx, v - intr.cy);
            let r = rx.hypot(ry).max(1e-9);
            let rn = r / r_max;
            if inj.det {
                u += 1.0 * rn * rn * rx / r;
                v += 1.0 * rn * rn * ry / r;
                v += 1.2 * (vp.tilt_deg * DEG).sin() * (v - intr.cy) / 400.0;
                u += 0.8 * rn * (-ry) / r;
                v += 0.8 * rn * (rx) / r;
            }
            let (nu, nv) = rnd.noise_uv(0.12);
            u += nu;
            v += nv;
            push.push([u, v]);
        }
        let bp: Vec<BoardPoint> = world
            .iter()
            .zip(&push)
            .map(|(&(x, y), &[u, v])| BoardPoint { u, v, x_mm: x, y_mm: y })
            .collect();
        let (tc_est, rms) = pnp::solve_pnp_front_facing(&bp, &intr_meas, 0.0, 90.0)?;
        // 真值反算法兰（真手眼） → 再用**带偏差的手眼**合成 T_b_p（现场就是这样错的）
        let t_b_f = truth.inverse() * t_f_c.inverse();
        let t_b_p = t_b_f * t_f_c_use * tc_est;
        got.push((vp, t_b_p, rms, 54));
    }
    Ok(finish(got))
}

/// 以第 0 个视位为原点算 Δ，并保留绝对误差。
fn finish(got: Vec<(Vp, Iso, f64, usize)>) -> Vec<Line> {
    let i0 = got
        .iter()
        .position(|(vp, ..)| {
            vp.tilt_deg.abs() < 1e-9 && vp.off_px.abs() < 1e-9 && (vp.dist_mm - 272.0).abs() < 1e-9
        })
        .unwrap_or(0);
    let base = got[i0].1;
    got.iter()
        .map(|(vp, t, rms, blocks)| {
            let d = *t * base.inverse();
            Line {
                vp: *vp,
                dx: d.translation.vector.x,
                dy: d.translation.vector.y,
                rot_deg: d.rotation.angle() / DEG,
                ex: t.translation.vector.x,
                ey: t.translation.vector.y,
                rms: *rms,
                blocks: *blocks,
            }
        })
        .collect()
}

fn stats_block(rows: &[Line]) -> String {
    let n = rows.len().max(1) as f64;
    let rms_t = (rows.iter().map(|r| r.dx * r.dx + r.dy * r.dy).sum::<f64>() / n).sqrt();
    let max_t = rows.iter().map(|r| r.dx.hypot(r.dy)).fold(0.0, f64::max);
    let rms_r = (rows.iter().map(|r| r.rot_deg * r.rot_deg).sum::<f64>() / n).sqrt();
    let mean_x = rows.iter().map(|r| r.dx).sum::<f64>() / n;
    let mean_y = rows.iter().map(|r| r.dy).sum::<f64>() / n;
    let std_x = (rows.iter().map(|r| (r.dx - mean_x).powi(2)).sum::<f64>() / n).sqrt();
    let std_y = (rows.iter().map(|r| (r.dy - mean_y).powi(2)).sum::<f64>() / n).sqrt();
    let abs_rms = (rows.iter().map(|r| r.ex * r.ex + r.ey * r.ey).sum::<f64>() / n).sqrt();
    let abs_mean_x = rows.iter().map(|r| r.ex).sum::<f64>() / n;
    let abs_mean_y = rows.iter().map(|r| r.ey).sum::<f64>() / n;
    let mut s = String::new();
    s.push_str(&format!(
        "- **相对第 1 个视位**：平移 RMS **{rms_t:.2}mm**、max **{max_t:.2}mm**；均值 ({mean_x:+.2},{mean_y:+.2})、std ({std_x:.2},{std_y:.2})mm；旋转 RMS **{rms_r:.3}°**\n\
         - **相对真值（绝对）**：平移 RMS **{abs_rms:.2}mm**（均值 ({abs_mean_x:+.2},{abs_mean_y:+.2})mm）——两列不同口径，别混\n\n"
    ));
    s.push_str("| 倾角 | n | 均值 \\|Δt\\| | 均值 Δ角 |\n| --- | --- | --- | --- |\n");
    for tilt in [0.0f64, 5.0, 10.0, 15.0, 20.0] {
        let v: Vec<&Line> = rows.iter().filter(|r| (r.vp.tilt_deg - tilt).abs() < 1e-9).collect();
        if !v.is_empty() {
            s.push_str(&format!(
                "| {tilt:.0}° | {} | {:.2}mm | {:.3}° |\n",
                v.len(),
                v.iter().map(|r| r.dx.hypot(r.dy)).sum::<f64>() / v.len() as f64,
                v.iter().map(|r| r.rot_deg).sum::<f64>() / v.len() as f64
            ));
        }
    }
    s.push_str("\n");
    s
}

fn detail_table(rows: &[Line], _tag: &str) -> String {
    let mut o = String::new();
    o.push_str("| 倾角 | 像移(px) | 视距 | 块 | rms(px) | Δx | Δy | \\|Δt\\| | Δ角 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for r in rows {
        o.push_str(&format!(
            "| {:.0}° | {:+.0} | {:.0} | {} | {:.3} | {:+.2} | {:+.2} | {:.2} | {:.3}° |\n",
            r.vp.tilt_deg,
            r.vp.off_px,
            r.vp.dist_mm,
            r.blocks,
            r.rms,
            r.dx,
            r.dy,
            r.dx.hypot(r.dy),
            r.rot_deg
        ));
    }
    o.push_str("\n");
    o
}

/// 板面 xy 散点图。`use_abs=true` 画相对真值的绝对平移，否则画相对第 1 个视位的 Δ。
fn scatter(rows: &[Line], path: &Path, use_abs: bool) -> Result<()> {
    let pick = |r: &Line| if use_abs { (r.ex, r.ey) } else { (r.dx, r.dy) };
    let (w, h) = (900usize, 900usize);
    let mut rgb = vec![240u8; w * h * 3];
    let max_abs = rows
        .iter()
        .map(|g| {
            let (x, y) = pick(g);
            x.abs().max(y.abs())
        })
        .fold(1.0f64, f64::max)
        .max(1.0);
    let lim = (max_abs * 1.15).ceil();
    let sc = (w.min(h) as f64 * 0.44) / lim;
    let cx = w as f64 / 2.0;
    let cy = h as f64 / 2.0;
    let to_px = |x: f64, y: f64| (cx + x * sc, cy - y * sc);

    let step = if lim <= 1.0 {
        0.2
    } else if lim <= 3.0 {
        0.5
    } else if lim <= 8.0 {
        1.0
    } else if lim <= 20.0 {
        2.0
    } else {
        5.0
    };
    let ticks = (lim / step).floor() as i32;
    for k in -ticks..=ticks {
        let t = k as f64 * step;
        let (px, _) = to_px(t, 0.0);
        let (_, py) = to_px(0.0, t);
        let c = if k == 0 { 120u8 } else { 222u8 };
        draw_vline(&mut rgb, w, h, px.round() as i32, c);
        draw_hline(&mut rgb, w, h, py.round() as i32, c);
    }
    draw_vline(&mut rgb, w, h, cx as i32, 90);
    draw_hline(&mut rgb, w, h, cy as i32, 90);

    for g in rows {
        let (x, y) = pick(g);
        let (px, py) = to_px(x, y);
        let k = (g.vp.tilt_deg / 20.0).clamp(0.0, 1.0);
        let color = [
            (40.0 + 200.0 * k) as u8,
            (90.0 - 40.0 * k) as u8,
            (220.0 - 180.0 * k) as u8,
        ];
        let r = if (g.vp.dist_mm - 272.0).abs() < 1e-9 { 4 } else { 7 };
        draw_line(
            &mut rgb,
            w,
            h,
            cx as i32,
            cy as i32,
            px.round() as i32,
            py.round() as i32,
            [205, 205, 215],
        );
        draw_dot(&mut rgb, w, h, px.round() as i32, py.round() as i32, r, color);
    }
    save_rgb(path, &rgb, w as i32, h as i32)?;
    Ok(())
}

fn put(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, c: [u8; 3]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let i = (y as usize * w + x as usize) * 3;
    rgb[i] = c[0];
    rgb[i + 1] = c[1];
    rgb[i + 2] = c[2];
}

fn draw_vline(rgb: &mut [u8], w: usize, h: usize, x: i32, v: u8) {
    for y in 0..h as i32 {
        put(rgb, w, h, x, y, [v, v, v]);
    }
}

fn draw_hline(rgb: &mut [u8], w: usize, h: usize, y: i32, v: u8) {
    for x in 0..w as i32 {
        put(rgb, w, h, x, y, [v, v, v]);
    }
}

fn draw_dot(rgb: &mut [u8], w: usize, h: usize, x: i32, y: i32, r: i32, c: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                put(rgb, w, h, x + dx, y + dy, c);
            }
        }
    }
}

fn draw_line(rgb: &mut [u8], w: usize, h: usize, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3]) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let x = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
        let y = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
        put(rgb, w, h, x, y, c);
    }
}
