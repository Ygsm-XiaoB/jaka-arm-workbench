//! 离线 **STL 配准 + 绝对误差**：把 `3.2` 深度建面产出的点云 ICP 到工件 STL，
//! 量出"绝对精度"并出图。
//!
//! # 为什么单列一个工具
//!
//! `_depth_offline_check` 量的是**内残差**（点到拟合面），它回答"这张面自己贴不贴数据"；
//! 而加工要的是**绝对精度**（点到真实工件），两者差一个整体位姿。报告里那两个数差 1.5 倍
//! （内残差 1.54mm / 相对 STL 2.35mm）就是差在这个位姿上——**内残差好得再多，
//! 也不能拿去代表工件的真实形状误差**。
//!
//! # 为什么用点到**三角形**距离而不是点到采样点
//!
//! 工件上表面约 4×10⁴ mm²。均匀采 5 万个点，间距仍有 0.9mm 量级，点到最近采样点的
//! 距离会平白多出 ~0.45mm 的量化误差——这个量级已经和被测量的本体（1~2mm）同阶。
//! 312 个三角形、几千个点，逐点求到三角形最近距离只要几十毫秒，直接算准的。
//!
//! # 配准流程
//!
//! 1. **只保留上表面三角形**（`n.z > 0.5`）：STL 含 4 条腿，腿的法向是水平的；
//!    深度点云只覆盖工作面，拿腿去匹配会把整片拉偏；
//! 2. **粗配准**：两边各做 PCA 取主轴，枚举 24 种"轴置换 × 符号"（`det = +1`），
//!    质心对齐后逐个算 RMS，取最小。马鞍面有 4 重对称，不做枚举会锁到镜像解；
//! 3. **ICP**：点到点 Kabsch，最近点取**三角形上的精确最近点**（不是顶点），30 轮。
//!
//! # 用法
//!
//! ```text
//! _stl_icp_check.exe <数据组目录> --stl <STL> [--frames N] [--out <目录>]
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use nalgebra as na;
use plotters::coord::types::RangedCoordf64;
use plotters::prelude::*;

use my_arm_app::config::{AppConfig, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::surface_scan::{
    depth_cloud_from_frames, from_points, nurbs_residuals, stl_vertices,
};
use my_arm_app::vision::{Frame, Iso};

fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}

const HELP: &str = "\
STL 配准与绝对误差：把 3.2 建面的点云 ICP 到工件 STL，量绝对精度并出图。

用法：
  _stl_icp_check.exe <数据组目录> --stl <STL 文件> [选项]

选项：
  --stl <路径>        工件 STL（必填，二进制/ASCII 都可）
  --frames N          取 frame_000..N-1（默认 40 = 全部）
  --intr <meta.json>  读内参的 JSON（默认 <目录>/meta.json）
  --out <目录>
                      图像输出目录（默认 <目录>/_stl_check）
  --curv K            NURBS 曲率惩罚系数（默认 0=关；相对正规方程对角均值）
  --curv-cap K        曲率自适应倍率上限（默认取配置 1.5；1.0 = 噪声大时不加强）
  -h, --help          本帮助
";

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.contains(&"-h".to_string()) || args.contains(&"--help".to_string()) {
        println!("{HELP}");
        return Ok(());
    }
    let mut dir: Option<PathBuf> = None;
    let mut stl: Option<PathBuf> = None;
    let mut frames = 40usize;
    let mut intr: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut curv: Option<f64> = None;
    let mut curv_cap: Option<f64> = None;
    let mut shrink: Option<f64> = None;
    let mut export: Option<PathBuf> = None;
    let mut plane_ref = false;
    let mut tik0: Option<f64> = None;
    let mut ctrl: Option<f64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stl" => {
                i += 1;
                stl = Some(PathBuf::from(args.get(i).context("--stl 后要跟路径")?));
            }
            "--curv" => {
                i += 1;
                curv = Some(args.get(i).context("--curv 后要跟数字")?.parse()?);
            }
            "--curv-cap" => {
                i += 1;
                curv_cap = Some(args.get(i).context("--curv-cap 后要跟数字")?.parse()?);
            }
            "--shrink" => {
                i += 1;
                shrink = Some(args.get(i).context("--shrink 后要跟数字")?.parse()?);
            }
            "--export" => {
                i += 1;
                export = Some(PathBuf::from(args.get(i).context("--export 后要跟路径")?));
            }
            "--frames" => {
                i += 1;
                frames = args.get(i).context("--frames 后要跟数字")?.parse()?;
            }
            "--intr" => {
                i += 1;
                intr = Some(PathBuf::from(args.get(i).context("--intr 后要跟路径")?));
            }
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(args.get(i).context("--out 后要跟路径")?));
            }
            "--plane-ref" => plane_ref = true,
            "--tik0" => {
                i += 1;
                tik0 = Some(args.get(i).context("--tik0 后要跟数字")?.parse()?);
            }
            "--ctrl" => {
                i += 1;
                ctrl = Some(args.get(i).context("--ctrl 后要跟数字")?.parse()?);
            }
            s if s.starts_with("--") => anyhow::bail!("未知选项：{s}"),            s => {
                ensure!(dir.is_none(), "只接受一个数据组目录（已给 {}）", dir.unwrap().display());
                dir = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let dir = dir.context("缺少数据组目录")?;
    ensure!(dir.is_dir(), "不是目录：{}", dir.display());
    // 平面工件（纸盒/白板）没有 STL：用"点云最佳拟合平面"当参考面。
    // 平面工件的理想形状已知（就是平面），所以"曲面到该平面的偏差"就是绝对精度，
    // 不需要 STL 也不需要 ICP。
    if plane_ref {
            return run_plane(
                &dir, frames, intr, out, curv, curv_cap, shrink, tik0, ctrl, export.as_deref(),
            );
    }
    let stl = stl.context("缺少 --stl：这个工具的核心就是跟 STL 比")?;
    let out_dir = out.unwrap_or_else(|| dir.join("_stl_check"));

    // ---- 1) 点云：与现场同一份生产链路 ----
    let mut cfg = AppConfig::default();
    if let Some(c) = curv_cap {
        cfg.vision.camera.depth.curv_factor_cap = c.clamp(0.15, 1.5);
    }
    cfg.vision.calib_done = true;
    let intr_path = intr.unwrap_or_else(|| dir.join("meta.json"));
    let (k, kdesc) = load_intrinsics(&intr_path)?;
    cfg.vision.camera.intrinsics = Some(k);
    cfg.vision.camera.to_flange = Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    let diag = dir.join("_stl_check_diag");
    std::fs::create_dir_all(&diag)?;
    cfg.paths.vision_calib_dir = diag.to_string_lossy().to_string();
    if let Some(s) = shrink {
        cfg.vision.camera.depth.domain_shrink_frac = s;
        println!("[配准] 域收缩：**手工覆盖为 {:.1}%**", s * 100.0);
    } else {
        println!(
            "[配准] 域收缩：{:.1}%（来自 `config.json`）",
            cfg.vision.camera.depth.domain_shrink_frac * 100.0
        );
    }
    println!("[配准] 内参：{kdesc}");

    let n_avail = list_frames(&dir)?;
    ensure!(n_avail > 0, "{} 里没有 frame_*.bin", dir.display());
    let n = frames.min(n_avail);
    let mut loaded: Vec<Frame> = Vec::with_capacity(n);
    for j in 0..n {
        loaded.push(load_frame(&dir, j)?);
    }
    println!("[配准] 读到 {n} 帧（目录里共 {n_avail} 帧）");

    let t_b_ci = Iso::identity();
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut cursor = 0usize;
    let scan = depth_cloud_from_frames(
        &cfg,
        t_b_ci,
        t_b_p,
        None,
        || {
            let f = loaded.get(cursor).cloned();
            if f.is_some() {
                cursor += 1;
            }
            f
        },
        || {},
    )?;
    let pts_all = scan.points;
    ensure!(pts_all.len() >= 32, "点云只有 {} 点，没法配准", pts_all.len());
    // 拟合阶段用的曲率自适应上限，按本次配置设一次（与 `--curv` 覆盖同一进程级开关）
    my_arm_app::vision::surface_scan::set_nurbs_curv_factor_cap(
        cfg.vision.camera.depth.curv_factor_cap,
    );
    if let Some(k) = curv {
        my_arm_app::vision::surface_scan::set_nurbs_curv_lambda(k);
        println!("[配准] 曲率惩罚系数：**手工覆盖为 {k}**");
    } else {
        println!(
            "[配准] 曲率惩罚系数：{:.1}（来自 `config.json` 的 `nurbs_curv_k`）",
            cfg.vision.camera.depth.nurbs_curv_k
        );
    }
    apply_knobs(tik0, ctrl);
    let surface = from_points(&pts_all, t_b_p, "stl_check", "offline", "depth")?;
    // 配准只用**干净点**：原始反投影点里混着反光飞点（离线这批占 40%~50%），
    // 拿它们一起估姿态等于让坏点决定位姿——实测主体误差会从 1.7mm 抬到 4.8mm。
    // 剔除依据用刚拟合出的 NURBS 面（正则化 + 局部支撑，对坏点鲁棒）。
    let res = nurbs_residuals(&surface, &pts_all, t_b_p);
    let pts: Vec<na::Vector3<f64>> = match &res {
        Some(r) => {
            let keep: Vec<na::Vector3<f64>> = pts_all
                .iter()
                .zip(r)
                .filter(|(_, e)| e.abs() <= 3.0)
                .map(|(p, _)| *p)
                .collect();
            if keep.len() >= 32 {
                println!(
                    "[配准] 配准点云：{} → {} 点（按 |e|≤3mm 剔除，与 `from_points` 同口径）",
                    pts_all.len(),
                    keep.len()
                );
                keep
            } else {
                println!("[配准] 干净点只剩 {} 个，改用全量点配准", keep.len());
                pts_all.clone()
            }
        }
        None => pts_all.clone(),
    };

    // ---- 2) STL ----
    let (tris, upper) = load_tris(&stl)?;
    let (mut lo, mut hi) = (na::Vector3::repeat(f64::INFINITY), na::Vector3::repeat(f64::NEG_INFINITY));
    for t in &tris {
        for v in [t.a, t.b, t.c] {
            lo = lo.inf(&v);
            hi = hi.sup(&v);
        }
    }
    println!(
        "[配准] STL：{} 个三角形（上表面 {} 个），bbox x[{:.1},{:.1}] y[{:.1},{:.1}] z[{:.1},{:.1}] mm",
        tris.len(),
        upper.len(),
        lo.x * 1000.0,
        hi.x * 1000.0,
        lo.y * 1000.0,
        hi.y * 1000.0,
        lo.z * 1000.0,
        hi.z * 1000.0
    );
    ensure!(upper.len() >= 8, "STL 里没有可用的上表面三角形（法向 z>0.5 只有 {} 个）", upper.len());

    // ---- 3) 配准 ----
    // STL 采样成点云给 ICP 用（切向约束强，见 `sample_mesh` 的说明）
    let cloud = sample_mesh(&tris, &upper, 4);
    println!("[配准] STL 采样 {} 点（上表面每面 4 点）", cloud.len());
    let t0 = std::time::Instant::now();
    let (iso, coarse_rms) = coarse_align(&pts, &cloud, &tris, &upper);
    println!(
        "[配准] 粗配准（24 种枚举 + 面法向扫角，各取前 6 名精修）：rms {coarse_rms:.3}mm，用时 {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    let t1 = std::time::Instant::now();
    let (iso, icp_rms, iters) = icp(&pts, &cloud, iso, 50);
    println!(
        "[配准] ICP（点到采样点云）：{iters} 轮收敛，rms {icp_rms:.3}mm，用时 {:.2}s",
        t1.elapsed().as_secs_f64()
    );
    // 姿态与尺度诊断：配准对不对，看两件事——转了多少度、两边的 bbox 尺寸是否一致
    let ang = iso.rotation.angle().to_degrees();
    let tr = iso.translation.vector * 1000.0;
    let mut lo_p = na::Vector3::repeat(f64::INFINITY);
    let mut hi_p = na::Vector3::repeat(f64::NEG_INFINITY);
    for p in &pts {
        let m = iso.transform_point(&na::Point3::from(*p)).coords * 1000.0;
        lo_p = lo_p.inf(&m);
        hi_p = hi_p.sup(&m);
    }
    let mut lo_s = na::Vector3::repeat(f64::INFINITY);
    let mut hi_s = na::Vector3::repeat(f64::NEG_INFINITY);
    for &i in &upper {
        for v in [tris[i].a, tris[i].b, tris[i].c] {
            let m = v * 1000.0;
            lo_s = lo_s.inf(&m);
            hi_s = hi_s.sup(&m);
        }
    }
    let dp = hi_p - lo_p;
    let ds_ = hi_s - lo_s;
    // 点云自身"面形起伏"与 STL 的比值：比值明显 >1 说明点云的起伏被别的东西撑大了
    // （相机倾斜、深度弯曲、边缘飞点），配准吸收不掉——它只做刚体变换。
    println!(
        "[配准] 姿态：转角 {ang:.2}°、平移 ({:.1},{:.1},{:.1})mm",
        tr.x, tr.y, tr.z
    );
    println!(
        "[配准] 尺度核对（配准后点云 vs STL 上表面 bbox 尺寸，mm）：\n  \
         点云  {:6.1} × {:6.1} × {:6.1}\n  STL   {:6.1} × {:6.1} × {:6.1}\n  比值  {:6.3} × {:6.3} × {:6.3}",
        dp.x, dp.y, dp.z,
        ds_.x, ds_.y, ds_.z,
        dp.x / ds_.x.max(1e-9), dp.y / ds_.y.max(1e-9), dp.z / ds_.z.max(1e-9)
    );
    if dp.z / ds_.z.max(1e-9) > 1.3 {
        println!(
            "  ⚠ 点云的起伏是 STL 的 {:.2} 倍：配准是刚体变换，**吸收不掉**多出来的这部分。\n    \
             来源只可能是相机倾斜（线性项，本可被配准转正）与深度弯曲/飞点（非线性，转不掉）；\n    \
             两者混在一起时，ICP 会在\"把面转正\"和\"把噪声摊开\"之间折中，最终 rms 落在一个中间值。",
            dp.z / ds_.z.max(1e-9)
        );
    }
    // **多出来的起伏是"倾斜"还是"曲率"**：配准后拟合一个平面，看法向与 z 的夹角。
    // 倾斜是刚体可消除的（配准已经做了），夹角仍大说明配准没转正；
    // 夹角≈0 而 z 跨度仍大，就只能是**曲率不符**——工件实际形状/深度标定与 STL 不一致，
    // 这一类刚体变换永远吸收不掉，也不是任何正则化能修的。
    {
        let (c, ax) = pca(&pts.iter().map(|p| iso.transform_point(&na::Point3::from(*p)).coords).collect::<Vec<_>>());
        let _ = c;
        let tilt = ax[2].z.abs().clamp(0.0, 1.0).acos().to_degrees();
        println!(
            "[配准] 配准后点云的面法向与 STL 的 z 轴夹角：**{tilt:.2}°**\
             （配准已把整体倾斜转掉，这个角应接近 0）"
        );
        if tilt > 1.0 {
            println!("  ⚠ 还有 {tilt:.1}° 倾斜没转正：配准卡在局部极小，绝对误差里有位姿成分");
        } else {
            println!(
                "  → 倾斜已转正，z 跨度仍偏大 ⇒ **曲率不符**（工件实际形状或深度标定与 STL 不一致），\n    \
                 这不是拟合/剔除/正则能解决的，属于数据与模型之间的差。"
            );
        }
    }
    // **控制网有多粗糙**：二阶差分的分位数。用户关心的"被坏点拉出尖峰的控制点"，
    // 如果 max 远大于 p95，说明确实存在个别离群控制点；如果 max ≈ p95，说明控制网本身
    // 是平坦的、没有可剔的对象，那"剔除高曲率控制点"就没有作用面。
    if let Some(p) = surface.patches.first() {
        if let Some(nb) = &p.nurbs {
            let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
            let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
            if nu >= 3 && nv >= 3 && nb.ctrl.len() == nu * nv {
                let z: Vec<f64> = nb.ctrl.iter().map(|c| c[2]).collect();
                let mut d2: Vec<f64> = Vec::new();
                for j in 0..nv {
                    for i in 0..nu {
                        let m = j * nu + i;
                        if i >= 1 && i + 1 < nu {
                            d2.push((z[j * nu + i - 1] - 2.0 * z[m] + z[j * nu + i + 1]).abs() * 1000.0);
                        }
                        if j >= 1 && j + 1 < nv {
                            d2.push((z[(j - 1) * nu + i] - 2.0 * z[m] + z[(j + 1) * nu + i]).abs() * 1000.0);
                        }
                    }
                }
                d2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let q = |f: f64| d2[((d2.len() - 1) as f64 * f).round() as usize];
                println!(
                    "[配准] 控制网 {nu}×{nv}，二阶差分（mm）p50 {:.3} / p95 {:.3} / max {:.3}\
                     （max/p95 = {:.2}）",
                    q(0.50),
                    q(0.95),
                    d2[d2.len() - 1],
                    d2[d2.len() - 1] / q(0.95).max(1e-6)
                );
            }
        }
    }

    // ---- 3.5) **在拟合曲面上**均匀采样，量"曲面本身"的绝对精度 ----
    //
    // 为什么必须单独做这一步：前面所有误差都是在**数据点处**评估的。NURBS 用 11×10 个
    // 控制点去拟合不到三千个点，如果控制网比数据能支撑的更密，曲面会在数据点之间摆动——
    // 而数据点上的残差**完全看不出来**（每个点由 16 个控制点加权，摆动互相抵消）。
    // 实测控制网二阶差分 p50 有 11.3mm（理想马鞍面在该间距下只有约 1.5mm），
    // 说明确实在抖；不采样就看不出这份代价落到了绝对精度上。
    let surf_err = {
        let Some(p) = surface.patches.first() else {
            return Ok(());
        };
        let Some(nb) = &p.nurbs else {
            println!("[配准] 面不是 NURBS 形式，跳过曲面采样评估");
            return Ok(());
        };
        let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
        let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
        if nu < 4 || nv < 4 || nb.ctrl.len() != nu * nv {
            println!("[配准] 控制网尺寸不一致，跳过曲面采样评估");
            return Ok(());
        }
        let (u0, u1, v0, v1) = (p.domain[0], p.domain[1], p.domain[2], p.domain[3]);
        let frame = na::Isometry3::from_parts(
            na::Translation3::from(na::Vector3::new(p.frame[0], p.frame[1], p.frame[2]) * 0.001),
            na::UnitQuaternion::new_normalize(na::Quaternion::new(
                p.frame[6], p.frame[3], p.frame[4], p.frame[5],
            )),
        );
        // xy 与参数严格线性（控制点取 Greville 横坐标保证了这点），所以 s,t 直接映到 domain
        const G: usize = 90;
        let mut out: Vec<(f64, f64)> = Vec::new(); // (距离 mm, 有符号 mm)
        for gi in 0..G {
            for gj in 0..G {
                let s = gi as f64 / (G - 1) as f64;
                let t = gj as f64 / (G - 1) as f64;
                let bu = my_arm_app::vision::surface_scan::basis_at(&nb.knots_u, nb.deg[0], nu, s);
                let bv = my_arm_app::vision::surface_scan::basis_at(&nb.knots_v, nb.deg[1], nv, t);
                let (mut sw, mut zw, mut xw, mut yw) = (0.0, 0.0, 0.0, 0.0);
                for &(ii, wi) in &bu {
                    for &(jj, wj) in &bv {
                        let c = nb.ctrl[jj * nu + ii];
                        let w = wi * wj;
                        sw += w * c[3];
                        xw += w * c[0];
                        yw += w * c[1];
                        zw += w * c[2];
                    }
                }
                if sw.abs() < 1e-12 {
                    continue;
                }
                // 齐次坐标 → 局部系米 → 世界系（离线约定 t_b_p = identity，故局部系即相机系）
                let lp = na::Vector3::new(xw / sw, yw / sw, zw / sw);
                let _ = (u0, u1, v0, v1, &frame);
                let wp = lp; // frame 为 identity 时局部系就是世界系（离线约定）
                let m = iso.transform_point(&na::Point3::from(wp)).coords;
                let (c, nrm) = nearest_on_set(&m, &tris, &upper);
                out.push(((m - c).norm() * 1000.0, (m - c).dot(&nrm) * 1000.0));
            }
        }
        let mut dv: Vec<f64> = out.iter().map(|x| x.0).collect();
        dv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let rms_s = (dv.iter().map(|d| d * d).sum::<f64>() / dv.len() as f64).sqrt();
        let bias_s = out.iter().map(|x| x.1).sum::<f64>() / out.len() as f64;
        let pq = |f: f64| dv[((dv.len() - 1) as f64 * f).round() as usize];
        println!();
        println!(
            "== 拟合曲面本身的绝对误差（{G}×{G} 均匀采样）==\n  \
             rms **{rms_s:.3}mm**、p50 {:.3} / p95 {:.3} / max {:.3}mm、偏置 {bias_s:+.3}mm",
            pq(0.50),
            pq(0.95),
            dv[dv.len() - 1]
        );
        (rms_s, pq(0.50))
    };
    let _ = surf_err;

    // ---- 4) 绝对误差 ----
    let mut q: Vec<na::Vector3<f64>> = Vec::with_capacity(pts.len());
    let mut dist: Vec<f64> = Vec::with_capacity(pts.len());
    let mut signed: Vec<f64> = Vec::with_capacity(pts.len());
    let mut mapped: Vec<na::Vector3<f64>> = Vec::with_capacity(pts.len());
    for p in &pts_all {
        let m = iso.transform_point(&na::Point3::from(*p)).coords;
        let (c, nrm) = nearest_on_set(&m, &tris, &upper);
        let d = (m - c).norm() * 1000.0; // mm
        q.push(c);
        dist.push(d);
        // 有符号：正 = 点落在工件表面外侧（面比点低）
        signed.push((m - c).dot(&nrm) * 1000.0);
        mapped.push(m);
    }
    let sum = |v: &[f64]| v.iter().sum::<f64>();    let mean = sum(&dist) / dist.len() as f64;
    let rms = (sum(&dist.iter().map(|d| d * d).collect::<Vec<_>>()) / dist.len() as f64).sqrt();
    let bias = sum(&signed) / signed.len() as f64;
    let mut sorted = dist.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |f: f64| -> f64 {
        let i = ((sorted.len() - 1) as f64 * f).round() as usize;
        sorted[i.min(sorted.len() - 1)]
    };
    let body: Vec<f64> = dist.iter().copied().filter(|&d| d <= 3.0).collect();
    let rms_body = if body.is_empty() {
        rms
    } else {
        (sum(&body.iter().map(|d| d * d).collect::<Vec<_>>()) / body.len() as f64).sqrt()
    };
    println!();
    println!("== 绝对误差（点到 STL 上表面，{} 点）==", dist.len());
    println!(
        "  rms {rms:.3}mm（**主体 {rms_body:.3}**，|e|≤3mm 的占 {:.1}%）、mean {mean:.3}mm、\
         有符号偏置 **{bias:+.3}mm**",
        100.0 * body.len() as f64 / dist.len() as f64
    );
    println!(
        "  p50 {:.3} / p95 {:.3} / max {:.3}mm",
        pct(0.50),
        pct(0.95),
        sorted[sorted.len() - 1]
    );
    if bias.abs() > 0.5 {
        println!(
            "  偏置 {bias:+.3}mm 超过 0.5mm：面整体{}——这是位姿/标定层面的系统偏差，\
             不是面形，配准能吸收掉它，但现场加工吸收不掉",
            if bias > 0.0 { "低于" } else { "高于" }
        );
    }
    // **大误差点是从哪来的**：如果它们全都是"被残差剔除掉的那些点"，说明误差统计里的
    // 尾巴是深度飞点本身，跟拟合面无关——那么任何"让面更平滑"的手段（曲率惩罚、
    // 加控制点、换正则）都治不到它，只有"采集端压飞点"才治得了。
    // 反过来，如果大误差点里混着不少"内残差很小的干净点"，那才说明面本身被拉歪了。
    if let Some(r) = &res {
        let mut big = 0usize;
        let mut big_clean = 0usize;
        let mut big_dirty = 0usize;
        for (k, &d) in dist.iter().enumerate() {
            if d > 10.0 {
                big += 1;
                if r[k].abs() <= 3.0 {
                    big_clean += 1;
                } else {
                    big_dirty += 1;
                }
            }
        }
        println!(
            "  |e|>10mm 的点：{big} 个，其中**内残差 ≤3mm 的干净点 {big_clean} 个**、\
             已被剔除的 {big_dirty} 个"
        );
        if big > 0 {
            let pct = 100.0 * big_dirty as f64 / big as f64;
            if pct > 80.0 {
                println!(
                    "    → {pct:.0}% 是**已被剔除的飞点**：误差统计的尾巴来自深度数据本身，\n      \
                     不是拟合面。让面更平滑（曲率惩罚 / 加控制点 / 换正则）压不到它——\n      \
                     只有采集端压飞点才治得了；这些点也不参与配准，不影响位姿。"
                );
            } else if big_clean > 0 {
                println!(
                    "    → 有 {big_clean} 个干净点也离 STL 很远：这**不是**飞点，是面本身\n      \
                     在那里被拉歪了（或该处真实形状与 STL 不符）。这串点才是曲率/正则能改善的对象。"
                );
            }
        }
    }
    // **误差与"到域边缘的距离"的关系**：红色离群点如果集中在最外圈，那就是台阶过渡带
    // 没被域收缩排干净（噪声把过渡带摊到 5~20px 宽，而 `domain_shrink_frac=0.02` 对
    // 640×400 只有约 8px），属于"域边界吃进来的深度混合点"，靠收缩就能去掉。
    // 如果误差在域内均匀分布，那就是数据本身的噪声/形状差，收缩没用。
    {
        let (mut bx0, mut bx1, mut by0, mut by1) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &pts_all {
            bx0 = bx0.min(p.x);
            bx1 = bx1.max(p.x);
            by0 = by0.min(p.y);
            by1 = by1.max(p.y);
        }
        // 分箱：到最近边的距离（mm）
        let edges = [0.0f64, 2.0, 5.0, 10.0, 15.0, 25.0, f64::INFINITY];
        let mut bins: Vec<(usize, f64, usize)> = vec![(0, 0.0, 0); edges.len() - 1]; // (点数, 误差和, >5mm 数)
        for (k, p) in pts_all.iter().enumerate() {
            let de = (p.x - bx0).min(bx1 - p.x).min(p.y - by0).min(by1 - p.y) * 1000.0;
            let bi = edges
                .windows(2)
                .position(|w| de >= w[0] && de < w[1])
                .unwrap_or(edges.len() - 2);
            bins[bi].0 += 1;
            bins[bi].1 += dist[k];
            if dist[k] > 5.0 {
                bins[bi].2 += 1;
            }
        }
        println!();
        println!("== 误差 vs 到域边界的距离 ==");
        println!("  距边界      点数   平均误差  |e|>5mm");
        for (bi, b) in bins.iter().enumerate() {
            if b.0 == 0 {
                continue;
            }
            let lo = edges[bi];
            let hi = edges[bi + 1];
            let lbl = if hi.is_infinite() {
                format!("≥{lo:.0}mm   ")
            } else {
                format!("{lo:.0}~{hi:.0}mm ")
            };
            println!(
                "  {lbl}  {:5}   {:6.2}mm   {:.0}%",
                b.0,
                b.1 / b.0 as f64,
                100.0 * b.2 as f64 / b.0 as f64
            );
        }
        let inner_avg: f64 = {
            let (mut n, mut s) = (0usize, 0.0);
            for (bi, b) in bins.iter().enumerate().skip(3) {
                if edges[bi] >= 10.0 {
                    n += b.0;
                    s += b.1;
                }
            }
            if n > 0 { s / n as f64 } else { 0.0 }
        };
        let outer_avg = if bins[0].0 + bins[1].0 > 0 {
            (bins[0].1 + bins[1].1) / (bins[0].0 + bins[1].0) as f64
        } else {
            0.0
        };
        println!(
            "  → 最外圈（<5mm）平均 {outer_avg:.2}mm、内部（≥10mm）平均 {inner_avg:.2}mm，\
             比值 **{:.2}×**",
            outer_avg / inner_avg.max(1e-9)
        );
    }
    // **误差是"随机噪声"还是"局部形状差"**：把域切成 6×6 块，看每块的**有符号**平均误差。
    // 噪声在各块上互相抵消（块均值趋近 0，块间差异小）；形状差会让某片整块偏正、另一片
    // 整块偏负（块均值有结构）。这决定"剔点"有没有意义——随机噪声剔了就没数据了，
    // 而形状差要改的是面（正则/阶次/标定），不是点。
    {
        let (mut bx0, mut bx1, mut by0, mut by1) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &pts_all {
            bx0 = bx0.min(p.x);
            bx1 = bx1.max(p.x);
            by0 = by0.min(p.y);
            by1 = by1.max(p.y);
        }
        const NB: usize = 6;
        let mut acc = vec![(0usize, 0.0f64); NB * NB];
        for (k, p) in pts_all.iter().enumerate() {
            let gi = (((p.x - bx0) / (bx1 - bx0).max(1e-12)) * NB as f64) as usize;
            let gj = (((p.y - by0) / (by1 - by0).max(1e-12)) * NB as f64) as usize;
            let b = gj.min(NB - 1) * NB + gi.min(NB - 1);
            acc[b].0 += 1;
            acc[b].1 += signed[k];
        }
        let means: Vec<Option<f64>> = acc
            .iter()
            .map(|&(n, s)| if n >= 20 { Some(s / n as f64) } else { None })
            .collect();
        let vals: Vec<f64> = means.iter().flatten().copied().collect();
        if vals.len() >= 9 {
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = (vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64).sqrt();
            println!();
            println!("== 误差的空间结构（6×6 分块，有符号均值 mm）==");
            println!("  块均值：平均 {m:+.2}、标准差 **{sd:.2}**、范围 {:.2} ~ {:.2}",
                vals.iter().cloned().fold(f64::INFINITY, f64::min),
                vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            for j in (0..NB).rev() {
                let mut line = String::from("  ");
                for i in 0..NB {
                    match means[j * NB + i] {
                        Some(v) => line.push_str(&format!("{v:+6.2} ")),
                        None => line.push_str("   .   "),
                    }
                }
                println!("{line}");
            }
            if sd > 1.5 {
                println!(
                    "  → 块均值标准差 {sd:.2}mm 偏大：误差**有空间结构**（某片偏高、某片偏低），\n    \
                     这是面形/标定层面的差，不是随机噪声。**剔点只会删掉真实数据**，\n    \
                     要改的是曲面模型（阶次/控制密度/曲率惩罚）或深度标定。"
                );
            } else {
                println!(
                    "  → 块均值标准差 {sd:.2}mm 不大：误差在空间上是**均匀**的，更多是随机噪声\n    \
                     与整体形状差叠加，同样不是「剔掉几个点」能解决的。"
                );
            }
        }
    }

    // ---- 5) 出图 ----
    // 导出 NURBS + 配准矩阵给 MATLAB 画可交互的 3D 图（本工具的 PNG 是静态的，
    // 而"拖动看形状"这种事只有交互窗口能办）
    if let Some(p) = &export {
        export_surface_json(p, &stl, &iso, &surface)?;
        println!();
        println!("[导出] NURBS 曲面 + 配准矩阵 → {}", p.display());
    }
    std::fs::create_dir_all(&out_dir).with_context(|| format!("建目录 {} 失败", out_dir.display()))?;
    let font = cfg.analysis.font.clone();
    // 哪些点参与了拟合（|e_nurbs| ≤ 3mm）；飞点在图上单独标出
    let clean: Vec<bool> = match &res {
        Some(r) => r.iter().map(|e| e.abs() <= 3.0).collect(),
        None => vec![true; dist.len()],
    };
    plot_hist(&out_dir.join("err_hist.png"), &dist, &font)?;
    plot_map(
        &out_dir.join("err_map.png"),
        &mapped,
        &dist,
        &clean,
        &tris,
        &upper,
        &font,
    )?;
    plot_side(
        &out_dir.join("err_side.png"),
        &mapped,
        &dist,
        &clean,
        &tris,
        &upper,
        &font,
    )?;
    println!();
    println!("== 图 ==");
    println!("  {}", out_dir.join("err_hist.png").display());
    println!("  {}", out_dir.join("err_map.png").display());
    println!("  {}", out_dir.join("err_side.png").display());
    Ok(())
}

/// 把拟合出的 NURBS 曲面 + 配准矩阵导出成 JSON，给 MATLAB 做可交互 3D 图。
///
/// 导出的是**曲面表示**（控制网 + 节点向量）而不是采样点：MATLAB 那边可以按任意
/// 分辨率求值，拖近了才看不到"多边形的边"。
fn export_surface_json(
    path: &Path,
    stl: &Path,
    iso: &na::Isometry3<f64>,
    surface: &Surface,
) -> Result<()> {
    let p = surface.patches.first().context("没有面片，无法导出")?;
    let nb = p.nurbs.as_ref().context("面不是 NURBS 形式，无法导出")?;
    let iso_h = iso.to_homogeneous();
    let mut m: Vec<Vec<f64>> = Vec::with_capacity(4);
    for r in 0..4 {
        let mut row = Vec::with_capacity(4);
        for c in 0..4 {
            row.push(iso_h[(r, c)]);
        }
        m.push(row);
    }
    let ctrl: Vec<Vec<f64>> = nb.ctrl.iter().map(|c| c.to_vec()).collect();
    let v = serde_json::json!({
        "deg": nb.deg,
        "knots_u": nb.knots_u,
        "knots_v": nb.knots_v,
        "ctrl": ctrl,
        "domain": p.domain,
        "frame": p.frame,
        "iso": m,
        "stl": stl.to_string_lossy(),
        "rms_mm": p.fit.rms_mm,
        "rms_body_mm": p.fit.rms_body_mm,
        "outlier_frac": p.fit.outlier_frac,
    });
    std::fs::write(path, serde_json::to_string_pretty(&v)?)
        .with_context(|| format!("写 {} 失败", path.display()))
}

/// 把两个实验旋钮接到 `from_global_nurbs` 的内部开关上（零阶正则系数、控制点间距）。
fn apply_knobs(tik0: Option<f64>, ctrl: Option<f64>) {
    if let Some(t) = tik0 {
        my_arm_app::vision::surface_scan::set_nurbs_tik0(t);
        println!("[配准] 零阶 Tikhonov 系数：**手工覆盖为 {t:.1e}**");
    }
    if let Some(c) = ctrl {
        my_arm_app::vision::surface_scan::set_nurbs_ctrl_mm(c);
        if c > 0.0 {
            println!("[配准] 控制点间距：**手工覆盖为 {c:.1}mm**");
        } else {
            println!("[配准] 控制点间距：**自适应**（按点云规模）");
        }
    }
}

/// **平面工件模式**（纸盒 / 白板这类工作面基本是平面的件）。
///
/// 平面工件没有 STL，也不需要 STL——它的理想形状是已知的。所以拿"点云的最佳拟合平面"
/// 当参考面：**曲面到这个平面的偏差就是绝对精度**。
///
/// 与 STL 模式的区别：
/// - 不做 ICP。平面没有形状可配，硬配只会让点云自己贴自己（自证）；
/// - 参考面只定"过质心 + 法向 = 最小方差主轴"，然后构造一个旋转把法向转到 `+z`，
///   于是**误差直接就是变换后的 `z` 值**，转换与统计都是精确的。
fn run_plane(
    dir: &Path,
    frames: usize,
    intr: Option<PathBuf>,
    out: Option<PathBuf>,
    curv: Option<f64>,
    curv_cap: Option<f64>,
    shrink: Option<f64>,
    tik0: Option<f64>,
    ctrl: Option<f64>,
    export: Option<&Path>,
) -> Result<()> {
    let mut cfg = AppConfig::default();
    if let Some(c) = curv_cap {
        cfg.vision.camera.depth.curv_factor_cap = c.clamp(0.15, 1.5);
    }
    cfg.vision.calib_done = true;
    let intr_path = intr.unwrap_or_else(|| dir.join("meta.json"));
    let (k, kdesc) = load_intrinsics(&intr_path)?;
    cfg.vision.camera.intrinsics = Some(k);
    cfg.vision.camera.to_flange = Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    let diag = dir.join("_plane_diag");
    std::fs::create_dir_all(&diag)?;
    cfg.paths.vision_calib_dir = diag.to_string_lossy().to_string();
    if let Some(s) = shrink {
        cfg.vision.camera.depth.domain_shrink_frac = s;
    }
    let out_dir = out.unwrap_or_else(|| dir.join("_plane_check"));
    println!("[平面] 内参：{kdesc}");
    println!(
        "[平面] 域收缩：{:.1}%",
        cfg.vision.camera.depth.domain_shrink_frac * 100.0
    );

    let n_avail = list_frames(dir)?;
    ensure!(n_avail > 0, "{} 里没有 frame_*.bin", dir.display());
    let n = frames.min(n_avail);
    let mut loaded: Vec<Frame> = Vec::with_capacity(n);
    for j in 0..n {
        loaded.push(load_frame(dir, j)?);
    }
    println!("[平面] 读到 {n} 帧（目录里共 {n_avail} 帧）");

    let t_b_ci = Iso::identity();
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let mut cursor = 0usize;
    let scan = depth_cloud_from_frames(
        &cfg,
        t_b_ci,
        t_b_p,
        None,
        || {
            let f = loaded.get(cursor).cloned();
            if f.is_some() {
                cursor += 1;
            }
            f
        },
        || {},
    )?;
    let pts_all = scan.points;
    ensure!(pts_all.len() >= 32, "点云只有 {} 点", pts_all.len());
    my_arm_app::vision::surface_scan::set_nurbs_curv_factor_cap(
        cfg.vision.camera.depth.curv_factor_cap,
    );
    if let Some(k) = curv {
        my_arm_app::vision::surface_scan::set_nurbs_curv_lambda(k);
        println!("[平面] 曲率惩罚系数：**手工覆盖为 {k}**");
    } else {
        println!(
            "[平面] 曲率惩罚系数：{:.1}",
            cfg.vision.camera.depth.nurbs_curv_k
        );
    }
    apply_knobs(tik0, ctrl);
    let surface = from_points(&pts_all, t_b_p, "plane_ref", "offline", "depth")?;
    let res = nurbs_residuals(&surface, &pts_all, t_b_p);
    let (pts, clean): (Vec<na::Vector3<f64>>, Vec<bool>) = match &res {
        Some(r) => {
            let flags: Vec<bool> = r.iter().map(|e| e.abs() <= 3.0).collect();
            let keep: Vec<na::Vector3<f64>> = pts_all
                .iter()
                .zip(&flags)
                .filter(|x| *x.1)
                .map(|(p, _)| *p)
                .collect();
            if keep.len() >= 32 {
                println!(
                    "[平面] 参考面用 {} 个干净点（剔除 {} 个飞点）",
                    keep.len(),
                    pts_all.len() - keep.len()
                );
                (keep, flags)
            } else {
                (pts_all.clone(), vec![true; pts_all.len()])
            }
        }
        None => (pts_all.clone(), vec![true; pts_all.len()]),
    };

    // 参考面：质心 + 最小方差主轴（= 法向）
    let (c, ax) = pca(&pts);
    let nrm = ax[2];
    let tilt = nrm.z.abs().clamp(0.0, 1.0).acos().to_degrees();
    // 法向转到 +z；若法向恰好与 −z 平行，`rotation_between` 会返回 None，退化成绕 x 转 180°
    let rot = na::UnitQuaternion::rotation_between(&nrm, &na::Vector3::z())
        .unwrap_or_else(|| {
            na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI)
        });
    let iso = na::Isometry3::from_parts(na::Translation3::from(-(rot * c)), rot);
    if let Some(p) = export {
        // 平面模式没有 STL：iso 对齐后参考平面就是 z=0；MATLAB 用 |z| 作为到最佳拟合平面的绝对偏差(mm)
        export_surface_json(p, Path::new("PLANE_REF: best-fit plane z=0 in ISO-aligned frame (no STL)"), &iso, &surface)?;
        println!("[导出] 平面模式 NURBS + 配准矩阵 → {}", p.display());
    }
    println!(
        "[平面] 参考面：{tilt:.2}°（相机相对工件面的倾斜，已转平）"
    );

    // 覆盖用的平面三角形（在平面系里就是 z=0 的两个大三角）
    let mut ext = 0.0f64;
    for p in &pts {
        let q = iso.transform_point(&na::Point3::from(*p)).coords;
        ext = ext.max(q.x.abs()).max(q.y.abs());
    }
    let half = ext * 3.0 + 0.05;
    let z0 = na::Vector3::z();
    let tris = vec![
        Tri {
            a: na::Vector3::new(-half, -half, 0.0),
            b: na::Vector3::new(half, -half, 0.0),
            c: na::Vector3::new(half, half, 0.0),
            n: z0,
        },
        Tri {
            a: na::Vector3::new(-half, -half, 0.0),
            b: na::Vector3::new(half, half, 0.0),
            c: na::Vector3::new(-half, half, 0.0),
            n: z0,
        },
    ];
    let upper = vec![0usize, 1];

    // 点云到平面
    let mut dist: Vec<f64> = Vec::with_capacity(pts_all.len());
    let mut signed: Vec<f64> = Vec::with_capacity(pts_all.len());
    let mut mapped: Vec<na::Vector3<f64>> = Vec::with_capacity(pts_all.len());
    for p in &pts_all {
        let m = iso.transform_point(&na::Point3::from(*p)).coords;
        let (q, nn) = nearest_on_set(&m, &tris, &upper);
        dist.push((m - q).norm() * 1000.0);
        signed.push((m - q).dot(&nn) * 1000.0);
        mapped.push(m);
    }

    // 曲面采样到平面
    let (surf_rms, surf_p50, surf_p95, surf_max, surf_bias, gx, gy, gz, span) = {
        let p = surface.patches.first().context("没有面片")?;
        let nb = p.nurbs.as_ref().context("面不是 NURBS 形式")?;
        let nu = nb.knots_u.len().saturating_sub(nb.deg[0] + 1);
        let nv = nb.knots_v.len().saturating_sub(nb.deg[1] + 1);
        ensure!(nu >= 4 && nv >= 4 && nb.ctrl.len() == nu * nv, "控制网尺寸不一致");
        const G: usize = 90;
        let mut d: Vec<f64> = Vec::new();
        let mut sgn: Vec<f64> = Vec::new();
        let mut gx = Vec::new();
        let mut gy = Vec::new();
        let mut gz = Vec::new();
        for gi in 0..G {
            for gj in 0..G {
                let s = gi as f64 / (G - 1) as f64;
                let t = gj as f64 / (G - 1) as f64;
                let bu = my_arm_app::vision::surface_scan::basis_at(&nb.knots_u, nb.deg[0], nu, s);
                let bv = my_arm_app::vision::surface_scan::basis_at(&nb.knots_v, nb.deg[1], nv, t);
                let (mut sw, mut xw, mut yw, mut zw) = (0.0, 0.0, 0.0, 0.0);
                for &(ii, wi) in &bu {
                    for &(jj, wj) in &bv {
                        let cc = nb.ctrl[jj * nu + ii];
                        let w = wi * wj;
                        sw += w * cc[3];
                        xw += w * cc[0];
                        yw += w * cc[1];
                        zw += w * cc[2];
                    }
                }
                if sw.abs() < 1e-12 {
                    continue;
                }
                let wp = na::Vector3::new(xw / sw, yw / sw, zw / sw);
                let m = iso.transform_point(&na::Point3::from(wp)).coords;
                let (q, nn) = nearest_on_set(&m, &tris, &upper);
                d.push((m - q).norm() * 1000.0);
                sgn.push((m - q).dot(&nn) * 1000.0);
                gx.push(m.x * 1000.0);
                gy.push(m.y * 1000.0);
                gz.push(m.z * 1000.0);
            }
        }
        let mut ds = d.clone();
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = |f: f64| ds[((ds.len() - 1) as f64 * f).round() as usize];
        let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
        let bias = sgn.iter().sum::<f64>() / sgn.len() as f64;
        (
            rms,
            q(0.50),
            q(0.95),
            ds[ds.len() - 1],
            bias,
            gx,
            gy,
            gz,
            ext * 1000.0,
        )
    };

    let mut ds = dist.clone();
    ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let qc = |f: f64| ds[((ds.len() - 1) as f64 * f).round() as usize];
    let pc_rms = (dist.iter().map(|x| x * x).sum::<f64>() / dist.len() as f64).sqrt();
    let pc_bias = signed.iter().sum::<f64>() / signed.len() as f64;
    let body: Vec<f64> = dist.iter().copied().filter(|&d| d <= 3.0).collect();
    let pc_body = if body.is_empty() {
        pc_rms
    } else {
        (body.iter().map(|d| d * d).sum::<f64>() / body.len() as f64).sqrt()
    };

    println!();
    println!("== 平面工件：绝对精度（参考面 = 点云最佳拟合平面，半幅 {span:.0}mm）==");
    println!(
        "  拟合曲面（90×90 采样）：rms **{surf_rms:.3}mm**、p50 {surf_p50:.3} / p95 {surf_p95:.3} / \
         max {surf_max:.3}mm、偏置 {surf_bias:+.3}mm"
    );
    println!(
        "  原始点云（{} 点）：rms {pc_rms:.3}mm（**主体 {pc_body:.3}**，|e|≤3mm 占 {:.1}%）、\
         p50 {:.3} / p95 {:.3} / max {:.3}mm、偏置 {pc_bias:+.3}mm",
        dist.len(),
        100.0 * body.len() as f64 / dist.len() as f64,
        qc(0.50),
        qc(0.95),
        ds[ds.len() - 1]
    );
    // 空间结构：平面工件的偏差如果是"中间凹/四周翘"，那是真实形状或标定，不是随机噪声
    {
        let (mut bx0, mut bx1, mut by0, mut by1) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &mapped {
            bx0 = bx0.min(p.x);
            bx1 = bx1.max(p.x);
            by0 = by0.min(p.y);
            by1 = by1.max(p.y);
        }
        const NB: usize = 6;
        let mut acc = vec![(0usize, 0.0f64); NB * NB];
        for (k, p) in mapped.iter().enumerate() {
            let gi = (((p.x - bx0) / (bx1 - bx0).max(1e-12)) * NB as f64) as usize;
            let gj = (((p.y - by0) / (by1 - by0).max(1e-12)) * NB as f64) as usize;
            acc[gj.min(NB - 1) * NB + gi.min(NB - 1)].0 += 1;
            acc[gj.min(NB - 1) * NB + gi.min(NB - 1)].1 += signed[k];
        }
        let means: Vec<Option<f64>> = acc
            .iter()
            .map(|&(n, s)| if n >= 20 { Some(s / n as f64) } else { None })
            .collect();
        let vals: Vec<f64> = means.iter().flatten().copied().collect();
        if vals.len() >= 9 {
            let m = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = (vals.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / vals.len() as f64)
                .sqrt();
            println!(
                "  块均值：平均 {m:+.2}、标准差 **{sd:.2}**、范围 {:.2} ~ {:.2}mm",
                vals.iter().cloned().fold(f64::INFINITY, f64::min),
                vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            );
            for j in (0..NB).rev() {
                let mut line = String::from("  ");
                for i in 0..NB {
                    match means[j * NB + i] {
                        Some(v) => line.push_str(&format!("{v:+6.2} ")),
                        None => line.push_str("   .   "),
                    }
                }
                println!("{line}");
            }
        }
    }

    // 出图
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("建目录 {} 失败", out_dir.display()))?;
    let font = cfg.analysis.font.clone();
    plot_hist(&out_dir.join("err_hist.png"), &dist, &font)?;
    plot_map(
        &out_dir.join("err_map.png"),
        &mapped,
        &dist,
        &clean,
        &tris,
        &upper,
        &font,
    )?;
    // 曲面自身的俯视图：把采样点的 z 当"误差"画
    {
        const W: u32 = 900;
        const H: u32 = 900;
        let mut buf = vec![255u8; (W * H * 3) as usize];
        let cap = surf_p95.max(0.2);
        let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..gx.len() {
            x0 = x0.min(gx[i]);
            x1 = x1.max(gx[i]);
            y0 = y0.min(gy[i]);
            y1 = y1.max(gy[i]);
        }
        let pad = 6.0;
        {
            let root = BitMapBackend::with_buffer(&mut buf, (W, H)).into_drawing_area();
            root.fill(&WHITE).map_err(draw_err)?;
            let mut chart = ChartBuilder::on(&root)
                .caption("拟合曲面 与 最佳拟合平面 的偏差（mm）", (font.as_str(), 24))
                .margin(18)
                .x_label_area_size(42)
                .y_label_area_size(50)
                .margin_right(92)
                .build_cartesian_2d(x0 - pad..x1 + pad, y0 - pad..y1 + pad)
                .map_err(draw_err)?;
            chart.configure_mesh().x_desc("x (mm)").y_desc("y (mm)").draw().map_err(draw_err)?;
            let pts: Vec<(f64, f64, f64)> = (0..gx.len())
                .map(|i| (gx[i], gy[i], gz[i].abs() / cap))
                .collect();
            chart
                .draw_series(pts.iter().map(|&(x, y, t)| Circle::new((x, y), 2, err_color(t).filled())))
                .map_err(draw_err)?;
            let area = chart.plotting_area();
            for k in 0..120 {
                let v = k as f64 / 119.0;
                let yy = y0 - pad + (y1 - y0 + 2.0 * pad) * v;
                let xs = x1 + (x1 - x0) * 0.04;
                let xe = x1 + (x1 - x0) * 0.08;
                area.draw(&Rectangle::new(
                    [(xs, yy), (xe, yy + (y1 - y0) / 130.0)],
                    err_color(v).filled(),
                ))
                .map_err(draw_err)?;
            }
            chart
                .draw_series(std::iter::once(Text::new(
                    format!("{cap:.2}mm"),
                    (x1 + (x1 - x0) * 0.04, y1 + pad * 0.2),
                    ("sans-serif", 14).into_font().color(&BLACK),
                )))
                .map_err(draw_err)?;
            root.present().map_err(draw_err)?;
        }
        save(&buf, W, H, &out_dir.join("err_surface.png"))?;
    }
    println!();
    println!("== 图 ==");
    println!("  {}", out_dir.join("err_hist.png").display());
    println!("  {}", out_dir.join("err_map.png").display());
    println!("  {}", out_dir.join("err_surface.png").display());
    Ok(())
}

/// 一个三角形（米）+ 单位法向。#[derive(Clone, Copy)]
struct Tri {
    a: na::Vector3<f64>,
    b: na::Vector3<f64>,
    c: na::Vector3<f64>,
    n: na::Vector3<f64>,
}

/// 读 STL，返回全部三角形与**上表面**索引（法向 z > 0.5，腿的法向近水平）。
fn load_tris(path: &Path) -> Result<(Vec<Tri>, Vec<usize>)> {
    let s = path.to_str().context("STL 路径不是 UTF-8")?;
    let vs = stl_vertices(s)?;
    ensure!(vs.len() % 3 == 0, "STL 顶点数 {} 不是 3 的倍数", vs.len());
    let mut tris = Vec::with_capacity(vs.len() / 3);
    for t in vs.chunks_exact(3) {
        let (a, b, c) = (t[0], t[1], t[2]);
        let raw = (b - a).cross(&(c - a));
        let len = raw.norm();
        let n = if len > 1e-15 { raw / len } else { na::Vector3::z() };
        tris.push(Tri { a, b, c, n });
    }
    // 腿是竖直面（法向水平）、上表面法向接近 +z。马鞍面最陡处 n.z 仍有 0.88。
    let upper: Vec<usize> = (0..tris.len()).filter(|&i| tris[i].n.z > 0.5).collect();
    Ok((tris, upper))
}

/// 三角形上离 `p` 最近的点（Ericson, *Real-Time Collision Detection* §5.1.5）。
fn closest_on_tri(p: &na::Vector3<f64>, t: &Tri) -> na::Vector3<f64> {
    let (a, b, c) = (&t.a, &t.b, &t.c);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return *a;
    }
    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return *b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return *c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let den = 1.0 / (va + vb + vc);
    a + ab * (vb * den) + ac * (vc * den)
}

/// 在 `set`（三角形索引子集）上找最近点，返回 `(最近点, 该三角形法向)`。
fn nearest_on_set(
    p: &na::Vector3<f64>,
    tris: &[Tri],
    set: &[usize],
) -> (na::Vector3<f64>, na::Vector3<f64>) {
    let mut best = f64::INFINITY;
    let mut bc = na::Vector3::zeros();
    let mut bn = na::Vector3::z();
    for &i in set {
        let q = closest_on_tri(p, &tris[i]);
        let d = (p - q).norm_squared();
        if d < best {
            best = d;
            bc = q;
            bn = tris[i].n;
        }
    }
    (bc, bn)
}

/// PCA：质心 + 三个主轴（按特征值降序，列向量）。
fn pca(pts: &[na::Vector3<f64>]) -> (na::Vector3<f64>, [na::Vector3<f64>; 3]) {
    let n = pts.len() as f64;
    let c = pts.iter().fold(na::Vector3::zeros(), |a, p| a + p) / n;
    let mut cov = na::Matrix3::zeros();
    for p in pts {
        let d = p - c;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    let mut order: Vec<usize> = (0..3).collect();
    order.sort_by(|&a, &b| {
        eig.eigenvalues[b]
            .partial_cmp(&eig.eigenvalues[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let axes = [
        eig.eigenvectors.column(order[0]).into_owned(),
        eig.eigenvectors.column(order[1]).into_owned(),
        eig.eigenvectors.column(order[2]).into_owned(),
    ];
    (c, axes)
}

/// 粗配准：PCA 主轴 + 24 种"置换 × 符号"（`det=+1`），质心对齐后取 RMS 最小者。
///
/// 马鞍面关于 x→−x、y→−y、x↔y 都对称，不枚举就会锁到**镜像解**（RMS 相同但形状反了，
/// 后续 ICP 会收敛到另一个局部极小，误差凭空大一倍）。
/// 粗配准：**面法向对齐 + 绕法向连续扫角**，每个候选跑 12 轮 ICP 后取最优。
///
/// # 为什么不用"24 种轴置换枚举"
///
/// 试过（`det=+1` 的 24 种，每候选 8 轮 ICP），最好只到 6.0mm，且配准后点云 z 跨度
/// 33.7mm、STL 只有 19.2mm——**z 方向根本没对上**。
///
/// 根因是 PCA 在**正方形面片**上退化：马鞍面 200×200 的 x/y 方差几乎相等
/// （(200/√12)² ≈ 3333mm² 对 3333mm²），主轴在这两个方向里怎么选都"合法"，
/// 而特征值接近时 SVD 给出的方向是**任意的**。于是点云的主轴与 STL 的主轴之间
/// 差着一个**绕法向的任意角**，而这正是 24 种离散置换覆盖不了的自由度。
///
/// # 现在的做法
///
/// 1. PCA 的**最小**方差方向是稳的（面法向：马鞍面 z 跨度只有 19mm，远小于 200mm），
///    拿它当对齐基准；
/// 2. 面法向有 ±（朝上还是朝下），两种都试；
/// 3. 剩下的"绕法向转多少"用**连续扫描**：马鞍面有 4 重对称（x→−x、y→−y、x↔y），
///    所以只需扫 0~90°，19 个候选（5° 步长）就够——半步 2.5° 在 100mm 半径上
///    相当于 4.4mm，正好落在 ICP 的捕捉范围内。
fn coarse_align(
    pts: &[na::Vector3<f64>],
    cloud: &[na::Vector3<f64>],
    tris: &[Tri],
    upper: &[usize],
) -> (na::Isometry3<f64>, f64) {
    let step = (pts.len() / 400).max(1);
    let sub: Vec<na::Vector3<f64>> = pts.iter().step_by(step).copied().collect();
    let mut sv: Vec<na::Vector3<f64>> = Vec::with_capacity(upper.len() * 3);
    for &i in upper {
        sv.push(tris[i].a);
        sv.push(tris[i].b);
        sv.push(tris[i].c);
    }
    let (cp, ap) = pca(&sub);
    let (cs, as_) = pca(&sv);
    let rd = na::Matrix3::from_columns(&ap);
    let rd_t = rd.transpose();
    let rs = na::Matrix3::from_columns(&as_);
    // **方向必须是"点云 → STL"**：`R = Rs · D · Rdᵀ`，于是 `R · a₂ = Rs·D·e₂ = ±b₂`
    // （点云的面法向被送到 STL 的 z）。写成 `Rd · D · Rsᵀ` 就成了"STL → 点云"，
    // 方向整个反掉、姿态差近 180°，而且质心那一项也要跟着改成 `t = cs − R·cp`。
    // 这个方向错误曾让配准一直停在 5~11mm，症状是"配准后点云 bbox 反而变大"。
    let mut cands: Vec<(na::Isometry3<f64>, f64)> = Vec::new();
    let mut push = |r: na::Matrix3<f64>, cands: &mut Vec<(na::Isometry3<f64>, f64)>| {
        if r.determinant() <= 0.0 {
            return;
        }
        let iso = na::Isometry3::from_parts(
            na::Translation3::from(cs - r * cp),
            na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r)),
        );
        let rms = rms_of(&sub, cloud, &iso);
        cands.push((iso, rms));
    };
    // 策略 A：24 种"轴置换 × 符号"
    let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for perm in perms.iter() {
        for signs in 0u8..8 {
            let sgn = [
                if signs & 1 == 0 { 1.0 } else { -1.0 },
                if signs & 2 == 0 { 1.0 } else { -1.0 },
                if signs & 4 == 0 { 1.0 } else { -1.0 },
            ];
            let mut d = na::Matrix3::zeros();
            for k in 0..3 {
                d[(k, k)] = sgn[k];
            }
            let mut pm = na::Matrix3::zeros();
            for k in 0..3 {
                pm[(k, perm[k])] = 1.0;
            }
            push(rs * d * pm * rd_t, &mut cands);
        }
    }
    // 策略 B：面法向对齐（±）+ 绕法向扫 0~90°
    // （马鞍面 x/y 方差相等，PCA 的面内方向任意，24 种离散置换覆盖不到这个自由度）
    let axis = na::Unit::new_normalize(ap[2]);
    for flip in [1.0_f64, -1.0] {
        let mut d = na::Matrix3::<f64>::identity();
        d[(2, 2)] = flip;
        let r0 = rs * d * rd_t;
        for k in 0..19 {
            let th = k as f64 * (std::f64::consts::FRAC_PI_2 / 18.0);
            push(na::Rotation3::from_axis_angle(&axis, th) * r0, &mut cands);
        }
    }
    cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    // 取前 6 名逐个精修，取最终 rms 最小的
    let mut best = (na::Isometry3::identity(), f64::INFINITY);
    for &(iso, _) in cands.iter().take(6) {
        let (iso2, rms, _) = icp(&sub, cloud, iso, 40);
        if rms < best.1 {
            best = (iso2, rms);
        }
    }
    best
}

/// 一组点在给定姿态下到采样点云的 RMS（mm），给粗配准排序用。
fn rms_of(pts: &[na::Vector3<f64>], cloud: &[na::Vector3<f64>], iso: &na::Isometry3<f64>) -> f64 {
    let mut s2 = 0.0;
    for p in pts {
        let m = iso.transform_point(&na::Point3::from(*p)).coords;
        let d = (m - nearest_in_cloud(&m, cloud)).norm();
        s2 += d * d;
    }
    (s2 / pts.len() as f64).sqrt() * 1000.0
}

/// 按面积均匀采样 STL 三角形 → 点云（确定性伪随机，同样的输入每次得到同样的点）。
///
/// **ICP 必须对采样点而不是对三角形做**。点到三角形只惩罚"到面"的距离，切向可以自由滑动；
/// 马鞍面是负曲率面，倾斜之后仍能与另一张马鞍面重叠出一大片低残差区域 —— 实测点到三角形
/// ICP 稳定收敛到一个**倾斜 18°** 的解（配准后点云 bbox 从 176 方变成倾斜的 225 方，
/// z 跨度 35mm vs STL 的 19mm）。采样点把切向也钉住了，这才有区分力。
///
/// 误差统计仍然用点到**三角形**：采样点会带来约半倍间距的量化误差，量 1~2mm 的东西不能用它。
fn sample_mesh(tris: &[Tri], upper: &[usize], per: usize) -> Vec<na::Vector3<f64>> {
    let mut out = Vec::with_capacity(upper.len() * per);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f64) / ((1u64 << 31) as f64)
    };
    for &i in upper {
        let t = &tris[i];
        for _ in 0..per {
            let r1 = rnd().sqrt();
            let r2 = rnd();
            out.push(t.a * (1.0 - r1) + t.b * (r1 * (1.0 - r2)) + t.c * (r1 * r2));
        }
    }
    out
}

/// 点云里离 `p` 最近的点（暴力；几千点 × 几千点在这个工具里够快）。
fn nearest_in_cloud(p: &na::Vector3<f64>, cloud: &[na::Vector3<f64>]) -> na::Vector3<f64> {
    let mut best = f64::INFINITY;
    let mut bq = cloud[0];
    for q in cloud {
        let d = (p - q).norm_squared();
        if d < best {
            best = d;
            bq = *q;
        }
    }
    bq
}

/// **点到点 ICP，鲁棒加权**：每轮只用"距离 ≤ 3×中位数"的点求增量。
///
/// 目标点云是 STL 的**采样点**（见 [`sample_mesh`] 里为什么不能用点到三角形）。
fn icp(
    pts: &[na::Vector3<f64>],
    cloud: &[na::Vector3<f64>],
    mut iso: na::Isometry3<f64>,
    max_iter: usize,
) -> (na::Isometry3<f64>, f64, usize) {
    let mut prev = f64::INFINITY;
    let mut used = 0;
    for it in 0..max_iter {
        used = it + 1;
        let mut m: Vec<na::Vector3<f64>> = Vec::with_capacity(pts.len());
        let mut q: Vec<na::Vector3<f64>> = Vec::with_capacity(pts.len());
        let mut d: Vec<f64> = Vec::with_capacity(pts.len());
        for p in pts {
            let mm = iso.transform_point(&na::Point3::from(*p)).coords;
            let qq = nearest_in_cloud(&mm, cloud);
            d.push((mm - qq).norm());
            m.push(mm);
            q.push(qq);
        }
        let mut ds = d.clone();
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = ds[ds.len() / 2];
        let lim = (3.0 * med).max(0.003);
        let keep: Vec<usize> = (0..d.len()).filter(|&i| d[i] <= lim).collect();
        if keep.len() < 16 {
            break;
        }
        let ks: Vec<na::Vector3<f64>> = keep.iter().map(|&i| m[i]).collect();
        let kd: Vec<na::Vector3<f64>> = keep.iter().map(|&i| q[i]).collect();
        let Ok((delta, _, _)) = my_arm_app::planning::surface::register(&ks, &kd) else {
            break;
        };
        iso = delta * iso;
        let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt() * 1000.0;
        if (prev - rms).abs() < 1e-3 {
            return (iso, rms, used);
        }
        prev = rms;
    }
    (iso, prev, used)
}

// ==========================================================================
// 画图
// ==========================================================================

fn err_color(t: f64) -> RGBColor {
    // jet 色标：0 蓝 → 0.5 绿 → 1 红
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.25 {
        (0.0, 4.0 * t, 1.0)
    } else if t < 0.5 {
        (0.0, 1.0, 1.0 - 4.0 * (t - 0.25))
    } else if t < 0.75 {
        (4.0 * (t - 0.5), 1.0, 0.0)
    } else {
        (1.0, 1.0 - 4.0 * (t - 0.75), 0.0)
    };
    RGBColor((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

fn save(buf: &[u8], w: u32, h: u32, path: &Path) -> Result<()> {
    image::save_buffer(path, buf, w, h, image::ColorType::Rgb8)
        .with_context(|| format!("保存 {} 失败", path.display()))
}

fn plot_hist(path: &Path, dist: &[f64], font: &str) -> Result<()> {
    const W: u32 = 900;
    const H: u32 = 560;
    let mut buf = vec![255u8; (W * H * 3) as usize];
    let mut sorted = dist.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let hi = sorted[((sorted.len() - 1) as f64 * 0.995).round() as usize].max(0.5);
    const BINS: usize = 60;
    let mut hist = vec![0usize; BINS];
    let mut over = 0usize;
    for &d in dist {
        if d > hi {
            over += 1;
        } else {
            hist[(((d / hi) * BINS as f64) as usize).min(BINS - 1)] += 1;
        }
    }
    let ymax = hist.iter().copied().max().unwrap_or(1).max(1) as f64;
    {
        let root = BitMapBackend::with_buffer(&mut buf, (W, H)).into_drawing_area();
        root.fill(&WHITE).map_err(draw_err)?;
        let mut chart = ChartBuilder::on(&root)
            .caption("深度点云到 STL 的绝对误差（mm）", (font, 26))
            .margin(24)
            .x_label_area_size(48)
            .y_label_area_size(64)
            .build_cartesian_2d(0.0f64..hi, 0.0f64..ymax * 1.08)
            .map_err(draw_err)?;
        chart
            .configure_mesh()
            .x_desc("误差 (mm)")
            .y_desc("点数")
            .light_line_style(WHITE.mix(0.0))
            .draw()
            .map_err(draw_err)?;
        let bw = hi / BINS as f64;
        chart
            .draw_series(
                hist.iter()
                    .enumerate()
                    .map(|(i, &c)| Rectangle::new([(i as f64 * bw, 0.0), ((i + 1) as f64 * bw, c as f64)], BLUE.mix(0.55).filled())),
            )
            .map_err(draw_err)?;
        // 关键分位线
        let mut mark = |v: f64, label: &str, col: RGBColor| -> Result<()> {
            chart
                .draw_series(std::iter::once(PathElement::new(vec![(v, 0.0), (v, ymax * 1.08)], col.stroke_width(2))))
                .map_err(draw_err)?;
            chart
                .draw_series(std::iter::once(Text::new(
                    label.to_string(),
                    ((v + bw * 0.15).min(hi * 0.85), ymax * 0.95),
                    ("sans-serif", 16).into_font().color(&col),
                )))
                .map_err(draw_err)?;
            Ok(())
        };
        let q = |f: f64| sorted[((sorted.len() - 1) as f64 * f).round() as usize];
        mark(q(0.50), &format!("p50 {:.2}", q(0.50)), RGBColor(0, 128, 0))?;
        mark(q(0.95), &format!("p95 {:.2}", q(0.95)), RGBColor(200, 100, 0))?;
        if over > 0 {
            chart
                .draw_series(std::iter::once(Text::new(
                    format!("{over} 点 > {hi:.2}mm（已截断）"),
                    (hi * 0.02, ymax * 0.80),
                    ("sans-serif", 14).into_font().color(&BLACK.mix(0.6)),
                )))
                .map_err(draw_err)?;
        }
        root.present().map_err(draw_err)?;
    }
    save(&buf, W, H, path)
}

fn plot_map(
    path: &Path,
    mapped: &[na::Vector3<f64>],
    dist: &[f64],
    clean: &[bool],
    tris: &[Tri],
    upper: &[usize],
    font: &str,
) -> Result<()> {
    const W: u32 = 980;
    const H: u32 = 980;
    let mut buf = vec![255u8; (W * H * 3) as usize];
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in mapped {
        x0 = x0.min(p.x * 1000.0);
        x1 = x1.max(p.x * 1000.0);
        y0 = y0.min(p.y * 1000.0);
        y1 = y1.max(p.y * 1000.0);
    }
    let pad = 20.0;
    let (x0, x1, y0, y1) = (x0 - pad, x1 + pad, y0 - pad, y1 + pad);
    let cap = cap_of(dist);
    let mut sorted = dist.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    {
        let root = BitMapBackend::with_buffer(&mut buf, (W, H)).into_drawing_area();
        root.fill(&WHITE).map_err(draw_err)?;
        let mut chart = ChartBuilder::on(&root)
            .caption("绝对误差分布（俯视，mm）", (font, 26))
            .margin(20)
            .x_label_area_size(44)
            .y_label_area_size(52)
            .margin_right(96)
            .build_cartesian_2d(x0..x1, y0..y1)
            .map_err(draw_err)?;
        chart
            .configure_mesh()
            .x_desc("x (mm)")
            .y_desc("y (mm)")
            .draw()
            .map_err(draw_err)?;
        // STL 上表面网格（浅灰），给读者一个"工件轮廓"的参照
        for &i in upper {
            let t = &tris[i];
            let seg = vec![
                (t.a.x * 1000.0, t.a.y * 1000.0),
                (t.b.x * 1000.0, t.b.y * 1000.0),
                (t.c.x * 1000.0, t.c.y * 1000.0),
                (t.a.x * 1000.0, t.a.y * 1000.0),
            ];
            chart
                .draw_series(std::iter::once(PathElement::new(seg, RGBColor(205, 205, 205))))
                .map_err(draw_err)?;
        }
        // **飞点单独画**：被残差剔除的点是深度数据本身的坏点（反光/边缘深度混合），
        // 它们不参与拟合、不参与配准，却在误差图上看成一片红——和"曲面在那里不准"
        // 混在一起会让人误以为面算坏了。这里用空心灰圈标出，一眼能分开。
        let dirty: Vec<(f64, f64)> = mapped
            .iter()
            .zip(clean)
            .filter(|x| !x.1)
            .map(|(p, _)| (p.x * 1000.0, p.y * 1000.0))
            .collect();
        chart
            .draw_series(dirty.iter().map(|&(x, y)| Circle::new((x, y), 3, RGBColor(120, 120, 120).stroke_width(1))))
            .map_err(draw_err)?
            .label("已剔除（深度飞点，不参与拟合与配准）")
            .legend(|(x, y)| Circle::new((x, y), 3, RGBColor(120, 120, 120).stroke_width(1)));
        let pts: Vec<(f64, f64, f64)> = mapped
            .iter()
            .zip(dist)
            .zip(clean)
            .filter(|x| *x.1)
            .map(|((p, &d), _)| (p.x * 1000.0, p.y * 1000.0, d / cap))
            .collect();
        chart
            .draw_series(pts.iter().map(|&(x, y, t)| Circle::new((x, y), 2, err_color(t).filled())))
            .map_err(draw_err)?
            .label("参与拟合（颜色 = 到 STL 的误差）")
            .legend(|(x, y)| Circle::new((x, y), 2, err_color(0.7).filled()));
        // 色标
        let area = chart.plotting_area();
        for k in 0..120 {
            let v = k as f64 / 119.0;
            let yy = y0 + (y1 - y0) * v;
            let xs = x1 + (x1 - x0) * 0.045;
            let xe = x1 + (x1 - x0) * 0.085;
            area.draw(&Rectangle::new([(xs, yy), (xe, yy + (y1 - y0) / 130.0)], err_color(v).filled()))
                .map_err(draw_err)?;
        }
        chart
            .draw_series(std::iter::once(Text::new(
                format!("{cap:.1}mm"),
                (x1 + (x1 - x0) * 0.045, y1 - (y1 - y0) * 0.02),
                ("sans-serif", 15).into_font().color(&BLACK),
            )))
            .map_err(draw_err)?;
        chart
            .draw_series(std::iter::once(Text::new(
                "0",
                (x1 + (x1 - x0) * 0.045, y0 + (y1 - y0) * 0.01),
                ("sans-serif", 15).into_font().color(&BLACK),
            )))
            .map_err(draw_err)?;
        root.present().map_err(draw_err)?;
    }
    save(&buf, W, H, path)
}

fn plot_side(
    path: &Path,
    mapped: &[na::Vector3<f64>],
    dist: &[f64],
    clean: &[bool],
    tris: &[Tri],
    upper: &[usize],
    font: &str,
) -> Result<()> {
    const W: u32 = 980;
    const H: u32 = 640;
    let mut buf = vec![255u8; (W * H * 3) as usize];
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut z0, mut z1) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in mapped {
        x0 = x0.min(p.x * 1000.0);
        x1 = x1.max(p.x * 1000.0);
        z0 = z0.min(p.z * 1000.0);
        z1 = z1.max(p.z * 1000.0);
    }
    for &i in upper {
        let t = &tris[i];
        for v in [t.a, t.b, t.c] {
            z0 = z0.min(v.z * 1000.0);
            z1 = z1.max(v.z * 1000.0);
        }
    }
    let pad = 8.0;
    let (x0, x1, z0, z1) = (x0 - pad, x1 + pad, z0 - pad, z1 + pad);
    let cap = cap_of(dist);
    {
        let root = BitMapBackend::with_buffer(&mut buf, (W, H)).into_drawing_area();
        root.fill(&WHITE).map_err(draw_err)?;
        let mut chart = ChartBuilder::on(&root)
            .caption("绝对误差侧视叠合（x–z，mm）", (font, 26))
            .margin(20)
            .x_label_area_size(44)
            .y_label_area_size(60)
            .margin_right(96)
            .build_cartesian_2d(x0..x1, z0..z1)
            .map_err(draw_err)?;
        chart
            .configure_mesh()
            .x_desc("x (mm)")
            .y_desc("z (mm)")
            .draw()
            .map_err(draw_err)?;
        for &i in upper {
            let t = &tris[i];
            let seg = vec![
                (t.a.x * 1000.0, t.a.z * 1000.0),
                (t.b.x * 1000.0, t.b.z * 1000.0),
                (t.c.x * 1000.0, t.c.z * 1000.0),
                (t.a.x * 1000.0, t.a.z * 1000.0),
            ];
            chart
                .draw_series(std::iter::once(PathElement::new(seg, RGBColor(195, 195, 195))))
                .map_err(draw_err)?;
        }
        let dirty: Vec<(f64, f64)> = mapped
            .iter()
            .zip(clean)
            .filter(|x| !x.1)
            .map(|(p, _)| (p.x * 1000.0, p.z * 1000.0))
            .collect();
        chart
            .draw_series(dirty.iter().map(|&(x, z)| Circle::new((x, z), 2, RGBColor(120, 120, 120).stroke_width(1))))
            .map_err(draw_err)?;
        let pts: Vec<(f64, f64, f64)> = mapped
            .iter()
            .zip(dist)
            .zip(clean)
            .filter(|x| *x.1)
            .map(|((p, &d), _)| (p.x * 1000.0, p.z * 1000.0, d / cap))
            .collect();
        chart
            .draw_series(pts.iter().map(|&(x, z, t)| Circle::new((x, z), 2, err_color(t).filled())))
            .map_err(draw_err)?;
        let area = chart.plotting_area();
        for k in 0..120 {
            let v = k as f64 / 119.0;
            let yy = z0 + (z1 - z0) * v;
            let xs = x1 + (x1 - x0) * 0.045;
            let xe = x1 + (x1 - x0) * 0.085;
            area.draw(&Rectangle::new([(xs, yy), (xe, yy + (z1 - z0) / 130.0)], err_color(v).filled()))
                .map_err(draw_err)?;
        }
        chart
            .draw_series(std::iter::once(Text::new(
                format!("{cap:.1}mm"),
                (x1 + (x1 - x0) * 0.045, z1 - (z1 - z0) * 0.02),
                ("sans-serif", 15).into_font().color(&BLACK),
            )))
            .map_err(draw_err)?;
        root.present().map_err(draw_err)?;
    }
    save(&buf, W, H, path)
}

/// 色标满量程：取 P98，避免个别飞点把整张图压成一片蓝。
fn cap_of(dist: &[f64]) -> f64 {
    let mut v = dist.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = ((v.len() - 1) as f64 * 0.98).round() as usize;
    v[i.min(v.len() - 1)].max(0.2)
}

fn draw_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("绘图失败：{e}")
}

// ==========================================================================
// 数据读入（与 `_depth_offline_check` 同口径）
// ==========================================================================

fn load_intrinsics(path: &Path) -> Result<(CameraIntrinsics, String)> {
    #[derive(serde::Deserialize)]
    struct Meta {
        intrinsics: Option<Intr>,
        depth_width: Option<u32>,
        depth_height: Option<u32>,
    }
    #[derive(serde::Deserialize)]
    struct Intr {
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
    }
    let fallback = CameraIntrinsics {
        fx: 632.274_350_973_574_9,
        fy: 632.641_925_134_978_2,
        cx: 635.440_390_344_671_6,
        cy: 400.202_875_957_345_9,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok((fallback, "**兜底**（没读到 meta.json）".to_string()));
    };
    let m: Meta = serde_json::from_str(&text).with_context(|| format!("解析 {} 失败", path.display()))?;
    match m.intrinsics {
        Some(i) => Ok((
            CameraIntrinsics {
                fx: i.fx,
                fy: i.fy,
                cx: i.cx,
                cy: i.cy,
                k1: 0.0,
                k2: 0.0,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            },
            format!(
                "来自 {}（{}×{}）",
                path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
                m.depth_width.unwrap_or(0),
                m.depth_height.unwrap_or(0)
            ),
        )),
        None => Ok((fallback, "**兜底**（meta.json 里没有 intrinsics）".to_string())),
    }
}

#[allow(dead_code)]
fn apply_intrinsics(_cfg: &mut AppConfig, _k: CameraIntrinsics) -> Result<()> {
    Ok(())
}

fn list_frames(dir: &Path) -> Result<usize> {
    let mut n = 0usize;
    while dir.join(format!("frame_{n:03}.bin")).is_file() {
        n += 1;
    }
    Ok(n)
}

fn load_frame(dir: &Path, k: usize) -> Result<Frame> {
    let path = dir.join(format!("frame_{k:03}.bin"));
    let bytes = std::fs::read(&path).with_context(|| format!("读 {} 失败", path.display()))?;
    ensure!(bytes.len() % 2 == 0, "{} 字节数不是偶数", path.display());
    let n = bytes.len() / 2;
    let (w, h) = if n == 1280 * 800 {
        (1280u32, 800u32)
    } else if n == 640 * 480 {
        (640, 480)
    } else {
        anyhow::bail!("{}：{} 像素，既不匹配 1280×800 也不匹配 640×480", path.display(), n)
    };
    let mut depth: Vec<u16> = Vec::with_capacity(n);
    for c in bytes.chunks_exact(2) {
        depth.push(u16::from_le_bytes([c[0], c[1]]));
    }
    Ok(Frame {
        seq: k as u64,
        t_host: std::time::Instant::now(),
        gray: Vec::new(),
        w,
        h,
        depth: Some(depth),
        depth_w: w,
        depth_h: h,
        color: None,
    })
}

#[allow(dead_code)]
fn unused_import_guard(_: RangedCoordf64) {}
