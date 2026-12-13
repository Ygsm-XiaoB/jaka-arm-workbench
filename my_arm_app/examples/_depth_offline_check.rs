//! 离线对照：把**落盘的原始深度帧**喂进生产链路（`depth_cloud_from_frames` → `from_points`），
//! 在同一份数据上量出"链路贡献了多少误差"。
//!
//! # 为什么需要它
//!
//! 现场的 `3.2` 报 `rms 4.230~8.409mm`，而 MATLAB 侧同一批数据（`脚本/e6` / `e9`）算出
//! 主体 rms 1.54mm、相对 STL 2.35mm。两个数差 3 倍，但**不一定是算法差**——
//! 可能是口径不同（全场 vs 剔除后）、可能是分辨率口径不同（1280×800 的复制品 vs 640×400）、
//! 也可能是链路自己引入的。只有把**同一批 bin** 走一遍 Rust 链路，才能把这三种可能分开。
//!
//! 本工具不做任何算法：它只负责"读 bin → 造 `Frame` → 调生产函数 → 打印"。
//! 所有改动都发生在被调用的生产函数里，所以这里量到的就是生产链路本身。
//!
//! # 用法
//!
//! ```text
//! _depth_offline_check.exe <数据组目录> [选项]
//! ```
//!
//! | 选项 | 说明 |
//! | --- | --- |
//! | `--frames N` | 取 `frame_000..N-1`，默认 15（= `temporal_segments × frames_per_segment`） |
//! | `--intr <meta.json>` | 从 `meta.json` 读内参，默认 `<目录>/meta.json` |
//! | `--csv <路径>` | 把点云写成 `x,y,z`（米）供 MATLAB 对照 |
//! | `--shrink-sweep` | 额外跑收缩 0 / 1 / 2 / 5 / 8% 的对照（默认只跑配置值那一档） |
//! | `--no-shrink` | 强制收缩 0（覆盖配置） |
//! | `--jump <mm>` | 强制固定 jump（关掉自适应） |
//! | `--all` | 取目录里全部 `frame_*.bin` |
//!
//! # 位姿约定（**离线没有机械臂**）
//!
//! `t_b_ci = identity`、`t_b_p = identity`：于是 `h` = 到基准面的高度 = 相机深度本身。
//! 这正是离线数据该有的样子（相机垂直向下拍、基准面就是 z=0 平面），
//! 也让"域选择"只依赖相对落差、与手眼无关——手眼误差不参与这次对照。
//!
//! # 与 MATLAB 侧的口径对齐
//!
//! 两侧都报"全场 rms / 主体 rms（`|e|>3mm` 剔除）/ p50 / p95 / 离群率"，
//! 所以可以直接逐列比。注意本项目点云是**相机系**、MATLAB 是**基准面系**，
//! 两者只差一个整体位姿，对内残差没有影响；要比"相对 STL"必须另做配准（本工具不做）。

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use my_arm_app::config::{AppConfig, CameraIntrinsics};
use my_arm_app::vision::surface_scan::{depth_cloud_from_frames, from_points, print_fit};
use my_arm_app::vision::{Frame, Iso};

fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        println!("{}", HELP);
        return Ok(());
    }
    let dir = PathBuf::from(&args[0]);
    ensure!(dir.is_dir(), "不是目录：{}", dir.display());

    let mut opt = Opt::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                opt.frames = args.get(i).context("--frames 缺参数")?.parse()?;
            }
            "--intr" => {
                i += 1;
                opt.intr = Some(PathBuf::from(args.get(i).context("--intr 缺参数")?));
            }
            "--csv" => {
                i += 1;
                opt.csv = Some(PathBuf::from(args.get(i).context("--csv 缺参数")?));
            }
            "--shrink-sweep" => opt.shrink_sweep = true,
            "--hist" => opt.hist = true,
            "--no-shrink" => opt.shrink = Some(0.0),
            "--jump" => {
                i += 1;
                opt.jump = Some(args.get(i).context("--jump 缺参数")?.parse()?);
            }
            "--all" => opt.frames = usize::MAX,
            other => anyhow::bail!("不认识的选项：{other}（用 --help 看用法）"),
        }
        i += 1;
    }

    // ---- 1) 读内参（默认从 meta.json，缺失则用 Gemini 305 的实测值兜底）----
    let intr_path = opt.intr.clone().unwrap_or_else(|| dir.join("meta.json"));
    let (intr, meta_desc) = load_intrinsics(&intr_path)?;
    println!("[离线] 数据组：{}", dir.display());
    println!(
        "[离线] 内参：{meta_desc} fx={:.2} fy={:.2} cx={:.2} cy={:.2}",
        intr.fx, intr.fy, intr.cx, intr.cy
    );

    // ---- 2) 按顺序读帧 ----
    let n = list_frames(&dir)?.min(if opt.frames == usize::MAX { usize::MAX } else { opt.frames });
    ensure!(n > 0, "目录里没有 frame_*.bin：{}", dir.display());
    let mut frames: Vec<Frame> = Vec::with_capacity(n);
    for k in 0..n {
        frames.push(load_frame(&dir, k)?);
    }
    let (dw, dh) = (frames[0].depth_w, frames[0].depth_h);
    ensure!(
        frames.iter().all(|f| f.depth_w == dw && f.depth_h == dh),
        "各帧尺寸不一致（相机中途改流？）：预期 {dw}×{dh}"
    );
    println!("[离线] 读到 {n} 帧，源深度 {dw}×{dh}（0.1mm/码，0=无效）");

    // ---- 3) 构造配置：只设本链路要用的字段 ----
    let mut base = AppConfig::default();
    base.vision.calib_done = true;
    base.vision.camera.intrinsics = Some(intr);
    // 离线无机械臂：手眼给单位阵即可（本链路只用 `t_b_ci`，`to_flange` 只是过闸用）
    base.vision.camera.to_flange = Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    // 诊断 PNG 落到数据组旁边的临时目录，不污染项目的 `vision_calib/`
    let diag = dir.join("_offline_diag");
    std::fs::create_dir_all(&diag)?;
    base.paths.vision_calib_dir = diag.to_string_lossy().to_string();
    if let Some(s) = opt.shrink {
        base.vision.camera.depth.domain_shrink_frac = s;
    }
    if let Some(j) = opt.jump {
        base.vision.camera.depth.scan_step_jump_auto = false;
        base.vision.camera.depth.scan_step_jump_mm = j;
    }

    // 离线位姿：相机系 = 基座系 = 基准面系，于是 `h` 就是深度本身
    let t_b_ci = Iso::identity();
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

    // ---- 4) 跑链路 ----
    let cfg_shrink = base.vision.camera.depth.domain_shrink_frac;
    let cfg_jump_auto = base.vision.camera.depth.scan_step_jump_auto;
    println!(
        "[离线] 配置：收缩 {:.1}%、jump {}（上限 {:.1}mm）、窗口 {}px、{n} 帧",
        100.0 * cfg_shrink,
        if cfg_jump_auto {
            "自适应".to_string()
        } else {
            format!("固定 {:.1}mm", base.vision.camera.depth.scan_step_jump_mm)
        },
        base.vision.camera.depth.scan_step_jump_mm,
        base.vision.camera.depth.scan_step_window_px,
    );

    let (surface, points) = run_chain(&base, &frames, t_b_ci, t_b_p, opt.csv.as_deref())?;
    // ---- 5) 收缩率对照 ----
    if opt.shrink_sweep {
        println!();
        println!("== 收缩率对照（同一批帧，只改 `domain_shrink_frac`）==");
        println!(
            "{:>6}  {:>7}  {:>8}  {:>8}  {:>8}  {:>8}  {:>7}  {:>7}",
            "收缩", "点数", "全场rms", "主体rms", "p50", "p95", "离群率", "面片数"
        );
        for f in [0.0_f64, 0.01, 0.02, 0.05, 0.08] {
            let mut c = base.clone();
            c.vision.camera.depth.domain_shrink_frac = f;
            match run_chain_quiet(&c, &frames, t_b_ci, t_b_p) {
                Ok(s) => {
                    let p = &s.patches[0].fit;
                    println!(
                        "{:>5.1}%  {:>7}  {:>8.3}  {:>8.3}  {:>8.3}  {:>8.3}  {:>6.1}%  {:>7}",
                        100.0 * f,
                        p.n,
                        p.rms_mm,
                        p.rms_body_mm,
                        p.p50_mm,
                        p.p95_mm,
                        100.0 * p.outlier_frac,
                        s.patches.len()
                    );
                }
                Err(e) => println!("{:>5.1}%  ——失败：{e:#}", 100.0 * f),
            }
        }
        println!("（对照的是**生产链路**：域选择 + 反投影 + 迭代剔除 + 拟合，与现场同一份代码）");
    }

    // ---- 6) 点云分布诊断：域内是不是混了两层（工件 + 桌面）----
    if opt.hist {
        print_depth_layers(&points);
    }

    // ---- 7) 与 MATLAB 侧的口径提示 ----
    println!();
    println!("== 怎么读这组数 ==");
    println!("· 全场 rms 含边缘飞点；**主体 rms**（|e|>3mm 剔除）才是识别可用精度。");
    println!("· 两者差 2 倍以上且离群率 >20% ⇒ 面形被不可信点主导，加帧/加密度压不下去。");
    println!("· 本工具是**相机系**口径；MATLAB 的 `e7/e9` 是**基准面系 + ICP 到 STL**，");
    println!("  两者差一个整体位姿，对内残差（rms/p50/p95）可直接比，对绝对偏差不可直接比。");
    if let Some(p) = opt.csv.as_deref() {
        println!("· 点云已写：{}（x,y,z 米，相机系；MATLAB 可用 `load` + `pcwrite` 读）", p.display());
        println!("  `surface` 统计：{} 点，{} 片", points.len(), surface.patches.len());
    }
    Ok(())
}

/// 一档配置跑一遍：取帧闭包按顺序吐帧（**用完即弃**，每次重来都从头取，
/// 保证各档对照的是同一批帧、同一条时序）。
fn run_chain(
    cfg: &AppConfig,
    frames: &[Frame],
    t_b_ci: Iso,
    t_b_p: [f64; 7],
    csv: Option<&Path>,
) -> Result<(my_arm_app::planning::surface::Surface, Vec<nalgebra::Vector3<f64>>)> {
    let mut k = 0usize;
    let scan = depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        None,
        || {
            let f = frames.get(k).cloned();
            if f.is_some() {
                k += 1;
            }
            f
        },
        || {},
    )?;
    let s = from_points(&scan.points, t_b_p, "plane_offline", "offline", "depth")?;
    print_fit(&s);
    if let Some(p) = csv {
        write_csv(p, &scan.points)?;
    }
    Ok((s, scan.points))
}

/// 静默版（对照表用）：不打印链路日志，只要 `Surface`。
fn run_chain_quiet(
    cfg: &AppConfig,
    frames: &[Frame],
    t_b_ci: Iso,
    t_b_p: [f64; 7],
) -> Result<my_arm_app::planning::surface::Surface> {
    let mut k = 0usize;
    let scan = depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        None,
        || {
            let f = frames.get(k).cloned();
            if f.is_some() {
                k += 1;
            }
            f
        },
        || {},
    )?;
    from_points(&scan.points, t_b_p, "plane_offline", "offline", "depth")
}

/// 点云**层数诊断**：域内是不是只含工件，还是把桌面/背景也圈了进来。
///
/// 判据用 Otsu（最大类间方差）把 z 一分二：
/// - 两层均值差很小（< 3mm）⇒ 单层，域是干净的；
/// - 两层差 > 10mm 且小类占比 > 15% ⇒ **域内混了两层**。这时二次面 / NURBS 面对的是
///   "两个不同高度的面拼在一起"，全场 `rms` 必然大（实测 7~9mm），而主体 `rms` 仍小
///   （1.5mm 左右）——这正是"全场 rms 是主体 5 倍"的物理来源，不是坏点，也不是拟合算法。
///   此时加帧、加控制点、加剔除都不会有改善：**要先修域**。
fn print_depth_layers(pts: &[nalgebra::Vector3<f64>]) {
    if pts.len() < 100 {
        println!("[诊断] 点数太少（{}），不做层数分析", pts.len());
        return;
    }
    let mut z: Vec<f64> = pts.iter().map(|p| p.z * 1000.0).collect();
    z.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |f: f64| -> f64 {
        let i = ((z.len() - 1) as f64 * f).round() as usize;
        z[i.min(z.len() - 1)]
    };
    // Otsu：在 z 的等宽直方图上找最大类间方差的阈值
    let (lo, hi) = (z[0], z[z.len() - 1]);
    let bins = 256usize;
    let scale = (bins as f64 - 1.0) / (hi - lo).max(1e-9);
    let mut h = vec![0usize; bins];
    for &v in &z {
        h[(((v - lo) * scale).round() as usize).min(bins - 1)] += 1;
    }
    let total = z.len() as f64;
    let (mut sum_all, mut best_var, mut thr) = (0.0_f64, -1.0_f64, lo);
    for (i, &c) in h.iter().enumerate() {
        sum_all += i as f64 * c as f64;
    }
    let (mut w0, mut sum0) = (0.0_f64, 0.0_f64);
    for (i, &c) in h.iter().enumerate() {
        w0 += c as f64;
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 == 0.0 {
            break;
        }
        sum0 += i as f64 * c as f64;
        let m0 = sum0 / w0;
        let m1 = (sum_all - sum0) / w1;
        let var = w0 * w1 * (m0 - m1) * (m0 - m1);
        if var > best_var {
            best_var = var;
            thr = lo + i as f64 / scale;
        }
    }
    let low: Vec<f64> = z.iter().copied().filter(|&v| v <= thr).collect();
    let high: Vec<f64> = z.iter().copied().filter(|&v| v > thr).collect();
    println!();
    println!("== 点云分层诊断（域内是否只含工件）==");
    println!(
        "  z 分位：P2 {:.1} / P25 {:.1} / P50 {:.1} / P75 {:.1} / P98 {:.1} mm（跨度 {:.1}）",
        q(0.02),
        q(0.25),
        q(0.5),
        q(0.75),
        q(0.98),
        q(0.98) - q(0.02)
    );
    if low.is_empty() || high.is_empty() {
        println!("  Otsu 只分出一层（域内单峰）");
        return;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (m_low, m_high) = (mean(&low), mean(&high));
    let frac_low = low.len() as f64 / z.len() as f64;
    let gap = (m_high - m_low).abs();
    let minor = frac_low.min(1.0 - frac_low);
    println!(
        "  Otsu 阈值 {thr:.1}mm → 近层 {} 点（{:.1}%，均值 {m_low:.1}mm）/ 远层 {} 点（{:.1}%，均值 {m_high:.1}mm），差 {gap:.1}mm",
        low.len(),
        100.0 * frac_low,
        high.len(),
        100.0 * (1.0 - frac_low)
    );
    if gap > 10.0 && minor > 0.15 {
        // 双峰有两种来源，必须分开：工件本身就是鞍形/双层面，或域里混了背景。
        // 判别用 z 与 (x² − y²) 的相关系数：鞍形/抛物面会让 |r| 接近 1，
        // 而"混了背景"是两团在空间上分开的点，z 与这个二次型没有关系（r ≈ 0）。
        let n = pts.len() as f64;
        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
        for p in pts {
            sx += p.x;
            sy += p.y;
            sz += p.z;
        }
        let (mx, my, mz) = (sx / n, sy / n, sz / n);
        let (mut sxy, mut szz, mut s2zz) = (0.0_f64, 0.0_f64, 0.0_f64);
        for p in pts {
            let q = (p.x * p.x - p.y * p.y) * 1e6; // 1/m² → 1/mm² 量级
            let dz = (p.z - mz) * 1000.0;
            let dq = q - (mx * mx - my * my) * 1e6;
            sxy += dq * dz;
            szz += dz * dz;
            s2zz += dq * dq;
        }
        let r = if szz > 1e-12 && s2zz > 1e-12 {
            sxy / (szz.sqrt() * s2zz.sqrt())
        } else {
            0.0
        };
        println!("  z 与 (x²−y²) 的相关系数 r = {r:.3}（|r|→1 = 鞍形/抛物面形状主导；→0 = 与二次型无关）");
        if r.abs() > 0.7 {
            println!(
                "  ⇒ **工件形状本身是双峰**（鞍形 / 抛物面），不是域污染。\
                 z 跨度 {:.1}mm 是工件的真实起伏；全场 rms 大是因为坏点把二次面拉偏，\
                 不是「多个面拼在一起」。",
                q(0.98) - q(0.02)
            );
        } else {
            println!(
                "  ⚠ **域内混了两层**：小类占 {:.0}%、两层相差 {gap:.1}mm、且 z 与二次型无关——\
                 域把背景/桌面圈进来了。这时全场 rms 必然大（两层面拼一张面）、主体 rms 仍小；\
                 加帧 / 加控制点 / 剔除都**不会改善**，要先修域（调 jump、调窗口、或人工限定域）。",
                100.0 * minor
            );
        }
    } else if gap > 3.0 {
        println!(
            "  两层差 {gap:.1}mm、小类 {:.0}%：接近分层边缘，值得再看诊断图",
            100.0 * minor
        );
    } else {
        println!("  单层（两层差 {gap:.1}mm < 3mm）：域内是同一张面");
    }
}

struct Opt {
    frames: usize,
    intr: Option<PathBuf>,
    csv: Option<PathBuf>,
    shrink_sweep: bool,
    shrink: Option<f64>,
    jump: Option<f64>,
    hist: bool,
}

impl Default for Opt {
    fn default() -> Self {
        Self {
            frames: 15,
            intr: None,
            csv: None,
            shrink_sweep: false,
            shrink: None,
            jump: None,
            hist: false,
        }
    }
}

const HELP: &str = "\
深度离线对照：把落盘的原始深度帧喂进生产链路（3.2 建面），量链路本身的贡献。

用法：
  _depth_offline_check.exe <数据组目录> [选项]

选项：
  --frames N          取 frame_000..N-1（默认 15）
  --all               取目录里全部 frame_*.bin
  --intr <meta.json>  读内参的 JSON（默认 <目录>/meta.json）
  --csv <路径>        导出点云 x,y,z（米，相机系）
  --shrink-sweep      额外跑收缩 0/1/2/5/8% 的对照
  --hist              打印点云分层诊断（域内是否混了工件 + 桌面两层）
  --no-shrink         强制收缩 0（覆盖 config.json）
  --jump <mm>         强制固定 jump（关掉自适应）
  -h, --help          本帮助
";

/// 从 `meta.json` 读内参；读不到就用 Gemini 305 的实测值（1280×800 口径）。
fn load_intrinsics(path: &Path) -> Result<(CameraIntrinsics, String)> {
    #[derive(serde::Deserialize)]
    struct Meta {
        intrinsics: Option<Intr>,
        depth_width: Option<u32>,
        depth_height: Option<u32>,
        depth_unit_mm: Option<f64>,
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
        Some(i) => {
            let intr = CameraIntrinsics {
                fx: i.fx,
                fy: i.fy,
                cx: i.cx,
                cy: i.cy,
                k1: 0.0,
                k2: 0.0,
                p1: 0.0,
                p2: 0.0,
                k3: 0.0,
            };
            let desc = format!(
                "来自 {}（{}×{}，{}mm/码）",
                path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
                m.depth_width.unwrap_or(0),
                m.depth_height.unwrap_or(0),
                m.depth_unit_mm.unwrap_or(0.1)
            );
            Ok((intr, desc))
        }
        None => Ok((fallback, "**兜底**（meta.json 里没有 intrinsics）".to_string())),
    }
}

/// 目录里 `frame_*.bin` 的个数（按文件名序号连续这一段计数）。
fn list_frames(dir: &Path) -> Result<usize> {
    let mut n = 0usize;
    while dir.join(format!("frame_{n:03}.bin")).is_file() {
        n += 1;
    }
    Ok(n)
}

/// 读一帧 bin（uint16 小端、行优先）。
///
/// `w`/`h` 设成**与深度同尺寸**：本链路按"深度像素 → 彩色像素"的比例映射反投影，
/// 两者相等时系数为 1（离线没有彩色图，这是唯一自洽的填法）。
/// `gray` 留空：`depth_cloud_from_frames` 只在 `gray` 非空时才缓存帧、跑粗识别掩膜，
/// 离线没有彩色，正好跳过那一步（其余步骤与现场完全一致）。
fn load_frame(dir: &Path, k: usize) -> Result<Frame> {
    let path = dir.join(format!("frame_{k:03}.bin"));
    let bytes = std::fs::read(&path).with_context(|| format!("读 {} 失败", path.display()))?;
    ensure!(bytes.len() % 2 == 0, "{} 字节数不是偶数", path.display());
    let n = bytes.len() / 2;
    // 1280×800 是 Gemini 305 对齐后的大小；也接受 640×480（原生）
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

/// 点云写 CSV（米）：`x,y,z`，无表头——MATLAB `load` 直接得到 N×3。
fn write_csv(path: &Path, pts: &[nalgebra::Vector3<f64>]) -> Result<()> {
    let mut f = std::fs::File::create(path).with_context(|| format!("创建 {} 失败", path.display()))?;
    for p in pts {
        writeln!(f, "{:.6},{:.6},{:.6}", p.x, p.y, p.z)?;
    }
    Ok(())
}
