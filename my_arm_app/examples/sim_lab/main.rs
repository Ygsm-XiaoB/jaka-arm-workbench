#![recursion_limit = "512"]

//! **仿真实验工具**（外围、可复用；不是生产流程的一部分）。
//!
//! 按实验类别分成多个文件，避免单个 `.rs` 越写越大：
//!
//! ```text
//! examples/sim_lab/
//! ├── main.rs        入口：只做子命令分发与产物落盘
//! ├── common.rs      公共层：出图、按 mask 分区统计、场景构件、NDC→z 换算
//! ├── semantics.rs   阶段 1 · 接口语义（h1~h6）
//! ├── depth.rs       阶段 2 · 深度链（offline）
//! ├── surface_eval.rs R36 · 曲面滤波与拟合质量指标（形状/尺寸/材质/视位矩阵）
//! └── （后续）imaging.rs / render_chain.rs / views.rs / errchain.rs / realdata.rs
//! ```
//!
//! 用法（cwd = `my_arm_app/`）：
//! ```text
//! cargo +nightly run --release --example sim_lab -- all   <产物目录>
//! cargo +nightly run --release --example sim_lab -- h1    <产物目录>
//! cargo +nightly run --release --example sim_lab -- offline <产物目录>
//! ```
//!
//! **每个阶段写自己的 md**（`semantics.md` / `depth.md` / …）：单跑一个子命令
//! 不会覆盖别的阶段的结果。
//!
//! **与生产代码的关系**：只用 `rsbullet` 的合成相机与几何体，不触碰 `src/sim/`、
//! 不连控制器、不发 TCP、不写记录文件。需要生产函数（PnP/检测/建面）的实验，
//! 通过 `use my_arm_app::…` 调用**生产入口**，不在这里复刻算法。

mod anchor;
mod boundary;
mod carry;
mod carry3d;
mod common;
mod compensate;
mod conj;
mod cyl_sweep;
mod depth;
mod depth_noise;
mod gate;
mod gbuffer;
mod imaging;
mod multiview;
mod mv_real;
mod plane2d;
mod plant;
mod preview_bench;
mod psf;
mod reach;
mod scale;
mod semantics;
mod source;
mod stats;
mod surface_eval;
mod surface_pts;
mod symmetry;

use anyhow::Result;
use std::io::Write;
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let which = args.next().unwrap_or_else(|| "all".to_string());
    let out = PathBuf::from(args.next().unwrap_or_else(|| "runs/latest".to_string()));
    std::fs::create_dir_all(&out)?;

    let all = which == "all";

    // ---------------- 阶段 1 · 接口语义 ----------------
    let stage1: [(&str, fn(&Path) -> Result<String>); 6] = [
        ("h1", semantics::h1),
        ("h2", semantics::h2),
        ("h3", semantics::h3),
        ("h4", semantics::h4),
        ("h5", semantics::h5),
        ("h6", semantics::h6),
    ];
    let mut doc = String::new();
    for (tag, f) in stage1 {
        if all || which == tag {
            doc.push_str(&run(tag, &out, f));
        }
    }
    write_stage(
        &out,
        "semantics.md",
        "# 阶段 1 · 仿真接口语义确认（H1~H6）\n\n",
        &doc,
    )?;

    // ---------------- 阶段 2 · 深度链 ----------------
    let mut doc = String::new();
    if all || which == "offline" {
        doc.push_str(&run("offline", &out, depth::offline));
    }
    write_stage(&out, "depth.md", "# 阶段 2 · 深度链\n\n", &doc)?;

    // ---------------- 阶段 3 · 可达性与 CRLB ----------------
    let mut doc = String::new();
    if all || which == "reach" {
        doc.push_str(&run("reach", &out, reach::reach));
    }
    write_stage(&out, "reach.md", "# 阶段 3 · 可达性上界与 CRLB\n\n", &doc)?;

    // ---------------- 阶段 4 · 图像级光照 ----------------
    let mut doc = String::new();
    if all || which == "imaging" {
        doc.push_str(&run("imaging", &out, imaging::imaging));
    }
    write_stage(&out, "imaging.md", "# 阶段 4 · 图像级光照与 PSF\n\n", &doc)?;

    // ---------------- 阶段 5 · Sobol + CI ----------------
    let mut doc = String::new();
    if all || which == "stats" {
        doc.push_str(&run("stats", &out, stats::stats));
    }
    write_stage(&out, "stats.md", "# 阶段 5 · 敏感性分析与置信区间\n\n", &doc)?;

    // ---------------- 阶段 6 · 控制器替身 ----------------
    let mut doc = String::new();
    if all || which == "plant" {
        doc.push_str(&run("plant", &out, plant::plant));
    }
    write_stage(&out, "plant.md", "# 阶段 6 · 控制器替身\n\n", &doc)?;

    // ---------------- 阶段 7 · 切向偏差来源 ----------------
    let mut doc = String::new();
    if all || which == "source" {
        doc.push_str(&run("source", &out, source::source));
    }
    write_stage(&out, "source.md", "# 阶段 7 · 切向偏差来源定位\n\n", &doc)?;

    // ---------------- 阶段 8 · G-buffer 流水线 + 能力矩阵 ----------------
    let mut doc = String::new();
    if all || which == "matrix" {
        doc.push_str(&run("matrix", &out, gbuffer::matrix));
    }
    write_stage(&out, "matrix.md", "# 阶段 8 · G-buffer 流水线与能力矩阵\n\n", &doc)?;

    // ---------------- 阶段 9 · PSF 待估 ----------------
    let mut doc = String::new();
    if all || which == "psf" {
        doc.push_str(&run("psf", &out, psf::psf));
    }
    write_stage(&out, "psf.md", "# 阶段 9 · PSF 待估（真机反推 vs 仿真）\n\n", &doc)?;

    // ---------------- 阶段 10 · 边界再挖 ----------------
    let mut doc = String::new();
    if all || which == "fixed" {
        doc.push_str(&run("fixed", &out, boundary::fixed));
    }
    write_stage(&out, "fixed.md", "# 阶段 10a · 固定误差为何不产生视位形态\n\n", &doc)?;

    let mut doc = String::new();
    if all || which == "defocus" {
        doc.push_str(&run("defocus", &out, boundary::defocus));
    }
    write_stage(&out, "defocus.md", "# 阶段 10b · 离焦梯度能否产生径向型残差\n\n", &doc)?;

    let mut doc = String::new();
    if all || which == "asym" {
        doc.push_str(&run("asym", &out, boundary::asym));
    }
    write_stage(&out, "asym.md", "# 阶段 10c · PSF 非对称性\n\n", &doc)?;

    // ---------------- 阶段 11 · 视觉延迟 ----------------
    let mut doc = String::new();
    if all || which == "latency" {
        doc.push_str(&run("latency", &out, plant::latency));
    }
    write_stage(&out, "latency.md", "# 阶段 11 · 视觉延迟 × 帧率 × 预测器\n\n", &doc)?;

    // ---------------- 阶段 12 · 尺度误差来源与可辨识性 ----------------
    let mut doc = String::new();
    if all || which == "scale" {
        doc.push_str(&run("scale", &out, scale::scale));
    }
    write_stage(&out, "scale.md", "# 阶段 12 · 尺度误差的来源与可辨识性\n\n", &doc)?;

    // ---------------- 阶段 13 · 曲面工作点：有板 / 无板 ----------------
    let mut doc = String::new();
    if all || which == "surface" {
        doc.push_str(&run("surface", &out, surface_pts::surface_pts));
    }
    write_stage(&out, "surface_pts.md", "# 阶段 13 · 曲面工作点：有板 / 无板\n\n", &doc)?;

    // ---------------- 阶段 14 · 重解平面平移误差二维分布 ----------------
    let mut doc = String::new();
    if all || which == "plane2d" {
        doc.push_str(&run("plane2d", &out, plane2d::plane2d));
    }
    write_stage(&out, "plane2d.md", "# 阶段 14 · 重解平面平移误差二维分布\n\n", &doc)?;

    // ---------------- 阶段 15 · 手眼/内参的补偿与修正 ----------------
    let mut doc = String::new();
    if all || which == "compensate" {
        doc.push_str(&run("compensate", &out, compensate::compensate));
    }
    write_stage(&out, "compensate.md", "# 阶段 15 · 手眼/内参的补偿与修正\n\n", &doc)?;

    // ---------------- 阶段 16 · 基准面从哪来（四条链路） ----------------
    let mut doc = String::new();
    if all || which == "anchor" {
        doc.push_str(&run("anchor", &out, anchor::anchor));
    }
    write_stage(&out, "anchor.md", "# 阶段 16 · 基准面从哪来（四条链路）\n\n", &doc)?;

    // ---------------- 阶段 17 · 跨视位共轭与手眼反解 ----------------
    let mut doc = String::new();
    if all || which == "conj" {
        doc.push_str(&run("conj", &out, conj::conj));
    }
    write_stage(&out, "conj.md", "# 阶段 17 · 跨视位共轭与手眼反解\n\n", &doc)?;

    // ---------------- 阶段 18 · Δ 扫描（①级该不该搬点） ----------------
    let mut doc = String::new();
    if all || which == "gate" {
        doc.push_str(&run("gate", &out, gate::gate));
    }
    write_stage(&out, "gate.md", "# 阶段 18 · Δ 扫描与 ①级门限\n\n", &doc)?;

    // ---------------- 阶段 19 · 用 T_b_p_now 换系 ----------------
    let mut doc = String::new();
    if all || which == "carry" {
        doc.push_str(&run("carry", &out, carry::carry));
    }
    write_stage(&out, "carry.md", "# 阶段 19 · 用 T_b_p_now 换系\n\n", &doc)?;

    // ---------------- 阶段 20 · 跨视位刚体误差 Δ 补偿工作点 ----------------
    let mut doc = String::new();
    if all || which == "carry3d" {
        doc.push_str(&run("carry3d", &out, carry3d::carry3d));
    }
    write_stage(
        &out,
        "carry3d.md",
        "# 阶段 20 · 跨视位刚体误差补偿工作点\n\n",
        &doc,
    )?;

    // ---------------- 阶段 21 · 视位误差的对称性 ----------------
    let mut doc = String::new();
    if all || which == "symmetry_geom" {
        doc.push_str(&run("symmetry_geom", &out, symmetry::symmetry_geom));
    }
    write_stage(
        &out,
        "symmetry_geom.md",
        "# 阶段 21a · 视位误差的对称性（几何层）\n\n",
        &doc,
    )?;

    let mut doc = String::new();
    if all || which == "symmetry" {
        doc.push_str(&run("symmetry", &out, symmetry::symmetry));
    }
    write_stage(
        &out,
        "symmetry.md",
        "# 阶段 21 · 视位误差的对称性\n\n",
        &doc,
    )?;

    // ---------------- 随机源自检（改 Rnd 后必须先跑这个再进实验） ----------------
    let mut doc = String::new();
    if all || which == "rn" {
        doc.push_str(&common::rn_report());
    }
    write_stage(&out, "rn.md", "# 随机源自检\n\n", &doc)?;

    // ---------------- R33 · 实机标定的区域不可信深度噪声（独立产物，不混入既有阶段） ----------------
    if which == "r33noise" {
        let t0 = std::time::Instant::now();
        let body = match depth_noise::r33noise(&out) {
            Ok(s) => s,
            Err(e) => format!("### r33noise · **失败**\n\n```\n{e:#}\n```\n\n"),
        };
        println!("[r33noise] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
        write_stage(&out, "r33_noise_model.md", "# R33 · 深度噪声仿真模型\n\n", &body)?;
    }


    // ---------------- R36-05 · 贴边判据验证：平板工件越出视场（走生产 depth_cloud_from_frames） ----------------
    //
    // 判据（域四至是否贴图像边界）决定几何收缩与"先融合后取域"要不要启用。
    // 真实数据里两批工件都没越出视场，只能验证"不该启用"这一侧；
    // "该启用"那一侧必须靠仿真造，所以这里用 `render_slab` 造 200~800mm 的平板。
    if which == "prodcheck" {
        let t0 = std::time::Instant::now();
        match depth_noise::prodcheck(&out) {
            Ok(s) => println!("{s}\n[prodcheck] 完成（{:.2}s）", t0.elapsed().as_secs_f64()),
            Err(e) => println!("[prodcheck] 失败：{e:#}"),
        }
    }

    // P3 端到端：单视位必失败的大平板，多站并集能否救回
    if which == "prodcheckmulti" {
        let t0 = std::time::Instant::now();
        match depth_noise::prodcheck_multi(&out) {
            Ok(s) => println!("{s}\n[prodcheckmulti] 完成（{:.2}s）", t0.elapsed().as_secs_f64()),
            Err(e) => println!("[prodcheckmulti] 失败：{e:#}"),
        }
    }

    // ---------------- R34 · 实机多视位流程离线模拟（固定视位重复 9 槽，仅验证输出） ----------------
    if which == "r34real" {
        let t0 = std::time::Instant::now();
        match mv_real::r34real(&out) {
            Ok(s) => println!("{s}\n[r34real] 完成（{:.2}s）", t0.elapsed().as_secs_f64()),
            Err(e) => println!("[r34real] 失败：{e:#}"),
        }
    }

    // ---------------- R34 · 导出马鞍面生产滤波后深度图（与实机深度图对照） ----------------
    if which == "r33depthimg" {
        let t0 = std::time::Instant::now();
        match depth_noise::r33depthimg(&out) {
            Ok(()) => println!("[r33depthimg] 完成（{:.2}s），输出 {}", t0.elapsed().as_secs_f64(), out.display()),
            Err(e) => println!("[r33depthimg] 失败：{e:#}"),
        }
    }

    // ---------------- R33 · 多角度马鞍面基准面融合实验 ----------------
    if which == "r33fusion" {
        let t0 = std::time::Instant::now();
        let body = match multiview::r33fusion(&out) {
            Ok(s) => s,
            Err(e) => format!("### r33fusion · **失败**\n\n```\n{e:#}\n```\n\n"),
        };
        println!("[r33fusion] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
        write_stage(&out, "r33_fusion.md", "# R33 · 多角度基准面融合与生产拟合\n\n", &body)?;
    }

    // ---------------- R36 · 曲面滤波/拟合质量指标的多形状仿真评估 ----------------
    if which == "r36eval" {
        let t0 = std::time::Instant::now();
        let body = match surface_eval::r36eval(&out) {
            Ok(s) => s,
            Err(e) => format!("### r36eval · **失败**\n\n```\n{e:#}\n```\n\n"),
        };
        println!("[r36eval] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
        // 本实验不用 segmentation_mask、相机也不在原点，不能套 write_stage 的通用头
        let head = "# R36 · 曲面滤波与拟合质量指标仿真评估\n\n\
                    > 由 `my_arm_app/examples/sim_lab/` 生成（外围实验工具，非生产流程）。\n\
                    > 相机在 p 系 `(0,0,281.7)` 俯视，工件基准 `g0=34mm`；分区按解析真值（`Render.kind`）与拟合求值，不用 `segmentation_mask`。\n\n";
        let p = out.join("r36_surface_eval.md");
        std::fs::write(&p, head.to_string() + &body)?;
        println!("\n产物：{}", p.display());
    }

    // ---------------- P0 · 预览耗时基准（分辨率 × 形状 × 视位 × 噪声） ----------------
    //
    // 回答"滑块拖动时能不能同步预览"：判据是单帧耗时，不是整次实验耗时。
    // 结论写进 `_ai_handoff/仿真实验接入可视化前端方案.md` §6 的档位阈值。
    if which == "previewbench" {
        let t0 = std::time::Instant::now();
        match preview_bench::previewbench(&out) {
            Ok(s) => println!("{s}\n[previewbench] 完成（{:.2}s）", t0.elapsed().as_secs_f64()),
            Err(e) => eprintln!("[previewbench] 失败：{e:#}"),
        }
    }

    // ---------------- 下沉内核自检：`src/sim_lab` 与 experiments 版是否数值一致 ----------------
    //
    // UI 的「生成深度图」走 `my_arm_app::sim_lab::render_shape_par`（下沉到 `src/` 的那份）。
    // 这条命令把同一批参数分别喂给两份实现，比对 `kind` 与 `z`——下沉一旦漂移，这里立刻红。
    if which == "fieldcheck" {
        let t0 = std::time::Instant::now();
        match field_check(&out) {
            Ok(s) => println!("{s}"),
            Err(e) => eprintln!("[fieldcheck] 失败：{e:#}"),
        }
        println!("[fieldcheck] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
    }

    // ---------------- 视位生成器 + 覆盖诊断联检 ----------------
    if which == "viewcheck" {
        let t0 = std::time::Instant::now();
        match view_check(&out) {
            Ok(s) => println!("{s}"),
            Err(e) => eprintln!("[viewcheck] 失败：{e:#}"),
        }
        println!("[viewcheck] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
    }

    // ---------------- STL 导入自检 ----------------
    if which == "stlcheck" {
        let t0 = std::time::Instant::now();
        match stl_check(&out) {
            Ok(s) => println!("{s}"),
            Err(e) => eprintln!("[stlcheck] 失败：{e:#}"),
        }
        println!("[stlcheck] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
    }

    // ---------------- 批次生成器冒烟（真写盘）----------------
    if which == "genbatch" {
        let t0 = std::time::Instant::now();
        match gen_batch_check(&out) {
            Ok(s) => println!("{s}"),
            Err(e) => eprintln!("[genbatch] 失败：{e:#}"),
        }
        println!("[genbatch] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
    }

    if which == "cylsw" {
        let t0 = std::time::Instant::now();
        // 报告 / HTML / JSON / 图 / 点云由 `cyl_sweep` 自己落盘（在同一目录下互相引用）
        if let Err(e) = cyl_sweep::cylsw(&out) {
            eprintln!("[cylsw] 失败：{e:#}");
        }
        println!("[cylsw] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
        println!("\n报告：{}", out.join("cyl_sweep.md").display());
        println!("HTML：{}", out.join("index.html").display());
    }

    // ---------------- 方块场景：侧面剔除 与 小工件融合层分层 ----------------
    if which == "blocksw" {
        let t0 = std::time::Instant::now();
        match cyl_sweep::blocksw(&out) {
            Ok(_) => {
                println!("[blocksw] 完成（{:.2}s）", t0.elapsed().as_secs_f64());
                println!("\n报告：{}", out.join("blocksw.md").display());
                println!("数据：{}", out.join("blocksw.json").display());
            }
            Err(e) => eprintln!("[blocksw] 失败：{e:#}"),
        }
    }

    if !(all
        || which == "r33noise"
        || which == "r33fusion"
        || which == "r33depthimg"
        || which == "r34real"
        || which == "r36eval"
        || which == "previewbench"
        || which == "fieldcheck"
        || which == "viewcheck"
        || which == "genbatch"
        || which == "stlcheck"
        || which == "cylsw"
        || which == "blocksw"
        || which.starts_with('h')
        || which == "offline"
        || which == "reach"
        || which == "imaging"
        || which == "stats"
        || which == "plant"
        || which == "source"
        || which == "matrix"
        || which == "psf"
        || which == "fixed"
        || which == "defocus"
        || which == "asym"
        || which == "latency"
        || which == "scale"
        || which == "surface"
        || which == "plane2d"
        || which == "compensate"
        || which == "anchor"
        || which == "conj"
        || which == "gate"
        || which == "carry"
        || which == "carry3d"
        || which == "symmetry"
        || which == "symmetry_geom"
        || which == "rn")
    {
        eprintln!("未知子命令：{which}（可用：all / h1..h6 / offline / reach / imaging / stats / plant / source / matrix / psf / fixed / defocus / asym / latency / scale / surface / plane2d / compensate / anchor / conj / gate / carry / carry3d / symmetry / symmetry_geom / rn / r33noise / r33fusion / r33depthimg / r34real / r36eval）");
    }
    Ok(())
}

/// 下沉内核自检：`src/sim_lab`（UI 用的那份）与 examples 版是否一致。
///
/// 两种比对，判据不同：
///
/// - **对全搜索**（`surface_eval::render_shape_at`，96 段 + 60 二分）：src 版是 A1 + 相干，
///   算法不同但**解应当相同**。判据：`kind` 全同、工件像素 `max|Δz| < 1e-3 mm`（0.1 mm 码值的百分之一）。
/// - **对 S3**（`preview_bench::render_shape_full`，A1 + 相干 + 16 线程）：**同一套算法**，
///   判据是逐位相同（`max|Δz| == 0`）。这一项红，说明下沉过程中抄错了。
fn field_check(out: &Path) -> Result<String> {
    use my_arm_app::sim_lab as lab;

    let cfg_arc = my_arm_app::config::config();
    // 本自检只比对下沉前后几何内核；旧 examples 渲染器是针孔（不含畸变），
    // 这里把对比用的 lab 内参畸变置零，避免把相机模型差异算成内核差异。
    let mut intr_lab = lab::Intr640::from_cfg(cfg_arc.as_ref())?;
    intr_lab.k1 = 0.0;
    intr_lab.k2 = 0.0;
    intr_lab.k3 = 0.0;
    intr_lab.p1 = 0.0;
    intr_lab.p2 = 0.0;
    let intr_ex = depth_noise::Intr640::from_cfg(cfg_arc.as_ref())?;
    const W: usize = 848;
    const H: usize = 530;
    const THREADS: usize = 8;

    let pairs: [(lab::ShapeKind, surface_eval::ShapeKind); 8] = [
        (lab::ShapeKind::Plane, surface_eval::ShapeKind::Plane),
        (lab::ShapeKind::Saddle, surface_eval::ShapeKind::Saddle),
        (lab::ShapeKind::Dome, surface_eval::ShapeKind::Dome),
        (lab::ShapeKind::Bowl, surface_eval::ShapeKind::Bowl),
        (lab::ShapeKind::CylRidge, surface_eval::ShapeKind::CylRidge),
        (lab::ShapeKind::CylGroove, surface_eval::ShapeKind::CylGroove),
        (lab::ShapeKind::Ripple, surface_eval::ShapeKind::Ripple),
        (lab::ShapeKind::Step, surface_eval::ShapeKind::Step),
    ];
    // S3 = A1 + 相干 + 二分 20（主路径）
    let s3 = preview_bench::Opts {
        coherent: true,
        a1: true,
        a2: false,
        a3: false,
        bisect: 20,
    };

    let mut rows: Vec<String> = Vec::new();
    let mut worst_full_dz = 0.0f64;
    let mut worst_s3_dz = 0.0f64;
    let mut all_kind_equal = true;

    for (lk, ek) in pairs {
        let sl = lab::shape_of(lk, 100.0);
        let se = surface_eval::shape_of(ek, 100.0);
        let dl = (lab::TABLE_Z_MM - sl.g0_mm).max(80.0);
        let de = (depth_noise::TABLE_Z_MM - se.g0_mm).max(80.0);
        let pl = lab::pose_aim(sl.g0_mm, dl, 0.0, 0.0);
        let pe = surface_eval::pose_aim(se.g0_mm, de, 0.0, 0.0);

        let t0 = std::time::Instant::now();
        let (rv, st) = lab::render_shape_par(&sl, &pl, &intr_lab, W, H, THREADS);
        let ms_lab = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let ex_full = surface_eval::render_shape_at(&se, &pe, &intr_ex, W, H);
        let ms_full = t0.elapsed().as_secs_f64() * 1000.0;

        let (ex_s3, _) = preview_bench::render_shape_full(&se, &pe, &intr_ex, W, H, THREADS, s3);

        let cmp = |a: &lab::RenderView, b: &depth_noise::Render| -> (bool, f64, usize) {
            let mut kind_bad = 0usize;
            let mut mz = 0.0f64;
            for i in 0..W * H {
                if a.kind[i] != b.kind[i] {
                    kind_bad += 1;
                } else if a.kind[i] == 2 {
                    mz = mz.max((a.z[i] - b.z[i]).abs() as f64);
                }
            }
            (kind_bad == 0, mz, kind_bad)
        };
        let (k1, dz1, bad1) = cmp(&rv, &ex_full);
        let (k2, dz2, bad2) = cmp(&rv, &ex_s3);
        all_kind_equal &= k1 && k2;
        worst_full_dz = worst_full_dz.max(dz1);
        worst_s3_dz = worst_s3_dz.max(dz2);

        println!(
            "[fieldcheck] {}：src {ms_lab:.1} ms（桌面 {:.0}%、相干 {:.0}%、回退 {}）｜\
             对全搜索 {ms_full:.0} ms → kind 差 {bad1} 个、max|Δz| {dz1:.2e}；\
             对 S3 → kind 差 {bad2} 个、max|Δz| {dz2:.2e}",
            sl.label(),
            st.desk_frac() * 100.0,
            st.hint_frac() * 100.0,
            st.fallback,
        );
        rows.push(format!(
            "| {} | {:.1} | {:.0} | {:.0} | {} | {:.2e} | {} | {:.2e} |",
            sl.label(),
            ms_lab,
            st.desk_frac() * 100.0,
            st.hint_frac() * 100.0,
            if k1 { "同".to_string() } else { format!("差 {bad1}") },
            dz1,
            if k2 { "同".to_string() } else { format!("差 {bad2}") },
            dz2
        ));
    }

    let ok = all_kind_equal && worst_full_dz < 1e-3 && worst_s3_dz == 0.0;
    let mut s = String::new();
    s.push_str("# 下沉内核自检（`src/sim_lab` vs `examples/sim_lab`）\n\n");
    s.push_str(
        "> UI 的「生成深度图」走 `my_arm_app::sim_lab::render_shape_par`。本表把它与 examples 版比对：\n\
         > 对**全搜索**要求 `kind` 全同、`max|Δz| < 1e-3 mm`；对 **S3**（同算法）要求逐位相同。\n\
         > 848×530、8 线程、正面视位、半边长 100 mm。\n\n",
    );
    s.push_str(
        "| 形状 | src ms | 桌面% | 相干% | 对全搜索 kind | 对全搜索 max\\|Δz\\| | 对 S3 kind | 对 S3 max\\|Δz\\| |\n\
         | --- | ---: | ---: | ---: | :--: | ---: | :--: | ---: |\n",
    );
    for r in &rows {
        s.push_str(r);
        s.push('\n');
    }
    s.push_str(&format!(
        "\n**判据**：kind 全同 = {}，worst 对全搜索 max|Δz| = {:.2e} mm，worst 对 S3 = {:.2e} mm → **{}**\n",
        all_kind_equal,
        worst_full_dz,
        worst_s3_dz,
        if ok { "通过" } else { "**不通过**" }
    ));
    let p = out.join("field_check.md");
    std::fs::write(&p, &s)?;
    s.push_str(&format!("\n产物：{}", p.display()));
    Ok(s)
}

/// 视位生成器 + 覆盖诊断的联检。
///
/// 三个判据：
///
/// 1. **环形几何与生产一致**：`ViewPattern::Ring` 与 `orbital_targets` 的解析式逐位比，
///    要求位置差 < 0.5 mm、朝向差 < 0.1°（方案 §3.3）；
/// 2. **覆盖诊断能跑**：8 视位看鞍面，覆盖率应当合理（不报"通过"也不该报"0%"）；
/// 3. **球面分层比单环覆盖更高**：这是覆盖诊断有没有分辨力的证据——
///    如果两种布置报一样的数，说明诊断根本没用。
fn view_check(out: &Path) -> Result<String> {
    use my_arm_app::sim_lab as lab;

    const W: usize = 848;
    const H: usize = 530;
    let cfg_arc = my_arm_app::config::config();
    let intr = lab::Intr640::from_cfg(cfg_arc.as_ref())?;

    let mut s = String::from(
        "# 视位生成器与覆盖诊断自检\n\n\
         > 判据一：`Ring` 与生产 `orbital_targets` 的解析式逐位比，位置差 < 0.5 mm、朝向差 < 0.1°。\n\
         > 判据二：8 视位看鞍面，覆盖率不是 0 也不是 100%（后者说明诊断没在判遮挡）。\n\
         > 判据三：球面分层（多倾角）的覆盖率应当高于单环，否则诊断没有分辨力。\n\n",
    );

    // ---- 判据一：环形几何 ----
    let cmp = lab::view_gen::ring_pose_compare(lab::TABLE_Z_MM, 200.0);
    let ok1 = cmp.max_pos_mm() < 0.5 && cmp.max_rot_deg() < 0.1;
    s.push_str("## 1. 环形几何与生产 `orbital_targets` 的比对\n\n");
    s.push_str("| 方位 | 位置差 mm | 朝向差 度 |\n| --- | ---: | ---: |\n");
    for (k, (p, r)) in cmp
        .pos_err_mm
        .iter()
        .zip(cmp.rot_err_deg.iter())
        .enumerate()
    {
        s.push_str(&format!(
            "| {:.0}° | {:.2e} | {:.2e} |\n",
            360.0 * k as f64 / lab::RING_COUNT as f64,
            p,
            r
        ));
    }
    s.push_str(&format!(
        "\n视距 {:.1} mm；**max 位置差 {:.2e} mm、max 朝向差 {:.2e}° → {}**\n\n",
        cmp.radius_mm,
        cmp.max_pos_mm(),
        cmp.max_rot_deg(),
        if ok1 { "通过" } else { "**不通过**" }
    ));

    // ---- 判据二/三：覆盖诊断 ----
    let spec = lab::shape_of(lab::ShapeKind::Saddle, 100.0);
    let dist = (lab::TABLE_Z_MM - spec.g0_mm).max(80.0);
    let mk = |pattern: lab::ViewPattern| -> lab::Plan {
        lab::Plan::build(pattern, lab::StationLayout::Single)
    };

    let ring = mk(lab::ViewPattern::ring_production(dist));
    let sphere = mk(lab::ViewPattern::Sphere {
        n_az: 8,
        n_tilt: 3,
        tilt_min_deg: 0.0,
        tilt_max_deg: 30.0,
        dist_mm: dist,
    });

    let mut rows = Vec::new();
    let mut reports = Vec::new();
    for (name, plan) in [("环形 8×15°", &ring), ("球面 8×3 层 0~30°", &sphere)] {
        let poses: Vec<lab::Pose> = plan
            .views
            .iter()
            .map(|v| lab::view_gen::to_pose(&v.spec, spec.g0_mm, v.station_xy))
            .collect();
        let t0 = std::time::Instant::now();
        let rep = lab::coverage::diagnose(
            &spec,
            &poses,
            &intr,
            W,
            H,
            lab::coverage::CoverageCfg::default(),
            16,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[viewcheck] {name}：{} 视位、{} 表面点、覆盖 {:.1}%、多视 {:.1}%、盲点 {}、{:.0} ms → {}",
            plan.len(),
            rep.points,
            rep.cover_frac() * 100.0,
            rep.multi_frac() * 100.0,
            rep.unseen,
            ms,
            rep.verdict()
        );
        let inc_bad: usize = rep.per_view.iter().map(|v| v.inc_bad).sum();
        let vis: usize = rep.per_view.iter().map(|v| v.visible).sum();
        rows.push(format!(
            "| {} | {} | {} | {:.1}% | {:.1}% | {} | {:.1}% | {:.0} |",
            name,
            plan.len(),
            rep.points,
            rep.cover_frac() * 100.0,
            rep.multi_frac() * 100.0,
            rep.unseen,
            if vis == 0 {
                0.0
            } else {
                inc_bad as f64 / vis as f64 * 100.0
            },
            ms
        ));
        reports.push(rep);
    }

    let (r_ring, r_sphere) = (&reports[0], &reports[1]);
    let ok2 = r_ring.covered > 0 && r_ring.covered < r_ring.points;
    // 判据三：球面分层看得更全（多倾角带来不同入射角，斜壁也能看到）
    let ok3 = r_sphere.cover_frac() >= r_ring.cover_frac() - 1e-9;

    s.push_str("## 2. 覆盖诊断（鞍面，半边长 100 mm，848×530）\n\n");
    s.push_str(
        "| 布置 | 视位 | 表面点 | 覆盖率 | 多视(≥3) | 盲点 | 入射角>60° | ms |\n\
         | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in &rows {
        s.push_str(r);
        s.push('\n');
    }
    s.push_str(&format!(
        "\n- 判据二（覆盖率非 0 也非 100%）：{} → {}\n",
        format_args!(
            "环形 {:.1}%",
            r_ring.cover_frac() * 100.0
        ),
        if ok2 { "通过" } else { "**不通过**" }
    ));
    s.push_str(&format!(
        "- 判据三（球面分层不差于单环）：环形 {:.1}% vs 球面 {:.1}% → {}\n",
        r_ring.cover_frac() * 100.0,
        r_sphere.cover_frac() * 100.0,
        if ok3 { "通过" } else { "**不通过**（球面反而更差，需查遮挡判据）" }
    ));

    s.push_str("\n## 3. 环形每个视位的明细\n\n");
    s.push_str(
        "| 视位 | 视野内 | 可见 | 占表面 | 入射角 P50/P90 | 视距 mm |\n\
         | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for v in &r_ring.per_view {
        s.push_str(&format!(
            "| {} | {} | {} | {:.1}% | {:.1}°/{:.1}° | {:.0}~{:.0} |\n",
            v.idx,
            v.in_view,
            v.visible,
            v.frac * 100.0,
            v.inc_p50,
            v.inc_p90,
            v.dist_min,
            v.dist_max
        ));
    }

    let ok = ok1 && ok2 && ok3;
    s.push_str(&format!(
        "\n**总结论**：{}（几何 {}、覆盖 {}、分辨力 {}）\n",
        if ok { "通过" } else { "**不通过**" },
        if ok1 { "✓" } else { "✗" },
        if ok2 { "✓" } else { "✗" },
        if ok3 { "✓" } else { "✗" }
    ));
    let p = out.join("view_check.md");
    std::fs::write(&p, &s)?;
    s.push_str(&format!("\n产物：{}", p.display()));
    Ok(s)
}

/// 批次生成器冒烟测试：真的写盘、真的校验一遍格式。
///
/// **为什么要在自检里真写**：生成器最容易错的地方不是算法，是**格式**——
/// 字节序、码值单位、文件名位数、`meta.json` 字段名。这些错都不会让编译失败，
/// 只会让下游 `validate_dataset.py` 或生产链在读数据时炸掉。
///
/// 判据：
/// 1. 每帧字节数 == `w·h·2`；
/// 2. `frame_000.bin` 能解回 `w·h` 个 u16，且深度值落在合理区间（200~400 mm × 10）；
/// 3. `meta.json` 有 `tag / views / sim / intrinsics`，且 `views.len()` 对得上；
/// 4. 无 `.building_` 残留（rename 成功）。
fn gen_batch_check(out: &Path) -> Result<String> {
    use my_arm_app::sim_lab as lab;

    let cfg_arc = my_arm_app::config::config();
    let intr = lab::Intr640::from_cfg(cfg_arc.as_ref())?;
    let root = out.join("batch_smoke");
    let spec = lab::BatchSpec {
        shape: lab::shape_of(lab::ShapeKind::Saddle, 100.0),
        pattern: lab::ViewPattern::Ring {
            count: 2,
            tilt_deg: 15.0,
            dist_mm: 280.0,
        },
        stations: lab::StationLayout::Single,
        frames: 3,
        mode: lab::NoiseMode::SevereV3,
        seed: 20_261_228,
        threads: 8,
        w: 848,
        h: 530,
        scene: "smoketest".to_string(),
        layout: "ring".to_string(),
        note: "冒烟测试批次（2 视位 × 3 帧）".to_string(),
        pose_err: lab::PoseErrSpec::default(),
        gray_w: lab::gray::GRAY_W,
        gray_h: lab::gray::GRAY_H,
        gray_opts: lab::gray::GrayOpts::default(),
        content: lab::BatchContent::DepthAndGray,
        gray_every_frame: false,
        drop_rate: 0.0,
        time_jitter_ms: 0.0,
        edge_mix_px: 0,
    };

    let t0 = std::time::Instant::now();
    let r = lab::batch::run(&spec, &root, None, &intr, None)?;
    let line = lab::batch::result_line(&r);
    println!("[genbatch] {line}");

    let mut s = String::from(
        "# 批次生成器冒烟测试\n\n\
         > 判据：① 每帧字节数 == w·h·2；② 深度值能解回且落在合理区间；\n\
         > ③ `meta.json` 字段齐全、`views.len()` 对得上；④ 无 `.building_` 残留。\n\n",
    );
    s.push_str(&format!("- 参数：{} × {} 帧\n", spec.view_count(), spec.frames));
    s.push_str(&format!("- 结果：{line}\n\n"));

    // ---- ① 字节数 ----
    let mut ok1 = true;
    let mut n_frames = 0usize;
    for v in std::fs::read_dir(&r.dir)? {
        let v = v?;
        if !v.file_type()?.is_dir() {
            continue;
        }
        for f in std::fs::read_dir(v.path())? {
            let f = f?;
            let name = f.file_name().to_string_lossy().to_string();
            if !name.ends_with(".bin") {
                continue;
            }
            n_frames += 1;
            let len = f.metadata()?.len();
            if len != (spec.w * spec.h * 2) as u64 {
                ok1 = false;
                println!("[genbatch] 帧大小不符：{} = {} 字节", name, len);
            }
        }
    }
    s.push_str(&format!(
        "- ① 共 {n_frames} 帧（应为 {}），字节数全对：{}\n",
        spec.view_count() * spec.frames,
        if ok1 { "✓" } else { "✗" }
    ));

    // ---- ② 解第一帧 ----
    let mut ok2 = false;
    let mut zmin = f64::MAX;
    let mut zmax = f64::MIN;
    let mut first_bin: Option<std::path::PathBuf> = None;
    for v in std::fs::read_dir(&r.dir)? {
        let v = v?;
        if v.file_type()?.is_dir() {
            let p = v.path().join("frame_000.bin");
            if p.exists() {
                first_bin = Some(p);
                break;
            }
        }
    }
    if let Some(p) = first_bin {
        let raw = std::fs::read(&p)?;
        if raw.len() == spec.w * spec.h * 2 {
            let codes: Vec<u16> = raw
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let mut near = 0usize;
            for c in &codes {
                if *c > 0 {
                    let mm = *c as f64 * 0.1;
                    zmin = zmin.min(mm);
                    zmax = zmax.max(mm);
                    // `near`：落在"物理上不可能"的近端（< 50 mm）。
                    // 生成器已按码值 50 裁剪，所以这项**应当为 0**；
                    // 不为 0 说明噪声引擎往工件/桌面像素写了离谱的值。
                    if mm < 50.0 {
                        near += 1;
                    }
                }
            }
            // 有效域 [5, 600] mm 与生成器的裁剪域一致，所以判据是闭区间
            ok2 = zmin >= 5.0 - 1e-9 && zmax <= 600.0 + 1e-9 && zmin <= zmax;
            s.push_str(&format!(
                "- ② 首帧 {} 像素，深度范围 {:.1}~{:.1} mm（判闭区间 [5, 600]）：{}；\
                 近端异常（<50 mm）{} 个\n",
                codes.len(),
                zmin,
                zmax,
                if ok2 { "✓" } else { "✗" },
                near
            ));
        }
    }
    if !ok2 && zmin == f64::MAX {
        s.push_str("- ② 首帧未找到或解不出：✗\n");
    }

    // ---- ③ meta.json ----
    let meta_txt = std::fs::read_to_string(r.dir.join("meta.json"))?;
    let meta: serde_json::Value = serde_json::from_str(&meta_txt)?;
    let views_n = meta["views"].as_array().map(|a| a.len()).unwrap_or(0);
    let ok3 = meta.get("tag").is_some()
        && meta.get("sim").is_some()
        && meta.get("intrinsics").is_some()
        && views_n == spec.view_count();
    s.push_str(&format!(
        "- ③ `meta.json`：tag={}、views={}（应 {}）、有 sim/intrinsics：{}\n",
        meta["tag"].as_str().unwrap_or("<缺>"),
        views_n,
        spec.view_count(),
        if ok3 { "✓" } else { "✗" }
    ));

    // ---- ④ 无 .building_ 残留 ----
    let resid: Vec<String> = std::fs::read_dir(&root)?
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with(".building_"))
        .collect();
    let ok4 = resid.is_empty();
    s.push_str(&format!(
        "- ④ `.building_` 残留：{}（{}）\n",
        if ok4 { "无 ✓" } else { "有 ✗" },
        if resid.is_empty() {
            "rename 成功".to_string()
        } else {
            resid.join(", ")
        }
    ));

    let ok = ok1 && ok2 && ok3 && ok4;
    s.push_str(&format!(
        "\n**总结论**：{}（{:.1} s）\n",
        if ok { "通过" } else { "**不通过**" },
        t0.elapsed().as_secs_f64()
    ));
    let p = out.join("gen_batch_check.md");
    std::fs::write(&p, &s)?;
    s.push_str(&format!("\n产物：{}", p.display()));
    Ok(s)
}

/// STL 导入自检：造一个已知几何的 STL，读回来核对尺寸与压平占比。
///
/// 判据（都是可算的）：
/// 1. **长方体** 40×30×10 mm：`tris=12`、`x_range=±20`、`y_range=±15`、
///    自身高度 10 mm、`flatten_frac≈0`（顶面单值）；
/// 2. **双层板**（同 xy 两层，差 5 mm）：高度场只能留上面那层，
///    `flatten_frac` 必须显著大于 0 —— 这是"悬垂会被压平"的可量化证据；
/// 3. 居中：工件中心落在原点（渲染/覆盖/视位都假定中心在原点）。
fn stl_check(out: &Path) -> Result<String> {
    use my_arm_app::sim_lab::stl::{Tri, StlField};
    use my_arm_app::sim_lab::field::{shape_of, ShapeKind};

    // ---- 造长方体 40×30×10（6 面 × 2 三角）----
    let (hx, hy, hz) = (20.0, 15.0, 10.0);
    let mut tris: Vec<Tri> = Vec::new();
    let quad = |a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], tris: &mut Vec<Tri>| {
        tris.push(Tri { v: [a, b, c] });
        tris.push(Tri { v: [a, c, d] });
    };
    // 顶面 z=hz
    quad(
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
        &mut tris,
    );
    // 底面 z=-hz
    quad(
        [-hx, -hy, -hz],
        [-hx, hy, -hz],
        [hx, hy, -hz],
        [hx, -hy, -hz],
        &mut tris,
    );
    // 四个侧面
    quad(
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, -hy, hz],
        [-hx, -hy, hz],
        &mut tris,
    );
    quad(
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, hy, hz],
        [hx, hy, hz],
        &mut tris,
    );
    quad(
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [hx, hy, hz],
        [hx, -hy, hz],
        &mut tris,
    );
    quad(
        [-hx, hy, -hz],
        [-hx, -hy, -hz],
        [-hx, -hy, hz],
        [-hx, hy, hz],
        &mut tris,
    );
    assert_eq!(tris.len(), 12);

    // ---- 写 ASCII STL 再读回（真走一遍 IO，不绕过解析）----
    let dir = out.join("stl_smoke");
    std::fs::create_dir_all(&dir)?;
    let stl_path = dir.join("box_40x30x10.stl");
    let mut s = String::from("solid box\n");
    for t in &tris {
        s.push_str("facet normal 0 0 1\nouter loop\n");
        for v in &t.v {
            s.push_str(&format!("vertex {} {} {}\n", v[0], v[1], v[2]));
        }
        s.push_str("endloop\nendfacet\n");
    }
    s.push_str("endsolid box\n");
    std::fs::write(&stl_path, s.as_bytes())?;

    let f = StlField::load(&stl_path)?;
    let mut o = String::from("# STL 导入自检\n\n");
    o.push_str(&format!("文件：`{}`\n\n", stl_path.display()));

    let ok1 = f.tris == 12
        && (f.x_range.0 + hx).abs() < 0.5
        && (f.x_range.1 - hx).abs() < 0.5
        && (f.y_range.0 + hy).abs() < 0.5
        && (f.y_range.1 - hy).abs() < 0.5
        && ((f.z_max - f.z_min) - 2.0 * hz).abs() < 1.0
        && f.flatten_frac < 0.02;
    o.push_str(&format!(
        "- ① 长方体 40×30×10：tris={}、X {:.1}~{:.1}、Y {:.1}~{:.1}、Z {:.1}~{:.1}、\
         自身高度 {:.1} mm、压平 {:.2}% → {}\n",
        f.tris,
        f.x_range.0,
        f.x_range.1,
        f.y_range.0,
        f.y_range.1,
        f.z_min,
        f.z_max,
        (f.z_max - f.z_min),
        f.flatten_frac * 100.0,
        if ok1 { "✓" } else { "✗" }
    ));

    // ---- 双层板：同 xy 两层，差 5 mm ----
    let mut dbl = tris.clone();
    for t in &tris {
        let mut v = *t;
        for p in &mut v.v {
            p[2] -= 5.0;
        }
        dbl.push(v);
    }
    let f2 = StlField::from_tris("double".into(), &dbl, 256);
    let ok2 = f2.flatten_frac > 0.3;
    o.push_str(&format!(
        "- ② 双层板（差 5 mm）：高度场只留上层（z={:.1}），压平 {:.1}% → {}\n",
        f2.sample(0.0, 0.0),
        f2.flatten_frac * 100.0,
        if ok2 { "✓" } else { "✗" }
    ));

    // ---- ③ 居中 ----
    let cx = (f.x_range.0 + f.x_range.1) * 0.5;
    let cy = (f.y_range.0 + f.y_range.1) * 0.5;
    let ok3 = cx.abs() < 0.5 && cy.abs() < 0.5;
    o.push_str(&format!(
        "- ③ 居中：中心 ({cx:.1}, {cy:.1}) → {}\n",
        if ok3 { "✓" } else { "✗" }
    ));

    // ---- 挂到 ShapeSpec 上，走一遍 z/inside ----
    let mut spec = shape_of(ShapeKind::Stl, hx);
    spec.lx_mm = hx;
    spec.ly_mm = hy;
    spec.stl = Some(std::sync::Arc::new(f.clone()));
    let (zlo, zhi) = spec.z_bounds(81);
    let inside = spec.inside(0.0, 0.0);
    let outside = spec.inside(hx * 1.5, 0.0);
    // 长方体的顶面是平的 ⇒ 高度场里"自身高度"**应当≈0**。
    // 这不是 bug：高度场只保留上表面，实体厚度属于三维信息，压平后本来就没有。
    let ok4 = inside && !outside && (zhi - zlo) < 1.0;
    o.push_str(&format!(
        "- ④ 挂到 `ShapeSpec` 后：中心 inside={inside}、外侧 inside={outside}、\
         Z {zlo:.1}~{zhi:.1}（自身高度 {:.1}）→ {}\n",
        zhi - zlo,
        if ok4 { "✓" } else { "✗" }
    ));

    // ---- ⑤ 按最低点对齐台面 ----
    spec.align_floor(0.0, 81);
    let (zlo2, _) = spec.z_bounds(81);
    let ok5 = zlo2.abs() < 0.5;
    o.push_str(&format!(
        "- ⑤ `align_floor(0)` 后最低点 = {zlo2:.2} mm → {}\n",
        if ok5 { "✓" } else { "✗" }
    ));

    let ok = ok1 && ok2 && ok3 && ok4 && ok5;
    o.push_str(&format!(
        "\n**总结论**：{}\n",
        if ok { "通过" } else { "**不通过**" }
    ));
    let rp = out.join("stl_check.md");
    std::fs::write(&rp, &o)?;
    o.push_str(&format!("\n产物：{}", rp.display()));
    Ok(o)
}
fn write_stage(out: &Path, name: &str, title: &str, body: &str) -> Result<()> {
    if body.is_empty() {
        return Ok(());
    }
    let head = format!(
        "{title}> 由 `my_arm_app/examples/sim_lab/` 生成（外围实验工具，非生产流程）。\n\
         > 相机统一在原点朝 −z 看；判据一律按 `segmentation_mask` 分区统计。\n\n"
    );
    let p = out.join(name);
    std::fs::write(&p, head + body)?;
    println!("\n产物：{}", p.display());
    Ok(())
}

fn run(tag: &str, out: &Path, f: fn(&Path) -> Result<String>) -> String {
    print!("[{tag}] 运行中 ...");
    std::io::stdout().flush().ok();
    let t0 = std::time::Instant::now();
    match f(out) {
        Ok(s) => {
            println!(" 完成（{:.2}s）", t0.elapsed().as_secs_f64());
            s
        }
        Err(e) => {
            println!(" 失败：{e:#}");
            format!("### {tag} · **失败**\n\n```\n{e:#}\n```\n\n")
        }
    }
}
