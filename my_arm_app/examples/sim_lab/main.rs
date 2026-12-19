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
mod depth;
mod depth_noise;
mod gate;
mod gbuffer;
mod imaging;
mod multiview;
mod mv_real;
mod plane2d;
mod plant;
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

    if !(all
        || which == "r33noise"
        || which == "r33fusion"
        || which == "r33depthimg"
        || which == "r34real"
        || which == "r36eval"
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
