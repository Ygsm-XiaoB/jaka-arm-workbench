//! 原始深度帧 dump（独立小工具：只开相机，不连机械臂、不读工序文件、不做任何降噪）。
//!
//! 给「信号分析与处理」大作业的 E5 实测复核通道用：把相机吐出的**原始** `uint16` 深度
//! 逐帧落盘，供 MATLAB 做 2D FFT / Welch / 滤波对照。落盘内容与相机输出逐位一致，
//! 不裁剪、不补洞、不中值、不缩放。
//!
//! # 用法
//!
//! ```text
//! _depth_dump.exe                                   # 交互模式：三组依次引导采集
//! _depth_dump.exe <tag> <frames> [outdir] [note]    # 只采一组
//!
//! _depth_dump.exe empty 40
//! _depth_dump.exe with_screw 40 "" "indoor lamp on, low ambient light"
//! _depth_dump.exe with_screw 40 "E:\...\数据" "indoor lamp on, low ambient light"
//! ```
//!
//! `outdir` 省略（或传空串）时写到 `E:\98.大肥鱼工作室\信号分析与处理大作业\数据`。
//! `note` 是**场景标注**，原样写进 `meta.json` 的 `scene_note`：光照、环境、工件状态等
//! 任何"事后看图看不出来"的条件都写在这里——同一 tag 在不同光照下采的数据，
//! 靠它才分得清能不能横向比较。
//! 交互模式按实验方案 §2.3 的三组顺序：`empty`（空场）→ `whiteboard`（白板）→
//! `with_screw`（带特征工件），每组 40 帧；每组开始前停下等回车，可输入 `q` 中止。
//!
//! # 产物（每组一个目录）
//!
//! ```text
//! depth_<tag>_<YYYYMMDD_HHMMSS>\
//!   meta.json       相机型号、分辨率、单位、内参、帧数、采集时间、深度中位数
//!   timestamps.csv  frame_index,t_unix_ms,t_rel_ms
//!   frame_000.bin   uint16 原始深度，行优先，单位见 meta 的 depth_unit_mm
//!   frame_000_gray.bmp  对应的灰度图（只有首帧与中段帧各一张，用于核对场景）
//!   ...
//! ```
//!
//! `.bin` 是裸数组，MATLAB 读法：
//!
//! ```matlab
//! fid = fopen('frame_000.bin', 'r');
//! z = fread(fid, [1280, 800], 'uint16=>uint16').';   % 转成 800x1280
//! fclose(fid);
//! z = double(z) * 1.0;   % 0 表示该像素无有效深度
//! ```
//!
//! # 摆放要求
//!
//! - 机械臂静止（关键：帧间位姿必须一致，否则谱分析里会混进运动分量）；
//! - 相机垂直向下、覆盖整个待测区域；
//! - 同一组内不要改光照、不要动工件——一次连续采完；
//! - 三组的视距（`meta.json` 里的 `depth_p50_mm`）应接近，便于横向比较。

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use my_arm_app::config;
use my_arm_app::vision::frame::DEPTH_UNIT_MM;

/// 交互模式的三组：`(tag, 中文名, 摆放说明)`，顺序与实验方案 §2.3 一致。
const GROUPS: [(&str, &str, &str); 3] = [
    (
        "empty",
        "空场",
        "把工件与板全部移出视野，只留背景布面；确认画面里没有任何凸起物。",
    ),
    (
        "whiteboard",
        "白板",
        "把标定板（或白板）平放在视野中央，占画面 1/3 以上，尽量与相机光轴垂直。",
    ),
    (
        "with_screw",
        "带特征工件",
        "把工件摆到视野中央，让它的台阶/孔/螺钉等特征都在画面内。",
    ),
];

/// 写 8 位灰度 BMP（无压缩，Windows 看图器与 MATLAB/Python 都能直接打开）。
///
/// 用途：**核对深度图与真实场景的对应关系**——深度图上"看不到"某物体时，靠灰度图才能判断
/// 是"物体不在画面里"还是"物体在但深度失效"（镜面反射会把结构光反射走，该区域无深度返回）。
fn write_gray_bmp(path: &Path, src: &[u8], w: usize, h: usize) -> std::io::Result<()> {
    if src.len() < w * h {
        return Ok(());
    }
    let row = w.div_ceil(4) * 4; // BMP 每行按 4 字节对齐
    let data_size = row * h;
    let file_size = 14 + 40 + 1024 + data_size;
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(14u32 + 40 + 1024).to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes()); // 正值 = 自下而上存
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes()); // 72 DPI
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&256u32.to_le_bytes());
    out.extend_from_slice(&256u32.to_le_bytes());
    for i in 0..256u32 {
        out.push(i as u8);
        out.push(i as u8);
        out.push(i as u8);
        out.push(0);
    }
    for y in (0..h).rev() {
        out.extend_from_slice(&src[y * w..y * w + w]);
        out.resize(out.len() + (row - w), 0);
    }
    std::fs::write(path, out)
}

/// 交互模式每组的帧数。
const INTERACTIVE_FRAMES: usize = 40;

/// 开流后先丢弃的帧数：首帧常是**未稳定帧**（自动曝光与深度收敛中）。
///
/// 实测首帧有效率只有 46%、`P98` 冲到 1053mm，而稳定后是 78% / 275mm。
/// 不预热就把这一帧写进去，跨帧统计会被它整体拉偏。
const WARMUP_FRAMES: usize = 10;

fn default_outdir() -> PathBuf {
    PathBuf::from(r"E:\98.大肥鱼工作室\信号分析与处理大作业\数据")
}

/// 本地时间 `YYYYMMDD_HHMMSS`（UTC+8）。
fn stamp_local() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let t = secs + 8 * 3600;
    let (days, rem) = (t / 86400, t % 86400);
    let (h, mi, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // 由天数推年月日（Howard Hinnant 的 civil_from_days，1970 起有效）
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}")
}

/// 一组的采集结果摘要。
struct Summary {
    dir: PathBuf,
    saved: usize,
    p50: f64,
    fps: f64,
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = config::config();
    if cfg.vision.camera.intrinsics.is_none() {
        anyhow::bail!("config 里没有内参：请先做 2.1 内参标定");
    }

    if args.is_empty() {
        interactive()
    } else {
        let tag = args[0].clone();
        let want: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(40).max(1);
        let outroot = args
            .get(2)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_outdir);
        let note = args.get(3).cloned().unwrap_or_default();
        let s = capture(&tag, want, &outroot, &note)?;
        println!("[目录] {}", s.dir.display());
        Ok(())
    }
}

/// 交互模式：三组依次引导。每组开始前停下等回车，`q` 中止。
fn interactive() -> anyhow::Result<()> {
    let outroot = default_outdir();
    println!("=== 深度数据采集（实验方案 §2.3）===");
    println!("三组依次采：空场 / 白板 / 带特征工件，每组 {INTERACTIVE_FRAMES} 帧。");
    println!("输出根目录：{}", outroot.display());
    println!("机械臂必须静止；同一组内不要改光照、不要动工件。\n");

    let mut done: Vec<(String, Summary)> = Vec::new();
    for (i, (tag, name, hint)) in GROUPS.iter().enumerate() {
        println!("--- [{}/{}] {tag}（{name}）---", i + 1, GROUPS.len());
        println!("  {hint}");
        print!("  摆好后按回车开始采集，输入 q 退出：");
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 {
            println!("\n  （输入结束，中止）");
            break;
        }
        if line.trim().eq_ignore_ascii_case("q") {
            println!("  已中止，保留已采的组。");
            break;
        }
        match capture(tag, INTERACTIVE_FRAMES, &outroot, "") {
            Ok(s) => {
                println!(
                    "  ✓ {} 帧，{:.1} fps，深度中位 {:.1}mm\n",
                    s.saved, s.fps, s.p50
                );
                done.push(((*tag).to_string(), s));
            }
            Err(e) => {
                println!("  ✗ 采集失败：{e}\n  跳过这一组，继续。\n");
            }
        }
    }

    println!("=== 汇总 ===");
    if done.is_empty() {
        println!("一组都没采成。");
        return Ok(());
    }
    for (tag, s) in &done {
        println!(
            "{:<12} {:>4} 帧  {:.1} fps  中位 {:>7.1}mm  {}",
            tag,
            s.saved,
            s.fps,
            s.p50,
            s.dir.file_name().and_then(|x| x.to_str()).unwrap_or("")
        );
    }
    let p50: Vec<f64> = done.iter().map(|(_, s)| s.p50).collect();
    if p50.len() > 1 {
        let lo = p50.iter().cloned().fold(f64::MAX, f64::min);
        let hi = p50.iter().cloned().fold(f64::MIN, f64::max);
        println!("\n组间视距差 {:.1}mm（差太大就说明相机高度动过，谱分析不宜横向比较）", hi - lo);
    }
    Ok(())
}

/// 采一组：开相机 → 连采 `want` 帧落盘 → 写 timestamps.csv 与 meta.json。
///
/// `note` 原样写进 `meta.json` 的 `scene_note`，用于记录光照/环境等事后看不出来的条件。
fn capture(tag: &str, want: usize, outroot: &Path, note: &str) -> anyhow::Result<Summary> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参：请先做 2.1 内参标定"))?;

    let stamp = stamp_local();
    let outdir = outroot.join(format!("depth_{tag}_{stamp}"));
    std::fs::create_dir_all(&outdir)?;
    println!("[输出] {}", outdir.display());

    let mut src = my_arm_app::vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());

    // 预热：丢掉开流后最初几帧（自动曝光与深度收敛中，见 `WARMUP_FRAMES`）
    let mut warm = 0usize;
    for _ in 0..WARMUP_FRAMES {
        if src.grab()?.is_some() {
            warm += 1;
        }
    }
    println!("[预热] 丢弃前 {warm}/{WARMUP_FRAMES} 帧");

    let t_start = Instant::now();
    let mut w = 0usize;
    let mut h = 0usize;
    let mut saved = 0usize;
    let mut dropped = 0usize;
    let mut rows: Vec<(usize, u128, f64)> = Vec::with_capacity(want);
    let mut p50_acc: Vec<f64> = Vec::new();

    for i in 0..want {
        let Some(f) = src.grab()? else {
            dropped += 1;
            continue;
        };
        let Some(d) = &f.depth else {
            dropped += 1;
            continue;
        };
        let (fw, fh) = (f.depth_w as usize, f.depth_h as usize);
        if fw == 0 || fh == 0 || d.len() < fw * fh {
            dropped += 1;
            continue;
        }
        if w == 0 {
            w = fw;
            h = fh;
            println!("[深度] {w}x{h}，{DEPTH_UNIT_MM} mm/单位");
        }
        if fw != w || fh != h {
            dropped += 1;
            continue;
        }

        // 原始 uint16 小端、行优先，逐位照抄
        let mut bytes = Vec::with_capacity(fw * fh * 2);
        for &v in d.iter().take(fw * fh) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(outdir.join(format!("frame_{saved:03}.bin")), &bytes)?;

        // 首帧与中段各存一张灰度图：深度图上"没有东西"时，靠它区分"物体不在画面"与"深度失效"
        if saved == 0 || saved == want / 2 {
            let gp = outdir.join(format!("frame_{saved:03}_gray.bmp"));
            write_gray_bmp(&gp, &f.gray, f.w as usize, f.h as usize)?;
        }

        let t_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|x| x.as_millis())
            .unwrap_or(0);
        rows.push((saved, t_unix_ms, t_start.elapsed().as_secs_f64() * 1000.0));

        // 每 10 帧抽一次视距中位数，写进 meta 供三组之间核对
        if saved % 10 == 0 {
            let mut v: Vec<f64> = d
                .iter()
                .take(fw * fh)
                .map(|&r| r as f64 * DEPTH_UNIT_MM)
                .filter(|&z| (100.0..=3000.0).contains(&z))
                .collect();
            if !v.is_empty() {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                p50_acc.push(v[v.len() / 2]);
            }
        }
        saved += 1;
        if (i + 1) % 10 == 0 {
            println!("  ... {}/{want} 帧", i + 1);
        }
    }

    anyhow::ensure!(saved > 0, "一帧都没存下来（相机没起来？）");
    let elapsed = t_start.elapsed().as_secs_f64();
    let fps = saved as f64 / elapsed;
    let p50 = if p50_acc.is_empty() {
        0.0
    } else {
        p50_acc.iter().sum::<f64>() / p50_acc.len() as f64
    };

    // ---- timestamps.csv ----
    let mut csv = String::from("frame_index,t_unix_ms,t_rel_ms\n");
    for (i, ms, rel) in &rows {
        csv.push_str(&format!("{i},{ms},{rel:.3}\n"));
    }
    std::fs::write(outdir.join("timestamps.csv"), csv)?;

    // ---- meta.json ----
    // 标注按 JSON 字符串转义（场景标注可能带引号或反斜杠）
    let note_json = serde_json::Value::String(note.to_string()).to_string();
    let meta = format!(
        r#"{{
  "tag": "{tag}",
  "captured_at_local": "{stamp}",
  "scene_note": {note_json},
  "camera": "Orbbec Gemini 305",
  "depth_width": {w},
  "depth_height": {h},
  "dtype": "uint16",
  "endian": "little",
  "order": "row-major, row 0 first, left to right",
  "depth_unit_mm": {DEPTH_UNIT_MM},
  "invalid_value": 0,
  "intrinsics": {{"fx": {fx}, "fy": {fy}, "cx": {cx}, "cy": {cy}}},
  "frames_requested": {want},
  "frames_saved": {saved},
  "frames_dropped": {dropped},
  "frames_warmup": {WARMUP_FRAMES},
  "capture_seconds": {elapsed:.2},
  "fps": {fps:.2},
  "depth_p50_mm": {p50:.2},
  "note": "raw camera output, no temporal or spatial filtering applied"
}}
"#,
        fx = intr.fx,
        fy = intr.fy,
        cx = intr.cx,
        cy = intr.cy,
    );
    let mut f = std::fs::File::create(outdir.join("meta.json"))?;
    f.write_all(meta.as_bytes())?;

    println!(
        "[完成] {saved}/{want} 帧（丢 {dropped}），{elapsed:.2}s（{fps:.1} fps），\
         深度中位 {p50:.1}mm，共 {:.1} MB",
        (saved * w * h * 2) as f64 / 1e6
    );
    Ok(Summary {
        dir: outdir,
        saved,
        p50,
        fps,
    })
}
