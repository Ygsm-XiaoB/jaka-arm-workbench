//! 神经网络检测器：位置（2 类分割）+ 分类（32×32 ROI），与手写检测器同接口。
//!
//! 输入 `Frame.gray`（相机原始尺寸，常规 1280×800），输出 `Vec<FeatureObs>`（全分辨率像素坐标）。
//!
//! - **位置**：灰度缩到 640×400 → 2 类概率（背景/前景）→ 前景连通域 → 质心 / 面积等效半径 / 主轴；
//! - **分类**：每个连通域在原图上裁 `max(2.4r, 10)` 的方形 ROI → 32×32 → 6 类（五类 + unknown）；
//!   置信度低于 `min_cls_conf` 时保留位置、类型写 `"point"`；`cls_model` 为空则不做分类。
//!
//! 模型由 `train/` 下的脚本训练并导出 ONNX，路径见 `config.vision.detect`；`vision_nn` feature
//! 关闭时本模块不参与编译，调用方回退手写检测器。onnxruntime 走 `load-dynamic`（DLL 随 exe 分发）。
//!
//! 不碰编号 / 板坐标系 / PnP / 板系归一化：只做"像素 → 结构"。

use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use super::feature_detect::FeatureObs;
use crate::config::AppConfig;
use ort::session::Session;
use ort::value::Tensor;

const IN_W: usize = 640;
const IN_H: usize = 400;
const ROI: usize = 32;
const KIND_NAMES: [&str; 5] = ["hole", "slot", "rect", "hex", "cross"];

struct Models {
    pos: Session,
    cls: Option<Session>,
}

static MODELS: OnceLock<Mutex<Option<Models>>> = OnceLock::new();

/// 在一张灰度图上检出所有目标（位置 + 分类）。
pub(crate) fn detect(cfg: &AppConfig, gray: &[u8], w: u32, h: u32) -> Result<Vec<FeatureObs>> {
    ensure!(w > 0 && h > 0, "图像尺寸为零");
    ensure!(
        gray.len() >= (w as usize) * (h as usize),
        "灰度缓冲长度 {} 小于 {w}×{h}",
        gray.len()
    );
    let slot = MODELS.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(load(cfg)?);
    }
    let m = guard.as_mut().unwrap();
    run(m, cfg, gray, w as usize, h as usize)
}

fn load(cfg: &AppConfig) -> Result<Models> {
    let dll = find_ort_dll()?;
    let env = ort::environment::init_from(&dll)
        .with_context(|| format!("加载 onnxruntime 失败：{}", dll.display()))?
        .build()
        .context("初始化 onnxruntime 失败")?;
    let pos_path = resolve(&cfg.vision.detect.pos_model)?;
    let pos = Session::builder(&env)?
        .commit_from_file(&pos_path)
        .with_context(|| format!("加载位置模型失败：{}", pos_path.display()))?;
    let cls = if cfg.vision.detect.cls_model.trim().is_empty() {
        None
    } else {
        let p = resolve(&cfg.vision.detect.cls_model)?;
        Some(
            Session::builder(&env)?
                .commit_from_file(&p)
                .with_context(|| format!("加载分类模型失败：{}", p.display()))?,
        )
    };
    Ok(Models { pos, cls })
}

/// 解析 `onnxruntime.dll`：`ORT_DYLIB_PATH` → exe 目录 → cwd → exe 上 1~3 级。
///
/// 动态加载（`load-dynamic`）下 DLL 随 exe 分发，不链接进 exe；找不到时给出明确路径提示。
fn find_ort_dll() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
        bail!("ORT_DYLIB_PATH 指向的文件不存在：{}", p.display());
    }
    let name = "onnxruntime.dll";
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            cands.push(d.join(name));
            let mut c = d.to_path_buf();
            for _ in 0..=3 {
                cands.push(c.join(name));
                match c.parent() {
                    Some(p2) => c = p2.to_path_buf(),
                    None => break,
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join(name));
    }
    for c in &cands {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!("找不到 {name}（试过：{cands:?}）；请把它放到 exe 同目录，或设置 ORT_DYLIB_PATH")
}

/// 解析模型路径：绝对路径直接用；相对路径依次试 cwd、exe 目录及其上 1~3 级
/// （双击 exe 时 cwd 是 `target/release/examples`，模型在 `my_arm_app/train/models`）。
fn resolve(p: &str) -> Result<PathBuf> {
    let raw = Path::new(p);
    if raw.is_absolute() {
        if raw.is_file() {
            return Ok(raw.to_path_buf());
        }
        bail!("模型文件不存在：{}", raw.display());
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join(raw));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            let mut c = d.to_path_buf();
            for _ in 0..=3 {
                cands.push(c.join(raw));
                match c.parent() {
                    Some(p2) => c = p2.to_path_buf(),
                    None => break,
                }
            }
        }
    }
    for c in &cands {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!("找不到模型 {}（试过：{cands:?}）", p)
}

fn run(m: &mut Models, cfg: &AppConfig, gray: &[u8], w: usize, h: usize) -> Result<Vec<FeatureObs>> {
    let d = &cfg.vision.detect;
    let small = down2(gray, w, h)?;
    let mut data = vec![0f32; IN_W * IN_H];
    for i in 0..IN_W * IN_H {
        data[i] = small[i] as f32 / 255.0;
    }

    let t = Tensor::from_array(([1usize, 1, IN_H, IN_W], data))?;
    let outs = m.pos.run(ort::inputs!["x" => t])?;
    let (_shape, vals) = outs["logits"]
        .try_extract_tensor::<f32>()
        .context("位置模型输出提取失败")?;
    ensure!(vals.len() >= 2 * IN_W * IN_H, "位置模型输出维度不符");

    // 前景概率：2 类 logits 先做 softmax（等价于 sigmoid(l1 - l0)）
    let plane = IN_W * IN_H;
    let mut mask = vec![false; plane];
    for i in 0..plane {
        let p1 = 1.0 / (1.0 + (-(vals[plane + i] - vals[i]) as f64).exp());
        mask[i] = p1 > d.fg_thresh;
    }

    let blobs = connected(&mask);
    let mut out = Vec::new();
    // 被分类模型判为 unknown 的候选数：负面样本训练的目的就是让这些候选被拒识，
    // 这个计数用来在日志里区分"位置网没检出"与"检出了但类型不认识"。
    let mut unknown_rejected = 0usize;
    for b in blobs {
        if b.area < d.min_area_px {
            continue;
        }
        // 640 尺度 → 全分辨率
        let sx = w as f64 / IN_W as f64;
        let sy = h as f64 / IN_H as f64;
        let u = b.sx / b.area as f64 * sx;
        let v = b.sy / b.area as f64 * sy;
        let area_full = b.area as f64 * sx * sy;
        let mut r_px = (area_full / std::f64::consts::PI).sqrt();
        let axis = 0.5 * (2.0 * b.mu11).atan2(b.mu20 - b.mu02);

        // 分类：按全分辨率半径裁 ROI
        let mut kind = "point".to_string();
        if let Some(cls) = m.cls.as_mut() {
            let s = ((2.4 * r_px).max(10.0)) as usize;
            let roi = crop_roi(gray, w, h, u, v, s);
            let roi32 = resize_area(&roi.0, roi.1, roi.1, ROI, ROI);
            let mut rd = vec![0f32; ROI * ROI];
            for i in 0..ROI * ROI {
                rd[i] = roi32[i] as f32 / 255.0;
            }
            let rt = Tensor::from_array(([1usize, 1, ROI, ROI], rd))?;
            let couts = cls.run(ort::inputs!["x" => rt])?;
            let (_cs, cvals) = couts["logits"]
                .try_extract_tensor::<f32>()
                .context("分类模型输出提取失败")?;
            let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
            // **必须覆盖全部 logits**：分类模型输出 `KIND_NAMES.len() + 1` 类（最后一类是
            // unknown）。只在 `KIND_NAMES` 范围内取 argmax 会把"最自信 unknown"读成某个具体类型。
            for (k, &value) in cvals.iter().enumerate() {
                if value > best {
                    best = value;
                    bi = k;
                }
            }
            let cls_len = cvals.len();
            ensure!(
                cls_len == KIND_NAMES.len() || cls_len == KIND_NAMES.len() + 1,
                "分类模型输出 {} 类，与 KIND_NAMES 的 {} 类（含 unknown）不一致：请用当前训练脚本导出的模型",
                cls_len,
                KIND_NAMES.len()
            );
            // 判为 unknown：整条候选丢弃（不产出工作点）
            if cls_len == KIND_NAMES.len() + 1 && bi == KIND_NAMES.len() {
                unknown_rejected += 1;
                continue;
            }
            // softmax 置信度只在做阈值判断时用
            let conf = softmax_conf(cvals);
            if conf >= d.min_cls_conf {
                kind = KIND_NAMES[bi].to_string();
            }
            if kind == "slot" {
                let bw = (b.max_x - b.min_x + 1) as f64 * sx;
                let bh = (b.max_y - b.min_y + 1) as f64 * sy;
                r_px = bw.min(bh) / 2.0;
            }
        }

        let roundness = 4.0 * std::f64::consts::PI * b.area as f64
            / (b.border.max(1) as f64).powi(2);
        let bw = (b.max_x - b.min_x + 1) as f64;
        let bh = (b.max_y - b.min_y + 1) as f64;
        let fill = (b.area as f64 / (bw * bh)).clamp(0.0, 1.0);
        let quality = (roundness.clamp(0.0, 1.0) * fill).sqrt();

        out.push(FeatureObs {
            kind,
            u_px: u,
            v_px: v,
            quality,
            frames: 1,
            id_hint: None,
            axis_px: Some(axis),
            radius_px: Some(r_px),
        });
    }
    if unknown_rejected > 0 {
        println!(
            "[识别] 分类模型拒识 {} 个候选（unknown）：位置网检出了、类型不认得，按设计不产出工作点",
            unknown_rejected
        );
    }
    Ok(out)
}

fn softmax_conf(logits: &[f32]) -> f64 {
    if logits.is_empty() {
        return 0.0;
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    let mut best = 0f64;
    for &x in logits {
        let e = ((x - mx) as f64).exp();
        sum += e;
        if e > best {
            best = e;
        }
    }
    best / sum
}

/// 2×2 平均降采样（主图 1280×800 → 640×400，与训练时的 INTER_AREA 同口径）。
fn down2(gray: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
    ensure!(w % 2 == 0 && h % 2 == 0, "图像尺寸必须为偶数（{w}×{h}）");
    let (tw, th) = (w / 2, h / 2);
    ensure!(tw == IN_W && th == IN_H, "输入应为 1280×800（当前 {w}×{h}）");
    let mut out = vec![0u8; tw * th];
    for y in 0..th {
        for x in 0..tw {
            let mut sum = 0u32;
            for dy in 0..2 {
                for dx in 0..2 {
                    sum += gray[(y * 2 + dy) * w + x * 2 + dx] as u32;
                }
            }
            out[y * tw + x] = (sum / 4) as u8;
        }
    }
    Ok(out)
}

/// 通用面积平均缩放（ROI → 32×32）。
fn resize_area(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize) -> Vec<u8> {
    let mut out = vec![0u8; tw * th];
    for ty in 0..th {
        let y0 = ty * sh / th;
        let y1 = (((ty + 1) * sh + th - 1) / th).min(sh).max(y0 + 1);
        for tx in 0..tw {
            let x0 = tx * sw / tw;
            let x1 = (((tx + 1) * sw + tw - 1) / tw).min(sw).max(x0 + 1);
            let mut sum = 0u32;
            let mut n = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += src[y * sw + x] as u32;
                    n += 1;
                }
            }
            out[ty * tw + tx] = (sum / n.max(1)) as u8;
        }
    }
    out
}

/// 以 (u,v) 为中心裁边宽 s 的方形 ROI（越界用边缘像素填充）。
fn crop_roi(gray: &[u8], w: usize, h: usize, u: f64, v: f64, s: usize) -> (Vec<u8>, usize) {
    let s = s.max(4);
    let x0 = (u - s as f64 / 2.0).round() as i64;
    let y0 = (v - s as f64 / 2.0).round() as i64;
    let mut out = vec![0u8; s * s];
    for y in 0..s {
        for x in 0..s {
            let sx = (x0 + x as i64).clamp(0, w as i64 - 1) as usize;
            let sy = (y0 + y as i64).clamp(0, h as i64 - 1) as usize;
            out[y * s + x] = gray[sy * w + sx];
        }
    }
    (out, s)
}

struct Blob {
    area: usize,
    sx: f64,
    sy: f64,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    border: usize,
    mu20: f64,
    mu02: f64,
    mu11: f64,
}

/// 8 邻域连通域（显式栈，避免递归）。
fn connected(mask: &[bool]) -> Vec<Blob> {
    let w = IN_W;
    let h = IN_H;
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if seen[start] || !mask[start] {
            continue;
        }
        stack.clear();
        stack.push(start);
        seen[start] = true;
        let mut area = 0usize;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut min_x = usize::MAX;
        let mut max_x = 0usize;
        let mut min_y = usize::MAX;
        let mut max_y = 0usize;
        let mut border = 0usize;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            area += 1;
            sx += x as f64;
            sy += y as f64;
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            let mut is_border = false;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        is_border = true;
                        continue;
                    }
                    let ni = ny as usize * w + nx as usize;
                    if !mask[ni] {
                        is_border = true;
                    } else if !seen[ni] {
                        seen[ni] = true;
                        stack.push(ni);
                    }
                }
            }
            if is_border {
                border += 1;
            }
        }
        let n = area as f64;
        let (cx, cy) = (sx / n, sy / n);
        // 二阶中心矩按 blob 的 bbox 重算太贵，这里用一阶近似（质心已知）：
        let mut mu20 = 0.0;
        let mut mu02 = 0.0;
        let mut mu11 = 0.0;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                if !mask[y * w + x] {
                    continue;
                }
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                mu20 += dx * dx;
                mu02 += dy * dy;
                mu11 += dx * dy;
            }
        }
        out.push(Blob {
            area,
            sx,
            sy,
            min_x,
            max_x,
            min_y,
            max_y,
            border,
            mu20: mu20 / n,
            mu02: mu02 / n,
            mu11: mu11 / n,
        });
    }
    out
}
