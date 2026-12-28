//! `Data_Warehouse` 批次生成器。
//!
//! # 产出格式（对齐 `_ai_handoff/tools/gen_sim_multiview_depth.py` 的契约）
//!
//! ```text
//! <root>/<批次目录>/
//!   meta.json                         场景/内参/每视位位姿/深度中位
//!   view_00_<标签>/
//!     frame_000.bin ... frame_NNN.bin u16 小端、行优先、848×530、0.1mm、0 = 无效
//!     timestamps.csv                 frame_index,t_unix_ms,t_rel_ms
//! ```
//!
//! **不能改这个格式**：`_ai_handoff/tools/validate_dataset.py` 与生产链
//! `depth_cloud_from_frames` 都按它读。字段名同理。
//!
//! # 生成路径就是 M1
//!
//! 每视位：
//!
//! 1. **在 640×400 渲染 + 生成噪声**（`NoiseEngine::new` 的默认口径）；
//! 2. **双线性上采样到 848×530**（[`crate::sim_lab::noise::bilinear_upsample`]）；
//! 3. 编码成 u16 写盘。
//!
//! 为什么不"848 渲染 + 848 噪声"：见 [`crate::sim_lab::noise`] 模块文档。
//! 结论是那样做相邻同码率只有 0.109（实机 0.40），**重复结构造不出来**。
//!
//! # 零过程文件 + 原子提交
//!
//! 全部内容先写 `.building_<ts>/`，全部成功后 **rename** 成正式名。
//! 被中断时 `.building_` 保留（可人工取用），正式目录不会出现"半个批次"——
//! 半批次比没批次更危险：校验脚本会把缺帧当"丢帧"，从而污染统计。
//!
//! 同参数重跑会新建时间戳目录，**不覆盖**已有批次。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::json;

use crate::sim_lab::field::{render_shape_par, shape_of, Intr640, ShapeKind};
use crate::sim_lab::noise::{bilinear_upsample, NoiseEngine, NoiseMode, NoiseModel};
use crate::sim_lab::view_gen::{to_pose, StationLayout, ViewPattern};
use crate::sim_lab::field::LH as LW640;
use crate::sim_lab::field::LW as LWSRC;

/// 一个批次的参数。
#[derive(Clone)]
pub struct BatchSpec {
    /// **完整形状**，不是 `kind + 半径`。
    ///
    /// 只带种类与半径的话，UI 里调好的长宽（`lx/ly`）、曲率半径（`r_mm`）、
    /// 幅值（`amp_mm`）、波长、STL 全会被丢掉 —— 覆盖热图用的是 UI 的 spec，
    /// 批次用的是 `shape_of(kind, half)` 的默认值，两者会**不是同一个工件**。
    pub shape: crate::sim_lab::field::ShapeSpec,
    pub pattern: ViewPattern,
    pub stations: StationLayout,
    pub frames: usize,
    pub mode: NoiseMode,
    pub seed: u64,
    pub threads: usize,
    /// 输出分辨率（实机档 848×530）
    pub w: usize,
    pub h: usize,
    /// 场景名（目录名第二段，`Data_Warehouse` 规定：`mv_sim_<场景>_<视位表>_<时间戳>`）
    pub scene: String,
    /// 视位表名（目录名第三段）：`ring` / `legacy`
    pub layout: String,
    /// `meta.json` 的 `scene_note`
    pub note: String,
}

impl Default for BatchSpec {
    fn default() -> Self {
        Self {
            shape: shape_of(ShapeKind::Saddle, 100.0),
            pattern: ViewPattern::ring_production(280.0),
            stations: StationLayout::Single,
            frames: 60,
            mode: NoiseMode::SevereV3,
            seed: 20_261_228,
            threads: 8,
            w: 848,
            h: 530,
            scene: "indoor".to_string(),
            layout: "ring".to_string(),
            note: "仿真数据（解析几何 + 标定噪声），不是实机采集".to_string(),
        }
    }
}

impl BatchSpec {
    /// 视位总数（站位 × 每站视位）。
    pub fn view_count(&self) -> usize {
        self.stations.offsets().len() * self.pattern.views().len()
    }

    /// 预估磁盘占用（字节）。**按实际写入量估**：每帧 `w·h·2` 字节。
    pub fn est_bytes(&self) -> u64 {
        (self.view_count() * self.frames * self.w * self.h * 2) as u64
    }

    /// 预估耗时（秒）。依据：640 渲染 ~10 ms/视位 + 引擎 new ~0.3 s/视位
    /// + 每帧 640 噪声 ~0.13 s（`previewbench` §3.9 实测）。
    pub fn est_seconds(&self) -> f64 {
        let per_view = 0.01 + 0.30 + self.frames as f64 * 0.135;
        self.view_count() as f64 * per_view
    }

    pub fn summary(&self) -> String {
        format!(
            "{} 视位 × {} 帧 = {} 帧（{:.0} MB，预计 {:.0} s）",
            self.view_count(),
            self.frames,
            self.view_count() * self.frames,
            self.est_bytes() as f64 / 1e6,
            self.est_seconds()
        )
    }
}

/// 生成过程的进度事件（UI 进度条/日志用）。
#[derive(Clone, Debug)]
pub enum Progress {
    /// 开始，总数
    Start { views: usize, frames: usize, est_s: f64 },
    /// 一个视位开始
    ViewStart { idx: usize, label: String },
    /// 一个视位完成
    ViewDone {
        idx: usize,
        depth_med_mm: f64,
        valid_frac: f64,
        elapsed_s: f64,
        eta_s: f64,
    },
    /// 全部完成（rename 之前）
    Finish { dir: String, elapsed_s: f64 },
}

/// 生成结果。
#[derive(Clone, Debug)]
pub struct BatchResult {
    pub dir: PathBuf,
    pub views: usize,
    pub frames_per_view: usize,
    pub bytes: u64,
    pub elapsed_s: f64,
    /// 各视位深度中位的均值（mm）
    pub depth_med_mm: f64,
    /// 各视位有效像素占比的均值
    pub valid_frac: f64,
}

fn stamp_now() -> String {
    // 只用系统时间，不引 chrono：`YYYYMMDD_HHMMSS` 由 `SystemTime` 拆出来
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // UTC 秒 → 本地时间偏移不查表，直接按 UTC 拼（目录名只需可排序、唯一）
    let (y, mo, da, hh, mi, ss) = civil_from_unix(d as i64);
    format!("{y:04}{mo:02}{da:02}_{hh:02}{mi:02}{ss:02}")
}

/// 1970 起的秒 → `(Y, M, D, h, m, s)`（UTC，Howard Hinnant 的 `civil_from_days`）。
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (hh, mi, ss) = (
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    );
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let da = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if mo <= 2 { y + 1 } else { y };
    (y, mo, da, hh, mi, ss)
}

/// 形状的短名（目录名用，不含空格/标点）。
fn shape_slug(k: ShapeKind) -> &'static str {
    match k {
        ShapeKind::Plane => "plane",
        ShapeKind::Saddle => "saddle",
        ShapeKind::Dome => "dome",
        ShapeKind::Bowl => "bowl",
        ShapeKind::CylRidge => "cylridge",
        ShapeKind::CylGroove => "cylgroove",
        ShapeKind::Ripple => "ripple",
        ShapeKind::Step => "step",
        ShapeKind::Stl => "stl",
    }
}

/// 检查目标盘的剩余空间。`need` 字节。
fn check_disk(root: &Path, need: u64) -> Result<u64> {
    // 不引 sysinfo：用 `fsutil` 太脏，改为"写一个 1 字节探针 + 让 OS 决定"。
    // 真正的剩余空间查询在 Windows 上要 `GetDiskFreeSpaceExW`，这里用
    // `std::fs` 的元数据拿不到容量——所以**只做可写性检查**，
    // 空间不足交给写盘错误（错误信息里有 os error 112）。
    std::fs::create_dir_all(root).with_context(|| format!("建目录失败：{}", root.display()))?;
    let probe = root.join(".dsh_disk_probe");
    std::fs::write(&probe, b"x").with_context(|| format!("目录不可写：{}", root.display()))?;
    // 探针当场删掉——**这不是过程文件**，它存在的时间是两次 syscall 之间
    let _ = std::fs::remove_file(&probe);
    Ok(need)
}

/// 跑一个批次。`progress` 为 `None` 时不回调（命令行用）。
pub fn run(
    spec: &BatchSpec,
    root: &Path,
    intr: &Intr640,
    progress: Option<&mut dyn FnMut(Progress)>,
) -> Result<BatchResult> {
    let t_all = Instant::now();
    let shape = spec.shape.clone();
    let plan = crate::sim_lab::view_gen::Plan::build(spec.pattern.clone(), spec.stations.clone());
    let stamp = stamp_now();
    // **命名是硬规定**（`Data_Warehouse/README.md`）：
    // `mv_sim_<场景>_<视位表>_<YYYYMMDD>_<HHMMSS>`
    // 场景/视位表在前、时间戳在后——这样同一场景的批次在目录列表里**排在一起**，
    // 按时间戳自然排序。写成 `<时间戳>_<形状>` 会让所有批次按时间穿插，找同场景要翻全部。
    let dir_name = format!(
        "mv_sim_{}_{}_{}",
        spec.scene, spec.layout, stamp
    );
    let final_dir = root.join(&dir_name);
    let building = root.join(format!(".building_{dir_name}"));
    if final_dir.exists() {
        anyhow::bail!("目标目录已存在，不覆盖：{}", final_dir.display());
    }
    check_disk(root, spec.est_bytes())?;
    std::fs::create_dir_all(&building)
        .with_context(|| format!("建过程目录失败：{}", building.display()))?;

    let mut prog = progress;
    if let Some(f) = prog.as_deref_mut() {
        f(Progress::Start {
            views: plan.len(),
            frames: spec.frames,
            est_s: spec.est_seconds(),
        });
    }

    // 噪声模型每视位重建（`new` 的 σ 场/风险场是视位相关的，不能跨视位复用）
    let model = NoiseModel::for_mode(spec.mode);
    let intr_640 = Intr640 {
        fx: intr.fx,
        fy: intr.fy,
        cx: intr.cx,
        cy: intr.cy,
    };

    let mut views_json = Vec::with_capacity(plan.len());
    let mut total_bytes: u64 = 0;
    let mut clipped_all: usize = 0;
    let mut med_all = Vec::with_capacity(plan.len());
    let mut valid_all = Vec::with_capacity(plan.len());

    for (vi, pv) in plan.views.iter().enumerate() {
        let pose = to_pose(&pv.spec, shape.g0_mm, pv.station_xy);
        let label = format!(
            "站{}_{}",
            pv.station,
            pv.spec.label
        );
        if let Some(f) = prog.as_deref_mut() {
            f(Progress::ViewStart {
                idx: vi,
                label: label.clone(),
            });
        }

        // ---- 1) 640×400 渲染（M1 的源分辨率）----
        let (rv640, _) = render_shape_par(&shape, &pose, &intr_640, LWSRC, LW640, spec.threads);
        // 噪声引擎要 0.1mm 码值以外的原始 z（mm）与 kind
        let mut eng = NoiseEngine::new(model.clone(), &rv640.z, &rv640.kind, spec.seed + vi as u64);

        // ---- 2) 逐帧：640 噪声 → 上采样 848 → 写盘 ----
        let vdir = building.join(format!("view_{:02}_{}", vi, label));
        std::fs::create_dir_all(&vdir)
            .with_context(|| format!("建视位目录失败：{}", vdir.display()))?;
        let mut t_rel = 0.0f64;
        let mut p50s = Vec::with_capacity(spec.frames);
        let mut valids = Vec::with_capacity(spec.frames);
        let mut clipped_total = 0usize;
        // 每帧的帧间隔（实机 30 fps，但采集侧是"请求-响应"节奏，这里按 33.3 ms 累加）
        const DT_MS: f64 = 33.3;
        for fi in 0..spec.frames {
            let raw = eng.next_depth();
            // ---- 码值清洗（这一步不做，写出来的数据会被下游当"近端有效点"）----
            //
            // 两类脏值：
            // 1. `kind == 0`（无表面）的像素——噪声引擎的飞点/热像素可能给它写值；
            // 2. 值域外的码值——冒烟测试实测出现过 `0.1 mm`（码值 1），
            //    那是相干回退失败留下的、物理上不可能存在的深度。
            //
            // 实机近端是 225 mm（Gemini 305 下限）。冒烟测试发现噪声引擎会往
            // 工件边缘写出 5~50 mm 的码值——物理上不可能。这里按 **20 mm（码值 200）**
            // 裁剪：余量足够（实机最近也才 225 mm），又不会碰到正常的近边缘。
            // 裁剪掉的像素数会记进 `meta.json.sim.clipped_pixels`，**不静默丢**。
            let mut clipped = 0usize;
            let d640: Vec<u16> = raw
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if rv640.kind[i] == 0 || *c < 200 || *c > 6000 {
                        if *c != 0 && rv640.kind[i] != 0 {
                            clipped += 1;
                        }
                        0
                    } else {
                        *c
                    }
                })
                .collect();
            let d848 = if spec.w == LWSRC && spec.h == LW640 {
                d640
            } else {
                // **掩膜一起上采样**：无效像素（0）不能参与插值。
                //
                // 只做值域裁剪是不够的——冒烟测试实测：无效区（0）与有效区（4191）
                // 交界处会插出 2000~500 码值的中间值，落在 20~50 mm，
                // 既躲过了"<200 判无效"的裁剪，又物理上不可能。
                //
                // 做法：把"有效"编码成 1000 一起插值，插完要求掩膜 ≥ 990
                // （即 8 邻域全是有效的），否则置 0。代价是轮廓边缘多丢不到 1 px，
                // 换来的是**写出去的数据里没有一个物理不可能值**。
                let mask: Vec<u16> = d640.iter().map(|c| if *c > 0 { 1000 } else { 0 }).collect();
                let m848 = bilinear_upsample(&mask, LWSRC, LW640, spec.w, spec.h);
                bilinear_upsample(&d640, LWSRC, LW640, spec.w, spec.h)
                    .into_iter()
                    .zip(m848)
                    .map(|(c, m)| {
                        if m >= 990 && (200..=6000).contains(&c) {
                            c
                        } else {
                            0
                        }
                    })
                    .collect()
            };
            // 码值：已经是 0.1mm；0（无表面）保持 0
            let path = vdir.join(format!("frame_{fi:03}.bin"));
            let mut f = std::fs::File::create(&path)
                .with_context(|| format!("建帧文件失败：{}", path.display()))?;
            let mut buf = Vec::with_capacity(d848.len() * 2);
            let mut sum: f64 = 0.0;
            let mut n_valid: usize = 0;
            for c in &d848 {
                buf.extend_from_slice(&c.to_le_bytes());
                if *c > 0 {
                    sum += *c as f64 * 0.1;
                    n_valid += 1;
                }
            }
            f.write_all(&buf)
                .with_context(|| format!("写帧失败：{}", path.display()))?;
            total_bytes += buf.len() as u64;
            p50s.push(if n_valid > 0 {
                sum / n_valid as f64
            } else {
                0.0
            });
            valids.push(n_valid as f64 / d848.len() as f64);
            clipped_total += clipped;
            t_rel += DT_MS;
            // 首/中/末帧存一份灰度图？**不做**——`gray.bmp` 是实机采集的副产品，
            // 仿真不需要掩膜/识别，生产链会跳过粗识别（`frame_from_latent` 同类处理）。
        }
        // timestamps.csv
        let base_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let mut csv = String::from("frame_index,t_unix_ms,t_rel_ms\n");
        for fi in 0..spec.frames {
            let rel = fi as f64 * DT_MS;
            csv.push_str(&format!("{fi},{},{rel:.3}\n", base_ms + rel as u64));
        }
        std::fs::write(vdir.join("timestamps.csv"), csv.as_bytes())
            .with_context(|| format!("写 timestamps 失败：{}", vdir.display()))?;

        let med = {
            let mut v = p50s.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v.get(v.len() / 2).cloned().unwrap_or(0.0)
        };
        let vf = if valids.is_empty() {
            0.0
        } else {
            valids.iter().sum::<f64>() / valids.len() as f64
        };
        med_all.push(med);
        valid_all.push(vf);

        // 位姿写成 pose7（x,y,z,rx,ry,rz，mm/rad）——与生产 `t_b_ci_pose7_mm` 同口径
        let q = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(pose.r));
        let (rx, ry, rz) = {
            let e = q.euler_angles();
            (e.0, e.1, e.2)
        };
        views_json.push(json!({
            "view": vi,
            "label": label,
            "dir": format!("view_{:02}_{}", vi, label),
            "target_joint_rad": serde_json::Value::Null,
            "actual_joint_rad": serde_json::Value::Null,
            "t_b_f_pose7_mm": serde_json::Value::Null,
            "t_b_ci_pose7_mm": [pose.c.x, pose.c.y, pose.c.z, rx, ry, rz],
            "depth_w": spec.w,
            "depth_h": spec.h,
            "frames_saved": spec.frames,
            "frames_dropped": 0,
            "frames_requested": spec.frames,
            "depth_median_mm": med,
            "valid_frac_mean": vf,
            "sim_view_spec": {
                "az_deg": pv.spec.az_deg,
                "tilt_deg": pv.spec.tilt_deg,
                "dist_mm": pv.spec.dist_mm,
                "station": pv.station,
                "station_xy_mm": [pv.station_xy.0, pv.station_xy.1],
            },
        }));

        if let Some(f) = prog.as_deref_mut() {
            let elapsed = t_all.elapsed().as_secs_f64();
            let done = vi + 1;
            let eta = if done > 0 {
                elapsed / done as f64 * (plan.len() - done) as f64
            } else {
                0.0
            };
            f(Progress::ViewDone {
                idx: vi,
                depth_med_mm: med,
                valid_frac: vf,
                elapsed_s: elapsed,
                eta_s: eta,
            });
        }
        clipped_all += clipped_total;
    }

    // ---- meta.json ----
    //
    // STL 摘要**先单独构造**：`json!` 里再嵌 `json!` 会触发宏递归上限
    // （实测报 `recursion limit reached while expanding json_internal!`）。
    let stl_json = shape.stl.as_ref().map(|s| {
        json!({
            "name": s.name,
            "tris": s.tris,
            "flatten_frac": s.flatten_frac,
            "note": "STL 已压成高度场；flatten_frac 是被压平的格子比例（悬垂/侧壁/内孔）",
        })
    });
    // ---- meta.json ----
    //
    // **拆成 sim_json + meta 两块**：`json!` 的展开深度有上限（默认 128），
    // 字段一多、再嵌一层子对象就会报
    // `recursion limit reached while expanding json_internal!`。
    // 先把子对象算成变量，主块里只引用名字。
    let sim_json = json!({
        "generator": "my_arm_app::sim_lab::batch",
        "note": "仿真数据：几何为解析渲染，噪声按实机统计标定；不是实机采集，禁止当实机证据使用",
        "shape": shape_slug(spec.shape.kind),
        "shape_kind": format!("{:?}", spec.shape.kind),
        "scene": spec.scene,
        "layout": spec.layout,
        "gray_bmp_note": "仿真不生成 *_gray.bmp：那是实机采集的副产品，生产链粗识别会跳过；缺失不影响 depth_cloud_from_frames",
        "shape_lx_mm": shape.rx(),
        "shape_ly_mm": shape.ry(),
        "shape_g0_mm": shape.g0_mm,
        "shape_amp_mm": shape.amp_mm,
        "shape_r_mm": shape.radius_mm(),
        "shape_wave_mm": shape.wave_mm,
        "shape_step_w_mm": shape.step_w_mm,
        "shape_self_height_mm": shape.self_height(81),
        "shape_floor_mm": shape.z_bounds(81).0,
        "shape_stl": stl_json,
        "seed": spec.seed,
        "noise_mode": format!("{:?}", spec.mode),
        "noise_migration": "M1: render+noise@640x400 -> bilinear upsample to output",
        "render_path": "A1 + coherent + parallel",
        "station_layout": spec.stations.label(),
        "view_pattern": spec.pattern.label(),
        "output_w": spec.w,
        "output_h": spec.h,
        "clipped_pixels": clipped_all,
        "clipped_note": "码值 <200（20mm）或 >6000（600mm）判无效、写 0；实机近端 225mm，不影响正常边缘",
        "depth_tol_note": "848 档实机噪声统计尚未标定；本批次只保证物理尺度换算正确",
    });
    let intr_json = json!({
        // 输出分辨率口径（848×530）；`Intr640` 是 640 口径，要按比例放大
        "fx": intr.fx * spec.w as f64 / LWSRC as f64,
        "fy": intr.fy * spec.h as f64 / LW640 as f64,
        "cx": intr.cx * spec.w as f64 / LWSRC as f64,
        "cy": intr.cy * spec.h as f64 / LW640 as f64,
    });
    let meta = json!({
        "tag": format!("multiview_sim_{}", spec.layout),
        "scene_note": spec.note,
        "captured_at_stamp": stamp,
        "captured_at_unix_ms": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0),
        "frames_per_view_requested": spec.frames,
        "depth_format": "u16_le_rowmajor_0.1mm_0invalid",
        "intrinsics": intr_json,
        "color_w": spec.w,
        "color_h": spec.h,
        "depth_stream_request_w": spec.w,
        "depth_stream_request_h": spec.h,
        "to_flange_pose7_mm": serde_json::Value::Null,
        "t_b_p_pose7_mm": serde_json::Value::Null,
        "q0_initial_joint_rad": serde_json::Value::Null,
        "sphere_center_b_mm": [0.0, 0.0, shape.g0_mm],
        "sphere_center_note": "仿真：工件参数域中心（p 系），非实机点云中位数",
        "view_order_note": format!(
            "{} × {}；站位在外层（同站连续采完再看下一站）",
            spec.stations.label(),
            spec.pattern.label()
        ),
        "elapsed_s": t_all.elapsed().as_secs_f64(),
        "views": views_json,
        "sim": sim_json,
    });
    let meta_txt = serde_json::to_string_pretty(&meta)?;
    std::fs::write(building.join("meta.json"), meta_txt.as_bytes())
        .with_context(|| format!("写 meta.json 失败：{}", building.display()))?;

    let elapsed_s = t_all.elapsed().as_secs_f64();
    if let Some(f) = prog.as_deref_mut() {
        f(Progress::Finish {
            dir: final_dir.display().to_string(),
            elapsed_s,
        });
    }

    // ---- 原子提交 ----
    std::fs::rename(&building, &final_dir).with_context(|| {
        format!(
            "rename 失败：{} → {}（过程目录已保留，可人工取用）",
            building.display(),
            final_dir.display()
        )
    })?;

    Ok(BatchResult {
        dir: final_dir,
        views: plan.len(),
        frames_per_view: spec.frames,
        bytes: total_bytes,
        elapsed_s,
        depth_med_mm: if med_all.is_empty() {
            0.0
        } else {
            med_all.iter().sum::<f64>() / med_all.len() as f64
        },
        valid_frac: if valid_all.is_empty() {
            0.0
        } else {
            valid_all.iter().sum::<f64>() / valid_all.len() as f64
        },
    })
}

/// 生成结果的一行摘要（日志/命令行）。
pub fn result_line(r: &BatchResult) -> String {
    format!(
        "批次 {}：{} 视位 × {} 帧，{:.1} MB，{:.1} s，深度中位 {:.1} mm，有效率 {:.3}",
        r.dir.display(),
        r.views,
        r.frames_per_view,
        r.bytes as f64 / 1e6,
        r.elapsed_s,
        r.depth_med_mm,
        r.valid_frac
    )
}

use nalgebra as na;
