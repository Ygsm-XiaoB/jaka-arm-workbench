//! `Data_Warehouse` 批次生成器。
//!
//! # 产出格式（对齐 `_ai_handoff/tools/gen_sim_multiview_depth.py` 的契约）
//!
//! ```text
//! <root>/<批次目录>/
//!   meta.json                         场景/内参/每视位位姿/深度中位
//!   generation_params.json            本次批次实际解析的生成参数（与参数快照值一致）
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

use crate::sim_lab::field::{render_shape_par, shape_of, Intr640, Pose, ShapeKind};
use crate::sim_lab::gray::{self, GrayOpts};
use crate::sim_lab::noise::{bilinear_upsample, NoiseEngine, NoiseMode, NoiseModel};
use crate::sim_lab::rng::Rnd;
use crate::sim_lab::view_gen::{to_pose, StationLayout, ViewPattern};
use crate::sim_lab::field::LH as LW640;
use crate::sim_lab::field::LW as LWSRC;

/// 批次要写出的内容：深度帧（`frame_NNN.bin`）/ 灰度图（`frame_NNN_gray.bmp`）/ 两者。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchContent {
    /// 只写深度帧（与旧版行为一致）
    DepthOnly,
    /// 只写灰度图（供检测/PnP，不写深度帧）
    GrayOnly,
    /// 深度帧 + 灰度图（默认）
    DepthAndGray,
}

impl BatchContent {
    pub fn slug(self) -> &'static str {
        match self {
            Self::DepthOnly => "depth_only",
            Self::GrayOnly => "gray_only",
            Self::DepthAndGray => "depth_and_gray",
        }
    }
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::DepthOnly => "仅深度图",
            Self::GrayOnly => "仅灰度图",
            Self::DepthAndGray => "深度图 + 灰度图",
        }
    }
    pub fn has_depth(self) -> bool {
        matches!(self, Self::DepthOnly | Self::DepthAndGray)
    }
    pub fn has_gray(self) -> bool {
        matches!(self, Self::GrayOnly | Self::DepthAndGray)
    }
}

impl Default for BatchContent {
    fn default() -> Self {
        Self::DepthAndGray
    }
}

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
    /// 相机位姿误差（手眼固定偏置 + 机械臂逐视位误差）；全 0 时与无误差路径逐位一致
    pub pose_err: crate::sim_lab::camera::PoseErrSpec,
    /// 灰度图（相机彩色流口径）宽高：默认 1280×800，与 config 内参口径一致
    pub gray_w: usize,
    pub gray_h: usize,
    /// 灰度图成像退化（PSF 模糊 σ px / 传感器噪声 σ DN）；默认全 0 = 理想干净图
    pub gray_opts: GrayOpts,
    /// 批次内容：深度帧 / 灰度图 / 两者（默认两者）
    pub content: BatchContent,
    /// 灰度图是否逐帧写出（false = 只写首/中/末帧）
    pub gray_every_frame: bool,
    /// 丢帧率（0..0.9；对深度帧与灰度帧都生效；首帧保留）
    pub drop_rate: f64,
    /// 时间戳相对 30fps 网格的高斯抖动 σ（ms；0 = 不抖）
    pub time_jitter_ms: f64,
    /// D2C 边缘混合半径（px；0 = 不混合）
    pub edge_mix_px: usize,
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
            // 深度输出与灰度同栅格（1280×800）；内部仍按实机请求档 848×530 生成后
            // 做 D2C 近似重采样（见 `run`）。
            w: 1280,
            h: 800,
            scene: "indoor".to_string(),
            layout: "ring".to_string(),
            note: "仿真数据（解析几何 + 标定噪声），不是实机采集".to_string(),
            pose_err: crate::sim_lab::camera::PoseErrSpec::default(),
            gray_w: gray::GRAY_W,
            gray_h: gray::GRAY_H,
            gray_opts: GrayOpts::default(),
            content: BatchContent::default(),
            gray_every_frame: false,
            drop_rate: 0.0,
            time_jitter_ms: 1.5,
            edge_mix_px: 6,
        }
    }
}

/// 位姿误差参数的 JSON（批次参数文件与 meta 共用一份口径）。
fn pose_err_json(e: &crate::sim_lab::camera::PoseErrSpec) -> serde_json::Value {
    json!({
        "handeye_trans_mm": e.handeye_trans_mm,
        "handeye_rot_deg": e.handeye_rot_deg,
        "robot_trans_mm": e.robot_trans_mm,
        "robot_rot_deg": e.robot_rot_deg,
        "seed": e.seed,
        "model": "T_true = T_nom · E_handeye · E_robot(view)（相机局部系右乘）；handeye 各视位相同、robot 逐视位独立；渲染用 T_true，meta.t_b_ci_pose7_mm 为 T_nom",
    })
}

impl BatchSpec {
    /// 本次批次的完整生成参数；像素坐标和随机种子可直接用于复算，视角与模态为最终解析值。
    pub fn to_json(&self, intr: &Intr640) -> Result<serde_json::Value> {
        use crate::sim_lab::field::{Outline, ShapeKind};
        use crate::sim_lab::view_gen::ViewPattern;
        use serde_json::{Map, Value};

        let shape = &self.shape;
        let shape_kind = match shape.kind {
            ShapeKind::Plane => "plane",
            ShapeKind::Saddle => "saddle",
            ShapeKind::Dome => "dome",
            ShapeKind::Bowl => "bowl",
            ShapeKind::CylRidge => "cyl_ridge",
            ShapeKind::CylGroove => "cyl_groove",
            ShapeKind::Ripple => "ripple",
            ShapeKind::Step => "step",
            ShapeKind::Stl => "stl",
            ShapeKind::Checkerboard => "checkerboard",
        };
        let outline = match shape.outline {
            Outline::Rect => "rect",
            Outline::Disk => "disk",
        };
        let stl = if let Some(field) = &shape.stl {
            // 高度场保存全部格点、原文件来源及各布尔运算步，不依赖原 STL 路径。
            // 不序列化本地来源路径，参数文件可以随批次搬到其他机器。
            // 当前结构不持有公开高度场，保留实际导入件的可识别信息，避免凭空另外实现 STL 读取。
            json!({
                "name": field.name.as_str(),
                "tris": field.tris,
                "flatten_frac": field.flatten_frac,
                "heightfield_note": "高度场由 STL 导入并随批次渲染；此处不另存 STL 网格或栅格",
            })
        } else {
            Value::Null
        };
        let shape_json = json!({
            "kind": shape_kind,
            "half_mm": shape.half_mm,
            "lx_mm": shape.rx(),
            "ly_mm": shape.ry(),
            "g0_mm": shape.g0_mm,
            "amp_mm": shape.amp_mm,
            "wave_mm": shape.wave_mm,
            "step_w_mm": shape.step_w_mm,
            "r_mm": shape.radius_mm(),
            "outline": outline,
            "stl_heightfield": stl,
            "checker_cols": shape.checker_cols,
            "checker_rows": shape.checker_rows,
            "checker_square_mm": shape.checker_square_mm,
        });
        let pattern_json = match &self.pattern {
            ViewPattern::Ring { count, tilt_deg, dist_mm } => json!({
                "type": "ring", "count": count, "tilt_deg": tilt_deg, "dist_mm": dist_mm,
            }),
            ViewPattern::Sphere {
                n_az, n_tilt, tilt_min_deg, tilt_max_deg, dist_mm,
            } => json!({
                "type": "sphere", "n_az": n_az, "n_tilt": n_tilt,
                "tilt_min_deg": tilt_min_deg, "tilt_max_deg": tilt_max_deg, "dist_mm": dist_mm,
            }),
            ViewPattern::Random {
                count, az_lo, az_hi, tilt_lo, tilt_hi, dist_mm, seed,
            } => json!({
                "type": "random", "count": count, "az_lo_deg": az_lo, "az_hi_deg": az_hi,
                "tilt_lo_deg": tilt_lo, "tilt_hi_deg": tilt_hi, "dist_mm": dist_mm, "seed": seed,
            }),
            ViewPattern::Manual { views } => json!({
                "type": "manual",
                "views": views.iter().map(|v| json!({
                    "az_deg": v.az_deg, "tilt_deg": v.tilt_deg, "dist_mm": v.dist_mm,
                    "label": v.label,
                })).collect::<Vec<_>>(),
            }),
        };
        let stations_json = match &self.stations {
            StationLayout::Single => json!({"type": "single"}),
            StationLayout::Arc { radius_mm, n, span_deg } => json!({
                "type": "arc", "radius_mm": radius_mm, "n": n, "span_deg": span_deg,
            }),
            StationLayout::Raster { nx, ny, pitch_mm } => json!({
                "type": "raster", "nx": nx, "ny": ny, "pitch_mm": pitch_mm,
            }),
        };
        let mode = match self.mode {
            NoiseMode::Clean => "Clean",
            NoiseMode::Baseline => "Baseline",
            NoiseMode::Mild => "Mild",
            NoiseMode::Severe => "Severe",
            NoiseMode::SevereV2 => "SevereV2",
            NoiseMode::SevereV3 => "SevereV3",
            NoiseMode::Glare => "Glare",
        };
        let noise_json = json!({
            "mode": mode,
            "sigma_scale": 1.0,
            "render_width": LWSRC,
            "render_height": LW640,
            "encoding": "u16_le_rowmajor_0.1mm_0invalid",
            "upsample": "bilinear, zero-mask preserved",
            "glare": {
                "reference_short_side": 400.0,
                "half_axis_frac": 0.13,
                "aspect": [1.0, 1.65],
                "frame_scale": [0.94, 1.06],
                "frame_aspect": [0.93, 1.07],
                "invalid_core_radius": [0.68, 1.0],
                "edge_noise_log_sd": 0.22,
                "core_miss_persistence": 0.86,
                "halo_corruption": 0.48,
                "halo_layer_mm": 10.0,
                "position": "convex hull of rendered workpiece, fixed per view; eccentricity and angle drawn from view seed",
            },
        });
        let mut params = Map::new();
        params.insert("schema_version".into(), json!(1));
        params.insert("generator".into(), json!("my_arm_app::sim_lab::batch"));
        params.insert("is_simulated".into(), json!(true));
        params.insert("scene".into(), json!(self.scene));
        params.insert("layout".into(), json!(self.layout));
        params.insert("scene_note".into(), json!(self.note));
        params.insert("shape".into(), shape_json);
        params.insert("view_pattern".into(), pattern_json);
        params.insert("stations".into(), stations_json);
        params.insert("frames_per_view".into(), json!(self.frames));
        params.insert("noise".into(), noise_json);
        params.insert("seed".into(), json!(self.seed));
        params.insert("threads".into(), json!(self.threads));
        params.insert("output_width".into(), json!(self.w));
        params.insert("output_height".into(), json!(self.h));
        params.insert("content".into(), json!(self.content.slug()));
        params.insert("gray_every_frame".into(), json!(self.gray_every_frame));
        params.insert("drop_rate".into(), json!(self.drop_rate));
        params.insert("time_jitter_ms".into(), json!(self.time_jitter_ms));
        params.insert("edge_mix_px".into(), json!(self.edge_mix_px));
        params.insert(
            "camera".into(),
            json!({
                "intrinsics_640": {
                    "fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy,
                    "k1": intr.k1, "k2": intr.k2, "k3": intr.k3, "p1": intr.p1, "p2": intr.p2,
                },
                "intrinsics_output": {
                    "width": self.w, "height": self.h,
                    "fx": intr.fx * self.w as f64 / LWSRC as f64,
                    "fy": intr.fy * self.h as f64 / LW640 as f64,
                    "cx": intr.cx * self.w as f64 / LWSRC as f64,
                    "cy": intr.cy * self.h as f64 / LW640 as f64,
                    "k1": intr.k1, "k2": intr.k2, "k3": intr.k3, "p1": intr.p1, "p2": intr.p2,
                },
                "pose_error": pose_err_json(&self.pose_err),
            }),
        );
        params.insert(
            "image".into(),
            json!({
                "enabled": self.content.has_gray(),
                "width": self.gray_w,
                "height": self.gray_h,
                "format": "8-bit grayscale BMP（view_XX/frame_NNN_gray.bmp，首/中/末帧）",
                "blur_sigma_px": self.gray_opts.blur_sigma_px,
                "noise_sigma_dn": self.gray_opts.noise_sigma_dn,
                "black_dn": self.gray_opts.black_dn,
                "white_dn": self.gray_opts.white_dn,
                "background_dn": self.gray_opts.background_dn,
                "vignette": self.gray_opts.vignette,
                "gradient": self.gray_opts.gradient,
                "shadow": self.gray_opts.shadow,
                "highlight_dn": self.gray_opts.highlight_dn,
                "highlight_sigma_px": self.gray_opts.highlight_sigma_px,
                "highlight_seed": self.gray_opts.highlight_seed,
                "jpeg_quality": self.gray_opts.jpeg_quality,
                "exposure_jitter": self.gray_opts.exposure_jitter,
                "link_highlight_depth": self.gray_opts.link_highlight_depth,
                "board_gray_dn": {"black": self.gray_opts.black_dn, "white": self.gray_opts.white_dn, "background": self.gray_opts.background_dn},
                "depth_request_w": 848,
                "depth_request_h": 530,
                "d2c_resample": "nearest-neighbour 848×530 → output（默认1280×800，模拟D2C重投影重复格）",
                "edge_mix_px": self.edge_mix_px,
                "drop_rate": self.drop_rate,
                "time_jitter_ms": self.time_jitter_ms,
                "gray_every_frame": self.gray_every_frame,
                "note": "替代相机原始灰度图：棋盘板按真值相机位姿/渲染内参投影成黑白格；可由 vision::detect::detect_and_solve 直接检测/PnP；非棋盘形状为高度场明暗近似图",
            }),
        );
        Ok(Value::Object(params))
    }

    /// 独立保存参数；请只在预览与界面中的噪声参数一致时调用。
    pub fn write_params_json(&self, root: &Path, intr: &Intr640) -> Result<PathBuf> {
        let stamp = timestamp_now();
        std::fs::create_dir_all(root).with_context(|| format!("建参数目录失败：{}", root.display()))?;
        for k in 0..1000 {
            let suffix = if k == 0 { String::new() } else { format!("_{k:03}") };
            let path = root.join(format!("sim_params_{stamp}{suffix}.json"));
            let text = serde_json::to_string_pretty(&self.to_json(intr)?)?;
            match write_new_file(&path, text.as_bytes()) {
                Ok(()) => return Ok(path),
                Err(_) if path.exists() => continue,
                Err(e) => return Err(e),
            }
        }
        anyhow::bail!("无法分配独立的参数文件名，请稍后重试")
    }

    /// 视位总数（站位 × 每站视位）。
    pub fn view_count(&self) -> usize {
        self.stations.offsets().len() * self.pattern.views().len()
    }

    /// 预估磁盘占用（字节）：按 `content` 计深度帧与首/中/末帧灰度 BMP。
    pub fn est_bytes(&self) -> u64 {
        let depth = if self.content.has_depth() {
            (self.view_count() * self.frames * self.w * self.h * 2) as u64
        } else {
            0
        };
        let n_gray = if self.gray_every_frame {
            self.frames
        } else if self.frames <= 1 {
            1
        } else if self.frames == 2 {
            2
        } else {
            3
        };
        let gray_bytes = if self.content.has_gray() {
            (self.view_count() * n_gray * (self.gray_w * self.gray_h + 1078)) as u64
        } else {
            0
        };
        depth + gray_bytes
    }

    /// 预估耗时（秒）。依据：640 渲染 ~10 ms/视位 + 引擎 new ~0.3 s/视位
    /// + 每帧 640 噪声 ~0.13 s（`previewbench` §3.9 实测）。
    pub fn est_seconds(&self) -> f64 {
        let n_gray = if self.gray_every_frame {
            self.frames as f64
        } else {
            if self.frames <= 1 { 1.0 } else if self.frames == 2 { 2.0 } else { 3.0 }
        };
        let per_view = 0.01
            + if self.content.has_depth() { 0.30 + self.frames as f64 * 0.135 } else { 0.0 }
            + if self.content.has_gray() { n_gray * 0.08 } else { 0.0 };
        self.view_count() as f64 * per_view
    }

    pub fn summary(&self) -> String {
        format!(
            "{}：{} 视位 × {} 帧 = {} 帧（{:.0} MB，预计 {:.0} s）",
            self.content.label_zh(),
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
    pub params_path: PathBuf,
    /// 灰度图批次目录（与深度目录分开落盘时）；灰度与深度同目录或没有灰度图时为 `None`
    pub gray_dir: Option<PathBuf>,
    pub views: usize,
    pub frames_per_view: usize,
    pub bytes: u64,
    pub elapsed_s: f64,
    /// 各视位深度中位的均值（mm）
    pub depth_med_mm: f64,
    /// 各视位有效像素占比的均值
    pub valid_frac: f64,
}

pub fn timestamp_now() -> String {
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
        ShapeKind::Checkerboard => "checkerboard",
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
    gray_root: Option<&Path>,
    intr: &Intr640,
    progress: Option<&mut dyn FnMut(Progress)>,
    ) -> Result<BatchResult> {
    let t_all = Instant::now();
    anyhow::ensure!(spec.w > 0 && spec.h > 0 && spec.frames > 0, "分辨率与每视位帧数必须大于 0");
    anyhow::ensure!(spec.threads > 0, "生成线程数必须大于 0");
    anyhow::ensure!(
        !spec.scene.is_empty() && !spec.scene.contains(['/', '\\', ':']),
        "场景名非空且不能含路径分隔符"
    );
    anyhow::ensure!(
        !spec.layout.is_empty() && !spec.layout.contains(['/', '\\', ':']),
        "视位表名非空且不能含路径分隔符"
    );
    let params_json = spec.to_json(intr)?;
    let shape = spec.shape.clone();
    let has_depth = spec.content.has_depth();
    let has_gray = spec.content.has_gray();
    let plan = crate::sim_lab::view_gen::Plan::build(spec.pattern.clone(), spec.stations.clone());
    let stamp = timestamp_now();
    // **命名是硬规定**（`Data_Warehouse/README.md`）：
    // `mv_sim_<场景>_<视位表>_<YYYYMMDD>_<HHMMSS>`
    // 场景/视位表在前、时间戳在后——这样同一场景的批次在目录列表里**排在一起**，
    // 按时间戳自然排序。写成 `<时间戳>_<形状>` 会让所有批次按时间穿插，找同场景要翻全部。
    let dir_name = format!(
        "mv_sim_{}_{}_{}",
        spec.scene, spec.layout, stamp
    );
    // 深度帧与灰度图分目录落盘：深度 → `root`（`仿真深度图像/`），
    // 灰度 → `gray_root`（`仿真灰度图像/`）；`gray_root=None` 或与 root 相同则同目录。
    let gray_root_resolved = gray_root.unwrap_or(root);
    let split_gray = has_gray && gray_root_resolved != root;
    let final_depth = if has_depth { Some(root.join(&dir_name)) } else { None };
    let final_gray = if has_gray { Some(gray_root_resolved.join(&dir_name)) } else { None };
    let depth_building = if has_depth {
        Some(root.join(format!(".building_{dir_name}")))
    } else {
        None
    };
    let gray_building = if has_gray {
        Some(if split_gray {
            gray_root_resolved.join(format!(".building_{dir_name}"))
        } else {
            root.join(format!(".building_{dir_name}"))
        })
    } else {
        None
    };
    if let Some(d) = &final_depth {
        if d.exists() {
            anyhow::bail!("目标目录已存在，不覆盖：{}", d.display());
        }
    }
    if split_gray {
        if let Some(d) = &final_gray {
            if d.exists() {
                anyhow::bail!("目标目录已存在，不覆盖：{}", d.display());
            }
        }
    }
    if has_depth {
        check_disk(root, spec.est_bytes())?;
    }
    if has_gray {
        check_disk(gray_root_resolved, spec.est_bytes())?;
    }
    if let Some(b) = &depth_building {
        std::fs::create_dir_all(b)
            .with_context(|| format!("建过程目录失败：{}", b.display()))?;
    }
    if let Some(b) = &gray_building {
        if Some(b) != depth_building.as_ref() {
            std::fs::create_dir_all(b)
                .with_context(|| format!("建灰度过程目录失败：{}", b.display()))?;
        }
    }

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
    anyhow::ensure!(
        params_json["noise"]["mode"].as_str() == Some(&format!("{:?}", model.mode)),
        "参数文件与当前噪声模式不一致"
    );
    let intr_640 = *intr;

    let mut views_json = Vec::with_capacity(plan.len());
    let mut total_bytes: u64 = 0;
    let mut clipped_all: usize = 0;
    let mut med_all = Vec::with_capacity(plan.len());
    let mut valid_all = Vec::with_capacity(plan.len());

    for (vi, pv) in plan.views.iter().enumerate() {
        // 名义位姿 = 机器人/算法以为的位姿（写进 meta 的 t_b_ci_pose7_mm）；
        // 真值位姿 = 名义 × 位姿误差（用于渲染，写进 true_t_b_ci_pose7_mm）。
        let pose_nom = to_pose(&pv.spec, shape.g0_mm, pv.station_xy);
        let (pose_true, err_sample) = crate::sim_lab::camera::true_pose(&pose_nom, &spec.pose_err, vi);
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
        let (rv640, _) = render_shape_par(&shape, &pose_true, &intr_640, LWSRC, LW640, spec.threads);
        // 噪声引擎要 0.1mm 码值以外的原始 z（mm）与 kind
        let mut eng = NoiseEngine::new(model.clone(), &rv640.z, &rv640.kind, spec.seed + vi as u64);

        // ---- 2) 逐帧：640 噪声 → 上采样 848 → 写盘 ----
        let view_dir_name = format!("view_{:02}_{}", vi, label);
        let depth_vdir = depth_building.as_ref().map(|b| b.join(&view_dir_name));
        let gray_vdir = gray_building.as_ref().map(|b| b.join(&view_dir_name));
        if let Some(vdir) = &depth_vdir {
            std::fs::create_dir_all(vdir)
                .with_context(|| format!("建视位目录失败：{}", vdir.display()))?;
        }
        if let Some(vdir) = &gray_vdir {
            std::fs::create_dir_all(vdir)
                .with_context(|| format!("建灰度视位目录失败：{}", vdir.display()))?;
        }
        // ---- 该视位的保留帧（丢帧模拟；首帧必留）与灰度参数（高光位置按视位固定）----
        let mut kept = vec![true; spec.frames];
        if spec.drop_rate > 0.0 && spec.frames > 1 {
            let rate = spec.drop_rate.clamp(0.0, 0.9);
            let mut rnd = Rnd::new(
                spec.seed
                    ^ (vi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ 0x4452_4F50_0000_0001,
            );
            for fi in 1..spec.frames {
                kept[fi] = rnd.unit() >= rate;
            }
        }
        let kept_indices: Vec<usize> = (0..spec.frames).filter(|&fi| kept[fi]).collect();
        let dropped_count = spec.frames.saturating_sub(kept_indices.len());
        let mut gopts = spec.gray_opts;
        gopts.highlight_seed = spec
            .gray_opts
            .highlight_seed
            ^ (vi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // 高光联动深度失效（仅当深度/灰度同栅格 1280×800 时逐像素对应）
        let hl_mask = if has_depth
            && gopts.link_highlight_depth
            && spec.w == spec.gray_w
            && spec.h == spec.gray_h
        {
            Some(gray::highlight_mask(&gopts, spec.w, spec.h))
        } else {
            None
        };

        let mut p50s = Vec::with_capacity(spec.frames);
        let mut valids = Vec::with_capacity(spec.frames);
        let mut clipped_total = 0usize;
        // 视差请求档（实机向 SDK 请求 848×530，D2C 硬件再重投影到 1280×800）
        const DEPTH_REQ_W: usize = 848;
        const DEPTH_REQ_H: usize = 530;
        // 每帧的帧间隔（实机 30 fps）
        const DT_MS: f64 = 33.3;
        for fi in 0..spec.frames {
            if !has_depth {
                break;
            }
            let vdir = depth_vdir.as_ref().expect("has_depth 时必有深度过程目录");
            // 噪声引擎逐帧推进（丢帧也消耗一帧噪声随机流，保持帧号与时间对应）
            let raw = eng.next_depth();
            if !kept[fi] {
                continue;
            }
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
            // M1：640×400 渲染+噪声（实机统计标定口径）→ 双线性 848×530 请求档
            let mask: Vec<u16> = d640.iter().map(|c| if *c > 0 { 1000 } else { 0 }).collect();
            let m_req = bilinear_upsample(&mask, LWSRC, LW640, DEPTH_REQ_W, DEPTH_REQ_H);
            let d_req: Vec<u16> =
                bilinear_upsample(&d640, LWSRC, LW640, DEPTH_REQ_W, DEPTH_REQ_H)
                    .into_iter()
                    .zip(m_req)
                    .map(|(c, m)| {
                        if m >= 990 && (200..=6000).contains(&c) {
                            c
                        } else {
                            0
                        }
                    })
                    .collect();
            // D2C 近似：848×530 请求档 → 最终输出栅格（默认 1280×800，最近邻产生重复格）
            let mut d_out = d2c_resample(&d_req, DEPTH_REQ_W, DEPTH_REQ_H, spec.w, spec.h);
            // D2C 边缘过渡：深度大跳变边缘 ±edge_mix_px 带内用局部有效深度均值混合
            if spec.edge_mix_px > 0 {
                edge_mix_codes(&mut d_out, spec.w, spec.h, spec.edge_mix_px);
            }
            // 高光 → 深度联动失效（只在同为 1280×800 的像素栅格上逐像素对应）
            if let Some(hl) = &hl_mask {
                for (c, m) in d_out.iter_mut().zip(hl.iter()) {
                    if *m >= gray::HIGHLIGHT_LINK_MASK_MIN
                        && gopts.white_dn + gopts.highlight_dn * (*m as f64) >= 250.0
                    {
                        *c = 0;
                    }
                }
            }
            // 码值：已经是 0.1mm；0（无表面）保持 0
            let path = vdir.join(format!("frame_{fi:03}.bin"));
            let mut f = std::fs::File::create(&path)
                .with_context(|| format!("建帧文件失败：{}", path.display()))?;
            let mut buf = Vec::with_capacity(d_out.len() * 2);
            let mut sum: f64 = 0.0;
            let mut n_valid: usize = 0;
            for c in &d_out {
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
            valids.push(n_valid as f64 / d_out.len() as f64);
            clipped_total += clipped;
        }
        // timestamps.csv（仅深度帧批次写；只列保留帧；相对 30fps 网格带高斯抖动）
        if let Some(vdir) = &depth_vdir {
            let base_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let mut csv = String::from("frame_index,t_unix_ms,t_rel_ms\n");
            let mut jit = Rnd::new(
                spec.seed
                    ^ (vi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ 0x5449_4D45_0000_0001,
            );
            for fi in 0..spec.frames {
                let j = if spec.time_jitter_ms > 0.0 {
                    jit.normal() * spec.time_jitter_ms
                } else {
                    0.0
                };
                if kept[fi] {
                    let rel = (fi as f64 * DT_MS + j).max(0.0);
                    csv.push_str(&format!("{fi},{},{rel:.3}\n", base_ms + rel.round() as u64));
                }
            }
            std::fs::write(vdir.join("timestamps.csv"), csv.as_bytes())
                .with_context(|| format!("写 timestamps 失败：{}", vdir.display()))?;
        }

        // ---- 3) 灰度图：逐帧或首/中/末帧（与实机 *_gray.bmp 命名一致）----
        let mut gray_names: Vec<String> = Vec::new();
        if has_gray {
            let gray_indices: Vec<usize> = if spec.gray_every_frame {
                kept_indices.clone()
            } else {
                let mut v = if kept_indices.is_empty() {
                    Vec::new()
                } else {
                    let n = kept_indices.len();
                    vec![kept_indices[0], kept_indices[n / 2], kept_indices[n - 1]]
                };
                v.sort_unstable();
                v.dedup();
                v
            };
            gray_names.reserve(gray_indices.len());
            for fi in &gray_indices {
                let img = gray::render_gray(
                    &shape,
                    &pose_true,
                    &intr_640,
                    spec.gray_w,
                    spec.gray_h,
                    &gopts,
                    spec.seed
                        .wrapping_add((vi as u64).wrapping_mul(10000))
                        .wrapping_add(*fi as u64),
                    spec.threads,
                );
                let fname = format!("frame_{fi:03}_gray.bmp");
                let gpath = gray_vdir
                    .as_ref()
                    .expect("has_gray 时必有灰度过程目录")
                    .join(&fname);
                gray::save_gray_bmp(&gpath, &img)
                    .with_context(|| format!("写灰度图 {} 失败", gpath.display()))?;
                total_bytes += std::fs::metadata(&gpath).map(|m| m.len()).unwrap_or(0);
                gray_names.push(fname);
            }
        }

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
        let nom7 = pose7_mm(&pose_nom);
        let true7 = pose7_mm(&pose_true);
        let depth_w_meta = if has_depth { spec.w } else { 0 };
        let depth_h_meta = if has_depth { spec.h } else { 0 };
        let frames_saved_meta = if has_depth { kept_indices.len() } else { 0 };
        let depth_med_json = if has_depth { json!(med) } else { serde_json::Value::Null };
        let valid_frac_json = if has_depth { json!(vf) } else { serde_json::Value::Null };
        views_json.push(json!({
            "view": vi,
            "label": label,
            "dir": view_dir_name,
            "target_joint_rad": serde_json::Value::Null,
            "actual_joint_rad": serde_json::Value::Null,
            "t_b_f_pose7_mm": serde_json::Value::Null,
            "t_b_ci_pose7_mm": nom7,
            "true_t_b_ci_pose7_mm": true7,
            "pose_err_sample": {
                "handeye_t_mm": err_sample.handeye_t_mm,
                "handeye_r_deg": err_sample.handeye_r_deg,
                "robot_t_mm": err_sample.robot_t_mm,
                "robot_r_deg": err_sample.robot_r_deg,
            },
            "depth_w": depth_w_meta,
            "depth_h": depth_h_meta,
            "frames_saved": frames_saved_meta,
            "frames_dropped": dropped_count,
            "frames_requested": spec.frames,
            "depth_median_mm": depth_med_json,
            "valid_frac_mean": valid_frac_json,
            "gray_files": gray_names,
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
    let gray_opts_json = json!({
        "blur_sigma_px": spec.gray_opts.blur_sigma_px,
        "noise_sigma_dn": spec.gray_opts.noise_sigma_dn,
        "black_dn": spec.gray_opts.black_dn,
        "white_dn": spec.gray_opts.white_dn,
        "background_dn": spec.gray_opts.background_dn,
        "vignette": spec.gray_opts.vignette,
        "gradient": spec.gray_opts.gradient,
        "shadow": spec.gray_opts.shadow,
        "highlight_dn": spec.gray_opts.highlight_dn,
        "highlight_sigma_px": spec.gray_opts.highlight_sigma_px,
        "highlight_seed": spec.gray_opts.highlight_seed,
        "jpeg_quality": spec.gray_opts.jpeg_quality,
        "exposure_jitter": spec.gray_opts.exposure_jitter,
        "link_highlight_depth": spec.gray_opts.link_highlight_depth,
    });
    let batch_pipe_json = json!({
        "gray_every_frame": spec.gray_every_frame,
        "drop_rate": spec.drop_rate,
        "time_jitter_ms": spec.time_jitter_ms,
        "edge_mix_px": spec.edge_mix_px,
        "depth_request_w": 848,
        "depth_request_h": 530,
        "depth_resample_note": "深度：640×400渲染+噪声 → 双线性848×530请求档 → D2C近似最近邻→输出栅格（默认1280×800，与灰度同栅格）→ 边缘混合(edge_mix_px) → 高光联动失效（若启用）",
    });
    let sim_json = json!({
        "generator": "my_arm_app::sim_lab::batch",
        "note": "仿真数据：几何为解析渲染，噪声按实机统计标定；不是实机采集，禁止当实机证据使用",
        "content": spec.content.slug(),
        "has_depth": has_depth,
        "has_gray": has_gray,
        "shape": shape_slug(spec.shape.kind),
        "shape_kind": format!("{:?}", spec.shape.kind),
        "scene": spec.scene,
        "layout": spec.layout,
        "gray_bmp_note": if has_gray {
            "首/中/末帧生成 frame_NNN_gray.bmp（8-bit BMP，相机灰度口径 1280×800），按真值相机位姿与渲染内参投影；棋盘板可直接由 vision::detect::detect_and_solve 检测/PnP（算法侧用 config 内参）；深度帧按 content 决定是否写出"
        } else {
            "本批次 content=depth_only：只写深度帧 frame_NNN.bin，不生成灰度图"
        },
        "gray_w": spec.gray_w,
        "gray_h": spec.gray_h,
        "gray_opts": gray_opts_json,
        "batch_pipeline": batch_pipe_json,
        "shape_lx_mm": shape.rx(),
        "shape_ly_mm": shape.ry(),
        "shape_g0_mm": shape.g0_mm,
        "shape_amp_mm": shape.amp_mm,
        "shape_r_mm": shape.radius_mm(),
        "shape_wave_mm": shape.wave_mm,
        "shape_step_w_mm": shape.step_w_mm,
        "shape_checker_cols": shape.checker_cols,
        "shape_checker_rows": shape.checker_rows,
        "shape_checker_square_mm": shape.checker_square_mm,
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
        "camera_pose_error": pose_err_json(&spec.pose_err),
        "intrinsics_note": "intrinsics 为渲染相机实际内参（含 k1/k2/k3/p1/p2 Brown–Conrady 畸变，灰度/彩色口径默认 1280×800）；深度与灰度渲染共用该相机模型；算法侧标称内参/畸变由 config 提供，二者不一致即模拟标定残差",
        "pose_note": "views[].t_b_ci_pose7_mm 为名义位姿（算法使用）；true_t_b_ci_pose7_mm 为渲染真值位姿；二者之差即注入的位姿误差",
    });
    let intr_json = json!({
        // 相机灰度/彩色口径（默认 1280×800）；`Intr640` 是 640 口径，按灰度图口径放大
        "fx": intr.fx * spec.gray_w as f64 / LWSRC as f64,
        "fy": intr.fy * spec.gray_h as f64 / LW640 as f64,
        "cx": intr.cx * spec.gray_w as f64 / LWSRC as f64,
        "cy": intr.cy * spec.gray_h as f64 / LW640 as f64,
        "k1": intr.k1,
        "k2": intr.k2,
        "k3": intr.k3,
        "p1": intr.p1,
        "p2": intr.p2,
    });
    let meta = json!({
        "tag": format!("multiview_sim_depth_{}", spec.layout),
        "content": spec.content.slug(),
        "scene_note": spec.note,
        "captured_at_stamp": stamp,
        "captured_at_unix_ms": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0),
        "frames_per_view_requested": spec.frames,
        "depth_format": "u16_le_rowmajor_0.1mm_0invalid",
        "intrinsics": intr_json,
        "color_w": spec.gray_w,
        "color_h": spec.gray_h,
        "depth_stream_request_w": 848,
        "depth_stream_request_h": 530,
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
    let elapsed_s = t_all.elapsed().as_secs_f64();
    let primary_dir = final_depth.clone().or_else(|| final_gray.clone()).expect("至少写出深度或灰度");
    if let Some(f) = prog.as_deref_mut() {
        f(Progress::Finish {
            dir: primary_dir.display().to_string(),
            elapsed_s,
        });
    }

    let params_name = "generation_params.json";
    let params_txt = serde_json::to_string_pretty(&params_json)?;
    let experiment_params = spec.to_json(intr)?;
    let experiment_keys = experiment_params.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default();
    anyhow::ensure!(
        experiment_keys.iter().all(|key| params_json.get(key) == experiment_params.get(key)),
        "批次与参数文件不一致"
    );
    // 要提交的（过程目录, 正式目录）列表：分开落盘时深度/灰度各一份，同目录时一份。
    let mut commits: Vec<(PathBuf, PathBuf)> = Vec::new();
    if split_gray {
        if let (Some(db), Some(df)) = (&depth_building, &final_depth) {
            let mut md = meta.clone();
            md["dir_kind"] = json!("depth");
            md["tag"] = json!(format!("multiview_sim_depth_{}", spec.layout));
            if let Some(arr) = md["views"].as_array_mut() {
                for v in arr.iter_mut() {
                    v["gray_files"] = json!([]);
                }
            }
            md["sim"]["dir_kind"] = json!("depth");
            md["sim"]["has_gray"] = json!(false);
            md["sim"]["has_depth"] = json!(true);
            md["sim"]["gray_bmp_note"] =
                json!("本目录只含深度帧；同批灰度图在 仿真灰度图像/<同批次名>/ 目录");
            write_batch_docs(db, &md, params_name, &params_txt)?;
            commits.push((db.clone(), df.clone()));
        }
        if let (Some(gb), Some(gf)) = (&gray_building, &final_gray) {
            let mut mg = meta.clone();
            mg["dir_kind"] = json!("gray");
            mg["tag"] = json!(format!("multiview_sim_gray_{}", spec.layout));
            if let Some(arr) = mg["views"].as_array_mut() {
                for v in arr.iter_mut() {
                    v["depth_w"] = json!(0);
                    v["depth_h"] = json!(0);
                    v["frames_saved"] = json!(0);
                    v["depth_median_mm"] = serde_json::Value::Null;
                    v["valid_frac_mean"] = serde_json::Value::Null;
                }
            }
            mg["sim"]["dir_kind"] = json!("gray");
            mg["sim"]["has_depth"] = json!(false);
            mg["sim"]["has_gray"] = json!(true);
            mg["sim"]["gray_bmp_note"] =
                json!("本目录只含灰度图 frame_NNN_gray.bmp；同批深度帧在 仿真深度图像/<同批次名>/ 目录");
            write_batch_docs(gb, &mg, params_name, &params_txt)?;
            commits.push((gb.clone(), gf.clone()));
        }
    } else {
        let (b, f) = if let (Some(b), Some(f)) = (&depth_building, &final_depth) {
            (b.clone(), f.clone())
        } else {
            (
                gray_building.clone().expect("至少写出深度或灰度"),
                final_gray.clone().expect("至少写出深度或灰度"),
            )
        };
        let mut m = meta;
        let dir_kind = if has_depth && has_gray {
            "both"
        } else if has_depth {
            "depth"
        } else {
            "gray"
        };
        m["dir_kind"] = json!(dir_kind);
        m["sim"]["dir_kind"] = json!(dir_kind);
        if !has_depth {
            m["tag"] = json!(format!("multiview_sim_gray_{}", spec.layout));
        }
        write_batch_docs(&b, &m, params_name, &params_txt)?;
        commits.push((b, f));
    }

    // ---- 原子提交（各目录分别 rename；失败时保留对应 .building_ 可人工取用）----
    for (b, f) in &commits {
        std::fs::rename(b, f).with_context(|| {
            format!(
                "rename 失败：{} → {}（过程目录已保留，可人工取用）",
                b.display(),
                f.display()
            )
        })?;
    }

    let gray_dir_out = if has_gray {
        final_gray.clone().filter(|g| g != &primary_dir)
    } else {
        None
    };

    Ok(BatchResult {
        params_path: primary_dir.join(params_name),
        dir: primary_dir,
        gray_dir: gray_dir_out,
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

/// D2C 近似重采样：按像素中心映射做最近邻放大/缩小（848×530 → 1280×800 时产生
/// 1/2 像素重复格，模拟硬件 D2C 重投影的重复栅格结构；不含真实出厂标定的非线性映射）。
fn d2c_resample(src: &[u16], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u16> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0u16; dw * dh];
    for y in 0..dh {
        let sy = (((y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).round() as isize)
            .clamp(0, sh as isize - 1) as usize;
        for x in 0..dw {
            let sx = (((x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).round() as isize)
                .clamp(0, sw as isize - 1) as usize;
            out[y * dw + x] = src[sy * sw + sx];
        }
    }
    out
}

/// D2C 边缘混合近似：深度大跳变（|Δ码值|>150 即 15mm）边缘的 `radius` 像素带内，
/// 用窗口内有效码值的均值替换（产生中间深度/过渡带，模拟 D2C 重投影与对齐在边缘
/// 摊开的 5~20 px 过渡；不生成真实混合像素的各向异性结构）。
fn edge_mix_codes(codes: &mut [u16], w: usize, h: usize, radius: usize) {
    if radius == 0 || w == 0 || h == 0 {
        return;
    }
    const JUMP: u16 = 150; // 15mm
    let mut edge = vec![false; w * h];
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let a = codes[i];
            if a == 0 {
                continue;
            }
            if x + 1 < w {
                let b = codes[i + 1];
                if b > 0 && a.abs_diff(b) > JUMP {
                    edge[i] = true;
                    edge[i + 1] = true;
                    any = true;
                }
            }
            if y + 1 < h {
                let b = codes[i + w];
                if b > 0 && a.abs_diff(b) > JUMP {
                    edge[i] = true;
                    edge[i + w] = true;
                    any = true;
                }
            }
        }
    }
    if !any {
        return;
    }
    let mut band = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !edge[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(h - 1);
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    band[yy * w + xx] = true;
                }
            }
        }
    }
    // 积分图：有效码值和 / 有效个数（0 不参与平均）
    let ww = w + 1;
    let mut sum = vec![0u64; ww * (h + 1)];
    let mut cnt = vec![0u32; ww * (h + 1)];
    for y in 0..h {
        let mut rs = 0u64;
        let mut rc = 0u32;
        for x in 0..w {
            let v = codes[y * w + x];
            if v > 0 {
                rs += v as u64;
                rc += 1;
            }
            let idx = (y + 1) * ww + (x + 1);
            sum[idx] = sum[y * ww + (x + 1)] + rs;
            cnt[idx] = cnt[y * ww + (x + 1)] + rc;
        }
    }
    let orig = codes.to_vec();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if !band[i] || orig[i] == 0 {
                continue;
            }
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius + 1).min(h);
            let s = sum[y1 * ww + x1] + sum[y0 * ww + x0]
                - sum[y0 * ww + x1]
                - sum[y1 * ww + x0];
            let c = cnt[y1 * ww + x1] + cnt[y0 * ww + x0]
                - cnt[y0 * ww + x1]
                - cnt[y1 * ww + x0];
            if c > 0 {
                let m = (s as f64 / c as f64).round().clamp(0.0, 65535.0) as u16;
                codes[i] = if m > 0 { m.max(200).min(6000) } else { 0 };
            }
        }
    }
}

/// 把一个交付目录的 `generation_params.json` 与 `meta.json` 写进过程目录（带 `sim.params_file`）。
fn write_batch_docs(
    dir: &Path,
    meta: &serde_json::Value,
    params_name: &str,
    params_txt: &str,
) -> Result<()> {
    let mut m = meta.clone();
    m["sim"]["params_file"] = json!(params_name);
    let meta_txt = serde_json::to_string_pretty(&m)?;
    write_new_file(&dir.join(params_name), params_txt.as_bytes())
        .with_context(|| format!("写 {params_name} 失败：{}", dir.display()))?;
    write_new_file(&dir.join("meta.json"), meta_txt.as_bytes())
        .with_context(|| format!("写 meta.json 失败：{}", dir.display()))?;
    Ok(())
}

fn write_new_file(path: &Path, contents: &[u8]) -> Result<()> {
    let ctx = || format!("写文件失败：{}", path.display());
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path).with_context(ctx)?;
    f.write_all(contents).and_then(|_| f.sync_all()).with_context(ctx)
}

/// `T_b_c` → `[x, y, z, rx, ry, rz]`（mm / rad，与生产 `t_b_ci_pose7_mm` 同口径）。
fn pose7_mm(p: &Pose) -> [f64; 6] {
    let q = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(p.r));
    let (rx, ry, rz) = q.euler_angles();
    [p.c.x, p.c.y, p.c.z, rx, ry, rz]
}

/// 生成结果的一行摘要（日志/命令行）。
pub fn result_line(r: &BatchResult) -> String {
    let mut line = format!(
        "批次 {}：{} 视位 × {} 帧，{:.1} MB，{:.1} s，深度中位 {:.1} mm，有效率 {:.3}",
        r.dir.display(),
        r.views,
        r.frames_per_view,
        r.bytes as f64 / 1e6,
        r.elapsed_s,
        r.depth_med_mm,
        r.valid_frac
    );
    if let Some(g) = &r.gray_dir {
        line.push_str(&format!("；灰度批次 {}", g.display()));
    }
    line
}

use nalgebra as na;
