//! 面点同源的识别会话：**同一批帧**里先定面、再定点位，一次性落盘。
//!
//! # 为什么必须同源
//!
//! 实测：同视位轮间差 0.023°，**跨视位 0.45°**；跨批孔心差 **5.57mm**。面用 A 批帧、
//! 点用 B 批帧，就等于把这个 5.57mm 直接塞进"点与面的相对位置"——而精度恰恰由这一项决定。
//!
//! 所以 3.2 与 3.3 共用同一个会话：
//!
//! ```text
//! ObsSession（本模块）
//!   ├─ grab(n)            取帧（彩色/深度可选）
//!   ├─ detect(kind)       像素级检出（feature_detect）
//!   ├─ project_to_surface 像素 → 相机射线 → `p` 系 → 与面求交 → (u,v)
//!   └─ land(surface, pts) **一个事务**：同一 surface_id / batch_id
//! ```
//!
//! # 落盘规则（别改回"全量替换"）
//!
//! - `points[]` 是**累计表**：匹配上就更新 `(u,v)` 与半径，`id` 不变；没匹配上就追加；
//! - **命中时不覆盖人工语义**（`kind` / `axis` / `yaw` / `note`）——人改过的工艺意图
//!   不该被重识别冲掉；
//! - `observations[]` 只记圆孔（`HoleRecord`），用于跨批重叠匹配与深度诊断；
//!   其它类型的检出直接进 `points[]`（没有再入 observations 的二次用途）。

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use nalgebra as na;

use crate::config::AppConfig;
use crate::kernel::surface::Surface;
use crate::kernel::work::{PointRecord, ProcessFile};
use crate::vision::feature_detect::{self, FeatureKind, FeatureObs, KindCfg};
use crate::vision::{Iso, pose7_to_iso};

/// 一次检出（面内坐标，已投影到工作面）。
#[derive(Debug, Clone)]
pub struct LandedObs {
    pub kind: String,
    pub u_mm: f64,
    pub v_mm: f64,
    pub quality: f64,
    pub frames: usize,
    pub radius_mm: f64,
    /// 主轴方向（弧度）：检测器给的是**像素域**主轴的角，这里原样带过来留档；
    /// `None` = 该类型没有方向
    pub axis_rad: Option<f64>,
    /// 像素中心（全分辨率，预览叠加用；不参与 `(u,v)` 计算）
    pub u_px: f64,
    pub v_px: f64,
    /// 等效像素半径（预览画圈用；十字/六边形这类检出值很小，画的时候要保底）
    pub radius_px: f64,
    /// 深度判读出的面高（mm，沿基准面 +Z）；没开深度或没判读成功时恒为 0
    pub z_mm: f64,
    /// 深度判读出的局部法向（`p` 系单位向量）；`normal_ok = false` 时只是占位 `[0,0,1]`
    pub normal: [f64; 3],
    /// 深度判读是否可信
    pub normal_ok: bool,
    /// 该点相对工作面的凸起高度（mm）：`0` = 点在面上（普通孔/槽），
    /// `> 0` = 点在凸出实体之上（螺钉头中心、销钉端面），投影时要做视差补偿。
    /// **当前恒为 0**：识别阶段还不知道该抬多少，"标注成螺钉后按 `obstacles[].h_eff` 重投影"
    /// 那条路还没接（标注入口尚未做），`project_to_surface` 的 `lift_mm` 也没有生产调用点。
    pub lift_mm: f64,
}

/// 一个批次的识别结果（落盘前先在内存里攒齐）。
#[derive(Debug, Default)]
pub struct Batch {
    pub surface_id: String,
    pub obs: Vec<LandedObs>,
    /// 因为超出面定义域 / 射线打不到面而被丢掉的检出数
    pub dropped: usize,
}

impl Batch {
    pub fn printed(&self) {
        let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
        for o in &self.obs {
            *by_kind.entry(o.kind.as_str()).or_insert(0) += 1;
        }
        let detail: Vec<String> = by_kind.iter().map(|(k, n)| format!("{k}×{n}")).collect();
        println!(
            "[识别] 本批检出 {} 个（{}），因面域外丢弃 {} 个",
            self.obs.len(),
            if detail.is_empty() { "空".to_string() } else { detail.join(" / ") },
            self.dropped
        );
    }
}

/// 像素 → 工作面 `(u,v)`：相机射线与面模型求交（**入射根**）。
///
/// 返回 `(u_mm, v_mm, p_p)`：`(u,v)` 是 **`p` 系**坐标（`points[]` 的口径），
/// `p_p` 是 `p` 系命中点（**米**）——调用方用它算像素半径，别在这里再求一次交。
///
/// `t_ci_p` 是"**相机 ← `p` 系**"（mm 口径，视觉链产物：`T_b_ci⁻¹ · T_b_p`）。
/// 射线直接在 `p` 系里构造，**不再过 `w` 系**——`t_b_w` 只作记录，不参与几何。
///
/// # `lift_mm`：目标不在面上时的视差补偿
///
/// 特征点若是**凸出面之上的实体**（螺钉头中心、销钉端面），它的像素射线经过的是
/// 面**上方 `lift` 处**，直接与面求交会把点位沿射线方向推远 `lift·tanθ`
/// （θ = 视线与面法向夹角；`lift=3mm`、`θ=45°` 时约 3mm——正好是障碍半径量级）。
///
/// 补偿做法：把射线原点沿**面法向反向**平移 `lift`，再与面求交。
/// 证明：设射线 `o + s·d` 与面交于 `P`，与"面沿 `+n` 平移 `lift`"的等距面交于 `A`，
/// 则 `s₁ − s₀ = lift/(d·n)`，`A = P + [lift/(d·n)]·d`；把 `A` 沿 `−n` 退回面
/// 得 `C = P + lift·[d/(d·n) − n]`，且 `(C−P)·n = 0`（严格在面内）。
/// 而射线 `(o − lift·n) + s·d` 与面求交恰好也是 `C`——**一次求交即可，不用三角函数**。
///
/// 性质：`d ∥ n` 时 `o − lift·n` 仍在这条射线上，交点不变 → `Δ = 0`，无需特判。
/// 曲面上用 `P` 点局部法向，误差 `lift²·κ/2`（`lift=3mm`、`R≥100mm` 时 0.045mm）。
/// `lift = 0` 时与原行为逐位一致。
pub fn project_to_surface(
    u_px: f64,
    v_px: f64,
    intr: &crate::config::CameraIntrinsics,
    t_ci_p: &Iso,
    surface: &Surface,
    lift_mm: f64,
) -> Option<(f64, f64, na::Vector3<f64>)> {
    // 像素 → 归一化方向：**先去畸变**。正向投影 `pnp::project` 是含畸变的（`distort_norm`），
    // 反投影必须对称，否则识别点在图像边缘会偏几像素（这组内参 k1≈2.8e-4 / k2≈−3.2e-3：
    // 视场中部 <0.1px，角点约 4px ≈ 1.4mm）。
    let [x, y] = super::pnp::undistort_pixel(u_px, v_px, intr);
    let d_cam = na::Vector3::new(x, y, 1.0);
    let mut t_ci_p_m = *t_ci_p;
    t_ci_p_m.translation.vector *= 0.001;
    // 光心与方向都从「相机 → `p`」这一侧取。`t_ci_p` 是「`p` → 相机」，写作 `p_c = R·p_p + t`，
    // 其中 `R` 是 p 系 → 相机系的旋转、`t = −R·eye`（`eye` 是光心在 `p` 系的位置）。
    // 所以 `translation`（即 `t`）**不是光心**；光心是 `eye = −Rᵀ·t`，正好是 `T⁻¹` 的平移。
    // 正对时 `R·eye = −eye` ⇒ `t = eye`，两者恰好相等，相机斜挂时才分开。
    let t_p_ci = t_ci_p_m.inverse();
    let o_p = t_p_ci.translation.vector;
    // 正向投影是 `p_c = R·p_p + t`，方向的反解必须乘 `Rᵀ`（单位四元数逆）。
    let d_p = t_p_ci.rotation * d_cam;
    let (u, v, hit) = surface.hit_ray(&o_p, &d_p)?;
    if lift_mm.abs() < 1e-9 {
        return Some((u, v, hit.point));
    }
    // 抬高射线原点等价于"与等距面求交后垂回面"，见上面的推导。
    // 符号别写反：目标在面**之上**，原点要朝 `−n` 移（朝材料里移），不是 `+n`。
    let o2 = o_p - (lift_mm * 0.001) * hit.normal;
    let (u2, v2, hit2) = surface.hit_ray(&o2, &d_p)?;
    // 曲面上"局部法向"只是等距面的近似：法向沿射线变化，一阶补偿会留下 `lift²·κ/2`。
    // 用第二次交点的法向再走一步（不动点迭代），残差从二阶降到三阶；平面上两次法向相同，
    // 结果与单步逐位一致。迭代失败就退回单步结果，不影响可用性。
    let o3 = o_p - (lift_mm * 0.001) * hit2.normal;
    let (u3, v3, hit3) = surface.hit_ray(&o3, &d_p).unwrap_or((u2, v2, hit2));
    Some((u3, v3, hit3.point))
}

/// 多帧归并（**批内**）：只按面内距离 `tol_mm` 聚成一簇，坐标按帧数加权、半径/质量取极值。
///
/// **不检查半径**——半径相对差 35% 那条在 `hole.rs::merge_into_holes`（**跨批**落盘）里。
/// 两个函数名像、口径不同：批内是"同一个孔的多帧"，跨批才是"同一个孔的两次识别"。
/// 调门限前先确认要动的是哪一个（EXP-28：1mm 但半径差 50% 在批内仍会合并）。
pub(crate) fn merge_frames(rows: &[LandedObs], tol_mm: f64) -> Vec<LandedObs> {
    let tol = tol_mm.max(0.05);
    let mut out: Vec<LandedObs> = Vec::new();
    for r in rows {
        let hit = out.iter_mut().find(|m| {
            m.kind == r.kind && (m.u_mm - r.u_mm).hypot(m.v_mm - r.v_mm) <= tol
        });
        match hit {
            Some(m) => {
                let (w0, w1) = (m.frames as f64, r.frames as f64);
                let w = (w0 + w1).max(1.0);
                m.u_mm = (m.u_mm * w0 + r.u_mm * w1) / w;
                m.v_mm = (m.v_mm * w0 + r.v_mm * w1) / w;
                m.radius_mm = (m.radius_mm * w0 + r.radius_mm * w1) / w;
                m.quality = m.quality.max(r.quality);
                m.frames += r.frames;
                // 像素坐标与方向取最新一帧（预览画圈够用，不做亚像素平均）
                m.u_px = r.u_px;
                m.v_px = r.v_px;
                m.radius_px = r.radius_px;
                m.axis_rad = r.axis_rad.or(m.axis_rad);
                // 深度：任一侧可信就取可信的那一侧（越新的帧越接近当前视位）
                if r.normal_ok {
                    m.z_mm = r.z_mm;
                    m.normal = r.normal;
                    m.normal_ok = true;
                }
            }
            None => out.push(r.clone()),
        }
    }
    out
}

/// 把一批检出写进 `points[]`（**累计**，不替换），返回 `(新增, 更新)`。
///
/// 匹配口径：同类 + 面内距离 ≤ `tol_mm`。命中只更新几何，不动 `kind`/`axis`/`yaw`/`note`。
pub(crate) fn promote_features(file: &mut ProcessFile, obs: &[LandedObs], tol_mm: f64) -> (usize, usize) {
    let tol = tol_mm.max(0.05);
    let (mut added, mut updated) = (0usize, 0usize);
    for o in obs {
        let hit = file.points.iter_mut().find(|p| {
            p.kind == o.kind && (p.u_mm - o.u_mm).hypot(p.v_mm - o.v_mm) <= tol
        });
        match hit {
            Some(p) => {
                p.u_mm = o.u_mm;
                p.v_mm = o.v_mm;
                if o.radius_mm > 0.0 {
                    p.r_mm = o.radius_mm;
                }
                updated += 1;
            }
            None => {
                let prefix = kind_prefix(&o.kind);
                let id = next_id(&file.points, prefix);
                file.points.push(PointRecord {
                    id,
                    u_mm: o.u_mm,
                    v_mm: o.v_mm,
                    kind: o.kind.clone(),
                    r_mm: o.radius_mm,
                    axis: None,
                    yaw_deg: 0.0,
                    on_surface: true,
                    z_mm: None,
                    source: format!("detect:{}", o.kind),
                    note: String::new(),
                    obstacle: None,
                    obstacle_policy: None,
                });
                added += 1;
            }
        }
    }
    (added, updated)
}

/// 类型 → id 前缀（保证不同类型不撞号）。
fn kind_prefix(kind: &str) -> char {
    match kind {
        "hole" => 'h',
        "cross" => 'x',
        "hex" => 'n',
        "rect" => 'r',
        "slot" => 's',
        "aruco" => 'a',
        _ => 'f',
    }
}

/// 下一个可用 id：`<prefix><最大序号+1>`（只增不改、不回收）。
fn next_id(points: &[PointRecord], prefix: char) -> String {
    let max_no = points
        .iter()
        .filter_map(|p| {
            let mut it = p.id.chars();
            if it.next() != Some(prefix) {
                return None;
            }
            it.as_str().parse::<usize>().ok()
        })
        .max()
        .unwrap_or(0);
    format!("{prefix}{}", max_no + 1)
}

/// 识别模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectMode {
    /// 交互落盘（`3.3` 菜单：合并/替换/不落盘，然后问"下一批"）
    Land,
    /// **只识别不落盘**：给 `3.2` 用——建面前在基准面上粗定位一次，
    /// 建面后在同一批像素上用新面精定位一次。
    DryRun,
}

impl DetectMode {
    /// 侧车 JSON 里的模式标记。
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Land => "land",
            Self::DryRun => "dry_run",
        }
    }
}

/// 3.3 的主流程：取帧 → 检测 → 投影到面（排板区）→ 归并 → 尺寸筛查 → 落盘 → 下一批。
///
/// 前置：内参、手眼已标定，且 `process_targets.json` 里已有 `surface`（2.4 至少建过基准面）。
/// 副作用：会临时占用相机源（结束后恢复预览）；落盘时把本批**合并**进 `points[]` 与
/// `observations[]`（也可以选"替换"），落盘后先问要不要继续下一批，全部拍完才问生成轨迹。
///
/// `mode = DryRun` 时**不落盘、不交互**，识别到筛查完就返回 `DetectBatch::batch.obs`——
/// 这条路径给 `3.2` 复用（同一套取帧/试板/投影/板区/归并/筛查，不再另写一份）。
/// 本次识别使用的检测后端。
///
/// 两套后端输出同一个 `Vec<FeatureObs>`，下游（投影 / 归并 / 筛查 / 落盘）完全一致；
/// 切换只影响"像素 → 结构"这一步。`vision_nn` feature 未编译时 `Nn` 自动回退 `Hand`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectBackend {
    /// 神经网络（位置 2 类分割 + 32×32 ROI 分类，见 `vision/detect_nn.rs`）
    Nn,
    /// 手写（经典）检测器，见 `vision/feature_detect.rs`
    Hand,
}

impl DetectBackend {
    /// 从配置字符串解析；未知值按神经网络处理（与 `config.vision.detect.backend` 默认一致）。
    pub fn from_config(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hand" | "classic" | "rust" => Self::Hand,
            _ => Self::Nn,
        }
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::Nn => "神经网络",
            Self::Hand => "手写（经典）",
        }
    }

    /// 侧车 JSON 里的后端标记。
    pub fn tag(&self) -> &'static str {
        match self {
            Self::Nn => "nn",
            Self::Hand => "hand",
        }
    }
}

/// 按后端分派到具体检测器；`kinds` 非空时只保留请求的类型（NN 侧按分类结果过滤）。
///
/// `cfg` 只在 `vision_nn` 分支里用（加载神经网络模型）；不带该 feature 编译时它是未使用的，
/// 但签名必须保持一致——两种构建下调用方是同一份代码。
#[cfg_attr(not(feature = "vision_nn"), allow(unused_variables))]
fn detect_frame(
    cfg: &AppConfig,
    frame: &crate::vision::Frame,
    kinds: &[FeatureKind],
    kcfg: &KindCfg,
    backend: DetectBackend,
) -> Result<Vec<crate::vision::feature_detect::FeatureObs>> {
    match backend {
        DetectBackend::Hand => feature_detect::detect(&frame.gray, frame.w, frame.h, kinds, kcfg),
        DetectBackend::Nn => {
            #[cfg(feature = "vision_nn")]
            {
                let mut det = crate::vision::detect_nn::detect(cfg, &frame.gray, frame.w, frame.h)?;
                if !kinds.is_empty() {
                    det.retain(|d| {
                        FeatureKind::parse(&d.kind)
                            .map(|k| kinds.contains(&k))
                            .unwrap_or(false)
                    });
                }
                Ok(det)
            }
            #[cfg(not(feature = "vision_nn"))]
            {
                // 这是**编译期事实**，每帧都会走到这条分支（15 帧 × 9 视位 = 135 次），
                // 逐帧打印会把日志淹掉，只报第一次。
                static WARNED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    println!("[识别] 未编译神经网络后端（`vision_nn` feature）：本次回退手写检测器");
                }
                feature_detect::detect(&frame.gray, frame.w, frame.h, kinds, kcfg)
            }
        }
    }
}

/// 一次识别会话的上下文：从"取帧"到"落盘"各阶段共用。
///
/// 阶段之间只传这一个结构（外加每批的 [`DetectBatch`]），不靠十几个参数在函数间搬运。
struct DetectSession {
    file: ProcessFile,
    surface: Surface,
    intr: crate::config::CameraIntrinsics,
    /// 建面时落盘的 `p` 系位姿（`surface.t_b_p`）
    t_b_p: Iso,
    /// 本批的法兰位姿；手外相机 / 手眼未标定时为 `None`
    t_b_f: Option<Iso>,
    /// 相机 ← `p` 系（mm）：射线、深度判读、预览轴都用它
    t_ci_p: Iso,
    /// 相机源槽位：只在现场抓帧那一阶段被取走，抓完原样放回
    src: Option<Box<dyn crate::vision::frame::FrameSource>>,
    backend: DetectBackend,
}

/// 一批的中间量：逐帧检出、像素域检出、归并筛查后的落盘点位。
struct DetectBatch {
    /// 逐帧检出（已投影到面、已做深度判读，未归并）
    rows: Vec<LandedObs>,
    /// **像素域检出**（未投影，全部保留）。多视位融合时融合前还没有面：
    /// 按旧面投影的结果会成片落在域外（现场日志里"因面域外丢弃 197 个"），
    /// 所以融合后要用这份像素坐标配**新面**重新投影成工作点。
    pixel_dets: Vec<FeatureObs>,
    batch: Batch,
    /// 深度判读失败原因计数（只在深度开关打开时统计）
    depth_miss: std::collections::BTreeMap<crate::vision::depth::DepthMiss, usize>,
}

impl DetectBatch {
    fn new(surface_id: &str) -> Self {
        Self {
            rows: Vec::new(),
            pixel_dets: Vec::new(),
            batch: Batch {
                surface_id: surface_id.to_string(),
                ..Default::default()
            },
            depth_miss: std::collections::BTreeMap::new(),
        }
    }
}

/// 3.3 / 3.2 的统一入口。只做编排：准备会话 → 取帧投影 → 筛查 → 落盘 → 收尾。
///
/// 各阶段见 [`open_session`] / [`declare_run`] / [`gather_and_project`] /
/// [`finish_gather`] / [`screen_and_merge`] / [`adjust_and_prompt`] / [`write_back`] /
/// [`continue_or_finish`]。提前返回一律是"本帧没检出 / 本批不落盘"这两种正常结局。
pub fn run_detect(
    cfg: &AppConfig,
    // 机器人句柄**只在调用方没给相机位姿时**才用得上（见下面 `t_b_ci` 那一段）。
    // 现场一律给 `Some`；离线/仿真/手外相机给 `None` 并同时给 `pre_t_b_ci` 即可，
    // 行为与"有句柄但用传入位姿"逐位一致。
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    kinds: &[FeatureKind],
    mode: DetectMode,
    // `None` = 用 `config.vision.detect.backend` 的默认后端；`Some` = 本次指定（3.3 菜单）
    backend: Option<DetectBackend>,
    pre_frames: Option<&[crate::vision::Frame]>,
    pre_t_b_ci: Option<Iso>,
) -> Result<(Vec<LandedObs>, Iso, Vec<FeatureObs>)> {
    let mut session = open_session(cfg, robot, backend, pre_frames, pre_t_b_ci)?;
    let (kcfg, want, cam_pos) = declare_run(cfg, &session, kinds, mode);
    let mut batch = DetectBatch::new(&session.surface.surface_id);

    gather_and_project(
        cfg,
        mode,
        kinds,
        &mut session,
        &mut batch,
        kcfg,
        want,
        cam_pos,
        pre_frames,
    )?;
    if finish_gather(cfg, mode, &batch)? {
        return Ok((Vec::new(), session.t_ci_p, batch.pixel_dets));
    }
    let Some(min_frames) = screen_and_merge(cfg, mode, &mut batch, want)? else {
        return Ok((Vec::new(), session.t_ci_p, batch.pixel_dets));
    };
    // 只识别（`3.2` 粗/精定位）：筛查完就交结果，不写文件、不问"下一批"
    if mode == DetectMode::DryRun {
        return Ok((
            std::mem::take(&mut batch.batch.obs),
            session.t_ci_p,
            batch.pixel_dets,
        ));
    }
    let Some(calibrated) = adjust_and_prompt(cfg, &mut session, &mut batch, min_frames)? else {
        println!("[识别] 本批不落盘：{} 未改动", cfg.paths.process_targets_json);
        return Ok((Vec::new(), session.t_ci_p, batch.pixel_dets));
    };
    write_back(cfg, &mut session, &batch, calibrated)?;
    continue_or_finish(cfg, robot, kinds, session.backend, &session.file)?;
    Ok((Vec::new(), session.t_ci_p, batch.pixel_dets))
}

/// 打开会话：标定闸门、工序文件与面、内参、手眼、相机位姿、相机源、板绝对锚。
///
/// 板绝对锚在这里就生效（它要改的是 `T_b_ci`，必须在反投影**之前**落地）。
fn open_session(
    cfg: &AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    backend: Option<DetectBackend>,
    pre_frames: Option<&[crate::vision::Frame]>,
    pre_t_b_ci: Option<Iso>,
) -> Result<DetectSession> {
    let backend = backend.unwrap_or_else(|| DetectBackend::from_config(&cfg.vision.detect.backend));
    crate::vision::ensure_calibrated(cfg)?;
    let file = crate::kernel::work::load_for_update(cfg)?;
    let surface = file
        .plane
        .clone()
        .context("工序文件里还没有 surface：请先做 2.4 基准面标定（3.2 建面可选）")?;
    ensure!(
        !surface.patches.is_empty(),
        "surface 里没有面片：请先 2.4 或 3.2"
    );
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .context("内参未标定：请先做 2.1")?;
    // 手眼（法兰 ← 相机）：**手内相机才有**。手外相机（`CameraMount`）没有这个量，
    // 只要调用方把 `pre_t_b_ci` 传进来，下面的流程就只用到"相机位姿"，不需要手眼。
    let f_c: Option<Iso> = match cfg.vision.camera.to_flange.as_ref() {
        Some(p) => Some(pose7_to_iso(p)?),
        None => None,
    };
    // `t_b_ci` 可以由调用方（`3.2` 的取帧）传进来：深度帧与识别像素必须是**同一时刻**的位姿。
    // 没传就现场读一次——口径与 `2.4`/`2.5`/`3.2` 点云一致（控制器上报优先、FK 兜底），
    // 两处用不同口径时深度点云与识别像素会在 `p` 系里差一个刚体量。
    let t_b_ci = match pre_t_b_ci {
        Some(t) => t,
        None => {
            // 没有传入位姿就只能现场读：这时候必须有机器人句柄，否则明确报错（不猜）。
            let rb = robot.context(
                "既没给相机位姿、也没有机器人句柄：无法确定取帧时刻的 `T_b_ci`\
                 （现场请传句柄；离线/仿真请同时给 `pre_t_b_ci`）",
            )?;
            let f = f_c.context(
                "既没给相机位姿、也没有手眼（2.2）：无法确定取帧时刻的 `T_b_ci`\
                 （现场请传句柄；离线/仿真请同时给 `pre_t_b_ci`）",
            )?;
            let q = crate::execution::read_robot_state(rb)?;
            let mut solver = crate::public::utils::FkSolver::new()?;
            let (t_b_f, _) = crate::vision::flange_pose_prefer_controller(rb, &mut solver, &q)?;
            t_b_f * f
        }
    };
    // 法兰位姿（板重解、批次记录要用）：由相机位姿反推，保证与 `t_b_ci` 同一时刻。
    // **只有手内相机才有**：手外相机时是 `None`，`G(T)` 级与批次记录都会自动跳过。
    let t_b_f: Option<Iso> = f_c.map(|f| t_b_ci * f.inverse());
    let t_b_p = pose7_to_iso(&surface.t_b_p).context("surface.t_b_p 不是合法位姿")?;
    // 换件后（`t_b_w_now` 有值）：先把相机搬到"建面时的工件位置"再求交——等价于把新工件
    // 搬回旧位置。这样识别出的 `(u,v)` 与库点同一坐标系，落盘前不用另做转换。
    // `delta` = 旧 `p` 系 → 当前工件位置（`b` 系）；首件时是恒等。
    let m = surface.t_b_p_now().context("surface 的工件位姿不合法")?;
    let delta = m.into_inner() * t_b_p.inverse();
    // 相机源**只在现场抓帧时**才取：用外部帧（`3.2` 的一次取帧 / 离线仿真）时不需要相机，
    // 下面两个用点都在"必须有源"的分支里。
    //
    // 取之前先 `ensure_preview_source`：槽位里没源就先开一个。否则上一条命令若异常退出、
    // 没把源放回，这里会直接拿到 `None` 报"相机没打开"，而现场看不出是自己把相机弄丢的。
    let mut src_opt = if pre_frames.is_none() {
        crate::vision::camera::ensure_preview_source(cfg);
        Some(crate::vision::camera::take_source().context(
            "相机没打开：取帧源槽位是空的，且重新打开也失败了\
             （相机被占用 / 断连 / 被别的程序抢走）",
        )?)
    } else {
        None
    };
    let mut t_b_ci_eff = delta.inverse() * t_b_ci;
    // 板在视野内：**只有已知板的绝对位姿时才用它**（绝对锚，与 `anchors` 同功能、同判据：
    // 看那个字段有没有人填）。已知时用"板观测 + 绝对位姿"直接锁定相机位姿，
    // 手眼完全不参与——这是唯一比锚孔更强的绝对基准（6 自由度 vs 面内 3 参数）。
    //
    // **未知时不做任何操作**：重解出的面位姿没有绝对基准，拿它搬点/换系只会让 `(u,v)`
    // 脱离 `t_b_p`（EXP-52 搬点、EXP-53 换系，实测都不降反升）。
    if pre_frames.is_none() {
        if let Some(abs7) = file.board_abs.as_ref() {
            let src = src_opt.as_mut().context("现场路径必须有相机源")?;
            let try_n = cfg.vision.stitch.board_try_frames.max(3);
            if let Ok(Some((t_ci_p_board, used, rms))) = crate::vision::average_observation(
                &mut **src,
                &cfg.vision.target,
                &intr,
                try_n,
                None,
                &cfg.vision.camera.depth,
            ) {
                if used >= 3 && rms <= cfg.vision.plane.rms_px {
                    let t_b_p_abs = pose7_to_iso(abs7).context("board_abs 不是合法位姿")?;
                    t_b_ci_eff = t_b_p_abs * t_ci_p_board.inverse();
                    println!(
                        "[校准] 板绝对位姿已知（{used} 帧，rms {rms:.2}px）→ 用板锁定相机位姿（绝对锚，手眼不参与）"
                    );
                }
            }
        }
    }
    // 相机 ← `p` 系（mm）：射线、深度判读、预览轴都用它
    let t_ci_p = t_b_ci_eff.inverse() * t_b_p;

    Ok(DetectSession {
        file,
        surface,
        intr,
        t_b_p,
        t_b_f,
        t_ci_p,
        src: src_opt,
        backend,
    })
}

/// 打印本次识别的标题与所用面，解析二值化/面积参数、连拍帧数与光心。
fn declare_run(
    cfg: &AppConfig,
    s: &DetectSession,
    kinds: &[FeatureKind],
    mode: DetectMode,
) -> (KindCfg, usize, na::Vector3<f64>) {
    let names: Vec<&str> = kinds.iter().map(|k| k.title()).collect();
    if mode == DetectMode::DryRun {
        // 3.2 建面前的预检。**各视位只把它当掩膜用**：挖掉螺钉/凸台/孔，让面拟合干净；
        // 工作点一律等面建成后，用这批**像素坐标**配新面重投影（`land_pixels`）——
        // 融合前还没有面，按旧面投出来的 `(u,v)` 会成片落在域外（现场日志里"丢弃 197 个"）。
        // 单视位仍复用这里返回的 `rough`（旧面 → 新面只需重投一次，见 `refine_landed`）。
        // 不另打 3.3 的标题：现场看到 `== 3.3 ==` 会以为工作面失败后流程跑串了。
        println!();
        println!(
            "== 3.2 建面前的特征预检（只用于掩膜挖洞；工作点在建面后按新面重投影）· {} ==",
            if names.is_empty() { "全部".to_string() } else { names.join(" / ") }
        );
    } else {
        println!();
        println!(
            "== 3.3 工作点位识别（{}）==",
            if names.is_empty() { "全部支持的类型".to_string() } else { names.join(" / ") }
        );
    }
    println!(
        "[识别] 使用面 surface_id={}（{} 片）；点会落在**同一张面**上",
        if s.surface.surface_id.is_empty() { "（未建，按基准面）" } else { s.surface.surface_id.as_str() },
        s.surface.patches.len()
    );

    // 二值化阈值与面积门槛走 `vision.hole`（现场就在 config.json 里调这两个）；
    // 质量下限保持本模块的多类型默认（0.15）——十字/六边形的"圆度×填充率"天然偏低，
    // 套用圆孔那套 0.5 会把它们整类滤掉。
    let kcfg = KindCfg {
        threshold: cfg.vision.hole.threshold,
        min_area_px: cfg.vision.hole.min_area_px,
        max_area_px: cfg.vision.hole.max_area_px,
        min_roundness: cfg.vision.hole.min_roundness,
        min_quality: KindCfg::default().min_quality,
    };
    let want = cfg.vision.hole.frames.max(1);
    // 光心在 `p` 系（米）：`t_ci_p` 是「`p` → 相机」，它的 `translation` 是 `t = −Rᵀ·eye`，
    // **不是光心**；光心是逆变换的平移（与 `project_to_surface` 同一口径，正对时两者恰好相等）。
    let cam_pos = {
        let mut t = s.t_ci_p;
        t.translation.vector *= 0.001;
        t.inverse().translation.vector
    };
    (kcfg, want, cam_pos)
}

/// 现场抓帧（或用外部帧）→ 检测 → 投影到面，把逐帧检出攒进 `b`。
///
/// 结束时把取走的相机源**原样放回**槽位（见下面的长注释）。
fn gather_and_project(
    cfg: &AppConfig,
    mode: DetectMode,
    kinds: &[FeatureKind],
    s: &mut DetectSession,
    b: &mut DetectBatch,
    kcfg: KindCfg,
    want: usize,
    cam_pos: na::Vector3<f64>,
    pre_frames: Option<&[crate::vision::Frame]>,
) -> Result<()> {
    let backend = s.backend;
    // 深度判读：`(u,v)` 恒在 `p` 系，开关键制
    let report_depth = cfg.vision.camera.depth.enable && cfg.vision.camera.depth.apply_hole;
    // 取帧落盘：所有批次共用一个 `capture/` 目录，文件名带时间戳与全局编号
    // （见 `vision/capture.rs`）。失败只打印、不影响识别主流程。
    let mut capture_sink = if cfg.vision.capture.enable {
        match crate::vision::capture::Sink::new(cfg) {
            Ok(sink) => {
                println!(
                    "[抓拍] 落盘目录 {}（本批编号自 {:04} 起）",
                    sink.dir().display(),
                    sink.next_index()
                );
                Some(sink)
            }
            Err(e) => {
                println!("[抓拍] 落盘目录准备失败（{e:#}）：本批不落图");
                None
            }
        }
    } else {
        None
    };
    {
        // 相机源已在 `open_session` 里取好（`DetectSession::src`）：板锚要用它，识别取帧也用它。
        let mut frames_used = 0usize;
        for _ in 0..want {
            // 帧的来源：外部传入（`3.2` 的一次取帧）优先，否则现场抓
            let grabbed;
            let frame: &crate::vision::Frame = if let Some(fs) = pre_frames {
                match fs.get(frames_used) {
                    Some(f) => f,
                    None => break,
                }
            } else {
                grabbed = match s.src
                    .as_mut()
                    .expect("现场路径必须有相机源")
                    .grab()?
                {
                    Some(f) => f,
                    None => continue,
                };
                &grabbed
            };
            frames_used += 1;
            let det = detect_frame(cfg, frame, kinds, &kcfg, backend)?;
            // 先留一份像素坐标：下面投影失败的检出不会进 `b.rows`，但融合后还要用
            b.pixel_dets.extend(det.iter().cloned());
            // 旁挂侧车：原图 + 像素坐标/半径/类型（供训练与复盘；`observations[]` 只有毫米坐标）
            if let Some(sink) = capture_sink.as_mut() {
                if frames_used <= cfg.vision.capture.max_frames {
                    if let Err(e) = sink.save(frame, &det, mode.tag(), backend.tag()) {
                        println!("[抓拍] 第 {frames_used} 帧保存失败（{e:#}）");
                    }
                }
            }
            for d in det {
                let Some((u, v, p_p)) = project_to_surface(
                    d.u_px,
                    d.v_px,
                    &s.intr,
                    &s.t_ci_p,
                    &s.surface,
                    // 识别阶段还不知道这个特征是不是螺钉头，一律按"点在面上"投影；
                    // 人工标注之后的精确重投影才带 `lift = h_eff`。
                    0.0,
                )
                else {
                    b.batch.dropped += 1;
                    continue;
                };
                // 不在这里判板区：`project_to_surface` 走 `hit_ray`，域外（含板区那种落在面
                // 定义域之外的）根本交不到面，已经被计入 `b.batch.dropped`。判据统一成"在不在
                // 工作面定义域内"，比按标定板占地画一个矩形更贴近真实语义。
                // 深度判读（只对圆孔）：给 `observations[]` 留下真实面高与局部法向。
                // **不改 (u,v)**——点位由面求交给（面点同源），深度只作诊断留档。
                let mut hole_depth = None;
                if report_depth && d.kind == "hole" {
                    match crate::vision::depth::hole_local_plane(
                        &frame,
                        d.u_px,
                        d.v_px,
                        d.radius_px.unwrap_or(0.0),
                        &s.intr,
                        &s.t_ci_p,
                        &cfg.vision.camera.depth,
                    ) {
                        Ok(dd) => hole_depth = Some(dd),
                        Err(m) => *b.depth_miss.entry(m).or_insert(0) += 1,
                    }
                }
                // 像素半径 → 毫米：物方尺寸 ≈ r_px / fx × 相机到该点的距离（经典针孔近似）
                let radius_mm = d
                    .radius_px
                    .map(|r| r / s.intr.fx * ((p_p - cam_pos).norm() * 1000.0))
                    .unwrap_or(0.0);
                b.rows.push(LandedObs {
                    kind: d.kind.clone(),
                    u_mm: u,
                    v_mm: v,
                    quality: d.quality,
                    frames: 1,
                    radius_mm,
                    axis_rad: d.axis_px,
                    u_px: d.u_px,
                    v_px: d.v_px,
                    radius_px: d.radius_px.unwrap_or(0.0),
                    z_mm: hole_depth.map(|d| d.z_p_mm).unwrap_or(0.0),
                    normal: hole_depth.map(|d| d.normal_p).unwrap_or([0.0, 0.0, 1.0]),
                    normal_ok: hole_depth.is_some(),
                    // 识别阶段不知道它是不是螺钉头，恒按"点在面上"投影；
                    // 标注成螺钉后的重投影才传 `lift = h_eff`（见 `project_to_surface`）。
                    lift_mm: 0.0,
                });
            }
        }
    }
    // 现场路径：把取走的源**原样放回槽位**，不要先置空再让 `ensure_preview_source` 重开。
    //
    // `ensure_preview_source` 内部是先 `take_source` 再 `open_src`：此刻 `s.src` 还活着、
    // 设备仍被它占着，重开必然失败，而那条路径是**静默**的（每条命令前都要调，不能刷屏）。
    // 结果槽位就这么空着，下一条命令 `take_source()` 拿到 `None`，报"相机没打开"——
    // 现场表现是"3.3 第一次能跑、之后每次都报相机没打开"。
    //
    // 用外部帧（`3.2` 的一次取帧 / 离线仿真）时 `s.src` 本就是 `None`，这里自然不动相机。
    if let Some(src) = s.src.take() {
        crate::vision::camera::put_source(src);
    }
    Ok(())
}

/// 采集收尾：一帧都没检出时按模式报错或交空结果，最后把"深度用上了多少"打出来。
///
/// 返回 `true` = 只识别模式且一帧都没检出，调用方直接交空结果。
fn finish_gather(cfg: &AppConfig, mode: DetectMode, b: &DetectBatch) -> Result<bool> {
    // 深度判读：`(u,v)` 恒在 `p` 系，开关键制
    let report_depth = cfg.vision.camera.depth.enable && cfg.vision.camera.depth.apply_hole;
    if b.rows.is_empty() && mode == DetectMode::DryRun {
        println!("[识别] 没有检出任何特征（只识别模式，返回空：3.2 会按裸点云建面）");
        return Ok(true);
    }
    ensure!(
        !b.rows.is_empty(),
        "没有检出合格特征：确认标记在工作面上、对比度够、尺寸在阈值内\
         （`vision.hole.threshold` / `KindCfg`）"
    );
    // 深度判读汇总：**一个都没用上**是最需要被看见的情况——否则"开关开着、结果和没开一样"。
    if report_depth {
        let used = b.rows.iter().filter(|r| r.normal_ok).count();
        let skipped: usize = b.depth_miss.values().sum();
        let detail = b
            .depth_miss
            .iter()
            .map(|(m, n)| format!("{} × {n}", m.why()))
            .collect::<Vec<_>>()
            .join("、");
        match (used, skipped) {
            (0, _) => println!(
                "[识别] ⚠ 深度已开，但没有一个孔用上深度（跳过 {skipped} 次：{}）",
                if detail.is_empty() { "—".to_string() } else { detail }
            ),
            (_, 0) => println!("[识别] 深度判读：{used} 个孔全部用上"),
            _ => println!("[识别] 深度判读：{used} 个孔用上，另有 {skipped} 次跳过（{detail}）"),
        }
    }
    Ok(false)
}

/// 归并（多帧 → 一个点）与三道筛查：质量分 / 帧数 / 半径。
///
/// 返回 `Some(min_frames)` = 继续落盘，`None` = 只识别模式且被筛空（调用方交空结果）。
fn screen_and_merge(
    cfg: &AppConfig,
    mode: DetectMode,
    b: &mut DetectBatch,
    want: usize,
) -> Result<Option<usize>> {
    b.batch.obs = merge_frames(&b.rows, 2.0);
    // 质量下限（只对圆孔，与旧圆孔链路同口径）：归并取簇内最大质量后再卡一次，
    // 挡住"形状像圆但边缘不干净"的检出。其它类型不过这一道——十字/六边形的质量分天然偏低。
    if cfg.vision.hole.min_quality > 0.0 {
        let before = b.batch.obs.len();
        b.batch
            .obs
            .retain(|o| o.kind != "hole" || o.quality >= cfg.vision.hole.min_quality);
        let removed = before - b.batch.obs.len();
        if removed > 0 {
            println!(
                "[识别] 剔除 {removed} 个质量分低于 {:.2} 的圆孔（`vision.hole.min_quality`）",
                cfg.vision.hole.min_quality
            );
        }
        if mode == DetectMode::DryRun && b.batch.obs.is_empty() {
            println!("[识别] 质量分把点全部剔除（只识别模式，返回空）");
            return Ok(None);
        }
        ensure!(
            !b.batch.obs.is_empty(),
            "质量分把点全部剔除（`vision.hole.min_quality` 调低）"
        );
    }
    // 帧数筛查：只闪一两帧的多半是反光/阴影
    let min_frames = cfg.vision.hole.min_frames.max(1).min(want);
    b.batch.obs.retain(|o| o.frames >= min_frames);
    if mode == DetectMode::DryRun && b.batch.obs.is_empty() {
        println!("[识别] 所有检出都达不到最小帧数（只识别模式，返回空）");
        return Ok(None);
    }
    ensure!(
        !b.batch.obs.is_empty(),
        "所有检出都达不到最小帧数（{min_frames}）"
    );
    // 尺寸筛查（只对圆孔）：同一工作面上的孔应当接近，半径偏离**中位数**超
    // `vision.hole.radius_tol_ratio` 的多半是反光、倒角或两个孔粘在一起。
    // 基准取中位数而不是均值——均值会被离群点自己拉偏，越偏越剔不掉；孔少于 3 个时跳过。
    if cfg.vision.hole.radius_tol_ratio > 0.0 {
        let mut radii: Vec<f64> = b
            .batch
            .obs
            .iter()
            .filter(|o| o.kind == "hole")
            .map(|o| o.radius_mm)
            .collect();
        if radii.len() >= 3 {
            radii.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let median = radii[radii.len() / 2];
            let tol = median * cfg.vision.hole.radius_tol_ratio;
            let before = b.batch.obs.len();
            b.batch
                .obs
                .retain(|o| o.kind != "hole" || (o.radius_mm - median).abs() <= tol);
            let removed = before - b.batch.obs.len();
            if removed > 0 {
                println!(
                    "[识别] 剔除 {removed} 个半径偏离中位数的点（中位 {median:.2}mm、容差 ±{tol:.2}mm = ±{:.0}%）",
                    cfg.vision.hole.radius_tol_ratio * 100.0
                );
            }
            if mode == DetectMode::DryRun && b.batch.obs.is_empty() {
                println!("[识别] 尺寸筛查把点全部剔除（只识别模式，返回空）");
                return Ok(None);
            }
            ensure!(
                !b.batch.obs.is_empty(),
                "尺寸筛查把点全部剔除（`vision.hole.radius_tol_ratio` 调大）"
            );
        }
    }
    b.batch.printed();
    Ok(Some(min_frames))
}

/// 跨批面内校准 + 预览叠加 + 落盘前询问（合并 / 替换 / 不落盘）。
///
/// 返回 `None` = 本批不落盘（工序文件完全不动）；`Some(calibrated)` = 继续写回。
fn adjust_and_prompt(
    cfg: &AppConfig,
    s: &mut DetectSession,
    b: &mut DetectBatch,
    min_frames: usize,
) -> Result<Option<bool>> {
    // 跨批面内校准：`(u,v)` 恒在 `p` 系（`frame` 加载时已校验 = `t_b_p`），所以无条件可用。
    let mut uv: Vec<crate::vision::calibrate::UvR> = b
        .batch
        .obs
        .iter()
        .map(|o| crate::vision::calibrate::UvR {
            u_mm: o.u_mm,
            v_mm: o.v_mm,
            r_mm: o.radius_mm,
        })
        .collect();
    let ctx = crate::vision::calibrate::Ctx {
        cfg,
        file: &s.file,
        t_b_p: &s.t_b_p,
        t_b_f_now: s.t_b_f.as_ref(),
    };
    let calibrated = crate::vision::calibrate::calibrate(&ctx, &mut uv);
    for (o, q) in b.batch.obs.iter_mut().zip(uv.iter()) {
        o.u_mm = q.u_mm;
        o.v_mm = q.v_mm;
    }

    // 预览叠加（可选显示件）：把本批点位与工作面坐标系画到实时预览上。
    // 只影响网页上的圈与轴，不影响识别结果与工序文件；没人连着预览时等于不执行。
    // 不画基准面网格：点位落在面片上，网格会让人误以为点就在基准面那一层。
    if let Some(intr) = cfg.vision.camera.intrinsics.as_ref() {
        let mut ov = crate::vision::overlay::Overlay::new();
        ov.circles = b
            .batch
            .obs
            .iter()
            .map(|o| crate::vision::overlay::Circle {
                center: crate::vision::overlay::Px::new(o.u_px, o.v_px),
                // 等效半径太小就抬到看得见（十字/六边形的等效半径只有几像素）
                r: o.radius_px.max(6.0),
                // 黄圈 = 达到最小帧数且至少两帧；品红 = 单帧（提示这个点不稳）
                ok: o.frames >= min_frames.max(2),
            })
            .collect();
        // 工作面在相机系里的位姿 = `t_ci_p`（相机 ← `p`）
        ov.axes = crate::vision::overlay::axes_from(&s.t_ci_p, 30.0, intr);
        crate::vision::overlay::set(ov);
        println!("[预览] 点位已叠加到 http://127.0.0.1:8080（30 s 内有效，浏览器要先连着）");
    }

    // 落盘前先问：已有工作点时给三个出口——合并（多批识别的常态）/ 替换（换了识别参数，
    // 或旧点位是误检留下的）/ 不落盘（本批质量差，文件完全不动）。
    // 替换会连 `steps[]` 一起清：它引用 `points[].id`，点位一换就悬空；
    // `observations[]` 与 `points[]` 同进同退。`surface` / `anchors` 一律不动。
    let n_points = s.file.points.len();
    let n_steps = s.file.steps.len();
    let mut replace = false;
    if n_points > 0 {
        println!("[识别] 工作点表里已有 {n_points} 个点位（{n_steps} 条工序）");
        let ans = crate::public::prompt::line(&format!(
            "  本批检出 {} 个：1 合并进现有点位（回车） / 2 清空现有点位与工序、只保留本批 / 0 本批不落盘 : ",
            b.batch.obs.len()
        ))
        .unwrap_or_default();
        match ans.trim() {
            "" | "1" => {}
            "2" => replace = true,
            _ => return Ok(None),
        }
    } else if !crate::public::prompt::confirm(
        &format!(
            "本批检出 {} 个点位（surface_id={}），是否落盘？",
            b.batch.obs.len(),
            if s.surface.surface_id.is_empty() { "（未建）" } else { s.surface.surface_id.as_str() }
        ),
        true,
        crate::public::prompt::Eof::Fallback,
    )
    .unwrap_or(true)
    {
        return Ok(None);
    }
    if replace {
        let n_obstacles = s.file.obstacles.len();
        s.file.points.clear();
        s.file.steps.clear();
        s.file.holes.clear();
        // 紧固件障碍与 `points[]` 同生命周期：点一换，障碍的 `(u,v)` 就指向不存在的点。
        // 不清会让 `points[].obstacle` 与 `obstacles[].id` 只剩单边，加载时被
        // `check_obstacle_ids` 直接拒读（整个工序文件再也打不开）。
        s.file.obstacles.clear();
        println!(
            "[识别] 已清空原有 {n_points} 个点位、{n_steps} 条工序与 {n_obstacles} 个紧固件障碍\
             （surface 与 anchors 不动）"
        );
    }
    Ok(Some(calibrated))
}

/// 写回工序文件：点位与观测累计合并、批次记录、一次 `save_for`。
fn write_back(
    cfg: &AppConfig,
    s: &mut DetectSession,
    b: &DetectBatch,
    calibrated: bool,
) -> Result<()> {
    let (added, updated) = promote_features(&mut s.file, &b.batch.obs, 2.0);
    // 圆孔同时进 `observations[]`：按 2mm + 半径一致性**累计合并**（与旧圆孔链路同口径），
    // 否则多批识别会让观测表里堆满同一物理孔的重复项。
    let obs_records: Vec<crate::kernel::work::HoleRecord> = b
        .batch
        .obs
        .iter()
        .filter(|o| o.kind == "hole")
        .map(|o| crate::kernel::work::HoleRecord {
            u_mm: o.u_mm,
            v_mm: o.v_mm,
            r_mm: o.radius_mm,
            quality: o.quality,
            frames: o.frames,
            z_mm: o.z_mm,
            normal: o.normal,
            normal_ok: o.normal_ok,
        })
        .collect();
    let (n_new, n_dup, max_dup_mm) = crate::vision::hole::merge_into_holes(
        &mut s.file.holes,
        &obs_records,
        cfg.vision.stitch.overlap_tol_mm,
        cfg.vision.stitch.radius_tol_ratio,
    );
    // 记录本批（点已按校准量映射到基准）供下一批做重叠匹配：
    // `frames = 0` 表示这是"点位批次"，不参与跨视位反解；超出 `max_batches` 丢最旧的。
    if let Some(plane) = s.file.plane.as_mut() {
        let max_batches = cfg.vision.stitch.max_batches.max(1);
        let t_b_p_now = plane.t_b_p;
        let created = crate::public::utils::fmt_local(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        );
        // 批次记录的 `t_b_f` 是"本批的法兰位姿"，手外相机没有这个量 → 跳过这条记录。
        // 少一条记录只影响 `G(T)` 级（相机不装在法兰上时本来就不适用），其余四级照常。
        match s.t_b_f {
            Some(tf) => plane.batches.push(crate::kernel::work::PlaneBatch {
                batch_id: format!("b{}", crate::public::utils::now_stamp()),
                t_b_p: t_b_p_now,
                t_b_f: crate::vision::iso_to_pose7(&tf),
                frames: 0,
                spread_mm: 0.0,
                spread_deg: 0.0,
                rms_px: 0.0,
                created,
                holes: obs_records.clone(),
            }),
            None => println!(
                "[记录] 没有法兰位姿（手外相机 / 手眼未标定）：本批不写批次记录；\
                 `G(T)` 跨视位校准在相机不装在法兰上的场景本来也不适用"
            ),
        }
        while plane.batches.len() > max_batches {
            plane.batches.remove(0);
        }
    }
    if calibrated {
        println!("[校准] 点位已映射到建系基准，可与历史批直接比较（surface_id / plane_id 不变）");
    }
    crate::kernel::work::save_for(cfg, &s.file)?;
    println!(
        "[识别] 已写入 {}（点位新增 {added} / 更新 {updated}，共 {} 个；观测累计 {} 个——本批新增 {n_new}、合并 {n_dup}，最大跨批差 {max_dup_mm:.2}mm；surface_id={}）",
        cfg.paths.process_targets_json,
        s.file.points.len(),
        s.file.holes.len(),
        if s.file.plane.as_ref().map(|p| p.surface_id.is_empty()).unwrap_or(true) {
            "（未建）"
        } else {
            s.file.plane.as_ref().map(|p| p.surface_id.as_str()).unwrap_or("")
        }
    );
    Ok(())
}

/// 分批识别的出口：问"继续下一批"（回车 = 继续）与"立刻生成 traj_process.json"。
fn continue_or_finish(
    cfg: &AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    kinds: &[FeatureKind],
    backend: DetectBackend,
    file: &ProcessFile,
) -> Result<()> {
    // **回车 = 继续**（现场连看好几批更顺手）；EOF 必须落回"停止"——无 stdin 的批处理
    // 若按"继续"处理，会反复重拍、永远出不来。
    if crate::public::prompt::confirm(
        "继续识别下一批？（换视位/换角度再看一部分，新点会并进同一张表；拍的时候机械臂要静止）",
        true,
        crate::public::prompt::Eof::Cancel,
    )
    .unwrap_or(false)
    {
        println!("[识别] 开始下一批（当前点位 {} 个）", file.points.len());
        // 重跑整个功能：重新取帧，点表在写盘那一步已经合并好。
        // 落盘模式下调用方不关心返回值，这里给空（`Land` 永远不会是 `DryRun`）。
        run_detect(cfg, robot, kinds, DetectMode::Land, Some(backend), None, None)?;
        return Ok(());
    }

    // 全部拍完才问生成——否则每拍一批就被追问一次，中途点错就按半张点表出了轨迹。
    if crate::public::prompt::confirm(
        "是否立刻按这些工作点生成 traj_process.json？",
        false,
        crate::public::prompt::Eof::Fallback,
    )
    .unwrap_or(false)
    {
        if file.steps.is_empty() {
            println!(
                "[识别] 工序文件里还没有 steps[]：点位已就绪，但每条工艺（approach / sweep …）\
                 要按附录 I §2.2 填写，填好后走 4.3 生成 traj_process.json（本次跳过生成）"
            );
        } else {
            // 工序生成是**流程**，留在 `planning`（`kernel` 只放数据结构）。
            crate::planning::work::run(cfg)?;
        }
    }
    Ok(())
}

/// 该 `(u,v)` 处"1 像素 ≈ 多少 mm"的距离估计：用**面上点到 `p` 系原点**的距离近似
/// （不是到相机——相机原点没有传进来；要精确得改成 `(hit.point - cam_pos_m).norm()`）。
///
/// 只用于把像素半径换算成毫米（诊断与孔半径），不参与任何位置计算。
#[cfg(test)]
#[allow(dead_code)]
fn distance_hint(surface: &Surface, u: f64, v: f64) -> f64 {
    surface
        .point_at(u, v)
        .map(|h| h.point.norm() * 1000.0)
        .unwrap_or(300.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(kind: &str, u: f64, v: f64) -> LandedObs {
        LandedObs {
            kind: kind.to_string(),
            u_mm: u,
            v_mm: v,
            quality: 0.9,
            frames: 1,
            radius_mm: 2.0,
            axis_rad: None,
            u_px: 0.0,
            v_px: 0.0,
            radius_px: 0.0,
            z_mm: 0.0,
            normal: [0.0, 0.0, 1.0],
            normal_ok: false,
            lift_mm: 0.0,
        }
    }

    /// 同类型近距离归并成一簇；不同类即便位置重合也不并。
    #[test]
    fn merge_by_kind_and_distance() {
        let rows = vec![mk("hole", 10.0, 10.0), mk("hole", 10.5, 10.0), mk("cross", 10.0, 10.0)];
        let out = merge_frames(&rows, 2.0);
        assert_eq!(out.len(), 2);
        let hole = out.iter().find(|o| o.kind == "hole").unwrap();
        assert_eq!(hole.frames, 2);
        assert!((hole.u_mm - 10.25).abs() < 1e-9);
    }

    /// id 前缀按类型分，且只增不改。
    #[test]
    fn ids_are_prefixed_per_kind() {
        let mut f = ProcessFile::default();
        let obs = vec![mk("hole", 1.0, 0.0), mk("cross", 5.0, 0.0), mk("cross", 9.0, 0.0)];
        let (a, u) = promote_features(&mut f, &obs, 2.0);
        assert_eq!((a, u), (3, 0));
        assert_eq!(f.points[0].id, "h1");
        assert_eq!(f.points[1].id, "x1");
        assert_eq!(f.points[2].id, "x2");
        // 再跑一遍：全部命中，不新增
        let (a2, u2) = promote_features(&mut f, &obs, 2.0);
        assert_eq!((a2, u2), (0, 3));
    }

    /// 命中不覆盖人工语义。
    #[test]
    fn promote_keeps_semantics() {
        let mut f = ProcessFile::default();
        f.points.push(PointRecord {
            id: "x1".to_string(),
            u_mm: 5.0,
            v_mm: 0.0,
            kind: "cross".to_string(),
            axis: Some([0.0, 1.0, 0.0]),
            yaw_deg: 30.0,
            note: "人工".to_string(),
            ..Default::default()
        });
        let (a, u) = promote_features(&mut f, &[mk("cross", 5.2, 0.0)], 2.0);
        assert_eq!((a, u), (0, 1));
        assert_eq!(f.points[0].axis, Some([0.0, 1.0, 0.0]));
        assert!((f.points[0].yaw_deg - 30.0).abs() < 1e-12);
        assert_eq!(f.points[0].note, "人工");
    }

    /// 反投影必须与正向投影**对称**（两者都要含畸变）：`(u,v)` → 像素 → 反解应回到原值。
    ///
    /// 构造：相机悬在基准面上方 400mm、朝下看；`(u,v)=(450,300)` 已经明显偏离主点，
    /// 若反投影漏掉去畸变，这个用例会差到毫米级。
    #[test]
    fn project_roundtrip_is_distortion_symmetric() {
        let intr = crate::config::CameraIntrinsics {
            fx: 632.2743509735749,
            fy: 632.6419251349782,
            cx: 635.4403903446716,
            cy: 400.2028759573459,
            k1: 0.0002838495357289998,
            k2: -0.0032145778844459997,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let id = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let surface = Surface::plane(id, 0.0, "s_test", "p_test");
        // `t_ci_p` = 相机 ← `p` 系：相机悬在基准面上方 400mm、朝下看
        let t_ci_p = Iso::from_parts(
            na::Translation3::new(0.0, 0.0, 400.0),
            na::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0),
        );
        for &(u, v) in &[(0.0, 0.0), (200.0, -150.0), (450.0, 300.0)] {
            let Some(px) = crate::vision::pnp::project(&t_ci_p, &[u, v, 0.0], &intr) else {
                panic!("应能投到像素");
            };
            let back = project_to_surface(px[0], px[1], &intr, &t_ci_p, &surface, 0.0)
                .expect("应能反解");
            assert!((back.0 - u).abs() < 5e-3, "u {u} -> {}", back.0);
            assert!((back.1 - v).abs() < 5e-3, "v {v} -> {}", back.1);
        }
    }

    /// `d ∥ n`（相机正对平面、射沿法向）时补偿量必须严格为 0。
    #[test]
    fn project_lift_is_zero_when_ray_is_normal() {
        let intr = crate::config::CameraIntrinsics {
            fx: 632.2743509735749,
            fy: 632.6419251349782,
            cx: 635.4403903446716,
            cy: 400.2028759573459,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "s", "p");
        let t_ci_p = Iso::from_parts(
            na::Translation3::new(0.0, 0.0, 400.0),
            na::UnitQuaternion::from_euler_angles(std::f64::consts::PI, 0.0, 0.0),
        );
        // 主点处射线正对法向（d ∥ n）：任何 lift 都不应改变结果。
        // 取世界原点投出的像素——它在相机正下方，射沿 −Z。
        let px = crate::vision::pnp::project(&t_ci_p, &[0.0, 0.0, 0.0], &intr).unwrap();
        let plain = project_to_surface(px[0], px[1], &intr, &t_ci_p, &surface, 0.0).unwrap();
        let lifted = project_to_surface(px[0], px[1], &intr, &t_ci_p, &surface, 3.0).unwrap();
        assert!((lifted.0 - plain.0).abs() < 1e-6, "{} vs {}", lifted.0, plain.0);
        assert!((lifted.1 - plain.1).abs() < 1e-6, "{} vs {}", lifted.1, plain.1);
    }

    /// 补偿的解析等价性：把射线原点沿 `−n` 平移 `lift` 后求交，结果必须等于闭式解
    /// `C = P + lift·[d/(d·n) − n]`（`C` 严格在面内）。
    ///
    /// 不经过 PnP——这里要证的是补偿公式本身，而不是像素往返。
    #[test]
    fn lift_equals_closed_form_compensation() {
        let surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "s", "p");
        // 斜视线：相机在 (0.3, 0.05, 0.4) m，朝原点方向打（与法向约 37°）
        let o = na::Vector3::new(0.3, 0.05, 0.4);
        let d = na::Vector3::new(-0.45, -0.1, -0.893);
        let (_, _, hit0) = surface.hit_ray(&o, &d).expect("应能命中");
        let n = hit0.normal;
        for lift_mm in [1.0_f64, 3.0, 8.0] {
            let o2 = o - (lift_mm * 0.001) * n;
            let (u2, v2, _) = surface.hit_ray(&o2, &d).expect("平移后仍应命中");
            let dn = d.dot(&n);
            let expected = hit0.point * 1000.0 + lift_mm * (d / dn - n);
            assert!((u2 - expected.x).abs() < 1e-6, "lift {lift_mm}: u {u2} vs {}", expected.x);
            assert!((v2 - expected.y).abs() < 1e-6, "lift {lift_mm}: v {v2} vs {}", expected.y);
        }
    }

    /// 凸起点的投影补偿：像素取自 `(u,v,lift)`，带 `lift` 反解应回到 `(u,v)`；
    /// 不带则必须明显偏离（`lift·tanθ`）。
    #[test]
    fn project_lift_recovers_true_foot_point() {
        let intr = crate::config::CameraIntrinsics {
            fx: 632.2743509735749,
            fy: 632.6419251349782,
            cx: 635.4403903446716,
            cy: 400.2028759573459,
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
        };
        let surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "s", "p");
        // 相机 (300,0,400) 朝原点看。`t_ci_p` 的旋转是「相机基在世界」的转置，
        // 平移是 `−Rᵀ·eye`（不是 eye）——正对时 `R·eye` 恰等于 `−eye`，所以以前没暴露。
        let eye = na::Vector3::new(300.0, 0.0, 400.0);
        let z = (-eye).normalize(); // 相机 +z（看的方向）
        let x = na::Vector3::y().cross(&z).normalize();
        let y = z.cross(&x);
        let r = na::Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
        let q = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r));
        let t_ci_p: Iso = Iso::from_parts(na::Translation3::from(-(r * eye)), q);
        let true_uv = (100.0, 0.0);
        let lift = 3.0;
        let px = crate::vision::pnp::project(&t_ci_p, &[true_uv.0, true_uv.1, lift], &intr)
            .expect("应能投到像素");
        let plain = project_to_surface(px[0], px[1], &intr, &t_ci_p, &surface, 0.0)
            .expect("不补偿也应命中");
        let lifted = project_to_surface(px[0], px[1], &intr, &t_ci_p, &surface, lift)
            .expect("补偿后应命中");
        assert!((lifted.0 - true_uv.0).abs() < 1e-6, "u {} plain {}", lifted.0, plain.0);
        assert!((lifted.1 - true_uv.1).abs() < 1e-6, "v {}", lifted.1);
        // 不补偿：沿射线推远约 lift·tanθ，至少 0.5mm
        assert!((plain.0 - true_uv.0).abs() > 0.5, "plain u {} 未被推远", plain.0);
    }
}
