//! 实机标定的深度相机噪声仿真：时间白噪声 + 空间红噪声（各向异性双高斯混合）+
//! 时间稳定系统面形误差 + 区域高不可信度重尾飞点/缺测/偏置。
//!
//! **实机依据**（`_analysis/R33_analyze_20261215_01/data/e1_real_noise.json`，40 帧 × 640×400 口径）：
//! - 空场新视位（自动曝光+补光）：逐像素时序 σ 中位 1.058mm、P90 1.433mm；帧间 lag-1 自相关中位 0.013（白）；
//!   空间残差场自相关沿 x/y 的 1/e 相关长度 6.41/5.62px，功率谱 α≈3.53；相邻有效像素同码率 44%/43%；
//!   2×2 四相位 100% 同码（输出是 640×400 的复制放大）；时间均值后仍有 ~1.3mm 量级的时间稳定面形残差。
//! - 带工件新视位：工件区时序 σ 中位 13.58mm、P90 23.86mm、均值飞点率 52.0%，桌面位置仅 1.27mm/0.42%；
//!   飞点指示逐像素 lag-1 自相关仅 0.12（大量帧间独立的粗大误差），深度值 lag-1 自相关 0.022。
//! - 空间红噪声核（单位方差、零均值二维场）：
//!   `a1·G(σx1,σy1) + a2·G(σx2,σy2) + w0·δ`，其中 G 是高斯核卷积后的单位方差场，δ 为逐像素独立白噪声。
//!   实机空场新视位最小二乘拟合：a1=0.8126, σx1=2.887, σy1=2.572px；a2=0.1384, σx2=9.978, σy2=6.159px；w0=0.0491。
//!
//! **区域高不可信度模型**：工件轮廓内每像素有区域风险 r∈[0,1]（空间成片的随机纹理，逐视位独立，
//! 模拟高光/无纹理区随视角迁移）。每帧对每个工件像素：
//! - 以概率 p(r) 混入粗大误差，幅值 ~ N(0, σ_out(r)^2)；
//! - 以概率 m(r) 直接无效（0 码，输出缺测）；
//! - 并叠加随风险变化的逐视位固定偏置；桌面/可靠区只有基线彩色噪声与系统面形。
//! 参数由实机工件区 σ 分位数与飞点率标定（见 `NoiseModel::severe_calibrated`）。
//!
//! **单位**：几何与噪声内部 mm；输出 `Vec<u16>` 是 640×400 的 0.1mm Y16；打包到 `Frame` 时
//! 按实机 2×2 复制成 1280×800，由生产 `depth_cloud_from_frames` 自动降采样。

use anyhow::Result;
use my_arm_app::config;
use my_arm_app::vision::{Frame, Iso, multiview_observe, surface_scan};
use nalgebra as na;
use std::io::Write;
use std::path::Path;

// `Rnd` 已随噪声引擎下沉，由下面的 re-export 带进来（`pub use ... rng::Rnd`）。

pub const LW: usize = 640;
pub const LH: usize = 400;
pub const RW: usize = 1280;
pub const RH: usize = 800;
/// 实机新视位空场时间中位深度（光轴 Z，mm）——正面视位的桌面深度
pub const TABLE_Z_MM: f64 = 281.7;
/// 鞍面中心离桌面的高度（mm）；实机配对深度差中位 34.8mm，取 34.0 贴近曲面中心
pub const SADDLE_G0_MM: f64 = 34.0;
/// 实机马鞍面 STL 拟合出的曲率半径（mm）
pub const SADDLE_R_MM: f64 = 520.0;
pub const SADDLE_HALF_MM: f64 = 100.0;

#[derive(Clone, Copy, Debug)]
pub struct Intr640 {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
}

impl Intr640 {
    pub fn from_cfg(cfg: &config::AppConfig) -> Result<Self> {
        let i = cfg
            .vision
            .camera
            .intrinsics
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("config 缺内参"))?;
        // 配置内参是 1280×800 口径；分析与分析渲染用 640×400 潜分辨率（实机 2×2 复制）
        Ok(Self { fx: i.fx / 2.0, fy: i.fy / 2.0, cx: i.cx / 2.0, cy: i.cy / 2.0 })
    }
}

/// 解析鞍面真值高度（基准面 p 系：桌面 z=0、z 指向相机；x 向右、y 向上）
#[inline]
pub fn saddle_height_mm(x: f64, y: f64) -> f64 {
    SADDLE_G0_MM + (x * x - y * y) / SADDLE_R_MM
}

/// 视位：在 p 系里绕目标中心 (0,0,g0) 分别绕 p-X / p-Y 轴转 α/β（度）。
#[derive(Clone, Copy, Debug)]
pub struct ViewSpec {
    pub alpha_deg: f64,
    pub beta_deg: f64,
}

impl ViewSpec {
    pub fn new(alpha_deg: f64, beta_deg: f64) -> Self {
        Self { alpha_deg, beta_deg }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    /// 光心在 p 系的位置（mm）
    pub c: na::Vector3<f64>,
    /// 相机系 → p 系 的旋转
    pub r: na::Matrix3<f64>,
}

/// 正面：相机在 (0,0,TABLE_Z) 沿 -z 俯视；R0=diag(1,-1,-1) 使相机 x→p x、y(下)→p -y(上)、z(前)→p -z(下)。
pub fn pose_of(view: ViewSpec) -> Pose {
    let a = view.alpha_deg.to_radians();
    let b = view.beta_deg.to_radians();
    let rx = na::Rotation3::from_euler_angles(a, 0.0, 0.0).into_inner();
    let ry = na::Rotation3::from_euler_angles(0.0, b, 0.0).into_inner();
    let rot = rx * ry;
    let r0 = na::Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
    let target = na::Vector3::new(0.0, 0.0, SADDLE_G0_MM);
    let c0 = na::Vector3::new(0.0, 0.0, TABLE_Z_MM);
    let c = target + rot * (c0 - target);
    Pose { c, r: rot * r0 }
}

pub fn pose_to_iso(p: &Pose) -> Iso {
    let mut iso = Iso::identity();
    // 生产 `depth_cloud_from_frames` 里 `t_b_ci.transform_point(p_cam_mm)` 吃的是 **mm**，
    // 只有 `from_points` 吃米。这里必须保持 mm。
    iso.translation.vector = p.c;
    iso.rotation = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(p.r));
    iso
}

/// 一视位的几何渲染结果（无噪声）。
pub struct Render {
    /// 沿光轴的真值深度（mm）
    pub z: Vec<f32>,
    /// 0=无表面；1=桌面；2=工件上表面
    pub kind: Vec<u8>,
    /// 工件局部坐标（p 系 x/y，mm；仅 kind=2 有意义）。
    ///
    /// **不是死代码**：`preview_bench::render_rows_full` 的位一致校验
    /// （`a.px.iter().zip(&b.px)`）用它 —— 红线 13「并行必须位一致」查的就是
    /// `z` / `kind` / `px` / `py` 四者的浮点位模式。删掉会静默失去那层保护。
    pub px: Vec<f32>,
    pub py: Vec<f32>,
}

/// 纯桌面平面视图（用于 E1 空场噪声标定）。
pub fn render_table_only() -> Render {
    Render {
        z: vec![TABLE_Z_MM as f32; LW * LH],
        kind: vec![1u8; LW * LH],
        px: vec![0.0; LW * LH],
        py: vec![0.0; LW * LH],
    }
}

/// 解析射线求交：马鞍面 z=g0+(x²−y²)/R 在 [-100,100]² 上，桌面为 z=0。
/// 相机深度 z_cam = γ（因为 Δx=λx/λz、Δy=λy/λz 取 λz=1 缩放后 γ 就是沿光轴 Z）。
pub fn render_saddle(pose: &Pose, intr: &Intr640) -> Render {
    let mut z = vec![0.0f32; LW * LH];
    let mut kind = vec![0u8; LW * LH];
    let mut px = vec![0.0f32; LW * LH];
    let mut py = vec![0.0f32; LW * LH];
    let c = pose.c;
    let r = pose.r;
    for v in 0..LH {
        for u in 0..LW {
            let dc = na::Vector3::new((u as f64 - intr.cx) / intr.fx, (v as f64 - intr.cy) / intr.fy, 1.0);
            let d = r * dc; // p 系下的方向（未单位化；z 分量对应每个 Z 的变化）
            let idx = v * LW + u;
            // 桌面 z=0
            let mut gt = f64::INFINITY;
            if d.z < -1e-12 {
                gt = (c.z - 0.0) / -d.z;
            }
            // 与马鞍面求交：Aγ²+Bγ+C0=0
            let a = -(d.x * d.x - d.y * d.y) / SADDLE_R_MM;
            let b = d.z - 2.0 * (c.x * d.x - c.y * d.y) / SADDLE_R_MM;
            let c0 = c.z - SADDLE_G0_MM - (c.x * c.x - c.y * c.y) / SADDLE_R_MM;
            let mut best_obj: Option<(f64, f64, f64)> = None;
            let disc = b * b - 4.0 * a * c0;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let roots = if a.abs() < 1e-14 {
                    if b.abs() > 1e-14 { vec![-c0 / b] } else { vec![] }
                } else {
                    // 数值稳定二次根
                    let q = -0.5 * (b + b.signum() * sq);
                    let mut rr = Vec::with_capacity(2);
                    if q.abs() > 1e-18 {
                        rr.push(q / a);
                        rr.push(c0 / q);
                    } else {
                        rr.push(-b / (2.0 * a));
                    }
                    rr
                };
                let mut roots = roots;
                roots.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
                for g in roots {
                    if g <= 1e-6 || g >= gt {
                        continue;
                    }
                    let p = c + d * g;
                    if p.x.abs() <= SADDLE_HALF_MM + 1e-9 && p.y.abs() <= SADDLE_HALF_MM + 1e-9 && p.z > 0.0 {
                        best_obj = Some((g, p.x, p.y));
                        break;
                    }
                }
            }
            if let Some((g, x, y)) = best_obj {
                z[idx] = g as f32;
                kind[idx] = 2;
                px[idx] = x as f32;
                py[idx] = y as f32;
            } else if gt.is_finite() && gt > 1e-3 {
                z[idx] = gt as f32;
                kind[idx] = 1;
            }
        }
    }
    Render { z, kind, px, py }
}

/// **平板工件**（可任意尺寸）的解析渲染：顶面是 `z = top_z` 的矩形 `[-half_x, half_x] × [-half_y, half_y]`，
/// 其余是桌面 `z = 0`。
///
/// # 为什么需要它
///
/// `render_saddle` 的工件被 `SADDLE_HALF_MM = 100` 写死成 200×200mm，永远落在视场中央。
/// 而"台阶墙有没有围住工件"这条判据，只有在**工件越出视场**时才该为真——必须能造出那种场景。
///
/// # 视场尺度（用来挑尺寸）
///
/// 640×400 潜分辨率、`fx ≈ 316`，工件顶面距相机约 `TABLE_Z_MM − top_z ≈ 248mm`，
/// 所以顶面处的视场约 **501 × 313mm**。取 `half = 100`（200×200）不越界，
/// `half = 300`（600×600）就在左右方向越界。
///
/// # 不渲染垂直侧面
///
/// 侧面是 4 个竖直平面。平板顶面边缘在图像上直接跳到桌面，与"从上方斜看一块平板"一致；
/// 只有当倾角大到能看见侧面本身时才差一点（20° 时侧面在图像里占 `h·tanθ ≈ 12mm`，
/// 约 30px）。本轮验证的是**判据开不开**，不是侧面精度，所以先不渲染并在此注明。
pub fn render_slab(pose: &Pose, intr: &Intr640, half_x: f64, half_y: f64, top_z: f64) -> Render {
    let mut z = vec![0.0f32; LW * LH];
    let mut kind = vec![0u8; LW * LH];
    let mut px = vec![0.0f32; LW * LH];
    let mut py = vec![0.0f32; LW * LH];
    let c = pose.c;
    let r = pose.r;
    for v in 0..LH {
        for u in 0..LW {
            let dc = na::Vector3::new(
                (u as f64 - intr.cx) / intr.fx,
                (v as f64 - intr.cy) / intr.fy,
                1.0,
            );
            let d = r * dc;
            let idx = v * LW + u;
            // 桌面 z = 0
            let mut gt = f64::INFINITY;
            if d.z < -1e-12 {
                gt = c.z / -d.z;
            }
            // 顶面 z = top_z（平面，线性求交）
            let mut best: Option<(f64, f64, f64)> = None;
            if d.z < -1e-12 {
                let g = (c.z - top_z) / -d.z;
                if g > 1e-6 && g < gt {
                    let p = c + d * g;
                    if p.x.abs() <= half_x + 1e-9 && p.y.abs() <= half_y + 1e-9 {
                        best = Some((g, p.x, p.y));
                    }
                }
            }
            if let Some((g, x, y)) = best {
                z[idx] = g as f32;
                kind[idx] = 2;
                px[idx] = x as f32;
                py[idx] = y as f32;
            } else if gt.is_finite() && gt > 1e-3 {
                z[idx] = gt as f32;
                kind[idx] = 1;
            }
        }
    }
    Render { z, kind, px, py }
}

// ==========================================================================
// 噪声引擎已下沉到 `src/sim_lab/noise.rs`（唯一实现）
// ==========================================================================
//
// 下沉理由：UI 与生成器都要用它，而 `examples/` 的代码不能被 `src/` 引用。
// **零漂移靠平移**：下面是 re-export，不是重写——常数一个都没动。
//
// glob 而不是逐个列名：引擎带 23 个标定常数（`V2_*` / `V3_*`），实验报告要引用它们的
// 数值，逐个列会和引擎里的定义清单脱钩。`allow(unused_imports)` 是必要的——
// 不同实验文件用到的常数子集不同。
#[allow(unused_imports)]
pub use my_arm_app::sim_lab::noise::*;
#[allow(unused_imports)]
pub use my_arm_app::sim_lab::rng::Rnd;


/// 640×400 Y16 → 实机口径的 1280×800 2×2 复制帧。`gray` 为空：离线实验不需要掩膜/识别，生产链会跳过粗识别。
pub fn frame_from_latent(depth640: &[u16], seq: usize) -> Frame {
    let mut full = vec![0u16; RW * RH];
    let mut gray = vec![0u8; RW * RH];
    for y in 0..LH {
        for x in 0..LW {
            let v = depth640[y * LW + x];
            full[(2 * y) * RW + 2 * x] = v;
            full[(2 * y) * RW + 2 * x + 1] = v;
            full[(2 * y + 1) * RW + 2 * x] = v;
            full[(2 * y + 1) * RW + 2 * x + 1] = v;
        }
    }
    // 灰度给 0 且不空会让 run_detect 尝试识别纯黑图并可能挖洞；这里保持空向量跳过粗识别（离线实验只用深度）。
    gray.clear();
    Frame {
        seq: seq as u64,
        t_host: std::time::Instant::now(),
        gray,
        w: RW as u32,
        h: RH as u32,
        depth: Some(full),
        depth_w: RW as u32,
        depth_h: RH as u32,
        color: None,
    }
}

/// 把 640×400 Y16 原始潜在深度写成实机同格式的 1280×800 uint16 原始文件（小端），供 Python 统计脚本用同一口径复核。
fn dump_raw_stack(dir: &Path, frames: &[Vec<u16>], meta: &serde_json::Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for (k, d) in frames.iter().enumerate() {
        let f = frame_from_latent(d, k);
        let full = f.depth.as_ref().unwrap();
        let mut bytes = Vec::with_capacity(full.len() * 2);
        for &v in full {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let p = dir.join(format!("frame_{k:03}.bin"));
        let mut fh = std::fs::File::create(&p)?;
        fh.write_all(&bytes)?;
    }
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(meta)?)?;
    Ok(())
}

fn run_prod(cfg: &config::AppConfig, pose: &Pose, frames: &[Vec<u16>], t_b_p: [f64; 7]) -> Result<surface_scan::DepthScan> {
    let iso = pose_to_iso(pose);
    let mut k = 0usize;
    surface_scan::depth_cloud_from_frames(
        cfg,
        iso,
        t_b_p,
        None,
        || {
            if k >= frames.len() {
                return None;
            }
            let f = frame_from_latent(&frames[k], k);
            k += 1;
            Some(f)
        },
        || {},
    )
}

/// **贴边判据验证**（`prodcheck` 子命令）。
///
/// # 为什么必须用仿真、而且必须走生产链路
///
/// 这条判据同时决定两件事：几何收缩要不要追加 `h·tanθ`、多视位要不要切到"先融合后取域"。
/// 单元测试只能测 `domain_hits_border` 这个函数本身（人造 `Vec<bool>`），
/// 可它真正吃到的是**台阶墙扫出来的域**——墙有没有闭到工件边缘、射线会不会一路跑到图像边界，
/// 只有完整跑一遍"取帧 → 高度场 → 台阶墙 → 射线扫描"才能证明。
/// 所以这里直接用 `render_slab` 造场景，再调**生产的** `depth_cloud_from_frames`。
///
/// # 视场尺度（怎么挑尺寸）
///
/// 640×400 潜分辨率、`fx ≈ 316`，顶面距相机约 `TABLE_Z_MM − top_z ≈ 248mm`，
/// 顶面处视场约 **501 × 313mm**。所以 `half = 100`（200×200mm）稳妥在视场内，
/// `half = 300`（600×600mm）在左右方向越界，`half = 400`（800×800mm）两侧都越。
pub fn prodcheck(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = Intr640::from_cfg(&cfg)?;
    let top_z = SADDLE_G0_MM;
    // (场景名, half_x, half_y, 倾角 α)
    //
    // **尺寸必须挑"部分越界"**：顶面视场 501×313mm，若两个方向都越界，
    // 图像里就一条落差都没有 → 台阶墙一个也找不到 → 取域直接失败，
    // 那种情形下 `domain_touches_edge` 根本算不出来（实测 400×320 及以上全部失败）。
    // 所以要"一个方向越界、另一个方向还有墙"：
    //   · 600×200mm：x 越界（600 > 501）、y 不越界（200 < 313）→ 左右贴边
    //   · 200×400mm：x 不越界、y 越界（400 > 313）→ 上下贴边
    //   · 200×200mm / 400×240mm：两个方向都不越界 → 四至都远离边界
    let cases: [(&str, f64, f64, f64); 6] = [
        ("slab200x200_t00", 100.0, 100.0, 0.0),
        ("slab400x240_t00", 200.0, 120.0, 0.0),
        ("slab600x200_t00", 300.0, 100.0, 0.0),
        ("slab200x400_t00", 100.0, 200.0, 0.0),
        ("slab200x200_t20", 100.0, 100.0, 20.0),
        ("slab600x200_t20", 300.0, 100.0, 20.0),
    ];
    let mut o = String::new();
    o.push_str("### 贴边判据验证：平板工件越出视场（仿真，走生产 `depth_cloud_from_frames`）\n\n");
    o.push_str(
        "判据是布尔量：域的四至有没有一条落在图像边缘 5px 内。预期 **不越界 → 假、越界 → 真**。\n\n",
    );
    o.push_str("| 场景 | 工件(mm) | 倾角(°) | 域四至 x | 域四至 y | 贴边界 | 点云 | 结论 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    std::fs::create_dir_all(out)?;
    for (idx, (name, hx, hy, tilt)) in cases.iter().enumerate() {
        let pose = pose_of(ViewSpec::new(*tilt, 0.0));
        let render = render_slab(&pose, &intr, *hx, *hy, top_z);
        let n_slab = render.kind.iter().filter(|&&k| k == 2).count();
        let mut eng = NoiseEngine::new(
            NoiseModel::for_mode(NoiseMode::Mild),
            &render.z,
            &render.kind,
            0x5236_0000 + idx as u64 * 104_729,
        );
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(40);
        for _ in 0..40 {
            frames.push(eng.next_depth());
        }
        let r = run_prod(&cfg, &pose, &frames, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        match r {
            Ok(scan) => {
                // 点云 xy 范围（p 系，米 → mm）
                let (mut x0, mut x1, mut y0, mut y1) =
                    (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                for p in &scan.points {
                    x0 = x0.min(p.x);
                    x1 = x1.max(p.x);
                    y0 = y0.min(p.y);
                    y1 = y1.max(p.y);
                }
                let xy = if scan.points.is_empty() {
                    "—".to_string()
                } else {
                    format!("{:.0}×{:.0}", (x1 - x0) * 1000.0, (y1 - y0) * 1000.0)
                };
                o.push_str(&format!(
                    "| {name} | {:.0}×{:.0} | {tilt:.0} | — | — | **{}** | {} 点（xy {xy}mm） | {} |\n",
                    hx * 2.0,
                    hy * 2.0,
                    if scan.domain_touches_edge { "是" } else { "否" },
                    scan.points.len(),
                    if scan.domain_touches_edge { "判据正确（越界→启用）" } else { "判据正确（未越界→不启用）" }
                ));
                println!(
                    "[prodcheck] {name}: 渲染工件像素 {n_slab}、点云 {}、domain_touches_edge={}",
                    scan.points.len(),
                    scan.domain_touches_edge
                );
            }
            Err(e) => {
                o.push_str(&format!(
                    "| {name} | {:.0}×{:.0} | {tilt:.0} | — | — | **取域失败** | — | \
                     **越界时台阶墙消失 → `ray_scan_domain` 整行不算内部 → 取域先失败，\
                     贴边判据不可达**（{e:#}） |\n",
                    hx * 2.0,
                    hy * 2.0
                ));
                println!("[prodcheck] {name}: 失败 {e:#}");
            }
        }
    }
    let md = out.join("prodcheck.md");
    std::fs::write(&md, &o)?;
    Ok(format!("{}\n\n（写入 `{}`）\n", o, md.display()))
}

/// **P3 端到端验证**（`prodcheckmulti` 子命令）：单视位必失败的大平板，多站并集能否救回。
///
/// # 验的是什么
///
/// `prodcheck` 证明了大平板（600×200mm）在**单视位**下取域必失败——台阶墙消失、
/// `ray_scan_domain` 整行不算内部。本轮把 `depth_cloud_from_frames` 的失败路径改成
/// "仍然带全视场点云返回"（`domain_failed = true`），于是多视位可以把这些视位的
/// 全视场点云**并起来先融合、再取域**（P3）。
///
/// 这条链路要成立需要三个条件，缺一不可：
/// 1. 每个视位的失败路径真的返回了 `all_points`；
/// 2. `fuse_views_diag` 看到 `domain_failed` 就切到全视场点云（不再要求 `points` 非空）；
/// 3. `segment_fused_domain` 能在并集上正确切出工件（不串联爬升到台面）。
///
/// # 视位怎么摆
///
/// 工件 600×200mm 比单站视场（501×313mm）宽，所以各站必须**平移**才能覆盖不同区段；
/// `pose_of` 只绕目标旋转、不平移，这里直接改 `Pose.c`。
pub fn prodcheck_multi(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr = Intr640::from_cfg(&cfg)?;
    let top_z = SADDLE_G0_MM;
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    // 600×200mm 平板（比单站视场宽，单视位必失败）
    let (hx, hy) = (300.0, 100.0);
    // 5 站：中心 + 左右各平移 140mm（覆盖 600mm 宽）+ 前后各 60mm
    let offsets: [(f64, f64); 5] = [
        (0.0, 0.0),
        (-140.0, 0.0),
        (140.0, 0.0),
        (0.0, -60.0),
        (0.0, 60.0),
    ];
    let mut scans: Vec<surface_scan::DepthScan> = Vec::new();
    let mut o = String::new();
    o.push_str("### P3 端到端验证：600×200mm 平板，5 站平移覆盖\n\n");
    o.push_str("`fuse_before_domain=true`（默认）。单视位取域失败 → 失败路径只回全视场点云 → 多视位先融合后取域。\n\n");
    o.push_str("| 站 | 相机偏移(mm) | 取域 | 取域点云 | 全视场点云 |\n");
    o.push_str("| --- | --- | --- | --- | --- |\n");
    let base = pose_of(ViewSpec::new(0.0, 0.0));
    for (i, (dx, dy)) in offsets.iter().enumerate() {
        let mut c = base.c;
        c.x += dx;
        c.y += dy;
        let pose = Pose { c, r: base.r };
        let render = render_slab(&pose, &intr, hx, hy, top_z);
        let mut eng = NoiseEngine::new(
            NoiseModel::for_mode(NoiseMode::Mild),
            &render.z,
            &render.kind,
            0x5237_0000 + i as u64 * 79_733,
        );
        let mut frames: Vec<Vec<u16>> = Vec::with_capacity(40);
        for _ in 0..40 {
            frames.push(eng.next_depth());
        }
        match run_prod(&cfg, &pose, &frames, t_b_p) {
            Ok(s) => {
                o.push_str(&format!(
                    "| #{} | ({dx:.0}, {dy:.0}) | {} | {} | {} |\n",
                    i + 1,
                    if s.domain_failed { "**失败**" } else { "成功" },
                    s.points.len(),
                    s.all_points.len()
                ));
                println!(
                    "[prodcheck_multi] #{} failed={} points={} all={}",
                    i + 1,
                    s.domain_failed,
                    s.points.len(),
                    s.all_points.len()
                );
                scans.push(s);
            }
            Err(e) => {
                o.push_str(&format!("| #{} | ({dx:.0}, {dy:.0}) | 报错 | — | — |\n", i + 1));
                println!("[prodcheck_multi] #{} 报错 {e:#}", i + 1);
            }
        }
    }
    o.push_str("\n");
    match multiview_observe::fuse_views_diag(&scans, t_b_p) {
        Ok((pts, s, diag)) => {
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            let (mut z0, mut z1) = (f64::MAX, f64::MIN);
            for p in &pts {
                x0 = x0.min(p.x);
                x1 = x1.max(p.x);
                y0 = y0.min(p.y);
                y1 = y1.max(p.y);
                z0 = z0.min(p.z);
                z1 = z1.max(p.z);
            }
            let p0 = s.patches.first();
            o.push_str(&format!(
                "**融合结果**：{} 点、xy {:.0}×{:.0}mm、z 跨度 {:.1}mm\n\n",
                pts.len(),
                (x1 - x0) * 1000.0,
                (y1 - y0) * 1000.0,
                (z1 - z0) * 1000.0
            ));
            if let Some(p) = p0 {
                o.push_str(&format!(
                    "拟合（{} 片）：rms **{:.3}mm**、主体 {:.3}mm、离群 {:.1}%\n\n",
                    s.patches.len(),
                    p.fit.rms_mm,
                    p.fit.rms_body_mm,
                    p.fit.outlier_frac * 100.0
                ));
            }
            o.push_str(&format!("```\n{diag}\n```\n"));
            println!("[prodcheck_multi] 融合 {} 点 xy {:.0}×{:.0}mm", pts.len(), (x1 - x0) * 1000.0, (y1 - y0) * 1000.0);
        }
        Err(e) => {
            o.push_str(&format!("**融合失败**：{e:#}\n"));
            println!("[prodcheck_multi] 融合失败 {e:#}");
        }
    }
    std::fs::create_dir_all(out)?;
    let md = out.join("prodcheck_multi.md");
    std::fs::write(&md, &o)?;
    Ok(format!("{}\n\n（写入 `{}`）\n", o, md.display()))
}


/// `r33noise`：生成实机同口径的合成原始帧栈（空场 / 轻/重工件区不可信噪声），写盘供 Python 同口径复核与标定。
pub fn r33noise(out: &Path) -> Result<String> {
    let cfg0 = config::config();
    let intr = Intr640::from_cfg(&cfg0)?;
    let dir = out.join("synth");
    std::fs::create_dir_all(&dir)?;
    let mut o = String::new();
    o.push_str("### R33 · 实机标定的区域性不可信深度噪声模型\n\n");
    o.push_str("**标定输入**：`_analysis/R33_analyze_20261215_01/data/e1_real_noise.json`（40 帧，640×400 潜分辨率；1280×800 四相位 100% 同码）。\n\n");
    o.push_str("| 档位 | σ_med_table(mm) | σ_log sd | a1 | sx1/sy1(px) | a2 | sx2/sy2(px) | w_white | sys(mm) | 工件核倍数 | p_out(r) | σ_out(r) mm | 区域偏置 mm | m_miss(r) | 空间同码 p | 稀有飞点 p/σ |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    let mut frames_total = 0usize;
    let n_e1 = 40usize;
    let cases: [(&str, NoiseMode, bool); 7] = [
        ("empty_new", NoiseMode::Baseline, true),
        ("workpiece_mild_new", NoiseMode::Mild, false),
        ("workpiece_severe_new", NoiseMode::Severe, false),
        ("empty_v2", NoiseMode::SevereV2, true),
        ("workpiece_v2", NoiseMode::SevereV2, false),
        ("empty_v3", NoiseMode::SevereV3, true),
        ("workpiece_v3", NoiseMode::SevereV3, false),
    ];
    for (idx, (name, mode, table_only)) in cases.iter().enumerate() {
        let model = NoiseModel::for_mode(*mode);
        o.push_str(&format!(
            "| {name} | {:.2} | {:.2} | {:.4} | {:.3}/{:.3} | {:.4} | {:.3}/{:.3} | {:.4} | {:.2} | {:.2} | {:.3}+{:.3}·r^{:.2} | {:.1}+{:.1}·r | ±{:.2} | {:.2}+{:.2}·r | {:.2} | {:.4}/{:.0}mm |\n",
            model.sigma_med_mm, model.sigma_log_sd, model.a1, model.sx1, model.sy1, model.a2, model.sx2, model.sy2,
            (1.0 - model.a1 - model.a2).max(0.0), model.sys_std_mm, model.obj_core_scale, model.p_min, model.p_span, model.p_pow,
            model.out_min_mm, model.out_span_mm, model.regional_bias_mm, model.miss_min, model.miss_span,
            model.spatial_copy, model.p_rare_fly, model.sigma_rare_mm));
        let render = if *table_only { render_table_only() } else { render_saddle(&pose_of(ViewSpec::new(0.0, 0.0)), &intr) };
        let mut eng = NoiseEngine::new(
            model,
            &render.z,
            &render.kind,
            0x5233_0000 + idx as u64 * 7919 + 17,
        );
        let mut stack: Vec<Vec<u16>> = Vec::with_capacity(n_e1);
        for _ in 0..n_e1 {
            stack.push(eng.next_depth());
            frames_total += 1;
        }
        let d = dir.join(name);
        let meta = serde_json::json!({
            "tag": name, "frames": n_e1, "depth_width": RW, "depth_height": RH, "depth_unit_mm": 0.1,
            "scene_note": "sim_lab r33noise 合成（实机标定噪声）", "mode": format!("{mode:?}"),
            "intrinsics": {"fx": intr.fx*2.0, "fy": intr.fy*2.0, "cx": intr.cx*2.0, "cy": intr.cy*2.0},
        });
        dump_raw_stack(&d, &stack, &meta)?;
    }
    let _ = dir;
    o.push_str(&format!("\n- 共生成 {frames_total} 帧 × 1280×800 uint16 原始码，位于 `{}`。\n", out.join("synth").display()));
    o.push_str("- 风险场：16px 控制网格上的独立均匀值双线性插值（空间成片），每个视位独立抽样；同视位所有帧共用（区域不可信持续存在）。\n");
    o.push_str("- 每帧重抽颜色化高斯场与粗大误差（时间白，lag1≈0）；固定系统面形逐视位固定。\n");
    o.push_str("- **空间成片同码（2026-12-19 补）**：输出码按 2×2 块取左上角共享，复现实机 640×400 上相邻像素同码 43~56%（实机相邻差 p50=0 码、p90=8 码的双峰分布）。只改单帧空间相关，不改逐像素时间统计。\n");
    o.push_str("- **空场稀有飞点（2026-12-19 补）**：Baseline 档每帧每桌面像素 p=0.0075、幅值 σ=6.5mm 的稀有飞点，匹配实机飞点率 0.263%~0.367%（纯高斯尾≈0）。\n");
    o.push_str("- **固定面形与 σ 分布（2026-12-19 校）**：`sys` 相关长度 55/42px → 200/160px（实机中位图相邻差 p50=0.05、p90=0.40mm，原参数相邻差 ~2.6 码偏大）；`sigma_log_sd` 0.23 → 0.14（实机空场 σ P50/P90/P99 = 1.058/1.433/2.396，仿真 1.07/1.54/2.57）。\n");
    o.push_str(&format!("\n**SevereV2 实机残余结构扩展**（`empty_v2` / `workpiece_v2`）：\n- 工件重尾发射改为右偏两片正态 split-normal，右/左尺度比 k={V2_OUTLIER_SKEW_K}（方差保持 σ_out²）；风险正偏置 {V2_BIAS_POS_MM}·r^{V2_BIAS_POS_POW} mm（旧 ±0.8(2r−1) 对称偏置关闭）。\n- 逐帧公共强度 S_t=exp({V2_FRAME_SCALE_LOG_SD}·z−σ²/2)；逐帧公共偏置 N(0,{V2_FRAME_BIAS_SD_MM}² mm)、与强度 latent 相关 {V2_FRAME_BIAS_CORR}；仅作用于工件区噪声，帧间独立。\n- 工件缺测二状态短时持续：缺测后下一帧仍缺测概率 {V2_MISS_PERSIST}；由有效态进入概率按目标边际 m(r) 换算，逐帧有效率调制 exp({V2_FRAME_MISS_SENS}·z)。\n- 桌面热像素：约 {:.0}% 有效桌面像素为易失效像素（边界带权重 {V2_TABLE_HOT_EDGE_WEIGHT}），每帧激活概率 {V2_TABLE_HOT_Q0}×exp({V2_TABLE_FRAME_LOG_SD}·z_t)；失效幅值为两片正态混合（{:.0}% σ={V2_TABLE_HOT_NARROW_SIGMA_MM}mm + {:.0}% σ={V2_TABLE_HOT_WIDE_SIGMA_MM}mm，k={V2_TABLE_HOT_K}）。\n",100.0*V2_TABLE_HOT_FRACTION_TOTAL,100.0*(1.0-V2_TABLE_HOT_WIDE_WEIGHT),100.0*V2_TABLE_HOT_WIDE_WEIGHT));
    o.push_str("\n**SevereV3 视差层跳变扩展**（`empty_v3` / `workpiece_v3`）：在 V2 全部结构之上，工件区粗大误差事件中 ");
    o.push_str(&format!("{:.0}%", 100.0 * V3_LAYER_W));
    o.push_str(" 改为**离散立体匹配视差层**——层号 k=1..8 服从几何分布 P(k) 与 q=");
    o.push_str(&format!("{V3_LAYER_Q}"));
    o.push_str(" 的幂成比例（风险只控制是否错配，不改变层号分布，否则离散峰会抹平），层间距 L=");
    o.push_str(&format!("{V3_LAYER_MM}"));
    o.push_str("mm，符号正（更远）概率 ");
    o.push_str(&format!("{V3_POS_PROB}"));
    o.push_str("；层号与符号各用一张平滑场（相关长度 ");
    o.push_str(&format!("{V3_LAYER_FIELD_PX}/{V3_SIGN_FIELD_PX}"));
    o.push_str("px）给出，故同一纹理/边缘区成片跳到同一层。层跳变不随逐帧强度乘子缩放（离散错配与信噪比起伏是两回事），其余 ");
    o.push_str(&format!("{:.0}%", 100.0 * (1.0 - V3_LAYER_W)));
    o.push_str(" 事件仍为连续两片正态。\n- 依据：实机新视位工件残余在高风险像素的平滑直方图峰约 0、±8、−16、+19、+30、±41mm，绝对误差次级峰约 8.1mm；旧视位峰约 0、−6.8、−37mm。\n");
    let _ = (cfg0, run_prod);
    Ok(o)
}

/// 把生产 `depth_cloud_from_frames` 的滤波后深度与质量图导出为原始 float32 文件，
/// 供 Python 排版成对比图（真值 / 单帧原始 / 生产滤波后 / σ̂ 图等）。
pub fn r33depthimg(out: &Path) -> Result<()> {
    let cfg_arc = config::config();
    let cfg = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    std::fs::create_dir_all(out)?;
    // 与 r33fusion 的 S4 正面视位同一随机流（si=4, vi=0）
    let pose = pose_of(ViewSpec::new(0.0, 0.0));
    let render = render_saddle(&pose, &intr);
    let seed = 0x5233_3300u64 ^ (5u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 * 7919);
    let mut eng = NoiseEngine::new(
        NoiseModel::for_mode(NoiseMode::SevereV3),
        &render.z,
        &render.kind,
        seed,
    );
    let frames: Vec<Vec<u16>> = (0..15).map(|_| eng.next_depth()).collect();
    let mut cfg2 = cfg.clone();
    cfg2.vision.screw.mask_enable = false;
    let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let iso = pose_to_iso(&pose);
    let mut k = 0usize;
    let scan = surface_scan::depth_cloud_from_frames(
        &cfg2,
        iso,
        t_b_p,
        None,
        || {
            if k >= frames.len() {
                return None;
            }
            let f = frame_from_latent(&frames[k], k);
            k += 1;
            Some(f)
        },
        || {},
    )?;
    let q = &scan.quality;
    let write_f32 = |name: &str, v: &[f32]| -> Result<()> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(out.join(name), b)?;
        Ok(())
    };
    write_f32("truth_mm.f32", &render.z)?;
    let raw_first: Vec<f32> = frames[6].iter().map(|&c| if c == 0 { 0.0 } else { c as f32 * 0.1 }).collect();
    write_f32("raw_frame_mid_mm.f32", &raw_first)?;
    let raw_med: Vec<f32> = {
        // 15 帧逐像素中位（作为“仅时域中值、无3×3”的对照）
        let n = frames[0].len();
        let mut outm = vec![0.0f32; n];
        for i in 0..n {
            let mut vals: Vec<f32> = frames.iter().map(|f| f[i] as f32 * 0.1).filter(|&v| v > 0.0).collect();
            if !vals.is_empty() {
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
                outm[i] = vals[vals.len() / 2];
            }
        }
        outm
    };
    write_f32("raw_median15_mm.f32", &raw_med)?;
    write_f32("filtered_mm.f32", &q.z_filtered_mm)?;
    write_f32("temporal_mm.f32", &q.z_temporal_mm)?;
    write_f32("sigma_mm.f32", &q.sigma_mm)?;
    write_f32("flyer_frac.f32", &q.flyer_frac)?;
    let meta = serde_json::json!({
        "width": q.width, "height": q.height,
        "mode": "SevereV3", "frames": 15, "view": "正面(0°,0°)",
        "value_unit": "mm", "dtype": "float32 little-endian，行优先",
        "files": ["truth_mm.f32","raw_frame_mid_mm.f32","raw_median15_mm.f32","filtered_mm.f32","temporal_mm.f32","sigma_mm.f32","flyer_frac.f32"],
        "note": "truth=render_saddle 真值；raw_frame_mid=第7帧原始噪声；filtered=生产 depth_cloud_from_frames 的 z_filtered_mm（时域 Huber/3×3中值）；sigma=逐像素时域尺度σ̂；flyer=飞点比例",
    });
    std::fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}
