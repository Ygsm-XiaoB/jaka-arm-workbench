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
use my_arm_app::vision::{Frame, Iso, surface_scan};
use nalgebra as na;
use std::io::Write;
use std::path::Path;

use super::common::Rnd;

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
    /// 工件局部坐标（p 系 x/y，mm；仅 kind=2 有意义）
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

/// 标定后的噪声档位。
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum NoiseMode {
    /// 无噪声（几何/拟合链正确性对照）
    Clean,
    /// 只有空场标定的基线噪声：时间白 + 空间红 + 固定系统面形；工件区不额外加噪（消融对照）
    Baseline,
    /// 轻度区域性不可信（对标纸盒类低反光/较好纹理工况：σ 约 2mm、飞点率约 4.5%）
    Mild,
    /// 重度区域性不可信（对标本机新视位马鞍面工件：工件区时序 σ 中位约 13mm、飞点率约 50%）
    Severe,
    /// 实机残余结构校准档：在 Severe 基础上加入实机逐像素残余形态——
    /// 正偏斜/多峰深度误差、风险越高正漂移越大、逐帧公共噪声强度与公共偏置、缺测短时持续、
    /// 桌面边界带/内部稀有的间歇重尾失效像素（热像素）。
    SevereV2,
    /// 在 V2 基础上把工件区粗大误差改为**立体匹配视差层跳变**：
    /// 错误对应落到整数视差层 ±k·L（L≈8mm），层号/符号在图像上成片（同一纹理区整体跳到同一层），
    /// 其余帧级强度/偏置/缺测/桌面热像素沿用 V2。依据实机残余在约 ±8/16/19/30/41mm 的多峰肩部。
    SevereV3,
}

/// SevereV2 的实机结构标定常数（数据依据：`data/e1b_real_structure.json`）。
/// 工件发射为右尾更长的两片正态（split-normal，方差保持 σ_out²），k=右尺度/左尺度。
const V2_OUTLIER_SKEW_K: f64 = 1.40;
/// 风险相关的正偏置（mm）：bias_pos_mm · r^p，旧 Severe 的 ±0.8(2r−1) 对称偏置在 V2 关闭。
const V2_BIAS_POS_MM: f64 = 1.2;
const V2_BIAS_POS_POW: f64 = 2.0;
/// 逐帧公共噪声强度乘子 S_t=exp(σlog·z −σlog²/2)，均值 1；实机新视位工件逐帧 RMS 的 CV≈12.5%。
const V2_FRAME_SCALE_LOG_SD: f64 = 0.12;
/// 逐帧公共偏置 B_t（mm），与强度 latent z 的相关 ρ；实机工件逐帧平均残余 std≈1.83mm、与 RMS 相关≈0.75。
const V2_FRAME_BIAS_SD_MM: f64 = 1.8;
const V2_FRAME_BIAS_CORR: f64 = 0.75;
/// 逐帧缺测概率调制 exp(k·z_miss)；实机缺测率与 RMS 负相关约 −0.3，且自身帧间波动约20%。
/// z_miss 只与噪声强度 latent 相关 V2_MISS_Z_CORR，其余为独立缺测 latent。
const V2_FRAME_MISS_SENS: f64 = 0.20;
const V2_MISS_Z_CORR: f64 = 0.28;
/// 缺测状态持续概率：实机工件区 P(下一帧仍缺测|本帧缺测)≈0.138，进入概率≈0.080。
const V2_MISS_PERSIST: f64 = 0.14;
/// 桌面热像素：全表有效像素中约 3% 为易失效像素（边界带权重 3 倍），每帧激活概率随逐帧因子波动。
const V2_TABLE_HOT_FRACTION_TOTAL: f64 = 0.018;
const V2_TABLE_HOT_EDGE_WEIGHT: f64 = 3.0;
const V2_TABLE_HOT_Q0: f64 = 0.34;
const V2_TABLE_FRAME_LOG_SD: f64 = 0.25;
/// 热像素失效幅值：两片偏斜正态混合（85% 窄分量 σ=7.5mm，15% 宽分量 σ=23mm），k=1.5。
const V2_TABLE_HOT_K: f64 = 1.50;
const V2_TABLE_HOT_NARROW_SIGMA_MM: f64 = 7.5;
const V2_TABLE_HOT_WIDE_SIGMA_MM: f64 = 23.0;
const V2_TABLE_HOT_WIDE_WEIGHT: f64 = 0.15;

/// SevereV3：视差层间距（mm）。实机残余绝对误差次级峰约 8.1mm（新视位）/6.9mm（旧视位）。
const V3_LAYER_MM: f64 = 10.0;
/// 层号几何衰减：P(k)∝q^(k−1)，k=1..8。q 固定（不随风险连续变化），否则边缘化后 8/16mm 峰会
/// 被抹成连续宽尾；实机直方图的峰是离散的。风险只控制"是否错配"（p_out）与帧级强度。
const V3_LAYER_Q: f64 = 0.58;
const V3_LAYER_KMAX: usize = 8;
/// 粗大误差事件中走**离散视差层**的比例，其余仍用连续两片正态（亚层/亚像素视差误差）。
const V3_LAYER_W: f64 = 0.82;
/// 层跳变符号：正（更远）占比。实机新视位 r>+5 占25.9%、r<−5 占25.0%，但大误差正偏更明显。
const V3_POS_PROB: f64 = 0.55;
/// 层号每加 1，正号概率的增量：实机越大的正误差越偏正（>40mm 事件几乎全正）。
const V3_POS_PROB_PER_LAYER: f64 = 0.06;
/// 层号/符号空间场的相关长度（px）：错误匹配在同一纹理/边缘区成片。
const V3_LAYER_FIELD_PX: f64 = 9.0;
const V3_SIGN_FIELD_PX: f64 = 14.0;

/// 两片正态（split normal）采样：方差恰为 sigma²，右/左尺度比 k>1 时正偏斜、均值为正。
fn split_normal(rng: &mut Rnd, sigma: f64, k: f64) -> f64 {
    if sigma <= 0.0 {
        return 0.0;
    }
    let diff = k - 1.0;
    // E[X²]=(σl²+σr²)·(质量加权后)=sl²(k²−k+1)；减去均值² sl²(2/π)(k−1)² 得方差；令其=σ²。
    let d = k * k - k + 1.0 - (2.0 / std::f64::consts::PI) * diff * diff;
    let sl = sigma / d.sqrt();
    let sr = k * sl;
    let z = rng.normal().abs();
    if rng.unit() < k / (1.0 + k) {
        z * sr
    } else {
        -z * sl
    }
}

/// 由均匀分位 u∈(0,1) 反演几何层号 1..=6（归一化：剩余质量归最远层）。
fn v3_layer_index(u: f64, q: f64) -> f64 {
    let mut acc = 0.0;
    let mut w = 1.0 - q;
    let mut k = 1;
    while k < V3_LAYER_KMAX {
        acc += w;
        if u <= acc {
            return k as f64;
        }
        w *= q;
        k += 1;
    }
    V3_LAYER_KMAX as f64
}

/// 单位方差平滑场的值 → 近似正态 CDF（logistic 逼近，误差 < 1%）。
fn field_cdf(v: f64) -> f64 {
    1.0 / (1.0 + (-1.702 * v).exp())
}

#[derive(Clone, Debug)]
pub struct NoiseModel {
    pub mode: NoiseMode,
    /// 桌面可靠区逐像素时序 σ 的中位数（mm）
    pub sigma_med_mm: f64,
    /// 逐像素敏感度差异：σ_i=σ_med·exp(s□·z_i)
    pub sigma_log_sd: f64,
    /// 空间红噪声混合：与 common::Rnd 生成的单位方差高斯随机场
    pub a1: f64,
    pub sx1: f64,
    pub sy1: f64,
    pub a2: f64,
    pub sx2: f64,
    pub sy2: f64,
    /// 逐视位时间稳定系统面形（平滑随机场）标准差 mm 与两个方向相关长度 px
    pub sys_std_mm: f64,
    pub sys_sx_px: f64,
    pub sys_sy_px: f64,
    /// 工件区核噪声倍数（相对同像素桌面 σ）
    pub obj_core_scale: f64,
    /// 粗大误差概率 p(r)=p_min+p_span·r^p_pow
    pub p_min: f64,
    pub p_span: f64,
    pub p_pow: f64,
    /// 粗大误差标准差 σ_out(r)=out_min+out_span·r（mm）
    pub out_min_mm: f64,
    pub out_span_mm: f64,
    /// 工件区随风险变化的固定偏置幅值（mm），正负随 (2r-1)
    pub regional_bias_mm: f64,
    /// 工件区逐帧缺测概率 m(r)=miss_min+miss_span·r
    pub miss_min: f64,
    pub miss_span: f64,
    /// 桌面静态有效窗口 x∈[x_lo,x_hi]（闭区间，640 口径）；实机空场有效区约 x 65..583、有效率 78.7%
    pub table_x_lo: i32,
    pub table_x_hi: i32,
    /// 单帧**空间成片同码**概率（逐行/逐列把本像素码值改成邻居的码值）。
    /// 实机空场 640×400 上相邻像素同码率 43~56%（p50 相邻差 0 码、p90 8 码的双峰分布），
    /// 而"帧−自身时序中位"同码只有 15%、时间白 → 不是时间锁存，是深度引擎在低纹理/稳定区
    /// 输出成片常值（EXP-62 未对齐项"同码率 44% vs 7.8%"）。
    pub spatial_copy: f64,
    /// 空场稀有飞点：每帧每像素的触发概率（实机空场飞点率 0.263%，纯高斯尾几乎为 0）
    pub p_rare_fly: f64,
    /// 稀有飞点幅值 std（mm，正负对称）
    pub sigma_rare_mm: f64,
    /// 与风险/σ **解耦**的飞点概率（每帧每像素）。实机工件区 σ-飞点相关 0.748，而仿真纯按风险
    /// 发飞点会到 0.95（"σ 大 ⇔ 飞点多"绑死）；独立成分把这两者分开，同时把飞点率抬到实机的 52%。
    pub p_indep: f64,
    /// 工件场景的桌面噪声乘子：实机工件在场时桌面受阴影/反射，σ 比空场高约 20%（1.272 vs 1.058），
    /// 仿真桌面沿用空场参数会偏低。仅对 kind=1（桌面）生效，空场档（Baseline）保持 1.0。
    pub table_scale_in_obj: f64,
}

impl NoiseModel {
    pub fn for_mode(mode: NoiseMode) -> Self {
        // 空场新视位实机最小二乘拟合的双高斯混合（见模块头）
        let mut m = Self {
            mode,
            sigma_med_mm: 1.06,
            // 实机空场 σ 分布 P50/P90/P99 = 1.058/1.433/2.396 → 比值 1.35；log-sd 0.23 会给出 ~1.6
            sigma_log_sd: 0.14,
            a1: 0.8126,
            // 实机空间 ACF ρ(1)=0.94、1/e 相关长度 x6.4/y5.6px、谱 α≈3.5；
            // 原 2.9/2.6px 给出 5.3/4.7px、α≈2.2（高频偏多）
            sx1: 3.60,
            sy1: 3.20,
            a2: 0.1384,
            sx2: 12.0,
            sy2: 7.40,
            sys_std_mm: 2.1,
            // 固定面形要"低频大起伏 + 相邻极平滑"：实机空场中位图 std 4.6mm、相邻差 P50 0.05mm
            // （1 码）、P90 0.4mm。相关长度 55px 时相邻差 ~2.6 码，空间同码率会明显偏低。
            sys_sx_px: 200.0,
            sys_sy_px: 160.0,
            obj_core_scale: 1.0,
            p_min: 0.0,
            p_span: 0.0,
            p_pow: 1.0,
            out_min_mm: 0.0,
            out_span_mm: 0.0,
            regional_bias_mm: 0.0,
            miss_min: 0.0,
            miss_span: 0.0,
            table_x_lo: 68,
            table_x_hi: 571,
            spatial_copy: 1.0,
            p_rare_fly: 0.0,
            sigma_rare_mm: 6.5,
            p_indep: 0.0,
            table_scale_in_obj: 1.0,
        };
        match mode {
            NoiseMode::Clean => {
                m.sigma_med_mm = 0.0;
                m.sigma_log_sd = 0.0;
                m.sys_std_mm = 0.0;
            }
            NoiseMode::Baseline => {
                // 空场稀有飞点尾部：实机空场飞点率 0.263%（|z−中位|>5mm），高斯 1.06mm 的尾部贡献≈0
                m.p_rare_fly = 0.0075;
            }
            NoiseMode::Mild => {
                m.obj_core_scale = 1.10;
                m.p_min = 0.03;
                m.p_span = 0.10;
                m.p_pow = 1.0;
                m.out_min_mm = 5.5;
                m.out_span_mm = 4.5;
                m.regional_bias_mm = 0.25;
                m.miss_min = 0.01;
                m.miss_span = 0.06;
                m.p_indep = 0.12;
                m.table_scale_in_obj = 1.25;
                m.p_rare_fly = 0.0075;
            }
            NoiseMode::SevereV2 => {
                m.obj_core_scale = 1.25;
                m.p_min = 0.08;
                m.p_span = 0.98;
                m.p_pow = 1.10;
                m.out_min_mm = 8.0;
                m.out_span_mm = 19.0;
                m.regional_bias_mm = 0.0;
                m.miss_min = 0.025;
                m.miss_span = 0.13;
                m.p_indep = 0.12;
                m.table_scale_in_obj = 1.25;
            }
            NoiseMode::SevereV3 => {
                // 与 V2 同核噪声/缺测/帧级结构；连续亚层误差收窄（层跳变占 80%），
                // 否则 σ_min=8mm 的连续尾会把 5~8mm 填满、埋掉 ±8mm 的离散层峰。
                m.obj_core_scale = 1.25;
                // 低风险区几乎不错配（实机 σ_P10≈3.4mm），高风险区几乎必错配。
                m.p_min = 0.07;
                m.p_span = 0.99;
                m.p_pow = 1.10;
                m.out_min_mm = 4.0;
                m.out_span_mm = 11.0;
                m.regional_bias_mm = 0.0;
                m.miss_min = 0.025;
                m.miss_span = 0.13;
                m.p_indep = 0.12;
                m.table_scale_in_obj = 1.25;
            }
            NoiseMode::Severe => {
                m.obj_core_scale = 1.25;
                // 区域风险 r 先按 r←clamp(0.5+1.8(r−0.5)) 展宽，使高/低风险片区都占足够面积
                // （实机新视位工件区 σ 分布很宽：P10≈3.4 / P50≈13.6 / P90≈23.9mm）
                m.p_min = 0.08;
                m.p_span = 0.98;
                m.p_pow = 1.10;
                m.out_min_mm = 8.0;
                m.out_span_mm = 19.0;
                m.regional_bias_mm = 0.8;
                m.miss_min = 0.025;
                m.miss_span = 0.13;
                m.p_indep = 0.12;
                m.table_scale_in_obj = 1.25;
                m.p_rare_fly = 0.0075;
            }
        }
        m
    }
}

fn gauss_kernel(sigma: f64) -> Vec<f64> {
    if sigma <= 0.05 {
        return vec![1.0];
    }
    let r = (3.5 * sigma).ceil() as i32;
    let mut k = Vec::with_capacity((2 * r + 1) as usize);
    for i in -r..=r {
        k.push((-0.5 * (i as f64 / sigma).powi(2)).exp());
    }
    let s: f64 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    k
}

/// 对 (h,w) 场做可分离高斯平滑（边界按最近值延拓 clamp），返回卷积结果。
fn blur_sep(v: &[f64], w: usize, h: usize, kx: &[f64], ky: &[f64]) -> Vec<f64> {
    let rx = (kx.len() / 2) as i32;
    let ry = (ky.len() / 2) as i32;
    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        let row = &v[y * w..(y + 1) * w];
        for x in 0..w {
            let mut s = 0.0;
            for (ki, &kv) in kx.iter().enumerate() {
                let xx = (x as i32 + ki as i32 - rx).clamp(0, w as i32 - 1) as usize;
                s += kv * row[xx];
            }
            tmp[y * w + x] = s;
        }
    }
    if ry == 0 {
        return tmp;
    }
    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (ki, &kv) in ky.iter().enumerate() {
                let yy = (y as i32 + ki as i32 - ry).clamp(0, h as i32 - 1) as usize;
                s += kv * tmp[yy * w + x];
            }
            out[y * w + x] = s;
        }
    }
    out
}

/// 生成单位方差、零均值的平滑/彩色高斯随机场（长度 LW*LH），归一化用实测样本均值/标准差。
fn colored_field(rng: &mut Rnd, sx: f64, sy: f64, normalize: bool) -> Vec<f32> {
    let mut v = vec![0.0f64; LW * LH];
    for p in &mut v {
        *p = rng.normal();
    }
    let kx = gauss_kernel(sx);
    let ky = gauss_kernel(sy);
    let mut out = blur_sep(&v, LW, LH, &kx, &ky);
    if normalize {
        let mean = out.iter().sum::<f64>() / out.len() as f64;
        let var = out.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / out.len() as f64;
        let inv = 1.0 / var.sqrt().max(1e-12);
        for x in &mut out {
            *x = (*x - mean) * inv;
        }
    }
    out.into_iter().map(|x| x as f32).collect()
}

/// 一个视位的噪声引擎：固定该视位的风险纹理、逐像素敏感度、固定系统面形；每调 `next_depth` 出一帧原始码。
pub struct NoiseEngine {
    pub model: NoiseModel,
    pub kind: Vec<u8>,
    pub true_z: Vec<f32>,
    /// 逐像素基线时序 σ（mm，已乘逐像素敏感度与档位）
    sigma: Vec<f32>,
    sys: Vec<f32>,
    /// 工件区区域风险 r∈[0,1]（仅 kind=2 填）
    risk: Vec<f32>,
    /// SevereV2：桌面热像素易失效标记（仅 kind=1 有效区填）
    hot: Vec<u8>,
    /// SevereV2：工件区缺测二状态的上一帧状态（短时持续）
    miss_state: Vec<bool>,
    pub rng: Rnd,
    pub frames_done: usize,
    white_w: f64,
}

impl NoiseEngine {
    pub fn new(model: NoiseModel, render: &Render, seed: u64) -> Self {
        let mut rng = Rnd::new(seed);
        // 逐像素噪声敏感度不是独立白乘性：实际相机各区域的 σ 水平成片起伏（实机热图可见）。
        // 用平滑单位方差场（相关长度 4px）做对数正态调制；独立逐像素调制会额外压低相邻相关。
        let sens = colored_field(&mut rng, 4.0, 4.0, true);
        let mut sigma = vec![0.0f32; LW * LH];
        for (i, s) in sigma.iter_mut().enumerate() {
            let z = sens[i] as f64;
            let mut base = model.sigma_med_mm * (model.sigma_log_sd * z).exp();
            // 工件场景的桌面受阴影/反射，σ 比空场高约 20%；空场档 table_scale_in_obj=1.0 不受影响
            if render.kind[i] == 1 {
                base *= model.table_scale_in_obj;
            }
            *s = base as f32;
        }
        let sys = if model.sys_std_mm > 0.0 {
            colored_field(&mut rng, model.sys_sx_px, model.sys_sy_px, true)
                .into_iter()
                .map(|x| x * model.sys_std_mm as f32)
                .collect()
        } else {
            vec![0.0f32; LW * LH]
        };
        // 区域风险：在 16px 控制网格上独立均匀，双线性插值成空间成片的风险场；
        // 各视位独立种子 → 高光/无纹理区随视角迁移；固定于该视位所有帧。
        let mut risk = vec![0.0f32; LW * LH];
        if matches!(
            model.mode,
            NoiseMode::Mild | NoiseMode::Severe | NoiseMode::SevereV2 | NoiseMode::SevereV3
        ) {
            let cw = LW / 16 + 2;
            let ch = LH / 16 + 2;
            let mut ctrl = vec![0.0f64; cw * ch];
            for c in &mut ctrl {
                *c = rng.unit();
            }
            for y in 0..LH {
                let gy = y as f64 / 16.0;
                let iy = gy.floor() as usize;
                let fy = gy - iy as f64;
                for x in 0..LW {
                    if render.kind[y * LW + x] != 2 {
                        continue;
                    }
                    let gx = x as f64 / 16.0;
                    let ix = gx.floor() as usize;
                    let fx = gx - ix as f64;
                    let v00 = ctrl[iy * cw + ix];
                    let v10 = ctrl[iy * cw + ix + 1];
                    let v01 = ctrl[(iy + 1) * cw + ix];
                    let v11 = ctrl[(iy + 1) * cw + ix + 1];
                    let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy;
                    // 双线性插值会把均匀控制值向 0.5 集中；按倍率展宽恢复两端的占比
                    let w = if matches!(
                        model.mode,
                        NoiseMode::Severe | NoiseMode::SevereV2 | NoiseMode::SevereV3
                    ) {
                        1.8
                    } else {
                        1.0
                    };
                    let ve = 0.5 + w * (v - 0.5);
                    risk[y * LW + x] = ve.clamp(0.0, 1.0) as f32;
                }
            }
        }
        // SevereV2：桌面热像素份额。目标全表有效像素中约 3% 易失效；边界带权重 3。
        // 边界带估计占有效窗口约 25%：平均权重 0.25×3+0.75×1=1.5，故基础选择概率=0.03/1.5=0.02。
        let mut hot = vec![0u8; LW * LH];
        if matches!(model.mode, NoiseMode::SevereV2 | NoiseMode::SevereV3) {
            let band = 30i32;
            for y in 0..LH {
                for x in 0..LW {
                    let idx = y * LW + x;
                    if render.kind[idx] != 1 {
                        continue;
                    }
                    if (x as i32) < model.table_x_lo || (x as i32) > model.table_x_hi {
                        continue;
                    }
                    let edge = (x as i32) < model.table_x_lo + band
                        || (x as i32) > model.table_x_hi - band
                        || (y as i32) < band
                        || (y as i32) > LH as i32 - 1 - band;
                    let p_sus = V2_TABLE_HOT_FRACTION_TOTAL / 1.5 * if edge { V2_TABLE_HOT_EDGE_WEIGHT } else { 1.0 };
                    if rng.unit() < p_sus {
                        hot[idx] = 1;
                    }
                }
            }
        }
        Self {
            white_w: (1.0 - model.a1 - model.a2).max(0.0),
            model,
            kind: render.kind.clone(),
            true_z: render.z.clone(),
            sigma,
            sys,
            risk,
            hot,
            miss_state: vec![false; LW * LH],
            rng,
            frames_done: 0,
        }
    }

    pub fn risk_of(&self, idx: usize) -> f32 {
        self.risk[idx]
    }

    /// 生成下一帧 640×400 原始深度码（0=无效，0.1mm 单位）；内部按实机口径量化。
    pub fn next_depth(&mut self) -> Vec<u16> {
        let m = &self.model;
        if m.mode == NoiseMode::Clean {
            let mut out = vec![0u16; LW * LH];
            for i in 0..LW * LH {
                let x = i % LW;
                let keep = match self.kind[i] {
                    2 => true,
                    1 => x as i32 >= m.table_x_lo && x as i32 <= m.table_x_hi,
                    _ => false,
                };
                if keep {
                    // 加 1 LSB（0.1mm）确定性偏置：生产链用 h==0 表示"无高度"，理想桌面若恰为 0.0mm 会被哨兵过滤；
                    // 这是量化器的最小非零码，不是随机噪声，绝对精度里体现为约 −0.1mm 的系统偏置。
                    out[i] = (((self.true_z[i] as f64) * 10.0).round() + 1.0).clamp(1.0, 65534.0) as u16;
                }
            }
            self.frames_done += 1;
            return out;
        }
        // 颜色化分量每帧独立重抽（时间白）；空间核拟合实机
        let mut g1 = colored_field(&mut self.rng, m.sx1, m.sy1, true);
        let g2 = colored_field(&mut self.rng, m.sx2, m.sy2, true);
        let mut iid = vec![0.0f32; LW * LH];
        for v in &mut iid {
            *v = self.rng.normal() as f32;
        }
        let w1 = m.a1.sqrt() as f32;
        let w2 = m.a2.sqrt() as f32;
        let w0 = self.white_w.sqrt() as f32;
        let is_v2 = matches!(m.mode, NoiseMode::SevereV2 | NoiseMode::SevereV3);
        let is_v3 = m.mode == NoiseMode::SevereV3;
        // V3：视差层号与符号各自一张平滑场（相关长度 9/14px），同一片纹理区整体跳到同一层。
        // 每帧独立重抽：实机逐像素残余时间近白，层号不应跨帧锁定。
        let (layer_k, layer_sign) = if is_v3 {
            (
                colored_field(&mut self.rng, V3_LAYER_FIELD_PX, V3_LAYER_FIELD_PX, true),
                colored_field(&mut self.rng, V3_SIGN_FIELD_PX, V3_SIGN_FIELD_PX, true),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        // 逐帧公共 latent（帧间近似独立；实机新视位工件逐帧 RMS/平均残余 AC1≈−0.13/−0.05）。
        let (frame_scale, frame_bias, table_q_mult, z_miss) = if is_v2 {
            let zs = self.rng.normal(); // 工件区公共强度/偏置共享 latent
            let s = (V2_FRAME_SCALE_LOG_SD * zs - 0.5 * V2_FRAME_SCALE_LOG_SD * V2_FRAME_SCALE_LOG_SD).exp();
            let rho = V2_FRAME_BIAS_CORR;
            let zb = rho * zs + (1.0 - rho * rho).sqrt() * self.rng.normal();
            // 缺测 latent 只弱耦合计噪强度；自身大幅波动独立，匹配“有效率帧间std大但与RMS相关仅−0.3”
            let rho_m = V2_MISS_Z_CORR;
            let zmiss = rho_m * zs + (1.0 - rho_m * rho_m).sqrt() * self.rng.normal();
            let zt = self.rng.normal();
            let qm = (V2_TABLE_FRAME_LOG_SD * zt).exp();
            (s, V2_FRAME_BIAS_SD_MM * zb, qm, zmiss)
        } else {
            (1.0, 0.0, 1.0, 0.0)
        };
        let mut out = vec![0u16; LW * LH];
        for i in 0..LW * LH {
            let x = i % LW;
            let k = self.kind[i];
            let base = &mut g1[i];
            *base = *base * w1 + g2[i] * w2 + iid[i] * w0;
            if k == 0 {
                continue;
            }
            let core = self.sigma[i] as f64 * (*base as f64);
            let mut e = core + self.sys[i] as f64;
            let mut valid = true;
            if k == 1 {
                valid = x as i32 >= m.table_x_lo && x as i32 <= m.table_x_hi;
                if valid && is_v2 && self.hot[i] != 0 {
                    // 桌面热像素间歇失效：失效激活概率随逐帧公共因子波动；幅值两片偏斜正态混合。
                    let q = (V2_TABLE_HOT_Q0 * table_q_mult).min(1.0);
                    if self.rng.unit() < q {
                        let comp = if self.rng.unit() < V2_TABLE_HOT_WIDE_WEIGHT {
                            V2_TABLE_HOT_WIDE_SIGMA_MM
                        } else {
                            V2_TABLE_HOT_NARROW_SIGMA_MM
                        };
                        e += split_normal(&mut self.rng, comp, V2_TABLE_HOT_K);
                    }
                }
            } else {
                let r = self.risk[i] as f64;
                if is_v2 {
                    // 实机结构校准：缺测短时持续二状态 + 正偏斜重尾发射 + 风险正偏置 + 逐帧公共强度/偏置。
                    let m_eff = ((m.miss_min + m.miss_span * r)
                        * (V2_FRAME_MISS_SENS * z_miss - 0.5 * V2_FRAME_MISS_SENS * V2_FRAME_MISS_SENS).exp())
                    .clamp(0.0, 0.95);
                    let prev_miss = self.miss_state[i];
                    let p_miss = if prev_miss {
                        V2_MISS_PERSIST
                    } else {
                        (m_eff * (1.0 - V2_MISS_PERSIST) / (1.0 - m_eff).max(1e-6)).min(0.95)
                    };
                    let miss = self.rng.unit() < p_miss;
                    self.miss_state[i] = miss;
                    if miss {
                        valid = false;
                    } else {
                        let mut obj = core * m.obj_core_scale
                            + V2_BIAS_POS_MM * r.powf(V2_BIAS_POS_POW);
                        // V3 的层跳变是离散几何错配，不随帧级强度乘子缩放（那是相机信噪比起伏）；
                        // 连续亚层误差仍按 V2 处理。
                        let mut layer_shift = 0.0f64;
                        let p_out = (m.p_min + m.p_span * r.powf(m.p_pow) + m.p_indep * (1.0 - r) * self.rng.unit()).min(1.0);
                        if self.rng.unit() < p_out {
                            if is_v3 && self.rng.unit() < V3_LAYER_W {
                                let u = field_cdf(layer_k[i] as f64);
                                let q = V3_LAYER_Q;
                                let k = v3_layer_index(u, q);
                                let pos_prob =
                                    (V3_POS_PROB + V3_POS_PROB_PER_LAYER * (k - 1.0)).min(0.92);
                                let sign = if field_cdf(layer_sign[i] as f64) < pos_prob {
                                    1.0
                                } else {
                                    -1.0
                                };
                                layer_shift = sign * V3_LAYER_MM * k;
                            } else {
                                let s_out = m.out_min_mm + m.out_span_mm * r;
                                obj += split_normal(&mut self.rng, s_out, V2_OUTLIER_SKEW_K);
                            }
                        }
                        e = frame_scale * obj + layer_shift + self.sys[i] as f64 + frame_bias;
                    }
                } else if m.mode != NoiseMode::Baseline {
                    let p_miss = m.miss_min + m.miss_span * r;
                    if self.rng.unit() < p_miss {
                        valid = false;
                    }
                    e = e * m.obj_core_scale + m.regional_bias_mm * (2.0 * r - 1.0);
                    let p_out = (m.p_min + m.p_span * r.powf(m.p_pow) + m.p_indep * (1.0 - r) * self.rng.unit()).min(1.0);
                    if self.rng.unit() < p_out {
                        let s_out = m.out_min_mm + m.out_span_mm * r;
                        e += self.rng.noise(s_out);
                    }
                }
            }
            if !valid {
                continue;
            }
            // 空场稀有飞点尾部（实机飞点率 0.263%，高斯尾≈0）；只在更新帧加，
            // 否则飞点会被"不更新"帧反复复制成持续坏点。
            if k == 1 && m.p_rare_fly > 0.0 && self.rng.unit() < m.p_rare_fly {
                e += self.rng.noise(m.sigma_rare_mm);
            }
            let z = self.true_z[i] as f64 + e;
            let code = (z * 10.0).round().clamp(1.0, 65534.0) as u16;
            out[i] = code;
            // 空间成片同码：2×2 块内取左上角（实机相邻同码 43~56% 的来源，x/y 对称）。
            // 放在"逐帧独立噪声"之后做，不改每个像素的时间统计（σ/lag1 保持）。
            if m.spatial_copy > 0.0 {
                let (px, py) = (i % LW, i / LW);
                if px % 2 == 1 && out[i - 1] != 0 && self.rng.unit() < m.spatial_copy {
                    out[i] = out[i - 1];
                }
                if py % 2 == 1 && out[i - LW] != 0 && self.rng.unit() < m.spatial_copy {
                    out[i] = out[i - LW];
                }
            }
        }
        self.frames_done += 1;
        out
    }
}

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
        let mut eng = NoiseEngine::new(model, &render, 0x5233_0000 + idx as u64 * 7919 + 17);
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

// silence dead-code warnings for helper only used by fusion
#[allow(dead_code)]
pub fn _keep(cfg: &config::AppConfig, pose: &Pose, frames: &[Vec<u16>]) -> Result<surface_scan::DepthScan> {
    run_prod(cfg, pose, frames, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
}

/// 把生产 `depth_cloud_from_frames` 的滤波后深度与质量图导出为原始 float32 文件，
/// 供 Python 排版成对比图（真值 / 单帧原始 / 生产滤波后 / σ̂ 图等）。
pub fn r33depthimg(out: &Path) -> Result<()> {
    let cfg_arc = config::config();
    let cfg = (*cfg_arc).clone();
    let intr = Intr640::from_cfg(&cfg)?;
    std::fs::create_dir_all(out)?;
    let diag = out.join("diag");
    std::fs::create_dir_all(&diag)?;
    // 与 r33fusion 的 S4 正面视位同一随机流（si=4, vi=0）
    let pose = pose_of(ViewSpec::new(0.0, 0.0));
    let render = render_saddle(&pose, &intr);
    let seed = 0x5233_3300u64 ^ (5u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 * 7919);
    let mut eng = NoiseEngine::new(NoiseModel::for_mode(NoiseMode::SevereV3), &render, seed);
    let frames: Vec<Vec<u16>> = (0..15).map(|_| eng.next_depth()).collect();
    let mut cfg2 = cfg.clone();
    cfg2.paths.vision_calib_dir = diag.to_string_lossy().to_string();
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
