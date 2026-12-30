//! 深度噪声引擎（`sim_lab` 唯一实现）。
//!
//! 这份代码从 `examples/sim_lab/depth_noise.rs` **平移**而来，不是重写——
//! 下沉的判据是"零漂移"，重写没有意义（`EXP-79` 的五个统计量全靠这些常数撑着）。
//!
//! # 迁移口径（M1，已实测选定）
//!
//! `EXP-79` 的全部目标值（同码率 0.44、1/e 相关长度 6.41/5.62 px、σ 分位）都是
//! **1280×800 档 → 640×400 潜分辨率**标定的，对应「D2C 硬件 + 640×480 请求、2×2 硬复制」。
//! 生产档 `R33-08` 之后是 **848×530 原生输出、无 2×2 复制**。
//!
//! 两条候选路线的实测（`previewbench`，空场 30 帧）：
//!
//! | 路线 | 同码 x/y | 相关长度 x/y px | ms/帧 |
//! | --- | --- | --- | ---: |
//! | M0 640 基准（2×2 复制） | 0.541/0.538 | 6.42/5.64 | 35.4 |
//! | **M1 640 生成 → 上采样（选定）** | **0.372/0.366** | 9.13/8.06 | **37.7** |
//! | M2 848 直接生成、参数 ×1.325 | **0.109/0.107** | 8.09/6.97 | 73.8 |
//!
//! 判据二是相邻同码率比（实机 848/640 = 0.905）：M1 0.688、**M2 0.201（失败）**。
//! 原因：实机 848 档近四成同值率是**重采样结构**，不是噪声性质；在高分辨率直接生成
//! 独立噪声造不出这种结构。上采样天然复现它，而且快一倍。
//!
//! **所以生产路径是**：[`NoiseEngine::new`]（640×400 生成）→ [`bilinear_upsample`] 到 848×530。
//! [`NoiseEngine::new_at`] 只用于做 A/B 实验，**不要**拿它直接出 848 档批次。
//!
//! M1 的两个已知副作用（必须记下，不许当"与实机一致"）：
//! 1. σ P99 降 13%（插值把飞点、缺测这些大误差像素平均掉了）；
//! 2. 同码率仍低 24%（仿真 1.325 倍上采样，实机 1.5 倍）。
//!
//! # 848 档实机统计至今未标定
//!
//! `EXP-79` 的目标值属于旧档。所以本引擎只能保证「物理尺度换算正确 + 重复结构对得上」，
//! **不等于「与 848 档实机一致」**。要声称一致，必须先在 848×530 档重采空场与工件、
//! 用 `e1_real_noise.py` 同口径重标。

use crate::sim_lab::field::{LH, LW};
use crate::sim_lab::rng::Rnd;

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
    /// 在 V3 的帧级噪声之外，叠加局部高反光造成的成片失效与光斑边缘的零星错误匹配。
    /// 失效区中心留在工件内，边界可跨到桌面；孔内不符合凹面形状的深度无效。
    Glare,
}

/// SevereV2 的实机结构标定常数（数据依据：`data/e1b_real_structure.json`）。
/// 工件发射为右尾更长的两片正态（split-normal，方差保持 σ_out²），k=右尺度/左尺度。
pub const V2_OUTLIER_SKEW_K: f64 = 1.40;
/// 风险相关的正偏置（mm）：bias_pos_mm · r^p，旧 Severe 的 ±0.8(2r−1) 对称偏置在 V2 关闭。
pub const V2_BIAS_POS_MM: f64 = 1.2;
pub const V2_BIAS_POS_POW: f64 = 2.0;
/// 逐帧公共噪声强度乘子 S_t=exp(σlog·z −σlog²/2)，均值 1；实机新视位工件逐帧 RMS 的 CV≈12.5%。
pub const V2_FRAME_SCALE_LOG_SD: f64 = 0.12;
/// 逐帧公共偏置 B_t（mm），与强度 latent z 的相关 ρ；实机工件逐帧平均残余 std≈1.83mm、与 RMS 相关≈0.75。
pub const V2_FRAME_BIAS_SD_MM: f64 = 1.8;
pub const V2_FRAME_BIAS_CORR: f64 = 0.75;
/// 逐帧缺测概率调制 exp(k·z_miss)；实机缺测率与 RMS 负相关约 −0.3，且自身帧间波动约20%。
/// z_miss 只与噪声强度 latent 相关 V2_MISS_Z_CORR，其余为独立缺测 latent。
pub const V2_FRAME_MISS_SENS: f64 = 0.20;
pub const V2_MISS_Z_CORR: f64 = 0.28;
/// 缺测状态持续概率：实机工件区 P(下一帧仍缺测|本帧缺测)≈0.138，进入概率≈0.080。
pub const V2_MISS_PERSIST: f64 = 0.14;
/// 桌面热像素：全表有效像素中约 3% 为易失效像素（边界带权重 3 倍），每帧激活概率随逐帧因子波动。
pub const V2_TABLE_HOT_FRACTION_TOTAL: f64 = 0.018;
pub const V2_TABLE_HOT_EDGE_WEIGHT: f64 = 3.0;
pub const V2_TABLE_HOT_Q0: f64 = 0.34;
pub const V2_TABLE_FRAME_LOG_SD: f64 = 0.25;
/// 热像素失效幅值：两片偏斜正态混合（85% 窄分量 σ=7.5mm，15% 宽分量 σ=23mm），k=1.5。
pub const V2_TABLE_HOT_K: f64 = 1.50;
pub const V2_TABLE_HOT_NARROW_SIGMA_MM: f64 = 7.5;
pub const V2_TABLE_HOT_WIDE_SIGMA_MM: f64 = 23.0;
pub const V2_TABLE_HOT_WIDE_WEIGHT: f64 = 0.15;

/// SevereV3：视差层间距（mm）。实机残余绝对误差次级峰约 8.1mm（新视位）/6.9mm（旧视位）。
pub const V3_LAYER_MM: f64 = 10.0;
/// 层号几何衰减：P(k)∝q^(k−1)，k=1..8。q 固定（不随风险连续变化），否则边缘化后 8/16mm 峰会
/// 被抹成连续宽尾；实机直方图的峰是离散的。风险只控制"是否错配"（p_out）与帧级强度。
pub const V3_LAYER_Q: f64 = 0.58;
pub const V3_LAYER_KMAX: usize = 8;
/// 粗大误差事件中走**离散视差层**的比例，其余仍用连续两片正态（亚层/亚像素视差误差）。
pub const V3_LAYER_W: f64 = 0.82;
/// 层跳变符号：正（更远）占比。实机新视位 r>+5 占25.9%、r<−5 占25.0%，但大误差正偏更明显。
pub const V3_POS_PROB: f64 = 0.55;
/// 层号每加 1，正号概率的增量：实机越大的正误差越偏正（>40mm 事件几乎全正）。
pub const V3_POS_PROB_PER_LAYER: f64 = 0.06;
/// 层号/符号空间场的相关长度（px）：错误匹配在同一纹理/边缘区成片。
pub const V3_LAYER_FIELD_PX: f64 = 9.0;
pub const V3_SIGN_FIELD_PX: f64 = 14.0;

/// 高反光斑的等效半径占相机短边半视场的比例，按像素尺度换算为水平/垂直半轴。
const GLARE_HALF_AXIS_FRAC: f32 = 0.13;
const GLARE_ANGLE_VARIATION: f32 = 0.65;
const GLARE_EDGE_FRACTION: f32 = 0.10;
const GLARE_INVALID_CORE: f32 = 0.68;
/// 光斑内部缺测更易连续发生；攻丝状孔以独立的帧内随机失效带为主。
const GLARE_MISS_PERSIST: f64 = 0.86;
const GLARE_HALO_CORRUPTION: f64 = 0.48;
const GLARE_HALO_LAYER_MM: f64 = 10.0;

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

fn cross2(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn convex_hull(kind: &[u8], z: &[f32], w: usize) -> Vec<(f32, f32)> {
    let mut pts: Vec<(f32, f32)> = (0..kind.len())
        .filter(|&i| kind[i] == 2 && z[i].is_finite())
        .map(|i| ((i % w) as f32, (i / w) as f32))
        .collect();
    if pts.len() < 3 {
        return Vec::new();
    }
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for &p in &pts {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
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
            NoiseMode::Glare => {
                m = Self::for_mode(NoiseMode::SevereV3);
                m.mode = mode;
                m.table_scale_in_obj = 1.0;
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
/// 归一化彩色化随机场（单位方差），分辨率由调用方给。
///
/// **为什么要参数化**：成本是 `O(W·H·σ)`（可分离卷积，核半径 `3.5σ`），不是 `O(W·H)`。
/// 换分辨率时若核尺寸也跟着缩放（噪声像素尺度迁移的正确做法），成本会**超线性**增长。
/// 实测需要这个入口，否则只能按像素数外推，会把 848×530 估低约 1/3。
pub fn colored_field_wh(
    rng: &mut Rnd,
    w: usize,
    h: usize,
    sx: f64,
    sy: f64,
    normalize: bool,
) -> Vec<f32> {
    let mut v = vec![0.0f64; w * h];
    for p in &mut v {
        *p = rng.normal();
    }
    let kx = gauss_kernel(sx);
    let ky = gauss_kernel(sy);
    let mut out = blur_sep(&v, w, h, &kx, &ky);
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
    /// 帧分辨率（默认 `LW × LH`；参数化后可为 848×530）
    w: usize,
    h: usize,
    /// 像素尺度：目标分辨率相对 640 口径的比例。**所有以 px 计的参数都乘它**。
    px_scale: f64,
    /// 桌面有效区（已按 `px_scale` 缩放）
    tab_lo: i32,
    tab_hi: i32,
    /// 逐像素基线时序 σ（mm，已乘逐像素敏感度与档位）
    sigma: Vec<f32>,
    sys: Vec<f32>,
    /// 工件区区域风险 r∈[0,1]（仅 kind=2 填）
    risk: Vec<f32>,
    /// SevereV2：桌面热像素易失效标记（仅 kind=1 有效区填）
    hot: Vec<u8>,
    /// SevereV2：工件区缺测二状态的上一帧状态（短时持续）
    miss_state: Vec<bool>,
    /// 高反光斑中心相对于工件凸包内部的位置；光斑及稀疏边缘始终属于当前视位。
    glare: Option<(f32, f32, f32, f32)>,
    pub rng: Rnd,
    pub frames_done: usize,
    white_w: f64,
}

impl NoiseEngine {
    /// 640×400 分析口径（与 `EXP-79` 的标定口径一致，**默认路径，行为不变**）。
    ///
    /// **这是生产路径的第一步**：先按 640×400 生成，再 [`bilinear_upsample`] 到 848×530（M1）。
    pub fn new(model: NoiseModel, z: &[f32], kind: &[u8], seed: u64) -> Self {
        Self::new_at(model, z, kind, seed, LW, LH, 1.0)
    }

    /// 自定义分辨率 + 像素尺度。**只用于做 A/B 实验，不要拿它直接出 848 档批次**（见模块文档）。
    ///
    /// **`px_scale` 是什么**：目标分辨率相对 640×400 的比例（848×530 → 1.325）。
    /// 凡是"以像素计"的参数都要乘它——相关长度（4 / 3.6 / 3.2 / 12 / 7.4 / 9 / 14 px）、
    /// 16 px 风险控制网格、30 px 边界带、`table_x_lo/hi`。
    /// **凡是"以 mm 计"的幅度参数（σ、飞点幅值、偏置）都不乘**——那是物理量，与采样密度无关。
    ///
    /// **为什么必须分开**：混在一起会把噪声的空间相关性搞错。
    /// 像素变多但相关长度不变 px ⇒ 物理上更"白"，相邻同码率与 1/e 相关长度都会偏离实机。
    ///
    /// 传切片而不是 `Render` 结构：引擎只需要 `z` 与 `kind`，不该被 `examples` 的类型绑住。
    pub fn new_at(
        model: NoiseModel,
        z: &[f32],
        kind: &[u8],
        seed: u64,
        w: usize,
        h: usize,
        px_scale: f64,
    ) -> Self {
        assert_eq!(kind.len(), w * h, "kind 尺寸与 w×h 不符");
        assert_eq!(z.len(), w * h, "z 尺寸与 w×h 不符");
        let ps = px_scale.max(1e-6);
        // 网格与边界带的像素尺度跟着缩放；幅度参数（σ 等）不动
        let grid = ((16.0 * ps).round() as usize).max(1);
        let band = (30.0 * ps).round() as i32;
        let tab_lo = (model.table_x_lo as f64 * ps).round() as i32;
        let tab_hi = (model.table_x_hi as f64 * ps).round() as i32;
        let mut rng = Rnd::new(seed);
        // 逐像素噪声敏感度不是独立白乘性：实际相机各区域的 σ 水平成片起伏（实机热图可见）。
        // 用平滑单位方差场（相关长度 4px）做对数正态调制；独立逐像素调制会额外压低相邻相关。
        let sens = colored_field_wh(&mut rng, w, h, 4.0 * ps, 4.0 * ps, true);
        let mut sigma = vec![0.0f32; w * h];
        for (i, s) in sigma.iter_mut().enumerate() {
            let z = sens[i] as f64;
            let mut base = model.sigma_med_mm * (model.sigma_log_sd * z).exp();
            // 工件场景的桌面受阴影/反射，σ 比空场高约 20%；空场档 table_scale_in_obj=1.0 不受影响
        if kind[i] == 1 {
                base *= model.table_scale_in_obj;
            }
            *s = base as f32;
        }
        let sys = if model.sys_std_mm > 0.0 {
            colored_field_wh(&mut rng, w, h, model.sys_sx_px * ps, model.sys_sy_px * ps, true)
                .into_iter()
                .map(|x| x * model.sys_std_mm as f32)
                .collect()
        } else {
            vec![0.0f32; w * h]
        };
        // 区域风险：在 16px 控制网格上独立均匀，双线性插值成空间成片的风险场；
        // 各视位独立种子 → 高光/无纹理区随视角迁移；固定于该视位所有帧。
        let mut glare = None;
        if model.mode == NoiseMode::Glare && w > 1 && h > 1 && kind.contains(&2) {
            let (mut xmin, mut xmax, mut ymin, mut ymax) = (w, 0, h, 0);
            for y in 0..h {
                for x in 0..w {
                    if kind[y * w + x] == 2 {
                        xmin = xmin.min(x);
                        ymin = ymin.min(y);
                        xmax = xmax.max(x);
                        ymax = ymax.max(y);
                    }
                }
            }
            // 用凸包作为候选位置的范围。凹面内孔不显示深度，避免在孔内留孤立亮点。
            let hull = convex_hull(kind, z, w);
            if !hull.is_empty() {
                let gx = xmin as f32 + rng.unit() as f32 * (xmax - xmin) as f32;
                let gy = ymin as f32 + rng.unit() as f32 * (ymax - ymin) as f32;
                let scale = w.min(h) as f32 * 0.5;
                let (mut best, mut best_dist) = ((gx, gy), f32::INFINITY);
                for &(hx, hy) in &hull {
                    let d = (hx - gx).powi(2) + (hy - gy).powi(2);
                    if d < best_dist {
                        best = (hx, hy);
                        best_dist = d;
                    }
                }
                let axis = scale * GLARE_HALF_AXIS_FRAC;
                let angle = rng.unit() as f32 * std::f32::consts::PI;
                let aspect = 1.0 + GLARE_ANGLE_VARIATION * rng.unit() as f32;
                glare = Some((best.0 as f32, best.1 as f32, angle, axis * aspect));
            }
        }
        let mut risk = vec![0.0f32; w * h];
        if matches!(
            model.mode,
            NoiseMode::Mild | NoiseMode::Severe | NoiseMode::SevereV2 | NoiseMode::SevereV3 | NoiseMode::Glare
        ) {
            let cw = w / grid + 2;
            let ch = h / grid + 2;
            let mut ctrl = vec![0.0f64; cw * ch];
            for c in &mut ctrl {
                *c = rng.unit();
            }
            for y in 0..h {
                let gy = y as f64 / grid as f64;
                let iy = gy.floor() as usize;
                let fy = gy - iy as f64;
                for x in 0..w {
                if kind[y * w + x] != 2 {
                        continue;
                    }
                    let gx = x as f64 / grid as f64;
                    let ix = gx.floor() as usize;
                    let fx = gx - ix as f64;
                    let v00 = ctrl[iy * cw + ix];
                    let v10 = ctrl[iy * cw + ix + 1];
                    let v01 = ctrl[(iy + 1) * cw + ix];
                    let v11 = ctrl[(iy + 1) * cw + ix + 1];
                    let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy;
                    // 双线性插值会把均匀控制值向 0.5 集中；按倍率展宽恢复两端的占比
                    let widen = if matches!(
                        model.mode,
                        NoiseMode::Severe | NoiseMode::SevereV2 | NoiseMode::SevereV3 | NoiseMode::Glare
                    ) {
                        1.8
                    } else {
                        1.0
                    };
                    let ve = 0.5 + widen * (v - 0.5);
                    risk[y * w + x] = ve.clamp(0.0, 1.0) as f32;
                }
            }
        }
        // SevereV2：桌面热像素份额。目标全表有效像素中约 3% 易失效；边界带权重 3。
        // 边界带估计占有效窗口约 25%：平均权重 0.25×3+0.75×1=1.5，故基础选择概率=0.03/1.5=0.02。
        let mut hot = vec![0u8; w * h];
        if matches!(model.mode, NoiseMode::SevereV2 | NoiseMode::SevereV3 | NoiseMode::Glare) {
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
            if kind[idx] != 1 {
                        continue;
                    }
                    if (x as i32) < tab_lo || (x as i32) > tab_hi {
                        continue;
                    }
                    let edge = (x as i32) < tab_lo + band
                        || (x as i32) > tab_hi - band
                        || (y as i32) < band
                        || (y as i32) > h as i32 - 1 - band;
                    let p_sus = V2_TABLE_HOT_FRACTION_TOTAL / 1.5 * if edge { V2_TABLE_HOT_EDGE_WEIGHT } else { 1.0 };
                    if rng.unit() < p_sus {
                        hot[idx] = 1;
                    }
                }
            }
        }
        Self {
            w,
            h,
            px_scale: ps,
            tab_lo,
            tab_hi,
            white_w: (1.0 - model.a1 - model.a2).max(0.0),
            model,
            kind: kind.to_vec(),
            true_z: z.to_vec(),
            sigma,
            sys,
            risk,
            hot,
            glare,
            miss_state: vec![false; w * h],
            rng,
            frames_done: 0,
        }
    }

    /// 生成下一帧 640×400 原始深度码（0=无效，0.1mm 单位）；内部按实机口径量化。
    pub fn next_depth(&mut self) -> Vec<u16> {
        let (w, h, ps) = (self.w, self.h, self.px_scale);
        let m = &self.model;
        if m.mode == NoiseMode::Clean {
            let mut out = vec![0u16; w * h];
            for i in 0..w * h {
                let x = i % w;
                let keep = match self.kind[i] {
                    2 => true,
                    1 => x as i32 >= self.tab_lo && x as i32 <= self.tab_hi,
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
        let mut g1 = colored_field_wh(&mut self.rng, w, h, m.sx1 * ps, m.sy1 * ps, true);
        let g2 = colored_field_wh(&mut self.rng, w, h, m.sx2 * ps, m.sy2 * ps, true);
        let mut iid = vec![0.0f32; w * h];
        for v in &mut iid {
            *v = self.rng.normal() as f32;
        }
        let w1 = m.a1.sqrt() as f32;
        let w2 = m.a2.sqrt() as f32;
        let w0 = self.white_w.sqrt() as f32;
        let glare_shape = if m.mode == NoiseMode::Glare && self.glare.is_some() {
            // 每帧只抖动光斑尺度/宽高比；中心固定在视位表面，避免逐像素白噪声冒充高光。
            let jitter = (0.94 + 0.12 * self.rng.unit()) as f32;
            let aspect = (0.93 + 0.14 * self.rng.unit()) as f32;
            Some((jitter, aspect))
        } else {
            None
        };
        let is_v2 = matches!(m.mode, NoiseMode::SevereV2 | NoiseMode::SevereV3 | NoiseMode::Glare);
        let is_v3 = matches!(m.mode, NoiseMode::SevereV3 | NoiseMode::Glare);
        // V3：视差层号与符号各自一张平滑场（相关长度 9/14px），同一片纹理区整体跳到同一层。
        // 每帧独立重抽：实机逐像素残余时间近白，层号不应跨帧锁定。
        let (layer_k, layer_sign) = if is_v3 {
            (
                colored_field_wh(&mut self.rng, w, h, V3_LAYER_FIELD_PX * ps, V3_LAYER_FIELD_PX * ps, true),
                colored_field_wh(&mut self.rng, w, h, V3_SIGN_FIELD_PX * ps, V3_SIGN_FIELD_PX * ps, true),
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
        let mut out = vec![0u16; w * h];
        for i in 0..w * h {
            let x = i % w;
            let k = self.kind[i];
            if k == 0 {
                continue;
            }
            let mut glare_core = false;
            let mut glare_halo = false;
            if let (Some((cx, cy, theta, axis)), Some((jitter, aspect))) = (self.glare, glare_shape) {
                let dx = x as f32 - cx;
                let dy = (i / w) as f32 - cy;
                let (sin, cos) = theta.sin_cos();
                let u = (cos * dx + sin * dy) / (axis * jitter * aspect);
                let v = (-sin * dx + cos * dy) / (axis * jitter / aspect);
                let rho = (u * u + v * v).sqrt();
                // 核内按独立小概率补孔；核外不允许形成均匀的圆形硬边。
                let radial_edge = GLARE_INVALID_CORE
                    + (1.0 - GLARE_INVALID_CORE) * (self.rng.unit() as f32).sqrt().max(0.48);
                let theta_edge = rho * (0.22 * self.rng.normal() as f32).exp();
                glare_core = theta_edge <= radial_edge;
                let d_outer = 1.0 + GLARE_EDGE_FRACTION * self.rng.unit() as f32;
                glare_halo = !glare_core && theta_edge <= d_outer;
            }
            let base = &mut g1[i];
            *base = *base * w1 + g2[i] * w2 + iid[i] * w0;
            let core = self.sigma[i] as f64 * (*base as f64);
            let mut e = core + self.sys[i] as f64;
            let mut valid = true;
            if k == 1 {
                valid = x as i32 >= self.tab_lo && x as i32 <= self.tab_hi;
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
                if self.kind[i] == 2 && glare_core {
                    let was_miss = self.miss_state[i];
                    let miss = was_miss || self.rng.unit() < GLARE_MISS_PERSIST;
                    self.miss_state[i] = miss;
                    if miss {
                        // 深光斑本身不能借缺失概率被动增加空间覆盖；本帧挖掉的点直接写无效。
                        continue;
                    }
                }
                if is_v2 {
                    // 实机结构校准：缺测短时持续二状态 + 正偏斜重尾发射 + 风险正偏置 + 逐帧公共强度/偏置。
                    let m_eff = ((m.miss_min + m.miss_span * r)
                        * (V2_FRAME_MISS_SENS * z_miss - 0.5 * V2_FRAME_MISS_SENS * V2_FRAME_MISS_SENS).exp())
                    .clamp(0.0, 0.95);
                    if m.mode == NoiseMode::Glare && self.kind[i] == 2 && self.glare.is_some() {
                        if !valid {
                            continue;
                        }
                    } else {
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
                        }
                    }
                    if valid {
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
                let (px, py) = (i % w, i / w);
                if px % 2 == 1 && out[i - 1] != 0 && self.rng.unit() < m.spatial_copy {
                    out[i] = out[i - 1];
                }
                if py % 2 == 1 && out[i - w] != 0 && self.rng.unit() < m.spatial_copy {
                    out[i] = out[i - w];
                }
            }
            if glare_halo && self.kind[i] == 2 && m.mode == NoiseMode::Glare {
                if self.rng.unit() < GLARE_HALO_CORRUPTION {
                    // 亮区邻域失去正确匹配，留下稀疏且同层的残点，不把失效孔填成普通曲面。
                    let shift = if self.rng.unit() < 0.73 { 1.0 } else { -1.0 };
                    let bounce = self.rng.unit().mul_add(2.0, -1.0);
                    let code = ((self.true_z[i] as f64 + shift * GLARE_HALO_LAYER_MM + bounce) * 10.0)
                        .round();
                    if (200.0..=6000.0).contains(&code) {
                        out[i] = code as u16;
                    } else {
                        out[i] = 0;
                    }
                } else if self.rng.unit() < GLARE_HALO_CORRUPTION {
                    out[i] = 0;
                }
            }
        }
        self.frames_done += 1;
        out
    }
}

/// 双线性上采样（`u16` 码值 → 浮点插值 → 回码）。**这就是 M1 迁移的那一步**。
///
/// # 为什么必须是双线性，不是最近邻
///
/// 最近邻只会**复制**像素，同码率会被推到 ≈1.0（等于 2×2 硬复制档，那正是要避开的旧档）；
/// 双线性产生"部分重复"，才能复现实机 848 档那 39~40% 的同值率——**这是 M1 胜出的原因**
/// （`previewbench` §11：M1 同码比 0.688，判据是实机 0.905；M2 直接生成只有 0.201）。
///
/// # 两个已知副作用
///
/// 1. σ P99 降 13%——插值把飞点、缺测这些大误差像素平均掉了；
/// 2. 同码率仍低 24%——仿真 1.325 倍上采样，实机是 1.5 倍。
///
/// # 为什么用 `sw-1 / dw-1` 而不是 `sw/dw`
///
/// 这是"角点对齐"的映射：源图首末像素与目标图首末像素重合。
/// 用 `sw/dw` 会让右边界对不齐（源图最后一个像素永远采不到），
/// 848/640 = 1.325 时边缘会错开半像素，视觉上是整体轻微平移。
pub fn bilinear_upsample(src: &[u16], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u16> {
    assert_eq!(src.len(), sw * sh, "src 尺寸与 sw×sh 不符");
    let mut out = vec![0u16; dw * dh];
    let kx = (sw as f64 - 1.0) / (dw as f64 - 1.0).max(1.0);
    let ky = (sh as f64 - 1.0) / (dh as f64 - 1.0).max(1.0);
    for y in 0..dh {
        let fy = y as f64 * ky;
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f64;
        for x in 0..dw {
            let fx = x as f64 * kx;
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f64;
            let v00 = src[y0 * sw + x0] as f64;
            let v10 = src[y0 * sw + x1] as f64;
            let v01 = src[y1 * sw + x0] as f64;
            let v11 = src[y1 * sw + x1] as f64;
            // 65534：保留 65535 作为"无表面"的哨兵值，别把有效深度写成了无效
            let v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty)
                + (v01 * (1.0 - tx) + v11 * tx) * ty;
            out[y * dw + x] = v.round().clamp(0.0, 65534.0) as u16;
        }
    }
    out
}

/// **生产路径**：按 M1 生成一帧 848×530 噪声深度。
///
/// 内部就是 `new(640×400) → next_depth → bilinear_upsample(848×530)`，
/// 抽成函数是为了让"生成器"和"实时预览"走**同一条**路径——两份实现迟早会分叉。
pub fn frame_m1(
    eng: &mut NoiseEngine,
    dw: usize,
    dh: usize,
) -> Vec<u16> {
    let d640 = eng.next_depth();
    bilinear_upsample(&d640, LW, LH, dw, dh)
}
