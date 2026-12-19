//! 曲面工作面：一份二次隐式方程 + 分片，承担求值 / 法向 / 求交 / 有符号距离 / 曲率 / 拟合 / 配准。
//!
//! # 表示
//!
//! 每片（[`SurfPatch`]）是 `F(x) = xᵀAx + bᵀx + c = 0`，系数存在 `params`：
//!
//! ```text
//! params = [a11, a22, a33, a12, a13, a23, b1, b2, b3, c]
//! F(x)   = a11x² + a22y² + a33z² + 2(a12xy + a13xz + a23yz) + b1x + b2y + b3z + c
//! ∇F(x)  = [2(a11x + a12y + a13z) + b1, 2(a12x + a22y + a23z) + b2, 2(a13x + a23y + a33z) + b3]
//! ```
//!
//! `params` 存的是 `A` 的**独立分量**（对称），所以交叉项求值时乘 2、拟合时行向量写 `2xy`。
//!
//! **没有 `kind`**：平面是 `A = 0` 的退化，球是 `A ∝ I`，柱是 `A` 有两个相等特征值 + 一个零。
//! "面是什么形状"由系数本身表达，代码里不按类型分支。
//!
//! # 坐标系（只有一个几何系：`p`）
//!
//! - **`p` 系（基准面）**：本模块**唯一**的几何坐标系——`params`、`domain`、`points[]` 的
//!   `(u,v)`、[`Hit::point`]、距离场输入输出全在这里，xy 就是基准面的 xy；
//! - **`b` 系（基座）**：`patches[].frame` 是"局部（= `p`）→ `b`"，求 IK 时一步乘过去；
//! - **`w` 系（工件系）**：只作**记录**（`t_b_w` 记工件摆在哪），**不参与几何计算**。
//!   换件不靠"每个点乘一次 `t_b_w`"，而是由 `2.6` 把点表搬一次（见 `app/calib.rs`）。
//!
//! 这条口径是刻意收窄的：`frame` 恒等于 `t_b_p`、`(u,v)` 恒在 `p` 系，读点、求点、
//! 生成轨迹只有一套数，不会再出现"这个点是 `w` 系还是 `p` 系"的分歧。
//!
//! # 单位（本模块是"毫米接口 + 米内核"，进出各换算一次，不跨界泄漏）
//!
//! | 量 | 单位 | 说明 |
//! | --- | --- | --- |
//! | `(u,v)`、`domain`、`BezierPatch.ub/vb` | **mm** | 与工序文件、`points[]` 同一口径 |
//! | `patches[].frame`、`t_b_p`、`t_b_w`、`t_b_w_now` | **mm** | `pose7` 的 7 个数；加载时校验 `frame == t_b_p` |
//! | `params`（10 个二次隐式系数）、[`Hit::point`]、[`Hit::normal`] | **米** | 求值/求交/距离场的数值内核 |
//! | 射线参数 `t`、`BezierPatch.ctrl` | **米** | 与 `params` 同系 |
//! | [`Hit::s_mm`]、`FitStat.rms_mm/max_mm` | **mm** | 对外统计口径 |
//!
//! 边界函数：`SurfPatch::plane`（`z_mm` → 米存 `params`）、`frame_iso`（**不换算**，mm）、
//! [`SurfPatch::s_of`]（入参米、返回毫米）、[`Surface::point_at`]（入 mm、出米点 + mm 面高）。
//! **新增求值/求交函数必须在上面这张表里登记单位**——这里出过两次 1000 倍的错（`frame_iso`
//! 与 `t_b_p_iso` 一侧乘了 0.001），都是因为同一类型 `Isometry3` 装了两套单位。
//!
//! # `(u,v)` 的含义与求交
//!
//! `(u,v)` 是 `p` 系切平面上的坐标（mm）。给定 `(u,v)` 求工作点：
//!
//! ```text
//! 从 (u, v, 0) 沿 **−Z**（朝材料一侧）打一条射线，与 F=0 求交：
//!   αt² + βt + γ = 0,  α = dᵀAd, β = 2oᵀAd + bᵀd, γ = F(o)
//! 取 t > 0、且 d·∇F < 0（入射面）的最小根 —— 只取入射根，否则柱面会打到对面壁
//! ```
//!
//! 这条射线只改变 `z`，所以命中点的 `(x,y)` 仍等于给定的 `(u,v)`——**视觉给的 3D 点
//! 反解成 `(u,v)` 就是取它的前两维**，两侧口径天然一致。
//!
//! Bézier 片（分块曲面 / CAD NURBS 编译段）的 `domain` 用**控制点的 xy 极值**（`p` 系 mm）
//! 做参数映射：`(u,v)` 仍是 `p` 系坐标；曲面越陡，xy 参数化与真实点 xy 的差越大
//! （近似水平的工件可忽略，陡面应改用点云/STL 走拟合路径）。
//!
//! 回折面（同一 `(u,v)` 有两片真实材料）不适用：本表示假定"从切平面法向看过去只有一层"。
//!
//! # 与其他模块的关系
//!
//! - [`crate::planning::work`] 只负责 JSON 结构，几何口径一律调这里；
//! - `planning::op` 的点位姿态、扫掠贴面、安全门距离全走这里（`p` 系点直接乘 `t_b_p` 到 `b`）；
//! - `vision::surface_scan` 负责"面从哪来"（示教点 / STL / 深度点云 / CAD），产出 [`Surface`]。

use anyhow::{Context, Result, bail, ensure};
use nalgebra as na;
use serde::{Deserialize, Serialize};

use crate::public::geom::IsoMm;

/// `params` 的长度（`A` 的 6 个独立分量 + `b` 3 个 + `c` 1 个）。
pub const PARAM_LEN: usize = 10;

// ==========================================================================
// 数据结构
// ==========================================================================

/// 一片面的拟合质量。落盘后供生成端做拒跑判据。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct FitStat {
    /// 点到面距离的均方根（mm）——**含离群点**，所以它同时反映面形与"有多少点根本没测准"
    pub rms_mm: f64,
    /// 最大偏差（mm）
    pub max_mm: f64,
    /// 参与拟合的点数
    pub n: usize,
    /// 法方程条件数（越小越可辨识；> 1e3 视为不可辨识）
    pub cond: f64,
    /// 来源：`plane`（单点/默认）/ `probe`（示教或探针点）/ `cad`（STL 网格采样）/ `depth`（深度点云）
    pub source: String,
    /// 几何精修是否收敛；`false` 时只允许诊断与预演
    pub fitted: bool,
    /// **主体区** rms（mm）：剔除 `|e| > REJECT_MM` 的点后重算的均方根。
    ///
    /// 为什么必须和 [`Self::rms_mm`] 一起看：两者在深度点云上能差 3 倍以上
    /// （离线实测全场 5.03mm / 主体 1.54mm）。`rms_mm` 里混着"边缘飞点占多少"，
    /// 而识别与加工真正用得到的是主体区的精度。**只看 `rms_mm` 会被骗**：
    /// 域扩到桌面上时大片平坦背景反而把残差摊薄，`rms_mm` 会变好（实测 2.258 / 3.006mm）。
    pub rms_body_mm: f64,
    /// 残差绝对值的中位数（mm）——对少数极端值不敏感，适合跨批次横向比。
    pub p50_mm: f64,
    /// 残差绝对值的 95 分位（mm）——"最差的那 5%"有多差，配 [`Self::max_mm`] 看尾巴。
    pub p95_mm: f64,
    /// **有符号残差的均值**（mm）——面整体被抬高（正）或压低（负）多少，即系统偏置。
    ///
    /// 它与 [`Self::rms_body_mm`] 是两个不同的病：`rms` 大是"点散得乱"，
    /// 偏置大是"整张面系统性错位"。后者对加工更致命（整体偏移直接进工具—工件层），
    /// 而且**靠加帧、加密度都压不下来**——离线实测收缩 5% 让偏置从 1.05mm 掉到 0.04mm，
    /// 同期 `rms` 几乎没变（2.33 → 2.35）。所以验证"域收缩有没有用"要看这个数，不是看 `rms`。
    pub mean_signed_mm: f64,
    /// **离群率**（0~1）：`|e| > REJECT_MM` 的点占参与拟合点的比例。
    ///
    /// 深度点云上这个数就是"反光失效 / 边缘飞点的占比"，实测 32%~57%。
    /// 它不是噪声指标，是**可用性**指标：超过 50% 说明这个视位/这个材质在当前曝光下
    /// 拍出来的深度大半不可信，换算法没有意义，得改照明或表面处理。
    pub outlier_frac: f64,
}

/// 判"不可信点"的绝对阈值（mm）：与离线实验（E6 迭代残差剔除）同口径。
///
/// 只用于**统计** [`FitStat::rms_body_mm`] 与 [`FitStat::outlier_frac`]，不参与拟合本身——
/// 拟合里的剔除阈值是自适应的（`3σ` 与它的较大者，见 `surface_scan::reject_residual_outliers`）。
pub const REJECT_MM: f64 = 3.0;

impl Default for FitStat {
    fn default() -> Self {
        Self {
            rms_mm: 0.0,
            max_mm: 0.0,
            n: 0,
            cond: 0.0,
            source: "plane".to_string(),
            fitted: true,
            rms_body_mm: 0.0,
            p50_mm: 0.0,
            p95_mm: 0.0,
            mean_signed_mm: 0.0,
            outlier_frac: 0.0,
        }
    }
}

/// 一批**有符号**残差（mm）的概括，产出 [`FitStat`] 里全部统计字段。
///
/// 深度点云与 CAD 点云的残差定义不同（前者是点到二次面距离，后者是 NURBS 的 `z` 差），
/// 但**概括口径必须一致**，否则两种来源的 `rms` 没法横向比——所以两者都走这里。
///
/// 收**有符号**值而不是绝对值，是因为偏置（[`FitStat::mean_signed_mm`]）只能从符号看出来：
/// 先取绝对值就再也分不清"面整体偏高"和"点散得乱"。
#[derive(Debug, Clone, Copy, Default)]
pub struct ResidSummary {
    /// 参与统计的点数（= 残差可算出来的点数，梯度退化的那些不进）
    pub n: usize,
    pub rms_mm: f64,
    pub rms_body_mm: f64,
    pub p50_mm: f64,
    pub p95_mm: f64,
    pub max_mm: f64,
    pub mean_signed_mm: f64,
    pub outlier_frac: f64,
}

impl ResidSummary {
    /// `res_mm` 会被就地排序；`thresh_mm` 是离群阈值（传 `<= 0` 时按 [`REJECT_MM`]）。
    pub fn from_signed(res_mm: Vec<f64>, thresh_mm: f64) -> Self {
        if res_mm.is_empty() {
            return Self::default();
        }
        let n = res_mm.len();
        let sum2 = res_mm.iter().map(|e| e * e).sum::<f64>();
        let rms = (sum2 / n as f64).sqrt();
        let mean_signed = res_mm.iter().sum::<f64>() / n as f64;
        // 后面一律按绝对值：分位、离群率、主体 rms 都是"偏差大小"的口径
        let mut abs: Vec<f64> = res_mm.iter().map(|e| e.abs()).collect();
        let max = abs.iter().copied().fold(0.0_f64, f64::max);
        abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = |f: f64| -> f64 {
            let i = ((n - 1) as f64 * f).round() as usize;
            abs[i.min(n - 1)]
        };
        let lim = if thresh_mm > 0.0 { thresh_mm } else { REJECT_MM };
        let body: Vec<f64> = abs.iter().copied().filter(|&e| e <= lim).collect();
        let rms_body = if body.is_empty() {
            rms
        } else {
            (body.iter().map(|e| e * e).sum::<f64>() / body.len() as f64).sqrt()
        };
        Self {
            n,
            rms_mm: rms,
            rms_body_mm: rms_body,
            p50_mm: q(0.5),
            p95_mm: q(0.95),
            max_mm: max,
            mean_signed_mm: mean_signed,
            outlier_frac: 1.0 - body.len() as f64 / n as f64,
        }
    }
}

impl FitStat {
    /// 把 [`ResidSummary`] 的统计字段搬到本结构里（其余字段不动）。
    pub fn with_summary(mut self, s: ResidSummary) -> Self {
        self.rms_mm = s.rms_mm;
        self.rms_body_mm = s.rms_body_mm;
        self.p50_mm = s.p50_mm;
        self.p95_mm = s.p95_mm;
        self.max_mm = s.max_mm;
        self.mean_signed_mm = s.mean_signed_mm;
        self.outlier_frac = s.outlier_frac;
        self
    }
}

/// 一片二次隐式面 + 一个 `(u,v)` 定义域。
///
/// # 两种表示（"存在 NURBS、算在 Bézier"）
///
/// | 字段 | 用途 |
/// |---|---|
/// | `params` | **二次隐式**（`A/b/c` 10 个数）。平面/柱/球/锥走这条：闭式求交，最稳 |
/// | `nurbs` | **NURBS**（阶次 + 节点向量 + 齐次控制网）。CAD 原生形式，**落盘只存这个** |
/// | `bezier` | 由 `nurbs` 在加载时**编译**出来的 Bézier 段（`#[serde(skip)]`，不落盘）。运行时求值/求交都走它 |
///
/// 为什么二次面不也转 Bézier：圆锥曲线（圆/柱）必须用**有理** Bézier 才精确，转过去会引入
/// 1e-4 量级的形状误差，而这条路径现在是"闭式、逐位可验"的基准；NURBS 来源的面才需要 Bézier。
///
/// 三者互斥：`bezier` 非空 → 用 Bézier；否则看 `nurbs`（已编译则已进 `bezier`）；再否则用 `params`。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SurfPatch {
    /// `F` 的 10 个系数，定义在 `frame` 局部系
    pub params: [f64; PARAM_LEN],
    /// 局部系 → **`b` 系**（mm + `[qx,qy,qz,qw]`）。
    ///
    /// **恒等于 `t_b_p`**（加载时校验）：局部系的 xy 就是基准面 `p` 系的 xy，
    /// 所以 `points[].(u,v)`、`domain`、`Hit` 全部按 `p` 系读，不需要中间换算。
    pub frame: [f64; 7],
    /// `(u,v)` 定义域 `[u0, u1, v0, v1]`（局部切平面 mm）。柱/锥/球是无限面，必须裁剪。
    pub domain: [f64; 4],
    /// NURBS 存储形式（CAD 来源）；`None` = 二次隐式
    #[serde(default)]
    pub nurbs: Option<NurbsData>,
    /// 由 NURBS 编译出的 Bézier 段（运行期缓存，不落盘，不参与比较）
    #[serde(skip)]
    pub bezier: Vec<BezierPatch>,
    pub fit: FitStat,
}

impl Default for SurfPatch {
    fn default() -> Self {
        Self {
            params: [0.0; PARAM_LEN],
            frame: identity_pose7(),
            domain: [-1000.0, 1000.0, -1000.0, 1000.0],
            nurbs: None,
            bezier: Vec::new(),
            fit: FitStat::default(),
        }
    }
}

/// 配准基准：用哪几个点定 `t_b_w`。
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Datum {
    /// `holes` / `probe3` / `manual`
    pub kind: String,
    /// 参与配准的 `points[].id`
    pub ids: Vec<String>,
}

/// 建面质量（多帧重解的散布；单片拟合残差在 `patches[].fit` 里）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlaneStats {
    /// 建面时的**重解帧数**（多视位/多帧重解这个面用了多少帧）。
    ///
    /// 没有帧概念的来源一律写 `0`：CAD（STL/`.nurbs.json`）、示教/探针点、平板件、
    /// 单片二次面、全局 NURBS、分块面都不知道"用了几帧"。**不要**拿点数、控制点数或
    /// 常数 `1` 填它——这个字段的语义是帧数，点数的位置是 `patches[].fit.n`。
    pub frames: usize,
    pub spread_mm: f64,
    pub spread_deg: f64,
    pub rms_px: f64,
}

/// 一次跨视位重解面的样本。
///
/// `t_b_p` 是**本视位**重解出来的面位姿，`t_b_f` 是本视位的 FK。两者之差就是"换个视位以后，
/// 同一个面在基座系里看起来差了多少"——这个差不是误差本身，而是 `Δ_i = G_i·G_0⁻¹`。
///
/// `holes` 是该批识别出来的点（**已按本批校准量映射到基准坐标**），留档给后续批次做重叠匹配。
/// `frames = 0` 表示这是一条"点位批次"（`3.3` 写入），**不参与**跨视位反解。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlaneBatch {
    pub batch_id: String,
    pub t_b_p: [f64; 7],
    pub t_b_f: [f64; 7],
    pub frames: usize,
    pub spread_mm: f64,
    pub spread_deg: f64,
    pub rms_px: f64,
    pub created: String,
    pub holes: Vec<crate::planning::work::HoleRecord>,
}

impl Default for PlaneBatch {
    fn default() -> Self {
        Self {
            batch_id: String::new(),
            t_b_p: identity_pose7(),
            t_b_f: identity_pose7(),
            frames: 0,
            spread_mm: 0.0,
            spread_deg: 0.0,
            rms_px: 0.0,
            created: String::new(),
            holes: Vec::new(),
        }
    }
}

/// 多视位反解出的手眼误差（旋转分量，法兰系）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlaneCalib {
    pub n: usize,
    /// `3` = 只旋转 / `6` = 刚体 / `9` = 刚体 + 非刚体项
    pub mode: u8,
    pub usable: bool,
    pub rot_deg: [f64; 3],
    pub trans_mm: [f64; 3],
    pub cond: f64,
    pub residual_deg: f64,
    pub k_t: f64,
    pub k_s: f64,
    pub k_e: f64,
    pub created: String,
}

impl Default for PlaneCalib {
    fn default() -> Self {
        Self {
            n: 0,
            mode: 3,
            usable: false,
            rot_deg: [0.0; 3],
            trans_mm: [0.0; 3],
            cond: 0.0,
            residual_deg: 0.0,
            k_t: 0.0,
            k_s: 0.0,
            k_e: 0.0,
            created: String::new(),
        }
    }
}

/// 一个紧固件障碍（螺钉 / 螺母 / 螺柱），落在工作面 `p` 系。
///
/// 它和 `points[]` 是**同一个识别结果的两个去处**：`id` 与 `points[].id` 一一对应。
/// 点表里的点照样保留（工序想用就用），障碍表只回答"这里凸起多高、多粗"，
/// 供安全门与掩膜使用——**不做点位排除**。
///
/// 之所以不把障碍做成 `SurfPatch`：`(u,v)` 的射线语义是"从切平面沿 −Z 取入射根"，
/// 凸在面之上的实体永远落不到这条射线上；而且二次面表达不了台阶，Bézier 片又拿不到
/// 解析法向（`normal_near` 对 Bézier 返回 `None`）。用独立的有符号距离函数最干净。
///
/// **存在 `ProcessFile` 顶层、不属于 `Surface`**：它描述的是"工件上的附着物"，
/// 与面模型是两件事。清空/重写与 `points[]` 同生命周期——`2.4`/`3.2` 重建面时整批清掉，
/// 所以**不需要**再带 `plane_id` 之类的一致性标记：正常流程下旧数据根本留不下来。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Obstacle {
    /// 与 `points[].id` 一一对应的编号
    pub id: String,
    /// `raised`（凸头）/ `flush`（沉头齐平）/ `nut`（螺母）/ `stud`（螺柱）
    pub kind: String,
    /// 面内中心（mm，`p` 系）
    pub u_mm: f64,
    pub v_mm: f64,
    /// 安全门用的障碍半径（mm，已按配置外扩）
    pub r_mm: f64,
    /// 深度掩膜半径（mm）——比 `r_mm` 大，要盖住边缘飞点与无效区
    pub r_mask_mm: f64,
    /// 凸起高度（mm，未加余量）
    pub h_mm: f64,
    /// 安全门用高度（mm）= `h_mm + 余量`
    pub h_eff_mm: f64,
    /// 累计观测帧数（跨批合并的加权依据）
    pub frames: usize,
    /// 尺寸来源：标准号（如 `GB/T 70.1`）或 `manual`
    pub std: String,
    pub spec: String,
    pub head: String,
}

impl Default for Obstacle {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: "raised".to_string(),
            u_mm: 0.0,
            v_mm: 0.0,
            r_mm: 0.0,
            r_mask_mm: 0.0,
            h_mm: 0.0,
            h_eff_mm: 0.0,
            frames: 0,
            std: String::new(),
            spec: String::new(),
            head: String::new(),
        }
    }
}

impl Obstacle {
    /// `(u,v)` 到中心的面内距离（mm）。
    pub fn d_uv_mm(&self, u_mm: f64, v_mm: f64) -> f64 {
        (u_mm - self.u_mm).hypot(v_mm - self.v_mm)
    }

    /// 深度掩膜是否覆盖该 `(u,v)`（用 `r_mask_mm`）。
    pub fn mask_contains(&self, u_mm: f64, v_mm: f64) -> bool {
        self.d_uv_mm(u_mm, v_mm) <= self.r_mask_mm
    }

    /// 该点的安全门高度上限（mm）：`flush` 与 `h_eff<=0` 的件不构成凸起。
    pub fn blocking_height_mm(&self) -> f64 {
        if self.kind == "flush" || self.h_eff_mm <= 0.0 {
            0.0
        } else {
            self.h_eff_mm
        }
    }

    /// 点到圆柱体（底面在 `z=0`、顶面在 `z=h`、半径 `r`）的有符号距离（mm）。
    ///
    /// 面外为正；**内部为负**。`z` 是 `p` 系离面高度（面外为正）。
    /// 零高度时退化成圆盘：只有 `z<=0` 且在足迹内才是负——工具在面上方时不会误判。
    pub fn signed_distance_mm(&self, u_mm: f64, v_mm: f64, z_mm: f64) -> f64 {
        let h = self.blocking_height_mm();
        let d_radial = self.d_uv_mm(u_mm, v_mm) - self.r_mm;
        let d_axial = (-z_mm).max(z_mm - h);
        let outside = d_radial.max(0.0).hypot(d_axial.max(0.0));
        let inside = d_radial.max(d_axial).min(0.0);
        outside + inside
    }
}

/// 稠密线性方程求解（部分主元高斯消元）。奇异时返回 `None`。
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for c in col..n {
            a[col][c] /= d;
        }
        b[col] /= d;
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    Some(b)
}

/// 洞内虚拟点：NURBS 拟合的弱约束种子（**只对 NURBS 面需要**）。
///
/// **当前没有生产调用点**：`3.2` 的洞由像素域掩膜挖、洞内控制点由
/// `from_global_nurbs` 里的 `laplacian_fill` 填；本函数只被单测驱动，留着是为了
/// "先用环带外推当种子"这条可选路径（`hole_fill_*` 三个配置已随 R29-61 一并删除）。
///
/// 螺钉把工作面挖掉以后，洞内没有数据行：三阶 B 样条的控制点只受对角正则约束，
/// 会被邻近控制点拉动，表现为塌陷或鼓包。做法是用洞周边环带点拟合一个**局部曲面**，
/// 在洞内按网格生成虚拟点，由调用方以低权重（0.2~0.4）并入最小二乘。
///
/// **二次面不需要这个**：10 个参数的全局最小二乘天然跨过空洞，洞内没有行就自动被两侧拉平。
///
/// # 为什么用二次面而不是平面
/// 平面外推的误差是 `O(r²·κ)`：`r=10mm`、`κ=0.04/mm`（R=25mm 的碗）就到 4mm，
/// 而且洞内**没有真实数据与它竞争**——权重再低也压不住（权重只平衡"虚拟点 vs 正则"）。
/// 二次面在同样条件下把残差压到 `O(r³·κ')`，对 R≥100mm 的工件基本是精确的。
/// 环带点少于 6 个或二次方程病态时退回平面（至少比"不补"在低曲率处更稳）。
///
/// `ring` 是 `(u, v, z_mm)` 的真实环带点（`p` 系、毫米），返回同样口径的 `(u, v, z)`。
/// 环带点少于 3 个或网格参数非法时返回空——**宁可不补，也不拿一个病态面去造点**。
pub fn fill_hole_points(
    center_uv: (f64, f64),
    r_hole_mm: f64,
    ring: &[(f64, f64, f64)],
    step_mm: f64,
) -> Vec<(f64, f64, f64)> {
    if ring.len() < 3 || r_hole_mm <= 0.0 || step_mm <= 0.0 {
        return Vec::new();
    }
    let (cu, cv) = center_uv;
    // 基底：二次（6 项）优先，点不够或病态时退回平面（3 项）
    let basis6 = |du: f64, dv: f64| [1.0, du, dv, du * du, du * dv, dv * dv];
    let basis3 = |du: f64, dv: f64| [1.0, du, dv, 0.0, 0.0, 0.0];
    let fit = |k: usize| -> Option<[f64; 6]> {
        let basis = if k == 6 { basis6 } else { basis3 };
        let mut mat = vec![vec![0.0f64; k]; k];
        let mut rhs = vec![0.0f64; k];
        for &(u, v, z) in ring {
            let row = basis(u - cu, v - cv);
            for i in 0..k {
                rhs[i] += row[i] * z;
                for j in 0..k {
                    mat[i][j] += row[i] * row[j];
                }
            }
        }
        let sol = solve_dense(mat, rhs)?;
        let mut out = [0.0f64; 6];
        out[..k].copy_from_slice(&sol);
        Some(out)
    };
    let coef = if ring.len() >= 6 { fit(6).or_else(|| fit(3)) } else { fit(3) };
    let Some(coef) = coef else {
        return Vec::new();
    };
    let eval = |du: f64, dv: f64| -> f64 {
        let b = basis6(du, dv);
        coef[0] * b[0]
            + coef[1] * b[1]
            + coef[2] * b[2]
            + coef[3] * b[3]
            + coef[4] * b[4]
            + coef[5] * b[5]
    };
    let mut out = Vec::new();
    let n = (r_hole_mm / step_mm).ceil() as i32;
    for i in -n..=n {
        for j in -n..=n {
            let du = i as f64 * step_mm;
            let dv = j as f64 * step_mm;
            if du.hypot(dv) > r_hole_mm {
                continue;
            }
            out.push((cu + du, cv + dv, eval(du, dv)));
        }
    }
    out
}

/// 把本批障碍并进已有障碍表，返回 `(新增, 合并, 最大跨批差 mm)`。
///
/// 判据与 `merge_into_holes` 同口径：面内距离 ≤ `tol_mm` **且**半径相对差 ≤ `ratio`。
/// 现场没有"螺钉中心离孔或另一螺钉 < 2mm"的情况，所以这个门限不会把两个真件并成一个。
///
/// 合并只对**实测几何**按帧数加权（`u/v/r`）；`h` 取两者较大（保守），
/// 标准/规格这类标注属性取先到的那条（后一批的显式标注由调用方先覆盖）。
pub fn merge_obstacles(
    base: &mut Vec<Obstacle>,
    add: &[Obstacle],
    tol_mm: f64,
    ratio: f64,
) -> (usize, usize, f64) {
    let mut n_new = 0usize;
    let mut n_dup = 0usize;
    let mut max_dup = 0.0f64;
    for o in add {
        let hit = base.iter().position(|b| {
            let d = (b.u_mm - o.u_mm).hypot(b.v_mm - o.v_mm);
            if d > tol_mm {
                return false;
            }
            if b.r_mm > 1e-6 && (o.r_mm - b.r_mm).abs() / b.r_mm > ratio {
                return false;
            }
            true
        });
        match hit {
            Some(k) => {
                let d = (base[k].u_mm - o.u_mm).hypot(base[k].v_mm - o.v_mm);
                let b = &mut base[k];
                let (w0, w1) = (b.frames as f64, o.frames as f64);
                let w = (w0 + w1).max(1.0);
                b.u_mm = (b.u_mm * w0 + o.u_mm * w1) / w;
                b.v_mm = (b.v_mm * w0 + o.v_mm * w1) / w;
                b.r_mm = (b.r_mm * w0 + o.r_mm * w1) / w;
                b.r_mask_mm = (b.r_mask_mm * w0 + o.r_mask_mm * w1) / w;
                // 高度取大：合并后宁可高估（安全侧）
                b.h_mm = b.h_mm.max(o.h_mm);
                b.h_eff_mm = b.h_eff_mm.max(o.h_eff_mm);
                b.frames = b.frames.saturating_add(o.frames);
                n_dup += 1;
                max_dup = max_dup.max(d);
            }
            None => {
                base.push(o.clone());
                n_new += 1;
            }
        }
    }
    (n_new, n_dup, max_dup)
}

/// 曲面：一组面片 + 三个 id + 两个位姿 + 建面元数据。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Surface {
    /// 面模型版本（`3.2` 写）；变了必须清空点位
    pub surface_id: String,
    /// 基准面版本（`2.4` 写）；变了必须清空点位
    pub plane_id: String,
    /// 基准面 → 基座（mm + 四元数）
    pub t_b_p: [f64; 7],
    /// **建面时**的工件位姿（工件系 `w0` → 基座）。点位与面片都在它对应的 `p` 系里。
    pub t_b_w: [f64; 7],
    /// **当前**工件位姿（`2.6` 换件时写）。`None` = 与建面时一致（首件）。
    ///
    /// 点位与面片**不动**；换件后轨迹与识别都按
    /// `M = t_b_w_now · t_b_w⁻¹ · t_b_p`（`p` 系 → 基座）统一搬运，见 [`Surface::t_b_p_now`]。
    #[serde(default)]
    pub t_b_w_now: Option<[f64; 7]>,
    /// 同形状工件模型标识；空串 = 一次性
    pub model_id: String,
    #[serde(default)]
    pub datum: Option<Datum>,
    pub patches: Vec<SurfPatch>,
    /// 建系来源：`board`（棋盘格 PnP）/ `probe`（示教或探针点）/ `cad`（STL）/ `depth`（深度点云）
    pub basis: String,
    pub stats: PlaneStats,
    pub created: String,
    /// 建系视位的 FK（法兰位姿）。跨视位反解要拿它当基准；旧记录没有时为 `None`。
    pub t_b_f: Option<[f64; 7]>,
    /// 跨视位重解面的样本（**不含**基准那一次）
    pub batches: Vec<PlaneBatch>,
    /// 由多个视位样本反解出的手眼误差旋转分量
    pub calib: Option<PlaneCalib>,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            surface_id: String::new(),
            plane_id: String::new(),
            t_b_p: identity_pose7(),
            t_b_w: identity_pose7(),
            t_b_w_now: None,
            model_id: String::new(),
            datum: None,
            patches: vec![SurfPatch::default()],
            basis: "board".to_string(),
            stats: PlaneStats::default(),
            created: String::new(),
            t_b_f: None,
            batches: Vec::new(),
            calib: None,
        }
    }
}

/// 一次求交的结果（**`p` 系**：基准面坐标系，也就是 `(u,v)` 所在的那张切平面）。
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    /// `p` 系工作点（米）
    pub point: na::Vector3<f64>,
    /// `p` 系单位外法向
    pub normal: na::Vector3<f64>,
    /// 有符号距离（mm，朝外为正）。0 = 就在面上
    pub s_mm: f64,
    /// 命中片的下标
    pub patch: usize,
}

fn identity_pose7() -> [f64; 7] {
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

// ==========================================================================
// 参数代数（不依赖 patch 结构，单测直接调）
// ==========================================================================

/// `‖A‖_F`（对称矩阵的交叉项要 ×2）。
pub fn frobenius_a(params: &[f64; PARAM_LEN]) -> f64 {
    let diag = params[0].powi(2) + params[1].powi(2) + params[2].powi(2);
    let cross = params[3].powi(2) + params[4].powi(2) + params[5].powi(2);
    (diag + 2.0 * cross).sqrt()
}

/// `‖b‖`。
pub fn norm_b(params: &[f64; PARAM_LEN]) -> f64 {
    (params[6].powi(2) + params[7].powi(2) + params[8].powi(2)).sqrt()
}

/// 归一化到 `‖A‖_F = 1`（`A = 0` 时退化为 `‖b‖ = 1`）。
///
/// 同一个面有无穷多个成比例的系数表示，不归一化则"距离 / 残差 / 阈值"全部不可比。
pub fn normalize(params: &mut [f64; PARAM_LEN]) -> Result<()> {
    let a = frobenius_a(params);
    let b = norm_b(params);
    let k = if a > 1e-12 { a } else { b };
    ensure!(k > 1e-12, "退化曲面：A 与 b 同时为零（无法归一化）");
    for v in params.iter_mut() {
        *v /= k;
    }
    Ok(())
}

/// `F(x)`（米进、无量纲出）。
pub fn eval(params: &[f64; PARAM_LEN], x: &na::Vector3<f64>) -> f64 {
    let a11 = params[0];
    let a22 = params[1];
    let a33 = params[2];
    let a12 = params[3];
    let a13 = params[4];
    let a23 = params[5];
    let (b1, b2, b3) = (params[6], params[7], params[8]);
    let c = params[9];
    a11 * x.x * x.x
        + a22 * x.y * x.y
        + a33 * x.z * x.z
        + 2.0 * (a12 * x.x * x.y + a13 * x.x * x.z + a23 * x.y * x.z)
        + b1 * x.x
        + b2 * x.y
        + b3 * x.z
        + c
}

/// `∇F(x)`（未归一化）。
pub fn grad(params: &[f64; PARAM_LEN], x: &na::Vector3<f64>) -> na::Vector3<f64> {
    let (a11, a22, a33) = (params[0], params[1], params[2]);
    let (a12, a13, a23) = (params[3], params[4], params[5]);
    let (b1, b2, b3) = (params[6], params[7], params[8]);
    na::Vector3::new(
        2.0 * (a11 * x.x + a12 * x.y + a13 * x.z) + b1,
        2.0 * (a12 * x.x + a22 * x.y + a23 * x.z) + b2,
        2.0 * (a13 * x.x + a23 * x.y + a33 * x.z) + b3,
    )
}

/// 有符号距离（米）：`F/|∇F|`，朝外为正。`None` = 梯度退化（面在该处不光滑）。
pub fn signed_distance(params: &[f64; PARAM_LEN], x: &na::Vector3<f64>) -> Option<f64> {
    let g = grad(params, x);
    let gn = g.norm();
    if gn < 1e-12 {
        return None;
    }
    Some(eval(params, x) / gn)
}

/// 单位外法向。
pub fn unit_normal(params: &[f64; PARAM_LEN], x: &na::Vector3<f64>) -> Option<na::Vector3<f64>> {
    grad(params, x).try_normalize(1e-12)
}

/// 射线与面求交：返回 `(t, 命中点)`，`t` 单位米。
///
/// 取 `t > 0` 且 `d·∇F < 0`（入射面）的最小根。柱面有两个正根（前壁/后壁），
/// 不判入射方向就会把后壁当成前壁。
pub fn ray_hit(
    params: &[f64; PARAM_LEN],
    origin: &na::Vector3<f64>,
    dir: &na::Vector3<f64>,
) -> Option<(f64, na::Vector3<f64>)> {
    let a = {
        // dᵀAd（用 A 的独立分量展开）
        let (a11, a22, a33) = (params[0], params[1], params[2]);
        let (a12, a13, a23) = (params[3], params[4], params[5]);
        a11 * dir.x * dir.x
            + a22 * dir.y * dir.y
            + a33 * dir.z * dir.z
            + 2.0 * (a12 * dir.x * dir.y + a13 * dir.x * dir.z + a23 * dir.y * dir.z)
    };
    let b = 2.0 * dir.dot(&grad_linear(params, origin)) + {
        let (b1, b2, b3) = (params[6], params[7], params[8]);
        b1 * dir.x + b2 * dir.y + b3 * dir.z
    };
    let c = eval(params, origin);
    // 常数长度数组而不是 `Vec`：这个函数在贴面路径上逐点调用（扫掠上万点 × 多片），
    // 每次一次堆分配在 8ms 预算里是纯浪费。`n` = 有效根数。
    let mut roots = [0.0_f64; 2];
    let n = if a.abs() < 1e-15 {
        if b.abs() < 1e-15 {
            return None;
        }
        roots[0] = -c / b;
        1
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        roots[0] = (-b - sq) / (2.0 * a);
        roots[1] = (-b + sq) / (2.0 * a);
        2
    };
    let mut best: Option<(f64, na::Vector3<f64>)> = None;
    for t in &roots[..n] {
        let t = *t;
        if t <= 1e-9 {
            continue;
        }
        let p = origin + dir * t;
        let g = grad(params, &p);
        if dir.dot(&g) >= 0.0 {
            continue; // 出射面，不是入射面
        }
        if best.map(|(bt, _)| t < bt).unwrap_or(true) {
            best = Some((t, p));
        }
    }
    best
}

/// `A·x`（只要线性部分，供 `β` 计算）。
fn grad_linear(params: &[f64; PARAM_LEN], x: &na::Vector3<f64>) -> na::Vector3<f64> {
    let (a11, a22, a33) = (params[0], params[1], params[2]);
    let (a12, a13, a23) = (params[3], params[4], params[5]);
    na::Vector3::new(
        a11 * x.x + a12 * x.y + a13 * x.z,
        a12 * x.x + a22 * x.y + a23 * x.z,
        a13 * x.x + a23 * x.y + a33 * x.z,
    )
}

// ==========================================================================
// 面片
// ==========================================================================

impl SurfPatch {
    /// 平面（局部 `z = z_mm`，法向朝 `+Z`）：`A = 0`、`b = (0,0,1)`、`c = −z`。
    ///
    /// `z_mm` 是**文件口径的毫米**；`params` 活在米系里，所以这里转成米再存。
    pub fn plane(frame: [f64; 7], z_mm: f64) -> Self {
        let mut params = [0.0; PARAM_LEN];
        params[8] = 1.0;
        params[9] = -z_mm * 0.001;
        Self {
            params,
            frame,
            domain: [-1000.0, 1000.0, -1000.0, 1000.0],
            nurbs: None,
            bezier: Vec::new(),
            fit: FitStat { fitted: true, ..Default::default() },
        }
    }

    /// patch 局部 → **`b` 系**（**平移 mm**，与 `t_b_p` 逐位同口径）。
    ///
    /// 全工程位姿统一毫米（`pose7_to_iso` 的约定），这里**不做任何单位换算**：
    /// 需要米的场合（点云拟合、求交）由调用方自己乘 0.001，别把两套口径混进同一个函数。
    /// **求值/求交路径不再调它**：局部系就是 `p` 系，`Hit` 直接给 `p` 系点；
    /// 只有需要"面上点 → 基座"时（示教点对齐、[`Surface::compile`] 的校验）才用得上。
    pub fn frame_iso(&self) -> Result<IsoMm> {
        Ok(IsoMm(crate::public::geom::pose7_to_iso(&self.frame)?))
    }

    /// `(u,v)` 是否在定义域里（含 `u0 > u1` 的写法：两边界自动排序）。
    pub fn in_domain(&self, u_mm: f64, v_mm: f64) -> bool {
        let (u0, u1) = (self.domain[0].min(self.domain[1]), self.domain[0].max(self.domain[1]));
        let (v0, v1) = (self.domain[2].min(self.domain[3]), self.domain[2].max(self.domain[3]));
        u_mm >= u0 && u_mm <= u1 && v_mm >= v0 && v_mm <= v1
    }

    /// 由局部 `(u,v)` 求工作点。
    ///
    /// - **Bézier/NURBS**：`(u,v)` 就是**曲面参数** → 找到参数域包含它的那一小片，归一化后直接求值
    ///   （`S(u,v)`，无迭代、无分支多解）；
    /// - **二次隐式**：没有自然参数化，只能从 `(u,v,0)` 沿局部 `−Z` 打射线、取**入射根**。
    ///
    /// 返回 `(局部点, 局部单位法向, 有符号距离 mm, t m)`；`t` 只对二次面有意义（Bézier 恒 0）。
    pub fn hit_uv(&self, u_mm: f64, v_mm: f64) -> Option<(na::Vector3<f64>, na::Vector3<f64>, f64, f64)> {
        if !self.in_domain(u_mm, v_mm) {
            return None;
        }
        if self.is_bezier() {
            for bp in &self.bezier {
                let (u0, u1) = (bp.ub[0], bp.ub[1]);
                let (v0, v1) = (bp.vb[0], bp.vb[1]);
                if u_mm < u0 || u_mm > u1 || v_mm < v0 || v_mm > v1 {
                    continue;
                }
                // 段内归一化必须钳在 `[0,1]`：段边界上浮点可能给 `s=1.0000001`，
                // 不钳的话 `bezier_eval` 会外推（它允许到 ±0.2），预览里出现短而乱的线段。
                let s = ((u_mm - u0) / (u1 - u0).max(1e-12)).clamp(0.0, 1.0);
                let t = ((v_mm - v0) / (v1 - v0).max(1e-12)).clamp(0.0, 1.0);
                let p = bezier_eval(bp, s, t);
                let n = bezier_normal(bp, s, t)?;
                return Some((p, n, 0.0, 0.0));
            }
            return None;
        }
        let o = na::Vector3::new(u_mm * 0.001, v_mm * 0.001, 0.0);
        let d = -na::Vector3::z();
        // 起点**已经在面上**：`z_mm = 0` 的平面（工作面就是基准面，现场最常见）与切平面重合，
        // 射线方程的根正好是 `t = 0`，会被 `ray_hit` 的"只取 t > 0"丢掉 → 每个 (u,v) 都求不到点。
        // 这里直接取起点作为命中，但保留同一条**入射面**判据（`d·∇F < 0`），别把背面当正面。
        if eval(&self.params, &o).abs() < 1e-12 {
            let n = unit_normal(&self.params, &o)?;
            if d.dot(&n) >= 0.0 {
                return None;
            }
            let s = signed_distance(&self.params, &o)? * 1000.0;
            return Some((o, n, s, 0.0));
        }
        let (t, p) = ray_hit(&self.params, &o, &d)?;
        let n = unit_normal(&self.params, &p)?;
        let s = signed_distance(&self.params, &p)? * 1000.0;
        Some((p, n, s, t))
    }

    /// 局部点（**米**）→ 有符号距离（**毫米**，朝外为正）。
    ///
    /// 入参米、出参毫米是为了对齐两侧的既有约定（`params`/点云是米，`s_mm`/安全门是 mm）；
    /// 调用方按名字 `s_of` 猜不出单位，改之前先看模块头的单位表。
    pub fn s_of(&self, p_local: &na::Vector3<f64>) -> Option<f64> {
        if self.is_bezier() {
            return self.s_of_bezier(p_local);
        }
        signed_distance(&self.params, p_local).map(|v| v * 1000.0)
    }

}// ==========================================================================
// 曲面
// ==========================================================================

impl Surface {
    /// 单片平面：`frame` 取 `t_b_p`（第 3 个字段恒等于它），`z_mm` = 工作面相对基准面的高度。
    pub fn plane(t_b_p: [f64; 7], z_mm: f64, surface_id: &str, plane_id: &str) -> Self {
        Self {
            surface_id: surface_id.to_string(),
            plane_id: plane_id.to_string(),
            t_b_p,
            t_b_w: t_b_p,
            t_b_w_now: None,
            model_id: String::new(),
            datum: None,
            patches: vec![SurfPatch::plane(t_b_p, z_mm)],
            basis: "board".to_string(),
            stats: PlaneStats::default(),
            created: String::new(),
            t_b_f: None,
            batches: Vec::new(),
            calib: None,
        }
    }

    /// 基准面 `p` 系 → 基座（**毫米**，`IsoMm`）。要进几何内核时显式 `.to_m()`。
    pub fn t_b_p_iso(&self) -> Result<IsoMm> {
        Ok(IsoMm(crate::public::geom::pose7_to_iso(&self.t_b_p)?))
    }

    /// 建面时的工件系 `w` 系 → 基座（**毫米**，`IsoMm`）。
    pub fn t_b_w_iso(&self) -> Result<IsoMm> {
        Ok(IsoMm(crate::public::geom::pose7_to_iso(&self.t_b_w)?))
    }

    /// **当前**工件位置下的 `p` 系 → 基座（mm 口径）。
    ///
    /// 首件（`t_b_w_now = None`）时就是 `t_b_p`；换件后是
    /// `t_b_w_now · t_b_w⁻¹ · t_b_p`——把"建面时那套点与面"整体搬到新工件位置。
    ///
    /// **轨迹生成与识别射线都用它**：点位与面片一个数都不用改，`2.6` 只更新 `t_b_w_now`。
    pub fn t_b_p_now(&self) -> Result<IsoMm> {
        let t_b_p = self.t_b_p_iso()?;
        let Some(now) = self.t_b_w_now else {
            return Ok(t_b_p);
        };
        let t_b_w0 = self.t_b_w_iso()?;
        Ok(IsoMm(crate::public::geom::pose7_to_iso(&now)? * t_b_w0.0.inverse() * t_b_p.0))
    }

    /// `p` 系点 ↔ `w` 系点（`t_b_w = t_b_p` 时恒等）。
    ///
    /// **几何计算不用它**：`w` 系只作记录（工件摆在哪）。保留是因为 `2.6` 与"示教点对齐"
    /// 这类跨系操作仍要把两边放到同一个系里看。
    pub fn t_p_w(&self) -> Result<IsoMm> {
        Ok(IsoMm(self.t_b_p_iso()?.0.inverse() * self.t_b_w_iso()?.0))
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// 把所有 NURBS 片编译成 Bézier 段，并**校验每片 `frame` 就是 `t_b_p`**（加载后调一次）。
    ///
    /// "存在 NURBS、算在 Bézier"的落地口：`process_targets.json` 里只放 NURBS；
    /// `ProcessFile::load` 之后立刻调这里，之后的求值/求交/距离全走 Bézier，不再回头读 NURBS。
    /// 幂等：已经编译过的片直接跳过。
    ///
    /// **校验为什么放在这儿**：`(u,v)` 全链路只有 `p` 系一个口径，靠的就是"局部系 = `p` 系"。
    /// 某片的 `frame` 一旦与 `t_b_p` 不同，`(u,v)` 会悄悄变成另一套坐标（旧版就是这么混起来的），
    /// 所以这里宁可拒绝加载并要求重新导出/重拟合，也不让两份坐标系并存。
    ///
    /// **两侧同为毫米**（[`SurfPatch::frame_iso`] 与 [`Surface::t_b_p_iso`] 都不换算单位）：
    /// 容差 1e-3 mm = 1 µm，姿态 1e-9 rad。别再给其中一边乘 0.001——那会让任何真实位姿都判不过。
    pub fn compile(&mut self) -> Result<()> {
        let t_b_p = self.t_b_p_iso()?;
        for (i, p) in self.patches.iter_mut().enumerate() {
            p.compile()?;
            let f = p.frame_iso()?;
            ensure!(
                (f.translation() - t_b_p.translation()).norm() < 1e-3
                    && f.rotation().angle_to(&t_b_p.rotation()) < 1e-9,
                "第 {} 片的 `frame` 与 `t_b_p` 不同：`(u,v)` 只有 `p` 系一个口径。\
                 请按 `p` 系重新导出 CAD（或省掉 `frame`），或让 3.2 用点云/STL 重新拟合",
                i + 1
            );
        }
        Ok(())
    }

    /// 由 `(u,v)` 求 `p` 系工作点 + 法向 + 面高。
    ///
    /// 多片都命中时取 `t` 最小（最近的一片）；都不命中时**分开报两件事**：
    /// 域外（点位属于别的片 / domain 太小）与域内但求交失败（面片朝向反、回折面）。
    ///
    /// **`(u,v)` 恒在 `p` 系**（第 3 个 `frame` 字段恒等于 `t_b_p`，加载时校验），
    /// 所以这里不再做坐标系变换：局部系就是 `p` 系。
    pub fn point_at(&self, u_mm: f64, v_mm: f64) -> Result<Hit> {
        ensure!(!self.patches.is_empty(), "曲面没有任何面片（3.2 未建面？）");
        let mut best: Option<(f64, Hit)> = None;
        for (idx, p) in self.patches.iter().enumerate() {
            let Some((pl, nl, s, t)) = p.hit_uv(u_mm, v_mm) else {
                continue;
            };
            let hit = Hit { point: pl, normal: nl, s_mm: s, patch: idx };
            if best.map(|(bt, _)| t < bt).unwrap_or(true) {
                best = Some((t, hit));
            }
        }
        if let Some((_, h)) = best {
            return Ok(h);
        }
        // 诊断：把"域外"与"域内求交失败"分开——两者的处理办法完全不同。
        if !self.patches.iter().any(|p| p.in_domain(u_mm, v_mm)) {
            let domains: Vec<String> = self
                .patches
                .iter()
                .map(|p| {
                    format!(
                        "[{:.1},{:.1}]×[{:.1},{:.1}]",
                        p.domain[0], p.domain[1], p.domain[2], p.domain[3]
                    )
                })
                .collect();
            bail!(
                "(u,v)=({u_mm:.2},{v_mm:.2}) 不在任何面片的定义域内（各片 domain：{}）：\
                 这个点属于别的面片，或面片 domain 太小——请核对点位来源",
                domains.join(" / ")
            );
        }
        bail!(
            "(u,v)=({u_mm:.2},{v_mm:.2}) 在面片定义域内，但局部 −Z 射线与面没有交点：\
             面片朝向反了（法向朝材料内）/ 回折面 / 面与切平面相切"
        );
    }

    /// `p` 系点 → 最近面片的有符号距离（mm）。安全门用。
    pub fn signed_distance(&self, p_p: &na::Vector3<f64>) -> Option<(f64, usize)> {
        let mut best: Option<(f64, usize)> = None;
        for (idx, p) in self.patches.iter().enumerate() {
            let Some(s) = p.s_of(p_p) else { continue };
            if best.map(|(bs, _)| s.abs() < bs.abs()).unwrap_or(true) {
                best = Some((s, idx));
            }
        }
        best
    }

    /// `p` 系点附近的单位外法向（取 `|s|` 最小的那片）。安全门绕行与切向姿态用。
    ///
    /// 只对二次隐式片有解析梯度；**Bézier 片返回 `None`**（`params` 全 0、梯度退化），
    /// 调用方按"取不到法向"处理（退回兜底法向）。
    pub fn normal_near(&self, p_p: &na::Vector3<f64>) -> Option<na::Vector3<f64>> {
        let mut best: Option<(f64, na::Vector3<f64>)> = None;
        for p in &self.patches {
            let Some(s) = p.s_of(p_p) else { continue };
            let Some(n_local) = unit_normal(&p.params, p_p) else {
                continue;
            };
            if best.map(|(bs, _)| s.abs() < bs.abs()).unwrap_or(true) {
                best = Some((s, n_local));
            }
        }
        best.map(|(_, n)| n)
    }

    /// `p` 系射线与面求交：返回 `(u_mm, v_mm, Hit)`。
    ///
    /// 视觉投影走这条：像素 → 相机射线（换到 `p` 系）→ 与面求交 → 该点的面内参数。
    /// 取 `t` 最小的片（最近的表面），并要求**入射面**（`d·∇F < 0`）。
    ///
    /// **输入输出都在 `p` 系**：`(u,v)` 与 `points[]` 是同一个坐标系，不再有 `w` 系中转。
    pub fn hit_ray(
        &self,
        origin_p: &na::Vector3<f64>,
        dir_p: &na::Vector3<f64>,
    ) -> Option<(f64, f64, Hit)> {
        let (o, d) = (*origin_p, *dir_p);
        let mut best: Option<(f64, f64, f64, Hit)> = None;
        for (idx, p) in self.patches.iter().enumerate() {
            // 两种表示各走各的求交：Bézier 用 Newton（参数反算），二次面用闭式二次方程
            let (t, u, v, n_local, hit_local, s_mm) = if p.is_bezier() {
                let Some(h) = p.hit_ray_bezier(&o, &d) else { continue };
                (h.t, h.u_mm, h.v_mm, h.n, h.p, 0.0)
            } else {
                let Some((t, pl)) = ray_hit(&p.params, &o, &d) else { continue };
                let Some(nl) = unit_normal(&p.params, &pl) else {
                    continue;
                };
                let s = signed_distance(&p.params, &pl).unwrap_or(0.0) * 1000.0;
                (t, pl.x * 1000.0, pl.y * 1000.0, nl, pl, s)
            };
            if !p.in_domain(u, v) {
                continue;
            }
            let hit = Hit { point: hit_local, normal: n_local, s_mm, patch: idx };
            if best.map(|(bt, _, _, _)| t < bt).unwrap_or(true) {
                best = Some((t, u, v, hit));
            }
        }
        best.map(|(_, u, v, h)| (u, v, h))
    }

    /// `p` 系点（**米**）→ 面内 `(u, v)`（**毫米**），取第一个"域内且求交成功"的面片。
    ///
    /// 用于"扫掠从当前位置起步"：当前位置通常就在面上，前两维就是 `(u,v)`。
    pub fn nearest_uv(&self, p_p: &na::Vector3<f64>) -> Option<(f64, f64)> {
        let (u, v) = (p_p.x * 1000.0, p_p.y * 1000.0);
        for p in &self.patches {
            if p.in_domain(u, v) && p.hit_uv(u, v).is_some() {
                return Some((u, v));
            }
        }
        None
    }

    /// 面内等距路径 + 每点外法向：参数域直线 `a → b`，逐点贴面并按法向偏移 `h_mm`。
    ///
    /// **始终落在面上**（不是空间直线），所以对曲面不会"走弦切进材料"。端点严格是
    /// 两个工艺点（`t=0/1` 就是 `point_at(a)` / `point_at(b)`），满足工序链的端点回验。
    /// 段内走线不是测地线，但偏差是**横向**的（`O(d²/8R)`），不是高度误差。
    ///
    /// 曲面上姿态必须逐点跟法向：工具 `+Z` 始终朝材料，否则铣/涂的接触角会随曲面漂。
    ///
    /// **入参 `a`/`b`/`h_mm`/`step_mm` 全毫米；返回的每个点是 `p` 系米**、法向是单位向量
    /// （`h_mm * 0.001` 把毫米偏移加到米坐标上，别在这条链上再乘 1000）。
    pub fn path_with_normals(
        &self,
        a: (f64, f64),
        b: (f64, f64),
        h_mm: f64,
        step_mm: f64,
    ) -> Result<Vec<(na::Vector3<f64>, na::Vector3<f64>)>> {
        let d = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        let n = ((d / step_mm.max(1e-3)).ceil() as usize).clamp(1, 20_000);
        let mut out = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let u = a.0 + (b.0 - a.0) * t;
            let v = a.1 + (b.1 - a.1) * t;
            let hit = self.point_at(u, v)?;
            out.push((hit.point + hit.normal * (h_mm * 0.001), hit.normal));
        }
        Ok(out)
    }

    /// 位姿：工具 `+Z` 朝材料（`−n`），绕法向转 `yaw`，可选"工具 X 沿切平面内 `axis`"。
    ///
    /// `axis = None` 时与旧公式 `R_n·Rz(yaw)·Rx(π)` **逐位一致**；给了 `axis` 就用
    /// "把 `base` 的 X 轴绕 `n` 转到 `axis` 投影方向"的最小旋转，不会重建整条姿态。
    pub fn orientation(
        n_w: &na::Vector3<f64>,
        yaw_deg: f64,
        axis_w: Option<&na::Vector3<f64>>,
    ) -> na::UnitQuaternion<f64> {
        let n = n_w.try_normalize(1e-9).unwrap_or_else(na::Vector3::z);
        let r_n = na::UnitQuaternion::rotation_between(&na::Vector3::z(), &n)
            .unwrap_or_else(|| na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI));
        let base = r_n
            * na::UnitQuaternion::from_axis_angle(&na::Vector3::z_axis(), yaw_deg.to_radians())
            * na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), std::f64::consts::PI);
        let Some(a) = axis_w else { return base };
        let Some(x_des) = (*a - n * a.dot(&n)).try_normalize(1e-6) else { return base };
        let x_cur = base * na::Vector3::x();
        // 绕 n 转到 x_des 的最小转角（atan2 形式：永远有解，且连续）
        let ang = n.dot(&x_cur.cross(&x_des)).atan2(x_cur.dot(&x_des));
        na::UnitQuaternion::from_axis_angle(&na::Unit::new_unchecked(n), ang) * base
    }
}

// ==========================================================================
// NURBS 存储 / Bézier 计算（"存在 NURBS、算在 Bézier"）
// ==========================================================================

/// 允许的最高阶次（固定数组上限：`basis` 用 `[f64; MAX_DEG+1]`）。
pub const MAX_DEG: usize = 7;

/// NURBS 片的**存储形式**（CAD 原生）。控制点是**齐次坐标** `[x·w, y·w, z·w, w]`，局部系、米。
///
/// 落盘只存这个；加载时 [`SurfPatch::compile`] 把它编译成 Bézier 段，运行时求值/求交走 Bézier。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct NurbsData {
    /// `[p, q]`：u / v 方向阶次（≤ [`MAX_DEG`]）
    pub deg: [usize; 2],
    /// u 方向节点向量，长度 = `nu + p + 1`
    pub knots_u: Vec<f64>,
    /// v 方向节点向量，长度 = `nv + q + 1`
    pub knots_v: Vec<f64>,
    /// 控制网 `(q+1)` 行 × `(p+1)` 列 → 实际 `nv × nu`，**行主序**（`ctrl[j*nu + i]`）
    pub ctrl: Vec<[f64; 4]>,
}

impl Default for NurbsData {
    fn default() -> Self {
        Self {
            deg: [3, 3],
            knots_u: Vec::new(),
            knots_v: Vec::new(),
            ctrl: Vec::new(),
        }
    }
}

impl NurbsData {
    /// 控制点列数（u 方向）。
    pub fn nu(&self) -> usize {
        self.knots_u.len().saturating_sub(self.deg[0] + 1)
    }

    /// 控制点行数（v 方向）。
    pub fn nv(&self) -> usize {
        self.knots_v.len().saturating_sub(self.deg[1] + 1)
    }

    /// u 参数域 `[knots_u[p], knots_u[nu]]`。
    pub fn u_range(&self) -> (f64, f64) {
        (
            *self.knots_u.get(self.deg[0]).unwrap_or(&0.0),
            *self.knots_u.get(self.nu()).unwrap_or(&1.0),
        )
    }

    /// v 参数域。
    pub fn v_range(&self) -> (f64, f64) {
        (
            *self.knots_v.get(self.deg[1]).unwrap_or(&0.0),
            *self.knots_v.get(self.nv()).unwrap_or(&1.0),
        )
    }
}

/// 一段 Bézier 面（**计算形式**）：由 NURBS 经节点插入提取，控制点仍是齐次（保留有理精度）。
///
/// `ub` / `vb` 是该段在 patch 局部 `(u,v)`（mm）里的范围——求交命中后用它把 `(s,t)∈[0,1]²`
/// 反算回面内坐标。
#[derive(Debug, Clone, PartialEq)]
pub struct BezierPatch {
    pub deg: [usize; 2],
    /// `(q+1)` 行 × `(p+1)` 列，行主序
    pub ctrl: Vec<[f64; 4]>,
    pub ub: [f64; 2],
    pub vb: [f64; 2],
}

/// 局部系的一次命中。
#[derive(Debug, Clone, Copy)]
pub struct HitLocal {
    /// 局部点（米）
    pub p: na::Vector3<f64>,
    /// 局部单位法向
    pub n: na::Vector3<f64>,
    /// 射线参数（米）
    pub t: f64,
    /// 面内坐标（mm）
    pub u_mm: f64,
    pub v_mm: f64,
}

/// 找节点区间（A2.1）。
fn find_span(n: usize, p: usize, u: f64, knots: &[f64]) -> usize {
    if u >= knots[n + 1] {
        return n;
    }
    if u <= knots[p] {
        return p;
    }
    let (mut lo, mut hi) = (p, n + 1);
    let mut mid = (lo + hi) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
    }
    mid
}

/// 非零基函数（A2.2）。
fn basis_funs(span: usize, u: f64, p: usize, knots: &[f64], out: &mut [f64]) {
    let mut left = [0.0_f64; MAX_DEG + 1];
    let mut right = [0.0_f64; MAX_DEG + 1];
    out[0] = 1.0;
    for j in 1..=p {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 1e-15 { out[r] / denom } else { 0.0 };
            out[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j] = saved;
    }
}

/// 一维 NURBS 求值（齐次坐标）。
fn set_eval_1d(deg: usize, knots: &[f64], ctrl: &[[f64; 4]], u: f64) -> [f64; 4] {
    let n = ctrl.len().saturating_sub(1);
    let span = find_span(n, deg, u, knots);
    let mut b = [0.0_f64; MAX_DEG + 1];
    basis_funs(span, u, deg, knots, &mut b);
    let mut out = [0.0_f64; 4];
    for i in 0..=deg {
        let c = ctrl[span + i - deg];
        for k in 0..4 {
            out[k] += b[i] * c[k];
        }
    }
    out
}

/// 齐次 → 三维（除以权重）。
fn dehomog(h: &[f64; 4]) -> na::Vector3<f64> {
    let w = h[3].abs().max(1e-12);
    na::Vector3::new(h[0] / w, h[1] / w, h[2] / w)
}

/// 二维 NURBS 求值（局部系，米）。
pub fn nurbs_eval(n: &NurbsData, u: f64, v: f64) -> na::Vector3<f64> {
    let (nu, nv) = (n.nu(), n.nv());
    if nu == 0 || nv == 0 || n.ctrl.len() < nu * nv {
        return na::Vector3::zeros();
    }
    let mut col: Vec<[f64; 4]> = Vec::with_capacity(nv);
    for j in 0..nv {
        col.push(set_eval_1d(n.deg[0], &n.knots_u, &n.ctrl[j * nu..(j + 1) * nu], u));
    }
    dehomog(&set_eval_1d(n.deg[1], &n.knots_v, &col, v))
}

/// 插入一个节点（Boehm）。
fn insert_knot_once(deg: usize, knots: &mut Vec<f64>, ctrl: &mut Vec<[f64; 4]>, u: f64) {
    let n = ctrl.len().saturating_sub(1);
    let k = find_span(n, deg, u, knots);
    let mut out: Vec<[f64; 4]> = Vec::with_capacity(ctrl.len() + 1);
    for i in 0..=n + 1 {
        if i <= k.saturating_sub(deg) {
            out.push(ctrl[i]);
        } else if i >= k + 1 {
            out.push(ctrl[i - 1]);
        } else {
            let denom = knots[i + deg] - knots[i];
            let alpha = if denom.abs() > 1e-15 { (u - knots[i]) / denom } else { 0.0 };
            let mut q = [0.0_f64; 4];
            for t in 0..4 {
                q[t] = alpha * ctrl[i][t] + (1.0 - alpha) * ctrl[i - 1][t];
            }
            out.push(q);
        }
    }
    knots.insert(k + 1, u);
    *ctrl = out;
}

/// 一维 Bézier 提取：把内部节点插到重数 = 阶次，然后按段切控制点。
///
/// 返回每段的 `(控制点[p+1], 参数下界, 参数上界)`——参数界用**原**节点向量的值。
fn bezier_segments_1d(
    deg: usize,
    knots_in: &[f64],
    ctrl_in: &[[f64; 4]],
) -> Vec<(Vec<[f64; 4]>, f64, f64)> {
    let mut knots = knots_in.to_vec();
    let mut ctrl = ctrl_in.to_vec();
    // 参数域
    let t0 = *knots_in.get(deg).unwrap_or(&0.0);
    let t1 = *knots_in.get(ctrl_in.len()).unwrap_or(&1.0);
    // 内部节点（去重）；端点各重数 deg+1，所以内部区间是 [deg+1, len-deg-1)
    let inner_lo = (deg + 1).min(knots_in.len());
    let inner_hi = knots_in.len().saturating_sub(deg + 1);
    let mut internal: Vec<f64> = Vec::new();
    for &u in knots_in.iter().take(inner_hi).skip(inner_lo) {
        if internal.last().map(|v| (v - u).abs() > 1e-12).unwrap_or(true) {
            internal.push(u);
        }
    }
    for &u in &internal {
        let mult = knots.iter().filter(|v| (**v - u).abs() < 1e-12).count();
        for _ in mult..deg {
            insert_knot_once(deg, &mut knots, &mut ctrl, u);
        }
    }
    let mut bounds: Vec<f64> = Vec::with_capacity(internal.len() + 2);
    bounds.push(t0);
    bounds.extend(internal.iter().copied());
    bounds.push(t1);
    let nseg = bounds.len() - 1;
    let mut out = Vec::with_capacity(nseg);
    for s in 0..nseg {
        let start = s * deg;
        if start + deg >= ctrl.len() {
            break;
        }
        out.push((ctrl[start..start + deg + 1].to_vec(), bounds[s], bounds[s + 1]));
    }
    out
}

/// NURBS → 一组 Bézier 段（张量积：先 u 后 v）。
///
/// 步数固定、无浮点病态；单测里与 [`nurbs_eval`] 对比到 `1e-12` 即证明提取正确。
pub fn compile_nurbs(n: &NurbsData) -> Result<Vec<BezierPatch>> {
    let (pu, qv) = (n.deg[0], n.deg[1]);
    ensure!(
        pu <= MAX_DEG && qv <= MAX_DEG,
        "NURBS 阶次 ({pu},{qv}) 超过上限 {MAX_DEG}"
    );
    let (nu, nv) = (n.nu(), n.nv());
    ensure!(nu > pu && nv > qv, "NURBS 节点向量太短（nu={nu}, nv={nv}）");
    ensure!(
        n.ctrl.len() == nu * nv,
        "NURBS 控制点数 {} ≠ nu·nv = {}·{}",
        n.ctrl.len(),
        nu,
        nv
    );
    // 1) u 方向：每行提段（段数/边界对所有行相同）
    let mut row_segs: Vec<Vec<(Vec<[f64; 4]>, f64, f64)>> = Vec::with_capacity(nv);
    for j in 0..nv {
        row_segs.push(bezier_segments_1d(pu, &n.knots_u, &n.ctrl[j * nu..(j + 1) * nu]));
    }
    let nseg_u = row_segs.first().map(|r| r.len()).unwrap_or(0);
    ensure!(nseg_u > 0, "NURBS 在 u 方向没有可行段");
    // 2) 对每个 u 段：把该段每行的控制点组成子网格，在 v 方向提段
    let mut out = Vec::new();
    for su in 0..nseg_u {
        // 子网格：cols[i] = 该 u 段第 i 个控制点、跨所有 v 行
        let mut cols: Vec<Vec<[f64; 4]>> = Vec::with_capacity(pu + 1);
        for i in 0..=pu {
            let mut col = Vec::with_capacity(nv);
            for j in 0..nv {
                let seg = &row_segs[j][su];
                col.push(seg.0.get(i).copied().unwrap_or([0.0; 4]));
            }
            cols.push(col);
        }
        // v 方向：对每列提段（段数应一致）
        let mut col_segs: Vec<Vec<(Vec<[f64; 4]>, f64, f64)>> = Vec::with_capacity(pu + 1);
        for col in &cols {
            col_segs.push(bezier_segments_1d(qv, &n.knots_v, col));
        }
        let nseg_v = col_segs.first().map(|r| r.len()).unwrap_or(0);
        for sv in 0..nseg_v {
            let mut ctrl = Vec::with_capacity((pu + 1) * (qv + 1));
            for j in 0..=qv {
                for i in 0..=pu {
                    ctrl.push(col_segs[i][sv].0.get(j).copied().unwrap_or([0.0; 4]));
                }
            }
            // **参数界必须用节点参数值**（0..1 区间），不是控制点 xy：
            // 上层 `SurfPatch::compile` 用 `u_range()`/`v_range()`（参数）把它线性映射到
            // `domain` 的 mm 范围。给物理 xy（几百 mm）会被 `clamp(0,1)` 压到两端，
            // 所有段叠在一起 —— 多段面（CAD NURBS / 全局拟合）的形状和范围会完全错。
            let u_lo = row_segs[0][su].1;
            let u_hi = row_segs[0][su].2;
            let v_lo = col_segs[0][sv].1;
            let v_hi = col_segs[0][sv].2;
            out.push(BezierPatch {
                deg: [pu, qv],
                ctrl,
                ub: [u_lo, u_hi],
                vb: [v_lo, v_hi],
            });
        }
    }
    Ok(out)
}

/// Bernstein 基（`s∈[0,1]`）。
fn bernstein(deg: usize, s: f64) -> [f64; MAX_DEG + 1] {
    let mut b = [0.0_f64; MAX_DEG + 1];
    let mut binom = 1.0_f64; // C(deg, 0)
    for i in 0..=deg {
        if i > 0 {
            binom = binom * (deg - i + 1) as f64 / i as f64;
        }
        b[i] = binom * s.powi(i as i32) * (1.0 - s).powi((deg - i) as i32);
    }
    b
}

/// 有理 Bézier 求值（局部系，米）。
pub fn bezier_eval(bp: &BezierPatch, s: f64, t: f64) -> na::Vector3<f64> {
    let (pu, qv) = (bp.deg[0], bp.deg[1]);
    let bu = bernstein(pu, s.clamp(-0.2, 1.2));
    let bv = bernstein(qv, t.clamp(-0.2, 1.2));
    let mut h = [0.0_f64; 4];
    for j in 0..=qv {
        for i in 0..=pu {
            let wgt = bu[i] * bv[j];
            let c = bp.ctrl[j * (pu + 1) + i];
            for k in 0..4 {
                h[k] += wgt * c[k];
            }
        }
    }
    dehomog(&h)
}

/// 参数方向的数值导数（中心差分；对法向与 Newton 足够）。
fn bezier_deriv(bp: &BezierPatch, s: f64, t: f64) -> (na::Vector3<f64>, na::Vector3<f64>) {
    let h = 1e-5;
    let su = (bezier_eval(bp, s + h, t) - bezier_eval(bp, s - h, t)) / (2.0 * h);
    let sv = (bezier_eval(bp, s, t + h) - bezier_eval(bp, s, t - h)) / (2.0 * h);
    (su, sv)
}

/// 单位法向（`S_s × S_t`，朝外为正）。
pub fn bezier_normal(bp: &BezierPatch, s: f64, t: f64) -> Option<na::Vector3<f64>> {
    let (su, sv) = bezier_deriv(bp, s, t);
    su.cross(&sv).try_normalize(1e-12)
}

/// 从 `(u_mm, v_mm)` 沿 **−Z** 打射线求交（与二次面的口径一致）。
impl SurfPatch {
    /// NURBS/Bézier 片是否已就绪。
    pub fn is_bezier(&self) -> bool {
        !self.bezier.is_empty()
    }

    /// 把 `nurbs` 编译成 `bezier`（幂等；没有 NURBS 时什么都不做）。
    ///
    /// 编译后把各段的 `ub` / `vb` 从**节点参数值**线性映射到 `domain` 的 **mm** 范围——
    /// 这样上层"`(u,v)` 是毫米"的口径对 Bézier 与二次面完全一致，`op.rs` 不用区分表示。
    pub fn compile(&mut self) -> Result<()> {
        if let Some(n) = &self.nurbs {
            if self.bezier.is_empty() {
                // 定义域必须**递增**：下面的 mm 映射用 `domain[1] − domain[0]` 当长度，
                // 逆序会得到负长度、把所有 `ub` 压到 `domain[0]`，整片永不命中且不报错。
                // （`in_domain` 能容忍逆序是它的实现细节，别拿它当"逆序合法"的依据。）
                ensure!(
                    self.domain[1] > self.domain[0] && self.domain[3] > self.domain[2],
                    "面片定义域必须递增：domain={:?}（要求 u0<u1、v0<v1；逆序 domain 不支持）",
                    self.domain
                );
                let mut segs = compile_nurbs(n)?;
                let (ur0, ur1) = n.u_range();
                let (vr0, vr1) = n.v_range();
                let (dulen, dvlen) = (
                    self.domain[1] - self.domain[0],
                    self.domain[3] - self.domain[2],
                );
                let to_mm = |x: f64, a0: f64, a1: f64, b0: f64, blen: f64| {
                    let t = ((x - a0) / (a1 - a0).max(1e-12)).clamp(0.0, 1.0);
                    b0 + t * blen
                };
                for bp in &mut segs {
                    let (u_lo, u_hi) = (bp.ub[0], bp.ub[1]);
                    let (v_lo, v_hi) = (bp.vb[0], bp.vb[1]);
                    bp.ub = [
                        to_mm(u_lo, ur0, ur1, self.domain[0], dulen),
                        to_mm(u_hi, ur0, ur1, self.domain[0], dulen),
                    ];
                    bp.vb = [
                        to_mm(v_lo, vr0, vr1, self.domain[2], dvlen),
                        to_mm(v_hi, vr0, vr1, self.domain[2], dvlen),
                    ];
                }
                self.bezier = segs;
            }
        }
        Ok(())
    }

    /// Bézier 形式的射线求交：逐片 Newton（含网格兜底），取最小正根。
    fn hit_ray_bezier(&self, o: &na::Vector3<f64>, d: &na::Vector3<f64>) -> Option<HitLocal> {
        let mut best: Option<HitLocal> = None;
        for bp in &self.bezier {
            if let Some(h) = bezier_hit(bp, o, d) {
                if best.map(|b| h.t < b.t).unwrap_or(true) {
                    best = Some(h);
                }
            }
        }
        best
    }

    /// Bézier 片在局部点上的有符号距离（mm）：先求最近参数，再取法向投影。
    fn s_of_bezier(&self, p: &na::Vector3<f64>) -> Option<f64> {
        let mut best: Option<f64> = None;
        for bp in &self.bezier {
            let (s, t) = bezier_nearest(bp, p);
            let q = bezier_eval(bp, s, t);
            let Some(n) = bezier_normal(bp, s, t) else { continue };
            let s_mm = (q - p).dot(&n) * 1000.0;
            if best.map(|b: f64| s_mm.abs() < b.abs()).unwrap_or(true) {
                best = Some(s_mm);
            }
        }
        best
    }
}

/// 单片的射线求交：Newton（3×3）+ 多初值兜底。
fn bezier_hit(bp: &BezierPatch, o: &na::Vector3<f64>, d: &na::Vector3<f64>) -> Option<HitLocal> {
    // 初值：片中心 + 3×3 网格
    let seeds: [[f64; 2]; 10] = [
        [0.5, 0.5],
        [0.2, 0.2],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.8, 0.8],
        [0.5, 0.2],
        [0.5, 0.8],
        [0.2, 0.5],
        [0.8, 0.5],
        [0.35, 0.65],
    ];
    for seed in seeds {
        let (mut s, mut t) = (seed[0], seed[1]);
        let mut tau = (bezier_eval(bp, s, t) - o).dot(d);
        let mut ok = true;
        for _ in 0..14 {
            let p = bezier_eval(bp, s, t);
            let (su, sv) = bezier_deriv(bp, s, t);
            let f = p - o - d * tau;
            let jac = na::Matrix3::from_columns(&[su, sv, -d]);
            let Some(delta) = jac.lu().solve(&(-f)) else {
                ok = false;
                break;
            };
            s += delta[0];
            t += delta[1];
            tau += delta[2];
            if !(-0.05..=1.05).contains(&s) || !(-0.05..=1.05).contains(&t) {
                ok = false;
                break;
            }
            if delta.norm() < 1e-10 {
                break;
            }
        }
        if !ok {
            continue;
        }
        let p = bezier_eval(bp, s, t);
        if (p - o - d * tau).norm() > 1e-6 || tau <= 1e-9 {
            continue;
        }
        let Some(n) = bezier_normal(bp, s, t) else { continue };
        if d.dot(&n) >= 0.0 {
            continue; // 出射面
        }
        let u_mm = bp.ub[0] + s.clamp(0.0, 1.0) * (bp.ub[1] - bp.ub[0]);
        let v_mm = bp.vb[0] + t.clamp(0.0, 1.0) * (bp.vb[1] - bp.vb[0]);
        return Some(HitLocal { p, n, t: tau, u_mm, v_mm });
    }
    None
}

/// 最近参数（2×2 Newton）。
fn bezier_nearest(bp: &BezierPatch, p: &na::Vector3<f64>) -> (f64, f64) {
    let (mut s, mut t) = (0.5_f64, 0.5_f64);
    for _ in 0..12 {
        let q = bezier_eval(bp, s, t);
        let (su, sv) = bezier_deriv(bp, s, t);
        let r = q - p;
        let f0 = r.dot(&su);
        let f1 = r.dot(&sv);
        let (a, b, c) = (su.dot(&su), su.dot(&sv), sv.dot(&sv));
        let det = a * c - b * b;
        if det.abs() < 1e-18 {
            break;
        }
        let ds = (-f0 * c + f1 * b) / det;
        let dt = (-f1 * a + f0 * b) / det;
        s = (s + ds).clamp(0.0, 1.0);
        t = (t + dt).clamp(0.0, 1.0);
        if ds.abs() + dt.abs() < 1e-12 {
            break;
        }
    }
    (s, t)
}

// ==========================================================================
// 拟合
// ==========================================================================


/// 拟合结果（`params` 已归一化，`fit` 已填）。
pub struct Fitted {
    pub params: [f64; PARAM_LEN],
    pub fit: FitStat,
}

/// 用一批 `w` 系点拟合一片面：平面走 PCA，其余先代数 SVD 再几何精修。
///
/// `source` 只写进 `FitStat`（`probe` / `cad` / `depth`），不参与数学。
pub fn fit_patch(
    points_w: &[na::Vector3<f64>],
    frame: [f64; 7],
    source: &str,
) -> Result<Fitted> {
    ensure!(points_w.len() >= 3, "拟合面片至少要 3 个点（给了 {}）", points_w.len());
    let mut fr = crate::public::geom::pose7_to_iso(&frame)?;
    fr.translation.vector *= 0.001; // `frame` 是 mm、`points_w` 是米：这里把局部系原点换到米
    let inv = fr.inverse();
    let local: Vec<na::Vector3<f64>> = points_w
        .iter()
        .map(|p| inv.transform_point(&na::Point3::from(*p)).coords)
        .collect();

    // ---- 平面判据：**协方差特征值的比值** `λ0/λ1 < 5e-4` ----
    // `λ0` = 法向方差（厚度² 量级）、`λ1` = 面内次小方差（展开² 量级）。
    // 开根号后等价于"**厚度 / 展开 < 0.0224**"，而不是"< 5e-4"——按后者理解会小 45 倍，
    // 把本该按平面处理的点云逼进二次面拟合（多 4 个自由度、更容易过拟合）。
    // 这个比值就是 `ε = d²κ/8` 的代理：该量级下"当平面处理"的误差在 0.1mm 以下。
    if let Some((n, s)) = planarity(&local) {
        let mut params = [0.0; PARAM_LEN];
        params[6] = n.x;
        params[7] = n.y;
        params[8] = n.z;
        params[9] = -n.dot(&s);
        normalize(&mut params)?;
        let stat = residual_stat(&params, &local, source, true);
        return Ok(Fitted { params, fit: stat });
    }

    // ---- 代数初值：SVD 最小右奇异向量 ----
    // 9 点是**分片**拟合的门：非平面（二次面）一片要 10 个参数，9 点才刚够定出代数初值。
    // 整面入口（`surface_scan::from_points`）的 3 点门是"单片二次面"的下限，两者不是一回事；
    // 平面分支（上面的 PCA）也只要 3 点。
    ensure!(
        local.len() >= 9,
        "非平面面片至少需要 9 个点（当前 {}）：这里按分片拟合，每片至少 9 点；\
         单片二次面只要 3 点（整面入口），平面分支也只要 3 点。请多示教/多采样，或改用平面",
        local.len()
    );
    let mut m = na::DMatrix::<f64>::zeros(local.len(), PARAM_LEN);
    for (i, p) in local.iter().enumerate() {
        m[(i, 0)] = p.x * p.x;
        m[(i, 1)] = p.y * p.y;
        m[(i, 2)] = p.z * p.z;
        m[(i, 3)] = 2.0 * p.x * p.y;
        m[(i, 4)] = 2.0 * p.x * p.z;
        m[(i, 5)] = 2.0 * p.y * p.z;
        m[(i, 6)] = p.x;
        m[(i, 7)] = p.y;
        m[(i, 8)] = p.z;
        m[(i, 9)] = 1.0;
    }
    let svd = m.svd(true, true);
    let v_t = svd.v_t.context("代数拟合：SVD 没有返回 Vᵀ")?;
    let last = v_t.nrows() - 1;
    let mut params = [0.0; PARAM_LEN];
    for j in 0..PARAM_LEN {
        params[j] = v_t[(last, j)];
    }
    normalize(&mut params)?;

    // ---- 几何精修：点到面距离的阻尼 Gauss-Newton ----
    let (params, converged) = refine(&params, &local);
    let stat = residual_stat(&params, &local, source, converged);
    Ok(Fitted { params, fit: stat })
}

/// 平面判定：返回 `(单位法向, 平面上一点)`；不接近平面时 `None`。
fn planarity(points: &[na::Vector3<f64>]) -> Option<(na::Vector3<f64>, na::Vector3<f64>)> {
    if points.len() < 3 {
        return None;
    }
    let n = points.len() as f64;
    let c = points.iter().fold(na::Vector3::zeros(), |a, p| a + p) / n;
    let mut cov = na::Matrix3::<f64>::zeros();
    for p in points {
        let d = p - c;
        cov += d * d.transpose();
    }
    let cov = cov / n;
    let e = cov.symmetric_eigen();
    let mut idx: [usize; 3] = [0, 1, 2];
    idx.sort_by(|&a, &b| e.eigenvalues[a].partial_cmp(&e.eigenvalues[b]).unwrap_or(std::cmp::Ordering::Equal));
    let (l0, l1) = (e.eigenvalues[idx[0]].max(0.0), e.eigenvalues[idx[1]].max(0.0));
    // 最小主方向是法向；`λ0/λ1 < 5e-4` 视为平面。
    // ⚠ 这是**方差比**，等价于"厚度/展开 < 0.0224"（开根号），不是"厚度/展开 < 5e-4"。
    if l1 <= 1e-18 || l0 / l1 > 5e-4 {
        return None;
    }
    let nrm = na::Vector3::new(e.eigenvectors[(0, idx[0])], e.eigenvectors[(1, idx[0])], e.eigenvectors[(2, idx[0])]);
    Some((nrm.try_normalize(1e-12)?, c))
}

/// 点到面的 RMS（米）——line search 的接受判据。
fn rms_m(params: &[f64; PARAM_LEN], pts: &[na::Vector3<f64>]) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for x in pts {
        if let Some(s) = signed_distance(params, x) {
            sum += s * s;
            n += 1;
        }
    }
    if n == 0 {
        f64::INFINITY
    } else {
        (sum / n as f64).sqrt()
    }
}

/// 阻尼 GN + 回溯 line search：最小化 `Σ (F/|∇F|)²`。
///
/// 参数非唯一（`F` 与 `λF` 同面），所以每步归一化；归一化会让"解向量"与"参数尺度"不同步，
/// 单靠阻尼仍可能发散——因此每次候选解都要**残差真的下降**才接受，否则步长减半重试。
fn refine(start: &[f64; PARAM_LEN], pts: &[na::Vector3<f64>]) -> ([f64; PARAM_LEN], bool) {
    let mut p = *start;
    let mut cur = rms_m(&p, pts);
    let mut converged = false;
    for _ in 0..40 {
        let mut jtj = na::DMatrix::<f64>::zeros(PARAM_LEN, PARAM_LEN);
        let mut jtr = na::DVector::<f64>::zeros(PARAM_LEN);
        for x in pts {
            let g = grad(&p, x);
            let gn = g.norm();
            if gn < 1e-12 {
                continue;
            }
            let r = eval(&p, x) / gn;
            // ∂F/∂params
            let row = [
                x.x * x.x,
                x.y * x.y,
                x.z * x.z,
                2.0 * x.x * x.y,
                2.0 * x.x * x.z,
                2.0 * x.y * x.z,
                x.x,
                x.y,
                x.z,
                1.0,
            ];
            for i in 0..PARAM_LEN {
                for j in 0..PARAM_LEN {
                    jtj[(i, j)] += row[i] * row[j];
                }
                jtr[i] += row[i] * r;
            }
        }
        // Marquardt 相对阻尼：每个参数方向按**自身**量级缩放。
        // 用绝对阻尼（`scale·1e-9`）会压死小量级方向（`x²` 与 `x` 差两个数量级），
        // 表现为"残差停在 0.1mm 下不去"。
        let lambda = 1e-6_f64;
        for i in 0..PARAM_LEN {
            let d = jtj[(i, i)].abs();
            jtj[(i, i)] = d * (1.0 + lambda) + 1e-18;
        }
        let Some(mut delta) = jtj.lu().solve(&(-jtr)) else {
            break;
        };
        let mut accepted = false;
        for _ in 0..10 {
            let mut cand = p;
            for i in 0..PARAM_LEN {
                cand[i] += delta[i];
            }
            if normalize(&mut cand).is_err() {
                delta *= 0.5;
                continue;
            }
            let r = rms_m(&cand, pts);
            if r <= cur {
                let step = delta.norm();
                p = cand;
                cur = r;
                accepted = true;
                if step < 1e-13 || cur < 1e-12 {
                    converged = true;
                }
                break;
            }
            delta *= 0.5;
        }
        if !accepted || converged {
            break;
        }
    }
    (p, converged)
}

/// 残差统计（`rms` / 主体 `rms` / 分位 / 离群率 / `max` / `cond` 用 `JᵀJ` 的条件数近似）。
fn residual_stat(
    params: &[f64; PARAM_LEN],
    pts: &[na::Vector3<f64>],
    source: &str,
    fitted: bool,
) -> FitStat {
    let mut e: Vec<f64> = Vec::with_capacity(pts.len());
    for x in pts {
        if let Some(s) = signed_distance(params, x) {
            // 保留符号：偏置（`mean_signed_mm`）只能从符号看出来
            e.push(s * 1000.0);
        }
    }
    let summary = ResidSummary::from_signed(e, REJECT_MM);
    FitStat {
        n: summary.n,
        cond: cond_of(params, pts),
        source: source.to_string(),
        fitted,
        ..FitStat::default()
    }
    .with_summary(summary)
}

/// 用"点到面距离"对参数的条件数（简化：参数相关矩阵的秩估计）。
fn cond_of(params: &[f64; PARAM_LEN], pts: &[na::Vector3<f64>]) -> f64 {
    let mut jtj = na::DMatrix::<f64>::zeros(PARAM_LEN, PARAM_LEN);
    for x in pts {
        let row = [
            x.x * x.x,
            x.y * x.y,
            x.z * x.z,
            2.0 * x.x * x.y,
            2.0 * x.x * x.z,
            2.0 * x.y * x.z,
            x.x,
            x.y,
            x.z,
            1.0,
        ];
        for i in 0..PARAM_LEN {
            for j in 0..PARAM_LEN {
                jtj[(i, j)] += row[i] * row[j];
            }
        }
    }
    let e = jtj.symmetric_eigen().eigenvalues;
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for v in e.iter() {
        if *v > 1e-18 {
            lo = lo.min(*v);
        }
        hi = hi.max(*v);
    }
    let _ = params;
    if lo.is_finite() && lo > 0.0 { hi / lo } else { f64::INFINITY }
}

// ==========================================================================
// 配准
// ==========================================================================

/// 三点及以上刚体配准（Kabsch）：求 `T` 使 `T · src[i] ≈ dst[i]`（都是 `w` 系/`p` 系的米）。
///
/// 返回 `(位姿, 平移残差 rms_mm, 旋转残差 deg)`。少于 3 点或点共线时报错。
pub fn register(
    src: &[na::Vector3<f64>],
    dst: &[na::Vector3<f64>],
) -> Result<(na::Isometry3<f64>, f64, f64)> {
    ensure!(src.len() == dst.len(), "配准：两组点数不一致");
    ensure!(src.len() >= 3, "配准至少要 3 个点（给了 {}）", src.len());
    let n = src.len() as f64;
    let cs = src.iter().fold(na::Vector3::zeros(), |a, p| a + p) / n;
    let cd = dst.iter().fold(na::Vector3::zeros(), |a, p| a + p) / n;
    let mut h = na::Matrix3::<f64>::zeros();
    for (a, b) in src.iter().zip(dst.iter()) {
        h += (a - cs) * (b - cd).transpose();
    }
    let svd = h.svd(true, true);
    let (u, v_t) = (svd.u.context("配准：SVD 失败 (U)")?, svd.v_t.context("配准：SVD 失败 (Vᵀ)")?);
    let v = v_t.transpose();
    let mut r = v * u.transpose();
    if r.determinant() < 0.0 {
        // 镜像：翻最后一个奇异向量（等价于让 det = +1）
        let mut vv = v;
        for i in 0..3 {
            vv[(i, 2)] = -vv[(i, 2)];
        }
        r = vv * u.transpose();
    }
    let rot = na::UnitQuaternion::from_rotation_matrix(&na::Rotation3::from_matrix_unchecked(r));
    let trans = cd - rot * cs;
    let iso = na::Isometry3::from_parts(na::Translation3::from(trans), rot);
    // 残差只报平移（点集配准没有逐点姿态，旋转残差留 0；调用方另用 ±0.05° 的总量判据）
    let mut sum = 0.0;
    for (a, b) in src.iter().zip(dst.iter()) {
        let q = iso.transform_point(&na::Point3::from(*a)).coords;
        sum += (q - b).norm_squared();
    }
    let rms_mm = (sum / n).sqrt() * 1000.0;
    Ok((iso, rms_mm, 0.0))
}

// ==========================================================================
// 单测
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> na::Vector3<f64> {
        na::Vector3::new(x, y, z)
    }

    fn obs(kind: &str, u: f64, vv: f64, r: f64, h: f64, frames: usize) -> Obstacle {
        Obstacle {
            id: format!("p{}-{}", u as i64, vv as i64),
            kind: kind.to_string(),
            u_mm: u,
            v_mm: vv,
            r_mm: r,
            r_mask_mm: r + 2.0,
            h_mm: h,
            h_eff_mm: if h > 0.0 { h + 2.5 } else { 2.5 },
            frames,
            ..Default::default()
        }
    }

    /// 圆柱距离场：体内为负、正上方/侧向为正；`flush`（齐平）不构成阻挡。
    #[test]
    fn obstacle_sdf_inside_negative_and_flush_transparent() {
        let o = obs("raised", 10.0, 0.0, 3.0, 3.0, 10);
        // 体内（z=1，顶面 5.5）：最近边界是底面 1mm → −1
        let s = o.signed_distance_mm(10.0, 0.0, 1.0);
        assert!((s + 1.0).abs() < 1e-9, "s={s}");
        // 顶面上方 1.5mm（z=7）：到顶面 1.5
        let s = o.signed_distance_mm(10.0, 0.0, 7.0);
        assert!((s - 1.5).abs() < 1e-9, "s={s}");
        // 侧向：x=20 → 面内距 10，减半径 3 = 7
        let s = o.signed_distance_mm(20.0, 0.0, 0.0);
        assert!((s - 7.0).abs() < 1e-9, "s={s}");
        // 底面圆心是边界：s = 0
        assert!(o.signed_distance_mm(10.0, 0.0, 0.0).abs() < 1e-9);
        // 齐平件：站在面上方 1mm 时不应被判成"体内"
        let f = obs("flush", 10.0, 0.0, 3.0, 0.0, 10);
        assert!(f.signed_distance_mm(10.0, 0.0, 1.0) > 0.0);
        assert_eq!(f.blocking_height_mm(), 0.0);
    }

    /// 跨批合并：2mm + 半径 35%，高度取大（安全侧）。
    #[test]
    fn merge_obstacles_by_distance_and_radius() {
        let mut base = vec![obs("raised", 10.0, 10.0, 3.0, 3.0, 1)];
        let add = vec![obs("raised", 10.5, 10.0, 3.1, 4.0, 3)];
        let (n_new, n_dup, max_dup) = merge_obstacles(&mut base, &add, 2.0, 0.35);
        assert_eq!((n_new, n_dup), (0, 1));
        assert!((max_dup - 0.5).abs() < 1e-9);
        assert!((base[0].u_mm - 10.375).abs() < 1e-9);
        assert_eq!(base[0].frames, 4);
        // 高度取大
        assert!((base[0].h_mm - 4.0).abs() < 1e-9);

        // 半径差 100% > 35%：不合并
        let add = vec![obs("raised", 10.5, 10.0, 6.2, 3.0, 1)];
        let (n_new, n_dup, _) = merge_obstacles(&mut base, &add, 2.0, 0.35);
        assert_eq!((n_new, n_dup), (1, 0));
        assert_eq!(base.len(), 2);
    }

    /// 洞内虚拟点：环带是什么面，洞内就补成什么面；二次项必须被拟出来（曲面上平面外推不够）。
    #[test]
    fn hole_fill_matches_local_surface() {
        // 1) 平面
        let mut ring = Vec::new();
        for k in 0..12 {
            let th = (k as f64) * std::f64::consts::TAU / 12.0;
            let (u, v) = (10.0 + 6.0 * th.cos(), 5.0 + 6.0 * th.sin());
            ring.push((u, v, 12.0 + 0.1 * u - 0.2 * v));
        }
        let pts = fill_hole_points((10.0, 5.0), 4.0, &ring, 2.0);
        assert!(!pts.is_empty());
        for &(u, v, z) in &pts {
            let want = 12.0 + 0.1 * u - 0.2 * v;
            assert!((z - want).abs() < 1e-6, "z {z} vs {want} at ({u},{v})");
        }
        // 2) 二次曲面：z = 5 + 0.1u + 0.02u² − 0.03uv + 0.01v²
        let quad = |u: f64, v: f64| 5.0 + 0.1 * u + 0.02 * u * u - 0.03 * u * v + 0.01 * v * v;
        let mut ring2 = Vec::new();
        for k in 0..20 {
            let th = (k as f64) * std::f64::consts::TAU / 20.0;
            for &rad in &[14.0, 20.0] {
                let (u, v) = (rad * th.cos(), rad * th.sin());
                ring2.push((u, v, quad(u, v)));
            }
        }
        let pts2 = fill_hole_points((0.0, 0.0), 10.0, &ring2, 2.0);
        assert!(!pts2.is_empty(), "二次环带应能生成虚拟点");
        for &(u, v, z) in &pts2 {
            assert!((z - quad(u, v)).abs() < 1e-6, "二次面 z {z} vs {} at ({u},{v})", quad(u, v));
        }
        // 3) 共线环带（3 点同一直线）→ 病态，拒绝
        let bad = vec![(0.0, 0.0, 1.0), (10.0, 0.0, 2.0), (20.0, 0.0, 3.0)];
        assert!(fill_hole_points((0.0, 0.0), 4.0, &bad, 2.0).is_empty());
        // 4) 环带太少
        assert!(fill_hole_points((0.0, 0.0), 4.0, &bad[..2], 2.0).is_empty());
    }

    /// 障碍存 `p` 系，所以换件只换 `t_b_p_now` 一个矩阵：首件时它与 `t_b_p` 重合，
    /// `(u,v)` 与 `h` 一个数不动（与 `points[]` 同一条口径）。
    #[test]
    fn obstacles_share_points_frame_across_part_change() {
        let s = Surface::plane(identity_pose7(), 0.0, "s", "p");
        let m = s.t_b_p_now().expect("首件应能给出 p → b");
        // 首件：t_b_w_now 为空 → M = t_b_p（单位阵）
        assert!(m.0.translation.vector.norm() < 1e-12);
        let o = obs("raised", 42.0, 18.0, 3.5, 3.0, 5);
        // 障碍几何是 p 系常量，不随 M 变化
        assert!((o.u_mm - 42.0).abs() < 1e-12);
        assert!((o.d_uv_mm(42.0, 18.0)).abs() < 1e-12);
    }

    /// 45° 斜平面（坐标是**米**）：`F(0,0,0) = −0.053`（面在 x+z=53mm 处）、法向 `(0.7071,0,0.7071)`。
    #[test]
    fn oblique_plane_eval_and_normal() {
        let p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7071, 0.0, 0.7071, -0.053];
        assert!((eval(&p, &v(0.0, 0.0, 0.0)) + 0.053).abs() < 1e-9);
        assert!(eval(&p, &v(0.075, 0.0, 0.0)).abs() < 0.001);
        let n = unit_normal(&p, &v(0.075, 0.0, 0.0)).unwrap();
        assert!((n.x - 0.7071).abs() < 1e-3 && (n.z - 0.7071).abs() < 1e-3);
        // 有符号距离：原点处朝内 53mm（`s` 是米，×1000 得 mm）
        let s = signed_distance(&p, &v(0.0, 0.0, 0.0)).unwrap() * 1000.0;
        assert!((s + 53.0).abs() < 0.01, "s={s}");
    }

    /// 柱面：一条射线有两个正根，必须取入射根（前壁），不能取后壁。
    #[test]
    fn cylinder_ray_takes_entering_root() {
        // 轴沿 z、R=50mm、圆心在原点：F = x²+y²−R²（坐标是**米**，所以 c = −0.05²）
        let mut p = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0025];
        normalize(&mut p).unwrap();
        // 从 (100mm,0,0) 向 −x 打：应命中 x=+50mm（前壁），不是 x=−50mm（后壁）
        let (t, hit) = ray_hit(&p, &v(0.1, 0.0, 0.0), &v(-1.0, 0.0, 0.0)).expect("应有交点");
        assert!((t * 1000.0 - 50.0).abs() < 1e-6, "t={}", t * 1000.0);
        assert!((hit.x * 1000.0 - 50.0).abs() < 1e-6);
    }

    /// 平面 patch：`(u,v)` 求交得到 `z = z_mm`，且 `s = 0`。
    #[test]
    fn plane_patch_hits_at_z() {
        let p = SurfPatch::plane(identity_pose7(), -96.44);
        let (pt, n, s, t) = p.hit_uv(12.0, -8.0).expect("平面求交");
        assert!((pt.z * 1000.0 + 96.44).abs() < 1e-6);
        assert!((pt.x * 1000.0 - 12.0).abs() < 1e-9);
        assert!((s).abs() < 1e-6);
        assert!((n.z - 1.0).abs() < 1e-12);
        assert!((t * 1000.0 - 96.44).abs() < 1e-6);
    }

    /// `z_mm = 0`：面与切平面重合（工作面就是基准面，现场最常见），射线根是 `t = 0`，也必须命中。
    #[test]
    fn plane_patch_hits_at_zero_height() {
        let p = SurfPatch::plane(identity_pose7(), 0.0);
        let (pt, n, s, t) = p.hit_uv(424.42, 331.25).expect("零高度平面也应能反求");
        assert!((pt.x * 1000.0 - 424.42).abs() < 1e-9);
        assert!((pt.y * 1000.0 - 331.25).abs() < 1e-9);
        assert!(pt.z.abs() < 1e-12);
        assert!(s.abs() < 1e-6);
        assert!((n.z - 1.0).abs() < 1e-12);
        assert!(t.abs() < 1e-12);
    }

    /// 整张面（`Surface::plane`）上求点——现场 `process_targets.json` 就是这种形状。
    #[test]
    fn point_at_on_zero_height_surface() {
        let s = Surface::plane(identity_pose7(), 0.0, "s1", "p1");
        let h = s.point_at(424.42, 331.25).expect("应能求点");
        assert!((h.point.x - 0.42442).abs() < 1e-9);
        assert!((h.point.y - 0.33125).abs() < 1e-9);
        assert!(h.point.z.abs() < 1e-12);
        assert!((h.normal.z - 1.0).abs() < 1e-12);
    }

    /// 域外要报"域外"并给各片 domain，不能和"域内求交失败"混成一句话。
    #[test]
    fn point_at_out_of_domain_says_so() {
        let s = Surface::plane(identity_pose7(), 0.0, "s1", "p1");
        let e = s.point_at(5000.0, 0.0).unwrap_err().to_string();
        assert!(e.contains("不在任何面片的定义域内"), "{e}");
        assert!(e.contains("[-1000.0,1000.0]"), "{e}");
    }

    /// 换件：`t_b_w_now` 让"建面时那套点"整体搬到新工件位置（位置 + 倾斜一起）。
    #[test]
    fn t_b_p_now_follows_work_pose() {
        let mut s = Surface::plane(identity_pose7(), 0.0, "s", "p");
        // 首件：`t_b_p_now` 就是 `t_b_p`
        let a = s.t_b_p_now().unwrap();
        assert!(a.translation().norm() < 1e-9);
        // 工件沿 +X 挪 30mm、绕 Z 转 10°
        let d = na::Isometry3::from_parts(
            na::Translation3::new(30.0, 0.0, 0.0),
            na::UnitQuaternion::from_axis_angle(&na::Vector3::z_axis(), 10f64.to_radians()),
        );
        s.t_b_w_now = Some(crate::vision::iso_to_pose7(&d));
        let b = s.t_b_p_now().unwrap();
        assert!((b.translation() - na::Vector3::new(30.0, 0.0, 0.0)).norm() < 1e-9);
        let x = b.rotation() * na::Vector3::x();
        let want = na::Vector3::new(
            10f64.to_radians().cos(),
            10f64.to_radians().sin(),
            0.0,
        );
        assert!((x - want).norm() < 1e-9);
    }

    /// 换件解算的往返：工件按已知刚体挪动，Kabsch（`register`）应解回同一个位姿。
    #[test]
    fn work_pose_roundtrip() {
        let t_b_p = na::Isometry3::identity();
        let t_b_w0 = na::Isometry3::identity();
        let t_w0_p = t_b_w0.inverse() * t_b_p;
        let d = na::Isometry3::from_parts(
            na::Translation3::new(0.02, -0.015, 0.005),
            na::UnitQuaternion::from_axis_angle(&na::Vector3::x_axis(), 2f64.to_radians()),
        );
        let uv = [(0.0, 0.0), (0.1, 0.0), (0.0, 0.08)];
        let mut src = Vec::new(); // 库点（工件系 w0）
        let mut dst = Vec::new(); // 实测点（基座）
        for &(u, v) in &uv {
            let p_p = na::Point3::new(u, v, 0.0);
            src.push(t_w0_p.transform_point(&p_p).coords);
            // 新工件位置下的 p 系实测点：p ← b ← Δ ← b ← p
            let p_meas = t_b_p.inverse() * d * t_b_p * p_p;
            dst.push(t_b_p.transform_point(&p_meas).coords);
        }
        let (t, rms, rot) = register(&src, &dst).unwrap();
        assert!((t.translation.vector - d.translation.vector).norm() < 1e-9);
        assert!(t.rotation.angle_to(&d.rotation) < 1e-9);
        assert!(rms < 1e-9 && rot < 1e-9);
    }

    /// 归一化：`‖A‖_F = 1`；平面时 `‖b‖ = 1`。
    #[test]
    fn normalize_sets_frobenius() {
        let mut p = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2500.0];
        normalize(&mut p).unwrap();
        assert!((frobenius_a(&p) - 1.0).abs() < 1e-12);
        let mut q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, -6.0];
        normalize(&mut q).unwrap();
        assert!((norm_b(&q) - 1.0).abs() < 1e-12);
        assert!((q[9] + 3.0).abs() < 1e-12);
    }

    /// 位姿：`axis=None` 与 `R_n·Rz(yaw)·Rx(π)` 逐位一致；`axis` 只把 X 轴转过去。
    #[test]
    fn orientation_axis_keeps_default() {
        let n = v(0.0, 0.0, 1.0);
        let base = Surface::orientation(&n, 30.0, None);
        let x = base * na::Vector3::x();
        let same = Surface::orientation(&n, 30.0, Some(&x));
        assert!((base.rotation_to(&same).angle()).abs() < 1e-12, "给回原 X 轴时应恒等");
        // 给一个垂直方向：X 轴应转到它
        let want = v(1.0, 0.0, 0.0);
        let r = Surface::orientation(&n, 0.0, Some(&want));
        let xr = r * na::Vector3::x();
        assert!((xr.x - 1.0).abs() < 1e-9, "xr={xr:?}");
    }

    /// NURBS 平面（双线性）：编译成 Bézier 后 `(u,v)` 直接参数化求值，x/y 精确线性。
    #[test]
    fn nurbs_plane_compiles_and_evaluates() {
        let mut p = SurfPatch::plane(identity_pose7(), 0.0);
        p.nurbs = Some(NurbsData {
            deg: [1, 1],
            knots_u: vec![0.0, 0.0, 1.0, 1.0],
            knots_v: vec![0.0, 0.0, 1.0, 1.0],
            ctrl: vec![
                [0.0, 0.0, 0.0, 1.0],
                [0.1, 0.0, 0.0, 1.0],
                [0.0, 0.1, 0.0, 1.0],
                [0.1, 0.1, 0.0, 1.0],
            ],
        });
        p.domain = [0.0, 100.0, 0.0, 100.0];
        p.compile().expect("编译 NURBS");
        assert_eq!(p.bezier.len(), 1, "双线性面应提成 1 片 Bézier");
        let (pt, n, _, _) = p.hit_uv(50.0, 50.0).expect("Bézier 求值");
        assert!((pt.x - 0.05).abs() < 1e-9, "x={}", pt.x);
        assert!((pt.y - 0.05).abs() < 1e-9, "y={}", pt.y);
        assert!((n.z - 1.0).abs() < 1e-9, "n={n:?}");
    }

    /// NURBS 与 Bézier 的求值必须一致（这正是"算在 Bézier"的正确性判据）。
    #[test]
    fn nurbs_and_bezier_agree() {
        let nu = 5usize;
        let nv = 4usize;
        let mut ctrl = Vec::with_capacity(nu * nv);
        for j in 0..nv {
            for i in 0..nu {
                ctrl.push([
                    0.01 * i as f64,
                    0.01 * j as f64,
                    0.001 * (i * j) as f64,
                    1.0,
                ]);
            }
        }
        let n = NurbsData {
            deg: [3, 3],
            knots_u: vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0],
            knots_v: vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            ctrl,
        };
        let segs = compile_nurbs(&n).expect("Bézier 提取");
        assert_eq!(segs.len(), 2, "u 方向有一个内部节点 → 两段");
        // 段的 `ub/vb` 现在是**控制点 xy 范围**（`p` 系 mm），不再是参数域，所以这里按
        // 已知的 knots 结构给出每一段的**参数区间**：u 两段 [0,0.5] / [0.5,1]，v 一段 [0,1]。
        let seg_spec = [(0usize, 0.0_f64, 0.5_f64), (1usize, 0.5, 1.0)];
        for &(pu, pv) in &[(0.25_f64, 0.4_f64), (0.5, 0.5), (0.75, 0.8)] {
            let (idx, u0, u1) = seg_spec
                .iter()
                .copied()
                .find(|&(_, a, b)| pu >= a && pu <= b)
                .expect("参数应落在某一段里");
            let seg = &segs[idx];
            let s = ((pu - u0) / (u1 - u0)).clamp(0.0, 1.0);
            let t = pv; // v 方向只有一段 [0,1]
            let a = nurbs_eval(&n, pu, pv);
            let b = bezier_eval(seg, s, t);
            assert!(
                (a - b).norm() < 1e-9,
                "pu={pu} pv={pv}：NURBS {a:?} vs Bézier {b:?}"
            );
        }
    }

    /// 拟合：柱面上 25 个点（米）应解出 `rms < 0.05mm` 的二次面，且每个点都在面上。
    #[test]
    fn fit_cylinder_from_points() {
        let frame = identity_pose7();
        let r = 0.05; // 50mm
        let mut pts = Vec::new();
        // 覆盖 ±30°、轴向 ±20mm（探针/示教的典型覆盖面；再窄就信息不足，见下方注释）
        for i in 0..6 {
            for j in 0..6 {
                let ang = (-30.0 + 12.0 * i as f64).to_radians();
                let z = -0.020 + 0.008 * j as f64;
                pts.push(v(r * ang.sin(), r * (1.0 - ang.cos()), z));
            }
        }
        let f = fit_patch(&pts, frame, "probe").expect("柱面拟合");
        assert!(f.fit.rms_mm < 0.05, "rms={}", f.fit.rms_mm);
        for p in &pts {
            let s = signed_distance(&f.params, p).unwrap().abs() * 1000.0;
            assert!(s < 0.2, "s={s}");
        }
    }

    /// 平面拟合：厚度 0.02mm 的点云应被认成平面（`A = 0`）。
    #[test]
    fn fit_plane_from_flat_points() {
        let mut pts = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                pts.push(v(i as f64 * 0.02, j as f64 * 0.02, 0.001 * ((i + j) % 2) as f64 * 0.02));
            }
        }
        let f = fit_patch(&pts, identity_pose7(), "probe").expect("平面拟合");
        assert!(f.fit.rms_mm < 0.05);
        assert!((frobenius_a(&f.params)).abs() < 1e-9, "平面应解出 A=0");
    }

    /// 马鞍面（双曲抛物面）`z = (x² − y²)/R` 是**标准二次面**，二次隐式必须能精确表示它。
    ///
    /// 这条单测的意义不在"能不能拟合"，而在**定位现场那个 7~9mm 从哪来**：
    /// 离线数据（马鞍面工件）的二次面 rms 长期报 7.7~8.5mm，是同形状的 4~5 倍。
    /// 如果无噪声的合成马鞍面也拟不到 0.05mm，问题在 `fit_patch`（SVD 初值 / GN 精修），
    /// 不在点云；如果拟得上，问题就是坏点 + 分布，剔除才该是主攻方向。
    #[test]
    fn fit_saddle_needs_quadric_not_plane() {
        // 200×200mm、R=520mm（与现场工件同量级），边长 20mm 栅格
        let r = 0.520_f64;
        let mut pts = Vec::new();
        for i in 0..=20 {
            for j in 0..=20 {
                let x = (i as f64 / 20.0 - 0.5) * 0.200;
                let y = (j as f64 / 20.0 - 0.5) * 0.200;
                let z = 0.260 + (x * x - y * y) / r; // 260mm 工作距离处
                pts.push(v(x, y, z));
            }
        }
        let f = fit_patch(&pts, identity_pose7(), "depth").expect("马鞍面拟合");
        assert!(
            f.fit.rms_mm < 0.05,
            "合成马鞍面无噪声，二次面应精确表示它：rms={:.3}mm（>0.05 说明 fit_patch 本身有问题）",
            f.fit.rms_mm
        );
        // 加 0.3mm 白噪声后仍应远好于 1mm
        let mut noisy = pts.clone();
        for (k, p) in noisy.iter_mut().enumerate() {
            p.z += 0.3e-3 * (((k * 2654435761) % 1000) as f64 / 500.0 - 1.0);
        }
        let g = fit_patch(&noisy, identity_pose7(), "depth").expect("带噪马鞍面拟合");
        assert!(g.fit.rms_mm < 1.0, "0.3mm 白噪声下 rms={:.3}mm 偏大", g.fit.rms_mm);
        assert!(g.fit.rms_body_mm < 1.0, "主体 rms={:.3}mm", g.fit.rms_body_mm);
    }

    /// 配准：已知刚体变换的 4 个点应被复原。
    #[test]
    fn register_recovers_rigid() {
        let src = vec![
            v(0.0, 0.0, 0.0),
            v(0.1, 0.0, 0.0),
            v(0.0, 0.1, 0.0),
            v(0.0, 0.0, 0.1),
        ];
        let t = na::Isometry3::from_parts(
            na::Translation3::new(0.02, -0.03, 0.01),
            na::UnitQuaternion::from_axis_angle(&na::Vector3::z_axis(), 0.3),
        );
        let dst: Vec<_> = src.iter().map(|p| t.transform_point(&na::Point3::from(*p)).coords).collect();
        let (iso, rms, _) = register(&src, &dst).expect("配准应成功");
        assert!(rms < 1e-6, "rms={rms}mm");
        for p in &src {
            let q = iso.transform_point(&na::Point3::from(*p)).coords;
            let e = (q - t.transform_point(&na::Point3::from(*p)).coords).norm();
            assert!(e < 1e-9, "e={e}");
        }
    }
}
