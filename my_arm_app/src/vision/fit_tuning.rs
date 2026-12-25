//! NURBS 全局拟合的四个调参量（进程级状态），唯一收口处。
//!
//! # 为什么是进程级静态
//!
//! 拟合函数（`from_global_nurbs` / `from_cloud_impl` / `pick_ctrl_mm`）在调用链深处，
//! 没有配置参数通道；取帧入口按**本次配置**设一次，拟合函数读它。这是既有设计，
//! 本模块不改签名，只把四个量收在一处，并给出三个明确入口：
//!
//! | 入口 | 用途 |
//! |---|---|
//! | [`snapshot`] | 读一份全量快照（四个量一起，不会读到半新半旧） |
//! | [`apply`] | 一次性写入四个量（替代连调四次 `set_*`，消除中间态） |
//! | [`guard`]/[`Guard`] | 写入并在离开作用域时（含 `?` 提前返回）恢复原值 |
//!
//! # 谁在写（除此之外不要再写）
//!
//! - **生产**：`vision::surface_scan::depth_cloud_from_frames` 每个取帧入口设一次；
//!   `planarity_lambda_guard` 对平面件临时降 λ，离开作用域由 [`Guard`] 恢复。
//! - **前端**：`ui::trace_view` 在页签里重跑拟合做参数对比。
//! - **离线工具**：`examples/sim_lab/*` 扫参数。
//!
//! 读的是**所有**建面路径，改一处影响全局；并发下请配合
//! `surface_scan::LAMBDA_LOCK`（那条临界区同样保护本模块的量）。
//!
//! # 兼容名
//!
//! 旧调用点写 `surface_scan::set_nurbs_*`，那里保留了同名转发，不必改 import。

use std::sync::atomic::{AtomicU64, Ordering};

/// 四个量的全量快照。
///
/// 用值类型而不是逐个读，是为了让"读一组参数"这件事本身原子：拟合过程中若有人
/// 在两次 `set_*` 之间插进来，逐个读会拿到半新半旧的组合。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitTuning {
    /// 曲率惩罚系数（相对正规方程对角均值的倍数）。`0` = 关闭本项。
    ///
    /// 默认 **3.0**（配置项 `vision.camera.depth.nurbs_curv_k`），由取帧入口每次按配置写入。
    /// 平面件上会被 `planarity_lambda_guard` 临时改成 `planar_curv_k`（guard 离开作用域即恢复）。
    ///
    /// 静态量自身的初值是 `0`：不经过取帧入口的单测/离线工具默认关闭本项。
    pub curv_k: f64,
    /// 曲率惩罚自适应的倍率上限（`k_eff / curv_k` 的上界）。
    ///
    /// 默认 **1.5**，与历史行为一致；读处再夹到 `[0.15, 1.5]`。
    /// 设 `1.0` 就是"噪声大时不加强、只在干净数据上减弱"；下限 0.15 再低等于关掉惩罚。
    /// 自适应按初审主体残差 `σ_body` 缩放 `k`。
    pub curv_cap: f64,
    /// 零阶 Tikhonov 系数（相对正规方程对角均值）。默认 **1e-3**。
    ///
    /// 正则项加在**居中于 `z_ref`** 的位置上：`ata[k,k] += λ; atz[k] += λ·z_ref`，
    /// `z_ref` 取本批点 `z` 的稳健中位（基准面局部系）。所以它惩罚 `(c − z_ref)`——
    /// 控制点相对**数据高度**的偏离，而不是相对基准面原点的绝对高度。
    ///
    /// 这决定了偏置性质：整面的常数平移**不再有偏**（原点平移不变），抬得高的工件
    /// 不会被"拉得越狠"；它只收缩偏离数据中位的**高频起伏**。偏置量级约
    /// `λ / (AᵀA 的特征值 + λ)`，对角方向约 `1e-3`，但 `AᵀA` 的最小特征值可远小于对角均值，
    /// 那些弱约束方向（边缘、覆盖不足处）仍会被压得更狠。
    ///
    /// 它本来的职责是让 `AᵀA + λI` 可逆（原来用绝对量 `1e-9`，对几万量级的数据项形同
    /// 虚设，边缘覆盖不足时 SVD 解会爆炸——现场控制点 z 出现过 −5.3m ~ +24.8m）。
    ///
    /// **不要随便调大**：它和曲率惩罚 [`FitTuning::curv_k`] 是两回事，后者对常数/线性项
    /// 严格无偏；调大只会让面整体向数据中位收缩，不解决过拟合。
    pub tik0: f64,
    /// 控制点间距（mm）。`> 0` 用定值（默认 20），`<= 0` 表示按数据自适应。
    ///
    /// 现状是定值 `20.0`：控制网 `nu = ceil(span_x / ctrl_mm) + 1`、`nv` 同理，
    /// 各自夹到 `[4, 40]`。这个值对 200mm 见方的工件（11×10 控制点、约 2200 个数据点，
    /// 即**每个控制点约 20 个点支撑**）刚好，但对尺度差很多的工件就不合适：
    /// - **小工件**（span 50mm）→ `nu = 4`（撞下限），16 个控制点拟合几百个点，自由度过剩；
    /// - **大工件**（span 500mm）→ `nu = 26`，676 个控制点拟合几千个点，**每点支撑不足 → 过拟合**，
    ///   而且 `[4, 40]` 的上限还会在 span 超过 780mm 时截断。
    ///
    /// 自适应取「每个控制点约 15~20 个点支撑」：`ctrl_mm = sqrt(span_x·span_y / (n / 15))`，
    /// 夹到 `[5, 50]`——控制网规模随**数据量**走，而不是随**物理尺寸**走。
    pub ctrl_mm: f64,
}

impl Default for FitTuning {
    fn default() -> Self {
        Self {
            curv_k: 0.0,
            curv_cap: 1.5,
            tik0: 1e-3,
            ctrl_mm: 20.0,
        }
    }
}

// 四个量各自一个原子槽，用 f64 的位模式存（AtomicU64 是稳定 API，AtomicF64 不是）。
static CURV_K: AtomicU64 = AtomicU64::new(0); // 0.0 的位模式
static CURV_CAP: AtomicU64 = AtomicU64::new(0x3FF8000000000000); // 1.5
static TIK0: AtomicU64 = AtomicU64::new(0x3F50624DD2F1A9FC); // 1e-3
static CTRL_MM: AtomicU64 = AtomicU64::new(0x4034000000000000); // 20.0

/// 读一份全量快照。
#[cfg(test)]
pub(crate) fn snapshot() -> FitTuning {
    FitTuning {
        curv_k: f64::from_bits(CURV_K.load(Ordering::Relaxed)),
        curv_cap: f64::from_bits(CURV_CAP.load(Ordering::Relaxed)),
        tik0: f64::from_bits(TIK0.load(Ordering::Relaxed)),
        ctrl_mm: f64::from_bits(CTRL_MM.load(Ordering::Relaxed)),
    }
}

/// 一次性写入四个量。
#[cfg(test)]
pub(crate) fn apply(t: FitTuning) {
    CURV_K.store(t.curv_k.to_bits(), Ordering::Relaxed);
    CURV_CAP.store(t.curv_cap.to_bits(), Ordering::Relaxed);
    TIK0.store(t.tik0.to_bits(), Ordering::Relaxed);
    CTRL_MM.store(t.ctrl_mm.to_bits(), Ordering::Relaxed);
}

/// 写入并在离开作用域时恢复原值（比手写"存旧值 → 设新值 → 再设回"安全：
/// `?` 提前返回、panic 展开都会走到 `Drop`）。
#[cfg(test)]
pub(crate) fn guard(t: FitTuning) -> Guard {
    let prev = snapshot();
    apply(t);
    Guard { prev }
}

/// [`guard`] 的 RAII 句柄：`Drop` 时把四个量整体恢复成进入时的快照。
#[cfg(test)]
pub struct Guard {
    prev: FitTuning,
}

#[cfg(test)]
impl Drop for Guard {
    fn drop(&mut self) {
        apply(self.prev);
    }
}

/// 曲率惩罚系数（拟合函数读这一项）。
pub(crate) fn curv_k() -> f64 {
    f64::from_bits(CURV_K.load(Ordering::Relaxed))
}

/// 曲率自适应倍率上限，读时夹到 `[0.15, 1.5]`。
///
/// 夹取放在读处而不是写处：写进来的值可能是离线实验的中间值，
/// 拟合本身只认这个区间。
pub(crate) fn curv_cap() -> f64 {
    f64::from_bits(CURV_CAP.load(Ordering::Relaxed)).clamp(0.15, 1.5)
}

/// 零阶 Tikhonov 系数。
pub(crate) fn tik0() -> f64 {
    f64::from_bits(TIK0.load(Ordering::Relaxed))
}

/// 控制点间距（mm）；`<= 0` 表示自适应。
pub(crate) fn ctrl_mm() -> f64 {
    f64::from_bits(CTRL_MM.load(Ordering::Relaxed))
}

/// 设置曲率惩罚系数（0 关闭）。等价于只改 [`FitTuning::curv_k`] 的 [`apply`]。
pub fn set_curv_lambda(k: f64) {
    CURV_K.store(k.to_bits(), Ordering::Relaxed);
}

/// 设置曲率自适应倍率上限。
pub fn set_curv_factor_cap(c: f64) {
    CURV_CAP.store(c.to_bits(), Ordering::Relaxed);
}

/// 设置零阶 Tikhonov 系数。
pub fn set_tik0(k: f64) {
    TIK0.store(k.to_bits(), Ordering::Relaxed);
}

/// 设置控制点间距（mm）。
pub fn set_ctrl_mm(v: f64) {
    CTRL_MM.store(v.to_bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// guard 必须在作用域结束时恢复全部四个量，而不只是被改的那一个。
    ///
    /// 这条测试会动进程级状态，所以测试之间不能并行——项目本来就按
    /// `--test-threads=1` 跑单测（bullet 的进程级世界也是同样要求）。
    #[test]
    fn guard_restores_all_fields() {
        let before = snapshot();
        {
            let t = FitTuning {
                curv_k: 7.5,
                curv_cap: 1.1,
                tik0: 2e-3,
                ctrl_mm: 33.0,
            };
            let _g = guard(t);
            assert_eq!(curv_k(), 7.5);
            assert_eq!(ctrl_mm(), 33.0);
            assert_eq!(tik0(), 2e-3);
        }
        assert_eq!(snapshot(), before, "离开作用域必须整份恢复");
    }

    /// 读处的夹取：写进去 9.0，拟合拿到的必须是 1.5。
    #[test]
    fn curv_cap_clamps_on_read() {
        let before = snapshot();
        set_curv_factor_cap(9.0);
        assert_eq!(curv_cap(), 1.5);
        set_curv_factor_cap(0.01);
        assert_eq!(curv_cap(), 0.15);
        apply(before);
    }
}
