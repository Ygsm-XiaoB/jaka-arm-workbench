//! 随机源（`sim_lab` 全模块唯一实现）。
//!
//! 这份代码原本在 `examples/sim_lab/common.rs`。下沉的理由：`NoiseEngine` 要用它，
//! 而引擎已经下沉到 `src/sim_lab/noise.rs`（UI 与生成器都要用），不能再依赖 `examples/`。
//!
//! **纪律**（原文保留，两类事故换来的）：
//! - 取值范围曾写成 `[−1,0)`，均值 −0.5 → 每次加噪带 −2.6σ 恒定偏置且随 σ 线性增长；
//! - 噪声系数曾按"三项均匀和"想当然归一，实际注入 1.73×/0.58×/1.29×/0.71× 标称 σ。
//!
//! 因此：**改任何一行后先跑 `sim_lab rn`**——1e6 样本实测均值/标准差/相关系数，
//! 全部过线才允许进实验；报告与判据写在 `common::rn_report`。
///
/// **纪律**（两类事故换来的，都"看起来像真实系统效应"）：
/// - 取值范围曾写成 `[−1,0)`，均值 −0.5 → 每次加噪带 −2.6σ 恒定偏置且随 σ 线性增长；
/// - 噪声系数曾按"三项均匀和"想当然归一，实际注入 1.73×/0.58×/1.29×/0.71× 标称 σ。
/// 因此：**改任何一行后先跑 `sim_lab rn`**——1e6 样本实测均值/标准差/相关系数，
/// 全部过线才允许进实验；报告与判据写在 `rn_report`。
pub struct Rnd(pub u64);

impl Rnd {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// 均匀 `[0,1)`：取**高 53 位**（`>> 11`）。直接截低位当 `(u,v)` 有短周期相关。
    pub fn unit(&mut self) -> f64 {
        (self.step() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 标准正态（Box-Muller 的 cos 分量）。
    pub fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(1e-12);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// 零均值高斯噪声，**实际标准差 = `s`**。
    pub fn noise(&mut self, s: f64) -> f64 {
        self.normal() * s
    }

    /// 一次 Box-Muller 产出**相互独立**的 `(nx·s, ny·s)`——像素 `u/v` 注入专用：
    /// cos/sin 共轭对天然独立。此前用"双独立流"绕开单流相关性，现收敛到这一个入口。
    pub fn noise_uv(&mut self, s: f64) -> (f64, f64) {
        let u1 = self.unit().max(1e-12);
        let u2 = self.unit();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        (r * th.cos() * s, r * th.sin() * s)
    }
}
