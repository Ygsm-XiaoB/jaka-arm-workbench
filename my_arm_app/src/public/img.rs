//! 图像阈值：把"阈值属于暗类、判暗用 `<=`"从注释约定变成一种类型。
//!
//! # 为什么需要这个类型
//!
//! Otsu 返回的是**暗类最大灰度**，所以判暗必须写 `g <= t`。写成 `g < t` 会把整级
//! `g == t` 的像素划给亮类——双峰干净图（如 `{20, 220}`）解出 `t = 20` 时暗像素数为 0，
//! 整帧判"黑格不足"，棋盘格检测直接失败。
//!
//! 这个坑在三处各踩过一次，之前靠注释互指维系一致性：
//!
//! - `vision::detect`：手写连通域，判 `gray <= thresh`（注释却写成 `<`）；
//! - `vision::detect_cv`：OpenCV `THRESH_BINARY_INV`，语义同样是 `<=`；
//! - `vision::feature_detect`：靠 `otsu + 1` 再配 `<` 绕开，等价但多一步换算。
//!
//! 现在三处都走 [`DarkCut::is_dark`]，边界只有一种写法。深度值分层那类"把连续量一分二"
//! 的 Otsu（`vision::surface_scan` 的 f64 版）不属于"暗类"语义，仍留在原处。

/// 暗类上界：灰度 `g` 判为暗 ⟺ `g <= threshold()`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DarkCut(u8);

impl DarkCut {
    /// 直接给定上界（含等号）。
    pub const fn new(threshold: u8) -> Self {
        Self(threshold)
    }

    /// 从"严格小于"口径的阈值换算：`g < t` ⟺ `g <= t - 1`。
    ///
    /// 给**已发布的配置项**用（`vision.target.threshold` / `feature_detect.threshold` 的历史
    /// 语义是严格小于），读配置时走这里，逐像素行为与旧版一致。
    ///
    /// `exclusive = 0` 表示"自动"（由调用方改走 [`DarkCut::otsu`]），**不要**传进来：
    /// `g < 0` 恒假，而本类型表达不了"全不暗"。这里用 `saturating_sub` 只是防下溢。
    pub const fn from_exclusive(exclusive: u8) -> Self {
        Self(exclusive.saturating_sub(1))
    }

    /// 按 Otsu 自动取上界。
    pub fn otsu(gray: &[u8]) -> Self {
        Self(otsu_threshold(gray))
    }

    /// 原始上界值。要给外部 API 时用它（例如 OpenCV 的 `threshold()`）。
    pub const fn threshold(self) -> u8 {
        self.0
    }

    /// 判暗。**全项目只有这一处定义"暗"的边界。**
    pub const fn is_dark(self, gray: u8) -> bool {
        gray <= self.0
    }
}

/// Otsu 阈值（u8 灰度，256 bin 等距直方图），返回**暗类上界**。
///
/// **公式**：把灰度直方图按阈值 `t` 分成两类，令 `w0/w1` 为两类像素占比、`μ0/μ1` 为均值，
/// 取使 `σ²(t) = w0·w1·(μ0 − μ1)²` 最大的 `t`。对光照均匀的棋盘格（黑白双峰）很稳。
///
/// 空输入返回 `128`（中点兜底），调用方应自己先判空。
///
/// **全等灰度**（`max == min`，类间方差恒为 0）返回 `0`：这不是"正确阈值"，
/// 而是历史实现的确定值——没有对比的图本来就分不出前景/背景。调用方若要区分这种退化，
/// 自己先看 `max > min`。
pub fn otsu_threshold(gray: &[u8]) -> u8 {
    let mut hist = [0usize; 256];
    for &p in gray {
        hist[p as usize] += 1;
    }
    let total = gray.len() as f64;
    if total <= 0.0 {
        return 128;
    }
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let mut w_bg = 0.0;
    let mut sum_bg = 0.0;
    let mut best_t = 0u8;
    let mut best_var = -1.0;
    for t in 0..256usize {
        w_bg += hist[t] as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += t as f64 * hist[t] as f64;
        let m_bg = sum_bg / w_bg;
        let m_fg = (sum_all - sum_bg) / w_fg;
        let var = w_bg * w_fg * (m_bg - m_fg) * (m_bg - m_fg);
        if var > best_var {
            best_var = var;
            best_t = t as u8;
        }
    }
    best_t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 上界自身必须判暗——写成 `g < t` 就会在这里挂。
    #[test]
    fn boundary_belongs_to_dark() {
        let c = DarkCut::new(20);
        assert!(c.is_dark(20), "等于上界的像素必须判暗（整级 g == t 不能划给亮类）");
        assert!(c.is_dark(0));
        assert!(!c.is_dark(21));
        assert!(!c.is_dark(255));
    }

    /// `from_exclusive` 必须逐值等价于旧的严格小于口径（配置项的兼容性由它保证）。
    #[test]
    fn from_exclusive_matches_strict_less() {
        for t in 1..=255u8 {
            let c = DarkCut::from_exclusive(t);
            for g in 0..=255u8 {
                assert_eq!(c.is_dark(g), g < t, "t={t} g={g}");
            }
        }
    }

    /// 双峰图 `{20, 220}`：阈值落在 20，且 20 自己算暗。
    #[test]
    fn otsu_two_peaks_puts_boundary_on_dark_peak() {
        let mut gray = vec![20u8; 100];
        gray.extend(std::iter::repeat(220u8).take(100));
        let c = DarkCut::otsu(&gray);
        assert_eq!(c.threshold(), 20, "Otsu 必须落在暗峰上");
        assert!(c.is_dark(20), "暗峰自身不能丢");
        assert!(!c.is_dark(220));
    }

    /// 全等灰度（无对比、类间方差恒为 0）与空输入都不能 panic，且返回确定值。
    #[test]
    fn otsu_flat_and_empty_are_total() {
        // 全等图：沿用历史行为返回 0（无对比，阈值本身没有意义）
        let flat = vec![77u8; 64];
        assert_eq!(
            DarkCut::otsu(&flat).threshold(),
            0,
            "全等图返回 0，与旧实现一致"
        );
        // 空输入：中点兜底
        assert_eq!(DarkCut::otsu(&[]).threshold(), 128);
    }
}
