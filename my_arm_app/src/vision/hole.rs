//! 板区判据与观测累计合并——`3.3` 点识别（`vision::obs_session`）用的两件小工具。
//!
//! 圆孔检测与整个 `3.2 圆孔识别` 流程已经不在这里：检测走 [`super::feature_detect`]
//! （多类型形状分类），落盘与校准走 [`super::obs_session`] / [`super::calibrate`]。
//!
//! 1. [`in_board_region`] / [`board_region_mm`]：标定板在**基准面 `p` 系**里的占地，由
//!    `vision.target` 算出来（12×9 格、格长 10mm、原点在左下格中心、四周外扩 `board_margin_mm`）。
//!    **产线当前不调用**——点识别的排除判据已统一成"是否落在工作面定义域内"（`hit_ray` 在域外
//!    直接不返回交点，调用方计入 `dropped`），比按板占地画矩形更贴近真实语义。两个函数保留作
//!    对照，也留着那组单测；将来若又要按板占地排，直接用。
//! 2. [`merge_into_holes`]：把本批观测并进 `observations[]`（同一物理孔按 2mm + 半径一致性认作一个）。
//!
//! **口径**：板区窗口只有 [`crate::config::VisionTargetConfig::board_window_mm`] 一个来源，
//! 别在调用点另写一套数。

use crate::config::VisionTargetConfig;
use crate::planning::work::HoleRecord;

/// 该**基准面 `p` 系**坐标是否落在板区（板上的黑格）。
///
/// **产线当前不调用**（见模块注释：排除判据已改成"工作面定义域外"），保留作对照。
///
/// ⚠ 若重新启用：**前提是板仍在 `2.4` 建系时的位置**。窗口是按建系那一刻的板位姿算的常量；
/// 板被挪走/转过之后，判据不再对应实际黑格位置——那时先要把板移出视野，
/// 或重新做 `2.4`，不能指望这道判据兜住。
///
/// 窗口由 `vision.target` 推：板外形 `(cols+1)×sq × (rows+1)×sq`，原点在左下格中心
/// （各边再外半格），四周外扩 `board_margin_mm`。闭区间——贴边的黑格中心也要排掉。
///
/// 注意口径：`(u,v)` 与 `points[]` 同系（`p` 系），调用方直接传，**不需要再搬系**。
#[allow(dead_code)]
pub(crate) fn in_board_region(u_mm: f64, v_mm: f64, target: &VisionTargetConfig) -> bool {
    let (u0, u1, v0, v1) = target.board_window_mm();
    (u0..=u1).contains(&u_mm) && (v0..=v1).contains(&v_mm)
}

/// 板区的 `u` / `v` 范围（打印用）。**产线当前不调用**，随 [`in_board_region`] 一起保留。
#[allow(dead_code)]
pub(crate) fn board_region_mm(target: &VisionTargetConfig) -> ((f64, f64), (f64, f64)) {
    let (u0, u1, v0, v1) = target.board_window_mm();
    ((u0, u1), (v0, v1))
}

/// 把本批观测并进已落盘的观测表，返回 `(新增, 合并, 最大跨批差 mm)`。
///
/// "同一个孔"的判据与跨视位校准同一口径：`u/v` 距离 ≤ `tol_mm`（`vision.stitch.overlap_tol_mm`，
/// 2mm）**且**半径相对差 ≤ `radius_ratio`（`vision.stitch.radius_tol_ratio`，35%）。命中时
/// **按帧数加权平均**坐标与半径（与批内多帧归并同口径：帧多的那批更可信）、质量取最大、
/// 帧数累加；没命中就当作新孔追加在尾部，编号因此不会整体错位。
///
/// 跨批差超过门限时**不合并**：那可能是两个真的挨得很近的孔，也可能是跨视位系统偏差——
/// 留成两个点比悄悄并错更安全（现场看到重复点再去查视位差）。
pub(crate) fn merge_into_holes(
    base: &mut Vec<HoleRecord>,
    add: &[HoleRecord],
    tol_mm: f64,
    radius_ratio: f64,
) -> (usize, usize, f64) {
    let mut n_new = 0usize;
    let mut n_dup = 0usize;
    let mut max_dup_mm = 0.0f64;
    for h in add {
        let hit = base.iter().position(|b| {
            let d = (b.u_mm - h.u_mm).hypot(b.v_mm - h.v_mm);
            if d > tol_mm {
                return false;
            }
            // 半径是相对量（吃内参），只用来排除"凑巧挨着的另一个孔"
            if b.r_mm > 1e-6 && (h.r_mm - b.r_mm).abs() / b.r_mm > radius_ratio {
                return false;
            }
            true
        });
        match hit {
            Some(k) => {
                let d = (base[k].u_mm - h.u_mm).hypot(base[k].v_mm - h.v_mm);
                let b = &mut base[k];
                let (w0, w1) = (b.frames as f64, h.frames as f64);
                let w = (w0 + w1).max(1.0);
                b.u_mm = (b.u_mm * w0 + h.u_mm * w1) / w;
                b.v_mm = (b.v_mm * w0 + h.v_mm * w1) / w;
                b.r_mm = (b.r_mm * w0 + h.r_mm * w1) / w;
                // 面高与法向同样按帧数加权（法向加权后再归一化，退化时保留旧值）
                b.z_mm = (b.z_mm * w0 + h.z_mm * w1) / w;
                let mut n = [
                    (b.normal[0] * w0 + h.normal[0] * w1) / w,
                    (b.normal[1] * w0 + h.normal[1] * w1) / w,
                    (b.normal[2] * w0 + h.normal[2] * w1) / w,
                ];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if len > 1e-9 {
                    n = [n[0] / len, n[1] / len, n[2] / len];
                    b.normal = n;
                }
                b.quality = b.quality.max(h.quality);
                b.frames = b.frames.saturating_add(h.frames);
                // 任一侧有可信深度判读，合并结果就标可信（法向按帧数加权后再归一化）
                b.normal_ok |= h.normal_ok;
                n_dup += 1;
                max_dup_mm = max_dup_mm.max(d);
            }
            None => {
                base.push(h.clone());
                n_new += 1;
            }
        }
    }
    (n_new, n_dup, max_dup_mm)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(u: f64, v: f64, r: f64, frames: usize) -> HoleRecord {
        HoleRecord {
            u_mm: u,
            v_mm: v,
            r_mm: r,
            quality: 0.9,
            frames,
            ..Default::default()
        }
    }

    /// 板区是闭区间，窗口由 `vision.target` 推出来（12×9 格 = 120×90mm，外扩 15mm）。
    #[test]
    fn board_region_is_closed() {
        let t = VisionTargetConfig::default();
        // 板 [-5,115]×[-5,85] 四周各外扩 15 → [-20,130]×[-20,100]
        assert_eq!(t.board_window_mm(), (-20.0, 130.0, -20.0, 100.0));
        assert!(in_board_region(-20.0, -20.0, &t));
        assert!(in_board_region(130.0, 100.0, &t));
        assert!(in_board_region(60.0, 40.0, &t));
        assert!(!in_board_region(130.1, 40.0, &t));
        assert!(!in_board_region(60.0, -20.1, &t));
        // 板外缘本身必须在内（不是只有外扩后的边）
        assert!(in_board_region(115.0, 85.0, &t));
    }

    /// 换板尺寸时窗口跟着变，不是常量。
    #[test]
    fn board_region_follows_board_size() {
        let t = VisionTargetConfig {
            cols: 8,
            rows: 5,
            square_mm: 20.0,
            board_thickness_mm: 0.0,
            board_margin_mm: 10.0,
        };
        // 9×6 格 × 20mm = 180×120 板；原点在左下格中心 → [-10,170]×[-10,110]；外扩 10
        assert_eq!(t.board_window_mm(), (-20.0, 180.0, -20.0, 120.0));
        assert!(in_board_region(-20.0, -20.0, &t));
        assert!(!in_board_region(-20.1, 0.0, &t));
    }

    /// 同一孔按"2mm + 半径一致性"合并，坐标按帧数加权；半径差太多就留成两个。
    #[test]
    fn merge_by_distance_and_radius() {
        let mut base = vec![rec(10.0, 10.0, 2.0, 1)];
        let (n_new, n_dup, max_dup) = merge_into_holes(&mut base, &[rec(10.5, 10.0, 2.0, 3)], 2.0, 0.35);
        assert_eq!((n_new, n_dup), (0, 1));
        assert!((max_dup - 0.5).abs() < 1e-9);
        // 加权：(10*1 + 10.5*3)/4
        assert!((base[0].u_mm - 10.375).abs() < 1e-9);
        assert_eq!(base[0].frames, 4);

        // 半径相对差 100% > 35%：不合并，追加成新孔
        let (n_new, n_dup, _) = merge_into_holes(&mut base, &[rec(10.5, 10.0, 4.0, 1)], 2.0, 0.35);
        assert_eq!((n_new, n_dup), (1, 0));
        assert_eq!(base.len(), 2);
    }
}
