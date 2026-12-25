//! 深度图算子：去噪、填洞、2×2 复制检测、相机深度 → 基准面高度场。
//!
//! 输入输出都是**深度图数组**（`&[f64]` 毫米 / `&[u16]` 原始量化），不含任何工件知识——
//! 它们只回答"这张深度图上的像素怎么算"，不回答"工件在哪"。
//!
//! 为什么独立成文件：这一层是唯一同时被"取帧降噪"（[`super::cloud`]）与"域识别"
//! （[`super::domain`]）用到的东西，留在 `mod.rs` 里会同时被两边的修改牵动。

use nalgebra as na;

use super::stat::cmp_f64;
use super::ViewMeta;

/// 判"深度图是 2×2 复制放大"的命中阈值（2×2 块内四值全等的比例）。
///
/// 真实图像上这个比例远低于它：两个相邻像素恰好量化到同一档很常见（实测 65%），
/// 但**四个**同时相等且每次都在偶数相位上，只有"先算 640×400、再复制成 1280×800"能做到。
/// 实测四相位 100% 相同，留 0.95 的余量防个别噪声像素。
pub(super) const DUP2X_HIT: f64 = 0.95;

/// 检测深度图是不是 **2×2 复制放大**（Gemini 305 的 D2C 硬件对齐会这么干）。
///
/// 命中返回真实分辨率 `(w/2, h/2)`；不是复制品返回 `None`（此时不需要任何处理）。
///
/// 为什么必须归一化：复制品里"1280×800"上一半像素是重复值，独立空间样本只有 640×400。
/// 若仍按 1280 跑，`scan_step_window_px=10` 实际只跨 5 个独立样本（判据变松一半），
/// 抽稀 `STEP=4` 只覆盖 2 个独立像素（同一测量被四个采样点重复计权），
/// `rms` 统计因此偏乐观——三个后果全是清单里没写的隐性偏差。
pub(super) fn detect_2x2_dup(d: &[u16], w: usize, h: usize) -> Option<(usize, usize)> {
    // 尺寸必须是偶数才谈得上 2×2 对齐；奇数尺寸说明这条流没走复制路径
    if w < 8 || h < 8 || w % 2 != 0 || h % 2 != 0 {
        return None;
    }
    let (mut same, mut tot) = (0usize, 0usize);
    for y in (0..h - 1).step_by(2) {
        for x in (0..w - 1).step_by(2) {
            let (a, b) = (d[y * w + x], d[y * w + x + 1]);
            let (c, e) = (d[(y + 1) * w + x], d[(y + 1) * w + x + 1]);
            // 全 0 = 该块无深度（反光/超量程），不参与判定
            if a == 0 && b == 0 && c == 0 && e == 0 {
                continue;
            }
            tot += 1;
            if a == b && a == c && a == e {
                same += 1;
            }
        }
    }
    // 样本太少（大片无深度）时不下结论：宁可当"不是复制品"，也不要在无效帧上误降采样
    if tot < 200 {
        return None;
    }
    if same as f64 / tot as f64 >= DUP2X_HIT {
        Some((w / 2, h / 2))
    } else {
        None
    }
}

/// 2×2 降采样：取每块**左上角**像素。
///
/// 与 [`detect_2x2_dup`] 同源：命中判据就是"四相位同值"，所以取哪一个相位都等价；
/// 固定取左上角保证逐帧口径一致（不同相位取值会让同一像素在两帧间差一个量化级）。
pub(super) fn downsample_2x(d: &[u16], w: usize, h: usize) -> Vec<u16> {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        let row = (2 * y) * w;
        for x in 0..nw {
            out.push(d[row + 2 * x]);
        }
    }
    out
}

/// 5×5 中值去噪（返回的数组只用于**判连通**，不参与反投影）。
///
/// 对有效像素做 **5×5 中值**（25 格里至少 9 格有效才处理，否则保留原值）：抑制椒盐 +
/// 压掉工件表面的深度起伏。实机复采显示 3×3 下工件表面相邻像素差 >15mm 仍占 1.0%，
/// 噪声被台阶判据当假墙把域切成 92/45 块——用户定改为 5×5。
fn median_fill(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut smooth = z_mm.to_vec();
    if w < 5 || h < 5 {
        return smooth;
    }
    // 5×5 半径 2：25 格至少 9 格有效才处理（与原 3×3 的 3/9 同口径），否则保留原值
    const R: isize = 2;
    let mut nb: Vec<f64> = Vec::with_capacity(25);
    for y in (R as usize)..(h - R as usize) {
        for x in (R as usize)..(w - R as usize) {
            let idx = y * w + x;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            nb.clear();
            for dy in -R..=R {
                for dx in -R..=R {
                    let v = z_mm[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if v > 0.0 {
                        nb.push(v);
                    }
                }
            }
            if nb.len() >= 9 {
                nb.sort_by(cmp_f64);
                smooth[idx] = nb[nb.len() / 2];
            }
        }
    }
    smooth
}

/// 保边双边滤波（半径 2px、空间 σ=1.5px、值域 σ=2.5mm，本来就是 5×5 窗口）。
///
/// 只对有效像素（>0）求加权平均，值域核抑制跨台阶/大飞点的混合，作为 5×5 中值后的
/// 空间精修；空地/边缘保持原值。
fn depth_bilateral(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    const RAD: isize = 2;
    const SIG_S: f64 = 1.5;
    const SIG_R: f64 = 2.5;
    let mut out = z_mm.to_vec();
    if w < 5 || h < 5 {
        return out;
    }
    let inv_ss = 1.0 / (2.0 * SIG_S * SIG_S);
    let inv_sr = 1.0 / (2.0 * SIG_R * SIG_R);
    for y in (RAD as usize)..(h - RAD as usize) {
        for x in (RAD as usize)..(w - RAD as usize) {
            let idx = y * w + x;
            let c = z_mm[idx];
            if c <= 0.0 {
                continue;
            }
            let mut sw = 0.0f64;
            let mut sz = 0.0f64;
            for dy in -RAD..=RAD {
                for dx in -RAD..=RAD {
                    let v = z_mm[((y as isize + dy) as usize) * w + (x as isize + dx) as usize];
                    if v <= 0.0 {
                        continue;
                    }
                    let ds2 = (dx * dx + dy * dy) as f64;
                    let dv = v - c;
                    let wt = (-ds2 * inv_ss - dv * dv * inv_sr).exp();
                    sw += wt;
                    sz += wt * v;
                }
            }
            if sw > 0.0 {
                out[idx] = sz / sw;
            }
        }
    }
    out
}

/// 阶段 3：**空间**降噪——中值去孤立飞点 + 半径 2px 的保边双边。
pub(super) fn spatial_denoise(z_mm: &[f64], dw: usize, dh: usize) -> (Vec<f64>, Vec<f64>) {
    // ---- 1.5) 只做 3×3 中值去噪（**不补洞**）----
    //
    // 顺序很重要：先补洞再判边缘，等于拿"填出来的高度"去判断边界——背景会被填成工件面高度、
    // 整幅画面连成一片（现场网格铺满全屏就是这么来的）。补洞放到最大域确定之后（第 3 步）。
    // 先 3×3 中值去孤立飞点，再做半径 2px 的保边双边加权（空间 σ=1.5px、值域 σ=2.5mm），
    // 对跨台阶边界用值域核截断，避免把背景/桌面深度混到工件面上。
    let z_median = median_fill(z_mm, dw, dh);
    crate::trace::stage_raw_u16("step_04_median", &z_median, dw, dh, true);
    let z_smooth = depth_bilateral(&z_median, dw, dh);
    crate::trace::stage_raw_u16("step_05_bilateral", &z_smooth, dw, dh, true);
    (z_median, z_smooth)
}

/// 在**已确定的工件域内部**补细缝（无深度像素若 8 邻域里 ≥6 个属于最大域，就归入它）。
///
/// 这一步必须放在**边缘判断之后**：先补再判边缘，等于拿"填出来的高度"去判断哪里是边界，
/// 背景会被填成工件面高度、整幅画面连成一片（现场网格铺满全屏就是它）。
/// 补进来的像素只用于 ROI/连续性统计，**不参与反投影**（原始深度为 0）。
pub(super) fn fill_domain_holes(
    z_mm: &[f64],
    label: &mut [u32],
    best: u32,
    w: usize,
    h: usize,
) -> usize {
    let mut filled = 0usize;
    if w < 3 || h < 3 {
        return filled;
    }
    loop {
        let mut changed = false;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                // 只填"无深度"像素；有效深度但属于别的域（台面）不填
                if label[idx] == best || z_mm[idx] > 0.0 {
                    continue;
                }
                let mut n = 0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if label[(y as isize + dy) as usize * w + (x as isize + dx) as usize] == best {
                            n += 1;
                        }
                    }
                }
                if n >= 6 {
                    label[idx] = best;
                    filled += 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    filled
}

/// 把相机深度图换成**到基准面的有符号高度**（mm），供分带与选域使用。
///
/// 逐像素反投影到相机系，再点乘基准面法向得到到面的距离；`0` 表示该像素没有深度。
/// 符号取决于 `t_b_p` 的 z 轴朝向，只用于相对比较（分带只看高度差，不看绝对值）。
///
/// 为什么不在相机深度上分带：斜视时深度图里有一条线性倾斜，工件与背景的落差会随位置
/// 变化，阈值没法定；转成高度后倾斜被基准面吸收，判据的单位也变成物理毫米。
/// 反投影仍用原始相机深度，两者互不影响。
pub(super) fn height_above_plane(z_mm: &[f64], m: &ViewMeta, t_b_p: &[f64; 7]) -> Vec<f64> {
    let mut out = vec![0.0f64; m.dw * m.dh];
    let Ok(t_b_p) = crate::public::geom::pose7_to_iso(t_b_p) else {
        return out;
    };
    // 基准面在**相机系**下的法向与过点偏移：逐像素只剩一次点乘
    let t_ci_p = m.t_b_ci.inverse() * t_b_p;
    let n_ci = t_ci_p.rotation * na::Vector3::z();
    let d_ci = n_ci.dot(&t_ci_p.translation.vector);
    for dv in 0..m.dh {
        for du in 0..m.dw {
            let idx = dv * m.dw + du;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            // 深度像素 → 彩色像素（两路分辨率不同，与反投影同一换算）
            let u = du as f64 * m.fw as f64 / m.dw as f64;
            let v = dv as f64 * m.fh as f64 / m.dh as f64;
            let p_cam = crate::vision::pnp::unproject(u, v, z_mm[idx], m.intr);
            out[idx] = n_ci.dot(&p_cam) - d_ci;
        }
    }
    out
}
