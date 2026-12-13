//! 工作面识别的三条来源：示教/探针点、CAD 三角网格（STL）、深度点云。
//!
//! 三条来源的**唯一区别是"点从哪来"**，之后都走同一条链：
//!
//! ```text
//! 点云（w 系）──→ 分片 ──→ 代数初值 ──→ 几何精修 ──→ patches[]
//! ```
//!
//! 所以下游（求值 / 求交 / 安全门 / 姿态 / 生成）**一份代码、一套单测**。来源只留在
//! `patches[].fit.source` 里，供拒跑判据与诊断用。
//!
//! # 为什么不做在线深度
//!
//! 现硬件（Gemini 305，视距 ~225mm 贴下限）深度有效率 **39%**、孔间法向夹角 p50 **18.3°**。
//! 逐点深度定法向等于把 18.3° 的噪声直接送进 `L·δθ`（`L=50mm` → 16mm）。所以深度只以
//! **离线点云文件**的形式进来：点负责"在哪里"，法向永远由拟合出的面方程给。
//!
//! # CAD 只当样本，不当真相
//!
//! STL 的顶点是**拟合样本**，必须过 `rms ≤ 0.5mm` 的门。制造与装配偏差 0.5~2mm 是常态，
//! 若把网格当"几何真相"，这些偏差会被"看起来对"藏起来。STEP/IGES 需要 B-rep 内核
//! （OpenCASCADE 级），明确不支持——离线导出 STL 即可。

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use nalgebra as na;

use crate::planning::surface::{BezierPatch, FitStat, NurbsData, Surface, SurfPatch, fit_patch};

/// 拟合时最多用多少个点（STL 动辄几十万顶点，全喂进去既慢又被密集区主导）。
const MAX_FIT_POINTS: usize = 5000;

/// 单片平面：`2.4` 建完基准面后调用，`z_mm` 是工作面相对基准面的高度（工件在基准面下方时为负）。
///
/// 这条路径覆盖"平板工件"：面模型就是一张平面，`(u,v)` 与基准面坐标逐位一致。
pub fn from_plane(t_b_p: [f64; 7], plane_id: &str, z_mm: f64) -> Surface {
    let mut s = Surface::plane(t_b_p, z_mm, &new_surface_id(), plane_id);
    s.basis = "plane".to_string();
    s.stats.frames = 1;
    s
}

/// 用一批**基座系（`b`）点**（米）拟合单片，产出完整 [`Surface`]。
///
/// 参数名沿用历史的 `points_w_m`，但入参是 `b` 系点：`fit_patch` 用 `t_b_p` 把它搬进 `p` 系，
/// 所以调用方直接传 `t_b_ci` 反投影出来的点即可，不需要自己换系。
///
/// `source` 写进 `FitStat`：`probe`（示教/探针）/ `cad`（STL）/ `depth`（点云）。
///
/// **不在这里挖洞**：洞由上游（`depth_cloud_from_camera` 的 RGB 特征掩膜）在**像素域**挖好，
/// 到这一步点云已经是"干净的面"。拿**旧面的障碍**在这里挖洞是错的——
/// `3.2` 建的是新工作面，旧 `(u,v)` 描述的不是当前这张面（换件后更不代表螺钉位置）。
///
/// **深度来源先过一道迭代剔除**（[`reject_residual_outliers`]）：这是整条链上**唯一**
/// 按残差剔点的地方。`probe`/`cad` 的点本身可信（示教点是人给的、STL 是模型），
/// 只有相机深度会带着成片的反光飞点进来。
pub fn from_points(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
) -> Result<Surface> {
    ensure!(
        points_w_m.len() >= 3,
        "拟合工作面至少要 3 个点（给了 {}）：示教 8~12 点、或导入点云/STL",
        points_w_m.len()
    );
    let mut pts = thin(points_w_m, MAX_FIT_POINTS);
    // 深度的不可信点占比能到 30~57%，不剔的话全量最小二乘会被它们拉歪：报告口径下
    // 全场 rms 5.03mm / 主体 1.54mm，差 3 倍多。
    if source == "depth" {
        pts = reject_residual_outliers(&pts, t_b_p);
    }
    // 先试单片二次面（平面/柱/球/锥：闭式、逐位可验、参数少）；描述不了就降级为
    // **全局 NURBS**（存 NURBS、算 Bézier），与 `from_stl` 同一条策略。
    // 控制点间距在这里定一次，两处降级用它——自适应模式下要看实际点数与 bbox（见 `NURBS_CTRL_MM`）
    let ctrl_mm = pick_ctrl_mm(&pts);
    match fit_patch(&pts, t_b_p, source) {
        Ok(fitted) if fitted.fit.rms_mm <= 0.5 => {
            Ok(build_quadric(fitted, &pts, t_b_p, plane_id, model_id, source))
        }
        Ok(fitted) => {
            println!(
                "[面] 单片二次面残差 {:.2}mm 超限（门限 0.5mm）→ 降级为**全局 NURBS**（一次拟合、C² 连续）",
                fitted.fit.rms_mm
            );
            // depth 走带剔除的那条：上面 `reject_residual_outliers` 在二次面不可信时
            // 是主动跳过的，真正剔点发生在这里（依据是 NURBS 面，见函数头）
            if source == "depth" {
                from_global_nurbs_robust(&pts, t_b_p, plane_id, model_id, ctrl_mm, source)
            } else {
                from_global_nurbs(&pts, t_b_p, plane_id, model_id, ctrl_mm, source, None)
            }
        }
        Err(e) => {
            println!("[面] 二次面拟合不成立（{e}）→ 降级为**全局 NURBS**（一次拟合、C² 连续）");
            if source == "depth" {
                from_global_nurbs_robust(&pts, t_b_p, plane_id, model_id, ctrl_mm, source)
            } else {
                from_global_nurbs(&pts, t_b_p, plane_id, model_id, ctrl_mm, source, None)
            }
        }
    }
}

/// 从相机**实时深度**取一帧点云（基座系，米），供 3.2 直接拟合面。
///
/// 链路：深度图（`0.1mm` 原始值）→ 按宽高比映射到彩色像素 → `pnp::unproject` 去畸变反投影
/// （彩色内参）→ 乘手眼 `T_b_ci` → 基座系毫米 → 米。**不读任何文件**。
///
/// 与"点云文件"路径的区别只是"点从哪来"，之后同样进 [`from_points`] 拟合、同样过
/// `rms ≤ 0.5mm` 的门。深度有效率在现场约 39%（Gemini 305、视距 225mm），所以：
/// 按 `step` 抽稀、丢掉 `0`（无效）与量程外的点，并在终端报有效率。
/// `3.2` 深度建面的产物：点云 + 建面时的相机位姿。
pub struct DepthScan {
    /// 点云（`b` 系，米；已按粗识别的圆掩膜挖过洞）
    pub points: Vec<na::Vector3<f64>>,
    /// 建面时的相机位姿（`b` 系，mm）
    pub t_b_ci: crate::vision::Iso,
    /// **同一批帧**上跑出的粗识别结果（`3.3` 的流程，面用 `2.4` 的基准面）。
    /// 建完面后用它精定位，不再重新取帧。
    pub rough: Vec<crate::vision::obs_session::LandedObs>,
    /// 粗识别那一步的 `t_ci_p`（相机 ← `p`，mm）；精定位必须用同一个视位
    pub t_ci_p: crate::vision::Iso,
}

/// **纯计算入口**：吃"按调用顺序给帧"的闭包，产出建面用的点云。
///
/// 与 [`depth_cloud_from_camera`] 的关系：本函数**不碰相机、不碰机器人**（相机位姿由调用方
/// 给、帧由闭包给），所以既能给现场用（薄壳把相机 `grab` 塞进来），也能给离线/仿真用
/// （把预先录好或合成的帧序列一个个吐出来）。算法主体在两者之间**只有一份**。
///
/// **为什么必须由调用方给 `t_b_ci`**：相机是手内相机，深度像素要先反投影到相机系、
/// 再乘 `T_b_ci` 才落到基座系。降噪 + 扫描 + 挖洞要几十~几百毫秒，臂在动时**两次读位姿会错位**，
/// 所以整批帧必须共用**取帧那一刻**的一个位姿（`surface_scan` 与 `3.3` 的粗识别同源）。
///
/// **为什么还要 `t_b_p`**：分带与选域在"到基准面的高度"上做，不在相机深度上做——斜视时
/// 深度图里那条线性倾斜会被基准面吸收掉，判据的单位也变成物理毫米。反投影仍用相机深度。
///
/// `robot` 只给"粗识别掩膜"用：`run_detect` 在**已给位姿**时不会读它，所以离线/仿真
/// 传 `None` 也能跑**完整**链（掩膜照常，读的是工序文件里的 `surface` 与板区）。
///
/// `grab` 返回 `None` 表示这一帧没取到（相机没起来 / 丢帧），与现场路径的"跳过该帧"一致。
/// `release` 在"帧取齐、段内鲁棒均值压完"那一刻调用一次——现场用它把相机源还回去，离线传 `|| {}`。
pub fn depth_cloud_from_frames<F, R>(
    cfg: &crate::config::AppConfig,
    t_b_ci: crate::vision::Iso,
    t_b_p: [f64; 7],
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    mut grab: F,
    release: R,
) -> Result<DepthScan>
where
    F: FnMut() -> Option<crate::vision::Frame>,
    R: FnOnce(),
{
    crate::vision::ensure_calibrated(cfg)?;
    // 曲率惩罚是 `from_global_nurbs` 的内部开关（`&self` 之外没有配置通道，见
    // `NURBS_CURV_K` 的说明），在这里按本次调用的配置设一次。
    set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .context("内参未标定（先做 2.1 内参标定）")?;
    // ---- 取帧 + 段内鲁棒均值（**流式**：一段取完就压成一张图）----
    //
    // 白色板面的单帧深度噪声大（诊断图上的云状纹理）。降噪分两级，都在时域：
    // **段内鲁棒均值**剔飞点（MAD 剔离群后再平均），**段间平均**压随机噪声（√n）。
    // 帧数与分段数取 `vision.camera.depth.temporal_segments / frames_per_segment`（默认 3×5）。
    //
    // **流式**：不在内存里攒 n×m 帧（默认 15 帧 ≈ 120MB），而是一段 m 帧取完就地做逐像素鲁棒均值，
    // 只保留这一张段结果图（约 8MB），原始帧随作用域释放。峰值内存从 `n×m` 帧降到 `m+n` 帧，
    // 帧数上限因此只受"取帧耗时"约束，不受内存约束。
    // 相机源按需打开，取完立刻还回去（预览线程还要用）。
    let n_seg_want = cfg.vision.camera.depth.temporal_segments.max(1);
    let m_seg_want = cfg.vision.camera.depth.frames_per_segment.max(1);
    // MAD 倍数阈值：`<= 0` 按 3.0（正态下约留 99.7%），配错时不至于把样本全剔光
    let mad_k = if cfg.vision.camera.depth.mad_k > 0.0 {
        cfg.vision.camera.depth.mad_k
    } else {
        3.0
    };
    // 硬上限：一帧深度按 640×480×f64 ≈ 2.5MB（若深度流给 1280×800 则约 8MB），
    // 取帧耗时也正比于帧数（30fps 下 32 帧约 1s）。
    // 配置写错（比如 100×100）按上限截断，段数一起截，保证每段至少 1 帧。
    const MAX_TOTAL_FRAMES: usize = 32;
    let total_want_cfg = n_seg_want * m_seg_want;
    if total_want_cfg > MAX_TOTAL_FRAMES {
        println!(
            "[深度] ⚠ 配置 {n_seg_want}×{m_seg_want} = {total_want_cfg} 帧超过上限 {MAX_TOTAL_FRAMES}\
             （取帧耗时护栏），本次按不超过 {MAX_TOTAL_FRAMES} 帧取（段内均分）"
        );
    }
    let total_want = total_want_cfg.min(MAX_TOTAL_FRAMES);
    // 段数、每段帧数：段数不超过总帧数，每段至少 1 帧（`m=1` 时段内没有中值，退化成单帧取样）
    let n_seg = n_seg_want.min(total_want).max(1);
    let m_seg = (total_want / n_seg).max(1);
    // 缓存前 `CACHE_N` 帧（整帧：gray + depth），供同批次的粗识别用。
    // `15` = 深度降噪默认帧数（3 段 × 5）；超过它的帧只服务降噪，不缓存（流式）。
    const CACHE_N: usize = 15;
    let mut cached_frames: Vec<crate::vision::Frame> = Vec::with_capacity(CACHE_N);
    let mut meta: Option<(u32, u32, u32, u32)> = None; // w,h,dw,dh
    let mut dw = 0usize;
    let mut dh = 0usize;
    // **源**分辨率（相机实际吐出的深度图尺寸）；`(dw, dh)` 是**工作**分辨率。
    // 两者只在"深度图是 2×2 复制放大"时不同（见下面的 `dup2x`）。
    let mut src_w = 0usize;
    let mut src_h = 0usize;
    // 深度图是否为 2×2 复制放大：命中时 `(dw, dh) = (src_w/2, src_h/2)`，逐帧先降采样再进降噪。
    let mut dup2x = false;
    // 每段的逐像素鲁棒均值图（`0` = 该像素在这一段无效）
    let mut seg_maps: Vec<Vec<f64>> = Vec::with_capacity(n_seg);
    let mut got_total = 0usize;
    for _seg in 0..n_seg {
        let mut frames: Vec<Vec<f64>> = Vec::with_capacity(m_seg);
        for _ in 0..m_seg {
            let Some(f) = grab() else { continue };
            if cached_frames.len() < CACHE_N && !f.gray.is_empty() {
                cached_frames.push(f.clone());
            }
            let Some(d) = &f.depth else { continue };
            let (fdw, fdh) = (f.depth_w as usize, f.depth_h as usize);
            if fdw == 0 || fdh == 0 || d.len() < fdw * fdh {
                continue;
            }
            if meta.is_none() {
                meta = Some((f.w, f.h, f.depth_w, f.depth_h));
                src_w = fdw;
                src_h = fdh;
                dw = fdw;
                dh = fdh;
                // 用**第一帧**判一次就锁住：相机不会中途改变放大方式。
                // 判出来是复制品就一路按真实像素走（`win`/`STEP` 的 px 口径随之变成真实像素）。
                if let Some((nw, nh)) = detect_2x2_dup(d, fdw, fdh) {
                    println!(
                        "[深度] ⚠ 深度图是 **2×2 复制放大**（{fdw}×{fdh} 的四相位同值率 ≥{:.0}%）：\
                         真实独立样本只有 {nw}×{nh}。后续按真实分辨率处理——\
                         `scan_step_window_px` / 抽稀步长的 px 口径因此都指**真实像素**",
                        100.0 * DUP2X_HIT
                    );
                    dup2x = true;
                    dw = nw;
                    dh = nh;
                }
            }
            // 尺寸与首帧不一致的帧直接丢：相机不支持中途改流，真变了说明配置被动过
            if fdw != src_w || fdh != src_h {
                continue;
            }
            let raw: std::borrow::Cow<'_, [u16]> = if dup2x {
                std::borrow::Cow::Owned(downsample_2x(d, fdw, fdh))
            } else {
                std::borrow::Cow::Borrowed(&d[..])
            };
            frames.push(
                raw.iter()
                    .map(|&r| {
                        let z = r as f64 * crate::vision::frame::DEPTH_UNIT_MM;
                        if (100.0..=3000.0).contains(&z) { z } else { 0.0 }
                    })
                    .collect(),
            );
        }
        got_total += frames.len();
        // 首帧还没取到（相机没起来）时连尺寸都没有，这一段直接跳过；正常情况第一段就能锁尺寸
        if dw == 0 || dh == 0 {
            continue;
        }
        // 段内逐像素**鲁棒均值**（MAD 剔除离群后再平均）。**过半判据用计划帧数 `m_seg`**
        // （不是实际取到的帧数）：丢帧时这一段的可信度就该先掉下来，而不是"只取到两帧也照样算"。
        let mut seg_map = vec![0.0f64; dw * dh];
        {
            let mut buf: Vec<f64> = Vec::with_capacity(frames.len());
            for idx in 0..dw * dh {
                buf.clear();
                for f in &frames {
                    let v = f[idx];
                    if v > 0.0 {
                        buf.push(v);
                    }
                }
                if buf.len() * 2 >= m_seg {
                    seg_map[idx] = robust_mean(&mut buf, mad_k, crate::vision::frame::DEPTH_UNIT_MM);
                }
            }
        }
        seg_maps.push(seg_map);
        // `frames` 在这里离开作用域 —— 本段 m 帧原始深度立刻释放，不累积到整条链路
    }
    // 帧取齐、段内鲁棒均值压完 → 立刻把相机源还回去（后面全是纯计算，不占相机；
    // 预览线程与 `run_detect` 都不会被这段计算挡住）。离线调用传的是空闭包。
    release();
    // 彩色/深度分辨率只用于下面那行统计打印；`dw`/`dh` 是首帧锁定后的 usize 版本。
    let (fw, fh, fdw, fdh) =
        meta.context("相机的深度流没有出帧：检查 `vision.camera.depth` 是否启用、相机是否被占用")?;
    ensure!(got_total > 0, "没有取到任何带深度的帧");
    // 计划取帧数是 `n_seg × m_seg`（`total_want` 可能除不尽，例如 32/3 → 每段 10 帧 = 30），
    // 判据不能拿 `total_want` 比，否则每次都会误报"相机丢帧"。
    let planned_frames = n_seg * m_seg;
    if got_total < planned_frames {
        println!(
            "[深度] ⚠ 只取到 {got_total}/{planned_frames} 帧（相机丢帧），仍按 {n_seg} 段 × {m_seg} 帧降噪"
        );
    }
    println!(
        "[深度] 时域降噪（流式）：{n_seg} 段 × {m_seg} 帧（配置 {n_seg_want}×{m_seg_want}，\
         实取 {got_total} 帧、{}/{} 段可用）—— 段内 MAD 剔除（k={mad_k:.1}）→ 平均 → 段间平均 → 3×3 空间中值",
        seg_maps.len(),
        n_seg
    );
    // ---- 1.4) 段间逐像素平均 → 基础深度图（`0` = 无效 / 超量程）----
    //
    // 段内鲁棒均值只留下"每段一个代表值"，随机噪声已经在段内压过 √m；把 n 段代表值平均
    // 再压 √n。**顺序不能倒**：平均不是鲁棒估计，先平均会被单个飞点把整段拉偏。
    // 段间同样过半数：`n=3` 至少 2 段有效；`n=1` 退化成"这一帧有值就用"（老行为）。
    let mut z_mm = vec![0.0f64; dw * dh];
    let mut valid_n = 0usize;
    let mut buf: Vec<f64> = Vec::with_capacity(seg_maps.len());
    for idx in 0..dw * dh {
        buf.clear();
        for m in &seg_maps {
            let v = m[idx];
            if v > 0.0 {
                buf.push(v);
            }
        }
        if buf.len() * 2 >= n_seg {
            z_mm[idx] = buf.iter().sum::<f64>() / buf.len() as f64;
            valid_n += 1;
        }
    }
    ensure!(
        valid_n > 0,
        "这一帧没有任何有效深度（检查 `vision.camera.depth`、视距与反光）"
    );

    // ---- 1.5) 只做 3×3 中值去噪（**不补洞**）----
    //
    // 顺序很重要：先补洞再判边缘，等于拿"填出来的高度"去判断边界——背景会被填成工件面高度、
    // 整幅画面连成一片（现场网格铺满全屏就是这么来的）。补洞放到最大域确定之后（第 3 步）。
    let z_smooth = median_fill(&z_mm, dw, dh);

    // ---- 1.6) 诊断落盘：只存一张"时域降噪后、边缘判断前"的灰度 PNG ----
    //
    // 现场定位"边缘/分带判据为什么不对"时看这张：暗=近、亮=远、全黑=无深度。
    // 路径与标定图同目录（`paths.vision_calib_dir`，绝对路径）。
    {
        let stamp = crate::public::utils::now_stamp();
        let dir = cfg.paths.vision_calib_dir.trim_end_matches(['/', '\\']);
        let _ = std::fs::create_dir_all(dir);
        let p_smooth = format!("{dir}/depth_smooth_{stamp}.png");
        // 自适应灰度映射：按**本帧**有效深度的 P2~P98，对比度拉满（跨帧不再可比，但看细节更清楚）。
        // 板面与布面只差 20~30mm 时，固定 150~400 的映射只有 10 级灰度差，几乎看不出边界。
        let mut vals: Vec<f64> = z_smooth.iter().filter(|&&v| v > 0.0).copied().collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = |f: f64| -> f64 {
            if vals.is_empty() {
                return 0.0;
            }
            let i = ((vals.len() - 1) as f64 * f).round() as usize;
            vals[i.min(vals.len() - 1)]
        };
        let (z_lo, z_hi) = (q(0.02), q(0.98));
        match dump_depth_png(&z_smooth, dw, dh, z_lo, z_hi, &p_smooth) {
            Ok(()) => println!(
                "[深度] 诊断图（时域降噪后、边缘判断前）：{p_smooth}（灰度 {z_lo:.1}~{z_hi:.1}mm）"
            ),
            Err(e) => println!("[深度] 诊断图写失败：{e:#}"),
        }
    }

    // ---- 2) 转到基准面：`h` = 到基准面的有符号高度 ----
    //
    // 分带与选域一律在 `h` 上做，不在相机深度上做：斜视时深度图里那条线性倾斜被基准面
    // 吸收掉，判据的单位也变成物理毫米（与视距、分辨率无关）。反投影仍用原始相机深度。
    let h_plane = height_above_plane(&z_smooth, dw, dh, fw, fh, &t_b_ci, &t_b_p, intr);
    {
        let mut hv: Vec<f64> = (0..dw * dh)
            .filter(|&i| z_smooth[i] > 0.0)
            .map(|i| h_plane[i])
            .collect();
        if !hv.is_empty() {
            hv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            println!(
                "[深度] 基准面高度：有效 {n} 点，h {lo:.1}~{hi:.1}mm（P2 {p2:.1} / P50 {p50:.1} / P98 {p98:.1}）",
                n = hv.len(),
                lo = hv[0],
                hi = hv[hv.len() - 1],
                p2 = hv[((hv.len() - 1) as f64 * 0.02) as usize],
                p50 = hv[hv.len() / 2],
                p98 = hv[((hv.len() - 1) as f64 * 0.98) as usize],
            );
        }
    }

    // ---- 2.3) 窗口累积差找台阶（墙）----
    //
    // 判据是 `|h(i+W) − h(i)| > 跳变量`，不是相邻像素差：深度边缘的过渡被相机飞点与
    // D2C 对齐摊开到 5~20 像素，相邻一阶差只剩 1~4mm，固定阈值抓不住；窗口累积差判的是
    // "这一段总共跨了多少"，与过渡带多宽无关，陡台阶与缓过渡都能触发。
    //
    // 窗口只负责**判定**，落点是窗口内梯度最大处的 **1px**；外面再套 1px 膨胀把锯齿缝补上
    // （落点逐行独立，噪声会让相邻行差 2px 以上，不补就闭合不了、域选空）。
    //
    // **跳变量自适应**：固定值只对"工件高出背景 ≥ 该值"的场合成立。工件自身起伏 20mm 时，
    // 15mm 会把曲面切出假墙、把完整工件劈成两块（离线实测 22492 → 6377px，跌破 5% 面积门槛）。
    // 自适应把初值绑在**本帧实际落差**上：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置值之间。
    // 域选择失败时再自动回退一次（`× 3/4`），见下面的重扫循环。
    let win = cfg.vision.camera.depth.scan_step_window_px.max(1);
    let jump_cap = cfg.vision.camera.depth.scan_step_jump_mm;
    let (jump0, jump_how) = if cfg.vision.camera.depth.scan_step_jump_auto {
        adaptive_jump_traced(&h_plane, jump_cap)
    } else {
        (jump_cap, format!("自适应已关（`scan_step_jump_auto=false`），固定取配置值 {jump_cap:.1}mm"))
    };
    println!("[深度] 跳变量：{jump0:.1}mm —— {jump_how}");
    let shrink = cfg.vision.camera.depth.domain_shrink_frac;

    // ---- 2.4) 内部区域：**四方向射线扫描 + 选域** ----
    //
    // 每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
    //
    // **为什么不用 flood fill**：那要求墙连成闭环。工件表面噪声大时（σ_z 十几毫米）判据会在
    // 工件内部制造大量假墙，把内部切成几百个碎块，flood fill 拿到的内部只剩画面的一两个百分点。
    // 射线扫描**根本不看内部**——它只找每行/列最外侧那道墙，假墙都在内侧，不参与判断。
    //
    // **边界沿外轮廓走**：每行的落点取该行最外侧的墙，随行连续变化，所以得到的是轮廓而不是矩形；
    // 深度图清晰时贴着工件边缘，噪声只会让边界带锯齿。
    //
    // **唯一的形状失真在凹处**：工件有凹口时，只要该行左右、该列上下都有实体，凹口内仍会满足
    // 四方向约束而被算进来——结果近似凸包。凸形工件不受影响。
    //
    // **整段放在特征预检之前**：域选不出来，后面的挖洞、反投影、拟合全都没有意义，而特征
    // 检测要跑一遍 3.3 的流程（现场约 6 秒）。先确认域合格再跑，不合格立刻退出。
    //
    // **域收缩在扫描内部一次做完**（`shrink`）：逐行把 `left/right`、逐列把 `top/bottom`
    // 各内缩同样多的像素，所以拿到的域**天生不含墙两侧那圈过渡带**，下游（反投影、ROI
    // 有效率、补细缝、拟合）一次全部受益，且不额外遍历。边界处一个像素同时收到前景与背景
    // 的反射，是飞点最密的地方；把它排除掉改善的是**常数偏置**（离线：1.05 → 0.04mm），
    // 不是 rms——所以别指望它把 rms 压下去。
    //
    // **失败回退**：`jump` 定得太高墙就太稀、太低就假墙太多，两头都会让域选不出来。
    // 所以判失败（没围出内部 / 无满足面积门槛的域）时用 `jump × 3/4` 再扫一次，
    // 并把两次的墙占比一起打出来——单看一次的失败信息分不清"墙太稀"还是"墙太碎"。
    let mut tries: Vec<DomainTry> = Vec::with_capacity(2);
    let mut jump_used = jump0;
    let mut picked: Option<DomainPick> = None;
    // 定案那次的墙图，给域内分层用（"两层交界是否落在台阶墙上"是它的核心判据）
    let mut wall_used: Option<Vec<bool>> = None;
    for k in 0..2 {
        let jump_try = if k == 0 { jump0 } else { jump0 * 0.75 };
        // 两轮算出来的 jump 相同时（`jump0` 极小）省掉第二次却仍要报告，所以用 `> 1e-9` 判重
        if k > 0 && (jump_try - jump0).abs() <= 1e-9 {
            break;
        }
        let wall = dilate(&depth_step_wall(&h_plane, dw, dh, win, jump_try), dw, dh);
        let n_wall = wall.iter().filter(|&&b| b).count();
        let (inside, margin) = ray_scan_domain(&wall, dw, dh, shrink);
        let n_inside = inside.iter().filter(|&&b| b).count();
        let (label, _max_label, _max_n) = label_components(&inside, dw, dh);
        let n_dom = label.iter().copied().max().unwrap_or(0);
        let (best_label, best_n) = pick_work_domain(&label, &z_smooth, dw * dh, n_dom);
        let ok = n_inside > 0 && best_n >= 9;
        println!(
            "[深度] 台阶/域（第 {} 次）：窗口 {win}px、跳变 >{jump_try:.1}mm、收缩 {shrink_pct:.1}%\
             （{mx}×{my}px）→ 墙 {n_wall} 像素（{wpct:.1}%）、内部 {n_inside} 像素、域 {n_dom} 个、\
             最大 {best_n} 像素（{bpct:.1}% 全帧）{verdict}",
            k + 1,
            shrink_pct = 100.0 * shrink,
            mx = margin[0],
            my = margin[1],
            wpct = 100.0 * n_wall as f64 / (dw * dh).max(1) as f64,
            bpct = 100.0 * best_n as f64 / (dw * dh).max(1) as f64,
            verdict = if ok { "" } else { " → 判失败" }
        );
        tries.push(DomainTry { jump: jump_try, n_wall, n_inside, n_dom, best_n });
        if ok {
            jump_used = jump_try;
            wall_used = Some(wall.clone());
            picked = Some(DomainPick { label, best_label, best_n });
            break;
        }
        if k == 0 {
            println!("[深度] 跳变 {jump_try:.1}mm 选不出工作面 → 回退到 {:.1}mm（× 3/4）再扫一次", jump0 * 0.75);
        }
    }
    let mut picked = match picked {
        Some(p) => p,
        None => {
            // 两次都失败：把两次的四个指标并排打出来，这样才能判断往哪个方向调。
            let detail = tries
                .iter()
                .map(|t| {
                    format!(
                        "jump {:.1}mm → 墙 {:.2}% / 内部 {} / 域 {} / 最大域 {}px",
                        t.jump,
                        100.0 * t.n_wall as f64 / (dw * dh).max(1) as f64,
                        t.n_inside,
                        t.n_dom,
                        t.best_n
                    )
                })
                .collect::<Vec<_>>()
                .join("；");
            anyhow::bail!(
                "两次台阶判据都选不出工作面（窗口 {win}px、收缩 {:.1}%，全帧 {dw}×{dh}）：\n        \
                 {detail}\n        \
                 判据：① 必须围出内部区域（每行/每列都得有墙）；② 最大域面积 ≥ 5% 全帧、≥ 9 像素。\n        \
                 排查：墙占比 < 0.5% 说明跳变量太高（判据跨不过去）——把 `scan_step_jump_mm` 调小，\
                 或确认 `scan_step_jump_auto` 是开的；墙占比 > 8% 但域碎成几百块说明假墙太多\
                 （工件表面噪声主导），先解决材质/照明而不是继续调判据；\
                 域贴到画面四边说明工件没被相机覆盖完。",
                100.0 * shrink
            )
        }
    };
    let n_wall = tries.last().map(|t| t.n_wall).unwrap_or(0);
    // 域内分层：域选择只保证"墙之间"，不保证"墙之间只有工件"。这里把混进来的
    // 背景/桌面按 z 分层剔掉（判据与取舍见 `split_domain_layers` 的函数头）。
    let wall_used = wall_used.unwrap_or_else(|| vec![false; dw * dh]);
    let (best_label, best_n, n_dom, layer_note) = split_domain_layers(
        &z_smooth,
        &wall_used,
        &mut picked.label,
        picked.best_label,
        dw,
        dh,
        cfg.vision.camera.depth.domain_layer_gap_mm,
        cfg.vision.camera.depth.domain_layer_min_keep,
    );
    if let Some(note) = layer_note {
        println!("[深度] 域内分层：{note}");
    }
    picked.best_label = best_label;
    picked.best_n = best_n;
    // 内部仍可能有 1~2 像素的窄缝，按 8 邻域再补一遍
    let filled_seam = fill_domain_holes(&z_mm, &mut picked.label, picked.best_label, dw, dh);
    let (best_label, best_n) = (picked.best_label, picked.best_n);
    let label = picked.label;
    println!(
        "[深度] 外轮廓定案：jump {jump_used:.1}mm（配置上限 {jump_cap:.1}）、墙 {n_wall} 像素、\
         域 {n_dom} 个、最大 {best_n} 像素（{:.1}% 全帧）、细缝补 {filled_seam} 像素{}",
        100.0 * best_n as f64 / (dw * dh).max(1) as f64,
        if (jump_used - jump0).abs() > 1e-9 {
            format!("——**已回退**（初值 {jump0:.1}mm 失败）")
        } else {
            String::new()
        }
    );

    // ---- 2.5) RGB 特征掩膜：检出的小块整块挖掉 ----
    //
    // 螺钉头/凸台比工作面近 ~3mm，但**现有判据拦不住**：台阶判据的跳变量远大于 3mm，
    // 它们会一路进到点云里把面顶起来。
    //
    // 这里用**像素域**的检出（不需要面，没有循环依赖，首件就能用）：把那一圈深度置 0，
    // 后续连通/反投影自然跳过，等于在面上留个洞，交给 NURBS 的 Laplace 去补。
    //
    // 掩膜一律**包成圆**（不是原始六边形/十字轮廓）：轮廓边缘常有飞点与无效像素，
    // 贴着形状挖会把残留留在点云里。半径 = `外接圆(等效半径×1.5) + 外扩`。
    //
    // **不用深度自己做凸起检测**：深度噪声会让"不该挖的地方"被挖；而识不出特征的位置
    // 本来也没有障碍可言，直接当工作面的一部分更安全。
    let mut masked_px = 0usize;
    // 被掩膜挖掉的像素：**只在反投影阶段跳过**。单独一张表，不改动原始深度与高度图。
    // 分带（2.3）与连通域（2.4）都在掩膜之前就算完了，所以域选择不受掩膜影响。
    let mut muted = vec![false; dw * dh];
    // ---- 2.6) 用**同一批帧**的粗识别结果挖洞 ----
    //
    // 全局只有这一次取帧：灰度帧已经缓存下来，这里交给 `3.3` 的识别流程
    // （多帧 + 板区排除 + 帧数/尺寸筛查）拿圆，再按圆挖深度像素。
    //
    // 掩膜排在**域选择之后**：`muted` 只在反投影阶段生效，不参与墙与连通域，所以域选择
    // 不依赖它；放这里是为了域不合格时能更早退出，不必先等这 6 秒的检测跑完。
    let mut rough = Vec::new();
    let mut t_ci_p = na::Isometry3::identity();
    if !cached_frames.is_empty() {
        // 粗识别要读"工序文件 + 板区 + 3.3 的筛查"，走 `run_detect`；它只在**没给位姿**时才用
        // 机器人句柄。这里一律把取帧时刻的 `t_b_ci` 传下去，所以句柄只做参数占位——
        // 离线/仿真调用（`robot = None`）因此可以跳过掩膜而其余步骤完全一致。
        match crate::vision::obs_session::run_detect(
            cfg,
            robot,
            &crate::vision::feature_detect::FeatureKind::ALL,
            crate::vision::obs_session::DetectMode::DryRun,
            // 3.2 用 `config.vision.detect.backend` 的默认后端（默认神经网络）
            None,
            Some(&cached_frames),
            // 位姿与深度点云同一个（取帧时刻），不再让 `run_detect` 另读一次：
            // 降噪/诊断图/扫描要几十~几百毫秒，臂在动时两次读会错位。
            Some(t_b_ci),
        ) {
            Ok((obs, pose)) => {
                rough = obs;
                t_ci_p = pose;
            }
            Err(e) => println!("[面] 粗识别失败（{e:#}）：本批不做掩膜，按裸点云建面"),
        }
    }
    // 尺度兜底：个别检出没有可信的物方半径时，用本帧有效深度的**中位数**反推 px/mm。
    // 固定常数（2.5）只在视距约 225mm 时接近；换视距后掩膜半径会整体偏大/偏小。
    let z_ref_mm = {
        let mut vals: Vec<f64> = z_smooth.iter().filter(|&&v| v > 0.0).copied().collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if vals.is_empty() { 0.0 } else { vals[vals.len() / 2] }
    };
    let circles: Vec<(f64, f64, f64)> = rough
        .iter()
        .map(|o| {
            let px_per_mm = if o.radius_mm > 0.1 && o.radius_px > 0.5 {
                o.radius_px / o.radius_mm
            } else if z_ref_mm > 0.0 {
                intr.fx / z_ref_mm
            } else {
                2.5
            };
            let r_min = cfg.vision.screw.mask_min_radius_mm * px_per_mm;
            let dilate = cfg.vision.screw.mask_dilate_mm * px_per_mm;
            (o.u_px, o.v_px, o.radius_px.max(r_min) * 1.5 + dilate)
        })
        .collect();
    if !cfg.vision.screw.mask_enable && !circles.is_empty() {
        println!(
            "[深度] 掩膜已关闭（`vision.screw.mask_enable=false`）：{} 个检出不做挖洞，按裸点云建面",
            circles.len()
        );
    }
    if cfg.vision.screw.mask_enable && !circles.is_empty() {
        let sx = dw as f64 / fw.max(1) as f64;
        let sy = dh as f64 / fh.max(1) as f64;
        for &(cu_c, cv_c, r_c) in &circles {
            let cu = cu_c * sx;
            let cv = cv_c * sy;
            let rx = (r_c * sx).max(1.0);
            let ry = (r_c * sy).max(1.0);
            let x0 = ((cu - rx).floor().max(0.0)) as usize;
            let x1 = ((cu + rx).ceil() as i64).clamp(0, dw as i64 - 1) as usize;
            let y0 = ((cv - ry).floor().max(0.0)) as usize;
            let y1 = ((cv + ry).ceil() as i64).clamp(0, dh as i64 - 1) as usize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let nx = (x as f64 - cu) / rx;
                    let ny = (y as f64 - cv) / ry;
                    if nx * nx + ny * ny <= 1.0 && z_smooth[y * dw + x] > 0.0 && !muted[y * dw + x] {
                        muted[y * dw + x] = true;
                        masked_px += 1;
                    }
                }
            }
        }
        println!(
            "[深度] 粗识别掩膜：{} 个圆（半径来自 3.3 的多帧归并 + 筛查），累计挖掉 {masked_px} 个深度像素",
            circles.len()
        );
    }

    // ---- 3) 只反投影外轮廓内的真实深度点（按 `STEP` 抽稀）----
    // 抽稀步长按**工作分辨率**的像素算：640×400 上 step=4 → 约 1.6 万次采样，
    // 足够拟合面又不卡双击菜单。2×2 复制品已被归一化，这里的 4px 就是 4 个独立样本。
    const STEP: usize = 4;
    let mut out: Vec<na::Vector3<f64>> = Vec::new();
    let mut sampled = 0usize;
    for dv in (0..dh).step_by(STEP) {
        for du in (0..dw).step_by(STEP) {
            sampled += 1;
            let idx = dv * dw + du;
            if label[idx] != best_label {
                continue;
            }
            // 只取真实深度点：孔洞填充进来的像素（无深度）与被掩膜挖掉的点都不反投影
            if z_mm[idx] <= 0.0 || muted[idx] {
                continue;
            }
            // 工作像素 → 彩色像素：`dw`/`dh` 是**工作**分辨率，`fw`/`fh` 是彩色。
            // 两者相等（无复制、深度=彩色）时系数为 1；归一化后为 2，仍落在彩色坐标系上，
            // 所以下面的 `unproject` 用彩色内参是对的，不需要缩放 `intr`。
            let u = du as f64 * fw as f64 / dw as f64;
            let v = dv as f64 * fh as f64 / dh as f64;
            let p_cam_mm = crate::vision::pnp::unproject(u, v, z_mm[idx], intr);
            let p_b_mm = t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords;
            out.push(p_b_mm * 0.001); // 毫米 → 米（`from_points` 吃米）
        }
    }

    // ---- 4) 有效率在**工作面 ROI 内**算（不是整帧）----
    //
    // 整帧有效率会被大面积的台面/背景稀释：视野里工件只占 1/4 时，"全帧 39%" 并不代表
    // 工作面质量。这里取最大连通域的外接矩形当 ROI：矩形内有效像素 / 矩形像素数，
    // 孔洞、反光、超量程造成的缺失都会如实反映出来。
    let (mut rx0, mut ry0, mut rx1, mut ry1) = (dw, dh, 0usize, 0usize);
    for idx in 0..dw * dh {
        if label[idx] == best_label {
            let (x, y) = (idx % dw, idx / dw);
            rx0 = rx0.min(x);
            rx1 = rx1.max(x);
            ry0 = ry0.min(y);
            ry1 = ry1.max(y);
        }
    }
    let roi_w = rx1.saturating_sub(rx0) + 1;
    let roi_h = ry1.saturating_sub(ry0) + 1;
    let roi_px = roi_w * roi_h;
    let eff = if roi_px > 0 {
        100.0 * best_n as f64 / roi_px as f64
    } else {
        0.0
    };
    println!(
        "[深度] 一帧 {}x{} / 深度 {}x{}：全帧有效 {valid_n} 点；工作面 ROI {}x{}（{roi_px} 像素）\
         内有效率 {eff:.1}%；抽稀 {sampled} → 反投影 {} 点",
        fw,
        fh,
        fdw,
        fdh,
        roi_w,
        roi_h,
        out.len()
    );
    if eff < 40.0 {
        println!(
            "[深度] 注意：工作面 ROI 内有效率只有 {eff:.1}%（孔洞 / 反光 / 超量程偏多），\
             拟合残差可能偏大；可调整视角或补光后重来"
        );
    }
    ensure!(
        out.len() >= 3,
        "最大连通面抽稀后只剩 {} 个点，拟合不了面：把相机正对工件、避开反光/超量程区再试",
        out.len()
    );
    Ok(DepthScan { points: out, t_b_ci, rough, t_ci_p })
}

/// 现场入口：读机械臂当前位姿 → 打开相机 → 交给 [`depth_cloud_from_frames`]。
///
/// 这里只做三件事（其余全在纯函数里）：①读 `T_b_f` 并与手眼乘出 `T_b_ci`；
/// ②按需打开相机源、取完即还（预览线程还要用）；③把 `grab` 闭包与机器人句柄传下去。
/// 行为与拆分前逐位一致：取帧顺序、丢帧处理、位姿读取时机都没变。
pub fn depth_cloud_from_camera(
    cfg: &crate::config::AppConfig,
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
    t_b_p: [f64; 7],
) -> Result<DepthScan> {
    crate::vision::ensure_calibrated(cfg)?;
    // 手眼 `T_f_ci`（mm）：与 2.4 建系同一份配置
    let f_c = crate::vision::pose7_to_iso(
        &cfg.vision
            .camera
            .to_flange
            .context("手眼未标定（先做 2.2 手眼标定）")?,
    )?;

    // 法兰位姿（**毫米**）：与 2.4/2.5 同源，优先用控制器上报值
    let q = crate::execution::read_robot_state(robot)?;
    let mut solver = crate::planning::KinematicsSolver::new()?;
    let (t_b_f, _from_ctrl) = crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)?;
    let t_b_ci = t_b_f * f_c; // mm

    // 相机源按需打开、**取完即还**（预览线程还要用）。用 `Rc<RefCell<..>>` 让"取帧"与
    // "归还"两个闭包共用同一个源，同时保证归还时机与拆分前一致：帧取齐就还，不等到算完。
    crate::vision::camera::ensure_preview_source(cfg);
    let src = std::rc::Rc::new(std::cell::RefCell::new(crate::vision::camera::take_source()));
    let grab_src = std::rc::Rc::clone(&src);
    let put_src = std::rc::Rc::clone(&src);
    depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        Some(robot),
        move || {
            grab_src
                .borrow_mut()
                .as_mut()
                .and_then(|s| s.grab().ok().flatten())
        },
        move || {
            if let Some(s) = put_src.borrow_mut().take() {
                crate::vision::camera::put_source(s);
            }
        },
    )
}


/// 判"深度图是 2×2 复制放大"的命中阈值（2×2 块内四值全等的比例）。
///
/// 真实图像上这个比例远低于它：两个相邻像素恰好量化到同一档很常见（实测 65%），
/// 但**四个**同时相等且每次都在偶数相位上，只有"先算 640×400、再复制成 1280×800"能做到。
/// 实测四相位 100% 相同，留 0.95 的余量防个别噪声像素。
const DUP2X_HIT: f64 = 0.95;

/// 检测深度图是不是 **2×2 复制放大**（Gemini 305 的 D2C 硬件对齐会这么干）。
///
/// 命中返回真实分辨率 `(w/2, h/2)`；不是复制品返回 `None`（此时不需要任何处理）。
///
/// 为什么必须归一化：复制品里"1280×800"上一半像素是重复值，独立空间样本只有 640×400。
/// 若仍按 1280 跑，`scan_step_window_px=10` 实际只跨 5 个独立样本（判据变松一半），
/// 抽稀 `STEP=4` 只覆盖 2 个独立像素（同一测量被四个采样点重复计权），
/// `rms` 统计因此偏乐观——三个后果全是清单里没写的隐性偏差。
fn detect_2x2_dup(d: &[u16], w: usize, h: usize) -> Option<(usize, usize)> {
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
fn downsample_2x(d: &[u16], w: usize, h: usize) -> Vec<u16> {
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

/// 一组深度样本的**鲁棒均值**：按 MAD 剔掉离群帧，再对剩下的求平均。
///
/// `k` 是 MAD 倍数（配 `vision.camera.depth.mad_k`，`<= 0` 时按 3.0）。
/// `floor` 是尺度下限（传深度量化单位），避免同类值占多数时 `MAD` 算成 0 而把样本全剔光。
///
/// 为什么不用中值：中值只留一个样本，抗离群的上限是"离群帧少于一半"。现场实测工件侧
/// 飞点率 51.6%（`_r33_depth_noise` 实测，27 帧），中值取到的那个样本本身可能就是飞点；
/// 而剔除后求平均既保住了离群免疫，又让剩下的 `n` 帧按 `√n` 压噪声——这是中值给不了的。
///
/// 样本少于 3 帧时无从估计尺度，直接平均（退化到原来的"只压随机噪声"）。
fn robust_mean(buf: &mut [f64], k_mad: f64, floor: f64) -> f64 {
    if buf.is_empty() {
        return 0.0;
    }
    if buf.len() < 3 {
        return buf.iter().sum::<f64>() / buf.len() as f64;
    }
    buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = buf[buf.len() / 2];
    let mut dev: Vec<f64> = buf.iter().map(|v| (v - med).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // 1.4826：正态分布下让 MAD 等于标准差
    let mad = (dev[dev.len() / 2] * 1.4826).max(floor);
    let lim = k_mad * mad;
    let (mut sum, mut n) = (0.0f64, 0usize);
    for &v in buf.iter() {
        if (v - med).abs() <= lim {
            sum += v;
            n += 1;
        }
    }
    // 兜底：理论上至少中值本身落在 `lim` 内，这里仍防一手除零
    if n == 0 {
        med
    } else {
        sum / n as f64
    }
}

/// 3×3 中值去噪 + **细缝**补洞（返回的数组只用于**判连通**，不参与反投影）。
///
/// 两步：
/// 1. 对有效像素做 3×3 中值（抑制椒盐）；
/// 2. 对 `0`（缺失/超量程）像素，仅当 3×3 邻域里**至少 6 个有效值**时才用中位填充。
///
/// 第 2 步的门槛很关键：现场有效率约 39%，若"有 3 个就填"，大面积无深度区（背景/台面、
/// 暗色布面）会被**链式蔓延**填成工件面高度，结果整幅画面连成一个连通域、网格铺满全屏。
/// 要求 6/8 有效，等于只填 1~2 像素宽的细缝，背景保持 `0`、不参与连通。
fn median_fill(z_mm: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut smooth = z_mm.to_vec();
    if w < 3 || h < 3 {
        return smooth;
    }
    let mut nb: Vec<f64> = Vec::with_capacity(9);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            nb.clear();
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let v = z_mm[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
                    if v > 0.0 {
                        nb.push(v);
                    }
                }
            }
            if nb.len() >= 3 {
                nb.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                smooth[idx] = nb[nb.len() / 2];
            }
        }
    }
    smooth
}

/// 在**已确定的工件域内部**补细缝（无深度像素若 8 邻域里 ≥6 个属于最大域，就归入它）。
///
/// 这一步必须放在**边缘判断之后**：先补再判边缘，等于拿"填出来的高度"去判断哪里是边界，
/// 背景会被填成工件面高度、整幅画面连成一片（现场网格铺满全屏就是它）。
/// 补进来的像素只用于 ROI/连续性统计，**不参与反投影**（原始深度为 0）。
fn fill_domain_holes(z_mm: &[f64], label: &mut [u32], best: u32, w: usize, h: usize) -> usize {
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

/// 把深度图存成 8 位灰度 PNG（**诊断用**）：无效 = 黑，有效按 `[z_lo, z_hi]` 线性映射到 60~255。
///
/// 调色板固定（不按帧自适应），这样不同帧之间可以直接对比；两端截断。
/// 现场排查"边缘/分带判据为什么不对"时，看这张图比看终端数字快得多。
fn dump_depth_png(
    z: &[f64],
    w: usize,
    h: usize,
    z_lo: f64,
    z_hi: f64,
    path: &str,
) -> anyhow::Result<()> {
    let mut buf = vec![0u8; w * h * 3];
    let span = (z_hi - z_lo).max(1e-6);
    for (i, &v) in z.iter().enumerate() {
        let g = if v <= 0.0 {
            0u8
        } else {
            let t = ((v - z_lo) / span).clamp(0.0, 1.0);
            (60.0 + 195.0 * t) as u8
        };
        buf[i * 3] = g;
        buf[i * 3 + 1] = g;
        buf[i * 3 + 2] = g;
    }
    crate::analysis::plot_common::save_png_rgb(&buf, w as u32, h as u32, path)
}

/// 把相机深度图换成**到基准面的有符号高度**（mm），供分带与选域使用。
///
/// 逐像素反投影到相机系，再点乘基准面法向得到到面的距离；`0` 表示该像素没有深度。
/// 符号取决于 `t_b_p` 的 z 轴朝向，只用于相对比较（分带只看高度差，不看绝对值）。
///
/// 为什么不在相机深度上分带：斜视时深度图里有一条线性倾斜，工件与背景的落差会随位置
/// 变化，阈值没法定；转成高度后倾斜被基准面吸收，判据的单位也变成物理毫米。
/// 反投影仍用原始相机深度，两者互不影响。
fn height_above_plane(
    z_mm: &[f64],
    dw: usize,
    dh: usize,
    fw: u32,
    fh: u32,
    t_b_ci: &crate::vision::Iso,
    t_b_p: &[f64; 7],
    intr: &crate::config::CameraIntrinsics,
) -> Vec<f64> {
    let mut out = vec![0.0f64; dw * dh];
    let Ok(t_b_p) = crate::public::geom::pose7_to_iso(t_b_p) else {
        return out;
    };
    // 基准面在**相机系**下的法向与过点偏移：逐像素只剩一次点乘
    let t_ci_p = t_b_ci.inverse() * t_b_p;
    let n_ci = t_ci_p.rotation * na::Vector3::z();
    let d_ci = n_ci.dot(&t_ci_p.translation.vector);
    for dv in 0..dh {
        for du in 0..dw {
            let idx = dv * dw + du;
            if z_mm[idx] <= 0.0 {
                continue;
            }
            // 深度像素 → 彩色像素（两路分辨率不同，与反投影同一换算）
            let u = du as f64 * fw as f64 / dw as f64;
            let v = dv as f64 * fh as f64 / dh as f64;
            let p_cam = crate::vision::pnp::unproject(u, v, z_mm[idx], intr);
            out[idx] = n_ci.dot(&p_cam) - d_ci;
        }
    }
    out
}

/// 窗口累积差找深度台阶，返回"墙"掩膜。
///
/// 行方向与列方向各扫一遍：`|h(i+W) − h(i)| > jump` 时，窗口两端都标成墙。
/// `h` 里 `0` 表示该像素没有深度（[`height_above_plane`] 的无效值），窗口任一端无效就不判。
///
/// 为什么不用相邻像素差：深度边缘的过渡被相机的飞点（一个像素同时收到前景与背景的反射）
/// 和 D2C 对齐上采样摊开到 5~20 像素，逐像素只剩 1~4mm，任何固定阈值都跨不过去；
/// 而窗口累积差判的是"这一段总共跨了多少"，与过渡带多宽无关。
fn depth_step_wall(h: &[f64], w: usize, hh: usize, win: usize, jump: f64) -> Vec<bool> {
    let mut wall = vec![false; w * hh];
    let win = win.max(1);
    // 行方向
    if w > win {
        for y in 0..hh {
            let row = &h[y * w..(y + 1) * w];
            for i in 0..w - win {
                let (a, b) = (row[i], row[i + win]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    // 窗口只用来"判定这里有没有台阶"，落点取窗口内**相邻差最大**的那一处，
                    // 只标 1px —— 两端都标会在墙上摊出一条 `win` 宽的空带，把过渡带整片吃进墙里。
                    let mut best = i;
                    let mut best_d = -1.0;
                    for k in i..(i + win) {
                        let (p, q) = (row[k], row[k + 1]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[y * w + best] = true;
                }
            }
        }
    }
    // 列方向
    if hh > win {
        for x in 0..w {
            for j in 0..hh - win {
                let (a, b) = (h[j * w + x], h[(j + win) * w + x]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    let mut best = j;
                    let mut best_d = -1.0;
                    for k in j..(j + win) {
                        let (p, q) = (h[k * w + x], h[(k + 1) * w + x]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[best * w + x] = true;
                }
            }
        }
    }
    wall
}

/// 3×3 膨胀（边界 clamp）。
///
/// 存在理由：台阶墙落点是**逐行独立的**，深度噪声会让每行选出的边界位置左右漂，
/// 相邻行的落点可能差 2px 以上，墙就断成锯齿、轮廓不闭合，[`fill_enclosed_holes`]
/// 会从缺口灌进内部区域、判定为"没有工作面"。1px 膨胀把 1px 的缝补上，墙总宽 2px——
/// 这是保证闭合的**最小值**，不是过渡带（旧版两端各标 1px 时墙带宽 `win+2`，W=20 时约 22px，
/// 那才是把边缘过渡区整片吃掉的过渡带）。
fn dilate(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut any = false;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if mask[yy * w + xx] {
                        any = true;
                    }
                }
            }
            if any {
                out[y * w + x] = true;
            }
        }
    }
    out
}

/// 把**被墙围住的内部区域**整块标出来（孔洞填充）。
///
/// **当前产线不再调用**——2.4 已换成 [`ray_scan_domain`]，因为它不要求墙闭环。这个实现保留
/// 下来作为对照（离线实验里 A 方案就是它），也留着那组单测证明两种判据的差异；改回 flood fill
/// 时直接用即可。
///
/// 从图像四边出发，只在 `!wall` 的像素上做 4 邻域扩散——扩散到的是**外面**（背景），
/// 扩散不到的（被墙环围住的一切，含墙本身、沟槽、无深度的洞）算内部。
/// 返回 `(内部掩膜, 被填进来的像素数)`；填充数 = 内部里属于墙的像素数。
///
/// 为什么障碍是**墙**而不是"无效深度"：背景本身有深度、也是可通行像素，若把它当障碍，
/// 外面就进不来，整个画面会被判成内部（现场实测：最大域 800167 像素 = 78% 全帧）。
///
/// 为什么要填：工件内部的沟槽、沉孔、无深度的小洞同样会被台阶判据围住。若只取
/// `z > 0 && !wall` 的连通域，工件会被这些内部结构切成几块，拿到的只是其中一块。
#[allow(dead_code)]
fn fill_enclosed_holes(wall: &[bool], w: usize, h: usize) -> (Vec<bool>, usize) {
    let n = w * h;
    let mut outside = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    // 四边入栈：边缘上的非墙像素都算外面
    for x in 0..w {
        for &y in &[0usize, h.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        let (x, y) = (idx % w, idx / w);
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if wall[ni] || outside[ni] {
                continue;
            }
            outside[ni] = true;
            stack.push(ni);
        }
    }
    let mut filled = 0usize;
    let inside: Vec<bool> = (0..n)
        .map(|i| {
            let v = !outside[i];
            if v && wall[i] {
                filled += 1;
            }
            v
        })
        .collect();
    (inside, filled)
}

/// 一次"台阶判据 + 域选择"尝试的结果（失败回退时并排打印，见调用点）。
struct DomainTry {
    jump: f64,
    n_wall: usize,
    n_inside: usize,
    n_dom: u32,
    best_n: usize,
}

/// 定案的那一次尝试：连通域标签图 + 选中的域。
///
/// `n_dom` 不在这里存：域内分层会重建标签图（只剩一个域），所以域数由
/// [`split_domain_layers`] 的返回值决定，存在调用点的 `n_dom` 里。
struct DomainPick {
    label: Vec<u32>,
    best_label: u32,
    best_n: usize,
}

/// 台阶跳变量的**自适应初值**：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置上限之间。
///
/// 为什么取 `0.4`：背景到工件是一个满量程落差 `Δh`，而台阶判据真正要越过的是
/// "背景高度"与"工件边缘高度"之间的过渡；实测 0.4Δh 对 15~30mm 的落差都落在
/// 6~12mm 的合理区间，既不切不出墙，也不会把曲面起伏当台阶。
///
/// 为什么用 P2/P98 而不是 min/max：边缘飞点会把极值拉到几十毫米（现场见过 −598mm），
/// 用极值等于让一个坏像素决定整帧的判据。P2/P98 稳得多，代价是"工件只占画面 2% 以下"
/// 时 P98 仍落在背景上、跨度算不出来——那种情况本来就过不了 5% 面积门槛。
///
/// `cap_mm` 是配置里的 `scan_step_jump_mm`，作为**上限**：现场证明过 15mm 能用的场合，
/// 自适应不该反而往上走。
/// 只看数值的薄封装（生产走 [`adaptive_jump_traced`]，它还要生成日志）。
#[cfg(test)]
fn adaptive_jump(h: &[f64], cap_mm: f64) -> f64 {
    adaptive_jump_traced(h, cap_mm).0
}

/// 与 [`adaptive_jump`] 同一条算法，额外返回"这个值是怎么来的"，供日志直接打印。
///
/// 必须把"撞上限"和"真是自适应算出来的"分开报：现场 49mm 的 `h` 跨度会算出 19.6mm，
/// 被上限 15mm 夹住——日志里如果只写 `jump 15.0mm`，读者会以为自适应在起作用，
/// 实际上它一直等于配置值，改了参数也不会变。
fn adaptive_jump_traced(h: &[f64], cap_mm: f64) -> (f64, String) {
    const MIN_MM: f64 = 6.0;
    let cap = cap_mm.max(MIN_MM);
    let mut v: Vec<f64> = h.iter().copied().filter(|&x| x != 0.0).collect();
    if v.len() < 1000 {
        return (cap, format!("有效点只有 {} 个（<1000），不估分位、直接用配置值", v.len()));
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |f: f64| -> f64 {
        let i = ((v.len() - 1) as f64 * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let (p2, p98) = (q(0.02), q(0.98));
    let span = (p98 - p2).abs();
    let raw = 0.4 * span;
    let jump = raw.clamp(MIN_MM, cap);
    let how = if raw > cap {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞上限 {cap:.1}**，取上限"
        )
    } else if raw < MIN_MM {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞下限 {MIN_MM:.1}**，取下限"
        )
    } else {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm")
    };
    (jump, how)
}

/// **四方向射线扫描**：每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
///
/// 相比 [`fill_enclosed_holes`]：**不要求墙连成闭环**。它只找每条扫描线上**最外侧**的那道墙，
/// 内部区域 = 「各行左右墙之间」∩「各列上下墙之间」。工件表面被噪声切出的碎墙全都在最外侧墙
/// 的内侧，射线根本不看它们——这正是它能在 σ_z 十几毫米的深度图上仍然选出完整域的原因。
///
/// **边界沿外轮廓走**：`left[y]`/`right[y]` 取的是第 y 行的最外侧墙，随行连续变化（实测该工件
/// 的 `left` 从 486 一路走到 463 再回来），不会退化成常数，所以拿到的是轮廓而不是矩形。
/// 噪声只会让边界出现锯齿，不会把形状改掉。
///
/// **唯一的形状失真在凹处**：工件若有凹口，只要该行左右两侧都有实体、该列上下两侧都有实体，
/// 凹口内的点仍会同时满足行、列约束而被包含进来——结果**近似凸包**，凹处被填平。凸形工件则
/// 严格贴轮廓。这个工件接近凸形，实测填充率 0.93 是它本身截面接近方形导致的，不是算法矩形化。
///
/// 某一行/列完全没有墙时，那一行/列不参与判断、整行整列都判为外部——那说明工件没被相机覆盖到，
/// 属于该失败的情形。
///
/// `shrink_frac` 是按**墙的 bbox 边长**向内收缩的比例（0 = 不收缩），见调用点
/// （`domain_shrink_frac`）的说明。返回值第二项是实际用上的 `[mx, my]`（像素），
/// 供日志核对"配置的比例到底落成了几个像素"。
fn ray_scan_domain(wall: &[bool], w: usize, h: usize, shrink_frac: f64) -> (Vec<bool>, [usize; 2]) {
    // 每行最左/最右的墙；每列最上/最下的墙。`usize::MAX` 表示该行/列没有墙。
    let mut left = vec![usize::MAX; h];
    let mut right = vec![usize::MAX; h];
    let mut top = vec![usize::MAX; w];
    let mut bottom = vec![usize::MAX; w];

    for y in 0..h {
        for x in 0..w {
            if wall[y * w + x] {
                if left[y] == usize::MAX {
                    left[y] = x;
                }
                right[y] = x;
            }
        }
    }
    for x in 0..w {
        for y in 0..h {
            if wall[y * w + x] {
                if top[x] == usize::MAX {
                    top[x] = y;
                }
                bottom[x] = y;
            }
        }
    }

    // 墙的 bbox：收缩量按它的边长算（与离线实验"掩膜按 bbox 收缩 5%"同口径）。
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if wall[y * w + x] {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    // 一面墙都没有：直接返回空域（调用方按"没围出内部"处理，不再算收缩）
    if !any {
        return (vec![false; w * h], [0, 0]);
    }
    let f = shrink_frac.clamp(0.0, 0.45);
    let mx = (((bx1 - bx0 + 1) as f64) * f).round() as usize;
    let my = (((by1 - by0 + 1) as f64) * f).round() as usize;

    // 按 `[mx, my]` 生成内部区域：逐行把左右各内缩 `mx`，逐列把上下各内缩 `my`。
    let build = |mx: usize, my: usize| -> Vec<bool> {
        let mut inside = vec![false; w * h];
        for y in 0..h {
            if left[y] == usize::MAX {
                continue;
            }
            // `+1` 是原来"两端墙之间不含墙"的那 1px，再往内收 `mx`
            let lo = left[y].saturating_add(1 + mx);
            let hi = right[y].saturating_sub(mx);
            if lo >= hi {
                continue;
            }
            for x in lo..hi {
                if top[x] == usize::MAX {
                    continue;
                }
                if y > top[x].saturating_add(my) && y < bottom[x].saturating_sub(my) {
                    inside[y * w + x] = true;
                }
            }
        }
        inside
    };

    let inside = build(mx, my);
    if (mx > 0 || my > 0) && !inside.iter().any(|&b| b) {
        // 收缩把域吃没了（工件很小 / 贴边）：宁可多含一圈边缘，也不要在能出域时直接失败。
        // 这只在极小工件上发生，正常工件（域占 20% 左右）收缩 2% 不会到这里。
        println!(
            "[深度] 收缩 {:.1}%（{mx}×{my}px，按墙 bbox {}×{}）把域吃没了 → 本次按不收缩处理",
            100.0 * f,
            bx1 - bx0 + 1,
            by1 - by0 + 1
        );
        return (build(0, 0), [0, 0]);
    }
    (inside, [mx, my])
}

/// 在给定掩膜上做 **4 邻域连通标记**，返回 `(label, 最大域的编号, 最大域像素数)`。
///
/// 只标 `mask` 为真的像素（`0` 表示不属于任何域）。分带已经由[`depth_step_wall`]完成，
/// 这里不再自己算边缘。
fn label_components(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32, usize) {
    let mut label = vec![0u32; w * h];
    let mut best_label = 0u32;
    let mut best_n = 0usize;
    let mut next = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    for seed in 0..w * h {
        if !mask[seed] || label[seed] != 0 {
            continue;
        }
        next += 1;
        let mut n = 0usize;
        label[seed] = next;
        stack.push(seed);
        while let Some(idx) = stack.pop() {
            n += 1;
            let (x, y) = (idx % w, idx / w);
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !mask[ni] || label[ni] != 0 {
                    continue;
                }
                label[ni] = next;
                stack.push(ni);
            }
        }
        if n > best_n {
            best_n = n;
            best_label = next;
        }
    }
    (label, best_label, best_n)
}

/// 从外轮廓里挑**工件工作面**：面积 ≥ 全帧 5%，且域内 z 均值**最小**（离相机最近）。
///
/// 输入是[`fill_enclosed_holes`]填完孔洞的标签图，所以每个候选域已经是完整外轮廓，
/// 内部的沟槽/沉孔不会再把它切开。
///
/// 面积门槛必须够高：1% 时现场选中了 19248px/251.4mm 的小块（标定板/板面凸起），
/// 而真正的白板是 287589px/276.5mm。5%（约 5 万像素）能把这类小块全部滤掉。
/// 剩下多个候选时按 z 均值最小取——工件立在背景上，是画面里离相机最近的那一层。
fn pick_work_domain(label: &[u32], z: &[f64], total: usize, n_dom: u32) -> (u32, usize) {
    let n = n_dom as usize;
    let mut sum = vec![0.0f64; n + 1];
    let mut cnt = vec![0usize; n + 1];
    // 面积按**域内全部像素**算（孔洞填充进来的像素也算面积），z 均值只对真实深度点求
    let mut zc = vec![0usize; n + 1];
    for (idx, &l) in label.iter().enumerate() {
        let l = l as usize;
        if l == 0 {
            continue;
        }
        cnt[l] += 1;
        if z[idx] > 0.0 {
            sum[l] += z[idx];
            zc[l] += 1;
        }
    }
    let mut cands: Vec<(u32, usize, f64)> = (1..=n)
        .filter(|&l| cnt[l] * 20 >= total) // 面积 ≥ 5% 全帧
        .map(|l| {
            let zm = if zc[l] > 0 { sum[l] / zc[l] as f64 } else { f64::INFINITY };
            (l as u32, cnt[l], zm)
        })
        .collect();
    cands.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    if cands.len() > 1 {
        println!(
            "[深度] 候选域（像素/z均值，最近的在前）：{}",
            cands
                .iter()
                .take(5)
                .map(|c| format!("{}px/{:.1}mm", c.1, c.2))
                .collect::<Vec<_>>()
                .join("  ")
        );
    }
    if cands.is_empty() {
        // 没有候选是最难排查的一种：调用方只会拿到 0，看不出"是面积不够还是根本切太碎"。
        // 这里把**实际最大的域**和门槛一起报出来，一眼就能判断差多少。
        let (best_c, best_l) = (1..=n)
            .map(|l| (cnt[l], l))
            .max_by_key(|&(c, _)| c)
            .unwrap_or((0, 0));
        println!(
            "[深度] 无满足面积门槛的域：最大域 {} 像素（{:.2}% 全帧，门槛 {:.2}% = {} 像素），\
             共 {n} 个域；最大域 mean z = {:.1}mm",
            best_c,
            100.0 * best_c as f64 / total.max(1) as f64,
            100.0 * 0.05,
            total / 20,
            if best_l > 0 && zc[best_l] > 0 { sum[best_l] / zc[best_l] as f64 } else { f64::NAN }
        );
    }
    cands.first().map(|c| (c.0, c.1)).unwrap_or((0, 0))
}

/// Otsu 阈值：在 `vals` 的等宽直方图上找**最大类间方差**的分割点。
///
/// 用等宽直方图而不是对所有候选值逐一试：`z` 的有效位数只有 0.1mm，
/// 但取值可达几十万种；256 个 bin 在这个量程上分 bin 宽约 0.2mm，比量化步长还细。
///
/// 全等（`max == min`）时返回该值——调用方靠"两层均值差"判断值不值得分层，
/// 这里不需要为退化情形单独设计。
fn otsu_threshold(vals: &[f64]) -> f64 {
    const BINS: usize = 256;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(hi > lo) {
        return lo;
    }
    let scale = (BINS as f64 - 1.0) / (hi - lo);
    let mut hist = vec![0usize; BINS];
    for &v in vals {
        hist[(((v - lo) * scale).round() as usize).min(BINS - 1)] += 1;
    }
    let total = vals.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let (mut w0, mut sum0, mut best_var, mut best_i) = (0.0_f64, 0.0_f64, -1.0_f64, 0usize);
    for (i, &c) in hist.iter().enumerate() {
        w0 += c as f64;
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 <= 0.0 {
            break;
        }
        sum0 += i as f64 * c as f64;
        let (m0, m1) = (sum0 / w0, (sum_all - sum0) / w1);
        let var = w0 * w1 * (m0 - m1) * (m0 - m1);
        if var > best_var {
            best_var = var;
            best_i = i;
        }
    }
    lo + best_i as f64 / scale
}

/// 域内**分层清理**：把混进工作面域的背景/桌面剔出去，只留下离相机最近的那层工件。
///
/// # 为什么需要
///
/// [`ray_scan_domain`] 只保证"每行/列最外侧墙之间"，不保证"墙之间只有工件"。画面里若还有
/// 桌面边缘、反光假墙、画面边界这些**更外侧的墙**，域会一路扩到它们那里，于是域内同时含
/// 工件与桌面两层。离线 5 组实测（`R32-59`）：域里混进 **20%~34%** 的桌面、两层相差
/// **12.7~18.7mm**。后果是二次面/ NURBS 面对的是"两个面拼一张面"——全场 `rms` 3.3~8.9mm，
/// 而主体 `rms` 只有 1.5mm。**加帧、加控制点密度、收缩、残差剔除都压不掉它**：
/// 收缩只动边缘（污染在域内部），剔除解决不了"两个面拼一张面"。
///
/// # 判据（四道，缺一不可）
///
/// 1. 对域内有效 `z` 做 [`otsu_threshold`]，一分二；
/// 2. 两层**均值差 ≥ `gap_mm`**——否则域内本就单峰，没有可分的；
/// 3. **两层的交界必须落在台阶墙上**（`frac_on_wall ≥ 0.35`）。这是"真两层"与
///    "连续曲面被 Otsu 硬切"的分水岭：工件立在桌面上，两者的交界就是台阶墙本身；
///    而马鞍面/抛物面这类连续曲面，Otsu 会把等值线切在曲面中间，那里根本没有墙。
///
///    **这一条是必须的**：马鞍面工件 z 跨度 19mm、Otsu 两层差 12.6mm，只按 1+2 判
///    就会把工件的远侧一半当成"桌面"剔掉——域从 200×200 缩成 200×130，点云缺一块，
///    配准后误差凭空翻倍。离线实测踩过这个坑。
/// 4. 近层面积 ≥ `min_keep_frac` × 原面积，且只保留**最大连通域**（防反光把工件切碎）。
///
/// # 为什么取"离相机近"的那层
///
/// 这是本链路一直在用的物理先验（[`pick_work_domain`] 按域内 `z` 均值最小选域）：
/// 工件立在桌面上，它的工作面一定比周围的背景更靠近相机。例外是"工件在凹槽里"，
/// 那种场合第 4 条保护会挡住。
///
/// # 为什么不用"相邻像素差"分层
///
/// 台阶过渡带被噪声摊到 5~20px 宽（`R32-35` 观测），相邻像素的差只有 1~4mm，
/// 用相邻差当判据永远跨不过那道坎。Otsu 看的是**整域分布**，不受过渡带宽影响。
///
/// 返回 `(新 best, 新面积, 新域数, 诊断说明)`；不做分层时原样返回前三个。
#[allow(clippy::too_many_arguments)]
fn split_domain_layers(
    z: &[f64],
    wall: &[bool],
    label: &mut [u32],
    best: u32,
    w: usize,
    h: usize,
    gap_mm: f64,
    min_keep_frac: f64,
) -> (u32, usize, u32, Option<String>) {
    let count = |label: &[u32], l: u32| label.iter().filter(|&&x| x == l).count();
    let area0 = count(label, best);
    if best == 0 || gap_mm <= 0.0 || area0 == 0 {
        return (best, area0, label.iter().copied().max().unwrap_or(0), None);
    }
    let n_dom_now = label.iter().copied().max().unwrap_or(0);
    // 域内有效的 z
    let mut zv: Vec<f64> = Vec::with_capacity(area0);
    for (i, &l) in label.iter().enumerate() {
        if l == best && z[i] > 0.0 {
            zv.push(z[i]);
        }
    }
    if zv.len() < 100 {
        return (best, area0, n_dom_now, None);
    }
    let thr = otsu_threshold(&zv);
    let (mut n_near, mut s_near, mut n_far, mut s_far) = (0usize, 0.0_f64, 0usize, 0.0_f64);
    for &v in &zv {
        if v <= thr {
            n_near += 1;
            s_near += v;
        } else {
            n_far += 1;
            s_far += v;
        }
    }
    if n_near == 0 || n_far == 0 {
        return (best, area0, n_dom_now, None);
    }
    let (m_near, m_far) = (s_near / n_near as f64, s_far / n_far as f64);
    let gap = m_far - m_near; // z 小 = 离相机近，所以"远层减近层"为正
    if gap.abs() < gap_mm {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm < {gap_mm:.0}mm（近层 {:.1}mm 占 {:.0}%），不分层",
                gap.abs(),
                m_near,
                100.0 * n_near as f64 / zv.len() as f64
            )),
        );
    }
    // 近层 mask
    let near: Vec<bool> = (0..label.len())
        .map(|i| label[i] == best && z[i] > 0.0 && z[i] <= thr)
        .collect();
    // 交界处有多少落在台阶墙上——真两层 vs 连续曲面的分水岭
    let (mut n_border, mut n_on_wall) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if label[i] != best || !near[i] {
                continue;
            }
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if label[j] != best || near[j] {
                    continue;
                }
                n_border += 1;
                if wall[j] {
                    n_on_wall += 1;
                }
            }
        }
    }
    let frac_on_wall = if n_border > 0 {
        n_on_wall as f64 / n_border as f64
    } else {
        0.0
    };
    if frac_on_wall < 0.35 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm，但交界只有 {:.0}% 落在台阶墙上（{} 像素交界）→ \
                 这是**连续曲面**被 Otsu 硬切（马鞍面/抛物面本身就跨十几毫米），不分层",
                gap.abs(),
                100.0 * frac_on_wall,
                n_border
            )),
        );
    }
    let area_near = near.iter().filter(|&&b| b).count();
    if (area_near as f64) < min_keep_frac * area0 as f64 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm 且交界在墙上（{:.0}%），但近层只剩 {:.0}%（<{:.0}% 保护）——\
                 可能工件本身就在远侧，剔近层会删错",
                gap.abs(),
                100.0 * frac_on_wall,
                100.0 * area_near as f64 / area0 as f64,
                100.0 * min_keep_frac
            )),
        );
    }
    let (nl, nl_best, nl_n) = label_components(&near, w, h);
    if nl_best == 0 || nl_n < 9 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!("域内两层差 {:.1}mm 但近层连通域不足（最大 {nl_n}px），不分层", gap.abs())),
        );
    }
    // 重建 label：只留近层的最大连通域（编号统一成 1，其它域清掉——下游只用 best）
    for (i, &l) in nl.iter().enumerate() {
        label[i] = if l == nl_best { 1 } else { 0 };
    }
    (
        1,
        nl_n,
        1,
        Some(format!(
            "两层差 {:.1}mm（近层 {:.1}mm / 远层 {:.1}mm，阈值 {thr:.1}mm）、\
             交界 {:.0}% 落在台阶墙上 → **剔掉远层**：域 {}px → {}px（保留 {:.0}%），\
             剔掉的 {}px 是背景",
            gap.abs(),
            m_near,
            m_far,
            100.0 * frac_on_wall,
            area0,
            nl_n,
            100.0 * nl_n as f64 / area0 as f64,
            area0 - nl_n
        )),
    )
}

/// 把已拟合的二次面组装成 `Surface`（域按点云在基准面上的投影范围外扩 10%）。
fn build_quadric(
    fitted: crate::planning::surface::Fitted,
    pts: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    source: &str,
) -> Surface {
    if fitted.fit.cond > 1e3 {
        println!(
            "[面] 注意：法方程条件数 {:.0e}（>1e3）——点位分布太集中，面参数不可辨识，\
             只可用于预演",
            fitted.fit.cond
        );
    }
    let (mut u0, mut u1, mut v0, mut v1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    // 点云 `pts` 是米、`t_b_p` 是毫米：位姿先换到米再求逆，投影结果**一次**换成毫米。
    // 后面的范围、外扩、`domain` 全在毫米域算——别再"米算范围再乘回"，那种双跳改一侧即差 1000 倍。
    let inv = crate::public::geom::pose7_to_iso(&t_b_p)
        .map(|mut iso| {
            iso.translation.vector *= 0.001;
            iso.inverse()
        });
    if let Ok(inv) = inv {
        for p in pts {
            let local_mm = inv.transform_point(&na::Point3::from(*p)).coords * 1000.0;
            u0 = u0.min(local_mm.x);
            u1 = u1.max(local_mm.x);
            v0 = v0.min(local_mm.y);
            v1 = v1.max(local_mm.y);
        }
    }
    if !u0.is_finite() {
        (u0, u1, v0, v1) = (-100.0, 100.0, -100.0, 100.0);
    }
    let (du, dv) = ((u1 - u0).abs() * 0.1 + 1.0, (v1 - v0).abs() * 0.1 + 1.0);
    let patch = SurfPatch {
        params: fitted.params,
        frame: t_b_p,
        domain: [u0 - du, u1 + du, v0 - dv, v1 + dv],
        nurbs: None,
        bezier: Vec::new(),
        fit: fitted.fit,
    };
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    s.stats.frames = pts.len();
    s.patches = vec![patch];
    s
}

/// 从 STL 拟合面（二进制与 ASCII 都支持）。
///
/// **两段式**：先试单片二次面（平面/柱/球/锥够用时最准最省）；残差超限再降级为
/// **分块双二次 Bézier**（自由曲面），即"算在 Bézier"。
pub fn from_stl(
    path: &str,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
) -> Result<Surface> {
    let verts = stl_vertices(path)?;
    ensure!(!verts.is_empty(), "STL 里没有顶点：{path}");
    let pts = thin(&verts, MAX_FIT_POINTS);
    if let Ok(f) = fit_patch(&pts, t_b_p, "cad") {
        if f.fit.rms_mm <= 0.5 {
            println!("[面] CAD(STL)：单片二次面残差 {:.3}mm → 按二次面处理", f.fit.rms_mm);
            return Ok(build_quadric(f, &pts, t_b_p, plane_id, model_id, "cad"));
        }
        println!(
            "[面] CAD(STL)：单片二次面残差 {:.2}mm 超限 → 降级为分块 Bézier（自由曲面）",
            f.fit.rms_mm
        );
    }
    from_bezier_cloud(&pts, t_b_p, plane_id, model_id, 20.0)
}

/// `.nurbs.json`：CAD 导出的 NURBS 面（**存储形式**）。
///
/// 格式（单位 mm，控制点在 `frame` 局部系）：
/// ```jsonc
/// { "deg": [3,3],
///   "knots_u": [...], "knots_v": [...],
///   "ctrl": [[x,y,z,w], ...],        // 行主序，nv × nu
///   "domain": [u0,u1,v0,v1],         // 仅兼容旧文件：现在用控制点 xy 范围，不再读它
///   "frame": [x,y,z,qx,qy,qz,qw] }   // 可选；缺省 = t_b_p
/// ```
///
/// **控制点会被折算到 `p` 系**（`t_p_b · frame`），`patch.frame` 统一写成 `t_b_p`：
/// `(u,v)` 从此恒在 `p` 系，与 `points[]` 同一口径（见 `Surface::compile` 的校验）。
///
/// 加载后立刻 `compile()` 成 Bézier：之后所有求值/求交/距离都走 Bézier，不再读 NURBS。
pub fn from_nurbs(
    path: &str,
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
) -> Result<Surface> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NurbsFile {
        deg: [usize; 2],
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        ctrl: Vec<[f64; 4]>,
        #[serde(default)]
        domain: Option<[f64; 4]>,
        #[serde(default)]
        frame: Option<[f64; 7]>,
    }
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读 NURBS 文件失败：{path}"))?;
    let nf: NurbsFile = serde_json::from_str(&text)
        .with_context(|| format!("NURBS 文件不是合法 JSON 或含未知字段：{path}"))?;
    let frame = nf.frame.unwrap_or(t_b_p);
    if let Some(d) = nf.domain {
        println!(
            "[面] 文件里的 domain [{:.1}..{:.1}]×[{:.1}..{:.1}] 已忽略：定义域改用控制点的 xy 范围（`p` 系）",
            d[0], d[1], d[2], d[3]
        );
    }
    // 控制点：先按 `frame` → `p` 折算（mm），再 mm → m（w 不动）
    let mut ctrl = nf.ctrl;
    {
        let fr = crate::public::geom::pose7_to_iso(&frame)?; // 局部 → b（mm）
        let t_p_b = crate::public::geom::pose7_to_iso(&t_b_p)?.inverse(); // b → p（mm）
        let m = t_p_b * fr;
        for c in &mut ctrl {
            let q = m.transform_point(&na::Point3::new(c[0], c[1], c[2]));
            c[0] = q.x;
            c[1] = q.y;
            c[2] = q.z;
        }
    }
    for c in &mut ctrl {
        c[0] *= 0.001;
        c[1] *= 0.001;
        c[2] *= 0.001;
    }
    // 定义域必须**先**定好再编译：`SurfPatch::compile` 用 `domain` 的长度把节点参数界
    // 线性映射成毫米。给全开 `±1000` 再回来改 domain，映射已经按 2000mm 展开了——
    // `(u,v)` 与物理 xy 差一个比例，板区判据与跨面比较全部失效（且不报错）。
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for c in &ctrl {
        x0 = x0.min(c[0] * 1000.0);
        x1 = x1.max(c[0] * 1000.0);
        y0 = y0.min(c[1] * 1000.0);
        y1 = y1.max(c[1] * 1000.0);
    }
    ensure!(
        x1 > x0 && y1 > y0,
        "CAD NURBS 的控制点在 xy 上退化成一条线（x 跨 {:.2}mm、y 跨 {:.2}mm）：\
         检查控制点是否落在 `p` 系 xy 平面上",
        (x1 - x0),
        (y1 - y0)
    );
    let nurbs = crate::planning::surface::NurbsData {
        deg: nf.deg,
        knots_u: nf.knots_u,
        knots_v: nf.knots_v,
        ctrl,
    };
    let mut patch = SurfPatch {
        params: [0.0; 10],
        frame: t_b_p,
        domain: [x0, x1, y0, y1],
        nurbs: Some(nurbs),
        bezier: Vec::new(),
        fit: FitStat {
            rms_mm: 0.0,
            max_mm: 0.0,
            n: 0,
            cond: 0.0,
            source: "cad".to_string(),
            fitted: true,
            ..Default::default()
        },
    };
    patch.compile()?;
    println!(
        "[面] CAD(NURBS)：{} 阶 × {} 阶，编译成 {} 段 Bézier（已折算到 `p` 系）",
        patch.nurbs.as_ref().map(|n| n.deg[0]).unwrap_or(0),
        patch.nurbs.as_ref().map(|n| n.deg[1]).unwrap_or(0),
        patch.bezier.len()
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = "cad".to_string();
    s.stats.frames = patch.nurbs.as_ref().map(|n| n.ctrl.len()).unwrap_or(0);
    s.patches = vec![patch];
    Ok(s)
}

/// 自由曲面降级：把点云按 `block_mm` 分块，每块拟一张**双二次 Bézier 高度场**。
///
/// 控制点的 `x,y` 取等参位置（`Σ B_i(s)·i/2 = s/2` 精确线性），只有 `z` 是拟合量——
/// 所以曲面在参数域上是"高度场"，`(u,v)` 与工作点一一对应，`sweep`/`raster` 不用改。
/// 分块双二次 **Bézier**（只算不存）：`from_stl` 的自由曲面降级用。
pub fn from_bezier_cloud(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    block_mm: f64,
) -> Result<Surface> {
    from_cloud_impl(points_w_m, t_b_p, plane_id, model_id, block_mm, "cad", false, false)
}

/// 分块双二次 **NURBS**（落盘 `nurbs`、计算走编译出的 Bézier）：相机深度 / 自由曲面用。
///
/// 每块是一条 `deg = [2,2]`、节点 `[0,0,0,1,1,1]` 的 NURBS 片（恰好编译出 1 段 Bézier），
/// 与 `.nurbs.json` 导入的面**同一种存储与计算口径**：`process_targets.json` 里存节点+控制网，
/// 加载时 `Surface::compile` 编译成 Bézier，之后求值/求交/距离全走 Bézier（幂等）。
pub fn from_nurbs_cloud(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    block_mm: f64,
    source: &str,
) -> Result<Surface> {
    from_cloud_impl(points_w_m, t_b_p, plane_id, model_id, block_mm, source, true, true)
}

/// 点云 → 分块双二次面：`store_nurbs = false` 只塞 Bézier 段，`true` 每块一条 NURBS 片。
///
/// **全局单张 NURBS（B 方案）**：一次最小二乘拟合整片，面片之间天然 C² 连续。
/// 与分块方案的区别：分块各自最优、块边界只是近似连续；这里整片是**同一个模型**，
/// 不存在块边界，误差在最小二乘意义下全局最优。
///
/// 参数化 `s=(x-x0)/(x1-x0)`、`t=(y-y0)/(y1-y0)`，`z(s,t)=Σ Nᵢ(s)Nⱼ(t)cᵢⱼ`，
/// `N` 为三阶 clamped 均匀 B 样条基。每个点每方向只落在 4 个基上，所以正规方程稀疏累积
/// （上万点也不会爆），控制网规模由 `ctrl_mm` 决定（控制点间距）。
///
/// `weights[i]` 给第 `i` 个点一个 < 1 的权重。**当前没有生产调用点**：`R29-53` 删掉
/// "点云域按旧障碍挖洞"之后洞里已经没有虚拟点，三个调用点（`from_points` 的两条降级
/// 路径与 STL）都传 `None`。保留参数是为了让"洞内虚拟点"这条可选路径能随时接回来
/// （`fill_hole_points` 与它的单测也还在，但同样只被单测驱动）。
pub fn from_global_nurbs(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
    weights: Option<&[f64]>,
) -> Result<Surface> {
    const DEG: usize = 3;
    ensure!(
        points_w_m.len() >= (DEG + 1) * (DEG + 1),
        "全局 NURBS 至少要 {} 个点（给了 {}）",
        (DEG + 1) * (DEG + 1),
        points_w_m.len()
    );
    ensure!(
        weights.map_or(true, |w| w.len() == points_w_m.len()),
        "权重条数必须与点数一致（点 {} 个、权重 {} 条）",
        points_w_m.len(),
        weights.map_or(0, |w| w.len())
    );
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p)?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let local: Vec<na::Vector3<f64>> = points_w_m
        .iter()
        .map(|p| inv.transform_point(&na::Point3::from(*p)).coords)
        .collect();
    // xy 范围用 **2%/98% 分位数**，不用 min/max：板边到布面的过渡带常混进零星点，
    // 用极值会把 `domain` 撑到布面上——预览里就表现为"板外那几条线"。
    let mut xs: Vec<f64> = local.iter().map(|p| p.x).collect();
    let mut ys: Vec<f64> = local.iter().map(|p| p.y).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let quantile = |v: &[f64], f: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        let i = ((v.len() - 1) as f64 * f).round() as usize;
        v[i.min(v.len() - 1)]
    };
    let (x0, x1) = (quantile(&xs, 0.02), quantile(&xs, 0.98));
    let (y0, y1) = (quantile(&ys, 0.02), quantile(&ys, 0.98));
    ensure!(
        x1 > x0 && y1 > y0,
        "点云在基准面内退化成一条线（x 范围 {:.1}mm、y 范围 {:.1}mm）",
        (x1 - x0) * 1000.0,
        (y1 - y0) * 1000.0
    );
    let step = (ctrl_mm.max(2.0) * 0.001).max(0.002);
    let nu = (((x1 - x0) / step).ceil() as usize + 1).clamp(DEG + 1, 40);
    let nv = (((y1 - y0) / step).ceil() as usize + 1).clamp(DEG + 1, 40);
    let knots_u = clamped_knots(nu, DEG);
    let knots_v = clamped_knots(nv, DEG);
    let n = nu * nv;

    // 正规方程：AᵀA·c = Aᵀz（A 每行 16 个非零）。`weights` 给洞内虚拟点一个小于 1 的权重：
    // 它们在洞内没有真实数据竞争，只在"正则想把它拉向邻居"时起一个温和的定位作用。
    //
    // `support[k]` 同时记下每个控制点"被多少数据碰到"——没有数据碰到的控制点就是洞，
    // 解 Laplace 时作为未知量（见 `laplacian_fill`）。
    let mut ata = na::DMatrix::<f64>::zeros(n, n);
    let mut atz = na::DVector::<f64>::zeros(n);
    let mut support = vec![0.0f64; n];
    for (pi, p) in local.iter().enumerate() {
        let wp = weights.map_or(1.0, |w| w[pi]);
        let s = ((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let t = ((p.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&knots_u, DEG, nu, s);
        let bv = basis_at(&knots_v, DEG, nv, t);
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                let idx = j * nu + i;
                atz[idx] += wp * wi * wj * p.z;
                // 只统计"真实数据"的支撑：虚拟点（wp<1）不应把一个洞标成"有数据"
                if wp >= 0.999 {
                    support[idx] += wi * wj;
                }
                for &(i2, wi2) in &bu {
                    for &(j2, wj2) in &bv {
                        ata[(idx, j2 * nu + i2)] += wp * wi * wj * wi2 * wj2;
                    }
                }
            }
        }
    }
    // 正则：λ 取正规方程对角均值的 1e-3。原来的绝对量 1e-9 对几万量级的数据项形同虚设，
    // 边缘覆盖不足时 SVD 解会爆炸——现场控制点 z 出现过 −5.3m ~ +24.8m，面在板角翘起，
    // 预览网格乱飞、边缘判据也跟着乱。
    let diag_mean = (0..n).map(|k| ata[(k, k)]).sum::<f64>() / n as f64;
    let lambda = (diag_mean * nurbs_tik0()).max(1e-12);
    for k in 0..n {
        ata[(k, k)] += lambda;
    }
    // **曲率惩罚（可选，默认关）**：二阶差分正则化。
    //
    // 与上面那条零阶 Tikhonov 的区别是本质的：`ata[k,k] += λ` 惩罚的是**控制点的值**，
    // 而 0 是基准面原点，等于"把面往平面上拉"——对马鞍面本身就带偏，且压不住局部尖峰
    // （尖峰是高频，零阶对它的约束和对整体倾斜一样弱）。
    // 二阶差分 `c[i−1] − 2c[i] + c[i+1]` 才是**曲率**，对常数项与线性项（整体平移/倾斜）
    // 严格无偏，只惩罚"不该有的起伏"。
    //
    // 用 `(1, −2, 1)` 的 3×3 外积累加，等价于 `RᵀR`（R 是二阶差分算子）。
    let curv_k = nurbs_curv_lambda();
    if curv_k > 0.0 {
        let l2 = diag_mean * curv_k;
        for j in 0..nv {
            for i in 0..nu {
                let m = j * nu + i;
                for (a, b) in [
                    (i.checked_sub(1).map(|ii| j * nu + ii), (i + 1 < nu).then(|| j * nu + i + 1)),
                    (j.checked_sub(1).map(|jj| jj * nu + i), (j + 1 < nv).then(|| (j + 1) * nu + i)),
                ] {
                    let (Some(a), Some(b)) = (a, b) else { continue };
                    let terms = [(a, 1.0f64), (m, -2.0), (b, 1.0)];
                    for &(p1, c1) in &terms {
                        for &(p2, c2) in &terms {
                            ata[(p1, p2)] += l2 * c1 * c2;
                        }
                    }
                }
            }
        }
    }
    let svd = ata.svd(true, true);
    let mut c = svd
        .solve(&atz, 1e-12)
        .map_err(|e| anyhow::anyhow!("全局 NURBS 正规方程求解失败（{e}）：点太少或分布太集中"))?;
    ensure!(
        c.iter().all(|v| v.is_finite()),
        "全局 NURBS 解出非法值：点云覆盖不足"
    );
    // 控制点补洞：**没有任何真实数据碰到**的控制点，改成解 Laplace（邻域四点的平均）。
    // 这比"在洞里猜虚拟点"干净——不用猜洞内真值、不用权重；边界由有数据的控制点钉住，
    // 解出来的是"最平滑的过渡"，对几毫米的螺钉洞与 R≥100mm 的工件误差在微米级。
    let n_fill = laplacian_fill(&mut c, &support, nu, nv, 400);
    if n_fill > 0 {
        println!("[面] NURBS 控制点补洞：{n_fill} 个无数据控制点按 Laplace 平滑填充");
    }
    // 控制点 z 必须在"工件厚度量级"内：超过 500mm 说明边缘失控（数据覆盖不足/噪声太大）
    let z_max_mm = c.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) * 1000.0;
    ensure!(
        z_max_mm < 500.0,
        "全局 NURBS 边缘失控（控制点 |z| 最大 {z_max_mm:.0}mm > 500mm）：点云在边缘覆盖不足或有飞点，\
         请补采边缘或增大 `ctrl_mm`（降低控制网密度）"
    );

    // 残差（用同一套基重算拟合值）
    //
    // 这里的残差是 **`z` 差**（`|zf − p.z|`）而不是点到面距离：NURBS 是高度场表示，
    // 法向偏差要除以 `√(1+|∇z|²)` 才是真距离。两者在 `|∇z| ≪ 1` 时等价，
    // 而 `3.2` 的面（工件平面/缓曲面）都满足；统计口径靠 `ResidSummary` 与二次面路径对齐，
    // 所以两种来源的 `rms_body_mm` / `outlier_frac` 可以横向比。
    let mut res: Vec<f64> = Vec::with_capacity(local.len());
    for p in &local {
        let s = ((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let t = ((p.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&knots_u, DEG, nu, s);
        let bv = basis_at(&knots_v, DEG, nv, t);
        let mut zf = 0.0;
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                zf += wi * wj * c[j * nu + i];
            }
        }
        res.push((zf - p.z) * 1000.0);
    }
    let summary = crate::planning::surface::ResidSummary::from_signed(
        res,
        crate::planning::surface::REJECT_MM,
    );
    let (rms, max) = (summary.rms_mm, summary.max_mm);

    // 控制点 xy 必须取 **Greville 横坐标**（`t_i = Σknots/(deg)`），不能取等距 `i/(nu-1)`：
    // Greville 满足 `Σ Nᵢ(u)·tᵢ = u`，所以当 `x_i = x0+(x1-x0)·t_i` 时曲线满足 `x(u) = x0+(x1-x0)·u`
    // —— xy 与参数**严格线性**。等距则不然：各 Bézier 段的 xy 范围会互相重叠，
    // `hit_uv` 按段范围过滤时会命中错的段，预览就出现跳变的斜线。
    let gu = greville(&knots_u, DEG, nu);
    let gv = greville(&knots_v, DEG, nv);
    let mut ctrl = Vec::with_capacity(n);
    for j in 0..nv {
        for i in 0..nu {
            let px = x0 + (x1 - x0) * gu[i];
            let py = y0 + (y1 - y0) * gv[j];
            ctrl.push([px, py, c[j * nu + i], 1.0]);
        }
    }
    let mut patch = SurfPatch {
        params: [0.0; crate::planning::surface::PARAM_LEN],
        frame: t_b_p,
        domain: [x0 * 1000.0, x1 * 1000.0, y0 * 1000.0, y1 * 1000.0],
        nurbs: Some(NurbsData {
            deg: [DEG, DEG],
            knots_u,
            knots_v,
            ctrl,
        }),
        bezier: Vec::new(),
        fit: FitStat {
            rms_mm: rms,
            max_mm: max,
            n: local.len(),
            cond: 0.0,
            source: source.to_string(),
            fitted: true,
            rms_body_mm: summary.rms_body_mm,
            p50_mm: summary.p50_mm,
            p95_mm: summary.p95_mm,
            mean_signed_mm: summary.mean_signed_mm,
            outlier_frac: summary.outlier_frac,
        },
    };
    patch.compile()?;
    println!(
        "[面] 全局 NURBS：控制网 {nu}×{nv}（间距 {ctrl_mm:.0}mm），编译成 {} 段 Bézier，\
         rms {rms:.3}mm（主体 {body:.3}，偏置 {bias:+.3}）、p95 {p95:.3}、max {max:.3}mm、离群率 {of:.1}%",
        patch.bezier.len(),
        body = summary.rms_body_mm,
        bias = summary.mean_signed_mm,
        p95 = summary.p95_mm,
        of = 100.0 * summary.outlier_frac
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    s.stats.frames = points_w_m.len();
    s.patches = vec![patch];
    Ok(s)
}

/// NURBS 全局拟合的**曲率惩罚系数**（相对正规方程对角均值的倍数）。
///
/// **默认 0 = 关闭**，此时拟合路径与加入本项之前逐位一致。
///
/// 用全局 `static` 而不是加参数，是因为生产路径的 `ctrl_mm` 本身就是硬编码在
/// [`from_points`] 里的常量（`20.0`），整条链路不接配置；而本项目前只有离线实验
/// （`_stl_icp_check --curv`）会打开。**仅供离线实验**：它是进程级状态，
/// 并发调用 `from_points` 时会互相影响。
static NURBS_CURV_K: AtomicU64 = AtomicU64::new(0);

/// 设置曲率惩罚系数（0 关闭）。见 [`NURBS_CURV_K`] 的说明。
pub fn set_nurbs_curv_lambda(k: f64) {
    NURBS_CURV_K.store(k.to_bits(), Ordering::Relaxed);
}

fn nurbs_curv_lambda() -> f64 {
    f64::from_bits(NURBS_CURV_K.load(Ordering::Relaxed))
}

/// **零阶 Tikhonov 系数**（相对正规方程对角均值）。默认 `1e-3`，与历史行为一致。
///
/// 正则项是 `λ‖x‖²`，即**惩罚控制点坐标本身的平方和**。`x` 是齐次控制点
/// `[xw, yw, zw, w]`，而 `zw` 是相对基准面的绝对高度（`h = z`，基准面就是 `z = 0`），
/// 所以这一项**把曲面往基准面上拉**：工件抬得越高，被拉得越狠。
/// 它本来的职责只是让 `AᵀA + λI` 可逆（原来用绝对量 `1e-9`，对几万量级的数据项形同
/// 虚设，边缘覆盖不足时 SVD 解会爆炸——现场控制点 z 出现过 −5.3m ~ +24.8m）。
///
/// **对曲面确实有偏**：平面件被整体压向基准面、鞍形件被压平一部分。偏置量级约
/// `λ / (AᵀA 的特征值 + λ)`，对角方向约 `1e-3`，但 `AᵀA` 的最小特征值可远小于对角均值，
/// 那些弱约束方向（边缘、覆盖不足处）会被压得更狠。
///
/// **不要随便调大**：它和曲率惩罚 [`NURBS_CURV_K`] 是两回事，后者对常数/线性项无偏。
/// 调大只会让面整体贴回基准面，不解决过拟合。
static NURBS_TIK0: AtomicU64 = AtomicU64::new(0x3F50624DD2F1A9FC); // 1e-3 的位模式

/// 设置零阶 Tikhonov 系数（相对对角均值）。见 [`NURBS_TIK0`] 的说明。
pub fn set_nurbs_tik0(k: f64) {
    NURBS_TIK0.store(k.to_bits(), Ordering::Relaxed);
}

fn nurbs_tik0() -> f64 {
    f64::from_bits(NURBS_TIK0.load(Ordering::Relaxed))
}

/// **控制点间距（mm）**。`> 0` 用定值（默认 20），`<= 0` 表示**按数据自适应**。
///
/// 现状是硬编码 `20.0`：控制网 `nu = ceil(span_x / ctrl_mm) + 1`、`nv` 同理，各自夹到
/// `[4, 40]`。这个值对 200mm 见方的工件（11×10 控制点、约 2200 个数据点，即**每个控制点
/// 约 20 个点支撑**）刚好，但对尺度差很多的工件就不合适：
/// - **小工件**（span 50mm）→ `nu = 4`（撞下限），16 个控制点拟合几百个点，模型自由度过剩；
/// - **大工件**（span 500mm）→ `nu = 26`，676 个控制点拟合几千个点，**每点支撑不足 →
///   过拟合**，而且 `[4, 40]` 的上限还会在 span 超过 780mm 时截断。
///
/// 自适应取「每个控制点约 15~20 个点支撑」：`ctrl_mm = sqrt(span_x·span_y / (n / 15))`，
/// 夹到 `[5, 50]`。这样控制网规模随**数据量**走，而不是随**物理尺寸**走。
static NURBS_CTRL_MM: AtomicU64 = AtomicU64::new(0x4034000000000000); // 20.0 的位模式

/// 设置控制点间距（mm）。`<= 0` 表示按数据自适应。见 [`NURBS_CTRL_MM`] 的说明。
pub fn set_nurbs_ctrl_mm(v: f64) {
    NURBS_CTRL_MM.store(v.to_bits(), Ordering::Relaxed);
}

fn nurbs_ctrl_mm() -> f64 {
    f64::from_bits(NURBS_CTRL_MM.load(Ordering::Relaxed))
}

/// 按当前设置与控制点云规模决定控制点间距（mm）。
fn pick_ctrl_mm(points: &[na::Vector3<f64>]) -> f64 {
    let fixed = nurbs_ctrl_mm();
    if fixed > 0.0 {
        return fixed;
    }
    if points.is_empty() {
        return 20.0;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in points {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    let sx = (x1 - x0).max(1e-3);
    let sy = (y1 - y0).max(1e-3);
    let n = points.len() as f64;
    // 每个控制点约 15 个数据点支撑；下限 16 个控制点（4×4，刚好是 DEG+1 的平方）
    let target = (n / 15.0).max(16.0);
    ((sx * sy / target).sqrt() * 1000.0).clamp(5.0, 50.0)
}

/// 用已拟合的 NURBS 面重算逐点残差（mm，**带符号**：`zf - z`，正 = 面比点高）。
/// 参数化与 [`from_global_nurbs`] 内部完全一致（`s`/`t` 由 `patch.domain` 归一并夹到 `[0,1]`），
/// 否则重算出来的残差与拟合时用的不是一回事，剔除依据就错了。
///
/// 对外可见是给离线工具用的：`_stl_icp_check` 要拿"干净点"去跟 STL 配准——
/// 用原始反投影点配准等于让坏点参与姿态估计，实测会把误差从 1.7mm 抬到 4.8mm。
pub fn nurbs_residuals(
    s: &Surface,
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
) -> Option<Vec<f64>> {
    let patch = s.patches.first()?;
    let nurbs = patch.nurbs.as_ref()?;
    let (pu, pv) = (nurbs.deg[0], nurbs.deg[1]);
    let nu = nurbs.knots_u.len().checked_sub(pu + 1)?;
    let nv = nurbs.knots_v.len().checked_sub(pv + 1)?;
    if nu * nv != nurbs.ctrl.len() {
        return None;
    }
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p).ok()?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let d = patch.domain;
    let (x0, x1) = (d[0] * 0.001, d[1] * 0.001);
    let (y0, y1) = (d[2] * 0.001, d[3] * 0.001);
    if !(x1 > x0 && y1 > y0) {
        return None;
    }
    let mut out = Vec::with_capacity(points_w_m.len());
    for p in points_w_m {
        let l = inv.transform_point(&na::Point3::from(*p)).coords;
        let su = ((l.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let tv = ((l.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        let bu = basis_at(&nurbs.knots_u, pu, nu, su);
        let bv = basis_at(&nurbs.knots_v, pv, nv, tv);
        let mut zf = 0.0;
        for &(i, wi) in &bu {
            for &(j, wj) in &bv {
                zf += wi * wj * nurbs.ctrl[j * nu + i][2];
            }
        }
        out.push((zf - l.z) * 1000.0);
    }
    Some(out)
}

/// 点云 → 全局单张 NURBS，**带残差剔除**（`source == "depth"` 时用这条）。
///
/// # 为什么剔除要放在 NURBS 这一层
///
/// [`from_points`] 里的那次剔除建立在**二次面**的残差上。二次面是 SVD 代数初值 + GN
/// 精修的最小二乘解，对离群点零鲁棒：坏点过半时它会被拉到 7~9mm 的坏解（离线实测
/// 马鞍面工件正是如此），此时"拿它算残差"等于按错误的基准筛点，剔掉的可能反而是好点。
/// 所以那里有 `TRUST_MM` 闸，二次面超过 3mm 就直接跳过剔除。
///
/// NURBS 不一样：正则化（`λ = 1e-3·diag`）+ 局部支撑（每点只落在 4×4 个基上）让单个坏点
/// 的影响被限制在局部，解本身是稳的。所以"按 NURBS 面的残差剔点、再重拟合一次"是
/// 有意义的——剔除的基准可信，重拟合才能真正改进。
///
/// # 三道闸（与二次面那条同口径）
///
/// ① 保留点数 < 50% 放弃（"面本身就碎"的场合）；② 保留 < 16 点放弃（`4×4` 控制点都不够）；
/// ③ 重拟合后**主体 rms** 反而变大则撤销——比主体 rms（`|e| ≤ 3mm` 那部分）而不是全场 rms：
/// 剔点后点集变小，全场 rms 必然跟着动，那个数不能用来判断"模型变好没有"。
fn from_global_nurbs_robust(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    ctrl_mm: f64,
    source: &str,
) -> Result<Surface> {
    use crate::planning::surface::REJECT_MM;
    const MIN_KEEP_FRAC: f64 = 0.5;

    let first = from_global_nurbs(points_w_m, t_b_p, plane_id, model_id, ctrl_mm, source, None)?;
    if points_w_m.len() < 32 {
        return Ok(first);
    }
    let Some(res) = nurbs_residuals(&first, points_w_m, t_b_p) else {
        return Ok(first);
    };
    let keep: Vec<usize> = res
        .iter()
        .enumerate()
        .filter(|(_, e)| e.abs() <= REJECT_MM)
        .map(|(i, _)| i)
        .collect();
    let frac = keep.len() as f64 / points_w_m.len() as f64;
    let mut abs: Vec<f64> = res.iter().map(|e| e.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let q = |f: f64| -> f64 {
        let i = ((abs.len() - 1) as f64 * f).round() as usize;
        abs[i.min(abs.len() - 1)]
    };
    if keep.len() < 16 || frac < MIN_KEEP_FRAC {
        println!(
            "[面] NURBS 残差剔除已跳过：按 {REJECT_MM:.1}mm 会从 {} 点删到 {} 点（{:.0}%，低于 {:.0}% 保护）——\
             残差 p50 {:.2} / P90 {:.2}mm。这说明这张面本身没贴住数据，剔点救不回来，\
             根因在域（是否只含工件）与材质，不在剔除",
            points_w_m.len(),
            keep.len(),
            100.0 * frac,
            100.0 * MIN_KEEP_FRAC,
            q(0.5),
            q(0.90)
        );
        return Ok(first);
    }
    let sub: Vec<na::Vector3<f64>> = keep.iter().map(|&i| points_w_m[i]).collect();
    let Ok(second) = from_global_nurbs(&sub, t_b_p, plane_id, model_id, ctrl_mm, source, None) else {
        println!("[面] NURBS 残差剔除已撤销：剔除后重拟合失败，用第一次的结果");
        return Ok(first);
    };
    let (f1, f2) = (&first.patches[0].fit, &second.patches[0].fit);
    if f2.rms_body_mm > f1.rms_body_mm + 1e-9 {
        println!(
            "[面] NURBS 残差剔除已撤销：主体 rms 从 {:.3} 反而升到 {:.3}mm——\
             被剔的是贴合曲面的真实点，按原始点云拟合",
            f1.rms_body_mm, f2.rms_body_mm
        );
        return Ok(first);
    }
    println!(
        "[面] NURBS 残差剔除：{} → {} 点（删 {:.1}%，阈值 {REJECT_MM:.1}mm），\
         主体 rms {:.3} → **{:.3}mm**、全场 {:.3} → {:.3}mm、离群率 {:.1}% → {:.1}%、偏置 {:+.3} → {:+.3}mm",
        points_w_m.len(),
        keep.len(),
        100.0 * (1.0 - frac),
        f1.rms_body_mm,
        f2.rms_body_mm,
        f1.rms_mm,
        f2.rms_mm,
        100.0 * f1.outlier_frac,
        100.0 * f2.outlier_frac,
        f1.mean_signed_mm,
        f2.mean_signed_mm
    );
    Ok(second)
}

/// 控制点补洞：把**没有真实数据支撑**的控制点解成 Laplace 方程（邻域四点的平均）。
///
/// 为什么这样补而不是"在洞里生成虚拟点再拟合"：
/// - 虚拟点要**猜洞内的真值**，猜错就毫无补救——洞内没有真实数据与它竞争，权重再低也压不住
///   （实测平面外推的虚拟点把洞心误差从 0.013mm 推到 9.2mm）；
/// - Laplace 只要求"过渡最平滑"，不问洞内应该多高，边界由有数据的控制点钉死，
///   对几毫米的洞与 R≥100mm 的工件误差在微米级，而且**不需要任何权重**。
///
/// 迭代用 Gauss-Seidel（就地更新，收敛比 Jacobi 快一倍），边界（有支撑的控制点）保持不动。
/// 返回补了多少个点。
fn laplacian_fill(
    c: &mut na::DVector<f64>,
    support: &[f64],
    nu: usize,
    nv: usize,
    iters: usize,
) -> usize {
    // 支撑阈值：一个控制点被 4 个基函数覆盖，正常至少收到 O(点数/N) 的权重。
    // 1e-6 只排掉"完全没碰到"的（洞），不会误伤边缘弱覆盖的点。
    let hole: Vec<bool> = support.iter().map(|s| *s < 1e-6).collect();
    let n_hole = hole.iter().filter(|h| **h).count();
    if n_hole == 0 {
        return 0;
    }
    for _ in 0..iters {
        let mut max_step = 0.0f64;
        for j in 0..nv {
            for i in 0..nu {
                let k = j * nu + i;
                if !hole[k] {
                    continue;
                }
                let (mut sum, mut cnt) = (0.0f64, 0.0f64);
                if i > 0 {
                    sum += c[k - 1];
                    cnt += 1.0;
                }
                if i + 1 < nu {
                    sum += c[k + 1];
                    cnt += 1.0;
                }
                if j > 0 {
                    sum += c[k - nu];
                    cnt += 1.0;
                }
                if j + 1 < nv {
                    sum += c[k + nu];
                    cnt += 1.0;
                }
                if cnt > 0.0 {
                    let v = sum / cnt;
                    max_step = max_step.max((v - c[k]).abs());
                    c[k] = v;
                }
            }
        }
        // 收敛判据按毫米：步长 < 0.001mm 就停（再迭代没有物理意义）
        if max_step * 1000.0 < 1e-3 {
            break;
        }
    }
    n_hole
}

/// 三阶 clamped 均匀节点向量（长度 = `n_ctrl + deg + 1`）。
fn clamped_knots(n_ctrl: usize, deg: usize) -> Vec<f64> {    let inner = n_ctrl.saturating_sub(deg + 1);
    let mut k = vec![0.0; deg + 1];
    for i in 1..=inner {
        k.push(i as f64 / (inner + 1) as f64);
    }
    k.extend(std::iter::repeat_n(1.0, deg + 1));
    k
}

/// Greville 横坐标：`t_i = (knots[i+1] + … + knots[i+deg]) / deg`。
///
/// 满足 `Σ Nᵢ(u)·tᵢ = u`，所以控制点 xy 取 `x0+(x1-x0)·tᵢ` 时，曲线 xy 与参数严格线性，
/// 各 Bézier 段的 xy 范围首尾相接、不重叠。
fn greville(knots: &[f64], deg: usize, n_ctrl: usize) -> Vec<f64> {
    (0..n_ctrl)
        .map(|i| {
            let sum: f64 = (1..=deg).map(|k| knots.get(i + k).copied().unwrap_or(0.0)).sum();
            sum / deg.max(1) as f64
        })
        .collect()
}

/// `u` 落在哪个节点区间（B 样条 de Boor 的 `span`）。
fn find_span(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> usize {
    let n = n_ctrl - 1;
    if u >= knots[n + 1] {
        return n;
    }
    if u <= knots[deg] {
        return deg;
    }
    let mut span = deg;
    while span < n && knots[span + 1] <= u {
        span += 1;
    }
    span
}

/// de Boor：`span` 处非零的 `deg+1` 个基函数值（对应控制点下标 `span-deg ..= span`）。
fn local_basis(knots: &[f64], deg: usize, span: usize, u: f64) -> Vec<f64> {
    let mut n = vec![0.0; deg + 1];
    let mut left = vec![0.0; deg + 1];
    let mut right = vec![0.0; deg + 1];
    n[0] = 1.0;
    for j in 1..=deg {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom.abs() > 1e-12 { n[r] / denom } else { 0.0 };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    n
}

/// `(控制点下标, 基函数值)`，只返回非零项。
///
/// 对外可见是给离线工具用的：`_stl_icp_check` 要在**拟合曲面上**（而不是只在数据点上）
/// 均匀采样来评估绝对精度。只在数据点上评估会漏掉过拟合——NURBS 在数据点之间摆动时，
/// 数据点上的残差完全看不出来。
pub fn basis_at(knots: &[f64], deg: usize, n_ctrl: usize, u: f64) -> Vec<(usize, f64)> {
    let span = find_span(knots, deg, n_ctrl, u);
    let vals = local_basis(knots, deg, span, u);
    (0..=deg).map(|r| (span - deg + r, vals[r])).collect()
}

fn from_cloud_impl(
    points_w_m: &[na::Vector3<f64>],
    t_b_p: [f64; 7],
    plane_id: &str,
    model_id: &str,
    block_mm: f64,
    source: &str,
    store_nurbs: bool,
    fill_gaps: bool,
) -> Result<Surface> {
    ensure!(
        points_w_m.len() >= 9,
        "分块曲面至少要 9 个点（给了 {}）",
        points_w_m.len()
    );
    let mut se3 = crate::public::geom::pose7_to_iso(&t_b_p)?;
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    let local: Vec<na::Vector3<f64>> = points_w_m
        .iter()
        .map(|p| inv.transform_point(&na::Point3::from(*p)).coords)
        .collect();
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in &local {
        x0 = x0.min(p.x);
        x1 = x1.max(p.x);
        y0 = y0.min(p.y);
        y1 = y1.max(p.y);
    }
    ensure!(
        x1 > x0 && y1 > y0,
        "点云在基准面内退化成一条线（x 范围 {:.1}mm、y 范围 {:.1}mm）",
        (x1 - x0) * 1000.0,
        (y1 - y0) * 1000.0
    );
    let block = block_mm.max(2.0) * 0.001; // 毫米域给下限（2 mm），再统一换米
    let nx = (((x1 - x0) / block).ceil() as usize).max(1);
    let ny = (((y1 - y0) / block).ceil() as usize).max(1);
    // 每块：控制网（9 个齐次点，米）+ 块范围（mm）；保留行列位置，便于判连通
    let mut grid: Vec<Option<(Vec<[f64; 4]>, [f64; 4])>> = vec![None; nx * ny];
    let (mut sum2, mut cnt, mut zmax) = (0.0_f64, 0usize, 0.0_f64);
    // 逐点残差（mm），供 `ResidSummary` 出主体 rms / 分位 / 离群率
    let mut res_mm: Vec<f64> = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            let bx0 = x0 + (x1 - x0) * i as f64 / nx as f64;
            let bx1 = x0 + (x1 - x0) * (i + 1) as f64 / nx as f64;
            let by0 = y0 + (y1 - y0) * j as f64 / ny as f64;
            let by1 = y0 + (y1 - y0) * (j + 1) as f64 / ny as f64;
            let mut smp: Vec<(f64, f64, f64)> = Vec::new();
            for p in &local {
                if p.x >= bx0 && p.x <= bx1 && p.y >= by0 && p.y <= by1 {
                    let s = ((p.x - bx0) / (bx1 - bx0)).clamp(0.0, 1.0);
                    let t = ((p.y - by0) / (by1 - by0)).clamp(0.0, 1.0);
                    smp.push((s, t, p.z));
                }
            }
            if smp.len() < 9 {
                continue;
            }
            let Some(c) = fit_bez_quad(&smp) else { continue };
            for &(s, t, z) in &smp {
                let e = (eval_bez_quad(&c, s, t) - z).abs();
                res_mm.push((eval_bez_quad(&c, s, t) - z) * 1000.0); // 米 → mm，带符号
                sum2 += e * e;
                zmax = zmax.max(e);
                cnt += 1;
            }
            let mut ctrl = Vec::with_capacity(9);
            for jj in 0..3 {
                for ii in 0..3 {
                    let px = bx0 + (bx1 - bx0) * (ii as f64 / 2.0);
                    let py = by0 + (by1 - by0) * (jj as f64 / 2.0);
                    ctrl.push([px, py, c[jj * 3 + ii], 1.0]);
                }
            }
            grid[j * nx + i] = Some((ctrl, [bx0 * 1000.0, bx1 * 1000.0, by0 * 1000.0, by1 * 1000.0]));
        }
    }

    // ---- 连续性：工作面在视野里应当是连成一片的 ----
    if fill_gaps {
        let mut valid: Vec<bool> = grid.iter().map(|g| g.is_some()).collect();
        let total = valid.iter().filter(|&&v| v).count();

        // 1) **剔除离散块**：8 邻域里一个有效块都没有 = 孤立的噪声岛，不参与建面。
        //    保护：如果会删掉一半以上的有效块，说明面本来就碎（或工件很小），不删。
        let mut keep = valid.clone();
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                if valid[idx] && count_neighbors(&valid, nx, ny, i, j, true) == 0 {
                    keep[idx] = false;
                }
            }
        }
        let kept = keep.iter().filter(|&&v| v).count();
        if kept == 0 || kept * 2 < total {
            println!("[面] 离散块剔除已跳过（会把 {total} 个有效块删到 {kept} 个，面本身就碎）");
        } else if kept < total {
            // 标记之外还要**真的从 grid 里清掉**，否则 flatten 时孤立块会原样回来。
            let mut removed = 0usize;
            for (idx, k) in keep.iter().enumerate() {
                if !*k {
                    grid[idx] = None;
                    removed += 1;
                }
            }
            valid = keep;
            println!("[面] 连续性：剔除 {removed} 个离散块（孤立、无相邻面片）");
        }

        // 2) **补空洞**：只补"被包住"的空块（4 邻域 ≥3 且 8 邻域 ≥5），
        //    用周围一圈原始点做反距离加权（IDW）给 3×3 控制点定 z——
        //    边缘外扩的空块不补，否则面会越补越大。
        let mut filled = 0usize;
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                if valid[idx] {
                    continue;
                }
                if count_neighbors(&valid, nx, ny, i, j, false) < 3
                    || count_neighbors(&valid, nx, ny, i, j, true) < 5
                {
                    continue;
                }
                let bx0 = x0 + (x1 - x0) * i as f64 / nx as f64;
                let bx1 = x0 + (x1 - x0) * (i + 1) as f64 / nx as f64;
                let by0 = y0 + (y1 - y0) * j as f64 / ny as f64;
                let by1 = y0 + (y1 - y0) * (j + 1) as f64 / ny as f64;
                let Some(ctrl) = idw_ctrl(&local, bx0, bx1, by0, by1, block) else {
                    continue;
                };
                grid[idx] = Some((
                    ctrl,
                    [bx0 * 1000.0, bx1 * 1000.0, by0 * 1000.0, by1 * 1000.0],
                ));
                filled += 1;
            }
        }
        if filled > 0 {
            println!("[面] 连续性：补 {filled} 个空洞（被相邻面片包围、中间缺块）");
        }
    }

    let blocks: Vec<(Vec<[f64; 4]>, [f64; 4])> = grid.into_iter().flatten().collect();
    ensure!(
        !blocks.is_empty(),
        "分块曲面没拟出任何片：每块至少 9 个点——把 `block_mm` 调大或补采点"
    );
    let rms = if cnt > 0 { (sum2 / cnt as f64).sqrt() * 1000.0 } else { 0.0 };
    let summary = crate::planning::surface::ResidSummary::from_signed(
        std::mem::take(&mut res_mm),
        crate::planning::surface::REJECT_MM,
    );
    let stat = FitStat {
        rms_mm: rms,
        max_mm: zmax * 1000.0,
        n: cnt,
        cond: 0.0,
        source: source.to_string(),
        fitted: true,
        rms_body_mm: summary.rms_body_mm,
        p50_mm: summary.p50_mm,
        p95_mm: summary.p95_mm,
        mean_signed_mm: summary.mean_signed_mm,
        outlier_frac: summary.outlier_frac,
    };
    let mut patches: Vec<SurfPatch> = Vec::with_capacity(blocks.len());
    for (ctrl, dom) in blocks {
        let mut p = SurfPatch {
            params: [0.0; crate::planning::surface::PARAM_LEN],
            frame: t_b_p,
            domain: dom,
            nurbs: store_nurbs.then(|| NurbsData {
                deg: [2, 2],
                knots_u: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                knots_v: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                ctrl: ctrl.clone(),
            }),
            bezier: Vec::new(),
            fit: stat.clone(),
        };
        if store_nurbs {
            p.compile()?; // NURBS → 1 段 Bézier（`(u,v)` 用 mm 口径）
        } else {
            p.bezier = vec![BezierPatch {
                deg: [2, 2],
                ctrl,
                ub: [dom[0], dom[1]],
                vb: [dom[2], dom[3]],
            }];
        }
        patches.push(p);
    }
    println!(
        "[面] 分块{}：{} 片（块 {block_mm:.0}mm），rms {rms:.3}mm，max {:.3}mm",
        if store_nurbs { "NURBS→Bézier" } else { "Bézier" },
        patches.len(),
        zmax * 1000.0
    );
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.model_id = model_id.to_string();
    s.basis = source.to_string();
    s.stats.frames = points_w_m.len();
    s.patches = patches;
    Ok(s)
}

/// 双二次 Bernstein 基。
fn bern2(s: f64) -> [f64; 3] {
    let m = 1.0 - s;
    [m * m, 2.0 * m * s, s * s]
}

/// 8/4 邻域里有效块的个数（`eight = true` 数 8 邻域，`false` 只数上下左右）。
fn count_neighbors(valid: &[bool], nx: usize, ny: usize, i: usize, j: usize, eight: bool) -> usize {
    let mut n = 0;
    for dj in -1i32..=1 {
        for di in -1i32..=1 {
            if di == 0 && dj == 0 {
                continue;
            }
            if !eight && di.abs() + dj.abs() != 1 {
                continue;
            }
            let (ii, jj) = (i as i32 + di, j as i32 + dj);
            if ii >= 0 && jj >= 0 && (ii as usize) < nx && (jj as usize) < ny
                && valid[jj as usize * nx + ii as usize]
            {
                n += 1;
            }
        }
    }
    n
}

/// 空洞补块：用空块周围（含外扩 `pad`）的原始点做**反距离加权**，给 3×3 控制点的 `z` 定值。
///
/// 只补"被相邻面片包围"的空块（调用方已判 4/8 邻域），所以这里是**内插**而非外推；
/// 控制点的 `x/y` 仍取该块的等参位置，保证与相邻块边界严格对接。
fn idw_ctrl(
    local: &[na::Vector3<f64>],
    bx0: f64,
    bx1: f64,
    by0: f64,
    by1: f64,
    pad: f64,
) -> Option<Vec<[f64; 4]>> {
    let mut near: Vec<(f64, f64, f64)> = Vec::new();
    for p in local {
        if p.x >= bx0 - pad && p.x <= bx1 + pad && p.y >= by0 - pad && p.y <= by1 + pad {
            near.push((p.x, p.y, p.z));
        }
    }
    if near.len() < 3 {
        return None;
    }
    let mut ctrl = Vec::with_capacity(9);
    for jj in 0..3 {
        for ii in 0..3 {
            let px = bx0 + (bx1 - bx0) * (ii as f64 / 2.0);
            let py = by0 + (by1 - by0) * (jj as f64 / 2.0);
            let (mut sw, mut sz) = (0.0_f64, 0.0_f64);
            for &(x, y, z) in &near {
                let w = 1.0 / ((x - px).powi(2) + (y - py).powi(2) + 1e-12);
                sw += w;
                sz += w * z;
            }
            ctrl.push([px, py, sz / sw, 1.0]);
        }
    }
    Some(ctrl)
}


/// 最小二乘拟合双二次 Bézier 高度场：`z(s,t) = Σ B_i(s)B_j(t) c_ij`（9 个未知量，线性）。
fn fit_bez_quad(smp: &[(f64, f64, f64)]) -> Option<[f64; 9]> {
    let n = smp.len();
    if n < 9 {
        return None;
    }
    let mut a = na::DMatrix::<f64>::zeros(n, 9);
    let mut b = na::DVector::<f64>::zeros(n);
    for (k, &(s, t, z)) in smp.iter().enumerate() {
        let (bs, bt) = (bern2(s), bern2(t));
        for jj in 0..3 {
            for ii in 0..3 {
                a[(k, jj * 3 + ii)] = bs[ii] * bt[jj];
            }
        }
        b[k] = z;
    }
    let at = a.transpose();
    let ata = &at * &a;
    let atb = at * b;
    let sol = ata.lu().solve(&atb)?;
    let mut c = [0.0_f64; 9];
    for i in 0..9 {
        c[i] = sol[i];
    }
    Some(c)
}

/// 双二次 Bézier 求值（`z` 分量）。
fn eval_bez_quad(c: &[f64; 9], s: f64, t: f64) -> f64 {
    let (bs, bt) = (bern2(s), bern2(t));
    let mut z = 0.0;
    for jj in 0..3 {
        for ii in 0..3 {
            z += bs[ii] * bt[jj] * c[jj * 3 + ii];
        }
    }
    z
}

/// 读 STL 的顶点（米）。二进制与 ASCII 自动判。
pub fn stl_vertices(path: &str) -> Result<Vec<na::Vector3<f64>>> {
    let mut f = std::fs::File::open(path).with_context(|| format!("打开 STL 失败：{path}"))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .with_context(|| format!("读 STL 失败：{path}"))?;
    ensure!(buf.len() >= 15, "STL 文件太短：{path}");

    // 二进制判据：84 + 50·n == 文件长度（这是唯一可靠的分辨方式；
    // 只看开头 "solid" 会把二进制 STL 误判成 ASCII，某些导出器会写这个头）。
    if buf.len() >= 84 {
        let n = u32::from_le_bytes([buf[80], buf[81], buf[82], buf[83]]) as usize;
        if 84 + n * 50 == buf.len() {
            // 每个三角形 50B：法向 3×f32(12B) + 顶点 3×12B + 属性 2B。
            // 顶点必须**按顶点**跨 12B、顶点内跨 4B —— 之前这里是
            // `base + k*12` 配 `v[k]`，等于把三个顶点的 x 分量当成一个点的 xyz，
            // 二进制 STL 的所有三角面因此全是垃圾（ASCII 路径有单测、二进制没有，所以一直没暴露）。
            let rd = |o: usize| -> f64 {
                f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]) as f64
            };
            let mut out = Vec::with_capacity(n * 3);
            for i in 0..n {
                let base = 84 + i * 50 + 12; // 跳过法向
                for j in 0..3 {
                    let o = base + j * 12;
                    out.push(na::Vector3::new(rd(o) * 0.001, rd(o + 4) * 0.001, rd(o + 8) * 0.001));
                }
            }
            return Ok(out);
        }
    }
    // ASCII：抓所有 "vertex x y z"
    let text = String::from_utf8_lossy(&buf);
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("vertex ") {
            let nums: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            ensure!(nums.len() >= 3, "ASCII STL 的 vertex 行解析失败：`{t}`");
            out.push(na::Vector3::new(nums[0] * 0.001, nums[1] * 0.001, nums[2] * 0.001));
        }
    }
    ensure!(!out.is_empty(), "STL 既不是合法二进制、也没有 vertex 行：{path}");
    Ok(out)
}

/// 均匀抽稀到 `max` 个点（保持空间分布，不要只取前 N 个）。
fn thin(points: &[na::Vector3<f64>], max: usize) -> Vec<na::Vector3<f64>> {
    if points.len() <= max {
        return points.to_vec();
    }
    let step = points.len() as f64 / max as f64;
    (0..max)
        .map(|i| points[((i as f64) * step) as usize])
        .collect()
}

/// **迭代剔除**：拟合一次 → 按残差剔掉不可信点 → 返回剩下的点（供正式拟合用）。
///
/// 这是全链路上**唯一**按残差剔点的地方。上游只做"量程过滤"（`z` 必须落在 100~3000mm）
/// 与"掩膜跳过"（特征圆 / 静默的 `muted`），那两类都拦不住"在量程内、位置也对，
/// 但深度值偏了几十毫米"的反光飞点——它们会被台阶判据的窗口累积差骗过，
/// 一路进点云，然后被最小二乘当成真实形状拉歪整个面。
///
/// # 阈值
///
/// **固定 3mm**（与离线实验同口径），不做 `3σ` 自适应。
///
/// 为什么不自适应：坏点率过半时 MAD 本身就被撑大（现场实测离群率 52%），
/// `3σ` 会算出 10~20mm——那等于什么都不剔，剔除功能形同虚设。
/// 实测把这个上限放到 8mm 时，剔除后剩下的点里仍混着 3~8mm 的坏点，
/// 重拟合反而更差（4.0 → 8.35mm），功能只能自己撤销自己。
///
/// 固定 3mm 的风险是"噪声小时误杀"？不会：拟合正确时残差就是噪声量级，
/// 3mm 之外的本来就不是这张面。真遇到"面形起伏本身就过 3mm 且拟合不住"的场合，
/// 下面的 50% 保护与"重拟合更差则撤销"两道闸会把它挡掉。
///
/// # 为什么剔除而不是加权
///
/// 加权最小二乘只降低坏点在**参数估计**里的分量；而下游（分块拟合的最近邻、
/// ICP、Laplace 补洞的边界）都是**硬分配**，坏点照样参与。离线实验也证实：
/// 剔除 + 加权（2.77mm）比只剔除（2.35mm）更差——剔完剩下的点本来就都可信，
/// 再按 σ 降权等于白白浪费样本。
///
/// # 放弃剔除的三种情况
///
/// ① 剔除后剩余 < 50%（那种"面本身就碎"的场合，剔了反而只剩一块）；
/// ② 剩余 < 9 点（拟合不出来）；
/// ③ 重拟合的 rms **反而变大**（说明被剔掉的是真实形状，不是坏点）。
fn reject_residual_outliers(points: &[na::Vector3<f64>], t_b_p: [f64; 7]) -> Vec<na::Vector3<f64>> {
    use crate::planning::surface::{REJECT_MM, signed_distance};
    const MIN_KEEP_FRAC: f64 = 0.5;
    /// 二次面"贴得住数据"的门限（mm）。超过它，下面这套剔除**不该用**。
    ///
    /// 剔除的基准是 `first.params`——那是 SVD 代数初值 + GN 精修出来的最小二乘解，
    /// 对离群点零鲁棒：坏点过半时它会被拉到 7~9mm 的坏解（离线实测马鞍面工件正是如此）。
    /// 用这样一组参数算残差，等于按错误的基准筛点，剔掉的可能反而是好点。
    ///
    /// 这种场合的出路是降级到 NURBS：正则化（`λ = 1e-3·diag`）+ 局部支撑（每点只落在
    /// 4 个基上）让它对坏点鲁棒得多，离线实测同一批点主体 rms 1.58mm。
    const TRUST_MM: f64 = 3.0;

    // 点太少时先验拟合本身不可靠，剔除没有意义
    if points.len() < 20 {
        return points.to_vec();
    }
    let Ok(first) = fit_patch(points, t_b_p, "depth") else {
        return points.to_vec();
    };
    if first.fit.rms_mm > TRUST_MM {
        println!(
            "[面] 残差剔除已跳过：二次面本身残差 {:.2}mm > {TRUST_MM:.1}mm，这组参数不可信——\
             拿它算残差会筛错点。交给 NURBS 路径（正则化 + 局部支撑，对坏点更鲁棒）",
            first.fit.rms_mm
        );
        return points.to_vec();
    }
    let Ok(mut se3) = crate::public::geom::pose7_to_iso(&t_b_p) else {
        return points.to_vec();
    };
    // 与 `fit_patch` 内部同一换系（`frame` 是 mm、点是米）
    se3.translation.vector *= 0.001;
    let inv = se3.inverse();
    // 逐点残差绝对值（mm）
    let mut res: Vec<(usize, f64)> = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let local = inv.transform_point(&na::Point3::from(*p)).coords;
        if let Some(d) = signed_distance(&first.params, &local) {
            res.push((i, (d * 1000.0).abs()));
        }
    }
    if res.len() < 20 {
        return points.to_vec();
    }
    // 固定阈值（见函数头"# 阈值"）：不做 3σ 自适应，否则坏点过半时门槛被撑到
    // 十几毫米，剔除等于没做。残差分布顺带打出来，便于核对阈值选得合不合适。
    let lim = REJECT_MM;
    let mut abs_e: Vec<f64> = res.iter().map(|&(_, e)| e).collect();
    abs_e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_e = abs_e[abs_e.len() / 2];
    let p90_e = abs_e[((abs_e.len() - 1) as f64 * 0.90) as usize];

    let keep: Vec<na::Vector3<f64>> = res
        .iter()
        .filter(|&&(_, e)| e <= lim)
        .map(|&(i, _)| points[i])
        .collect();
    let kept_frac = keep.len() as f64 / points.len() as f64;
    if keep.len() < 9 || kept_frac < MIN_KEEP_FRAC {
        println!(
            "[面] 残差剔除已跳过：按 {lim:.1}mm 会从 {} 点删到 {} 点（{:.0}%，低于 {:.0}% 保护）——\
             残差中位 {med_e:.2} / P90 {p90_e:.2}mm，说明这张二次面本身就没贴住数据，\
             不是「少数坏点」的情形，先查域与材质",
            points.len(),
            keep.len(),
            100.0 * kept_frac,
            100.0 * MIN_KEEP_FRAC
        );
        return points.to_vec();
    }
    // 核验必须比"**同一批点**上两个面谁更贴"，不能比"全场 rms 有没有下降"：
    // 全场 rms 由新点集重算，点少了、坏点没了，它自然会变小——那不说明模型变好。
    // 这里拿旧面在保留点上的 rms 与重拟合后在同一批点上的 rms 比，才回答"重拟合有没有改进"。
    let mut e_old_keep: Vec<f64> = Vec::with_capacity(keep.len());
    for &(_, e) in res.iter().filter(|&&(_, e)| e <= lim) {
        e_old_keep.push(e * e);
    }
    let rms_old_on_keep = (e_old_keep.iter().sum::<f64>() / e_old_keep.len() as f64).sqrt();
    match fit_patch(&keep, t_b_p, "depth") {
        Ok(f2) if f2.fit.rms_mm <= rms_old_on_keep + 1e-9 => {
            println!(
                "[面] 残差剔除：{} → {} 点（删 {:.1}%，阈值 {lim:.1}mm，残差 p50 {med_e:.2} / P90 {p90_e:.2}mm），\
                 保留点上 rms {:.3} → {:.3}mm，主体 {:.3}mm（偏置 {:+.3}）、离群率 {:.1}% → {:.1}%",
                points.len(),
                keep.len(),
                100.0 * (1.0 - kept_frac),
                rms_old_on_keep,
                f2.fit.rms_mm,
                f2.fit.rms_body_mm,
                f2.fit.mean_signed_mm,
                100.0 * first.fit.outlier_frac,
                100.0 * f2.fit.outlier_frac
            );
            keep
        }
        Ok(f2) => {
            // 重拟合在保留点上反而更差：说明剔掉的那批点承担了模型的形状，
            // 不是坏点。这种情况在"二次面描述不了这类曲面"时会出现，撤销剔除是对的。
            println!(
                "[面] 残差剔除已撤销：去掉 {} 点后，保留点上 rms 从 {:.3} 升到 {:.3}mm——\
                 被剔的是模型需要的形状（或第一次拟合落到了另一个解），按原始点云拟合",
                points.len() - keep.len(),
                rms_old_on_keep,
                f2.fit.rms_mm
            );
            points.to_vec()
        }
        Err(e) => {
            println!("[面] 残差剔除已撤销：剔除后重拟合失败（{e}），按原始点云继续");
            points.to_vec()
        }
    }
}

/// 新面模型 id（本地时间）。
fn new_surface_id() -> String {
    format!("s{}", crate::public::utils::now_stamp())
}

/// 打印一次拟合摘要（三来源共用）。
///
/// **必须同时报"全场"与"主体"两个 rms**：深度来源的面，全场 rms 里混着边缘飞点、
/// 主体 rms 才是识别与加工真正拿到的精度，两者能差 3 倍以上（离线实测 5.03 vs 1.54mm）。
/// 只报一个数会让人在两个方向上误判——看到 5mm 以为算法不行，看到 1.5mm 以为已经够用。
pub fn print_fit(s: &Surface) {
    for (i, p) in s.patches.iter().enumerate() {
        println!(
            "[面] 片{}：{} 点，rms {:.3}mm（**主体 {:.3}**，|e|>{:.0}mm 的占 {:.1}%）、\
             p50 {:.3} / p95 {:.3} / max {:.3}mm，偏置 {:+.3}mm，cond {:.1e}，domain u[{:.0},{:.0}] v[{:.0},{:.0}]",
            i + 1,
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            crate::planning::surface::REJECT_MM,
            100.0 * p.fit.outlier_frac,
            p.fit.p50_mm,
            p.fit.p95_mm,
            p.fit.max_mm,
            p.fit.mean_signed_mm,
            p.fit.cond,
            p.domain[0],
            p.domain[1],
            p.domain[2],
            p.domain[3]
        );
    }
    // 主体 rms 与全场差 2 倍以上时点一句：这是"面形被坏点淹没"的典型形态，
    // 不是拟合算法的问题，加密度/加帧都压不下去（离线实验的结论）。
    if let Some(p) = s.patches.iter().find(|p| p.fit.rms_mm > 0.0) {
        if p.fit.rms_mm > 2.0 * p.fit.rms_body_mm.max(1e-9) && p.fit.outlier_frac > 0.2 {
            println!(
                "[面] 注意：全场 rms 是主体 rms 的 {:.1} 倍、离群率 {:.0}%——\
                 面形被不可信点主导。这一档加控制点密度 / 加帧都压不下来，\
                 要先解决材质与照明（喷哑光、改入射角），或换视位重拍",
                p.fit.rms_mm / p.fit.rms_body_mm.max(1e-9),
                100.0 * p.fit.outlier_frac
            );
        }
    }
    println!(
        "[面] surface_id={} model_id={}（{}）",
        s.surface_id,
        if s.model_id.is_empty() { "（一次性）" } else { s.model_id.as_str() },
        s.basis
    );
}

/// 判断一个路径是不是 STL（给菜单用）。
pub fn is_stl(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("stl"))
        .unwrap_or(false)
}

/// 空拟合的占位（`fit.fitted = false`），供"只做诊断"的调用方。
pub fn placeholder(t_b_p: [f64; 7], plane_id: &str) -> Surface {
    let mut s = Surface::plane(t_b_p, 0.0, &new_surface_id(), plane_id);
    s.basis = "plane".to_string();
    s.patches[0].fit = FitStat {
        fitted: false,
        source: "plane".to_string(),
        ..Default::default()
    };
    s
}

/// 把 `surface.patches` 的 `(u,v)` 定义域边界投到实时预览（可选显示件）。
///
/// **位姿用"识别那一刻的当前视位"**：调用方把识别时的控制器法兰位姿（`t_b_f`，mm）传进来；
/// 只有拿不到实时位姿时才退回 `current_state.json` 里最近一次记录（臂挪过会整体偏，仅兜底）。
/// 工件系用 `t_b_p_now()`：换件后自动跟着 `t_b_w_now` 走，不画在建面时的旧位置上。
/// 没内参 / 没手眼时静默返回，不阻断建面。
pub fn show_patch_borders(
    cfg: &crate::config::AppConfig,
    surface: &Surface,
    t_b_f_mm: Option<&crate::public::geom::Iso>,
) {
    let (Some(intr), Some(f_c)) = (
        cfg.vision.camera.intrinsics.as_ref(),
        cfg.vision.camera.to_flange.as_ref(),
    ) else {
        return;
    };
    let Ok(f_c) = crate::vision::pose7_to_iso(f_c) else { return };
    // 相机位姿：识别时读到的实时法兰位姿优先
    let t_b_f = match t_b_f_mm {
        Some(t) => *t,
        None => {
            let Ok(state) = crate::execution::load_state_file(&cfg.paths.current_state_json) else {
                return;
            };
            // 全 0 的关节角 = "还没读过状态"（不是真的停在零位），按它 FK 出来的框没有意义
            if !state.current.iter().any(|v| v.abs() > 1e-9) {
                return;
            }
            let Ok(mut solver) = crate::planning::KinematicsSolver::new() else { return };
            let Ok(fk) = solver.solve_fk(&state.current) else { return };
            crate::vision::iso_from_fk(&fk.translation.vector, fk.rotation)
        }
    };
    // 当前工件位置下的 `p` 系 → 基座（首件 = `t_b_p`，换件后 = `t_b_w_now · t_b_w⁻¹ · t_b_p`）
    let Ok(t_b_p_now) = surface.t_b_p_now() else { return };
    let t_b_p_now = t_b_p_now.into_inner();
    // 局部（= `p`）系 → 相机：`t_ci_b · t_b_p_now`（平移都是 mm，与内参同一口径）。
    //
    // **不要再乘 `patch.frame`**：`frame` 恒等于 `t_b_p`（`Surface::compile` 加载时校验），
    // 而 `t_b_p_now` 已经把"建面时的 p 系"搬到了当前工件位置；再乘一次 frame 等于把 p→b
    // 套两遍，边界会整体飞出视野（这就是"叠加位置对不上"的来源）。
    let t_ci_b = (t_b_f * f_c).inverse();
    let t_ci_local = t_ci_b * t_b_p_now;

    // 边界与网格都取**曲面上的点**（`hit_uv` 给的是 `p` 系米点），不是切平面上的 `(u,v,0)`——
    // 曲面越陡，切平面近似偏得越多。每条线 8mm 一段采样，网格间距 10mm。
    const SAMPLE_MM: f64 = 8.0;
    const GRID_MM: f64 = 10.0;
    const MAX_GRID_LINES: usize = 20; // 每方向上限，避免大面把预览画糊
    /// 相邻采样点允许的屏幕跳变（像素）。8mm 采样在 225mm 视距、fx≈632 下约 22px；
    /// 35px 留 1.5 倍余量，再大就是投影/段命中出了问题——宁可断线，也不要拉一条短而乱的线。
    const MAX_JUMP_PX: f64 = 35.0;

    let mut segments = Vec::new();
    for patch in &surface.patches {
        let project = |u: f64, v: f64| -> Option<[f64; 2]> {
            let (p, _n, _s, _t) = patch.hit_uv(u, v)?;
            let p_mm = p * 1000.0;
            super::pnp::project(&t_ci_local, &[p_mm.x, p_mm.y, p_mm.z], intr)
        };
        // 沿 (a → b) 采样成折线；投影断掉的地方不连线（别把相机后面的点连进来）。
        // 另外：相邻 8mm 采样点在画面上不可能跳很远——**跳变就断线**，否则一次段命中错位
        // 会在画面上拉出一条贯穿全图的斜线。
        let draw = |segments: &mut Vec<[crate::vision::overlay::Px; 2]>,
                    a: (f64, f64),
                    b: (f64, f64)| {
            let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
            let n = ((len / SAMPLE_MM).ceil() as usize).clamp(1, 64);
            let mut prev: Option<[f64; 2]> = None;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                match project(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t) {
                    Some(px) => {
                        if let Some(q) = prev {
                            if (px[0] - q[0]).hypot(px[1] - q[1]) <= MAX_JUMP_PX {
                                segments.push([
                                    crate::vision::overlay::Px::new(q[0], q[1]),
                                    crate::vision::overlay::Px::new(px[0], px[1]),
                                ]);
                            }
                        }
                        prev = Some(px);
                    }
                    None => prev = None,
                }
            }
        };
        let [u0, u1, v0, v1] = patch.domain;

        // 1) 定义域边界
        draw(&mut segments, (u0, v0), (u1, v0));
        draw(&mut segments, (u1, v0), (u1, v1));
        draw(&mut segments, (u1, v1), (u0, v1));
        draw(&mut segments, (u0, v1), (u0, v0));

        // 2) 内部曲面网格：u 方向等参线（固定 u，v 走一遍）与 v 方向等参线（固定 v）
        let nu = (((u1 - u0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nu {
            let u = u0 + (u1 - u0) * k as f64 / (nu + 1) as f64;
            draw(&mut segments, (u, v0), (u, v1));
        }
        let nv = (((v1 - v0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nv {
            let v = v0 + (v1 - v0) * k as f64 / (nv + 1) as f64;
            draw(&mut segments, (u0, v), (u1, v));
        }
    }

    if segments.is_empty() {
        println!("[预览] 面片边界不在当前视野里（定义域覆盖全视野时没有边界可画）");
        return;
    }
    let n_seg = segments.len();
    let mut ov = crate::vision::overlay::Overlay::new();
    ov.segments = segments;
    crate::vision::overlay::set(ov);
    println!(
        "[预览] 面片边界 + 内部网格已叠加到 http://127.0.0.1:8080（{} 片、{n_seg} 段线；按识别时的当前视位）",
        surface.patches.len()
    );
}

/// 用**刚建好的面**把粗识别的像素重投影成精确 `(u,v)`。
///
/// 这是"两次定位"的第二遍：粗定位用 `2.4` 的**基准面**（只需要"大致在哪"），
/// 建完面以后同一批像素换新面再投一次，得到落在真实曲面上的 `(u,v)`。
/// 像素、视位都不变，所以不需要重新取帧。
fn refine_landed(
    cfg: &crate::config::AppConfig,
    rough: &[crate::vision::obs_session::LandedObs],
    surface: &Surface,
    t_ci_p: &crate::vision::Iso,
) -> Result<Vec<crate::planning::work::PointRecord>> {
    use crate::planning::work::PointRecord;
    let Some(intr) = cfg.vision.camera.intrinsics.as_ref() else {
        return Ok(Vec::new());
    };
    // 光心在 `p` 系（mm）：`t_ci_p.translation` 是 `−Rᵀ·eye`，逆变换的平移才是光心。
    let cam_mm = t_ci_p.inverse().translation.vector;
    let mut out = Vec::new();
    for (i, o) in rough.iter().enumerate() {
        let Some((u, v, p_p_m)) = crate::vision::obs_session::project_to_surface(
            o.u_px, o.v_px, intr, t_ci_p, surface, 0.0,
        ) else {
            continue;
        };
        // 物方半径 ≈ 像素半径 / fx × 相机到该点的距离（针孔近似，与 3.3 同口径）
        let dist_mm = (p_p_m * 1000.0 - cam_mm).norm();
        let r_mm = if o.radius_px > 0.0 {
            o.radius_px / intr.fx * dist_mm
        } else {
            o.radius_mm
        };
        out.push(PointRecord {
            id: format!("f{}", i + 1),
            u_mm: u,
            v_mm: v,
            kind: o.kind.clone(),
            r_mm,
            source: format!("3.2:{}", o.kind),
            note: "3.2 建面时一并识别（新面精定位）".to_string(),
            ..Default::default()
        });
    }
    Ok(out)
}

/// 3.2 工作面识别：选来源 → 拟合 → **清点确认** → 写 `surface`。
///
/// 面形一变，`points[]` 的 `(u,v)` 就不再对应同一张面，所以与 `2.4` 同一条铁律：
/// **重建即清点**（`steps[]` 一并清，否则它引用的 id 会指向错孔）。
pub fn run_menu(
    cfg: &crate::config::AppConfig,
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
) -> Result<()> {
    use crate::public::prompt;

    let mut file = crate::planning::work::load_for_update(cfg)?;
    let base = file
        .plane
        .clone()
        .context("工序文件里还没有基准面：请先做 2.4 基准面标定")?;
    let (t_b_p, plane_id) = (base.t_b_p, base.plane_id.clone());
    // "2 相机深度" 分支会在这里收下建面时一并识别出的候选点，清空旧点之后落盘
    let mut landed: Vec<crate::planning::work::PointRecord> = Vec::new();

    println!();
    println!("== 3.2 工作面识别（面从哪来）==");
    println!("来源优先级：**CAD > 视觉深度**（同一工件不要混用：精度与分布不同，会互相拉扯）");
    println!("  1 CAD：`.nurbs.json`（NURBS，推荐）或 `.stl`（网格 → 二次面/分块 Bézier）");
    println!("  2 视觉深度：**相机实时深度**（当场取一帧点云，不读文件）");
    println!(
        "    ⚠ 板区排除按「板仍在 2.4 建系位置」算；板挪过位置就先移出视野，\
         否则板上的黑格会被当特征挖掉"
    );
    println!("  3 基准面：无数据时兜底（平面 z=0，或指定 z_mm）");
    let choice = prompt::line("请选择 [1/2/3，回车=1]: ")
        .unwrap_or_default()
        .trim()
        .to_string();

    let model_id = prompt::line("模型标识（同形状工件复用；回车 = 一次性）: ")
        .unwrap_or_default()
        .trim()
        .to_string();

    let surface = match choice.as_str() {
        "1" => {
            let path = prompt::line("CAD 文件（.nurbs.json / .stl）: ").unwrap_or_default().trim().to_string();
            ensure!(!path.is_empty(), "没给路径");
            let s = if is_stl(&path) {
                from_stl(&path, t_b_p, &plane_id, &model_id)?
            } else {
                ensure!(
                    path.to_ascii_lowercase().ends_with(".json"),
                    "CAD 文件只认 `.nurbs.json` 或 `.stl`（STEP/IGES 请先离线导出）"
                );
                from_nurbs(&path, t_b_p, &plane_id, &model_id)?
            };
            print_fit(&s);
            s
        }
        "2" => {
            // **一次取帧**：灰度与深度都来自同一批 `Frame`——`depth_cloud_from_camera` 内部
            // 先降噪、再用缓存的灰度帧跑粗识别（`3.3` 的流程，面用 `2.4` 基准面）拿圆、
            // 挖洞、反投影；粗识别结果也从它带出来。
            let scan = depth_cloud_from_camera(cfg, robot, t_b_p)?;
            let s = from_points(&scan.points, t_b_p, &plane_id, &model_id, "depth")?;
            print_fit(&s);
            // ---- 第二遍：同一批像素，换**新面**重投影 → 精确 (u,v) ----
            landed = refine_landed(cfg, &scan.rough, &s, &scan.t_ci_p)?;
            s
        }
        "3" => {
            let z = prompt::line("z_mm（负 = 工作面在基准面下方；回车=0）: ")
                .unwrap_or_default()
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0);
            let mut s = from_plane(t_b_p, &plane_id, z);
            s.model_id = model_id.clone();
            println!("[面] 平面 z={z:.2}mm（domain 全开；凸起/倾斜请改用 1/2）");
            s
        }
        _ => {
            let mut s = from_plane(t_b_p, &plane_id, 0.0);
            s.model_id = model_id.clone();
            println!("[面] 按基准面（平面 z=0）");
            s
        }
    };

    // 面形变了 → 清点（与 2.4 同一条铁律）：点位、工序、观测、**紧固件障碍**一起清。
    //
    // 观测（字段 `holes`，落盘键 `observations`）存的也是 `p` 系 `(u,v)`；面一换，
    // 它们就不在同一张面上，却会被 `merge_into_holes` 当成候选继续参与 2mm 判重——
    // 旧面的坐标与新观测永远差几毫米到几十毫米，结果是"同一个孔每批都新增一个点"。
    // 判据里必须带上 `holes`：否则"点位/工序已空、只剩观测"这种状态下整段被跳过，
    // 观测永远清不掉（这正是恢复前留下孤儿观测的路径）。
    //
    // **障碍也必须算进判据**：它在 `ProcessFile` 顶层，与 `points[]` 同生命周期；
    // 如果判据只看点/工序/观测，就会出现"只标了障碍、没标点"时静默丢弃
    // （用户不知道自己的标注没了），而清空后留下的单边障碍会让 `check_obstacle_ids`
    // 直接拒读整个文件。同 `R29-35` 的孤儿观测，属于同一类漏判。
    let n_obs = file.obstacles.len();
    if !file.points.is_empty()
        || !file.steps.is_empty()
        || !file.holes.is_empty()
        || n_obs > 0
    {
        println!(
            "[面] 注意：现有 {} 个工作点 / {} 条工序 / {} 条观测 / {} 个紧固件障碍将作废\
             （(u,v) 不再对应同一张面）",
            file.points.len(),
            file.steps.len(),
            file.holes.len(),
            n_obs
        );
        if !prompt::confirm("确认清空旧工作点、工序、观测与紧固件障碍？", false, prompt::Eof::Fallback)
            .unwrap_or(false)
        {
            println!("[面] 已取消，旧面保持不变");
            return Ok(());
        }
        file.points.clear();
        file.steps.clear();
        file.holes.clear();
        // 障碍现在在顶层（`R29-51`）：与点位同生命周期，一起清。
        // 它存的是 `p` 系 `(u,v)`，面一换就不再对应当前工作面。
        file.obstacles.clear();
    }
    file.schema = 4;
    // 建面时一并识别出的候选点：**在清空之后**写入（清空是"面换了，旧点作废"，
    // 这批是刚在**新面**上投出来的，与旧点无关）。
    if !landed.is_empty() {
        println!(
            "[面] 一并识别：{} 个候选工作点已写入（未标注——`points[].obstacle` 为空）",
            landed.len()
        );
        for p in &landed {
            println!(
                "    {:<4} {:<6} u={:8.2} v={:8.2} r={:.2}mm",
                p.id, p.kind, p.u_mm, p.v_mm, p.r_mm
            );
        }
        println!(
            "    标注方式：编辑 {}，给对应点加 `\"obstacle\": {{\"std\":\"GB/T 70.1\",\"spec\":\"M4\"}}`，\n\
             并在顶层 `obstacles[]` 补同 `id` 的几何（`kind/u_mm/v_mm/r_mm/r_mask_mm/h_mm/h_eff_mm/frames/std/spec/head`；\n\
             **没有 `plane_id`**——清空铁律保证旧障碍留不下来）；\n\
             或下次进入本菜单时先标注再重建面。",
            cfg.paths.process_targets_json
        );
        file.points = landed;
    }
    file.plane = Some(surface);
    crate::planning::work::save_for(cfg, &file)?;
    println!(
        "[面] 已写入 {}（surface_id={}）",
        cfg.paths.process_targets_json,
        file.plane.as_ref().map(|s| s.surface_id.as_str()).unwrap_or("")
    );
    // 面片边界叠加：只画在预览上，不影响 `surface` 与落盘结果。
    // **必须用识别这一刻的视位**（实时控制器法兰位姿），不能用 current_state 里的旧记录。
    if let Some(s) = file.plane.as_ref() {
        let t_b_f = current_flange_pose(robot);
        show_patch_borders(cfg, s, t_b_f.as_ref());
    }
    println!("[面] 下一步：3.3 识别工作点位（同一批帧里点与面同源）");
    Ok(())
}

/// 读一次**当前**法兰位姿（mm）：控制器上报优先，自算 FK 兜底；失败返回 `None`。
///
/// 与 2.4 建系、3.2 深度取帧同源（`flange_pose_prefer_controller`），保证
/// "识别 → 叠加"用的是同一个位姿。
fn current_flange_pose(
    robot: &std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>,
) -> Option<crate::public::geom::Iso> {
    let q = crate::execution::read_robot_state(robot).ok()?;
    let mut solver = crate::planning::KinematicsSolver::new().ok()?;
    crate::vision::flange_pose_prefer_controller(robot, &mut solver, &q)
        .ok()
        .map(|(t, _)| t)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ASCII STL：抓 vertex 行并转米。
    #[test]
    fn parse_ascii_stl() {
        let dir = std::env::temp_dir().join("dsh_surface_scan_stl");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.stl");
        std::fs::write(
            &p,
            "solid t\nfacet normal 0 0 1\nouter loop\n\
             vertex 0 0 0\nvertex 10 0 0\nvertex 0 10 0\nendloop\nendfacet\nendsolid t\n",
        )
        .unwrap();
        let v = stl_vertices(p.to_str().unwrap()).unwrap();
        assert_eq!(v.len(), 3);
        assert!((v[1].x - 0.01).abs() < 1e-12);
        std::fs::remove_file(&p).ok();
    }

    /// 二进制 STL：每个三角形 50B，顶点必须按顶点跨 12B、顶点内跨 4B。
    ///
    /// 这条单测是补的：ASCII 路径一直有测、二进制没有，所以"把三个顶点的 x 分量当成
    /// 一个点的 xyz"这个错误活了很久——所有二进制 STL（绝大多数导出器的默认格式）
    /// 读出来都是垃圾，只有跟 STL 配准才会暴露。
    #[test]
    fn parse_binary_stl() {
        // 两个三角形、共 6 个顶点，坐标故意让 x/y/z 各不相同：
        // 一旦按错误的步长读，z 会等于另一个顶点的 x，断言立刻失败。
        let tri: [[[f32; 3]; 3]; 2] = [
            [[0.0, 0.0, 1.0], [10.0, 0.0, 2.0], [0.0, 20.0, 3.0]],
            [[100.0, 0.0, 4.0], [110.0, 200.0, 5.0], [100.0, 220.0, 6.0]],
        ];
        let mut buf: Vec<u8> = vec![0u8; 80];
        buf.extend_from_slice(&2u32.to_le_bytes());
        for t in &tri {
            for _ in 0..3 {
                buf.extend_from_slice(&0f32.to_le_bytes()); // 法向
            }
            for v in t {
                for c in v {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            buf.extend_from_slice(&0u16.to_le_bytes()); // 属性
        }
        let dir = std::env::temp_dir().join("dsh_surface_scan_stl_bin");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t_bin.stl");
        std::fs::write(&p, &buf).unwrap();
        let v = stl_vertices(p.to_str().unwrap()).unwrap();
        assert_eq!(v.len(), 6, "两个三角形应有 6 个顶点");
        // 顶点 1 = (10, 0, 2) mm → (0.010, 0.0, 0.002) m
        assert!((v[1].x - 0.010).abs() < 1e-9, "v1.x={}", v[1].x);
        assert!((v[1].y - 0.0).abs() < 1e-9, "v1.y={}", v[1].y);
        assert!((v[1].z - 0.002).abs() < 1e-9, "v1.z={}（错误步长会读到 0.020）", v[1].z);
        // 顶点 4 = (110, 200, 5) mm
        assert!((v[4].x - 0.110).abs() < 1e-9, "v4.x={}", v[4].x);
        assert!((v[4].y - 0.200).abs() < 1e-9, "v4.y={}", v[4].y);
        assert!((v[4].z - 0.005).abs() < 1e-9, "v4.z={}", v[4].z);
        std::fs::remove_file(&p).ok();
    }

    /// 平面拟合：三个不共线的点应给出 `rms ≈ 0` 的平面，域覆盖这三点。
    #[test]
    fn fit_from_three_points() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let pts = [
            na::Vector3::new(0.0, 0.0, 0.0),
            na::Vector3::new(0.05, 0.0, 0.0),
            na::Vector3::new(0.0, 0.05, 0.0),
            na::Vector3::new(0.05, 0.05, 0.0),
        ];
        let s = from_points(&pts, t_b_p, "p1", "m1", "probe").expect("拟合应成功");
        assert_eq!(s.patches.len(), 1);
        assert!(s.patches[0].fit.rms_mm < 1e-9);
        assert!(s.patches[0].domain[1] >= 50.0, "domain 应覆盖 u=50mm");
    }

    /// 点云 → 分块 NURBS：每片都存 `nurbs`、都已编译出 `bezier`，且面心能命中。
    ///
    /// 这是"相机深度也产出 NURBS、算在 Bézier"的落地验证：落盘字段有值、运行时走 Bézier。
    #[test]
    fn nurbs_cloud_stores_nurbs_and_hits() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // 40×40mm 的浅抛物面（基准面下方），米
        let mut pts = Vec::new();
        for i in 0..=20 {
            for j in 0..=20 {
                let x = (i as f64 - 10.0) / 10.0 * 0.02;
                let y = (j as f64 - 10.0) / 10.0 * 0.02;
                let z = -5.0 * (x * x + y * y);
                pts.push(na::Vector3::new(x, y, z));
            }
        }
        let s = from_nurbs_cloud(&pts, t_b_p, "p1", "m1", 20.0, "depth").expect("分块 NURBS 应成功");
        assert!(!s.patches.is_empty(), "应至少拟出一片");
        for (i, p) in s.patches.iter().enumerate() {
            assert!(p.nurbs.is_some(), "第 {} 片应存 NURBS", i + 1);
            assert!(p.is_bezier(), "第 {} 片应编译出 Bézier（计算走它）", i + 1);
        }
        let hit = s.point_at(0.0, 0.0).expect("面心应命中");
        assert!(hit.point.z < 0.0, "抛物面应在基准面下方，实际 z={}", hit.point.z);
    }

    /// 连续性：3×3 块里挖掉中心块 → 应被补上；远处的孤立块 → 应被剔除。
    #[test]
    fn fills_interior_gap_and_drops_isolated_block() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let block = 0.02; // 20 mm
        let mut pts = Vec::new();
        // 3×3 网格（60×60mm），中心块 (1,1) 留空
        for i in 0..3 {
            for j in 0..3 {
                if i == 1 && j == 1 {
                    continue;
                }
                for k in 0..4 {
                    for l in 0..4 {
                        let x = i as f64 * block + k as f64 * block / 3.0;
                        let y = j as f64 * block + l as f64 * block / 3.0;
                        pts.push(na::Vector3::new(x, y, 0.0));
                    }
                }
            }
        }
        // 远处孤立的一小块（没有任何相邻块）
        for k in 0..4 {
            for l in 0..4 {
                pts.push(na::Vector3::new(
                    0.2 + k as f64 * 0.005,
                    0.2 + l as f64 * 0.005,
                    0.0,
                ));
            }
        }
        let s = from_nurbs_cloud(&pts, t_b_p, "p1", "m1", 20.0, "depth").expect("应能建面");
        // 中心空洞被补出来（3×3 内 8 个有效 + 1 个补）
        assert!(
            s.patches.len() >= 9,
            "中心空洞应被补上：实际 {} 片",
            s.patches.len()
        );
        // 孤立块被剔除：不应出现 x 起点在 190mm 以上的面片
        assert!(
            s.patches.iter().all(|p| p.domain[0] < 190.0),
            "远处孤立块应被剔除"
        );
    }

    /// Laplace 补洞对**线性边界精确**：洞里解出来的必须是同一个线性面。
    #[test]
    fn laplacian_fill_is_exact_for_linear_boundary() {
        let (nu, nv) = (7usize, 7usize);
        let mut c = na::DVector::<f64>::zeros(nu * nv);
        let mut support = vec![1.0f64; nu * nv];
        for j in 0..nv {
            for i in 0..nu {
                c[j * nu + i] = i as f64 + 2.0 * j as f64;
                if (2..=4).contains(&i) && (2..=4).contains(&j) {
                    support[j * nu + i] = 0.0;
                }
            }
        }
        let n = laplacian_fill(&mut c, &support, nu, nv, 4000);
        assert_eq!(n, 9, "应补 9 个无数据控制点");
        for j in 2..=4 {
            for i in 2..=4 {
                let want = i as f64 + 2.0 * j as f64;
                let got = c[j * nu + i];
                assert!((got - want).abs() < 1e-6, "({i},{j}) got {got} want {want}");
            }
        }
    }

    /// 支撑全是正数时不该动任何控制点。
    #[test]
    fn laplacian_fill_noop_without_holes() {
        let mut c = na::DVector::<f64>::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let before = c.clone();
        assert_eq!(laplacian_fill(&mut c, &[1.0; 4], 2, 2, 10), 0);
        assert_eq!(c, before);
    }

    /// B 方案：全局单张 NURBS——一次拟合、单片存 NURBS、编译出 Bézier。
    #[test]
    fn global_nurbs_fits_plane_and_paraboloid() {
        let t_b_p = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // 1) 平面：z=0，拟合残差应≈0，面心命中且 z≈0
        let mut flat = Vec::new();
        for i in 0..21 {
            for j in 0..21 {
                let x = (i as f64 - 10.0) / 10.0 * 0.02;
                let y = (j as f64 - 10.0) / 10.0 * 0.02;
                flat.push(na::Vector3::new(x, y, 0.0));
            }
        }
        let s = from_global_nurbs(&flat, t_b_p, "p1", "m1", 10.0, "depth", None).expect("全局 NURBS 应成功");
        assert_eq!(s.patches.len(), 1, "全局方案只有一片");
        assert!(s.patches[0].nurbs.is_some(), "应存 NURBS");
        assert!(s.patches[0].is_bezier(), "应编译出 Bézier");
        assert!(s.patches[0].fit.rms_mm < 1e-6, "平面残差应≈0：{}", s.patches[0].fit.rms_mm);
        let hit = s.point_at(0.0, 0.0).expect("面心应命中");
        assert!(hit.point.z.abs() < 1e-6, "平面中心 z 应为 0：{}", hit.point.z);

        // 2) 非对称曲面：z = -5(x²+y²) + 0.3x —— 用 x 的一次项把"左右"区分开，
        //    `point_at` 若把段参数映射错了（用物理 xy 当参数），符号会反，z 差几个 mm。
        let mut bowl = Vec::new();
        for i in 0..21 {
            for j in 0..21 {
                let x = (i as f64 - 10.0) / 10.0 * 0.02;
                let y = (j as f64 - 10.0) / 10.0 * 0.02;
                bowl.push(na::Vector3::new(x, y, -5.0 * (x * x + y * y) + 0.3 * x));
            }
        }
        let s2 = from_global_nurbs(&bowl, t_b_p, "p1", "m1", 10.0, "depth", None).expect("曲面应成功");
        assert!(s2.patches[0].fit.rms_mm < 0.05, "曲面残差应小：{}", s2.patches[0].fit.rms_mm);
        let h2 = s2.point_at(20.0, 0.0).expect("边缘应命中");
        let z20 = -5.0 * 0.02f64.powi(2) + 0.3 * 0.02; // ≈ -1.4mm
        assert!(
            (h2.point.z - z20).abs() < 5e-4,
            "20mm 处 z 应 ≈ {z20:.4}，实际 {}",
            h2.point.z
        );
        // 中间点：这一处最能暴露"段参数域映射错位"（端点常会碰巧对上）
        let h5 = s2.point_at(5.0, 0.0).expect("中间点应命中");
        let z5 = -5.0 * 0.005f64.powi(2) + 0.3 * 0.005; // ≈ +1.375mm
        assert!(
            (h5.point.z - z5).abs() < 3e-4,
            "5mm 处 z 应 ≈ {z5:.4}，实际 {}（段参数映射错位会让符号反）",
            h5.point.z
        );
        // 各 Bézier 段的参数域必须首尾相接、**不重叠**：重叠会让 `hit_uv` 命中错的段，
        // 预览里表现为跳变的斜线。同向多段在另一个方向有副本，先按 (ub, vb) 去重。
        let mut ub: Vec<[f64; 2]> = s2.patches[0].bezier.iter().map(|b| b.ub).collect();
        ub.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
        ub.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9);
        for w in ub.windows(2) {
            assert!(
                w[0][1] <= w[1][0] + 1e-9,
                "段参数域重叠：{:?} 与 {:?}",
                w[0],
                w[1]
            );
        }
    }

    /// 域内补洞：只填被最大域包围的缺失像素，域外不动（补洞在边缘判断之后）。
    #[test]
    fn fill_holes_only_inside_domain() {
        let (w, h) = (5usize, 5usize);
        let mut z = vec![200.0f64; w * h];
        z[2 * w + 2] = 0.0; // 中心缺失，被域包围
        z[0] = 0.0; // 角落缺失，不在域内
        let mut label = vec![1u32; w * h];
        label[2 * w + 2] = 0;
        label[0] = 0;
        let filled = fill_domain_holes(&z, &mut label, 1, w, h);
        assert_eq!(filled, 1, "只应补中心那一个");
        assert_eq!(label[2 * w + 2], 1);
        assert_eq!(label[0], 0, "角落没被包围，不补");
    }

    /// 窗口累积差：跨 10mm 台阶时，**只在梯度最大处标 1px**，远处与另一侧都不标。
    #[test]
    fn depth_step_wall_marks_single_boundary() {
        // 5×4：前 3 行 z=200、最后一行 z=210（台阶 10mm > 3mm）
        let (w, h) = (5usize, 4usize);
        let mut z = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                z[y * w + x] = if y < 3 { 200.0 } else { 210.0 };
            }
        }
        let wall = depth_step_wall(&z, w, h, 1, 3.0);
        assert!(wall[2 * w], "台阶上侧（梯度最大处）是墙");
        assert!(!wall[3 * w], "墙不带过渡带：下侧不再另标一行");
        assert!(!wall[0], "离台阶远的那行不是墙");

        // 窗口比台阶宽时同样能跨出来（缓过渡也能触发），落点仍是梯度最大处
        let wall_w = depth_step_wall(&z, w, h, 3, 3.0);
        assert!(!wall_w[0], "窗口起点不标，只标真实边界");
        assert!(wall_w[2 * w], "窗口 3px 跨到第 3 行，边界落在第 2 行");
    }

    /// 孔洞填充：被墙环围住的算内部，能通到画面边缘的不算。
    /// 四方向射线：只看每行/列最外侧的墙，内部碎墙不参与——这正是它抗噪声的原因。
    #[test]
    fn ray_scan_ignores_inner_walls() {
        let (w, h) = (9usize, 7usize);
        let mut wall = vec![false; w * h];
        // 外框：行 2/6、列 2/6
        for i in 2..=6 {
            wall[2 * w + i] = true;
            wall[6 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 6] = true;
        }
        // 工件内部一道"噪声墙"
        wall[4 * w + 4] = true;

        let (inside, margin) = ray_scan_domain(&wall, w, h, 0.0);
        assert_eq!(margin, [0, 0], "不收缩时 margin 必须是 0（老行为逐位不变）");
        assert!(inside[4 * w + 4], "内部碎墙也在域内（射线只认最外侧）");
        assert!(inside[3 * w + 3], "碎墙左侧仍是内部");
        assert!(inside[4 * w + 5], "碎墙右侧仍是内部");
        assert!(!inside[1 * w + 1], "外框之外不算内部");
        assert!(!inside[2 * w + 2], "最外侧墙本身不算内部（边界内缩 1px）");

        // 某一行完全没有墙 → 该行整行判为外部（工件没被覆盖到）
        let mut partial = wall.clone();
        for x in 0..w {
            partial[3 * w + x] = false;
        }
        let (inside2, _) = ray_scan_domain(&partial, w, h, 0.0);
        assert!(!inside2[3 * w + 4], "该行无墙，不能凭空判成内部");
    }

    /// 域收缩：按墙 bbox 边长内缩，收缩后原边缘带必须落在域外；
    /// 收缩把域吃没时必须退回不收缩（而不是直接判失败）。
    #[test]
    fn ray_scan_domain_shrinks_by_bbox_frac() {
        let (w, h) = (21usize, 21usize);
        let mut wall = vec![false; w * h];
        // 外框：行 2/18、列 2/18 → bbox 17×17
        for i in 2..=18 {
            wall[2 * w + i] = true;
            wall[18 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 18] = true;
        }
        let (base, m0) = ray_scan_domain(&wall, w, h, 0.0);
        assert_eq!(m0, [0, 0]);
        assert!(base[10 * w + 10], "中心在域内");
        assert!(base[3 * w + 3], "不收缩时贴边（墙内第 1px）也在域内");

        // 17px × 0.2 ≈ 3px 内缩
        let (shrunk, m) = ray_scan_domain(&wall, w, h, 0.2);
        assert_eq!(m, [3, 3], "17px bbox × 0.2 = 3.4 → 四舍五入 3");
        assert!(shrunk[10 * w + 10], "中心仍在域内");
        assert!(!shrunk[5 * w + 5], "收缩后原边缘带（墙内第 3px）落在域外");
        assert!(shrunk[6 * w + 6], "再往里 1px 就回到域内");

        // 收缩把域吃没：极小工件（4×4 墙环，内空只有 1px）
        let mut tiny = vec![false; w * h];
        for i in 4..=8 {
            tiny[4 * w + i] = true;
            tiny[8 * w + i] = true;
            tiny[i * w + 4] = true;
            tiny[i * w + 8] = true;
        }
        let (t0, _) = ray_scan_domain(&tiny, w, h, 0.0);
        assert!(t0[6 * w + 6], "不收缩时 3×3 内空有域");
        let (t1, mt) = ray_scan_domain(&tiny, w, h, 0.45);
        assert_eq!(mt, [0, 0], "收缩吃没域时必须退回不收缩");
        assert!(t1[6 * w + 6], "退回后与本收缩一致，不至于直接失败");
    }

    /// 2×2 复制检测：四相位全等的合成图必须命中并按半分辨率返回；
    /// 只有两两相同（水平复制）的图不算——那说明是图像内部的真实结构。
    #[test]
    fn detects_2x2_duplicated_depth() {
        let (w, h) = (64usize, 48usize);
        // 真值：每个 2×2 块取同一个"底层"值，模拟相机先算 32×24 再复制放大
        let mut dup = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = ((y / 2 * 7 + x / 2 * 3) % 250) as u16 + 5;
                dup[y * w + x] = v;
            }
        }
        assert_eq!(detect_2x2_dup(&dup, w, h), Some((w / 2, h / 2)));

        // 只有水平方向复制（每行 x 与 x+1 相同，但上下行独立）→ 不是 2×2 复制
        let mut hdup = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                hdup[y * w + x] = ((y * 13 + x / 2 * 5) % 250) as u16 + 5;
            }
        }
        assert_eq!(detect_2x2_dup(&hdup, w, h), None);

        // 大片无深度（有效块不足 200）时不下结论
        let mut sparse = vec![0u16; w * h];
        for y in 0..8 {
            for x in 0..8 {
                sparse[y * w + x] = 120;
            }
        }
        assert_eq!(detect_2x2_dup(&sparse, w, h), None, "样本太少不应误判");
    }

    /// 降采样取左上角：与检测判据同源，逐帧口径一致。
    #[test]
    fn downsample_2x_takes_top_left() {
        let (w, h) = (4usize, 4usize);
        let d: Vec<u16> = (0..16).collect();
        let s = downsample_2x(&d, w, h);
        assert_eq!(s.len(), 4);
        // 2×2 块左上角：(0,0)=0、(0,2)=2、(2,0)=8、(2,2)=10
        assert_eq!(s, vec![0, 2, 8, 10]);
    }

    /// 自适应 jump：跨度大 → 0.4Δh；跨度小 → 不下探到噪声，夹在 6mm；
    /// 配置值始终是上限；有效点太少时退回配置值。
    ///
    /// 注意用**非零**基准高度：`h = 0.0` 是 `height_above_plane` 的"无深度"哨兵，
    /// 真实场景里 `h` 恰好等于 0.0 的概率可忽略，自适应会把它当无效点过滤掉。
    #[test]
    fn adaptive_jump_follows_span() {
        // 80% 在 5mm、20% 在 30mm → P2=5、P98=30，跨度 25 → 0.4×25=10
        let mut h: Vec<f64> = vec![5.0; 2000];
        for v in h.iter_mut().skip(1600) {
            *v = 30.0;
        }
        assert!((adaptive_jump(&h, 15.0) - 10.0).abs() < 0.5, "{}", adaptive_jump(&h, 15.0));

        // 跨度只有 8mm → 0.4×8=3.2，被 6mm 下限夹住
        let mut h2: Vec<f64> = vec![5.0; 2000];
        for v in h2.iter_mut().skip(1600) {
            *v = 13.0;
        }
        assert!((adaptive_jump(&h2, 15.0) - 6.0).abs() < 1e-9);

        // 跨度 60mm → 0.4×60=24，被配置上限 15mm 夹住
        let mut h3: Vec<f64> = vec![5.0; 2000];
        for v in h3.iter_mut().skip(1600) {
            *v = 65.0;
        }
        assert!((adaptive_jump(&h3, 15.0) - 15.0).abs() < 1e-9, "配置值是上限");

        // 有效点不足 1000 → 直接用配置值（样本不够时分位数没意义）
        let h4 = vec![5.0; 500];
        assert!((adaptive_jump(&h4, 15.0) - 15.0).abs() < 1e-9);
    }

    #[test]
    fn fill_enclosed_holes_fills_interior_only() {
        let (w, h) = (7usize, 7usize);
        // 3×3 的墙环（行 2/4、列 2/4），中心 (3,3) 被围住
        let mut wall = vec![false; w * h];
        for i in 2..=4 {
            wall[2 * w + i] = true;
            wall[4 * w + i] = true;
            wall[i * w + 2] = true;
            wall[i * w + 4] = true;
        }
        let (inside, filled) = fill_enclosed_holes(&wall, w, h);
        assert!(inside[3 * w + 3], "环心被围住，算内部");
        assert!(!inside[0], "环外通到画面边缘，算外部");
        assert_eq!(filled, 8, "被填的墙像素 = 环本身 8 个");

        // 墙不闭合（只有一行），外面能绕过去，不算孔洞
        let mut open_wall = vec![false; w * h];
        for i in 2..=4 {
            open_wall[2 * w + i] = true;
        }
        let (inside2, filled2) = fill_enclosed_holes(&open_wall, w, h);
        assert_eq!(filled2, 3, "只有那 3 个墙像素落在内部（它们本身不通到边缘）");
        assert!(inside2[2 * w + 3], "墙像素永远算内部");
        assert!(!inside2[3 * w + 3], "墙后面的空地仍通到边缘，算外部");
    }

    /// 连通标记：只在掩膜内做 4 邻域连通，掩膜外的像素标签为 0。
    #[test]
    fn label_components_marks_mask_only() {
        let (w, h) = (4usize, 3usize);
        let mut mask = vec![false; w * h];
        for x in 0..3 {
            mask[x] = true; // 第 0 行前 3 个像素
        }
        mask[2 * w + 3] = true; // 第 2 行最后 1 个，独立
        let (label, best, n) = label_components(&mask, w, h);
        assert_eq!(n, 3, "最大域 3 像素");
        assert_eq!(best, 1, "先标到的那片编号为 1");
        assert_eq!(label[0], 1);
        assert_eq!(label[1 * w], 0, "掩膜外不标记");
    }

    /// 鲁棒均值：飞点被 MAD 剔掉，剩下的样本按平均降噪。
    #[test]
    fn robust_mean_drops_outlier() {
        // 4 帧在 240 附近 + 1 帧飞点在 260：飞点应被剔除
        let mut v = vec![240.0, 239.8, 260.0, 240.2, 240.1];
        let r = robust_mean(&mut v, 3.0, 1.0);
        assert!(r < 241.0, "飞点 260 应被剔除，实际得到 {r}");
        assert!((r - 240.025).abs() < 1e-6, "剩下 4 帧的平均应为 240.025，得到 {r}");

        // 全部相同：MAD = 0，靠尺度下限兜底，不能把样本剔光
        let mut same = vec![240.0; 5];
        assert!((robust_mean(&mut same, 3.0, 1.0) - 240.0).abs() < 1e-9);

        // 少于 3 帧：无从估计尺度，直接平均
        let mut two = vec![240.0, 250.0];
        assert!((robust_mean(&mut two, 3.0, 1.0) - 245.0).abs() < 1e-9);

        // 空输入：返回 0（调用方用 0 表示"这一段该像素无效"）
        assert_eq!(robust_mean(&mut [], 3.0, 1.0), 0.0);
    }
}
