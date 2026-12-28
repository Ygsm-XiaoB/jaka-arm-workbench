//! 深度取帧流水线：取帧 → 时域降噪 → 高度场 → 取域 → 掩膜 → 抽稀反投影 → 质量图。
//!
//! ## 一条链，两个入口
//!
//! - [`depth_cloud_from_camera`]：现场入口。读臂位姿 → 开相机 → 转 [`depth_cloud_from_frames`]。
//! - [`depth_cloud_from_frames`]：**纯计算**入口。帧由闭包给、位姿由调用方给，不碰相机不碰臂。
//!   离线/仿真把录好的帧一个个吐出来就能跑**完整**链，算法主体只有一份。
//!
//! ## 为什么帧必须共用一个位姿
//!
//! 相机是手内相机，深度像素要先反投影到相机系、再乘 `T_b_ci` 才落到基座系。降噪 + 扫描 +
//! 挖洞要几十~几百毫秒，臂在动时**两次读位姿会错位**，所以整批帧共用**取帧那一刻**的位姿。
//!
//! ## 为什么在"到基准面的高度"上判据
//!
//! 分带与选域一律在 `h` 上做，不在相机深度上做：斜视时深度图里那条线性倾斜会被基准面吸收掉，
//! 判据的单位也变成物理毫米（与视距、分辨率无关）。反投影仍用原始相机深度。
//!
//! ## 阶段划分
//!
//! [`capture_depth_segments`]（取帧 + 段内鲁棒均值，**流式**）→ [`temporal_average`] →
//! `spatial_denoise`（[`super::depth_img`]）→ [`plane_height_field`] →
//! `find_work_domain` / `apply_domain_layers`（[`super::domain`]）→ [`mask_feature_circles`] →
//! [`pick_sigma_min_pixels`] + [`unproject_picked`] → [`report_roi_efficiency`] →
//! [`build_depth_quality`]。

use anyhow::{Context, Result, ensure};
use nalgebra as na;

use super::depth_img::{detect_2x2_dup, downsample_2x, DUP2X_HIT, height_above_plane, spatial_denoise};
use super::domain::{apply_domain_layers, find_work_domain};
use super::stat::cmp_f64;
use super::{CACHE_N, MAX_TOTAL_FRAMES, set_nurbs_curv_factor_cap, set_nurbs_curv_lambda};

/// 一个视位的反投影元数据：工作分辨率、彩色分辨率、手眼位姿与内参。
///
/// 同一视位下有多张图（原始 / 段均值 / 平滑 / 高度 / 高度场），它们共用这一份；
/// 工作像素按比例映射到彩色像素，反投影一律用彩色内参。
#[derive(Clone, Copy)]
pub(super) struct ViewMeta<'a> {
    pub(super) dw: usize,
    pub(super) dh: usize,
    pub(super) fw: u32,
    pub(super) fh: u32,
    pub(super) t_b_ci: &'a crate::vision::Iso,
    pub(super) intr: &'a crate::config::CameraIntrinsics,
}

/// 把某一步的深度图（mm，0/<=0 = 无效）按 4 px 网格反投影到 b 系（米）并写 trace 点云：
/// `step_NN_*.bin`（与同名的原始数值数组/统计 json 同一个 stem）。只用于 trace（关时直接返回）。
fn trace_cloud_from_depth(name: &str, z_mm: &[f64], m: &ViewMeta) {
    if !crate::trace::enabled() || m.dw == 0 || m.dh == 0 || z_mm.len() < m.dw * m.dh {
        return;
    }
    let mut out: Vec<[f64; 3]> = Vec::new();
    for dv in (0..m.dh).step_by(4) {
        for du in (0..m.dw).step_by(4) {
            let z = z_mm[dv * m.dw + du];
            if !(z > 0.0) || !z.is_finite() {
                continue;
            }
            let u = du as f64 * m.fw as f64 / m.dw as f64;
            let v = dv as f64 * m.fh as f64 / m.dh as f64;
            let p_cam_mm = crate::vision::pnp::unproject(u, v, z, m.intr);
            let pb = m.t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords * 0.001;
            out.push([pb.x, pb.y, pb.z]);
        }
    }
    crate::trace::stage_cloud(name, &out);
}

/// `3.2` 深度建面的产物：点云 + 建面时的相机位姿。
pub struct DepthScan {
    /// 点云（**`p` 系**，基准面系，米；已按粗识别的圆掩膜挖过洞）。
    ///
    /// 识别链（融合分格、一致性门、剔除、拟合）与落盘（离线 CSV）统一用它；
    /// 需要基座系坐标时用 `t_b_p` 换算（`b` 系只保留给执行链）。
    pub points: Vec<na::Vector3<f64>>,
    /// 构建本点云时的基准面位姿（`b ← p`，mm + 四元数）：`points = t_b_p⁻¹ · (b 系点云)`。
    pub t_b_p: [f64; 7],
    /// 建面时的相机位姿（`b` 系，mm）
    pub t_b_ci: crate::vision::Iso,
    /// **同一批帧**上跑出的粗识别结果（`3.3` 的流程，面用 `2.4` 的基准面）。
    /// 建完面后用它精定位，不再重新取帧。
    pub rough: Vec<crate::vision::obs_session::LandedObs>,
    /// 同一批帧上的**像素域**检出（未投影）。多视位融合后用它按**新面**重投影成工作点：
    /// 融合前还没有面，按旧面投出来的 `(u,v)` 会成片落在域外。
    pub pixel_dets: Vec<crate::vision::feature_detect::FeatureObs>,
    /// 粗识别那一步的 `t_ci_p`（相机 ← `p`，mm）；精定位必须用同一个视位
    pub t_ci_p: crate::vision::Iso,
    /// 逐像素时域质量图与滤波后深度（工作分辨率，供下游门控/权重/诊断使用）。
    pub quality: DepthQuality,
    /// 与 `points` 同序的逐点时域尺度 σ̂（mm）：来自采样块内被选中像素的 σ̂。
    pub point_sigma_mm: Vec<f32>,
    /// **未取域的全视场点云**（`p` 系，米）：`fuse_before_domain` 时多视位用它融合。
    ///
    /// 为什么需要第二份：单视位取域要求"工件全在视场内 + 四周有台阶墙"。大工件越出视场时
    /// 四方向射线取交必然只剩一条带（R36-02 实测行带 146057 格 vs 列带 374571 格），
    /// 域会按视位各自裁一刀，融合时交界处出现缝。用全视场点云先融合、再统一取域，
    /// 域判据拿到的是整片工件的高度图（实测覆盖率 56.9% → 61.6% = 真值足迹）。
    ///
    /// 代价：点数约 ×1.76（含台面/背景），所以融合后**必须重新取域**，否则台面会进拟合。
    pub all_points: Vec<na::Vector3<f64>>,
    /// 与 `all_points` 同序的逐像素 σ̂（mm）。
    pub all_sigma_mm: Vec<f32>,
    /// **工作面域的四至是否贴到图像边界**（任一边落在边缘 5px 内即为真）。
    ///
    /// 判据是**布尔**不是比例：比例会被域面积稀释，单边贴边只占 1%、
    /// 四边全贴也才 ~3.4%，">8%" 在真实尺寸的域上永远打不开（第一版就是这么写的，
    /// 详见 `domain::domain_hits_border` 的注释）。
    ///
    /// 这是 `fuse_before_domain`（P3）的**自动启用判据**：贴边意味着工件被视场裁断，
    /// 四方向射线取交只剩一条带（R36-02 实测行带 146057 格 vs 列带 374571 格），
    /// 单视位取域不可用，必须改成"先融合后取域"。
    ///
    /// 不贴边时（工件完整落在视场内）P3 只有坏处：全视场点云含台面，
    /// 融合后取域一旦不严就会把台面整块拟合进来（201210 实测 xy 从 224×216mm 涨到 540×380mm）。
    pub domain_touches_edge: bool,
    /// **本视位取域失败**（`points` 为空，只带 `all_points`）。
    ///
    /// 为什么会有这种"半个结果"：`fuse_before_domain` 打开时，取域失败不再直接报错，
    /// 而是把**全视场点云**交给多视位，由融合层"先融合后取域"。
    ///
    /// 这是 P3 唯一**可达**的启用信号：仿真证明"域四至贴边"在成功路径里不可达
    /// （越界时台阶墙消失 → `ray_scan_domain` 整行不算内部 → 取域先失败，
    /// 连 400×240mm 的平板在 501×313mm 视场里都取不出域）。
    pub domain_failed: bool,
}

/// 逐像素时域质量图（工作分辨率 `width × height`，行优先）。
#[derive(Clone, Debug)]
pub struct DepthQuality {
    pub width: usize,
    pub height: usize,
    /// 时域稳健尺度 σ̂（mm）：段内去离群样本方差与段间均值离散度的合成。
    pub sigma_mm: Vec<f32>,
    /// 飞点比例：|v − 中位| > 5mm 的有效帧占比 ∈[0,1]。
    pub flyer_frac: Vec<f32>,
    /// 时域合并后的深度（mm，未做 3×3 空间平滑；0 = 无效）。
    pub z_temporal_mm: Vec<f32>,
    /// 时域 + 3×3 中值后的深度（mm；0 = 无效），即后续分带/反投影使用的深度。
    pub z_filtered_mm: Vec<f32>,
    /// 逐帧有效像素数（量程内，按采集顺序）。
    pub frame_valid_px: Vec<u32>,
    /// 逐帧有效像素平均深度（mm），用于帧级质量反馈/异常亮暗帧识别。
    pub frame_mean_z_mm: Vec<f32>,
    /// 逐帧有效像素深度标准差（mm），帧级公共噪声强度/异常帧的粗指标。
    pub frame_std_z_mm: Vec<f32>,
}

/// 一段（`frames_per_segment` 帧）的逐像素时域统计。
pub(super) struct SegmentStats {
    /// 段内鲁棒均值（mm，0 = 该像素本段无效）
    pub(super) map: Vec<f64>,
    /// 段内时域尺度（mm）
    pub(super) sigma: Vec<f32>,
    /// 段内有效帧数（量程内的帧）
    pub(super) valid: Vec<u16>,
    /// 段内飞点数（落在段内门限外的帧）
    pub(super) fly: Vec<u16>,
}

/// 阶段"采集帧序列 + 时域中值/Huber"的产物：分辨率、各段统计、缓存帧与帧级质量。
pub(super) struct CapturedFrames {
    /// **工作**分辨率（深度图是 2×2 复制放大时这里是真实独立样本数）
    pub(super) dw: usize,
    pub(super) dh: usize,
    /// 彩色分辨率（反投影用彩色内参，工作像素按比例映射过去）
    pub(super) fw: u32,
    pub(super) fh: u32,
    /// **源**深度分辨率（相机实际吐出的尺寸）
    pub(super) fdw: u32,
    pub(super) fdh: u32,
    /// 实际用到的段数（首帧没取到时该段整段跳过）
    pub(super) n_seg: usize,
    /// 各段的逐像素时域统计（段数 = `n_seg`）
    pub(super) stats: Vec<SegmentStats>,
    /// 前 `CACHE_N` 帧整帧（gray + depth），供同批次的粗识别
    pub(super) cached_frames: Vec<crate::vision::Frame>,
    pub(super) frame_valid_px: Vec<u32>,
    pub(super) frame_mean_z_mm: Vec<f32>,
    pub(super) frame_std_z_mm: Vec<f32>,
}

/// 阶段"射线取域 + 域内分层"的工作域：标签图 + 定案那次的墙图与调参诊断量。
pub(super) struct WorkDomain {
    /// 像素标签；`best_label` 那一片就是工作面
    pub(super) label: Vec<u32>,
    pub(super) best_label: u32,
    /// 工作面像素数
    pub(super) best_n: usize,
    /// 定案那次的**全量**墙图（分层判据看的是它，不是早停的边界）
    pub(super) wall: Vec<bool>,
    /// 实际使用的跳变量
    pub(super) jump_used: f64,
    /// 跳变量初值（用来判断有没有回退过）
    pub(super) jump0: f64,
    /// 配置里的跳变量上限
    pub(super) jump_cap: f64,
    /// 窗口累积差的窗口（px）
    pub(super) win: usize,
    /// 定案那次的墙像素数
    pub(super) n_wall: usize,
}

/// 阶段"掩膜挖洞"的产物：挖洞掩膜与同一批帧上的粗识别结果。
pub(super) struct FeatureMask {
    /// 被挖掉的像素：**只在反投影阶段跳过**，不改原始深度与高度图
    pub(super) muted: Vec<bool>,
    /// 粗识别结果（按旧面投影到 `p` 系）
    pub(super) rough: Vec<crate::vision::obs_session::LandedObs>,
    /// 像素域检出（不过面；多视位融合后按新面重投影用它）
    pub(super) pixel_dets: Vec<crate::vision::feature_detect::FeatureObs>,
    /// 粗识别那一步的 `t_ci_p`
    pub(super) t_ci_p: crate::vision::Iso,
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
///
/// 本体只做编排与错误包装（`?` / `ensure!`），各阶段是紧随其后的私有函数：
/// [`capture_depth_segments`]（取帧 + 时域）→ [`temporal_average`] → `spatial_denoise` →
/// [`plane_height_field`] → `find_work_domain` → `apply_domain_layers` → [`mask_feature_circles`] →
/// [`pick_sigma_min_pixels`] + [`unproject_picked`] → [`report_roi_efficiency`] → [`build_depth_quality`].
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
    // trace 目录按视位命名；多视位入口会用 `trace::set_tag` 覆盖成 `视位{i}_{label}`
    crate::trace::begin("视位_单视位相机");
    // 基准面位姿也记到 trace 目录（前端「拟合 NURBS 曲面」叠加与采样用）
    crate::trace::stage_json(
        "plane_t_bp",
        serde_json::json!({"t_b_p": t_b_p, "note": "基准面位姿（mm+四元数），前端拟合/叠加用"}),
    );
    // 曲率惩罚是 `from_global_nurbs` 的内部开关（`&self` 之外没有配置通道，见
    // `crate::vision::fit_tuning` 的模块文档），在这里按本次调用的配置设一次。
    //
    // 这里**不加锁**：写进去的是配置值，各线程相同，重复写是幂等的；真正的临界区是
    // "临时改写 → 拟合 → 恢复"，它由 `fit_depth_chain` 里的 `LAMBDA_LOCK` 覆盖。
    // 所以"设置与使用之间"的窗口即使被别的线程覆盖，覆盖进去的也是同一份配置值。
    set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
    set_nurbs_curv_factor_cap(cfg.vision.camera.depth.curv_factor_cap);
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .context("内参未标定（先做 2.1 内参标定）")?;
    // 阶段顺序就是数据流顺序：取帧 → 时域合并 → 空间降噪 → 高度场 → 取域 → 域内分层
    // → 掩膜挖洞 → 选点/反投影 → 有效率 → 质量图。各阶段的实现是紧随其后的私有函数，
    // 这里只做编排与错误包装（`?` 与 `ensure!` 的报错文字属于对应阶段）。
    let cap = capture_depth_segments(cfg, t_b_ci, intr, &mut grab, release)?;
    let (dw, dh) = (cap.dw, cap.dh);
    let view = ViewMeta {
        dw,
        dh,
        fw: cap.fw,
        fh: cap.fh,
        t_b_ci: &t_b_ci,
        intr,
    };
    let (z_mm, valid_n) = temporal_average(&cap.stats, cap.n_seg, dw, dh)?;
    let (z_median, z_smooth) = spatial_denoise(&z_mm, dw, dh);
    let (h_plane, below) = plane_height_field(
        &z_smooth,
        &view,
        &t_b_p,
        cfg.vision.camera.depth.below_base_exclude_mm,
    );
    trace_depth_stages(&cap.stats, &z_mm, &z_median, &z_smooth, &view);
    // ---- P3 前置：**先算不依赖取域的两样东西**（质量图 + 全视场点云）----
    //
    // 取域一旦失败，如果直接 `?` 返回 `Err`，`all_points` 与 `quality` 就永远拿不到，
    // 而"先融合后取域"恰恰需要它们——**取域失败本身就是 P3 该介入的信号**
    // （仿真：工件越出视场时台阶墙消失，`ray_scan_domain` 整行不算内部，取域先失败）。
    // 所以顺序必须是：算 quality + 全视场点云 → 再取域。
    let quality = build_depth_quality(&cap, &z_mm, &z_smooth, dw, dh);
    let (all_points, all_sigma_mm) = unproject_all(
        &z_mm,
        &view,
        &t_b_p,
        cfg.vision.camera.depth.below_base_exclude_mm,
        &quality.sigma_mm,
    );
    // ---- 几何信号（域收缩自适应 + 梯度剔除的可见性判据都要它）----
    let gs = geom_signals(&h_plane, &t_b_ci, &t_b_p, intr, dw, dh);
    let geom_shrink_px = if cfg.vision.camera.depth.domain_shrink_auto {
        gs.shrink_px
    } else {
        0
    };
    let dom = match find_work_domain(cfg, &h_plane, &z_smooth, dw, dh, geom_shrink_px) {
        Ok(d) => d,
        // 取域失败：`fuse_before_domain` 打开时**不报错**，把这个视位的全视场点云交给多视位，
        // 由融合层"先融合后取域"。`points` 留空，下游只看 `all_points`。
        Err(e) if cfg.vision.camera.depth.fuse_before_domain && all_points.len() >= 64 => {
            // 粗识别/像素检出仍要保留：融合后按**新面**把它们重投影成工作点，与取域无关。
            let mask = mask_feature_circles(cfg, robot, &z_smooth, &view, &cap.cached_frames);
            println!(
                "[深度] 取域失败（{e:#}）—— `fuse_before_domain` 已开，改交**全视场点云 {} 点**\
                 给多视位（先融合后取域）",
                all_points.len()
            );
            return Ok(DepthScan {
                points: Vec::new(),
                t_b_p,
                t_b_ci,
                rough: mask.rough,
                pixel_dets: mask.pixel_dets,
                t_ci_p: mask.t_ci_p,
                quality,
                point_sigma_mm: Vec::new(),
                all_points,
                all_sigma_mm,
                domain_touches_edge: true,
                domain_failed: true,
            });
        }
        Err(e) => return Err(e),
    };
    let dom = apply_domain_layers(cfg, &z_mm, &z_smooth, dom, dw, dh);
    // ---- 梯度剔除（方形/带棱边工件的侧面带）：只在「侧面可见 且 域内陡变格不多」时才动手 ----
    let dom = {
        let k_cfg = cfg.vision.camera.depth.grad_cull_k;
        if k_cfg == 0.0 {
            dom
        } else {
            // 侧面可见性 ρ = 相机到面距离·sinθ / 域等效半径。>1 才可能看到垂直侧面。
            let area_mm2 = (dom.best_n as f64) * gs.mm_per_px * gs.mm_per_px;
            let half_mm = (area_mm2 / std::f64::consts::PI).sqrt().max(1.0);
            let rho = gs.dist_mm * gs.sin_tilt / half_mm;
            // 域内陡变格占比 γ：先粗算一遍，决定自动模式要不要开
            let k_eff = if k_cfg < 0.0 {
                if rho > 1.0 {
                    println!(
                        "[深度] 梯度剔除：自动开启（ρ={rho:.2}>1，侧面可见；倾斜 {:.1}°、域等效半径 {half_mm:.0}mm）",
                        gs.tilt_deg
                    );
                    2.0
                } else {
                    println!(
                        "[深度] 梯度剔除：自动跳过（ρ={rho:.2}≤1，倾斜 {:.1}° 时侧面看不到，剔了纯误伤）",
                        gs.tilt_deg
                    );
                    0.0
                }
            } else {
                k_cfg
            };
            if k_eff > 0.0 {
                let (d, _n) = super::domain::cull_steep_band(
                    dom,
                    &h_plane,
                    dw,
                    dh,
                    k_eff,
                    cfg.vision.camera.depth.domain_layer_min_keep,
                );
                d
            } else {
                dom
            }
        }
    };
    // 域是否贴视场边界：P3（先融合后取域）的**自动启用判据**。
    // 贴边 = 工件被视场裁断，单视位取域只剩一条带，必须改用全视场点云融合；
    // 不贴边 = 工件完整在视场内，老行为够用，开 P3 只会把台面带进拟合（实测踩过）。
    let domain_touches_edge = {
        // 判据是**四至是否贴到图像边界**（布尔），不是"边缘像素占比"——
        // 比例会被域面积稀释，单边贴边只占 1%，">8%" 永远打不开（见 `domain_hits_border`）。
        const M: usize = 5;
        let inside: Vec<bool> = dom.label.iter().map(|&l| l == dom.best_label).collect();
        let hit = super::domain::domain_hits_border(&inside, dw, dh, M);
        if hit {
            let bb = super::domain::domain_bbox(&inside, dw, dh);
            println!(
                "[深度] 工作面域四至 x[{}, {}] y[{}, {}] 贴视场边界（{}×{}，{M}px 判据）→ \
                 工件被视场裁断，多视位将改用**先融合后取域**",
                bb.map(|b| b.0).unwrap_or(0),
                bb.map(|b| b.1).unwrap_or(0),
                bb.map(|b| b.2).unwrap_or(0),
                bb.map(|b| b.3).unwrap_or(0),
                dw, dh
            );
        }
        hit
    };
    let mask = mask_feature_circles(
        cfg,
        robot,
        &z_smooth,
        &view,
        &cap.cached_frames,
    );
    let (picks, sampled) = pick_sigma_min_pixels(
        &dom.label,
        dom.best_label,
        &z_mm,
        &mask.muted,
        &below,
        &cap.stats,
        &view,
    );
    let (out, out_sigma, samp_mask) = unproject_picked(
        &picks,
        &z_mm,
        &view,
        &t_b_p,
        cfg.vision.camera.depth.below_base_exclude_mm,
    );
    report_roi_efficiency(
        &out,
        &samp_mask,
        &mask.muted,
        &dom.label,
        dom.best_label,
        dom.best_n,
        sampled,
        dw,
        dh,
        cap.fw,
        cap.fh,
        cap.fdw,
        cap.fdh,
        valid_n,
    );
    ensure!(
        out.len() >= 3,
        "最大连通面抽稀后只剩 {} 个点，拟合不了面：把相机正对工件、避开反光/超量程区再试",
        out.len()
    );
    // `quality` 与全视场点云已在取域之前算好（取域失败时 P3 要用，见上面的注释）
    // `unproject_picked` 已直接产出 `p` 系点云（识别链的唯一坐标系）
    Ok(DepthScan {
        points: out,
        t_b_p,
        t_b_ci,
        rough: mask.rough,
        pixel_dets: mask.pixel_dets,
        t_ci_p: mask.t_ci_p,
        quality,
        point_sigma_mm: out_sigma,
        all_points,
        all_sigma_mm,
        domain_touches_edge,
        domain_failed: false,
    })
}

/// 阶段 1：取帧 + 段内鲁棒均值（**流式**：一段取完就压成一张图）。
///
/// 白色板面的单帧深度噪声大（深度图上可见云状纹理）。降噪分两级，都在时域：
/// **段内鲁棒均值**剔飞点（MAD 剔离群后再平均），**段间平均**压随机噪声（√n）。
/// 帧数与分段数取 `vision.camera.depth.temporal_segments / frames_per_segment`。
fn capture_depth_segments<F, R>(
    cfg: &crate::config::AppConfig,
    t_b_ci: crate::vision::Iso,
    intr: &crate::config::CameraIntrinsics,
    grab: &mut F,
    release: R,
) -> Result<CapturedFrames>
where
    F: FnMut() -> Option<crate::vision::Frame>,
    R: FnOnce(),
{
    // ---- 取帧 + 段内鲁棒均值（**流式**：一段取完就压成一张图）----
    //
    // **流式**：不在内存里攒 n×m 帧，而是一段 m 帧取完就地做逐像素鲁棒均值，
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
    // 配置写错（比如 100×100）按 `MAX_TOTAL_FRAMES` 上限截断，段数一起截，保证每段至少 1 帧。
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
    // 缓存前 `CACHE_N` 帧（整帧：gray + depth），供同批次的粗识别用；
    // 超过它的帧只服务降噪，不缓存（流式）。`CACHE_N` 不是降噪帧数——降噪帧数由
    // `temporal_segments × frames_per_segment` 决定（默认 3×10 = 30 帧）。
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
    // 每段的逐像素时域统计（鲁棒均值 / 尺度 / 有效帧 / 飞点帧）
    let mut stats: Vec<SegmentStats> = Vec::with_capacity(n_seg);
    let mut got_total = 0usize;
    let mut trace_raw_written = false;
    // 帧级质量统计（逐帧有效点数/均值/标准差），写入 DepthQuality 供帧级反馈使用
    let mut frame_valid_px: Vec<u32> = Vec::with_capacity(CACHE_N);
    let mut frame_mean_z: Vec<f32> = Vec::with_capacity(CACHE_N);
    let mut frame_std_z: Vec<f32> = Vec::with_capacity(CACHE_N);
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
            if !trace_raw_written {
                trace_raw_written = true;
                let d_f: Vec<f64> = d.iter().map(|&v| v as f64).collect();
    crate::trace::stage_raw_u16("step_01_raw", &d_f, fdw, fdh, true);
                // 01 原始帧的 3D 点云（原始深度 0.1mm → mm，4 px 网格反投影）
                {
                    let d_mm: Vec<f64> = d_f.iter().map(|&v| v * 0.1).collect();
                    let (fw0, fh0) = if f.w == 0 || f.h == 0 { (fdw as u32, fdh as u32) } else { (f.w, f.h) };
                    let raw_view = ViewMeta {
                        dw: fdw,
                        dh: fdh,
                        fw: fw0,
                        fh: fh0,
                        t_b_ci: &t_b_ci,
                        intr,
                    };
                    trace_cloud_from_depth("step_01_raw", &d_mm, &raw_view);
                }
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
            let mapped: Vec<f64> = raw
                .iter()
                .map(|&r| {
                    let z = r as f64 * crate::vision::frame::DEPTH_UNIT_MM;
                    if (100.0..=3000.0).contains(&z) { z } else { 0.0 }
                })
                .collect();
            {
                let mut n = 0u32;
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                for &z in &mapped {
                    if z > 0.0 {
                        n += 1;
                        s += z;
                        s2 += z * z;
                    }
                }
                let mean = if n > 0 { s / n as f64 } else { 0.0 };
                let var = if n > 1 { (s2 / n as f64 - mean * mean).max(0.0) } else { 0.0 };
                frame_valid_px.push(n);
                frame_mean_z.push(mean as f32);
                frame_std_z.push(var.sqrt() as f32);
            }
            frames.push(mapped);
        }
        got_total += frames.len();
        // 首帧还没取到（相机没起来）时连尺寸都没有，这一段直接跳过；正常情况第一段就能锁尺寸
        if dw == 0 || dh == 0 {
            continue;
        }
        // 段内逐像素**鲁棒均值**（MAD 剔除离群后再平均）。**过半判据用计划帧数 `m_seg`**
        // （不是实际取到的帧数）：丢帧时这一段的可信度就该先掉下来，而不是"只取到两帧也照样算"。
        let seg = segment_robust_stats(&frames, m_seg, mad_k, dw, dh);
        crate::trace::stage_raw_u16("step_02_seg", &seg.map, dw, dh, true);
        stats.push(seg);
        // `frames` 在这里离开作用域 —— 本段 m 帧原始深度立刻释放，不累积到整条链路
    }
    // 帧取齐、段内鲁棒均值压完 → 立刻把相机源还回去（后面全是纯计算，不占相机；
    // 预览线程与 `run_detect` 都不会被这段计算挡住）。离线调用传的是空闭包。
    release();
    // 彩色/深度分辨率只用于下面那行统计打印；`dw`/`dh` 是首帧锁定后的 usize 版本。
    let (fw, fh, fdw, fdh) =
        meta.context("相机的深度流没有出帧：检查 `vision.camera.depth` 是否启用、相机是否被占用")?;
    // 兜底：没有彩色分辨率（w/h 为 0，如只有深度的源）时按深度分辨率等比例，避免
    // `u = bx * fw / dw` 恒等 0 → 所有点沿同一条射线退化成一条直线
    let (fw, fh) = if fw == 0 || fh == 0 { (fdw, fdh) } else { (fw, fh) };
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
         实取 {got_total} 帧、{}/{} 段可用）—— 段内 MAD 定尺度(k={mad_k:.1}) → Huber 加权平均 → 段间平均 → 3×3 空间中值",
        stats.len(),
        n_seg
    );
    Ok(CapturedFrames {
        dw,
        dh,
        fw,
        fh,
        fdw,
        fdh,
        n_seg,
        stats,
        cached_frames,
        frame_valid_px,
        frame_mean_z_mm: frame_mean_z,
        frame_std_z_mm: frame_std_z,
    })
}

/// 阶段 1 的一半：**段内**逐像素时域统计（中位/MAD 定尺度 → Huber IRLS 位置估计）。
///
/// 过半判据用**计划帧数** `m_seg` 而不是实际取到的帧数：丢帧时这一段的可信度就该先掉下来，
/// 而不是"只取到两帧也照样算"。`map` 为 0 表示该像素本段无效。
fn segment_robust_stats(
    frames: &[Vec<f64>],
    m_seg: usize,
    mad_k: f64,
    dw: usize,
    dh: usize,
) -> SegmentStats {
    let mut seg = SegmentStats {
        map: vec![0.0f64; dw * dh],
        sigma: vec![0.0f32; dw * dh],
        valid: vec![0u16; dw * dh],
        fly: vec![0u16; dw * dh],
    };
    let mut buf: Vec<f64> = Vec::with_capacity(frames.len());
    for idx in 0..dw * dh {
        buf.clear();
        for f in frames {
            let v = f[idx];
            if v > 0.0 {
                buf.push(v);
            }
        }
        seg.valid[idx] = buf.len() as u16;
        if buf.len() * 2 >= m_seg {
            // 生产中位/MAD 定尺度 → Huber IRLS 位置估计；同时输出内点尺度、内点数、飞点数
            let est = super::stat::robust_estimate(&mut buf, mad_k, crate::vision::frame::DEPTH_UNIT_MM, true);
            seg.map[idx] = est.mean;
            seg.sigma[idx] = est.sigma as f32;
            seg.fly[idx] = est.n_fly as u16;
        }
    }
    seg
}

/// 阶段 2：段间逐像素平均 → 基础深度图（`0` = 无效 / 超量程）。
fn temporal_average(
    stats: &[SegmentStats],
    n_seg: usize,
    dw: usize,
    dh: usize,
) -> Result<(Vec<f64>, usize)> {
    // ---- 1.4) 段间逐像素平均 → 基础深度图（`0` = 无效 / 超量程）----
    //
    // 段内鲁棒均值只留下"每段一个代表值"，随机噪声已经在段内压过 √m；把 n 段代表值平均
    // 再压 √n。**顺序不能倒**：平均不是鲁棒估计，先平均会被单个飞点把整段拉偏。
    // 段间同样过半数：`n=3` 至少 2 段有效；`n=1` 退化成"这一帧有值就用"（老行为）。
    let mut z_mm = vec![0.0f64; dw * dh];
    let mut valid_n = 0usize;
    let mut buf: Vec<f64> = Vec::with_capacity(stats.len());
    for idx in 0..dw * dh {
        buf.clear();
        for st in stats {
            let v = st.map[idx];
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
    crate::trace::stage_raw_u16("step_03_avg", &z_mm, dw, dh, true);
    Ok((z_mm, valid_n))
}

/// 单位位姿的 7 元写法（`x,y,z,qx,qy,qz,qw`）：点云已在 `p` 系时，拟合链用它在 `p` 系里建参数域，
/// `Surface.t_b_p` 由调用方覆写成真实基准面位姿。
pub const IDENTITY_POSE7: [f64; 7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// 阶段 4：把平滑深度图转到基准面——`h` = 到基准面的有符号高度（mm，0 = 无深度）。
///
/// 返回 `(h_plane, below)`：`h_plane` 是高度场（基准面下 >10mm 的像素已置 0，供台阶墙/域识别用）；
/// `below[i] == true` 表示该像素原始高度 `h < −5mm`（地面、远处背景、负向飞点），
/// 下游**点云反投影**用它把这批像素排除（[`pick_sigma_min_pixels`]），否则 `z_mm` 仍有效，
/// 会以 b 系 z≈−16mm 的形态混进融合点云。
fn plane_height_field(
    z_smooth: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
    below_mm: f64,
) -> (Vec<f64>, Vec<bool>) {

    // ---- 2) 转到基准面：`h` = 到基准面的有符号高度 ----
    //
    // 分带与选域一律在 `h` 上做，不在相机深度上做：斜视时深度图里那条线性倾斜被基准面
    // 吸收掉，判据的单位也变成物理毫米（与视距、分辨率无关）。反投影仍用原始相机深度。
    let mut h_plane = height_above_plane(z_smooth, m, t_b_p);
    // **工件不可能低于基准面**：h < −5mm 的点（地面、远处背景、负向飞点）先当无效，
    // 不进入后面的台阶/域识别。它们会把自适应跳变量里的 P2 拉到几百毫米外，
    // `0.4×跨度` 直接撞配置上限，自适应等于失效（实测 h P2=−679mm → jump 永远是 15mm）。
    // 留 10mm 余量给基准面噪声与工件负向起伏；置 0 即"无深度"，`adaptive_jump_traced`
    // 与 `depth_step_wall` 都会跳过它。
    let mut below = vec![false; m.dw * m.dh];
    let mut below_n = 0usize;
    for (i, v) in h_plane.iter_mut().enumerate() {
        if *v < below_mm {
            *v = 0.0;
            below[i] = true;
            below_n += 1;
        }
    }
    if below_n > 0 {
        println!(
            "[深度] 剔除低于基准面 {below_mm:.0}mm 的点：{below_n} 个（占全帧 {:.1}%，置为无深度、不参与域识别）",
            100.0 * below_n as f64 / (m.dw * m.dh).max(1) as f64
        );
    }
    {
        let mut hv: Vec<f64> = h_plane.iter().copied().filter(|&v| v != 0.0).collect();
        if !hv.is_empty() {
            hv.sort_by(cmp_f64);
            println!(
                "[深度] 基准面高度（已剔 h<{below_mm:.0}mm）：有效 {n} 点，h {lo:.1}~{hi:.1}mm（P2 {p2:.1} / P50 {p50:.1} / P98 {p98:.1}）",
                n = hv.len(),
                lo = hv[0],
                hi = hv[hv.len() - 1],
                p2 = hv[((hv.len() - 1) as f64 * 0.02) as usize],
                p50 = hv[hv.len() / 2],
                p98 = hv[((hv.len() - 1) as f64 * 0.98) as usize],
            );
        }
    }

    crate::trace::stage_raw_u16("step_06_height", &h_plane, m.dw, m.dh, true);
    (h_plane, below)
}

/// 阶段 4 的收尾：02–06 每步的 3D 点云埋点（同 4 px 网格反投影到 `b` 系米；
/// 06 高度图不是深度值，沿用 `z_smooth` 反投影）。
fn trace_depth_stages(
    stats: &[SegmentStats],
    z_mm: &[f64],
    z_median: &[f64],
    z_smooth: &[f64],
    m: &ViewMeta,
) {
    // 02–06 每步的 3D 点云（同 4 px 网格反投影到 b 系米；06 高度图不是深度值，沿用 z_smooth 反投影）
    if let Some(last) = stats.last() {
        trace_cloud_from_depth("step_02_seg", &last.map, m);
    }
    trace_cloud_from_depth("step_03_avg", z_mm, m);
    trace_cloud_from_depth("step_04_median", z_median, m);
    trace_cloud_from_depth("step_05_bilateral", z_smooth, m);
    trace_cloud_from_depth("step_06_height", z_smooth, m);
}

/// 阶段 7：用**同一批帧**的粗识别结果做像素域掩膜，把螺钉头/凸台整圈挖掉。
fn mask_feature_circles(
    cfg: &crate::config::AppConfig,
    robot: Option<&std::sync::Arc<std::sync::Mutex<libjaka::JakaA5>>>,
    z_smooth: &[f64],
    m: &ViewMeta,
    cached_frames: &[crate::vision::Frame],
) -> FeatureMask {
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
    let mut muted = vec![false; m.dw * m.dh];
    // ---- 2.6) 用**同一批帧**的粗识别结果挖洞 ----
    //
    // 全局只有这一次取帧：灰度帧已经缓存下来，这里交给 `3.3` 的识别流程
    // （多帧 + 板区排除 + 帧数/尺寸筛查）拿圆，再按圆挖深度像素。
    //
    // 掩膜排在**域选择之后**：`muted` 只在反投影阶段生效，不参与墙与连通域，所以域选择
    // 不依赖它；放这里是为了域不合格时能更早退出，不必先等这 6 秒的检测跑完。
    let mut rough = Vec::new();
    // 像素域检出：与 `rough` 同源，但**不过面**。多视位融合后按新面重投影用它，
    // 单视位仍用 `rough`（旧面 → 新面重投一次即可）。
    let mut pixel_dets = Vec::new();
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
            Some(cached_frames),
            // 位姿与深度点云同一个（取帧时刻），不再让 `run_detect` 另读一次：
            // 降噪/落 trace/扫描要几十~几百毫秒，臂在动时两次读会错位。
            Some(*m.t_b_ci),
        ) {
            Ok((obs, pose, pix)) => {
                rough = obs;
                t_ci_p = pose;
                pixel_dets = pix;
            }
            Err(e) => println!("[面] 粗识别失败（{e:#}）：本批不做掩膜，按裸点云建面"),
        }
    }
    // 尺度兜底：个别检出没有可信的物方半径时，用本帧有效深度的**中位数**反推 px/mm。
    // 固定常数（2.5）只在视距约 225mm 时接近；换视距后掩膜半径会整体偏大/偏小。
    let z_ref_mm = {
        let mut vals: Vec<f64> = z_smooth.iter().filter(|&&v| v > 0.0).copied().collect();
        vals.sort_by(cmp_f64);
        if vals.is_empty() { 0.0 } else { vals[vals.len() / 2] }
    };
    // 掩膜用**像素域检出**，不用投影后的 `rough`：`rough` 是按旧面投出来的，
    // 面过期时整片落在域外被丢弃（现场日志"丢弃 197 个"），挖洞就一起失效了。
    // 挖洞只关心"这一帧图像上哪里有螺钉/孔"，与面无关。
    let circles: Vec<(f64, f64, f64)> = pixel_dets
        .iter()
        .map(|o| {
            let r_px = o.radius_px.unwrap_or(0.0);
            let px_per_mm = if z_ref_mm > 0.0 { m.intr.fx / z_ref_mm } else { 2.5 };
            let r_min = cfg.vision.screw.mask_min_radius_mm * px_per_mm;
            let dilate = cfg.vision.screw.mask_dilate_mm * px_per_mm;
            (o.u_px, o.v_px, r_px.max(r_min) * 1.5 + dilate)
        })
        .collect();
    if !cfg.vision.screw.mask_enable && !circles.is_empty() {
        println!(
            "[深度] 掩膜已关闭（`vision.screw.mask_enable=false`）：{} 个检出不做挖洞，按裸点云建面",
            circles.len()
        );
    }
    if cfg.vision.screw.mask_enable && !circles.is_empty() {
        let sx = m.dw as f64 / m.fw.max(1) as f64;
        let sy = m.dh as f64 / m.fh.max(1) as f64;
        for &(cu_c, cv_c, r_c) in &circles {
            let cu = cu_c * sx;
            let cv = cv_c * sy;
            let rx = (r_c * sx).max(1.0);
            let ry = (r_c * sy).max(1.0);
            let x0 = ((cu - rx).floor().max(0.0)) as usize;
            let x1 = ((cu + rx).ceil() as i64).clamp(0, m.dw as i64 - 1) as usize;
            let y0 = ((cv - ry).floor().max(0.0)) as usize;
            let y1 = ((cv + ry).ceil() as i64).clamp(0, m.dh as i64 - 1) as usize;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let nx = (x as f64 - cu) / rx;
                    let ny = (y as f64 - cv) / ry;
                    if nx * nx + ny * ny <= 1.0 && z_smooth[y * m.dw + x] > 0.0 && !muted[y * m.dw + x] {
                        muted[y * m.dw + x] = true;
                        masked_px += 1;
                    }
                }
            }
        }
        println!(
            "[深度] 掩膜挖洞：{} 个检出（多帧同一特征会重复计入，重复挖是幂等的），\
             累计挖掉 {masked_px} 个深度像素",
            circles.len()
        );
    }
    FeatureMask { muted, rough, pixel_dets, t_ci_p }
}

/// 阶段 8：4×4 块内按 σ̂ 最小选一个代表像素（覆盖优先，质量择优）。
///
/// 返回 `(选中的像素下标, 采样块数)`；`sampled` 是**块数**（每个 4×4 块都计一个，
/// 无论块内有没有合格像素），用于报告"抽稀 N → 反投影 M"。
fn pick_sigma_min_pixels(
    label: &[u32],
    best_label: u32,
    z_mm: &[f64],
    muted: &[bool],
    below_base: &[bool],
    stats: &[SegmentStats],
    m: &ViewMeta,
) -> (Vec<(usize, f32)>, usize) {
    // ---- 3) 只反投影外轮廓内的真实深度点（保覆盖的质量优先抽稀）----
    // 4×4 块覆盖不变（640×400 上最多约 1.6 万个采样块），但块内不再固定取左上角：
    // 在该块属于最大连通域、有真实深度且未被掩膜的像素里，取时域尺度 σ̂ 最小的那个点。
    // 块内 σ̂ 计算与该块实际使用的段内内点方差/段间离散度一致。
    let pix_sigma = |idx: usize| -> f32 {
        let mut n_ok = 0usize;
        let mut within = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut sum_m2 = 0.0f64;
        for st in stats {
            let v = st.map[idx];
            if v > 0.0 {
                n_ok += 1;
                within += (st.sigma[idx] as f64) * (st.sigma[idx] as f64);
                sum_m += v;
                sum_m2 += v * v;
            }
        }
        if n_ok == 0 {
            return f32::INFINITY;
        }
        let mean_m = sum_m / n_ok as f64;
        let between = (sum_m2 / n_ok as f64 - mean_m * mean_m).max(0.0);
        (within / n_ok as f64 + between).sqrt() as f32
    };
    const STEP: usize = 4;
    let mut picks: Vec<(usize, f32)> = Vec::new();
    let mut sampled = 0usize;
    for dv in (0..m.dh).step_by(STEP) {
        for du in (0..m.dw).step_by(STEP) {
            sampled += 1;
            // 块内选 σ̂ 最小的有效像素；覆盖与采样块数不变
            let mut best: Option<(usize, usize, f32)> = None;
            for yy in dv..(dv + STEP).min(m.dh) {
                for xx in du..(du + STEP).min(m.dw) {
                    let idx = yy * m.dw + xx;
                    // 只取真实深度点：孔洞填充进来的像素（无深度）、被掩膜挖掉的点、
                    // 以及基准面下 >10mm 的点（`below_base`，h 已被置 0 但 z_mm 仍有效）都不反投影
                    if label[idx] != best_label || z_mm[idx] <= 0.0 || muted[idx] || below_base[idx] {
                        continue;
                    }
                    let sig = pix_sigma(idx);
                    if best.map_or(true, |b| sig < b.2) {
                        best = Some((xx, yy, sig));
                    }

                }
            }
            let Some((bx, by, sig)) = best else { continue };
            picks.push((by * m.dw + bx, sig));
        }
    }
    (picks, sampled)
}

/// 阶段 9：把选中的工作像素反投影到 `p` 系（基准面系，米），顺带产出抽样掩膜与逐点 σ̂。
/// **全视场点云**：不做域过滤，把所有有效深度像素反投影到 `p` 系（米）。
///
/// 与 [`unproject_picked`] 的唯一区别是"不按域选点"：后者只投 `picks`（域内抽稀点），
/// 前者投整幅图。两者共用同一套 b→p 换算与"基准面下 >N mm 剔除"的第二层判据，
/// 保证融合时两套点云的坐标口径一致——否则同一格会因换算差而被判成两个面。
fn unproject_all(
    z_mm: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
    below_mm: f64,
    sigma_mm: &[f32],
) -> (Vec<na::Vector3<f64>>, Vec<f32>) {
    let b_to_p_m = match crate::public::geom::pose7_to_iso(t_b_p) {
        Ok(iso) => {
            let mut x = iso.inverse();
            x.translation.vector *= 0.001;
            x
        }
        Err(_) => na::Isometry3::identity(),
    };
    let n = (m.dw * m.dh).min(z_mm.len());
    let mut out = Vec::with_capacity(n / 2);
    let mut sig = Vec::with_capacity(n / 2);
    for idx in 0..n {
        let z = z_mm[idx];
        if !(z > 0.0) {
            continue;
        }
        let (bx, by) = (idx % m.dw, idx / m.dw);
        let u = bx as f64 * m.fw as f64 / m.dw as f64;
        let v = by as f64 * m.fh as f64 / m.dh as f64;
        let p_cam_mm = crate::vision::pnp::unproject(u, v, z, m.intr);
        let p_b_mm = m.t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords;
        let p_p_m = b_to_p_m.transform_point(&na::Point3::from(p_b_mm * 0.001)).coords;
        if p_p_m.z * 1000.0 < below_mm {
            continue;
        }
        out.push(p_p_m);
        sig.push(*sigma_mm.get(idx).unwrap_or(&1.0));
    }
    (out, sig)
}

fn unproject_picked(
    picks: &[(usize, f32)],
    z_mm: &[f64],
    m: &ViewMeta,
    t_b_p: &[f64; 7],
    below_mm: f64,
) -> (Vec<na::Vector3<f64>>, Vec<f32>, Vec<bool>) {
    let mut out: Vec<na::Vector3<f64>> = Vec::with_capacity(picks.len());
    let mut out_sigma: Vec<f32> = Vec::with_capacity(picks.len());
    let mut samp_mask = vec![false; m.dw * m.dh];
    // `b` 系 → `p` 系（米）：反投影直接落到基准面系，`p` 系 z 就是到基准面的有符号高度 `h`，
    // 省掉"先算 b 系点、再点乘平面法向判 h"的二次换算。
    let b_to_p_m = match crate::public::geom::pose7_to_iso(t_b_p) {
        Ok(iso) => {
            let mut m = iso.inverse();
            m.translation.vector *= 0.001;
            m
        }
        Err(_) => na::Isometry3::identity(),
    };
    for &(idx, sig) in picks {
        let (bx, by) = (idx % m.dw, idx / m.dw);
        // 工作像素 → 彩色像素：`dw`/`dh` 是**工作**分辨率，`fw`/`fh` 是彩色。
        // 两者相等（无复制、深度=彩色）时系数为 1；归一化后为 2，仍落在彩色坐标系上，
        // 所以下面的 `unproject` 用彩色内参是对的，不需要缩放 `intr`。
        let u = bx as f64 * m.fw as f64 / m.dw as f64;
        let v = by as f64 * m.fh as f64 / m.dh as f64;
        let p_cam_mm = crate::vision::pnp::unproject(u, v, z_mm[idx], m.intr);
        let p_b_mm = m.t_b_ci.transform_point(&na::Point3::from(p_cam_mm)).coords;
        let p_p_m = b_to_p_m.transform_point(&na::Point3::from(p_b_mm * 0.001)).coords;
        // 两层判据的第二层：点云自身的 `z_mm` 反投影后仍在基准面下 >10mm 的不进点云
        if p_p_m.z * 1000.0 < below_mm {
            continue;
        }
        out.push(p_p_m);
        samp_mask[by * m.dw + bx] = true;
        out_sigma.push(sig);
    }
    (out, out_sigma, samp_mask)
}

/// 阶段 9 的报告：抽稀点云/掩膜落盘 + ROI（最大连通域外接矩形）内有效率。
///
/// 整帧有效率会被大面积的台面/背景稀释：视野里工件只占 1/4 时，"全帧 39%" 并不代表
/// 工作面质量，所以按外接矩形算相对有效率，孔洞/反光/超量程造成的缺失都会如实反映出来。
#[allow(clippy::too_many_arguments)]
fn report_roi_efficiency(
    out: &[na::Vector3<f64>],
    samp_mask: &[bool],
    muted: &[bool],
    label: &[u32],
    best_label: u32,
    best_n: usize,
    sampled: usize,
    dw: usize,
    dh: usize,
    fw: u32,
    fh: u32,
    fdw: u32,
    fdh: u32,
    valid_n: usize,
) {
    // ---- 4) 有效率在**工作面 ROI 内**算（不是整帧）----
    {
        let pts3: Vec<[f64; 3]> = out.iter().map(|p| [p.x, p.y, p.z]).collect();
        crate::trace::stage_cloud("step_10_cloud", &pts3);
        // step_12（送进拟合的同一份抽稀点云）也落点云，便于单独查看该阶段
        crate::trace::stage_cloud("step_12_thin", &pts3);
        // 抽稀实际选中的像素位置（诊断：它是否铺满 2D 域）
        crate::trace::stage_mask_raw("step_10_sampled", samp_mask, dw, dh);
        crate::trace::stage_mask_raw("step_11_muted", muted, dw, dh);
        crate::trace::stage_json(
            "step_10_sampled",
            serde_json::json!({"n_sampled_pixels": samp_mask.iter().filter(|&&b| b).count(), "width": dw, "height": dh, "note": "抽稀实际选中的像素（0/1 u8 见同名 .u8）"}),
        );
        crate::trace::stage_json(
            "step_11_muted",
            serde_json::json!({"n_muted": muted.iter().filter(|&&b| b).count(), "width": dw, "height": dh, "note": "粗识别挖洞掩膜（0/1 u8 见同名 .u8）"}),
        );
        crate::trace::stage_json(
            "step_12_thin",
            serde_json::json!({
                "n_points": out.len(),
                "sampled": sampled,
                "note": "4x4 块质量优先抽稀后的点云（与 step_10 同一份）",
            }),
        );
    }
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
}

/// 几何信号：由**高度场 + 相机位姿 + 内参**算出的与尺度无关的量。
///
/// 全部只用深度/位姿算、不用真值——这是「自适应」能上产线的底线。
/// 三个用途：① 域收缩的几何项（`h·tanθ`）；② 侧面可见性 `ρ`；③ 诊断打印。
struct GeomSignals {
    /// 工件高度跨度（高度场 P2~P98，mm）
    h_est: f64,
    /// 光轴相对基准面法向的倾斜角（度）
    tilt_deg: f64,
    /// `sin(倾斜角)`
    sin_tilt: f64,
    /// 相机到基准面距离（mm）
    dist_mm: f64,
    /// 基准面处 1 像素对应的毫米数
    mm_per_px: f64,
    /// 域收缩的几何项（像素，来自 `h·tanθ`；0 = 不用）
    shrink_px: usize,
}


/// 计算 [`GeomSignals`]。
///
/// **倾斜角必须从光轴取，不能用相机平移量**：`tilt=0` 的多站是"光轴仍垂直、只平移"，
/// 那种布置看不到侧面，用位移量会把可见性判成 `>1`（实测踩过）。
fn geom_signals(
    h_plane: &[f64],
    t_b_ci: &crate::vision::Iso,
    t_b_p: &[f64; 7],
    intr: &crate::config::CameraIntrinsics,
    _dw: usize,
    _dh: usize,
) -> GeomSignals {
    let mut out = GeomSignals {
        h_est: 1.0,
        tilt_deg: 0.0,
        sin_tilt: 0.0,
        dist_mm: 300.0,
        mm_per_px: 0.5,
        shrink_px: 0,
    };
    // ① 工件高度跨度 P2~P98（R36-04 实测 40mm 方块与 15mm 薄板都估对；
    //    有孔/槽时会低估，所以下面还有上限夹持）
    let mut hs: Vec<f64> = h_plane
        .iter()
        .copied()
        .filter(|v| v.is_finite() && v.abs() < 1e5)
        .collect();
    if hs.len() >= 100 {
        hs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = |p: f64| hs[((hs.len() - 1) as f64 * p).round() as usize];
        out.h_est = (q(0.98) - q(0.02)).max(1.0);
    }
    // ② 光轴 vs 基准面法向
    let axis_b = t_b_ci.rotation * na::Vector3::z();
    if let Ok(p_iso) = crate::public::geom::pose7_to_iso(t_b_p) {
        let n_p = p_iso.rotation * na::Vector3::z();
        let cos_t = axis_b.dot(&n_p).abs().clamp(0.0, 1.0);
        out.sin_tilt = (1.0 - cos_t * cos_t).sqrt();
        out.tilt_deg = out.sin_tilt.asin().to_degrees();
        // 相机到基准面距离：|(c − p0)·n|
        let c = t_b_ci.translation.vector;
        let p0 = p_iso.translation.vector;
        out.dist_mm = ((c - p0).dot(&n_p)).abs().max(50.0);
    }
    out.mm_per_px = out.dist_mm / intr.fx.max(1.0);
    // ③ 域收缩几何项 = h·tanθ。斜视时工件在**远侧**挡住一片台面，带宽就是这个值；
    //    固定比例（200mm 边 × 2% = 4mm）在 40mm 方块 30° 时只够覆盖 23mm 的 1/6。
    //    上界交给 `ray_scan_domain` 按 bbox 1/3 夹（防把工件切光）。
    let cos_t = (1.0 - out.sin_tilt * out.sin_tilt).max(1e-6).sqrt();
    if out.sin_tilt > 1e-3 && out.mm_per_px > 1e-6 {
        let mm = out.h_est * out.sin_tilt / cos_t;
        let px = (mm / out.mm_per_px).round() as usize;
        out.shrink_px = px.min(200);
        println!(
            "[深度] 域收缩几何项：h_est {:.1}mm × tan{:.1}° = {:.1}mm → {}px\
             （mm/px {:.3}、相机到面 {:.0}mm）",
            out.h_est, out.tilt_deg, mm, out.shrink_px, out.mm_per_px, out.dist_mm
        );
    }
    out
}

/// 阶段 10：逐像素质量图（有效帧数 / 被拒帧数 / 飞点比例 / 合成尺度 σ̂ / 滤波后深度）。
fn build_depth_quality(
    cap: &CapturedFrames,
    z_mm: &[f64],
    z_smooth: &[f64],
    dw: usize,
    dh: usize,
) -> DepthQuality {
    let stats = &cap.stats;
    let frame_valid_px = cap.frame_valid_px.clone();
    let frame_mean_z = cap.frame_mean_z_mm.clone();
    let frame_std_z = cap.frame_std_z_mm.clone();
    // ---- 5) 逐像素质量图：飞点比例 / 合成尺度 σ̂ / 滤波后深度 ----
    let npix = dw * dh;
    let mut q_sigma = vec![0.0f32; npix];
    let mut q_fly = vec![0.0f32; npix];
    let mut q_temporal = vec![0.0f32; npix];
    for idx in 0..npix {
        let mut n_valid = 0usize;
        let mut n_fly = 0usize;
        let mut n_seg_ok = 0usize;
        let mut within = 0.0f64;
        let mut sum_m = 0.0f64;
        let mut sum_m2 = 0.0f64;
        for st in stats {
            n_valid += st.valid[idx] as usize;
            n_fly += st.fly[idx] as usize;
            let m = st.map[idx];
            if m > 0.0 {
                n_seg_ok += 1;
                within += (st.sigma[idx] as f64) * (st.sigma[idx] as f64);
                sum_m += m;
                sum_m2 += m * m;
            }
        }
        if n_seg_ok == 0 {
            continue;
        }
        let mean_m = sum_m / n_seg_ok as f64;
        let between = (sum_m2 / n_seg_ok as f64 - mean_m * mean_m).max(0.0);
        q_sigma[idx] = (within / n_seg_ok as f64 + between).sqrt() as f32;
        q_fly[idx] = if n_valid > 0 { n_fly as f32 / n_valid as f32 } else { 0.0 };
        q_temporal[idx] = z_mm[idx] as f32;
    }
    DepthQuality {
        width: dw,
        height: dh,
        sigma_mm: q_sigma,
        flyer_frac: q_fly,
        z_temporal_mm: q_temporal,
        z_filtered_mm: z_smooth.iter().map(|&v| v as f32).collect(),
        frame_valid_px,
        frame_mean_z_mm: frame_mean_z,
        frame_std_z_mm: frame_std_z,
    }
}

/// 现场入口：读机械臂当前位姿 → 打开相机 → 交给 [`depth_cloud_from_frames`]。
///
/// 这里只做三件事（其余全在纯函数里）：①读 `T_b_f` 并与手眼乘出 `T_b_ci`；
/// ②按需打开相机源、取完即还（预览线程还要用）；③把 `grab` 闭包与机器人句柄传下去。
/// 行为与拆分前逐位一致：取帧顺序、丢帧处理、位姿读取时机都没变。
pub(crate) fn depth_cloud_from_camera(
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
    let mut solver = crate::public::utils::FkSolver::new()?;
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
