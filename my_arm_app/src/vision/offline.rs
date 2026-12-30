//! 离线深度数据源：读 `mv_raw_*` / `mv_sim_*` 目录，喂给现有的 `depth_cloud_from_frames`。
//!
//! 两个入口：[`run`] 跑**全部视位并融合**（多视位流程），[`run_single`] 只取**一个视位**
//! （等价于在线「单视位识别」，走 σ̂ 加权拟合）。两者都只打印统计并落 trace，
//! **不写 `process_targets.json`**——离线数据用于复算与对照。
//!
//! 目录格式（`_analysis/R33_analyze_20261217_04/mv_raw_indoor_daylight_20261217_200803/`）：
//! - `meta.json`：`t_b_p_pose7_mm` + `views[]`（`dir`/`depth_w`/`depth_h`/`label`/
//!   `actual_joint_rad`/`t_b_ci_pose7_mm`/`t_b_f_pose7_mm`）；
//! - 每个视位一个目录：`frame_NNN.bin` = uint16 LE 裸深度（单位 0.1mm，与 `DEPTH_UNIT_MM` 一致）。
//!
//! 位姿直接用 meta 里的 `t_b_ci_pose7_mm`（采集时实测，来自对应日志的球面位姿表），
//! 不再读机械臂、不用 `auto_calib` 的旧表/新表。
//!
//! 灰度图按**分目录布局**读取：深度批次 `.../<深度目录>/<批次>/` 同名的灰度批次在
//! 兄弟目录 `.../<灰度目录>/<批次>/`（如 `仿真深度图像/` ↔ `仿真灰度图像/`、
//! `实机深度图像/` ↔ `实机灰度图像/`），每个视位目录下按 `frame_NNN_gray.bmp`
//! 匹配。**不再兼容**灰度图与深度帧混放在深度视位目录里的旧布局；找不到就是没有灰度。

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::config::AppConfig;
use crate::vision::Frame;
use crate::vision::surface_scan::{DepthScan, depth_cloud_from_frames};

pub struct OfflineDataset {
    pub t_b_p: [f64; 7],
    pub views: Vec<OfflineView>,
}

pub struct OfflineView {
    pub label: String,
    pub dir: PathBuf,
    pub depth_w: u32,
    pub depth_h: u32,
    pub t_b_ci: [f64; 7],
    pub frames: Vec<PathBuf>,
    /// 与 `frames` 一一对应的灰度图（`frame_NNN_gray.bmp`）；缺失的帧为 `None`
    pub gray_files: Vec<Option<PathBuf>>,
    pub idx: usize,
}

impl OfflineView {
    /// 取下一帧（循环，越界回卷）：读 `frame_NNN.bin` → `Frame.depth`（u16，0.1mm）。
    pub fn grab(&mut self) -> Option<Frame> {
        if self.frames.is_empty() {
            return None;
        }
        let gi = self.idx % self.frames.len();
        let p = &self.frames[gi];
        self.idx += 1;
        let bytes = std::fs::read(p).ok()?;
        let depth: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        // 分目录布局下有 `frame_NNN_gray.bmp` 就一起读进 `Frame.gray`（8 位灰度，
        // 尺寸以图为准），供检测/PnP 使用；没有对应灰度图的帧保持空灰度。
        let mut w = self.depth_w;
        let mut h = self.depth_h;
        let mut gray = Vec::new();
        if let Some(Some(gp)) = self.gray_files.get(gi) {
            if let Ok(im) = image::open(gp) {
                let l = im.to_luma8();
                let (gw, gh) = l.dimensions();
                w = gw;
                h = gh;
                gray = l.into_raw();
            }
        }
        Some(Frame {
            seq: self.idx as u64,
            t_host: std::time::Instant::now(),
            gray,
            // 彩色/深度同分辨率（1280×800）：fw=fh=0 会让 `u=bx*fw/dw` 恒为 0，
            // 全部点沿同一条相机射线 → 点云退化成一条直线（融合边缘失控的根因）
            w,
            h,
            depth: Some(depth),
            depth_w: self.depth_w,
            depth_h: self.depth_h,
            color: None,
        })
    }
}

fn arr7(v: &serde_json::Value) -> Result<[f64; 7]> {
    let a = v.as_array().context("meta 缺 [f64; 7] 数组")?;
    let mut out = [0.0f64; 7];
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = a
            .get(k)
            .and_then(|x| x.as_f64())
            .with_context(|| format!("数组第 {k} 项不是数字"))?;
    }
    Ok(out)
}

/// 读 `meta.json` + 各视位 `frame_*.bin` 列表。
pub(crate) fn load(dir: &Path) -> Result<OfflineDataset> {
    let meta: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("meta.json"))
            .with_context(|| format!("读不到 {}/meta.json", dir.display()))?,
    )
    .context("meta.json 不是合法 JSON")?;
    let t_b_p = arr7(&meta["t_b_p_pose7_mm"])?;
    let views_meta = meta["views"].as_array().context("meta.json 缺 views[]")?;
    let mut views = Vec::with_capacity(views_meta.len());
    for v in views_meta {
        let dname = v["dir"].as_str().context("view 缺 dir")?;
        let vdir = dir.join(dname);
        let mut frames: Vec<PathBuf> = std::fs::read_dir(&vdir)
            .with_context(|| format!("读不到视位目录 {}", vdir.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().map(|e| e == "bin").unwrap_or(false)
                    && p.file_name()
                        .map(|n| n.to_string_lossy().starts_with("frame_"))
                        .unwrap_or(false)
            })
            .collect();
        frames.sort();
        // 灰度批次：把深度父目录名中的「深度」换成「灰度」，再拼同名批次。
        // 找不到兄弟灰度目录时 gray_files 全为 None（纯深度批次），不回退查深度目录。
        let gray_vdir = dir
            .file_name()
            .and_then(|batch| {
                let parent = dir.parent()?;
                let pname = parent.file_name()?.to_string_lossy().to_string();
                let gname = pname.replace("深度", "灰度");
                (gname != pname).then(|| parent.parent().map(|w| w.join(gname).join(batch)))
            })
            .flatten()
            .map(|gb| gb.join(dname));
        let gray_files: Vec<Option<PathBuf>> = frames
            .iter()
            .map(|p| {
                let gdir = gray_vdir.as_ref()?;
                let gp = gdir.join(format!(
                    "{}_gray.bmp",
                    p.file_stem().and_then(|s| s.to_str()).unwrap_or("frame")
                ));
                (gp.is_file()).then_some(gp)
            })
            .collect();
        views.push(OfflineView {
            label: v["label"].as_str().unwrap_or("?").to_string(),
            dir: vdir,
            depth_w: v["depth_w"].as_u64().unwrap_or(0) as u32,
            depth_h: v["depth_h"].as_u64().unwrap_or(0) as u32,
            t_b_ci: arr7(&v["t_b_ci_pose7_mm"])?,
            frames,
            gray_files,
            idx: 0,
        });
    }
    Ok(OfflineDataset { t_b_p, views })
}

/// 用 meta 里该视位的实测 `t_b_ci` 跑一次 `depth_cloud_from_frames`
/// （不连机械臂：`robot = None`，粗识别掩膜跳过）。
pub(crate) fn scan_view(cfg: &AppConfig, view: &mut OfflineView, t_b_p: [f64; 7]) -> Result<DepthScan> {
    let t_b_ci = crate::vision::pose7_to_iso(&view.t_b_ci)?;
    depth_cloud_from_frames(
        cfg,
        t_b_ci,
        t_b_p,
        None,
        || view.grab(),
        || {},
    )
}

/// 离线跑整个多视位数据集：逐视位建面并打印结果。返回每个视位的 `DepthScan` 数量。
pub(crate) fn run(cfg: &AppConfig, dir: &Path) -> Result<()> {
    let mut ds = load(dir)?;
    println!(
        "[离线多视位] {}：{} 个视位，t_b_p=({:.1},{:.1},{:.1})",
        dir.display(),
        ds.views.len(),
        ds.t_b_p[0],
        ds.t_b_p[1],
        ds.t_b_p[2]
    );
    let n = ds.views.len();
    let mut scans: Vec<DepthScan> = Vec::new();
    for (i, view) in ds.views.iter_mut().enumerate() {
        println!(
            "[离线多视位] #{}/{} {}（{} 帧，{}×{}）",
            i + 1,
            n,
            view.label,
            view.frames.len(),
            view.depth_w,
            view.depth_h
        );
    // trace 目录按视位命名：`trace_视位{i}_{label}`（如 `trace_视位1_初始`）
    crate::trace::set_tag(&format!("视位{}_{}", i + 1, view.label));
    match scan_view(cfg, view, ds.t_b_p) {
            Ok(scan) => {
                if scan.domain_failed {
                    // `fuse_before_domain` 打开时取域失败不再报错，改成只交全视场点云
                    println!(
                        "[离线多视位] #{} **取域失败** → 仅交全视场点云 {} 点（等融合后取域）",
                        i + 1,
                        scan.all_points.len()
                    );
                } else {
                    println!("[离线多视位] #{} 点云 {} 点", i + 1, scan.points.len());
                }
                scans.push(scan);
            }
            Err(e) => println!("[离线多视位] #{} 失败：{e:#}", i + 1),
        }
    }
    // 融合阶段的 trace 单独一个目录 `trace_多视位融合`
    crate::trace::begin("多视位融合");
    // 9 个视位的点云交给现有融合（与实际采集同一条 finish）
    match crate::vision::multiview_observe::finish(cfg, &scans, ds.t_b_p)? {
        Some((s, pts)) => println!(
            "[离线多视位] 融合面：model_id={}；工作点 {} 个",
            s.model_id,
            pts.len()
        ),
        None => println!("[离线多视位] 融合未得到面"),
    }
    Ok(())
}

/// 离线单视位：只取数据集里的**一个视位**，走生产单视位链路
/// （时域降噪 → 取域 → 反投影 → σ̂ 逆方差加权拟合），打印与在线同口径的 `FitStat`。
///
/// `view` 是 1 起的视位序号（顺序即 `meta.json` 的 `views[]`）。
/// 与 [`run`] 同一定位：**不写 `process_targets.json`**——离线数据只做复算与对照，
/// 落盘会把现场刚标好的面与点位覆盖掉。
pub(crate) fn run_single(cfg: &AppConfig, ds: &mut OfflineDataset, view: usize) -> Result<()> {
    let n = ds.views.len();
    anyhow::ensure!(n > 0, "数据集里没有视位");
    anyhow::ensure!(
        (1..=n).contains(&view),
        "视位序号 {} 越界（1~{}）",
        view,
        n
    );
    let t_b_p = ds.t_b_p;
    let label = ds.views[view - 1].label.clone();
    // trace 目录带上"离线单视位"与视位名，和在线单视位的 `trace_视位_单视位相机` 区分开
    crate::trace::set_tag(&format!("视位{}_单视位离线_{}", view, label));
    let scan = scan_view(cfg, &mut ds.views[view - 1], t_b_p)?;
    println!(
        "[离线单视位] #{}/{} {}：点云 {} 点",
        view,
        n,
        label,
        scan.points.len()
    );
    // 与在线单视位同一条拟合：逐点 σ̂ 作逆方差权重（归一到均值 1）；
    // 权重缺失或长度不符时 `from_points_weighted` 内部退回普通拟合。
    let id = crate::vision::surface_scan::IDENTITY_POSE7;
    let mut s = if scan.point_sigma_mm.len() == scan.points.len() && !scan.points.is_empty() {
        let raw_w: Vec<f64> = scan
            .point_sigma_mm
            .iter()
            .map(|&sg| {
                let sg = if sg.is_finite() { sg as f64 } else { 30.0 };
                1.0 / (sg * sg + 0.25)
            })
            .collect();
        let mean_w = raw_w.iter().sum::<f64>() / raw_w.len() as f64;
        let w: Vec<f64> = raw_w.iter().map(|x| x / mean_w.max(1e-12)).collect();
        crate::vision::surface_scan::from_points_weighted(
            &scan.points,
            Some(w.as_slice()),
            id,
            "offline",
            "offline_single",
            "depth",
        )?
    } else {
        crate::vision::surface_scan::from_points(
            &scan.points,
            id,
            "offline",
            "offline_single",
            "depth",
        )?
    };
    // 点云已在 p 系（与在线单视位一致），面位姿仍写真实基准面，下游据此把面片搬回 b 系
    s.t_b_p = t_b_p;
    crate::vision::surface_scan::print_fit(&s);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 数据仓库里最新的 `mv_raw_*` 批次（带 `meta.json`，按目录名排序取最后一个）。
    ///
    /// 目录名自带时间戳（`mv_raw_<场景>_<YYYYMMDD>_<HHMMSS>`），按名字排就是按时间排；
    /// 根目录解析复用 `public::path::data_warehouse_root()`，不再写死本机绝对路径。
    fn latest_mv_raw() -> Option<PathBuf> {
        let root = crate::public::path::data_warehouse_root()?.join("实机深度图像");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.join("meta.json").is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("mv_raw_"))
            })
            .collect();
        dirs.sort();
        dirs.pop()
    }

    /// 环境变量 `MY_ARM_OFFLINE_BATCH` 指定的批次（按**目录名子串**匹配，如 `201210`）。
    ///
    /// 为什么需要它：`latest_mv_raw()` 按目录名取最新，而数据仓库里最新的那批可能是
    /// **空场**（`scene_note = "空场"`）——空场没有台阶墙，9 个视位有 4 个取域直接失败，
    /// 且 P3 会把整块台面当工件拟合（实测 rms 0.367mm 其实是台面平面度）。
    /// 拿它做 A/B 会得出完全错误的结论，所以批次必须能显式指定。
    fn batch_by_env() -> Option<PathBuf> {
        let want = std::env::var("MY_ARM_OFFLINE_BATCH").ok()?;
        if want.trim().is_empty() {
            return None;
        }
        let root = crate::public::path::data_warehouse_root()?.join("实机深度图像");
        let mut hits: Vec<PathBuf> = std::fs::read_dir(root)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.join("meta.json").is_file()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.contains(want.trim()))
            })
            .collect();
        hits.sort();
        if hits.len() > 1 {
            println!("MY_ARM_OFFLINE_BATCH={want} 匹配到 {} 个批次，取最后一个", hits.len());
        }
        hits.pop()
    }

    /// **完整 9 视位离线链路**：走生产 `depth_cloud_from_frames` + `fuse_views_diag`，
    /// 是验证自适应改造（P0-2 域收缩 / P1-1 分层 / P1-2 自由空间剔除 / P2-1 梯度剔除 /
    /// P3 先融合后取域）的唯一真实数据入口。
    ///
    /// 改 `config.json` 里的那五个键后重跑本测试即可做 A/B。
    #[test]
    #[ignore = "需要真实 mv_raw_* 目录；跑完整 9 视位链路"]
    fn run_full_offline_latest() {
        let picked = batch_by_env();
        let by_env = picked.is_some();
        let Some(d) = picked.or_else(latest_mv_raw) else {
            println!("找不到 mv_raw_* 批次");
            return;
        };
        println!(
            "== 批次来源：{} ==",
            if by_env {
                "环境变量 MY_ARM_OFFLINE_BATCH"
            } else {
                "默认（latest_mv_raw 取目录名最大）"
            }
        );
        let cfg = (*crate::config::config()).clone();
        let dep = &cfg.vision.camera.depth;
        println!("== 自适应配置 ==");
        println!(
            "  domain_shrink_auto    = {}（固定比例 {}）",
            dep.domain_shrink_auto, dep.domain_shrink_frac
        );
        println!("  fuse_layer_gate_frac  = {}", dep.fuse_layer_gate_frac);
        println!("  fuse_carve_margin_mm  = {}", dep.fuse_carve_margin_mm);
        println!("  grad_cull_k           = {}", dep.grad_cull_k);
        println!("  fuse_before_domain    = {}", dep.fuse_before_domain);
        println!("  批次：{}", d.display());
        // 场景说明必须进日志：`空场` 批次没有工件，取域会大面积失败、P3 会把台面当工件拟合，
        // 拿它做 A/B 会得出反向结论（实测踩过）。
        if let Ok(s) = std::fs::read_to_string(d.join("meta.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
                println!(
                    "  场景：{}",
                    v.get("scene_note").and_then(|x| x.as_str()).unwrap_or("（未记录）")
                );
            }
        }
        super::run(&cfg, &d).expect("离线链路失败");
    }

    #[test]
    #[ignore = "需要真实 mv_raw_* 目录"]
    fn load_real_dataset() {
        // 优先数据仓库里最新的 `mv_raw_*` 批次；仓库被清过时回落到采集当天的那个批次名。
        // 原来只打一句"目录不存在，跳过"：路径一迁就长期空转，还看不出到底找了哪儿。
        let candidates: Vec<PathBuf> = [
            latest_mv_raw(),
            crate::public::path::data_warehouse_root()
                .map(|r| r.join("实机深度图像").join("mv_raw_indoor_daylight_20261217_200803")),
        ]
        .into_iter()
        .flatten()
        .collect();
        let Some(d) = candidates.iter().find(|p| p.join("meta.json").is_file()) else {
            println!("找不到可用的 mv_raw_* 批次，已尝试：");
            for c in &candidates {
                println!("  {}", c.display());
            }
            if candidates.is_empty() {
                println!("  （数据仓库根未找到：MY_ARM_APP_DATA_WAREHOUSE 与 cwd 及其上两级都试过）");
            }
            return;
        };
        let ds = load(d).unwrap();
        println!("目录：{}", d.display());
        println!("views={} t_b_p={:?}", ds.views.len(), ds.t_b_p);
        assert_eq!(ds.views.len(), 9);
        for v in &ds.views {
            println!("  {}  {} 帧  t_b_ci={:?}", v.label, v.frames.len(), &v.t_b_ci[..3]);
            assert!(!v.frames.is_empty());
            assert!(v.depth_w > 0 && v.depth_h > 0);
        }
    }
}
