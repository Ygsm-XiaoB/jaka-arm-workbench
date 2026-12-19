//! 离线多视位数据源（期 2 配套）：读 `mv_raw_*` 目录，喂给现有的 `depth_cloud_from_frames`。
//!
//! 目录格式（`_analysis/R33_analyze_20261217_04/mv_raw_indoor_daylight_20261217_200803/`）：
//! - `meta.json`：`t_b_p_pose7_mm` + `views[]`（`dir`/`depth_w`/`depth_h`/`label`/
//!   `actual_joint_rad`/`t_b_ci_pose7_mm`/`t_b_f_pose7_mm`）；
//! - 每个视位一个目录：`frame_NNN.bin` = uint16 LE 裸深度（单位 0.1mm，与 `DEPTH_UNIT_MM` 一致）。
//!
//! 位姿直接用 meta 里的 `t_b_ci_pose7_mm`（采集时实测，来自对应日志的球面位姿表），
//! 不再读机械臂、不用 `auto_calib` 的旧表/新表。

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
    pub idx: usize,
}

impl OfflineView {
    /// 取下一帧（循环，越界回卷）：读 `frame_NNN.bin` → `Frame.depth`（u16，0.1mm）。
    pub fn grab(&mut self) -> Option<Frame> {
        if self.frames.is_empty() {
            return None;
        }
        let p = &self.frames[self.idx % self.frames.len()];
        self.idx += 1;
        let bytes = std::fs::read(p).ok()?;
        let depth: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Some(Frame {
            seq: self.idx as u64,
            t_host: std::time::Instant::now(),
            gray: Vec::new(),
            // 彩色/深度同分辨率（1280×800）：fw=fh=0 会让 `u=bx*fw/dw` 恒为 0，
            // 全部点沿同一条相机射线 → 点云退化成一条直线（融合边缘失控的根因）
            w: self.depth_w,
            h: self.depth_h,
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
pub fn load(dir: &Path) -> Result<OfflineDataset> {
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
        views.push(OfflineView {
            label: v["label"].as_str().unwrap_or("?").to_string(),
            dir: vdir,
            depth_w: v["depth_w"].as_u64().unwrap_or(0) as u32,
            depth_h: v["depth_h"].as_u64().unwrap_or(0) as u32,
            t_b_ci: arr7(&v["t_b_ci_pose7_mm"])?,
            frames,
            idx: 0,
        });
    }
    Ok(OfflineDataset { t_b_p, views })
}

/// 用 meta 里该视位的实测 `t_b_ci` 跑一次 `depth_cloud_from_frames`
/// （不连机械臂：`robot = None`，粗识别掩膜跳过）。
pub fn scan_view(cfg: &AppConfig, view: &mut OfflineView, t_b_p: [f64; 7]) -> Result<DepthScan> {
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
pub fn run(cfg: &AppConfig, dir: &Path) -> Result<()> {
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
                println!("[离线多视位] #{} 点云 {} 点", i + 1, scan.points.len());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "需要真实 mv_raw_* 目录"]
    fn load_real_dataset() {
        let d = Path::new(
            r"E:\06.project_Code\_analysis\R33_analyze_20261217_04\mv_raw_indoor_daylight_20261217_200803",
        );
        if !d.exists() {
            println!("目录不存在，跳过");
            return;
        }
        let ds = load(d).unwrap();
        println!("views={} t_b_p={:?}", ds.views.len(), ds.t_b_p);
        assert_eq!(ds.views.len(), 9);
        for v in &ds.views {
            println!("  {}  {} 帧  t_b_ci={:?}", v.label, v.frames.len(), &v.t_b_ci[..3]);
            assert!(!v.frames.is_empty());
            assert!(v.depth_w > 0 && v.depth_h > 0);
        }
    }
}
