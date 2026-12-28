//! 覆盖诊断：一个视位计划到底能看到工件的多少、看得多正、看多远。
//!
//! # 三个判据，缺一不可
//!
//! | 判据 | 阈值 | 为什么是这个阈值 |
//! | --- | --- | --- |
//! | **覆盖率** | ≥1 视位可见的比例 | 融合的充要条件是"至少被看到一次" |
//! | **多视覆盖** | ≥3 视位可见的比例 | 多视位投票要 3 票才能压掉一个错误对应（`R33-08` 的口径） |
//! | **入射角** | ≤60° | 超过 60° 时结构光/双目匹配的失败率陡增；不是硬失效，但要看分布 |
//!
//! 视距另有两道硬边界：`<225 mm` 低于 Gemini 305 的近端（`HANDOFF §4.3`）、
//! `>500 mm` 超出标定精度区间。
//!
//! # 可见性怎么判
//!
//! 不是"投影落在图里就算看到"——那会漏掉**自遮挡**（台阶的背面、球冠的侧壁）。
//! 做法是把工件表面按参数域网格采样，投影到该视位得到 `(u, v, γ)`，然后：
//!
//! 1. `(u, v)` 必须在图内；
//! 2. 该像素的**渲染结果** `kind == 2`（工件）；
//! 3. 渲染出的深度与该点深度差 `< tol`。
//!
//! 第 3 条是关键：如果那个像素上渲染出的是**桌面**（`kind == 1`），或者深度差了十几毫米，
//! 说明这个表面点被自己挡住了——光线先打到了别的地方。
//!
//! `tol` 默认 2 mm：既容得下滚降边缘的插值误差，又拦得住台阶（40 mm）与球冠侧壁的错位。

use nalgebra as na;

use crate::sim_lab::field::{render_shape_par, Intr640, Pose, ShapeSpec};

/// 覆盖诊断的判定阈值。
#[derive(Clone, Copy, Debug)]
pub struct CoverageCfg {
    /// 参数域网格每轴采样点数（`n × n` 取 inside 后为表面点数）
    pub grid_n: usize,
    /// 深度一致性容差（mm）
    pub depth_tol_mm: f64,
    /// 判定"看得正"的入射角上限（度）
    pub inc_max_deg: f64,
    /// 视距下限（mm）——低于它就是 Gemini 305 近端外
    pub dist_min_mm: f64,
    /// 视距上限（mm）
    pub dist_max_mm: f64,
    /// 判"多视覆盖"的最少视位数
    pub multi_k: u16,
}

impl Default for CoverageCfg {
    fn default() -> Self {
        Self {
            grid_n: 41,
            depth_tol_mm: 2.0,
            inc_max_deg: 60.0,
            // 与 `HANDOFF §4.3` 的 Gemini 305 近端一致
            dist_min_mm: 225.0,
            dist_max_mm: 500.0,
            // 多视位投票要 3 票才能压掉一个错误对应
            multi_k: 3,
        }
    }
}

/// 单个视位的覆盖情况。
#[derive(Clone, Debug)]
pub struct ViewCoverage {
    pub idx: usize,
    /// 投影落在图内的表面点数
    pub in_view: usize,
    /// 真正可见（未被遮挡）的表面点数
    pub visible: usize,
    /// 可见点数 / 表面点总数
    pub frac: f64,
    /// 可见点的入射角 P50 / P90（度）
    pub inc_p50: f64,
    pub inc_p90: f64,
    /// 入射角超限（> `inc_max_deg`）的可见点数
    pub inc_bad: usize,
    /// 可见点的视距 min / max（mm）
    pub dist_min: f64,
    pub dist_max: f64,
    /// 视距越界的可见点数
    pub dist_bad: usize,
}

/// 整份计划的汇总。
#[derive(Clone, Debug)]
pub struct CoverageReport {
    /// 工件表面采样点总数（已按 `inside` 过滤）
    pub points: usize,
    /// 至少 1 个视位可见的点数
    pub covered: usize,
    /// ≥ `multi_k` 个视位可见的点数
    pub multi: usize,
    /// 所有视位都看不到的点数——**这是最该报警的一项**
    pub unseen: usize,
    /// 每个视位一行
    pub per_view: Vec<ViewCoverage>,
    /// 每个表面点的可见视位数（与采样点一一对应，画热图用）
    pub hits: Vec<u16>,
    /// 表面点参数域坐标 `(x, y, 可见视位数)`——画热图/喂 3D 用
    pub points_xy: Vec<(f64, f64)>,
    pub cfg: CoverageCfg,
}

impl CoverageReport {
    pub fn cover_frac(&self) -> f64 {
        if self.points == 0 {
            0.0
        } else {
            self.covered as f64 / self.points as f64
        }
    }
    pub fn multi_frac(&self) -> f64 {
        if self.points == 0 {
            0.0
        } else {
            self.multi as f64 / self.points as f64
        }
    }
    /// 结论行（UI 一行显示）。
    pub fn verdict(&self) -> String {
        let mut bad = Vec::new();
        if self.unseen > 0 {
            bad.push(format!("{} 点完全不可见", self.unseen));
        }
        if self.multi_frac() < 0.9 {
            bad.push(format!(
                "多视覆盖 {:.1}% < 90%（融合投票不可靠）",
                self.multi_frac() * 100.0
            ));
        }
        let inc_bad: usize = self.per_view.iter().map(|v| v.inc_bad).sum();
        let vis: usize = self.per_view.iter().map(|v| v.visible).sum();
        if vis > 0 && (inc_bad as f64 / vis as f64) > 0.05 {
            bad.push(format!(
                "入射角超 {:.0}° 的占 {:.1}%",
                self.cfg.inc_max_deg,
                inc_bad as f64 / vis as f64 * 100.0
            ));
        }
        let dist_bad: usize = self.per_view.iter().map(|v| v.dist_bad).sum();
        if vis > 0 && (dist_bad as f64 / vis as f64) > 0.02 {
            bad.push(format!(
                "视距越界 [{:.0}, {:.0}] mm 的占 {:.1}%",
                self.cfg.dist_min_mm,
                self.cfg.dist_max_mm,
                dist_bad as f64 / vis as f64 * 100.0
            ));
        }
        if bad.is_empty() {
            format!(
                "通过：覆盖 {:.1}%、多视 {:.1}%、无盲点",
                self.cover_frac() * 100.0,
                self.multi_frac() * 100.0
            )
        } else {
            format!("**待改**：{}", bad.join("；"))
        }
    }
}

/// 工件表面采样点：参数域网格 + `inside` 过滤。
///
/// **按参数域采样而不是按像素**：像素采样在斜视下会严重偏向近处
/// （远处像素覆盖的物理面积大得多），覆盖率会被系统性低估。
pub fn surface_points(spec: &ShapeSpec, grid_n: usize) -> Vec<(f64, f64)> {
    let n = grid_n.max(2);
    let a = spec.half_mm;
    let mut out = Vec::new();
    for j in 0..n {
        let y = -a + 2.0 * a * j as f64 / (n - 1) as f64;
        for i in 0..n {
            let x = -a + 2.0 * a * i as f64 / (n - 1) as f64;
            if spec.inside(x, y) {
                out.push((x, y));
            }
        }
    }
    out
}

/// 一个表面点在给定视位下的投影：`(u, v, γ)`，或 `None`（在相机背后）。
///
/// `γ` 是沿光轴的深度（mm），与渲染出的 `z` 同一口径。
///
/// **符号容易搞错**：`pose.r` 的第三列是相机 **z 轴**，而它指向"相机背后"
/// （`pose_aim(0,0)` 的 `r0 = diag(1,−1,−1)`）。所以点在相机前方的距离是 `+q.z`，
/// 不是 `−q.z`。取错符号的后果不是偏移一点，而是**所有点都判成在相机背后**，
/// 覆盖率直接报 0%——这条`viewcheck` 的判据二抓到了。
fn project(pose: &Pose, intr: &Intr640, w: usize, h: usize, p: &na::Vector3<f64>) -> Option<(f64, f64, f64)> {
    let (fx, fy, cx, cy) = intr.at(w, h);
    // 相机系：q = R^T (p − c)；γ = q.z 是朝前深度
    let q = pose.r.transpose() * (p - pose.c);
    let g = q.z;
    if g <= 1e-6 {
        return None;
    }
    Some((fx * q.x / g + cx, fy * q.y / g + cy, g))
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// 跑一遍覆盖诊断。
///
/// `poses` 与 `labels` 一一对应（labels 只用于日志）。每个视位都**真渲染一次**
/// `kind`/`z` 来判自遮挡——这是唯一不靠几何近似的判法，代价是 848×530 下
/// 每视位 10~48 ms（实测）。60 个视位约 1~3 s，值得。
pub fn diagnose(
    spec: &ShapeSpec,
    poses: &[Pose],
    intr: &Intr640,
    w: usize,
    h: usize,
    cfg: CoverageCfg,
    threads: usize,
) -> CoverageReport {
    let pts = surface_points(spec, cfg.grid_n);
    let n = pts.len();
    let mut hits = vec![0u16; n];
    let mut per_view = Vec::with_capacity(poses.len());

    // 表面点的世界坐标预先算好（z 由形状给）
    let world: Vec<na::Vector3<f64>> = pts
        .iter()
        .map(|(x, y)| na::Vector3::new(*x, *y, spec.z(*x, *y)))
        .collect();
    // 法线同样预存：入射角与视位无关，只与点有关
    let norms: Vec<na::Vector3<f64>> = pts.iter().map(|(x, y)| spec.normal(*x, *y)).collect();

    for (vi, pose) in poses.iter().enumerate() {
        // 渲染这个视位，拿 kind/z 判自遮挡
        let (view, _) = render_shape_par(spec, pose, intr, w, h, threads);
        let mut in_view = 0usize;
        let mut visible = 0usize;
        let mut inc_bad = 0usize;
        let mut dist_bad = 0usize;
        let mut incs: Vec<f64> = Vec::new();
        let (mut dmin, mut dmax) = (f64::MAX, f64::MIN);

        for (i, pw) in world.iter().enumerate() {
            let Some((u, v, g)) = project(pose, intr, w, h, pw) else {
                continue;
            };
            if u < 0.0 || v < 0.0 || u >= w as f64 || v >= h as f64 {
                continue;
            }
            in_view += 1;
            let px = (v as usize) * w + (u as usize);
            // 自遮挡判据：该像素渲染出的必须是工件，且深度对得上
            if view.kind[px] != 2 {
                continue;
            }
            if (view.z[px] as f64 - g).abs() > cfg.depth_tol_mm {
                continue;
            }
            visible += 1;
            hits[i] = hits[i].saturating_add(1);

            // 入射角：法线与"点→相机"方向的夹角
            let to_cam = (pose.c - pw).normalize();
            let inc = norms[i].dot(&to_cam).clamp(-1.0, 1.0).acos().to_degrees();
            if inc > cfg.inc_max_deg {
                inc_bad += 1;
            }
            incs.push(inc);

            let d = (pose.c - pw).norm();
            dmin = dmin.min(d);
            dmax = dmax.max(d);
            if d < cfg.dist_min_mm || d > cfg.dist_max_mm {
                dist_bad += 1;
            }
        }

        incs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        per_view.push(ViewCoverage {
            idx: vi,
            in_view,
            visible,
            frac: if n == 0 { 0.0 } else { visible as f64 / n as f64 },
            inc_p50: pct(&incs, 0.50),
            inc_p90: pct(&incs, 0.90),
            inc_bad,
            dist_min: if dmin.is_finite() { dmin } else { 0.0 },
            dist_max: if dmax.is_finite() { dmax } else { 0.0 },
            dist_bad,
        });
    }

    let covered = hits.iter().filter(|c| **c >= 1).count();
    let multi = hits.iter().filter(|c| **c >= cfg.multi_k).count();
    let unseen = hits.iter().filter(|c| **c == 0).count();

    CoverageReport {
        points: n,
        covered,
        multi,
        unseen,
        per_view,
        hits,
        points_xy: pts,
        cfg,
    }
}

/// 覆盖热图（参数域网格 → 每格可见视位数），供 UI 画。
///
/// 返回 `(grid_n, Vec<u16>)`，`0` 表示该格不是工件表面（轮廓外）。
pub struct CoverageHeatmap {
    pub n: usize,
    pub half_mm: f64,
    /// 长度 `n*n`；轮廓外为 `u16::MAX` 哨兵
    pub cells: Vec<u16>,
}

impl CoverageHeatmap {
    pub fn max(&self) -> u16 {
        self.cells
            .iter()
            .filter(|c| **c != u16::MAX)
            .cloned()
            .max()
            .unwrap_or(0)
    }
}

/// 直接从 [`CoverageReport`] 铺一张热图。
pub fn heatmap(spec: &ShapeSpec, rep: &CoverageReport, n: usize) -> CoverageHeatmap {
    let n = n.max(2);
    let a = spec.half_mm;
    let mut cells = vec![u16::MAX; n * n];
    // 把每个采样点按最近格落位（采样点本身就是网格，两者一致时精确命中）
    for (k, (x, y)) in rep.points_xy.iter().enumerate() {
        let i = (((x + a) / (2.0 * a)) * (n - 1) as f64).round() as isize;
        let j = (((y + a) / (2.0 * a)) * (n - 1) as f64).round() as isize;
        if i >= 0 && j >= 0 && (i as usize) < n && (j as usize) < n {
            cells[j as usize * n + i as usize] = rep.hits[k];
        }
    }
    CoverageHeatmap {
        n,
        half_mm: a,
        cells,
    }
}
