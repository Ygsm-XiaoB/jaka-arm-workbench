//! 页签 A · 视觉过程（期 2）：读 `trace_*` 目录，显示 20 阶段快照。
//!
//! 数据由生产端 `src/trace.rs` 落盘（`ui.trace_enable = true` 时）：
//! 每个阶段是 `step_NN_<name>_<中文步骤>.{json,u16,u8,bin}` 若干件中的几件，缺的就是没导出。
//! 本模块**只读**这些文件，不写业务文件。

use std::path::{Path, PathBuf};
use std::time::Instant;

use eframe::egui;

/// 顶部工具栏能发出的动作：本模块只读文件、不碰后端，动作交回 `mod.rs` 执行。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// 什么都不做
    None,
    /// 「新建目录」：让正在跑的后端另起一个会话目录
    NewSession,
}

pub struct TraceView {
    run_dir: PathBuf,
    /// 后端最近一次的运行目录（变了就自动跟随到这个会话）
    auto_run: PathBuf,
    dirs: Vec<PathBuf>,
    dir_idx: usize,
    stages: Vec<Stage>,
    stage_idx: usize,
    texture: Option<(PathBuf, egui::TextureHandle)>,
    json_text: String,
    error: Option<String>,
    scan_at: Instant,
    /// 对比阶段（第二个阶段索引）：同屏分色对比用
    compare_idx: Option<usize>,
    texture2: Option<(PathBuf, egui::TextureHandle)>,
    /// 选中阶段的点云（mm）
    cloud: Option<Vec<[f64; 3]>>,
    /// 轨道相机（正交投影）：偏航 / 俯仰 / 缩放倍数
    yaw: f32,
    pitch: f32,
    zoom_mul: f32,
    /// 阶段连续播放（800 ms/阶段）。
    autoplay: bool,
    last_step: Instant,
    /// 原始数组（u16，0.1mm）的前端渲染选项：映射（自动/手动）、手动范围（mm）、色带（热力）
    raw_lo: f64,
    raw_hi: f64,
    raw_heat: bool,
    /// 「导出当前视图 PNG」的结果提示（导出路径 / 错误）
    export_msg: Option<String>,
    /// 当前原始数组渲染的图例：(lo, hi, heat)，单位 mm
    legend: Option<(f64, f64, bool)>,
    /// 同阶段既有图又有点云时的视图选择：None=自动（有图看 图，否则点云），Some(true)=点云，Some(false)=图像
    show_cloud: Option<bool>,
    /// 前端「拟合 NURBS 曲面」的采样点（b 系，mm），叠加到点云图
    fitted: Option<Vec<[f64; 3]>>,
    fit_msg: Option<String>,
    /// 拟合后每点到拟合面的残差（mm，与 cloud 同序；NaN=该点不在面定义域内）
    fit_resid: Option<Vec<f32>>,
    /// 残差色带范围 (lo, hi) mm（有效残差 P2~P98）
    resid_range: Option<(f64, f64)>,
    /// 上次点云画布的实际像素尺寸（导出当前视图 PNG 用）
    canvas_px: (f32, f32),
    /// 当前点云来自哪个阶段（当前阶段自己没有 .bin 时回退到同目录有点云的阶段）
    cloud_from: Option<String>,
    /// 对比阶段的点云（点云视图下浅绿色叠加）与其来源名
    cloud2: Option<Vec<[f64; 3]>>,
    cloud2_from: Option<String>,
    /// 当前 trace 目录的文件指纹（文件数, 最新 mtime 纳秒）：采集是异步落盘的，
    /// 目录先出现、阶段文件随后才写完，光看"目录集合变没变"会把界面停在半截的阶段列表上
    fingerprint: (usize, u128),
}

struct Stage {
    name: String,
    json: Option<PathBuf>,
    png: Option<PathBuf>,
    bin: Option<PathBuf>,
    /// 原始数值数组（u16LE，0.1mm），由前端渲染
    raw: Option<PathBuf>,
    /// 原始掩膜（0/1 u8，8 字节头 w,h），由前端渲染
    mask: Option<PathBuf>,
}

impl TraceView {
    pub fn new() -> Self {
        Self {
            run_dir: PathBuf::new(),
            auto_run: PathBuf::new(),
            dirs: Vec::new(),
            dir_idx: 0,
            stages: Vec::new(),
            stage_idx: 0,
            texture: None,
            json_text: String::new(),
            error: None,
            scan_at: Instant::now() - std::time::Duration::from_secs(10),
            compare_idx: None,
            texture2: None,
            cloud: None,
            yaw: 0.6,
            pitch: 0.5,
            zoom_mul: 1.0,
            autoplay: false,
            last_step: Instant::now(),
            raw_lo: f64::NAN,
            raw_hi: f64::NAN,
            raw_heat: false,
            export_msg: None,
            legend: None,
            show_cloud: None,
            fitted: None,
            fit_msg: None,
            fit_resid: None,
            resid_range: None,
            canvas_px: (800.0, 600.0),
            cloud_from: None,
            cloud2: None,
            cloud2_from: None,
            fingerprint: (0, 0),
        }
    }

    /// 重扫 `trace_*`：目录集合变了、或当前目录的文件指纹变了，就重建阶段列表并返回 `true`。
    ///
    /// **为什么要看文件指纹**：后端落盘是异步线程，`trace::begin` 先建目录 + 写 `meta.json`，
    /// 各阶段文件随后陆续出现。前端如果在"目录刚建好"那一刻扫到它，只看到零星几个阶段；
    /// 之后目录集合不再变化，光凭"集合没变"就再也不重扫——界面就永远停在半截的图上
    /// （新建目录后立刻采集时必现）。所以这里按（文件数, 最新 mtime）判断内容是否长齐。
    ///
    /// `force` = 用户点了「刷新」，无视指纹强制重扫。
    fn rescan(&mut self, run_dir: &Path, force: bool) -> bool {
        self.scan_at = Instant::now();
        self.run_dir = run_dir.to_path_buf();
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(run_dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .map(|n| n.to_string_lossy().starts_with("trace_"))
                                .unwrap_or(false)
                    })
                    .collect()
            })
            .unwrap_or_default();
        dirs.sort();
        dirs.reverse(); // 最新的在前
        let changed = dirs != self.dirs;
        if changed {
            self.dirs = dirs;
            self.dir_idx = 0;
        }
        let fp = self
            .dirs
            .get(self.dir_idx)
            .map(|p| dir_fingerprint(p))
            .unwrap_or((0, 0));
        if force || changed || fp != self.fingerprint {
            self.fingerprint = fp;
            self.load_dir();
            return true;
        }
        false
    }

    fn load_dir(&mut self) {
        // 重扫（同一目录文件继续写入）时保住用户正在看的阶段：按阶段名找回位置
        let keep = self.stages.get(self.stage_idx).map(|s| s.name.clone());
        self.stages.clear();
        self.stage_idx = 0;
        self.texture = None;
        self.json_text.clear();
        self.error = None;
        self.cloud_from = None;
        self.cloud2 = None;
        self.cloud2_from = None;
        self.fitted = None;
        self.fit_msg = None;
        self.fit_resid = None;
        self.resid_range = None;
        let Some(dir) = self.dirs.get(self.dir_idx) else {
            return;
        };
        use std::collections::BTreeMap;
        let mut map: BTreeMap<String, Stage> = BTreeMap::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                if !stem.starts_with("step_") {
                    continue;
                }
                let ext = p
                    .extension()
                    .map(|s| s.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                let st = map.entry(stem.clone()).or_insert_with(|| Stage {
                    name: stem.clone(),
                    json: None,
                    png: None,
                    bin: None,
                    raw: None,
                    mask: None,
                });
                match ext.as_str() {
                    "json" => st.json = Some(p),
                    "png" => st.png = Some(p),
                    "bin" => st.bin = Some(p),
                    "u16" => st.raw = Some(p),
                    "u8" => st.mask = Some(p),
                    _ => {}
                }
            }
        }
        self.stages = map.into_values().collect();
        if let Some(name) = keep {
            if let Some(i) = self.stages.iter().position(|s| s.name == name) {
                self.stage_idx = i;
            }
        }
    }

    /// 取某阶段的点云：只用该阶段自己的 `.bin`（没有就 None，不回退到其它阶段）。
    fn stage_cloud_by_idx(&self, idx: usize) -> Option<(Vec<[f64; 3]>, String)> {
        let st = self.stages.get(idx)?;
        let b = st.bin.as_ref()?;
        let c = load_cloud_xyz(b).ok()?;
        Some((c, st.name.clone()))
    }

    fn load_stage(&mut self, ctx: &egui::Context) {
        let Some(st) = self.stages.get(self.stage_idx) else {
            return;
        };
        self.json_text = st
            .json
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_default();
        self.error = None;
        self.legend = None;
        match &st.png {
            Some(p) => match load_tex(ctx, p) {
                Ok(t) => self.texture = Some((p.clone(), t)),
                Err(e) => {
                    self.texture = None;
                    self.error = Some(format!("{}：{e}", p.display()));
                }
            },
            None => self.texture = None,
        }
        // 原始数值数组（u16，0.1mm）：由前端渲染（只有手动上下限；首次/换阶段先按主峰簇自适应一次）
        if let Some(raw_p) = &st.raw {
            if !(self.raw_lo.is_finite() && self.raw_hi.is_finite() && self.raw_hi > self.raw_lo) {
                if let Ok((lo, hi)) = raw_u16_range(raw_p, st.json.as_ref(), None) {
                    self.raw_lo = lo;
                    self.raw_hi = hi;
                }
            }
            let manual = Some((self.raw_lo, self.raw_hi));
            match load_raw_u16_tex(ctx, raw_p, st.json.as_ref(), manual, self.raw_heat) {
                Ok(t) => {
                    self.texture = Some((raw_p.clone(), t));
                    if let Ok((lo, hi)) = raw_u16_range(raw_p, st.json.as_ref(), manual) {
                        self.legend = Some((lo, hi, self.raw_heat));
                    }
                }
                Err(e) => {
                    self.texture = None;
                    self.error = Some(format!("{}：{e}", raw_p.display()));
                }
            }
        }
        // 原始掩膜（0/1 u8）：前端渲染成黑白图
        if let Some(mp) = &st.mask {
            match load_mask_u8_tex(ctx, mp) {
                Ok(t) => self.texture = Some((mp.clone(), t)),
                Err(e) => {
                    self.texture = None;
                    self.error = Some(format!("{}：{e}", mp.display()));
                }
            }
        }
        // 对比阶段（第二张图）：按对比阶段自己的数据类型渲染——u16 原始数组（用当前手动上下限/色带）、
        // u8 掩膜、或 PNG。之前只认 .png，阶段全改原始数据后就永远无图 → “点了没反应”。
        self.texture2 = None;
        if let Some(ci) = self.compare_idx {
            if let Some(st2) = self.stages.get(ci) {
                if let Some(p2) = &st2.png {
                    if let Ok(t2) = load_tex(ctx, p2) {
                        self.texture2 = Some((p2.clone(), t2));
                    }
                } else if let Some(r2) = &st2.raw {
                    let manual = if self.raw_lo.is_finite()
                        && self.raw_hi.is_finite()
                        && self.raw_hi > self.raw_lo
                    {
                        Some((self.raw_lo, self.raw_hi))
                    } else {
                        None
                    };
                    if let Ok(t2) =
                        load_raw_u16_tex(ctx, r2, st2.json.as_ref(), manual, self.raw_heat)
                    {
                        self.texture2 = Some((r2.clone(), t2));
                    }
                } else if let Some(m2) = &st2.mask {
                    if let Ok(t2) = load_mask_u8_tex(ctx, m2) {
                        self.texture2 = Some((m2.clone(), t2));
                    }
                }
            }
        }
        // 对比阶段的点云（点云视图下叠加对照）：有点云直接读，没有则同目录回退
        self.cloud2 = None;
        self.cloud2_from = None;
        if let Some(ci) = self.compare_idx {
            if let Some((c2, nm2)) = self.stage_cloud_by_idx(ci) {
                self.cloud2 = Some(c2);
                self.cloud2_from = Some(nm2);
            }
        }
        // 点云（XY 投影，mm）
        self.cloud = match &st.bin {
            Some(b) => load_cloud_xyz(b).ok(),
            None => None,
        };
        self.cloud_from = if self.cloud.is_some() { Some(st.name.clone()) } else { None };
    }

    /// 用当前点云按后端 `from_points` 链路拟合（二次面 → 全局 NURBS / 双模型竞争），
    /// 再按 `Surface::point_at` 在 p 系网格采样、经 `t_b_p` 变回 b 系（mm），作为金色点阵叠加。
    /// 曲率惩罚 λ（`nurbs_curv_k`）与自适应倍率上限（`curv_factor_cap`）在拟合前按 `config.json`
    /// 设一次，与生产入口 `depth_cloud_from_frames` 同一套参数。
    fn fit_surface_from_cloud(&mut self) -> anyhow::Result<usize> {
        let pts = self.cloud.clone().ok_or_else(|| anyhow::anyhow!("没有点云"))?;
        let dir = self
            .dirs
            .get(self.dir_idx)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("没有选中视位目录"))?;
        let pv: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("plane_t_bp.json")).map_err(|e| {
                anyhow::anyhow!("缺 plane_t_bp.json（旧 trace 没有该文件，重新采集该视位即可）：{e}")
            })?,
        )?;
        let arr = pv["t_b_p"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("plane_t_bp.json 缺 t_b_p"))?;
        let mut t_b_p = [0.0f64; 7];
        for i in 0..7 {
            t_b_p[i] = arr
                .get(i)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow::anyhow!("t_b_p 长度不足"))?;
        }
        // trace 点云为 b 系 mm；from_points 吃米
        let pts_m: Vec<nalgebra::Vector3<f64>> = pts
            .iter()
            .map(|p| {
                nalgebra::Vector3::new(p[0] / 1000.0, p[1] / 1000.0, p[2] / 1000.0)
            })
            .collect();
        // 曲率惩罚 λ 与自适应倍率上限是 `surface_scan` 的进程级 static（`from_global_nurbs`
        // 的内部开关）：生产入口 `depth_cloud_from_frames` 拟合前按配置设一次，前端照样设，
        // 叠加的曲面才是生产实际拟合的那张面（否则用的是 static 初值 λ=0，与配置的 λ 不一致）。
        // 这两个 static 没有公开读取入口，且前端进程里只有本处在写，所以设完不还原——
        // 还原只会把值写回"上一次前端写入的值"，没有意义。
        let cfg = crate::config::config();
        crate::vision::surface_scan::set_nurbs_curv_lambda(cfg.vision.camera.depth.nurbs_curv_k);
        crate::vision::surface_scan::set_nurbs_curv_factor_cap(
            cfg.vision.camera.depth.curv_factor_cap,
        );
        let s = crate::vision::surface_scan::from_points(
            &pts_m,
            t_b_p,
            "trace",
            "trace_frontend",
            "depth",
        )?;
        let t = crate::vision::pose7_to_iso(&t_b_p)?;
        let tinv = t.inverse();
        let mut us: Vec<f64> = Vec::new();
        let mut vs: Vec<f64> = Vec::new();
        let mut zs: Vec<f64> = Vec::new();
        for p in &pts {
            let q = tinv.transform_point(&nalgebra::Point3::from(nalgebra::Vector3::new(
                p[0], p[1], p[2],
            )));
            us.push(q.x);
            vs.push(q.y);
            zs.push(q.z);
        }
        if us.is_empty() {
            anyhow::bail!("点云为空");
        }
        let pct = |v: &mut Vec<f64>, q: f64| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[((v.len() - 1) as f64 * q) as usize]
        };
        let u0 = pct(&mut us, 0.01);
        let u1 = pct(&mut us, 0.99);
        let v0 = pct(&mut vs, 0.01);
        let v1 = pct(&mut vs, 0.99);
        // 点云在 p 系的高度范围（稳健）：采样时超出这个范围（+余量）的求交结果是面在域外的外推 → 丢弃
        // 放宽：全量 min/max + 余量 max(50%·跨度, 30mm)——只剔远超点云高度的域外外推尖刺，
        // 不再把合法的面边缘也裁掉（之前 P0.5/99.5 + 20% 太紧，拟合面域被切缺网格）
        let zlo = pct(&mut zs, 0.0);
        let zhi = pct(&mut zs, 1.0);
        let zmargin = ((zhi - zlo) * 0.5).max(30.0);
        let n = 40usize;
        let mut out: Vec<[f64; 3]> = Vec::with_capacity((n + 1) * (n + 1));
        let mut m = 0usize;
        for i in 0..=n {
            let u = u0 + (u1 - u0) * i as f64 / n as f64;
            for j in 0..=n {
                let v = v0 + (v1 - v0) * j as f64 / n as f64;
                if let Ok(hit) = s.point_at(u, v) {
                    let z_mm = hit.point.z * 1000.0;
                    if z_mm >= zlo - zmargin && z_mm <= zhi + zmargin {
                        // Hit.point 在 p 系（米）→ mm → 经 t_b_p 回到 b 系 mm
                        let pb = t.transform_point(&nalgebra::Point3::from(hit.point * 1000.0));
                        out.push([pb.x, pb.y, pb.z]);
                        m += 1;
                    } else {
                        // 域外外推的尖刺点（整列/整行远离真实面）→ NaN 断开网格
                        out.push([f64::NAN; 3]);
                    }
                } else {
                    // 域外：占位保持 41×41 网格行列对齐（绘制时跳过）
                    out.push([f64::NAN; 3]);
                }
            }
        }
        // 清理离群采样点（域边缘外推/跨片跳变会让网格连线拉出横穿画面的飞线）：
        // 与四邻域中最近有效邻居的距离，若 > 8× 全局中位间距（或无有效邻居）→ 置 NaN 不画
        let nn_g = n + 1;
        let mut mins: Vec<f64> = vec![f64::NAN; nn_g * nn_g];
        let mut dists: Vec<f64> = Vec::new();
        for i in 0..nn_g {
            for j in 0..nn_g {
                let a = out[i * nn_g + j];
                if !a[0].is_finite() {
                    continue;
                }
                let mut mmin = f64::INFINITY;
                for &(di, dj) in &[(1i32, 0i32), (0, 1), (-1, 0), (0, -1)] {
                    let (ni, nj) = (i as i32 + di, j as i32 + dj);
                    if ni < 0 || nj < 0 || ni as usize >= nn_g || nj as usize >= nn_g {
                        continue;
                    }
                    let b = out[ni as usize * nn_g + nj as usize];
                    if !b[0].is_finite() {
                        continue;
                    }
                    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
                        .sqrt();
                    mmin = mmin.min(d);
                }
                mins[i * nn_g + j] = mmin;
                if mmin.is_finite() {
                    dists.push(mmin);
                }
            }
        }
        if dists.len() >= 8 {
            dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med_d = dists[dists.len() / 2];
            let lim_d = (med_d * 8.0).max(5.0);
            for idx in 0..nn_g * nn_g {
                if !out[idx][0].is_finite() {
                    continue;
                }
                let mm = mins[idx];
                if !mm.is_finite() || mm > lim_d {
                    out[idx] = [f64::NAN; 3];
                }
            }
        }
        if m == 0 {
            anyhow::bail!("曲面采样为空（点可能在面定义域外）");
        }
        // 每点到拟合面的残差（mm，沿 p 系 z 方向的高度差绝对值）——拟合后点云按它着色
        let mut resid: Vec<f32> = Vec::with_capacity(pts.len());
        for p in &pts {
            let q = tinv.transform_point(&nalgebra::Point3::from(nalgebra::Vector3::new(
                p[0], p[1], p[2],
            )));
            match s.point_at(q.x, q.y) {
                Ok(hit) => resid.push((q.z - hit.point.z * 1000.0).abs() as f32),
                Err(_) => resid.push(f32::NAN),
            }
        }
        let mut fin: Vec<f64> = resid
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| v as f64)
            .collect();
        let (rlo, rhi) = if fin.is_empty() {
            (0.0, 1.0)
        } else {
            fin.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let lo = fin[((fin.len() - 1) as f64 * 0.02) as usize];
            let hi = fin[((fin.len() - 1) as f64 * 0.98) as usize];
            (lo, hi.max(lo + 1e-6))
        };
        self.fit_resid = Some(resid);
        self.resid_range = Some((rlo, rhi));
        self.fitted = Some(out);
        Ok(m)
    }

    /// 导出当前选中阶段的视图为 PNG，写到该 trace 目录下 `export_<阶段>_<说明>.png`。
    /// 原始数组按当前「映射/色带」渲染后导出；掩膜、已渲染好的 PNG、点云 3D 视图各自导出。
    fn export_current_png(&self) -> anyhow::Result<PathBuf> {
        let st = self
            .stages
            .get(self.stage_idx)
            .ok_or_else(|| anyhow::anyhow!("没有选中阶段"))?;
        let out_dir = self
            .dirs
            .get(self.dir_idx)
            .cloned()
            .unwrap_or_else(std::env::temp_dir);
        // 按当前显示的视图导出：点云视图（可带拟合叠加/残差着色）或图像视图
        let has_img = st.raw.is_some() || st.mask.is_some() || st.png.is_some();
        // 视图意图：选「点云原图」= 点云视图（当前步骤无点云则报无点云信息，不回退其它阶段）；
        // 否则有图看图像，没图看点云（若也没有 → 报错）
        let show_cloud = match self.show_cloud {
            Some(true) => true,
            _ => !has_img,
        };
        if show_cloud {
            if self.cloud.is_some() {
                return self.export_cloud_view_png(&st.name, &out_dir);
            }
            anyhow::bail!("本步骤无点云信息");
        }
        if let Some(raw_p) = &st.raw {
            let manual = Some((self.raw_lo, self.raw_hi));
            let (w, h, rgba) = render_raw_u16(raw_p, st.json.as_ref(), manual, self.raw_heat)?;
            let tag = format!("{}_手动", if self.raw_heat { "热力" } else { "灰度" });
            let path = out_dir.join(format!("export_{}_{}.png", st.name, tag));
            let im = image::RgbaImage::from_raw(w as u32, h as u32, rgba)
                .ok_or_else(|| anyhow::anyhow!("RGBA 尺寸不符"))?;
            im.save(&path)?;
            return Ok(path);
        }
        if let Some(mp) = &st.mask {
            let (w, h, rgba) = render_mask_u8(mp)?;
            let path = out_dir.join(format!("export_{}_掩膜.png", st.name));
            let im = image::RgbaImage::from_raw(w as u32, h as u32, rgba)
                .ok_or_else(|| anyhow::anyhow!("RGBA 尺寸不符"))?;
            im.save(&path)?;
            return Ok(path);
        }
        if let Some(pp) = &st.png {
            let path = out_dir.join(format!("export_{}.png", st.name));
            std::fs::copy(pp, &path)?;
            return Ok(path);
        }
        if self.cloud.is_some() {
            return self.export_cloud_view_png(&st.name, &out_dir);
        }
        anyhow::bail!("当前阶段没有可导出的图像")
    }

    /// 导出点云 3D 当前视图：与屏幕一致——当前画布尺寸、相机角度/缩放、未拟合按 z 着色，
    /// 拟合后按残差着色 + 金色拟合曲面叠加点 + 右侧残差色带（条，无文字）。
    /// 切换阶段时清掉拟合叠加与视图选择（同阶段重绘/改映射不清）。
    fn clear_fit(&mut self) {
        self.fitted = None;
        self.fit_msg = None;
        self.fit_resid = None;
        self.resid_range = None;
        self.raw_lo = f64::NAN;
        self.raw_hi = f64::NAN;
    }

    fn export_cloud_view_png(&self, name: &str, out_dir: &Path) -> anyhow::Result<PathBuf> {
        let pts = self
            .cloud
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("没有点云"))?;
        let fit = match (&self.fitted, &self.fit_resid, self.resid_range) {
            (Some(f), Some(r), Some(rg)) => Some((f.as_slice(), r.as_slice(), rg)),
            _ => None,
        };
        let (w, h, rgba) = render_cloud_view_png(
            pts,
            self.yaw,
            self.pitch,
            self.zoom_mul,
            fit,
            self.cloud2.as_deref(),
            self.canvas_px,
        )?;
        let path = out_dir.join(format!("export_{}_点云3D.png", name));
        let im = image::RgbaImage::from_raw(w as u32, h as u32, rgba)
            .ok_or_else(|| anyhow::anyhow!("RGBA 尺寸不符"))?;
        im.save(&path)?;
        Ok(path)
    }

    /// 在页签 A 的右栏里画：会话目录下拉（可离线选）+ trace 目录 + 阶段列表 + 选中阶段的图与统计。
    ///
    /// `run_dir`：后端在跑时的会话目录（可为空——离线时不必启动后端）；
    /// `base`：项目根，扫 `base/logs/run_*` 供离线选择；
    /// `running`：后端是否在跑（「新建目录」只在运行时有意义）。
    ///
    /// 返回顶部工具栏请求的动作，由 `mod.rs` 执行（本模块不碰后端）。
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        run_dir: &Path,
        base: &Path,
        running: bool,
    ) -> Action {
        // 分块见下方各 `fn`：顶部工具栏 / trace 目录 / 连播推进 / 渲染设置 / 主体（阶段树 · 详情）
        let act = self.top_toolbar(ui, run_dir, base, running);
        let cur_dir = self.run_dir.clone();
        if self.scan_at.elapsed() >= std::time::Duration::from_secs(2)
            && self.rescan(&cur_dir, false)
        {
            // 阶段列表重建了：详情栏的图/点云/统计要跟着重新读（否则停在上一次的内容）
            self.load_stage(ui.ctx());
        }
        if self.dirs.is_empty() {
            ui.heading("过程点云（期 2）");
            ui.label(format!(
                "会话目录 {} 下还没有 trace_* 目录。",
                self.run_dir.display()
            ));
            ui.label("把 config.json 的 `ui.trace_enable` 设为 true，再跑一次 `3.2 建面`，18 阶段快照就会落在这里。");
            ui.label("（关着时生产行为逐字不变；打开后 trace 文件在 trace_* 目录里。）");
            return act;
        }
        self.dir_toolbar(ui);
        self.autoplay_step(ui.ctx());
        self.render_bar(ui);
        self.body(ui);
        act
    }

    /// 顶部工具栏：「新建目录」+ 会话目录下拉（离线扫 `<base>/logs/run_*`，后端在跑时并入它的
    /// run_dir 并自动跟随）、刷新、导出当前视图，以及右侧的阶段计数/连播/阶段滑条；
    /// 导出结果提示写在这行下面。
    fn top_toolbar(
        &mut self,
        ui: &mut egui::Ui,
        run_dir: &Path,
        base: &Path,
        running: bool,
    ) -> Action {
        // 会话目录：离线扫描 `<base>/logs/run_*`（最新在前），后端在跑时并入它的 run_dir 并自动跟随
        let mut sessions: Vec<PathBuf> = std::fs::read_dir(base.join("logs"))
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .map(|n| n.to_string_lossy().starts_with("run_"))
                                .unwrap_or(false)
                    })
                    .collect()
            })
            .unwrap_or_default();
        sessions.sort();
        sessions.reverse(); // 最新的在前
        if !run_dir.as_os_str().is_empty() && !sessions.iter().any(|p| p == run_dir) {
            sessions.insert(0, run_dir.to_path_buf());
        }
        if self.auto_run != run_dir {
            self.auto_run = run_dir.to_path_buf();
            if !run_dir.as_os_str().is_empty() {
                self.run_dir = run_dir.to_path_buf();
                self.scan_at = Instant::now() - std::time::Duration::from_secs(10);
            }
        }
        if self.run_dir.as_os_str().is_empty() || !sessions.iter().any(|p| p == &self.run_dir) {
            if let Some(first) = sessions.first() {
                self.run_dir = first.clone();
                self.scan_at = Instant::now() - std::time::Duration::from_secs(10);
            }
        }
        let mut act = Action::None;
        ui.horizontal(|ui| {
            // 「新建目录」紧挨在会话目录文字前：后端运行时可点，新目录立即成为当前会话
            let btn = ui
                .add_enabled(running, egui::Button::new("新建目录"))
                .on_hover_text(
                    "让正在跑的后端新建一个会话目录（logs/run_*）：此后的过程图与日志都写进\
                     新目录，同一后端进程多次采集不会混在一起。\n\
                     下一次采集开始时生效：采集进行中不要点（会把一次采集切成两个目录）",
                );
            if btn.clicked() {
                act = Action::NewSession;
            }
            ui.label("会话目录");
            let names: Vec<String> = sessions
                .iter()
                .map(|p| p.file_name().unwrap_or_default().to_string_lossy().to_string())
                .collect();
            let cur = sessions.iter().position(|p| p == &self.run_dir).unwrap_or(0);
            let mut new_idx = cur;
            egui::ComboBox::from_id_salt("trace_session_pick")
                .width(260.0)
                .selected_text(names.get(cur).cloned().unwrap_or_default())
                .show_ui(ui, |ui| {
                    for (i, n) in names.iter().enumerate() {
                        ui.selectable_value(&mut new_idx, i, n);
                    }
                });
            if new_idx != cur {
                if let Some(p) = sessions.get(new_idx) {
                    self.run_dir = p.clone();
                    self.scan_at = Instant::now() - std::time::Duration::from_secs(10);
                }
            }
            if ui.button("刷新").clicked() {
                self.scan_at = Instant::now() - std::time::Duration::from_secs(10);
            }
            if ui.button("导出当前视图 PNG").clicked() {
                match self.export_current_png() {
                    Ok(p) => self.export_msg = Some(format!("已导出：{}", p.display())),
                    Err(e) => self.export_msg = Some(format!("导出失败：{e:#}")),
                }
            }
            // 右侧：阶段计数 + 连续播放 + 阶段滑条（与「刷新」同行、右对齐）
            if self.stages.len() > 1 {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("{}/{}", self.stage_idx + 1, self.stages.len()));
                    if ui
                        .button(if self.autoplay { "⏸ 暂停连播" } else { "▶ 连续播放" })
                        .clicked()
                    {
                        self.autoplay = !self.autoplay;
                        self.last_step = Instant::now();
                    }
                    let max = self.stages.len() - 1;
                    let mut idx = self.stage_idx.min(max);
                    if ui
                        .add(egui::Slider::new(&mut idx, 0..=max).show_value(false))
                        .changed()
                    {
                        self.stage_idx = idx;
                        self.clear_fit();
                        self.load_stage(ui.ctx());
                    }
                    ui.label("阶段");
                });
            }
        });
        if let Some(m) = self.export_msg.clone() {
            ui.weak(m);
        }
        act
    }

    /// trace 目录下拉（同一会话下的各视位/阶段目录）与重扫。
    fn dir_toolbar(&mut self, ui: &mut egui::Ui) {
        let dir_names: Vec<String> = self
            .dirs
            .iter()
            .map(|p| {
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        ui.horizontal(|ui| {
            ui.label("trace 目录");
            let mut new_idx = self.dir_idx;
            egui::ComboBox::from_id_salt("trace_dir_pick")
                .selected_text(dir_names.get(self.dir_idx).cloned().unwrap_or_default())
                .show_ui(ui, |ui| {
                    for (i, n) in dir_names.iter().enumerate() {
                        ui.selectable_value(&mut new_idx, i, n);
                    }
                });
            if new_idx != self.dir_idx {
                self.dir_idx = new_idx;
                self.load_dir();
                self.load_stage(ui.ctx());
            }
            if ui
                .button("刷新")
                .on_hover_text("重扫会话目录、trace 目录与阶段文件（后端还在写时也强制刷新）")
                .clicked()
            {
                let cur = self.run_dir.clone();
                if self.rescan(&cur, true) {
                    self.load_stage(ui.ctx());
                }
            }
        });
        ui.separator();
    }

    /// 连播推进：每帧按 800 ms/阶段推进（开关在顶部工具栏右侧）。
    fn autoplay_step(&mut self, ctx: &egui::Context) {
        // 连播推进：每帧按 800 ms/阶段推进（控件在首行右侧）
        if self.autoplay
            && self.stages.len() > 1
            && self.last_step.elapsed() >= std::time::Duration::from_millis(800)
        {
            self.stage_idx = (self.stage_idx + 1) % self.stages.len();
            self.clear_fit();
            self.load_stage(ctx);
            self.last_step = Instant::now();
        }
    }

    /// 渲染设置栏：色带/视图选择（灰度 / 热力 / 点云原图）、原始数组上下限与自适应、对比阶段。
    fn render_bar(&mut self, ui: &mut egui::Ui) {
        let has_raw_s = self
            .stages
            .get(self.stage_idx)
            .map(|s| s.raw.is_some())
            .unwrap_or(false);
        let has_img_s = self
            .stages
            .get(self.stage_idx)
            .map(|s| s.raw.is_some() || s.mask.is_some() || s.png.is_some())
            .unwrap_or(false);
        let has_cloud_s = self.cloud.is_some();
        if has_raw_s || has_img_s || has_cloud_s {
            let has_img_tex = self.texture.is_some();
            // 与画布同一套判定（视图意图）：选「点云原图」= 点云视图（无点云时提示）；否则有图看图像、无图看点云
            let is_cloud = match self.show_cloud {
                Some(true) => true,
                _ => !has_img_tex,
            };
            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label("渲染");
                let cmap_text = if is_cloud {
                    "点云原图"
                } else if self.raw_heat {
                    "热力"
                } else {
                    "灰度"
                };
                egui::ComboBox::from_id_salt("raw_colormap")
                    .selected_text(cmap_text)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(!is_cloud && !self.raw_heat, "灰度").clicked() {
                            self.raw_heat = false;
                            self.show_cloud = Some(false);
                            changed = true;
                        }
                        if ui.selectable_label(!is_cloud && self.raw_heat, "热力").clicked() {
                            self.raw_heat = true;
                            self.show_cloud = Some(false);
                            changed = true;
                        }
                        if ui.selectable_label(is_cloud, "点云原图").clicked() {
                            self.show_cloud = Some(true);
                            changed = true;
                        }
                    });
                if !is_cloud && has_raw_s {
                    changed |= ui
                        .add(egui::DragValue::new(&mut self.raw_lo).speed(0.5).prefix("下限 "))
                        .changed();
                    changed |= ui
                        .add(egui::DragValue::new(&mut self.raw_hi).speed(0.5).prefix("上限 "))
                        .changed();
                    if ui
                        .button("自适应")
                        .on_hover_text("按当前数组的主峰簇（中位±6×MAD，夹 15~80mm）内的 P2~P98 重算上下限")
                        .clicked()
                    {
                        if let Some(st) = self.stages.get(self.stage_idx) {
                            if let Some(raw_p) = &st.raw {
                                if let Ok((lo, hi)) = raw_u16_range(raw_p, st.json.as_ref(), None) {
                                    self.raw_lo = lo;
                                    self.raw_hi = hi;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                // 同行右侧：对比阶段
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut cur = self.compare_idx.map(|i| i + 1).unwrap_or(0);
                    let cur_name = if cur == 0 {
                        "（无）".to_string()
                    } else {
                        self.stages.get(cur - 1).map(|s| s.name.clone()).unwrap_or_default()
                    };
                    egui::ComboBox::from_id_salt("trace_compare")
                        .selected_text(cur_name)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut cur, 0, "（无）");
                            for (i, st) in self.stages.iter().enumerate() {
                                ui.selectable_value(&mut cur, i + 1, &st.name);
                            }
                        });
                    let new = if cur == 0 { None } else { Some(cur - 1) };
                    if new != self.compare_idx {
                        self.compare_idx = new;
                        changed = true;
                    }
                    ui.label("对比阶段");
                });
            });
            if changed {
                self.load_stage(ui.ctx());
            }
        }
    }

    /// 主体：左侧阶段树（230pt 栏）+ 右侧详情。
    fn body(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_top(|ui| {
            self.stage_tree(ui);
            ui.separator();
            self.detail_panel(ui);
        });
    }

    /// 左侧阶段树：每行「阶段名 + 图/统/云 标记」，点选切换当前阶段（会清掉拟合叠加）。
    fn stage_tree(&mut self, ui: &mut egui::Ui) {
        ui.allocate_ui_with_layout(
            egui::vec2(230.0, ui.available_height()),
            egui::Layout::top_down(egui::Align::LEFT),
            |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let mut pick = None;
                        for (i, st) in self.stages.iter().enumerate() {
                            let marks = format!(
                                "{} {}{}{}",
                                st.name,
                                if st.png.is_some() { "图" } else { "" },
                                if st.json.is_some() { "统" } else { "" },
                                if st.bin.is_some() { "云" } else { "" },
                            );
                            if ui.selectable_label(self.stage_idx == i, marks).clicked() {
                                pick = Some(i);
                            }
                        }
                        if let Some(i) = pick {
                            self.stage_idx = i;
                            self.clear_fit();
                            self.load_stage(ui.ctx());
                        }
                    });
            },
        );
    }

    /// 右侧详情栏：阶段标题与统计、图像/点云视图、JSON 原文。
    fn detail_panel(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            self.stage_header(ui);
            let has_img = self.texture.is_some();
            // 保持用户视图选择（切步骤不恢复成灰度/热力）：
            // 选「点云原图」→ 点云视图（只显示当前步骤自己的点云，没有就提示「本步骤无点云信息」；
            // 不回退到同视位/其它阶段的点云）；选灰度/热力但本步骤没有图像（纯点云步骤）时显示点云。
            let show_cloud = match self.show_cloud {
                Some(true) => true,
                _ => !has_img,
            };
            if !show_cloud {
                self.image_panel(ui);
            }
            if show_cloud {
                self.cloud_panel(ui);
            } else {
                ui.separator();
                ui.weak("本步骤无点云信息");
            }
            self.json_panel(ui);
        });
    }

    /// 阶段标题：阶段名、点云点数、读图错误。
    fn stage_header(&self, ui: &mut egui::Ui) {
        if let Some(st) = self.stages.get(self.stage_idx) {
            ui.heading(&st.name);
            if let Some(b) = &st.bin {
                let n = std::fs::metadata(b).map(|m| m.len() / 12).unwrap_or(0);
                ui.label(format!("点云 {n} 点（{}）", b.display()));
            }
        }
        if let Some(e) = &self.error {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
        }
    }

    /// 图像视图：有对比阶段时左右对照（左 = 当前阶段 + 色带，右 = 对比阶段），否则铺满整栏。
    fn image_panel(&self, ui: &mut egui::Ui) {
        match (&self.texture2, &self.texture) {
            (Some((p2, t2)), _) => {
                // 左右对照：左 = 当前阶段（带色带），右 = 对比阶段；各占一半宽度
                let total = ui.available_width();
                let col_w = ((total - 236.0) / 2.0).max(160.0);
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(col_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.strong("当前");
                            if let Some((_, tex)) = &self.texture {
                                let size = tex.size_vec2();
                                let img_w = (col_w - 112.0).max(80.0);
                                let scale = (img_w / size.x).max(0.01);
                                let shown = size * scale;
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::Image::new(egui::load::SizedTexture::new(
                                            tex.id(),
                                            shown,
                                        ))
                                        .max_width(img_w),
                                    );
                                    if let Some((lo, hi, heat)) = self.legend {
                                        colorbar(ui, shown.y, lo, hi, heat);
                                    }
                                });
                            }
                        },
                    );
                    ui.separator();
                    ui.allocate_ui_with_layout(
                        egui::vec2(col_w, ui.available_height()),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            ui.weak(format!(
                                "对比：{}",
                                p2.file_name().unwrap_or_default().to_string_lossy()
                            ));
                            let size = t2.size_vec2();
                            let img_w = (col_w - 8.0).max(80.0);
                            let scale = (img_w / size.x).max(0.01);
                            ui.add(
                                egui::Image::new(egui::load::SizedTexture::new(
                                    t2.id(),
                                    size * scale,
                                ))
                                .max_width(img_w),
                            );
                        },
                    );
                });
            }
            (None, Some((_, tex))) => {
                let size = tex.size_vec2();
                let avail = ui.available_size();
                // 铺满右侧可用宽度（保持宽高比，不再只占 60%）
                let scale = (avail.x / size.x).max(0.01);
                let shown = size * scale;
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Image::new(egui::load::SizedTexture::new(tex.id(), shown))
                            .max_width(avail.x),
                    );
                    if let Some((lo, hi, heat)) = self.legend {
                        colorbar(ui, shown.y, lo, hi, heat);
                    }
                });
            }
            _ => {}
        }
    }

    /// 点云视图：标题与来源、拟合按钮、3D 画布。
    fn cloud_panel(&mut self, ui: &mut egui::Ui) {
        if let Some(pts) = self.cloud.clone() {
            self.cloud_toolbar(ui, &pts);
            self.cloud_canvas(ui, &pts);
        }
    }

    /// 点云标题、对比点云提示与「拟合 / 取消拟合 NURBS 曲面」按钮。
    fn cloud_toolbar(&mut self, ui: &mut egui::Ui, pts: &[[f64; 3]]) {
        ui.separator();
        ui.label(format!(
            "点云 3D（{} 点，来源：{}；左键拖动旋转 / 滚轮缩放）",
            pts.len(),
            self.cloud_from.as_deref().unwrap_or("当前阶段")
        ));
        if let Some(c2) = &self.cloud2 {
            ui.weak(format!(
                "对比点云：{}（{} 点，浅绿色叠加，同一相机）",
                self.cloud2_from.as_deref().unwrap_or(""),
                c2.len()
            ));
        }
        ui.horizontal(|ui| {
            let fitted_now = self.fitted.is_some();
            if ui
                .button(if fitted_now { "取消曲面叠加" } else { "拟合 NURBS 曲面（叠加）" })
                .on_hover_text("用当前点云按后端 from_points 拟合（与生产同一套 λ 参数：config.json 的 vision.camera.depth.nurbs_curv_k / curv_factor_cap），淡青色半透明网格曲面叠加在点云图上；再点一次取消")
                .clicked()
            {
                if fitted_now {
                    self.fitted = None;
                    self.fit_resid = None;
                    self.resid_range = None;
                    self.fit_msg = Some("已取消曲面叠加（恢复按高度 z 着色）".to_string());
                } else {
                    match self.fit_surface_from_cloud() {
                        Ok(n) => {
                            self.fit_msg =
                                Some(format!("拟合完成：叠加 {n} 个曲面采样点（淡青网格）"))
                        }
                        Err(e) => self.fit_msg = Some(format!("拟合失败：{e:#}")),
                    }
                }
            }
            if let Some(m) = self.fit_msg.clone() {
                ui.weak(m);
            }
        });
    }

    /// 点云 3D 画布：铺满右侧剩余区域（至少 320 高），左键拖动旋转、滚轮缩放。
    /// 定标与绘制分别在 `CloudCam::fit` 与各 `draw_*` 里。
    fn cloud_canvas(&mut self, ui: &mut egui::Ui, pts: &[[f64; 3]]) {
        // 画布铺满右侧剩余区域（宽度取可用宽度、高度取可用高度，至少 320）
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), ui.available_height().max(320.0)),
            egui::Sense::click_and_drag(),
        );
        self.canvas_px = (rect.width(), rect.height());
        if resp.dragged() {
            let d = resp.drag_delta();
            self.yaw += d.x * 0.01;
            // 上下也可 360° 连续翻转（不再夹 ±86°）；绕回 0..2π 防止数值无限增长
            self.pitch =
                (self.pitch + d.y * 0.01).rem_euclid(std::f32::consts::TAU);
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.zoom_mul = (self.zoom_mul * (1.0 + scroll * 0.001)).clamp(0.2, 5.0);
            }
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(24, 24, 30));
        if pts.is_empty() {
            return;
        }
        let cam = CloudCam::fit(pts, rect, self.yaw, self.pitch, self.zoom_mul);
        cam.draw_points(&painter, rect, pts, self.fit_resid.as_deref(), self.resid_range);
        if let Some(c2) = &self.cloud2 {
            cam.draw_compare(&painter, rect, c2);
        }
        if let Some(fit) = &self.fitted {
            cam.draw_mesh(&painter, fit);
        }
        cam.draw_legend(&painter, rect, self.fit_resid.as_deref(), self.resid_range);
    }

    /// 阶段统计 JSON 原文。
    fn json_panel(&self, ui: &mut egui::Ui) {
        if !self.json_text.is_empty() {
            ui.separator();
            ui.monospace(&self.json_text);
        }
    }
}

/// 点云 3D 画布的正交投影定标：画布中心取逐轴中位数、缩放按到中心的 P98 半径，
/// 未拟合时色带取 z 的 P2~P98。字段名沿用提取前的局部量名，各绘制方法解构后直接使用。
#[derive(Clone, Copy)]
struct CloudCam {
    /// 点云质心（逐轴中位数，mm）
    cx: f32,
    cy: f32,
    cz: f32,
    /// sin/cos(偏航)
    sy_: f32,
    cy_: f32,
    /// sin/cos(俯仰)
    sp: f32,
    cp: f32,
    /// 画布中心与每 mm 的像素数
    c: egui::Pos2,
    scale: f32,
    /// 相对 `cz` 的 z 范围（未拟合时按高度着色用）
    zmin: f32,
    span: f32,
    /// 绝对 z 的 P2~P98（mm），未拟合时右侧色带用
    zabs_lo: f64,
    zabs_hi: f64,
}

impl CloudCam {
    /// 按当前点云定标（不用包围盒：零星飞点会把主体缩成一小团）。
    fn fit(pts: &[[f64; 3]], rect: egui::Rect, yaw: f32, pitch: f32, zoom_mul: f32) -> Self {
        // 稳健定标：中心取逐轴中位数、半径取到中心距离的 P98、色带取 z 的 P2~P98。
        // 原来用最大半径/最值：实机点云里零星飞点（y 到 1.8 m、z 到 -1.25 m）把半径
        // 拉到 1 m 以上，主体几万点被缩成一小团，看起来"只有一条线/一个点"。
        let pct = |mut v: Vec<f32>, q: f64| -> f32 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[((v.len() - 1) as f64 * q) as usize]
        };
        let cx = pct(pts.iter().map(|p| p[0] as f32).collect(), 0.5);
        let cy = pct(pts.iter().map(|p| p[1] as f32).collect(), 0.5);
        let cz = pct(pts.iter().map(|p| p[2] as f32).collect(), 0.5);
        let rad = pct(
            pts.iter()
                .map(|p| {
                    let (dx, dy, dz) =
                        (p[0] as f32 - cx, p[1] as f32 - cy, p[2] as f32 - cz);
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .collect(),
            0.98,
        )
        .max(1.0);
        let zmin = pct(pts.iter().map(|p| p[2] as f32 - cz).collect(), 0.02);
        let zmax = pct(pts.iter().map(|p| p[2] as f32 - cz).collect(), 0.98);
        let scale =
            rect.width().min(rect.height()) * 0.45 / rad * zoom_mul;
        let (sy_, cy_) = (yaw.sin(), yaw.cos());
        let (sp, cp) = (pitch.sin(), pitch.cos());
        let c = rect.center();
        let span = (zmax - zmin).max(1e-6);
        // 未拟合（按高度 z 着色）时右侧色带图例的范围：绝对 z 的 P2~P98（mm）
        let (mut zabs_lo, mut zabs_hi) = (0.0f64, 0.0f64);
        {
            let mut zv: Vec<f32> = pts.iter().map(|p| p[2] as f32).collect();
            zv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if !zv.is_empty() {
                zabs_lo = zv[((zv.len() - 1) as f64 * 0.02) as usize] as f64;
                zabs_hi = zv[((zv.len() - 1) as f64 * 0.98) as usize] as f64;
            }
        }
        CloudCam {
            cx,
            cy,
            cz,
            sy_,
            cy_,
            sp,
            cp,
            c,
            scale,
            zmin,
            span,
            zabs_lo,
            zabs_hi,
        }
    }

    /// 点云主体：未拟合按高度 z 着色；拟合后按到拟合面的残差着色（蓝=小、红=大，域外灰）。
    fn draw_points(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        pts: &[[f64; 3]],
        fit_resid: Option<&[f32]>,
        resid_range: Option<(f64, f64)>,
    ) {
        let Self { cx, cy, cz, sy_, cy_, sp, cp, c, scale, zmin, span, .. } = *self;
        for (i, p) in pts.iter().enumerate() {
            let dx = p[0] as f32 - cx;
            let dy = p[1] as f32 - cy;
            let dz = p[2] as f32 - cz;
            // 绕 Z 偏航 → 绕 X 俯仰（正交投影）
            let x1 = dx * cy_ - dy * sy_;
            let y1 = dx * sy_ + dy * cy_;
            let z2 = dz * sp - y1 * cp;
            let sx = c.x + x1 * scale;
            let sy = c.y - z2 * scale;
            if sx < rect.left() || sx > rect.right() || sy < rect.top() || sy > rect.bottom() {
                continue;
            }
            // 未拟合：按 z 着色；拟合后：按到拟合面的残差着色（蓝=小，红=大；域外灰）
            let col = match (fit_resid, resid_range) {
                (Some(rd), Some((rl, rh))) => {
                    let r = rd.get(i).copied().unwrap_or(f32::NAN);
                    if r.is_finite() {
                        let t = ((r as f64 - rl) / (rh - rl).max(1e-9))
                            .clamp(0.0, 1.0)
                            as f32;
                        let c = rainbow(t);
                        egui::Color32::from_rgb(c[0], c[1], c[2])
                    } else {
                        egui::Color32::from_gray(110)
                    }
                }
                _ => {
                    let t = ((dz - zmin) / span).clamp(0.0, 1.0);
                    let c = rainbow(t);
                    egui::Color32::from_rgb(c[0], c[1], c[2])
                }
            };
            painter.circle_filled(egui::pos2(sx, sy), 1.2, col);
        }
    }

    /// 对比阶段的点云：同一相机、浅绿色叠加。
    fn draw_compare(&self, painter: &egui::Painter, rect: egui::Rect, pts: &[[f64; 3]]) {
        let Self { cx, cy, cz, sy_, cy_, sp, cp, c, scale, .. } = *self;
        for p in pts {
            let dx = p[0] as f32 - cx;
            let dy = p[1] as f32 - cy;
            let dz = p[2] as f32 - cz;
            let x1 = dx * cy_ - dy * sy_;
            let y1 = dx * sy_ + dy * cy_;
            let z2 = dz * sp - y1 * cp;
            let sx = c.x + x1 * scale;
            let sy = c.y - z2 * scale;
            if sx < rect.left() || sx > rect.right() || sy < rect.top() || sy > rect.bottom() {
                continue;
            }
            painter.circle_filled(egui::pos2(sx, sy), 1.5, egui::Color32::from_rgb(120, 245, 140));
        }
    }

    /// 前端 NURBS 拟合曲面叠加：淡青色半透明网格曲面（半透明面片 + 网格线），
    /// 不画控制点/采样点。`fit` 为 41×41 网格行优先（域外 = NaN）。
    fn draw_mesh(&self, painter: &egui::Painter, fit: &[[f64; 3]]) {
        let Self { cx, cy, cz, sy_, cy_, sp, cp, c, scale, .. } = *self;
        let nn = 41usize;
        let proj = |p: &[f64; 3]| -> Option<egui::Pos2> {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return None;
            }
            let dx = p[0] as f32 - cx;
            let dy = p[1] as f32 - cy;
            let dz = p[2] as f32 - cz;
            let x1 = dx * cy_ - dy * sy_;
            let y1 = dx * sy_ + dy * cy_;
            let z2 = dz * sp - y1 * cp;
            Some(egui::pos2(c.x + x1 * scale, c.y - z2 * scale))
        };
        if fit.len() == nn * nn {
            // 用 egui::Mesh 直接给顶点/索引（GPU 三角形，不经过 epaint 对多边形/线段的
            // 抗锯齿细分）。之前用 convex_polygon / line_segment：视角与拟合面接近平行时，
            // 三角形被投影成极薄条，epaint 的 feather 细分会吐出横穿画面的针状假线（飞线）。
            fn add_quad(
                mesh: &mut egui::Mesh,
                a: egui::Pos2,
                b: egui::Pos2,
                c2: egui::Pos2,
                d: egui::Pos2,
                col: egui::Color32,
            ) {
                let base = mesh.vertices.len() as u32;
                for p in [a, b, c2, d] {
                    mesh.vertices.push(egui::epaint::Vertex {
                        pos: p,
                        uv: egui::epaint::WHITE_UV,
                        color: col,
                    });
                }
                mesh.indices.extend_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base,
                    base + 2,
                    base + 3,
                ]);
            }
            fn add_seg(
                mesh: &mut egui::Mesh,
                a: egui::Pos2,
                b: egui::Pos2,
                col: egui::Color32,
            ) {
                let dv = b - a;
                let len = dv.length();
                if len < 1e-3 {
                    return;
                }
                let nvec = egui::vec2(-dv.y, dv.x) / len * 0.5;
                add_quad(mesh, a - nvec, b - nvec, b + nvec, a + nvec, col);
            }
            let fill = egui::Color32::from_rgba_unmultiplied(150, 228, 236, 34);
            let line_col =
                egui::Color32::from_rgba_unmultiplied(130, 226, 232, 185);
            let mut mesh = egui::Mesh::default();
            for i in 0..nn - 1 {
                for j in 0..nn - 1 {
                    let a = proj(&fit[i * nn + j]);
                    let b = proj(&fit[(i + 1) * nn + j]);
                    let c2 = proj(&fit[(i + 1) * nn + j + 1]);
                    let d = proj(&fit[i * nn + j + 1]);
                    if let (Some(a), Some(b), Some(c2), Some(d)) = (a, b, c2, d) {
                        add_quad(&mut mesh, a, b, c2, d, fill);
                    }
                }
            }
            for i in 0..nn {
                for j in 0..nn - 1 {
                    if let (Some(a), Some(b)) =
                        (proj(&fit[i * nn + j]), proj(&fit[i * nn + j + 1]))
                    {
                        add_seg(&mut mesh, a, b, line_col);
                    }
                }
            }
            for i in 0..nn - 1 {
                for j in 0..nn {
                    if let (Some(a), Some(b)) =
                        (proj(&fit[i * nn + j]), proj(&fit[(i + 1) * nn + j]))
                    {
                        add_seg(&mut mesh, a, b, line_col);
                    }
                }
            }
            painter.add(egui::Shape::mesh(mesh));
        }
    }

    /// 右侧色带图例：拟合后 = 残差，未拟合 = 高度 z（彩虹带；底 = lo，顶 = hi，单位 mm）。
    fn draw_legend(
        &self,
        painter: &egui::Painter,
        rect: egui::Rect,
        fit_resid: Option<&[f32]>,
        resid_range: Option<(f64, f64)>,
    ) {
        let Self { zabs_lo, zabs_hi, .. } = *self;
        let (rl, rh, lg_name) = match (fit_resid, resid_range) {
            (Some(_), Some((a, b))) => (a, b, "残差"),
            _ => (zabs_lo, zabs_hi, "高度 z"),
        };
        {
            {
                let bh = rect.height() - 24.0;
                let bar = egui::Rect::from_min_size(
                    egui::pos2(rect.right() - 110.0, rect.top() + 12.0),
                    egui::vec2(18.0, bh),
                );
                let steps = 64;
                for k in 0..steps {
                    let t0 = k as f32 / steps as f32;
                    let t1 = (k + 1) as f32 / steps as f32;
                    let y_top = bar.bottom() - t1 * bh;
                    let y_bot = bar.bottom() - t0 * bh;
                    painter.rect_filled(
                        egui::Rect::from_min_max(
                            egui::pos2(bar.left(), y_top),
                            egui::pos2(bar.right(), y_bot),
                        ),
                        0.0,
                        {
                            let c = rainbow(t0);
                            egui::Color32::from_rgb(c[0], c[1], c[2])
                        },
                    );
                }
                let txt = egui::Color32::from_rgb(230, 230, 235);
                painter.text(
                    egui::pos2(bar.right() + 4.0, bar.top()),
                    egui::Align2::LEFT_TOP,
                    format!("{rh:.2} mm"),
                    egui::FontId::monospace(11.0),
                    txt,
                );
                painter.text(
                    egui::pos2(bar.right() + 4.0, bar.bottom()),
                    egui::Align2::LEFT_BOTTOM,
                    format!("{rl:.2} mm"),
                    egui::FontId::monospace(11.0),
                    txt,
                );
                painter.text(
                    egui::pos2(bar.right() + 4.0, bar.center().y),
                    egui::Align2::LEFT_CENTER,
                    lg_name,
                    egui::FontId::proportional(11.0),
                    txt,
                );
            }
        }
    }

}

/// PNG → 纹理（先缩到 ≤2048）。
/// 原始数值数组（同 stem 的 `.u16` + `.json` 元数据）→ 前端渲染成纹理。
/// `manual=None` 时按有效值的 P2~P98 自动定 `[lo,hi]`（mm）；`heat=true` 蓝→红热力色带，否则灰度。
fn load_raw_u16_tex(
    ctx: &egui::Context,
    raw_path: &Path,
    meta_path: Option<&PathBuf>,
    manual: Option<(f64, f64)>,
    heat: bool,
) -> anyhow::Result<egui::TextureHandle> {
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        meta_path.ok_or_else(|| anyhow::anyhow!("缺元数据 json"))?,
    )?)?;
    let w = m["width"].as_u64().unwrap_or(0) as usize;
    let h = m["height"].as_u64().unwrap_or(0) as usize;
    let scale = m["scale"].as_f64().unwrap_or(0.1);
    let offset = m["offset"].as_f64().unwrap_or(0.0);
    anyhow::ensure!(w > 0 && h > 0, "元数据 width/height 缺失");
    let bytes = std::fs::read(raw_path)?;
    anyhow::ensure!(
        bytes.len() >= w * h * 2,
        "u16 数组长度不足（{} < {}）",
        bytes.len(),
        w * h * 2
    );
    let raw: Vec<u16> = bytes
        .chunks_exact(2)
        .take(w * h)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let (lo, hi) = match manual {
        Some((a, b)) => (a.min(b), a.max(b)),
        None => {
            let mut v: Vec<f64> = raw
                .iter()
                .filter(|&&r| r != 0)
                .map(|&r| r as f64 * scale + offset)
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if v.is_empty() {
                (0.0, 1.0)
            } else {
                let l = v[((v.len() - 1) as f64 * 0.02) as usize];
                let h = v[((v.len() - 1) as f64 * 0.98) as usize];
                (l, h.max(l + 1e-6))
            }
        }
    };
    let span = (hi.max(lo + 1e-9) - lo).max(1e-9);
    let mut rgba = vec![0u8; w * h * 4];
    for (i, &r) in raw.iter().enumerate() {
        rgba[i * 4 + 3] = 255;
        if r == 0 {
            continue; // 无效 → 黑
        }
        let v = r as f64 * scale + offset;
        let t = ((v - lo) / span).clamp(0.0, 1.0) as f32;
        let (cr, cg, cb) = if heat {
            (
                (255.0 * t) as u8,
                (255.0 * (1.0 - (t - 0.5).abs() * 2.0).max(0.0)) as u8,
                (255.0 * (1.0 - t)) as u8,
            )
        } else {
            let g = (t * 255.0) as u8;
            (g, g, g)
        };
        rgba[i * 4] = cr;
        rgba[i * 4 + 1] = cg;
        rgba[i * 4 + 2] = cb;
    }
    let color = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    Ok(ctx.load_texture(
        format!(
            "rawu16:{}:{}:{}",
            raw_path.display(),
            if heat { "h" } else { "g" },
            if manual.is_some() { "m" } else { "a" }
        ),
        color,
        egui::TextureOptions::LINEAR,
    ))
}

/// 原始数组当前映射的数值范围（mm）：手动给 `(lo,hi)`，自动按有效值 P2~P98。
fn raw_u16_range(
    raw_path: &Path,
    meta_path: Option<&PathBuf>,
    manual: Option<(f64, f64)>,
) -> anyhow::Result<(f64, f64)> {
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        meta_path.ok_or_else(|| anyhow::anyhow!("缺元数据 json"))?,
    )?)?;
    let w = m["width"].as_u64().unwrap_or(0) as usize;
    let h = m["height"].as_u64().unwrap_or(0) as usize;
    let scale = m["scale"].as_f64().unwrap_or(0.1);
    let offset = m["offset"].as_f64().unwrap_or(0.0);
    anyhow::ensure!(w > 0 && h > 0, "元数据 width/height 缺失");
    let bytes = std::fs::read(raw_path)?;
    anyhow::ensure!(bytes.len() >= w * h * 2, "u16 数组长度不足");
    if let Some((a, b)) = manual {
        return Ok((a.min(b), a.max(b)));
    }
    let mut v: Vec<f64> = bytes
        .chunks_exact(2)
        .take(w * h)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .filter(|&r| r != 0)
        .map(|r| r as f64 * scale + offset)
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if v.is_empty() {
        Ok((0.0, 1.0))
    } else {
        // 自适应 = 主峰簇内的 P2~P98：中位 ± 6×MAD（夹 15~80 mm）圈出主峰簇，再取簇内 2%/98% 分位
        let n = v.len();
        let med = v[n / 2];
        let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad = dev[n / 2].max(1e-6);
        let lim = (6.0 * mad).clamp(15.0, 80.0);
        let cluster: Vec<f64> = v.iter().copied().filter(|x| (x - med).abs() <= lim).collect();
        let c = if cluster.len() >= 16 { &cluster } else { &v };
        let l = c[((c.len() - 1) as f64 * 0.02) as usize];
        let hh = c[((c.len() - 1) as f64 * 0.98) as usize];
        Ok((l, hh.max(l + 1e-6)))
    }
}

/// 彩虹色带：t∈[0,1] → 蓝(240°) → 青 → 绿 → 黄 → 橙 → 红(0°)。
fn rainbow(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let h = 240.0f32 * (1.0 - t);
    let hp = h / 60.0;
    let x = 1.0 - (hp % 2.0 - 1.0).abs();
    let (r, g, b) = if hp < 1.0 {
        (1.0, x, 0.0)
    } else if hp < 2.0 {
        (x, 1.0, 0.0)
    } else if hp < 3.0 {
        (0.0, 1.0, x)
    } else if hp < 4.0 {
        (0.0, x, 1.0)
    } else {
        (x, 0.0, 1.0)
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

/// 右侧色带/灰度带图例：竖条（底 = lo，顶 = hi），右侧标上下限（mm）与色带名。
fn colorbar(ui: &mut egui::Ui, height: f32, lo: f64, hi: f64, heat: bool) {
    let h = height.max(80.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(104.0, h), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let bar_w = 18.0;
    let bar = egui::Rect::from_min_size(rect.left_top(), egui::vec2(bar_w, h));
    let steps = 64;
    for k in 0..steps {
        let t0 = k as f32 / steps as f32;
        let t1 = (k + 1) as f32 / steps as f32;
        let (cr, cg, cb) = if heat {
            (
                (255.0 * t0) as u8,
                (255.0 * (1.0 - (t0 - 0.5).abs() * 2.0).max(0.0)) as u8,
                (255.0 * (1.0 - t0)) as u8,
            )
        } else {
            let g = (t0 * 255.0) as u8;
            (g, g, g)
        };
        let y_top = bar.bottom() - t1 * h;
        let y_bot = bar.bottom() - t0 * h;
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(bar.left(), y_top),
                egui::pos2(bar.right(), y_bot),
            ),
            0.0,
            egui::Color32::from_rgb(cr, cg, cb),
        );
    }
    let txt = egui::Color32::from_rgb(70, 70, 80);
    painter.text(
        egui::pos2(bar.right() + 4.0, bar.top()),
        egui::Align2::LEFT_TOP,
        format!("{hi:.1} mm"),
        egui::FontId::monospace(11.0),
        txt,
    );
    painter.text(
        egui::pos2(bar.right() + 4.0, bar.bottom()),
        egui::Align2::LEFT_BOTTOM,
        format!("{lo:.1} mm"),
        egui::FontId::monospace(11.0),
        txt,
    );
    painter.text(
        egui::pos2(bar.right() + 4.0, bar.center().y),
        egui::Align2::LEFT_CENTER,
        if heat { "热力" } else { "灰度" },
        egui::FontId::proportional(11.0),
        txt,
    );
}

/// 原始数值数组 → RGBA（mm = raw*scale + offset；raw=0 无效黑）。`manual=None` 自动 P2~P98。
fn render_raw_u16(
    raw_path: &Path,
    meta_path: Option<&PathBuf>,
    manual: Option<(f64, f64)>,
    heat: bool,
) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    let m: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        meta_path.ok_or_else(|| anyhow::anyhow!("缺元数据 json"))?,
    )?)?;
    let w = m["width"].as_u64().unwrap_or(0) as usize;
    let h = m["height"].as_u64().unwrap_or(0) as usize;
    let scale = m["scale"].as_f64().unwrap_or(0.1);
    let offset = m["offset"].as_f64().unwrap_or(0.0);
    anyhow::ensure!(w > 0 && h > 0, "元数据 width/height 缺失");
    let bytes = std::fs::read(raw_path)?;
    anyhow::ensure!(bytes.len() >= w * h * 2, "u16 数组长度不足");
    let raw: Vec<u16> = bytes
        .chunks_exact(2)
        .take(w * h)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let (lo, hi) = match manual {
        Some((a, b)) => (a.min(b), a.max(b)),
        None => {
            let mut v: Vec<f64> = raw
                .iter()
                .filter(|&&r| r != 0)
                .map(|&r| r as f64 * scale + offset)
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            if v.is_empty() {
                (0.0, 1.0)
            } else {
                let l = v[((v.len() - 1) as f64 * 0.02) as usize];
                let hh = v[((v.len() - 1) as f64 * 0.98) as usize];
                (l, hh.max(l + 1e-6))
            }
        }
    };
    let span = (hi.max(lo + 1e-9) - lo).max(1e-9);
    let mut rgba = vec![0u8; w * h * 4];
    for (i, &r) in raw.iter().enumerate() {
        rgba[i * 4 + 3] = 255;
        if r == 0 {
            continue;
        }
        let v = r as f64 * scale + offset;
        let t = ((v - lo) / span).clamp(0.0, 1.0) as f32;
        let (cr, cg, cb) = if heat {
            (
                (255.0 * t) as u8,
                (255.0 * (1.0 - (t - 0.5).abs() * 2.0).max(0.0)) as u8,
                (255.0 * (1.0 - t)) as u8,
            )
        } else {
            let g = (t * 255.0) as u8;
            (g, g, g)
        };
        rgba[i * 4] = cr;
        rgba[i * 4 + 1] = cg;
        rgba[i * 4 + 2] = cb;
    }
    Ok((w, h, rgba))
}

fn load_mask_u8_tex(ctx: &egui::Context, path: &Path) -> anyhow::Result<egui::TextureHandle> {
    let (w, h, rgba) = render_mask_u8(path)?;
    let color = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    Ok(ctx.load_texture(
        format!("masku8:{}", path.display()),
        color,
        egui::TextureOptions::NEAREST,
    ))
}

/// 原始掩膜（8 字节头 w,h + w×h 个 0/1）→ 黑白 RGBA。
fn render_mask_u8(path: &Path) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    let b = std::fs::read(path)?;
    anyhow::ensure!(b.len() >= 8, "掩膜文件过短");
    let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    let h = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    anyhow::ensure!(w > 0 && h > 0 && b.len() >= 8 + w * h, "掩膜尺寸不符");
    let mut rgba = vec![0u8; w * h * 4];
    for i in 0..w * h {
        let v = if b[8 + i] != 0 { 255 } else { 0 };
        rgba[i * 4] = v;
        rgba[i * 4 + 1] = v;
        rgba[i * 4 + 2] = v;
        rgba[i * 4 + 3] = 255;
    }
    Ok((w, h, rgba))
}

/// 按当前屏幕视图导出点云 3D：同尺寸、同相机、同着色（拟合后=残差着色 + 金色叠加点 + 残差色带）。
#[allow(clippy::type_complexity)]
fn render_cloud_view_png(
    pts: &[[f64; 3]],
    yaw: f32,
    pitch: f32,
    zoom_mul: f32,
    fit: Option<(&[[f64; 3]], &[f32], (f64, f64))>,
    cloud2: Option<&[[f64; 3]]>,
    size: (f32, f32),
) -> anyhow::Result<(usize, usize, Vec<u8>)> {
    let w = (size.0.round() as usize).clamp(200, 2400);
    let h = (size.1.round() as usize).clamp(150, 1600);
    let mut rgba = vec![0u8; w * h * 4];
    for i in 0..w * h {
        rgba[i * 4] = 24;
        rgba[i * 4 + 1] = 24;
        rgba[i * 4 + 2] = 30;
        rgba[i * 4 + 3] = 255;
    }
    if pts.is_empty() {
        return Ok((w, h, rgba));
    }
    let pct = |mut v: Vec<f32>, q: f64| -> f32 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[((v.len() - 1) as f64 * q) as usize]
    };
    let cx = pct(pts.iter().map(|p| p[0] as f32).collect(), 0.5);
    let cy = pct(pts.iter().map(|p| p[1] as f32).collect(), 0.5);
    let cz = pct(pts.iter().map(|p| p[2] as f32).collect(), 0.5);
    let rad = pct(
        pts.iter()
            .map(|p| {
                let (dx, dy, dz) = (p[0] as f32 - cx, p[1] as f32 - cy, p[2] as f32 - cz);
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .collect(),
        0.98,
    )
    .max(1.0);
    let zmin = pct(pts.iter().map(|p| p[2] as f32 - cz).collect(), 0.02);
    let zmax = pct(pts.iter().map(|p| p[2] as f32 - cz).collect(), 0.98);
    let (fw, fh) = (w as f32, h as f32);
    let scale = fw.min(fh) * 0.45 / rad * zoom_mul;
    let (sy_, cy_) = (yaw.sin(), yaw.cos());
    let (sp, cp) = (pitch.sin(), pitch.cos());
    let span = (zmax - zmin).max(1e-6);
    let plot = |p: &[f64; 3], col: [u8; 3], r: i32, rgba: &mut Vec<u8>| {
        let (dx, dy, dz) = (p[0] as f32 - cx, p[1] as f32 - cy, p[2] as f32 - cz);
        let x1 = dx * cy_ - dy * sy_;
        let y1 = dx * sy_ + dy * cy_;
        let z2 = dz * sp - y1 * cp;
        let sx = fw / 2.0 + x1 * scale;
        let sy = fh / 2.0 - z2 * scale;
        let (ix, iy) = (sx.round() as i32, sy.round() as i32);
        for oy in -r..=r {
            for ox in -r..=r {
                let (x, y) = (ix + ox, iy + oy);
                if x >= 0 && x < w as i32 && y >= 0 && y < h as i32 {
                    let idx = (y as usize * w + x as usize) * 4;
                    rgba[idx] = col[0];
                    rgba[idx + 1] = col[1];
                    rgba[idx + 2] = col[2];
                }
            }
        }
    };
    for (i, p) in pts.iter().enumerate() {
        let col: [u8; 3] = match fit {
            Some((_, rd, (rl, rh))) => {
                let r = rd.get(i).copied().unwrap_or(f32::NAN);
                if r.is_finite() {
                    let t = ((r as f64 - rl) / (rh - rl).max(1e-9)).clamp(0.0, 1.0) as f32;
                    rainbow(t)
                } else {
                    [110, 110, 110]
                }
            }
            None => {
                let dz = p[2] as f32 - cz;
                let t = ((dz - zmin) / span).clamp(0.0, 1.0);
                rainbow(t)
            }
        };
        plot(p, col, 1, &mut rgba);
    }
    // 对比阶段点云（浅绿色叠加，同屏幕）
    if let Some(c2) = cloud2 {
        for p in c2 {
            plot(p, [120, 245, 140], 1, &mut rgba);
        }
    }
    if let Some((fitpts, _, (rl, rh))) = fit {
        // 淡青色半透明网格曲面（同屏幕：半透明面片 + 网格线，不画点）
        let nn = 41usize;
        let proj = |p: &[f64; 3]| -> Option<(f32, f32)> {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return None;
            }
            let dx = p[0] as f32 - cx;
            let dy = p[1] as f32 - cy;
            let dz = p[2] as f32 - cz;
            let x1 = dx * cy_ - dy * sy_;
            let y1 = dx * sy_ + dy * cy_;
            let z2 = dz * sp - y1 * cp;
            Some((fw / 2.0 + x1 * scale, fh / 2.0 - z2 * scale))
        };
        let blend = |rgba: &mut Vec<u8>, x: i32, y: i32, col: [u8; 3], a: f32| {
            if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
                return;
            }
            let idx = (y as usize * w + x as usize) * 4;
            for k in 0..3 {
                rgba[idx + k] = (rgba[idx + k] as f32 * (1.0 - a) + col[k] as f32 * a) as u8;
            }
        };
        let fill_poly = |rgba: &mut Vec<u8>, pts: &[(f32, f32); 4]| {
            let mut ymin = f32::MAX;
            let mut ymax = f32::MIN;
            for p in pts {
                ymin = ymin.min(p.1);
                ymax = ymax.max(p.1);
            }
            let y0 = ymin.floor().max(0.0) as i32;
            let y1 = ymax.ceil().min(h as f32 - 1.0) as i32;
            for y in y0..=y1 {
                let yc = y as f32 + 0.5;
                let mut xs: Vec<f32> = Vec::new();
                for k in 0..4 {
                    let a = pts[k];
                    let b = pts[(k + 1) % 4];
                    if (a.1 <= yc && b.1 > yc) || (b.1 <= yc && a.1 > yc) {
                        let t = (yc - a.1) / (b.1 - a.1);
                        xs.push(a.0 + t * (b.0 - a.0));
                    }
                }
                xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut k = 0;
                while k + 1 < xs.len() {
                    let xa = xs[k].round() as i32;
                    let xb = xs[k + 1].round() as i32;
                    for x in xa.max(0)..=xb.min(w as i32 - 1) {
                        blend(rgba, x, y, [150, 228, 236], 34.0 / 255.0);
                    }
                    k += 2;
                }
            }
        };
        let line = |rgba: &mut Vec<u8>, a: (f32, f32), b: (f32, f32)| {
            let n = ((b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil() as i32).max(1);
            for s in 0..=n {
                let t = s as f32 / n as f32;
                let x = (a.0 + (b.0 - a.0) * t).round() as i32;
                let y = (a.1 + (b.1 - a.1) * t).round() as i32;
                blend(rgba, x, y, [130, 226, 232], 185.0 / 255.0);
            }
        };
        if fitpts.len() == nn * nn {
            for i in 0..nn - 1 {
                for j in 0..nn - 1 {
                    let a = proj(&fitpts[i * nn + j]);
                    let b = proj(&fitpts[(i + 1) * nn + j]);
                    let c2 = proj(&fitpts[(i + 1) * nn + j + 1]);
                    let d = proj(&fitpts[i * nn + j + 1]);
                    if let (Some(a), Some(b), Some(c2), Some(d)) = (a, b, c2, d) {
                        fill_poly(&mut rgba, &[a, b, c2, d]);
                    }
                }
            }
            for i in 0..nn {
                for j in 0..nn - 1 {
                    if let (Some(a), Some(b)) =
                        (proj(&fitpts[i * nn + j]), proj(&fitpts[i * nn + j + 1]))
                    {
                        line(&mut rgba, a, b);
                    }
                }
            }
            for i in 0..nn - 1 {
                for j in 0..nn {
                    if let (Some(a), Some(b)) =
                        (proj(&fitpts[i * nn + j]), proj(&fitpts[(i + 1) * nn + j]))
                    {
                        line(&mut rgba, a, b);
                    }
                }
            }
        }
        // 右侧残差色带（与屏幕同位置/同颜色；不放文字）
        let bh = (fh - 24.0).max(40.0);
        let bx = fw - 110.0;
        let _ = (rl, rh);
        let steps = 128usize;
        for k in 0..steps {
            let t0 = k as f32 / steps as f32;
            let y_top = ((12.0 + bh) - ((k + 1) as f32 / steps as f32) * bh) as i32;
            let y_bot = ((12.0 + bh) - t0 * bh) as i32;
            let col = rainbow(t0);
            for yy in y_top.max(0)..y_bot.min(h as i32) {
                for xx in (bx.round() as i32).max(0)..(bx.round() as i32 + 18).min(w as i32) {
                    let idx = (yy as usize * w + xx as usize) * 4;
                    rgba[idx] = col[0];
                    rgba[idx + 1] = col[1];
                    rgba[idx + 2] = col[2];
                }
            }
        }
    }
    Ok((w, h, rgba))
}

/// trace 目录的文件指纹：`(文件数, 最新 mtime 纳秒)`。
///
/// 用来回答"这个目录里的阶段文件还在长吗"。后端一个阶段会写 2~3 个文件，
/// 采集期间每 2 秒重扫一次就能把新出现的阶段补进列表。
fn dir_fingerprint(dir: &Path) -> (usize, u128) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut n = 0usize;
    let mut newest = 0u128;
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        n += 1;
        if let Ok(md) = e.metadata() {
            if let Ok(t) = md.modified() {
                if let Ok(d) = t.duration_since(std::time::UNIX_EPOCH) {
                    newest = newest.max(d.as_nanos());
                }
            }
        }
    }
    (n, newest)
}

fn load_cloud_xyz(path: &Path) -> anyhow::Result<Vec<[f64; 3]>> {
    let b = std::fs::read(path)?;
    let mut out = Vec::with_capacity(b.len() / 12);
    for c in b.chunks_exact(12) {
        let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 * 1000.0;
        let y = f32::from_le_bytes([c[4], c[5], c[6], c[7]]) as f64 * 1000.0;
        let z = f32::from_le_bytes([c[8], c[9], c[10], c[11]]) as f64 * 1000.0;
        if x.is_finite() && y.is_finite() && z.is_finite() {
            out.push([x, y, z]);
        }
    }
    Ok(out)
}

fn load_tex(ctx: &egui::Context, path: &Path) -> anyhow::Result<egui::TextureHandle> {
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    reader.no_limits();
    let img = reader.decode()?;
    let img = img.thumbnail(2048, 2048);
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
    Ok(ctx.load_texture(
        format!("trace:{}", path.display()),
        color,
        egui::TextureOptions::LINEAR,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_dir_is_safe() {
        let mut v = TraceView::new();
        let dir = std::env::temp_dir().join(format!("tv_empty_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        v.rescan(&dir, false);
        assert!(v.dirs.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stages_are_grouped_by_stem() {
        let mut v = TraceView::new();
        let dir = std::env::temp_dir().join(format!("tv_stages_{}", std::process::id()));
        let _ = std::fs::create_dir_all(dir.join("trace_1_32single"));
        for f in ["step_01_raw.png", "step_01_raw.json", "step_02_seg.png"] {
            std::fs::write(dir.join("trace_1_32single").join(f), b"x").unwrap();
        }
        v.rescan(&dir, false);
        assert_eq!(v.dirs.len(), 1);
        assert_eq!(v.stages.len(), 2);
        assert_eq!(v.stages[0].name, "step_01_raw");
        assert!(v.stages[0].png.is_some() && v.stages[0].json.is_some());
        assert_eq!(v.stages[1].name, "step_02_seg");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 后端异步落盘：目录先出现、阶段文件随后陆续写进来。
    ///
    /// 这条守的是"新建目录后立刻采集，界面只显示半截阶段图"那个 bug——
    /// 目录集合没变、但文件变多时必须重扫，且没变化时不该每 2 秒白重扫一次。
    #[test]
    fn rescan_picks_up_files_written_later() {
        let base = std::env::temp_dir().join(format!(
            "tv_late_{}_{}",
            std::process::id(),
            crate::public::utils::now_stamp()
        ));
        let trace = base.join("trace_视位1_单视位离线_初始");
        std::fs::create_dir_all(&trace).unwrap();
        std::fs::write(trace.join("meta.json"), b"{}").unwrap();
        let mut v = TraceView::new();
        assert!(v.rescan(&base, false), "第一次扫到新目录要重扫");
        assert_eq!(v.stages.len(), 0, "只有 meta.json 时还没有阶段");

        std::fs::write(trace.join("step_01_raw_原始帧.json"), b"{}").unwrap();
        assert!(
            v.rescan(&base, false),
            "目录集合没变、但文件变多了，也必须重扫"
        );
        assert_eq!(v.stages.len(), 1);
        assert_eq!(v.stages[0].name, "step_01_raw_原始帧");

        assert!(!v.rescan(&base, false), "内容没变时不该反复重扫");
        assert!(v.rescan(&base, true), "「刷新」要强制重扫");
        let _ = std::fs::remove_dir_all(&base);
    }
}
