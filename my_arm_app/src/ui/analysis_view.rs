//! 页签 C：分析图表（期 4）。
//!
//! # 两档
//!
//! - **C1**：列出 `realtime_record/` 里 `analysis` 产出的 PNG（总图 + 分列图），点击显示。
//! - **C2**：直接读 `record_*.json` 画交互曲线（关节实测/指令、末端位姿）。
//!
//! # 为什么 C2 直接读记录，不等 `analysis` 导出
//!
//! 附录 N §7.1 原计划"analysis 导出曲线 JSON 再画"，但 `record_*.json` 的
//! `points[].{t, joint_rad, joint_cmd_rad, pose_mm_deg}` 已经是全部原始量，
//! 派生量（速度、跟踪滞后）前端差分就能算；多一道导出只会多一处会不一致的中间文件。
//! 所以这里只读记录，`analysis` 一行不改。
//!
//! # 大图
//!
//! `analysis` 的总图可以到 8000×8000（见 `analysis/plot_common.rs` 注释）。直接当纹理
//! 上传是 8000²×4 ≈ 245 MB，必然爆显存；这里先缩到 ≤2048 再上传。

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};

/// 上传纹理前的最长边。2048²×4 ≈ 16 MB，任何集显都不会皱眉。
const MAX_TEXTURE_SIDE: u32 = 2048;
/// 页签内解码的上限（像素数）。`analysis` 总图实测 42000×8000 = 3.36 亿像素：
/// 解码要 15 s、峰值 1.3 GB，缩到 2048 宽后高度只剩 390，细节全丢。
/// 超过这个数就不在页签里解，交给系统看图器。
const MAX_DECODE_PIXELS: u64 = 80_000_000;
/// 目录重新扫描的间隔（新记录/新图落盘后不用重启前端）。
const RESCAN_EVERY: std::time::Duration = std::time::Duration::from_secs(3);

/// PNG 太大，页签内不显示（不是错误，是策略）。
#[derive(Debug)]
struct TooLarge {
    w: u32,
    h: u32,
}

impl std::fmt::Display for TooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "图太大（{}×{}），缩进窗口会糊成一条线；用系统看图器打开可平移缩放到细节",
            self.w, self.h
        )
    }
}

impl std::error::Error for TooLarge {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKind {
    Curves,
    Images,
}

struct RecordEntry {
    path: PathBuf,
    name: String,
    modified: SystemTime,
}

struct Channel {
    name: String,
    unit: &'static str,
    values: Vec<f64>,
}

struct Loaded {
    t: Vec<f64>,
    channels: Vec<Channel>,
}

pub struct AnalysisView {
    dir: PathBuf,
    records: Vec<RecordEntry>,
    pngs: Vec<PathBuf>,
    scan_at: Instant,
    view: ViewKind,
    selected_record: usize,
    loaded: Option<Loaded>,
    visible: Vec<bool>,
    selected_png: usize,
    png_texture: Option<(PathBuf, egui::TextureHandle)>,
    error: Option<String>,
    load_ms: f64,
}

impl AnalysisView {
    pub fn new(dir: PathBuf) -> Self {
        let mut s = Self {
            dir,
            records: Vec::new(),
            pngs: Vec::new(),
            scan_at: Instant::now() - RESCAN_EVERY,
            view: ViewKind::Curves,
            selected_record: 0,
            loaded: None,
            visible: Vec::new(),
            selected_png: 0,
            png_texture: None,
            error: None,
            load_ms: 0.0,
        };
        s.rescan();
        s
    }

    /// 扫目录：`record_*.json` 与 `*.png`，按修改时间倒序。
    fn rescan(&mut self) {
        self.scan_at = Instant::now();
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            self.error = Some(format!("读不到记录目录：{}", self.dir.display()));
            return;
        };
        let mut records = Vec::new();
        let mut pngs: Vec<(PathBuf, SystemTime)> = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if name.starts_with("record_") && name.ends_with(".json") {
                records.push(RecordEntry {
                    path: p,
                    name,
                    modified,
                });
            } else if name.ends_with(".png") {
                pngs.push((p, modified));
            }
        }
        records.sort_by(|a, b| b.modified.cmp(&a.modified));
        pngs.sort_by(|a, b| b.1.cmp(&a.1));
        self.records = records;
        self.pngs = pngs.into_iter().map(|(p, _)| p).collect();
        if self.selected_record >= self.records.len() {
            self.selected_record = 0;
        }
        if self.selected_png >= self.pngs.len() {
            self.selected_png = 0;
        }
    }

    fn ensure_loaded(&mut self) {
        if self.loaded.is_some() || self.records.is_empty() {
            return;
        }
        self.load_selected();
    }

    fn load_selected(&mut self) {
        let Some(entry) = self.records.get(self.selected_record) else {
            return;
        };
        let t0 = Instant::now();
        match load_record(&entry.path) {
            Ok(loaded) => {
                self.visible = default_visible(loaded.channels.len());
                self.loaded = Some(loaded);
                self.error = None;
                self.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            Err(e) => {
                self.loaded = None;
                self.error = Some(format!("{}：{e:#}", entry.name));
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        if self.scan_at.elapsed() >= RESCAN_EVERY {
            self.rescan();
        }
        self.ensure_loaded();

        egui::SidePanel::left("analysis_list")
            .resizable(true)
            .default_width(290.0)
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(self.view == ViewKind::Curves, "曲线")
                        .clicked()
                    {
                        self.view = ViewKind::Curves;
                    }
                    if ui
                        .selectable_label(self.view == ViewKind::Images, "分析图")
                        .clicked()
                    {
                        self.view = ViewKind::Images;
                    }
                    if ui.small_button("刷新").clicked() {
                        self.rescan();
                    }
                });
                ui.separator();
                match self.view {
                    ViewKind::Curves => self.record_list(ui),
                    ViewKind::Images => self.png_list(ui),
                }
            });

        egui::CentralPanel::default().show_inside(ui, |ui| match self.view {
            ViewKind::Curves => self.curves(ui),
            ViewKind::Images => self.image_view(ui),
        });
    }

    fn record_list(&mut self, ui: &mut egui::Ui) {
        if self.records.is_empty() {
            ui.weak(format!("{} 下没有 record_*.json", self.dir.display()));
            return;
        }
        // 循环里只记下标，点完再加载（`load_selected` 要 `&mut self`，不能边迭代边调）
        let mut pick = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (i, r) in self.records.iter().enumerate() {
                let label = format!("{}（{}）", r.name, ago(r.modified));
                if ui.selectable_label(self.selected_record == i, label).clicked() {
                    pick = Some(i);
                }
            }
        });
        if let Some(i) = pick {
            self.selected_record = i;
            self.loaded = None;
            self.load_selected();
        }
    }

    fn png_list(&mut self, ui: &mut egui::Ui) {
        if self.pngs.is_empty() {
            ui.weak("目录下没有 PNG（先跑 `8 数据分析`）");
            return;
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (i, p) in self.pngs.iter().enumerate() {
                let name = p.file_name().unwrap_or_default().to_string_lossy();
                if ui.selectable_label(self.selected_png == i, name.as_ref()).clicked() {
                    self.selected_png = i;
                    self.png_texture = None;
                }
            }
        });
    }

    fn curves(&mut self, ui: &mut egui::Ui) {
        let Some(loaded) = &self.loaded else {
            if let Some(e) = &self.error {
                ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
            } else {
                ui.weak("左侧选一条记录");
            }
            return;
        };
        ui.horizontal_wrapped(|ui| {
            ui.weak(format!(
                "{} 点，{} 个通道，加载 {:.0} ms",
                loaded.t.len(),
                loaded.channels.len(),
                self.load_ms
            ));
            if ui.small_button("全选").clicked() {
                self.visible.iter_mut().for_each(|v| *v = true);
            }
            if ui.small_button("全不选").clicked() {
                self.visible.iter_mut().for_each(|v| *v = false);
            }
        });
        ui.separator();

        // 通道勾选（按组：实测 / 指令 / 末端）
        ui.horizontal_wrapped(|ui| {
            for (i, ch) in loaded.channels.iter().enumerate() {
                let checked = self.visible.get(i).copied().unwrap_or(false);
                let mut on = checked;
                if ui.checkbox(&mut on, &ch.name).changed() {
                    if let Some(v) = self.visible.get_mut(i) {
                        *v = on;
                    }
                }
            }
        });
        ui.separator();

        let t = &loaded.t;
        let height = (ui.available_height() - 8.0).max(160.0);
        Plot::new("analysis_curves")
            .legend(Legend::default())
            .height(height)
            .show(ui, |plot_ui| {
                for (i, ch) in loaded.channels.iter().enumerate() {
                    if !self.visible.get(i).copied().unwrap_or(false) {
                        continue;
                    }
                    let pts: Vec<[f64; 2]> = t
                        .iter()
                        .zip(ch.values.iter())
                        .filter(|(_, v)| v.is_finite())
                        .map(|(x, y)| [*x, *y])
                        .collect();
                    if pts.len() < 2 {
                        continue;
                    }
                    let name = format!("{}（{}）", ch.name, ch.unit);
                    plot_ui.line(Line::new(name, PlotPoints::from(pts)).width(1.4_f32));
                }
            });
    }

    fn image_view(&mut self, ui: &mut egui::Ui) {
        let Some(path) = self.pngs.get(self.selected_png).cloned() else {
            ui.weak("左侧选一张图（先跑 `8 数据分析` 生成 PNG）");
            return;
        };
        let need = !matches!(&self.png_texture, Some((p, _)) if p == &path);
        if need {
            match load_png_texture(ui.ctx(), &path) {
                Ok(tex) => {
                    self.png_texture = Some((path.clone(), tex));
                    self.error = None;
                }
                Err(e) => {
                    self.error = Some(match e.downcast_ref::<TooLarge>() {
                        Some(t) => t.to_string(),
                        None => format!("{}：{e:#}", path.display()),
                    });
                    self.png_texture = None;
                }
            }
        }
        if let Some((_, tex)) = &self.png_texture {
            let size = tex.size_vec2();
            let avail = ui.available_size();
            let scale = (avail.x / size.x).min(avail.y / size.y).min(1.0);
            ui.add(
                egui::Image::new(egui::load::SizedTexture::new(tex.id(), size * scale))
                    .max_width(avail.x),
            );
        } else if let Some(e) = &self.error {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
            if e.starts_with("图太大") && ui.button("用系统看图器打开").clicked() {
                open_with_system(&path);
            }
        }
    }
}

/// 默认勾选：关节实测 J1~J6（0..6）与末端 X/Y/Z（12..15）。
fn default_visible(n: usize) -> Vec<bool> {
    (0..n)
        .map(|i| i < 6 || (12..15).contains(&i))
        .collect()
}

/// 读 `record_*.json`（schema 2）→ 时间轴 + 18 个通道。
fn load_record(path: &Path) -> anyhow::Result<Loaded> {
    let text = std::fs::read_to_string(path)?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    let pts = v
        .get("points")
        .and_then(|p| p.as_array())
        .ok_or_else(|| anyhow::anyhow!("不是记录文件（缺 points）"))?;

    let n = pts.len();
    let mut t = Vec::with_capacity(n);
    let mut channels: Vec<Channel> = Vec::with_capacity(18);
    for k in 1..=6 {
        channels.push(Channel {
            name: format!("实测 J{k}"),
            unit: "°",
            values: Vec::with_capacity(n),
        });
    }
    for k in 1..=6 {
        channels.push(Channel {
            name: format!("指令 J{k}"),
            unit: "°",
            values: Vec::with_capacity(n),
        });
    }
    for name in ["X", "Y", "Z"] {
        channels.push(Channel {
            name: format!("末端 {name}"),
            unit: "mm",
            values: Vec::with_capacity(n),
        });
    }
    for name in ["RX", "RY", "RZ"] {
        channels.push(Channel {
            name: format!("末端 {name}"),
            unit: "°",
            values: Vec::with_capacity(n),
        });
    }

    for p in pts {
        t.push(p.get("t").and_then(|x| x.as_f64()).unwrap_or(f64::NAN));
        let meas = p.get("joint_rad").and_then(|x| x.as_array());
        let cmd = p.get("joint_cmd_rad").and_then(|x| x.as_array());
        let pose = p.get("pose_mm_deg").and_then(|x| x.as_array());
        for k in 0..6 {
            let m = meas
                .and_then(|a| a.get(k))
                .and_then(|x| x.as_f64())
                .map(f64::to_degrees)
                .unwrap_or(f64::NAN);
            let c = cmd
                .and_then(|a| a.get(k))
                .and_then(|x| x.as_f64())
                .map(f64::to_degrees)
                .unwrap_or(f64::NAN);
            channels[k].values.push(m);
            channels[6 + k].values.push(c);
        }
        for k in 0..3 {
            channels[12 + k].values.push(
                pose.and_then(|a| a.get(k))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(f64::NAN),
            );
            channels[15 + k].values.push(
                pose.and_then(|a| a.get(3 + k))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(f64::NAN),
            );
        }
    }
    Ok(Loaded { t, channels })
}

/// 加载 PNG → 缩小到 ≤2048 → 纹理。
fn load_png_texture(
    ctx: &egui::Context,
    path: &Path,
) -> anyhow::Result<egui::TextureHandle> {
    // 先只读 PNG 头拿尺寸（几百字节），再决定要不要解码
    let (w, h) = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_dimensions()?;
    if (w as u64) * (h as u64) > MAX_DECODE_PIXELS {
        return Err(anyhow::Error::new(TooLarge { w, h }));
    }
    // `analysis` 的总图可以到 18000×8000；`image` 默认 Limits 在解码前就会报
    // "Memory limit exceeded"（前端实测）。64 位进程扛得住 576 MB，解完立刻缩到
    // ≤2048 再上传纹理，峰值内存只在这一步。
    let mut reader = image::ImageReader::open(path)?.with_guessed_format()?;
    reader.no_limits();
    let img = reader.decode()?;
    let img = img.thumbnail(MAX_TEXTURE_SIDE, MAX_TEXTURE_SIDE);
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let color = egui::ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        rgba.as_raw(),
    );
    Ok(ctx.load_texture(
        format!("png:{}", path.display()),
        color,
        egui::TextureOptions::LINEAR,
    ))
}

/// 交给系统默认看图器（`start` + 路径）。
fn open_with_system(path: &Path) {
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", &path.display().to_string()])
        .spawn();
}

fn ago(t: SystemTime) -> String {
    let secs = SystemTime::now()
        .duration_since(t)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if secs < 60 {
        format!("{secs} 秒前")
    } else if secs < 3600 {
        format!("{} 分钟前", secs / 60)
    } else if secs < 86_400 {
        format!("{} 小时前", secs / 3600)
    } else {
        format!("{} 天前", secs / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 记录解析：18 个通道、时间轴与点数一致、关节角度从弧度转成度。
    #[test]
    fn record_is_parsed_into_channels() {
        let dir = std::env::temp_dir().join(format!("av_rec_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("record_test.json");
        std::fs::write(
            &p,
            r#"{"schema":2,"points":[
                {"t":0.0,"joint_rad":[0,0,0,0,0,0],"joint_cmd_rad":[0,0,0,0,0,0],"pose_mm_deg":[1,2,3,4,5,6]},
                {"t":0.008,"joint_rad":[1.0,0,0,0,0,0],"joint_cmd_rad":[1.1,0,0,0,0,0],"pose_mm_deg":[1,2,3,4,5,6]}
            ]}"#,
        )
        .unwrap();
        let loaded = load_record(&p).unwrap();
        assert_eq!(loaded.t.len(), 2);
        assert_eq!(loaded.channels.len(), 18);
        assert!((loaded.channels[0].values[1] - 1.0f64.to_degrees()).abs() < 1e-9);
        assert!((loaded.channels[6].values[1] - 1.1f64.to_degrees()).abs() < 1e-9);
        assert_eq!(loaded.channels[12].values[0], 1.0);
        assert_eq!(loaded.channels[15].values[0], 4.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 默认勾选：实测 6 个 + 末端 X/Y/Z 3 个。
    #[test]
    fn default_visible_is_meas_and_xyz() {
        let v = default_visible(18);
        assert_eq!(v.len(), 18);
        assert!(v[..6].iter().all(|b| *b));
        assert!(v[6..12].iter().all(|b| !*b));
        assert_eq!(v[12..15], [true, true, true]);
        assert!(!v[15]);
    }

    /// 真实记录：确认 1272 点这种规模能读、耗时在可接受范围。
    #[test]
    #[ignore = "需要 realtime_record 下有真实记录"]
    fn real_record_loads() {
        let dir = std::path::Path::new("realtime_record");
        let f = std::fs::read_dir(dir)
            .expect("没有 realtime_record 目录")
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().starts_with("record_"))
                    .unwrap_or(false)
                    && p.extension().map(|e| e == "json").unwrap_or(false)
            })
            .expect("没有 record_*.json");
        let t0 = Instant::now();
        let loaded = load_record(&f).unwrap();
        println!(
            "{}：{} 点，{} 通道，{:.1} ms",
            f.display(),
            loaded.t.len(),
            loaded.channels.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        assert!(loaded.t.len() > 100);
        assert_eq!(loaded.channels.len(), 18);
    }

    /// headless 跑页签 C 三帧：真实目录 + 真实记录 + egui_plot，确认布局不 panic。
    ///
    /// 这一测能抓到 `SidePanel::show_inside` / `CentralPanel::show_inside` 嵌套、
    /// `Plot` 的 id 冲突、以及空目录/空记录时的早退分支。
    #[test]
    fn ui_renders_without_panic() {
        let ctx = egui::Context::default();
        let dir = std::env::current_dir().unwrap().join("realtime_record");
        let mut view = AnalysisView::new(dir);
        for _ in 0..3 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| view.ui(ui));
            });
        }
    }

    /// 大 PNG：`analysis` 的总图（42000×8000）必须在解码前就被判定为 TooLarge，
    /// 不能先解到 1.3 GB 才发现显示不了。
    #[test]
    #[ignore = "需要 realtime_record 下有 analysis 产出的大 PNG"]
    fn big_png_is_rejected_before_decode() {
        let p = std::path::Path::new("realtime_record/record_261203203317_plan_3.png");
        if !p.exists() {
            println!("没有样本图，跳过");
            return;
        }
        let err = match load_png_texture(&egui::Context::default(), p) {
            Ok(_) => panic!("42000×8000 不该解码成功"),
            Err(e) => e,
        };
        let t = err
            .downcast_ref::<TooLarge>()
            .expect("42000×8000 应判定为 TooLarge");
        println!("判定为：{t}");
        assert!((t.w as u64) * (t.h as u64) > MAX_DECODE_PIXELS);
    }
}
