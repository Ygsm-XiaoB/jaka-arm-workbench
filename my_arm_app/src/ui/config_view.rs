//! 页签「参数配置」：把 `config.json` 的全部键列成可编辑的表，保存回文件。
//!
//! # 为什么按 JSON 展平、而不是照抄一遍配置结构
//!
//! `AppConfig` 有 232 个叶子键、嵌套 5 层。在这里再抄一份字段表，等于把"配置结构"
//! 维护两个地方——`config.rs` 加一个键，这里就少一行，而少的那一行不会报错，
//! 只会让用户"看不见某个参数"。
//!
//! 所以本页签以**磁盘上 `config.json` 的实际内容**为准：读到什么键就列什么键，
//! 值类型也从 JSON 判（bool / 数字 / 字符串 / 数组 / null）。配置结构增删字段时这里自动跟随。
//!
//! # 写回前先过类型校验
//!
//! 保存前用 `serde_json::from_value::<AppConfig>` 走一遍生产端的反序列化：
//! 类型不匹配（把 `frames` 写成 `20.5`、把 `global_scale` 写成字符串、把数字写成空）
//! **不落盘**，只在状态栏报错。否则写坏了 `config.json`，后端下次启动会回退内置默认值，
//! 现场参数就那样静默丢了。
//!
//! 写回之后不需要重启后端：`app` 每条命令开始前 `reload_if_changed()`（附录 N §8.2）。
//!
//! # 数字的整数/浮点之分
//!
//! 反序列化目标是 `usize` / `f64` 两种，`20.0` 进不了 `usize`。所以数字一律按**文本形态**
//! 决定写回成整数还是浮点：`20` → 整数，`20.0` → 浮点。编辑缓冲的初值取原始 JSON 文本，
//! 因此"不改就不动"（幂等）。

use std::path::{Path, PathBuf};

use eframe::egui;
use serde_json::Value;

use crate::ui::config_hints;

/// 类型列的固定宽度；值列按视口宽度取比例（见 `ui()` 里的 `value_w`）。
const TYPE_W: f32 = 64.0;
/// 键名列的宽度区间：屏幕上只显示末级字段，所以取原来的 3/4 再夹在这个范围里。
const KEY_W_MIN: f32 = 160.0;
const KEY_W_MAX: f32 = 560.0;

/// 一个叶子键的编辑状态。
struct Row {
    path: String,
    /// 末级键名（屏幕上只显示这一段，完整路径留给悬停提示）。
    leaf: String,
    /// 缩进档数 = 路径段数 − 1：`vision.calib_done` 是 1、`vision.camera.addr` 是 2。
    depth: usize,
    hint: &'static str,
    kind: Kind,
    /// 类型列的文字（`整数` / `浮点` / `布尔` / `字符串` / `数组` / `空`）。
    /// 与 `Kind` 分开：`Kind::Num` 同时覆盖整数与浮点，写回时的区别就在这里。
    type_text: &'static str,
    /// 编辑缓冲：**唯一真源**，`doc` 里的值由它解析得来。
    buf: String,
    /// 上次解析失败的原因（行尾红字）。
    error: Option<String>,
}

/// 叶子键的值类型（决定用哪种编辑控件、以及怎么解析缓冲）。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bool,
    Num,
    Str,
    Arr,
    Null,
}

/// 类型列的文字。整数与浮点分开：两者都进 `Kind::Num`，但写回的文件形态不同。
fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Bool(_) => "布尔",
        Value::Number(n) if n.is_i64() || n.is_u64() => "整数",
        Value::Number(_) => "浮点",
        Value::String(_) => "字符串",
        Value::Array(_) => "数组",
        Value::Null => "空",
        Value::Object(_) => "对象",
    }
}

impl Kind {
    fn of(v: &Value) -> Self {
        match v {
            Value::Bool(_) => Kind::Bool,
            Value::Number(_) => Kind::Num,
            Value::String(_) => Kind::Str,
            Value::Array(_) => Kind::Arr,
            Value::Object(_) => Kind::Arr, // 展平不会产生，兜底
            Value::Null => Kind::Null,
        }
    }

    /// JSON 值的显示文本（编辑缓冲的初值）。
    fn text(v: &Value) -> String {
        match v {
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            Value::String(s) => s.clone(),
            Value::Array(a) => a
                .iter()
                .map(|x| match x {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect::<Vec<_>>()
                .join(", "),
            Value::Null => String::new(),
            Value::Object(_) => v.to_string(),
        }
    }
}

/// 按缓冲文本解析出 JSON 值。`Err` 是给人看的短句。
fn parse_value(kind: Kind, buf: &str) -> Result<Value, String> {
    let t = buf.trim();
    match kind {
        Kind::Bool => match t.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(Value::Bool(true)),
            "false" | "0" => Ok(Value::Bool(false)),
            _ => Err("需要 true / false".to_string()),
        },
        Kind::Num => parse_num(t),
        Kind::Str => Ok(Value::String(buf.to_string())),
        Kind::Arr => parse_list(t),
        Kind::Null => {
            if t.is_empty() {
                Ok(Value::Null)
            } else if t.starts_with('[') {
                parse_list(t)
            } else if let Ok(v) = parse_num(t) {
                Ok(v)
            } else if let Ok(v) = serde_json::from_str::<Value>(t) {
                Ok(v)
            } else {
                Ok(Value::String(buf.to_string()))
            }
        }
    }
}

/// 单个数字：整数字面量写成整数，否则写成浮点（见文件头"整数/浮点之分"）。
fn parse_num(t: &str) -> Result<Value, String> {
    if let Ok(i) = t.parse::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    t.parse::<f64>()
        .map(|v| serde_json::json!(v))
        .map_err(|_| format!("「{t}」不是数字"))
}

/// 数组：`1, 2, 3` 的紧凑写法，或整段 JSON 数组。空 = null。
fn parse_list(t: &str) -> Result<Value, String> {
    if t.is_empty() {
        return Ok(Value::Null);
    }
    if t.starts_with('[') {
        return serde_json::from_str::<Value>(t).map_err(|e| format!("JSON 解析失败：{e}"));
    }
    let mut out: Vec<Value> = Vec::new();
    for token in t.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        out.push(parse_num(token)?);
    }
    if out.is_empty() {
        return Ok(Value::Null);
    }
    Ok(Value::Array(out))
}

/// 按 `a.b.c` 定位并写入。路径不存在时返回 false（不新增键）。
fn set_at(doc: &mut Value, path: &str, value: Value) -> bool {
    let parts: Vec<&str> = path.split('.').collect();
    let mut cur = doc;
    for part in &parts[..parts.len() - 1] {
        match cur.get_mut(*part) {
            Some(next) => cur = next,
            None => return false,
        }
    }
    match cur.get_mut(parts[parts.len() - 1]) {
        Some(slot) => {
            *slot = value;
            true
        }
        None => false,
    }
}

/// 把 JSON 展平成 `(路径, 值)`，只收叶子。
fn flatten(value: &Value, prefix: &str, out: &mut Vec<(String, Value)>) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(v, &path, out);
            }
        }
        other => out.push((prefix.to_string(), other.clone())),
    }
}

pub struct ConfigView {
    /// 配置文件绝对路径（`MY_ARM_APP_CONFIG` > `<cwd>/config.json`）。
    path: PathBuf,
    /// 编辑中的整份配置。保存时原样写盘。
    doc: Value,
    rows: Vec<Row>,
    dirty: bool,
    filter: String,
    /// 状态栏文字 + 是否错误。
    status: Option<(String, bool)>,
    /// 载入来源的说明（从哪个路径读的、读了几个键）。
    loaded: String,
}

impl ConfigView {
    pub fn new(cwd: &Path) -> Self {
        let path = resolve_path(cwd);
        let mut me = Self {
            path,
            doc: Value::Null,
            rows: Vec::new(),
            dirty: false,
            filter: String::new(),
            status: None,
            loaded: String::new(),
        };
        me.load();
        me
    }

    /// 从磁盘重读（放弃未保存的修改）。
    fn load(&mut self) {
        let text = match std::fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) => {
                self.status = Some((format!("读取 {} 失败：{e}", self.path.display()), true));
                return;
            }
        };
        let doc: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                self.status = Some((format!("{} 不是合法 JSON：{e}", self.path.display()), true));
                return;
            }
        };
        let mut flat = Vec::new();
        flatten(&doc, "", &mut flat);
        self.rows = flat
            .into_iter()
            .map(|(path, value)| Row {
                leaf: path.rsplit('.').next().unwrap_or(&path).to_string(),
                depth: path.matches('.').count(),
                hint: config_hints::hint(&path),
                kind: Kind::of(&value),
                type_text: type_name(&value),
                buf: Kind::text(&value),
                error: None,
                path,
            })
            .collect();
        self.doc = doc;
        self.dirty = false;
        self.loaded = format!("{} 个键", self.rows.len());
        self.status = Some((format!("已载入 {}", self.path.display()), false));
    }

    /// 把第 `i` 行的缓冲解析进 `doc`。返回是否成功。
    fn apply_row(&mut self, i: usize) -> bool {
        let (path, kind, buf) = (
            self.rows[i].path.clone(),
            self.rows[i].kind,
            self.rows[i].buf.clone(),
        );
        match parse_value(kind, &buf) {
            Ok(v) => {
                // 类型列跟着当前缓冲走：`20` 改成 `20.5` 之后就该显示「浮点」
                self.rows[i].type_text = type_name(&v);
                let ok = set_at(&mut self.doc, &path, v);
                self.rows[i].error = if ok {
                    None
                } else {
                    Some("路径不存在".to_string())
                };
                ok
            }
            Err(e) => {
                self.rows[i].error = Some(e);
                false
            }
        }
    }

    /// 全部行先过一遍解析，再校验类型、写盘。
    fn save(&mut self) {
        let mut bad: Vec<String> = Vec::new();
        for i in 0..self.rows.len() {
            if !self.apply_row(i) {
                let row = &self.rows[i];
                bad.push(format!(
                    "{}（{}）",
                    row.path,
                    row.error.as_deref().unwrap_or("无法解析")
                ));
            }
        }
        if !bad.is_empty() {
            let head: Vec<&str> = bad.iter().take(4).map(String::as_str).collect();
            self.status = Some((
                format!(
                    "有 {} 个值填错了，未写盘：{}{}",
                    bad.len(),
                    head.join("；"),
                    if bad.len() > head.len() { " …" } else { "" }
                ),
                true,
            ));
            return;
        }
        // 生产端的反序列化先过一遍：类型对不上就不落盘（见文件头）。
        if let Err(e) = serde_json::from_value::<crate::config::AppConfig>(self.doc.clone()) {
            self.status = Some((format!("配置校验失败（未写盘）：{e}"), true));
            return;
        }
        let text = match serde_json::to_string_pretty(&self.doc) {
            Ok(t) => t,
            Err(e) => {
                self.status = Some((format!("序列化失败：{e}"), true));
                return;
            }
        };
        match std::fs::write(&self.path, format!("{text}\n")) {
            Ok(()) => {
                self.dirty = false;
                self.status = Some((
                    format!(
                        "已保存到 {}（后端在下一条命令前自动重载）",
                        self.path.display()
                    ),
                    false,
                ));
            }
            Err(e) => {
                self.status = Some((format!("写入 {} 失败：{e}", self.path.display()), true));
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        // 配置页统一白底黑字：这套样式只作用于本 ui（写时复制），不影响其它页签；
        // `override_text_color` 把 `weak()` 那种浅灰也压成纯黑，说明列不再是浅色。
        let mut visuals = egui::Visuals::light();
        visuals.override_text_color = Some(egui::Color32::BLACK);
        ui.style_mut().visuals = visuals;
        ui.painter().rect_filled(
            ui.available_rect_before_wrap(),
            0.0,
            egui::Color32::WHITE,
        );
        ui.horizontal_wrapped(|ui| {
            ui.strong("配置文件");
            ui.monospace(self.path.display().to_string());
            ui.label(format!("（{}）", self.loaded));
            ui.separator();
            if ui
                .button("重新载入")
                .on_hover_text("放弃未保存的修改，从磁盘重读")
                .clicked()
            {
                self.load();
            }
            let save_btn = egui::Button::new(
                egui::RichText::new("保存到文件").color(egui::Color32::WHITE),
            )
            .fill(egui::Color32::from_rgb(40, 110, 190));
            if ui.add(save_btn).clicked() {
                self.save();
            }
            if self.dirty {
                ui.colored_label(egui::Color32::from_rgb(220, 170, 60), "● 有未保存的修改");
            }
            ui.separator();
            ui.label("过滤");
            ui.add(
                egui::TextEdit::singleline(&mut self.filter)
                    .desired_width(220.0)
                    .hint_text("键名或说明，如 depth / 速度"),
            );
            if ui.button("清除").clicked() {
                self.filter.clear();
            }
        });
        if let Some((text, is_err)) = &self.status {
            let color = if *is_err {
                egui::Color32::from_rgb(220, 90, 90)
            } else {
                egui::Color32::from_rgb(80, 170, 110)
            };
            ui.colored_label(color, text);
        }
        ui.separator();

        let filter = self.filter.trim().to_lowercase();
        let mut changed: Vec<usize> = Vec::new();

        // 三级分组：一级 = 路径首段（`vision`），二级 = 第二段（`camera`），三级 = 第三段（`depth`）。
        // 只有该段下面是对象时才成组；叶子行只显示末级名，层级靠缩进表示。
        struct G3 {
            name: String,
            rows: Vec<usize>,
        }
        struct G2 {
            name: String,
            /// 挂在二级组下的叶子（路径三段）。
            direct: Vec<usize>,
            subs: Vec<G3>,
        }
        struct G1 {
            name: String,
            /// 直接挂在一级下的叶子（路径只有两段）。
            direct: Vec<usize>,
            subs: Vec<G2>,
        }
        /// 组内叶子总数（含下级）。
        fn count1(g: &G1) -> usize {
            g.direct.len()
                + g.subs
                    .iter()
                    .map(|s| s.direct.len() + s.subs.iter().map(|t| t.rows.len()).sum::<usize>())
                    .sum::<usize>()
        }
        fn count2(g: &G2) -> usize {
            g.direct.len() + g.subs.iter().map(|t| t.rows.len()).sum::<usize>()
        }
        let mut groups: Vec<G1> = Vec::new();
        for (i, row) in self.rows.iter().enumerate() {
            if !filter.is_empty()
                && !row.path.to_lowercase().contains(&filter)
                && !row.hint.to_lowercase().contains(&filter)
            {
                continue;
            }
            let segs: Vec<&str> = row.path.split('.').collect();
            let gi = match groups.iter().position(|g| g.name == segs[0]) {
                Some(k) => k,
                None => {
                    groups.push(G1 {
                        name: segs[0].to_string(),
                        direct: Vec::new(),
                        subs: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            if segs.len() <= 2 {
                groups[gi].direct.push(i);
                continue;
            }
            let g2 = match groups[gi].subs.iter().position(|s| s.name == segs[1]) {
                Some(k) => k,
                None => {
                    groups[gi].subs.push(G2 {
                        name: segs[1].to_string(),
                        direct: Vec::new(),
                        subs: Vec::new(),
                    });
                    groups[gi].subs.len() - 1
                }
            };
            if segs.len() == 3 {
                groups[gi].subs[g2].direct.push(i);
                continue;
            }
            match groups[gi].subs[g2].subs.iter_mut().find(|t| t.name == segs[2]) {
                Some(t) => t.rows.push(i),
                None => groups[gi].subs[g2].subs.push(G3 {
                    name: segs[2].to_string(),
                    rows: vec![i],
                }),
            }
        }

        const ROW_H: f32 = 24.0;
        const INDENT: f32 = 25.0;

        egui::ScrollArea::vertical()
            .id_salt("config_table")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // 列宽按**视口宽度**取比例，所有行共用同一组值：窗口变宽变窄时一起缩放，
                // 但任意两行之间永远对齐（固定像素会在窗口变窄时把说明列挤成 0）。
                // 键名只显示末级段，所以宽度取原来的 3/4。
                let sp = ui.spacing().item_spacing.x;
                let avail = ui.available_width();
                let key_w = (avail * 0.34 * 0.75).clamp(KEY_W_MIN, KEY_W_MAX);
                let value_w = (avail * 0.22).clamp(150.0, 320.0);
                // 说明列夹在键名与类型之间，吃掉剩下的宽度
                let note_w = (avail - key_w - TYPE_W - value_w - 3.0 * sp).max(90.0);
                let layout = RowLayout {
                    sp,
                    key_w,
                    note_w,
                    value_w,
                    row_h: ROW_H,
                    indent: INDENT,
                };

                for g in &groups {
                    group_header(ui, 0, &g.name, count1(g), INDENT);
                    for &i in &g.direct {
                        if row_ui(ui, &mut self.rows[i], &layout) {
                            changed.push(i);
                        }
                    }
                    for s in &g.subs {
                        group_header(ui, 1, &s.name, count2(s), INDENT);
                        for &i in &s.direct {
                            if row_ui(ui, &mut self.rows[i], &layout) {
                                changed.push(i);
                            }
                        }
                        for t in &s.subs {
                            group_header(ui, 2, &t.name, t.rows.len(), INDENT);
                            for &i in &t.rows {
                                if row_ui(ui, &mut self.rows[i], &layout) {
                                    changed.push(i);
                                }
                            }
                        }
                    }
                }
            });
        for i in changed {
            self.apply_row(i);
            self.dirty = true;
        }
    }
}

/// 表格四列的几何：键名 ｜ 说明 ｜ 类型 ｜ 值。
struct RowLayout {
    sp: f32,
    key_w: f32,
    note_w: f32,
    value_w: f32,
    row_h: f32,
    /// 每深一级的缩进像素。
    indent: f32,
}

/// 分组标题：`▾ 名称 · N 项`，`depth` 级缩进（一级 0、二级 1）。
fn group_header(ui: &mut egui::Ui, depth: usize, name: &str, n: usize, indent: f32) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.add_space(indent * depth as f32);
        ui.label(egui::RichText::new(format!("▾ {name}")).strong());
        ui.label(format!("{n} 项"));
    });
}

/// 画一行：键名（按层级缩进、只显示末级段）｜ 说明 ｜ 类型 ｜ 值。
///
/// 每列画完都把游标**钉**到该列的右边界：`ui.add` 只推到内容右边缘，
/// 不钉的话短键名会让后面几列整体左移。返回该行的值是否被改动。
fn row_ui(ui: &mut egui::Ui, row: &mut Row, l: &RowLayout) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let origin = ui.cursor().min;
        // 键名：缩进 + 末级段
        ui.add_space(l.indent * row.depth as f32);
        ui.add(egui::Label::new(egui::RichText::new(&row.leaf).monospace()).truncate())
            .on_hover_text(&row.path);
        col_advance(ui, origin, l.key_w, l.row_h);
        // 说明（解析失败时红字顶替）
        if let Some(e) = &row.error {
            ui.colored_label(egui::Color32::from_rgb(220, 90, 90), e);
        } else {
            ui.add(egui::Label::new(egui::RichText::new(row.hint)).truncate())
                .on_hover_text(row.hint);
        }
        col_advance(ui, origin, l.key_w + l.sp + l.note_w, l.row_h);
        // 类型
        ui.add(egui::Label::new(egui::RichText::new(row.type_text)));
        col_advance(
            ui,
            origin,
            l.key_w + l.sp + l.note_w + l.sp + TYPE_W,
            l.row_h,
        );
        // 值
        let resp = match row.kind {
            Kind::Bool => {
                let mut on = row.buf.trim() == "true";
                let r = ui.add_sized(
                    egui::vec2(l.value_w, l.row_h),
                    egui::Checkbox::without_text(&mut on),
                );
                if r.changed() {
                    row.buf = if on { "true" } else { "false" }.to_string();
                }
                r
            }
            Kind::Num | Kind::Str | Kind::Arr | Kind::Null => {
                let mut edit = egui::TextEdit::singleline(&mut row.buf);
                if row.kind == Kind::Null {
                    edit = edit.hint_text("null");
                }
                ui.add_sized(egui::vec2(l.value_w, l.row_h), edit)
            }
        };
        changed = resp.changed();
        col_advance(
            ui,
            origin,
            l.key_w + l.sp + l.note_w + l.sp + TYPE_W + l.sp + l.value_w,
            l.row_h,
        );
    });
    changed
}

/// 把游标钉到「从 `origin` 起、宽 `width`、高 `row_h`」这一列的右边界。
///
/// `Ui::advance_cursor_after_rect` 是**无条件赋值**（不是取较大值），所以它能覆盖
/// `ui.add` 留下的"内容右边缘"，让同一行的每一列都从固定位置开始。
fn col_advance(ui: &mut egui::Ui, origin: egui::Pos2, width: f32, row_h: f32) {
    ui.advance_cursor_after_rect(egui::Rect::from_min_size(
        origin,
        egui::vec2(width, row_h),
    ));
}

/// 配置文件路径：`MY_ARM_APP_CONFIG` > `<cwd>/config.json`。
///
/// 不直接用 `config::config_path()`：那条路径以**前端进程**的当前目录为基准，
/// 而前端的 cwd 是它自己被启动的目录（常常是 `target/release/examples`）。
/// 这里以"后端工作目录"（`ops::Backend::cwd`，即含 `config.json` 的那个目录）为基准。
fn resolve_path(cwd: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("MY_ARM_APP_CONFIG") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    cwd.join("config.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flatten_stops_at_leaves() {
        let doc = serde_json::json!({"a": {"b": 1, "c": [1, 2]}, "d": "x", "e": null});
        let mut out = Vec::new();
        flatten(&doc, "", &mut out);
        let paths: Vec<&str> = out.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(paths, vec!["a.b", "a.c", "d", "e"]);
    }

    #[test]
    fn set_at_only_writes_existing_keys() {
        let mut doc = serde_json::json!({"a": {"b": 1}});
        assert!(set_at(&mut doc, "a.b", serde_json::json!(2)));
        assert_eq!(doc["a"]["b"], serde_json::json!(2));
        assert!(!set_at(&mut doc, "a.zz", serde_json::json!(1)), "不新增键");
        assert!(!set_at(&mut doc, "nope.b", serde_json::json!(1)));
    }

    /// 整数字面量必须写回整数：`usize` 字段收到 `20.0` 会反序列化失败。
    #[test]
    fn integers_stay_integers() {
        assert_eq!(parse_num("20").unwrap(), serde_json::json!(20));
        assert!(parse_num("20").unwrap().is_i64());
        assert_eq!(parse_num("20.0").unwrap(), serde_json::json!(20.0));
        assert!(parse_num("20.0").unwrap().is_f64());
        assert!(parse_num("abc").is_err());
    }

    #[test]
    fn lists_accept_compact_and_json() {
        assert_eq!(
            parse_list("1, 2, 3").unwrap(),
            serde_json::json!([1, 2, 3])
        );
        assert_eq!(parse_list("[4,5]").unwrap(), serde_json::json!([4, 5]));
        assert_eq!(parse_list("").unwrap(), Value::Null);
        assert!(parse_list("1, x").is_err());
    }

    /// 说明表要覆盖 `config.json` 的全部叶子键（运行测试的机器上没这个文件就跳过）。
    #[test]
    fn every_key_has_a_hint() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let doc: Value = serde_json::from_str(&text).expect("config.json 应为合法 JSON");
        let mut flat = Vec::new();
        flatten(&doc, "", &mut flat);
        let missing: Vec<&str> = flat
            .iter()
            .map(|(p, _)| p.as_str())
            .filter(|p| config_hints::hint(p).is_empty())
            .collect();
        assert!(missing.is_empty(), "这些键没有说明：{missing:?}");
    }

    /// 说明表与 `config.json` 的叶子键**精确**对齐，两个方向都要成立。
    ///
    /// 与 [`every_key_has_a_hint`] 的分工：那个走 `hint()`（带前缀兜底），保证的是
    /// "界面上任何一行都有说明、不会空白"；本测试直连 [`config_hints::keys`]，
    /// 保证的是"每条说明都对应一个真实的键、每个真实的键都有自己的说明"。
    /// 少了本测试，新增键会退到分组说明上、删掉的键会留下死条目，两种情况都不报错。
    ///
    /// 组键（`vision.camera.depth` 这类）放行：它们是若干叶子键的严格前缀。
    #[test]
    fn hints_cover_config_leaves_exactly() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let doc: Value = serde_json::from_str(&text).expect("config.json 应为合法 JSON");
        let mut flat = Vec::new();
        flatten(&doc, "", &mut flat);
        let leaves: std::collections::HashSet<&str> =
            flat.iter().map(|(p, _)| p.as_str()).collect();
        let keys: std::collections::HashSet<&str> = config_hints::keys().collect();

        // ① 正向：每个叶子键都有自己的精确条目（不是靠组键兜底）
        let mut missing: Vec<&&str> = leaves.difference(&keys).collect();
        missing.sort();
        assert!(
            missing.is_empty(),
            "这些叶子键没有精确说明（会被前缀兜底掩盖）：{missing:?}"
        );

        // ② 反向：说明表里不能有死条目（既不是叶子键，也不是任何叶子键的上级分组）
        let dead: Vec<&&str> = keys
            .iter()
            .filter(|k| {
                let prefix = format!("{k}.");
                !leaves.contains(**k) && !leaves.iter().any(|p| p.starts_with(prefix.as_str()))
            })
            .collect();
        assert!(dead.is_empty(), "说明表里有 config.json 不存在的键：{dead:?}");
    }

    /// headless 渲染两帧：表格能把全部键画出来且不 panic。
    #[test]
    fn ui_renders_without_panic() {
        let ctx = egui::Context::default();
        let cwd = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut v = ConfigView::new(cwd);
        assert!(v.rows.len() > 100, "应载入全部键，实际 {}", v.rows.len());
        for _ in 0..2 {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| v.ui(ui));
            });
        }
    }

    /// 改一个值再保存的完整回路：`doc` 变了、类型校验通过、文件能再读回来。
    #[test]
    fn edit_then_save_roundtrip() {
        let dir = std::env::temp_dir().join("cfg_view_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json");
        let Ok(text) = std::fs::read_to_string(&src) else {
            return;
        };
        std::fs::write(dir.join("config.json"), &text).unwrap();

        let mut v = ConfigView::new(&dir);
        let i = v
            .rows
            .iter()
            .position(|r| r.path == "execution.global_scale")
            .expect("应有 execution.global_scale");
        v.rows[i].buf = "0.35".to_string();
        assert!(v.apply_row(i), "0.35 应能解析");
        assert_eq!(v.doc["execution"]["global_scale"], serde_json::json!(0.35));
        v.save();
        let saved: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .expect("保存后仍应是合法 JSON");
        assert_eq!(saved["execution"]["global_scale"], serde_json::json!(0.35));
        // 整数键必须原样保持整数（否则 usize 字段反序列化失败）
        assert!(saved["vision"]["hole"]["frames"].is_u64());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 类型不对的值必须拒绝写盘（这里把 `frames` 写成小数）。
    #[test]
    fn bad_value_is_rejected_before_write() {
        let mut v = ConfigView::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
        let Some(i) = v
            .rows
            .iter()
            .position(|r| r.path == "vision.hole.frames")
        else {
            return;
        };
        v.rows[i].buf = "12.5".to_string();
        assert!(v.apply_row(i));
        let parsed = serde_json::from_value::<crate::config::AppConfig>(v.doc.clone());
        assert!(parsed.is_err(), "usize 字段收到 12.5 应当报错");
    }

    /// 屏幕上只显示末级段；缩进档数 = 路径段数 − 1。
    #[test]
    fn rows_show_leaf_only_with_depth() {
        let cwd = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        if !cwd.join("config.json").is_file() {
            return;
        }
        let v = ConfigView::new(cwd);
        assert!(!v.rows.is_empty());
        for r in &v.rows {
            assert!(
                !r.leaf.contains('.'),
                "键名列只显示末级段，`{}` 的 leaf 是 `{}`",
                r.path,
                r.leaf
            );
            assert_eq!(r.depth, r.path.matches('.').count(), "缩进档数应等于点数：{}", r.path);
        }
        let find = |p: &str| v.rows.iter().find(|r| r.path == p).unwrap();
        assert_eq!((find("analysis.dt").leaf.as_str(), find("analysis.dt").depth), ("dt", 1));
        assert_eq!(
            (
                find("vision.camera.addr").leaf.as_str(),
                find("vision.camera.addr").depth
            ),
            ("addr", 2)
        );
        assert_eq!(
            (
                find("vision.camera.depth.apply_hole").leaf.as_str(),
                find("vision.camera.depth.apply_hole").depth
            ),
            ("apply_hole", 3)
        );
    }

    /// 四列按列对齐：整张表的文字起点只应落在少数几个 x 上。
    ///
    /// 232 个键 × 4 列 ≈ 900 段文字；手写 `horizontal` 时每行起点随内容漂移，
    /// 起点集合会接近行数。改用 `col_advance`（`advance_cursor_after_rect`）把游标
    /// 钉在「列原点 + 累计列宽」后，起点集合应收敛到每列一个
    /// （组标题行与「项」字算列内变体，留 8 个的余量）。
    #[test]
    fn columns_line_up() {
        let ctx = egui::Context::default();
        let cwd = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        if !cwd.join("config.json").is_file() {
            return;
        }
        let mut v = ConfigView::new(cwd);
        // 两帧都采样：列位由 `advance_cursor_after_rect` 当帧钉住，第二帧复核稳定
        let mut xs: Vec<f32> = Vec::new();
        let mut rows = 0usize;
        // 给一个够大的虚拟屏幕：默认 800×600 会把三列压扁，看不出真实排版
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            // 够高：232 个键要一屏放得下，才能验证 vision 那一侧的二级/三级缩进
            egui::vec2(1900.0, 8000.0),
        ));
        for k in 0..2 {
            let out = ctx.run(input.clone(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    v.ui(ui);
                });
            });
            if k == 1 {
                rows = v.rows.len();
                xs = out
                    .shapes
                    .iter()
                    .filter_map(|s| match &s.shape {
                        egui::Shape::Text(t) => Some(t.pos.x),
                        _ => None,
                    })
                    .collect();
            }
        }
        assert!(rows > 50, "应载入全部键，实际 {rows}");
        // 按 x 统计出现次数：对齐的列会有上百段文字共用同一起点，
        // 顶栏那几处各自只出现一两次，用次数把它们区分开
        let mut counts: std::collections::BTreeMap<i32, usize> = Default::default();
        for x in &xs {
            *counts.entry(x.round() as i32).or_insert(0) += 1;
        }
        let heavy: Vec<(i32, usize)> = counts
            .iter()
            .filter(|(_, n)| **n >= 30)
            .map(|(x, n)| (*x, *n))
            .collect();
        assert!(
            heavy.len() >= 3,
            "{} 段文字应至少聚成 3 个「几十行共用」的列起点，实际 {:?}（全部：{:?}）",
            xs.len(),
            heavy,
            counts
        );
    }
}
