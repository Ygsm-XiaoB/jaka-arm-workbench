//! 紧固件头部尺寸表：按「标准 + 规格」查出头部尺寸，供螺钉障碍建模。
//!
//! 表是数据文件（crate 根目录 `screw_table.json`），程序不硬编码任何尺寸：
//! 现场遇到非标件改表即可，不用重编。**表里没有的规格一律当"标准未覆盖"**，
//! 绝不按相邻规格插值——插值出来的尺寸会同时骗过掩膜和安全门。
//!
//! # 口径
//! - `dk`：头部最大外廓直径。六角件取**外接圆** `e = s/cos30°`，不能用 `s`：
//!   六角头绕轴转 30° 时包络就是外接圆，用对边宽会漏 15%。
//! - `k`：头部高度。沉头件这个值是**锥坑深度**，不是凸起高度。
//! - `m`：螺母高度。
//! - `kind`：`raised`（凸头）/ `flush`（沉头齐平）/ `nut`（螺母）。
//!
//! # 三个派生量
//! - `r_mask` = `dk/2 + inflate`：深度掩膜用，要盖住边缘飞点与无效区
//! - `r_obstacle` = `dk/2 × scale`：安全门用，保守外扩
//! - `h_eff` = `h + margin`：**加性**余量。乘性（`2h`）在沉头这种低矮件上
//!   几乎没有余量，甚至因为 `h = 0` 直接变成零高度障碍。
//!
//! # 标准公差
//! 标准表的 `max` 本身就是保守值；实测最大负公差 `k −0.43mm`（M12/M16）、
//! `dk ±0.25mm`，`margin = 2.5mm` 可覆盖 5 倍以上，不需要再按规格分级加余量。
//!
//! # 现状：**还没有生产调用点**
//! 「把某个识别点标注成紧固件」的交互入口尚未做（工序文件目前只能手改 JSON），
//! 所以本模块与 `screw_table.json` 目前只被单测驱动：`resolve` / `resolve_stud` /
//! `resolve_manual` 的调用方会在标注入口落地时接上。**不要因为有单测就以为它在跑。**

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// 表的 schema 版本。加字段不升；改字段语义才升。
pub const SCHEMA: u32 = 1;

/// 凸头：`h = k`，参与"体内"判定。
pub const KIND_RAISED: &str = "raised";
/// 沉头齐平：`h = 0`，不参与"体内"判定（但仍进点位标注与掩膜）。
pub const KIND_FLUSH: &str = "flush";
/// 螺母：`h = m`。
pub const KIND_NUT: &str = "nut";
/// 螺柱：标准无固定凸起高度，取人工输入或 `factor × 同规格螺母高度`。
pub const KIND_STUD: &str = "stud";

const KNOWN_KINDS: [&str; 4] = [KIND_RAISED, KIND_FLUSH, KIND_NUT, KIND_STUD];

/// 表缺失时的兜底策略。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Fallback {
    /// 允许现场手输 `dk` / `h`（非标件）。手输会在日志里留痕。
    pub allow_manual: bool,
}

impl Default for Fallback {
    fn default() -> Self {
        Self { allow_manual: true }
    }
}

/// 一条尺寸记录。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScrewEntry {
    /// 标准号，如 `GB/T 70.1`
    pub std: String,
    /// 对应的 ISO 号，查表时可当别名用
    pub alias: String,
    /// 规格，如 `M4`（比较时忽略大小写）
    pub spec: String,
    /// 头型：`socket_cap` / `button_head` / `pan_head` / `countersunk` / `hex_bolt` / `hex_nut`
    pub head: String,
    /// 驱动：`hex` / `phillips` / `slotted` / `external_hex`
    pub drive: String,
    /// `raised` / `flush` / `nut`
    pub kind: String,
    /// 头部最大外廓直径（mm）
    pub dk: f64,
    /// 头部高度（mm）；沉头件是锥坑深度
    pub k: Option<f64>,
    /// 螺母高度（mm）
    pub m: Option<f64>,
    /// 六角对边宽（mm），仅记录
    pub s: Option<f64>,
    /// `high` / `medium` / `low`：低置信档识别端应要求人工确认
    pub confidence: String,
}

impl Default for ScrewEntry {
    fn default() -> Self {
        Self {
            std: String::new(),
            alias: String::new(),
            spec: String::new(),
            head: String::new(),
            drive: String::new(),
            kind: KIND_RAISED.to_string(),
            dk: 0.0,
            k: None,
            m: None,
            s: None,
            confidence: String::new(),
        }
    }
}

impl ScrewEntry {
    /// 凸起高度（相对工作面，mm）：凸头取 `k`、沉头取 0、螺母取 `m`。
    pub fn base_height_mm(&self) -> Result<f64> {
        match self.kind.as_str() {
            KIND_RAISED => self
                .k
                .context("凸头条目缺 `k`（头部高度）"),
            KIND_FLUSH => Ok(0.0),
            KIND_NUT => self.m.context("螺母条目缺 `m`（螺母高度）"),
            other => bail!("条目 `{} {}` 的 kind=`{other}` 不可直接取高度", self.std, self.spec),
        }
    }

    /// 低置信档（值得让现场复核）。
    pub fn low_confidence(&self) -> bool {
        self.confidence.eq_ignore_ascii_case("low")
    }
}

/// 整张表。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScrewTable {
    pub schema: u32,
    pub note: String,
    pub entries: Vec<ScrewEntry>,
    pub fallback: Fallback,
}

impl Default for ScrewTable {
    fn default() -> Self {
        Self {
            schema: SCHEMA,
            note: String::new(),
            entries: Vec::new(),
            fallback: Fallback::default(),
        }
    }
}

/// 建模参数（来自 `config.json` 的 `vision.screw`）。
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ScrewCfg {
    /// 掩膜半径相对头径的外扩（mm）
    pub mask_inflate_mm: f64,
    /// 障碍半径相对头径的倍数
    pub radius_scale: f64,
    /// 障碍高度相对凸起高度的**加性**余量（mm）
    pub height_margin_mm: f64,
    /// 螺柱未给露出长度时，默认凸起 = 该倍数 × 同规格螺母高度
    pub stud_nut_factor: f64,
}

impl Default for ScrewCfg {
    fn default() -> Self {
        Self {
            mask_inflate_mm: 2.0,
            radius_scale: 1.5,
            height_margin_mm: 2.5,
            stud_nut_factor: 2.0,
        }
    }
}

impl ScrewCfg {
    fn sanitized(&self) -> Self {
        Self {
            mask_inflate_mm: self.mask_inflate_mm.max(0.0),
            radius_scale: if self.radius_scale > 0.0 { self.radius_scale } else { 1.0 },
            height_margin_mm: self.height_margin_mm.max(0.0),
            stud_nut_factor: if self.stud_nut_factor > 0.0 { self.stud_nut_factor } else { 1.0 },
        }
    }
}

/// 查表结果：三个派生量一次算好，调用方不该再自己乘系数。
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub std: String,
    pub spec: String,
    pub kind: String,
    pub dk_mm: f64,
    /// 凸起高度（未加余量）
    pub h_mm: f64,
    /// 安全门用的高度（`h + margin`）
    pub h_eff_mm: f64,
    /// 深度掩膜半径
    pub r_mask_mm: f64,
    /// 安全门用的障碍半径
    pub r_obstacle_mm: f64,
}

impl ScrewTable {
    /// 从 JSON 读表并校验。
    pub fn load(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("读取紧固件尺寸表失败：{path}"))?;
        let table: Self = serde_json::from_str(&text)
            .with_context(|| format!("紧固件尺寸表不是合法 JSON 或含未知字段：{path}"))?;
        table.validate()?;
        Ok(table)
    }

    /// 结构自检：kind 合法、`dk > 0`、`(std, spec)` 不重复。
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == SCHEMA,
            "紧固件尺寸表 schema={} 不受支持（当前 {SCHEMA}）",
            self.schema
        );
        ensure!(!self.entries.is_empty(), "紧固件尺寸表为空");
        let mut seen: Vec<(&str, &str)> = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            ensure!(!e.std.is_empty(), "条目缺 `std`");
            ensure!(!e.spec.is_empty(), "条目 `{}` 缺 `spec`", e.std);
            ensure!(e.dk > 0.0, "条目 `{} {}` 的 `dk` 必须 > 0", e.std, e.spec);
            ensure!(
                KNOWN_KINDS.contains(&e.kind.as_str()),
                "条目 `{} {}` 的 kind=`{}` 不在 {:?} 内",
                e.std,
                e.spec,
                e.kind,
                KNOWN_KINDS
            );
            if seen.contains(&(e.std.as_str(), e.spec.as_str())) {
                bail!("条目 `{} {}` 重复", e.std, e.spec);
            }
            seen.push((e.std.as_str(), e.spec.as_str()));
        }
        Ok(())
    }

    /// 按标准（或 ISO 别名）+ 规格查一条。**查不到就是查不到**，不回落。
    pub fn lookup(&self, std_or_alias: &str, spec: &str) -> Option<&ScrewEntry> {
        self.entries.iter().find(|e| {
            (e.std.eq_ignore_ascii_case(std_or_alias)
                || e.alias.eq_ignore_ascii_case(std_or_alias)
                || e.head.eq_ignore_ascii_case(std_or_alias))
                && e.spec.eq_ignore_ascii_case(spec)
        })
    }

    /// 按头型找某规格：`head` 为空时接受任意头型（用于"只知道是 M4"的场合）。
    ///
    /// 同一规格可能有多种头型并存（例如 M4 有圆柱头/盘头/沉头），此时取**第一条**
    /// 并在调用方提示"头型不唯一"——绝不按"最小的那个"猜。
    pub fn find_by_head(&self, spec: &str, head: &str) -> Option<&ScrewEntry> {
        self.entries.iter().find(|e| {
            e.spec.eq_ignore_ascii_case(spec)
                && (head.is_empty() || e.head.eq_ignore_ascii_case(head))
        })
    }

    /// 是否同一规格存在多个头型（落盘时用来提示"该规格需指定头型"）。
    pub fn heads_of(&self, spec: &str) -> Vec<&str> {
        let mut v: Vec<&str> = Vec::new();
        for e in &self.entries {
            if e.spec.eq_ignore_ascii_case(spec) && !v.contains(&e.head.as_str()) {
                v.push(e.head.as_str());
            }
        }
        v
    }

    /// 解析成建模量。
    pub fn resolve(
        &self,
        std_or_alias: &str,
        spec: &str,
        cfg: &ScrewCfg,
    ) -> Result<Resolved> {
        let cfg = cfg.sanitized();
        let e = self.lookup(std_or_alias, spec).ok_or_else(|| {
            anyhow::anyhow!(
                "紧固件尺寸表里没有 `{std_or_alias} {spec}`：标准未覆盖该规格或表需补充。\
                 不要按相邻规格插值（会同时骗过掩膜与安全门）"
            )
        })?;
        let h = e.base_height_mm()?;
        Ok(Self::build(e, h, &cfg))
    }

    /// 解析螺柱：标准里没有"凸起高度"，取人工输入，缺省用 `factor × 同规格螺母高度`。
    ///
    /// 螺母高度从 `GB/T 6170` 取；查不到就报错——没有螺母高度就无从给默认值。
    pub fn resolve_stud(
        &self,
        spec: &str,
        manual_h_mm: Option<f64>,
        cfg: &ScrewCfg,
    ) -> Result<Resolved> {
        let cfg = cfg.sanitized();
        let nut = self
            .lookup("GB/T 6170", spec)
            .ok_or_else(|| anyhow::anyhow!("螺柱 `{spec}` 需要螺母高度做默认值，但表里没有 GB/T 6170 {spec}"))?;
        let m = nut.m.context("螺母条目缺 `m`")?;
        let h = manual_h_mm.unwrap_or(m * cfg.stud_nut_factor);
        // 螺柱外廓取**螺纹大径**（`M6` → 6mm），不是螺母的 `dk`（M6 螺母外接圆约 10mm，
        // 拿来当螺柱直径会把障碍半径放大近一倍）。解析不出规格号才退回螺母外廓——
        // 方向是安全侧：半径只会更大，不会更小。
        let d_mm = spec
            .trim()
            .trim_start_matches(|c: char| c.is_ascii_alphabetic())
            .parse::<f64>()
            .ok()
            .filter(|d| *d > 0.0);
        let e = ScrewEntry {
            kind: KIND_STUD.to_string(),
            dk: d_mm.unwrap_or(nut.dk),
            ..nut.clone()
        };
        Ok(Self::build(&e, h, &cfg))
    }

    /// 非标件：现场手输 `dk` 与凸起高度。
    pub fn resolve_manual(
        &self,
        spec: &str,
        dk_mm: f64,
        h_mm: f64,
        cfg: &ScrewCfg,
    ) -> Result<Resolved> {
        ensure!(
            self.fallback.allow_manual,
            "表禁止手输尺寸（`fallback.allow_manual = false`）"
        );
        ensure!(dk_mm > 0.0, "手输 `dk` 必须 > 0");
        ensure!(h_mm >= 0.0, "手输高度不能为负");
        let cfg = cfg.sanitized();
        let e = ScrewEntry {
            std: "manual".to_string(),
            spec: spec.to_string(),
            kind: if h_mm <= 1e-9 { KIND_FLUSH.to_string() } else { KIND_RAISED.to_string() },
            dk: dk_mm,
            confidence: "medium".to_string(),
            ..ScrewEntry::default()
        };
        Ok(Self::build(&e, h_mm, &cfg))
    }

    fn build(e: &ScrewEntry, h_mm: f64, cfg: &ScrewCfg) -> Resolved {
        let r = e.dk * 0.5;
        Resolved {
            std: e.std.clone(),
            spec: e.spec.clone(),
            kind: e.kind.clone(),
            dk_mm: e.dk,
            h_mm,
            h_eff_mm: h_mm + cfg.height_margin_mm,
            r_mask_mm: r + cfg.mask_inflate_mm,
            r_obstacle_mm: r * cfg.radius_scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> ScrewTable {
        ScrewTable::load("screw_table.json").expect("crate 根目录的 screw_table.json 必须可读")
    }

    #[test]
    fn resolves_socket_cap_m4() {
        let t = table();
        let r = t.resolve("GB/T 70.1", "M4", &ScrewCfg::default()).unwrap();
        assert_eq!(r.dk_mm, 7.0);
        assert!((r.h_mm - 4.0).abs() < 1e-9);
        // 加性余量：4.0 + 2.5
        assert!((r.h_eff_mm - 6.5).abs() < 1e-9);
        assert!((r.r_mask_mm - 5.5).abs() < 1e-9);
        assert!((r.r_obstacle_mm - 5.25).abs() < 1e-9);
        assert_eq!(r.kind, KIND_RAISED);
    }

    #[test]
    fn flush_head_keeps_point_exclusion_but_zero_height() {
        let t = table();
        let r = t.resolve("GB/T 819.1", "M4", &ScrewCfg::default()).unwrap();
        // 沉头：凸起 0，但掩膜/障碍半径仍有值（仍要排除、仍要留标注）
        assert!((r.h_mm - 0.0).abs() < 1e-9);
        assert!((r.h_eff_mm - 2.5).abs() < 1e-9);
        assert!(r.r_obstacle_mm > 0.0);
        assert_eq!(r.kind, KIND_FLUSH);
    }

    #[test]
    fn iso_alias_lookup_works() {
        let t = table();
        assert!(t.lookup("ISO 4762", "M3").is_some());
        assert!(t.lookup("iso 4762", "m3").is_some());
    }

    #[test]
    fn absent_spec_does_not_interpolate() {
        let t = table();
        // GB/T 818 标准只到 M10，M14 的十字盘头不存在
        assert!(t.lookup("GB/T 818", "M14").is_none());
        assert!(t.resolve("GB/T 818", "M14", &ScrewCfg::default()).is_err());
        // M14 的内六角圆柱头存在
        assert!(t.lookup("GB/T 70.1", "M14").is_some());
    }

    #[test]
    fn stud_default_is_twice_nut_height() {
        let t = table();
        let cfg = ScrewCfg::default();
        let r = t.resolve_stud("M6", None, &cfg).unwrap();
        // GB/T 6170 M6 的 m = 5.2
        assert!((r.h_mm - 10.4).abs() < 1e-9);
        assert_eq!(r.kind, KIND_STUD);
        // 手输优先
        let r2 = t.resolve_stud("M6", Some(3.0), &cfg).unwrap();
        assert!((r2.h_mm - 3.0).abs() < 1e-9);
    }

    #[test]
    fn hex_head_uses_circumscribed_circle() {
        let t = table();
        let r = t.resolve("GB/T 5783", "M8", &ScrewCfg::default()).unwrap();
        // 外接圆 15.01 ≈ 13/cos30°，不是对边 13
        assert!((r.dk_mm - 13.0 / 30.0_f64.to_radians().cos()).abs() < 0.05);
        assert!(r.dk_mm > 14.5);
    }

    #[test]
    fn table_self_check_passes() {
        table().validate().unwrap();
    }
}
