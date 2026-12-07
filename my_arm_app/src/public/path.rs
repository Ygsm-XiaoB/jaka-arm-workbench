//! 输入文件路径解析：菜单里"问用户要一个文件名"的统一规则。
//!
//! `5 仿真预览` / `6 实机执行` / `8 数据分析` 三处都走这里，现场只需记一套写法：
//! - 裸文件名（不含目录分隔符）→ 拼到给定目录；
//! - 省略 / 回车 → 该目录下**最新的**匹配 `*.json`（按 `prefixes` 过滤）；
//! - 带目录分隔符或绝对路径 → 原样使用。

use std::path::{Path, PathBuf};
use anyhow::Context;
use crate::public::prompt;

/// 目录下最新的、文件名以 `prefixes` 任一开头的 `*.json`。
/// `prefixes` 为空表示"任意 json"。
pub fn latest_json(dir: &str, prefixes: &[&str]) -> anyhow::Result<PathBuf> {
    let d = Path::new(dir);
    let entries = std::fs::read_dir(d)
        .with_context(|| format!("读目录失败 {}: ", d.display()))?;
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if !prefixes.is_empty() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !prefixes.iter().any(|p| name.starts_with(p)) {
                continue;
            }
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        if newest.as_ref().map(|(t, _)| modified > *t).unwrap_or(true) {
            newest = Some((modified, path));
        }
    }
    match newest {
        Some((_, p)) => Ok(p),
        None => anyhow::bail!(
            "{} 里没有可用的 json（前缀过滤：{:?}）",
            d.display(),
            prefixes
        ),
    }
}

/// 解析用户输入的路径：
/// - 空串 / `None` → 目录下最新 `*.json`（按 `prefixes` 过滤）；
/// - 裸文件名 → `dir` 下；
/// - 含分隔符或绝对路径 → 原样。
pub fn resolve_input(
    name: Option<&str>,
    dir: &str,
    prefixes: &[&str],
) -> anyhow::Result<String> {
    let name = name.map(|s| s.trim()).unwrap_or("");
    if name.is_empty() {
        let p = latest_json(dir, prefixes)?;
        println!("[输入] 未指定文件，自动选最新的：{}", p.display());
        return Ok(p.to_string_lossy().to_string());
    }
    let has_dir = name.contains('/') || name.contains('\\');
    if has_dir || Path::new(name).is_absolute() {
        return Ok(name.to_string());
    }
    Ok(Path::new(dir).join(name).to_string_lossy().to_string())
}

/// "回车用默认值、否则用输入值"的统一问法（菜单里到处用）。
///
/// `default` 为空表示"没有默认值"（由调用方在 `prompt` 里自己说清回车含义，比如
/// "回车 = 目录下最新"），此时提示里不再拼一段空的"（回车 = ）"。
pub fn ask_file(prompt: &str, default: &str) -> String {
    let hint = if default.is_empty() {
        format!("{}: ", prompt)
    } else {
        format!("{}（回车 = {}）: ", prompt, default)
    };
    let text = prompt::line(&hint).unwrap_or_default();
    let t = text.trim();
    if t.is_empty() {
        default.to_string()
    } else {
        t.to_string()
    }
}
