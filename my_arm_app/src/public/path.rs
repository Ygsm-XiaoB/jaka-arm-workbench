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

/// 数据仓库根目录（`Data_Warehouse`，见 `HANDOFF` §2）。
///
/// 按顺序认：
/// 1. 环境变量 `MY_ARM_APP_DATA_WAREHOUSE`（要指到 `Data_Warehouse` 本身）；
/// 2. `<cwd>/Data_Warehouse`；
/// 3. `<cwd>/../Data_Warehouse`；
/// 4. `<cwd>/../../Data_Warehouse` —— 生产 exe 的 cwd 是 `robot_control/my_arm_app`，工作区根是上两级。
pub fn data_warehouse_root() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MY_ARM_APP_DATA_WAREHOUSE") {
        let p = PathBuf::from(p);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cwd = std::env::current_dir().ok()?;
    for rel in ["Data_Warehouse", "../Data_Warehouse", "../../Data_Warehouse"] {
        let p = cwd.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// 数据仓库里**最新的一个数据目录**（两级：`<根>/<类别>/<批次>`）。
///
/// 只认带 `meta.json` 的批次目录（实机/仿真的 `mv_raw_*`、`mv_sim_*` 都有），
/// 按 `meta.json` 的修改时间排序——目录自身的 mtime 在 Windows 上只在增删条目时变，
/// 批次里的帧晚写进来不会更新它，用 `meta.json` 才反映"最后写完的那批"。
pub fn latest_data_dir() -> Option<PathBuf> {
    let root = data_warehouse_root()?;
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for kind in std::fs::read_dir(&root).ok()?.flatten() {
        let kind_path = kind.path();
        if !kind_path.is_dir() {
            continue;
        }
        for batch in std::fs::read_dir(&kind_path).ok()?.flatten() {
            let batch_path = batch.path();
            if !batch_path.is_dir() {
                continue;
            }
            let meta = batch_path.join("meta.json");
            if !meta.is_file() {
                continue;
            }
            // 跳过只含灰度图的仿真批次（latest_data_dir 是深度/识别等离线入口的默认输入）。
            if let Ok(txt) = std::fs::read_to_string(&meta) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    let is_gray_dir = v.get("dir_kind").and_then(|x| x.as_str()) == Some("gray")
                        || v.get("tag")
                            .and_then(|x| x.as_str())
                            .is_some_and(|t| t.starts_with("multiview_sim_gray_"));
                    if is_gray_dir {
                        continue;
                    }
                }
            }
            let t = std::fs::metadata(&meta)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if newest.as_ref().map(|(cur, _)| t > *cur).unwrap_or(true) {
                newest = Some((t, batch_path));
            }
        }
    }
    newest.map(|(_, p)| p)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// 数据仓库根与"最新批次"必须能从生产 cwd（`my_arm_app`）解析出来，
    /// 且批次一定是两级的 `<根>/<类别>/<批次>`、带 `meta.json`。
    ///
    /// 没有 `Data_Warehouse` 的环境（别的机器 / CI）**跳过而不失败**：这条守的是
    /// "离线默认目录不写死"，不是"仓库一定存在"。
    #[test]
    fn latest_data_dir_resolves_from_project_root() {
        let Some(root) = data_warehouse_root() else {
            eprintln!("跳过：cwd 附近没有 Data_Warehouse");
            return;
        };
        let Some(latest) = latest_data_dir() else {
            eprintln!("跳过：{} 下没有带 meta.json 的批次", root.display());
            return;
        };
        assert!(
            latest.join("meta.json").is_file(),
            "最新批次必须带 meta.json：{}",
            latest.display()
        );
        let kind_dir = latest.parent().expect("批次一定有父目录");
        assert_eq!(
            kind_dir.parent(),
            Some(root.as_path()),
            "批次必须是 `<根>/<类别>/<批次>` 两级：{}",
            latest.display()
        );
    }
}
