//! 标定结果写回 `config.json`：读盘 → 改 `vision` 段 → tmp + rename → 热重载。
//!
//! 这层只有文件读写与 JSON 操作，**不碰相机、不发命令**，所以可以单独验证
//! （`updates_vision_section_roundtrip` 走一个临时文件，不碰仓库里那份）。
//! 标定流程（采集、求解、询问）在 [`super::calib_menu`]。
//!
//! 两条写入约束（来自标定语义，不是本层能检查的）：
//!
//! - 只写内参时**不置** `calib_done`——否则 `3/4/5` 会以为手眼已标定，
//!   而 `to_flange` 仍是 null，那些功能会在半路失败；
//! - 两条路径都走 [`update_vision_in_config`]，不各自拼 json 字符串。

use std::path::Path;

use anyhow::{Context, Result};

use crate::config::{self, CameraIntrinsics};

/// 只写内参：**不动** `calib_done`、**不动** `to_flange`。
///
/// 手眼还没做时用这个 —— 提前置 `calib_done=true` 会让 3/4/5 认为手眼已标定，
/// 而 `to_flange` 仍是 null，那些功能会在半路失败。
pub(crate) fn save_intrinsics_to_config(intr: &CameraIntrinsics) -> Result<()> {
    update_vision_in_config(|vis| {
        vis["camera"]["intrinsics"] =
            serde_json::to_value(intr).unwrap_or(serde_json::Value::Null);
    })
}

/// 内参与手眼一起写：同时置 `calib_done = true`。
pub(crate) fn save_calib_to_config(intr: &CameraIntrinsics, to_flange: &[f64; 7]) -> Result<()> {
    update_vision_in_config(|vis| {
        vis["calib_done"] = serde_json::json!(true);
        vis["camera"]["intrinsics"] =
            serde_json::to_value(intr).unwrap_or(serde_json::Value::Null);
        vis["camera"]["to_flange"] = serde_json::json!(to_flange);
    })
}

/// 改 `config.json` 的 `vision` 段并落盘，然后热重载。
pub(crate) fn update_vision_in_config<F: FnOnce(&mut serde_json::Value)>(f: F) -> Result<()> {
    update_vision_at(&config::config_path(), f)?;
    let _ = config::reload_config();
    Ok(())
}

/// [`update_vision_in_config`] 的纯路径版本：不热重载，只读改写。
///
/// 单独抽出来是为了让测试可以直接指一个临时文件——`config::config_path()` 是进程级的，
/// 测试里去改工作目录就带上了全局副作用。
fn update_vision_at<F: FnOnce(&mut serde_json::Value)>(path: &Path, f: F) -> Result<()> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读取 config.json 失败: {}", path.display()))?;
    let mut v: serde_json::Value = serde_json::from_str(&text)?;
    let vis = v
        .get_mut("vision")
        .context("config.json 缺少 vision 段")?;
    f(vis);
    // tmp + rename：防"写到一半掉电"留下半个 json。
    let tmp = format!("{}.tmp", path.display());
    std::fs::write(&tmp, serde_json::to_string_pretty(&v)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 写盘 → 读回：`vision` 段被改、其他段原样保留、tmp 不残留。
    #[test]
    fn updates_vision_section_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "my_arm_app_calib_store_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            r#"{"vision":{"calib_done":false},"other":{"keep":42}}"#,
        )
        .unwrap();

        update_vision_at(&cfg_path, |vis| {
            vis["calib_done"] = serde_json::json!(true);
        })
        .unwrap();

        let back: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(back["vision"]["calib_done"], serde_json::json!(true));
        assert_eq!(back["other"]["keep"], serde_json::json!(42), "其他段不能被改");
        assert!(
            !dir.join("config.json.tmp").exists(),
            "tmp 文件必须被 rename 掉"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 缺 `vision` 段时必须报错，而不是写出一个没有 `vision` 的 config。
    #[test]
    fn missing_vision_section_is_rejected() {
        let dir = std::env::temp_dir().join(format!(
            "my_arm_app_calib_store_missing_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        std::fs::write(&cfg_path, r#"{"other":1}"#).unwrap();

        let err = update_vision_at(&cfg_path, |_| {}).unwrap_err();
        assert!(
            format!("{err:#}").contains("vision"),
            "错误里要指出缺的是 vision 段，实际：{err:#}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
