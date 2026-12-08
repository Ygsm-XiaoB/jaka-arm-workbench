//! 轨迹规格 JSON（`spec_traj.json`）→ 生成端终端输入序列 → 自动跑一遍轨迹手工规划。
//!
//! 生成端的"导入文件"能力：
//! 1. 规格文件固定读**默认输出目录**（`paths.planning_traj_json` 的父目录）下的 `spec_traj.json`；
//! 2. 按交互顺序把规格翻译成终端输入行（工具 / 模式 / 方程参数 / 段间关系 / 停顿）；
//! 3. 用 **同一个 exe**（`std::env::current_exe()`）起子进程、把行序列喂过去。
//!
//! 为什么用子进程而不是在进程内直接算：`select_mode` / `plan_joint` / `plan_free_pose` /
//! `verify_segment` / `place_part` 的交互与计算是耦合的，进程内自动规划必须重构交互层；
//! 而"喂 stdin"与手敲键盘 **完全等价**，实现逻辑与手工规划相同。
//!
//! 键名走**严格白名单**（顶层 / 每段 / `pos` / `pos.points[]` / `rot` 各一组）：写错即报错，
//! 不静默回落到默认值。
//!
//! 失败（子进程退出码非 0）只返回 `Ok(false)`，由调用方回到"规划方式"菜单重新选择；
//! 子进程超过 [`IMPORT_TIMEOUT`] 仍不退出时报错并终止它——不让父进程跟着永久阻塞。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, ensure};
use serde_json::Value;

use crate::config::AppConfig;

/// 内部参数：让子进程跳过一级菜单直达「4.1 手工规划」。
pub const INTERNAL_PLANNING_ARG: &str = "--internal-planning";
/// 规格文件名（固定）。放在 `paths.planning_traj_json` 的父目录下。
pub const SPEC_FILE_NAME: &str = "spec_traj.json";
/// 等待导入子进程结束的上限。
///
/// 本机 5 段 / 44 行输入实测**不到 3 s**；这里取 40 倍余量，覆盖冷启动、杀毒软件扫描、
/// 以及"某一段 IK 精修特别慢"的情形。超出即判定子进程已挂住——`wait()` 没有超时参数，
/// 不设上限时父进程会**永久阻塞且不打印任何东西**（进度输出全在子进程那一侧），
/// 现场表现就是"导入之后界面再也不动了"，与死锁无法区分。
const IMPORT_TIMEOUT: Duration = Duration::from_secs(120);
/// 一步终端输入：`(提示说明, 实际输入行)`。
pub type SpecStep = (String, String);

/// 规格文件路径：默认输出目录下的 `spec_traj.json`。
pub fn spec_path(cfg: &AppConfig) -> PathBuf {
    let dir = Path::new(&cfg.paths.planning_traj_json)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    dir.join(SPEC_FILE_NAME)
}

/// 读规格文件并解析成 JSON。
pub fn load_spec(path: &Path) -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("读取规格文件失败: {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("规格文件不是合法 JSON: {}", path.display()))
}

/// 数值 → 终端输入文本。`f64` 的 Display 已经是最短可回读表示（`-0.6` / `300` / `1.07`）。
fn fmt_num(v: f64) -> String {
    format!("{v}")
}

fn as_f64(value: &Value, what: &str) -> anyhow::Result<f64> {
    value
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("{what} 需要数字，收到 {value}"))
}

fn num_or(value: &Value, key: &str, default: f64, what: &str) -> anyhow::Result<f64> {
    match value.get(key) {
        Some(v) if !v.is_null() => as_f64(v, &format!("{what}.{key}")),
        _ => Ok(default),
    }
}

fn vec_n(value: &Value, n: usize, what: &str) -> anyhow::Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{what} 需要 {n} 个数的数组，收到 {value}"))?;
    ensure!(
        arr.len() == n,
        "{what} 需要 {n} 个数的数组，收到 {} 个",
        arr.len()
    );
    arr.iter()
        .enumerate()
        .map(|(i, v)| as_f64(v, &format!("{what}[{i}]")))
        .collect()
}

fn vec_text(value: &Value, n: usize, what: &str) -> anyhow::Result<String> {
    Ok(vec_n(value, n, what)?
        .into_iter()
        .map(fmt_num)
        .collect::<Vec<_>>()
        .join(","))
}

/// 规格里允许出现的键。**严格模式**：白名单之外的键直接报错退出。
const SPEC_KEYS: &[&str] = &["tool_id", "segments"];
/// 段级允许的键。
const SEG_KEYS: &[&str] = &[
    "mode", "cartesian", "delta_rad", "xyz_mm", "rpy_deg", "pos", "rot", "next", "wait_s",
];
/// `pos` 允许的键（直线/折线的距离**只有** `dist_mm`，不接受任何别名）。
const POS_KEYS: &[&str] = &[
    "eq", "dir", "dist_mm", "points", "tangent", "radial", "radius_mm", "angle_deg", "scale",
    // 绝对点位（eq = goto）：终点 X,Y,Z（mm）
    "xyz_mm",
    // 螺旋（eq = helix）：轴 + 径向 + 半径 + 螺距 + 圈数
    "axis", "pitch_mm", "turns",
];
/// `pos.points[]` 允许的键。
const POS_POINT_KEYS: &[&str] = &["dir", "dist_mm"];
/// `rot` 允许的键。
const ROT_KEYS: &[&str] = &["eq", "axis", "angle_deg", "spin", "rpy_deg"];

/// 严格校验键名：白名单之外的键**直接报错**，不再静默忽略。
/// 典型场景：把 `dist_mm` 写成了别的名字（例如 `rdist_mm`）——静默回落默认值会让
/// 轨迹与预期差几十倍却不报错。这里一律拒绝，并把允许的字段一并打印出来。
fn check_keys(value: &Value, what: &str, allowed: &[&str]) -> anyhow::Result<()> {
    let Some(obj) = value.as_object() else {
        anyhow::bail!("{what} 必须是 JSON 对象，收到 {value}");
    };
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        anyhow::bail!(
            "{what} 里有无法识别的字段：{}（允许的字段：{}）",
            unknown.join(", "),
            allowed.join(", ")
        );
    }
    Ok(())
}

fn pos_token(eq: &str) -> Option<&'static str> {
    match eq.trim().to_ascii_lowercase().as_str() {
        "hold" | "0" | "不动" => Some("0"),
        "line" | "1" | "直线" => Some("1"),
        "polyline" | "2" | "poly" | "折线" => Some("2"),
        "arc" | "3" | "circle" | "圆弧" => Some("3"),
        "goto" | "4" | "point" | "点位" | "绝对点位" => Some("4"),
        "helix" | "5" | "螺旋" | "螺旋线" => Some("5"),
        _ => None,
    }
}

fn rot_token(eq: &str) -> Option<&'static str> {
    match eq.trim().to_ascii_lowercase().as_str() {
        "hold" | "0" | "不动" => Some("0"),
        "axis" | "axis_angle" | "1" | "定轴" => Some("1"),
        "goto" | "2" | "姿态点位" | "绝对姿态" => Some("2"),
        _ => None,
    }
}

fn next_token(next: &str) -> Option<&'static str> {
    match next.trim().to_ascii_lowercase().as_str() {
        "finish" | "0" => Some("0"),
        "merge" | "1" => Some("1"),
        "separate" | "2" => Some("2"),
        "redo" | "3" => Some("3"),
        _ => None,
    }
}

/// 规格 JSON → 终端输入行序列。顺序必须与 `interactive` 的问询顺序**逐行对齐**：
/// 工具编号 → 每段（模式 → 参数 → 与下一段的关系 → 停顿）。
///
/// 末段强制 `finish`；只有"结束 / 分段"才问本段停顿，拼接不问（接缝连续，段末不停）。
/// 返回 `(提示说明, 实际输入行)` 列表，说明只用于打印给人看。
pub fn build_steps(spec: &Value) -> anyhow::Result<Vec<SpecStep>> {
    // 严格键名校验：写错/不支持的字段一律报错，不静默回落默认值。
    check_keys(spec, "规格顶层", SPEC_KEYS)?;
    let mut steps: Vec<SpecStep> = Vec::new();

    // 1) 工具编号（空 = config.tool.active_id）
    let tool_line = match spec.get("tool_id") {
        None => String::new(),
        Some(v) if v.is_null() => String::new(),
        Some(v) => fmt_num(as_f64(v, "tool_id")?),
    };
    steps.push(("选择工具编号（空 = config 默认）".to_string(), tool_line));

    // 2) 每段
    let segs = spec
        .get("segments")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("规格里没有 segments 数组"))?;
    ensure!(!segs.is_empty(), "规格的 segments 不能为空");

    for (i, seg) in segs.iter().enumerate() {
        let tag = format!("第 {} 段", i + 1);
        check_keys(seg, &tag, SEG_KEYS)?;
        let mode = seg
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("free_pose")
            .trim()
            .to_ascii_lowercase();
        let is_joint = mode == "joint" || mode == "1";
        let mode_line = if is_joint { "1" } else { "0" };
        steps.push((format!("{tag} · 规划模式"), mode_line.to_string()));

        if is_joint {
            let use_cart = seg.get("cartesian").and_then(Value::as_bool).unwrap_or(false);
            let cart_line = if use_cart { "y" } else { "n" };
            steps.push((format!("{tag} · 改用笛卡尔位姿输入终点？"), cart_line.to_string()));
            if use_cart {
                let xyz = seg.get("xyz_mm").ok_or_else(|| anyhow::anyhow!("{tag} cartesian=true 需要 xyz_mm"))?;
                let rpy = seg.get("rpy_deg").ok_or_else(|| anyhow::anyhow!("{tag} cartesian=true 需要 rpy_deg"))?;
                steps.push((format!("{tag} · 终点位置 X,Y,Z(mm)"), vec_text(xyz, 3, "xyz_mm")?));
                steps.push((format!("{tag} · 终点姿态 R,P,Y(deg)"), vec_text(rpy, 3, "rpy_deg")?));
            } else {
                let delta = seg
                    .get("delta_rad")
                    .ok_or_else(|| anyhow::anyhow!("{tag} joint 模式需要 delta_rad（6 个关节增量）"))?;
                steps.push((format!("{tag} · 关节增量 ΔJ1..ΔJ6(rad)"), vec_text(delta, 6, "delta_rad")?));
            }
        } else {
            // 位置方程
            let pos = seg.get("pos").cloned().unwrap_or_else(|| serde_json::json!({ "eq": "hold" }));
            check_keys(&pos, &format!("{tag} 的 pos"), POS_KEYS)?;
            let eq = pos.get("eq").and_then(Value::as_str).unwrap_or("hold");
            let token = pos_token(eq).ok_or_else(|| {
                anyhow::anyhow!(
                    "{tag} 位置方程 {eq:?} 不认识（hold / line / polyline / arc / goto / helix）"
                )
            })?;
            steps.push((format!("{tag} · 位置方程"), token.to_string()));
            match token {
                "1" => {
                    let dir = pos.get("dir").ok_or_else(|| anyhow::anyhow!("{tag} line 需要 dir"))?;
                    steps.push((format!("{tag} · 直线方向向量"), vec_text(dir, 3, "pos.dir")?));
                    steps.push((format!("{tag} · 直线距离(mm)"), fmt_num(num_or(&pos, "dist_mm", 100.0, "pos")?)));
                    steps.push((format!("{tag} · 位置幅值放缩"), fmt_num(num_or(&pos, "scale", 1.0, "pos")?)));
                }
                "2" => {
                    let pts = pos
                        .get("points")
                        .and_then(Value::as_array)
                        .ok_or_else(|| anyhow::anyhow!("{tag} polyline 需要 points: [[dir],[dist_mm]] 列表"))?;
                    ensure!(!pts.is_empty(), "{tag} polyline 的 points 不能为空");
                    steps.push((format!("{tag} · 折线段数"), pts.len().to_string()));
                    for (k, item) in pts.iter().enumerate() {
                        check_keys(item, &format!("{tag} 的 points[{k}]"), POS_POINT_KEYS)?;
                        let dir = item
                            .get("dir")
                            .ok_or_else(|| anyhow::anyhow!("{tag} 折线第 {} 段缺 dir", k + 1))?;
                        steps.push((
                            format!("{tag} · 折线第 {} 段方向", k + 1),
                            vec_text(dir, 3, &format!("points[{k}].dir"))?,
                        ));
                        steps.push((
                            format!("{tag} · 折线第 {} 段距离(mm)", k + 1),
                            fmt_num(num_or(item, "dist_mm", 50.0, &format!("points[{k}]"))?),
                        ));
                    }
                    steps.push((format!("{tag} · 位置幅值放缩"), fmt_num(num_or(&pos, "scale", 1.0, "pos")?)));
                }
                "3" => {
                    let tangent = pos.get("tangent").ok_or_else(|| anyhow::anyhow!("{tag} arc 需要 tangent"))?;
                    let radial = pos.get("radial").ok_or_else(|| anyhow::anyhow!("{tag} arc 需要 radial"))?;
                    steps.push((format!("{tag} · 圆弧切向向量"), vec_text(tangent, 3, "pos.tangent")?));
                    steps.push((format!("{tag} · 圆弧径向向量"), vec_text(radial, 3, "pos.radial")?));
                    steps.push((format!("{tag} · 圆弧半径(mm)"), fmt_num(num_or(&pos, "radius_mm", 100.0, "pos")?)));
                    steps.push((format!("{tag} · 圆弧角度(deg)"), fmt_num(num_or(&pos, "angle_deg", 90.0, "pos")?)));
                    steps.push((format!("{tag} · 位置幅值放缩"), fmt_num(num_or(&pos, "scale", 1.0, "pos")?)));
                }
                // 绝对点位：`t=1` 精确落在给定点（不问幅值放缩——点位是硬约束）
                "4" => {
                    let xyz = pos
                        .get("xyz_mm")
                        .ok_or_else(|| anyhow::anyhow!("{tag} goto 需要 xyz_mm（终点 X,Y,Z，mm）"))?;
                    steps.push((format!("{tag} · 绝对点位 X,Y,Z(mm)"), vec_text(xyz, 3, "pos.xyz_mm")?));
                }
                // 螺旋：轴 + 径向 + 半径 + 螺距 + 圈数（不问幅值放缩）
                "5" => {
                    let axis = pos
                        .get("axis")
                        .ok_or_else(|| anyhow::anyhow!("{tag} helix 需要 axis（螺旋轴方向）"))?;
                    let radial = pos
                        .get("radial")
                        .ok_or_else(|| anyhow::anyhow!("{tag} helix 需要 radial（起点指向圆心）"))?;
                    steps.push((format!("{tag} · 螺旋轴方向向量"), vec_text(axis, 3, "pos.axis")?));
                    steps.push((format!("{tag} · 螺旋径向向量"), vec_text(radial, 3, "pos.radial")?));
                    steps.push((format!("{tag} · 半径(mm)"), fmt_num(num_or(&pos, "radius_mm", 10.0, "pos")?)));
                    steps.push((format!("{tag} · 螺距(mm/圈)"), fmt_num(num_or(&pos, "pitch_mm", 2.0, "pos")?)));
                    steps.push((format!("{tag} · 圈数"), fmt_num(num_or(&pos, "turns", 3.0, "pos")?)));
                }
                _ => {} // hold：无参数
            }

            // 姿态方程
            let rot = seg.get("rot").cloned().unwrap_or_else(|| serde_json::json!({ "eq": "hold" }));
            check_keys(&rot, &format!("{tag} 的 rot"), ROT_KEYS)?;
            let req = rot.get("eq").and_then(Value::as_str).unwrap_or("hold");
            let rtok = rot_token(req).ok_or_else(|| {
                anyhow::anyhow!("{tag} 姿态方程 {req:?} 不认识（hold / axis）")
            })?;
            steps.push((format!("{tag} · 姿态方程"), rtok.to_string()));
            if rtok == "1" {
                let axis = rot.get("axis").ok_or_else(|| anyhow::anyhow!("{tag} axis 需要 axis"))?;
                steps.push((format!("{tag} · 旋转轴方向向量"), vec_text(axis, 3, "rot.axis")?));
                steps.push((format!("{tag} · 旋转角度(deg)"), fmt_num(num_or(&rot, "angle_deg", 90.0, "rot")?)));
                steps.push((format!("{tag} · 姿态自旋放缩"), fmt_num(num_or(&rot, "spin", 1.0, "rot")?)));
            }
            // 绝对姿态：`t=1` 精确落在给定 R,P,Y（不问自旋放缩）
            if rtok == "2" {
                let rpy = rot
                    .get("rpy_deg")
                    .ok_or_else(|| anyhow::anyhow!("{tag} 姿态 goto 需要 rpy_deg（终点 R,P,Y，度）"))?;
                steps.push((format!("{tag} · 绝对姿态 R,P,Y(deg)"), vec_text(rpy, 3, "rot.rpy_deg")?));
            }
        }

        // 3) 与下一段的关系（末段强制 finish）
        let last = i + 1 == segs.len();
        let raw_next = if last {
            "finish".to_string()
        } else {
            seg.get("next").and_then(Value::as_str).unwrap_or("finish").to_string()
        };
        let ntok = next_token(&raw_next)
            .ok_or_else(|| anyhow::anyhow!("{tag} next={raw_next:?} 不认识（finish/merge/separate/redo）"))?;
        if last && ntok != "0" {
            println!("[警告] 第 {} 段是最后一段，next 已强制改为 finish", i + 1);
        }
        steps.push((format!("{tag} · 与下一段的关系"), ntok.to_string()));

        // 4) 只有"结束"或"分段"才问本段停顿（拼接不问）
        if ntok == "0" || ntok == "2" {
            steps.push((
                format!("{tag} · 本段执行完后停顿(秒, 最小 1.0)"),
                fmt_num(num_or(seg, "wait_s", 1.0, &tag)?),
            ));
        }
    }
    Ok(steps)
}

/// 跑一次导入：读规格 → 翻译成输入行 → 用同一个 exe 起子进程跑完。
///
/// 返回 `Ok(true)` = 子进程正常退出（轨迹已按 `--out` / `paths.planning_traj_json` 写出）；
/// `Ok(false)` = 子进程失败（规划失败 / 校验未通过 / 拼接失败等），调用方应回到菜单重新选择。
pub fn run_import(cfg: &AppConfig) -> anyhow::Result<bool> {
    let path = spec_path(cfg);
    ensure!(
        path.exists(),
        "找不到规格文件 {}：请把 spec_traj.json 放到该目录，或回到菜单选 1 手动输入",
        path.display()
    );
    let spec = load_spec(&path)?;
    let steps = build_steps(&spec)?;
    let seg_count = spec
        .get("segments")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);

    println!();
    println!("[导入] 规格文件：{}（{} 段，{} 行输入）", path.display(), seg_count, steps.len());
    for (k, (desc, line)) in steps.iter().enumerate() {
        println!("  {:>3}. {:<36} ← {:?}", k + 1, desc, line);
    }
    std::io::stdout().flush().ok();

    let exe = std::env::current_exe().context("取当前可执行文件路径失败")?;
    // 融合后的 `current_exe()` 是 `arm_app.exe`，它默认先打一级菜单、等菜单输入——
    // 直接喂"工具/模式/方程"序列会全部错位。这里给子进程加一个**内部**参数，
    // 让它跳过菜单直达「4.1 手工规划」（这不是用户可见的命令行选项）。
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if !args.iter().any(|a| a == INTERNAL_PLANNING_ARG) {
        args.insert(0, INTERNAL_PLANNING_ARG.to_string());
    }
    println!("[导入] 启动子进程：{} {}", exe.display(), args.join(" "));
    std::io::stdout().flush().ok();

    let mut child = Command::new(&exe)
        .args(&args)
        // 子进程是批处理：显式去掉"按交互处理"的声明，否则它会去读"规划方式"那一行，
        // 把规格序列整段错位一格（工具编号被当成规划方式）。
        .env_remove("MY_ARM_APP_INTERACTIVE")
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("启动子进程失败: {}", exe.display()))?;
    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("子进程 stdin 不可用"))?;
        for (_, line) in &steps {
            writeln!(stdin, "{line}").context("向子进程写入输入行失败")?;
        }
        stdin.flush().ok();
    }
    // 轮询等子进程结束，而不是 `child.wait()`：`wait()` 没有超时，子进程一旦挂住
    // （卡在某个问询、Bullet/Orbbec 初始化、或写 target 被占用），父进程就在这一行
    // 永久阻塞，而进度输出全在子进程那边——界面上只剩"什么都不动"，无法与死锁区分。
    let deadline = Instant::now() + IMPORT_TIMEOUT;
    let status = loop {
        match child.try_wait().context("查询子进程状态失败")? {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                // 先杀再收尸：只 kill 不 wait 会留下未回收的进程句柄。
                let _ = child.kill();
                let _ = child.wait();
                anyhow::bail!(
                    "导入超时（{} s）：子进程无响应，已终止。请回到菜单改用 1 手动输入，或检查子进程最后一行输出",
                    IMPORT_TIMEOUT.as_secs()
                );
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    if status.success() {
        println!("[导入] 完成（子进程退出码 0）");
        Ok(true)
    } else {
        println!("[导入] 失败：子进程退出码 {:?}（详见上方输出）", status.code());
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `goto` / `helix` 与 `rot: goto` 必须翻译成**与终端问询顺序逐行对齐**的输入行。
    ///
    /// 位置方程 `goto` 只问一次 X,Y,Z（1 行）；`helix` 问轴/径向/半径/螺距/圈数（5 行）；
    /// 姿态 `goto` 问一次 R,P,Y（1 行）。**都没有幅值/自旋放缩**——是点位硬约束。
    #[test]
    fn goto_and_helix_step_order() {
        let spec = json!({
            "tool_id": 0,
            "segments": [
                { "mode": "free_pose",
                  "pos": {"eq": "goto", "xyz_mm": [100.0, 0.0, 300.0]},
                  "rot": {"eq": "goto", "rpy_deg": [180.0, 0.0, 0.0]},
                  "next": "finish", "wait_s": 0.5 },
                { "mode": "free_pose",
                  "pos": {"eq": "helix", "axis": [0, 0, 1], "radial": [-1, 0, 0],
                          "radius_mm": 5, "pitch_mm": 1, "turns": 2},
                  "rot": {"eq": "hold"},
                  "next": "finish" }
            ]
        });
        let steps = build_steps(&spec).expect("goto/helix 应能翻译");
        let lines: Vec<&str> = steps.iter().map(|(_, l)| l.as_str()).collect();
        assert_eq!(lines[0], "0", "工具编号");
        assert_eq!(lines[1], "0", "段1 模式 free_pose");
        assert_eq!(lines[2], "4", "段1 位置方程 goto");
        assert_eq!(lines[3], "100,0,300", "段1 终点 X,Y,Z");
        assert_eq!(lines[4], "2", "段1 姿态方程 goto");
        assert_eq!(lines[5], "180,0,0", "段1 终点 R,P,Y");
        assert_eq!(lines[6], "0", "段1 与下一段：finish");
        assert_eq!(lines[7], "0.5", "段1 停顿");
        assert_eq!(lines[8], "0", "段2 模式 free_pose");
        assert_eq!(lines[9], "5", "段2 位置方程 helix");
        assert_eq!(lines[10], "0,0,1", "螺旋轴");
        assert_eq!(lines[11], "-1,0,0", "螺旋径向");
        assert_eq!(lines[12], "5", "半径");
        assert_eq!(lines[13], "1", "螺距");
        assert_eq!(lines[14], "2", "圈数");
        assert_eq!(lines[15], "0", "段2 姿态方程 hold");
        assert_eq!(lines.len(), 18, "2 段共 18 行（含工具与两处停顿）");
    }

    /// 不认识的方程名必须报错，且提示里列出全部可用方程。
    #[test]
    fn unknown_equation_lists_all() {
        let spec = json!({
            "tool_id": 0,
            "segments": [{ "pos": {"eq": "spiral"}, "rot": {"eq": "hold"} }]
        });
        let err = build_steps(&spec).unwrap_err().to_string();
        assert!(err.contains("goto") && err.contains("helix"), "错误提示应列出 goto/helix：{err}");
    }
}
