//! 统一菜单框架：一级菜单与所有二级菜单共用这一份实现。
//!
//! 规则（所有菜单必须一致，否则现场要记多套习惯）：
//! - **EOF（终端输入结束）→ 退出当前菜单**，不无限打屏；
//! - **空行 → 忽略**，不退出；
//! - **未知命令 → 提示后继续**；
//! - **命令返回 `Err` → 打印后继续**，绝不因一条命令失败带崩整个程序；
//! - **每条命令执行前复位全局停止标志**：否则上一次 Ctrl+C 的残留会让下一次复位/跟随
//!   第一步就报"收到 Ctrl+C 中止请求"。
//!
//! 读行一律经 `public::input`，菜单自己不碰 stdin。

use anyhow::Context;
use crate::public::input::read_line_opt;

pub struct Menu {
    title: String,
    lines: Vec<String>,
    prompt: String,
}

impl Menu {
    pub fn new(title: &str) -> Self {
        Self {
            title: title.to_string(),
            lines: Vec::new(),
            prompt: "请选择: ".to_string(),
        }
    }

    /// 追加一行菜单项（`  1 | 上电使能`）。
    pub fn item(mut self, key: &str, label: &str) -> Self {
        self.lines.push(format!("  {} | {}", key, label));
        self
    }

    /// 追加一行自定义说明（不参与解析）。
    pub fn hint(mut self, raw: &str) -> Self {
        self.lines.push(raw.to_string());
        self
    }

    pub fn prompt(mut self, p: &str) -> Self {
        self.prompt = p.to_string();
        self
    }

    pub fn print(&self) {
        println!();
        println!("=================== {} ===================", self.title);
        for l in &self.lines {
            println!("{}", l);
        }
    }

    /// 跑菜单。`dispatch(key, args)` 返回 `Ok(true)` 表示要退出本层菜单。
    pub fn run<F>(self, mut dispatch: F) -> anyhow::Result<()>
    where
        F: FnMut(&str, &[&str]) -> anyhow::Result<bool>,
    {
        loop {
            self.print();
            let Some(text) = read_line_opt() else {
                println!("[菜单] 终端输入已结束（EOF），退出「{}」", self.title);
                return Ok(());
            };
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let mut it = text.split_whitespace();
            let key = it.next().unwrap_or("");
            let args: Vec<&str> = it.collect();
            // 每条命令前复位停止标志（理由见模块头）。
            crate::public::utils::reset_stop_flag();
            println!();
            match dispatch(key, &args) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => println!("[失败] {e:#}"),
            }
        }
    }
}

/// 二级菜单的通用"回到上一层"提示行。
pub fn back_hint() -> &'static str {
    "  0 | 返回上一层"
}

/// 解析"回车用默认值"的整数选项。
pub fn arg_or_default(args: &[&str], idx: usize, default: &str) -> String {
    args.get(idx)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
        .to_string()
}

/// 要求一个参数存在（次级菜单里 `r <n>` 这类）。
pub fn need_arg<'a>(args: &'a [&'a str], idx: usize, what: &str) -> anyhow::Result<&'a str> {
    args.get(idx)
        .copied()
        .with_context(|| format!("缺少参数：{what}"))
}
