//! 终端问询层：本文件负责"打提示 + 取一行 + 解析/重问 + 按 EOF 策略兜底"。
//!
//! 分工：[`crate::public::input`] 只管通道（唯一 stdin 读线程、队列、busy 分流），
//! 这里经 `read_line_opt()` 取行，**不自己读 stdin**，也不提供"读一行"的第二份实现。
//!
//! 各个流程对**EOF（无 stdin / 管道提前结束）**的期望不同：
//! - 批处理/生成端要让 EOF 回落到默认值，否则 `run_all_schemes.py` 这类脚本会中途报错；
//! - 方程选择要让 EOF 当成"用户取消"，因为没有合理默认值。
//! 所以这里只留一套函数，由调用点用 [`Eof`] 选策略：
//!
//! ```text
//! line(p) -> Option<String>       底一层：EOF 返回 None，由调用方自己决定（如"EOF = 继续"）
//! line_required(p) -> Result      同 line，但 EOF 直接当"取消"报错
//! number(p, d, Eof::Fallback)     EOF / 空回车 → d
//! number(p, d, Eof::Cancel)       EOF → 报错取消
//! ```
//!
//! 约定：所有输入都先 `trim()`；空回车一律等于"用默认值"。

use std::io::{self, Write};

/// EOF（没有 stdin / 管道提前结束）时的处理策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eof {
    /// 回落到调用方给的默认值：批处理只拿到默认行为，不会中断。
    Fallback,
    /// 视为"用户取消"：报错退出。用于没有合理默认值、必须由人决定的输入。
    Cancel,
}

/// 读一行（已 `trim()`）；EOF 返回 `None`。
///
/// 底层读 stdin 统一在 [`crate::public::input`]（全进程唯一读者）；本函数只负责
/// "打提示 + 判 EOF"。想要"EOF 当取消"用 [`line_required`]；
/// 只要一行、EOF 视空的调用点直接写 `prompt::line(..).unwrap_or_default()`。
pub fn line(prompt: &str) -> Option<String> {
    // 结构性误用守卫：`busy_guard` 生效期间读到的行只置停止标志、不进队列，此时读行会
    // 阻塞（或把用户的"停止"吃掉）。命令循环里出现这种写法必然是 bug，debug 下直接炸出来；
    // release 不拦（现场不能因为一个断言把动作停在半路）。
    debug_assert!(
        !crate::public::input::is_busy(),
        "busy_guard 生效期间不许调 prompt::*（那一行会被当成停止信号吃掉）"
    );
    print!("{}", prompt);
    io::stdout().flush().ok();
    let text = crate::public::input::read_line_opt();
    // 终端里有本地回显，用户敲的回车自己会换行；管道/前端里没有回显，
    // 不补这一下下一个提示会粘在同一行（前端就是这么看到两个问句混行的）。
    if text.is_some() && !stdin_is_tty() {
        println!();
    }
    text
}

/// 判断 stdin 是不是终端——**不能**直接 `io::stdin().is_terminal()`：
/// 它会拿 `stdin` 的全局锁，而 `input_hub` 的读线程正持着那把锁阻塞在 `read_line` 上，
/// 主线程会卡到下一次输入才能继续（"第一次回车不生效、要按两次"就是这么来的）。
///
/// Windows 下直接问 OS：`GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE))`。
/// 语义与 `is_terminal()` 完全一致（真终端 true；重定向/管道/无控制台 false），
/// 而 `CONIN$` 只看"有没有控制台"、不管 stdin 是否被重定向——脚本里会误判成终端，
/// 所以不用它。这里也不经过 std 的 stdin 锁。
pub(crate) fn stdin_is_tty() -> bool {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetStdHandle(n: u32) -> isize;
            fn GetConsoleMode(h: isize, mode: *mut u32) -> i32;
        }
        let h = GetStdHandle(0xFFFF_FFF6); // STD_INPUT_HANDLE = -10
        if h == 0 || h == -1 {
            return false;
        }
        let mut mode = 0u32;
        GetConsoleMode(h, &mut mode) != 0
    }
    #[cfg(not(windows))]
    {
        std::io::IsTerminal::is_terminal(&io::stdin())
    }
}

/// 读一行；EOF 视为"用户取消"，返回错误而不是死循环（等价于 `Eof::Cancel` 的 [`line`]）。
pub fn line_required(prompt: &str) -> anyhow::Result<String> {
    line(prompt).ok_or_else(|| anyhow::Error::new(EofCancelled))
}

/// `Eof::Cancel` 命中 EOF 时返回的错误。
///
/// 单独定义一个类型，调用方可以 `err.downcast_ref::<EofCancelled>()` 区分
/// "用户输错了参数（可以重问）"与"终端已经没有输入了（再问也只会无限重复）"。
/// 规划端用它避免"EOF → 重新规划 → 又 EOF"的死循环。
#[derive(Debug)]
pub struct EofCancelled;

impl std::fmt::Display for EofCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "终端输入已结束（EOF），已取消本次输入")
    }
}

impl std::error::Error for EofCancelled {}

/// EOF 的统一处理：回落默认值或报错取消。
fn on_eof<T>(eof: Eof, default: T, show: impl Fn(&T) -> String) -> anyhow::Result<T> {
    match eof {
        Eof::Fallback => {
            println!("  ! 终端输入已结束，按默认 {} 处理", show(&default));
            Ok(default)
        }
        Eof::Cancel => Err(anyhow::Error::new(EofCancelled)),
    }
}

/// 浮点数：空回车 / EOF(Fallback) 用默认值，格式错误重问（`NaN` / `inf` 也算格式错误）。
pub fn number(prompt: &str, default: f64, eof: Eof) -> anyhow::Result<f64> {
    loop {
        let text = match line(&format!("{}（默认 {:.2}）: ", prompt, default)) {
            Some(t) => t,
            None => return on_eof(eof, default, |d| format!("{:.2}", d)),
        };
        if text.is_empty() {
            return Ok(default);
        }
        match text.parse::<f64>() {
            Ok(v) if v.is_finite() => return Ok(v),
            _ => println!("  ! 需要数字，收到 {:?}，请重新输入", text),
        }
    }
}

/// 正整数：空回车 / EOF(Fallback) 用默认值，非法输入重问（`3` 与 `3.0` 都接受）。
pub fn positive_int(prompt: &str, default: usize, eof: Eof) -> anyhow::Result<usize> {
    loop {
        let text = match line(&format!("{}（默认 {}）: ", prompt, default)) {
            Some(t) => t,
            None => return on_eof(eof, default, |d| d.to_string()),
        };
        if text.is_empty() {
            return Ok(default);
        }
        match text.parse::<f64>() {
            Ok(v) if v >= 1.0 && (v.round() - v).abs() < 1e-9 => return Ok(v.round() as usize),
            Ok(v) => println!("  ! 需要正整数，收到 {}，请重新输入", v),
            Err(_) => println!("  ! 需要正整数，收到 {:?}，请重新输入", text),
        }
    }
}

/// 0~255 的整数（工具编号这类允许 0）：空回车 / EOF(Fallback) 用默认值，非法输入重问。
pub fn u8_value(prompt_text: &str, default: u8, eof: Eof) -> anyhow::Result<u8> {
    loop {
        let text = match line(&format!("{}（默认 {}）: ", prompt_text, default)) {
            Some(t) => t,
            None => return on_eof(eof, default, |d| d.to_string()),
        };
        if text.is_empty() {
            return Ok(default);
        }
        match text.parse::<u8>() {
            Ok(v) => return Ok(v),
            Err(_) => println!("  ! 需要 0~255 的整数，收到 {:?}，请重新输入", text),
        }
    }
}

/// N 元浮点向量：支持 `1,2,3` / `1 2 3` / `[1, 2, 3]`；空回车 / EOF(Fallback) 用默认值，长度不对重问。
pub fn vec_n<const N: usize>(prompt: &str, default: [f64; N], eof: Eof) -> anyhow::Result<[f64; N]> {
    let show = |v: &[f64; N]| {
        v.iter()
            .map(|x| format!("{:.3}", x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    loop {
        let text = match line(&format!("{}（默认 {}）: ", prompt, show(&default))) {
            Some(t) => t,
            None => return on_eof(eof, default, |d| show(d)),
        };
        if text.is_empty() {
            return Ok(default);
        }
        let cleaned = text.replace(|c: char| c == '[' || c == ']' || c == '，', " ");
        let parts: Vec<&str> = cleaned
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() != N {
            println!("  ! 需要 {} 个数，收到 {:?}，请重新输入", N, text);
            continue;
        }
        let mut out = [0.0_f64; N];
        let mut ok = true;
        for (k, part) in parts.iter().enumerate() {
            match part.parse::<f64>() {
                Ok(v) if v.is_finite() => out[k] = v,
                _ => {
                    println!("  ! 第 {} 个数 {:?} 不是有效数字", k + 1, part);
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return Ok(out);
        }
    }
}

/// 三元素向量的便捷封装（位置 / 姿态 / 方向向量）。
pub fn vec3(prompt: &str, default: [f64; 3], eof: Eof) -> anyhow::Result<[f64; 3]> {
    vec_n::<3>(prompt, default, eof)
}

/// 六元素向量的便捷封装（关节增量 / 位姿）。
pub fn vec6(prompt: &str, default: [f64; 6], eof: Eof) -> anyhow::Result<[f64; 6]> {
    vec_n::<6>(prompt, default, eof)
}

/// y/N 确认：空回车 / EOF(Fallback) 用默认值，无法识别的输入重问。
pub fn confirm(prompt: &str, default: bool, eof: Eof) -> anyhow::Result<bool> {
    let label = |v: bool| if v { "Y" } else { "N" };
    loop {
        let text = match line(&format!(
            "{}（Y/N，回车 = {}）: ",
            prompt,
            label(default)
        )) {
            Some(t) => t,
            None => return on_eof(eof, default, |d| label(*d).to_string()),
        };
        match text.to_ascii_lowercase().as_str() {
            "" => return Ok(default),
            "y" | "yes" | "是" => return Ok(true),
            "n" | "no" | "否" => return Ok(false),
            _ => println!("  ! 请输入 y 或 n，收到 {:?}", text),
        }
    }
}

/// EOF 时要怎么办（[`pick`] 用）。
///
/// **必须显式声明**：7 处手写选项循环各写各的 EOF 行为，出现过
/// "`ask_next` 的 EOF = 结束并保存"——批处理序列提前耗尽时会静默写出半截轨迹。
#[derive(Debug, Clone, Copy)]
pub enum PickEof<T> {
    /// EOF = 用户取消（报 `EofCancelled`，调用方中止）
    Cancel,
    /// EOF = 回落给定默认值（批处理友好）
    Fallback(T),
}

/// 单选：给定"输入文本 → 值"的对照表，读一行并返回匹配值；无法识别则重问。
///
/// 与 [`choice`] 的区别：`choice` 自带菜单展示（方程类型那种），EOF 固定取消；
/// 本函数**只负责读行 + 匹配 + 重问 + EOF 策略**，选项的打印由调用点决定——
/// 这样"每组选项的提示文本"仍留在原处，而"EOF 该怎么办"被收敛成一个显式参数。
///
/// 空回车 = `on_empty`（现场习惯：回车走默认项）。
pub fn pick<T: Copy>(
    prompt: &str,
    opts: &[(&str, T)],
    on_empty: T,
    eof: PickEof<T>,
) -> anyhow::Result<T> {
    loop {
        let text = match line(prompt) {
            Some(t) => t,
            None => {
                return match eof {
                    PickEof::Cancel => Err(anyhow::Error::new(EofCancelled)),
                    PickEof::Fallback(v) => {
                        println!("  ! 终端输入已结束，按默认项处理");
                        Ok(v)
                    }
                };
            }
        };
        let t = text.trim();
        if t.is_empty() {
            return Ok(on_empty);
        }
        if let Some((_, v)) = opts.iter().find(|(k, _)| k.eq_ignore_ascii_case(t)) {
            return Ok(*v);
        }
        let allowed = opts.iter().map(|(k, _)| *k).collect::<Vec<_>>().join(" / ");
        println!("  ! 收到 {t:?}，请输入 {allowed}");
    }
}

/// 通用单选：打印 `all` 的序号与说明，按序号或英文名读一行，认不出就重问。
///
/// EOF 固定按"取消"处理（方程类型这类输入没有合理默认值）：`from_input` 认不出就重问。
pub fn choice<T, F, G, H>(
    title: &str,
    all: &[T],
    from_input: F,
    index_of: G,
    describe: H,
) -> anyhow::Result<T>
where
    T: Copy,
    F: Fn(&str) -> Option<T>,
    G: Fn(&T) -> usize,
    H: Fn(&T) -> &'static str,
{
    println!();
    println!("{}", title);
    for item in all {
        println!("  {} | {}", index_of(item), describe(item));
    }
    loop {
        let text = line_required("请选择（输入序号或英文名）: ")?;
        if text.is_empty() {
            println!("  ! 不能为空");
            continue;
        }
        if let Some(item) = from_input(&text) {
            println!("[选择] 已选择：{}", describe(&item));
            return Ok(item);
        }
        println!("  ! 无法识别 {:?}，请重新输入", text);
    }
}
