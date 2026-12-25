//! Orbbec Gemini 305 取流的构建期准备（附录 F §4）。
//!
//! 做两件事：
//!   ① **链接期**：把 `OrbbecSDK.lib` 所在目录告诉 rustc ——
//!      `src/vision/orbbec.rs` 用 `#[link(name = "OrbbecSDK")]` 声明了 SDK 的 C API。
//!   ② **运行期**：把 `OrbbecSDK.dll`、`OrbbecSDKConfig.xml` 与 `extensions/`
//!      复制到 example 可执行文件旁边（`target/<profile>/examples/`）。
//
// 为什么运行期的文件必须放到 exe 旁边：
//   - Windows 在**进程启动时**解析 import 表，DLL 不在 exe 目录 / System32 / PATH
//     里就直接起不来；等程序跑起来再 `SetDllDirectory` 已经来不及；
//   - SDK 初始化时按**工作目录**找 `OrbbecSDKConfig.xml` 与 `extensions/`
//     （见 `OrbbecSDKConfig.md`），直接双击 exe 时工作目录就是 exe 所在目录，
//     所以把这两样一起复制过去最省事。
//
// SDK 目录解析顺序：
//   ① 环境变量 `ORBBEC_SDK_DIR`（换位置/多版本时覆盖用）；
//   ② **工作区内自带的 `robot_control/third_party/orbbec-sdk-2.10.6`**（默认走这条：
//      构建与运行都不依赖工作区之外的文件，换机器 clone 下来就能编）；
//   ③ 本机系统安装路径（兜底，只有工作区那份被删掉时才会用到）。
// 三处都没有就 **构建期直接失败**：让链接器抛几十条未定义符号不解决任何问题。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// 工作区内自带的 SDK（相对于 `robot_control/`）。
const BUNDLED_SDK: &str = "third_party/orbbec-sdk-2.10.6";
/// 本机系统安装路径（兜底）。
const SYSTEM_SDK: &str = r"D:\OrbbecSDK 2.10.6";

/// 一个目录要同时有 `lib/OrbbecSDK.lib` 与 `bin/OrbbecSDK.dll` 才算可用。
fn is_valid_sdk(dir: &Path) -> bool {
    dir.join("lib").join("OrbbecSDK.lib").is_file() && dir.join("bin").join("OrbbecSDK.dll").is_file()
}

fn resolve_sdk_dir() -> Option<(PathBuf, &'static str)> {
    if let Ok(v) = env::var("ORBBEC_SDK_DIR") {
        let p = PathBuf::from(v.trim());
        if is_valid_sdk(&p) {
            return Some((p, "环境变量 ORBBEC_SDK_DIR"));
        }
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置"));
    if let Some(root) = manifest.parent() {
        let p = root.join(BUNDLED_SDK);
        if is_valid_sdk(&p) {
            return Some((p, "工作区 third_party"));
        }
    }
    let p = PathBuf::from(SYSTEM_SDK);
    if is_valid_sdk(&p) {
        return Some((p, "系统安装路径"));
    }
    None
}

/// 大小与修改时间都一致才跳过复制（避免每次构建都重写几十 MB）。
fn copy_if_changed(src: &Path, dst: &Path) -> std::io::Result<()> {
    if let (Ok(a), Ok(b)) = (fs::metadata(src), fs::metadata(dst)) {
        if a.len() == b.len() && a.modified().ok() == b.modified().ok() {
            return Ok(());
        }
    }
    if let Some(dir) = dst.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::copy(src, dst)?;
    Ok(())
}

fn copy_dir_all(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_dir_all(&from, &to)?;
        } else {
            copy_if_changed(&from, &to)?;
        }
    }
    Ok(())
}

/// 把 `opencv_world*.dll` 复制到每个可执行文件目录。
///
/// 库名从 `OPENCV_LINK_LIBS` 推导（取第一个），所以换 OpenCV 版本只改
/// `.cargo/config.toml` 那一处即可。找不到 dll 只告警：把 `OPENCV_BIN_DIR`
/// 加进 PATH 也能跑，不必因为部署失败让整个构建挂掉。
fn deploy_opencv(dirs: &[&PathBuf]) {
    let Some(bin) = env::var_os("OPENCV_BIN_DIR").map(PathBuf::from) else {
        println!("cargo:warning=启用了 vision_cv，但没设 OPENCV_BIN_DIR —— 运行时要自己保证 opencv_world*.dll 能被找到");
        return;
    };
    let dll_name = env::var("OPENCV_LINK_LIBS")
        .ok()
        .and_then(|s| {
            s.split(',')
                .map(str::trim)
                .find(|s| !s.is_empty())
                .map(|s| format!("{s}.dll"))
        })
        .unwrap_or_else(|| "opencv_world4100.dll".to_string());
    let src = bin.join(&dll_name);
    if !src.is_file() {
        println!(
            "cargo:warning=找不到 {}（检查 OPENCV_BIN_DIR 是否指向 build\\x64\\vc16\\bin）",
            src.display()
        );
        return;
    }
    for dir in dirs {
        if let Err(e) = copy_if_changed(&src, &dir.join(&dll_name)) {
            println!(
                "cargo:warning=OpenCV DLL 复制到 {} 失败（{e}）：运行时把 {} 加进 PATH 也可以",
                dir.display(),
                bin.display()
            );
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ORBBEC_SDK_DIR");

    let Some((sdk, how)) = resolve_sdk_dir() else {
        panic!(
            "未找到 Orbbec SDK（三处都没有）：\n\
             ① 环境变量 ORBBEC_SDK_DIR\n\
             ② 工作区 `robot_control/{BUNDLED_SDK}`\n\
             ③ 系统安装路径 `{SYSTEM_SDK}`\n\
             目录下应有 lib/OrbbecSDK.lib 与 bin/OrbbecSDK.dll。"
        );
    };
    // 默认就是用工作区那份；只有退到外部路径时才提示一句，免得每次编译都刷警告。
    if !how.starts_with("工作区") {
        println!("cargo:warning=Orbbec SDK 来自{how}（{}）", sdk.display());
    }
    let lib_dir = sdk.join("lib");
    let bin_dir = sdk.join("bin");
    if !lib_dir.join("OrbbecSDK.lib").is_file() {
        panic!(
            "`{}` 下没有 OrbbecSDK.lib，检查 ORBBEC_SDK_DIR 是否指到了 SDK 根目录",
            lib_dir.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // SDK 的 bin 目录内容变化（升级/换版本）时要重新部署
    println!("cargo:rerun-if-changed={}", bin_dir.display());

    // OUT_DIR 有两种形状（cargo 会因是否跑过 build script 而不同）：
    //   <target>/<profile>/build/<pkg>-<hash>/out
    //   <target>/<profile>/build/<pkg>/<hash>/out
    // 层数不稳定，所以不数层数，直接往上找名为 `build` 的那一级，取它的父目录。
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR 未设置"));
    let profile_dir = out_dir
        .ancestors()
        .find(|p| p.file_name().map(|n| n == "build").unwrap_or(false))
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .expect("OUT_DIR 结构异常（预期 .../target/<profile>/build/...）");
    let ex_dir = profile_dir.join("examples");
    // 单测产物在 `deps/` 下：静态链接了 import lib 的任何可执行文件，**进程启动**时
    // 就要解析 OrbbecSDK.dll —— 即使测试根本不碰相机。所以 deps/ 也要放一份。
    let deps_dir = profile_dir.join("deps");
    // 源码树根（随程序捆绑的 `asserts/` 在这里，后面要复制到 exe 旁边）
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR 未设置"));

    let mut failed: Option<(PathBuf, std::io::Error)> = None;
    // OpenCV 运行期 DLL（只有 `vision_cv` feature 才需要）：链接了 `opencv_world4100`
    // 的 import lib 的可执行文件在**进程启动**时就要解析它，跟 OrbbecSDK.dll 同理，
    // 必须放到 exe 旁边（examples/ 与 deps/）。
    if env::var_os("CARGO_FEATURE_VISION_CV").is_some() {
        // 还要放一份到 OUT_DIR：`cargo test` 的单测 exe 就落在
        // `<target>/<profile>/build/my_arm_app/<hash>/out/` 下，DLL 搜索路径只看
        // exe 自身目录，不会去看 `deps/`（否则单测启动就 STATUS_DLL_NOT_FOUND）。
        deploy_opencv(&[&ex_dir, &deps_dir, &out_dir]);
    }
    for dir in [ex_dir, deps_dir] {
        let deployed = (|| -> std::io::Result<()> {
            copy_if_changed(&bin_dir.join("OrbbecSDK.dll"), &dir.join("OrbbecSDK.dll"))?;
            let xml = bin_dir.join("OrbbecSDKConfig.xml");
            if xml.is_file() {
                copy_if_changed(&xml, &dir.join("OrbbecSDKConfig.xml"))?;
            }
            let ext = bin_dir.join("extensions");
            if ext.is_dir() {
                copy_dir_all(&ext, &dir.join("extensions"))?;
            }
            // 随程序捆绑的模型（URDF + mesh）也要放到 exe 旁边：`utils::asset_dir()` 优先取
            // "exe 同目录/asserts"，只有拿不到时才退回编译期源码树——不复制的话，把 exe
            // 拷到别的机器/目录就找不到 URDF，`FkSolver::new` 直接失败。
            let asserts = manifest.join("asserts");
            if asserts.is_dir() {
                copy_dir_all(&asserts, &dir.join("asserts"))?;
            }
            Ok(())
        })();
        if let Err(e) = deployed {
            failed = Some((dir, e));
            break;
        }
    }

    if let Some((dir, e)) = failed {
        println!(
            "cargo:warning=Orbbec SDK 运行期文件部署到 {} 失败（{e}）：运行 example 时请把 {} 加进 PATH，\
             并保证工作目录下有 OrbbecSDKConfig.xml 与 extensions/",
            dir.display(),
            bin_dir.display()
        );
    }
}
