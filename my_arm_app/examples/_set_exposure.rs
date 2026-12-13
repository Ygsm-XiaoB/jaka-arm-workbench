//! 打开相机的**自动曝光 / 自动白平衡**（独立小工具：只连相机设属性，不开流、不采图）。
//!
//! 现场遇到过：自动曝光被关掉后，彩色画面固定在很短的曝光上，灰度图整体只有 20~70，
//! 即使补光也几乎全黑——而深度（红外派生）不受影响，容易误判成"环境光不足"。
//! 本工具把这两个开关打开，并用 `get` 回读确认生效。
//!
//! # 用法
//!
//! ```text
//! _set_exposure.exe            # 打开自动曝光 + 自动白平衡（推荐）
//! _set_exposure.exe off        # 关掉自动曝光（改成手动）
//! _set_exposure.exe 5000       # 关自动曝光、直接把曝光设成 5000（单位见 SDK，通常微秒级）
//! _set_exposure.exe status     # 只读当前状态，不改
//! ```
//!
//! # 说明
//!
//! - 属性是**写在相机里**的，设一次之后即使换进程也保持；但断电/重插可能恢复默认。
//! - 相机被别的进程（比如 `arm_app`）占用时可能设不上，先关掉其他程序。
//! - 属性号取自 `ObTypes.h` / `Property.h`：`OB_PROP_COLOR_AUTO_EXPOSURE_BOOL = 2000`、
//!   `OB_PROP_COLOR_EXPOSURE_INT = 2001`、`OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL = 2003`。

use std::ffi::c_void;

const PROP_COLOR_AUTO_EXPOSURE_BOOL: i32 = 2000;
const PROP_COLOR_EXPOSURE_INT: i32 = 2001;
const PROP_COLOR_AUTO_WHITE_BALANCE_BOOL: i32 = 2003;

#[link(name = "OrbbecSDK")]
unsafe extern "C" {
    fn ob_create_context(err: *mut *mut c_void) -> *mut c_void;
    fn ob_query_device_list(ctx: *mut c_void, err: *mut *mut c_void) -> *mut c_void;
    fn ob_device_list_get_count(list: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_device_list_get_device(list: *mut c_void, index: u32, err: *mut *mut c_void) -> *mut c_void;
    fn ob_device_set_bool_property(
        dev: *mut c_void,
        prop: i32,
        value: bool,
        err: *mut *mut c_void,
    );
    fn ob_device_set_int_property(dev: *mut c_void, prop: i32, value: i32, err: *mut *mut c_void);
    fn ob_device_get_bool_property(dev: *mut c_void, prop: i32, err: *mut *mut c_void) -> bool;
    fn ob_device_get_int_property(dev: *mut c_void, prop: i32, err: *mut *mut c_void) -> i32;
    fn ob_error_get_status(err: *mut c_void) -> i32;
    fn ob_error_get_message(err: *mut c_void) -> *const std::os::raw::c_char;
    fn ob_delete_error(err: *mut c_void);
    fn ob_delete_device(dev: *mut c_void, err: *mut *mut c_void);
    fn ob_delete_device_list(list: *mut c_void, err: *mut *mut c_void);
    fn ob_delete_context(ctx: *mut c_void, err: *mut *mut c_void);
}

unsafe fn check(err: *mut c_void, what: &str) -> anyhow::Result<()> {
    if err.is_null() {
        return Ok(());
    }
    let status = unsafe { ob_error_get_status(err) };
    if status == 0 {
        unsafe { ob_delete_error(err) };
        return Ok(());
    }
    let msg_ptr = unsafe { ob_error_get_message(err) };
    let msg = if msg_ptr.is_null() {
        "（无消息）".to_string()
    } else {
        unsafe { std::ffi::CStr::from_ptr(msg_ptr) }
            .to_string_lossy()
            .into_owned()
    };
    unsafe { ob_delete_error(err) };
    anyhow::bail!("{what} 失败（status={status}）：{msg}")
}

fn main() -> anyhow::Result<()> {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let mode = arg.trim().to_ascii_lowercase();

    unsafe {
        let mut err: *mut c_void = std::ptr::null_mut();
        let ctx = ob_create_context(&mut err);
        check(err, "ob_create_context")?;
        anyhow::ensure!(!ctx.is_null(), "创建 context 返回空");

        let mut err: *mut c_void = std::ptr::null_mut();
        let list = ob_query_device_list(ctx, &mut err);
        check(err, "ob_query_device_list")?;
        let n = ob_device_list_get_count(list, &mut std::ptr::null_mut());
        println!("[设备] 发现 {n} 台");
        anyhow::ensure!(n > 0, "没找到相机：检查 USB 与是否被其他程序占用");

        let dev = ob_device_list_get_device(list, 0, &mut std::ptr::null_mut());
        anyhow::ensure!(!dev.is_null(), "取第一台设备失败");

        // 回读当前状态
        let mut e1: *mut c_void = std::ptr::null_mut();
        let ae = ob_device_get_bool_property(dev, PROP_COLOR_AUTO_EXPOSURE_BOOL, &mut e1);
        let ae_ok = check(e1, "get auto_exposure").is_ok();
        let mut e2: *mut c_void = std::ptr::null_mut();
        let ex = ob_device_get_int_property(dev, PROP_COLOR_EXPOSURE_INT, &mut e2);
        let ex_ok = check(e2, "get exposure").is_ok();
        let mut e3: *mut c_void = std::ptr::null_mut();
        let wb = ob_device_get_bool_property(dev, PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, &mut e3);
        let wb_ok = check(e3, "get auto_white_balance").is_ok();

        println!(
            "[当前] 自动曝光 {}   曝光值 {}   自动白平衡 {}",
            if ae_ok {
                format!("{ae}")
            } else {
                "读不到".into()
            },
            if ex_ok {
                ex.to_string()
            } else {
                "读不到".into()
            },
            if wb_ok {
                format!("{wb}")
            } else {
                "读不到".into()
            }
        );

        match mode.as_str() {
            "status" => {}
            "off" => {
                ob_device_set_bool_property(
                    dev,
                    PROP_COLOR_AUTO_EXPOSURE_BOOL,
                    false,
                    &mut std::ptr::null_mut(),
                );
                println!("[设置] 已关闭自动曝光（手动模式）");
            }
            _ if mode.parse::<i32>().is_ok() => {
                let v: i32 = mode.parse().unwrap();
                ob_device_set_bool_property(
                    dev,
                    PROP_COLOR_AUTO_EXPOSURE_BOOL,
                    false,
                    &mut std::ptr::null_mut(),
                );
                ob_device_set_int_property(dev, PROP_COLOR_EXPOSURE_INT, v, &mut std::ptr::null_mut());
                println!("[设置] 已关闭自动曝光，曝光值 = {v}");
            }
            _ => {
                ob_device_set_bool_property(
                    dev,
                    PROP_COLOR_AUTO_EXPOSURE_BOOL,
                    true,
                    &mut std::ptr::null_mut(),
                );
                ob_device_set_bool_property(
                    dev,
                    PROP_COLOR_AUTO_WHITE_BALANCE_BOOL,
                    true,
                    &mut std::ptr::null_mut(),
                );
                println!("[设置] 已打开自动曝光 + 自动白平衡");
            }
        }

        // 回读确认
        let mut e4: *mut c_void = std::ptr::null_mut();
        let ae2 = ob_device_get_bool_property(dev, PROP_COLOR_AUTO_EXPOSURE_BOOL, &mut e4);
        check(e4, "回读 auto_exposure")?;
        let mut e5: *mut c_void = std::ptr::null_mut();
        let ex2 = ob_device_get_int_property(dev, PROP_COLOR_EXPOSURE_INT, &mut e5);
        let ex2s = if check(e5, "回读 exposure").is_ok() {
            ex2.to_string()
        } else {
            "读不到".into()
        };
        println!("[确认] 自动曝光 = {ae2}   曝光值 = {ex2s}");

        ob_delete_device(dev, &mut std::ptr::null_mut());
        ob_delete_device_list(list, &mut std::ptr::null_mut());
        ob_delete_context(ctx, &mut std::ptr::null_mut());
    }
    Ok(())
}
