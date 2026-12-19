//! 相机能力只读探测：一次打印出"这台相机到底能做什么"。
//!
//! **不开流、不采图、不写任何属性**，只做五件事：
//!
//! 1. 设备信息（型号、序列号、固件、连接方式、SDK 版本）；
//! 2. 传感器清单——设备到底暴露了哪些传感器（含左右 IR、左右彩色）；
//! 3. 每路流的规格组合（分辨率 × 格式 × 帧率），直接回答"某路流能不能开、开到多少"；
//! 4. 关键属性的支持情况与取值范围（激光投射、IR 曝光/增益/去畸变/数据源、左右解包）；
//! 5. 出厂标定（各传感器内参、左右 IR 互外参即基线）。
//!
//! # 为什么单独做一个工具
//!
//! 生产链路只用到彩色 + 深度两路，其它能力（左右 IR 原始图、IR 独立曝光、投影器）
//! 在 `src/vision/orbbec.rs` 里既没有声明、也没有界面能查。要判断"某个能力到底有没有"，
//! 跑这个工具即可，不需要改生产代码、也不需要为此改生产入口。
//!
//! # 用法
//!
//! ```text
//! _ir_probe.exe            # 只读枚举（默认，不开流）：设备 / 传感器 / 流规格 / 属性 / 标定
//! _ir_probe.exe device     # 只查设备信息
//! _ir_probe.exe streams    # 只查流规格
//! _ir_probe.exe props      # 只查属性支持与取值范围
//! _ir_probe.exe calib      # 只查标定（内参 / 左右 IR 基线）
//! _ir_probe.exe live       # 开左右 IR 流取 20 组帧（验同步与曝光）
//! _ir_probe.exe depth      # 开深度流验原生分辨率与 2×2 同值率
//! ```
//!
//! 只有 `live` / `depth` 会真正开流；默认与其余子命令都不开流、不写属性。
//!
//! # 前提
//!
//! - `OrbbecSDK.dll` 与 `OrbbecSDKConfig.xml` 由 `build.rs` 复制到 `target/<profile>/examples/`；
//! - 相机没被别的程序占用（`arm_app.exe` 会独占，先关掉）；
//! - 设备枚举与属性读取一般不需要摄像头权限；只有真正开流取帧才需要。

use std::ffi::{c_char, c_void};
use std::ptr;

// ==========================================================================
// SDK 常量（数值取自 third_party/orbbec-sdk-2.10.6/include/libobsensor/h）
// ==========================================================================

/// `ob_permission_type`：只读权限。
const PERM_READ: i32 = 1;
/// `ob_permission_type`：任意权限（用于问"这个属性到底支持不存在"）。
const PERM_ANY: i32 = 255;

// 属性号（`Property.h`）
const PROP_LASER_BOOL: i32 = 3;
const PROP_LASER_MODE_INT: i32 = 79;
const PROP_LASER_POWER_LEVEL_INT: i32 = 99;
const PROP_COLOR_AUTO_EXPOSURE_BOOL: i32 = 2000;
const PROP_COLOR_EXPOSURE_INT: i32 = 2001;
const PROP_IR_AUTO_EXPOSURE_BOOL: i32 = 2025;
const PROP_IR_EXPOSURE_INT: i32 = 2026;
const PROP_IR_GAIN_INT: i32 = 2027;
const PROP_IR_CHANNEL_DATA_SOURCE_INT: i32 = 2028;
const PROP_IR_RECTIFY_BOOL: i32 = 2040;
const PROP_SDK_IR_LEFT_UNPACK_BOOL: i32 = 3011;
const PROP_SDK_IR_RIGHT_UNPACK_BOOL: i32 = 3012;

/// `ob_sensor_type` 的有效范围（`OB_SENSOR_TYPE_COUNT` = 13）。
const SENSOR_COUNT: usize = 13;

// 流类型（`ob_stream_type`）。左右 IR 的编号与传感器编号一致，但两者是不同的枚举。
const STREAM_IR_LEFT: i32 = 6;
const STREAM_IR_RIGHT: i32 = 7;

// 帧类型（`ob_frame_type`）——注意左右 IR 是 8/9，不是 6/7。
const FRAME_IR_LEFT: i32 = 8;
const FRAME_IR_RIGHT: i32 = 9;

// 像素格式（`ob_format`）
const FORMAT_Y16: i32 = 8;
const FORMAT_Y8: i32 = 9;

// ==========================================================================
// SDK 结构体（按 `ObTypes.h` 逐字段对齐，顺序不可改）
// ==========================================================================

/// `OBIntPropertyRange`：整数属性的当前值 / 上下限 / 步长 / 默认值。
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IntRange {
    cur: i32,
    max: i32,
    min: i32,
    step: i32,
    def: i32,
}

/// `OBCameraIntrinsic`：针孔内参。
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Intrinsic {
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    width: i16,
    height: i16,
}

/// `OBCameraDistortion`：畸变模型参数。
///
/// 本工具不读畸变（判"有没有能力"用不到），字段只为对齐 C 布局而保留。
#[repr(C)]
#[allow(dead_code)]
#[derive(Default, Clone, Copy)]
struct Distortion {
    k1: f32,
    k2: f32,
    k3: f32,
    k4: f32,
    k5: f32,
    k6: f32,
    p1: f32,
    p2: f32,
    model: i32,
}

/// `OBExtrinsic`：3×3 旋转 + 毫米平移。
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Extrinsic {
    rot: [f32; 9],
    trans: [f32; 3],
}

/// `OBCalibrationParam`：按传感器类型索引的内参 / 畸变 / 互外参。
///
/// 外参语义是 `extrinsics[源][目标]`，即把源坐标系的点变到目标坐标系。
#[repr(C)]
#[allow(dead_code)]
#[derive(Default, Clone, Copy)]
struct CalibParam {
    intrinsics: [Intrinsic; SENSOR_COUNT],
    distortion: [Distortion; SENSOR_COUNT],
    extrinsics: [[Extrinsic; SENSOR_COUNT]; SENSOR_COUNT],
}

// ==========================================================================
// SDK 的 C API（只声明本工具用到的符号）
// ==========================================================================

#[link(name = "OrbbecSDK")]
unsafe extern "C" {
    fn ob_get_major_version() -> i32;
    fn ob_get_minor_version() -> i32;
    fn ob_get_patch_version() -> i32;
    fn ob_get_stage_version() -> *const c_char;

    fn ob_create_context(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_context(ctx: *mut c_void, err: *mut *mut c_void);
    fn ob_query_device_list(ctx: *mut c_void, err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_device_list(list: *mut c_void, err: *mut *mut c_void);
    fn ob_device_list_get_count(list: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_device_list_get_device(list: *mut c_void, index: u32, err: *mut *mut c_void) -> *mut c_void;

    fn ob_device_get_device_info(dev: *mut c_void, err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_device_info(info: *mut c_void, err: *mut *mut c_void);
    fn ob_device_info_get_name(info: *mut c_void, err: *mut *mut c_void) -> *const c_char;
    fn ob_device_info_get_serial_number(info: *mut c_void, err: *mut *mut c_void) -> *const c_char;
    fn ob_device_info_get_firmware_version(info: *mut c_void, err: *mut *mut c_void) -> *const c_char;
    fn ob_device_info_get_connection_type(info: *mut c_void, err: *mut *mut c_void) -> *const c_char;
    fn ob_device_info_get_hardware_version(info: *mut c_void, err: *mut *mut c_void) -> *const c_char;
    fn ob_device_info_get_supported_min_sdk_version(
        info: *mut c_void,
        err: *mut *mut c_void,
    ) -> *const c_char;
    fn ob_device_info_get_pid(info: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_device_info_get_vid(info: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_device_info_get_device_type(info: *mut c_void, err: *mut *mut c_void) -> i32;

    fn ob_device_get_sensor_list(dev: *mut c_void, err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_sensor_list(list: *mut c_void, err: *mut *mut c_void);
    fn ob_sensor_list_get_count(list: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_sensor_list_get_sensor_type(
        list: *mut c_void,
        index: u32,
        err: *mut *mut c_void,
    ) -> i32;

    fn ob_device_is_property_supported(
        dev: *mut c_void,
        prop: i32,
        perm: i32,
        err: *mut *mut c_void,
    ) -> bool;
    fn ob_device_get_int_property(dev: *mut c_void, prop: i32, err: *mut *mut c_void) -> i32;
    fn ob_device_get_int_property_range(
        dev: *mut c_void,
        prop: i32,
        err: *mut *mut c_void,
    ) -> IntRange;
    fn ob_device_get_bool_property(dev: *mut c_void, prop: i32, err: *mut *mut c_void) -> bool;

    fn ob_create_pipeline(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_pipeline(pipeline: *mut c_void, err: *mut *mut c_void);
    fn ob_create_config(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_config(config: *mut c_void, err: *mut *mut c_void);
    fn ob_config_enable_video_stream(
        config: *mut c_void,
        stream_type: i32,
        width: u32,
        height: u32,
        fps: u32,
        format: i32,
        err: *mut *mut c_void,
    );
    fn ob_pipeline_start_with_config(
        pipeline: *mut c_void,
        config: *mut c_void,
        err: *mut *mut c_void,
    );
    fn ob_pipeline_stop(pipeline: *mut c_void, err: *mut *mut c_void);
    fn ob_pipeline_wait_for_frameset(
        pipeline: *mut c_void,
        timeout_ms: u32,
        err: *mut *mut c_void,
    ) -> *mut c_void;
    fn ob_frameset_get_frame(
        frameset: *mut c_void,
        frame_type: i32,
        err: *mut *mut c_void,
    ) -> *mut c_void;
    fn ob_frameset_get_count(frameset: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_frame_get_data(frame: *mut c_void, err: *mut *mut c_void) -> *mut u8;
    fn ob_frame_get_data_size(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_frame_get_format(frame: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_frame_get_index(frame: *mut c_void, err: *mut *mut c_void) -> u64;
    fn ob_frame_get_system_timestamp_us(frame: *mut c_void, err: *mut *mut c_void) -> u64;
    fn ob_video_frame_get_width(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_video_frame_get_height(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_delete_frame(frame: *mut c_void, err: *mut *mut c_void);
    fn ob_pipeline_get_stream_profile_list(
        pipeline: *mut c_void,
        sensor: i32,
        err: *mut *mut c_void,
    ) -> *mut c_void;
    fn ob_delete_stream_profile_list(list: *mut c_void, err: *mut *mut c_void);
    fn ob_stream_profile_list_get_count(list: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_stream_profile_list_get_profile(
        list: *mut c_void,
        index: i32,
        err: *mut *mut c_void,
    ) -> *mut c_void;
    fn ob_delete_stream_profile(profile: *mut c_void, err: *mut *mut c_void);
    fn ob_stream_profile_get_format(profile: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_stream_profile_get_type(profile: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_video_stream_profile_get_width(profile: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_video_stream_profile_get_height(profile: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_video_stream_profile_get_fps(profile: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_video_stream_profile_get_intrinsic(
        profile: *mut c_void,
        err: *mut *mut c_void,
    ) -> Intrinsic;

    fn ob_pipeline_get_calibration_param(
        pipeline: *mut c_void,
        config: *mut c_void,
        err: *mut *mut c_void,
    ) -> CalibParam;

    fn ob_error_get_status(err: *mut c_void) -> i32;
    fn ob_error_get_message(err: *mut c_void) -> *const c_char;
    fn ob_delete_error(err: *mut c_void);
    fn ob_delete_device(dev: *mut c_void, err: *mut *mut c_void);
}

// ==========================================================================
// 错误与字符串小工具
// ==========================================================================

/// 取走并释放 SDK 的错误对象：`Ok(())` 表示这次调用没出错。
unsafe fn take_msg(err: *mut c_void) -> Result<(), String> {
    if err.is_null() {
        return Ok(());
    }
    let status = unsafe { ob_error_get_status(err) };
    let p = unsafe { ob_error_get_message(err) };
    let msg = if p.is_null() {
        String::from("（无消息）")
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    };
    unsafe { ob_delete_error(err) };
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{msg}（status={status}）"))
    }
}

/// 把 SDK 返回的 C 字符串转成 Rust 字符串，空指针给空串。
unsafe fn cstr_s(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    }
}

/// 传感器类型名字（`ob_sensor_type`）。
fn sensor_name(t: i32) -> &'static str {
    match t {
        0 => "未知",
        1 => "IR",
        2 => "彩色",
        3 => "深度",
        4 => "加速度计",
        5 => "陀螺仪",
        6 => "左 IR",
        7 => "右 IR",
        8 => "原始相位",
        9 => "置信度",
        10 => "激光雷达",
        11 => "左彩色",
        12 => "右彩色",
        _ => "越界",
    }
}

/// 像素格式名字（`ob_format`），只列常见几档，其余给数字。
fn format_name(f: i32) -> String {
    match f {
        -1 => "未知".into(),
        0 => "YUYV".into(),
        1 => "YUY2".into(),
        2 => "UYVY".into(),
        3 => "NV12".into(),
        4 => "NV21".into(),
        5 => "MJPG".into(),
        6 => "H264".into(),
        7 => "H265".into(),
        8 | 28 => "Y16".into(),
        9 => "Y8".into(),
        13 => "GRAY".into(),
        19 => "XYZ点".into(),
        22 => "RGB".into(),
        23 => "BGR".into(),
        25 => "BGRA".into(),
        29 => "YV12".into(),
        30 => "BA81".into(),
        31 => "RGBA".into(),
        33 => "RW16".into(),
        -2 => "读不到".into(),
        other => format!("格式号{other}"),
    }
}

/// 外参里平移向量的模长（毫米）。
fn norm3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

// ==========================================================================
// 分区探测
// ==========================================================================

/// 一、设备信息。
unsafe fn section_device(dev: *mut c_void) -> Result<(), String> {
    println!("\n---- 一、设备信息 ----");
    let mut err: *mut c_void = ptr::null_mut();
    let info = unsafe { ob_device_get_device_info(dev, &mut err) };
    unsafe { take_msg(err)? };
    if info.is_null() {
        return Err(String::from("取设备信息返回空"));
    }

    // 每项单独取，任何一项读不到都不影响其余项。
    macro_rules! text_item {
        ($label:expr, $call:expr) => {{
            let mut e: *mut c_void = ptr::null_mut();
            let v = unsafe { $call(info, &mut e) };
            match unsafe { take_msg(e) } {
                Ok(()) => println!("  {:<10}{}", $label, unsafe { cstr_s(v) }),
                Err(msg) => println!("  {:<10}读不到：{msg}", $label),
            }
        }};
    }
    macro_rules! int_item {
        ($label:expr, $call:expr) => {{
            let mut e: *mut c_void = ptr::null_mut();
            let v = unsafe { $call(info, &mut e) };
            match unsafe { take_msg(e) } {
                Ok(()) => println!("  {:<10}{v}", $label),
                Err(msg) => println!("  {:<10}读不到：{msg}", $label),
            }
        }};
    }

    text_item!("型号", ob_device_info_get_name);
    text_item!("序列号", ob_device_info_get_serial_number);
    text_item!("固件", ob_device_info_get_firmware_version);
    text_item!("硬件版本", ob_device_info_get_hardware_version);
    text_item!("连接方式", ob_device_info_get_connection_type);
    text_item!(
        "最低 SDK",
        ob_device_info_get_supported_min_sdk_version
    );
    int_item!("VID", ob_device_info_get_vid);
    int_item!("PID", ob_device_info_get_pid);
    int_item!("设备类型", ob_device_info_get_device_type);

    unsafe { ob_delete_device_info(info, &mut ptr::null_mut()) };
    Ok(())
}

/// 二、传感器清单：设备自己声明了哪些传感器。
unsafe fn section_sensors(dev: *mut c_void) -> Result<Vec<i32>, String> {
    println!("\n---- 二、传感器清单 ----");
    let mut err: *mut c_void = ptr::null_mut();
    let list = unsafe { ob_device_get_sensor_list(dev, &mut err) };
    unsafe { take_msg(err)? };
    if list.is_null() {
        return Err(String::from("取传感器清单返回空"));
    }

    let mut e: *mut c_void = ptr::null_mut();
    let n = unsafe { ob_sensor_list_get_count(list, &mut e) };
    unsafe { take_msg(e)? };
    println!("  共 {n} 个");

    let mut types = Vec::new();
    for i in 0..n {
        let mut e: *mut c_void = ptr::null_mut();
        let t = unsafe { ob_sensor_list_get_sensor_type(list, i, &mut e) };
        match unsafe { take_msg(e) } {
            Ok(()) => {
                println!("  [{:>2}] {:<10}（编号 {t}）", i, sensor_name(t));
                types.push(t);
            }
            Err(msg) => println!("  [{i:>2}] 读取失败：{msg}"),
        }
    }

    unsafe { ob_delete_sensor_list(list, &mut ptr::null_mut()) };
    Ok(types)
}

/// 三、流规格：逐个传感器枚举可用的「分辨率 × 格式 × 帧率」。
///
/// 即使某传感器没出现在清单里也试一次——这样能区分"设备声明了"与"实际能开"。
unsafe fn section_streams(pipeline: *mut c_void, declared: &[i32]) -> Result<(), String> {
    println!("\n---- 三、流规格（分辨率 × 格式 × 帧率） ----");

    let mut targets: Vec<i32> = declared.to_vec();
    for t in [6, 7, 2, 3, 11, 12] {
        if !targets.contains(&t) {
            targets.push(t);
        }
    }

    for sensor in targets {
        let tag = if declared.contains(&sensor) {
            ""
        } else {
            "（清单未声明，仅试探）"
        };
        let mut err: *mut c_void = ptr::null_mut();
        let list = unsafe { ob_pipeline_get_stream_profile_list(pipeline, sensor, &mut err) };
        if let Err(msg) = unsafe { take_msg(err) } {
            println!(
                "  {}（编号 {sensor}）{tag}：取流清单失败 —— {msg}",
                sensor_name(sensor)
            );
            continue;
        }
        if list.is_null() {
            println!(
                "  {}（编号 {sensor}）{tag}：取流清单返回空",
                sensor_name(sensor)
            );
            continue;
        }

        let mut e: *mut c_void = ptr::null_mut();
        let n = unsafe { ob_stream_profile_list_get_count(list, &mut e) };
        if let Err(msg) = unsafe { take_msg(e) } {
            println!("  {}（编号 {sensor}）：计数失败 —— {msg}", sensor_name(sensor));
            unsafe { ob_delete_stream_profile_list(list, &mut ptr::null_mut()) };
            continue;
        }
        println!(
            "  {}（编号 {sensor}）{tag}：共 {n} 条",
            sensor_name(sensor)
        );

        let limit = n.min(40);
        for i in 0..limit {
            let mut e: *mut c_void = ptr::null_mut();
            let p = unsafe { ob_stream_profile_list_get_profile(list, i as i32, &mut e) };
            if let Err(msg) = unsafe { take_msg(e) } {
                println!("      [{i}] 取档位失败：{msg}");
                continue;
            }
            if p.is_null() {
                println!("      [{i}] 档位为空");
                continue;
            }

            // 非视频档位（加速度/陀螺）没有宽高，读失败就留空。
            let mut e: *mut c_void = ptr::null_mut();
            let w = unsafe { ob_video_stream_profile_get_width(p, &mut e) };
            let w = if unsafe { take_msg(e) }.is_ok() { w } else { 0 };
            let mut e: *mut c_void = ptr::null_mut();
            let h = unsafe { ob_video_stream_profile_get_height(p, &mut e) };
            let h = if unsafe { take_msg(e) }.is_ok() { h } else { 0 };
            let mut e: *mut c_void = ptr::null_mut();
            let fps = unsafe { ob_video_stream_profile_get_fps(p, &mut e) };
            let fps = if unsafe { take_msg(e) }.is_ok() { fps } else { 0 };
            let mut e: *mut c_void = ptr::null_mut();
            let fmt = unsafe { ob_stream_profile_get_format(p, &mut e) };
            let fmt = if unsafe { take_msg(e) }.is_ok() { fmt } else { -2 };
            let mut e: *mut c_void = ptr::null_mut();
            let st = unsafe { ob_stream_profile_get_type(p, &mut e) };
            let st = if unsafe { take_msg(e) }.is_ok() { st } else { -2 };

            if w == 0 || h == 0 {
                println!("      [{i}] 非视频档位（流类型 {st}，格式 {}）", format_name(fmt));
            } else {
                println!(
                    "      [{i}] {w}×{h}  {}  @{fps} 帧  （流类型 {st}）",
                    format_name(fmt)
                );
            }

            unsafe { ob_delete_stream_profile(p, &mut ptr::null_mut()) };
        }
        if n > limit {
            println!("      …… 其余 {} 条省略", n - limit);
        }

        unsafe { ob_delete_stream_profile_list(list, &mut ptr::null_mut()) };
    }
    Ok(())
}

/// 四、属性支持与取值范围。
unsafe fn section_props(dev: *mut c_void) {
    println!("\n---- 四、属性支持与取值范围 ----");
    println!(
        "  {:<26}{:<10}{:<10}{:<28}{}",
        "属性", "编号", "支持", "当前值", "范围（最小 ~ 最大，步长 / 默认）"
    );

    unsafe fn bool_row(dev: *mut c_void, id: i32, name: &str) {
        let mut e: *mut c_void = ptr::null_mut();
        let any = unsafe { ob_device_is_property_supported(dev, id, PERM_ANY, &mut e) };
        let sup = match unsafe { take_msg(e) } {
            Ok(()) => any,
            Err(_) => false,
        };
        let mut e: *mut c_void = ptr::null_mut();
        let readable = unsafe { ob_device_is_property_supported(dev, id, PERM_READ, &mut e) };
        let readable = matches!(unsafe { take_msg(e) }, Ok(())) && readable;

        let mut cur = String::from("—");
        if readable {
            let mut e: *mut c_void = ptr::null_mut();
            let v = unsafe { ob_device_get_bool_property(dev, id, &mut e) };
            if unsafe { take_msg(e) }.is_ok() {
                cur = if v { "开".into() } else { "关".into() };
            }
        }
        println!(
            "  {:<26}{:<10}{:<10}{:<28}{}",
            name,
            id,
            if sup { "是" } else { "否" },
            cur,
            if readable { "" } else { "（不可读）" }
        );
    }

    unsafe fn int_row(dev: *mut c_void, id: i32, name: &str) {
        let mut e: *mut c_void = ptr::null_mut();
        let any = unsafe { ob_device_is_property_supported(dev, id, PERM_ANY, &mut e) };
        let sup = match unsafe { take_msg(e) } {
            Ok(()) => any,
            Err(_) => false,
        };

        let mut cur = String::from("—");
        let mut rng = String::new();
        let mut e: *mut c_void = ptr::null_mut();
        let r = unsafe { ob_device_get_int_property_range(dev, id, &mut e) };
        if unsafe { take_msg(e) }.is_ok() {
            cur = r.cur.to_string();
            rng = format!("{} ~ {}，步长 {} / 默认 {}", r.min, r.max, r.step, r.def);
        } else {
            let mut e: *mut c_void = ptr::null_mut();
            let v = unsafe { ob_device_get_int_property(dev, id, &mut e) };
            if unsafe { take_msg(e) }.is_ok() {
                cur = v.to_string();
                rng = String::from("（取不到范围）");
            }
        }

        println!("  {:<26}{:<10}{:<10}{:<28}{}", name, id, if sup { "是" } else { "否" }, cur, rng);
    }

    unsafe {
        bool_row(dev, PROP_LASER_BOOL, "投影器 / 激光开关");
        int_row(dev, PROP_LASER_MODE_INT, "激光模式");
        int_row(dev, PROP_LASER_POWER_LEVEL_INT, "激光功率档");

        bool_row(dev, PROP_IR_AUTO_EXPOSURE_BOOL, "IR 自动曝光");
        int_row(dev, PROP_IR_EXPOSURE_INT, "IR 曝光值");
        int_row(dev, PROP_IR_GAIN_INT, "IR 增益");
        int_row(dev, PROP_IR_CHANNEL_DATA_SOURCE_INT, "IR 数据源");
        bool_row(dev, PROP_IR_RECTIFY_BOOL, "IR 去畸变");

        bool_row(dev, PROP_SDK_IR_LEFT_UNPACK_BOOL, "左 IR 帧解包");
        bool_row(dev, PROP_SDK_IR_RIGHT_UNPACK_BOOL, "右 IR 帧解包");

        bool_row(dev, PROP_COLOR_AUTO_EXPOSURE_BOOL, "彩色自动曝光");
        int_row(dev, PROP_COLOR_EXPOSURE_INT, "彩色曝光值");
    }
}

/// 五、标定：各传感器内参 + 左右 IR 互外参（基线）。
///
/// 标定接口要求配置里至少启用了一路流（实测空配置直接报
/// `No any enabled stream profile`，status=100），所以按组合逐个试，取到哪组就记哪组。
unsafe fn section_calib(pipeline: *mut c_void) {
    println!("\n---- 五、出厂标定 ----");

    let combos: Vec<(&str, Vec<i32>)> = vec![
        ("左 IR + 右 IR（848×530 Y8 @30）", vec![STREAM_IR_LEFT, STREAM_IR_RIGHT]),
        ("仅左 IR（848×530 Y8 @30）", vec![STREAM_IR_LEFT]),
        ("仅深度（848×530 Y16 @30）", vec![3]),
    ];

    for (label, streams) in combos {
        let mut e: *mut c_void = ptr::null_mut();
        let cfg = unsafe { ob_create_config(&mut e) };
        if unsafe { take_msg(e) }.is_err() || cfg.is_null() {
            println!("  创建配置失败，跳过后续组合");
            break;
        }

        let mut ok = true;
        for &st in &streams {
            let fmt = if st == 3 { FORMAT_Y16 } else { FORMAT_Y8 };
            let mut e: *mut c_void = ptr::null_mut();
            unsafe { ob_config_enable_video_stream(cfg, st, 848, 530, 30, fmt, &mut e) };
            if let Err(m) = unsafe { take_msg(e) } {
                println!("  [{label}] 启用失败：{m}");
                ok = false;
                break;
            }
        }

        if ok {
            let mut e: *mut c_void = ptr::null_mut();
            let calib = unsafe { ob_pipeline_get_calibration_param(pipeline, cfg, &mut e) };
            match unsafe { take_msg(e) } {
                Ok(()) => {
                    println!("  [{label}] 取标定成功：");
                    print_calib(&calib);
                }
                Err(m) => println!("  [{label}] 取标定失败：{m}"),
            }
        }

        unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };
    }

    // 档位内参与标定接口无关，任何情况下都能读。
    println!("\n  各路首档内参（从流的档位读）：");
    unsafe { print_video_intrinsics(pipeline, &[2, 3, STREAM_IR_LEFT, STREAM_IR_RIGHT]) };
}

/// 打印一份标定：有效内参表 + 左右 IR 互外参（基线）。
fn print_calib(calib: &CalibParam) {
    let valid = (0..SENSOR_COUNT)
        .filter(|&i| calib.intrinsics[i].fx > 0.0)
        .collect::<Vec<_>>();
    if valid.is_empty() {
        println!("    返回内参全为 0（该配置下没有可用标定）");
        return;
    }
    println!(
        "    {:<6}{:<10}{:<11}{:<11}{:<11}{:<11} / 宽高",
        "编号", "传感器", "fx", "fy", "cx", "cy"
    );
    for i in valid {
        let p = calib.intrinsics[i];
        println!(
            "    {:<6}{:<10}{:<11.3}{:<11.3}{:<11.3}{:<11.3} / {}×{}",
            i,
            sensor_name(i as i32),
            p.fx,
            p.fy,
            p.cx,
            p.cy,
            p.width,
            p.height
        );
    }

    let left = &calib.extrinsics[6][7];
    let right = &calib.extrinsics[7][6];
    let b_lr = norm3(left.trans);
    let b_rl = norm3(right.trans);
    if b_lr > 0.0 || b_rl > 0.0 {
        println!(
            "    左IR→右IR 平移 [{:.3}, {:.3}, {:.3}] mm，基线 {:.3} mm",
            left.trans[0], left.trans[1], left.trans[2], b_lr
        );
        println!(
            "    右IR→左IR 平移 [{:.3}, {:.3}, {:.3}] mm，基线 {:.3} mm",
            right.trans[0], right.trans[1], right.trans[2], b_rl
        );
        println!(
            "    左IR→右IR 旋转 [{:.4} {:.4} {:.4}; {:.4} {:.4} {:.4}; {:.4} {:.4} {:.4}]",
            left.rot[0], left.rot[1], left.rot[2], left.rot[3], left.rot[4], left.rot[5],
            left.rot[6], left.rot[7], left.rot[8]
        );
    } else {
        println!("    左右 IR 互外参全为 0（该配置下未给出基线）");
    }
}

/// 从每路流的第一条档位里直接读内参（不需要标定接口）。
unsafe fn print_video_intrinsics(pipeline: *mut c_void, sensors: &[i32]) {
    for &s in sensors {
        let mut e: *mut c_void = ptr::null_mut();
        let list = unsafe { ob_pipeline_get_stream_profile_list(pipeline, s, &mut e) };
        if unsafe { take_msg(e) }.is_err() || list.is_null() {
            continue;
        }
        let mut e: *mut c_void = ptr::null_mut();
        let p = unsafe { ob_stream_profile_list_get_profile(list, 0, &mut e) };
        if unsafe { take_msg(e) }.is_ok() && !p.is_null() {
            let mut e: *mut c_void = ptr::null_mut();
            let k = unsafe { ob_video_stream_profile_get_intrinsic(p, &mut e) };
            if unsafe { take_msg(e) }.is_ok() && k.fx > 0.0 {
                println!(
                    "  {}（编号 {s}）：fx={:.3} fy={:.3} cx={:.3} cy={:.3}  图像 {}×{}",
                    sensor_name(s),
                    k.fx,
                    k.fy,
                    k.cx,
                    k.cy,
                    k.width,
                    k.height
                );
            }
            unsafe { ob_delete_stream_profile(p, &mut ptr::null_mut()) };
        }
        unsafe { ob_delete_stream_profile_list(list, &mut ptr::null_mut()) };
    }
}

/// 六、开流实测：只有显式给 `live` 子命令才跑（会真开流，与"只读枚举"区分开）。
///
/// 目的：**列出档位不等于能开出来**。这里真开「左 IR + 右 IR」取 20 组帧，
/// 记录每帧尺寸、帧号、系统时间戳，以及左右图的时间戳差（同步性），
/// 顺带统计左图灰度均值与饱和占比（判断当前 IR 曝光是否过曝）。
unsafe fn section_live(pipeline: *mut c_void) {
    println!("\n---- 六、开流实测（左 IR + 右 IR，848×530 Y8 @30） ----");

    let mut e: *mut c_void = ptr::null_mut();
    let cfg = unsafe { ob_create_config(&mut e) };
    if unsafe { take_msg(e) }.is_err() || cfg.is_null() {
        println!("  创建配置失败");
        return;
    }

    for st in [STREAM_IR_LEFT, STREAM_IR_RIGHT] {
        let mut e: *mut c_void = ptr::null_mut();
        unsafe { ob_config_enable_video_stream(cfg, st, 848, 530, 30, FORMAT_Y8, &mut e) };
        if let Err(m) = unsafe { take_msg(e) } {
            println!("  启用流 {st} 失败：{m}");
            unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };
            return;
        }
    }

    let mut e: *mut c_void = ptr::null_mut();
    unsafe { ob_pipeline_start_with_config(pipeline, cfg, &mut e) };
    if let Err(m) = unsafe { take_msg(e) } {
        println!("  开流失败：{m}");
        unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };
        return;
    }
    println!("  开流成功，开始取帧");

    let mut frames = 0u32;
    let mut pairs = 0u32;
    let mut dt: Vec<i64> = Vec::new();
    let mut left_stats: Vec<FrameStat> = Vec::new();

    for _ in 0..20 {
        let mut e: *mut c_void = ptr::null_mut();
        let fs = unsafe { ob_pipeline_wait_for_frameset(pipeline, 3000, &mut e) };
        if unsafe { take_msg(e) }.is_err() || fs.is_null() {
            println!("  取帧超时，提前结束");
            break;
        }

        let mut e: *mut c_void = ptr::null_mut();
        let cnt = unsafe { ob_frameset_get_count(fs, &mut e) };
        let cnt = if unsafe { take_msg(e) }.is_ok() { cnt } else { 0 };

        let mut e: *mut c_void = ptr::null_mut();
        let lf = unsafe { ob_frameset_get_frame(fs, FRAME_IR_LEFT, &mut e) };
        let lf = if unsafe { take_msg(e) }.is_ok() { lf } else { ptr::null_mut() };
        let mut e: *mut c_void = ptr::null_mut();
        let rf = unsafe { ob_frameset_get_frame(fs, FRAME_IR_RIGHT, &mut e) };
        let rf = if unsafe { take_msg(e) }.is_ok() { rf } else { ptr::null_mut() };

        let ls = unsafe { frame_stat(lf) };
        let rs = unsafe { frame_stat(rf) };

        match (&ls, &rs) {
            (Some(a), Some(b)) => {
                pairs += 1;
                let d = b.ts_us as i64 - a.ts_us as i64;
                dt.push(d);
                if frames < 4 {
                    println!(
                        "  帧 {frames}：frameset 含 {cnt} 帧；左 {}×{} 帧号 {} 灰度 {:.1} 饱和 {:.2}%；右 {}×{} 帧号 {} 灰度 {:.1} 饱和 {:.2}%；时间戳差 {d} µs",
                        a.w, a.h, a.index, a.mean, a.sat * 100.0,
                        b.w, b.h, b.index, b.mean, b.sat * 100.0
                    );
                }
                left_stats.push(*a);
            }
            _ => {
                if frames < 4 {
                    println!(
                        "  帧 {frames}：frameset 含 {cnt} 帧；左 IR {}，右 IR {}",
                        if ls.is_some() { "有" } else { "缺" },
                        if rs.is_some() { "有" } else { "缺" }
                    );
                }
                if let Some(a) = &ls {
                    left_stats.push(*a);
                }
            }
        }

        frames += 1;
        unsafe { ob_delete_frame(fs, &mut ptr::null_mut()) };
    }

    unsafe { ob_pipeline_stop(pipeline, &mut ptr::null_mut()) };
    unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };

    println!("\n  汇总：取到 {frames} 组，左右成对 {pairs} 组");
    if !dt.is_empty() {
        let mx = dt.iter().copied().max().unwrap_or(0);
        let mn = dt.iter().copied().min().unwrap_or(0);
        let avg = dt.iter().sum::<i64>() as f64 / dt.len() as f64;
        println!("  左右时间戳差：平均 {avg:.0} µs，范围 {mn} ~ {mx} µs");
    }
    if let Some(a) = left_stats.first() {
        println!("  左 IR 图像 {}×{}，格式 {}", a.w, a.h, format_name(a.fmt));
        let sat_max = left_stats.iter().map(|s| s.sat).fold(0.0f32, f32::max);
        let mean_avg = left_stats.iter().map(|s| s.mean).sum::<f32>() / left_stats.len() as f32;
        println!(
            "  左 IR 灰度均值 {mean_avg:.1}，饱和（≥250）占比最大 {:.2}%",
            sat_max * 100.0
        );
    }
}

/// 单帧的几何与灰度统计。
#[derive(Clone, Copy)]
struct FrameStat {
    w: u32,
    h: u32,
    fmt: i32,
    index: u64,
    ts_us: u64,
    mean: f32,
    sat: f32,
}

/// 读一帧的尺寸 / 帧号 / 时间戳，并对 Y8 图算灰度均值与饱和占比。
unsafe fn frame_stat(fr: *mut c_void) -> Option<FrameStat> {
    if fr.is_null() {
        return None;
    }
    let mut e: *mut c_void = ptr::null_mut();
    let w = unsafe { ob_video_frame_get_width(fr, &mut e) };
    if unsafe { take_msg(e) }.is_err() {
        return None;
    }
    let mut e: *mut c_void = ptr::null_mut();
    let h = unsafe { ob_video_frame_get_height(fr, &mut e) };
    let h = if unsafe { take_msg(e) }.is_ok() { h } else { 0 };
    let mut e: *mut c_void = ptr::null_mut();
    let fmt = unsafe { ob_frame_get_format(fr, &mut e) };
    let fmt = if unsafe { take_msg(e) }.is_ok() { fmt } else { -2 };
    let mut e: *mut c_void = ptr::null_mut();
    let index = unsafe { ob_frame_get_index(fr, &mut e) };
    let index = if unsafe { take_msg(e) }.is_ok() { index } else { 0 };
    let mut e: *mut c_void = ptr::null_mut();
    let ts_us = unsafe { ob_frame_get_system_timestamp_us(fr, &mut e) };
    let ts_us = if unsafe { take_msg(e) }.is_ok() { ts_us } else { 0 };
    let mut e: *mut c_void = ptr::null_mut();
    let size = unsafe { ob_frame_get_data_size(fr, &mut e) };
    let size = if unsafe { take_msg(e) }.is_ok() { size } else { 0 };

    let (mut mean, mut sat) = (0.0f32, 0.0f32);
    if size > 0 && fmt == FORMAT_Y8 {
        let mut e: *mut c_void = ptr::null_mut();
        let p = unsafe { ob_frame_get_data(fr, &mut e) };
        if unsafe { take_msg(e) }.is_ok() && !p.is_null() {
            let buf = unsafe { std::slice::from_raw_parts(p, size as usize) };
            let mut sum: u64 = 0;
            let mut n_sat: u64 = 0;
            for &v in buf {
                sum += v as u64;
                if v >= 250 {
                    n_sat += 1;
                }
            }
            mean = sum as f32 / buf.len() as f32;
            sat = n_sat as f32 / buf.len() as f32;
        }
    }

    Some(FrameStat { w, h, fmt, index, ts_us, mean, sat })
}



/// 七、深度流原生分辨率核实：分别按 848×530 与 1280×800 请求深度流，
/// 统计有效像素率与 2×2 同值率。
///
/// 判据：若 2×2 同值率≈100%，说明 SDK 给的深度是"半分辨率算完再复制"，
/// 真正独立的样本只有 (宽/2)×(高/2)；此时提高请求分辨率不会增加独立样本。
unsafe fn section_depth_live(pipeline: *mut c_void) {
    println!("\n---- 七、深度流原生分辨率核实 ----");
    for (w, h) in [(848u32, 530u32), (1280u32, 800u32)] {
        let mut e: *mut c_void = ptr::null_mut();
        let cfg = unsafe { ob_create_config(&mut e) };
        if unsafe { take_msg(e) }.is_err() || cfg.is_null() {
            println!("  [{w}×{h}] 创建配置失败");
            continue;
        }

        let mut e: *mut c_void = ptr::null_mut();
        unsafe { ob_config_enable_video_stream(cfg, 3, w, h, 30, FORMAT_Y16, &mut e) };
        if let Err(m) = unsafe { take_msg(e) } {
            println!("  [{w}×{h}] 启用深度流失败：{m}");
            unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };
            continue;
        }

        let mut e: *mut c_void = ptr::null_mut();
        unsafe { ob_pipeline_start_with_config(pipeline, cfg, &mut e) };
        if let Err(m) = unsafe { take_msg(e) } {
            println!("  [{w}×{h}] 开流失败：{m}");
            unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };
            continue;
        }

        let mut got = 0u32;
        let mut valid_acc = 0.0f32;
        let mut invalid_acc = 0.0f32;
        let mut dup_acc = 0.0f32;
        let mut zmin = u16::MAX;
        let mut zmax = 0u16;
        let mut real_w = 0u32;
        let mut real_h = 0u32;

        for _ in 0..8 {
            let mut e: *mut c_void = ptr::null_mut();
            let fs = unsafe { ob_pipeline_wait_for_frameset(pipeline, 3000, &mut e) };
            if unsafe { take_msg(e) }.is_err() || fs.is_null() {
                break;
            }
            let mut e: *mut c_void = ptr::null_mut();
            let df = unsafe { ob_frameset_get_frame(fs, 3, &mut e) };
            let df = if unsafe { take_msg(e) }.is_ok() { df } else { ptr::null_mut() };
            if let Some(s) = unsafe { depth_stat(df) } {
                valid_acc += s.valid;
                invalid_acc += s.invalid;
                dup_acc += s.dup;
                zmin = zmin.min(s.zmin);
                zmax = zmax.max(s.zmax);
                real_w = s.w;
                real_h = s.h;
                got += 1;
            }
            unsafe { ob_delete_frame(fs, &mut ptr::null_mut()) };
        }

        unsafe { ob_pipeline_stop(pipeline, &mut ptr::null_mut()) };
        unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };

        if got == 0 {
            println!("  [{w}×{h}] 没取到可用深度帧");
            continue;
        }
        let n = got as f32;
        println!(
            "  [{w}×{h}] 实际 {}×{}，取到 {got} 帧；有效像素 {:.1}%（无效 {:.1}%）；2×2 同值率 {:.1}%（仅计有效块）；z 范围 {}~{}（0.1mm）",
            real_w,
            real_h,
            valid_acc / n * 100.0,
            invalid_acc / n * 100.0,
            dup_acc / n * 100.0,
            zmin,
            zmax
        );
    }
}

/// 深度帧统计：有效像素率、2×2 同值率、z 范围。
struct DepthStat {
    w: u32,
    h: u32,
    valid: f32,
    invalid: f32,
    dup: f32,
    zmin: u16,
    zmax: u16,
}

unsafe fn depth_stat(fr: *mut c_void) -> Option<DepthStat> {
    if fr.is_null() {
        return None;
    }
    let mut e: *mut c_void = ptr::null_mut();
    let w = unsafe { ob_video_frame_get_width(fr, &mut e) };
    if unsafe { take_msg(e) }.is_err() || w == 0 {
        return None;
    }
    let mut e: *mut c_void = ptr::null_mut();
    let h = unsafe { ob_video_frame_get_height(fr, &mut e) };
    let h = if unsafe { take_msg(e) }.is_ok() { h } else { 0 };
    let mut e: *mut c_void = ptr::null_mut();
    let size = unsafe { ob_frame_get_data_size(fr, &mut e) };
    let size = if unsafe { take_msg(e) }.is_ok() { size } else { 0 };
    let mut e: *mut c_void = ptr::null_mut();
    let p = unsafe { ob_frame_get_data(fr, &mut e) };
    if unsafe { take_msg(e) }.is_err() || p.is_null() || size < w * h * 2 {
        return None;
    }

    let buf = unsafe { std::slice::from_raw_parts(p as *const u16, (w * h) as usize) };
    let (w, h) = (w as usize, h as usize);

    // 0 与 0xFFFF 都是"无效"，统计有效像素率与 z 范围时必须排除。
    let mut n_valid = 0usize;
    let mut n_zero = 0usize;
    let mut n_ffff = 0usize;
    let mut zmin = u16::MAX;
    let mut zmax = 0u16;
    for &z in buf {
        if z == 0 {
            n_zero += 1;
            continue;
        }
        if z == u16::MAX {
            n_ffff += 1;
            continue;
        }
        n_valid += 1;
        zmin = zmin.min(z);
        zmax = zmax.max(z);
    }

    // 2×2 同值：按偶数坐标取一个 2×2 块；只看"左上角有效"的块，
    // 否则大片 0 会被判成同值，把复制率抬到虚高。
    let mut blocks = 0usize;
    let mut dup = 0usize;
    let mut y = 0usize;
    while y + 1 < h {
        let mut x = 0usize;
        while x + 1 < w {
            let a = buf[y * w + x];
            let b = buf[y * w + x + 1];
            let c = buf[(y + 1) * w + x];
            let d = buf[(y + 1) * w + x + 1];
            if a != 0 && a != u16::MAX {
                blocks += 1;
                if a == b && a == c && a == d {
                    dup += 1;
                }
            }
            x += 2;
        }
        y += 2;
    }

    Some(DepthStat {
        w: w as u32,
        h: h as u32,
        valid: n_valid as f32 / (w * h) as f32,
        invalid: (n_zero + n_ffff) as f32 / (w * h) as f32,
        dup: if blocks == 0 { 0.0 } else { dup as f32 / blocks as f32 },
        zmin: if zmin == u16::MAX { 0 } else { zmin },
        zmax,
    })
}

// ==========================================================================
// 入口
// ==========================================================================

fn main() -> anyhow::Result<()> {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let mode = arg.trim().to_ascii_lowercase();
    let all = mode.is_empty() || mode == "all";
    let want = |k: &str| all || mode == k;

    unsafe {
        println!("==================================================================");
        if want("live") {
            println!(" 相机能力探测 · 开流实测（真开左右 IR 流，不写任何属性）");
        } else {
            println!(" 相机能力探测 · 只读枚举（不开流、不采图、不改任何属性）");
        }
        println!("==================================================================");
        println!(
            "[SDK] {}.{}.{} {}",
            ob_get_major_version(),
            ob_get_minor_version(),
            ob_get_patch_version(),
            cstr_s(ob_get_stage_version())
        );

        // ---- 上下文与设备 ----
        let mut e: *mut c_void = ptr::null_mut();
        let ctx = ob_create_context(&mut e);
        take_msg(e).map_err(|m| anyhow::anyhow!("创建 context 失败：{m}"))?;
        anyhow::ensure!(!ctx.is_null(), "创建 context 返回空");

        let mut e: *mut c_void = ptr::null_mut();
        let list = ob_query_device_list(ctx, &mut e);
        take_msg(e).map_err(|m| anyhow::anyhow!("枚举设备失败：{m}"))?;
        if list.is_null() {
            anyhow::bail!("设备清单为空：检查 USB 连接");
        }

        let mut e: *mut c_void = ptr::null_mut();
        let n = ob_device_list_get_count(list, &mut e);
        take_msg(e).map_err(|m| anyhow::anyhow!("读设备数量失败：{m}"))?;
        println!("\n[设备] 发现 {n} 台");
        if n == 0 {
            anyhow::bail!("没找到相机：检查 USB 连接，或确认 arm_app.exe 没在占用相机");
        }

        let mut e: *mut c_void = ptr::null_mut();
        let dev = ob_device_list_get_device(list, 0, &mut e);
        take_msg(e).map_err(|m| anyhow::anyhow!("取第一台设备失败：{m}"))?;
        anyhow::ensure!(!dev.is_null(), "设备句柄为空");

        if want("device") {
            if let Err(m) = section_device(dev) {
                println!("\n---- 一、设备信息 ----\n  读取失败：{m}");
            }
        }

        let declared = if want("streams") || want("props") || all {
            match section_sensors(dev) {
                Ok(v) => v,
                Err(m) => {
                    println!("\n---- 二、传感器清单 ----\n  读取失败：{m}");
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        // pipeline 用于取流规格、标定查询与开流实测。
        let mut e: *mut c_void = ptr::null_mut();
        let pipeline = ob_create_pipeline(&mut e);
        take_msg(e).map_err(|m| anyhow::anyhow!("创建 pipeline 失败：{m}"))?;
        anyhow::ensure!(!pipeline.is_null(), "pipeline 句柄为空");

        if want("streams") {
            if let Err(m) = section_streams(pipeline, &declared) {
                println!("\n---- 三、流规格 ----\n  读取失败：{m}");
            }
        }

        if want("props") {
            section_props(dev);
        }

        if want("calib") {
            section_calib(pipeline);
        }

        if want("live") {
            section_live(pipeline);
        }

        if want("depth") {
            section_depth_live(pipeline);
        }

        // ---- 清理 ----
        ob_delete_pipeline(pipeline, &mut ptr::null_mut());
        ob_delete_device(dev, &mut ptr::null_mut());
        ob_delete_device_list(list, &mut ptr::null_mut());
        ob_delete_context(ctx, &mut ptr::null_mut());
    }

    println!("\n[完成]");
    Ok(())
}
