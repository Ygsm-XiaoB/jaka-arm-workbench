//! 深度流 × 对齐模式的组合测试：找出「哪些组合能开、开了之后输出多大、是不是 2×2 复制」。
//!
//! # 起因
//!
//! 按生产配置（彩色 `1280×800` MJPG@30 + 深度请求 `1280×800` Y16 + `D2C_HW`）取流时，
//! `ob_pipeline_start_with_config` 直接报 `Current stream profile is not support hardware d2c process`
//! ——即 `vision.camera.depth.stream_width/height = 1280×800` 与硬件 D2C 的组合**开不起来**。
//! 所以要逐组合试，定位可用档位。
//!
//! # 做法
//!
//! 固定彩色 `1280×800` MJPG@30（生产值），对
//! `对齐模式 ∈ {关闭, D2C 硬件, D2C 软件} × 深度请求 ∈ {1280×800, 848×530, 640×480}`
//! 共 9 组，每组：设对齐 → enable 彩色 → enable 深度 → 启动 → 取 3 帧 → 停止。
//! 成功则打印实际输出尺寸、有效像素率、2×2 同值率（判据与生产 `detect_2x2_dup` 同参数）。
//!
//! 每组都用独立的 pipeline/config，失败互不影响。
//!
//! # 用法
//!
//! ```text
//! _depth_combo.exe
//! ```

use std::ffi::c_void;
use std::ptr;

// ---- SDK 常量（`ObTypes.h` / `Pipeline.h`）----
const STREAM_COLOR: i32 = 2;
const STREAM_DEPTH: i32 = 3;
const FORMAT_MJPG: i32 = 5;
const FORMAT_Y16: i32 = 8;
const FRAME_DEPTH: i32 = 3;
/// `ob_align_mode`：0=关闭 / 1=D2C 硬件 / 2=D2C 软件。
const ALIGN_MODES: [(i32, &str); 3] = [
    (0, "关闭对齐"),
    (1, "D2C 硬件"),
    (2, "D2C 软件"),
];
/// 与生产 `surface_scan::detect_2x2_dup` 同值。
const DUP2X_HIT: f64 = 0.95;
const MIN_BLOCKS: usize = 200;

#[link(name = "OrbbecSDK")]
unsafe extern "C" {
    fn ob_create_context(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_context(ctx: *mut c_void, err: *mut *mut c_void);
    fn ob_query_device_list(ctx: *mut c_void, err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_device_list(list: *mut c_void, err: *mut *mut c_void);
    fn ob_device_list_get_count(list: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_device_list_get_device(list: *mut c_void, index: u32, err: *mut *mut c_void) -> *mut c_void;
    fn ob_create_pipeline(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_pipeline(pipeline: *mut c_void, err: *mut *mut c_void);
    fn ob_create_config(err: *mut *mut c_void) -> *mut c_void;
    fn ob_delete_config(config: *mut c_void, err: *mut *mut c_void);
    fn ob_config_set_align_mode(config: *mut c_void, mode: i32, err: *mut *mut c_void);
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
    fn ob_frame_get_data(frame: *mut c_void, err: *mut *mut c_void) -> *mut u8;
    fn ob_frame_get_data_size(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_frame_get_format(frame: *mut c_void, err: *mut *mut c_void) -> i32;
    fn ob_video_frame_get_width(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_video_frame_get_height(frame: *mut c_void, err: *mut *mut c_void) -> u32;
    fn ob_delete_frame(frame: *mut c_void, err: *mut *mut c_void);
    fn ob_error_get_status(err: *mut c_void) -> i32;
    fn ob_error_get_message(err: *mut c_void) -> *const std::os::raw::c_char;
    fn ob_delete_error(err: *mut c_void);
    fn ob_delete_device(dev: *mut c_void, err: *mut *mut c_void);
}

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
        Err(msg)
    }
}

/// 一帧深度的判读结果。
struct FrameStat {
    w: u32,
    h: u32,
    valid: f64,
    dup: f64,
    blocks: usize,
}

fn stat_depth(d: &[u16], w: usize, h: usize) -> FrameStat {
    let mut n_valid = 0usize;
    for &z in d {
        if z != 0 && z != u16::MAX {
            n_valid += 1;
        }
    }
    let (mut same, mut tot) = (0usize, 0usize);
    let mut y = 0usize;
    while y + 1 < h {
        let mut x = 0usize;
        while x + 1 < w {
            let a = d[y * w + x];
            let b = d[y * w + x + 1];
            let c = d[(y + 1) * w + x];
            let e = d[(y + 1) * w + x + 1];
            if !(a == 0 && b == 0 && c == 0 && e == 0) {
                tot += 1;
                if a == b && a == c && a == e {
                    same += 1;
                }
            }
            x += 2;
        }
        y += 2;
    }
    FrameStat {
        w: w as u32,
        h: h as u32,
        valid: n_valid as f64 / (w * h) as f64,
        dup: if tot == 0 { 0.0 } else { same as f64 / tot as f64 },
        blocks: tot,
    }
}

/// 跑一组组合；成功返回若干帧的统计，失败返回错误消息。
unsafe fn run_combo(align: i32, depth: (u32, u32), frames: usize) -> Result<Vec<FrameStat>, String> {
    let (dw, dh) = depth;
    let mut e: *mut c_void = ptr::null_mut();
    let pipeline = unsafe { ob_create_pipeline(&mut e) };
    unsafe { take_msg(e) }?;
    if pipeline.is_null() {
        return Err(String::from("创建 pipeline 返回空"));
    }

    let mut e: *mut c_void = ptr::null_mut();
    let cfg = unsafe { ob_create_config(&mut e) };
    match unsafe { take_msg(e) } {
        Ok(()) if !cfg.is_null() => {}
        Ok(()) => {
            unsafe { ob_delete_pipeline(pipeline, &mut ptr::null_mut()) };
            return Err(String::from("创建配置返回空"));
        }
        Err(m) => {
            unsafe { ob_delete_pipeline(pipeline, &mut ptr::null_mut()) };
            return Err(format!("创建配置失败：{m}"));
        }
    }

    // 对齐模式必须在 enable 流之前设（顺序反了实测无效）。
    if align != 0 {
        let mut e: *mut c_void = ptr::null_mut();
        unsafe { ob_config_set_align_mode(cfg, align, &mut e) };
        if let Err(m) = unsafe { take_msg(e) } {
            unsafe {
                ob_delete_config(cfg, &mut ptr::null_mut());
                ob_delete_pipeline(pipeline, &mut ptr::null_mut());
            }
            return Err(format!("设对齐模式失败：{m}"));
        }
    }

    // 彩色按生产值 1280×800 MJPG@30。
    let mut e: *mut c_void = ptr::null_mut();
    unsafe { ob_config_enable_video_stream(cfg, STREAM_COLOR, 1280, 800, 30, FORMAT_MJPG, &mut e) };
    if let Err(m) = unsafe { take_msg(e) } {
        unsafe {
            ob_delete_config(cfg, &mut ptr::null_mut());
            ob_delete_pipeline(pipeline, &mut ptr::null_mut());
        }
        return Err(format!("启用彩色流失败：{m}"));
    }
    let mut e: *mut c_void = ptr::null_mut();
    unsafe { ob_config_enable_video_stream(cfg, STREAM_DEPTH, dw, dh, 30, FORMAT_Y16, &mut e) };
    if let Err(m) = unsafe { take_msg(e) } {
        unsafe {
            ob_delete_config(cfg, &mut ptr::null_mut());
            ob_delete_pipeline(pipeline, &mut ptr::null_mut());
        }
        return Err(format!("启用深度流 {dw}×{dh} 失败：{m}"));
    }

    let mut e: *mut c_void = ptr::null_mut();
    unsafe { ob_pipeline_start_with_config(pipeline, cfg, &mut e) };
    if let Err(m) = unsafe { take_msg(e) } {
        unsafe {
            ob_delete_config(cfg, &mut ptr::null_mut());
            ob_delete_pipeline(pipeline, &mut ptr::null_mut());
        }
        return Err(format!("启动失败：{m}"));
    }
    // 启动后配置可释放
    unsafe { ob_delete_config(cfg, &mut ptr::null_mut()) };

    let mut out = Vec::new();
    for _ in 0..frames {
        let mut e: *mut c_void = ptr::null_mut();
        let fs = unsafe { ob_pipeline_wait_for_frameset(pipeline, 3000, &mut e) };
        if unsafe { take_msg(e) }.is_err() || fs.is_null() {
            continue;
        }
        let mut e: *mut c_void = ptr::null_mut();
        let df = unsafe { ob_frameset_get_frame(fs, FRAME_DEPTH, &mut e) };
        let df = if unsafe { take_msg(e) }.is_ok() { df } else { ptr::null_mut() };
        if !df.is_null() {
            let mut e: *mut c_void = ptr::null_mut();
            let fmt = unsafe { ob_frame_get_format(df, &mut e) };
            let _ = unsafe { take_msg(e) };
            let mut e: *mut c_void = ptr::null_mut();
            let w = unsafe { ob_video_frame_get_width(df, &mut e) };
            let _ = unsafe { take_msg(e) };
            let mut e: *mut c_void = ptr::null_mut();
            let h = unsafe { ob_video_frame_get_height(df, &mut e) };
            let _ = unsafe { take_msg(e) };
            let mut e: *mut c_void = ptr::null_mut();
            let size = unsafe { ob_frame_get_data_size(df, &mut e) };
            let _ = unsafe { take_msg(e) };
            let mut e: *mut c_void = ptr::null_mut();
            let p = unsafe { ob_frame_get_data(df, &mut e) };
            let ok = unsafe { take_msg(e) }.is_ok();
            if fmt == FORMAT_Y16 && ok && !p.is_null() && w > 0 && h > 0 && size >= w * h * 2 {
                let buf = unsafe { std::slice::from_raw_parts(p as *const u16, (w * h) as usize) };
                out.push(stat_depth(buf, w as usize, h as usize));
            }
        }
        unsafe { ob_delete_frame(fs, &mut ptr::null_mut()) };
    }

    unsafe { ob_pipeline_stop(pipeline, &mut ptr::null_mut()) };
    unsafe { ob_delete_pipeline(pipeline, &mut ptr::null_mut()) };
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    unsafe {
        let mut e: *mut c_void = ptr::null_mut();
        let ctx = unsafe { ob_create_context(&mut e) };
        unsafe { take_msg(e) }.map_err(|m| anyhow::anyhow!("{m}"))?;
        anyhow::ensure!(!ctx.is_null(), "创建 context 返回空");

        let mut e: *mut c_void = ptr::null_mut();
        let list = unsafe { ob_query_device_list(ctx, &mut e) };
        unsafe { take_msg(e) }.map_err(|m| anyhow::anyhow!("{m}"))?;
        let mut e: *mut c_void = ptr::null_mut();
        let n = unsafe { ob_device_list_get_count(list, &mut e) };
        unsafe { take_msg(e) }.map_err(|m| anyhow::anyhow!("{m}"))?;
        println!("[设备] {n} 台\n");
        anyhow::ensure!(n > 0, "没找到相机");

        let mut e: *mut c_void = ptr::null_mut();
        let dev = unsafe { ob_device_list_get_device(list, 0, &mut e) };
        unsafe { take_msg(e) }.map_err(|m| anyhow::anyhow!("{m}"))?;
        // 这里只是为了占位设备（组合测试都走 pipeline，不走 device 句柄）。
        let _ = dev;

        println!("彩色固定 1280×800 MJPG@30；深度请求与对齐模式逐个组合，每组取 3 帧\n");
        println!(
            "{:<12}{:<12}{:<14}{:<10}{:<14}{}",
            "对齐模式", "深度请求", "实际输出", "有效像素", "2×2 同值", "结论"
        );
        println!("{}", "-".repeat(88));

        for (align, align_name) in ALIGN_MODES {
            for depth in [(1280u32, 800u32), (848, 530), (640, 480)] {
                let label = format!("{}×{}", depth.0, depth.1);
                match unsafe { run_combo(align, depth, 3) } {
                    Ok(v) if !v.is_empty() => {
                        let k = v.len() as f64;
                        let valid = v.iter().map(|s| s.valid).sum::<f64>() / k;
                        let dup = v.iter().map(|s| s.dup).sum::<f64>() / k;
                        let (w, h) = (v[0].w, v[0].h);
                        let blocks = v[0].blocks;
                        let verdict = if blocks < MIN_BLOCKS {
                            "有效块太少，不下结论"
                        } else if dup >= DUP2X_HIT {
                            "**2×2 复制**"
                        } else {
                            "无复制"
                        };
                        println!(
                            "{:<12}{:<12}{:<14}{:<10.1}{:<14.1}{}",
                            align_name,
                            label,
                            format!("{w}×{h}"),
                            valid * 100.0,
                            dup * 100.0,
                            verdict
                        );
                    }
                    Ok(_) => println!("{:<12}{:<12}{:<14}{:<10}{:<14}{}", align_name, label, "—", "—", "—", "开流成功但没取到深度帧"),
                    Err(m) => println!(
                        "{:<12}{:<12}{:<14}{:<10}{:<14}{}",
                        align_name,
                        label,
                        "—",
                        "—",
                        "—",
                        format!("失败：{m}")
                    ),
                }
            }
        }

        unsafe { ob_delete_device_list(list, &mut ptr::null_mut()) };
        unsafe { ob_delete_context(ctx, &mut ptr::null_mut()) };
    }
    Ok(())
}
