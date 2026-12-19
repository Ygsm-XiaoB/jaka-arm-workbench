//! Orbbec Gemini 305 取流（USB 3.0，走 Orbbec SDK v2 的 **C API**）。
//! 方案 A（附录 F §4）。
//!
//! # 为什么不用 UVC，而要走 SDK
//!
//! Gemini 305 的彩色流在 Windows 上确实以 UVC 设备枚举（`VID_2BC5&PID_0840`），
//! 但 UVC 只能给到"某种编码的图"，拿不到 SDK 侧的分辨率/格式协商与错误信息，
//! 而眼在手标定最怕的就是"以为设了 1280×800、实际给的是 848×530"。
//! SDK 的 `ob_config_enable_video_stream` 一次把宽高帧率格式全钉死，
//! 失败还会返回明确的 `ob_error`，所以这里走 C API（项目已在 D 盘装好 SDK v2）。
//!
//! # 彩色 + 深度
//!
//! 同时开彩色与深度两路，深度帧与彩色帧来自同一个 frameset，天然同步。
//!
//! 注意：PnP 的 near/far 选支**目前仍只靠物理先验**——平面板两支解几何简并，板中心的
//! 深度分不开它们（附录 E §13.1、§13.5），深度选支已停用；深度图留在 `Frame` 里供
//! 诊断与将来做联合重投影。开深度的代价是 IR 投射可能干扰彩色图的棋盘格对比度；
//! 实测若检测率下降，用 `ob_device_set_bool_property(..., OB_PROP_LASER_BOOL, false)`
//! 关掉投射再试。
//!
//! # 为什么 1280×800 @ 30fps MJPG
//!
//! - 1280×800 的出厂典型内参 fx≈620：10mm 的格子在 40cm 处约 15px，够棋盘格检测；
//!   848×530 的 fx≈410，同样距离只剩 10px，亚像素细化会不稳。
//! - MJPG 一帧约 100KB，USB 带宽与 `image` 的 JPEG 解码（已在 Cargo.toml 里开着）都扛得住；
//!   若将来 CPU 吃紧，换 `OB_FORMAT_YUYV` 直接取 Y 通道即可（见 `decode` 的注释）。
//!
//! # 线程与生命周期
//!
//! `ob_pipeline_*` 句柄**不是线程安全的**。这里靠三条约定兜住：
//! ① **同一时刻只有一个消费者在 `grab` 里等帧**：`camera::vision_busy` 这道闸门在 `grab`
//!    期间置位、预览泵看到就让路。缺了它，泵与视觉链会把同一路帧流对半分，而下面的
//!    `ob_pipeline_wait_for_frameset` 是阻塞调用、还占着 `camera::src_slot` 的锁；
//! ② `grab` 之外只有曝光三件套会碰句柄，它们也走 `src_slot` 的锁，与 `grab` 互斥
//!    （`FrameSource: Send`，不要求 `Sync`：句柄本身只在锁内使用，不并发）；
//! ③ 句柄只在 `Drop` 里销毁，中途不复制。
//!
//! # 运行前提
//!
//! `OrbbecSDK.dll` 必须在进程启动时就能找到 —— `build.rs` 会把它、
//! `OrbbecSDKConfig.xml` 和 `extensions/` 一起复制到 `target/<profile>/examples/`。
//! 把 exe 搬到别处时记得连这三样一起搬。

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::time::{Duration, Instant};

use anyhow::bail;

use super::frame::{Frame, FrameSource};

// ==========================================================================
// SDK 的 C API（只声明用得到的十几个符号）
// ==========================================================================

/// SDK 的不透明句柄。C API 只通过指针传递，内容对我们不可见。
type ObError = c_void;
type ObPipeline = c_void;
type ObConfig = c_void;
type ObFrame = c_void;
type ObDevice = c_void;
// 彩色流
const OB_STREAM_COLOR: i32 = 2; // `ob_stream_type`：彩色流（`ObTypes.h`）。
const OB_FRAME_COLOR: i32 = 2;  // `ob_frame_type`：彩色帧（`ObTypes.h`）。
const OB_FORMAT_MJPG: i32 = 5;  // `ob_format`：MJPEG（`ObTypes.h`，别名 `OB_FORMAT_MJPEG`）。
// 深度流（深度与彩色同 frameset，天然同步）。
const OB_STREAM_DEPTH: i32 = 3; // `ob_stream_type`：深度流（`ObTypes.h`，**=3，不是 1**）。
const OB_FRAME_DEPTH: i32 = 3;  // `ob_frame_type`：深度帧（`ObTypes.h`，**=3**）。
const OB_FORMAT_Y16: i32 = 8;   // `ob_format`：Y16、16 位单通道（`ObTypes.h`，**=8**）。深度值单位 0.1mm。
// 对齐模式（`ObTypes.h` 的 `ob_align_mode`）：0=DISABLE / 1=D2C_HW / 2=D2C_SW / 3=C2D_SW。
// 实测 SW(2) 在 Gemini 305 上**不生效**（深度仍出 640×480 原生分辨率），先试硬件 D2C(1)。
const OB_ALIGN_D2C_HW: i32 = 1;
// 彩色曝光属性（`Property.h`）：2000=自动曝光开关、2001=曝光值、2003=自动白平衡。
// 标定前的曝光搜索要用它们——背景深、标定板反光时，自动曝光会把板冲成死白或压成全黑。
const OB_PROP_COLOR_AUTO_EXPOSURE_BOOL: i32 = 2000;
const OB_PROP_COLOR_EXPOSURE_INT: i32 = 2001;

#[link(name = "OrbbecSDK")]
unsafe extern "C" {
    fn ob_create_pipeline(error: *mut *mut ObError) -> *mut ObPipeline;
    fn ob_delete_pipeline(pipeline: *mut ObPipeline, error: *mut *mut ObError);

    fn ob_create_config(error: *mut *mut ObError) -> *mut ObConfig;
    fn ob_delete_config(config: *mut ObConfig, error: *mut *mut ObError);
    fn ob_config_enable_video_stream(
        config: *mut ObConfig,
        stream_type: i32,
        width: u32,
        height: u32,
        fps: u32,
        format: i32,
        error: *mut *mut ObError,
    );
    /// 设置深度对齐模式（`ob_align_mode`：0=DISABLE/1=D2C_HW/2=D2C_SW/3=C2D_SW）。
    fn ob_config_set_align_mode(config: *mut ObConfig, mode: i32, error: *mut *mut ObError);

    fn ob_pipeline_start_with_config(
        pipeline: *mut ObPipeline,
        config: *const ObConfig,
        error: *mut *mut ObError,
    );
    fn ob_pipeline_stop(pipeline: *mut ObPipeline, error: *mut *mut ObError);
    fn ob_pipeline_get_device(pipeline: *const ObPipeline, error: *mut *mut ObError) -> *mut ObDevice;
    fn ob_device_set_bool_property(
        device: *mut ObDevice,
        property_id: i32,
        value: bool,
        error: *mut *mut ObError,
    );
    fn ob_device_set_int_property(
        device: *mut ObDevice,
        property_id: i32,
        value: i32,
        error: *mut *mut ObError,
    );
    fn ob_device_get_bool_property(
        device: *mut ObDevice,
        property_id: i32,
        error: *mut *mut ObError,
    ) -> bool;
    fn ob_pipeline_wait_for_frameset(
        pipeline: *mut ObPipeline,
        timeout_ms: u32,
        error: *mut *mut ObError,
    ) -> *mut ObFrame;

    fn ob_frameset_get_frame(
        frameset: *const ObFrame,
        frame_type: i32,
        error: *mut *mut ObError,
    ) -> *mut ObFrame;
    fn ob_delete_frame(frame: *const ObFrame, error: *mut *mut ObError);
    fn ob_frame_get_data(frame: *const ObFrame, error: *mut *mut ObError) -> *mut u8;
    fn ob_frame_get_data_size(frame: *const ObFrame, error: *mut *mut ObError) -> u32;
    fn ob_frame_get_format(frame: *const ObFrame, error: *mut *mut ObError) -> i32;
    fn ob_frame_get_index(frame: *const ObFrame, error: *mut *mut ObError) -> u64;
    fn ob_video_frame_get_width(frame: *const ObFrame, error: *mut *mut ObError) -> u32;
    fn ob_video_frame_get_height(frame: *const ObFrame, error: *mut *mut ObError) -> u32;

    fn ob_error_get_message(error: *const ObError) -> *const c_char;
    fn ob_delete_error(error: *mut ObError);
}

/// 取走并清除 SDK 的错误对象（`Some(消息)` 表示这次调用出错）。
///
/// SDK 的约定是所有函数的最后一个参数是 `ob_error**`，出错时写一个堆上的错误对象，
/// **必须由调用方 `ob_delete_error` 释放**，否则每次错误都漏一块内存。
unsafe fn take_error(err: *mut ObError) -> Option<String> {
    if err.is_null() {
        return None;
    }
    let msg = unsafe {
        let p = ob_error_get_message(err);
        if p.is_null() {
            "（SDK 未给出错误消息）".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    unsafe { ob_delete_error(err) };
    Some(msg)
}

/// 一个"必须成功"的调用的错误检查。
macro_rules! check_err {
    ($err:expr, $what:expr) => {
        if let Some(m) = unsafe { take_error($err) } {
            bail!("{}失败：{}", $what, m);
        }
    };
}

// ==========================================================================
// 帧源
// ==========================================================================

/// Orbbec 取帧源：彩色流（灰度输出）+ 同步深度流。
/// 句柄不是线程安全的，只能被 `VisionThread` 的工作线程独占（见模块头的"线程与生命周期"）。
pub struct OrbbecFrameSource {
    pipeline: *mut ObPipeline,
    /// 期望的流尺寸（配置里钉死的那个），用于校验相机真的按配置出图。
    expect_w: u32,
    expect_h: u32,
    fps: u32,
    seq: u64,
    /// 单次等待上限：卡住时要能及时失败，不要和伺服主循环一起僵死。
    timeout: Duration,
    /// 上一次相机侧的帧号（`ob_frame_get_index`），用于统计相机自己是否掉帧。
    last_index: Option<u64>,
    /// 相机侧掉帧累计（只打日志，不影响补帧）。
    dropped: u64,
    /// 连续相同帧号的次数（检测相机流是否冻结）
    stale: u32,
    /// 解码失败的次数（首帧失败时打印一次原因）。
    decode_fail: u64,
    /// 深度流是否真的开起来了（false = 本帧没有深度，PnP 退回单目选支）。
    depth_ok: bool,
    /// 深度解码失败计数（首 3 次打印原因）。
    depth_fail: u64,
}

// 见模块注释的"线程与生命周期"：句柄只被一个工作线程持有。
unsafe impl Send for OrbbecFrameSource {}

impl OrbbecFrameSource {
    /// 打开相机并按 `width × height @ fps`（MJPG）启动彩色流。
    ///
    /// `depth_enable=false` 时**不请求深度流**：只有一路彩色，`Frame.depth` 恒为 `None`，
    /// 行为与"只用彩色"完全一致。现场若发现 IR 投射器在开深度时会污染棋盘格灰度
    /// （一块亮一块暗），可以用这个开关做 A/B 对比。
    ///
    /// **`depth_w × depth_h` 是"向 SDK 请求"的深度流分辨率**，与最终帧尺寸不必相等：
    /// 开了 D2C 硬件对齐后帧会被重投影成彩色分辨率（`take_depth` 动态读实际宽高）。
    /// **这个参数直接决定双目视差的原始分辨率**，而视差精度是 `δz = z²/(fB)·δd` 里的 `δd`——
    /// 所以它比"最终帧看起来多清"重要得多。`Gemini 305` 的 IR 传感器原生 1280×800，
    /// 请求 640×480 时 SDK 要**降采样视差图**，`δd` 折算到毫米就翻倍；反过来请求
    /// 1280×800 再让 D2C 对齐到同样 1280×800，重投影是同尺寸、几乎无损。
    /// 默认 640×480 是历史行为（当时为了开流稳），**换 1280×800 前必须做 A/B**。
    pub fn new(
        width: u32,
        height: u32,
        fps: u32,
        depth_enable: bool,
        depth_w: u32,
        depth_h: u32,
    ) -> anyhow::Result<Self> {
        if width == 0 || height == 0 || fps == 0 {
            bail!("取流参数非法：{width}x{height}@{fps}");
        }
        if depth_enable && (depth_w == 0 || depth_h == 0) {
            bail!("深度流分辨率非法：{depth_w}x{depth_h}");
        }

        let mut err: *mut ObError = ptr::null_mut();
        let pipeline = unsafe { ob_create_pipeline(&mut err) };
        check_err!(err, "创建 Orbbec pipeline ");
        if pipeline.is_null() {
            bail!(
                "创建 Orbbec pipeline 返回空指针：确认相机已插在 USB 3.0 口、\
                 且 OrbbecSDK.dll 与 exe 在同一目录（build.rs 会自动复制）"
            );
        }

        // 失败时要把已经建好的 pipeline 回收，避免插件拔出再插入后"设备被占用"。
        let guard = PipelineGuard(Some(pipeline));

        let mut err: *mut ObError = ptr::null_mut();
        let config = unsafe { ob_create_config(&mut err) };
        check_err!(err, "创建 Orbbec 流配置 ");
        if config.is_null() {
            bail!("创建 Orbbec 流配置返回空指针");
        }
        let config_guard = ConfigGuard(Some(config));

        // 深度对齐到彩色（D2C）。**必须在 enable 流之前设**——
        // 放在后面实测无效（深度仍出 640×480 原生分辨率）。
        // 对齐后深度帧就是彩色分辨率，"彩色像素 → 深度"1:1，消掉基线视差
        // （未对齐时同一像素的深度测的是另一个位置，反投影板中心偏 ~180mm）。
        // 关掉深度时这步一并跳过：没有深度流就没有可对齐的东西。
        if depth_enable {
            let mut err: *mut ObError = ptr::null_mut();
            unsafe { ob_config_set_align_mode(config, OB_ALIGN_D2C_HW, &mut err) };
            if let Some(m) = unsafe { take_error(err) } {
                eprintln!("[vision] 深度对齐（D2C HW）设置失败：{m}——深度将与彩色有视差");
            }
        }

        let mut err: *mut ObError = ptr::null_mut();
        unsafe {
            ob_config_enable_video_stream(
                config,
                OB_STREAM_COLOR,
                width,
                height,
                fps,
                OB_FORMAT_MJPG,
                &mut err,
            )
        };
        check_err!(
            err,
            format!("启用彩色流 {width}x{height}@{fps} MJPG ")
        );

        // 同一 pipeline 再开一路深度流：frameset 里彩色与深度一起到，
        // 天然同步（`ob_pipeline_wait_for_frameset` 等的是 frameset，不是单流）。
        // 深度不参与内参/投影，随 `Frame` 一起交给上层。
        //
        // `depth_enable=false` 时**不请求**：少一路流、少 2MB/帧 的搬运；IR 投射器
        // 只被深度流点亮，关掉后棋盘格不会再被散斑打成一块亮一块暗。
        let depth_ok = if depth_enable {
            let mut err: *mut ObError = ptr::null_mut();
            unsafe {
                ob_config_enable_video_stream(
                    config,
                    OB_STREAM_DEPTH,
                    depth_w,
                    depth_h,
                    fps,
                    OB_FORMAT_Y16,
                    &mut err,
                )
            };
            // 深度开不起来**不致命**：单目 PnP 仍能跑（退回 near/far 物理先验）。
            // 只告警，不 bail——否则换个相机型号整个视觉端就打不开了。
            match unsafe { take_error(err) } {
                Some(m) => {
                    eprintln!(
                        "[vision] 深度流 {depth_w}x{depth_h}@{fps} Y16 启用失败（{m}）：\
                         本次运行退回单目 PnP，深度增强不生效"
                    );
                    false
                }
                None => true,
            }
        } else {
            false
        };

        let mut err: *mut ObError = ptr::null_mut();
        unsafe { ob_pipeline_start_with_config(pipeline, config, &mut err) };
        check_err!(err, "启动 Orbbec 彩色流 ");

        // 启动成功：配置对象可以立刻释放（流参数已经被 pipeline 接管）。
        drop(config_guard);
        // pipeline 交给 Self 持有，guard 不再负责回收。
        let pipeline = guard.into_inner().expect("pipeline 已在上面判空");

        if depth_ok {
            println!(
                "[vision] Orbbec Gemini 305：彩色流 {width}x{height}@{fps} MJPG + 深度流请求 {depth_w}x{depth_h} Y16 已启动（D2C 硬件对齐后按彩色分辨率输出）"
            );
        } else if depth_enable {
            println!(
                "[vision] Orbbec Gemini 305：彩色流 {width}x{height}@{fps} MJPG 已启动；深度流未启用（单目链路）"
            );
        } else {
            println!(
                "[vision] Orbbec Gemini 305：彩色流 {width}x{height}@{fps} MJPG 已启动（深度流已关闭）"
            );
        }

        Ok(Self {
            pipeline,
            expect_w: width,
            expect_h: height,
            fps,
            seq: 0,
            // 300ms：30fps 下约 9 帧，够容忍偶发卡顿；再长会让 `VisionThread` 的
            // 停止响应变迟钝（`Drop` 要等这一轮 grab 返回）。
            timeout: Duration::from_millis(300),
            last_index: None,
            dropped: 0,
            stale: 0,
            decode_fail: 0,
            depth_ok,
            depth_fail: 0,
        })
    }

    /// 从 frameset 里取出深度帧，转成 `(Vec<u16>, 宽, 高)`（**0.1mm**）。
    ///
    /// 尺寸**动态读取**：开了 D2C 对齐后深度帧就是彩色分辨率（1280×800），没开则是原生 640×480。
    ///
    /// 任何一步失败都返回 `None`——深度是增强项，不能因为它把整帧废掉（单目 PnP 仍可用）。
    /// 调用方必须在 `drop(frameset_guard)` 之前调它：帧缓冲区归 SDK 所有，指针随时可能失效。
    fn take_depth(&mut self, frameset: *mut ObFrame) -> Option<(Vec<u16>, u32, u32)> {
        unsafe {
            let mut err: *mut ObError = ptr::null_mut();
            let f = ob_frameset_get_frame(frameset, OB_FRAME_DEPTH, &mut err);
            let msg = take_error(err);
            if f.is_null() {
                if let Some(m) = msg {
                    self.depth_fail += 1;
                    if self.depth_fail <= 3 {
                        eprintln!("[vision] 深度帧取不到：{m}");
                    }
                }
                return None;
            }
            let guard = FrameGuard(Some(f));

            let mut err: *mut ObError = ptr::null_mut();
            let fmt = ob_frame_get_format(f, &mut err);
            let _ = take_error(err);
            if fmt != OB_FORMAT_Y16 {
                self.depth_fail += 1;
                if self.depth_fail <= 3 {
                    eprintln!("[vision] 深度帧格式不是 Y16（ob_format={fmt}），本帧无深度");
                }
                drop(guard);
                return None;
            }

            let mut err: *mut ObError = ptr::null_mut();
            let dw = ob_video_frame_get_width(f, &mut err);
            let _ = take_error(err);
            let mut err: *mut ObError = ptr::null_mut();
            let dh = ob_video_frame_get_height(f, &mut err);
            let _ = take_error(err);
            if dw == 0 || dh == 0 {
                self.depth_fail += 1;
                if self.depth_fail <= 3 {
                    eprintln!("[vision] 深度帧尺寸为 0（{dw}x{dh}），本帧无深度");
                }
                drop(guard);
                return None;
            }

            let mut err: *mut ObError = ptr::null_mut();
            let data = ob_frame_get_data(f, &mut err);
            let _ = take_error(err);
            let mut err: *mut ObError = ptr::null_mut();
            let len = ob_frame_get_data_size(f, &mut err) as usize;
            let _ = take_error(err);
            // 尺寸用帧里实际读到的（对齐后是彩色分辨率），只校验"数据长度与宽高自洽"。
            let need = dw as usize * dh as usize * 2;
            if data.is_null() || len != need {
                self.depth_fail += 1;
                if self.depth_fail <= 3 {
                    eprintln!("[vision] 深度数据异常（len={len}，期望 {need}），本帧无深度");
                }
                drop(guard);
                return None;
            }

            let bytes = std::slice::from_raw_parts(data, len);
            // Y16 是**小端** 2 字节；0 = 无效点，保留 0 让上层判断。
            let mut out = Vec::with_capacity(dw as usize * dh as usize);
            for c in bytes.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]));
            }
            drop(guard);
            Some((out, dw, dh))
        }
    }
}

impl FrameSource for OrbbecFrameSource {
    /// 取一帧（彩色 + 同一 frameset 里的深度）。
    ///
    /// 下面的 `wait_for_frameset` 是**阻塞**调用：调用方必须经 `camera` 的 `vision_busy`
    /// 闸门（生产入口 `camera::open_src` 已包好），否则它会占着 `src_slot` 的锁等满超时，
    /// 把预览泵和命令一起拖住。
    fn grab(&mut self) -> anyhow::Result<Option<Frame>> {
        let mut err: *mut ObError = ptr::null_mut();
        let frameset = unsafe {
            ob_pipeline_wait_for_frameset(
                self.pipeline,
                self.timeout.as_millis().min(u32::MAX as u128) as u32,
                &mut err,
            )
        };
        // 超时可能以"返回空 + 不带错误"或"返回空 + 带超时错误"两种形式出现，
        // 两种都当"这一会儿没帧"，不要把视觉线程打成连续错误（它会睡 200ms，越睡越慢）。
        if let Some(m) = unsafe { take_error(err) } {
            let lower = m.to_ascii_lowercase();
            if lower.contains("timeout") || m.contains("超时") {
                return Ok(None);
            }
            bail!("等待 Orbbec 帧失败：{m}");
        }
        if frameset.is_null() {
            // 相机没出帧：交给上层决定重试还是报"视觉中断"。
            return Ok(None);
        }
        let frameset_guard = FrameGuard(Some(frameset));

        let mut err: *mut ObError = ptr::null_mut();
        let color = unsafe { ob_frameset_get_frame(frameset, OB_FRAME_COLOR, &mut err) };
        check_err!(err, "从 frameset 取彩色帧 ");
        if color.is_null() {
            return Ok(None);
        }
        let color_guard = FrameGuard(Some(color));

        let mut err: *mut ObError = ptr::null_mut();
        let fmt = unsafe { ob_frame_get_format(color, &mut err) };
        check_err!(err, "读取帧格式 ");
        if fmt != OB_FORMAT_MJPG {
            bail!("相机没有按 MJPG 出图（ob_format={fmt}），检查 ob_config_enable_video_stream 是否被改过");
        }

        let mut err: *mut ObError = ptr::null_mut();
        let w = unsafe { ob_video_frame_get_width(color, &mut err) };
        check_err!(err, "读取帧宽 ");
        let mut err: *mut ObError = ptr::null_mut();
        let h = unsafe { ob_video_frame_get_height(color, &mut err) };
        check_err!(err, "读取帧高 ");
        if w != self.expect_w || h != self.expect_h {
            bail!(
                "相机实际出图 {}x{}，与配置的 {}x{} 不符（内参是按配置尺寸标的，不能混用）",
                w,
                h,
                self.expect_w,
                self.expect_h
            );
        }

        let mut err: *mut ObError = ptr::null_mut();
        let index = unsafe { ob_frame_get_index(color, &mut err) };
        // 相机侧掉帧只告警（不影响本帧的可用性，但能解释"视觉怎么突然慢了"）
        // 帧号连续不变 = 相机流冻结（SDK 给的是同一帧的缓存）。
        // 现场表现为"一次没检出之后，怎么调整画面都不变"——这时候调板子是没用的，
        // 必须拔插 USB / 重启相机。连续 30 帧（约 1 秒）不变就直接报错。
        if let Some(prev) = self.last_index {
            if index == prev {
                self.stale += 1;
                if self.stale > 30 {
                    bail!(
                        "相机流卡住：连续 {} 帧帧号都是 {}（画面不再更新）。拔插 USB 或重启相机后重试",
                        self.stale,
                        index
                    );
                }
            } else {
                self.stale = 0;
                if index > prev + 1 {
                    self.dropped += index - prev - 1;
                }
            }
        }
        self.last_index = Some(index);
        if let Some(m) = unsafe { take_error(err) } {
            // 帧号读不出来不是致命错误，继续用这一帧
            eprintln!("[vision] 读取帧号失败：{m}（忽略）");
        }

        let mut err: *mut ObError = ptr::null_mut();
        let data = unsafe { ob_frame_get_data(color, &mut err) };
        check_err!(err, "读取帧数据指针 ");
        let mut err: *mut ObError = ptr::null_mut();
        let len = unsafe { ob_frame_get_data_size(color, &mut err) } as usize;
        check_err!(err, "读取帧数据长度 ");
        if data.is_null() || len == 0 {
            return Ok(None);
        }
        // 必须在 ob_delete_frame 之前拷走：帧缓冲区归 SDK 所有
        let jpg = unsafe { std::slice::from_raw_parts(data, len) }.to_vec();

        // 同一个 frameset 里的深度帧也拷出来（天然同步，不用另等）。
        // 在 `drop(frameset_guard)` 之前做——深度帧的指针也挂在 frameset 上。
        let (depth, dw, dh) = match if self.depth_ok {
            self.take_depth(frameset)
        } else {
            None
        } {
            Some((v, w, h)) => (Some(v), w, h),
            None => (None, 0, 0),
        };

        // 子帧与 frameset 都要显式释放（引用计数各算一次）
        drop(color_guard);
        drop(frameset_guard);

        let t_host = Instant::now();
        let (gray, color) = match image::load_from_memory_with_format(&jpg, image::ImageFormat::Jpeg) {
            Ok(img) => {
                let gray = img.to_luma8();
                // 彩色副本**只给实时预览**：只有浏览器连着预览时才解一份 RGB，
                // 没人看时不复制（3MB/帧的代价只在有人看时才付）。灰度结果与不开彩色时逐位一致。
                let color = if super::preview::wants_color() {
                    Some(img.to_rgb8().into_raw())
                } else {
                    None
                };
                (gray, color)
            }
            Err(e) => {
                self.decode_fail += 1;
                if self.decode_fail <= 3 {
                    eprintln!(
                        "[vision] 第 {} 次 MJPG 解码失败：{e}（{} 字节，已跳过本帧）",
                        self.decode_fail, len
                    );
                }
                return Ok(None);
            }
        };
        if gray.width() != self.expect_w || gray.height() != self.expect_h {
            bail!(
                "解码后尺寸 {}x{} 与配置 {}x{} 不符",
                gray.width(),
                gray.height(),
                self.expect_w,
                self.expect_h
            );
        }

        let seq = self.seq;
        self.seq += 1;
        Ok(Some(Frame {
            seq,
            t_host,
            gray: gray.into_raw(),
            w: self.expect_w,
            h: self.expect_h,
            depth,
            depth_w: dw,
            depth_h: dh,
            color,
        }))
    }

    fn describe(&self) -> String {
        let mut s = format!(
            "Orbbec Gemini 305（彩色 {}x{} @ {}fps MJPG，深度 {}）",
            self.expect_w,
            self.expect_h,
            self.fps,
            if self.depth_ok {
                "D2C 对齐（彩色分辨率）".to_string()
            } else {
                "未启用".to_string()
            }
        );
        if self.dropped > 0 {
            s.push_str(&format!("，相机侧累计掉帧 {}", self.dropped));
        }
        s
    }

    fn frame_interval(&self) -> Duration {
        Duration::from_micros(1_000_000 / self.fps.max(1) as u64)
    }

    // ---- 彩色曝光控制（标定前的曝光搜索用） ----
    //
    // 注意 `ob_pipeline_get_device` 返回的设备**由 pipeline 持有**，不能 `ob_delete_device`，
    // 否则 pipeline 析构时会二次释放。这里只借来设属性，用完不管。

    fn set_auto_exposure(&mut self, on: bool) -> anyhow::Result<()> {
        let dev = self.require_device()?;
        let mut err: *mut ObError = ptr::null_mut();
        unsafe {
            ob_device_set_bool_property(dev, OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, on, &mut err);
        }
        check_err!(err, "设置彩色自动曝光 ");
        Ok(())
    }

    fn set_exposure_value(&mut self, value: i32) -> anyhow::Result<()> {
        let dev = self.require_device()?;
        let mut err: *mut ObError = ptr::null_mut();
        unsafe {
            ob_device_set_int_property(dev, OB_PROP_COLOR_EXPOSURE_INT, value, &mut err);
        }
        check_err!(err, "设置彩色曝光值 ");
        Ok(())
    }

    fn get_auto_exposure(&mut self) -> anyhow::Result<bool> {
        let dev = self.require_device()?;
        let mut err: *mut ObError = ptr::null_mut();
        let v = unsafe { ob_device_get_bool_property(dev, OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, &mut err) };
        check_err!(err, "读取彩色自动曝光 ");
        Ok(v)
    }
}

impl OrbbecFrameSource {
    /// 借出 `ob_device`（由 pipeline 持有，**不要删除**）。
    fn require_device(&self) -> anyhow::Result<*mut ObDevice> {
        let mut err: *mut ObError = ptr::null_mut();
        let dev = unsafe { ob_pipeline_get_device(self.pipeline, &mut err) };
        check_err!(err, "取 Orbbec 设备 ");
        if dev.is_null() {
            bail!("取 Orbbec 设备返回空指针");
        }
        Ok(dev)
    }
}

impl Drop for OrbbecFrameSource {
    fn drop(&mut self) {
        if self.pipeline.is_null() {
            return;
        }
        let mut err: *mut ObError = ptr::null_mut();
        unsafe { ob_pipeline_stop(self.pipeline, &mut err) };
        if let Some(m) = unsafe { take_error(err) } {
            eprintln!("[vision] 停止 Orbbec 流时报错（忽略，已在释放）：{m}");
        }
        let mut err: *mut ObError = ptr::null_mut();
        unsafe { ob_delete_pipeline(self.pipeline, &mut err) };
        let _ = unsafe { take_error(err) };
        self.pipeline = ptr::null_mut();
    }
}

// ==========================================================================
// 释放守卫：中途失败（比如流参数不被支持）时也要把句柄还回去
// ==========================================================================

struct PipelineGuard(Option<*mut ObPipeline>);

impl PipelineGuard {
    fn into_inner(mut self) -> Option<*mut ObPipeline> {
        self.0.take()
    }
}

impl Drop for PipelineGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            if !p.is_null() {
                let mut err: *mut ObError = ptr::null_mut();
                unsafe { ob_delete_pipeline(p, &mut err) };
                let _ = unsafe { take_error(err) };
            }
        }
    }
}

struct ConfigGuard(Option<*mut ObConfig>);

impl Drop for ConfigGuard {
    fn drop(&mut self) {
        if let Some(c) = self.0.take() {
            if !c.is_null() {
                let mut err: *mut ObError = ptr::null_mut();
                unsafe { ob_delete_config(c, &mut err) };
                let _ = unsafe { take_error(err) };
            }
        }
    }
}

struct FrameGuard(Option<*mut ObFrame>);

impl Drop for FrameGuard {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            if !f.is_null() {
                let mut err: *mut ObError = ptr::null_mut();
                unsafe { ob_delete_frame(f, &mut err) };
                let _ = unsafe { take_error(err) };
            }
        }
    }
}
