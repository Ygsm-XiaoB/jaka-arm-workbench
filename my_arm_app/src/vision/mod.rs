//! 视觉伺服。独立于驱动层与伺服层，不修改它们。
//!
//! # 单位与符号
//! **长度一律 mm、姿态一律四元数 `[qx,qy,qz,qw]`、配置里角度写"度"、内部算 rad**——
//! 这些约定与编解码函数都在 [`crate::public::geom`]（规划端也要用，放在视觉端会成环），
//! 这里只原样转出，历史写法 `crate::vision::{Iso, pose7_to_iso, ...}` 继续可用。
//!
//! # 三条坐标变换
//! ```text
//! T_f_p = T_f_ci · T_ci_p          核心控制量（相机看到的"目标相对法兰"）
//! T_b_f = FK(q)                  法兰在基座系
//! T_b_p = T_b_f(cmd) · T_f_p     录制产物（用**指令**位姿，天然与视觉帧同步）
//! ```
//! eye-in-hand：相机装在法兰上，所以 `T_f_ci` 是常数（手眼标定的产物）。
//!
//! # 分层（依赖方向单向，不要反过来）
//! ```text
//! mod（门面：只声明模块 + re-export）
//!  ├─ auto_calib（自动标定流程）→ observe
//!  ├─ observe（标定闸门 / 手眼位姿 / 多帧平均 / 取证）
//!  └─ detect / pnp / calib / handeye / calibrate / frame / camera / preview / follow / record / reset / ...
//! ```
//!
//! 门面**不定义**任何算法或流程函数：它一旦定义，`auto_calib` 又要用，就成模块级双向依赖
//! （改动顺序一变就编译不过、也没法单独复用）。

// ==================== 一、相机与取帧：硬件 → 帧 ====================
// 相机源与预览单例（相机在视觉域：它要 FrameSource / open_source / PreviewSlot）
pub mod camera;
// Orbbec Gemini 305 取流（附录 F §4，方案 A：直连 SDK C API）
pub mod orbbec;
// 实时预览（MJPEG over HTTP）：相机被 Viewer 独占时也能看画面
pub mod preview;
// 帧与来源的类型契约（`FrameSource` / `Obs` / `VisionThread`）
pub mod frame;
// 识别取帧落盘：原图 + 侧车 JSON（像素坐标/半径/类型），供神经网络训练与复盘
pub mod capture;
// 曝光自适应（拍标定板 / 深度取帧前的亮度兜底）
pub mod exposure;

// ==================== 二、检测与位姿解算：帧 → 像素 / 位姿 ====================
// 棋盘格检测（手写实现，不依赖 OpenCV）
pub mod detect;
// 图像检测的 OpenCV 实现（`vision_cv` feature 门控；不开就只用手写的 detect/feature_detect）
#[cfg(feature = "vision_cv")]
pub mod detect_cv;
// 神经网络检测器（`vision_nn` feature 门控）：位置 2 类分割 + 32×32 ROI 分类
#[cfg(feature = "vision_nn")]
pub mod detect_nn;
// 工作点位特征检测：圆孔 / 腰形槽 / 矩形 / 六边形 / 十字（纯像素形状分类）
pub mod feature_detect;
// 板区判据与观测累计合并（3.3 用：板区排除 + `observations[]` 合并）
pub mod hole;
// PnP 解算（像素 → 相机系位姿）
pub mod pnp;
// 深度增强：用深度图修正板位姿的倾斜（只依赖 frame/pnp/config，detect 与 observe 都调它）
pub mod depth;
// 板居中（自动内参 / 自动手眼 / 视位样本前的预处理）
pub mod center;

// ==================== 三、拟合与平滑：点 → 面 / 关节序列 ====================
// 工作面识别的三条来源（示教点 / STL / 深度点云）→ `Surface`
pub mod surface_scan;
// 多视位观测融合（3.5：逐视位拟合 + σ̂ 加权合并）
pub mod multiview_observe;
// NURBS 全局拟合的四个调参量：进程级状态，取帧入口按本次配置设一次，拟合函数读它
pub mod fit_tuning;
// 关节空间平滑（录制后处理复用生成端滤波；跟随用本模块的一阶低通）
pub mod smooth;

// ==================== 四、标定与校准：求解坐标变换 ====================
// 张正友内参标定（求解 + 覆盖检查）
pub mod calib;
// 跨批面内校准（板重解 / 基准孔锚 / 历史批重叠 / G(T) 五级链）：3.3 与旧圆孔链路共用
pub mod calibrate;
// 手眼标定（Tsai-Lenz，AX=XB）
pub mod handeye;
// 自动标定流程（位姿表 / 遍历 / 取帧 / 手眼求解）
pub mod auto_calib;
// 跨视位校准：平面通道（多次重解 T_b_p）与孔通道（重叠孔）的联合修正
pub mod stitch;
// 标定结果写回 config.json（只做读改写，不碰相机与命令）
pub mod calib_store;
// 标定流程的小工具：找目录 / 问驱动方式 / 做一次观测
pub mod calib_util;

// ==================== 五、会话、流程与展示 ====================
// 观测层：标定闸门 / 手眼位姿 / 多帧平均 / 取证（见 observe.rs 的模块头）
pub mod observe;
// 面点同源的识别会话：3.3 的取帧 / 投影 / 归并 / 落盘
pub mod obs_session;
// 基准面（2.4）：`T_b_p` 的建立与回放
pub mod plane;
// 录制（4.1）：只测不控，产物是关节/位姿样本
pub mod record;
// 跟随（4.2）：观测 → 参考位姿 → IK → 下发
pub mod follow;
// 参考位姿生成（"用延迟换平滑"，跟随的观测预处理）
pub mod refgen;
// 限幅与停车判定（跟随的安全边界）
pub mod policy;
// 复位（5.x）：状态回零与安全位姿
pub mod reset;
// 紧固件头部尺寸表：螺钉/螺母/螺柱 → 掩膜半径 / 障碍半径 / 加性高度余量
pub mod screw_table;
// 预览叠加层（只给 MJPEG 预览画坐标轴/网格/圆孔；不参与控制与检测）
pub mod overlay;
// 离线深度数据源：回放 `mv_raw_*` / `mv_sim_*` 做单视位与多视位
pub mod offline;

// ==================== 六、菜单：一条交互流程一个入口 ====================
// 命名约定：**菜单入口一律叫 `menu()`**；单条命令（可独立调用、无子选项）才叫 `cmd_*`，
// 见 `calib_menu` 里的 `cmd_calib_*`（标定一级菜单在 `app::calib`）。
pub mod calib_menu;
pub mod record_menu;
pub mod follow_menu;
pub mod reset_menu;

// ==================== 对外门面（五端与前端可用） ====================
//
// **判断标准**：`src/` 下 vision 之外的文件、或 `examples/` 的代码真的按
// `vision::NAME` 调用过它。加新名字前先确认有人用——门面每多一个名字，
// vision 的公共承诺就多一条，而它本该只承诺"别人真在用的事"。
//
// 当前 8 个：
// - 帧与来源：`camera` / `detect` 这些**模块**由各自的 `pub mod` 提供，不走门面；
// - 位姿语言：`Iso` 与两个方向的编解码（实现在 `public::geom`，vision 只转出，
//   历史写法 `vision::Iso` 继续可用）；
// - 观测：`average_observation`（离线工具取观测）、`ensure_calibrated`（3/4/5 的前置闸门）；
// - 取帧：`open_source` / `FrameSource`（离线工具自建取流）。
pub use frame::{Frame, FrameSource, open_source};
pub use crate::public::geom::{Iso, iso_to_pose7, pose7_to_iso};
pub use observe::{average_observation, ensure_calibrated};

// ==================== 内部便利转出（仅 crate 内） ====================
//
// 下面这些名字**只有 vision 自己的子模块在用**（写成 `crate::vision::xxx`），
// 对外不承诺：改动它们不需要审查外部影响，外部也用不到。
//
// 它们之所以还在这里，是因为 vision 内部有大量 `crate::vision::SAMPLE_FRAMES`
// 这类写法（比 `crate::vision::observe::SAMPLE_FRAMES` 短）。要减少这一层，
// 应逐个文件改成真实路径，而不是把 `pub(crate)` 改回 `pub`。
pub(crate) use crate::public::geom::{
    clamp_delta, iso_from_fk, iso_from_trans_rotvec, iso_to_trans_rotvec, pos_err_mm, relative,
    rot_err_deg,
};
pub(crate) use observe::{
    SAMPLE_FRAMES, evidence_dir, flange_from_camera, flange_pose_prefer_controller,
};
// 自动标定流程（位姿表 / 遍历 / 取帧 / 手眼求解）在 auto_calib；这里只做内部转出，
// 保持 `crate::vision::auto_handeye_deltas_rad()` 这类写法可用。
pub(crate) use auto_calib::{
    auto_handeye_deltas_rad, auto_intrinsics_deltas_rad, collect_handeye_pairs,
    collect_intrinsics_samples, grab_points, solve_handeye_and_report,
};
