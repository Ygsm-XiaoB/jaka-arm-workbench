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

pub mod auto_calib;
pub mod calib;
// 跨批面内校准（板重解 / 基准孔锚 / 历史批重叠 / G(T) 五级链）：3.3 与旧圆孔链路共用
pub mod calibrate;
// 相机源与预览单例（相机在视觉域：它要 FrameSource / open_source / PreviewSlot）
pub mod camera;
// 识别取帧落盘：原图 + 侧车 JSON（像素坐标/半径/类型），供神经网络训练与复盘
pub mod capture;
// 标定/记录/复位/录制/跟随的**菜单流程**
pub mod calib_menu;
// 板居中（自动内参 / 自动手眼 / 视位样本前的预处理）
pub mod center;
pub mod detect;
pub mod exposure;
// 深度增强：用深度图修正板位姿的倾斜（只依赖 frame/pnp/config，detect 与 observe 都调它）
pub mod depth;
// 图像检测的 OpenCV 实现（`vision_cv` feature 门控；不开就只用手写的 detect/hole）
#[cfg(feature = "vision_cv")]
pub mod detect_cv;
// 工作点位特征检测：圆孔 / 腰形槽 / 矩形 / 六边形 / 十字（纯像素形状分类）
pub mod feature_detect;
// 神经网络检测器（`vision_nn` feature 门控）：位置 2 类分割 + 32×32 ROI 分类
#[cfg(feature = "vision_nn")]
pub mod detect_nn;
pub mod follow;
pub mod follow_menu;
pub mod frame;
pub mod handeye;
// 板区判据与观测累计合并（3.3 用：板区排除 + `observations[]` 合并）
pub mod hole;
// 面点同源的识别会话：3.3 的取帧 / 投影 / 归并 / 落盘
pub mod obs_session;
pub mod offline;
// 工作面识别的三条来源（示教点 / STL / 深度点云）→ `Surface`
pub mod surface_scan;
pub mod multiview_observe;
// 观测层：标定闸门 / 手眼位姿 / 多帧平均 / 取证（见 observe.rs 的模块头）
pub mod observe;
// Orbbec Gemini 305 取流（附录 F §4，方案 A：直连 SDK C API）
pub mod orbbec;
// 预览叠加层（只给 MJPEG 预览画坐标轴/网格/圆孔；不参与控制与检测）
pub mod overlay;
pub mod plane;
pub mod pnp;
// 跨视位校准：平面通道（多次重解 T_b_p）与孔通道（重叠孔）的联合修正
pub mod stitch;
// 紧固件头部尺寸表：螺钉/螺母/螺柱 → 掩膜半径 / 障碍半径 / 加性高度余量
pub mod screw_table;
pub mod policy;
// 实时预览（MJPEG over HTTP）：相机被 Viewer 独占时也能看画面
pub mod preview;
pub mod record;
pub mod record_menu;
pub mod refgen;
pub mod reset;
pub mod reset_menu;
// 关节空间平滑（录制后处理复用生成端滤波；跟随用本模块的一阶低通）
pub mod smooth;

pub use frame::{Frame, FrameSource, Obs, ObsSlot, VisionStat, VisionThread, open_source};
pub use crate::public::geom::{
    Iso, clamp_delta, iso_from_fk, iso_from_parts, iso_from_trans_rotvec, iso_to_pose7,
    iso_to_trans_rotvec, pose7_to_iso, pos_err_mm, relative, rot_err_deg, within,
};
pub use observe::{
    SAMPLE_FRAMES, average_observation, average_points, ensure_calibrated, evidence_dir,
    flange_from_camera, flange_pose_prefer_controller, save_frame_png,
};
// 自动标定流程（位姿表 / 遍历 / 取帧 / 手眼求解）在 auto_calib；门面只 re-export，
// 保持 vision::auto_handeye_deltas_rad() 这类调用路径可用。
pub use auto_calib::{
    HANDEYE_SETTLE_MS, INTRINSICS_SETTLE_MS, Robot, SrcSlot, auto_handeye_deltas_rad,
    auto_intrinsics_deltas_rad, auto_sample_deltas_rad, collect_handeye_pairs,
    collect_intrinsics_samples, grab_points, joint_str, solve_handeye_and_report,
};
