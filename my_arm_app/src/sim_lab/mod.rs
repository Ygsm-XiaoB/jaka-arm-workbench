//! 仿真实验环境（**数据侧**）。
//!
//! 与 [`crate::sim_view`] 的分工：
//!
//! | | `sim_view` | `sim_lab`（本模块） |
//! | --- | --- | --- |
//! | 干什么 | Bullet 场景 + 轨迹回放 | 形状场 + 深度渲染 + 噪声 + 视位生成 + 覆盖诊断 |
//! | 开 Bullet | 是 | **不开**（纯解析计算） |
//! | 连控制器 | 否 | 否 |
//! | 给谁用 | 「仿真」页签 | 「实验」页签、批量生成器 |
//!
//! 不开 Bullet 这一点很重要：它意味着**两个页签可以同时开**，不需要互斥
//! （`附录L §L.10.1` 那条"Bullet 是进程级共享世界"的约束只对 `sim_view` 有效）。
//!
//! # 模块划分
//!
//! | 文件 | 内容 |
//! | --- | --- |
//! | [`field`] | 形状场（10 种，含 STL 与棋盘标定板）+ 渲染主路径（A1 + 相干 + 并行）。**几何唯一实现** |
//! | [`camera`] | 相机位姿误差：手眼固定偏置 + 机械臂逐视位独立误差，输出真值位姿与误差采样 |
//! | [`gray`] | 灰度图像渲染通道（替代相机原始图）：棋盘板按位姿/内参投成 8-bit 灰度，可选 PSF/噪声，输出 BMP 供检测/PnP |
//! | [`noise`] | 深度噪声引擎（`NoiseMode` / `NoiseModel` / `NoiseEngine`）+ M1 上采样 |
//! | [`rng`] | 随机源（`Rnd`）。`noise` 用它，`examples` 也 re-export 它 |
//!
//! **三条不许破的纪律**：
//!
//! 1. 本模块是**唯一实现**。`examples/sim_lab/` 里的同名定义一律改为 re-export，
//!    不许两份并存（`附件1 D-02`）——两份实现迟早分叉，而且分叉的第一天看不出来。
//! 2. 下沉必须**平移、不许重写**。判据是 `fieldcheck` 的逐位相同，不是"看起来一样"。
//! 3. 生产路径固定：640×400 生成噪声 → 上采样到 848×530（M1）。
//!    [`noise::NoiseEngine::new_at`] 只用于做 A/B 实验。

pub mod batch;
pub mod camera;
pub mod coverage;
pub mod field;
pub mod gray;
pub mod noise;
pub mod rng;
pub mod stl;
pub mod view_gen;

pub use field::{
    pose_aim, render_shape, render_shape_at, render_shape_par, shape_of, Intr640, Outline, Pose,
    RenderStat, RenderView, ShapeKind, ShapeSpec, LH, LW, TABLE_Z_MM,
};
pub use noise::{bilinear_upsample, colored_field_wh, frame_m1, NoiseEngine, NoiseMode, NoiseModel};
pub use gray::{save_gray_bmp, render_gray, GrayImage, GrayOpts, GRAY_H, GRAY_W};
pub use coverage::{diagnose, CoverageCfg, CoverageReport, ViewCoverage};
pub use batch::{result_line, BatchContent, BatchResult, BatchSpec, Progress};
pub use camera::{true_pose, PoseErrSample, PoseErrSpec};
pub use rng::Rnd;
pub use view_gen::{
    Plan, PlannedView, RingCompare, StationLayout, ViewPattern, ViewSpec, RING_COUNT, RING_TILT_DEG,
};
