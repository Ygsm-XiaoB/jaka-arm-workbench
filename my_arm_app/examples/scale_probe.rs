//! 尺度自检（移动距离法）：判断内参 `fx` 有没有系统性尺度误差。
//!
//! **不需要尺子、也不需要知道标定板的真实尺寸**——只用一件事：机械臂的移动量是准的。
//!
//! 原理：PnP 距离 `s = 板物理宽 × fx / 板像素宽`。若配置的 `fx` 偏大 `k` 倍，PnP 解出的
//! 距离也偏大 `k` 倍。把相机沿光轴移动 `Δ`（控制器读数，准），PnP 距离变化 `δs = k·Δ`，
//! 于是 `k = δs / Δ`——绝对距离、板尺寸、像素宽在比值里全部约掉。
//!
//! 为什么要它：现场孔表实测步距 23.81mm 而标称 25mm（−4.8%），组内残差却只有 0.37mm。
//! 这种「内部一致但整体缩放」的症状只可能来自两处：**工件孔距真值不是 25mm**，或
//! **fx/工作距离有系统偏差**。这个程序负责把两者分开。
//!
//! 判读：
//! - `k ≈ 1.00 ± 0.01` → `fx` 与工作距离的尺度正确，孔距差异来自**工件真值**；
//! - `k` 明显偏离 1 → **测量链**的系统尺度误差，`fx` 应缩放到 `fx/k`，否则孔位在
//!   远距离处会差「距离 × 偏差」那么多（400mm 处 4.8% 就是 19mm）。
//!
//! 用法：标定板固定在台面上不动；两次之间**沿相机光轴**移动 80~120mm（方向反了也行，
//! 程序带符号算）。只读：不动机器人、不改配置、不写文件。
//!
//! **不要让它自己动臂**：移动量的"真值"来自控制器上报，程序若自己下发运动，就把
//! 定位误差也带进了 `Δ`，这个自检的前提就没了。

use std::sync::{Arc, Mutex};

use libjaka::JakaA5;
use my_arm_app::config;
use my_arm_app::execution::read_robot_state;
use my_arm_app::planning::KinematicsSolver;
use my_arm_app::vision::{self, Iso};
use nalgebra as na;

struct Shot {
    /// 相机在 b 系的位置
    cam: na::Vector3<f64>,
    /// 相机光轴（b 系单位向量，指向场景）
    axis: na::Vector3<f64>,
    /// PnP 距离（相机到板，mm）
    s_mm: f64,
}

fn shoot(
    cfg: &config::AppConfig,
    intr: &config::CameraIntrinsics,
    t_f_ci: &Iso,
    src: &mut dyn vision::FrameSource,
    robot: &Arc<Mutex<JakaA5>>,
    solver: &mut KinematicsSolver,
    tag: &str,
) -> anyhow::Result<Shot> {
    let q = read_robot_state(robot)?;
    let (t_b_f, from_ctrl) = vision::flange_pose_prefer_controller(robot, solver, &q)?;
    let t_b_ci = t_b_f * t_f_ci;
    let obs = vision::average_observation(
        src,
        &cfg.vision.target,
        intr,
        20,
        None,
        &cfg.vision.camera.depth,
    )?;
    let Some((t_c_p, used, rms)) = obs else {
        anyhow::bail!("[{tag}] 20 帧里没检出板（板不在视野 / rms 超限），请对准标定板后重跑");
    };
    let s_mm = t_c_p.translation.vector.norm();
    let axis = (t_b_ci.rotation * na::Vector3::z_axis()).into_inner();
    println!(
        "  [{tag}] {used} 帧，PnP 距离 {s_mm:.2}mm，rms {rms:.3}px（法兰位姿来源：{}）",
        if from_ctrl { "控制器" } else { "FK" }
    );
    Ok(Shot { cam: t_b_ci.translation.vector, axis, s_mm })
}

fn main() -> anyhow::Result<()> {
    let cfg = config::config();
    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参：先做 2.1 内参标定"))?
        .clone();
    let tf = cfg
        .vision
        .camera
        .to_flange
        .ok_or_else(|| anyhow::anyhow!("config 里没有手眼 to_flange：先做 2.2 手眼标定"))?;
    let t_f_ci = vision::pose7_to_iso(&tf)?;

    println!("== 尺度自检（移动距离法）==");
    println!("标定板请固定在台面上不动；两次之间**沿相机光轴**移动 80~120mm。");
    println!("光轴 = 镜头朝向。移动方向反了也行，程序带符号算。\n");

    let robot = Arc::new(Mutex::new(JakaA5::new(&cfg.execution.jaka_ip)));
    let mut solver = KinematicsSolver::new()?;
    let mut src = vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());

    println!("\n① 摆好位置 1（板在视野中央），按回车开始取帧…");
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    let a = shoot(&cfg, &intr, &t_f_ci, &mut *src, &robot, &mut solver, "位置1")?;

    println!("\n② 沿光轴移动 80~120mm（**不要动板**），按回车…");
    line.clear();
    std::io::stdin().read_line(&mut line)?;
    let b = shoot(&cfg, &intr, &t_f_ci, &mut *src, &robot, &mut solver, "位置2")?;

    let dcam = b.cam - a.cam;
    let delta = dcam.dot(&a.axis);
    let ds = b.s_mm - a.s_mm;

    println!("\n[结果]");
    println!(
        "  相机沿光轴移动 Δ = {:.2}mm（总位移 {:.2}mm，与光轴夹角 {:.1}°）",
        delta,
        dcam.norm(),
        dcam.angle(&a.axis).to_degrees()
    );
    println!("  PnP 距离变化 δs = {:.2}mm", ds);

    if delta.abs() < 20.0 {
        println!("  ⚠ 沿光轴的位移只有 {:.1}mm，会被噪声放大——请重跑并沿光轴移动 ≥80mm", delta.abs());
        return Ok(());
    }
    let k = ds / delta;
    println!("  k = δs / Δ = {:.4}", k);
    println!();

    if (k - 1.0).abs() <= 0.01 {
        println!("  ✅ k≈1 → 内参 fx 与工作距离的**尺度正确**。");
        println!("     那么孔表步距不是 25mm 这件事，答案在**工件真值**一侧：");
        println!("     用实测步距传给 diag_abs_accuracy.py --gt-step <实测值> 复核绝对误差。");
    } else {
        println!("  ⚠ k = {:.4} → PnP 距离偏 {:.2}%，指向**测量链的系统尺度误差**。", k, 100.0 * (k - 1.0));
        println!("     fx 应缩放到 {:.2}（当前 {:.2}，比例 {:.4}）。", intr.fx / k, intr.fx, 1.0 / k);
        println!("     先核对标定板格边是否真是 {:.1}mm；要改 fx 必须重跑内参 → 手眼 → 工作面。", cfg.vision.target.square_mm);
        println!("     临时验证可只改 fx 再跑一次本程序，但**不要**就此长期使用——PnP/手眼都会跟着变。");
    }
    Ok(())
}
