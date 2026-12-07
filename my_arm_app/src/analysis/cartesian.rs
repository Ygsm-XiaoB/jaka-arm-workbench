//! 笛卡尔空间分析：最小 FK 求解器 + 位置/姿态差分。
//!
//! 输入只有关节序列（记录或轨迹文件都行），末端位姿一律由 **FK 重算**：
//! 去重 → 重采样 → 平滑之后只剩关节序列，只有在同一网格上重算 FK，
//! 位姿曲线才能与关节曲线逐点对齐（文件里自带的 `pose_mm_deg` 只作存档/对照）。

use nalgebra as na;

// FK 实现收敛在公共模块，这里只做 re-export（与规划端/执行端同源，robot 名 "analyze_robot"）。
pub(crate) use crate::public::utils::FkSolver;


/// 笛卡尔运动学结果（长度均等于输入的关节序列长度）。
pub(crate) struct CartesianKinematics {
    /// 末端位置（mm）
    pub(crate) pos_mm: Vec<[f64; 3]>,
    /// 姿态旋转向量（axis*angle，rad），便于画图
    pub(crate) rot_vec: Vec<[f64; 3]>,
    /// **绝对**姿态角（ZYX 欧拉角 RPY，rad，相对基座系，已做连续性修正），工具图第 3 列用
    pub(crate) rot_euler_abs: Vec<[f64; 3]>,
    /// 姿态四元数，3D 图画姿态轴用
    pub(crate) quat: Vec<na::UnitQuaternion<f64>>,
    pub(crate) lin_vel: Vec<[f64; 3]>,
    pub(crate) ang_vel: Vec<[f64; 3]>,
    pub(crate) lin_acc: Vec<[f64; 3]>,
    pub(crate) ang_acc: Vec<[f64; 3]>,
    pub(crate) lin_jerk: Vec<[f64; 3]>,
    pub(crate) ang_jerk: Vec<[f64; 3]>,
    /// 末端到**基座原点**的距离 ‖p‖（mm）；首点不一定是 0
    pub(crate) dist_mm: Vec<f64>,
    /// 绝对姿态的合成角（rad）：`rot_vec_abs` 的模长，即该时刻旋转向量转过的角度
    pub(crate) rot_abs_rad: Vec<f64>,
    pub(crate) dist_vel: Vec<f64>,
    pub(crate) dist_acc: Vec<f64>,
    pub(crate) dist_jerk: Vec<f64>,
    pub(crate) rot_abs_vel: Vec<f64>,
    pub(crate) rot_abs_acc: Vec<f64>,
    pub(crate) rot_abs_jerk: Vec<f64>,
}

/// 四元数序列 → 角速度（rad/s）。
///
/// 姿态不是欧氏向量，不能直接逐分量差分。这里用中心差分：
/// `ω_i ≈ log(q_{i+1} · q_{i-1}^{-1}) / (2·dt)`，`log` 即 `scaled_axis()`（旋转向量）。
/// 角加速度/角加加速度**不要**再对四元数做高阶差分（量纲和支路都有歧义），
/// 而是先得到 ω 序列，再对 ω 用 SG 求导（见 [`build_kinematics`]）。
pub(crate) fn rot_velocity(rot: &[na::UnitQuaternion<f64>], dt: f64) -> Vec<[f64; 3]> {
    let n = rot.len();
    let mut w = vec![[0.0_f64; 3]; n];
    if n < 3 {
        return w;
    }
    for i in 1..n - 1 {
        let dq = rot[i + 1] * rot[i - 1].inverse();
        let v = dq.scaled_axis() / (2.0 * dt);
        w[i] = [v.x, v.y, v.z];
    }
    w
}

/// 一次 FK 同时得到**法兰空间**与**工具空间**的笛卡尔量。
///
/// 为什么要成对算：FK 是逐点跑 Bullet，几千点已经要几十秒；
/// 若先算法兰再算工具等于跑两遍。这里在同一次循环里顺手做一次正变换
/// `T_T = T_F · F T T`，代价可以忽略。
///
/// `tool == None` 时第二个返回值为 `None`，行为与改造前完全一致。
///
/// `fk` 由调用方传入：一趟分析里笛卡尔量、运动学诊断、参考轨迹三处都要逐点 FK，
/// 共用同一个求解器（每建一个都是一套完整的 Bullet 世界）。
pub(crate) fn compute_cartesian_pair(
    q_seq: &[[f64; 6]],
    dt: f64,
    tool: Option<&crate::tool::ToolFrame>,
    // 与关节通道共用的 SG 求导参数
    sg: crate::analysis::filters::SgSpec,
    fk: &mut FkSolver,
) -> anyhow::Result<(CartesianKinematics, Option<CartesianKinematics>)> {
    let n = q_seq.len();
    let mut pos_mm = Vec::with_capacity(n);
    let mut quat = Vec::with_capacity(n);
    let mut tool_pos_mm = Vec::with_capacity(if tool.is_some() { n } else { 0 });
    let mut tool_quat = Vec::with_capacity(if tool.is_some() { n } else { 0 });

    for q in q_seq {
        let (p, r) = fk.solve(q)?;
        // 位置统一用 mm（与轨迹文件、记录文件的 `pose_mm_deg` 同单位）
        pos_mm.push([p.x * 1000.0, p.y * 1000.0, p.z * 1000.0]);
        quat.push(r);
        if let Some(t) = tool {
            let flange = crate::public::geom::IsoM(na::Isometry3::from_parts(
                na::Translation3::from(p),
                r,
            ));
            let tool_pose = t.to_tool(&flange);
            let tp = tool_pose.translation();
            tool_pos_mm.push([tp.x * 1000.0, tp.y * 1000.0, tp.z * 1000.0]);
            tool_quat.push(tool_pose.rotation());
        }
    }

    let flange = build_kinematics(pos_mm, quat, dt, sg);
    let tool_kin = if tool.is_some() {
        Some(build_kinematics(tool_pos_mm, tool_quat, dt, sg))
    } else {
        None
    };
    Ok((flange, tool_kin))
}

/// 由"位置序列 + 姿态序列"算速度/加速度/jerk（法兰与工具共用）。
fn build_kinematics(
    pos_mm: Vec<[f64; 3]>,
    quat: Vec<na::UnitQuaternion<f64>>,
    dt: f64,
    sg: crate::analysis::filters::SgSpec,
) -> CartesianKinematics {
    // 姿态曲线用**相对起始姿态**的增量旋转向量（起点恒为 0）：
    // 相对世界坐标系的绝对姿态会跨 ±π 跳变、也不便判读；
    // `q_i · q_0^{-1}` 的旋转向量就是"相对起点的姿态角"，
    // `print_cartesian_metrics` 里的"最大转角"随之是真正的"姿态偏离量"。
    let q0 = quat
        .first()
        .copied()
        .unwrap_or_else(|| na::UnitQuaternion::identity());
    let rot_vec: Vec<[f64; 3]> = quat
        .iter()
        .map(|q| {
            let dq = q * q0.inverse();
            let v = dq.scaled_axis();
            [v.x, v.y, v.z]
        })
        .collect();
    // 绝对姿态角（ZYX 欧拉角 RPY，相对基座系，rad）与它的合成角（旋转角，0~π）：
    // 欧拉角是工程口径的"姿态角"（与 `pose_mm_deg` 的 rx/ry/rz 同一拆解顺序），
    // 但 `euler_angles()` 在 ±180° 处会跳变、且存在 (r,p,y)/(r+180°,180°−p,y+180°) 两支等价，
    // 所以逐点做连续性修正；合成角取旋转向量的模长（与欧拉角无关，只依赖旋转本身）。
    let mut prev_euler: Option<[f64; 3]> = None;
    let rot_euler_abs: Vec<[f64; 3]> = quat
        .iter()
        .map(|q| {
            let (roll, pitch, yaw) = q.euler_angles();
            let deg = [roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees()];
            let cont = crate::public::utils::continuous_euler_deg(prev_euler, deg);
            prev_euler = Some(cont);
            cont.map(f64::to_radians)
        })
        .collect();
    let rot_abs: Vec<[f64; 1]> = quat
        .iter()
        .map(|q| [q.scaled_axis().norm()])
        .collect();
    // 到**基座原点**的距离 ‖p‖（mm）：与"绝对姿态角合成"同一个基准（都相对基座系）。
    // 不取序列首点——否则首点恒为 0，整条曲线带着起点偏置，和姿态角不同源。
    let dist: Vec<[f64; 1]> = pos_mm
        .iter()
        .map(|p| [(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()])
        .collect();
    // 平动速度与加速度取**同一次 SG 拟合**的 1/2 阶导：
    // 位置序列同样来自"稀疏采样 + 线性插值"，一阶导若走三点差分，就与加速度不是同一条曲线
    // 的导数；现在 `a ≡ dv/dt`，与关节通道同一套算子，也消掉"插值折点 → 1/dt² 放大"的尖峰。
    let (lin_vel, lin_acc) =
        super::filters::savgol_first_second(&pos_mm, dt, sg.half, sg.poly_acc);
    let lin_jerk = super::filters::savgol_derivative(&pos_mm, dt, 3, sg.half, sg.poly_jerk);
    // 姿态：ω 用四元数中心差分；α / jerk 对 ω 再求一/二阶导（对 ω 同样用 SG，
    // 因为 ω 本身是逐段差分出来的，对它的中心差分会再次放大折点）。
    let ang_vel = rot_velocity(&quat, dt);
    let ang_acc = super::filters::savgol_derivative(&ang_vel, dt, 1, sg.half, sg.poly_acc);
    let ang_jerk = super::filters::savgol_derivative(&ang_vel, dt, 2, sg.half, sg.poly_jerk);
    // 两个合成标量（到起点距离 / 绝对姿态合成角）也走同一套 SG：
    // 1/2 阶同一次拟合（保证 a ≡ dv/dt），3 阶单独拟合（阶数用 poly_jerk）。
    let (dist_vel, dist_acc) = super::filters::savgol_first_second(&dist, dt, sg.half, sg.poly_acc);
    let dist_jerk = super::filters::savgol_derivative(&dist, dt, 3, sg.half, sg.poly_jerk);
    let (rot_abs_vel, rot_abs_acc) =
        super::filters::savgol_first_second(&rot_abs, dt, sg.half, sg.poly_acc);
    let rot_abs_jerk = super::filters::savgol_derivative(&rot_abs, dt, 3, sg.half, sg.poly_jerk);
    // 一维序列（`[[f64; 1]]`）摊平成标量数组，供出图直接索引
    let flat = |v: &[[f64; 1]]| v.iter().map(|r| r[0]).collect::<Vec<f64>>();
    CartesianKinematics {
        pos_mm,
        rot_vec,
        rot_euler_abs,
        quat,
        lin_vel,
        ang_vel,
        lin_acc,
        ang_acc,
        lin_jerk,
        ang_jerk,
        dist_mm: flat(&dist),
        rot_abs_rad: flat(&rot_abs),
        dist_vel: flat(&dist_vel),
        dist_acc: flat(&dist_acc),
        dist_jerk: flat(&dist_jerk),
        rot_abs_vel: flat(&rot_abs_vel),
        rot_abs_acc: flat(&rot_abs_acc),
        rot_abs_jerk: flat(&rot_abs_jerk),
    }
}
