//! 指标计算与终端报表打印。
//!
//! 单位口径：平动 mm/s、mm/s²、mm/s³；转动 rad/s、rad/s²、rad/s³。驱动侧的笛卡尔限位是
//! 占位值，这里只给实测值、不做越限判定（越限判定只在关节空间做）。

use super::cartesian::CartesianKinematics;

/// 把一批数按 p0.5~p99.5 取范围并留 5% 边距（与关节面板同一套规则）。
pub(crate) fn quantile_y_range(values: &mut Vec<f64>) -> (f64, f64) {
    values.retain(|v| v.is_finite());
    if values.is_empty() {
        return (-1.0, 1.0);
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = (((values.len() - 1) as f64) * 0.005) as usize;
    let hi = (((values.len() - 1) as f64) * 0.995) as usize;
    let mut y_min = values[lo];
    let mut y_max = values[hi];
    if (y_max - y_min) < 1e-12 {
        y_min -= 1.0;
        y_max += 1.0;
    }
    let pad = (y_max - y_min) * 0.05;
    (y_min - pad, y_max + pad)
}

/// 笛卡尔指标打印（单位与图一致：mm/s、mm/s²、mm/s³、rad/s、rad/s²、rad/s³）。
/// `space` 用于区分"末端法兰"与"工具 TCP"两套指标。
pub(crate) fn print_cartesian_metrics(
    cart: &CartesianKinematics,
    range: &std::ops::Range<usize>,
    space: &str,
) {
    let mut lin_v = 0.0_f64;
    let mut lin_a = 0.0_f64;
    let mut lin_j = 0.0_f64;
    let mut ang_v = 0.0_f64;
    let mut ang_a = 0.0_f64;
    let mut ang_j = 0.0_f64;
    for i in range.clone() {
        for k in 0..3 {
            lin_v = lin_v.max(cart.lin_vel[i][k].abs());
            lin_a = lin_a.max(cart.lin_acc[i][k].abs());
            lin_j = lin_j.max(cart.lin_jerk[i][k].abs());
            ang_v = ang_v.max(cart.ang_vel[i][k].abs());
            ang_a = ang_a.max(cart.ang_acc[i][k].abs());
            ang_j = ang_j.max(cart.ang_jerk[i][k].abs());
        }
    }
    // 轨迹总长与末端位移，便于判断"这条记录是不是只在原地抖"
    let mut path_len_mm = 0.0_f64;
    for i in 1..cart.pos_mm.len() {
        let d = [
            cart.pos_mm[i][0] - cart.pos_mm[i - 1][0],
            cart.pos_mm[i][1] - cart.pos_mm[i - 1][1],
            cart.pos_mm[i][2] - cart.pos_mm[i - 1][2],
        ];
        path_len_mm += (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    }
    let start = cart.pos_mm.first().copied().unwrap_or([0.0; 3]);
    let end = cart.pos_mm.last().copied().unwrap_or([0.0; 3]);
    let disp = [
        end[0] - start[0],
        end[1] - start[1],
        end[2] - start[2],
    ];
    // 姿态旋转向量的最大模长 = 这段轨迹里姿态相对起点的最大转角
    let mut rot_max = 0.0_f64;
    for v in &cart.rot_vec {
        rot_max = rot_max.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
    }
    println!();
    println!("================ 笛卡尔空间指标（{}，FK 重算） ================", space);
    println!(
        "平动: max|v| {:.1} mm/s, max|a| {:.0} mm/s^2, max|jerk| {:.0} mm/s^3",
        lin_v, lin_a, lin_j
    );
    println!(
        "转动: max|w| {:.3} rad/s, max|alpha| {:.2} rad/s^2, max|jerk| {:.1} rad/s^3",
        ang_v, ang_a, ang_j
    );
    println!(
        "末端路径: 总长 {:.1} mm, 起终点位移 {:.1} mm（dx={:.1}, dy={:.1}, dz={:.1}）",
        path_len_mm,
        (disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]).sqrt(),
        disp[0],
        disp[1],
        disp[2]
    );
    println!(
        "姿态: 相对起点的最大转角 {:.3} rad（{:.1}°）",
        rot_max,
        rot_max.to_degrees()
    );
    println!("说明: 驱动侧 CARTESIAN_VEL_BOUND 等常量是占位/未标定值，这里只给实测值，不做越限判定");
}
