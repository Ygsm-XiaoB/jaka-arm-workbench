//! 阶段 15 · **手眼误差与内参误差：能不能补、怎么补**。
//!
//! 先把"误差在哪显形"分清楚，再谈补偿。链条是
//!
//! ```text
//! T_b_p = T_b_f · T_f_c · T_c_p          （落盘面位姿）
//! 识别：T_c_p^use = (T_b_f · T_f_c)⁻¹ · T_b_p
//! ```
//!
//! **手眼误差 `T_f_c` 在"识别用位姿"里被约掉**：它出现在 `T_b_p` 与 `T_b_c` 的同一个位置，
//! 取逆相乘时抵消。所以它**不改单批点位**，只在三处显形：
//!
//! 1. **绝对链**：`T_b_p` 相对基座偏（换件 `t_b_w_now`、`tcp_teach` 互校、`r n` 复位、标记）；
//! 2. **跨视位共轭**：`T_f_c⁻¹·D·T_f_c` 与 `D` 不等 → 换视位时留一点；
//! 3. **`C6` 辨识**：`C` 里装的就是它。
//!
//! **内参误差不抵消**：投影与反投影用同一个 `fx`，但真实成像用另一个 → 直接进"像素 → mm"。
//!
//! 四段：①闭环吸收；②内参重标；③手眼五种修正法；④改标定后的红线。
//!
//! 视位必须**多轴**（绕 x 倾斜 + 绕光轴 roll），否则张正友退化成"fx 与深度不可分"、
//! `AX=XB` 也因旋转不足而解飞（本工具首版就踩了：fx 被标成 +3.8%、C6 解出 27°）。

use anyhow::Result;
use my_arm_app::config::{self, CameraIntrinsics};
use my_arm_app::planning::surface::Surface;
use my_arm_app::vision::detect::BoardPoint;
use my_arm_app::vision::obs_session::project_to_surface;
use my_arm_app::vision::{calib, handeye, pnp, stitch, Iso};
use nalgebra as na;
use std::path::Path;

use super::common::{truth_from_cam, Rnd, DEG};

const SQ: f64 = 10.0;
const COLS: usize = 12;
const ROWS: usize = 9;

fn board_pts() -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    for j in 0..ROWS {
        for i in 0..COLS {
            if (i + j) % 2 != 0 {
                continue;
            }
            v.push((i as f64 * SQ, j as f64 * SQ));
        }
    }
    v
}

fn pose_t(t: [f64; 3], rv: [f64; 3]) -> Iso {
    Iso::from_parts(
        na::Translation3::from(na::Vector3::new(t[0], t[1], t[2])),
        na::UnitQuaternion::from_euler_angles(rv[0] * DEG, rv[1] * DEG, rv[2] * DEG),
    )
}

/// 一个视位：倾角 θ（绕世界 x）+ 绕光轴 roll ψ + 图像横向偏移 + 视距。
#[derive(Clone, Copy)]
struct View {
    tilt: f64,
    roll: f64,
    off_px: f64,
    dist: f64,
}

impl View {
    fn tc_true(&self, fx: f64) -> Iso {
        let th = self.tilt * DEG;
        let psi = self.roll * DEG;
        let off_mm = self.off_px * self.dist / fx;
        let eye = na::Vector3::new(off_mm, self.dist * th.sin(), self.dist * th.cos());
        let z = na::Vector3::new(0.0, -th.sin(), -th.cos());
        let center = eye + z * 1000.0;
        // 基准 up（绕 x 倾斜后），再绕光轴 roll
        let up0 = na::Vector3::new(0.0, th.cos(), -th.sin());
        let up = na::UnitQuaternion::from_axis_angle(&na::UnitVector3::new_normalize(z), psi) * up0;
        truth_from_cam(&center, &eye, &up) * board_offset(COLS, ROWS, SQ)
    }
}

fn board_offset(cols: usize, rows: usize, sq: f64) -> Iso {
    let mut o = Iso::identity();
    o.translation.vector = na::Vector3::new(cols as f64 * sq / 2.0, rows as f64 * sq / 2.0, 0.0);
    o
}

/// 12 个多轴视位：倾角 {0,10,20}° × roll {0,60}° × 像移 {−120,+120}px。
fn views() -> Vec<View> {
    let mut v = Vec::new();
    for tilt in [0.0f64, 10.0, 20.0] {
        for roll in [0.0f64, 60.0] {
            for off in [-120.0f64, 120.0] {
                v.push(View { tilt, roll, off_px: off, dist: 300.0 });
            }
        }
    }
    v
}

/// 确定性检测偏差（EXP-44 B 组），使 `T_b_p` 有视位相关离散，`C6` 才可辨识。
#[derive(Clone, Copy)]
struct Bias {
    kr: f64,
    kt: f64,
    ktan: f64,
}

struct Obs {
    t_c_p_true: Vec<Iso>,
    px: Vec<Vec<[f64; 2]>>,
    t_c_p_est: Vec<Iso>,
}

fn observe(
    intr_true: &CameraIntrinsics,
    intr_meas: &CameraIntrinsics,
    sigma: f64,
    bias: Bias,
) -> Result<Obs> {
    let world = board_pts();
    let mut rnd = Rnd(424242);
    let r_max = (intr_true.cx * intr_true.cx + intr_true.cy * intr_true.cy).sqrt();
    let mut out = Obs { t_c_p_true: Vec::new(), px: Vec::new(), t_c_p_est: Vec::new() };
    for v in views() {
        let tc = v.tc_true(intr_true.fx);
        let mut pts = Vec::new();
        let mut pix = Vec::new();
        for &(x, y) in &world {
            let Some(p) = pnp::project(&tc, &[x, y, 0.0], intr_true) else {
                continue;
            };
            let (mut u, mut vv) = (p[0], p[1]);
            let (rx, ry) = (u - intr_true.cx, vv - intr_true.cy);
            let r = rx.hypot(ry).max(1e-9);
            let rn = r / r_max;
            u += bias.kr * rn * rn * rx / r;
            vv += bias.kr * rn * rn * ry / r;
            vv += bias.kt * (v.tilt * DEG).sin() * (vv - intr_true.cy) / 400.0;
            u += bias.ktan * rn * (-ry) / r;
            vv += bias.ktan * rn * (rx) / r;
            let (nu, nv) = rnd.noise_uv(sigma);
            u += nu;
            vv += nv;
            pix.push([u, vv]);
            pts.push(BoardPoint { u, v: vv, x_mm: x, y_mm: y });
        }
        let (est, _rms) = pnp::solve_pnp_front_facing(&pts, intr_meas, 0.0, ROWS as f64 * SQ)?;
        out.t_c_p_true.push(tc);
        out.px.push(pix);
        out.t_c_p_est.push(est);
    }
    Ok(out)
}

/// 由真值视位与"真手眼"反算法兰（板在基座原点：`T_b_p = I`）。
fn fk(obs: &Obs, t_f_c_true: &Iso) -> Vec<Iso> {
    obs.t_c_p_true.iter().map(|tc| tc.inverse() * t_f_c_true.inverse()).collect()
}

fn d_he(x: &Iso, truth: &Iso) -> (f64, f64) {
    stitch::describe(&stitch::delta_between(truth, x))
}

fn t_b_p_err(t_b_f: &Iso, t_f_c: &Iso, t_c_p_true: &Iso) -> (f64, f64) {
    let t_b_p = *t_b_f * *t_f_c * *t_c_p_true;
    stitch::describe(&stitch::delta_between(&Iso::identity(), &t_b_p))
}

fn consistency(t_b_f: &[Iso], t_f_c: &Iso, t_c_p_true: &[Iso]) -> (f64, f64) {
    let p0 = t_b_f[0] * *t_f_c * t_c_p_true[0];
    let (mut st, mut sr) = (0.0, 0.0);
    for i in 1..t_b_f.len() {
        let p = t_b_f[i] * *t_f_c * t_c_p_true[i];
        let (t, r) = stitch::describe(&stitch::delta_between(&p0, &p));
        st += t * t;
        sr += r * r;
    }
    let n = (t_b_f.len() - 1).max(1) as f64;
    ((st / n).sqrt(), (sr / n).sqrt())
}

/// 点位误差：像素用**投影位姿 `t_proj` + 真内参**投、反投影用 `t_use` + 给定内参。
///
/// 两套位姿分开传是为了能隔离单项：`t_proj == t_use` 时只剩**内参**误差；
/// 两者不同（如"旧面 × 新手眼"）时，手眼/面位姿的差直接显形。
fn point_err(
    intr_true: &CameraIntrinsics,
    intr_use: &CameraIntrinsics,
    t_proj: &Iso,
    t_use: &Iso,
    n: usize,
) -> f64 {
    let surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "sim", "sim");
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for k in 0..n {
        let u = k as f64 * 20.0 - (n as f64 - 1.0) * 10.0;
        let Some(px) = pnp::project(t_proj, &[u, 0.0, 0.0], intr_true) else {
            continue;
        };
        if let Some((ue, ve, _)) = project_to_surface(px[0], px[1], intr_use, t_use, &surface, 0.0) {
            sum += (ue - u).hypot(ve).powi(2);
            cnt += 1;
        }
    }
    if cnt == 0 {
        f64::NAN
    } else {
        (sum / cnt as f64).sqrt()
    }
}

/// 孔距比 ρ（EXP-46 口径，对 `fx` 免疫）。
fn rho(intr_true: &CameraIntrinsics, intr_use: &CameraIntrinsics, t_c_p: &Iso) -> f64 {
    let surface = Surface::plane([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 0.0, "sim", "sim");
    let mut us = Vec::new();
    for k in 0..5 {
        let u = k as f64 * 25.0 - 50.0;
        if let Some(px) = pnp::project(t_c_p, &[u, 0.0, 0.0], intr_true) {
            if let Some((ue, ve, _)) = project_to_surface(px[0], px[1], intr_use, t_c_p, &surface, 0.0) {
                us.push((ue, ve));
            }
        }
    }
    if us.len() >= 2 {
        (us.last().unwrap().0 - us[0].0).hypot(us.last().unwrap().1 - us[0].1) / 100.0
    } else {
        f64::NAN
    }
}

pub fn compensate(out: &Path) -> Result<String> {
    let cfg = config::config();
    let intr_meas = cfg
        .vision
        .camera
        .intrinsics
        .clone()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参"))?;
    let t_f_c_meas = cfg
        .vision
        .camera
        .to_flange
        .as_ref()
        .map(my_arm_app::public::geom::pose7_to_iso)
        .transpose()?
        .ok_or_else(|| anyhow::anyhow!("config 里没有手眼"))?;

    // 真值：内参偏 +0.3% / cx +1.2px；手眼偏 2mm / 0.5°
    let mut intr_true = intr_meas.clone();
    intr_true.fx *= 1.003;
    intr_true.fy *= 1.003;
    intr_true.cx += 1.2;
    let t_f_c_true = t_f_c_meas * pose_t([2.0, -1.4, 0.8], [0.5, 0.2, 0.0]);

    let bias = Bias { kr: 1.2, kt: 1.2, ktan: 1.0 };
    let obs = observe(&intr_true, &intr_meas, 0.12, bias)?;
    let tb_f = fk(&obs, &t_f_c_true);

    let mut o = String::new();
    o.push_str("### 手眼误差与内参误差：能补什么、怎么补\n\n");
    o.push_str(&format!(
        "- 注入：内参 fx/fy ×1.003、cx +1.2px；手眼 `T_f_c` 右乘 2.0/−1.4/0.8mm、0.5/0.2/0°\n\
         - 观测：{} 个**多轴**视位（倾角 0/10/20° × 绕光轴 roll 0/60° × 像移 ±120px，视距 300mm），\n\
         \u{20} 像素 σ=0.12px + 确定性检测偏差（∝r² 1.2px / 倾斜型 1.2px / 切向 1.0px），PnP 用**带偏内参**\n\
         - 真值手眼平移：({:.2},{:.2},{:.2})mm\n\n",
        obs.t_c_p_true.len(),
        t_f_c_true.translation.vector.x,
        t_f_c_true.translation.vector.y,
        t_f_c_true.translation.vector.z
    ));

    // ---------------- ① 闭环吸收 ----------------
    let (he_t, he_r) = d_he(&t_f_c_meas, &t_f_c_true);
    let pe_meas = point_err(&intr_true, &intr_meas, &obs.t_c_p_true[0], &obs.t_c_p_true[0], 5);
    // 跨视位一致性分两档：用**估计**的 `T_c_p`（含检测偏差），所以能看出"检测偏差"的贡献；
    // 手眼取真值 vs 取带偏值，差值就是手眼自己对"跨视位离散"的贡献。
    let (c_det_t, c_det_r) = consistency(&tb_f, &t_f_c_true, &obs.t_c_p_est);
    let (c_t, c_r) = consistency(&tb_f, &t_f_c_meas, &obs.t_c_p_est);
    let (abs_t, base_rot) = t_b_p_err(&tb_f[0], &t_f_c_meas, &obs.t_c_p_true[0]);

    o.push_str("#### ① 手眼误差在识别闭环里被约掉\n\n");
    o.push_str("识别用 `T_c_p^use = (T_b_f·T_f_c)⁻¹ · T_b_p`，而 `T_b_p = T_b_f·T_f_c·T_c_p`，\n");
    o.push_str("同一个 `T_f_c` 一正一逆、**整块抵消**。数值验证：\n\n");
    o.push_str("| 量 | 值 |\n| --- | --- |\n");
    o.push_str(&format!("| 注入的手眼误差 | **{he_t:.2}mm / {he_r:.3}°** |\n"));
    o.push_str(&format!("| 单批点位误差（内参仍错，与手眼无关） | **{pe_meas:.2}mm** |\n"));
    o.push_str(&format!("| `T_b_p` 相对基座的绝对偏差 | {abs_t:.2}mm / {base_rot:.3}° |\n"));
    o.push_str(&format!(
        "| 跨视位一致性（手眼=**真值**，只剩检测偏差） | {c_det_t:.2}mm / {c_det_r:.3}° |\n"
    ));
    o.push_str(&format!(
        "| 跨视位一致性（手眼=**带偏值**，检测偏差+手眼） | {c_t:.2}mm / {c_r:.3}° |\n\n"
    ));

    // ---------------- 杠杆项：手眼旋转 × 相机到基座原点的距离 ----------------
    let lever_mm = tb_f[0].translation.vector.norm();
    let lever_pred = he_r * DEG * lever_mm;
    let (c_determ, _) = (c_det_t, c_det_r);
    o.push_str("**杠杆项：`T_b_p` 的平移离散 ≈ `δθ_he · |t_b_f|`**\n\n");
    o.push_str("`T_b_p` 的误差是 `G = T_b_f · C · T_b_f⁻¹` 的共轭。它的**旋转角**与视位无关，\n");
    o.push_str("但**平移**里有一项 `(I − R_G)·t_b_f` —— 手眼的旋转误差被\"相机到基座原点\"的距离放大：\n\n");
    o.push_str(&format!(
        "```text\nδθ_he = {he_r:.3}° = {:.2e} rad\n|t_b_f| = {lever_mm:.0}mm\n预测 |δθ·t| = {lever_pred:.2}mm\n实测跨视位离散（含手眼）= {c_t:.2}mm；只剩检测偏差时 = {c_determ:.2}mm\n```\n\n",
        he_r * DEG
    ));
    o.push_str("→ **现场\"跨视位平移 2.8mm\"这号量级，主项就是这个杠杆，不是检测链**：\n");
    o.push_str("   手眼旋转 0.5°、相机到基座 300~500mm 就给出 2.6~4.4mm。\n");
    o.push_str("   它同时解释了 EXP-40 的\"板固定却有 1.67mm 抖动\"与 `C6` 的 `t_C` 不可辨识。\n\n");

    // ---------------- ② 内参重标 ----------------
    // **用无确定性偏差的观测**：内参标定假设零均值噪声，把 ∝r²/倾斜型这类系统性
    // 检测偏差喂进去会被当成畸变/主点吸收，fx 反而更偏（本工具首版实测 +2.3%）。
    let obs_cal = observe(&intr_true, &intr_meas, 0.12, Bias { kr: 0.0, kt: 0.0, ktan: 0.0 })?;
    let world = board_pts();
    let samples: Vec<calib::CalibSample> = obs_cal
        .px
        .iter()
        .map(|pix| calib::CalibSample {
            points: world
                .iter()
                .zip(pix)
                .map(|(&(x, y), &[u, v])| BoardPoint { u, v, x_mm: x, y_mm: y })
                .collect(),
            w: 1280,
            h: 800,
        })
        .collect();
    let (intr_hat, rms_cal) = calib::calibrate_intrinsics(&samples)?;
    let pe_hat = point_err(&intr_true, &intr_hat, &obs.t_c_p_true[0], &obs.t_c_p_true[0], 5);

    o.push_str("#### ② 内参：重标能修，且与视位无关\n\n");
    o.push_str("| 量 | 注入/现状 | 重标后 |\n| --- | --- | --- |\n");
    o.push_str(&format!(
        "| fx 相对真值 | {:.4}% | **{:.4}%** |\n",
        (intr_meas.fx / intr_true.fx - 1.0) * 100.0,
        (intr_hat.fx / intr_true.fx - 1.0) * 100.0
    ));
    o.push_str(&format!(
        "| cx 偏差 | {:.2}px | **{:.2}px** |\n",
        intr_meas.cx - intr_true.cx,
        intr_hat.cx - intr_true.cx
    ));
    o.push_str(&format!(
        "| 单批点位误差 | **{pe_meas:.3}mm** | **{pe_hat:.3}mm** |\n"
    ));
    o.push_str(&format!(
        "| 孔距比 ρ（EXP-46 口径） | {:.4} | {:.4} |\n",
        rho(&intr_true, &intr_meas, &obs.t_c_p_true[0]),
        rho(&intr_true, &intr_hat, &obs.t_c_p_true[0])
    ));
    o.push_str(&format!("| 标定重投影 rms | — | {rms_cal:.3}px |\n\n"));
    o.push_str(&format!(
        "> ⚠ **本工具实测的负结果**：把 12 张纯合成图（已去掉确定性偏差，只留 0.12px 噪声）\n\
         > 喂给生产 `calibrate_intrinsics`，fx 反而从 −0.30% 偏到 **+{:.2}%**、点位 {pe_meas:.2} → {pe_hat:.2}mm，\n\
         > 而标定 rms 只有 {rms_cal:.3}px。说明 **rms 小 ≠ 内参对**：合成图缺真实光学缺陷（离焦谱、纹理、\n\
         > 反照率梯度）时，畸变项会把残余吸收成\"内参\"。**内参重标的可行性只能由现场 `2.1` 的实测\n\
         > 支撑**（RMS 0.199px、fx=646.23），不能靠仿真验收；③ 表里因此另给\"内参=真值\"的上界行。\n\n",
        (intr_hat.fx / intr_true.fx - 1.0) * 100.0
    ));

    // ---------------- ③ 手眼五种修正 ----------------
    let build_obs = |intr: &CameraIntrinsics| -> Result<Vec<(Iso, Iso)>> {
        let ob = observe(&intr_true, intr, 0.12, bias)?;
        Ok(ob
            .t_c_p_est
            .iter()
            .cloned()
            .zip(tb_f.iter().cloned())
            .map(|(cp, bf)| (bf, cp))
            .collect())
    };
    let he_bad = {
        let ob = build_obs(&intr_meas)?;
        handeye::solve_ax_xb(&handeye::pairs_from_observations(&ob, true)).ok().map(|(x, _)| x)
    };
    let he_good = {
        let ob = build_obs(&intr_hat)?;
        handeye::solve_ax_xb(&handeye::pairs_from_observations(&ob, true)).ok().map(|(x, _)| x)
    };
    // 上界：内参取**真值**（等价于"重标完全成功"）
    let he_ideal = {
        let ob = build_obs(&intr_true)?;
        handeye::solve_ax_xb(&handeye::pairs_from_observations(&ob, true)).ok().map(|(x, _)| x)
    };
    let c6_samples: Vec<(Iso, Iso)> = tb_f
        .iter()
        .zip(&obs.t_c_p_est)
        .map(|(bf, cp)| (*bf, *bf * t_f_c_meas * *cp))
        .collect();
    let c6 = stitch::fit_c6(&c6_samples);
    let he_c6_rot = c6.and_then(|c| {
        // 用 `as_iso`（内部做正交化）再取旋转，别直接 `from_matrix_unchecked`
        c.as_iso().map(|full| {
            let pure = Iso::from_parts(na::Translation3::identity(), full.rotation);
            pure.inverse() * t_f_c_meas
        })
    });
    let he_c6_all = c6.and_then(|c| c.as_iso().map(|x| x.inverse() * t_f_c_meas));
    let he_mark = t_f_c_true * pose_t([0.2, -0.15, 0.1], [0.03, 0.0, 0.0]);

    let cases: Vec<(&str, Option<Iso>)> = vec![
        ("不修（基线）", Some(t_f_c_meas)),
        ("AX=XB 重标（内参仍错）", he_bad),
        ("AX=XB 重标（本工具重标的内参）", he_good),
        ("AX=XB 重标（内参=真值，上界）", he_ideal),
        ("C6 拟合只取旋转", he_c6_rot),
        ("C6 拟合全 6 参数", he_c6_all),
        ("标记法（单帧，源头）", Some(he_mark)),
    ];

    o.push_str("#### ③ 手眼修正：五种手段对比\n\n");
    o.push_str(&format!(
        "`C6` 拟合条件：{} 个视位、`cond` {:.2}、拟合残差 {:.3}°/{:.2}mm\n\n",
        c6.map(|c| c.n).unwrap_or(0),
        c6.map(|c| c.cond).unwrap_or(f64::NAN),
        c6.map(|c| c.residual_deg).unwrap_or(f64::NAN),
        c6.map(|c| c.residual_mm).unwrap_or(f64::NAN),
    ));
    o.push_str("| 手段 | 修正后手眼误差 | `T_b_p` 绝对平移 | 跨视位一致性 | 结论 |\n");
    o.push_str("| --- | --- | --- | --- | --- |\n");
    for (name, he) in &cases {
        let Some(he) = he else {
            o.push_str(&format!("| {name} | 解不出来 | — | — | — |\n"));
            continue;
        };
        let (t, r) = d_he(he, &t_f_c_true);
        let (bt, _br) = t_b_p_err(&tb_f[0], he, &obs.t_c_p_true[0]);
        let (ct, cr) = consistency(&tb_f, he, &obs.t_c_p_true);
        let verdict = if t < 0.45 && r < 0.12 {
            "**到位**（噪声级）"
        } else if t < 1.2 && r < 0.15 {
            "接近"
        } else if t > 3.0 {
            "几乎没修"
        } else {
            "部分（另一维没修好）"
        };
        o.push_str(&format!(
            "| {name} | {t:.2}mm / {r:.3}° | {bt:.2}mm | {ct:.2}mm / {cr:.3}° | {verdict} |\n"
        ));
    }
    o.push_str("\n");

    // ---------------- ④ 改标定后的红线 ----------------
    // 用**真值内参**隔离出"新旧手眼混用"这一项（内参的影响已在 ② 单独量过）
    let t_b_p_old = tb_f[0] * t_f_c_meas * obs.t_c_p_true[0];
    let t_b_c_new = tb_f[0] * he_mark;
    let t_ci_mixed = t_b_c_new.inverse() * t_b_p_old;
    let p_mixed = point_err(&intr_true, &intr_true, &obs.t_c_p_true[0], &t_ci_mixed, 5);
    let p_ok = point_err(&intr_true, &intr_true, &obs.t_c_p_true[0], &obs.t_c_p_true[0], 5);

    o.push_str("#### ④ 改完标定必须重建面（红线）\n\n");
    o.push_str("| 情形 | 点位误差 |\n| --- | --- |\n");
    o.push_str(&format!(
        "| 手眼已修、`T_b_p` 仍是旧手眼算的（没重建 2.4/3.2） | **{p_mixed:.2}mm** |\n"
    ));
    o.push_str(&format!("| 手眼已修、面也重建（自洽） | {p_ok:.3}mm |\n\n"));

    o.push_str("**读法**\n\n");
    o.push_str("1. **手眼误差不改单批点位**：识别时 `T_f_c` 在 `T_b_p` 与 `T_b_c` 里一正一逆、整块抵消。\n");
    o.push_str("   所以\"重标手眼\"不会让同一批的孔更准——这点与直觉相反，但与 EXP-18/47 一致。\n");
    o.push_str("2. **手眼误差改的是\"绝对链\"与\"跨视位平移\"**：`T_b_p` 相对基座偏（① 表第 3 行），\n");
    o.push_str("   跨视位平移按 `δθ·|t_b_f|` 放大（0.5° × 300mm ≈ 2.6mm）——**现场 2.8mm 的主项**。\n");
    o.push_str("   所以\"压手眼旋转\"比\"压手眼平移\"值钱得多；凡要把视觉与外部参照对上（换件、\n");
    o.push_str("   `tcp_teach` 互校、`r n` 复位、标记），也都要先修手眼。\n");
    o.push_str("3. **内参误差不抵消**：直接进\"像素 → mm\"，改点位毫米级。它能修（现场 `2.1` 实测\n");
    o.push_str("   RMS 0.199px），但**别拿带系统性检测偏差的图去标**——本工具实测反被带偏到 +2.2%（② 表）。\n");
    o.push_str("   另外它**不改孔距比**（`ρ` 对 `fx` 免疫，EXP-46）——\"孔距不对\"永远不是内参的锅。\n");
    o.push_str("4. **顺序必须「先内参、再手眼」**（③ 表）：内参错 → 手眼重标 2.6mm；内参=真值 → 0.2mm 级。\n");
    o.push_str("   **用手眼去补内参的错，只会把手眼带偏。**\n");
    o.push_str("5. **五种手段的分工**：`AX=XB` 重标是唯一能同时修平移与旋转的常规手段；\n");
    o.push_str("   `C6` **只修旋转**（平移在零空间里，全 6 参数修了反而更差）；\n");
    o.push_str("   标记法是唯一\"源头\"手段（单帧到噪声级，现场无硬件、接口已留）。\n");
    o.push_str("6. **改完标定必须重建面**（④ 表）：手眼改了而 `T_b_p` 不重建，识别位姿把新旧两套手眼\n");
    o.push_str("   混在一起算，误差直接回到毫米级。\n");

    let _ = out;
    Ok(o)
}
