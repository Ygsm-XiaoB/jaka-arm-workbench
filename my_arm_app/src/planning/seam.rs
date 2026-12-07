//! 轨迹拼接：接缝可行性判据 + 关节空间圆角。
//!
//! 设计要点：
//! 1. 圆角**在关节空间**做（无需二次 IK、不会解支跳变，方案 3/5 本来就在关节空间执行）；
//! 2. 先判**转角**（防止高速时突然变向），再按**速度**推圆角半径，最后用**可用长度**校验；
//! 3. 判据不通过就拼接失败，要求重新规划本段或改成分段——绝不"勉强拼上去"；
//! 4. 拼接产物最后统一做一次全局 S 曲线（见 [`crate::planning::interactive`] 的 `finalize`）。
//!
//! 几何关系（关节空间弧长）：
//! - 接缝两侧方向 u（进入）、v（离开），转角 `turn = acos(u·v)`；
//! - 圆角半径 R 需要的切点长度 `L = R·tan(turn/2)`（turn→π 时 →∞，必然失败）；
//! - 向心加速度约束 `R ≥ v²/(a·k)`，v/a 取最受限关节在 `global_scale` 下的速度/加速度。
//!
//! 全部量纲都在关节空间：角度 rad、弧长 rad、速度 rad/s。所有函数都只在
//! `[[f64; 6]]` 序列上操作，输入输出点序不变（首点仍是原段首点）。

use anyhow::{Context, ensure};

use super::kinematics::KinematicsSolver;
use super::traj_file::SeamRecord;

/// 拼接判据参数（全部来自 `config.json` 的 `planning.*`）。
pub struct SeamParams {
    pub scale: f64,             // `global_scale`：速度/加速度按它折算，与全局 S 曲线同一口径
    pub turn_max_rad: f64,      // 转角硬上限（rad）：超过直接判失败，防止高速急转
    pub radius_min_rad: f64,    // 圆角半径下限（关节空间弧长，rad）
    pub centripetal_factor: f64,// 向心加速度安全系数（0~1，越小越保守）
    pub max_trim_ratio: f64,    // 圆角单侧最多吃掉段长的比例（0~1）
}

/// 拼接结果：接缝元信息 + 圆角在 raw 轨迹里的下标区间。
pub struct SeamPlan {
    pub record: SeamRecord,
    /// 圆角段在合并后 raw 中的起止下标（含两端），定稿时换算成 `points` 帧号
    pub raw_span: (usize, usize),
}

fn dot(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    (0..6).map(|k| a[k] * b[k]).sum()
}

fn norm(a: &[f64; 6]) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: &[f64; 6]) -> Option<[f64; 6]> {
    let n = norm(a);
    if n < 1e-12 {
        return None;
    }
    let mut out = [0.0; 6];
    for k in 0..6 {
        out[k] = a[k] / n;
    }
    Some(out)
}

fn sub(a: &[f64; 6], b: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for k in 0..6 {
        out[k] = a[k] - b[k];
    }
    out
}

/// 最近 `k` 个点的运动方向（进入方向取末尾向前，离开方向取开头向后）。
fn direction(points: &[[f64; 6]], from_end: bool, k: usize) -> Option<[f64; 6]> {
    if points.len() < 2 {
        return None;
    }
    let k = k.min(points.len() - 1).max(1);
    if from_end {
        let a = points[points.len() - 1 - k];
        let b = points[points.len() - 1];
        unit(&sub(&b, &a))
    } else {
        let a = points[0];
        let b = points[k];
        unit(&sub(&b, &a))
    }
}

/// 关节空间累积弧长。
fn arc_len(points: &[[f64; 6]]) -> f64 {
    points.windows(2).map(|p| norm(&sub(&p[1], &p[0]))).sum()
}

/// 平均相邻点距离（用于把弧长换算成点数）。
fn avg_step(points: &[[f64; 6]], take: usize) -> f64 {
    let n = points.len().min(take.max(2));
    if n < 2 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 1..n {
        sum += norm(&sub(&points[i], &points[i - 1]));
    }
    sum / (n - 1) as f64
}

/// 三次 Bezier 取点：P0 起点、C1/C2 控制点、P2 终点。
fn bezier(p0: &[f64; 6], c1: &[f64; 6], c2: &[f64; 6], p2: &[f64; 6], t: f64) -> [f64; 6] {
    let mt = 1.0 - t;
    let b0 = mt * mt * mt;
    let b1 = 3.0 * mt * mt * t;
    let b2 = 3.0 * mt * t * t;
    let b3 = t * t * t;
    let mut out = [0.0; 6];
    for k in 0..6 {
        out[k] = b0 * p0[k] + b1 * c1[k] + b2 * c2[k] + b3 * p2[k];
    }
    out
}

/// 把新一段是否**能**拼接到 `buf` 上做判定（不修改 `buf`），返回判据结果。
/// 失败时给出可执行的诊断（转角、可用半径、差多少），供终端提示"重新规划或改分段"。
///
/// 两段都至少要 3 点；若 `next[0]` 与 `buf` 末点重合（同一个接缝点），会自动跳过它。
/// 判定全部通过才返回半径与两侧要吃掉的点数。
pub fn check_seam(
    buf: &[[f64; 6]],
    next: &[[f64; 6]],
    params: &SeamParams,
) -> anyhow::Result<SeamCheck> {
    ensure!(
        buf.len() >= 3,
        "上一段轨迹点太少（{} 点），无法做接缝判据",
        buf.len()
    );
    ensure!(
        next.len() >= 3,
        "新段轨迹点太少（{} 点），无法做接缝判据",
        next.len()
    );
    let seam = *buf.last().unwrap();
    let skip_first = norm(&sub(&next[0], &seam)) < 1e-9;
    let next_start = usize::from(skip_first);
    ensure!(
        next.len() - next_start >= 2,
        "新段与上一段完全重合，没有可拼接的位移"
    );

    // 方向基线按段长取（固定 8 点不够）：200 个原始 IK 点的间距只有 0.07mm 量级，
    // 8 点基线 = 0.6mm，0.1mm 的 IK 数值噪声就能把方向偏 10° 以上，把同向直线也判成"大转角"。
    let span = |n: usize| (n / 8).clamp(8, 60);
    let u = direction(buf, true, span(buf.len()))
        .ok_or_else(|| anyhow::anyhow!("上一段末方向不可用（末段点重复）"))?;
    let v = direction(&next[next_start..], false, span(next.len() - next_start))
        .ok_or_else(|| anyhow::anyhow!("新段起始方向不可用"))?;
    let turn = dot(&u, &v).clamp(-1.0, 1.0).acos();

    ensure!(
        turn <= params.turn_max_rad,
        "与上一段拼接失败：接缝转角 {:.1}°（{:.3} rad）超过上限 {:.1}°。高速下这种急转会让关节速度方向突变，\
         圆角也救不回来——请减小方程方向夹角后重新规划，或把本段改走分段",
        turn.to_degrees(),
        turn,
        params.turn_max_rad.to_degrees()
    );

    let v_bound = crate::public::utils::min_joint_vel_bound();
    let a_bound = crate::public::utils::min_joint_acc_bound();
    let v_s = v_bound * params.scale;
    let a_s = a_bound * params.scale;
    // 按"段弧长 / 段时长"的平均速度折算半径，而不是直接用 v_s。
    // 短段的 S 曲线根本到不了 v_s（整段就是加速-减速），按 v_s 算会把 R 高估 5~10 倍，
    // 15mm 的段直接被判"过渡长度不足"。时长取 S 曲线一阶近似 T ≈ L/v_max + 2·v_max/a_max。
    let l_prev = arc_len(buf);
    let l_next = arc_len(&next[next_start..]);
    let l_min = l_prev.min(l_next).max(1e-9);
    let t_est = l_min / v_s.max(1e-9) + 2.0 * v_s / a_s.max(1e-9);
    let v_avg = (l_min / t_est.max(1e-9)).min(v_s);
    let r_req = v_avg * v_avg / (a_s * params.centripetal_factor.max(1e-3));

    let step_prev = avg_step(buf, 30).max(1e-6);
    let step_next = avg_step(&next[next_start..], 30).max(1e-6);
    let step = (step_prev + step_next) * 0.5;

    let trim_cap_prev = ((buf.len() - 2) as f64 * params.max_trim_ratio).floor() as usize;
    let trim_cap_next = (((next.len() - next_start) - 2) as f64 * params.max_trim_ratio).floor() as usize;
    let trim_cap = trim_cap_prev.min(trim_cap_next).max(1);

    let tan_half = (turn * 0.5).tan();
    let r_avail = if tan_half > 1e-9 {
        (step * trim_cap as f64) / tan_half
    } else {
        f64::INFINITY
    };
    let r_min = params.radius_min_rad.max(r_req).max(1e-9);
    ensure!(
        r_avail >= r_min,
        "拼接失败：可用过渡长度不足（两侧可用 {} 点 × 步长 {:.5} rad）。\
         转角 {:.1}° 时最多只能做半径 {:.4} rad 的圆角，小于所需 {:.4} rad\
         （下限 {:.4} rad、速度要求 {:.4} rad）。请延长前段/新段、减小转角，或把本段改走分段",
        trim_cap,
        step,
        turn.to_degrees(),
        r_avail,
        r_min,
        params.radius_min_rad,
        r_req
    );

    // 取"最小可行半径"：越小的圆角越贴近原始轨迹
    let radius = r_min;
    let l_need = radius * tan_half;
    // 两侧可用点数可能算出 0（段长 ≤ 6 点时 `trim_cap = floor((len-2) × 比例) = 0`），
    // 而 `usize::clamp(1, 0)` 会 panic：上限一律取 `max(1)`，与上面 `r_avail` 用的
    // `trim_cap`（已 `.max(1)`）保持同一口径。
    let trim_prev = ((l_need / step_prev).ceil() as usize).clamp(1, trim_cap_prev.max(1));
    let trim_next = ((l_need / step_next).ceil() as usize).clamp(1, trim_cap_next.max(1));

    Ok(SeamCheck {
        turn,
        radius_rad: radius,
        trim_prev,
        trim_next,
        next_start,
        r_req,
        r_avail,
    })
}

/// 接缝判据的中间结果（只在本模块与 `append_with_seam` 间传递）。
pub struct SeamCheck {
    pub turn: f64,
    pub radius_rad: f64,
    pub trim_prev: usize,
    pub trim_next: usize,
    pub next_start: usize,
    /// 速度决定的半径下限（按平均速度算）
    pub r_req: f64,
    /// 可用长度换算出的半径上限
    pub r_avail: f64,
}

/// 判定通过后，把新段拼接进 `buf`（原地修改），并做关节空间圆角。
/// 返回接缝记录：`record.start_pt/end_pt` 先填 raw 下标，定稿时由调用方换算成 `points` 帧号。
pub fn append_with_seam(
    buf: &mut Vec<[f64; 6]>,
    next: &[[f64; 6]],
    params: &SeamParams,
    solver: &mut KinematicsSolver,
) -> anyhow::Result<SeamPlan> {
    let check = check_seam(buf, next, params)?;
    let turn = check.turn;
    let radius = check.radius_rad;
    let trim_prev = check.trim_prev;
    let trim_next = check.trim_next;
    let next_start = check.next_start;

    let seam_q = *buf.last().unwrap();
    let cut_prev = buf.len() - 1 - trim_prev;
    let p0 = buf[cut_prev];
    let p2 = next[next_start + trim_next];

    // 三次 Bezier：端点切线分别对齐两段的运动方向 → 关节空间 C¹ 连续
    let span = |n: usize| (n / 8).clamp(8, 60);
    let u = direction(buf, true, span(buf.len())).unwrap();
    let v = direction(&next[next_start..], false, span(next.len() - next_start)).unwrap();
    let chord = norm(&sub(&p2, &p0));
    let third = chord / 3.0;
    let mut c1 = [0.0; 6];
    let mut c2 = [0.0; 6];
    for k in 0..6 {
        c1[k] = p0[k] + u[k] * third;
        c2[k] = p2[k] - v[k] * third;
    }

    // 圆角点数：与前/后被吃掉的点数相当，保持点间距不突变
    let n = (trim_prev + trim_next).max(2);
    // 端点 p0 保留在 `cut_prev` 位置，中间插入 n-2 个新点，最后追加 p2（t=1 处正好是 p2）
    buf.truncate(cut_prev + 1);
    for i in 1..n {
        let t = i as f64 / (n - 1) as f64;
        buf.push(bezier(&p0, &c1, &c2, &p2, t));
    }
    // p2 已由 t=1 写入，接缝后的剩余点直接追加
    buf.extend_from_slice(&next[next_start + trim_next + 1..]);

    // 圆角段在 raw 中的下标区间（含两端）
    let span_start = cut_prev;
    let span_end = cut_prev + n - 1;

    // 末端几何偏差：圆角中点 vs 原接缝点的 FK 距离（顶点处偏差最大）。
    // FK 失败**必须报错**，不能记 `NaN`：`max_dev_mm` 会原样写进轨迹文件，
    // 而任何"偏差是否超标"的比较对 `NaN` 都恒为 false，会静默放行一个没验证过的接缝。
    // 拼不上就是拼不上，让用户改走分段或重新规划。
    let mid = bezier(&p0, &c1, &c2, &p2, 0.5);
    let (fk_mid, fk_seam) = match (solver.solve_fk(&mid), solver.solve_fk(&seam_q)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            return Err(e).context("接缝圆角偏差计算失败（FK 出错）：拒绝写出未验证的接缝");
        }
    };
    let max_dev_mm = (fk_mid.translation.vector - fk_seam.translation.vector).norm() * 1000.0;

    println!(
        concat!(
            "[拼接] 接缝已圆角：转角 {:.1}°，半径 {:.4} rad（速度要求 {:.4} / 可用 {:.4}），",
            "吃点数 前{} 后{}，末端偏差 {:.2} mm"
        ),
        turn.to_degrees(),
        radius,
        check.r_req,
        check.r_avail,
        trim_prev,
        trim_next,
        max_dev_mm
    );

    Ok(SeamPlan {
        record: SeamRecord {
            radius_rad: radius,
            turn_rad: turn,
            trim_pts: trim_prev.max(trim_next),
            max_dev_mm,
            start_pt: span_start,
            end_pt: span_end,
            key_at: 0,
        },
        raw_span: (span_start, span_end),
    })
}
