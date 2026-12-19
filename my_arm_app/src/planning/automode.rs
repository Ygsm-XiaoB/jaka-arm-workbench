//! 按轨迹特征推荐执行方案（写入段级 `automode` 字段）。
//!
//! 判定在**内存数据**上做，不回读文件：schema 3 的 keys/points 在 `segments[i]` 里，
//! 回读定位复杂且容错差；生成端在写出前本来就持有全部数据，直接算特征更可靠
//! （[`attach_automode`] 接收内存数组）。规则本身见 [`choose_scheme`]。
//!
//! 输出约定：`Some(1..=3)` → 段级 `automode`；`None` → 写 `"none"`（特征不足以判定，不猜）。

use super::limits::calculate_step_budget;
use crate::config::SERVO_DT;

/// 方案 2 每下发一个关键点要付一次
/// `_get_motion_state`（8ms 节流）+ `move_to_with_tol` 的往返，实测 10~15ms。
/// 关键点时距低于该量级时，控制器队列必然见底、每个点都要减速归零 → 顿挫。
const SHORT_SEGMENT_KEY_DT_S: f64 = 0.030;
/// 末端段长中位数低于 3mm 时，动态 tol 只剩 0.5Δd（≤1.5mm），
/// 圆弧过渡吃不掉一个下发往返，同样会退化成点动。
const SHORT_SEGMENT_CART_MM: f64 = 3.0;

/// 轨迹特征（单位见字段注释）。
#[derive(Debug, Default, Clone)]
pub struct AutoProfile {
    pub n_keys: usize,
    pub n_points: usize,
    pub has_poses: bool,
    pub dt: f64,
    pub total_joint_len: f64, // 逐段 6 维欧氏距离之和（rad）
    pub max_key_step: f64,    // 相邻关键点的最大单轴差（rad）
    pub max_point_step: f64,  // 相邻伺服点的最大单轴差（rad）
    pub max_cart_step: f64,   // 相邻关键点的末端位移（mm）
    pub max_rot_step: f64,    // 相邻关键点的姿态分量最大变化（deg）
    pub max_turn_angle: f64,  // 相邻关键点的方向向量夹角（rad）
    /// 相邻关键点末端位移的**中位数**（mm）。
    /// 方案 2 的 `dynamic_tol = min(Δd×0.5, 邻段×0.4)`：Δd 中位数 < 3mm 时 tol 只剩 1~1.5mm，
    /// 圆弧过渡来不及生效，逐点下发就退化成"点动"。
    pub median_cart_step: f64,
    /// 关键点平均时距（s）= `(n_points-1)×dt / (n_keys-1)`。
    /// 它与"一次 `get_motion_state` + `move_to_with_tol` 往返（实测 10~15ms）"之比，
    /// 决定方案 2 的控制器队列会不会见底（见 `choose_scheme` 的短段规则）。
    pub key_dt: f64,
}

impl AutoProfile {
    /// 与方案 2 内部的 tol 规则同阈值：转角 > 0.5rad 或姿态变化 > 5° 时方案 2 会退化成硬转
    pub fn smooth(&self) -> bool {
        self.max_turn_angle < 0.5 && self.max_rot_step < 5.0
    }
}

/// 从内存数据算特征并给出推荐方案号（不写文件）。
///
/// - `keys`：RDP 关键点关节角（rad）；
/// - `key_poses`：与 `keys` 一一对应的位姿 `[X,Y,Z, RX,RY,RZ]`（mm/deg）；
/// - `points`：伺服流关节角（rad）；
/// - `dt`：伺服周期（s）；`scale`：全局速度比例；
/// - `modes`：该段的生成方式链（`joint` / `free_pose`，拼接后长度 > 1）；
/// - `merged`：该段是否由拼接产生（等价于文件里 `seams` 非空）。
///   **只有 `modes == ["joint"]` 且 `!merged` 才直接返回方案 1**，其余一律走特征判定。
pub fn attach_automode(
    keys: &[[f64; 6]],
    key_poses: &[[f64; 6]],
    points: &[[f64; 6]],
    dt: f64,
    scale: f64,
    // 该段的**生成方式链**（`joint` / `free_pose`；拼接后长度 > 1）
    modes: &[String],
    // 该段是否由拼接产生（等价于文件里 `seams` 非空）
    merged: bool,
) -> anyhow::Result<Option<u8>> {
    // **纯 joint 段（未拼接）**固定方案 1，不做其他判断。
    //
    // joint 段是"关节空间直接给 6 个增量"的 PTP 语义，方案 1（只发段末点）正好对应；
    // 方案 2 / 3 都是逐点/伺服下发，对 PTP 段没有额外收益，反而会被 keys 稀疏度、转角等特征绕去方案 2。
    // 实机见过这种情况：joint 段 21 个 keys、79ms 一点、单点 Δq 3.9°，被推荐成方案 2，
    // 逐点喂出去就是"大步点动"。
    // 三条同时成立才短路：**链上只有一个元素**、该元素是 `joint`、且**未拼接**（`!merged`，
    // 等价于文件里 `seams` 为空）。拼接段（如 `["joint","free_pose"]`）不能只按首元素判——
    // 后面那段 `free_pose` 的形状得按它自己的特征走，一律短路成方案 1 会把整段伺服形状丢掉。
    if !merged && modes.len() == 1 && modes[0].trim() == "joint" {
        println!("[轨迹特征] 纯 joint 段（未拼接）→ 直接推荐方案 1（不参与特征判定）");
        return Ok(Some(1));
    }
    let mut profile = AutoProfile {
        n_keys: keys.len(),
        n_points: points.len(),
        has_poses: !keys.is_empty() && key_poses.len() == keys.len(),
        dt,
        ..Default::default()
    };
    // 关键点平均时距：伺服点按 dt 等间隔，段时长 ≈ (n_points-1)×dt
    if profile.n_keys > 1 && profile.n_points > 1 && dt > 0.0 {
        profile.key_dt = ((profile.n_points - 1) as f64 * dt) / (profile.n_keys - 1) as f64;
    }
    for pair in keys.windows(2) {
        let mut sq = 0.0_f64;
        for k in 0..6 {
            let d = (pair[1][k] - pair[0][k]).abs();
            sq += d * d;
            profile.max_key_step = profile.max_key_step.max(d);
        }
        profile.total_joint_len += sq.sqrt();
    }
    for pair in points.windows(2) {
        for k in 0..6 {
            profile.max_point_step = profile
                .max_point_step
                .max((pair[1][k] - pair[0][k]).abs());
        }
    }
    if profile.has_poses {
        // 顺带收集段长中位数：方案 2 的 tol 是按"这一段有多长"算的，
        // 用中位数（而不是最大值）才代表绝大多数点的过渡半径。
        let mut cart_steps: Vec<f64> = Vec::with_capacity(key_poses.len().saturating_sub(1));
        for pair in key_poses.windows(2) {
            let d = [
                pair[1][0] - pair[0][0],
                pair[1][1] - pair[0][1],
                pair[1][2] - pair[0][2],
            ];
            let len_mm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            profile.max_cart_step = profile.max_cart_step.max(len_mm);
            cart_steps.push(len_mm);
            for k in 3..6 {
                profile.max_rot_step = profile.max_rot_step.max((pair[1][k] - pair[0][k]).abs());
            }
        }
        if !cart_steps.is_empty() {
            cart_steps.sort_by(f64::total_cmp);
            profile.median_cart_step = cart_steps[cart_steps.len() / 2];
        }
        // 先对关键点位置做 3 点中值滤波，再统计方向夹角。
        // 抽稀后关键点间距可小到 0.2~0.3mm，单个点的位姿数值噪声（±0.2mm）会把
        // "相邻位移方向夹角"抬到 120°，纯直线也被判成"大转角"，automode 长期为 none。
        let n = key_poses.len();
        let mut pos: Vec<[f64; 3]> = Vec::with_capacity(n);
        for i in 0..n {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(n.saturating_sub(1));
            let mut c = [0.0_f64; 3];
            for k in 0..3 {
                let mut vals: Vec<f64> = (lo..=hi).map(|j| key_poses[j][k]).collect();
                vals.sort_by(f64::total_cmp);
                c[k] = vals[vals.len() / 2];
            }
            pos.push(c);
        }
        // 位移过短的相邻对不参与方向统计：0.1~0.3mm 的基线上，
        // 0.1mm 的 IK 数值噪声就足以把夹角抬到 80~90°，那不是真实的转折。
        let mut lens: Vec<f64> = pos
            .windows(2)
            .map(|pair| {
                let d = [pair[1][0] - pair[0][0], pair[1][1] - pair[0][1], pair[1][2] - pair[0][2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .collect();
        lens.sort_by(f64::total_cmp);
        let med_len = lens.get(lens.len() / 2).copied().unwrap_or(0.0);
        let min_len = (med_len * 0.5).max(0.5);
        // 方向用"跨一个点"的基线（w[2]-w[0]、w[3]-w[1]）：基线翻倍后，
        // 0.1~0.2mm 的位姿噪声对夹角的影响降到 1/4，短段不再被虚高的转角判成"不平滑"。
        for w in pos.windows(4) {
            let vin = [w[2][0] - w[0][0], w[2][1] - w[0][1], w[2][2] - w[0][2]];
            let vout = [w[3][0] - w[1][0], w[3][1] - w[1][1], w[3][2] - w[1][2]];
            let nin = (vin[0] * vin[0] + vin[1] * vin[1] + vin[2] * vin[2]).sqrt();
            let nout = (vout[0] * vout[0] + vout[1] * vout[1] + vout[2] * vout[2]).sqrt();
            if nin > min_len && nout > min_len {
                let dot = vin[0] * vout[0] + vin[1] * vout[1] + vin[2] * vout[2];
                let cos = (dot / (nin * nout)).clamp(-1.0, 1.0);
                profile.max_turn_angle = profile.max_turn_angle.max(cos.acos());
            }
        }
    }
    println!(
        "[轨迹特征] keys={} points={} 总关节弧长={:.3}rad key单步={:.4}rad point单步={:.4}rad \
         末端位移={:.1}mm 段长中位={:.2}mm 姿态变化={:.2}° 最大转角={:.2}rad key时距={:.1}ms 有pose={} dt={:.4}s",
        profile.n_keys,
        profile.n_points,
        profile.total_joint_len,
        profile.max_key_step,
        profile.max_point_step,
        profile.max_cart_step,
        profile.median_cart_step,
        profile.max_rot_step,
        profile.max_turn_angle,
        profile.key_dt * 1000.0,
        profile.has_poses,
        profile.dt
    );
    let step_budget = calculate_step_budget(scale, dt)?;
    Ok(choose_scheme(&profile, step_budget))
}

/// 选择规则。返回 `None` 表示"特征不足以判定"，写入 `automode: "none"`。
///
/// 判定顺序（命中即返回，后面的规则不再看）：
/// 1. **方案 3（伺服）**：伺服流密集（> 500 点且点数 > 3× 关键点）+ dt 与服务周期一致
///    + 伺服点单步在逐帧预算内；
/// 2. 关键点 ≤ 2：只关心终点 → **方案 1**；
/// 3. 短段 / 密关键点：**禁止推荐方案 2**（见下），能走伺服就给 3，否则 `None`；
/// 4. 关键点 3~300、平滑、带位姿 → **方案 2**（笛卡尔过渡）；
/// 5. 带位姿但平滑度一般 → 仍是方案 2（tol 会自适应收缩）；
/// 6. 都不命中 → `None`，不猜。
///
/// **为什么短段规则必须排在方案 2 之前**：方案 2 是"一个关键点一条 `move_to_with_tol`"，
/// 每点还要先发一次 `_get_motion_state` 判队列（8ms 节流），一个点至少 10~15ms。
/// 若 key 时距与这个开销同量级，控制器队列必然见底 → 每个点都要加/减速归零 → 顿挫；
/// 段长又短到 tol 被压成 1mm 量级，圆弧过渡也救不回来。
pub(crate) fn choose_scheme(profile: &AutoProfile, step_budget: f64) -> Option<u8> {
    if profile.n_keys == 0 || profile.n_points == 0 {
        return None;
    }
    // 1. 方案 3：伺服流密集 + dt 与服务周期一致 + 伺服点单步在逐帧预算内
    if profile.n_points > 500
        && (profile.dt - SERVO_DT).abs() < 1e-9
        && profile.max_point_step <= step_budget * 1.05
        && profile.n_points > profile.n_keys * 3
    {
        return Some(3);
    }
    // 2. 关键点 ≤ 2：只关心终点
    if profile.n_keys <= 2 {
        return Some(1);
    }
    // 3. 短段 / 密关键点：**禁止推荐方案 2**
    //
    // 实机对比：key 时距 17.4ms / 段长 3.9mm 与 14.7ms / 1.16mm 的两段顿挫明显，
    // 51.5ms / 11.0mm 的一段顺畅。判据取 30ms 与 3mm 两条。
    // 降级目标只有方案 3（8ms 伺服流，没有"逐点等队列"这回事）；没有可用伺服流就
    // 返回 `None`——**不猜方案 1**（PTP 只到段末点，会把 free_pose 段的形状整段丢掉）。
    if profile.has_poses
        && profile.n_keys > 2
        && (profile.key_dt < SHORT_SEGMENT_KEY_DT_S
            || profile.median_cart_step < SHORT_SEGMENT_CART_MM)
    {
        // 方案 3 的技术门槛只有两条：dt 与服务周期一致（否则回放速度会被缩放）、
        // 伺服点单步在逐帧预算内。这里不设 n_points 下限——1.7s 的短段用 8ms 流一样能跑，
        // 只要伺服流规模不小于关键点数（说明 points 确实是这一段的全程采样）。
        if (profile.dt - SERVO_DT).abs() < 1e-9
            && profile.max_point_step <= step_budget * 1.05
            && profile.n_points >= profile.n_keys
        {
            return Some(3);
        }
        return None;
    }
    // 4. 关键点较多、平滑、带位姿：笛卡尔过渡
    if (3..=300).contains(&profile.n_keys) && profile.has_poses && profile.smooth() {
        return Some(2);
    }
    // 5. 带位姿但平滑度一般：仍可用笛卡尔过渡（tol 会自适应收缩）
    if profile.n_keys <= 200
        && profile.has_poses
        && profile.max_turn_angle < 0.9
        && profile.max_rot_step < 10.0
    {
        return Some(2);
    }
    // 6. 未命中任何专用规则：不猜
    None
}
