//! 工具坐标系标定（4 点 / 6 点）与独立校验。
//!
//! 对应 `_ai_handoff/工具坐标变换方案排序建议.md` 的方案 G：
//! 标定 → 独立验证 → （必要时）补偿 → 工况覆盖。本文件只做前两步的数学与数据，
//! 交互流程在 [`super::menu`]，读状态/运动在调用方。
//!
//! # 输入从哪来
//! 现场操作员用示教器把**工具尖端**移动到标定点，程序读关节角（`q`）→ FK 得法兰位姿。
//! 因此本文件只接收 [`CalibSample`]（关节角 + 法兰位姿），不碰硬件，可单测。
//!
//! # 求解原理
//! 4 个不同姿态触碰**同一个固定点**：`p_i + R_i·t = p_w`（`t` = 工具原点在法兰系下的位置，
//! `p_w` = 固定点）。把 `t`(3) 与 `p_w`(3) 一起当未知量，每点 3 个方程，最小二乘解 6 个未知量。
//! 6 点标定在此基础上加两个方向点：
//! - 第 5 点：从第 4 点**保持姿态**沿工具 Z 轴平移 → 方向 `z_w = p5 - p4`；
//! - 第 6 点：从第 5 点**保持姿态**沿工具 X 轴平移 → 方向 `x_w = p6 - p5`；
//! 再用各自点的法兰姿态把世界方向转到法兰系，正交化后得到 `${}^{F}R_{T}$`。
//!
//! # 为什么要独立校验
//! 标定数据本身不能证明精度（会被拟合掉）。[`verify`] 接收**另外采集**的校验点，
//! 只做"工具尖端点 vs 固定点"的距离统计，不参与求解。

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use nalgebra as na;
use serde::{Deserialize, Serialize};

use super::frame::ToolFrame;

/// 标定方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibMethod {
    /// 4 点：只求 TCP 位置，工具姿态默认与法兰同向。
    FourPoint,
    /// 6 点：4 点求位置 + 第 5/6 点求工具 Z/X 轴方向。
    SixPoint,
}

impl CalibMethod {
    pub fn points_needed(self) -> usize {
        match self {
            CalibMethod::FourPoint => 4,
            CalibMethod::SixPoint => 6,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CalibMethod::FourPoint => "4 点标定",
            CalibMethod::SixPoint => "6 点标定",
        }
    }
}

/// 一个标定/校验样本：关节角（度）+ 由它 FK 出的法兰位姿（mm / 度）。
#[derive(Debug, Clone)]
pub struct CalibSample {
    pub joint_deg: [f64; 6],
    pub flange_mm_deg: [f64; 6],
}

impl CalibSample {
    /// 法兰位姿（**米**，`IsoM`）：`ToolFrame` 的内核口径。
    pub fn flange(&self) -> crate::public::geom::IsoM {
        ToolFrame::pose_from_mm_deg(self.flange_mm_deg)
    }
}

/// 标定结果。
#[derive(Debug, Clone)]
pub struct CalibOutcome {
    pub tool: ToolFrame,
    /// 标定点（工具尖端应当重合的世界坐标，mm）
    pub fixed_point_mm: [f64; 3],
    /// 4 个触碰点到固定点的均方根误差（mm）—— 拟合残差，**不是**精度
    pub rms_mm: f64,
    /// 同上，最大值
    pub max_mm: f64,
}

/// 校验报告（独立校验点，不参与求解）。
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub per_point_mm: Vec<f64>,
    pub mean_mm: f64,
    pub max_mm: f64,
}

/// 4 点/6 点求解。`samples` 的长度必须 ≥ `method.points_needed()`。
pub fn solve(
    samples: &[CalibSample],
    method: CalibMethod,
    tool_id: u8,
    tool_name: &str,
) -> anyhow::Result<CalibOutcome> {
    let need = method.points_needed();
    anyhow::ensure!(
        samples.len() >= need,
        "{} 需要 {} 个点，实际只有 {} 个",
        method.label(),
        need,
        samples.len()
    );
    // 位置求解只用前 4 个"触碰同一个点"的样本；6 点的第 5/6 个是轴向点
    let touch = &samples[..4];
    check_distinct(touch)?;
    let (t, p_w) = solve_tcp(touch)?;

    // 姿态：4 点默认与法兰同向；6 点由第 5/6 点给方向
    let rotation = match method {
        CalibMethod::FourPoint => na::UnitQuaternion::identity(),
        CalibMethod::SixPoint => solve_orientation(&samples[3], &samples[4], &samples[5])?,
    };

    let iso = na::Isometry3::from_parts(na::Translation3::from(t), rotation);
    let tool = ToolFrame::from_isometry(tool_id, tool_name, crate::public::geom::IsoM(iso));

    // 拟合残差（只在触碰点上算，且用的是"同时解出的 p_w"）
    let mut sq = 0.0_f64;
    let mut max = 0.0_f64;
    for s in touch {
        let d = (tcp_point(s, &tool) - p_w).norm() * 1000.0;
        sq += d * d;
        max = max.max(d);
    }
    let rms = (sq / touch.len() as f64).sqrt();

    Ok(CalibOutcome {
        tool,
        fixed_point_mm: [p_w.x * 1000.0, p_w.y * 1000.0, p_w.z * 1000.0],
        rms_mm: rms,
        max_mm: max,
    })
}

/// 独立校验：用另一批"工具尖端触碰固定点"的样本，统计偏差。
pub fn verify(samples: &[CalibSample], tool: &ToolFrame, fixed_point_mm: [f64; 3]) -> VerifyReport {
    let fixed = na::Vector3::new(
        fixed_point_mm[0] / 1000.0,
        fixed_point_mm[1] / 1000.0,
        fixed_point_mm[2] / 1000.0,
    );
    let per_point_mm: Vec<f64> = samples
        .iter()
        .map(|s| (tcp_point(s, tool) - fixed).norm() * 1000.0)
        .collect();
    let n = per_point_mm.len().max(1) as f64;
    let mean = per_point_mm.iter().sum::<f64>() / n;
    let max = per_point_mm.iter().fold(0.0_f64, |a, b| a.max(*b));
    VerifyReport {
        per_point_mm,
        mean_mm: mean,
        max_mm: max,
    }
}

// ==========================================================================
// 内部实现
// ==========================================================================

/// 工具尖端点的世界坐标（米）。
fn tcp_point(sample: &CalibSample, tool: &ToolFrame) -> na::Vector3<f64> {
    tool.to_tool(&sample.flange()).translation()
}

/// 最小二乘解 `t` 与固定点 `p_w`：`[R_i, -I] · [t; p_w] = -p_i`。
fn solve_tcp(touch: &[CalibSample]) -> anyhow::Result<(na::Vector3<f64>, na::Vector3<f64>)> {
    let n = touch.len();
    let mut a = na::DMatrix::zeros(3 * n, 6);
    let mut b = na::DVector::zeros(3 * n);
    for (i, s) in touch.iter().enumerate() {
        let pose = s.flange();
        let r = pose.rotation().to_rotation_matrix();
        for row in 0..3 {
            for col in 0..3 {
                a[(3 * i + row, col)] = r[(row, col)];
            }
            a[(3 * i + row, 3 + row)] = -1.0;
            b[3 * i + row] = -pose.translation()[row];
        }
    }
    // 4 点 → 12×6 超定；用 SVD 求解（秩亏时返回可用的最小范数解）
    let svd = a.svd(true, true);
    let x = svd.solve(&b, 1e-9).map_err(|e| {
        anyhow::anyhow!("标定方程求解失败（{}）：请检查 4 个点的姿态是否差别太小", e)
    })?;
    if x.len() != 6 || !x.iter().all(|v| v.is_finite()) {
        anyhow::bail!("标定方程解出非法值（{} 个分量），请重新采集标定点", x.len());
    }
    let t = na::Vector3::new(x[0], x[1], x[2]);
    let p_w = na::Vector3::new(x[3], x[4], x[5]);
    // 合理性：工具长度不应超过 3m
    let len = t.norm();
    anyhow::ensure!(
        len < 3.0,
        "解出的工具长度 {:.1} mm 不合理（> 3 m）：多半是标定点姿态变化太小或触碰点不重合",
        len * 1000.0
    );
    Ok((t, p_w))
}

/// 6 点用：第 5 点沿工具 Z 平移、第 6 点沿工具 X 平移，反解工具姿态。
fn solve_orientation(
    p4: &CalibSample,
    p5: &CalibSample,
    p6: &CalibSample,
) -> anyhow::Result<na::UnitQuaternion<f64>> {
    let f4 = p4.flange();
    let f5 = p5.flange();
    let f6 = p6.flange();
    let d5 = f5.translation() - f4.translation();
    let d6 = f6.translation() - f5.translation();
    anyhow::ensure!(
        d5.norm() > 0.01,
        "第 5 点与第 4 点相距 {:.1} mm（< 10mm）：无法确定工具 Z 轴方向",
        d5.norm() * 1000.0
    );
    anyhow::ensure!(
        d6.norm() > 0.01,
        "第 6 点与第 5 点相距 {:.1} mm（< 10mm）：无法确定工具 X 轴方向",
        d6.norm() * 1000.0
    );
    // 世界系方向 → 各自点的法兰系方向
    let z_local = f4.rotation().inverse() * d5.normalize();
    let x_local = f5.rotation().inverse() * d6.normalize();

    // 正交化：x 为准，z 去掉 x 分量；y = z × x（右手系）
    let x = x_local.normalize();
    let z_raw = z_local - x * z_local.dot(&x);
    anyhow::ensure!(
        z_raw.norm() > 0.05,
        "第 6 点给出的方向与工具 Z 轴几乎平行（夹角 {:.1}°）：请确认第 6 点是沿**工具 X 轴**移动",
        (z_local.dot(&x)).clamp(-1.0, 1.0).acos().to_degrees()
    );
    let z = z_raw.normalize();
    let y = z.cross(&x);
    let rot = na::Matrix3::from_columns(&[x, y, z]);
    Ok(na::UnitQuaternion::from_rotation_matrix(
        &na::Rotation3::from_matrix(&rot),
    ))
}

/// 4 个触碰点的姿态必须明显不同，否则方程退化。
fn check_distinct(touch: &[CalibSample]) -> anyhow::Result<()> {
    let mut min_angle = f64::INFINITY;
    for i in 0..touch.len() {
        for j in (i + 1)..touch.len() {
            let a = touch[i].flange().rotation();
            let b = touch[j].flange().rotation();
            min_angle = min_angle.min(a.angle_to(&b).to_degrees());
        }
    }
    anyhow::ensure!(
        min_angle >= 10.0,
        "4 个标定点的姿态差别太小（最近两点只差 {:.1}°）：请至少让工具倾角变化 10° 以上再采集",
        min_angle
    );
    Ok(())
}

// ==========================================================================
// 标定结果的持久化
// ==========================================================================

/// 一个工具标定记录（落盘用）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationRecord {
    pub id: u8,
    pub name: String,
    /// `${}^{F}T_{T}$` 的 `[x, y, z(mm), rx, ry, rz(deg)]`
    pub offset_mm_deg: [f64; 6],
    pub fixed_point_mm: [f64; 3],
    pub rms_mm: f64,
    pub max_mm: f64,
    /// Unix 秒（不引 chrono 依赖）
    pub calibrated_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CalibrationFile {
    #[serde(default)]
    pub tools: Vec<CalibrationRecord>,
}

impl CalibrationRecord {
    pub fn from_outcome(outcome: &CalibOutcome) -> Self {
        Self {
            id: outcome.tool.id,
            name: outcome.tool.name.clone(),
            offset_mm_deg: outcome.tool.offset_mm_deg(),
            fixed_point_mm: outcome.fixed_point_mm,
            rms_mm: outcome.rms_mm,
            max_mm: outcome.max_mm,
            calibrated_at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        }
    }
}

/// 标定结果文件路径：`paths.tool_calib_json`；配置为空时用当前目录的 `tool_calibration.json`。
pub fn calibration_path() -> PathBuf {
    let configured = crate::config::config().paths.tool_calib_json.clone();
    if configured.trim().is_empty() {
        PathBuf::from("tool_calibration.json")
    } else {
        PathBuf::from(configured)
    }
}

/// 读标定文件；文件不存在或格式坏掉都返回空表（不阻断主流程）。
pub fn load_file(path: &Path) -> CalibrationFile {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).unwrap_or_else(|e| {
            eprintln!("[工具标定] 警告：{} 解析失败（{}），按空表处理", path.display(), e);
            CalibrationFile::default()
        }),
        Err(_) => CalibrationFile::default(),
    }
}

/// 读当前工具编号对应的标定结果；没有则 `None`（回落到内置标称参数）。
pub fn calibrated_tool(id: u8) -> Option<ToolFrame> {
    let file = load_file(&calibration_path());
    file.tools
        .iter()
        .find(|r| r.id == id)
        .map(|r| ToolFrame::from_mm_deg(r.id, r.name.clone(), r.offset_mm_deg))
}

/// 写入/覆盖一个工具的标定记录（同 id 覆盖，其余保留）。
pub fn save_record(record: &CalibrationRecord) -> anyhow::Result<PathBuf> {
    let path = calibration_path();
    let mut file = load_file(&path);
    file.tools.retain(|r| r.id != record.id);
    file.tools.push(record.clone());
    file.tools.sort_by_key(|r| r.id);
    let text = serde_json::to_string_pretty(&file).context("序列化标定结果失败")?;
    std::fs::write(&path, text).with_context(|| format!("写入 {} 失败", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一个"工具尖端始终停在 p_w 上"的样本集合（法兰位姿由工具变换反推）。
    fn synth_tool_samples(
        tool_offset: [f64; 6],
        rotations: &[na::UnitQuaternion<f64>],
    ) -> Vec<CalibSample> {
        let tool = ToolFrame::from_mm_deg(9, "合成工具", tool_offset);
        let fixed = na::Vector3::new(0.5, 0.1, 0.3);
        rotations
            .iter()
            .map(|r| {
                let tool_iso = na::Isometry3::from_parts(na::Translation3::from(fixed), *r);
                let flange = tool.to_flange(&crate::public::geom::IsoM(tool_iso));
                CalibSample {
                    joint_deg: [0.0; 6],
                    flange_mm_deg: ToolFrame::pose_to_mm_deg(&flange),
                }
            })
            .collect()
    }

    fn rot(rx: f64, ry: f64, rz: f64) -> na::UnitQuaternion<f64> {
        na::UnitQuaternion::from_euler_angles(rx, ry, rz)
    }

    #[test]
    fn four_point_recovers_z_offset() {
        // 工具沿法兰 Z 偏移 200mm、姿态与法兰同向
        let offset = [0.0, 0.0, 200.0, 0.0, 0.0, 0.0];
        let rots = vec![
            rot(0.0, 0.0, 0.0),
            rot(0.3, 0.0, 0.0),
            rot(0.0, 0.3, 0.0),
            rot(0.2, 0.1, 0.3),
        ];
        let samples = synth_tool_samples(offset, &rots);
        let outcome = solve(&samples, CalibMethod::FourPoint, 9, "合成工具").unwrap();
        let got = outcome.tool.offset_mm_deg();
        assert!((got[0]).abs() < 1e-6 && (got[1]).abs() < 1e-6);
        assert!((got[2] - 200.0).abs() < 1e-6, "z = {}", got[2]);
        assert!(outcome.rms_mm < 1e-6);
    }

    #[test]
    fn verify_reports_zero_for_exact_model() {
        let offset = [0.0, 0.0, 200.0, 0.0, 0.0, 0.0];
        let tool = ToolFrame::from_mm_deg(9, "合成工具", offset);
        let fixed = [500.0, 100.0, 300.0];
        let rots = vec![
            rot(0.0, 0.0, 0.0),
            rot(0.4, 0.0, 0.0),
            rot(0.0, 0.4, 0.0),
        ];
        let samples = synth_tool_samples(offset, &rots);
        let report = verify(&samples, &tool, fixed);
        assert!(report.max_mm < 1e-6);
    }

    #[test]
    fn six_point_recovers_rotation_about_z() {
        // 工具相对法兰绕 Z 转 90°，同时沿 Z 偏移 100mm
        let offset = [0.0, 0.0, 100.0, 0.0, 0.0, 90.0];
        let tool = ToolFrame::from_mm_deg(9, "合成工具", offset);
        let fixed = na::Vector3::new(0.4, 0.2, 0.5);

        // 前 4 点：不同姿态触碰固定点
        let qs = [rot(0.0, 0.0, 0.0), rot(0.3, 0.0, 0.0), rot(0.0, 0.3, 0.0), rot(0.2, 0.1, 0.2)];
        let mut samples: Vec<CalibSample> = qs
            .iter()
            .map(|r| {
                let flange = tool.to_flange(&crate::public::geom::IsoM(
                    na::Isometry3::from_parts(na::Translation3::from(fixed), *r),
                ));
                CalibSample {
                    joint_deg: [0.0; 6],
                    flange_mm_deg: ToolFrame::pose_to_mm_deg(&flange),
                }
            })
            .collect();

        // 第 5 点：从第 4 点保持姿态，沿工具 Z（世界方向 = 工具世界姿态的 Z 列）平移
        let last = samples[3].flange();
        // 注意：`last` 是**法兰**位姿，工具世界姿态 = 法兰姿态 ∘ F T T
        let tool_world_rot =
            *(last.rotation() * tool.transform().rotation()).to_rotation_matrix().matrix();
        let z_axis = na::Vector3::new(tool_world_rot[(0, 2)], tool_world_rot[(1, 2)], tool_world_rot[(2, 2)]);
        let f5 = na::Isometry3::from_parts(
            na::Translation3::from(last.translation() + z_axis * 0.08),
            last.rotation(),
        );
        samples.push(CalibSample {
            joint_deg: [0.0; 6],
            flange_mm_deg: ToolFrame::pose_to_mm_deg(&crate::public::geom::IsoM(f5)),
        });

        // 第 6 点：从第 5 点保持姿态，沿工具 X 轴平移
        let x_axis = na::Vector3::new(tool_world_rot[(0, 0)], tool_world_rot[(1, 0)], tool_world_rot[(2, 0)]);
        let f6 = na::Isometry3::from_parts(
            na::Translation3::from(f5.translation.vector + x_axis * 0.06),
            f5.rotation,
        );
        samples.push(CalibSample {
            joint_deg: [0.0; 6],
            flange_mm_deg: ToolFrame::pose_to_mm_deg(&crate::public::geom::IsoM(f6)),
        });

        let outcome = solve(&samples, CalibMethod::SixPoint, 9, "合成工具").unwrap();
        let got = outcome.tool.offset_mm_deg();
        assert!((got[2] - 100.0).abs() < 1e-6, "z = {}", got[2]);
        // 绕 Z 转 90°：欧拉角可能给出 (0,0,90) 或等价表示，用旋转矩阵比较
        let expect = ToolFrame::pose_from_mm_deg(offset).rotation();
        let actual = outcome.tool.transform().rotation();
        assert!(
            (expect.angle_to(&actual)).abs() < 1e-6,
            "angle diff = {}",
            expect.angle_to(&actual)
        );
    }
}
