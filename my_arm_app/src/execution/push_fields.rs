//! 10000 端口推送字段的临时裁剪 / 恢复。
//!
//! 安全约束：裁剪配置**必须成对使用**并在任何退出路径（成功、失败、panic unwind）恢复，
//! 不要在实机上永久保留。这是实机运行的前置条件，不是性能优化。

use std::sync::{Arc, Mutex};

use libjaka::JakaA5;
use libjaka::types::SetOptionalInfoConfigData;

use super::robot_io::LockExt;

/// 临时开关 10000 端口的推送字段。
/// 控制器 8ms 一包推整包 8764B（≈1.1MB/s），而本项目只用其中 15 个字段；
/// 关掉其余 37 个后单包约 759B（≈31KB/s）。
/// **必须成对使用**：轨迹执行 / 记录线程开始前 `set_push_fields(&robot, false)`，
/// 结束后（成功、失败、中途退出都要）`set_push_fields(&robot, true)` 恢复。
/// 不要在实机上永久保留裁剪配置。
pub fn set_push_fields(robot: &Arc<Mutex<JakaA5>>, enabled: bool) {
    const ATTR_KEYS: &[&str] = &[
        "joint_position",
        "position",
        "din",
        "dout",
        "ain",
        "aout",
        "tio_key",
        "tio_din",
        "tio_dout",
        "tio_ain",
        "relay_io",
        "mb_slave_din",
        "mb_slave_dout",
        "mb_slave_ain",
        "mb_slave_aout",
        "pn_dev_din",
        "pn_dev_dout",
        "pn_dev_ain",
        "pn_dev_aout",
        "eip_adpt_din",
        "eip_adpt_dout",
        "eip_adpt_ain",
        "eip_adpt_aout",
        "homed",
        "current_user_id",
        "on_soft_limit",
        "drag_near_limit",
        "funcdi",
        "curr_tcp_trans_vel",
        "point_key",
        "motion_line",
        "err_add_line",
    ];
    const STAT_KEYS: &[&str] = &["drag_status", "extio", "monitor_data", "torqsensor"];

    let value = u8::from(enabled);
    let mut failed = 0usize;
    {
        let mut r = robot.lock_ok();
        for (section, keys) in [
            ("ATTROPTIONALDATA", ATTR_KEYS),
            ("STATOPTIONALDATA", STAT_KEYS),
        ] {
            for key in keys {
                let data = SetOptionalInfoConfigData {
                    section: section.to_string(),
                    key: (*key).to_string(),
                    value,
                };
                if r.robot_impl._set_optional_info_config(data).is_err() {
                    failed += 1;
                }
            }
        }
    }
    if failed > 0 {
        eprintln!(
            "[推送字段] {} 个字段设置失败（老固件可能不支持 setOptionalInfoConfig）",
            failed
        );
    } else {
        println!(
            "[推送字段] 已{} 10000 端口的 {} 个无用字段",
            if enabled { "恢复" } else { "临时关闭" },
            ATTR_KEYS.len() + STAT_KEYS.len()
        );
    }
}

/// 推送字段裁剪的 RAII 守卫。
///
/// 靠手工成对调用 `set_push_fields(false/true)` 会漏恢复：`6 实机执行` 正常跑完或中途 Ctrl+C
/// 直接回菜单、以及闭包内 panic，这两条路径都不经过收尾代码，实机会残留"只推 15 个字段"的配置
/// （直到下次启动）。用守卫后作用域结束（含 panic unwind）自动恢复。
pub struct PushFieldGuard {
    robot: Arc<Mutex<JakaA5>>,
    armed: bool,
}

impl PushFieldGuard {
    /// 立即裁剪推送字段，并登记"离开作用域时恢复"。
    pub fn new(robot: &Arc<Mutex<JakaA5>>) -> Self {
        set_push_fields(robot, false);
        Self {
            robot: robot.clone(),
            armed: true,
        }
    }

    /// 显式恢复（可提前调用；重复调用无副作用）。
    pub fn restore(&mut self) {
        if self.armed {
            set_push_fields(&self.robot, true);
            self.armed = false;
        }
    }
}

impl Drop for PushFieldGuard {
    fn drop(&mut self) {
        self.restore();
    }
}
