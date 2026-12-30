# 附录 Y · 配置参数清单及说明

> **这是什么**：`config.json` / `src/config.rs` 的全部参数，按段列出——默认值、作用、改动的影响与代价。
> 主文档 §10 只留"改动前必看的十二条"与"改了也没用的参数"；逐参数细节都在这份附录里。
> 参数对应的代码结构与校验规则见主文档 §4.2 与 `config.rs::validate()`；逐轮改动过程见 `附录Z`。

> **约定**：
> - "默认" = `AppConfig::default()` 的值。`config.json` 必须与默认值逐字段一致（单测 `defaults_match_config_json` 守护），
> 所以"默认"也就是"现场当前值"，除非某行另有说明。
> - 标"见 config"的是多键组合或值较长，直接读 `config.json`。
> - 单位：长度 mm、角度 °（配置里角度一般用弧度，行内会标）、时间 ms 或 s（行内标）。
> - **运行期没有环境变量**；只有 `MY_ARM_APP_CONFIG` 用环境变量指配置路径。

> **与主文档的编号对照**：主文档旧 §10.1~§10.7 = 本文 Y.1~Y.7。

## 目录

| 节 | 段 | 管什么 |
| --- | --- | --- |
| Y.1 | 环境变量 | 运行期 1 个、构建期 4 个 |
| Y.2 | `planning` | 采样点数、抽稀、平滑、拼接接缝 |
| Y.3 | `execution` | 速度基准、三种方案的窗口/容差、伺服的滞后与滤波 |
| Y.4 | `analysis` | 出图编码、字体、重采样与平滑窗口 |
| Y.5 | `tool` | 当前工具编号与标定文件 |
| Y.6 | `vision` | 标定、检测、建面、建点、复位、跟随、录制 |
| Y.7 | `paths` | 各 JSON 与目录的落点 |
| Y.8 | `simulink` | 仿真窗口与步数上限 |
| Y.9 | `ui` | 过程快照开关 |

---

## Y.1 环境变量
**运行期（生产程序读取）**

| 变量 | 作用 | 默认 |
|---|---|---|
| `MY_ARM_APP_CONFIG` | 覆盖 `config.json` 路径（排障 / 用临时副本跑） | 未设 → 当前目录 → crate 根 |

**构建期（`cargo build` 时读，不属运行选项，必须保留）**

| 变量 | 作用 |
| --- | --- |
| `BULLET_SKIP_ASSET_EXPORT` | `=1` 跳过向用户目录导出 Bullet 资源（不设会写 `LOCALAPPDATA`） |
| `ROPLAT_SKIP_ASSET_EXPORT` | `=1` 跳过 `libjaka`/`robot_behavior` 的 `assets/` 导出 |
| `ORBBEC_SDK_DIR` | 覆盖 Orbbec SDK 根目录（未设 → 工作区 `third_party/` → `D:\OrbbecSDK 2.10.6`） |
| `CARGO_MANIFEST_DIR` / `OUT_DIR` | cargo 自动注入 |

> **起构建要联网**：`imageproc 0.26`（圆孔检测）需下载；fetch 过一次后增量编可离线。

## Y.2 规划参数（`planning`）
| 参数 | 默认 | 作用 | 影响 / 建议 |
| --- | --- | --- | --- |
| `free_pose_samples` | 200 | free_pose 的位姿采样点数（**原 `--samples`**） | 太小拐角失真、太大文件变胖；已进配置 |
| `start_source` | `current_state` | 手工规划的起点来源（原 `--from-default` / `--from-zero`） | `current_state` / `default_joint` / `zero` |
| `servo_dt` | 0.008 | 伺服流步长 | **必须 = 1/125**；改动后必须重新规划，否则方案 3 速度被缩放 |
| `rdp_cartesian_eps_mm` | 1.0 | 抽稀的末端弦高 | 越大点越少、几何偏差越大；1mm 是"设计曲线 vs 下发折线"的上界 |
| `rdp_safe_max_delta` | 0.05 | 抽稀后相邻关键点最大关节差 | 太小会导致抽稀回退全量（点数多 → 方案 2/3 慢） |
| `filter_window_size` | 5 | 最终伺服流平滑窗口 | 越大越平滑、越削角；在重采样**之后**做 |
| `rdp_min_key_points` | 6 | RDP 抽稀的最少关键点数 | 抽稀结果少于它时继续收紧弦高，仍不足则从全量点等距取这么多点；防止 15mm 级短段被抽成 2 点（转角/automode 失真） |
| `seam_turn_max_rad` | 0.9 | 拼接接缝的转角硬上限 | 超过直接判"拼接失败"（≈51.6°）；防高速急转 |
| `seam_radius_min_rad` | 0.02 | 拼接圆角半径下限（关节空间弧长） | 太小等于不磨角；短段拼接时通常是这个值生效 |
| `seam_centripetal_factor` | 0.5 | 向心加速度安全系数 `R=v_avg²/(a·k)` | 越小越保守、圆角越大越容易拼不上 |
| `seam_max_trim_ratio` | 0.5 | 圆角单侧最多吃掉段长的比例 | 太小会让 15mm 级短段拼不上；太大则接缝吃掉半个段 |

## Y.3 执行参数（`execution`）
| 参数 | 默认 | 作用 | 影响 / 建议 |
| --- | --- | --- | --- |
| `debug_frames` | false | 驱动层逐帧日志（`[frame ...]` / `[req ]`，**原 `JAKA_DEBUG_FRAMES`**） | 只在查回执错位时开；开时终端刷屏很凶 |
| `jaka_ip` | 现场 | 控制器 IP | 改了要重启程序（不热重载连接） |
| `global_scale` | 0.1 | 全局速度倍率 | **规划与执行必须同值**；影响所有方案的速度与超速风险 |
| `cartesian_speed_mm_s` / `cartesian_acc_mm_s2` | **1750 / 4000**（硬件上限 3.5 m/s、8.0 m/s² 的一半） | 笛卡尔速度/加速度**基准** | 实际下发 = 基准 × `global_scale`（`exec_file` 里算好再 `set_cartesian_speed`），一个倍率管全部；`scale=0.3` → 525 mm/s、1200 mm/s² |
| `default_joint` | 现场 | `r` 复位目标、`--from-default` 起点 | 改之前确认与现场姿态一致 |
| `tol_scale_factor` / `tol_neighbor_ratio` / `tol_min` / `tol_max` | 见 config | 方案 2 的过渡半径 | tol 必须 < 最短相邻段；`drot > 5°` 时强制 0 |
| `window_scale_factor` / `window_min` / `window_max` | 0.3 / 0.005 / 0.03 | 方案 3 的背压窗口 | 窗口大 → 队列易被抽空 → 超速（实测 136%）；窗口小 → 停顿多 |
| `queue_wait_timeout_secs` | 见 config | 背压等待硬超时 | 防死锁 |
| `queue_loop_sleep_ms` / `queue_pass_sleep_ms` | 见 config | 背压轮询/下发间隔 | 影响方案 3/4 的节奏 |
| `target_reached_tolerance` | 0.005 | 到位判据（rad） | 越小越"严格"，但可能永远等不到 |
| `target_reached_max_retries` | 60 | 静止多少拍算超时 | 与 `poll_interval_max` 相乘 ≈ 超时时间 |
| `poll_loop_max` / `poll_interval_max` | 600 / 50 | 轮询上限/间隔（ms） | 决定 `poll_until_arrived` 的绝对超时 |
| `servo_max_catchup_points` | 1 | 方案 3 每帧最多前进的点数 | 落后时平滑追赶而非一步阶跃；1 = 严格 1 点/帧（见 `servo_lag_limit_rad` 行） |
| `servo_lag_limit_rad` | **0.1**（≈5.7°） | 方案 3 滞后冻结阈值 | "当前目标 − 实际"连续 3 帧超过它就冻结时间轴（重复下发当前点），等追上再继续；解除冻结按 ×0.7 = 0.07 做滞回。**必须小于控制器自己的关节偏离判据（约 10°，出厂不可配）**，否则永远慢一步。实测常态滞后 med 2.3° / p95 3.2° / 峰 4.0°（`scale=0.2`） |
| `servo_state_fresh_ms` | **80** | 状态推送新鲜度上限（ms） | 超过它没新包就认为"实际位置未知"，伺服闭包把 `meas.q` 填 `None`、上层按无限滞后冻结。推送实测 p50 19ms / p95 40ms，80ms ≈ 2 倍 p95 |
| `servo_ack_backlog_limit` | **8**（64ms） | 已发未回执帧数上限 | 超过它就冻结时间轴。正常 0~1 帧；控制器卡顿时持续累积（实测卡顿 135ms ≈ 17 帧），积压被一次性消费就会造成 `0x1` 粘包与目标阶跃 |
| `servo_lag_freeze_max_frames` | **250**（2s） | 连续冻结上限 | 超过判"卡阻/失步"并报错，不交给到位超时掩盖 |
| `servo_end_hold_frames` | **25**（0.2s） | 段末稳定保持帧数 | 到达终点后继续重复下发终点 0.2s 再退伺服，避开减速刚结束就切位置保持造成的段末抖动 |
| `servo_drain_tolerance` | **0.005** | 到位容差（rad） | 0.57°→0.29°，减少"停在减速机回程间隙里"的抖动 |
| `servo_tracking_window` | 0.15 | 方案 3 起点偏差阈值 | 起点差太多直接拒绝 |
| `servo_drain_timeout_secs` | 5 | 排空/到位等待 | `wait_motion_done` 的超时 = 3×该值 |
| `servo_filter_type` | **1** | 伺服模式滤波器类型：0 不滤波 / 1 关节一阶低通 / 2 关节非线性 / 3 关节多阶均值 / 4 笛卡尔非线性 / 5 速度前瞻 | 现场用 **1**（一阶低通，截止频率由 `servo_lpf_cf()` 现算）。**不要用 2**：协议 §8.5 规定 `type=2` 必须同时带 `nlf_max_vr`/`nlf_max_ar`/`nlf_max_jr`，缺参数时控制器回 `0x000353`，等于滤波根本没开。每次进伺服前设一次（协议要求先退出伺服）。见附录 B §5/§12 |
| `servo_lpf_cf_per_scale` | **100** | 每单位 `global_scale` 对应的截止频率 | `f_c = clamp(per_scale × global_scale, min, max)`；`scale=0.1` → 10 Hz |
| `servo_lpf_cf_min` / `servo_lpf_cf_max` | **8 / 60** | 截止频率上下限（Hz） | 太低拖慢响应、太高等于不滤波；上限 60 Hz（伺服采样 125 Hz） |
| `record_sampling_period_udp` / `_tcp` | 8 / 8 | 记录线程采样周期（ms） | TCP 分支用**固定 8ms 网格**推进，时间戳 = 请求时刻 + RTT/2，RTT > 2×周期 的帧丢弃 |
| `segment_start_tolerance` | 0.02 | 分段执行时第 2 段起的起点偏差阈值（rad） | 不超就静默通过；实机跟随误差可能大于它，需现场标定 |
| `segment_start_auto_correct` | false | 起点偏差超出时是否自动补齐 | false = 打印偏差等终端确认（wait 期间可能有工具作业，不能擅自移动） |
| `segment_auto_fallback` | 3 | `auto` 模式下某段没有可用 automode 时的缺省方案 | `0` = 不回退、直接报错要求手选；1~3 = 回退到该方案 |

## Y.4 分析参数（`analysis`）
| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `png_fast` | false | PNG 用 Fast 编码（原环境变量已删，现只读配置）；快 3~6 倍，体积回到原始量级 |
| `png_timing` | false | 出图分阶段计时（原环境变量已删，现只读配置）；排查图慢在哪一步 |
| `font` | `SimHei` | 出图字体（**原 `MY_ARM_APP_FONT`**）；缺字体会把标题画成方块 |
| `dt` | 0.008 | 标称步长（与记录中位 dt 不一致时告警，只作告警基准，不参与插值） |
| `resample_step` | **0（自动）** | 分析前重采样步长；**0 = 自动取记录中位间隔并夹到 [8, 40] ms**。依据：网格≈采样间隔时速度 RMS 从 6%（8ms）降到 2~3%、速度峰从虚高 116% 回到 102~103%；改成 24ms 反而更差（5.7%，见 `HANDOFF §2`） |
| `smooth_window` | 9 | 平滑窗口（越大越平滑，越容易掩盖尖峰）。**这是削真实峰值的主因**：实测把 11 调到 5，J4 速度峰从 0.917 升到 1.177 rad/s（理论 0.837），多出来的部分主要是采样抖动 |
| `drop_edges` | 5 | 微分后丢弃两端样本数（边界效应） |

## Y.5 工具参数（`tool`）
| 参数 | 默认 | 作用 / 说明 |
| --- | --- | --- |
| `active_id` | 0 | 当前工具编号：0 = 不加载（单位变换），1 = 法兰 Z +200 mm；新增工具在 `src/tool/frame.rs::builtin_tools()` 加一行 |
| （标定文件） | — | `tool_calibration.json` 里同编号记录**优先于**内置标称参数；路径可用 `paths.tool_calib_json` 覆盖 |

> 工具参数不像速度/窗口那样在菜单里改：**规划端在终端里选工具**（回车 = `config.tool.active_id`），选定编号写进轨迹文件 `tool_id`；分析端用**文件里的** `tool_id`（读不到 0），所以"用哪个工具跑的就用哪个工具分析"。
> 标定结果的产生方式见 §7.4 的 `2.3`。

## Y.6 视觉参数（`vision`）
| 参数 | 默认 | 作用 / 影响 | 说明 / 代价 |
| --- | --- | --- | --- |
| `reset.dry_run` | false | 视觉复位只算不下发（**原 `RESET_DRY=1`**） | 撞机后排查先开它 |
| `plane.frames` / `min_frames` | 20 / 15 | 工作面建系连拍帧数 / 最少合格帧 | 平均降噪 √N；不够就重来 |
| `plane.spread_mm` / `spread_deg` / `rms_px` | 0.5 / 0.2 / 1.0 | 建系判据：帧间平移极差 / 姿态极差 / 重投影 rms | 任一不过**不落盘**（附录 F §4.4） |
| `plane.outlier_rms_px` / `outlier_mm` / `outlier_deg` | 0.30 / 6.0 / 1.2 | **坏帧剔除三道门**（EXP-45）：采集端 rms 软门 / 采集端离群门 / 拟合前按批次 `rms_px` 过滤；另有 `stitch::fit_c6` 入口的 `robust_filter`（平移距中位 >6mm、旋转距参考 >1.2°） | 正常帧 rms 0.09~0.23、坏帧 0.53~0.70；实测 `plane_auto` 剔 3 帧后 C6 残差降 20% |
| `hole.threshold` | 0 | 圆孔二值化阈值，**0 = Otsu 自动** | 光照不均时手工给值 |
| `hole.min_area_px` / `max_area_px` | 30 / 200000 | 连通域面积门槛 | 太小会把噪点当孔 |
| `hole.min_roundness` | 0.82 | 圆度 `4πA/P²` 下限（1 = 完美圆）。**已接线**：`obs_session` → `feature_detect::KindCfg`，只作用于"圆孔"这一档判据 | 调低会把椭圆/六边形标记也算成孔（孔是最严判据，判成孔就不再落到别的类型） |
| `hole.frames` / `min_quality` | 10 / 0.5 | 多帧聚合帧数 / 质量分下限 | 多帧按 (u,v)<2mm 归并 |
| `hole.min_frames` | 3 | 单个孔至少要出现的帧数（自动夹到 `frames` 以内） | 只闪一两帧的多半是反光/阴影 |
| `hole.radius_tol_ratio` | 0.3 | 半径相对**中位数**的允许偏差比例；0 = 不筛尺寸 | 基准用中位数（均值会被离群点拉偏）；孔 < 3 个时跳过 |
| `calib_done` | `true` | `3/4/5` 的开关；**内参与手眼都成功才置 true** | — |
| `target.cols` / `rows` / `square_mm` | 11 / 8 / 10.0 | 棋盘格**内角点数**与格长（12×9 格 → 11×8 角点）。`board_thickness_mm = 0` 按薄板处理 | — |
| `target.board_margin_mm` | 15.0 | 板区窗口的外扩（mm）。窗口 = `board_window_mm()`：板外形 `(cols+1)·sq × (rows+1)·sq`、原点在左下格中心（各边再半格），四周外扩它 → `u∈[−20,130]`、`v∈[−20,100]`。**产线当前不调用**（`3.3` 改按"面定义域外"排除，见 §6.4.5），判据函数保留作对照 | — |
| `screw.table_path` | 绝对路径 | 紧固件尺寸表（`screw_table.json`）。**当前留档未接线**：`screw_table.rs` 只被自身单测调用，生产链没有调用点 | 用绝对路径：双击 exe 时 cwd 是 `target/release/examples` |
| `screw.mask_inflate_mm` | 2.0 | 深度掩膜半径外扩：`r_mask = dk/2 + 它`。**当前留档未接线**（`screw_table.rs` 有同名 `ScrewCfg` 字段，但本键不参与） | — |
| `screw.radius_scale` | 1.5 | 安全门障碍半径倍数：`r_obstacle = dk/2 × 它`。**当前留档未接线** | — |
| `screw.height_margin_mm` | 2.5 | 障碍高度的**加性**余量：`h_eff = h + 它`。乘性（`2h`）在沉头 `h≈0` 时会归零。**当前留档未接线** | — |
| `screw.stud_nut_factor` | 2.0 | 螺柱未给露出长度时，缺省凸起 = 该倍数 × 同规格螺母高度（`GB/T 6170`）。**当前留档未接线** | — |
| `screw.mask_enable` | true | `3.2` 建面的**特征圆掩膜**开关：把粗识别（`3.3` 流程）给出的圆挖掉深度像素。`false` = 按裸点云建面 | — |
| `screw.mask_min_radius_mm` | 3.0 | 掩膜最小半径（mm）：检出轮廓再小也按这个包圆 | — |
| `screw.mask_dilate_mm` | 2.0 | 掩膜外扩（mm）：盖住轮廓边缘飞点与深度无效区 | — |
| `camera.source` | `"orbbec"` | `orbbec` / `local`（读磁盘图）/ `network`（占位协议） | — |
| `camera.width` / `height` / `fps` | 1280 / 800 / 30 | **必须与内参标定时一致**，否则 PnP 全错 | — |
| `camera.intrinsics` | 已填 | 内参 `fx,fy,cx,cy,k1,k2,p1,p2,k3`；由 `1 calib` 写回 | — |
| `camera.to_flange` | 已填 | 手眼 `T_f_ci`（mm + 四元数 `[qx,qy,qz,qw]`）；由手眼标定写回 | — |
| `camera.latency_const_ms` | 0 | 相机固定延迟补偿（`t_vis = t_host − 它`），单位 ms 的整数 | — |
| `camera.depth.stream` / `enable` / `apply_pose` | true / false / true | 只控流（关流省带宽但失去红外补光）/ 深度增强**应用**（默认关；关时输出与不开深度完全一致）/ 用深度修**板位姿倾斜**（面内 3 参数仍走 PnP） | — |
| `camera.depth.stream_width` / `stream_height` | 848 / 530 | 向 SDK **请求**的深度档位：决定双目视差在哪一档算，进而决定深度精度；输出仍被 D2C 对齐成 1280×800 | 请求 1280×800 与硬件 D2C 不兼容、取流直接失败（见 §6.2.1） |
| `camera.depth.temporal_segments` / `frames_per_segment` | 3 / 10 | **两级时域降噪**：`n` 段 × `m` 帧。段内 MAD 定尺度 + **Huber 加权位置**（抗飞点），段间平均（压 √n）。`m` 决定抗几帧连续飞点（过半判据），`n` 决定压噪倍数 | 总帧数 `n×m` 上限 `MAX_TOTAL_FRAMES=32`（30fps 约 1s）；流式取帧，峰值内存 `(m+n)` 帧。`n<2` 或 `m<3` 时 `validate()` 告警 |
| `camera.depth.mad_k` | 3.0 | 段内 MAD 定尺度的倍数门（尺度 = `k × 1.4826 × MAD`）：超出即判飞点，位置由 Huber IRLS 给出 | 调大更保守（少剔、但压噪变差）；工件本身起伏大时别调太小 |
| `camera.depth.scan_step_window_px` | 10 | 台阶判据的窗口 `W`：`|h(i+W) − h(i)|` 超过跳变门就算墙 | **当前调它没有意义**：墙占比本身在 0.3%~13.2% 波动（深度飞点所致），窗口影响被淹没。等噪声解决后重测 |
| `camera.depth.scan_step_jump_mm` | 15.0 | 台阶跳变门（mm）。`h` 是到基准面的高度，所以门与视距无关 | 白树脂工件 σ_z 14.8mm，噪声尾部自己就能跨过 15mm → 假墙。**先解决材质/飞点，再谈调这个值** | — |
| `camera.depth.scan_step_jump_auto` | true | 跳变门自适应：`clamp(0.4 × h 的 P2~P98 跨度, 6mm, scan_step_jump_mm)`；`false` 时直接取固定值 | — |
| `camera.depth.domain_shrink_frac` | 0.02 | 域按墙 bbox 向内收缩的比例（0~0.25） | 边界一像素同时收前景与背景反射，是飞点最密处；收缩改善的是**常数偏置**（1.05 → 0.04mm），不是 rms |
| `camera.depth.domain_shrink_auto` | true | **几何收缩自适应**（R36-05）：按 `shrink_px = h_est·tanθ ÷ mm_per_px` 追加额外收缩量，`h_est` 取高度场 P98−P2、θ 取**光轴倾斜角**（位姿旋转阵第三列的 xy 分量，不是相机平移量）。**只在域四至贴到图像边界（任一边落在边缘 5px 内）时才追加** | 判据是**四至布尔**，不是「边缘像素占比」——比例会被域面积稀释（单边贴边只占 1.0%、四边全贴 3.4%），「>8%」永远打不开。**无条件追加的代价实测过**：视位点云 −9.7%、rms 几乎不变、**S5 从 3.53 恶化到 7.05mm**（切掉了工件真实边缘）。该判据在成功路径里其实不可达，真正启用 P3 的信号是取域失败（见 `fuse_before_domain`） |
| `camera.depth.domain_layer_gap_mm` / `domain_layer_min_keep` | 10.0 / 0.4 | 域内按 z 分层剔背景/桌面：两层之间的最小高差 / 分层后必须保留的最小面积比例 | 工件与桌面差 12.7~18.7mm，10mm 能分开；保留比例 <0.4 判"切错"，放弃分层 |
| `camera.depth.grad_cull_k` | `-1` | **梯度剔除**（R36-05）：域内 `\|∇z\| > k × P99(\|∇z\|)` 的格从工作面剔掉，专治方形/带棱边工件的侧面带（垂直侧面的投影 + 棱边混合像素） | `-1` = 自动（`ρ = 相机到面距离·sinθ ÷ sqrt(域面积/π)` >1 才开、取 k=2.0）；`0` = 关闭；`>0` = 人工 k。**ρ 分母必须用域等效半径**，用含台面的 bbox 会把 ρ 压到 0.28 而永不开启。实测 30° 档剔 1394 格 = 棱边 348 + 台面 1046 + **顶面内部 0**（零误伤）；剔太多（剩余不足 `domain_layer_min_keep`）自动放弃 |
| `camera.depth.fuse_sigma_gate_mm` | 10.0 | **多视位融合前**的低可信点门限：`σ̂` 超过它的点不进融合（不参与分格、选 τ、平均）；`0` = 关闭 | 场景 σ̂ 中位只有 1~2mm 时几乎不剔点（中性）；σ̂ 大的鞍面类工件上 10mm 有效 |
| `camera.depth.fuse_layer_gate_frac` | `-1` | **融合层分层**（R36-05，多视位）：一格被两个面穿过时（观测按 z 排序后最大相邻间隔 > `gap`），只保留**离相机近**那一簇。`gap = max(10mm, 4×格内极差中位)`，**不用固定 20mm**（小工件落差只有 12.7~18.7mm） | `-1` = 自动（多值格占比 `φ>5%` **且** 多值格平均跨度 `>50mm` 才开）；`0` = 关闭；`>0` = 人工门限。**必须插在一致性门之前**：门一动作异簇已被「中位±thr/2」剔掉、分层等于没做；更糟是中位可能落在台面一侧，门保留的正是错的那层。**小工件不必开**（R36-03 实测：真正该看的判据是「同格站数分布是否偏斜」，与工件大小无关） |
| `camera.depth.fuse_carve_margin_mm` | `-1` | **自由空间剔除**（R36-05，多视位）：站 A 看到点 P ⇒ A→P 全程为空。某格代表观测的射线上被更高表面挡住（`z_grid > z_ray + 本值`）就剔掉——典型是斜视透过**悬空工件下方的缝隙**看到台面 | `-1` = 自动（余量 5mm）；`0` = 关闭；`>0` = 人工余量。**只在格级做**：逐点是 点数×视位×步数（约 47 亿次），格级只 格数×步数（约 1 亿次、0.3 秒）。R36-02 实测域 56.9%→**61.6%**（=真值足迹）、融合 RMS 3.837→0.841 |
| `camera.depth.fuse_before_domain` | true | **先融合后取域（P3）**（R36-05）：各视位不先取域，直接把**全视场点云**交给融合层，融合后再统一取域。点数约 ×1.76 | **判据 = 取域失败**（`domain_failed`）。副判据是「域四至贴图像边界」，但仿真（6 个平板尺寸）证明它在成功路径里**不可达**——越界时台阶墙消失、`ray_scan_domain` 整行不算内部、取域先失败，连 400×240mm 平板在 501×313mm 视场里都取不出域。**改了失败语义**：`true` 时取域失败不再报错，返回 `points` 空、`domain_failed=true` 的半个 `DepthScan`（只带全视场点云），在线链路因此**不再中断采集**；`false` = 恢复老语义（失败即 `Err`）。端到端验证：600×200mm 平板 5 站全部取域失败 → 融合后 xy **602×206mm**、rms **0.350mm**、离群 **0.0%**、台面被剔（z 跨度 39.0→4.7mm） |
| `camera.depth.nurbs_curv_k` / `curv_factor_cap` | 3.0 / 1.5 | 全局 NURBS 的曲率惩罚系数（相对正规方程对角均值）与自适应抬升上限；`k_eff = curv_k × clamp((σ_body/1.2mm)^1.5, 0.15, cap)` | 按鞍面绝对精度口径取 **3.0**；置 0 即关闭曲率惩罚（`cap` 随之不起作用），>0 时能抑制小样本下控制点在数据点之间摆动 |
| `camera.depth.apply_hole` / `ring_inner` / `ring_outer` / `ring_dirs` / `min_ring_points` | true / 1.1 / 4.0 / 24 / 24 | `3.3` 孔环带深度判读：孔外 `[1.1r, 4.0r]` 拟合局部平面，`z_mm`/`normal` 只进 `observations[]`，**不改 `(u,v)`** | — |
| `camera.depth.min_points` / `max_rms_mm` / `max_tilt_deg` / `blend` | 60 / 6.0 / 8.0 / 1.0 | 深度修板位姿的质量门与权重；任一不过就退回纯 PnP | — |
| `camera.depth.hole_z_tol_mm` / `hole_tilt_tol_deg` | 2.0 / 10.0 | **当前留档未接线**（"孔位是否落在工作面上"的 `z` 偏差 / 法向夹角判据尚未实现，只做解析与默认值） | — |
| `camera.depth.below_base_exclude_mm` | **−5.0** | **基准面下多深算"不属于工件"**（mm，负数）：高度场低于它的像素置 0（不参与台阶/域识别），点云反投影也剔除（不进融合）。R33-86 从硬编码常量接线为配置 | 地面/剖面噪声多时往 −10~−20 调；连工件负向起伏一起被剔（域缺一块、点云变薄）就往 −2~−3 调。**必须为负**，`validate()` 会告警 |
| `limits.*` | v 80mm/s、a 250、j 1000、ω 30°/s、α 90°/s²、R_min 50mm、法向 ≤60° | 跟随限幅；超 80% 告警、超 100% 持续 300ms 才停车。**`min_radius_mm`（R_min 50mm）当前留档未接线**：只随 `policy::Limits` 传递，没有判据读它 | — |
| `chase.*` / `fov.*` | 触发 0.7 / 回 0.3 / 追赶 ≤100mm/s；FOV 半宽 0（未标） | 录制时的"目标跑出视野"处理，目前只打标、未实现规划 | — |
| `queue.*` | 深度 3 / 积压 8 / 枯竭 200ms | **当前无读者**（跟随只用单槽 `ObsSlot`，原 `ObsBuffer` 已删除）；字段保留是为了不改现场配置 | — |
| `refgen.*` | 窗 **8** / 延迟 2 帧 / 三次 | 跟随评估点 = `camera.latency_const_ms + fit_delay_frames×33ms`（当前 **66ms**）。`fit_window=4` 是**恰好插值、零平滑**，评估点落在样本之外就成外推（噪声放大 4.3 倍），**别调回 4**；`poly_order` 必须是 3 | — |
| `reset.*` | 见 §6.7 表 | 复位容差、轮数、步长、停滞、观测闸门、后退搜索、安全阀 | — |
| `record.*` | 平滑窗 4 / 关节平滑窗 5 / 关节平滑偏差上限 10mm | 录制后处理；拐角被磨圆就调小 `joint_smooth_window` | — |
| `follow.joint_lpf_hz` | 10 | 实时跟随的因果低通截止频率；追得慢往 15~20 调、还在抖往 5~8 调 | — |
| `default_rel_pose` | `null` | `3 reset` 不带参数时的兜底目标 | — |

---

## Y.7 路径参数（`paths`）
| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `current_state_json` | `current_state.json` | 关节角 + `poses`（关键点记录） |
| `planning_traj_json` | `traj_planning.json` | 4.1 输出 / 5 与 6 的**默认输入**（旧名 `output_traj_json` 已删） |
| `vision_traj_json` | `traj_vision.json` | 4.2 录制的**默认输出**（询问回车即用它） |
| `process_targets_json` | `process_targets.json` | 4.3 输入 / 2.4 与 3.2 的输出（**面与点同一文件**） |
| `work_traj_json` | `traj_process.json` | 4.3 输出 |
| `tool_calib_json` | `tool_calibration.json` | 工具标定结果（原环境变量） |
| `realtime_record_dir` | 现场绝对路径 | `record_*.json` / `servo_diag_*.csv` 落点，也是 `8` 的默认搜索目录 |
| `vision_calib_dir` | `vision_calib` | 标定图（`calib_*` / `handeye_*`，**本地时间**目录名） |

## Y.8 仿真参数（`simulink`）
| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `direct` | false | `true` = Bullet DIRECT（无窗口，批量跑）；`false` = GUI 窗口。`5 仿真预览` / `7 仿真同步` /「仿真」页签都读它 |
| `steps` | 0 | 仿真总步数上限；0 = 不限，按轨迹时长自动推算 |

## Y.9 可视化前端（`ui`）
| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `trace_enable` | true | 过程快照（20 阶段）落盘总开关。关掉时所有入口立刻返回：不建目录、不写文件，`3.2` 的终端输出与结果逐字不变；关掉后前端「视觉过程」页签没有新数据可看 |
