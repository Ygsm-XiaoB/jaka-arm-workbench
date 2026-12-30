//! `config.json` 每个叶子键的中文说明（参数配置页签的第二列）。
//!
//! 说明只写"这个键管什么"：取值口径、物理意义、以及**改了不生效**的留档字段。
//! 字段的推导过程与实测数据在 `技术文档/附录 A~M` 与 `程序技术说明 §10`，这里不复述。
//!
//! 键名用 `a.b.c` 完整路径；组键（如 `vision.camera.depth`）也存在，
//! 用于"精确没命中"时按**最长前缀**兜底——新增字段时最差也能看到所属分组的说明，
//! 不会出现空白。

/// 组键在前、叶子键在后的顺序无关：查找先精确、再按前缀由长到短。
pub const HINTS: &[(&str, &str)] = &[
    // ---------------- analysis ----------------
    ("analysis", "实机记录分析参数（8 数据分析）"),
    ("analysis.drop_edges", "微分后丢弃两端的样本数（边界效应）"),
    ("analysis.dt", "分析端时间步长（秒）"),
    ("analysis.font", "出图字体名（须为本机已安装字体）"),
    ("analysis.fuse_all", "true = 全部列（含 3D 四视图）合成一张大图；false = 拆成 7 张单图"),
    ("analysis.png_fast", "PNG 用 Fast 编码（快 3~6 倍，体积更大）"),
    ("analysis.png_timing", "出图分阶段计时并打印"),
    ("analysis.resample_step", "重采样步长（秒）；0 = 自动取记录的中位采样间隔"),
    ("analysis.smooth_window", "微分前的滑动平均窗口（点数）"),
    // ---------------- execution ----------------
    ("execution", "轨迹执行参数（三方案执行、伺服会话、状态记录）"),
    ("execution.cartesian_acc_mm_s2", "笛卡尔加速度基准（mm/s²，还要乘 global_scale）"),
    ("execution.cartesian_speed_mm_s", "笛卡尔速度基准（mm/s，还要乘 global_scale）"),
    ("execution.debug_frames", "驱动层帧日志（打印 10000/10001 收发帧），定位回执错位用"),
    ("execution.default_joint", "默认初始关节角（rad，J1~J6）"),
    ("execution.global_scale", "全局速度倍率：所有速度/加速度/加加速度基准都乘它"),
    ("execution.jaka_ip", "JAKA 控制器 IP"),
    ("execution.poll_interval_max", "到点运动中单次轮询间隔（ms）"),
    ("execution.poll_loop_max", "到点运动最大轮询次数"),
    ("execution.queue_depth_segs", "控制器队列允许积压的段数（方案 3 背压等待）"),
    ("execution.queue_loop_sleep_ms", "背压等待的轮询间隔（ms）"),
    ("execution.queue_pass_sleep_ms", "背压等待下的指令下发间隔（ms）"),
    ("execution.queue_wait_timeout_secs", "背压等待的硬超时（秒），10 s 是实测下限"),
    ("execution.record_sampling_period_tcp", "状态记录走 tcp 降级分支时的采样周期（ms）"),
    ("execution.record_sampling_period_udp", "状态记录走 udp 分支时的采样周期（ms，8 = 125 Hz）"),
    ("execution.segment_auto_fallback", "auto 模式下某段没有 automode 时的缺省方案（1~3；0 = 报错）"),
    ("execution.segment_start_auto_correct", "true = 段起点偏差自动补齐，不再询问终端"),
    ("execution.segment_start_tolerance", "段起点允许偏差（rad），超出后按上一个开关处理"),
    ("execution.servo_ack_backlog_limit", "已发未回执帧数上限，超过就停止推进时间轴"),
    ("execution.servo_drain_timeout_secs", "段末收尾排空的超时（秒）"),
    ("execution.servo_drain_tolerance", "段末收尾排空的关节偏差容差（rad）"),
    ("execution.servo_end_hold_frames", "段末稳定保持帧数（1 帧 = 8 ms），把退伺服点推过振动衰减"),
    ("execution.servo_enter_delay_ms", "进伺服前的等待（ms），让控制器切到伺服模式"),
    ("execution.servo_filter_type", "0 不滤波 / 1 关节一阶低通 / 2 非线性 / 3 多阶均值；现场用 1"),
    ("execution.servo_lag_freeze_max_frames", "连续冻结帧数上限，超过按故障终止"),
    ("execution.servo_lag_limit_rad", "触发冻结的「目标 − 实际」偏差阈值（rad）"),
    ("execution.servo_lpf_cf_max", "伺服低通截止频率上限（Hz）"),
    ("execution.servo_lpf_cf_min", "伺服低通截止频率下限（Hz）"),
    ("execution.servo_lpf_cf_per_scale", "每单位 global_scale 对应的截止频率（Hz）"),
    ("execution.servo_max_catchup_points", "伺服落后时每帧最多追赶的点数（1 = 严格 1 点/帧）"),
    ("execution.servo_state_fresh_ms", "状态推送新鲜度上限（ms），超过判「实际位置未知」并冻结时间轴"),
    ("execution.servo_step_budget_ratio", "单帧步长预算计算系数"),
    ("execution.servo_tracking_timeout_ms", "伺服跟踪超时（ms）"),
    ("execution.servo_tracking_window", "伺服透传的跟踪窗口（运行时注入驱动的 ServoConfig）"),
    ("execution.target_reached_max_retries", "到点运动的最大静止次数"),
    ("execution.target_reached_tolerance", "到点运动的逐关节误差上限（rad）"),
    ("execution.tol_max", "过渡半径上限，必须与最短弦长联动"),
    ("execution.tol_min", "过渡半径下限"),
    ("execution.tol_neighbor_ratio", "过渡半径按「最短相邻线段」计算的系数"),
    ("execution.tol_scale_factor", "过渡半径动态计算系数"),
    ("execution.window_max", "背压等待的误差安全窗口上限"),
    ("execution.window_min", "背压等待的误差安全窗口下限"),
    ("execution.window_scale_factor", "背压等待的误差安全窗口动态计算系数"),
    // ---------------- paths ----------------
    ("paths", "轨迹与采集文件的落位（绝对路径最稳：双击 exe 时 cwd 是 target 目录）"),
    ("paths.current_state_json", "当前关节角/位姿状态的读写文件"),
    ("paths.planning_traj_json", "4.1 手工规划的输出去向"),
    ("paths.process_targets_json", "工序文件（面 + 点位 + 工序，schema 4）"),
    ("paths.realtime_record_dir", "实机状态记录的落盘目录"),
    ("paths.tool_calib_json", "工具标定结果文件"),
    ("paths.vision_calib_dir", "标定图与取帧落盘的根目录"),
    ("paths.vision_traj_json", "4.2 视觉录制的输出去向"),
    ("paths.work_traj_json", "4.3 工序文件的输出去向"),
    // ---------------- planning ----------------
    ("planning", "轨迹规划参数（生成端）"),
    ("planning.cartesian_jerk_mm_s3", "笛卡尔时间律的加加速度基准（mm/s³，未乘 global_scale）"),
    ("planning.filter_window_size", "定稿低通滤波窗口（点数，取奇数）"),
    ("planning.free_pose_max_samples", "自适应采样点数上限（长段封顶）"),
    ("planning.free_pose_min_samples", "自适应采样点数下限（短段保底）"),
    ("planning.free_pose_step_mm", "free_pose 设计位姿的弧长步距（mm），点数由它自适应"),
    ("planning.joint_jerk_bound", "关节加加速度基准（rad/s³，未乘 global_scale）"),
    ("planning.rdp_cartesian_eps_mm", "RDP 抽稀的末端弦高阈值（mm）"),
    ("planning.rdp_min_key_points", "RDP 最少关键点数（短段保护）"),
    ("planning.rdp_safe_max_delta", "关键点弦长的安全上限"),
    ("planning.seam_centripetal_factor", "接缝圆角的向心加速度安全系数（越小越保守）"),
    ("planning.seam_max_trim_ratio", "圆角单侧最多吃掉段长的比例（0~1）"),
    ("planning.seam_radius_min_rad", "接缝圆角半径下限（关节弧长 rad）"),
    ("planning.seam_turn_max_rad", "接缝转角硬上限（rad），超过直接判拼接失败"),
    ("planning.servo_dt", "伺服流时间步（秒），必须等于 1/125"),
    ("planning.start_source", "手工规划起点来源：current_state / default_joint / zero"),
    // ---------------- simulink ----------------
    ("simulink", "仿真参数"),
    ("simulink.direct", "仿真引擎：true = Bullet DIRECT（无窗口），false = GUI"),
    ("simulink.steps", "仿真步数上限；0 = 按轨迹时长自动推算"),
    // ---------------- tool ----------------
    ("tool", "当前工具坐标系"),
    ("tool.active_id", "当前工具编号（0 = 不加载工具；内置 1 = 法兰 Z +200 mm）"),
    // ---------------- vision ----------------
    ("vision", "相机标定 / 目标板 / 跟随限制"),
    ("vision.calib_done", "标定是否已完成；标定类在线功能都要求它为 true"),
    ("vision.camera", "相机：数据源 + 内参 + 手眼 + 固定延迟"),
    ("vision.camera.addr", "网络取帧服务地址 host:port（source=network 时用）"),
    ("vision.camera.depth", "深度流与 3.2 建面 / 多视位融合参数"),
    ("vision.camera.depth.apply_hole", "3.2 孔识别时是否用深度检查孔周围环形区域的 z 与法向"),
    ("vision.camera.depth.apply_pose", "只控「是否应用」：留 enable=true 做开流不修位姿的对照"),
    ("vision.camera.depth.blend", "深度修正权重 0~1（1 = 法向完全采用深度）"),
    ("vision.camera.depth.enable", "是否应用深度：false 时即使流开着也不进深度分支"),
    ("vision.camera.depth.frames_per_segment", "时域降噪每段帧数 m（总帧数 = 段数 × 本值）"),
    ("vision.camera.depth.hole_tilt_tol_deg", "【当前未接线】孔周围法向与工作面法向的夹角允许值（°）"),
    ("vision.camera.depth.hole_z_tol_mm", "【当前未接线】孔心在 p 系的 z 允许偏差（mm）"),
    ("vision.camera.depth.below_base_exclude_mm", "基准面下多深算「不属于工件」（mm，负数）"),
    ("vision.camera.depth.mad_k", "段内鲁棒均值的 MAD 倍数阈值 k（3.0 是常用值）"),
    ("vision.camera.depth.max_rms_mm", "深度平面拟合残差上限（mm）"),
    ("vision.camera.depth.max_tilt_deg", "深度法向与 PnP 法向的夹角上限（°）"),
    ("vision.camera.depth.min_points", "拟合平面所需有效深度点下限"),
    ("vision.camera.depth.min_ring_points", "环形有效深度点下限"),
    ("vision.camera.depth.ring_dirs", "环形采样的角度分度数"),
    ("vision.camera.depth.ring_inner", "环形采样内半径（× 孔像素半径）"),
    ("vision.camera.depth.ring_outer", "环形采样外半径（× 孔像素半径）"),
    ("vision.camera.depth.domain_shrink_frac", "工作面域按墙 bbox 向内收缩的比例（0~0.25）"),
    ("vision.camera.depth.domain_layer_gap_mm", "域内分层阈值：两层 z 均值差 ≥ 本值才分层并只留近层（0 = 关闭；5~20）"),
    ("vision.camera.depth.domain_layer_min_keep", "分层后必须保留的最小面积比例，低于它放弃分层（0.1~1.0）"),
    ("vision.camera.depth.nurbs_curv_k", "NURBS 全局拟合的曲率惩罚系数（0 = 关闭；默认 3.0）"),
    ("vision.camera.depth.curv_factor_cap", "曲率惩罚自适应倍率上限（1.0 = 噪声大时不加强）"),
    ("vision.camera.depth.fuse_sigma_gate_mm", "多视位融合前低可信点 σ̂ 门限（mm）；0 = 关闭"),
    ("vision.camera.depth.scan_step_jump_auto", "台阶跳变量是否按本帧实际落差自适应"),
    ("vision.camera.depth.scan_step_jump_mm", "台阶判据的跳变量下限（mm）；自适应时是上限"),
    ("vision.camera.depth.scan_step_window_px", "深度台阶判据的窗口宽度（像素）"),
    ("vision.camera.depth.stream", "是否请求深度流（只控流，不控算法）"),
    ("vision.camera.depth.stream_width", "向 SDK 请求的深度流宽度（848，不要改回 1280）"),
    ("vision.camera.depth.stream_height", "向 SDK 请求的深度流高度（530）"),
    ("vision.camera.depth.temporal_segments", "时域降噪段数 n（与每段帧数一起决定总帧数）"),
    ("vision.camera.depth.fuse_depth_window_frac", "多视位融合前的相机深度窗口（占中位深度的比例）"),
    ("vision.camera.depth.fuse_sigma_keep_frac", "σ̂ 门限按保留率反解（0.4 = 保留 40% 最稳的点）"),
    ("vision.camera.depth.fuse_consist_gate_k", "跨视位一致性门的倍数（0 = 关闭）"),
    ("vision.camera.depth.domain_shrink_auto", "域收缩是否按几何自适应（h·tanθ）；true = 默认（固定比例 + 仅在域四至贴图像边界时追加几何项），false = 只用固定比例 domain_shrink_frac（老行为）"),
    ("vision.camera.depth.fuse_before_domain", "先融合后取域的允许开关：true = 默认按自动判据决定（启用时取域失败不报错，返回 domain_failed 标记的空点集），false = 各视位先取域再融合（老行为）"),
    ("vision.camera.depth.fuse_layer_gate_frac", "融合层多值分离（分层）阈值：<0 = 自动（默认 -1，按域内多值率判），0 = 关闭，>0 = 固定阈值；在跨视位一致性门之前执行"),
    ("vision.camera.depth.fuse_carve_margin_mm", "自由空间剔除的射线余量（mm）：<0 = 自动（默认 -1，取 3×格内极差中位），0 = 关闭，>0 = 固定余量"),
    ("vision.camera.depth.grad_cull_k", "梯度剔除（方形/直角棱边工件的侧面带）阈值：<0 = 自动（默认 -1，按侧壁可见性 ρ 与高梯度占比 γ 判），0 = 关闭，>0 = 固定 k（|∇z| > k×P99(|∇z|) 剔除）"),
    ("vision.camera.depth.s5_warn_mm", "面外推稳定性告警阈值（mm，S5 > 8 即外推失控）"),
    ("vision.camera.depth.planar_curv_k", "平面件使用的 λ（0 = 沿用 nurbs_curv_k）"),
    ("vision.camera.depth.planar_planarity_mm", "判平面件的平面度阈值（mm）"),
    ("vision.camera.device", "本地数据源的文件或目录（source=local 时用）"),
    ("vision.camera.fps", "彩色流帧率"),
    ("vision.camera.height", "彩色流高度"),
    ("vision.camera.intrinsics", "相机内参（张正友标定产物）"),
    ("vision.camera.intrinsics.cx", "主点 x（px）"),
    ("vision.camera.intrinsics.cy", "主点 y（px）"),
    ("vision.camera.intrinsics.fx", "x 方向焦距（px）"),
    ("vision.camera.intrinsics.fy", "y 方向焦距（px）"),
    ("vision.camera.intrinsics.k1", "径向畸变 k1"),
    ("vision.camera.intrinsics.k2", "径向畸变 k2"),
    ("vision.camera.intrinsics.k3", "径向畸变 k3"),
    ("vision.camera.intrinsics.p1", "切向畸变 p1"),
    ("vision.camera.intrinsics.p2", "切向畸变 p2"),
    ("vision.camera.latency_const_ms", "相机到帧的固定延迟（ms），只做常数补偿、不参与滤波"),
    ("vision.camera.source", "相机数据源：network / local / orbbec"),
    ("vision.camera.to_flange", "相机在法兰系的位姿 [x,y,z(mm), qx,qy,qz,qw]（手眼 T_f_ci）"),
    ("vision.camera.width", "彩色流宽度"),
    ("vision.capture", "识别取帧落盘（原图 + 侧车 JSON，供训练与复盘）"),
    ("vision.capture.dir", "落盘目录；空 = <vision_calib_dir>/capture"),
    ("vision.capture.enable", "是否保存取帧（默认开）"),
    ("vision.capture.max_frames", "每批最多保存多少帧"),
    ("vision.center", "板居中：自动内参 / 自动手眼 / 视位样本的前置精修"),
    ("vision.center.max_iters", "闭环最多迭代几次（先摆正、再对中）"),
    ("vision.center.step_cap_deg", "单步姿态上限（度）"),
    ("vision.center.step_cap_mm", "单步平移上限（mm）"),
    ("vision.center.total_cap_deg", "累计姿态上限（度）"),
    ("vision.center.total_cap_mm", "累计平移上限（mm）"),
    ("vision.chase", "【当前未接线】录制时的周期性追赶（目标跑出视野只打标，没有追赶规划）"),
    ("vision.chase.max_consecutive", "【当前未接线】连续追赶段数上限"),
    ("vision.chase.target_frac", "【当前未接线】追赶后回到视野的比例（0.3 = 留余量）"),
    ("vision.chase.trigger_frac", "【当前未接线】目标偏出视野半宽的多少比例时触发追赶（0.7 = 70%）"),
    ("vision.chase.v_chase_max_mm_s", "【当前未接线】追赶速度上限（mm/s）"),
    ("vision.default_rel_pose", "默认复位目标 [x,y,z(mm), qx,qy,qz,qw]；null = 回退 poses[\"1\"].rel_pose"),
    ("vision.detect", "目标检测后端（神经网络或手写经典）"),
    ("vision.detect.backend", "默认后端：nn（神经网络）/ hand（手写）"),
    ("vision.detect.cls_model", "分类模型 ONNX（32×32 输入、6 类）；空 = 不分类，类型统一写 point"),
    ("vision.detect.fg_thresh", "前景概率阈值"),
    ("vision.detect.min_area_px", "最小前景面积（640×400 输入尺度的像素）"),
    ("vision.detect.min_cls_conf", "分类置信度下限，低于它保留位置、类型记 point"),
    ("vision.detect.pos_model", "位置模型 ONNX（背景 / 前景两类）"),
    ("vision.follow", "实时跟随的关节指令平滑"),
    ("vision.follow.joint_lpf_hz", "关节目标一阶低通的截止频率（Hz）；0 = 关闭"),
    ("vision.fov", "视野软限（「能不动就不动」的触发判据）"),
    ("vision.fov.half_width_mm_at_nominal", "【当前未接线】标称工作距下的视野半宽（mm）"),
    ("vision.fov.nominal_dist_mm", "【当前未接线】上式对应的标称工作距（mm）"),
    ("vision.hole", "工作面圆孔（圆形黑点）检测参数"),
    ("vision.hole.frames", "连拍帧数（多帧平均 + 极差过滤）"),
    ("vision.hole.max_area_px", "孔轮廓面积上限（像素）"),
    ("vision.hole.min_area_px", "孔轮廓面积下限（像素）"),
    ("vision.hole.min_frames", "单个孔至少要出现多少帧才算数"),
    ("vision.hole.min_quality", "质量分下限（0~1）"),
    ("vision.hole.min_roundness", "圆度 4πA/P² 下限（1.0 = 完美圆，0.82 是现场口径）"),
    ("vision.hole.radius_tol_ratio", "半径相对中位数的允许偏差比例（0 = 不筛尺寸）"),
    ("vision.hole.threshold", "二值化阈值；0 = Otsu 自动"),
    ("vision.limits", "目标运动限制"),
    ("vision.limits.a_max_mm_s2", "平动加速度上限（mm/s²）"),
    ("vision.limits.alpha_max_deg_s2", "角加速度上限（deg/s²）"),
    ("vision.limits.j_max_mm_s3", "平动加加速度上限（mm/s³）"),
    ("vision.limits.min_radius_mm", "【当前未接线】目标运动曲率半径下限（mm）"),
    ("vision.limits.normal_angle_max_deg", "板法向与光轴的最大夹角（deg）；当前只传递、无判据读它"),
    ("vision.limits.omega_max_deg_s", "角速度上限（deg/s）"),
    ("vision.limits.v_max_mm_s", "平动速度上限（mm/s）"),
    ("vision.limits.working_dist_max_mm", "可达工作距离上限（mm）；0 = 不检查"),
    ("vision.limits.working_dist_min_mm", "可达工作距离下限（mm）；0 = 不检查"),
    ("vision.plane", "工作面建系 T_b_p 的稳定性判据"),
    ("vision.plane.auto_frames", "2.5 自动遍历时每个位姿平均的帧数"),
    ("vision.plane.frames", "建系连拍帧数（平均降噪 √N）"),
    ("vision.plane.min_frames", "至少多少帧参与平均"),
    ("vision.plane.outlier_deg", "离群旋转门（度）：某视位与建系基准差超过它就跳过"),
    ("vision.plane.outlier_mm", "离群平移门（mm）：同上"),
    ("vision.plane.outlier_rms_px", "单帧质量门（比 rms_px 严），超了跳过该视位"),
    ("vision.plane.rms_px", "重投影 RMS 上限（px）：超过判这一帧不能用"),
    ("vision.plane.spread_deg", "帧间姿态极差上限（deg）"),
    ("vision.plane.spread_mm", "帧间平移极差上限（mm）"),
    ("vision.queue", "【当前无读者】实时跟随的缓冲三态（跟随只用单槽 ObsSlot，没有队列版缓冲）"),
    ("vision.queue.backlog_threshold", "【当前无读者】积压判据（帧）"),
    ("vision.queue.starve_timeout_ms", "【当前无读者】枯竭超时（ms）"),
    ("vision.queue.target_depth", "【当前无读者】期望缓冲深度（帧，2~4 帧 = 16~32 ms）"),
    ("vision.record", "视觉录制的后处理"),
    ("vision.record.joint_smooth_window", "关节轨迹再平滑的窗口（点数）；0/1 = 关闭"),
    ("vision.record.max_smooth_dev_mm", "平滑前后允许的最大偏差（mm），超过说明磨圆了真拐角"),
    ("vision.record.outlier_v_mm_s", "离群点判据（mm/s）；0 = 用 3σ 自适应"),
    ("vision.record.smooth_window", "位姿平滑窗（点）"),
    ("vision.refgen", "实时跟随的滚动参考生成"),
    ("vision.refgen.fit_delay_frames", "拟合窗口的远端偏移（帧）：「用延迟换平滑」"),
    ("vision.refgen.fit_window", "滚动拟合的观测窗口（帧）"),
    ("vision.refgen.poly_order", "拟合多项式阶数（3 = 三次，天然 C1 连续）"),
    ("vision.reset", "目标复位（闭环 / 停滞 / 闸门 / 安全阀）"),
    ("vision.reset.dry_run", "干跑：true 时只算不动、不向机械臂下发指令"),
    ("vision.reset.flip_rot_max_deg", "姿态差超过它（度）时做 180° 翻支校正"),
    ("vision.reset.joint_margin_min_rad", "关节限位裕度下限（rad），低于它判「接近限位、别走」"),
    ("vision.reset.max_iters", "最多几轮（每轮重检测一次）"),
    ("vision.reset.max_joint_step_rad", "单段关节增量上限（rad）"),
    ("vision.reset.max_steps", "每轮最多分几段"),
    ("vision.reset.obs_jump_max_mm", "单帧平移跳变上限（mm），超过判翻支并丢弃该帧"),
    ("vision.reset.obs_timeout_ms", "等一帧合格观测的超时（ms）"),
    ("vision.reset.pos_tol_mm", "位置残差判据（mm）；不要当作精度指标"),
    ("vision.reset.rot_tol_deg", "姿态残差判据（度）"),
    ("vision.reset.search_back_max", "最多后退搜索几次"),
    ("vision.reset.search_back_scale", "后退步长（step_max_mm 的倍数）"),
    ("vision.reset.settle_ms", "运动后等视觉重新稳定的时间（ms）"),
    ("vision.reset.stall_eps_mm", "「实质性下降」的容差（mm）"),
    ("vision.reset.stall_rounds", "连续几轮没下降就判停滞提前退出（0 = 关闭）"),
    ("vision.reset.step_max_deg", "单步姿态限幅（度）"),
    ("vision.reset.step_max_mm", "单步平移限幅（mm）"),
    ("vision.reset.z_fall_max_mm", "每段法兰 z 不得低于「当前 z − 本值」（mm）"),
    ("vision.screw", "紧固件障碍建模（掩膜 / 障碍半径 / 高度余量）"),
    ("vision.screw.height_margin_mm", "【当前未接线】障碍高度加性余量（mm）"),
    ("vision.screw.mask_dilate_mm", "掩膜外扩（mm），盖住轮廓边缘飞点与深度无效区"),
    ("vision.screw.mask_enable", "3.2 建面时是否用 RGB 特征掩膜挖掉螺钉头 / 孔轮廓"),
    ("vision.screw.mask_inflate_mm", "【当前未接线】掩膜外扩（mm）"),
    ("vision.screw.mask_min_radius_mm", "掩膜最小半径（mm）"),
    ("vision.screw.radius_scale", "【当前未接线】障碍半径倍数"),
    ("vision.screw.stud_nut_factor", "【当前未接线】螺柱缺省凸起 = 该倍数 × 同规格螺母高度"),
    ("vision.screw.table_path", "【当前未接线】紧固件尺寸表路径"),
    ("vision.stitch", "跨视位校准（平面通道 + 孔通道的联合修正）"),
    ("vision.stitch.anchor_radius_ratio", "基准孔锚的半径相对差门限"),
    ("vision.stitch.anchor_tol_mm", "基准孔锚的匹配门限（mm），比普通重叠更严"),
    ("vision.stitch.board_try_frames", "3.2 里「板在场」的检测帧数"),
    ("vision.stitch.c_min_batches", "反解手眼旋转误差至少要几个样本"),
    ("vision.stitch.extrap_max_deg", "用 G(T) 外推的最大姿态差（deg），超过就不预测"),
    ("vision.stitch.extrap_max_mm", "用 G(T) 外推的最大位置差（mm）"),
    ("vision.stitch.grade_residual_deg", "6 参数分级的残差门槛（度）"),
    ("vision.stitch.max_batches", "平面样本最多保留多少批（超出丢最旧的）"),
    ("vision.stitch.min_overlap", "最少重叠孔数（3 个才能定面内刚体）"),
    ("vision.stitch.ok_mm", "留一验证残差放行线（mm）"),
    ("vision.stitch.overlap_tol_mm", "重叠孔匹配门限（mm）"),
    ("vision.stitch.radius_tol_ratio", "半径一致性相对差门限（斜视会让半径系统性变大）"),
    ("vision.stitch.warn_mm", "留一验证残差报警线（mm），超过提示但不阻断写入"),
    ("vision.target", "棋盘格标定板（单相机 PnP 与内参标定共用）"),
    ("vision.target.board_margin_mm", "【产线不调用】板区排除窗口的外扩量（mm）；点识别已改成按工作面定义域外排除"),
    ("vision.target.board_thickness_mm", "板厚度（mm）：目标点在板正面，解到板背面时要补偿"),
    ("vision.target.cols", "标定板列数（内角点数 − 1）"),
    ("vision.target.rows", "标定板行数（内角点数 − 1）"),
    ("vision.target.square_mm", "单个格子边长（mm）"),
    // ---------------- ui ----------------
    ("ui", "可视化前端"),
    ("ui.trace_enable", "过程快照（18 阶段）落盘开关；关掉后 3.2 的输出与结果逐字不变"),
];

/// 取某个键的说明：先精确匹配，再按前缀由长到短兜底（组说明）。
pub fn hint(path: &str) -> &'static str {
    if let Some((_, h)) = HINTS.iter().find(|(k, _)| *k == path) {
        return h;
    }
    // 前缀兜底：`a.b.c.d` 找不到就试 `a.b.c`、`a.b`
    let mut cut = path.len();
    while let Some(pos) = path[..cut].rfind('.') {
        cut = pos;
        let prefix = &path[..cut];
        if let Some((_, h)) = HINTS.iter().find(|(k, _)| *k == prefix) {
            return h;
        }
    }
    ""
}

/// 说明表里登记过的全部键（组键 + 叶子键）。
///
/// 与 [`hint`] 的区别：`hint` 带前缀兜底，查不到就退到所属分组的说明，所以
/// **它永远非空**——用它做"配置键是否都有说明"的判据，新增键会被兜底掩盖。
/// 本函数只回答"登记过哪些键"，供一致性测试直接比键集合，能同时发现
/// "新增配置键忘了写说明"与"说明表里留着配置中已删的键"两类漂移。
pub fn keys() -> impl Iterator<Item = &'static str> {
    HINTS.iter().map(|(k, _)| *k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_and_prefix_lookup() {
        assert!(hint("execution.global_scale").contains("速度倍率"));
        // 前缀兜底：未登记的深层键落到所属分组
        assert!(hint("vision.camera.depth.some_new_key").contains("深度流"));
        assert_eq!(hint("no.such.key"), "");
    }

    /// 表里不能有重复键：重复会让"精确匹配"取到先写的那条，后写的白写。
    #[test]
    fn keys_are_unique() {
        let mut keys: Vec<&str> = HINTS.iter().map(|(k, _)| *k).collect();
        keys.sort_unstable();
        let n = keys.len();
        keys.dedup();
        assert_eq!(n, keys.len(), "说明表里有重复键");
    }
}
