# 附录 H：由复杂工序生成轨迹的程序改造方案

> **文档定位**：本附录是"把工序文件从'点位表 + 两段式'升级成'显式工序序列 + 可表达形状/速度的段'"的**唯一设计依据**。
> 与现有文档的关系：
>
> | 现有内容 | 本文的关系 |
> |---|---|
> | 附录 F §5.3 / §5.4（工序文件 schema 2、每目标两段式） | **被本文 §2 取代**（schema 3：`points[]` + `steps[]`） |
> | 附录 F §5.5（后处理与手工规划同一套） | **保留并扩展**：从"后处理同一套"扩到"段循环同一套"（§3） |
> | 附录 F §5.6（孔的面高 `z_mm` + 局部法向进目标位姿） | **保留并加强**：工作面口径见 §2.2，`z_mm`/`normal` 必须参与 |
> | 附录 G §10.11（尺度误差） | 与本文 §1.3 的"路径精度不是短板"结论互证 |
> | HANDOFF §2.2 第 9 条（工序/视觉单测缺失） | 由本文 §8.4 的单测矩阵补上 |
>
> **文档日期**：2026-11-25（DOC-20261125）。**状态**：设计定稿，代码未实施。

---

## 0 摘要

### 0.1 一句话

> 现在"工序 → 轨迹"与"手工规划 → 轨迹"是**两条平行实现**，前者只能表达"点 + 抬升 + 进给"，
> 后者能表达形状与速度但只认终端问答。本次改造把**接入点从"问答层"下移到"段循环层"**：
> 手工规划与工序生成各自产出一份 `Vec<SegmentPlan>`，共用同一套校验 / 拼接 / 时间律 / 后处理 / 落盘。
> 结果是**工序表达力大幅提升、两条实现合并、代码量净减**。

### 0.2 结论表（改什么 / 为什么 / 代价 / 验收）

| 域 | 改什么 | 为什么（证据） | 代价 | 验收 |
|---|---|---|---|---|
| **工序文件** | schema 3：`points[]` + `steps[]` 取代 `targets[]` + 2N+2 | 一个点要能做多道工序；连续路径无法用"每点两段"表达 | +180 行结构体 | **schema 2 直接拒读**（不迁移）；`steps` 引用完整性校验 |
| **接口** | `SegmentPlan` + `execute_segments` + `SeamPolicy`（S1） | spec→stdin 只能表达"被问的问题"；错误只回 `Ok(false)`（§1.4） | +120 / `interactive.rs` −80 | 同一 spec 前后产物**逐位一致** |
| **轨迹方程** | 新增 `Goto` / `Arc3` / `Path` / `Helix` / `SurfaceCurve` / `TrackNormal` | 现有方程是"形状驱动"，`t=1` 不落在给定点上（§4.1） | +250 | 端点回验 ≤0.01mm |
| **采样** | `free_pose_samples`（固定 200）→ `free_pose_step_mm`（0.5）+ `max_samples` | 长段被压到 2.5mm/点、短段浪费 201 点（§4.4） | ±40 | 点数 = `ceil(L/step)`，顶点强制 |
| **速度控制** | 段级速度上限 + 夹加速度；自建 `SCurve`；`TimeLaw::JointArc/CartArc` | 现有 S 曲线在低速区算错（复刻峰值 543×v、449 反向步，§5.1） | +250 | 三档速度峰值 = 目标；匀速段 ±2% |
| **校验** | 端点回验 / 关节加速度 / 安全门 / 实测速度 / 引用完整性 | 现在**没有任何加速度校验**；拼接失败静默降级（§6、§8） | +150 | 见 §8 清单 |
| **问答层** | 7 处手写选项循环 → `pick`；EOF 策略显式化 | `ask_next` 的 EOF = "结束并保存"→ 静默半截轨迹（§9.2） | **−60~80** | EOF 用例必须报错 |
| **删除** | `work.rs` 两段式 / TSP / `straight_poses` / `time_param_to_joints` | 被 §2~§5 取代 | **−460** | 编译 + A/B |

### 0.3 本轮讨论中**已确认不做的**

| 不做 | 原因 |
|---|---|
| R22 建议 7（`trait AnswerSource` 重写 40 个问询点） | 用户决定保持 stdin；且 §9.1 的 7 处收敛能用 −70 行拿到大部分收益 |
| 改成进程内预取队列 | 可选，P4 之后再评估；不影响本次任何设计 |
| 段内混合时间律 | 会让 `points[].t` 语义复杂化；用"一段装整条路径"代替 |
| `dwell` 作为独立 op | 停顿只允许段末（用户定），用各 op 的 `dwell_*` 字段表达 |

### 0.4 术语

| 词 | 含义 |
|---|---|
| **op（工序原语）** | 一条工艺动作的语义描述（接近 / 扫掠 / 圆弧 / 螺旋…），见 §2.2 |
| **段（segment）** | schema 3 轨迹文件里的一段连续运动，有独立 `mode` / `keys` / `points` / `wait` / `automode` |
| **关键点（key）** | 段的控制点（方案 1~4 逐点下发），由 RDP 从原始 IK 点里挑出 |
| **时间律（TimeLaw）** | 一个段内部"位移 → 时间"的映射：关节弧长 S 曲线 / 笛卡尔弧长 S 曲线 |
| **拼接（merge）** | 两段在关节空间用圆角连成一段，接缝两侧各裁掉一部分点 |

---

## 1 现状与问题

### 1.1 两条平行的生成链

```
工序文件 ──work.rs::run()──→ 两段式展开(2N+2) ─→ straight_poses ─→ time_param_to_joints ─┐
                                                                                         ├→ finalize ─→ 落盘
手工规划 ──interactive::run()─→ 问答 ─→ 方程库 ─→ generate_trajectory ─→ IK ─→ arc_resample ─┘
```

两条链只在**最后一步**（`finalize`：RDP → 时间律 → 滤波 → 校验 → automode）汇合（附录 F §5.5）。
这意味着：

- 形状能力只有手工侧有（`work.rs` 只会走直线 + 姿态 slerp，`straight_poses`）；
- 速度能力只有工序侧有（`time_param_to_joints` 恒速 + `skip_resample`）；
- 两边的"匀速"与"形状"永远不能同时用。

### 1.2 现有工序文件的表达力边界

`schema 2` 的 `targets[]` 每个点只能带：`u/v/z/h/yaw/wait/action/feed_v/feed_offset`。
它无法表达：

| 需求 | 现有限制 |
|---|---|
| 弧线 / 圆周 / 轮廓 | 只能拆成密集点，每点两段 → 变成"点动" |
| 连续贴面路径（不抬刀） | 每目标必抬 `approach_mm`，结构上做不到 |
| 一个有**多道工序** | 一个点只能在 `targets[]` 出现一次 |
| 姿态扫掠 / 绕法向自旋 / 刀轴倾角 | 只有常量 `yaw_deg` + 两姿态 slerp |
| 进刀方向 | 恒沿法向 |
| 斜向进给 | 深度只有"沿法向一维"（`h_mm`），没有 `feed_dir`；斜向只能靠 `h` 近似 |

### 1.3 实测数据：路径精度不是短板

对现场那份 `work_traj.json`（76 目标）的统计：

| 指标 | 实测 |
|---|---|
| 段数 / 伺服点 / 计划时长 | **154 段 / 27 642 点 / 524.2 s** |
| 其中运动 / 停留 | **220.2 s / 304.0 s**（停留 **58%**，进给前 152 s + 进给后 152 s，全部来自 `settle_s=2.0`） |
| 规划-设计曲线偏差 | 每段 **max 0.11 ~ 0.50 mm**（生成日志） |
| 方案分布（`automode`） | `5`:123 / `4`:10 / `2`:12 / `1`:1 / `none`:8 |
| 同一 20mm 进给的键点数 | **6 ~ 65**；对应推荐方案 **4 / 5** 漂移 |
| 首段 495mm | 关节步长保护**放弃抽稀**（620 keys）→ `automode = none` |
| 抬回+平移段内折角 | 速度剖面**单峰、拐角处不减速**（拐角在 14% 路径处速度仍是峰值 92%） |

三条结论：

1. **几何插值不是瓶颈**：偏差已被压到 0.1~0.5mm，而绝对误差头号项是尺度 4.7%（400mm 处 19mm，附录 G §10.11）——差 1~2 个数量级。
2. **节拍瓶颈在停留**：304s/524s。改造插值最多影响 0.4%。
3. **方案推荐不稳定**：同一物理动作，因键点数从 6 变 65 就换方案——这是"键点层没有语义"的直接后果。

### 1.4 接口选型：S0 / S1 / S2

| 路线 | 做法 | 代码量 | 致命问题 |
|---|---|---|---|
| **S0** 保持 spec→stdin | 新增"op → spec 问答序列"翻译器 | **≈ +640**（其中 ~210 行纯胶水） | 速度/时间律**无法表达**；EOF 当"结束保存"（§9.2）；产物 `source` 写死 |
| **S1** 接入段循环层 ✅ | op 展开为 `Vec<SegmentPlan>`，共用执行层 | **≈ +60，删 460 → 净 −20** | 需一次"行为不变"的重构（有 diff 验收） |
| **S2** AnswerSource | 重写 40 个问询点 | +240 且仍要养两条实现 | 只解决"谁来答"，不解决"能问出什么" |

**选 S1。** 论证见 §3.1 与 §10。S2 的"7 处循环收敛"（净 −70）作为独立小步在 P0 做（§9.1）。

---

## 2 工序文件改造（schema 3）

### 2.1 文件结构

```jsonc
{
  "schema": 3,
  "plane": {                                  // 不变（建系结果 + 跨视位样本 + calib）
    "plane_id": "p20261120_184131",
    "t_b_p": [x_mm, y_mm, z_mm, qx, qy, qz, qw],
    "basis": "board", "n_axis": "outward",
    "stats": { "frames": 20, "spread_mm": 0.31, "spread_deg": 0.08, "rms_px": 0.65 },
    "created": "2026-11-20 18:41:31 +08:00"
  },
  "tool_id": 1,
  "defaults": {                               // 全局默认，可被每条 step 覆盖
    "approach_mm": 20.0,
    "lift_mm": 0.0,
    "v_mm_s": 100.0,
    "feed_v_mm_s": 10.0,
    "settle_s": 0.2,
    "fallback_mode": 5,
    "tool_axis_source": "feed"
  },
  "points": [                                 // 点位表（唯一真源）
    { "id": "h1", "u_mm": -48.646, "v_mm": -67.341, "yaw_deg": 0.0,
      "z_mm": 0.0, "normal": [0,0,1],          // 工作面相对**工作基准面**的高度 + 局部法向（参与位姿）
      "source": "hole:h1", "note": "孔 r=2.12" }
  ],
  "steps": [                                  // 有序工序（取代 2N+2）
    { "op": "approach", "point": "h1", "depth_mm": 0.5,
      "feed_v_mm_s": 8.0, "dwell_above_s": 0.3, "dwell_feed_s": 0.5 },
    { "op": "sweep", "point": "h2", "height_mm": 5.0,
      "v_mm_s": 30.0, "lift_mm": 0.0, "dwell_end_s": 0.2 },
    { "op": "arc", "point": "h3", "radius_mm": 10.0, "angle_deg": 360.0, "v_mm_s": 20.0 },
    { "op": "home" }
  ],
  "holes": [ /* 视觉识别原始孔表，保留 */ ],
  "anchors": [ /* 基准孔真值表，保留 */ ]
}
```

**三条硬规则**（沿用 `deny_unknown_fields` 的风格）：

1. **未知键 = 解析失败**（整份拒跑，不静默回落默认值）；
2. **`steps[].point` 必须能在 `points[]` 里找到**，找不到即拒跑（不猜"最近点"）；
3. **`steps[]` 为空 = 非法**（不再有"从 targets 自动展开"的运行时回落；schema 2 直接拒读，见 §2.6）。

### 2.2 op 目录

统一约定：

- **两个面必须分清**：`T_b_p` 定的是**工作基准面**（建模坐标系 `p` 系）；**工作面** = 工件实际表面，
  在 `p` 系里由 `points[].z_mm` 给出（沿该点局部法向 `normal` 的高度）：
  `P_work = (u, v, 0) + z_mm · n`。**本文所有"按面"一律指工作面**（压装/接触的物理基准），不是基准面。
- `n` = 该点局部外法向（`points[].normal`，缺省 `[0,0,1]`，`n_axis = outward`）；
- **进给深度按工作面**：深度面 = `{ x | (x − P_work)·n = −depth }`；
- 上方点 = `P_work + approach_dir · approach_mm`；
- 默认姿态 **工具 +Z 沿 `feed_dir`**（`tool_axis_source: feed`），与现有 `target_pose` 的 `Rz(yaw)·Rx(π)` 在 `feed_dir = −n` 时**逐位一致**；
- `T` = 过渡段（笛卡尔直线，默认拼接）；`D` = 段末停顿边界。

> **`z_mm` 为什么必须参与位姿**：现场 76 个点里 73 个 `z_mm` 非零（−96.44 ~ 0），这不是脏数据，
> 而是**工作面就在基准面下方 50~96mm**（建系时板在上方当锚）。忽略 `z_mm` 会让工具停在离工件
> 50~96mm 的空中——比"用错法向"严重得多。附录 F §5.6 的公式（`位置 = (u,v,0) + (z+h)·n`）**继续有效**。

| op | 参数 | 段展开 | 现成 spec 能否表达 |
|---|---|---|---|
| **`approach`** 接近 | `point, depth_mm, feed_dir(默认 −n), approach_mm, approach_dir(默认 −feed_dir), feed_v_mm_s, lift_mm, dwell_above_s, dwell_feed_s` | ① 过渡 → 上方点 `P_above = P_work + approach_dir·approach_mm`（`next=separate`，`wait=dwell_above_s`）<br>② 进给 `P_above → P_fed`（`P_fed` = 从 `P_above` 沿 `feed_dir` 的射线 ∩ 深度面；`CartArc`，`separate`，`wait=dwell_feed_s`）<br>③ 抬起 `P_fed → P_fed + n·lift_mm`（`lift_mm=0` 时不生成；`next=merge`） | ❌ 缺 `Goto` |
| **`sweep`** 扫掠 | `point, height_mm, v_mm_s, lift_mm, dwell_end_s` | ① 竖直调整到 `height_mm`（`JointArc`；起点已在该高度时省）<br>② 在 `height_mm` 高度沿工作面平移到本点（`CartArc`，`separate`，**不经安全门**）<br>③ 抬起（`merge`） | ✅ 定高贴面（`height_mm` 全程不变）<br>⚠️ ② 仍是直线，不是曲面等距曲线（要 `SurfaceCurve`，P3）；撞不撞由 `height_mm` 决定 |
| `retract` 抬刀 | `point(可省), height_mm` | 1 段（`T`，`merge`） | ✅ 需 `Goto` |
| `arc` 圆周 | `point, radius_mm, angle_deg, v_mm_s` | 1 段（`CartArc`） | ⚠️ 现 `Arc` 是形状驱动，`t=1` 不落在给定点 → 需 `Arc3` |
| `helix` 螺旋 | `point, radius_mm, pitch_mm, turns, v_mm_s` | 1 段 | ❌ 缺 `Helix` |
| `raster` 栅格 | `pitch_mm`（自动排版，可省 `points`）、`points[], height_mm, v_mm_s, lift_mm, dwell_end_s` | ① 起点过渡 ② **1 段复合路径**（`path_fn` 尖角，换向在段内） | ✅ `Path`（P5） |
| `contour` 轮廓 | `points[], fillet_mm, height_mm, v_mm_s, lift_mm, dwell_end_s` | ① 起点过渡 ② **1 段复合路径**（`path_fn` 真圆弧圆角，C1） | ✅ `Path`（P5） |
| `home` 回位 | `pose_id` 或关节角 | 1 段（`joint + cartesian=true`） | ✅ **必须是 `steps[]` 最后一步**（展开到它即停，后面还有步骤会被直接拒绝） |

**明确不做**：`probe`（慢速接触，依赖力/电流，EXP-14 未做）、`pause`（执行端没有"等确认"）。

### 2.3 op → 段的展开不变量

这四条是"不许违反"的，写进 `op_expand` 的断言：

1. **进给/扫掠段永远是 `link = Separate`**——它们的末端是工艺点，**不能**成为拼接的被裁剪侧（`merge` 会裁掉 50% 的点）；
2. **抬起段与下一 op 的过渡段可以 `merge`**，但被拼接的段长必须 > `2 × 预期裁剪量`（`max_trim_ratio × 点数`），否则禁拼；
3. **停顿只挂在"结束的段"上**（`next = separate/finish`），`merge` 的段不产生 `wait`；
4. **`lift_mm = 0` 时 ③ 段不生成**，此时下一 op 的过渡必须直接从 `P_fed` 出发（高度约束见 §2.4）。

段数上界：`N × 3 + 1`（N 个 approach）+ 安全门插入的绕行段。

### 2.4 高度约束的反向传播（已被 `sweep` 的定高贴面取代）

> **实现口径（2026-11-26）**：`sweep` 已改成"定高贴面"——从当前位置沿法向竖直调整到 `height_mm`，
> 再在该高度沿工作面平移到本点（§2.2）。**不再要求上一 op 的 `lift_mm` 恰好等于 `height_mm`**：
> 高度差由 sweep 自己的竖直调整段吃掉，扫掠本体全程停在 `height_mm`。
> 本节保留作设计推导与 `retract` 的显式高度约定：只有"想让两段连续拼接、不留竖直折角"时才需要参考。

`sweep` 要求"起点高度 = 本 op 的 `height_mm`"。若上一 op 的抬起高度不同，**必须反向修改上一 op 的 `lift_mm`**：

```
for k in 0..steps.len():
    if steps[k].op == sweep:
        want = steps[k].height_mm
        prev = steps[k-1]
        if prev.op == home || k == 0:
            error("扫掠的首段必须是 retract 或已在上方的 op")
        prev.lift_mm = want            // 覆盖默认值
```

三个失败分支必须**显式报错**（不许猜）：

| 情形 | 处理 |
|---|---|
| 上一 op `lift_mm = 0` 且终点在面内 | 报错，提示插入 `retract` |
| 上一 op 的 `lift_mm` 已被其它约束占用（避让）且 ≠ want | 报错，列出冲突 |
| 上一 op 是 `home`（还没进工作区） | 报错 |
| **`home` 之后还有步骤** | **报错**：`home` 是收尾动作，`expand` 到它就 `break`，后面的步骤不会执行 |

### 2.5 `points[]` 由 `3.2` 从 `holes[]` 自动提拔

```
3.2 落盘（holes 合并完成）
  ├─ 匹配：新 holes 与已有 points 用 overlap_tol_mm(2) + radius_tol_ratio(0.35) 配对
  ├─ 命中 → 就地更新 u/v（坐标会因多帧加权而微变），**id 不变**、`source` 不变
  ├─ 未命中 → 追加 points，`id = h<递增序号>`
  └─ 打印：新增 N / 更新 M
清空 holes（"只保留本批"）→ points 一并清空重建，**所有 id 重新分配**
  → 若 `steps[]` 非空 → 打印醒目警告，生成时拒跑（不静默重映射）
```

**id 只增不改、不回收**——这是 `steps[]` 引用 id 而不是复制坐标的全部价值：
多批识别会更新坐标，但 `steps` 一行都不用改。

**`z_mm` / `normal` 必须随 `points[]` 一起提拔并参与位姿**（§2.2）：它们是"工作面相对基准面"的几何，
丢任何一个，深度与姿态都会落错位置。`3.2` 提拔时**不允许**为了省事填 0 / `[0,0,1]`——深度流不可用时
保持"相对基准面"的旧口径（`z=0`、`n=[0,0,1]`），但要在落盘摘要里**明确打印**
"本批 N 个点无面高数据，按基准面处理"，让现场知道这批点没吃到深度。

### 2.6 旧文件：**不迁移**，schema 2 直接拒读

按 R20-11 的"新线不背历史包袱"：`schema 2` 的 `targets[]` 既不做运行时回落，也**不提供迁移器**。

```
ProcessFile::load()
  ├─ schema == 3 → 正常
  ├─ schema == 2 → bail!("工序文件是 schema 2（已废弃）：请按附录 I §2.1 重建；
  │                       points[] 由 3.2 重新识别生成，steps[] 手工填写")
  └─ 其它       → bail!("不支持的 schema")
```

**现场那份 76 点的 `process_targets.json` 由用户手工重生成**：`3.2` 重新识别 → `points[]`
（含 `z_mm` / `normal`）→ 手工填 `steps[]`。不做自动转换，三个理由：

1. `targets[]` 的 `h_mm` / `action` / `wait` 在 v3 里被拆到 `steps[]` 的不同字段，自动转换只能**猜**工艺意图
   （`action = press` 该给多少 `depth_mm`？）；
2. 迁移器要维护一版，却只被用一次；
3. 一次性手工重建，正好让现场重新核对"每个点到底要做什么"。

---

## 3 工序-轨迹接口改造（S1）

### 3.1 三条入口与一个执行层

```
                        ┌─ 4.1 手工规划（问答）──────┐
问询层（prompt）────────┤   select_mode/方程/next/wait │
                        └──────────────────────────┘
                                     │ 产出
                                     ▼
                        ┌──────────────────────────┐
工序文件 v3 ──op 展开──→│      Vec<SegmentPlan>     │──→ execute_segments() ──→ 落盘
（4.4 / --internal-op）  └──────────────────────────┘        │
                        spec_traj.json ──子进程+stdin──→ 原样保留（不进这一层）
                                                             ▼
                                          verify → 拼接 → finalize → automode
```

**关键**：`spec_traj.json` 通道**完全不改**（仍是子进程 + 全灌 stdin，产物 `planning_traj.json` + `source="planning"`）。
`op` 入口是**新增**的第三条路，产物 `work_traj.json` + `source="process"`。

### 3.2 三个新类型

```rust
pub struct SegmentPlan {
    pub raw: Vec<[f64; 6]>,               // 已 IK 的关节点（rad）
    pub design: Option<Vec<Isometry3>>,   // 设计位姿曲线（偏差统计用）
    pub modes: Vec<String>,               // ["free_pose"] / ["joint"]
    pub time_law: TimeLaw,                // §5.4
    pub link: Link,                       // Merge / Separate（由调用方定，不问）
    pub wait: Option<f64>,                // 段末停顿（秒）
    pub label: String,                    // "op 3 进给段"——错误定位与日志
}

pub enum SeamPolicy { Degrade, Abort }

pub fn execute_segments(
    parts: Vec<SegmentPlan>, cfg: &AppConfig, policy: SeamPolicy,
) -> anyhow::Result<Vec<SegmentOut>>;
```

| 调用方 | `SeamPolicy` | 理由 |
|---|---|---|
| `interactive::run`（手工） | `Degrade` | 保留现场习惯（拼接失败 → 改分段 + 1.0s 停顿），行为逐位不变 |
| `op_run`（工序） | **`Degrade`** | 一处接缝过不去不该让整份工序重来；降级后几何仍首尾相接，只是接缝不圆滑 + 1.0s 停顿 |

### 3.3 `op_run` 的八步

```
1) ProcessFile::load_v3          严格白名单 + deny_unknown_fields
2) 高度反向传播                  §2.4，冲突即报错
3) 安全门                        §6，相邻过渡段 vs 面+10mm
4) op 展开                       Vec<SegmentPlan>（§2.3 的四条不变量）
5) 构造 + IK                     trajectory_lib 纯构造器 → generate_trajectory（§4.4 自适应）→ map_poses_to_joints
6) execute_segments(.., Degrade) 复用 verify / 拼接 / finalize / automode
7) save_traj(work_traj_json, source="process")
8) 逐段摘要                      label / 段数 / 时长 / 实测速度（行程÷时长）
```

第 8 步的"实测速度"是**便宜的验收手段**：进给段 `行程/时长` 必须等于 `feed_v_mm_s` ±2%。

### 3.4 入口

| 入口 | 说明 |
|---|---|
| 菜单 `4.4 工序 op 预演` | 进程内跑 `op_run`，不落 spec 文件 |
| `arm_app.exe --internal-op` | 跳过一级菜单直达 `op_run`（给脚本/回归用） |
| `--dump-spec` | 只把展开后的**等价 spec 序列**打印出来，不执行 |

`--dump-spec` 保住了"给出与 `spec_traj.json` 一致的序列"这个诉求，但把它降级成**可读的日志**，而不是执行通道——出问题时对着段摘要查，比一口 2500 行 stdin 好查一个数量级。

### 3.5 现状 spec 通道的九个问题（改造后仍存在，但只影响 spec 这一条路）

| # | 问题 | 证据 |
|---|---|---|
| 1 | 表达力错配（速度/时间律/采样不是"问题"） | `build_steps` 逐题对齐 |
| 2 | **EOF 语义不统一**：`select_plan_mode`→Quit、`select_mode`→free_pose、**`ask_next`→Finish（保存）**、方程→取消 | §9.2 |
| 3 | 错误只回 `Ok(false)`；`Menu::run` 把 Err 吞成 `[失败]` | `menu.rs:80` |
| 4 | 产物路径/`source` 写死 | `src/planning/interactive.rs:269` |
| 5 | 拼接失败静默降级 + 1.0s 假停顿 | R26-30/31 |
| 6 | 单段失败 → 批处理 `bail!`，228 段全废 | `interactive.rs:202-208` |
| 7 | 无进度、无超时（`child.wait()` 干等） | `spec_import.rs:357` |
| 8 | 父子各读 `current_state.json`（每次运动都被覆盖） | — |
| 9 | 不可单测 | — |

> 结论：spec 通道适合"人手工描述一条轨迹"，**不适合程序批量生成工序**。这也是选 S1 的理由。

---

## 4 轨迹方程改造（形状）

### 4.1 现有方程库的边界

`trajectory_lib`（4 个位置方程 + 2 个姿态方程）是**形状驱动**的：

| 方程 | 参数 | `t=1` 落在哪 |
|---|---|---|
| `Hold` | — | 起点 |
| `Line` | 方向 + 距离 | 起点 + 方向×距离（**不是给定点**） |
| `Polyline` | 逐段方向 + 距离 | 逐段累加 |
| `Arc` | 切向 + 径向 + 半径 + 角度 | 由四参数算出（**不约束终点**） |
| `Rot::AxisAngle` | 轴 + 角度 | 起姿态 × 旋转（**不约束目标姿态**） |

手工模式没问题（"方程走到哪算哪"），**工序不接受**：点位是硬约束。
所以接入时必须做"点位 → 形状参数"的**反解 + 终点回验**，否则每段都带一个系统性终点误差。

### 4.2 新增闭包

| 闭包 | 类型 | 参数 | 解决什么 | 优先级 |
|---|---|---|---|---|
| `Goto` | pos + rot | `xyz_mm` / `rpy_deg` | 绝对点对点（lerp + slerp）→ 末端不再依赖相对链 | **P0** ✅ `goto_fn` |
| `Path` | pos | 折线顶点 + `fillet_mm` | 一段装整条连续路径（扫掠链 / 轮廓 / 安全绕行），按弧长参数化、顶点可强制采样 | **P5** ✅ `path_fn` |
| `Arc3` | pos | `p_start, p_mid, p_end` | 端点约束的弧：圆角、圆周、绕行 | **P5** ✅ `arc3_fn` |
| `Helix` | pos | `axis, R, pitch, turns` | 螺旋下刀 / 攻丝 | **P5** ✅ `helix_fn` |
| `SurfaceCurve` | pos | `p0, p1, offset` | 曲面等距扫掠（依赖 `WorkSurface`） | P3 ⏳ 未做 |
| `TrackNormal` | rot | `tilt_deg, mode` | 姿态沿路径跟法向 / 切向 | P2 ⏳ 未做 |

`RotEquation` 的签名已经是 `Fn(t, pos) -> UnitQuaternion`，所以 `TrackNormal` **不需要改架构**。

### 4.3 反解与回验（工序路径的硬要求）

每个段构造完之后，**必须**断言：

```rust
ensure!((fk(q_end).translation - target.translation).norm() < 0.01e-3);   // 0.01mm
ensure!((fk(q_end).rotation * target.rotation.inverse()).angle() < 0.01f64.to_radians());
```

手工链条不接受这条（它是"形状优先"）；工序链条**必须**有（它是"点位优先"）。

### 4.4 自适应弧长采样

把 `planning.free_pose_samples: usize`（固定 200）换成：

| 配置 | 默认 | 说明 |
|---|---|---|
| `free_pose_step_mm` | **0.5** | 设计位姿的弧长步距 |
| `free_pose_min_samples` | 16 | 短段保底 |
| `free_pose_max_samples` | 2000 | 长段上限（防 5m 路径生成 1 万点） |

两遍法（复用现有 `resample_poses_by_arc`，改动集中在 `generate.rs`）：

```
第 1 遍：t 均匀采 1024 点 → 位置弧长 L（L≈0 时改用姿态角弧长）
第 2 遍：N = clamp(ceil(L/step), min, max)
        → 采 N×8 稠密 → resample_poses_by_arc(稠密, N+1)
```

**必须保留"顶点强制采样"**：`Path`/`Polyline` 的折角若落在两个采样点之间，会被弦切掉最多 `step/2`（0.5mm 步长 → 0.25mm，"扫到这一点"就偏了）。做法：方程返回一组"必须包含的 t 值"，采样器并入输出（去重、排序）。

效果（按现有 76 目标估算）：全链 ≈ 8m 路径 → **约 16k 个位姿**（现在固定 201/段 ≈ 45k），规划时间从 ~3min 降到 **~60s**；同时最长那段从 2.5mm/点细化到 0.5mm。

### 4.5 单位与坐标系（改这里之前先看）

| 层 | 单位 / 坐标系 |
|---|---|
| 工序文件 | mm / 度；工作面系 `p` |
| 方程闭包 | **米 / 弧度**；工具空间（`tool.to_tool`）或基座系 |
| IK 输入 | 米 / 弧度；法兰系（`to_flange`） |
| `keys[].pose_mm_deg` | mm / 度；法兰系（落盘时 ×1000） |
| `TimeLaw::CartArc` 的 v/a/j | mm/s / mm/s² / mm/s³（配置里是 mm 单位） |

**`yaw` 的绕轴随 `tool_axis_source` 变**：`feed` → 绕 `feed_dir`；`normal` → 绕 `n`。
（**实现现状**：`tool_axis_source` 只进字段白名单校验，姿态一律 `R_n·Rz(yaw)·Rx(π)`，见 §4.6。）

### 4.6 `op` 与轨迹方程的对应关系

`steps[]` 的每个 op 展开后，位置都来自 `planning/trajectory_lib.rs` 的**同一套构造器**
（`t ∈ [0,1]` → 绝对位置，米），再统一转法兰、逐点 IK。这张表是"改某个 op 的形状时该看哪段数学"的索引：

| op | 展开段 | 位置生成 | 姿态 | 时间律 |
|---|---|---|---|---|
| `approach` ① | 过渡到上方点 | `goto_fn`（lerp + slerp） | 该点 `R_n·Rz(yaw)·Rx(π)` | `JointArc` |
| `approach` ② | 上方 → 深度面（射线 ∩ 深度面） | `goto_fn` | 同上 | `CartArc{feed_v}` |
| `approach` ③ | 竖直抬 `lift_mm` | `goto_fn` | 同上 | `JointArc` |
| `sweep` ① | 沿法向竖直调整到 `height_mm` | `goto_fn` | 起点姿态 | `JointArc` |
| `sweep` ② | `height_mm` 高度平移到本点 | `goto_fn` | 该点 `R_n·Rz(yaw)·Rx(π)` | `CartArc{v}` |
| `retract` | 沿法向抬到 `height_mm` | `goto_fn` | 该点姿态 | `JointArc` |
| `arc` 过渡 | 到圆上起点 | `goto_fn` | `rot_b` | `JointArc` |
| `arc` 圆弧 | 三点定弧（起点 / 半程 / 终点） | **`arc3_fn`** | `rot_b` | `CartArc{v}` |
| `helix` 过渡 | 到螺旋起点 | `goto_fn` | `rot_b` | `JointArc` |
| `helix` 螺旋 | 轴 + 径向 + 半径 + 螺距 + 圈数 | **`helix_fn`** | `rot_b` | `CartArc{v}` |
| `raster` / `contour` | 起点过渡 + 复合路径 | `goto_fn`（过渡）+ **`path_fn`**（圆角 C1 + 顶点强制采样） | 首点姿态 | `CartArc{v}` |
| `home` | 关节空间余弦缓动 | `joint_line`（**不经 IK**） | — | `JointArc` |
| 自动回起点 | 同 `home` | `joint_line` | — | `JointArc` |

**三条共同约束**

1. **几何与时间分离**：上表的构造器只给形状；`TimeLaw` 只在同一条 IK 折线上按弧长反查（红线 §12-5）。
2. **姿态只有一种来源**：`R_n·Rz(yaw_deg)·Rx(π)`（工具 +Z 朝工件内侧）。`yaw_deg` 绕该点法向转；
   `tool_axis_source` 目前**只被校验、不参与计算**。
3. **唯一不经 IK 的段是 `home` / 自动回起点**（关节空间 PTP），它们没有"设计位姿"可比。

> `PosEquation::Goto` / `RotEquation::Goto`、交互菜单、`spec_traj.json` 里的 `goto` 全部走同一个 `goto_fn`；
> 新增形状时按"加构造器 → 改 §4.6 表 → 在 op 展开里换调用"三步走，别再在 op 里手写插值。

---

## 5 速度控制改造（时间律）

### 5.1 现有 S 曲线的三处缺陷（已复刻验证）

`ScalarSCurveProfile::plan`（外部 crate `robot_behavior`（不在本仓库））的三段判据：

```
d2 = 2a³/j² ；d1 = v(a/j + v/a)
δ < d2 → Short ；δ > d1 → Cruise ；否则 → NoCruise
```

| # | 缺陷 | 后果 | 复刻证据（v/a/j 均为关节单位） |
|---|---|---|---|
| ① | `Short` 分支**完全不看 `v_max`** | 短段按"纯 jerk"跑，速度上限失效 | v=0.06 时 δ=0.02/0.05 → 峰值 **2.10× / 3.87× v** |
| ② | `Cruise` 分支隐含要求 **`v > a²/j`**，否则 `t2 = v/a < t1 = a/j` 相位错乱 | 位置回退 / 跳变，`check_step_velocity` 必拒 | v=0.06、δ=0.12 → 峰值 **543× v**、**449 个反向步**、非单调 |
| ③ | 判据**顺序错**：先判 `δ < d2`；低速时 `d1 < d2`，`δ > d1` 先命中 → "v 优先"被送进 `Cruise` | 就是 ② 的触发路径 | `d1=0.0090 < d2=0.0794` |
| ④ | `Short` 的恒加速相写成 `t < 3t1`（时长 **2t1**，应为 **t1**） | 位移/端点/C1 都对，所以一直没暴露；但**速度峰位置偏前、加速段中途减速一次** | 与标准 4 相 `δ = 2jt1³` 对比 |

**为什么现场一直没出事**：`global_scale = 0.2` 时 `v = 0.5236 > a²/j = 0.3158`，刚好在"能用"的一侧，余量只有 1.66×。

**配置层的隐形红线**：

> **`planning.joint_jerk_bound > a_base² / v_base = 12.566² / 2.618 ≈ 60.3`**
> （与 `global_scale` **无关**；当前配置 100，余量 1.66×）

低于 60 时，**现在**的过渡段 S 曲线就会坏。这条应写进 `AppConfig::validate()`。

### 5.2 自建 `SCurve`（替换 `robot_behavior::joint_s_curve`）

**依赖面**：`joint_s_curve` 全仓只有 **2 个调用点**——`src/planning/resample.rs`（全局重采样）与 `src/planning/interactive.rs:418`（`plan_joint` 的 20 点）；R33 后 `joint_s_curve` 已由 `src/planning/scurve.rs` 整体替换。`robot_behavior` 这个 crate **删不掉**（`libjaka` 依赖它；执行端用 `behavior::*`；`FkSolver` 用 `AddRobot`/`EntityBuilder`），但**规划端的时间律可以完全脱离它**。

```rust
pub struct SCurve { delta: f64, v: f64, a: f64, j: f64, phase: Phase }
enum Phase {
    Hold,
    JerkOnly { t1: f64 },                       // v、a 都到不了
    NoCruise { t1: f64, t2: f64 },              // a 到、v 不到
    Cruise   { t1: f64, t2: f64, tc: f64 },     // 到 v 后匀速
}
impl SCurve {
    pub fn plan(delta: f64, v: f64, a: f64, j: f64) -> Self;
    pub fn duration(&self) -> f64;
    pub fn at(&self, t: f64) -> f64;    // 位移（弧长）
    pub fn vel(&self, t: f64) -> f64;   // 单测断言用（闭包形式无法断言）
    pub fn acc(&self, t: f64) -> f64;
}
```

**正确判据：先比 `v` 与 `a²/j`，不是先比 δ**：

```
if v >= a²/j:                            // 先到 a_max
    s_acc = a³/(6j²) + (v² − (a²/(2j))²)/(2a)
    if δ >= 2·s_acc → Cruise   { t1 = a/j, t2 = v/a − t1, tc = (δ − 2s_acc)/v }
    else            → NoCruise { 闭式解 t2（沿用旧公式，它是对的） }
else:                                    // 先到 v_max（低速区正解）
    t1 = sqrt(2v/j); s_acc = v·t1/3
    if δ >= 2·s_acc → Cruise   { t1, tc = (δ − 2s_acc)/v }   // 无恒加速相
    else            → JerkOnly { t1' = (δ/(2j))^(1/3) }      // 4 相各 t1'
```

相内解析式沿用原来的 `path_1..path_5`（它们是对的），只把**相位边界**换成上面的 `t1 / t2 / tc`。

**为什么它能同时支撑两种弧长**：`SCurve` 只认 δ 与 v/a/j 的**数值**，与单位无关。

| 调用方 | δ | v / a / j | 归一化 |
|---|---|---|---|
| `plan_joint`（6 轴同步） | 1.0（progress） | `min_i(limit_i/abs(Δq_i))` | 调用方做 |
| `TimeLaw::JointArc` | 6 维关节弧长（rad） | `JOINT_*_BOUND × scale` | 否 |
| `TimeLaw::CartArc` | 末端位移（m） | 配置的笛卡尔 a/j；v 来自 spec | 否 |

### 5.3 段级速度上限与加速度夹紧

`global_velocity_smooth_resample` 的**框架保留**（累积弧长 → 采样 → 反查插值 → 步长预算闭环 → 超预算 `stretch` 拉长重试），只改"算时间律"那一步：

```
v_eff = min(vel_bound × scale, v_cap)                    // v_cap 来自 spec（关节弧长单位）
a_eff = min(acc_bound × scale, 0.8·sqrt(j_eff · v_eff))   // 保证 a²/j < v
j_eff = jerk_limit × scale
```

**只降不升红线**：`v_cap` 必须再夹 `vel_bound × scale`，否则 spec 里的速度就成了绕过 `global_scale` 的后门——`global_scale` 是唯一的安全包络。

夹紧的代价（笛卡尔单位，j=20 m/s³，每侧斜坡 `(v·a/j + v²/a)/2`）：

| 目标速度 | 夹后 a | 每侧斜坡 | 备注 |
|---|---|---|---|
| 10 mm/s | 0.358 m/s² | **0.23 mm** | 20mm 进给 → 匀速占 97.7% |
| 30 mm/s | 0.62 m/s² | 1.19 mm | |
| 100 mm/s | 1.13 m/s² | 7.25 mm | 过渡段走 `JointArc`，不受影响 |

自建 `SCurve` 上线后（§5.2），夹紧降级为**兜底断言**：斜坡回到 `0.105mm(10mm/s)` / `3.33mm(100mm/s)`（jerk 主导，`t1 = sqrt(2v/j)`，`s = j·t1³/6`）。

### 5.4 `TimeLaw` 枚举

```rust
pub enum TimeLaw {
    JointArc { v_cap: Option<f64> },                       // 过渡段：现状 + §5.3 上限
    CartArc { v_mm_s: f64, a_mm_s2: f64, j_mm_s3: f64 },   // 工艺段：末端匀速
}
```

- **几何不变、只改时间**：两种律都只在**同一条原始 IK 折线**上按弧长反查插值，输出点仍落在原折线上。
- 纯转动段（位置弧长 < 1e-6）**退回 `JointArc`** 并打印一行（与 `resample_poses_by_arc` 的退化口径一致）。
- **段内不混用**两种律。
- 新增配置：`planning.cartesian_acc_mm_s2`（默认 500）、`planning.cartesian_jerk_mm_s3`（默认 20000）。

### 5.5 恒速进给怎么实现（"高加速度低速度"）

用户方案：**用 S 曲线 + 段级速度上限表达恒速**，不写独立的"恒速律"。数值上成立：

- 10 mm/s 时斜坡每侧 0.23mm（夹紧）或 0.105mm（自建），**20mm 进给里 19.5~19.8mm 是匀速**；
- "进给前的 20mm 空行程用于加速"：进给段包含 `P_above → P_fed` 全程，加速在空行程里完成；
- 末端也减速到 0（每侧 ~0.2mm），**对压装/接触是好事**（无冲击）。

**口径**：`feed_dir = −n` 且深度按**工作面**时，`P_fed` 由"从 `P_above` 沿 `feed_dir` 的射线 ∩ 深度面"给出，
实际行程 = `(approach_mm + depth)/|cos θ|`，必须**打印 θ 与行程**。

若将来要求"接触瞬间仍严格匀速"，才需要独立的恒速律（`skip_resample` + 笛卡尔等时间参数化）——本文不做。

### 5.6 关节加速度后校验（新增，必须）

现在**整条链没有任何加速度校验**——关节弧长 S 曲线从结构上保证了关节 a/j 在限内。一旦时间律改到笛卡尔，`a = 0.5 m/s²` 是**末端**加速度，经 Jacobian 放大后可能远超关节限。

```rust
check_step_accel(final_traj, dt, scale)   // |Δ²q|/dt² vs JOINT_ACC_BOUND × scale
   超限 → stretch 放大时间轴重来（复用现有 3 次循环）
```

这条即使不做 `CartArc` 也该补——它同时兜住"滤波后加速度尖峰"。

---

## 6 安全校验改造

### 6.1 判据

**只作用于 op 之间的过渡段（T）**，不作用于进给/扫掠（它们本来就在工作面附近）。

**⚠ 参考面不能直接用基准面**：现场 76 个点的 `z_mm` 跨度 96mm，若用 `T_b_p` 基准面 +10mm，
抬刀 20mm 后的过渡段（`z = z_mm + 20`）会被判"侵入"——门会 100% 误报。所以：

```
z_ref = min(points[].z_mm)                  // 最低工作面：最保守
if max(z_mm) − min(z_mm) > z_spread_tol_mm（默认 5）
    → 打印警告"工序点面高跨度 xx mm，安全门按最低面保守计算；
                台阶/曲面工件请先修正 z_mm 或等 WorkSurface（§13）"
P_ref = 基准面沿 n 平移 z_ref
s(x)  = (x − P_ref)·n
允许区 s ≥ gate_clear_mm（默认 10）
直线 A→B 的 s 线性；t = (clear − s_A)/(s_B − s_A)，取落在 [0,1] 的根；最外侧两个 = min/max
```

三条必须先处理的例外：

| 情形 | 处理 |
|---|---|
| A 或 B 本身在 `s < clear`（刚抬刀/即将下刀） | **不打断**；要求该 op 的 `lift_mm ≥ clear`（op 层义务，不是门层兜底） |
| **任一端已在 `s ≥ clear`** | **不绕行**（实现只测两端点；平面时 `s` 沿直线线性，两端都在上就不会穿） |
| 两端都在禁入区 | 门无法修，报错要求加 `retract` |
| 掠射（`α = ∠(t̂, n) → 0`） | 不硬绕；直接把该段整体抬到 `clear` 后平移 |

> ⚠ **已知限制**：判据只用两端点的 `s`，不沿线段采样。曲面非凸处可能"两端在上、中间下陷"而漏判；
> 兜底是 `height_mm` 与显式 `retract`。改成沿线采样会改变大量工序的路径，需要实机回归，未做。

### 6.2 绕行几何：必须切向连续

**不能靠拼接圆角**：`check_seam` 的转角上限是 `turn_max_rad = 0.9 rad = 51.6°`，90° 的"打断 + 接弧"会判失败，
批处理下静默降级成"独立段 + 1.0s 假停顿"（一趟工件凭空多出几十秒）。

所以绕行自己做**相切的 4~5 段**（接缝转角 ≈ 0°，拼接一定过）：

```
A ──line── E1 ──arc(90°,R)── C1 ──line(在 s=clear)── C2 ──arc(90°,R)── E2 ──line── B
```

- 90° 圆角切距 = `R`，要求 `R ≤ abs(A−E1)` 且 `R ≤ |E2−B|`；
- 水平段高度 `clear`，长度 `|E1−E2| − 2R`；
- `α ≈ 90°`（垂直下穿）时取 `R = min(clear, |A−E1|, |E2−B|)`。

### 6.3 刀具本体（现有缺口）

`collision.rs` 只做**自碰撞**，**没有工件碰撞**。`tool_id=1` 是沿法兰 Z +200mm，倾斜过渡时**刀体会低于 TCP**。

两个选项（需现场定）：
1. 判据从"TCP 点"扩到"工具胶囊 vs 禁入区"；
2. 规定过渡段姿态不倾（保持 `+Z = n`），从而刀体永远在安全侧。

### 6.4 配置

```json
"gate": { "enable": true, "clear_mm": 10.0, "arc_r_mm": 20.0, "min_travel_mm": 5.0 }
```

---

## 7 拼接与段间关系

### 7.1 现有判据

`check_seam`（`seam.rs`）：关节空间转角 ≤ `planning.seam_turn_max_rad`（默认 0.9 rad；**现场已放宽到 1.571 = 90°**）、两侧各 ≥3 点、每侧最多裁 `max_trim_ratio=0.5` 的点、按向心加速度反推半径下限。

### 7.2 `SeamPolicy`

| 策略 | 行为 | 用在 |
|---|---|---|
| **`Degrade`** | 失败 → 改分段 + 上一段 `wait = 1.0s` | **手工 / 批处理 / 工序链（都用它）** |
| `Abort` | 失败 → 报错（带 `label`），不产出轨迹 | 保留给"两段必须连续、不许降级"的调用方 |

### 7.3 三条不变量

1. **进给/扫掠段永远是 `Separate`**（不能成为 merge 的 A 侧，否则裁掉工艺点）；
2. **短段禁拼**：段长 < `2 × 预期裁剪量` 不允许 merge（0.5mm 的抬刀会被裁没）；
3. **合并后只有一条时间律** → 不同速度的段不能合并（`CartArc` 段永远独立）。

---

## 8 校验内容改造（清单化）

### 8.1 规划期（每段构造之后）

| 项 | 现状 | 改造后 |
|---|---|---|
| 端点回验 | 无 | **新增**：位置 <0.01mm、姿态 <0.01°（`ensure!`） |
| 关节限位 | 手工规划走 `verify_segment`；**工序链不跑它**（见下） | 不变：工序链靠 `finalize` 的限位/速度/加速度/步长检查 |
| 腕部奇异（`abs(J5) < 0.2`） | **仅警告**：打印明细，不进入"未通过"判据 | 不变：只有超限位与自碰撞会让 `verify_segment` 返回 `Redo` |
| 自碰撞 | 每 10 点抽样 | 不变 |
| 关节速度 | `check_step_velocity`（`Δq/dt` vs `VEL×scale`） | 不变 |
| **关节加速度** | **无** | **新增** `check_step_accel`（§5.6） |
| 单帧步长预算 | `check_step_budget` | 不变 |
| 设计曲线偏差 | `pose_curve_error`（基准 ≤26 点） | 基准变 201 点（§4.4） |

> **工序链为什么不跑 `verify_segment`**：每段都由 `op` 从面模型 + 位姿方程展开，`finalize`
> 已经覆盖限位/速度/加速度/步长；而"继续还是重新生成"这一问在工序链上没有应答来源
> （工序文件是手写/脚本生成的，没人能当场改参数），问了只会把批处理输入序列吃掉。
| 方案推荐 | 几何特征（键点数会漂） | **工艺语义优先**：接触/进给 → 5；过渡 → 4/2 |

### 8.2 工序期（op 展开之后、IK 之前）

| 项 | 判据 |
|---|---|
| 引用完整性 | `steps[].point` ∈ `points[].id` |
| 高度传播 | §2.4 的三个失败分支 |
| 深度共线 | `feed_dir` 与实际方向夹角 > 1° → 报错 |
| 安全门 | §6，绕行段的切点余量 `R ≤ abs(A−E1)` |
| 段数 | `≤ 3N + 1 + 绕行段数` |

### 8.3 产物期

| 项 | 判据 |
|---|---|
| 段数 | 与 op 展开一致（`Abort` 下必须精确相等；`Degrade` 下每降级一次 **+1** 段） |
| 实测速度 | 进给段 `行程/时长` = `feed_v_mm_s` ±2% |
| `source` / 路径 | `work_traj_json` + `"process"` |
| 段摘要 | 每段 `label` / 时长 / 方案号，打印到终端 |

### 8.4 单测矩阵（补 HANDOFF §2.2 第 9 条）

| 模块 | 用例 |
|---|---|
| `scurve` | 端点、单调、`vel/acc` 相界连续、三档覆盖、上限 |
| `op_expand` | approach 三段 / lift=0 两段 / sweep 高度传播 / 冲突报错 / 引用缺失 |
| `gate` | 不相交 / 相交一次 / 掠射 / 两端都在区内 / 切点余量不足 |
| `execute_segments` | `Abort` vs `Degrade` / 短段禁拼 / 进给不作 A 侧 |
| `TimeLaw` | 同一折线两种律的**几何一致**（末点/途经点 ≤1e-9）；匀速段 ±2% |

---

## 9 问答层与日志

### 9.0 进程内答案源（预取队列）是什么

一句话：**在进程里放一个"答案队列"，`read_line_opt()` 先取队列，队列空了才读 stdin。**

- 现在答案只有两个来源：键盘 / 管道（`spec_import` 把整串行写进子进程 stdin）；
- 预取队列是**第三种、也是进程内**的来源：一个 `VecDeque<String>` + 一个装载函数。
  `spec_import` 把 `build_steps()` 的结果直接塞进去、进程内调 `interactive::run`，
  **不起子进程、不落 spec 文件**；
- 它与 stdin **不是替代关系而是上下游**：队列空时照旧读 stdin，所以"保持 stdin"不受影响；
- 只改 [`public/input.rs`](../robot_control/my_arm_app/src/public/input.rs) 一处（约 **25 行**），
  不动 40 个问询点——这就是 R22 建议 7 的"最小版本"；
- 代价：全局状态、`stdin_is_interactive()` 要扩成"tty **或** 队列非空"、答案必须**回显**才能进日志。

**为什么列成"可选"而不是必做**：S1 落地后工序链不再经过问答层，预取队列只剩
"让 spec 通道也进程内跑"这一个用途；它的主要收益（去子进程、错误可见）已被 S1 部分吃掉。
所以可以一直不做。

### 9.1 七处手写循环收敛（净减，独立可做）

`interactive.rs` 里 7 处手写"选项循环 + 解析 + EOF 兜底"，每处 EOF 语义都不同：

| 位置 | EOF 行为 |
|---|---|
| `ask_next` | **→ Finish（保存）** ← 静默半截轨迹的根源 |
| `verify_segment` | → Proceed |
| `ask_wait` | → 1.0 |
| `select_plan_mode` | → Quit |
| `select_mode` | → free_pose |
| `select_tool` | → config 默认 |
| 方程选择（`prompt::choice`） | → Cancel（唯一统一的） |

收敛成（已实施，R27-01）：

```rust
// public/prompt.rs
pub enum PickEof<T> { Cancel, Fallback(T) }
pub fn pick<T: Copy>(prompt: &str, opts: &[(&str, T)], on_empty: T, eof: PickEof<T>) -> Result<T>
```

- **EOF 策略变成显式参数**，每个调用点必须表态；
- 已改 5 处：`ask_next`（`Cancel` ← 原来的"结束保存"）、`verify_segment`（`Fallback(Proceed)`）、
  `select_plan_mode`（`Fallback(Quit)`）、`select_mode`（`Fallback(free_pose)`）、
  `select_tool`（改用 `u8_value`，`Fallback` 配置默认）；`prompt::choice`（方程）本来就是 `Cancel`；
- `ask_wait` 是数字问询（不是选项循环），已单独把下限改成 0（§9.2）。

### 9.2 `ask_wait` 下限

三层原因（都已核实）：

1. `ask_wait` 的 `value.max(1.0)` → 输入 0.3 变 1.0（**spec 里的 `wait_s: 0.3` 也走这条**）；
2. 只有 `next ∈ {separate, finish}` 才问停顿，`merge` 不问；
3. 定稿时**末段 wait 强制 0**。

执行端完全支持任意秒（`src/execution/run.rs:169-174` `if seg.wait > 0.0 { sleep_interruptible(seg.wait) }`，`types.rs:167` 只要求 `>= 0`）。
**改法**：下限改 `0.0`，默认值仍 1.0（回车不变），`0 < t < 0.05` 打印一次提示。

### 9.3 日志导出：现有脚本可用性

| 脚本 | 实际职责 | 对 op 链可用性 |
|---|---|---|
| [`run_arm_app_logged.py`](../_ai_handoff/tools/run_arm_app_logged.py) | **透明启动器 + 全量日志**（`OUT` / `OUT>` / `IN` 三标记 + 毫秒时间戳，未换行提示单独成行） | 取证可用，**不产生答案** |
| [`drive_arm_app.py`](../_ai_handoff/tools/drive_arm_app.py) | 自动应答，但只内置 4 个标定阶段，且必须"看到提示再送" | **不可用**（2500 行要 2500 条规则） |
| [`spec_import.rs`](../robot_control/my_arm_app/src/planning/spec_import.rs) | 一次性全灌 stdin + 子进程 | 可用（P0 过渡），错误只回 `Ok(false)` |

**为什么 `drive_arm_app.py` 必须"见提示再送"**：`input_hub` 在读线程里，`busy_guard()` 生效期间读到的行**直接丢弃**并置中止位（`input_hub` 在 `src/public/input.rs:36`，丢弃逻辑见 :48-51）。
**为什么 `spec_import` 能一次全灌**：`busy_guard()` 全仓库只有 2 处（`follow_menu` / `record_menu`），规划链上没人置忙。
**隐患**：哪天给某段长计算（IK 预检、碰撞）加一个 `busy_guard`，整串答案会被当"停止信号"吞掉。

`S1` 对日志**无影响**（只依赖 stdout），且日志会更有用（`SegmentPlan.label` / `TimeLaw` / 实测速度进日志）。

---

## 10 改动清单与排期

| 阶段 | 内容 | 可独立验证 | 代码量（估算） |
|---|---|---|---|
| **P0-a** | `scurve.rs`（含 8 条单测）+ 2 个调用点切换 + `joint_jerk_bound > 60.3` 校验 | 三档速度峰值 = 目标；正常区间数值逐位一致 | +250 / −30 |
| **P0-b** | `ask_wait` 下限 0（默认 1.0） | `wait_s:0.3` → 落盘 0.3 | ±1 |
| **P0-c** | 7 处循环 → `pick`；EOF 显式化 | "EOF 当结束"的用例必须报错 | **−60~80** |
| **P1** | `SegmentPlan` + `execute_segments` + `SeamPolicy`（`interactive` 行为不变） | 同一 spec 前后产物**逐位一致** | +120 / −80 |
| **P2** | schema 3 + `points[]` 提拔 + op 展开 + `op_run`（**旧 4.3 保留一轮做 A/B**） | 几何一致（≤0.01mm）；差异只在时间律 | +450 |
| **P3** | `TimeLaw::CartArc` + `check_step_accel` + 自适应采样 + `Goto` | 进给实测 `feed_v` ±2% | +300 |
| **P4** | 删 `work.rs` 两段式 / TSP / `straight_poses` / `time_param_to_joints` | 编译 + 复跑 A/B | **−460** |
| P5 | `Path` / `Arc3` / `Helix` / 安全门 | 连续扫掠不断点 | +300 **已落地**：`path_fn` / `arc3_fn` + `generate_trajectory_keyed`（顶点强制采样）；`raster`/`contour` 改走复合路径、`arc` 改三点定弧 |

**P4 必须最后做**：先让新旧并存跑一轮 A/B，确认通过再删。

---

## 11 验收判据（可执行）

| # | 判据 | 方法 |
|---|---|---|
| ① | **spec 通道逐位不变** | 同一份 `spec_traj.json`，改造前后 `planning_traj.json` **文本 diff 为空** |
| ② | **手工流程逐位不变** | 用 `run_arm_app_logged.py` 抓到的 `IN` 行回放，产物文本 diff 为空 |
| ③ | **工序 A/B** | 同一份 `process_targets.json`：旧 `work.rs` vs 新 `op_run`，比段数 / 每段首末位姿 / 时长 / `automode`。**几何 ≤0.01mm**；时间差异必须逐条可解释（引入速度） |
| ④ | **速度** | 进给段 `行程/时长` = `feed_v_mm_s` ±2% |
| ⑤ | **S 曲线 A/B** | 200 组随机参数：`v ≥ a²/j 且 δ ≥ d2` 时新旧 **< 1e-12**；差异只出现在低速区 |
| ⑥ | **单测** | §8.4 矩阵全绿；`cargo test --lib` 从 66/1 提升 |
| ⑦ | **日志** | 全链日志能按 `label` 定位到具体 op |

---

## 12 红线（别改回去）

| # | 红线 | 原因 |
|---|---|---|
| 1 | `global_scale` 是唯一安全包络：spec 速度**只能降不能升** | 否则 spec 成了绕过安全倍率的后门 |
| 2 | 进给/扫掠段永远 `Separate` | merge 会裁掉工艺点 |
| 3 | 合并后只有一条时间律 | 不同速度不能共享 S 曲线 |
| 4 | 安全绕行必须切向连续 | 90° 转角过不了 `turn_max_rad = 0.9` |
| 5 | `TimeLaw` 不改几何：只在原 IK 折线上按弧长反查 | 改了就不是"时间律"，是"重画路径" |
| 6 | 拼接失败**不中止整条工序**：`op` 用 `SeamPolicy::Degrade`（本段独立成段 + 上一段 1.0s 停顿） | 现场一处接缝过不去就让整份工序重来的成本太高；`Abort` 保留给"必须连续"的调用方。降级后几何仍首尾相接 |
| 7 | `points[].id` 只增不改、不回收 | 否则 `steps[]` 会指向错孔 |
| 8 | `z_mm`/`normal` **必须**参与位姿（工作面 ≠ 基准面） | 丢了它们，工具会停在离工件 50~96mm 的空中 |
| 9 | `ask_next` 的 EOF 必须是 `Cancel` | 现在是"结束并保存"→ 静默半截轨迹 |
| 10 | `joint_jerk_bound > 60.3` | 低于它 S 曲线坏（与 scale 无关） |

---

## 13 未决与后续

| 项 | 状态 | 依赖 |
|---|---|---|
| `WorkSurface`（平面 / 解析 / 深度局部） | **由附录 J 接管**（R27-06~12 已落地；`Analytic`/`Mesh` 见其 §17.2） | 曲面扫掠、`SurfaceCurve` 的数学见 [附录 J](附录J_视觉伺服加入曲面能力实施方案.md) §3/§6.2；`z_mm` 口径已改为"面模型给"（其 §5.3） |
| 力 / 电流接触判据（EXP-14） | 需硬件 | 接触重复性 <0.1mm |
| 刀体 vs 工件碰撞（§6.3） | 未做 | 现场定"扩胶囊"还是"限姿态" |
| 法向随动压入 | 未做 | 上面的力控 |
| `Path` 复合路径（栅格/轮廓） | ✅ 已落地（P5）；**曲面版已落地**（`region` + 面点列，附录 J §6.2） | 真正的测地等距曲线不做（偏差 `O(d²/8R)`，横向无害） |
| 段内跨段速度衔接（C1，不停车） | 不做 | 会让 `duration`/`points[].t` 语义复杂化 |
| 预取队列（进程内答案源） | 可选 | P4 之后再评估 |

---

## 14 相关文件

| 类别 | 路径 |
|---|---|
| 本文取代的章节 | [附录 F §5.3/§5.4](附录F_视觉伺服下工具控制.md)（§5.6 保留，口径见 §2.2） |
| 本文保留并扩展的 | [附录 F §5.5](附录F_视觉伺服下工具控制.md)（后处理 → 执行层） |
| 精度背景 | [附录 G §10.11](附录G_视觉伺服误差链.md)（尺度误差）、[§13](附录G_视觉伺服误差链.md)（统一框架） |
| 工序现状 | `robot_control/my_arm_app/src/planning/work.rs`（1033 行） |
| 手工链 | `robot_control/my_arm_app/src/planning/interactive.rs`（1175 行） |
| 方程库 | `robot_control/my_arm_app/src/planning/trajectory_lib.rs`（467 行） |
| 采样 | `robot_control/my_arm_app/src/planning/generate.rs`、`resample.rs`、`simplify.rs` |
| S 曲线（要替换的） | 外部 crate `robot_behavior`（`ScalarSCurveProfile::plan`，不在本仓库） |
| 拼接判据 | `src/planning/seam.rs:120`（`check_seam`） |
| 问答层 | `robot_control/my_arm_app/src/public/prompt.rs`（218 行 / 11 入口 / 1 漏斗）、`input.rs`（`busy_guard` 丢弃行） |
| 入口 | `robot_control/my_arm_app/src/app/make.rs`、`app/mod.rs`、`examples/arm_app.rs` |
| 工具 | [`tools/run_arm_app_logged.py`](../_ai_handoff/tools/run_arm_app_logged.py)、[`tools/drive_arm_app.py`](../_ai_handoff/tools/drive_arm_app.py) |
| 现有数据 | `robot_control/my_arm_app/work_traj.json`（154 段）、`process_targets.json`（76 点）、`logs/log_20261121_160701.log`（生成日志） |

---

## 15 实施状态

### 15.1 已落地

| 阶段 | 内容 | 落点 |
|---|---|---|
| P0-a | 自建标量 S 曲线（修三处缺陷）+ 两处调用点切换 + `joint_jerk_bound > 60.3` 校验 | 新 `planning/scurve.rs` |
| P0-b | `ask_wait` 下限 1.0 → 0.0（默认仍 1.0） | `planning/interactive.rs` |
| P0-c | 7 处手写选项循环收敛成 `prompt::pick` + **EOF 策略显式化**（`ask_next` 的 EOF 从"结束保存"改为 `Cancel`） | `public/prompt.rs` / `planning/interactive.rs` |
| P1 | `SegmentPlan` + `SeamPolicy` + `execute_segments` | 新 `planning/segment.rs` |
| P2 | schema 3（points/steps）、`promote_points`、op 展开、`run_op`、安全门 | 重写 `planning/work.rs`、新 `planning/op.rs` |
| P3 | `TimeLaw::CartArc`、`check_step_accel`、自适应弧长采样、`Goto` 方程 | `resample.rs` / `limits.rs` / `generate.rs` / `trajectory_lib.rs` |
| P4 | 删 `work.rs` 的两段式 / TSP / `straight_poses` / `time_param_to_joints`（1034 → 约 560 行） | `planning/work.rs` |
| P5 | `Path` 复合路径（真圆弧圆角、C1）+ `Arc3` 三点定弧 + `generate_trajectory_keyed`（顶点强制采样）；`raster`/`contour` 改走复合路径、`arc` 改三点定弧 | `trajectory_lib.rs` / `generate.rs` / `planning/op.rs` |

入口：`4.3 工序文件`（转调 `run_op`）、新增 `4.4 工序摘要`（只读）、内部参数 `--internal-op`。

### 15.2 与设计的偏差（实施时确定，需知悉）

| 项 | 设计 | 实际 | 原因 |
|---|---|---|---|
| 手工路径改造 | §3.2 说 `interactive::run` 改成"问答 → `Vec<SegmentPlan>` → `execute_segments`" | **未改**：手工循环保持原样；`execute_segments` 只被 `op` 用，两者共用 `append_with_seam` / `finalize` / 校验 | 保证手工流程逐位不变（零回归优先）；段循环暂时有两份 |
| `SeamPolicy::Degrade` | 手工 / 批处理用 | **`op` 也改用 `Degrade`**（拼接失败不中止整条工序）；手工走自己的循环 | 现场口径：一处接缝过不去不该让整份工序重来 |
| `raster` / `contour` | 用 `Path` 复合路径实现 | **P5 已按设计落地**：`path_fn`（真圆弧圆角，C1）+ `generate_trajectory_keyed`（顶点强制采样）；旧的"二次贝塞尔近似 + 手工拼接"已撤 | 采样法连圆角都是近似的；改成真圆弧后端点严格过顶点 |
| `helix` | `Helix` 方程 | **已改为 `trajectory_lib::helix_fn` 方程闭包 + 自适应采样**（与 `line`/`arc` 同一条管线）；`arc` 同步改成 **`arc3_fn` 三点定弧** | 统一方程抽象；两者都先"过渡到起点"再走方程，消除段首跳变 |
| 斜进给（`feed_dir ≠ −n`） | 按 `tool_axis_source` 摆姿态 | **拒绝**（`ensure!` 夹角检查），只支持沿法向进给 | 避免"yaw 基准变化"破坏与现有 `target_pose` 的逐位一致 |
| §4.2 的 `Arc3` / `Path` / `Helix` / `SurfaceCurve` / `TrackNormal` | 新增闭包 | **`Goto` / `Path` / `Arc3` / `Helix` 已落地**（P5）；`SurfaceCurve` 与 `TrackNormal` 仍缺 | 前四个已覆盖现有 op；曲面与"姿态跟法向"要等 `WorkSurface` |

### 15.3 验证

| 项 | 结果 |
|---|---|
| `cargo +nightly check --release --examples` | 通过（0 error / 0 warning，仅 `libjaka` 的既存 warning） |
| `cargo +nightly test --release --lib` | **78 passed / 1 failed**；唯一失败是既有的 `defaults_match_config_json`（17 项现场配置差异，本次新增的 planning 字段均已同步） |
| `cargo +nightly build --release --examples --features vision_cv` | 通过（18.4s），产物 `arm_app.exe` 10.63 MB |
| 新增单测 | R27-01 17 条（`scurve` 7 / `segment` 2 / `op` 3 / `work` 3 / `spec_import` 2）+ **P5 3 条**（`arc3_hits_three_points` / `path_fn_hits_vertices` / `raster_order_is_zigzag`）；全量 **83 passed / 1 failed** |
| `raster` / `contour` | 已实现（采样法）：`contour` 用 `fillet_mm` 圆角、`raster` 保持尖角；**换向不减速**，速度要 ≤30mm/s 量级 |
| **A/B 对照** | **未做**（用户明确"先不做"）：新旧 `work_traj` 的段数 / 时长 / 几何差异尚未量化 |

### 15.5 三个入口的方程表达力

| 入口 | 位置方程 | 姿态方程 |
|---|---|---|
| 手工终端（4.1） | 全部 6 个（hold / line / polyline / arc / **goto** / **helix**） | 全部 3 个（hold / axis_angle / **goto**） |
| 工序 op（4.3） | `arc_fn` / `helix_fn` / 点对点 | 每点固定姿态（`yaw_deg`） |
| `spec_traj.json` | **6 个全支持**（`eq` 可写 `goto` + `xyz_mm`、`helix` + `axis`/`radial`/`radius_mm`/`pitch_mm`/`turns`） | **3 个全支持**（`goto` + `rpy_deg`） |

> `build_steps` 与终端问询**逐行对齐**：`goto` 1 行（X,Y,Z）、`helix` 5 行（轴/径向/半径/螺距/圈数）、
> 姿态 `goto` 1 行（R,P,Y）。**三者都不问幅值/自旋放缩**——点位/姿态是硬约束，不做相对放缩。
> 单测 `planning::spec_import::tests::goto_and_helix_step_order` 卡住整条行序（18 行）。

### 15.4 现场复建工序文件的步骤

1. `3.2 工作面状态识别` 重新识别 → 自动生成 `points[]`（含 `z_mm` / `normal`，id = `h1…`）；
2. 按 §2.2 手工填写 `steps[]`（每个点一条 `approach` 是常见起点；`depth_mm` / `dwell_*_s` 按工艺定）；
3. `4.4 工序摘要` 核对点位 / 工序数量；
4. `4.3 工序文件` 生成 `work_traj.json`（`source="process"`）；
5. `6 实机执行` 按 `auto` 逐段读 `automode`。

> 旧文件（schema 2）**读不出来**是刻意的：`targets[]` 的 `h_mm` / `action` / `wait` 在新模型里
> 被拆到 `steps[]` 的不同字段，自动转换只能猜工艺意图。
