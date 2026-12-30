# 附录 I：轨迹编辑制作指南

> **定位**：这是两份"手写 JSON"的**编辑手册**——你要自己改它们、让程序按你的意图生成轨迹时看这里。
> 与 [附录 H](附录H_由复杂工序生成轨迹程序改造方案.md) 的分工：附录 H 讲**为什么这么设计**（架构 / 数学 / 红线），本文只讲**怎么改**（字段、取值、示例、报错怎么修）。
>
> **适用版本**：R27-12 之后（`process_targets.json` = **schema 4**：`surface` 面模型 + 多类型 `points[]`；`spec_traj.json` 支持 **6 位置方程 + 3 姿态方程**）。schema 3 及更早的文件**读不出来**，见 §2.10。
>
> 两份文件不是二选一，是**两个入口**，见 §0。

---

## 0 两份文件的分工（先选对入口）

| | `process_targets.json` | `spec_traj.json` |
|---|---|---|
| **本质** | **工序描述**：一串"点位 + 每点做什么" | **一段自由轨迹**：一串"段 + 每段用什么方程" |
| **喂给谁** | `4.3 工序文件`（内部 `op::run_op`） | `4.1 手工规划 → 2 导入文件`（子进程 + stdin） |
| **产物** | `traj_process.json`（`source="process"`） | `traj_planning.json`（`source="planning"`） |
| **核心概念** | `points[]`（点位表）+ `steps[]`（工序序列） | `segments[]`（段序列，每段一个位置方程 + 一个姿态方程） |
| **坐标系** | **面内 `(u,v)`**（`w` 系，由 `surface` 求工作点） | **基座系**（相对当前位置的位移，或用 `goto` 给绝对点） |
| **适合** | 批量点位作业：压装 / 点胶 / 扫掠 / 圆周 / 螺旋 | 单条验证轨迹、调试某个方程、仿真预览 |
| **停顿** | 段末（每个 op 的 `dwell_*` 字段） | 段末（`wait_s`） |
| **谁生成点位** | `3.2` 自动识别，也可手工加点 | 人写 |

**一句话**：要做"工件上的活"→ 改 `process_targets.json`；要"试一段轨迹/验一个方程"→ 改 `spec_traj.json`。

> 两者**都要求**：JSON 严格（未知字段直接报错）、单位 mm/度、向量不能是零向量。

---

## 1 通用约定（两份文件都适用）

| 约定 | 说明 |
|---|---|
| **严格校验** | 未知键、拼错的键、旧版字段 → **整份解析失败**。报错里会列允许的字段，照着改 |
| **单位** | 位置 / 半径 / 螺距 / 深度 **mm**；角度 **度**；关节增量 **rad**；时间 **秒** |
| **向量** | 方向/轴/径向向量**不必归一化**，但**不能是零向量**（会报"长度为 0"） |
| **注释** | JSON **不支持注释**！示例里的 `//` 只是说明，复制到文件里必须删掉 |
| **编码** | UTF-8 无 BOM（程序写盘就是这个编码；用 VS Code 编辑不会出错） |
| **备份** | 改之前先复制一份（`process_targets.bak.json`），程序会**整份拒跑**而不是写半份 |

---

## 2 `process_targets.json`（工序文件，schema 4）

**路径**：`config.json` 的 `paths.process_targets_json` → 当前 `robot_control\my_arm_app\JSON\process_targets.json`

> ⚠ **2026-11-29 起是 schema 4，与 schema 3 不兼容**：`plane` 改名 `surface`（面模型）、`holes` 改名 `observations`、`points[]` **不再有 `z_mm`/`normal`**（面高与法向由 `surface` 给）。
> 旧文件读不出来（`schema ≤ 3` 直接拒读），按 §2.10 重建。设计依据见
> [附录 J](附录J_视觉伺服加入曲面能力实施方案.md) §5。

### 2.1 文件结构

```jsonc
{
  "schema": 4,                       // 必须是 4；写 3 会被拒读
  "surface": { ... },                // 曲面工作面（2.4 建基准面 / 3.2 建面；一般别手改）
  "tool_id": 1,                      // 工具编号（贯穿轨迹文件）
  "defaults": { ... },               // 全局默认（每个 op 可逐项覆盖）
  "points": [ ... ],                 // 点位表（3.3 自动生成；也可手工加）
  "steps":  [ ... ],                 // 工序序列（**这一份文件的主角**）
  "observations": [ ... ],           // 视觉原始检出（3.3 写入；一般不动）
  "anchors": [ ... ]                 // 基准孔真值表（可空；空 = 用标定板当锚）
}
```

### 2.2 `surface`：别手改

由 `2.4 基准面标定`、`3.2 工作面识别` 与 `2.6 工件定位` 写入。四个标识各管一件事，**别合并**：

| 字段 | 谁写 | 变了会怎样 |
|---|---|---|
| `plane_id` | `2.4` | **清空 `points[]`/`steps[]`**（基准面换了） |
| `surface_id` | `3.2` | **清空 `points[]`/`steps[]`**（面形换了，`(u,v)` 不再对应同一张面） |
| `model_id` | `3.2`（可空） | 同形状工件复用的模型名；空 = 一次性 |
| `t_b_w` | `2.4` / `3.2` | **建面时**的工件位姿（点位与面片所在的坐标系）；一般别动 |
| `t_b_w_now` | `2.6` | **当前**工件位姿（缺省 `null` = 首件）。换件只写它，点位与面片不动 |
| `t_b_p` | `2.4` | 基准面，几乎不动 |
| `patches[]` | `3.2` | 面片。**两种表示**：`params`（二次隐式，10 个数，平面/柱/球/锥）或 `nurbs`（CAD 原生，加载时编译成 Bézier）；另有 `frame`/`domain`/`fit`。`frame` **恒等于 `t_b_p`**（加载时校验） |

> 想换工件位置？不要手改 `t_b_w`——跑 `2.6 工件定位`（3 点 Kabsch，rms ≤0.3mm 且旋转 ≤1.0° 才算同一件），它只写 `t_b_w_now`；轨迹与识别都会自动带上这个修正（`t_b_p_now() = t_b_w_now · t_b_w⁻¹ · t_b_p`）。
> 想换基准面？重跑 `2.4`。手改出来的 `plane_id` 对不上，生成时会拒跑。

#### 2.2.1 导入 CAD 的 NURBS 面（`.nurbs.json`）

`3.2 → 1 CAD` 认两种文件：`.stl`（网格）与 **`.nurbs.json`（NURBS，首选）**。
后者是从 CAD 导出的**唯一权威形式**（不是拟合），格式：

```jsonc
{
  "deg":     [3, 3],                    // u / v 阶次（≤ 7）
  "knots_u": [0,0,0,0, 0.5, 1,1,1,1],   // 长度 = nu + p + 1
  "knots_v": [0,0,0,0, 1,1,1,1],        // 长度 = nv + q + 1
  "ctrl":    [[x,y,z,w], ...],          // nv × nu 个，**行主序**（第 j 行第 i 个 = ctrl[j*nu+i]）
  "domain":  [-80, 80, -60, 60],        // 旧字段：仍接受但**忽略**（定义域用控制点 xy 极值）
  "frame":   [x,y,z,qx,qy,qz,qw]        // 可选；缺省 = t_b_p。控制点在这个局部系里
}
```

四条约定（错了会直接报错，不静默）：

1. **控制点单位是 mm**，且已在这个 `frame` 局部系里（导出脚本负责从模型系转过来）；`frame` 缺省 = `t_b_p`，加载时会按 `t_p_b · frame` **把控制点折算到 `p` 系**，`patch.frame` 统一写成 `t_b_p`；
2. `ctrl` 的个数必须 = `nu × nv`，其中 `nu = knots_u.len() − deg[0] − 1`；
3. **`domain` 已废弃**（仍接受、但不再读）：`(u,v)` 的定义域改用控制点 xy 极值，单位 mm，与 `points[].u_mm/v_mm` 同一口径（`p` 系）。曲面越陡，xy 参数化与真实点 xy 的差越大；
4. **`bezier` 不落盘**：加载时由 NURBS 编译（节点插入）出 Bézier 段，运行期计算全走它；改了 `.nurbs.json` 要重新跑 `3.2`（文件里的 `bezier` 不会被读）。

> 二次面（`params`）不转 Bézier：圆锥曲线要有理 Bézier 才精确，转过去掉精度。
> 所以"平面/柱/球"仍走 `params`，"自由曲面/R 角"才走 `nurbs`。

### 2.3 `points[]`：点位表

```jsonc
{
  "id": "h1",                        // 稳定 id；steps[].point 引用它（前缀按类型见下）
  "u_mm": 30.0, "v_mm": -12.0,       // **`p` 系面内坐标（mm）**：位置由 surface 在 (u,v) 处求交得到
  "kind": "hole",                    // hole / cross / hex / rect / slot / aruco / point
  "r_mm": 2.4,                       // 半径（圆孔/腰形槽用；其余 0）
  "axis": [1, 0, 0],                 // 可选：工具 X 沿它（`p` 系单位向量）；null = 只用 yaw
  "yaw_deg": 0.0,                    // 绕面法向的转角（度）；给了 axis 时作为附加旋转
  "on_surface": true,                // 是否在面上。false 时**必须**给 z_mm
  "z_mm": null,                      // 只给离面点（示教点/复位点）：沿基准面法向的高度
  "source": "detect:hole",           // `3.3` 写 `detect:<kind>`；手工点写 `manual`
  "note": ""
}
```

**三条铁律**：

1. **`id` 只增不改、不回收**——`3.3` 重复识别会就地更新坐标，但 id 不动，所以 `steps` 不用跟着改。id 前缀按类型分（`h` 孔 / `x` 十字 / `n` 六边形 / `r` 矩形 / `s` 槽 / `a` ArUco / `m` 手工），避免撞号；
2. **面高与法向不在点上**：位置 = `surface.point_at(u,v)`，姿态 = `surface.orientation(法向, yaw, axis)`。**别把 `z_mm`/`normal` 加回面上点**（`check_z` 会拒跑）——两个来源必然打架；
3. **手工加点**用 `id: "m1"`、`source: "manual"`；点在面外时 `on_surface: false` + `z_mm`。

### 2.4 `defaults`：全局默认

| 字段 | 默认 | 含义 | 什么时候改 |
|---|---|---|---|
| `approach_mm` | 20 | 接近高度（mm） | 工件上方障碍多 → 加大 |
| `lift_mm` | 0 | 抬起高度（mm）；0 = 不抬 | 点与点之间有凸起 → 加大 |
| `v_mm_s` | 100 | 过渡段速度（只影响采样密度，不是落盘速度） | 一般不动 |
| `feed_v_mm_s` | 10 | 进给/扫掠速度（mm/s） | **按材料/刀具定**，别沿用默认直接压 |
| `settle_s` | 0.2 | 默认段末停顿（秒） | 余振大 → 加大 |
| `fallback_mode` | 5 | `automode = none` 时的回退方案（1~5） | 一般不动 |
| `tool_axis_source` | `"feed"` | 工具 +Z 沿进给方向 / `"normal"` 沿 −n | 只影响斜进给（当前只支持沿法向） |

### 2.5 `steps[]`：八种工序（核心）

**通用字段**（每种 op 都可能有）：

| 字段 | 含义 |
|---|---|
| `op` | **必填**：`approach` / `sweep` / `retract` / `arc` / `helix` / `raster` / `contour` / `home` |
| `point` | 引用 `points[].id`（`home` 以外都必填） |
| `dwell_*_s` | 段末停顿（秒） |
| `orient` | 姿态来源：**只认 `tangent`**（工具 X 沿路径切向）。不写 = 用点自带的 `yaw`；写 `yaw`/`axis`/`fixed` 会**直接报错**（未实现，别让它静默落空） |
| `axis` | **预留未实现**：`[x,y,z]`，能写不报错，但**不参与姿态计算**、也不覆盖点的 `axis` |
| `tool_axis_source` | `feed` / `normal` 等；**预留未实现**：只被校验放行、不参与姿态计算 |

> `home` 必须写在 `steps[]` **末尾**：它是收尾动作（展开到它就停），后面还有步骤会被直接拒绝，避免"写了却没执行"。

#### ① `approach` 接近（最常用）

```jsonc
{ "op": "approach", "point": "h1",
  "depth_mm": 0.5,                 // 从工作面压入多少（正数 = 压入）
  "feed_v_mm_s": 8.0,              // 进给速度（覆盖 defaults）
  "approach_mm": 20.0,             // 上方高度（覆盖 defaults）
  "feed_dir": [0, 0, -1],          // 进给方向；默认 −n（沿法向压入）
  "approach_dir": [0, 0, 1],       // 上方方向；默认 −feed_dir
  "lift_mm": 0.0,                  // 进给后抬起多少；0 = 不抬
  "dwell_above_s": 0.3,            // 到上方后停多久
  "dwell_feed_s": 0.5 }            // 压入到位后停多久（工具作业时间）
```

**展开成 2~3 段**：过渡到上方（停 `dwell_above`）→ 进给（停 `dwell_feed`）→ 抬起（`lift_mm>0` 才有）。
**进给深度从工作面算**：`P_fed` 是"从上方沿 `feed_dir` 的射线 ∩ 深度面"，实际行程会打印。

#### ② `sweep` 扫掠（定高贴面移动）

```jsonc
{ "op": "sweep", "point": "h2",
  "height_mm": 1.0,                // 扫掠高度：相对**工作面**，全程都停在这个高度
  "v_mm_s": 30.0,                  // 扫掠速度（恒速）
  "lift_mm": 0.0,                  // 扫完抬起多少；0 = 不抬（覆盖 defaults.lift_mm）
  "dwell_end_s": 0.2 }             // 扫完停多久（覆盖 defaults.settle_s）
```

**展开成 1~3 段**：
① 从当前位置沿法向**竖直调整到 `height_mm`**（起点已在该高度时省掉）；② 在 `height_mm` 高度**沿工作面平移到本点**（扫掠本体，恒速，**全程贴着这个高度走**）；③ 抬起（`lift_mm>0` 才有）。

`height_mm` 是"工作面之上"的高度：`0` = 贴着工件表面（会碰，一般不这么写），`1~5mm` 是常见的贴面扫掠。

⚠ **扫掠段不走安全门**：安全门只作用于 op 之间的过渡段，把贴面路径改写成"抬到 10mm 再落下"会违背扫掠语义。
要防撞就把 `height_mm` 给够，或者先插一个 `retract` 抬刀。

#### ③ `retract` 抬刀

```jsonc
{ "op": "retract", "point": "h2",   // point 可省：省 = 就地在当前位置抬
  "height_mm": 25.0 }               // 沿该点法向抬到的绝对高度（相对工作面）
```

只沿法向抬到指定高度，不带作业（固定 1 段，没有 `dwell`）。给 `sweep`/`contour` 做前置。

#### ④ `arc` 圆周

```jsonc
{ "op": "arc", "point": "h3",
  "radius_mm": 10.0,               // 圆半径（以 point 为圆心）
  "angle_deg": 360.0,              // 扫过多少度
  "v_mm_s": 20.0,                  // 恒速
  "lift_mm": 5.0,                  // 走完抬起
  "dwell_end_s": 0.2 }
```

用于倒角 / 去毛刺 / O 形圈 / 圆孔周向涂胶。起点由程序算（圆上一点），前面会自动插一段"过渡到圆起点"。

#### ⑤ `helix` 螺旋

```jsonc
{ "op": "helix", "point": "h3",
  "radius_mm": 5.0,                // 螺旋半径
  "pitch_mm": 1.0,                 // 螺距（mm/圈，正 = 沿法向向内）
  "turns": 3.0,                    // 圈数（轴向行程 = pitch × turns）
  "v_mm_s": 15.0,
  "lift_mm": 0.0,
  "dwell_end_s": 0.2 }
```

螺旋轴 = **该点工作面法向**（钻进/退出）。用于钻孔、攻丝、螺旋点胶（避免直插痕）。

#### ⑥ `raster` 栅格（自动排栅格）

```jsonc
{ "op": "raster",
  "pitch_mm": 25.0,                // 行距：按 v 分行、行内按 u 排、相邻行反向（之字形）
  // "points": ["h1", ...],        // 可省：省 = 用整张点位表；给了就只对这一批点排
  "height_mm": 5.0,                // 相对工作面高度
  "v_mm_s": 20.0,
  "lift_mm": 5.0,
  "dwell_end_s": 0.2 }
```

**`pitch_mm` = 自动排栅格**：程序按 `round((v − v_min) / pitch_mm)` 把点分行，行内按 `u` 升序、相邻行反向，串成一条不交叉的之字路径——不用手工把点按走线顺序列进 `points[]`。
行距要按点阵的实际行距写：给小于行距会把一行拆成两行，给大了会把两行并成一行。
不写 `pitch_mm` 时按 `points[]` 给的顺序直连（老行为）。

#### ⑦ `contour` 轮廓

```jsonc
{ "op": "contour", "points": ["h1", "h2", "h3"],   // 顺序 = 走线顺序（这里省不掉）
  "height_mm": 3.0,                // 相对工作面高度
  "fillet_mm": 5.0,                // 拐角圆角半径（contour 用；raster 忽略）
  "v_mm_s": 20.0,
  "lift_mm": 5.0,
  "dwell_end_s": 0.2 }
```

把多个点连成**一条连续路径**（一段，换向不停）：`contour` 拐角做真圆弧圆角（C1），`raster` 保持尖角。

> ⚠ **换向处不减速**：段内只有一条速度曲线，拐角是"全速过弯"。速度要给保守（**≤30 mm/s 量级**），否则关节加速度会被校验拦下（笛卡尔时间律超限直接拒写）。

#### ⑧ `home` 回位

```jsonc
{ "op": "home" }                     // 回 current_state.json 的 current
// { "op": "home", "pose_id": 1 }    // 字段会被校验接受，但当前实现仍按 current 回位
```

关节空间 PTP 回到 `current_state.json` 的 `current`。**没有 `home` 时程序自动追加一段回起点**。

#### op 展开与停顿归属（写的时候要心里有数）

| op | 段数 | 停顿挂在哪 | 与上一段的关系 |
|---|---|---|---|
| `approach` | 2~3 | ①`dwell_above` ②`dwell_feed` ③— | ①接上一段抬起则**拼接**；②③独立 |
| `sweep` | 1~3 | 扫掠段挂 `dwell_end` | ①（竖直调整）接上一段抬起则拼接；②③独立 |
| `retract` | 1 | — | 接上一段抬起则拼接 |
| `arc` / `helix` | 2~3 | 方程段 `dwell_end` | 过渡段独立、方程段独立 |
| `raster` / `contour` | 1~2 | 路径段 `dwell_end` | 同上 |
| `home` | 1 | — | 独立 |

> **拼接**（merge）会把两段连成一条连续运动，接缝两侧各裁掉一部分点。所以：**进给/扫掠段永远独立**（它的末端是工艺点，不能被裁）；只有"抬起 → 下一段过渡"可以拼。

### 2.6 `observations` / `anchors`：一般不动

- `observations[]`：`3.2` 的原始识别结果（圆孔 `u/v/r/quality/frames/z_mm/normal`；旧名 `holes`，schema 4 起改名），是 `points[]` 的来源；
- `anchors[]`：已知真值孔（`u/v/r`），给孔通道做绝对锚；空数组 = 用标定板当锚（当前现场就是这样）。

### 2.7 常见编辑场景（改哪里）

| 想做的事 | 改哪里 |
|---|---|
| 某点压得更深 | 该 `approach` 的 `depth_mm` |
| 某点进给更慢（薄壁/易裂） | 该 `approach` 的 `feed_v_mm_s` |
| 某点作业后停久一点（等固化） | 该 `approach` 的 `dwell_feed_s` |
| 一个点做两道工序（先点胶再压装） | **写两个 `steps`，都 `"point": "h1"`**；中间用 `retract` 拉开 |
| 两点之间贴着某个高度走过去 | 用 `sweep`（`height_mm` = 离面高度，**全程停在该高度**；要防撞就把它给大一点） |
| 孔口倒角一圈 | `arc`（`radius_mm` 略大于孔半径、`angle_deg: 360`） |
| 钻孔下刀 | `helix`（`pitch_mm` 小、`turns` 按深度/螺距算） |
| 面填充（喷涂） | `raster`，`v_mm_s` ≤30 |
| 换刀/换料后回位 | `home` |
| 只想核对不改 | 菜单 `4.4 工序摘要`（只读打印数量） |

#### 图形化编辑（可视化终端 · 规划页签）

不必手改 JSON：规划页签点「修改工序…」，选择或加载工序文件（默认 `paths.process_targets_json`，当前即 `JSON/process_targets.json`）后，可逐点改工序（op 切换、参数编辑、添加/删除工序）与 `defaults`；空工序文件可在「＋ 新增工作点位」里填 id（留空自动 `mN`）/ u / v / kind / r / yaw 新增点位，点位卡片右上角「删点」在无工序/多点工序/紧固件标注引用时可删；点位卡片右上角 `↑` / `↓` 手动排序，或在「工作点位排序」里选初始工作点后点「自动排序」：

- 自动排序 = 从初始工作点出发的最近邻（可选 2-opt 优化，起点保持首位）；距离取工作面 `surface.point_at(u, v)` 的三维坐标，无面/域外退回 `(u, v, z)`；
- 排序把每个点的整套单点工序（`approach` / `sweep` / `retract` / `arc` / `helix`）作为一个组整体移动，组内顺序不变；`raster` / `contour` 等多点/区域工序排在点工序之后，`home` 固定在最后，它们不参与点位排序；
- 参数留空（显示「默认」）= 不覆盖、沿用 `defaults`；改成具体值才写入该条工序的覆盖值；切换 op 时只保留新 op 允许的字段；
- 保存时校验（字段白名单、点位引用、`home` 末尾、必填参数），工作面的 `surface` 以磁盘当前版本为准（后台重建的面不会被旧副本覆盖），通过后原子写回工序文件并保留观测、障碍等其它字段；不自动重新生成 `traj_process.json`，仍需走 `4 → 3`。工序、规划、视觉录制与参数/状态类 JSON 现位于 `my_arm_app/JSON/`：`process_targets.json`、`traj_planning.json`、`traj_process.json`、`traj_vision.json`、`spec_traj.json`、`current_state.json`、`screw_table.json`、`tool_calibration.json`。

### 2.8 校验规则（会被拒跑的情况）

| 情况 | 报错 |
|---|---|
| `schema` 不是 3 | "schema 2 已废弃：请按附录 I §2.1 重建" |
| 未知字段（含拼错） | "工序文件不是合法 JSON 或含未知字段" |
| `steps[].point` 找不到 | "找不到 point `hX`" |
| 某 op 写了不属于它的字段 | "op `approach` 不支持字段 `height_mm`（允许的字段：…）" |
| 缺 plane / 缺 points / 缺 steps | 对应的"请先 …"提示 |
| `defaults.fallback_mode` 不在 1~3 | 直接拒跑（1 PTP / 2 笛卡尔 / 3 伺服） |
| 某点 IK 不可达 / 超限位 | "目标 hX 的 IK 失败" 等 |

**生成是原子的**：任何一步失败都**不写出半份** `traj_process.json`（旧文件保持不变）。

### 2.9 最小可用示例（3 个点，两种工艺）

```jsonc
{
  "schema": 4,
  "surface": {
    "surface_id": "s20261129_101500", "plane_id": "p20261129_101000",
    "t_b_p": [0,0,0,0,0,0,1], "t_b_w": [0,0,0,0,0,0,1], "t_b_w_now": null,
    "model_id": "", "basis": "plane",
    "patches": [ { "params": [0,0,0,0,0,0, 0,0,1, 0],
                   "frame": [0,0,0,0,0,0,1],
                   "domain": [-200,200,-200,200],
                   "fit": { "rms_mm": 0.0, "max_mm": 0.0, "n": 1, "cond": 0,
                            "source": "plane", "fitted": true } } ]
  },
  "tool_id": 1,
  "defaults": { "approach_mm": 20.0, "lift_mm": 0.0, "v_mm_s": 100.0,
                "feed_v_mm_s": 10.0, "settle_s": 0.2,
                "fallback_mode": 5, "tool_axis_source": "feed" },
  "points": [
    { "id": "h1", "u_mm": 30.0, "v_mm": -12.0, "kind": "hole", "r_mm": 2.4,
      "yaw_deg": 0.0, "on_surface": true, "source": "detect:hole", "note": "" },
    { "id": "h2", "u_mm": 60.0, "v_mm":  10.0, "kind": "hole", "r_mm": 2.4,
      "yaw_deg": 90.0, "on_surface": true, "source": "detect:hole", "note": "" },
    { "id": "x1", "u_mm": 90.0, "v_mm":   0.0, "kind": "cross", "r_mm": 0.0,
      "axis": [1,0,0], "yaw_deg": 0.0, "on_surface": true, "source": "detect:cross", "note": "" }
  ],
  "steps": [
    { "op": "approach", "point": "h1", "depth_mm": 0.5,
      "feed_v_mm_s": 8.0, "dwell_above_s": 0.3, "dwell_feed_s": 0.5 },
    { "op": "retract", "point": "h1", "height_mm": 5.0 },
    { "op": "sweep", "point": "h2", "height_mm": 5.0,
      "v_mm_s": 30.0, "lift_mm": 0.0, "dwell_end_s": 0.2 },
    { "op": "arc", "point": "x1", "radius_mm": 8.0, "angle_deg": 360.0,
      "v_mm_s": 20.0, "lift_mm": 5.0, "dwell_end_s": 0.2 },
    { "op": "home" }
  ],
  "observations": [], "anchors": []
}
```

> 曲面工件的 `patches` 由 `3.2` 生成（`params` 是归一化的 10 个数），`domain` 是 `p` 系 `[u0,u1,v0,v1]`（Bézier 片按控制点 xy 极值给）；想手写就得自己保证 `‖A‖_F = 1` 与 `sign` 朝外——**不推荐手改面片**。

### 2.10 从 schema 3/2 重建（**没有自动迁移**）

`schema ≤ 3` 一律拒读。三处语义都变了，自动转换只能猜：

| 旧（schema 3） | 新（schema 4） |
|---|---|
| `plane`（一个平面位姿） | `surface`（面模型 + 四个标识 + `t_b_p`/`t_b_w` + `patches[]`） |
| `points[].z_mm` / `normal` | **删**。面高与法向由 `surface` 给；离面点才用 `z_mm`（沿基准面法向） |
| `points[]` 隐含"孔" | `kind` 显式（`hole`/`cross`/`hex`/`rect`/`slot`） |
| `holes[]` | `observations[]`（同义改名，只记原始检出） |
| `steps[]` | 结构不变；新增可选 `region` / `orient` / `axis`（`axis` 为**预留未实现**字段） |

**推荐流程**：备份旧文件 → 删掉 → `2.4 基准面标定` → `3.2 工作面识别`（平板选 1；有 STL/点云选 3/4）→ `3.3 工作点位识别`（选类型）→ 按 §2.9 手填 `steps[]` → `4.4` 核对 → `4.3` 生成。
**旧 `targets[]`（schema 2）的字段对照**（若手上有更老的文件）：

| 旧 `targets[]` 字段 | 新位置 |
|---|---|
| `id` / `u_mm` / `v_mm` | `points[]` 同名（`3.3` 自动生成，不用抄） |
| `z_mm` / `normal` | **删**（面模型接管；成了离面点的 `z_mm` 另说） |
| `h_mm` | 删（动作高度改由 op 的 `depth_mm`/`height_mm` 表达） |
| `wait`（ms） | `steps[]` 的 `dwell_feed_s`（秒） |
| `action`（touch/press/clearance） | `touch`→`approach depth=0`；`press`→`approach depth>0`；`clearance`→`retract` |
| `feed_v_mm_s` / `feed_offset_mm` | `steps[].feed_v_mm_s` / `depth_mm` |
| `defaults.mode` | `defaults.fallback_mode` |

---

## 3 `spec_traj.json`（规格导入）

**路径**：`paths.planning_traj_json` 的**父目录** + `spec_traj.json`（当前即 `robot_control\my_arm_app\JSON\spec_traj.json`，文件名**固定**）

**怎么用**：`4.1 手工规划` → 规划方式选 `2 导入文件`。
程序**起一个自己的子进程**，把这份 JSON 翻译成终端输入行喂进去——**等价于你手敲**，所以"顺序"极度重要（§3.7）。

### 3.1 顶层字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `tool_id` | int / null | 否 | 工具编号；`null` 或省略 = `config.json` 的 `tool.active_id` |
| `segments` | array | **是** | 至少 1 段，按顺序执行 |

> ⚠ `sim` / `cli` / `cwd` **都不在白名单**——写了会报"无法识别的字段：…（允许的字段：tool_id, segments）"，直接删掉。
> `sim` 段只属于 `_ai_handoff/tools/traj_from_spec.py` 自己的 `spec.json`（它用这一段决定"生成后要不要跑仿真"）；**Rust 的导入流程从不读它**，所以别把 `spec.json` 原样复制成 `spec_traj.json`——要么删掉 `sim` 段，要么改成 `dist_mm` 等本地口径。

### 3.2 段字段

| 字段 | 说明 |
|---|---|
| `mode` | `"free_pose"`（默认）或 `"joint"` |
| `pos` | free_pose 位置方程（§3.3） |
| `rot` | free_pose 姿态方程（§3.4） |
| `cartesian` | joint 专用：`true` = 用笛卡尔终点（配 `xyz_mm` + `rpy_deg`）；`false` = 用关节增量（配 `delta_rad`） |
| `delta_rad` | joint + `cartesian=false`：6 个数（J1..J6，**半径度**） |
| `xyz_mm` / `rpy_deg` | joint + `cartesian=true`：终点位置(mm) / 姿态(度) |
| `next` | `"merge"`（下一段拼接到本段末尾）/ `"separate"`（下一段独立）/ `"finish"`（结束保存）。缺省 = `finish`；**最后一段强制 finish** |
| `wait_s` | 本段**执行完**的停顿（秒，**0 允许**，缺省 1.0）；只有 `next` 是 `separate`/`finish` 时才问 |

### 3.3 位置方程 `pos`（6 种）

| `eq` | 附加字段 | `t=1` 落在哪 |
|---|---|---|
| `hold` | 无 | 起点（不动） |
| `line` | `dir: [x,y,z]`、`dist_mm`（带符号）、`scale`（幅值放缩，默认 1） | 起点 + 方向×距离 |
| `polyline` | `points: [{"dir":[x,y,z], "dist_mm": n}, ...]`、`scale` | 逐段累加 |
| `arc` | `tangent: [x,y,z]`（起点前进方向）、`radial: [x,y,z]`（起点指向圆心）、`radius_mm`、`angle_deg`、`scale` | 圆弧终点（**不约束到给定点**） |
| `goto` | `xyz_mm: [x,y,z]`（绝对坐标） | **精确落在该点** |
| `helix` | `axis: [x,y,z]`（螺旋轴）、`radial: [x,y,z]`（起点指向圆心）、`radius_mm`、`pitch_mm`（mm/圈）、`turns` | 螺旋终点（轴向 = 螺距×圈数） |

> **`goto` / `helix` 没有 `scale`**（点位是硬约束，不做相对放缩）。给它们写 `scale` 会报未知字段。

### 3.4 姿态方程 `rot`（3 种）

| `eq` | 附加字段 | `t=1` |
|---|---|---|
| `hold` | 无 | 起点姿态 |
| `axis` | `axis: [x,y,z]`、`angle_deg`、`spin`（自旋放缩，默认 1） | 起点姿态 × 绕轴旋转 |
| `goto` | `rpy_deg: [R,P,Y]`（度，ZYX 欧拉角） | **精确落在该姿态**（slerp） |

### 3.5 两种"同名不同义"的字段（别写错）

| 字段名 | 在 `process_targets.json` 里 | 在 `spec_traj.json` 里 |
|---|---|---|
| `points` | `steps[].points` = **点位 id 字符串数组**（`["h1","h2"]`） | `pos.points` = **折线段的 `{dir, dist_mm}` 对象数组** |
| `axis` | 无（轴固定为工作面法向） | `pos.axis`（螺旋轴）/ `rot.axis`（旋转轴）——**两处都有，含义不同** |

### 3.6 与终端问询的逐行对应（错位 = 全盘崩）

`build_steps` 按下面顺序产出输入行，**与手敲完全一致**：

```
工具编号（1 行）
每段：
  规划模式        1 行（0 free_pose / 1 joint）
  joint:
    是否笛卡尔终点 1 行（y/n）
    y → 终点 X,Y,Z 1 行 + R,P,Y 1 行
    n → 6 个关节增量 1 行
  free_pose:
    位置方程       1 行（0~5）
      hold         0 行
      line         3 行（方向 / 距离 / 幅值放缩）
      polyline     1 行段数 + 每段 2 行 + 1 行幅值放缩
      arc          5 行（切向 / 径向 / 半径 / 角度 / 幅值放缩）
      goto         1 行（X,Y,Z）
      helix        5 行（轴 / 径向 / 半径 / 螺距 / 圈数）
    姿态方程       1 行（0~2）
      hold         0 行
      axis         3 行（轴 / 角度 / 自旋放缩）
      goto         1 行（R,P,Y）
    与下一段关系   1 行（0 finish / 1 merge / 2 separate）
    本段停顿       仅 next 为 finish/separate 时 1 行
```

**这就是为什么字段必须严格**：少一行/多一行，后面全部错位一格。

### 3.7 四个示例

**A 最小可用**（直上 150mm，姿态不动）：

```json
{ "tool_id": 0,
  "segments": [
    { "mode": "free_pose",
      "pos": {"eq": "line", "dir": [0,0,1], "dist_mm": 150},
      "rot": {"eq": "hold"},
      "next": "finish" }
  ] }
```

**B 绝对点位 + 绝对姿态**（走到指定坐标、摆到指定朝向；不受前面误差影响）：

```json
{ "segments": [
    { "mode": "free_pose",
      "pos": {"eq": "goto", "xyz_mm": [400, 0, 300]},
      "rot": {"eq": "goto", "rpy_deg": [180, 0, 0]},
      "next": "finish" }
  ] }
```

**C 螺旋 + 拼接**（先直线接近，再螺旋下刀）：

```json
{ "segments": [
    { "mode": "free_pose",
      "pos": {"eq": "line", "dir": [0,0,-1], "dist_mm": 20},
      "rot": {"eq": "hold"}, "next": "merge" },
    { "mode": "free_pose",
      "pos": {"eq": "helix", "axis": [0,0,1], "radial": [-1,0,0],
              "radius_mm": 5, "pitch_mm": 1, "turns": 3},
      "rot": {"eq": "hold"}, "next": "finish" }
  ] }
```

**D 关节增量 + 停顿**（先走关节，停 2 秒，再扫一段）：

```json
{ "segments": [
    { "mode": "joint", "cartesian": false,
      "delta_rad": [0, 0, 0, 0.2, -0.1, 0],
      "next": "separate", "wait_s": 2.0 },
    { "mode": "free_pose",
      "pos": {"eq": "line", "dir": [1,0,0], "dist_mm": 80},
      "rot": {"eq": "hold"}, "next": "finish" }
  ] }
```

### 3.8 已知限制（写之前先知道）

| 限制 | 说明 |
|---|---|
| **停顿下限已放开** | `wait_s` 可写 0（缺省仍 1.0）；`0 < t < 0.05` 会打印提示 |
| **末段停顿被清零** | 最后一段的 `wait_s` 不生效（定稿强制 0） |
| **拼接失败会降级** | 转角 > 0.9 rad（≈51.6°）、可用长度不足、两侧点数不够 → 批处理下**静默改成独立段 + 1.0s 停顿**（产物与预期不符但退出码 0）。要拼得稳：相邻方向夹角 < 30°、两段都不短 |
| **序列错位不再静默** | `ask_next` 的 EOF 已改成 `Cancel`：序列提前耗尽会**报错退出**，不再写出半截轨迹 |
| **失败只回 `Ok(false)`** | 子进程失败时菜单只提示"导入失败"，看不到结构化原因；**看终端输出**（父进程会转发） |
| **基准是 `traj_planning.json`** | 产物写 `traj_planning.json`（不是 `traj_process.json`），`source="planning"` |
| **起点** | 读 `config.json` 的 `planning.start_source`（`current_state` / `default_joint` / `zero`），**没有命令行选项** |

### 3.9 校验方法

1. **先看行序列**：导入时终端会逐行打印"第 N 行 ← 内容"，**核对行数与 §3.6 一致**；
2. **看产物**：成功后 `traj_planning.json` 的 `segments[].duration` / `automode` 是否合理；
3. **用日志**：`python _ai_handoff\tools\run_arm_app_logged.py` 起程序，全程落 `logs/log_*.log`；
4. **体检轨迹**：`python _ai_handoff\tools\inspect_traj.py traj_planning.json`。

---

## 4 两份文件差异对照

| 维度 | `process_targets.json` | `spec_traj.json` |
|---|---|---|
| 坐标系 | 工作面系（`u/v/z/normal`） | 基座系（相对位移或 `goto` 绝对点） |
| 点的来源 | `3.2` 自动 + 手工 | 人写 |
| 工序 vs 方程 | **op 语义**（approach/sweep/…） | **方程**（line/arc/goto/helix） |
| 进给速度 | `feed_v_mm_s`（逐 op） | 无（spec 不控制速度，走 S 曲线） |
| 停顿 | 段末（`dwell_*`） | 段末（`wait_s`） |
| 产物 | `traj_process.json`，`source="process"` | `traj_planning.json`，`source="planning"` |
| 失败粒度 | 整份拒跑（带 op 编号） | 子进程 `Ok(false)` |
| 时间律 | 进给/扫掠 = 笛卡尔等速；过渡 = 关节弧长 | **全部关节弧长**（不定速） |

---

## 5 常见报错速查

| 报错 | 原因 | 改法 |
|---|---|---|
| "schema 2 已废弃" | 旧工序文件 | §2.10 重建 |
| "工序文件不是合法 JSON 或含未知字段" | 拼错键 / 留了 `//` 注释 / 旧字段 | 对照 §2 的字段表逐字核对 |
| "找不到 point `hX`" | `steps[].point` 写错 / 点被清空 | 核对 `points[].id` |
| "op `X` 不支持字段 `Y`" | 给这个 op 写了不属于它的字段 | 按 §2.5 的 op 字段表删掉 |
| "Unknown field `cli`"（spec） | 旧文档的 `cli`/`cwd` | 删掉这两项 |
| "位置方程 `X` 不认识" | eq 写错 | 用 `hold/line/polyline/arc/goto/helix` |
| "goto 需要 xyz_mm" | 缺字段 | 补 `"xyz_mm": [x,y,z]` |
| "helix 需要 axis/radial" | 缺字段 | 补轴与径向向量 |
| "方向向量长度为 0" | 写了 `[0,0,0]` | 给非零向量 |
| "拼接失败"（日志里） | 转角过大 / 段太短 | 减小两段夹角，或改 `next: "separate"` |
| "安全性校验未通过"（手工跑 spec） | 超限位/奇异 | 停下人工接管；批处理模式下会直接中止 |

---

## 6 工具与命令

| 目的 | 命令 |
|---|---|
| 工序摘要（只读） | 菜单 `4 轨迹制作 → 4 工序摘要` |
| 生成工序轨迹 | 菜单 `4 轨迹制作 → 3 工序文件`，或 `arm_app.exe --internal-op` |
| 导入 spec | 菜单 `4 轨迹制作 → 1 手工规划 → 2 导入文件` |
| 全程日志 | `python _ai_handoff\tools\run_arm_app_logged.py` |
| 轨迹体检 | `python _ai_handoff\tools\inspect_traj.py <轨迹文件>` |
| 孔表绝对精度 | `python _ai_handoff\tools\diag_abs_accuracy.py --gt-step 25` |

---

## 7 与附录 I 的对应

| 本文 | 附录 I 章节 |
|---|---|
| §2 工序文件字段 | §2.1 文件结构 / §2.2 op 目录 / §2.3 展开不变量 / §2.4 高度传播 / §2.5 id 提拔 |
| §2.7 场景 | §2.2 / §2.3 |
| §3.6 行序 | 3.5（spec 通道的问题）/ 9（问询层） |
| §3.8 限制 | 3.5 / 7（拼接）/ 8（校验） |
| "为什么这样设计" | 全文；红线见 12 |
