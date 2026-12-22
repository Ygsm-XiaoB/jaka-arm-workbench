# 附录 K：仿真功能升级方案

> **状态：定稿。** 本文只写"现在是什么样、为什么这么定"，以及往哪儿升级。
> 实证代码：`../robot_control/my_arm_app/src/sim/{scene,preview}.rs`（**2026-12-06 `R29-83/84` 起，
> 已并进生产菜单 `5 仿真预览`**）。
>
> 用途：**不接机械臂、不接相机**时，把 `process_targets.json` 里的几何（基准面 / 工作面 /
> 障碍 / 工作点）连同 A5 模型、工具一起摆进 Bullet，可播放轨迹、可暂停跳帧，用于目视检查
> `p` 系几何与轨迹；并为 `5 仿真预览` 的升级提供已验证的实现与口径。
>
> 配套材料在 `../_analysis/R29_analyze_20261205_02/`：
> [`界面文字对照清单`](../_analysis/R29_analyze_20261205_02/界面文字对照清单_20261205.md)、
> 截图、只读脚本与运行日志。

---

## 1. 运行方式

**只有一个入口：菜单 `5 仿真预览`**（`app::run::sim_preview`）。它问轨迹文件后直接调
`scene::run(ScenePlayback { traj, ..Default::default() })`：从起点播到末帧自动返回，
且不接管 stdin（全进程唯一读 stdin 的是 `input_hub`）。

`ScenePlayback` 的字段就是原来的命令行开关，需要时从代码里给：

| 字段 | 作用 |
| --- | --- |
| `traj` | 轨迹文件；`None` = 只看场景 |
| `start` / `rate` / `paused` / `looping` | 起始帧 / 倍率 0.05~4.0 / 启动即暂停 / 播完回开头 |
| `exit_at_end` | `true` = 播到末帧就返回（菜单 `5`）；`false` = 停在末帧 |
| `terminal_control` | 是否起 stdin 读线程做播放控制（**生产菜单必须 `false`**） |

- **状态回显**：窗口**标题栏**（`仿真预览  帧/总帧  百分比  时间  x倍率  播放|暂停`）。
  Bullet 的 GUI 不上报键盘、也不渲染 `add_user_debug_text`，标题栏是唯一可靠的显示位。
- `terminal_control = true` 时终端命令：`pause/p` · `play/g` · `next [n]` · `prev [n]` ·
  `seek N` · `rate X` · `quit/q`。**这个诊断程序已按用户要求删除**，要交互就临时在代码里打开。

---

## 2. 最终场景配置

### 2.1 元素与参数

| 元素 | 实现 | 关键参数 |
| --- | --- | --- |
| **基准面** `T_b_p` | 正交网格**线**（不是板） | 间距 `20mm`；范围 = 面片域外扩 20mm；青色 `(0,128,184)`；整体沿 `p` 系 **−Z 下移 0.5mm** |
| **工作面** | `MeshData` 三角网格 + 等参线 + 域边框 | 采样 `91×91`；铜色 `(0.80,0.50,0.22)` alpha 1.0；高光 `(0.3,0.2,0.2)`；`DOUBLE_SIDED`；等参线每方向 3~4 条（`stride 13`）+ 4 条域边框，沿**局部法向抬 0.3mm** |
| **障碍** `obstacles[]` | 圆柱，**带碰撞形状** | 半径 `r_mm`、高 `h_eff_mm`；轴对齐面法向；底面贴面；红色 |
| **工作点** `points[]` | debug 点 + 文本 + 孔圈 | 点与孔圈沿**面法向抬 2mm**；文本再抬至 10mm；品红；`r_mm>0` 画 24 边形孔圈 |
| **`p` 系三轴** | 3 条 debug 线 | 长 80mm，红/绿/蓝 |
| **工具** | `MeshData` 圆柱 + 30° 锥尖 | 48 段；半径 6mm；轴沿**法兰 +Z**；根部在法兰 xy 偏移 `(−0.53, −26.30)mm`；尖端 `z=123.35mm`；锥角 30°（锥高 ≈22.4mm）；材质**从引擎读机械臂的 rgba** + 高光 `[1,1,1]` |
| **机器人** | `SimJakaA5`，`base_fixed` | 末端按名字 `end_effector_link_name("J6")` → link 6 |

### 2.2 渲染 / 光照 / 窗口

| 项 | 值 | 理由 |
| --- | --- | --- |
| 背景 | 引擎默认（浅蓝灰 `178,178,204`） | 不设 `RgbBackground` |
| 光源 | 工作面**正上方**（域中心 + 5m） | 漫反射 ∝ cos(法向, 光线)，顶部光源让曲面亮度趋同 |
| 阴影强度 | **0.0**（无阴影） | 阴影区只有环境光，观察上是"最干净"的状态 |
| 渲染开关 | 引擎默认 | 不额外设置 |
| DPI | **Per-Monitor V2**（窗口创建前声明） | 不声明时 Windows 按 125% 虚拟化，界面发虚 |
| 窗口 | **普通最大化**（保留标题栏与任务栏） | 不做无边框全屏 |

---

## 3. 坐标系与单位（唯一换算入口）

同一份数据里三套单位并存，全部叫"坐标"：

| 量 | 单位 | 出处 |
| --- | --- | --- |
| `(u,v)`、`domain`、`r_mm`/`h_mm`、`T_b_p` 平移 | **毫米** | 落盘 / 终端口径 |
| `Hit.point`、`SurfPatch::hit_uv` 返回的点 | **米** | 规划端内存口径 |
| Bullet 场景（URDF、mesh 顶点、位姿） | **米** | — |

换算只允许在 `p_pose_m()` 做一次（平移 ×0.001，旋转不动）。**别把 `hit.point` 再乘 1000**。

另有一条口径：`T_b_p` 的 **+Z 朝外**（朝工件外侧），与工具/法兰 +Z 朝内相反。
画面片时法向直接取 `hit_uv` 的返回值，不要自己用 −Z 重建。

---

## 4. 实现要点（改动时别踩回去）

### 4.1 逐面片求交，不要用 `Surface::point_at`

`Surface::point_at` 会在**所有** face 里取最近的入射根，多面片时会把 A 片的点画到 B 片上。
采样一律走 `SurfPatch::hit_uv(u, v)`，它只在本片内求交。

### 4.2 面片必须双面索引

Bullet 的 debug drawer 会剔背面：只写一套索引时，从法向反侧看就是一片空白。
所以每格写两套绕序（正面 + 镜像背面）。

### 4.3 共面元素必须错开

面、基准网格、等参线、工作点都在同一层，不错开就互相吃深度：

- 基准网格沿 `p` 系 −Z 下移 **0.5mm**；
- 等参线与域边框沿**局部法向**抬 **0.3mm**；
- 工作点/孔圈沿法向抬 **2mm**，文本抬到 **10mm**。

### 4.4 关节必须用**位置电机**驱动，不能 `reset_joint_state`

这是"机械臂抖动"的根因：

| 方式 | 结果 |
| --- | --- |
| `move_traj`（内部 `set_joint_motor_control_array`） | **平滑** |
| 逐帧 `reset_joint_state` / `reset_joint_states_multi_dof` | **抖**（每帧触发内部状态重算） |

`seek()` 现在发 `set_joint_motor_control_array(..., ControlModeArray::Position(q))`，
与 `move_traj` 同一条通路。代价是几十毫秒跟随滞后。
**机器人必须保持正常质量**——设成 kinematic（`mass=0`）会让电机失效。

### 4.5 工具的真实位姿：轴沿法兰 +Z，不是 `off` 的方向

`tool_calibration.json` 的 `offset_mm_deg = (x, y, z, 0, 0, 0)` —— **旋转全 0**，
意思是工具**平行于法兰轴**、只在法兰 xy 平面上偏心：

```
根部 = (x, y, 0) = (−0.53, −26.30, 0) mm
尖端 = (x, y, z) = (−0.53, −26.30, 123.35) mm
轴向 = 法兰 +Z
```

把 `off` 的方向当轴向会得到"工具与法兰差 12°"的错误观感（`atan(26.3/123.35)`）。

工具顶点直接给在**法兰系**里，body 位姿每帧贴法兰（`follow_tool`，每步一次）。
材质**运行时从引擎读**机械臂的 `rgba_color`（`get_visual_shape_data`），不手抄 URDF 值。

### 4.6 关节点位由 `seek` 写，帧号不变就不重设

`last_seek` 记录已设置的帧号，暂停时不碰物理状态，画面才真正冻结。

### 4.7 做"合成图 → 生产检测链"实验时，仿真侧有四条硬约束（EXP-36）

这四条都是**仿真环境**的问题，修它们不碰生产代码；违反任意一条，量出来的"检测链误差"主要是仿真器的：

1. **黑格必须满格**（边长 = 格距，相邻黑格只在角点接触）。缩到 `0.38·sq`（留 2.4mm 缝）会让
   同一场景的姿态误差从 **0.0175° 涨到 0.244°**——EXP-35 那条"0.244° 固定偏置"就是缩比造的。
2. **背景台面必须覆盖整个视场**（≥2000×2000mm）。600×500mm 在 30° 斜视时不够，
   会露出 TinyRenderer 的**空场景白底 255** → 直方图三峰 → **Otsu 跳到 202** → 整幅被判"暗"、检出 0。
   真机背景是"无限远"的桌面/墙，不存在这种白洞。
3. **≥2× 超采样 + 主点对齐内参**（见 §16.3 的 R30 修正）。
4. **检测/编号/PnP/建面一律调生产函数**，不要复刻 `detect_cv::find_blocks`。
   复刻一旦与生产有差异，"仿真能检出"就不能推回实机。

**速度提示**：工作面做法面求交时不要用 `Surface::hit_ray`（逐像素 Newton，1280×800 实测单核
**633 s 还没跑完**）；用"射线与基准面求交 → 在该 `(u,v)` 找所属面片 → `hit_uv` 闭式"两步迭代，
整幅图 **3 s** 出（差异 <0.1mm，起伏几 mm 的面足够）。

---

## 5. 几条必要说明（解释"为什么定成这样"）

1. **曲面的明暗带不是渲染 bug**。该面 `rms 3.3mm / max 24mm`（深度建面的结果），
   只要受方向光照射，起伏就会以明暗带/等高线的形式显现——这是数据形状。
   实测结论：**统一法向前后逐像素无变化**，说明 Bullet 的 mesh 走平面着色、顶点法向基本不参与；
   交错对角线三角化也无效（只改变了边界走向）。
2. **阴影设 0 的理由**：用户观察到"被机械臂阴影覆盖的区域没有纹理"——阴影区只有环境光，
   那正是想要的观感，所以把阴影强度直接压到 0。
3. **工具材质差异的根因**：工具原是 Bullet 内置 `Cylinder`（曲面法向着色），
   机械臂是 URDF mesh（三角形法向着色），两条渲染路径必然不一致。改成 `MeshData` 后一致。
4. **UI 文字缺前 2~3 个字母**：Bullet 的面板用固定像素坐标，canvas 起点写死 `x = 8`，
   叠加字体左边距就被裁在 canvas 外。Rust 侧没有修改 UI 布局的接口，只能改 C++ 或接受。
   （对照清单见 [`界面文字对照清单`](../_analysis/R29_analyze_20261205_02/界面文字对照清单_20261205.md)）

---

## 6. 已知限制

| 限制 | 说明 |
| --- | --- |
| Bullet UI 文字左边缘被裁 | canvas `x=8` + 字体左边距；只能改 C++ |
| 字体只有 ASCII | `TwFonts` 位图字体，无法显示中文；要中文化必须连字体层一起改 |
| 相机固定透视投影 | `reset_debug_visualizer_camera` 只能调距离/角度/目标点，无正交选项 |
| 键盘完全不可用 | `get_keyboard_events` 恒为空，`add_user_debug_text` 也画不出来；交互走终端 |
| 工具无真实模型 | 简化为圆柱 + 30° 锥尖，不建模锥度/刃形 |
| 障碍样本当前 0 个 | `process_targets.json` 里 `obstacles[]` 为空，红色圆柱需手改 JSON 才可见 |

---

## 7. 验收清单（当前状态）

- [x] 场景元素齐全：基准网格 39 条线、工作面 16200 三角形（双面）+ 1264 段等参线、工作点 4 个、`p` 系三轴
- [x] 机器人 `exam_robot` 加载，末端 link = 6（J6）
- [x] 工具：圆柱 R=6mm / L=123.35mm，根部在法兰 xy (−0.5, −26.3)mm，30° 锥尖，材质与机械臂同源
- [x] 回放：9 段 / 2216 点 / 27.61s，播放接近实时（10s 实际 ≈ 9.2s 轨迹）
- [x] 暂停冻结：帧号不动、画面不动，标题栏显示"暂停"
- [x] 前进/后退：`next 120` + `prev 40` + `--start 500` → 落在 580，与算术一致
- [x] 抖动已消除（电机驱动）
- [x] DPI 感知：界面清晰
- [x] **已并进 `5 仿真预览`**（2026-12-06，`R29-83/84`）：场景与播放器搬进 `src/sim/scene.rs`，
  生产菜单与诊断共用一份实现；生产侧 `exit_at_end=true`、不接管 stdin（stdin 归 `input_hub`）
- [ ] `obstacles[]` 圆柱未验证（样本为 0）
- [ ] UI 文字完整性（受 canvas 布局限制，如上述）

---

## 8. 合成相机（`get_camera_image`）· 使用方法

### 8.1 它是什么

Bullet 自带的**离屏渲染**：给定视图/投影矩阵，把当前场景渲染成三张图，**不依赖任何真实相机**。

```rust
pub fn get_camera_image(&mut self, request: &CameraImageOptions) -> BulletResult<CameraImage>

pub struct CameraImage {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,              // 彩色（可转灰度）
    pub depth: Vec<f32>,            // 深度缓冲，单位**米**
    pub segmentation_mask: Vec<i32>, // 每像素对应 body id
}
```

`CameraImageOptions` 关键字段：`width/height`、`view_matrix: Option<[f32;16]>`、
`projection_matrix: Option<[f32;16]>`、`renderer: Option<Renderer>`、
`light_direction/light_color/shadow` 等（这些是**出图专用**，与 GUI 的光照设置独立）。

矩阵不用手算：

```rust
let view = PhysicsClient::compute_view_matrix(eye, target, up);              // [f32;16]
let proj = PhysicsClient::compute_projection_matrix_fov(fov, aspect, near, far);
```

### 8.2 三种用法（按对项目的价值排序）

| 用途 | 做法 | 价值 | 前提 |
| --- | --- | --- | --- |
| **手眼数学验证** | 合成"完美观测"（PnP 结果由真值位姿反算）+ 真值 FK → 喂 `handeye.rs` 的 AX=XB | **最高**：能零硬件验证"零空间归一化→取反→正交化"三步与米/毫米换算（历史上差 180°、差 291mm 都出在这） | 不需要图像管线，只要位姿 |
| **3.2 深度建面回归** | 合成 `depth` → 转 `u16` 毫米 → 喂 `depth_cloud_from_camera` | 高：两级时域降噪 / 中心向两侧扫描 / `from_points` → NURBS 降级 这条链只有真机验过；合成可用已知曲面查还原误差 | 需要 `Frame.depth` 有数据（见 8.3） |
| **3.3 识别鲁棒性** | 造不同孔径/倾角/遮挡，跑 `feature_detect` 的形状分类 | 中：能批量造样本，但合成图与真实板的纹理/反光差异大 | 需要灰度图 |

**做不到的**：真实噪声、畸变、反光、低对比度、真实精度（RMS 0.199px）、尺度自检 EXP-08
（那条要求机械臂真的移动，合成不产生真实尺度）。

### 8.3 接进项目的方式

项目的取帧抽象是 `FrameSource`（`vision/frame.rs`），所以**不改业务代码**，只加一个源：

```rust
// vision/camera.rs::open_source 里加分支
"sim" => Box::new(SimCameraSource::new(...)),
```

`SimCameraSource::grab()` 的骨架：

```text
1. 用 FK 拿法兰位姿 T_b_f（米）
2. 相机位姿 T_b_c = T_b_f · T_f_c      // T_f_c 用 config 的 camera.to_flange（米）
3. eye = T_b_c.translation；target = eye + R·z；up = R·y
4. view = compute_view_matrix(eye, target, up)
   proj = compute_projection_matrix_fov(fov, w/h, near, far)
   //  fov 要由标定内参反算：fov = 2·atan(h / (2·fy))
5. client.get_camera_image(&CameraImageOptions { width, height,
       view_matrix: Some(view), projection_matrix: Some(proj), ..Default::default() })
6. depth（米）→ u16 毫米、0 表示无效（Frame.depth 的约定，见 frame.rs 的 DEPTH_UNIT_MM）
   rgba → 灰度（坐标准确的话直接取 R 通道）
7. 返回 Frame { gray, depth: Some(..), depth_w, depth_h, .. }
```

### 8.4 三个必须注意的地方

1. **`Renderer` 的可用性**：`Renderer::BulletHardwareOpenGl` 在 DIRECT 模式不可用；
   TinyRenderer 两边都能用但慢（每次取帧几十毫秒量级）。**造几十张图做回归够用，实时不够**。
2. **没有畸变模型**：合成是理想针孔。喂给项目前要把 `vision.camera.intrinsics` 的
   `k1/k2/p1/p2` 置 0，否则 PnP 会把畸变补偿套在无畸变图上，反而引入误差。
3. **光照与 GUI 独立**：`CameraImageOptions` 的 `light_*` 与我们在 GUI 里设的
   `LightPosition` / `ShadowMapIntensity` 是两套，出图时要单独给。

### 8.5 建议的第一步

先做**手眼数学验证**（不需要图像管线、不需要 `FrameSource`）：用合成观测直接喂
`handeye.rs`，看它能否解出与真值一致的手眼（含零空间三步）。这是目前唯一"零硬件、
出错代价最大"的一环。
> **已完成（2026-12-06，EXP-17）**：真值 `X` 解回误差 2.8e−14mm；符号/单位反例分别差 175.4° / 127mm；
> σ=0.1mm 噪声下 p95 0.456mm。探针已按用户要求删除，源码归档在 `_analysis/R29_analyze_20261206_01/probes/`。

---

## 9. 与 `collision.rs` 的互校方法（保留给后续）

项目自建自碰撞是**胶囊近似**（工具 = 法兰原点沿工具 Z 偏移、R=100mm；连杆 = 相邻 link 原点
连线、R=60mm；排除腕部 2 段；工具 0 跳过）。场景建好后可用 Bullet 的真实几何互校：

1. **工具 vs 障碍圆柱**：`get_closest_points(tool, obstacle, distance=0.2)` 与安全门
   `s_eff = min(面距离, 障碍距离)` 里的障碍项比；差异应只来自"圆柱 vs 胶囊"的几何差。
2. **面片距离场**：`Surface::signed_distance(p_p)`（解析）vs `ray_test_batch` 从点沿 −法向
   打射线到网格的命中距离；判据只需量级一致（采样弦高 ≈0.4mm + 网格法向误差）。
3. **自碰撞**：`perform_collision_detection` 全场景一帧，与 `inspect_self_collision` 的
   "无碰撞"结论对照；差异只应来自胶囊的保守性。

> `get_closest_points` 的 `distance` 是**搜索半径**，超出范围的返回空——别用 0 当"全部"。

---

## 10. NURBS 采样策略（定稿参数）

- `GRID = 91`（91×91 采样点）。理由：31 时能看出多面体感、45 仍有明显斜纹；
  91 的三角形在 444×238mm 域上约 5×2.6mm。
- 弦高估算：三阶 B 样条在 91×91 下约 `L/90² ≈ L/8100`，`L≈360mm` → **≈0.04mm**，
  足够"看形状"，但**不能当测量真值**（面本身 `rms 3.3mm`）。
- 失败格点：`hit_uv` 返回 `None` 的格点**丢顶点**，该格两个三角形一并跳过（零面积三角形会让
  Bullet 报错）。域边界如果成片失败，网格会出现"豁口"——那是**真实信号**（该处求交失败）。
- 生成顺序：**顶点先换到 `b` 系、`body.pose = identity`**，这样"换件"只影响采样那一刻的变换，
  渲染期不会再套一层。
- 代价：91×91 = 8281 次 `hit_uv`，启动多几秒（可接受）。

---

## 11. 本次对话的其他定稿事实（不属于主线，但后续会用到）

### 11.1 `rsbullet 0.4.0` 的能力边界（源码核对结论）

`rsbullet-core` 的 `PhysicsClient` 暴露 **125 个公开方法**，是 pybullet 的完整封装：

| 能力 | API |
| --- | --- |
| 几何 | `create_visual_shape` / `create_collision_shape` / `create_multi_body`；`VisualGeometry` 有 `Sphere/Box/Capsule/Cylinder/Plane/Mesh{file}/MeshData{vertices,indices,normals,uvs}` |
| 调试图元 | `add_user_debug_line` / `add_user_debug_points` / `add_user_debug_text` / `remove_all_user_debug_items` |
| 相机 | `reset_debug_visualizer_camera` / `get_debug_visualizer_camera` / `compute_view_matrix` / `compute_projection_matrix_fov` / `get_camera_image` |
| 几何查询 | `ray_test_batch` / `get_closest_points` / `perform_collision_detection` / `get_contact_points` |
| 状态 | `get_link_state`（`world_link_frame` 才是法兰帧）、`get_joint_states`、`get_visual_shape_data`（含 `rgba_color`） |
| 驱动 | `set_joint_motor_control_array`（位置电机，**平滑**）/ `reset_joint_state`（硬设，**会抖**）/ `reset_joint_states_multi_dof` |
| 可视配置 | `configure_debug_visualizer`：`Flag` / `LightPosition` / `ShadowMapIntensity` / `ShadowMapResolution` / `RgbBackground` / `ShadowMapWorldSize` |

### 11.2 交互与界面的三条硬限制

| 限制 | 实测结论 |
| --- | --- |
| 键盘 | `get_keyboard_events` **恒为空**；改用 `GetAsyncKeyState` 轮询也无效（窗口不接收/不上报）。**只能用 stdin 终端命令** |
| 调试文字 | `add_user_debug_text` 在本项目里**画不出来**（看不见）；状态回显只能写**窗口标题栏**（`SetWindowTextW`） |
| UI 字体 | `TwFonts` 是 **ASCII 位图字体**，无中文字形；要中文化必须连字体层一起改（换 TTF + 走 fontstash） |

### 11.3 环境与偶发问题

- **DPI**：本机屏幕 2048×1280、缩放 **125%**；不声明 DPI 感知时界面发虚、文字错位。
  必须在**窗口创建前**调 `SetProcessDpiAwarenessContext(-4)`（Per-Monitor V2）。
- **偶发崩溃**：极小概率出现 `Error: Unexpected Bullet status. expected=53 actual=55`
  （场景构建期退出），紧接着重跑即正常。与 `R29-47` 单测里的 `expected=6 actual=7` 同类，
  疑为 Bullet 共享内存的偶发冲突，**不是本工具引入**。
- **编译坑**：进程未退出时 `cargo build` 会报
  `failed to remove ... exe: 拒绝访问 (os error 5)`——跑测试前先 `Stop-Process`
  （现在就一个 `arm_app.exe`，关窗口再编即可）。

### 11.4 当前用到的真实数据（样本）

| 文件 | 内容 |
| --- | --- |
| `process_targets.json` | schema 4；1 个 patch（NURBS `deg=[3,3]`、286 控制点、`rms 3.31mm / max 24mm`）；4 个工作点（全为 `hole`）；**0 个障碍**；14 条观测 |
| `work_traj.json` | 9 段 / **2216** 个伺服点 / 27.61s；`automode` 2 为主 + 末段 1 |
| `tool_calibration.json` | 工具 1：`offset_mm_deg = (−0.53, −26.30, 123.35, 0, 0, 0)`，`rms 1.63mm` |

> 注意：`process_targets.json` 的 `patch.params` 是 `[0.0 ×10]`，真实几何在 `nurbs` 里
> ——这是"二次面拟合失败 → 降级全局 NURBS"的结果，采样必须走 `hit_uv` / NURBS，不能按二次面公式算。

---

## 12. 给"仿真功能升级"的入口（下一轮从这开始）

### 12.1 现状盘点

| 入口 | 场景内容 | 交互 | 位置 |
| --- | --- | --- | --- |
| `5 仿真预览`（生产菜单） | **已含完整场景**（基准网格/工作面/障碍/工作点/工具） | 无终端控制（播完退出） | `src/sim/{mod,scene}.rs` |
| `7 仿真同步` | 真机镜像 | 需要真机 | `lib.rs::run_mirror` |

### 12.2 三条升级路径（按性价比）

1. **[已完成 · `R29-83/84`] 把场景能力并进 `5 仿真预览`**：实际落地为**仿真独立模块**
   `src/sim/{mod,scene}.rs`（**不在 `execution/` 里**，用户要求仿真与执行分开），
   `scene::run(ScenePlayback)` 承担场景 + 播放器；**没有 `run_sim` 薄封装**，
   菜单 `5` 在 `app::run::sim_preview` 里直接构造 `ScenePlayback`。播放循环是**逐帧**
   （8ms/帧、位置电机），不再用 `move_traj` 一跳到底；生产侧 `exit_at_end=true` 播完返回。
   诊断 `examples/sim_scene.rs` 已按用户要求删除，交互控制只在 `terminal_control=true` 时可用。
   **注意**：逐帧必须走位置电机（见 §4.4），否则抖。
2. **接入合成相机**（§8）：先做手眼验证探针，再考虑 `"sim"` 取帧源。
3. **UI 中文化**：先补字体层（TTF + fontstash），再改 30~40 处字符串 + CMake 加 `/utf-8`，
   见 [`界面文字对照清单`](../_analysis/R29_analyze_20261205_02/界面文字对照清单_20261205.md)。

### 12.3 升级时必须守住的口径

- 单位三套、换算只在 `p_pose_m`；
- 逐面片 `hit_uv`，不跨片；
- 双面索引；
- 共面元素四层错开（0.5 / 0.3 / 2 / 10 mm）；
- 关节走位置电机，机器人保持正常质量；
- 工具轴 = 法兰 +Z，根部在 xy 偏移处；
- 材质从引擎读，不手抄。

---

## 13. 为什么没用 Gazebo / ROS 2（环境已探查，结论保留）

本机装有 **WSL2 Ubuntu 22.04.5**（不是双系统），里面 **ROS 2 humble + Gazebo Classic 11.10 +
Gazebo Sim 6.18 + RViz2** 齐全，`gazebo_ros` / `ros_gz` / `cv_bridge` 都在，
WSLg 可用（`DISPLAY=:0`，无 `/dev/dri`，OpenGL 走 D3D12 核显），`.wslconfig` 限 6GB / 4 核
（主机 15.3GB / 24 线程），`/mnt/e` 可直接读写。

**可以搭，但本次没搭**，理由：

| 维度 | Bullet（已用） | Gazebo / ROS 2（未用） |
| --- | --- | --- |
| 进程/坐标系 | 与项目同一进程、同一 `b` 系、同一 `SimJakaA5` | 跨 WSL/Windows，要重定义坐标系与桥接 |
| 依赖 | 项目本来就有（`rsbullet`） | 要另建 world、URDF→SDF、桥接图像 |
| Rust 工程 | 原地可用 | **不能搬**（MSVC + OpenCV vc16 + Orbbec DLL + LLVM20 + bullet 资源导出 + Windows 专有 API） |
| 相机 | `get_camera_image` 直接出 RGB/深度/掩膜 | 要 `ros_gz_bridge` + 导出 PNG16 |
| 物理/碰撞 | 够用（圆筒、胶囊、mesh） | 更真实，但本项目只做运动学回放 |

**Gazebo 还值得用的两种情形**（将来）：

1. 要做**控制器替身**（假 JAKA TCP 服务端）时，可在 WSL 侧跑 Gazebo 承载运动仿真，再桥到 TCP。
   代价大：10001 命令集 + 10000 周期推送都要实现，且复现不了固件行为（8ms 节拍、回执错位、`0x983092`）。
2. 要**真实感渲染**（光照/材质/反光）出图喂视觉链路时。

> 一句话：**已确认"能用"，但在"无硬件调程序"这个目标下，Bullet 的性价比更高**，
> Gazebo 是备选而非首选。

---

## 14. 配套产物清单（`_analysis/R29_analyze_20261205_02/`）

| 文件 | 内容 |
| --- | --- |
| 本文 `附录K_仿真功能升级方案.md` | 定稿配置 + 合成相机 + 升级入口（正本在 `技术文档/`） |
| [`界面文字对照清单`](../_analysis/R29_analyze_20261205_02/界面文字对照清单_20261205.md) | Bullet 界面英文 → 中文对照（含源码行号） |
| `check_joint_jump.py` | 只读：统计 `work_traj.json` 相邻帧关节跳变（证明抖动不是数据问题） |
| `extract_ui_strings.py` | 只读：从 bullet3 源码提取 UI 字符串 |
| `scene_shot*.png` | 各阶段截图（`scene_shot_wire.png` 是线框密集版、`scene_shot_max.png` 是最大化版） |
| `run_live.txt` / `run_stdout.txt` / `err_live.txt` | 运行日志 |

代码：`robot_control/my_arm_app/src/sim/scene.rs`（约 1200 行；诊断 example 已删）。

---

## 15~18. 已迁出

> **精度能力边界 / 合成相机做跨视位与重叠孔 / 扩大仿真边界的路线 / 无实机验证清单 L1-L2-L3**，
> 已统一整理进 [`附录L_仿真实验方法与能力边界.md`](附录L_仿真实验方法与能力边界.md)：
>
> - 精度边界（能算 / 不能算 / 只能给方向）→ **附录 L §L.6**
> - 合成相机做跨视位 / 重叠孔 → **附录 L §L.2 + §L.4.2**
> - 扩大边界的路线与红线 → **附录 L §L.10 + §L.7**
> - 无实机验证清单与复现命令 → **附录 L §L.7 + §L.8**
>
> 本文以后只负责"**`5 仿真预览` 这个功能怎么实现**"（场景构件 / 渲染 / 六条实现红线 / Bullet API）。
> 要做实验，读附录 L；要改功能，读本文 §1~§14。
