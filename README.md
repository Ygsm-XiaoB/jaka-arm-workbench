# jaka-arm-workbench

JAKA A5 六轴机械臂的**视觉伺服工作台**：一个单入口 Rust 应用融合「规划 / 执行 / 视觉 / 分析」四端，
并附一套以**误差链分析**为主线、可复跑的仿真实验体系（EXP-01~80）。

- 生产代码：`my_arm_app`（业务主体，单 crate）+ 配套驱动仓库 [libjaka-rs](https://github.com/Ygsm-XiaoB/libjaka-rs)
  （[上游 libjaka-rs](https://github.com/Robot-Exp-Platform/libjaka-rs) 的 fork，追加伺服链路扩展；
  以相邻目录 `../libjaka-rs-main` 提供 path 依赖）。
- 技术文档：`docs/` 下 17 份设计文档与实验档案（附录 A~M、程序技术说明、实验记录、轮次索引），完整保留误差链推导与三年实验结论。
- 硬件基准：JAKA A5（控制器固件 1.7.2，TCP 协议 V1.7.2）+ Orbbec Gemini 305 相机（SDK 已内嵌）。

## 能力总览

| 端 | 入口 | 做什么 |
| --- | --- | --- |
| 视觉标定 | 菜单 `1` / `2` | 内参标定（张正友，RMS 0.199px 实测）、手眼标定（AX=XB，max 2.73mm / 0.75°）、从历史目录回放重标 |
| 工作面 | 菜单 `2.4` / `3.2` | 基准面建系 `T_b_p`；工作面三来源（CAD NURBS / 相机深度点云 / 基准面），二级隐式 10 参数 + 分片，NURBS 存储、Bézier 计算 |
| 点位识别 | 菜单 `3.3` | 圆 / 十字 / 六边形 / 矩形 / 槽五类形状检测 → `points[]` + 多批累计 `observations[]`，板区排除 + 三道筛查 + 四级跨批校准；检测器**双后端**：神经网络（位置 2 类分割 + 32×32 ROI 分类）或手写矩特征 |
| 规划 | 菜单 `4.1` / `4.2` | 关节 / 自由位姿方程（直线 / 折线 / 圆弧 + 绕轴）交互式规划；工序文件（8 种 op）自动展开；自建 S 曲线时间律 |
| 执行 | 菜单 `6` | 三个执行方案：PTP / 笛卡尔 / 8ms 伺服流；伺服「帧首取回执、只发不收、退出前排空」协议层时序；滤波器与滞后冻结保护 |
| 跟随 | 菜单 `4.2 → 2` | 视觉伺服跟随：单槽观测 + 滚动三次拟合（窗口内插 + 66ms 延迟补偿）+ 关节低通，方案 2 / 3 两套下发共用前段链路 |
| 仿真 | 菜单 `5` | Bullet 场景回放（工序文件现算场景：基准网格 / 工作面 / 障碍 / 工具 mesh），2216 帧自动播放 |
| 分析 | 菜单 `8` | 实机记录复盘：SG 求导、四元数角速度、双轴多线面板 / 四象限四视图、可信度分级 |
| 仿真实验 | `examples/sim_lab` | 22 个独立实验阶段（尺度 / PSF / 离焦 / 手眼补偿 / 板锚定 / 跨视位共轭等），结论沉淀在 `docs/实验记录.md` |
| 检测模型训练 | `my_arm_app/train/` | PyTorch 训练位置 U-Net（2 类分割）+ 32×32 ROI 分类器 → 导出 ONNX；数据仓库在项目根 `Data_Warehouse/`（不随本仓库发布） |

关键设计约定（坐标系契约、伺服红线、检测链约束、数据 schema）集中在
`docs/程序技术说明.md` 与各附录（导航见 `docs/README.md`）。

## 环境要求

- **Windows + MSVC**（Orbbec SDK 为 Windows 预编译包；协议栈在 Windows 实测）
- **Rust nightly**（`edition 2024` + `robot_behavior` 的 `#![feature]`；stable 编不过）
- **OpenCV 4.10.0**（仅 `--features vision_cv` 时需要：官方 Windows 预编译包，路径写在
  `my_arm_app/.cargo/config.toml` 的 `[env]` 段，**克隆后按本机位置修改**）
- **LLVM / clang ≥ 20**（`opencv` crate 生成绑定时需要可执行的 clang；clang 18 会因 MSVC STL 的
  `STL1000` 断言失败）
- **onnxruntime.dll**（仅 `--features vision_nn`：已内置于 `third_party/onnxruntime-1.32.0/`，
  运行时复制到 `arm_app.exe` 同目录，或设环境变量 `ORT_DYLIB_PATH`；**动态加载**、不链接进 exe）
- 相机（可选）：Orbbec Gemini 305 —— SDK v2.10.6 已内嵌于 `third_party/`，无需另行安装
- 实机（可选）：JAKA 控制器，IP 默认 `10.5.5.100`（`config.json` 的 `execution.jaka_ip`），固件 `1.7.2`

## 构建

```powershell
# 首次使用：先把驱动仓库 clone 到主仓旁边（my_arm_app 以 path 依赖 ../libjaka-rs-main）
git clone https://github.com/Ygsm-XiaoB/libjaka-rs.git ../libjaka-rs-main

cd my_arm_app

# 构建期环境变量（不开会把资源导出到 LOCALAPPDATA）
$env:BULLET_SKIP_ASSET_EXPORT="1"
$env:ROPLAT_SKIP_ASSET_EXPORT="1"

# 首次使用：复制示例配置并按本机修改 paths 段（全部要绝对路径）
Copy-Item config.example.json config.json

cargo +nightly build --release --examples                    # 基础构建：纯手写，无 DLL
cargo +nightly build --release --examples --features vision_nn          # 点位识别走神经网络（需 onnxruntime.dll）
cargo +nightly build --release --examples --features vision_cv          # 标定走 OpenCV（生产推荐其一）
cargo +nightly build --release --examples --features vision_cv,vision_nn  # 生产全开（标定 OpenCV + 点位 NN）
cargo +nightly test --release --lib --features vision_cv -- --test-threads=1

.\target\release\examples\arm_app.exe    # 唯一入口
```

注意事项：

- `config.example.json` 里的 `vision.camera.intrinsics` / `to_flange` 是**占位值**（图像中心
  + 单位变换），不是实测标定——首次使用须走菜单 `1`（内参）与 `2`（手眼）完成现场标定；
  本机实测精度口径见「精度现状」节与附录 G。
- 标定 / 识别 / 预览**必须用 release 构建**：debug 的 JPEG 解码使取帧仅 ~1.6fps（release 30fps）。
- 单测建议 `--test-threads=1`：`KinematicsSolver::new` 操作进程级 Bullet 世界，并行初始化会互撞（既有问题）。
- 没有实机也能跑：菜单 `5 仿真预览`、`8 分析`、`sim_lab` 全部零硬件；视觉链路可用 `local` 相机源回放目录图片。
- 运行期不需要任何环境变量（11 个变量已并入 `config.json`）。

## 快速开始（典型流程）

```
arm_app.exe
  1 基础标定        → 内参 + 手眼（或 1 auto / 2 auto 自动位姿表）
  2.4 基准面建系    → 生成 process_targets.json 的 surface 骨架
  3.2 工作面识别    → 深度点云建面（三来源）+ 同批识别工作点
  3.3 点位识别      → 先选检测后端（1 神经网络 / 2 手写），再补充识别 / 多批合并 / 落盘三选一
  4.1 或工序文件    → 生成 traj_process.json
  5 仿真预览        → 零硬件验证轨迹
  6 实机执行        → 低速空载先跑（global_scale 建议 0.1 起步）
```

## 仓库结构

```
robot_control/
├── my_arm_app/               # 业务主体（入口 examples/arm_app.rs）
│   ├── src/                  # app / planning / execution / vision / analysis / sim / public / tool
│   ├── examples/             # arm_app 入口 + 5 个只读诊断 + sim_lab/ 22 个实验
│   ├── asserts/              # JAKA A5 URDF + mesh（FK 用）
│   ├── config.example.json   # 配置模板（复制为 config.json 后按本机改 paths）
│   ├── screw_table.json      # GB/T 紧固件头部尺寸表（公开标准值）
│   ├── train/                # 神经网络训练区：scripts/（生成/训练/导出/评估）+ models/*.onnx
│   └── spec_traj.json        # 轨迹方程规格示例
├── ../libjaka-rs-main/       # 相邻目录：配套驱动仓库（不随本仓库分发，构建前单独 clone，见「构建」）
├── third_party/
│   ├── orbbec-sdk-2.10.6/    # Orbbec SDK v2.10.6（MIT，见 NOTICE）
│   └── onnxruntime-1.32.0/   # ONNX Runtime 运行库（MIT，见 NOTICE；vision_nn 用）
├── docs/                     # 技术文档：附录 A~L + 程序技术说明 + 实验记录 + 轮次索引
├── NOTICE                    # 第三方组件归属与许可证声明
├── LICENSE-MIT / LICENSE-APACHE
└── README.md
```

> 厂商原始 PDF 手册（JAKA 协议 / SDK / 硬件手册、Orbbec 规格书）版权属各厂商，
> **不随仓库分发**；需要时请从厂商官方渠道获取。协议行为以
> `JAKA-TCP-IP-Control-Protocol-V1.7.2` 为基准，研读结论已写入 docs。

## 文档导航（docs/）

| 想了解 | 读这份 |
| --- | --- |
| 数据文件全字段 / 每个模块的函数级细节 | `程序技术说明.md` |
| 伺服 8ms 节拍与只发不收时序 | `附录A_方案3时间戳调度与限幅追赶.md` |
| 卡顿 / 滤波器 / 偏差与速度关系 | `附录B_方案3卡顿问题结论备忘.md` |
| 视觉检测链实现约束（OpenCV 路线 / 板坐标系 / PnP 双解） | `附录E_视觉伺服方案.md` |
| 误差链（E/C/G 算子、共轭搬移、尺度不可辨识性） | `附录G_视觉伺服误差链.md` |
| 工序文件 schema 4 与 8 种 op | `附录H_由复杂工序生成轨迹程序改造方案.md`、`附录I_轨迹编辑制作指南.md` |
| 曲面工作面（NURBS / (u,v) 契约 / 三来源） | `附录J_视觉伺服加入曲面能力实施方案.md` |
| 仿真实验方法论与能力边界 | `附录L_仿真实验方法与能力边界.md` |
| 目标检测接入神经网络（插入点 / 训练 / Rust 推理 / 验收） | `附录M_目标检测环节接入神经网络模型实施方案.md` |
| 80 个实验（EXP-01~80）五段式档案 | `实验记录.md` |

## 精度现状（实测口径，详见附录 G / 实验记录）

- 内参重投影 RMS **0.199px**（`fx=646.23`，Gemini 305 @1280×800）
- 手眼标定 max **2.73mm / 0.75°**；跨视位姿态差 0.45° 中约一半可归因于手眼旋转
- **尺度误差 −4.7%**（孔距实测 23.81mm vs 标称 25mm）是绝对精度最大项，且「板格距 vs fx」
  在现有观测量下欠定（EXP-46），处置方法见附录 H §10.11
- 仿真实验的方法论红线（≥2× 超采样 / 主点对齐 / 黑格满格 / 背景覆盖 / 检测走生产函数）见附录 L §L.5
- 点位检测（神经网络，Bullet 合成测试集）：位置 F1 **0.99**、中心 p95 **1.04 px**（≈0.48 mm @300 mm），
  小于 `merge_frames` 的 2 mm 容差；分类（32×32 ROI）准确率 0.85、干扰物拒绝率 98.6%

## 安全声明

本项目面向机械臂研究与应用开发。实机运行涉及运动设备风险：

- 首次运行请降低速度（`execution.global_scale` 建议 0.1~0.2）并确认急停可用；
- 视觉闭环复位、伺服跟随等功能默认假设安全作业区，操作者须确认工作区无人员与障碍；
- 本仓库按「现状」提供，不构成任何安全认证或商用质量承诺。

## 许可证

本仓库原创部分以 **MIT OR Apache-2.0** 双许可发布（见 `LICENSE-MIT` / `LICENSE-APACHE`）。
第三方组件的归属与许可证见 [`NOTICE`](NOTICE)：`libjaka` 为配套仓库
[Ygsm-XiaoB/libjaka-rs](https://github.com/Ygsm-XiaoB/libjaka-rs)（Apache-2.0，其上游
[Robot-Exp-Platform/libjaka-rs](https://github.com/Robot-Exp-Platform/libjaka-rs)），
Orbbec SDK 为 MIT（依其头文件声明）。驱动层的伺服链路扩展同样以
Apache-2.0 兼容方式提供。
