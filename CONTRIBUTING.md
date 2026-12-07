# 贡献指南

## 开发环境

- Windows + MSVC + **Rust nightly**（edition 2024；stable 编不过 `robot_behavior`）。
- `vision_cv` feature 需要 OpenCV 4.10.0 预编译包与 clang ≥ 20（路径见
  `my_arm_app/.cargo/config.toml` 的 `[env]` 段，按本机修改）。
- 构建期环境变量：`BULLET_SKIP_ASSET_EXPORT=1`、`ROPLAT_SKIP_ASSET_EXPORT=1`。

```powershell
# 首次使用：驱动仓库 clone 到主仓旁边（my_arm_app 以 path 依赖 ../libjaka-rs-main）
git clone https://github.com/Ygsm-XiaoB/libjaka-rs.git ../libjaka-rs-main

cd my_arm_app
cargo +nightly build --release --examples --features vision_cv
cargo +nightly test --release --lib --features vision_cv -- --test-threads=1
```

单测必须 `--test-threads=1`（`KinematicsSolver::new` 初始化进程级 Bullet 世界，并行互撞）。

## 代码约定（摘自项目长期纪律，完整版见 docs/附录Z）

1. **注释只写现状**：不出现轮次编号、不用「本地新增/本地修改」类标记；
   讲清单位口径（米/毫米、度/弧度）、不变量、失败语义。
2. **改行为必带单测**：当前 143 个单测全绿是合并门槛。
3. **检测/编号/PnP/建面链路只有一份实现**（`src/vision/`）；换检测器不许动
   板坐标系与 PnP 契约，否则历史标定全部作废。
4. **伺服入口保持开环**：循环内不读 TCP；回执在帧首取、退出前必须 drain。
5. 大文件先 `grep` 定位再按窗口读，别整篇读。

## 提交规范

- commit message 用中文或英文均可，说明「改了什么、为什么」；
  涉及实验结论的改动在 message 里带上实验编号（EXP-xx）。
- 破坏性变更（schema 变更、契约调整）单独成一个 commit，并在
  `docs/程序技术说明.md` 对应章节同步更新。

## Issue 与实验复现

报问题时附上：菜单入口、日志片段（`logs/log_*.log`）、涉及的
`process_targets.json` 段（现场坐标可脱敏）。仿真实验问题请先对照
`docs/附录L_仿真实验方法与能力边界.md` 的红线自查（≥2× 超采样、主点对齐、
黑格满格、背景覆盖、检测走生产函数）。
