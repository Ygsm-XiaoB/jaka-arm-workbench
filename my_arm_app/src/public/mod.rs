//! 跨端公共层：全进程唯一的共享资源、以及所有模块都要用的底座工具，都放在这里。
//!
//! **只有一条 10001 连接、一个 stdin 读线程、一个相机源**——这些东西四端与 `app/` 都可能
//! 用到，所以集中在这里，由 [`session`] / [`input`] 各自提供单例入口。
//! （相机与预览单例在 vision/camera：它依赖 FrameSource，属于视觉域。）
//!
//! 模块清单：
//! - [`input`]：终端输入中枢（唯一 stdin 读者、菜单队列、"命令期间的行 = 停止信号"）；
//! - [`prompt`]：在 [`input`] 之上的一层"问询"封装（数字 / 向量 / y-N / 选择菜单，带 EOF 策略）；
//! - [`menu`]：一级/二级菜单框架（EOF 退出、空行忽略、每条命令前复位停止标志）；
//! - [`session`]：唯一 10001 会话；
//! - [`path`]：输入文件解析与"回车用默认值"的路径问法；
//! - [`geom`]：位姿与几何的公共语言（`Iso` = 平移 mm 的 `Isometry3`、mm/deg 换算、7 元组编解码、限幅、误差）；
//! - [`nurbs`]：B 样条 / Bézier 的纯数值部分（节点向量 / 节点区间 / 基函数 / 双二次拟合）；
//! - [`utils`]：零散工具（时间戳 / 欧拉角连续化 / FK-IK 求解器 / 仿真入口 / 停止标志）。
//!
//! 分层红线：
//! - `public/` **不得** `use` 任何四端模块（`planning` / `execution` / `vision` / `analysis` /
//!   `tool`）里的"流程"函数——它只依赖 `config` 与同层模块；
//! - `app/` 可以 `use` 四端与 `public`；反过来不行。

pub mod geom;
pub mod img;
pub mod input;
pub mod menu;
pub mod nurbs;
pub mod path;
pub mod prompt;
pub mod session;
pub mod utils;
