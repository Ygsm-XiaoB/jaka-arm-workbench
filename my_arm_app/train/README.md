# `train/` · 目标检测神经网络训练与导出

> 本目录是**离线训练区**，不参与 `cargo build`，也不进生产运行时。
> 生产侧只读取 `models/*.onnx`，由 `src/vision/detect_nn.rs` 加载（`vision_nn` feature）。
> 方案与验收口径见 [`技术文档/附录M_目标检测环节接入神经网络模型实施方案.md`](../技术文档/附录M_目标检测环节接入神经网络模型实施方案.md)。

## 1. 目录

```text
train/
  README.md            本文件
  scripts/             训练 / 生成 / 导出 / 评估脚本
  data/                训练数据（由脚本生成，不入库）
  models/              pos_unet.onnx（位置）/ cls_roi.onnx（分类）
```

## 2. 环境

- Python 3.12（PyTorch 对 3.15 暂无 wheel）
- 依赖：`numpy`、`opencv-python-headless`、`Pillow`、`torch`（CUDA 可选）、`onnx`、`onnxscript`、`safetensors`

```powershell
uv venv --python 3.12 env
uv pip install --python env\Scripts\python.exe numpy opencv-python-headless Pillow onnx onnxscript
# CUDA 版 torch（约 2.9 GB）：
uv pip install --python env\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
```

> 若机器已有可用环境，直接用它跑脚本即可；脚本本身只依赖上面的包。

## 3. 数据

### 3.1 生成

```powershell
# 数据仓库在项目根：06.project_Code/Data_Warehouse（命名见其 README）
# gen_data 按 split 建子目录，生成后改名到规范目录
python scripts\gen_data.py --out ..\..\Data_Warehouse\_tmp --train 1000 --val 200 --test 0 --ss 1
Rename-Item ..\..\Data_Warehouse\_tmp\train python_train
Rename-Item ..\..\Data_Warehouse\_tmp\val   python_val
```

Bullet 渲染（接近真实环境，2x 超采样）用 `my_arm_app` 的 `render_bench` example：

```powershell
cargo +nightly run --release --example render_bench -- ..\..\train\data\test 600 1000 mix t
# 参数：<out_dir> <n> <seed> <profile: normal|oblique|lowcontrast|glare|blur|mix> <tag>
```

### 3.2 标签口径

- 合成图 JSON 里的 `targets[]` 是 3D 中心投影；
- **Beta/真实渲染**用 `relabel.py` 以“渲染可见暗块”的质心/面积/轮廓重建标签，避免解析投影与渲染错位：

```powershell
python scripts\relabel.py ..\..\Data_Warehouse\bullet_test ..\..\Data_Warehouse\bullet_test_relabel
```

## 4. 训练

### 4.1 位置网（2 类分割）

```powershell
# 模型 A（Python 数据）
python scripts\train_unet.py --data ..\..\Data_Warehouse\python_train --val ..\..\Data_Warehouse\python_val --ncls 2 --epochs 30 --out ..\..\Data_Warehouse\models\unet_py
# 模型 B（Bullet 数据）
python scripts\train_unet.py --data ..\..\Data_Warehouse\bullet_train ..\..\Data_Warehouse\bullet_extra --val ..\..\Data_Warehouse\bullet_val --ncls 2 --epochs 30 --out ..\..\Data_Warehouse\models\unet_bullet
```

对比两种训练数据（在 `bullet_test` 与 `python_test` 上）：

```powershell
python scripts\eval_pos_compare.py --models A=..\..\Data_Warehouse\models\unet_py\unet_best.pth B=..\..\Data_Warehouse\models\unet_bullet\unet_best.pth
```

### 4.2 分类器（32×32 ROI）

```powershell
# 先用位置网在训练集上跑出斑块 ROI，再训练；训练 ROI 必须与推理同分布
python scripts\roi_pred_exp.py
python scripts\train_classifier.py --data data\train data\train_bullet_relabel --val data\val --test data\test_relabel --out out\cls
```

### 4.3 六类单网（可选，形态 A）

```powershell
python scripts\train_unet.py --data data\train data\train_bullet_relabel --val data\val --ncls 6 --epochs 30 --out out\unet6
```

## 5. 导出 ONNX

```powershell
python scripts\export_onnx.py --ckpt out\unet_pos\unet_best.pth --ncls 2 --out models\pos_unet.onnx
python scripts\export_cls_onnx.py --ckpt out\cls_pred_best.pth --out models\cls_roi.onnx
```

导出后确认输入形状：位置 `1×1×400×640`、分类 `1×1×32×32`；Rust 侧按固定形状喂。

## 6. 评估

```powershell
# 位置 + 分类解耦（用位置网斑块裁 ROI，与推理一致）
python scripts\eval_decoupled.py --test data\test_relabel --unet out\unet_pos\unet_best.pth --cls out\cls_pred_best.pth --out out\eval_decoupled.md
```

判据见附录 M §M.8：离线 F1 ≥ 0.95、中心 p95 ≤ 1.7 px；现场 p95 ≤ 0.5 px、召回不低于手写。

## 7. 部署

- 模型放 `train/models/`，`config.json` 的 `vision.detect` 指过去：

```json
"detect": {
  "backend": "nn",
  "pos_model": "train/models/pos_unet.onnx",
  "cls_model": "train/models/cls_roi.onnx",
  "fg_thresh": 0.5,
  "min_area_px": 12,
  "min_cls_conf": 0.3
}
```

- 两个后端**默认都关**：`cargo build` 是纯手写、无 DLL。显式开启：
  `--features vision_nn`（NN 检测）、`--features vision_cv`（OpenCV 标定）；生产两者都开 `--features vision_cv,vision_nn`。
- `vision_nn` 走 `load-dynamic`：运行时 `onnxruntime.dll` 与 exe 同目录即可。
- `3.2` 用 `backend` 默认值；`3.3` 启动时先选后端（1 神经网络 / 2 手写）。

## 8. 注意

1. **预处理必须对齐**：Rust 侧 1280×800 → 640×400 用 2×2 平均（与训练 `INTER_AREA` 同口径）；ROI 缩放用面积平均。
2. **分类 ROI 用位置网斑块训练**（`roi_pred_exp.py`），不要只用 GT 斑块——两者分布不同，实测差 8 个百分点。
3. `unknown` 类需要单独构造负样本（随机背景块 / 位置网假阳性），否则学不到。
4. 换机器时改 `config.json` 里的模型路径为绝对路径，或把 `train/` 与 exe 的相对位置保持不变。
