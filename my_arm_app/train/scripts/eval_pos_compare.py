#!/usr/bin/env python3
"""两种训练数据的对比：Python 光栅化 vs Bullet 渲染，各自训练的位置网在测试集上的表现。

评估口径：位置（不含分类），中心配对 ≤6px；指标同 `common.metrics`。
用法（在 my_arm_app 目录下）：
  python train/scripts/eval_pos_compare.py --models A=../out/pos_py.pth B=../out/pos_bullet.pth
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402
from train_unet import UNet  # noqa: E402


def post_bin(prob, min_area=12):
    import cv2
    import numpy as np
    pred = (prob[0, 1] > 0.5).cpu().numpy().astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(pred, 8)
    out = []
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        ys, xs = np.where(lab == k)
        out.append(dict(
            u=float(ce[k][0]) * common.W / common.TW,
            v=float(ce[k][1]) * common.H / common.TH,
            r_px=float(np.sqrt(area / np.pi)) * common.W / common.TW,
            kind="point",
        ))
    return out


def eval_model(ckpt, items, dev):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = UNet(ncls=2, base=ck.get("base", 16))
    m.load_state_dict(ck["model"])
    m.to(dev).eval()
    pred, gt = {}, {}
    with torch.no_grad():
        for ann in items:
            g = common.read_gray(ann["image_path"])
            small = common.resize_gray(g, common.TW, common.TH)
            x = torch.from_numpy(small.astype("float32") / 255.0)[None, None].to(dev)
            prob = F.softmax(m(x), 1)
            pred[ann["file"]] = post_bin(prob)
            gt[ann["file"]] = ann["targets"]
    m.to("cpu")
    return common.metrics(pred, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="名字=ckpt 路径")
    ap.add_argument("--test", nargs="+", default=[
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "Data_Warehouse", "bullet_test"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "Data_Warehouse", "python_test"),
    ])
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "Data_Warehouse", "models", "eval_compare.md"))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = [s.split("=", 1) for s in args.models]

    lines = ["| 模型 | 测试集 | 召回 | 精确 | F1 | 中心 p50 | 中心 p95 | 半径 p50 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for test in args.test:
        items = common.load_dir(test)
        for name, ckpt in models:
            m = eval_model(ckpt, items, dev)
            lines.append(
                f"| {name} | {os.path.basename(test)} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f1']:.3f} | "
                f"{m['d_p50']:.2f} | {m['d_p95']:.2f} | {m['r_p50']:.3f} |"
            )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
