#!/usr/bin/env python3
"""位置 + 分类解耦评估：二分类 U-Net 出位置，ROI 分类器出类型。

用法：python eval_decoupled.py --test data/test_relabel --unet out/unet_bin/unet_best.pth \
      --cls out/cls/cls_best.pth --out out/eval_decoupled.md
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import common
from train_classifier import Nets as ClsNet, _crop
from train_unet import UNet

TW, TH = common.TW, common.TH
S = TW / common.W


def post_bin(prob, min_area=12):
    """2 类分割图 -> 每个前景连通域的 中心/半径/主轴。"""
    pred = (prob[0, 1] > 0.5).cpu().numpy().astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(pred, 8)
    out = []
    for k in range(1, n):
        area = st[k, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        ys, xs = np.where(lab == k)
        mu20 = ((xs - ce[k][0]) ** 2).mean()
        mu02 = ((ys - ce[k][1]) ** 2).mean()
        mu11 = ((xs - ce[k][0]) * (ys - ce[k][1])).mean()
        axis = 0.5 * np.arctan2(2 * mu11, mu20 - mu02) * 180 / np.pi
        out.append(dict(u=float(ce[k][0]) / S, v=float(ce[k][1]) / S,
                        r_px=float(np.sqrt(area / np.pi)) / S, axis_deg=float(axis)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test_relabel")
    ap.add_argument("--unet", default="out/unet_bin/unet_best.pth")
    ap.add_argument("--cls", default="out/cls/cls_best.pth")
    ap.add_argument("--out", default="out/eval_decoupled.md")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    items = common.load_dir(args.test)
    gt = {a["file"]: a["targets"] for a in items}

    un = UNet(ncls=2, base=torch.load(args.unet, map_location="cpu", weights_only=False).get("base", 16))
    un.load_state_dict(torch.load(args.unet, map_location="cpu", weights_only=False)["model"])
    un.to(dev).eval()
    cl = ClsNet().to(dev)
    cl.load_state_dict(torch.load(args.cls, map_location=dev, weights_only=False)["model"])
    cl.eval()

    preds = {}
    t0 = time.time()
    with torch.no_grad():
        for ann in items:
            g = common.read_gray(ann["image_path"])
            small = common.resize_gray(g, TW, TH)
            x = torch.from_numpy(small.astype(np.float32) / 255.0)[None, None].to(dev)
            prob = F.softmax(un(x), 1)
            blobs = post_bin(prob)
            dets = []
            for b in blobs:
                s = int(max(2.4 * b["r_px"], 10))
                roi = _crop(g, b["u"], b["v"], s)
                xr = torch.from_numpy(roi.astype(np.float32) / 255.0)[None, None].to(dev)
                kind = common.KIND_NAMES[int(cl(xr).argmax(1))] if True else "unknown"
                b2 = dict(b)
                b2["kind"] = kind
                dets.append(b2)
            preds[ann["file"]] = dets
    ms = (time.time() - t0) / max(len(items), 1) * 1000

    m = common.metrics(preds, gt)
    lines = [
        "### 位置/分类解耦（测试集 {} 张，中心配对 ≤6px）\n".format(len(items)),
        "| 项 | TP | FP | FN | 召回 | 精确 | F1 | 中心p50 | 中心p95 | 分类准确 | 半径p50 | 半径p95 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| 位置+分类 | {m['tp']} | {m['fp']} | {m['fn']} | {m['recall']:.3f} | {m['precision']:.3f} | {m['f1']:.3f} | "
        f"{m['d_p50']:.2f} | {m['d_p95']:.2f} | {m['kind_acc']:.3f} | {m['r_p50']:.3f} | {m['r_p95']:.3f} |",
        "",
        f"耗时 {ms:.1f} ms/张（GPU，含读图 + 分割 + 每个检出一次 ROI 分类）",
        "",
    ]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
