#!/usr/bin/env python3
r"""构造 unknown 负样本：位置网假阳性 + 随机背景块，供分类器“拒绝”干扰物。

用法（在 my_arm_app 下）：
  python train/scripts/make_negatives.py --data ..\..\Data_Warehouse\python_train ..\..\Data_Warehouse\bullet_train \
      --pos-model ..\..\Data_Warehouse\models\unet_py\unet_best.pth --out ..\..\Data_Warehouse\neg_train.npz

输出 npz：x（N×1×32×32，0~1）、y（全 5 = unknown）。
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from train_classifier import _crop  # noqa: E402
from train_unet import UNet  # noqa: E402
from eval_decoupled import post_bin  # noqa: E402

UNK = 5
ROI = 32


def random_background(g, targets, rng, n):
    h, w = g.shape
    out = []
    for _ in range(n):
        for _try in range(20):
            s = int(rng.uniform(16, 48))
            u = rng.uniform(s, w - s)
            v = rng.uniform(s, h - s)
            if all(np.hypot(u - t["u"], v - t["v"]) > 1.8 * max(2.4 * t["r_px"], s)
                   for t in targets):
                out.append(_crop(g, u, v, s))
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--pos-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-img", type=int, default=2)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.pos_model, map_location="cpu", weights_only=False)
    m = UNet(ncls=2, base=ck.get("base", 16))
    m.load_state_dict(ck["model"])
    m.to(dev).eval()

    rng = np.random.default_rng(7)
    xs = []
    for d in args.data:
        for ann in common.load_dir(d):
            g = common.read_gray(ann["image_path"])
            small = common.resize_gray(g, common.TW, common.TH)
            x = torch.from_numpy(small.astype("float32") / 255.0)[None, None].to(dev)
            with torch.no_grad():
                prob = F.softmax(m(x), 1)
            blobs = post_bin(prob)
            gt = ann["targets"]
            # 1) 位置网假阳性：与任何 GT 都配不上的 blob
            for b in blobs:
                if all(np.hypot(b["u"] - t["u"], b["v"] - t["v"]) > 8.0 for t in gt):
                    s = int(max(2.4 * b["r_px"], 10))
                    xs.append(_crop(g, b["u"], b["v"], s))
            # 2) 随机背景块
            xs += random_background(g, gt, rng, args.per_img)
    x = np.stack(xs)[:, None].astype(np.float32) / 255.0
    y = np.full(len(xs), UNK, np.int64)
    np.savez(args.out, x=x, y=y)
    print(f"{len(xs)} negatives -> {args.out}")


if __name__ == "__main__":
    main()
