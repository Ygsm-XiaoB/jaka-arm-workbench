#!/usr/bin/env python3
"""分类器评估：正样本（GT ROI）五类准确率 + 负样本（unknown）拒绝率。

用法（在 my_arm_app 下）：
  python train/scripts/eval_cls.py --ckpt ..\..\Data_Warehouse\models\cls_neg\cls_best.pth \
      --pos ..\..\Data_Warehouse\bullet_test --neg ..\..\Data_Warehouse\neg_test.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from train_classifier import Nets, _crop  # noqa: E402

KINDS = common.KIND_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos", required=True, help="含 targets 的目录（GT ROI）")
    ap.add_argument("--neg", required=True, help="make_negatives.py 生成的 npz")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m = Nets().to(dev)
    m.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=False)["model"])
    m.eval()

    # 正样本：GT ROI
    xs, ys = [], []
    for ann in common.load_dir(args.pos):
        g = common.read_gray(ann["image_path"])
        for t in ann["targets"]:
            s = int(max(2.4 * t["r_px"], 10))
            xs.append(_crop(g, t["u"], t["v"], s))
            ys.append(KINDS.index(t["kind"]))
    x = np.stack(xs)[:, None].astype(np.float32) / 255.0
    y = np.array(ys)
    ok = 0
    conf = np.zeros((6, 6), int)
    with torch.no_grad():
        for i in range(0, len(y), 256):
            p = m(torch.from_numpy(x[i:i+256]).to(dev)).argmax(1).cpu().numpy()
            ok += int((p == y[i:i+256]).sum())
            for a, b in zip(y[i:i+256], p):
                conf[a, b] += 1
    print(f"正样本(GT ROI) 准确率 {ok/len(y):.4f}  n={len(y)}")
    print("rows=gt cols=pred [hole slot rect hex cross unk]")
    for r in conf:
        print(" ", r.tolist())

    # 负样本：unknown 拒绝率
    z = np.load(args.neg)
    xn = z["x"]
    rej = 0
    with torch.no_grad():
        for i in range(0, len(xn), 256):
            p = m(torch.from_numpy(xn[i:i+256]).to(dev)).argmax(1).cpu().numpy()
            rej += int((p == 5).sum())
    print(f"负样本 unknown 拒绝率 {rej/len(xn):.4f}  n={len(xn)}")


if __name__ == "__main__":
    main()
