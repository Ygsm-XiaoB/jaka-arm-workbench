#!/usr/bin/env python3
"""导出 ROI 分类器为 ONNX（输入 1x1x32x32，输出 6 类 logits）。

用法（在 train/ 目录下）：
  python scripts/export_cls_onnx.py --ckpt out/cls_pred_best.pth --out models/cls_roi.onnx
"""
import argparse
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_classifier import Nets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/cls_pred_best.pth")
    ap.add_argument("--out", default="models/cls_roi.onnx")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = Nets()
    m.load_state_dict(ck["model"])
    m.eval()
    x = torch.randn(1, 1, 32, 32)
    torch.onnx.export(
        m, x, args.out,
        input_names=["x"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("saved", args.out)


if __name__ == "__main__":
    main()
