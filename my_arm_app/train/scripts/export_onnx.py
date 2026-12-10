#!/usr/bin/env python3
"""导出 U-Net 为 ONNX（推理用）。

用法：python export_onnx.py --ckpt out/unet2/unet_best.pth --ncls 6 --out out/unet.onnx
"""
import argparse

import numpy as np
import torch

from train_unet import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/unet2/unet_best.pth")
    ap.add_argument("--ncls", type=int, default=6)
    ap.add_argument("--out", default="out/unet.onnx")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = ck.get("base", 16)
    m = UNet(ncls=args.ncls, base=base)
    m.load_state_dict(ck["model"])
    m.eval()

    x = torch.randn(1, 1, 400, 640)
    torch.onnx.export(
        m, x, args.out,
        input_names=["x"], output_names=["logits"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    with torch.no_grad():
        y_t = m(x).numpy()
    print("torch out", y_t.shape, "sum", float(y_t.sum()))
    print("saved", args.out)


if __name__ == "__main__":
    main()
