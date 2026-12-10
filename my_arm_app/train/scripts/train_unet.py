#!/usr/bin/env python3
"""档 2：轻量 U-Net 语义分割（5 类标记 + 背景）。

输入 640x400 灰度，输出 6 类 mask；后处理（连通域 + 矩统计）给中心/半径/主轴，
与生产 `feature_detect` 的口径一致，便于公平对比。

训练数据可给多个目录（Python 光栅化 + Bullet 渲染各一份）：
  python train_unet.py --data data/train data/train_bullet --val data/val --epochs 30
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import common

TW, TH = common.TW, common.TH


class DS(Dataset):
    def __init__(self, dirs, aug=False, ncls=6):
        self.items = []
        for r in dirs:
            self.items += common.load_dir(r)
        self.aug = aug
        self.ncls = ncls

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ann = self.items[i]
        g = common.read_gray(ann["image_path"])
        g = common.resize_gray(g, TW, TH)
        lab = common.rasterize(ann, TW, TH, TW / common.W)
        if self.ncls == 2:
            lab = (lab > 0).astype(np.uint8)
        if self.aug:
            g = g.astype(np.float32)
            g = g * np.random.uniform(0.72, 1.28) + np.random.uniform(-22, 22)
            if np.random.rand() < 0.35:
                g = cv2.GaussianBlur(g, (0, 0), float(np.random.uniform(0.3, 1.2)))
            g += np.random.normal(0, np.random.uniform(0, 3.0), g.shape)
            g = np.clip(g, 0, 255).astype(np.uint8)
        x = torch.from_numpy(g.astype(np.float32) / 255.0).unsqueeze(0)
        y = torch.from_numpy(lab.astype(np.int64))
        return x, y


class Double(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
        )

    def forward(self, x):
        return self.b(x)


class UNet(nn.Module):
    def __init__(self, ncls=6, base=16):
        super().__init__()
        self.d1 = Double(1, base)
        self.d2 = Double(base, base * 2)
        self.d3 = Double(base * 2, base * 4)
        self.d4 = Double(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.c3 = Double(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.c2 = Double(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.c1 = Double(base * 2, base)
        self.head = nn.Conv2d(base, ncls, 1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout2d(0.1)

    def forward(self, x):
        e1 = self.d1(x)
        e2 = self.d2(self.pool(e1))
        e3 = self.d3(self.pool(e2))
        e4 = self.d4(self.pool(e3))
        u3 = self.c3(torch.cat([self.up3(e4), e3], 1))
        u2 = self.c2(torch.cat([self.up2(u3), e2], 1))
        u1 = self.c1(torch.cat([self.up1(u2), e1], 1))
        return self.head(self.drop(u1))


def dice_loss(logits, target, ncls=6):
    probs = F.softmax(logits, 1)
    tgt = F.one_hot(target, ncls).permute(0, 3, 1, 2).float()
    num = 2 * (probs * tgt).sum((2, 3))
    den = probs.sum((2, 3)) + tgt.sum((2, 3)) + 1e-6
    dice = num / den
    return 1 - dice[:, 1:].mean()


def mIoU(logits, target, ncls=6):
    pred = logits.argmax(1)
    ious = []
    for c in range(1, ncls):
        inter = ((pred == c) & (target == c)).sum().item()
        union = ((pred == c) | (target == c)).sum().item()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = DS(args.data, aug=True, ncls=args.ncls)
    val_ds = DS(args.val, aug=False, ncls=args.ncls)
    print(f"train {len(train_ds)}  val {len(val_ds)}  device {dev}", flush=True)
    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    vl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = UNet(ncls=args.ncls, base=args.base).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam/1e6:.3f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    cw = torch.tensor([0.15] + [1.0] * (args.ncls - 1), device=dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    os.makedirs(args.out, exist_ok=True)
    best = -1.0
    logf = open(os.path.join(args.out, "train_log.csv"), "w", newline="")
    w = csv.writer(logf)
    w.writerow(["epoch", "loss", "val_miou", "sec"])

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                out = model(x)
                loss = F.cross_entropy(out, y, weight=cw) + 0.5 * dice_loss(out, y, args.ncls)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        model.eval()
        mi = 0.0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                mi += mIoU(model(x), y, args.ncls)
        mi /= max(len(vl), 1)
        rec = (ep, tot / max(len(tl), 1), mi, time.time() - t0)
        w.writerow(rec)
        logf.flush()
        print(f"ep {ep:3d}  loss {rec[1]:.4f}  val mIoU {mi:.4f}  {rec[3]:.1f}s", flush=True)
        if mi > best:
            best = mi
            torch.save({"model": model.state_dict(), "base": args.base, "miou": mi},
                       os.path.join(args.out, "unet_best.pth"))
    logf.close()
    print(f"best mIoU {best:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/train", "data/train_bullet"])
    ap.add_argument("--val", nargs="+", default=["data/val"])
    ap.add_argument("--out", default="out/unet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--ncls", type=int, default=6, help="2 = 只做前景/背景（位置检测）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261210)
    train(ap.parse_args())
