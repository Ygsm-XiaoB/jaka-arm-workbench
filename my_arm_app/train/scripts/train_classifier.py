#!/usr/bin/env python3
"""分类器：从位置检测的 ROI 独立判断目标类型（与位置解耦）。

数据：由 relabel/原始标签的 `poly` 生成的 ROI 缓存（32x32），负类为随机背景块。
输出：6 类（hole/slot/rect/hex/cross + unknown）。

用法：
  python train_classifier.py --data data/train data/train_bullet_relabel --val data/val \
      --test data/test_relabel --out out/cls --epochs 20
"""
import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import common

KINDS = common.KIND_NAMES  # 0..4
UNK = 5
ROI = 32


def _crop(g, u, v, s):
    h, w = g.shape
    x0, y0 = int(u - s / 2), int(v - s / 2)
    x1, y1 = x0 + s, y0 + s
    px0, py0 = max(0, -x0), max(0, -y0)
    px1, py1 = max(0, x1 - w), max(0, y1 - h)
    patch = g[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if px0 or py0 or px1 or py1:
        patch = cv2.copyMakeBorder(patch, py0, py1, px0, px1, cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (ROI, ROI), interpolation=cv2.INTER_AREA)


def build_split(dirs, n_neg=2, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for d in dirs:
        for ann in common.load_dir(d):
            g = common.read_gray(ann["image_path"])
            targets = ann["targets"]
            for t in targets:
                s = int(max(2.4 * t["r_px"], 10))
                xs.append(_crop(g, t["u"], t["v"], s))
                ys.append(KINDS.index(t["kind"]))
            # 负类：随机背景块，尺寸取同图目标均值
            if targets:
                sm = int(np.mean([max(2.4 * t["r_px"], 10) for t in targets]))
                for _ in range(n_neg):
                    for _try in range(10):
                        u = rng.uniform(sm, common.W - sm)
                        v = rng.uniform(sm, common.H - sm)
                        if all(np.hypot(u - t["u"], v - t["v"]) > 1.6 * max(2.4 * t["r_px"], 10)
                               for t in targets):
                            xs.append(_crop(g, u, v, sm))
                            ys.append(UNK)
                            break
    x = np.stack(xs).astype(np.float32)[:, None] / 255.0
    y = np.array(ys, np.int64)
    return x, y


class Nets(nn.Module):
    def __init__(self, ncls=6):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, ncls)

    def forward(self, x):
        return self.fc(self.b(x).flatten(1))


class DS(Dataset):
    def __init__(self, x, y, aug=False):
        self.x, self.y, self.aug = x, y, aug

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        g = self.x[i].copy()
        if self.aug:
            g = g * np.random.uniform(0.7, 1.3) + np.random.uniform(-0.08, 0.08)
            if np.random.rand() < 0.3:
                g = cv2.GaussianBlur(g[0], (0, 0), float(np.random.uniform(0.4, 1.2)))[None]
            g = np.clip(g, 0, 1)
        return torch.from_numpy(g.astype(np.float32)), torch.tensor(self.y[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/train", "data/train_bullet_relabel"])
    ap.add_argument("--val", nargs="+", default=["data/val"])
    ap.add_argument("--test", nargs="+", default=["data/test_relabel"])
    ap.add_argument("--out", default="out/cls")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--neg-npz", nargs="*", default=[], help="外部负样本 npz（make_negatives.py 产物）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xtr, ytr = build_split(args.data, seed=1)
    for p in args.neg_npz:
        z = np.load(p)
        xtr = np.concatenate([xtr, z["x"]])
        ytr = np.concatenate([ytr, z["y"]])
        print(f"neg {p}: {len(z['y'])}", flush=True)
    xva, yva = build_split(args.val, seed=2)
    xte, yte = build_split(args.test, seed=3)
    print(f"train {len(ytr)} val {len(yva)} test {len(yte)} device {dev}", flush=True)
    print("class counts train", np.bincount(ytr, minlength=6), flush=True)

    tl = DataLoader(DS(xtr, ytr, aug=True), batch_size=args.batch, shuffle=True, num_workers=0)
    vl = DataLoader(DS(xva, yva), batch_size=args.batch, shuffle=False)
    te = DataLoader(DS(xte, yte), batch_size=args.batch, shuffle=False)

    m = Nets().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    os.makedirs(args.out, exist_ok=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        m.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = F.cross_entropy(m(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        m.eval()
        ok = n = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                ok += (m(x).argmax(1) == y).sum().item()
                n += y.numel()
        acc = ok / max(n, 1)
        print(f"ep {ep:2d} loss {tot/max(len(tl),1):.4f} val acc {acc:.4f}", flush=True)
        if acc > best:
            best = acc
            torch.save({"model": m.state_dict()}, os.path.join(args.out, "cls_best.pth"))

    m.load_state_dict(torch.load(os.path.join(args.out, "cls_best.pth"), map_location=dev)["model"])
    m.eval()
    ok = n = 0
    conf = np.zeros((6, 6), int)
    with torch.no_grad():
        for x, y in te:
            x, y = x.to(dev), y.to(dev)
            p = m(x).argmax(1)
            ok += (p == y).sum().item()
            n += y.numel()
            for a, b in zip(y.cpu().numpy(), p.cpu().numpy()):
                conf[a, b] += 1
    print(f"test acc {ok/max(n,1):.4f} (n={n})")
    print("rows=gt  cols=pred  [hole slot rect hex cross unk]")
    for r in conf:
        print(" ", r.tolist())

    torch.save({"model": m.state_dict()}, os.path.join(args.out, "cls_best.pth"))


if __name__ == "__main__":
    main()
