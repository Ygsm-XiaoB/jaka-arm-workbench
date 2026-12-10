#!/usr/bin/env python3
"""实验公共：数据加载、标签栅格化、指标。

数据格式（gen_data.py 与 render_bench 一致）：
  <split>/img_XXXXX.png   1280x800 灰度
  <split>/img_XXXXX.json  {"profile":..., "targets":[{kind,u,v,r_px,axis_deg,poly,...}]}

训练分辨率 640x400（0.5x），标签由 `poly` 栅格化得到。
"""
import json
import os

import cv2
import numpy as np

KIND_NAMES = ["hole", "slot", "rect", "hex", "cross"]
KIND_ID = {k: i + 1 for i, k in enumerate(KIND_NAMES)}  # 0 = 背景
W, H = 1280, 800
TW, TH = 640, 400


def load_dir(d):
    """一个目录就是一个 split：按 json 读，png 同名。"""
    items = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(d, name), encoding="utf-8") as f:
            ann = json.load(f)
        ann["image_path"] = os.path.join(d, ann["file"])
        items.append(ann)
    return items


def load_split(root, split):
    return load_dir(os.path.join(root, split))


def read_gray(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise RuntimeError(f"读图失败：{path}")
    return g


def rasterize(ann, w, h, scale):
    """poly（原图像素坐标）-> w×h 类别图。"""
    lab = np.zeros((h, w), np.uint8)
    polys = []
    for t in ann["targets"]:
        poly = np.array(t["poly"], dtype=np.float32) * scale
        cid = KIND_ID[t["kind"]]
        polys.append((poly, cid))
    for poly, cid in polys:
        cv2.fillPoly(lab, [poly.astype(np.int32)], int(cid))
    return lab


def resize_gray(g, w, h):
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)


def match(pred, gt, thr=6.0):
    """贪心最近配对（像素）。返回 (pairs, fp, fn)。"""
    pairs = []
    used_g = set()
    used_p = set()
    cand = []
    for i, g in enumerate(gt):
        for j, q in enumerate(pred):
            d = np.hypot(g["u"] - q["u"], g["v"] - q["v"])
            if d <= thr:
                cand.append((d, i, j))
    cand.sort(key=lambda x: x[0])
    for d, i, j in cand:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        pairs.append((d, i, j))
    return pairs, len(pred) - len(used_p), len(gt) - len(used_g)


def metrics(pred_by_img, gt_by_img, thr=6.0):
    tp = fp = fn = 0
    dlist = []
    kind_ok = 0
    r_err = []
    for name, pred in pred_by_img.items():
        gt = gt_by_img[name]
        pairs, e_fp, e_fn = match(pred, gt, thr)
        tp += len(pairs)
        fp += e_fp
        fn += e_fn
        for d, i, j in pairs:
            dlist.append(d)
            if pred[j]["kind"] == gt[i]["kind"]:
                kind_ok += 1
            if gt[i]["r_px"] > 0 and pred[j].get("r_px", 0) > 0:
                r_err.append(abs(pred[j]["r_px"] - gt[i]["r_px"]) / gt[i]["r_px"])
    n = len(gt_by_img)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(
        n_img=n,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        d_p50=float(np.percentile(dlist, 50)) if dlist else float("nan"),
        d_p95=float(np.percentile(dlist, 95)) if dlist else float("nan"),
        kind_acc=kind_ok / max(tp, 1),
        r_p50=float(np.percentile(r_err, 50)) if r_err else float("nan"),
        r_p95=float(np.percentile(r_err, 95)) if r_err else float("nan"),
    )


def per_profile(pred_by_img, gt_by_img, prof_by_img, thr=6.0):
    out = {}
    names = sorted(set(prof_by_img.values()))
    for p in names:
        sub_pred = {k: v for k, v in pred_by_img.items() if prof_by_img[k] == p}
        sub_gt = {k: v for k, v in gt_by_img.items() if prof_by_img[k] == p}
        out[p] = metrics(sub_pred, sub_gt, thr)
    return out
