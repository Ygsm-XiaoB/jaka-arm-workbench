#!/usr/bin/env python3
"""用"渲染图中可见暗块"重建 Bullet 测试集标签。

背景：解析投影与 TinyRenderer 的像素坐标存在亚像素/视角相关错位，
逐目标对不齐。目标本身是纯黑立体件（Otsu 稳定分开），因此以
暗连通域（面积/质心/主轴）作为真值，类别沿用解析标签的最近邻匹配。

输出 data/<split>_relabel/（png 复制 + 新 json），原始 json 保存为 targets_raw。
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

import common


def relabel_dir(src, dst, min_area=20, max_area=30000, match_px=45.0):
    os.makedirs(dst, exist_ok=True)
    items = common.load_dir(src)
    ok = 0
    for ann in items:
        g = common.read_gray(ann["image_path"])
        t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]
        b = (g < t + 1).astype(np.uint8)
        n, lab, st, ce = cv2.connectedComponentsWithStats(b, 8)
        blobs = []
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            if area < min_area or area > max_area:
                continue
            w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
            if w < 4 or h < 4:
                continue
            ys, xs = np.where(lab == k)
            mu20 = ((xs - ce[k][0]) ** 2).mean()
            mu02 = ((ys - ce[k][1]) ** 2).mean()
            mu11 = ((xs - ce[k][0]) * (ys - ce[k][1])).mean()
            axis = 0.5 * np.arctan2(2 * mu11, mu20 - mu02) * 180 / np.pi
            cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            poly = []
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                ap = cv2.approxPolyDP(c, 1.2, True).reshape(-1, 2).astype(float)
                poly = [[round(float(a), 2), round(float(b), 2)] for a, b in ap]
            blobs.append(dict(kind=None, u=float(ce[k][0]), v=float(ce[k][1]),
                              r_px=float(np.sqrt(area / np.pi)), area_px=float(area),
                              axis_deg=float(axis), poly=poly))
        # 类别：解析标签最近邻
        raw = ann["targets"]
        used = set()
        for b_ in blobs:
            best = None
            for i, r in enumerate(raw):
                if i in used:
                    continue
                d = np.hypot(r["u"] - b_["u"], r["v"] - b_["v"])
                if d <= match_px and (best is None or d < best[0]):
                    best = (d, i)
            if best is None:
                continue
            used.add(best[1])
            b_["kind"] = raw[best[1]]["kind"]
            b_["match_px"] = float(best[0])
        keep = [b_ for b_ in blobs if b_["kind"]]
        if not keep:
            continue
        out = dict(ann)
        out["targets"] = keep
        out["targets_raw"] = raw
        out.pop("image_path", None)
        with open(os.path.join(dst, ann["file"].replace(".png", ".json")), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        shutil.copy(ann["image_path"], os.path.join(dst, ann["file"]))
        ok += 1
    print(f"{src} -> {dst}: {ok}/{len(items)}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "data/test"
    dst = sys.argv[2] if len(sys.argv) > 2 else src + "_relabel"
    relabel_dir(src, dst)
