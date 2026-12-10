#!/usr/bin/env python3
"""R32 实验 · 图像级仿真数据生成器（五类工作点位标记）。

口径与项目相机一致：针孔、`fx=fy=646.23`、1280x800、主点 (639.5, 399.5)，
2x 超采样后盒滤波降采样（对应附件 1 X-01 的"合成图 >=2x 超采样"）。

生成 5 类标记：hole / slot / rect / hex / cross。
场景 profile（决定测试集的"多角度、多特点"）：
  normal      正对/小角度、正常对比度、轻微噪声
  oblique     大俯仰/大偏航（15~28°）
  lowcontrast 目标与背景灰度差小（40~70）
  glare       强反光斑覆盖目标
  blur        高斯模糊 + 高噪声

每张图输出：
  <split>/img_XXXXX.png   1280x800 灰度
  <split>/img_XXXXX.json  {"targets":[{kind,u,v,r_px,area_px,axis_deg,poly}], "camera":{...}}
其中 `poly` 是降采样后像素坐标下的轮廓顶点（供分割/热图标签实时栅格化）。

用法：
  python gen_data.py --out data --train 2400 --val 400 --test 600 --seed 20261210
"""
import argparse
import json
import math
import os
import time

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

W, H = 1280, 800
SS = 2  # 超采样倍数
FX = FY = 646.23
CX, CY = (W - 1) / 2.0, (H - 1) / 2.0

KIND_NAMES = ["hole", "slot", "rect", "hex", "cross"]
KIND_ID = {k: i for i, k in enumerate(KIND_NAMES)}

PROFILES = ["normal", "oblique", "lowcontrast", "glare", "blur"]


# ---------------------------------------------------------------- 几何
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def project(pts_mm, R, t):
    """工件系(mm) -> 像素。返回 (uv[N,2], Z[N])。"""
    P = pts_mm @ R.T + t
    Z = P[:, 2]
    u = FX * P[:, 0] / Z + CX
    v = FY * P[:, 1] / Z + CY
    return np.stack([u, v], axis=1), Z


def poly_local(kind, rng, r):
    """以中心为原点的二维轮廓（工件系 mm）。"""
    if kind == "hole":
        a = np.linspace(0, 2 * math.pi, 64, endpoint=False)
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    if kind == "slot":
        a_len, b = r * 2.2, r * 0.75
        # 跑道形：右半圆 -> 左半圆
        th = np.linspace(-math.pi / 2, math.pi / 2, 24)
        right = np.stack([a_len - b + b * np.cos(th), b * np.sin(th)], axis=1)
        th2 = np.linspace(math.pi / 2, 3 * math.pi / 2, 24)
        left = np.stack([-(a_len - b) + b * np.cos(th2), b * np.sin(th2)], axis=1)
        return np.vstack([right, left])
    if kind == "rect":
        w, h = r * 2.4, r * 1.4
        return np.array([[-w, -h], [w, -h], [w, h], [-w, h]], dtype=np.float64)
    if kind == "hex":
        a = np.linspace(0, 2 * math.pi, 6, endpoint=False) + math.pi / 6
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    if kind == "cross":
        arm, wd = r * 1.6, r * 0.45
        return np.array(
            [
                [-arm, -wd], [arm, -wd], [arm, wd], [-arm, wd],
            ],
            dtype=np.float64,
        ) if False else np.array(
            [
                [-arm, -wd], [-wd, -wd], [-wd, -arm], [wd, -arm],
                [wd, -wd], [arm, -wd], [arm, wd], [wd, wd],
                [wd, arm], [-wd, arm], [-wd, wd], [-arm, wd],
            ],
            dtype=np.float64,
        )
    raise ValueError(kind)


def poly_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def main_axis(pts):
    """二阶矩主轴角（度，[-90,90)）。"""
    c = pts.mean(axis=0)
    d = pts - c
    mu20 = (d[:, 0] ** 2).mean()
    mu02 = (d[:, 1] ** 2).mean()
    mu11 = (d[:, 0] * d[:, 1]).mean()
    a = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
    return math.degrees(a)


# ---------------------------------------------------------------- 场景
def sample_camera(rng, profile):
    if profile == "oblique":
        tilt = rng.uniform(15, 28)
        pan = rng.uniform(-24, 24)
    elif profile in ("normal",):
        tilt = rng.uniform(0, 8)
        pan = rng.uniform(-8, 8)
    else:
        tilt = rng.uniform(0, 16)
        pan = rng.uniform(-15, 15)
    roll = rng.uniform(-180, 180)
    d = rng.uniform(280, 400)
    return tilt, pan, roll, d


def sample_contrast(rng, profile):
    """返回 (背景灰度, 目标灰度)。低对比度场景差距压到 40~70。"""
    bg = rng.uniform(185, 225)
    if profile == "lowcontrast":
        obj = bg - rng.uniform(40, 70)
    else:
        obj = bg - rng.uniform(90, 165)
    return bg, obj


def render(rng, profile):
    tilt, pan, roll, d = sample_camera(rng, profile)
    R = rot_x(math.radians(tilt)) @ rot_y(math.radians(pan)) @ rot_z(math.radians(roll))
    t = np.array([0.0, 0.0, d])
    bg_gray, obj_gray = sample_contrast(rng, profile)

    n_target = rng.integers(4, 11)
    targets = []
    placed = []
    tries = 0
    while len(targets) < n_target and tries < 400:
        tries += 1
        x0 = rng.uniform(-42, 42)
        y0 = rng.uniform(-30, 30)
        r = rng.uniform(2.2, 8.5)
        if any((x0 - px) ** 2 + (y0 - py) ** 2 < (r + pr + 3.0) ** 2 for px, py, pr in placed):
            continue
        kind = KIND_NAMES[int(rng.integers(0, 5))]
        yaw = rng.uniform(-180, 180)
        pts = poly_local(kind, rng, r)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rz = np.array([[c, -s], [s, c]])
        pts = pts @ Rz.T + np.array([x0, y0])
        pts3 = np.hstack([pts, np.zeros((len(pts), 1))])
        uv, Z = project(pts3, R, t)
        if (Z <= 50).any():
            continue
        center_uv, _ = project(np.array([[x0, y0, 0.0]]), R, t)
        placed.append((x0, y0, r))
        targets.append((kind, pts, uv, center_uv[0]))

    if not targets:
        return None

    # 超采样画布：低频背景 + 细颗粒
    small = rng.normal(0, 1, (H // 32, W // 32)).astype(np.float32)
    lowfreq = cv2.resize(small, (W * SS, H * SS), interpolation=cv2.INTER_CUBIC)
    canvas = bg_gray + lowfreq * rng.uniform(2.5, 7.0)
    # 光照渐变 + 暗角
    yy, xx = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32)
    gx = xx / (W * SS)
    gy = yy / (H * SS)
    light = rng.uniform(0.55, 0.95) + rng.uniform(0.2, 0.5) * gx
    light *= 1.0 - 0.18 * ((gx - 0.5) ** 2 + (gy - 0.5) ** 2)
    canvas = canvas * light
    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)

    out_targets = []
    for kind, pts_mm, uv, cxy in targets:
        pts_ss = [(float(u) * SS, float(v) * SS) for u, v in uv]
        # 目标与背景乘同一光照场：否则暗光区里目标反而比背景亮（低对比度场景会出负对比）
        lu = int(np.clip(cxy[0] * SS, 0, W * SS - 1))
        lv = int(np.clip(cxy[1] * SS, 0, H * SS - 1))
        lf = float(light[lv, lu])
        gray = int(np.clip(obj_gray * lf + rng.normal(0, 4), 5, 250))
        draw.polygon(pts_ss, fill=gray)
        # 倒角/棱边亮线（真实螺钉头与孔口都有，纯色边缘会让分类退化——EXP-30）
        if rng.random() < 0.8:
            edge = int(np.clip(gray + rng.uniform(25, 55), 0, 255))
            loop = pts_ss + [pts_ss[0]]
            draw.line(loop, fill=edge, width=max(1, SS // 2), joint="curve")
        u, v = float(cxy[0]), float(cxy[1])
        poly_ds = (uv / SS).astype(np.float32)
        area = float(poly_area(poly_ds))
        r_px = math.sqrt(max(area, 1e-6) / math.pi)
        out_targets.append(
            {
                "kind": kind,
                "u": round(u, 2),
                "v": round(v, 2),
                "r_px": round(r_px, 3),
                "area_px": round(area, 2),
                "axis_deg": round(main_axis(poly_ds), 2),
                "poly": [[round(float(a), 2), round(float(b), 2)] for a, b in poly_ds],
            }
        )

    # 降采样：盒滤波（SS=1 时原样）
    arr = np.asarray(img, dtype=np.float32)
    if SS > 1:
        arr = arr.reshape(H, SS, W, SS).mean(axis=(1, 3))

    # 模糊
    if profile == "blur":
        sigma = rng.uniform(1.2, 2.6)
    else:
        sigma = rng.uniform(0.0, 0.7)
    if sigma > 0.05:
        arr = cv2.GaussianBlur(np.clip(arr, 0, 255).astype(np.uint8), (0, 0), sigma).astype(np.float32)

    # 反光
    if profile == "glare" or (profile != "lowcontrast" and rng.random() < 0.35):
        for _ in range(int(rng.integers(1, 3))):
            cx0 = rng.uniform(W * 0.15, W * 0.85)
            cy0 = rng.uniform(H * 0.15, H * 0.85)
            sx = rng.uniform(6, 34)
            sy = rng.uniform(4, 26)
            amp = rng.uniform(35, 110) if profile == "glare" else rng.uniform(15, 55)
            g = np.exp(-(((xx[::SS, ::SS] - cx0) / sx) ** 2 + ((yy[::SS, ::SS] - cy0) / sy) ** 2))
            arr = arr + amp * g

    # 噪声
    if profile == "blur":
        sigma_n = rng.uniform(4.0, 9.0)
    elif profile == "lowcontrast":
        sigma_n = rng.uniform(1.0, 2.5)
    else:
        sigma_n = rng.uniform(0.5, 3.0)
    arr = arr + rng.normal(0, sigma_n, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    return arr, out_targets, {
        "tilt": round(tilt, 2),
        "pan": round(pan, 2),
        "roll": round(roll, 2),
        "d": round(d, 2),
        "bg": round(bg_gray, 1),
        "obj": round(obj_gray, 1),
        "blur": round(sigma, 2),
        "noise": round(sigma_n, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=2400)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--ss", type=int, default=2, help="超采样倍数；训练数据用 1 提速")
    args = ap.parse_args()

    global SS
    SS = args.ss

    rng = np.random.default_rng(args.seed)
    plan = [("train", args.train), ("val", args.val), ("test", args.test)]
    for split, n in plan:
        os.makedirs(os.path.join(args.out, split), exist_ok=True)
        t0 = time.time()
        done = 0
        while done < n:
            # 均匀轮换 profile，保证各 split 场景均衡
            profile = PROFILES[done % len(PROFILES)]
            out = render(rng, profile)
            if out is None:
                continue
            arr, targets, cam = out
            name = f"img_{done:05d}"
            Image.fromarray(arr, mode="L").save(os.path.join(args.out, split, name + ".png"))
            with open(os.path.join(args.out, split, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"file": name + ".png", "profile": profile, "camera": cam, "targets": targets},
                    f,
                    ensure_ascii=False,
                )
            done += 1
            if done % 100 == 0:
                print(f"[{split}] {done}/{n}  {time.time()-t0:.1f}s", flush=True)
        print(f"[{split}] done {n} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
