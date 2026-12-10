#!/usr/bin/env python3
"""Bullet 训练数据整理：relabel（可见暗块标签）+ 切分 val/extra。

输入：Data_Warehouse/bullet_all（render_bench 原始输出）
输出：Data_Warehouse/bullet_val（100）、Data_Warehouse/bullet_extra（其余）
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import relabel  # noqa: E402

# 数据仓库在项目根（06.project_Code/Data_Warehouse）：scripts → train → my_arm_app → robot_control → 根
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "Data_Warehouse"))


def main():
    src = os.path.join(ROOT, "bullet_all")
    rel = os.path.join(ROOT, "bullet_relabel")
    if not os.path.isdir(rel) or len(os.listdir(rel)) == 0:
        relabel.relabel_dir(src, rel)
    items = sorted(f for f in os.listdir(rel) if f.endswith(".json"))
    print(f"relabel {len(items)} 张")
    val, extra = items[:100], items[100:]
    for sub, names in (("bullet_val", val), ("bullet_extra", extra)):
        dst = os.path.join(ROOT, sub)
        os.makedirs(dst, exist_ok=True)
        for name in names:
            base = name[:-5]
            shutil.copyfile(os.path.join(rel, name), os.path.join(dst, name))
            shutil.copyfile(os.path.join(rel, base + ".png"), os.path.join(dst, base + ".png"))
    print(f"bullet_val {len(val)}  bullet_extra {len(extra)}")


if __name__ == "__main__":
    main()
