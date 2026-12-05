#!/usr/bin/env python3
"""把仿真点云的合成强度缩放到与真实 AT128 数据同一量级 (0-255, 中位数 ~2-20).

FSDS 只输出 xyz; 生成器按距离/入射角合成强度 (5 m 处约 220)。真实 cfs_vargarda8 的
intensity 中位数约 2、p99 约 28, 直接混训会让网络把"强度大"当成仿真域特征。
这里把仿真强度整体 ×0.1 并加小噪声, 使两个域的量级接近。
"""
import glob
import json
import os

import argparse

import numpy as np

SCALE = 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset_fsds_at128")
    ap.add_argument("--scale", type=float, default=SCALE)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.root, "velodyne", "*.bin")))
    before, after = [], []
    rng = np.random.default_rng(0)
    for f in files:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        if len(p) == 0:
            continue
        before.append(np.percentile(p[:, 3], [50, 90, 99]))
        p[:, 3] = np.clip(p[:, 3] * args.scale + rng.normal(0, 1.5, len(p)), 0, 255)
        p.astype(np.float32).tofile(f)
        after.append(np.percentile(p[:, 3], [50, 90, 99]))
    before = np.array(before).mean(0)
    after = np.array(after).mean(0)
    print(f"[done] {len(files)} frames")
    print(f"  intensity p50/p90/p99 before: {before.round(1)}")
    print(f"  intensity p50/p90/p99 after : {after.round(1)}")
    json.dump({"root": args.root, "scale": args.scale, "frames": len(files),
               "before": before.tolist(), "after": after.tolist()},
              open(os.path.join(args.root, "intensity_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
