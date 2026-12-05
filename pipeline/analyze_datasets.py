#!/usr/bin/env python3
"""数据集统计 / 标注质量分析: 真实扩充集 vs FSDS+AT128 仿真集.

关注点:
  * 距离分层框数 (0-10 / 10-20 / 20-35 / 35-50 / 50-75 m)
  * 每个标签框内的点数 (地面校正后), 尤其是 35 m 外的可见性
  * 数据量、赛道数、每帧框数

输出:
  assets/dataset_stats.json, assets/dataset_quality.png
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

BANDS = [(0, 10), (10, 20), (20, 35), (35, 50), (50, 75)]
CONE_DZ = 0.33


def read_labels(path):
    out = []
    for line in open(path):
        p = line.split()
        if len(p) < 11:
            continue
        out.append([float(p[4]), float(p[5]), float(p[6]),
                    float(p[8]), float(p[9]), float(p[10])])
    return np.asarray(out, np.float32).reshape(-1, 6)


def ground_zero(pts):
    band = (pts[:, 2] > -0.9) & (pts[:, 2] < -0.25)
    if band.sum() < 500:
        return pts
    A = np.c_[pts[band, 0], pts[band, 1], np.ones(int(band.sum()))]
    coef, *_ = np.linalg.lstsq(A, pts[band, 2], rcond=None)
    out = pts.copy()
    out[:, 2] -= pts[:, 0] * coef[0] + pts[:, 1] * coef[1] + coef[2]
    return out


def band_of(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return ">75"


def analyze(root, sim, max_frames=0):
    bins = sorted(glob.glob(os.path.join(root, "velodyne", "*.bin")))
    if max_frames:
        bins = bins[:: max(1, len(bins) // max_frames)][:max_frames]
    n_box = defaultdict(int)
    pts_by_band = defaultdict(list)
    frames = 0
    boxes_total = 0
    for b in bins:
        lab = b.replace("velodyne", "label_2").replace(".bin", ".txt")
        if not os.path.exists(lab):
            continue
        boxes = read_labels(lab)
        if len(boxes) == 0:
            continue
        pts = np.fromfile(b, dtype=np.float32).reshape(-1, 4)[:, :3]
        if sim:
            pts = ground_zero(pts)
        else:
            # 真实数据: 车体系 z 已经以地面为 0
            pass
        pts = pts[pts[:, 2] > 0.02]      # 只看地面以上
        frames += 1
        boxes_total += len(boxes)
        for (x, y, z, dx, dy, dz) in boxes:
            r = float(np.hypot(x, y))
            bd = band_of(r)
            n_box[bd] += 1
            m = ((np.abs(pts[:, 0] - x) <= dx / 2 + 0.03) &
                 (np.abs(pts[:, 1] - y) <= dy / 2 + 0.03) &
                 (pts[:, 2] > max(0.03, z - dz / 2)) & (pts[:, 2] < z + dz / 2 + 0.05))
            pts_by_band[bd].append(int(m.sum()))
    stats = {"root": root, "frames": frames, "boxes": boxes_total}
    for bd in [f"{lo}-{hi}" for lo, hi in BANDS]:
        c = np.asarray(pts_by_band[bd], dtype=np.float32)
        if len(c) == 0:
            stats[bd] = {"boxes": 0}
            continue
        stats[bd] = {
            "boxes": int(len(c)),
            "share": round(n_box[bd] / max(boxes_total, 1), 3),
            "pts_median": round(float(np.median(c)), 1),
            "pts_mean": round(float(c.mean()), 1),
            "visible_ge1": round(float((c >= 1).mean()), 3),
            "visible_ge2": round(float((c >= 2).mean()), 3),
            "visible_ge4": round(float((c >= 4).mean()), 3),
            "zero": round(float((c == 0).mean()), 3),
        }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="dataset_kitti_1cls")
    ap.add_argument("--sim", default="dataset_fsds_at128")
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    real = analyze(args.real, sim=False)
    sim = analyze(args.sim, sim=True) if glob.glob(os.path.join(args.sim, "velodyne", "*.bin")) else None
    res = {"real": real, "sim": sim}
    json.dump(res, open(os.path.join(args.out, "dataset_stats.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

    if sim:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bands = [f"{lo}-{hi}" for lo, hi in BANDS]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        x = np.arange(len(bands))
        w = 0.38
        rv = [real[b]["boxes"] if "boxes" in real[b] else 0 for b in bands]
        sv = [sim[b]["boxes"] if "boxes" in sim[b] else 0 for b in bands]
        ax[0].bar(x - w / 2, rv, w, label="real (expanded)")
        ax[0].bar(x + w / 2, sv, w, label="FSDS+AT128")
        ax[0].set_xticks(x, bands, rotation=20)
        ax[0].set_yscale("log")
        ax[0].set_title("labeled boxes by range (log)")
        ax[0].legend()
        for i, b in enumerate(bands):
            r = real[b].get("pts_median")
            s = sim[b].get("pts_median")
            if r is not None:
                ax[1].scatter([i - 0.12], [r], c="C0", s=40)
            if s is not None:
                ax[1].scatter([i + 0.12], [s], c="C1", s=40)
        ax[1].set_xticks(x, bands, rotation=20)
        ax[1].set_ylabel("points / box (median)")
        ax[1].set_title("points per box by range")
        ax[1].grid(alpha=0.3)
        for i, b in enumerate(bands):
            r = real[b].get("visible_ge2")
            s = sim[b].get("visible_ge2")
            if r is not None:
                ax[2].bar(i - w / 2, r, w, color="C0")
            if s is not None:
                ax[2].bar(i + w / 2, s, w, color="C1")
        ax[2].set_xticks(x, bands, rotation=20)
        ax[2].set_ylim(0, 1.05)
        ax[2].set_title("fraction of boxes with >=2 points")
        ax[2].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "dataset_quality.png"), dpi=120)
        print(f"[saved] {args.out}/dataset_quality.png")


if __name__ == "__main__":
    main()
