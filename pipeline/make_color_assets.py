#!/usr/bin/env python3
"""蓝/黄锥桶在雷达点云里的"材质指纹"图 (REPORT §13).

左: 锥桶局部高度上的**中位强度剖面** —— 白条应当是一个**峰**（蓝/橙桶），
    黑条应当是一个**谷**（黄桶）；
右: 同高度上的**点数占比** —— 看条纹区的点是否够密（圆柱领投影面积更大）。

真实 (dataset_kitti) 与仿真 (dataset_fsds_at128_fsg) 画在一起，用来验收仿真。
"""
import argparse
import glob
import os

import numpy as np

ZB = np.linspace(0.03, 0.33, 13)
BAND = (0.120, 0.220)
COL = {"Cone_Blue": "tab:blue", "Cone_Yellow": "#d4a017"}
MAX_R = 12.0
MIN_PTS = 15


def scan(root, max_frames=300):
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "label_2", "*.txt")))
    acc = {"Cone_Blue": [], "Cone_Yellow": []}
    for n in names[:max_frames]:
        b = os.path.join(root, "velodyne", n + ".bin")
        if not os.path.exists(b):
            continue
        p = np.fromfile(b, dtype=np.float32).reshape(-1, 4)
        if len(p) < 500:
            continue
        for line in open(os.path.join(root, "label_2", n + ".txt")):
            q = line.split()
            if len(q) < 11 or q[0] not in acc:
                continue
            x, y = float(q[4]), float(q[5])
            if np.hypot(x, y) > MAX_R:
                continue
            m = ((np.abs(p[:, 0] - x) <= 0.14) & (np.abs(p[:, 1] - y) <= 0.14)
                 & (p[:, 2] >= ZB[0]) & (p[:, 2] <= ZB[-1]))
            if m.sum() < MIN_PTS:
                continue
            sub = p[m]
            inten, frac, w = [], [], []
            for i in range(len(ZB) - 1):
                mm = (sub[:, 2] >= ZB[i]) & (sub[:, 2] < ZB[i + 1])
                c = int(mm.sum())
                inten.append(np.median(sub[mm, 3]) if c >= 2 else np.nan)
                frac.append(c)
            acc[q[0]].append((np.array(inten, float), np.array(frac, float) / len(sub)))
    out = {}
    for cls, rows in acc.items():
        if not rows:
            continue
        I = np.nanmedian(np.array([r[0] for r in rows]), 0)
        F = np.mean(np.array([r[1] for r in rows]), 0)
        out[cls] = {"i": I, "frac": F, "n": len(rows)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="dataset_kitti")
    ap.add_argument("--sim", default="dataset_fsds_at128_fsg")
    ap.add_argument("--out", default="assets/cone_color_signature.png")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = (ZB[:-1] + ZB[1:]) / 2
    real, sim = scan(args.real), scan(args.sim)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, key, ylabel, title in (
            (axes[0], "i", "median intensity per height bin", "material fingerprint: intensity vs height"),
            (axes[1], "frac", "fraction of points per height bin", "point density vs height")):
        for tag, data, ls in (("real", real, "-"), ("sim", sim, "--")):
            for cls in ("Cone_Blue", "Cone_Yellow"):
                if cls not in data:
                    continue
                ax.plot(z, data[cls][key], ls, marker="o", ms=3, color=COL[cls],
                        label=f"{tag} {cls.split('_')[1]} (n={data[cls]['n']})")
        ax.axvspan(*BAND, color="gray", alpha=0.12)
        ax.text(np.mean(BAND), ax.get_ylim()[1] * 0.96, "reflective band", ha="center",
                fontsize=7, color="gray")
        ax.set_xlabel("z above ground (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"[fig] {args.out}")
    for tag, data in (("real", real), ("sim", sim)):
        for cls, d in data.items():
            band = (z >= BAND[0]) & (z < BAND[1])
            print(f"[{tag}] {cls}: n={d['n']}  band_med={np.nanmedian(d['i'][band]):.1f}  "
                  f"body_med={np.nanmedian(d['i'][~band]):.1f}  "
                  f"ratio={np.nanmedian(d['i'][band]) / max(np.nanmedian(d['i'][~band]), 1e-6):.2f}")


if __name__ == "__main__":
    main()
