#!/usr/bin/env python3
"""9 条真实赛道 + 变体总览图 (报告用)."""
import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 3, figsize=(13, 12))
for i, ax in enumerate(axes.ravel(), 1):
    base = f"maps/racetrack_dataset/track{i}.csv"
    if not os.path.exists(base):
        ax.axis("off"); continue
    rows = [l.split(",") for l in open(base) if l.strip()]
    L = np.array([[float(r[1]), float(r[2])] for r in rows if r[0] == "yellow"])
    R = np.array([[float(r[1]), float(r[2])] for r in rows if r[0] == "blue"])
    G = np.array([[float(r[1]), float(r[2])] for r in rows if r[0].startswith("big")])
    cl = np.load(f"maps/racetrack_dataset/track{i}.centerline.npz")
    ax.plot(cl["xy"][:, 0], cl["xy"][:, 1], "k--", lw=0.8, alpha=0.6)
    ax.scatter(L[:, 0], L[:, 1], s=5, c="gold", label="left (yellow)")
    ax.scatter(R[:, 0], R[:, 1], s=5, c="royalblue", label="right (blue)")
    if len(G):
        ax.scatter(G[:, 0], G[:, 1], s=30, c="orange", marker="s", label="start gate")
    ax.set_title(f"track{i}: {len(L)+len(R)} cones, {cl['s'][-1]:.0f} m", fontsize=10)
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
axes[0, 0].legend(fontsize=7, loc="best")
plt.suptitle("FSD Racetrack Dataset (StarkStrom) -> FSDS custom maps", fontsize=13)
plt.tight_layout()
plt.savefig("assets/tracks_overview.png", dpi=110)
print("saved assets/tracks_overview.png")
