#!/usr/bin/env python3
"""从训练/评估 JSON 生成报告图: 训练曲线、分距离 F1 对比."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75"]


def main(run="runs/scn_at128", out="assets"):
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(run, "result.json")
    ev_path = os.path.join(run, "eval_distance.json")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    if os.path.exists(res_path):
        r = json.load(open(res_path))
        h = r.get("history", [])
        if h:
            ax[0].plot([x["epoch"] for x in h], [x["loss"] for x in h], "b-o", ms=3)
            ax[0].set_xlabel("epoch")
            ax[0].set_ylabel("train loss")
            ax[0].set_title("training loss")
            ax[0].grid(alpha=0.3)
        eh = r.get("eval_history", [])
        for src, c in (("sim", "C1"), ("real", "C0")):
            vals = [e[src]["all"]["f1"] for e in eh if src in e]
            eps = [e["epoch"] for e in eh if src in e]
            if vals:
                ax[1].plot(eps, vals, "-o", ms=3, c=c, label=f"{src} val F1")
        ax[1].set_xlabel("epoch")
        ax[1].set_ylim(0, 1)
        ax[1].set_title("validation F1 (sim = unseen tracks)")
        ax[1].grid(alpha=0.3)
        ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "training_curve.png"), dpi=120)
    plt.close(fig)

    if os.path.exists(ev_path):
        d = json.load(open(ev_path))
        fig, ax = plt.subplots(figsize=(8, 4.2))
        x = np.arange(len(BANDS))
        w = 0.36
        for i, (src, c) in enumerate((("sim", "C1"), ("real", "C0"))):
            if src not in d:
                continue
            vals = [d[src][b]["f1"] for b in BANDS]
            ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=f"{src} (unseen maps)" if src == "sim" else f"{src} val")
        ax.axhline(0.7, ls="--", c="gray", lw=1, label="F1=0.7")
        ax.set_xticks(x, BANDS)
        ax.set_xlabel("range band (m)")
        ax.set_ylabel("F1")
        ax.set_ylim(0, 1.05)
        ax.set_title("CenterPoint-SCN F1 by range")
        ax.grid(alpha=0.3, axis="y")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out, "eval_bands.png"), dpi=120)
        print(f"[saved] {out}/eval_bands.png, {out}/training_curve.png")


if __name__ == "__main__":
    main()
