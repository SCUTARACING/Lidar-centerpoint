#!/usr/bin/env python3
"""颜色方案对比：2 类检测头 vs 冻结检测器 + 颜色头 (REPORT §15).

读两个 eval_color.json：
  * runs/scn_color_fsg/eval_color.json   —— 2 类检测头（检测头拆成两条热图）
  * runs/color_head/eval_color.json      —— 原单类检测头 + 外挂颜色头（检测不变）
输出 assets/color_head_compare.png：颜色准确率按距离带（真实 / 仿真），
以及检测 F1 对照（颜色方案不能掉检测）。
"""
import json
import os

import numpy as np

BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75"]
SOURCES = [
    ("2-class head", "runs/scn_color_fsg/eval_color.json", "#e377c2"),
    ("frozen det + colour head", "runs/color_head/eval_color.json", "#17becf"),
]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def best_row(rows):
    return max(rows, key=lambda r: r["f1"])


def main(out="assets/color_head_compare.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = []
    for name, path, color in SOURCES:
        d = load(path)
        if not d:
            print(f"[skip] {path}")
            continue
        data.append((name, color, d))
    if not data:
        print("[skip] no eval_color.json")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    x = np.arange(len(BANDS))
    w = 0.8 / max(len(data), 1)
    for i, (name, color, d) in enumerate(data):
        r = best_row(d["curves"]["real"])
        s = best_row(d["curves"]["sim"])
        axes[0].bar(x + (i - (len(data) - 1) / 2) * w,
                    [r.get(f"{b}_color") or 0 for b in BANDS], w, color=color,
                    label=f"{name} (real {r['color_acc']:.3f} @{r['thr']:.2f})")
        axes[1].bar(x + (i - (len(data) - 1) / 2) * w,
                    [s.get(f"{b}_color") or 0 for b in BANDS], w, color=color,
                    label=f"{name} (sim {s['color_acc']:.3f})")
        axes[2].bar([i - w / 2, i + w / 2], [r["f1"], s["f1"]], w, color=color,
                    label=f"{name}")
    axes[0].axhline(0.52, ls="--", c="gray", lw=1, label="chance (real 52/48)")
    axes[0].set_title("colour accuracy — real val")
    axes[1].set_title("colour accuracy — sim val")
    axes[2].set_title("detection F1 at best threshold")
    for ax, yl in zip(axes, ("colour accuracy", "colour accuracy", "F1")):
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylabel(yl)
        ax.legend(fontsize=7)
    for ax in axes[:2]:
        ax.set_xticks(x, BANDS)
        ax.set_xlabel("range band (m)")
    axes[2].set_xticks([0, 1], ["real", "sim"])
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[fig] {out}")
    for name, color, d in data:
        r = best_row(d["curves"]["real"])
        s = best_row(d["curves"]["sim"])
        print(f"{name}: real F1={r['f1']:.3f} color={r['color_acc']:.3f} @{r['thr']:.2f} "
              f"| sim F1={s['f1']:.3f} color={s['color_acc']:.3f} @{s['thr']:.2f}")


if __name__ == "__main__":
    main()
