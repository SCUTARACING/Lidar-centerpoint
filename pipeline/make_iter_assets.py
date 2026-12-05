#!/usr/bin/env python3
"""下一阶段迭代训练的报告图.

关键点: 每个模型的最优部署 score 阈值不同 (DR / v2 重训都会让 score 分布整体漂移),
固定 0.1 评估会系统性低估新模型。所以版本对比图用**各自扫描出的最优阈值**,
同时画出"固定 0.1"的点作对照。

产出:
  * assets/iter2_versions.png       —— 各版本分距离带 F1 (sim 未见赛道 / 真实地图复评, 各自最优阈值)
  * assets/iter2_curves.png         —— v2 与 v1+DR 的验证 F1 曲线
  * assets/score_sweep_compare.png  —— 真实数据 F1 / 精度 / 20-35 m F1 随阈值变化
"""
import json
import os

import numpy as np

BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75"]
# (图例, run 目录, 颜色, 固定部署阈值)
VERSIONS = [
    ("baseline ep4 (v1)", "runs/scn_at128", "#8c8c8c", 0.1),
    ("v2 labels ep22", "runs/scn_v2", "#1f77b4", 0.1),
    ("v1 + DR ep18", "runs/scn_v1_dr", "#2ca02c", 0.1),
    ("v1 mixed FT ep4", "runs/scn_mix", "#d62728", 0.1),
    ("v2 + DR ep14", "runs/scn_v2_dr", "#9467bd", 0.1),
]


def load(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def best_row(run):
    d = load(os.path.join(run, "sweep_score.json"))
    if not d:
        return None, None
    rows = d["curves"]["real"]
    return max(rows, key=lambda r: r["f1"]), d


def plot_versions(out="assets/iter2_versions.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for name, run, color, fixed in VERSIONS:
        best, sw = best_row(run)
        if best is None:
            continue
        rows.append((name, color, best, sw, fixed))
    if not rows:
        print("[skip] no sweep json")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    x = np.arange(len(BANDS))
    w = 0.8 / max(len(rows), 1)
    for ax, src in zip(axes, ("sim", "real")):
        for i, (name, color, best, sw, fixed) in enumerate(rows):
            cur = {r["thr"]: r for r in sw["curves"][src]}
            b = cur.get(best["thr"])
            vals = [b[bb] if b else np.nan for bb in BANDS]
            ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, color=color,
                   label=f"{name} @ thr {best['thr']:.2f}")
        ax.axhline(0.7, ls="--", c="gray", lw=1)
        ax.set_xticks(x, BANDS)
        ax.set_xlabel("range band (m)")
        ax.set_ylim(0, 1.05)
        ax.set_title("sim val (unseen tracks 7/8/9)" if src == "sim"
                     else "real val (complete cone map GT)")
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("F1")
    axes[0].legend(fontsize=6.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[fig] {out}")

    # 打印汇总, 直接写报告用
    print(f"\n{'version':<20} {'thr':>5} {'realF1':>7} {'P':>6} {'R':>6} {'20-35':>6} "
          f"{'simF1':>6} {'35-50':>6} {'50-75':>6} {'eff':>4}")
    for name, color, best, sw, fixed in rows:
        sim = {r["thr"]: r for r in sw["curves"]["sim"]}[best["thr"]]
        print(f"{name:<20} {best['thr']:5.2f} {best['f1']:7.3f} {best['precision']:6.3f} "
              f"{best['recall']:6.3f} {best['20-35']:6.3f} {sim['f1']:6.3f} "
              f"{sim['35-50']:6.3f} {sim['50-75']:6.3f} {best['effective_range_m']:4.0f}")


def plot_curves(out="assets/iter2_curves.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4), sharey=True)
    plotted = False
    for name, run, color, _f in VERSIONS[1:3]:
        r = load(os.path.join(run, "result.json"))
        if not r:
            continue
        eh = r.get("eval_history", [])
        eps = [e["epoch"] for e in eh]
        ax[0].plot(eps, [e["sim"]["all"]["f1"] for e in eh], "-", c=color, marker="o", ms=3,
                   label=f"{name} sim")
        ax[0].plot(eps, [e["real"]["all"]["f1"] for e in eh], "--", c=color, marker="o", ms=3,
                   label=f"{name} real")
        ax[1].plot(eps, [e["sim"]["20-35"]["f1"] for e in eh], "-", c=color, marker="o", ms=3,
                   label=f"{name} sim 20-35")
        ax[1].plot(eps, [e["sim"]["50-75"]["f1"] for e in eh], "--", c=color, marker="o", ms=3,
                   label=f"{name} sim 50-75")
        plotted = True
    if not plotted:
        print("[skip] no result.json")
        return
    for a, t in zip(ax, ("overall F1 (fixed thr 0.1)", "sim far-range F1 (fixed thr 0.1)")):
        a.axhline(0.7, ls="--", c="gray", lw=1)
        a.set_xlabel("epoch")
        a.set_ylim(0, 1.05)
        a.set_title(t)
        a.grid(alpha=0.3)
        a.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[fig] {out}")


def plot_sweep(out="assets/score_sweep_compare.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = []
    for name, run, color, _f in VERSIONS:
        d = load(os.path.join(run, "sweep_score.json"))
        if d:
            curves.append((name, color, d["curves"]["real"]))
    if not curves:
        print("[skip] no sweep json")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for name, color, rows in curves:
        thrs = [r["thr"] for r in rows]
        ax[0].plot(thrs, [r["f1"] for r in rows], "-o", ms=3, c=color, label=f"{name} F1")
        ax[0].plot(thrs, [r["precision"] for r in rows], ":", lw=1, c=color, label=f"{name} P")
        ax[1].plot(thrs, [r["20-35"] for r in rows], "-o", ms=3, c=color, label=f"{name} 20-35")
    for a, t in zip(ax, ("real overall F1 / P (map GT)", "real 20-35 m F1 (map GT)")):
        a.axvline(0.1, ls="--", c="k", lw=1, alpha=0.6)
        a.set_xlabel("deployment score threshold")
        a.set_ylim(0, 1.05)
        a.set_title(t)
        a.grid(alpha=0.3)
        a.legend(fontsize=6.5)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[fig] {out}")


def main():
    os.makedirs("assets", exist_ok=True)
    plot_versions()
    plot_curves()
    plot_sweep()


if __name__ == "__main__":
    main()
