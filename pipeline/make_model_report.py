#!/usr/bin/env python3
"""所有模型版本的指标汇总与对比图 (REPORT §14).

读取每个 run 的 `sweep_score.json`（同一套口径：真实 = 完整地图 GT，匹配 0.40 m；
仿真 = 未见赛道精确标签，匹配 0.50 m；逐模型扫 score 阈值 + 分半验证），
按每个版本的部署阈值汇总成一张表 + 四联图。

输出:
  assets/model_compare.png   四联图（真实分带 F1 / 仿真分带 F1 / P-R 权衡 / 阈值曲线）
  assets/model_compare.json  机器可读汇总
  assets/color_compare.png   2 类模型的颜色准确率（按距离带）
"""
import json
import os

import numpy as np

BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75"]
VERSIONS = [
    # key, 显示名, run, epoch, 部署阈值, 说明, 颜色
    ("baseline", "baseline v1 (single)", "runs/scn_at128", 4, 0.10, "v1 labels, no DR", "#8c8c8c"),
    ("v2", "v2 labels (single)", "runs/scn_v2", 22, 0.40, ">=1 pt labels", "#1f77b4"),
    ("dr", "v1 + DR (single)", "runs/scn_v1_dr", 18, 0.30, "domain randomisation", "#2ca02c"),
    ("mix", "mixed FT (single)", "runs/scn_mix", 4, 0.30, "lr 1e-4, real:sim 1:1", "#d62728"),
    ("v2dr", "v2 + DR (single)", "runs/scn_v2_dr", 14, 0.40, "combined", "#9467bd"),
    ("col2", "2-class colour (FSG)", "runs/scn_color_fsg", 24, 0.35, "blue/yellow heads", "#e377c2"),
]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def pick(rows, thr):
    return min(rows, key=lambda r: abs(r["thr"] - thr))


def collect():
    out = []
    for key, name, run, epoch, thr, note, color in VERSIONS:
        sw = load(os.path.join(run, "sweep_score.json"))
        if not sw:
            print(f"[skip] {run}: no sweep_score.json")
            continue
        real, sim = sw["curves"]["real"], sw["curves"]["sim"]
        r = pick(real, thr)
        s = pick(sim, thr)
        rb = max(real, key=lambda x: x["f1"])
        sb = max(sim, key=lambda x: x["f1"])
        r01 = pick(real, 0.10)
        sh = [v["heldout_f1_at_tuned"] for v in sw.get("split_half", {}).values()]
        row = {
            "key": key, "name": name, "run": run, "epoch": epoch, "note": note, "color": color,
            "thr": r["thr"], "thr_requested": thr,
            "real": {"f1": r["f1"], "p": r["precision"], "r": r["recall"],
                     "bands": {b: r[b] for b in BANDS}, "eff": r["effective_range_m"],
                     "color_acc": r.get("color_acc")},
            "real_fixed_0.1": {"f1": r01["f1"], "p": r01["precision"], "r": r01["recall"]},
            "real_best": {"thr": rb["thr"], "f1": rb["f1"]},
            "sim": {"f1": s["f1"], "p": s["precision"], "r": s["recall"],
                    "bands": {b: s[b] for b in BANDS}, "eff": s["effective_range_m"]},
            "sim_best": {"thr": sb["thr"], "f1": sb["f1"]},
            "split_half_mean": round(float(np.mean(sh)), 4) if sh else None,
            "curves": {"real": [(x["thr"], x["f1"], x["precision"], x["recall"]) for x in real],
                       "sim": [(x["thr"], x["f1"], x["precision"], x["recall"]) for x in sim]},
        }
        ev = load(os.path.join(run, "eval_color.json"))
        if ev:
            cur = ev["curves"]
            rr = pick(cur["real"], thr)
            ss = pick(cur["sim"], thr)
            row["colour"] = {"real": rr["color_acc"], "sim": ss["color_acc"],
                             "real_bands": {b: rr.get(f"{b}_color") for b in BANDS},
                             "sim_bands": {b: ss.get(f"{b}_color") for b in BANDS},
                             "n_real": rr["color_n"], "n_sim": ss["color_n"]}
        out.append(row)
    return out


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rows)
    x = np.arange(len(BANDS))
    w = 0.8 / max(n, 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for i, (row, src) in enumerate([(r, "real") for r in rows]):
        d = row[src]
        axes[0, 0].bar(x + (i - (n - 1) / 2) * w, [d["bands"][b] for b in BANDS], w,
                       color=row["color"], label=f"{row['name']} @{row['thr']:.2f} (eff {d['eff']:.0f}m)")
    axes[0, 0].axhline(0.7, ls="--", c="gray", lw=1)
    axes[0, 0].set_xticks(x, BANDS)
    axes[0, 0].set_xlabel("range band (m)")
    axes[0, 0].set_ylabel("F1")
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_title("real val — complete cone map GT (match 0.40 m)")
    axes[0, 0].grid(alpha=0.25, axis="y")
    axes[0, 0].legend(fontsize=6.5, loc="lower left")

    for i, row in enumerate(rows):
        d = row["sim"]
        axes[0, 1].bar(x + (i - (n - 1) / 2) * w, [d["bands"][b] for b in BANDS], w,
                       color=row["color"], label=f"{row['name']} @{row['thr']:.2f} (eff {d['eff']:.0f}m)")
    axes[0, 1].axhline(0.7, ls="--", c="gray", lw=1)
    axes[0, 1].set_xticks(x, BANDS)
    axes[0, 1].set_xlabel("range band (m)")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].set_title("sim val — unseen tracks 7/8/9 (match 0.50 m)")
    axes[0, 1].grid(alpha=0.25, axis="y")
    axes[0, 1].legend(fontsize=6.5, loc="lower left")

    for row in rows:
        thr = [c[0] for c in row["curves"]["real"]]
        f1 = [c[1] for c in row["curves"]["real"]]
        pr = [c[2] for c in row["curves"]["real"]]
        rc = [c[3] for c in row["curves"]["real"]]
        axes[1, 0].plot(rc, pr, "-", lw=1, color=row["color"], alpha=0.55)
        axes[1, 0].scatter([row["real"]["r"]], [row["real"]["p"]], s=42, color=row["color"],
                           edgecolor="k", zorder=3,
                           label=f"{row['name']} @{row['thr']:.2f} F1={row['real']['f1']:.3f}")
        axes[1, 1].plot(thr, f1, "-o", ms=3, lw=1.4, color=row["color"],
                        label=f"{row['name']} (best {row['real_best']['f1']:.3f} @{row['real_best']['thr']:.2f})")
    axes[1, 0].set_xlabel("recall (real, map GT)")
    axes[1, 0].set_ylabel("precision")
    axes[1, 0].set_xlim(0, 1.02)
    axes[1, 0].set_ylim(0, 1.02)
    axes[1, 0].set_title("real precision–recall trade-off (curves = threshold sweep)")
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend(fontsize=6.5, loc="lower left")

    axes[1, 1].axvline(0.1, ls="--", c="k", lw=1, alpha=0.6)
    axes[1, 1].set_xlabel("deployment score threshold")
    axes[1, 1].set_ylabel("real F1 (map GT)")
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].set_title("real F1 vs score threshold (calibration matters)")
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].legend(fontsize=6.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[fig] {out}")


def plot_color(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row = next((r for r in rows if r.get("colour")), None)
    if not row:
        print("[skip] no colour metrics")
        return
    c = row["colour"]
    x = np.arange(len(BANDS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(x - w / 2, [c["real_bands"][b] or 0 for b in BANDS], w, color="tab:blue", label="real")
    ax.bar(x + w / 2, [c["sim_bands"][b] or 0 for b in BANDS], w, color="tab:orange", label="sim")
    ax.axhline(0.52, ls="--", c="gray", lw=1, label="chance (real 52/48)")
    ax.set_xticks(x, BANDS)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("range band (m)")
    ax.set_ylabel("colour accuracy")
    ax.set_title(f"2-class model colour accuracy @{row['thr']:.2f} "
                 f"(real {c['real']:.3f} / sim {c['sim']:.3f})")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"[fig] {out}")


def main():
    rows = collect()
    json.dump([{k: v for k, v in r.items() if k != "curves"} for r in rows],
              open("assets/model_compare.json", "w"), indent=1, ensure_ascii=False)
    plot(rows, "assets/model_compare.png")
    plot_color(rows, "assets/color_compare.png")

    print(f"\n{'model':<24} {'thr':>5} {'realF1':>7} {'P':>6} {'R':>6} {'20-35':>6} {'eff':>4} "
          f"{'@0.1':>6} {'heldout':>8} {'simF1':>6} {'s35-50':>6} {'s50-75':>6} {'color':>6}")
    for r in rows:
        print(f"{r['name']:<24} {r['thr']:5.2f} {r['real']['f1']:7.3f} {r['real']['p']:6.3f} "
              f"{r['real']['r']:6.3f} {r['real']['bands']['20-35']:6.3f} {r['real']['eff']:4.0f} "
              f"{r['real_fixed_0.1']['f1']:6.3f} "
              f"{(r['split_half_mean'] if r['split_half_mean'] is not None else float('nan')):8.3f} "
              f"{r['sim']['f1']:6.3f} {r['sim']['bands']['35-50']:6.3f} {r['sim']['bands']['50-75']:6.3f} "
              f"{(r.get('colour', {}).get('real') or float('nan')):6.3f}")


if __name__ == "__main__":
    main()
