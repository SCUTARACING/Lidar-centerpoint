#!/usr/bin/env python3
"""仿真赛道上的 pillar_v3b_profile 可视化（检测 + 解耦颜色）。

上图：BEV 检测（实心=预测，按颜色着色；灰圈=unknown；红叉=误报；红虚线=漏检；空心=GT）
输出：assets/profile_sim_bev.png + 同名 .json（逐帧统计）
"""
import argparse, json, os, sys
import numpy as np, torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.scn_centerpoint import CPConfig, decode, postprocess, read_cone_labels
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items

C_BLUE, C_YELLOW, C_UNK = "#1f77b4", "#e8b400", "#888888"


def build(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = type("CfgD", (PillarV3Config,), ck["cfg"])
    net = CenterPointPillarV3(cfg)
    own = net.state_dict()
    sd = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(sd, strict=False)
    return net.to(dev).eval(), cfg


def associate(boxes, clusters, max_d=0.35):
    cols = []
    for b in boxes:
        best_d, best = 1e9, None
        for c in clusters:
            d = float(np.hypot(c[0] - b[0], c[1] - b[1]))
            if d < best_d:
                best_d, best = d, c
        if best is not None and best_d <= max_d and best[2] >= 0:
            cols.append(int(best[2]))
        else:
            cols.append(-1)
    return np.asarray(cols)


def draw(ax, pred, labels, gt, gcls, title, thr=0.5):
    for j in np.where(gcls == 0)[0]:
        ax.scatter(gt[j, 0], gt[j, 1], s=44, facecolors="none", edgecolors=C_BLUE, lw=1.0)
    for j in np.where(gcls == 1)[0]:
        ax.scatter(gt[j, 0], gt[j, 1], s=44, facecolors="none", edgecolors=C_YELLOW, lw=1.0)
    used = np.zeros(len(gt), bool)
    tp = fp = col_ok = col_n = unk = 0
    for i in np.argsort(-pred[:, 8]) if len(pred) else []:
        d = np.linalg.norm(gt[:, :2] - pred[i, :2], axis=1) if len(gt) else np.array([9.0])
        d[used] = 1e9
        j = int(np.argmin(d)) if len(gt) else -1
        if len(gt) and d[j] <= thr:
            used[j] = True
            tp += 1
            lab = labels[i]
            if lab < 0:
                ax.scatter(pred[i, 0], pred[i, 1], s=18, facecolors="none",
                           edgecolors=C_UNK, lw=1.2)
                unk += 1
            else:
                ok = int(lab) == int(gcls[j])
                ax.scatter(pred[i, 0], pred[i, 1], s=18,
                           c=C_BLUE if lab == 0 else C_YELLOW)
                col_ok += ok
                col_n += 1
        else:
            ax.scatter(pred[i, 0], pred[i, 1], s=26, c="red", marker="x", lw=1.0)
            fp += 1
    for j in np.where(~used)[0]:
        ax.scatter(gt[j, 0], gt[j, 1], s=64, facecolors="none", edgecolors="red",
                   lw=1.0, linestyle="--")
    ax.set_xlim(-2, 60); ax.set_ylim(-20, 20); ax.set_aspect("equal")
    ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
    ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8)
    th = np.linspace(-np.pi / 2, np.pi / 2, 80)
    for rr in (10, 20, 35, 50):
        ax.plot(rr * np.cos(th), rr * np.sin(th), ":", color="gray", lw=0.4, alpha=0.35)
    ax.set_title(title, fontsize=8.5)
    ax.text(0.015, 0.975, f"GT {len(gt)}  TP {tp}  FP {fp}  FN {int((~used).sum())}  "
            f"colour {col_ok}/{col_n}  unknown {unk}", transform=ax.transAxes,
            fontsize=7.5, va="top",
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    return dict(gt=len(gt), tp=tp, fp=fp, fn=int((~used).sum()), colour_ok=col_ok,
                colour_n=col_n, unknown=unk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/pillar_v3b_profile/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--thr", type=float, default=0.15)
    ap.add_argument("--out", default="assets/profile_sim_bev.png")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--color-source", choices=("cluster", "box"), default="cluster",
                    help="cluster=解耦聚类判色；box=用检测框位置判色（对照）")
    args = ap.parse_args()
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"
    net, cfg = build(args.ckpt, dev)
    print(f"[ckpt] {args.ckpt}  color_head={getattr(net, 'color_mode', '?')}")

    _tr, val = build_items(real_root="dataset_kitti", sim_root=args.sim_root)
    sim = [it for it in val if it[2]["src"] == "sim"]
    # 选每條赛道"最远锥桶最远"的帧
    picked, seen = [], set()
    scored = []
    for it in sim:
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        if not len(boxes):
            continue
        r = np.linalg.norm(boxes[:, :2], axis=1)
        scored.append((r.max(), it))
    scored.sort(key=lambda x: -x[0])
    for _r, it in scored:
        tr = it[2]["track"]
        if tr in seen:
            continue
        seen.add(tr)
        picked.append(it)
        if len(picked) >= args.frames:
            break
    print(f"[frames] {[it[2]['name'] for it in picked]}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    n = len(picked)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    stats = []
    for ax, it in zip(axes, picked):
        pts_np = np.fromfile(it[0], np.float32).reshape(-1, 4)
        pts = torch.from_numpy(pts_np).to(dev)
        with torch.no_grad():
            out = net([pts], 1)
            low = type("Low", (cfg,), {"score_threshold": 0.02})
            pred = postprocess(decode(out, low)[0], low)
        pred = pred[pred[:, 8] >= args.thr] if len(pred) else pred
        if args.color_source == "cluster":
            clusters = net.classify_cloud(pts_np)
            labels = associate(pred, clusters) if len(pred) else np.zeros(0, int)
        else:
            labels = np.asarray([net.color_clf.classify_box(pts_np, b[:3])[0]
                                 for b in pred], np.int64) if len(pred) else np.zeros(0, int)
        gt, gcls = read_cone_labels(it[1], with_cls=True)
        st = draw(ax, pred, labels, gt, gcls, f"[sim] {it[2]['name']}", thr=0.5)
        st["frame"] = it[2]["name"]
        stats.append(st)
    for ax in axes[n:]:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=C_BLUE, label="GT blue"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=C_YELLOW, label="GT yellow"),
               Line2D([], [], marker="o", ls="", color=C_BLUE, label="pred blue"),
               Line2D([], [], marker="o", ls="", color=C_YELLOW, label="pred yellow"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=C_UNK, label="colour unknown"),
               Line2D([], [], marker="x", ls="", color="red", label="false positive"),
               Line2D([], [], marker="o", ls="", mfc="none", mec="red", label="missed")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle(f"pillar_v3b_profile on unseen sim tracks — BEV detections "
                 f"(colour source: {args.color_source})",
                 fontsize=10)
    plt.tight_layout(rect=(0, 0.05, 1, 0.94))
    plt.savefig(args.out, dpi=130); plt.close(fig)
    print(f"[fig] {args.out}")
    agg = {k: sum(s[k] for s in stats) for k in ("gt", "tp", "fp", "fn", "colour_ok",
                                                 "colour_n", "unknown")}
    print(f"[all] GT {agg['gt']} TP {agg['tp']} FP {agg['fp']} FN {agg['fn']} "
          f"colour {agg['colour_ok']}/{agg['colour_n']} unknown {agg['unknown']}")
    json.dump({"ckpt": args.ckpt, "thr": args.thr, "color_source": args.color_source,
               "frames": stats, "total": agg},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
