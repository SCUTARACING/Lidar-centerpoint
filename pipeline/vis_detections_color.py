#!/usr/bin/env python3
"""2 类模型（Cone_Blue / Cone_Yellow）的 BEV 识别可视化 (REPORT §17).

每帧画一张俯视图：
  * 实心圆 = 检测到的锥桶（按预测颜色着色：蓝 / 黄），空心灰圈 = 漏检（FN）
  * 空心方框 = GT 锥桶（蓝 / 黄边），红叉 = 误报（没有匹配到 GT 的预测）
  * 左上角标该帧的 TP/FP/FN 与颜色准确率

用法:
  python3 pipeline/vis_detections_color.py --ckpt runs/scn_color_tall_b/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --thr 0.40 --out assets/det_bev_color.png
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import (CPConfig, CenterPointSCN, decode, postprocess,
                                      read_cone_labels)
from pipeline.train_scn import BANDS, ConeDataset, build_items, collate

C_BLUE = "#1f77b4"
C_YELLOW = "#e8b400"
C_GT = "#9aa0a6"


def pick_frames(items, n=3, min_far=20.0):
    """挑"锥桶多、且远处有锥桶"的帧."""
    scored = []
    for it in items:
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        if len(boxes) == 0:
            continue
        r = np.linalg.norm(boxes[:, :2], axis=1)
        if r.max() < min_far:
            continue
        scored.append((len(boxes) + 0.5 * (r.max()), r.max(), it))
    scored.sort(key=lambda x: -x[0])
    picked, used = [], set()
    for _, _, it in scored:
        name = it[2]["name"]
        if name in used:
            continue
        picked.append(it)
        used.add(name)
        if len(picked) >= n:
            break
    return picked


@torch.no_grad()
def predict(net, items, cfg, device, workers=4):
    dl = DataLoader(ConeDataset(items, train=False, cfg=cfg), batch_size=1,
                    num_workers=workers, collate_fn=collate)
    low = type("CfgLow", (cfg,), {"score_threshold": 0.02})
    out = []
    for feats, coords, _t, boxes, _c, _m in dl:
        o = net(feats.to(device), coords.to(device), len(boxes))
        out.append(postprocess(decode(o, low)[0], low))
    return out


def match(pred, gt, gt_cls, thr):
    used = np.zeros(len(gt), bool)
    tp, fn, fp = [], [], []
    colour_ok = colour_n = 0
    for i in np.argsort(-pred[:, 8]) if len(pred) else []:
        if len(gt) == 0:
            fp.append(i)
            continue
        d = np.linalg.norm(gt[:, :2] - pred[i, :2], axis=1)
        d[used] = 1e9
        j = int(np.argmin(d))
        if d[j] <= thr:
            used[j] = True
            tp.append((i, j))
            colour_n += 1
            colour_ok += int(int(pred[i, 7]) == int(gt_cls[j]))
        else:
            fp.append(i)
    for j in np.where(~used)[0]:
        fn.append(j)
    return tp, fp, fn, (colour_ok / colour_n if colour_n else 0.0)


def draw(ax, pred, gt, gt_cls, thr, title):
    tp, fp, fn, col = match(pred, gt, gt_cls, thr)
    for j in np.where(gt_cls == 0)[0]:
        ax.scatter(gt[j, 0], gt[j, 1], s=46, facecolors="none", edgecolors=C_BLUE, lw=1.0)
    for j in np.where(gt_cls == 1)[0]:
        ax.scatter(gt[j, 0], gt[j, 1], s=46, facecolors="none", edgecolors=C_YELLOW, lw=1.0)
    for i, c in ((i, int(pred[i, 7])) for i, _ in tp):
        ax.scatter(pred[i, 0], pred[i, 1], s=16, c=C_BLUE if c == 0 else C_YELLOW, marker="o")
    for i in fp:
        ax.scatter(pred[i, 0], pred[i, 1], s=30, c="red", marker="x", lw=1.0)
    for j in fn:
        ax.scatter(gt[j, 0], gt[j, 1], s=70, facecolors="none", edgecolors="red", lw=1.0,
                   linestyle="--")
    ax.set_xlim(-2, 60)
    ax.set_ylim(-20, 20)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.axhline(0, color="k", lw=0.3, alpha=0.3)
    ax.set_xlabel("x (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    n_gt = len(gt)
    # 距离参考弧
    th = np.linspace(-np.pi / 2, np.pi / 2, 60)
    for rr in (10, 20, 35, 50):
        ax.plot(rr * np.cos(th), rr * np.sin(th), color="gray", lw=0.4, alpha=0.35, ls=":")
    ax.text(0.015, 0.975, f"GT {n_gt}  TP {len(tp)}  FP {len(fp)}  FN {len(fn)}  "
            f"colour {col:.2f}", transform=ax.transAxes, fontsize=7.5, va="top",
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
    ax.set_title(title, fontsize=8.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/scn_color_tall_b/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--out", default="assets/det_bev_color.png")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    device = f"cuda:{resolve_device(args.device)}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    cfg = CPConfig if ncls == 1 else type("CfgN", (CPConfig,), {"num_classes": ncls})
    net = CenterPointSCN(cfg).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[ckpt] {args.ckpt} epoch={ck.get('epoch')} num_classes={ncls} thr={args.thr}")

    _t, val = build_items(cfg=cfg, real_root=args.real_root, sim_root=args.sim_root)
    sim = [it for it in val if it[2]["src"] == "sim"]
    real = [it for it in val if it[2]["src"] == "real"]
    frames = [("sim", it) for it in pick_frames(sim, 3, 40.0)] + \
             [("real", it) for it in pick_frames(real, 3, 15.0)]
    items = [it for _, it in frames]
    preds = predict(net, items, cfg, device, args.workers)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (src, it), pred in zip(axes.ravel(), frames, preds):
        gt, gcls = read_cone_labels(it[1], with_cls=True)
        pred = pred[pred[:, 8] >= args.thr] if len(pred) else pred
        draw(ax, pred, gt, gcls, 0.5 if src == "sim" else 0.4,
             f"[{src}] {it[2]['name']}")
    handles = [
        Line2D([], [], marker="o", ls="", mfc="none", mec=C_BLUE, label="GT blue"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=C_YELLOW, label="GT yellow"),
        Line2D([], [], marker="o", ls="", color=C_BLUE, label="pred blue"),
        Line2D([], [], marker="o", ls="", color=C_YELLOW, label="pred yellow"),
        Line2D([], [], marker="x", ls="", color="red", label="false positive"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="red", label="missed (FN)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(f"2-class model ({os.path.basename(os.path.dirname(args.ckpt))}) — "
                 f"BEV detections, score>={args.thr}, top: sim (unseen tracks), bottom: real",
                 fontsize=10)
    plt.tight_layout(rect=(0, 0.05, 1, 0.93), h_pad=2.4, w_pad=1.2)
    plt.savefig(args.out, dpi=130)
    plt.close(fig)
    print(f"[fig] {args.out}")

    # 汇总这一批帧的指标
    rows = []
    for (src, it), pred in zip(frames, preds):
        gt, gcls = read_cone_labels(it[1], with_cls=True)
        pred = pred[pred[:, 8] >= args.thr] if len(pred) else pred
        tp, fp, fn, col = match(pred, gt, gcls, 0.5 if src == "sim" else 0.4)
        rows.append({"src": src, "frame": it[2]["name"], "gt": len(gt), "tp": len(tp),
                     "fp": len(fp), "fn": len(fn), "colour": round(col, 3)})
        print(f"  {src:>4} {it[2]['name']:<18} GT {len(gt):3d} TP {len(tp):3d} "
              f"FP {len(fp):2d} FN {len(fn):2d} colour {col:.2f}")
    json.dump({"ckpt": args.ckpt, "thr": args.thr, "frames": rows},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
