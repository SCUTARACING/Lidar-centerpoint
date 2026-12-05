#!/usr/bin/env python3
"""加载训练好的 SCN-CenterPoint, 分别在:
  * 仿真验证赛道 (7/8/9 及其变体, 未参与训练)
  * 真实数据验证集 (按关键帧分组)
上做距离分层评估, 输出 JSON + 可视化, 并给出"有效识别距离".

有效识别距离定义: 从近到远, 连续满足 F1 >= 0.7 的最远距离带的上界.

用法: python3 pipeline/eval_scn.py --ckpt runs/scn_at128/best.pth --out runs/scn_at128
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import (CenterPointSCN, decode, postprocess, read_cone_labels,
                                      voxelize)
from pipeline.train_scn import (BANDS, VAL_TRACKS, ConeDataset, collate, match_frame)


def build_val_items(sim_root="dataset_fsds_at128", real_root="dataset_kitti_1cls"):
    sim, real = [], []
    for b in sorted(glob.glob(os.path.join(sim_root, "velodyne", "*.bin"))):
        name = os.path.basename(b)[:-4]
        if name.split("_")[0] in VAL_TRACKS:
            sim.append((b, b.replace("velodyne", "label_2").replace(".bin", ".txt"),
                        {"src": "sim", "name": name}))
    p = os.path.join(real_root, "ImageSets", "val.txt")
    if os.path.exists(p):
        for n in [l.strip() for l in open(p) if l.strip()]:
            b = os.path.join(real_root, "velodyne", n + ".bin")
            if os.path.exists(b):
                real.append((b, os.path.join(real_root, "label_2", n + ".txt"),
                             {"src": "real", "name": n}))
    return sim, real


def evaluate_set(net, items, device, batch=6, workers=4):
    ds = ConeDataset(items, train=False)
    dl = DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    bands = [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]
    stats = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    samples = []
    net.eval()
    with torch.no_grad():
        for feats, coords, tgts, boxes, _clses, metas in dl:
            out = net(feats.to(device), coords.to(device), len(boxes))
            preds = [postprocess(p) for p in decode(out)]
            for p, gt, meta in zip(preds, boxes, metas):
                gt = gt.numpy()
                tp, fn, fp, _ch, _cm = match_frame(p, gt)
                for b in tp:
                    stats[b]["tp"] += 1
                for b in fn:
                    stats[b]["fn"] += 1
                for b in fp:
                    stats[b]["fp"] += 1
                if len(gt) and np.linalg.norm(gt[:, :2], axis=1).max() > 35 and len(samples) < 60:
                    samples.append((meta["name"], p, gt))
    res = {}
    for b, s in stats.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        res[b] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    tp = sum(s["tp"] for s in stats.values())
    fp = sum(s["fp"] for s in stats.values())
    fn = sum(s["fn"] for s in stats.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    res["all"] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    # 有效识别距离
    eff = 0.0
    for lo, hi in BANDS:
        b = f"{lo}-{hi}"
        if res[b]["f1"] >= 0.7 and res[b]["tp"] > 0:
            eff = float(hi)
        else:
            break
    res["effective_range_m"] = eff
    return res, samples


def plot_samples(samples, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not samples:
        return
    # 取远处锥桶最多的 3 帧
    samples = sorted(samples, key=lambda s: -np.linalg.norm(s[2][:, :2], axis=1).max())[:3]
    for i, (name, pred, gt) in enumerate(samples):
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(gt[:, 0], gt[:, 1], s=24, facecolors="none", edgecolors="lime", label="GT")
        if len(pred):
            ax.scatter(pred[:, 0], pred[:, 1], s=16, c="red", marker="x", label="pred")
        ax.set_xlim(-2, 60)
        ax.set_ylim(-22, 22)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        ax.set_title(f"{name}: far-cone frame (green=GT, red=pred)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"pred_far_{i}.png"), dpi=110)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/scn_at128/best.pth")
    ap.add_argument("--out", default="runs/scn_at128")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--real-root", default="dataset_kitti_1cls",
                    help="真实验证集标签版本: dataset_kitti_1cls (v1) / dataset_kitti_1cls_v2")
    ap.add_argument("--sim-root", default="dataset_fsds_at128")
    args = ap.parse_args()
    _di = resolve_device(args.device)
    args.device = f"cuda:{_di}"
    os.makedirs(args.out, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    _Cfg = CPConfig if _ncls == 1 else type("Cfg2", (CPConfig,), {"num_classes": _ncls})
    net = CenterPointSCN(_Cfg).to(args.device)
    net.load_state_dict(ck["model"])
    print(f"[ckpt] epoch={ck.get('epoch')} cfg={ck.get('cfg')}")

    sim_items, real_items = build_val_items(args.sim_root, args.real_root)
    print(f"[val] sim(unseen tracks)={len(sim_items)} real={len(real_items)}")
    result = {}
    all_samples = []
    if sim_items:
        r, s = evaluate_set(net, sim_items, args.device, workers=args.workers)
        result["sim"] = r
        all_samples += s
        print("[sim]", json.dumps(r, indent=1))
    if real_items:
        r, _ = evaluate_set(net, real_items, args.device, workers=args.workers)
        result["real"] = r
        print("[real]", json.dumps(r, indent=1))
    json.dump(result, open(os.path.join(args.out, "eval_distance.json"), "w"), indent=1)
    plot_samples(all_samples, args.out)
    if "sim" in result:
        print(f"[effective] sim effective detection range = {result['sim']['effective_range_m']:.0f} m "
              f"(F1>=0.7 contiguous)")


if __name__ == "__main__":
    main()
