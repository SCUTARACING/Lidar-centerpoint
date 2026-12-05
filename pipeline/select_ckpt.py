#!/usr/bin/env python3
"""按**完整地图复评**在逐轮 checkpoint 里挑权重.

训练时的 checkpoint 选择用的是 "sim val F1 与 real v2 标签 F1 的平均值"。
真实 v2 标签本身仍有漏标 (1 点可见性), 而完整地图 GT 才是公平口径, 所以训练结束后
把 run 目录里所有 ep{N}.pth 都在真实地图 GT 上评一遍, 再挑真正的 best。

用法:
  python3 pipeline/select_ckpt.py --run runs/scn_v2
输出: runs/<run>/select.json + 终端表格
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
from pipeline.build_expanded_dataset import VargardaScene
from pipeline.eval_real_map import band_of, name_to_odom, visible_map_gt
from pipeline.scn_centerpoint import (CPConfig, CenterPointSCN, decode, postprocess)
from pipeline.train_scn import BANDS, ConeDataset, build_items, collate

MATCH = 0.40


class Cfg(CPConfig):
    score_threshold = 0.02


@torch.no_grad()
def predict(net, items, device, batch=8, workers=4):
    dl = DataLoader(ConeDataset(items, train=False), batch_size=batch, num_workers=workers,
                    collate_fn=collate)
    out = []
    for feats, coords, _t, boxes, _c, _m in dl:
        o = net(feats.to(device), coords.to(device), len(boxes))
        for p in decode(o, Cfg):
            out.append(postprocess(p, Cfg))
    return out


def score_pairs(pairs, thr_score, thr_match=MATCH):
    bands = [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]
    st = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    for pred, gt in pairs:
        pred = pred[pred[:, 8] >= thr_score] if len(pred) else pred
        if len(gt) == 0:
            for p in pred:
                st[band_of(np.linalg.norm(p[:2]))]["fp"] += 1
            continue
        used = np.zeros(len(gt), bool)
        for j in (np.argsort(-pred[:, 8]) if len(pred) else []):
            d = np.linalg.norm(gt[:, :2] - pred[j, :2], axis=1)
            d[used] = 1e9
            k = int(np.argmin(d))
            b = band_of(float(np.linalg.norm(gt[k, :2])))
            if d[k] <= thr_match:
                used[k] = True
                st[b]["tp"] += 1
            else:
                st[b]["fp"] += 1
        for k in np.where(~used)[0]:
            st[band_of(float(np.linalg.norm(gt[k, :2])))]["fn"] += 1
    res = {}
    for b, s in st.items():
        P = s["tp"] / max(s["tp"] + s["fp"], 1)
        R = s["tp"] / max(s["tp"] + s["fn"], 1)
        res[b] = {**s, "precision": round(P, 4), "recall": round(R, 4),
                  "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    tp = sum(s["tp"] for s in st.values()); fp = sum(s["fp"] for s in st.values())
    fn = sum(s["fn"] for s in st.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    res["all"] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    eff = 0.0
    for lo, hi in BANDS:
        b = f"{lo}-{hi}"
        if res[b]["f1"] >= 0.7 and res[b]["tp"] > 0:
            eff = float(hi)
        else:
            break
    res["effective_range_m"] = eff
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/scn_v2")
    ap.add_argument("--out", default="")
    ap.add_argument("--real-root", default="dataset_kitti_1cls_v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--thr", type=float, default=0.10)
    ap.add_argument("--thrs", default="0.10,0.20,0.25,0.30,0.40,0.50",
                    help="每个 checkpoint 在这些阈值里取最优 (不同模型 score 分布不同)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    resolve_device(args.device)
    out_path = args.out or os.path.join(args.run, "select.json")

    _train, val = build_items(real_root=args.real_root)
    real_items = [it for it in val if it[2]["src"] == "real"]
    sc = VargardaScene("data")
    odom = name_to_odom(sc)
    raw = {it[2]["name"]: np.fromfile(it[0], dtype=np.float32).reshape(-1, 4)[:, :3]
           for it in real_items}
    gts = [visible_map_gt(sc, raw[it[2]["name"]], odom[it[2]["name"]], need=1)
           for it in real_items]
    print(f"[real] frames={len(real_items)} map cones(median)="
          f"{np.median([len(g) for g in gts]):.0f}")

    ckpts = sorted(glob.glob(os.path.join(args.run, "ep*.pth")),
                   key=lambda p: int(os.path.basename(p)[2:-4]))
    if not ckpts:
        sys.exit(f"no ep*.pth in {args.run}")
    net = None
    rows = []
    for ck in ckpts:
        d = torch.load(ck, map_location="cpu", weights_only=False)
        ncls = int((d.get("cfg") or {}).get("num_classes", 1))
        CfgD = CPConfig if ncls == 1 else type("CfgN", (CPConfig,), {"num_classes": ncls})
        if net is None or getattr(net, "num_classes", None) != ncls:
            net = CenterPointSCN(CfgD).cuda()
            net.num_classes = ncls
        net.load_state_dict(d["model"])
        net.eval()
        preds = predict(net, real_items, args.device, args.batch, args.workers)
        pairs = list(zip(preds, gts))
        res = score_pairs(pairs, args.thr)
        thrs = [float(t) for t in args.thrs.split(",")]
        variants = {t: score_pairs(pairs, t) for t in thrs}
        best_thr = max(thrs, key=lambda t: variants[t]["all"]["f1"])
        resb = variants[best_thr]
        m = d.get("metrics") or {}
        row = {"ckpt": os.path.basename(ck), "epoch": d.get("epoch"),
               "best_thr": best_thr, "thr_0.10_f1": res["all"]["f1"],
               "real_map_f1": resb["all"]["f1"], "real_map_p": resb["all"]["precision"],
               "real_map_r": resb["all"]["recall"],
               "real_map_20-35": resb["20-35"]["f1"],
               "real_map_35-50": resb["35-50"]["f1"],
               "eff": resb["effective_range_m"],
               "f1_at_thr": {str(t): variants[t]["all"]["f1"] for t in thrs},
               "train_sim_f1": (m.get("sim") or {}).get("all", {}).get("f1"),
               "train_real_v2_f1": (m.get("real") or {}).get("all", {}).get("f1"),
               "bands": {b: resb[b]["f1"] for b in [f"{lo}-{hi}" for lo, hi in BANDS]}}
        rows.append(row)
        print(f"[{row['ckpt']:>10}] best@{best_thr:.2f} F1={row['real_map_f1']:.4f} "
              f"(0.10: {row['thr_0.10_f1']:.4f}) P={row['real_map_p']:.3f} R={row['real_map_r']:.3f} "
              f"20-35={row['real_map_20-35']:.3f} eff={row['eff']:.0f} "
              f"| train sim={row['train_sim_f1']} real={row['train_real_v2_f1']}", flush=True)
    best = max(rows, key=lambda r: r["real_map_f1"])
    json.dump({"run": args.run, "thr_score": args.thr, "thr_match": MATCH,
               "best": best, "rows": rows}, open(out_path, "w"), indent=1)
    print(f"\n[best by map F1] {best['ckpt']}  thr={best['best_thr']:.2f}  "
          f"F1={best['real_map_f1']:.4f}  20-35={best['real_map_20-35']:.3f}")
    print(f"[out] {out_path}")


if __name__ == "__main__":
    main()
