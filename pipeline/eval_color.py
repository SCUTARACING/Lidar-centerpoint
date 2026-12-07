#!/usr/bin/env python3
"""2 类（蓝/黄）权重的颜色评估: 检测 F1 + 颜色准确率, 按距离分带.

检测按**位置**匹配（与单类口径一致），再看匹配上的锥桶类别对不对；
所以能区分"检不到"和"检到了但颜色错"。

数据:
  * real: `dataset_kitti` 的两类标签（val 划分）
  * sim : 两类仿真集的未见赛道（track7/8/9）

用法:
  python3 pipeline/eval_color.py --ckpt runs/scn_color_fsg/best.pth \
      --sim-root dataset_fsds_at128_fsg --real-root dataset_kitti \
      --out runs/scn_color_fsg/eval_color.json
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
from pipeline.scn_centerpoint import (CPConfig, CenterPointSCN, decode, postprocess,
                                      read_cone_labels)
from pipeline.train_scn import BANDS, ConeDataset, build_items, collate, range_band

THRS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


class CfgLow(CPConfig):
    score_threshold = 0.02


def predict(net, items, cfg, device, batch=8, workers=4, kind="scn"):
    if kind == "pillar":
        from pipeline.train_pillar import PointDataset, collate_points
        dl = DataLoader(PointDataset(items, train=False, cfg=cfg), batch_size=batch,
                        num_workers=workers, collate_fn=collate_points)
    else:
        dl = DataLoader(ConeDataset(items, train=False, cfg=cfg), batch_size=batch,
                        num_workers=workers, collate_fn=collate)
    Cfg = type("CfgDec", (cfg,), {"score_threshold": CfgLow.score_threshold})
    out = []
    with torch.no_grad():
        for batch_ in dl:
            if kind == "pillar":
                pts, _t, boxes, _c, _m = batch_
                o = net([p.to(device) for p in pts], len(pts))
            else:
                feats, coords, _t, boxes, _c, _m = batch_
                o = net(feats.to(device), coords.to(device), len(boxes))
            for p in decode(o, Cfg):
                out.append(postprocess(p, Cfg))
    return out


def pick_rows(rows, thr):
    return min(rows, key=lambda r: abs(r["thr"] - thr))


def eval_pairs(pairs, thr, match_thr=0.5):
    """pairs: [(pred, gt_boxes, gt_cls)] -> 汇总."""
    bands = [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]
    det = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    col = {b: {"hit": 0, "miss": 0} for b in bands}
    for pred, gt, gcls in pairs:
        if len(pred):
            pred = pred[pred[:, 8] >= thr]
        used = np.zeros(len(gt), bool)
        order = np.argsort(-pred[:, 8]) if len(pred) else []
        for i in order:
            if len(gt) == 0:
                det[range_band(float(np.linalg.norm(pred[i, :2])))]["fp"] += 1
                continue
            d = np.linalg.norm(gt[:, :2] - pred[i, :2], axis=1)
            d[used] = 1e9
            j = int(np.argmin(d))
            if d[j] <= match_thr:
                used[j] = True
                b = range_band(float(np.linalg.norm(gt[j, :2])))
                det[b]["tp"] += 1
                if len(gcls):
                    if int(pred[i, 7]) == int(gcls[j]):
                        col[b]["hit"] += 1
                    else:
                        col[b]["miss"] += 1
            else:
                det[range_band(float(np.linalg.norm(pred[i, :2])))]["fp"] += 1
        for j in np.where(~used)[0]:
            det[range_band(float(np.linalg.norm(gt[j, :2])))]["fn"] += 1
    out = {}
    for b in bands:
        tp, fp, fn = det[b]["tp"], det[b]["fp"], det[b]["fn"]
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        hit, miss = col[b]["hit"], col[b]["miss"]
        out[b] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4), "recall": round(R, 4),
                  "f1": round(2 * P * R / max(P + R, 1e-9), 4),
                  "color_acc": round(hit / max(hit + miss, 1), 4), "color_n": hit + miss}
    tot = sum(det[b]["tp"] for b in bands)
    fp = sum(det[b]["fp"] for b in bands)
    fn = sum(det[b]["fn"] for b in bands)
    hit = sum(col[b]["hit"] for b in bands)
    miss = sum(col[b]["miss"] for b in bands)
    P, R = tot / max(tot + fp, 1), tot / max(tot + fn, 1)
    out["all"] = {"tp": tot, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4),
                  "color_acc": round(hit / max(hit + miss, 1), 4), "color_n": hit + miss}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/scn_color_fsg/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_fsg")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--thrs", default="0.1,0.15,0.2,0.25,0.3,0.4,0.5")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.device = f"cuda:{resolve_device(args.device, require_spconv=False)}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    kind = ck.get("backbone", "scn")
    if kind == "pillar":
        from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
        from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
        from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
        _arch = ck.get("arch") or "v1"
        _Base = {"v1": PillarConfig, "v2": PillarV2Config, "v3": PillarV3Config}[_arch]
        _attrs = {k: v for k, v in (ck.get("cfg") or {}).items() if k != "grid_size"}
        cfg = type("CfgPN", (_Base,), {**_attrs, "num_classes": ncls})
        _Net = {"v1": CenterPointPillar, "v2": CenterPointPillarV2,
                "v3": CenterPointPillarV3}[_arch]
        net = _Net(cfg).to(args.device)
    else:
        cfg = CPConfig if ncls == 1 else type("CfgN", (CPConfig,), {"num_classes": ncls})
        net = CenterPointSCN(cfg).to(args.device)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[ckpt] {args.ckpt} epoch={ck.get('epoch')} num_classes={ncls} backbone={kind}")

    train_items, val_items = build_items(cfg=cfg, real_root=args.real_root, sim_root=args.sim_root)
    sim = [it for it in val_items if it[2]["src"] == "sim"]
    real = [it for it in val_items if it[2]["src"] == "real"]
    print(f"[val] sim={len(sim)} real={len(real)}")

    def pairs_for(items):
        preds = predict(net, items, cfg, args.device, workers=args.workers, kind=kind)
        out = []
        for p, it in zip(preds, items):
            b, c = read_cone_labels(it[1], with_cls=True)
            out.append((p, b, c))
        return out

    sim_pairs = pairs_for(sim)
    real_pairs = pairs_for(real)
    thrs = [float(t) for t in args.thrs.split(",")]
    res = {"ckpt": args.ckpt, "epoch": ck.get("epoch"), "num_classes": ncls, "thrs": thrs,
           "curves": {}}
    for name, pairs, mt in (("sim", sim_pairs, 0.5), ("real", real_pairs, 0.4)):
        rows = []
        for t in thrs:
            r = eval_pairs(pairs, t, mt)
            row = {"thr": t, **{k: r["all"][k] for k in r["all"]}}
            for b in [f"{lo}-{hi}" for lo, hi in BANDS]:
                row[b] = r[b]["f1"]
                row[f"{b}_color"] = r[b]["color_acc"]
            rows.append(row)
        res["curves"][name] = rows
        best = max(rows, key=lambda x: x["f1"])
        print(f"\n[{name}] best thr={best['thr']:.2f} F1={best['f1']:.3f} "
              f"color_acc={best['color_acc']:.3f} (n={best['color_n']})")
        print(f"{'thr':>5} {'F1':>6} {'P':>6} {'R':>6} {'color':>6} | "
              + " ".join(f"{b:>6}" for b in [f"{lo}-{hi}" for lo, hi in BANDS]))
        for row in rows:
            print(f"{row['thr']:5.2f} {row['f1']:6.3f} {row['precision']:6.3f} {row['recall']:6.3f} "
                  f"{row['color_acc']:6.3f} | " +
                  " ".join(f"{row[b]:6.3f}" for b in [f"{lo}-{hi}" for lo, hi in BANDS]))
    out = args.out or (os.path.dirname(args.ckpt) + "/eval_color.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
