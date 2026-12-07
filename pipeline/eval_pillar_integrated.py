#!/usr/bin/env python3
"""评估"带颜色头的 pillar 权重"：检测 F1 + 颜色准确率（分距离带）.

适用于 `--color-classes 2` 训练出的 v1/v2 权重（输出 color_hm，格式与 V3 相同）。

用法:
  python3 pipeline/eval_pillar_integrated.py --ckpt runs/pillar_v2c_color/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti --out runs/pillar_v2c_color/eval.json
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
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.scn_centerpoint import CPConfig, decode, postprocess
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items, range_band

THRS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75", ">75"]


@torch.no_grad()
def run(net, items, cfg, dev, res=0.4, batch=8, workers=2):
    ds_cfg = type("Cfg2d", (cfg,), {"num_classes": 2})   # 读标签用（要 GT 颜色）
    ds = PointDataset(items, train=False, cfg=ds_cfg)
    dl = DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate_points)
    rows = []
    for pts_list, _t, boxes, clses, metas in dl:
        pts = [p.to(dev) for p in pts_list]
        out = net(pts, len(pts))
        probs = torch.sigmoid(out["color_hm"]).cpu().numpy() if "color_hm" in out else None
        for i, p in enumerate(postprocess_batch(out, cfg)):
            gt, gcls = boxes[i].numpy(), clses[i].numpy()
            labels = None
            if probs is not None and len(p):
                c = probs[i]
                Hh, Ww = c.shape[-2:]
                labels = []
                for b in p:
                    ix = int(np.floor((b[0] - cfg.pc_range[0]) / res))
                    iy = int(np.floor((b[1] - cfg.pc_range[1]) / res))
                    ix = min(max(ix, 0), Ww - 1)
                    iy = min(max(iy, 0), Hh - 1)
                    # 评估窗口：1×1（0.4 m），避免串到相邻锥桶
                    win = c[:, iy, ix]
                    labels.append(int(np.argmax(win)))
            rows.append((p, np.asarray(labels) if labels is not None else None, gt, gcls))
    return rows


def postprocess_batch(out, cfg):
    low = type("Low", (cfg,), {"score_threshold": 0.02})
    return [postprocess(p, low) for p in decode(out, low)]


def score(rows, thr, match_thr):
    st = {b: {"tp": 0, "fp": 0, "fn": 0} for b in BANDS}
    ch = cm = 0
    band = {b: [0, 0] for b in BANDS}
    for pred, labels, gt, gcls in rows:
        p = pred[pred[:, 8] >= thr] if len(pred) else pred
        sel = np.where(pred[:, 8] >= thr)[0] if len(pred) else np.array([], int)
        used = np.zeros(len(gt), bool)
        for i in (np.argsort(-p[:, 8]) if len(p) else []):
            d = np.linalg.norm(gt[:, :2] - p[i, :2], axis=1) if len(gt) else np.array([9.0])
            d[used] = 1e9
            j = int(np.argmin(d)) if len(gt) else -1
            r_gt = float(np.linalg.norm(gt[j, :2])) if j >= 0 else 0.0
            if len(gt) and d[j] <= match_thr:
                used[j] = True
                b = range_band(r_gt)
                st[b]["tp"] += 1
                if labels is not None:
                    pred_cls = int(labels[sel[i]])
                    ok = pred_cls == int(gcls[j])
                    ch += ok
                    cm += 1
                    band[b][0] += ok
                    band[b][1] += 1
            else:
                st[range_band(float(np.linalg.norm(p[i, :2])))]["fp"] += 1
        for j in np.where(~used)[0]:
            st[range_band(float(np.linalg.norm(gt[j, :2])))]["fn"] += 1
    tp = sum(v["tp"] for v in st.values())
    fp = sum(v["fp"] for v in st.values())
    fn = sum(v["fn"] for v in st.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"thr": thr, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(P, 4), "recall": round(R, 4),
            "f1": round(2 * P * R / max(P + R, 1e-9), 4),
            # cm 统计的是"有颜色标签的 TP 总数"，ch 是其中判对的
            "color_acc": round(ch / max(cm, 1), 4), "color_n": cm,
            "color_bands": {b: round(v[0] / max(v[1], 1), 3) for b, v in band.items() if v[1]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/pillar_v2c_color/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cc = int((ck.get("cfg") or {}).get("color_classes", 0))
    if cc == 0:
        cc = 2
    arch = ck.get("arch") or "v1"
    Base = {"v1": PillarConfig, "v2": PillarV2Config, "v3": PillarV3Config}[arch]
    _attrs = {k: v for k, v in (ck.get("cfg") or {}).items() if k != "grid_size"}
    if arch == "v1":
        net = CenterPointPillar(Base, color_classes=cc).to(dev)
    else:
        Net = {"v2": CenterPointPillarV2, "v3": CenterPointPillarV3}[arch]
        net = Net(type("CfgC", (Base,), {**_attrs, "color_classes": cc})).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[ckpt] {args.ckpt} epoch={ck.get('epoch')} color_classes={cc}")

    train_items, val = build_items(real_root=args.real_root, sim_root=args.sim_root)
    sim = [it for it in val if it[2]["src"] == "sim"]
    real = [it for it in val if it[2]["src"] == "real"]
    res = {}
    for tag, items, mthr in (("sim", sim, 0.5), ("real", real, 0.4)):
        rows = run(net, items, PillarConfig, dev)
        curves = [score(rows, t, mthr) for t in THRS]
        best = max(curves, key=lambda r: r["f1"])
        res[tag] = {"curves": curves, "best": best}
        print(f"[{tag}] best thr={best['thr']} F1={best['f1']:.3f} P={best['precision']:.3f} "
              f"R={best['recall']:.3f} color={best['color_acc']:.3f} (n={best['color_n']}) "
              f"{best['color_bands']}", flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
