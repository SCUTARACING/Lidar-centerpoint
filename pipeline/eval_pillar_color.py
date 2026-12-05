#!/usr/bin/env python3
"""A1 端到端评估: pillar 检测器（冻结，出框）+ 0.2 m 强度颜色头（判色）.

输出与 `eval_color.py` 同口径：
  * 检测 F1（位置匹配，阈值扫描）
  * 颜色准确率（只统计位置命中的 TP，按距离分带）

用法:
  python3 pipeline/eval_pillar_color.py --det runs/pillar_at128/best.pth \
      --color runs/pillar_color_head/best.pth --sim-root dataset_fsds_at128_tall \
      --real-root dataset_kitti --out runs/pillar_color_head/eval_end2end.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.color_head import PointIntensityColorHead
from pipeline.gpu import resolve_device
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.scn_centerpoint import CPConfig, decode, postprocess, read_cone_labels
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items, range_band

THRS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
BANDS = ["0-10", "10-20", "20-35", "35-50", "50-75", ">75"]


@torch.no_grad()
def run(net, head, items, cfg, device, batch=8, workers=4, res=0.2, ds_cfg=None):
    # ds_cfg: 只用于读标签（要 2 类，才能拿到 GT 颜色）；模型/解码仍用 cfg
    dl = DataLoader(PointDataset(items, train=False, cfg=ds_cfg or cfg), batch_size=batch,
                    num_workers=workers, collate_fn=collate_points)
    lows = type("Low", (cfg,), {"score_threshold": 0.02})
    out = []
    for pts_list, _t, boxes, clses, metas in dl:
        pts_list = [p.to(device) for p in pts_list]
        logits = net(pts_list, len(pts_list))
        for i, p in enumerate(pts_list):
            pred = postprocess(decode(logits, lows)[i], lows)
            if len(pred):
                cols = []
                p2 = torch.sigmoid(head(p, cfg))[0].cpu().numpy()
                H, W = p2.shape[-2:]
                for b in pred:
                    ix = int(np.floor((b[0] - cfg.pc_range[0]) / res))
                    iy = int(np.floor((b[1] - cfg.pc_range[1]) / res))
                    ix = min(max(ix, 0), W - 1)
                    iy = min(max(iy, 0), H - 1)
                    win = p2[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].mean(axis=(1, 2))
                    cols.append(int(np.argmax(win)))
                pred = np.concatenate([pred, np.asarray(cols)[:, None]], 1)
            else:
                pred = np.zeros((0, 10), np.float32)
            out.append((pred, boxes[i].numpy(), clses[i].numpy(), metas[i]))
    return out


def score_rows(pairs, thr, match_thr):
    st = {b: {"tp": 0, "fp": 0, "fn": 0} for b in BANDS}
    ch = cm = 0
    bch = {b: [0, 0] for b in BANDS}
    for pred, gt, gcls, _m in pairs:
        p = pred[pred[:, 8] >= thr] if len(pred) else pred
        used = np.zeros(len(gt), bool)
        order = np.argsort(-p[:, 8]) if len(p) else []
        for i in order:
            d = np.linalg.norm(gt[:, :2] - p[i, :2], axis=1) if len(gt) else np.array([9.0])
            d[used] = 1e9
            j = int(np.argmin(d)) if len(gt) else -1
            if len(gt) and d[j] <= match_thr:
                used[j] = True
                b = range_band(float(np.linalg.norm(gt[j, :2])))
                st[b]["tp"] += 1
                if int(p[i, -1]) == int(gcls[j]):
                    ch += 1
                    bch[b][0] += 1
                else:
                    cm += 1
                bch[b][1] += 1
            else:
                st[range_band(float(np.linalg.norm(p[i, :2])))]["fp"] += 1
        for j in np.where(~used)[0]:
            st[range_band(float(np.linalg.norm(gt[j, :2])))]["fn"] += 1
    tp = sum(s["tp"] for s in st.values())
    fp = sum(s["fp"] for s in st.values())
    fn = sum(s["fn"] for s in st.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
            "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4),
            "color_acc": round(ch / max(ch + cm, 1), 4), "color_n": ch + cm,
            "color_bands": {b: round(v[0] / max(v[1], 1), 3) for b, v in bch.items() if v[1]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/pillar_at128/best.pth")
    ap.add_argument("--color", default="runs/pillar_color_head/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--out", default="runs/pillar_color_head/eval_end2end.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--res", type=float, default=0.2)
    args = ap.parse_args()
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"

    ck = torch.load(args.det, map_location="cpu", weights_only=False)
    ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    cfg = (PillarConfig if ncls == 1
           else type("CfgP", (PillarConfig,), {"num_classes": ncls}))
    net = CenterPointPillar(cfg).to(dev)
    net.load_state_dict(ck["model"])
    net.eval()
    cc = torch.load(args.color, map_location="cpu", weights_only=False)
    head = PointIntensityColorHead(7, 32, 2, res=args.res).to(dev)
    head.load_state_dict(cc["color_head"])
    head.eval()
    print(f"[det] {args.det} epoch={ck.get('epoch')}  [color] {args.color} "
          f"epoch={cc.get('epoch')} res={args.res}")

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    sim = [it for it in val_items if it[2]["src"] == "sim"]
    real = [it for it in val_items if it[2]["src"] == "real"]
    res_all = {}
    for tag, items, mthr in (("sim", sim, 0.5), ("real", real, 0.4)):
        ds_cfg = type("Cfg2d", (cfg,), {"num_classes": 2})
        pairs = run(net, head, items, cfg, dev, args.batch, args.workers, args.res,
                    ds_cfg=ds_cfg)
        rows = [score_rows(pairs, t, mthr) for t in THRS]
        best = max(rows, key=lambda r: r["f1"])
        res_all[tag] = {"curves": rows, "best": best}
        print(f"[{tag}] best thr={best['thr']} F1={best['f1']:.3f} "
              f"P={best['precision']:.3f} R={best['recall']:.3f} "
              f"color={best['color_acc']:.3f} (n={best['color_n']}) {best['color_bands']}",
              flush=True)
    json.dump(res_all, open(args.out, "w"), indent=1)
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
