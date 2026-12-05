#!/usr/bin/env python3
"""评估"冻结检测器 + 颜色头"：检测指标不变 + 颜色准确率（按阈值/距离带）.

与 eval_color.py 的区别: 检测框由原单类检测头产生（阈值扫描只影响 score），
颜色来自外挂的 2 通道头，所以可以和单类模型逐位对比检测指标。

用法:
  python3 pipeline/eval_color_head.py --ckpt runs/color_head/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --out runs/color_head/eval_color.json
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.color_head import (ColorHead, DetectorWithColor, DetectorWithIntensityColor,
                                 IntensityColorHead, decode_det_with_color)
from pipeline.eval_color import eval_pairs, pick_rows
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import CPConfig, CenterPointSCN, read_cone_labels
from pipeline.train_scn import BANDS, ConeDataset, build_items, collate

THRS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]


def predict(model, items, cfg, device, batch=8, workers=4):
    from pipeline.scn_centerpoint import decode, postprocess
    dl = DataLoader(ConeDataset(items, train=False, cfg=cfg), batch_size=batch,
                    num_workers=workers, collate_fn=collate)
    low = type("CfgLow", (cfg,), {"score_threshold": 0.02})
    out = []
    with torch.no_grad():
        for feats, coords, _t, boxes, _c, _m in dl:
            out_det, out_col = model(feats.to(device), coords.to(device), len(boxes))
            for p in decode_det_with_color(out_det, out_col, low):
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/color_head/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    device = f"cuda:{resolve_device(args.device)}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    det_ck = torch.load(ck["det"], map_location="cpu", weights_only=False)
    det_cfg = CPConfig if int((det_ck.get("cfg") or {}).get("num_classes", 1)) == 1 else \
        type("CfgDet", (CPConfig,), {"num_classes": int(det_ck["cfg"]["num_classes"])})
    det = CenterPointSCN(det_cfg).to(device)
    det.load_state_dict(det_ck["model"])
    feature = ck.get("feature", "rpn")
    if feature == "intensity":
        band = tuple(ck.get("band", (0.19, 0.30)))
        head = IntensityColorHead(4, 32, 2, band=band).to(device)
        head.load_state_dict(ck["color_head"])
        model = DetectorWithIntensityColor(det, head).to(device).eval()
    else:
        head = ColorHead(128, 64, 2).to(device)
        head.load_state_dict(ck["color_head"])
        model = DetectorWithColor(det, head).to(device).eval()
    print(f"[ckpt] {args.ckpt} epoch={ck.get('epoch')} det={ck['det']} feature={feature}")

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    sim = [it for it in val_items if it[2]["src"] == "sim"]
    real = [it for it in val_items if it[2]["src"] == "real"]
    res = {"ckpt": args.ckpt, "det": ck["det"], "curves": {}}
    for name, items, mt in (("sim", sim, 0.5), ("real", real, 0.4)):
        preds = predict(model, items, det_cfg, device, workers=args.workers)
        pairs = [(p, read_cone_labels(it[1], with_cls=True)[0],
                  read_cone_labels(it[1], with_cls=True)[1]) for p, it in zip(preds, items)]
        rows = []
        for t in THRS:
            r = eval_pairs(pairs, t, mt)
            row = {"thr": t, **{k: r["all"][k] for k in r["all"]}}
            for b in [f"{lo}-{hi}" for lo, hi in BANDS]:
                row[b] = r[b]["f1"]
                row[f"{b}_color"] = r[b]["color_acc"]
            rows.append(row)
        res["curves"][name] = rows
        best = max(rows, key=lambda x: x["f1"])
        print(f"[{name}] best thr={best['thr']:.2f} F1={best['f1']:.3f} "
              f"color_acc={best['color_acc']:.3f} (n={best['color_n']})")
        print(f"{'thr':>5} {'F1':>6} {'P':>6} {'R':>6} {'color':>6} | " +
              " ".join(f"{b:>6}" for b in [f"{lo}-{hi}" for lo, hi in BANDS]))
        for row in rows:
            print(f"{row['thr']:5.2f} {row['f1']:6.3f} {row['precision']:6.3f} {row['recall']:6.3f} "
                  f"{row['color_acc']:6.3f} | " +
                  " ".join(f"{row[b]:6.3f}" for b in [f"{lo}-{hi}" for lo, hi in BANDS]))
    out = args.out or (os.path.dirname(args.ckpt) + "/eval_color.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
