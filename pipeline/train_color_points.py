#!/usr/bin/env python3
"""A1: pillar 检测 + 0.2 m 强度 BEV 颜色头（纯 torch，50 系可跑；REPORT §19.6）.

颜色头只读原始点的强度 BEV（0.2 m，分高度带），输出 2 通道颜色热图；
检测框来自 pillar 检测器（冻结）。训练时监督来自 2 类标签的 Gaussian 峰，
评估时在 **GT 位置** 与 **检测框位置** 两处统计颜色准确率。

用法:
  python3 pipeline/train_color_points.py --det runs/pillar_at128/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --epochs 8 --out runs/pillar_color_head
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.color_head import PointIntensityColorHead, intensity_bev_points
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import CPConfig, build_targets, decode, postprocess
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items, frame_weight

RES = 0.2


def cfg_for_res(ncls=2, res=RES):
    return type("CfgR", (CPConfig,), {"out_size_factor": int(round(res / 0.05)),
                                      "num_classes": ncls})


@torch.no_grad()
def color_at_boxes(head, pts, boxes, cfg, res=RES):
    """在给定框中心采样颜色（3×3 均值后 argmax）."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    logits = head(pts, cfg)
    p = torch.sigmoid(logits)[0].cpu().numpy()
    H, W = p.shape[-2:]
    out = []
    for b in boxes:
        ix = int(np.floor((b[0] - cfg.pc_range[0]) / res))
        iy = int(np.floor((b[1] - cfg.pc_range[1]) / res))
        ix = min(max(ix, 0), W - 1)
        iy = min(max(iy, 0), H - 1)
        win = p[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].mean(axis=(1, 2))
        out.append(int(np.argmax(win)))
    return np.asarray(out, np.int64)


def focal(pred, gt):
    p = torch.clamp(pred.sigmoid(), 1e-4, 1 - 1e-4)
    pos = (gt == 1).float()
    neg = 1 - pos
    nw = torch.pow(1 - gt, 4)
    pl = -torch.log(p) * torch.pow(1 - p, 2) * pos
    nl = -torch.log(1 - p) * torch.pow(p, 2) * nw * neg
    return (pl.sum() + nl.sum()) / pos.sum().clamp(min=1.0)


def evaluate_gt(head, items, cfg, res=RES):
    """在 GT 位置上统计颜色准确率（只看颜色，位置已知）."""
    hit = tot = 0
    bands = {"0-10": [0, 0], "10-20": [0, 0], "20-35": [0, 0], "35+": [0, 0]}
    for it in items:
        pts = torch.from_numpy(np.fromfile(it[0], np.float32).reshape(-1, 4)).to(
            next(head.parameters()).device)
        from pipeline.scn_centerpoint import read_cone_labels
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        if len(boxes) == 0:
            continue
        pred = color_at_boxes(head, pts, boxes, cfg, res)
        r = np.linalg.norm(boxes[:, :2], axis=1)
        for k in range(len(cls)):
            ok = int(pred[k] == int(cls[k]))
            b = ("0-10" if r[k] < 10 else "10-20" if r[k] < 20 else
                 "20-35" if r[k] < 35 else "35+")
            bands[b][0] += ok
            bands[b][1] += 1
            hit += ok
            tot += 1
    return {"acc": round(hit / max(tot, 1), 4), "n": tot,
            "bands": {b: round(v[0] / max(v[1], 1), 3) for b, v in bands.items() if v[1]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/pillar_color_head")
    ap.add_argument("--res", type=float, default=RES)
    ap.add_argument("--band-z0", type=float, default=0.19)
    ap.add_argument("--band-z1", type=float, default=0.30)
    ap.add_argument("--real-weight", type=float, default=4.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"
    torch.manual_seed(args.seed)
    cfg = cfg_for_res(2, args.res)

    head = PointIntensityColorHead(7, 32, 2, res=args.res).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    sim_val = [it for it in val_items if it[2]["src"] == "sim"]
    real_val = [it for it in val_items if it[2]["src"] == "real"]
    print(f"[data] train={len(train_items)} sim_val={len(sim_val)} real_val={len(real_val)} "
          f"res={args.res}", flush=True)

    ds = PointDataset(train_items, train=True, cfg=cfg)
    weights = [frame_weight(it, args.real_weight) for it in train_items]
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    collate_fn=collate_points, drop_last=True)
    total = max(len(dl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.2)
    best = -1.0
    for ep in range(1, args.epochs + 1):
        head.train()
        run, n = 0.0, 0
        for pts_list, tgts, _b, _c, _m in dl:
            loss = 0.0
            for pts, tgt in zip(pts_list, tgts):
                out = head(pts.to(dev), cfg)
                gt = torch.from_numpy(tgt["hm"]).to(dev).unsqueeze(0)
                loss = loss + focal(out, gt)
            loss = loss / len(pts_list)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            n += 1
        head.eval()
        rs = evaluate_gt(head, sim_val, cfg, args.res)
        rr = evaluate_gt(head, real_val, cfg, args.res)
        print(f"[ep {ep:02d}] loss={run/max(n,1):.4f} | sim color={rs['acc']:.3f} (n={rs['n']}) "
              f"| real color={rr['acc']:.3f} (n={rr['n']}) {rr['bands']}", flush=True)
        if rr["acc"] > best:
            best = rr["acc"]
            torch.save({"color_head": head.state_dict(), "epoch": ep, "res": args.res,
                        "band": [args.band_z0, args.band_z1], "feature": "points_intensity",
                        "metrics": {"sim": rs, "real": rr}},
                       os.path.join(args.out, "best.pth"))
    print(f"[done] best real color={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
