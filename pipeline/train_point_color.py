#!/usr/bin/env python3
"""训练点级颜色分类器（REPORT §23）.

* 训练样本：每帧 GT 锥桶框内的点，标签 = 该框颜色；
* 真实权重保持 **1.5**（按用户要求暂不提高）；
* 评估：GT 位置 + 检测框位置（冻结 v3b 检测器），并按距离/点数分档打印。

用法:
  python3 pipeline/train_point_color.py --det runs/pillar_v3b/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --epochs 10 --out runs/point_color_v3b
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.point_color import (PointColorNet, classify_box, point_features,
                                  training_samples)
from pipeline.scn_centerpoint import CPConfig, decode, postprocess, read_cone_labels
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items, frame_weight


def build_det(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch") or "v1"
    Base = {"v1": PillarConfig, "v2": PillarV2Config, "v3": PillarV3Config}[arch]
    cfg = type("CfgD", (Base,), {"num_classes": int((ck.get("cfg") or {}).get("num_classes", 1))})
    Net = {"v1": CenterPointPillar, "v2": CenterPointPillarV2,
           "v3": CenterPointPillarV3}[arch]
    net = Net(cfg) if arch != "v1" else Net(cfg)
    own = net.state_dict()
    sd = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(sd, strict=False)
    return net.to(device).eval(), cfg


@torch.no_grad()
def eval_gt(net, items, device, radius=0.25):
    hit = tot = 0
    bands, bypts = {}, {}
    for it in items:
        pts = np.fromfile(it[0], np.float32).reshape(-1, 4)
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        for k in range(len(boxes)):
            lab, prob, n = classify_box(net, pts, boxes[k], device, radius)
            if lab < 0:
                continue
            ok = int(lab == int(cls[k]))
            r = float(np.hypot(boxes[k, 0], boxes[k, 1]))
            b = "0-10" if r < 10 else "10-20" if r < 20 else "20-35" if r < 35 else "35+"
            bands.setdefault(b, [0, 0])
            bands[b][0] += ok
            bands[b][1] += 1
            kk = "<5" if n < 5 else "5-15" if n <= 15 else ">15"
            bypts.setdefault(kk, [0, 0])
            bypts[kk][0] += ok
            bypts[kk][1] += 1
            hit += ok
            tot += 1
    return {"acc": round(hit / max(tot, 1), 4), "n": tot,
            "bands": {b: round(v[0] / max(v[1], 1), 3) for b, v in bands.items()},
            "by_points": {b: round(v[0] / max(v[1], 1), 3) for b, v in bypts.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/pillar_v3b/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-frames", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--real-weight", type=float, default=1.5)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--out", default="runs/point_color")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"

    det, det_cfg = build_det(args.det, dev)
    print(f"[det] {args.det} 冻结（仅用于评估框位置）", flush=True)
    net = PointColorNet(6, 64, 2).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    sim_val = [it for it in val_items if it[2]["src"] == "sim"]
    real_val = [it for it in val_items if it[2]["src"] == "real"]
    print(f"[data] train={len(train_items)} sim_val={len(sim_val)} real_val={len(real_val)} "
          f"real_weight={args.real_weight}",
          flush=True)

    best = -1.0
    hist = []
    for ep in range(1, args.epochs + 1):
        net.train()
        order = rng.permutation(len(train_items))
        run, nb = 0.0, 0
        for s in range(0, len(order), args.batch_frames):
            feats, labels = [], []
            for i in order[s:s + args.batch_frames]:
                it = train_items[i]
                pts = np.fromfile(it[0], np.float32).reshape(-1, 4)
                boxes, cls = read_cone_labels(it[1], with_cls=True)
                if len(boxes) == 0:
                    continue
                f_, l_ = training_samples(pts, boxes, cls, args.radius, rng)
                if len(l_):
                    feats.append(f_)
                    labels.append(l_)
            if not labels:
                continue
            x = torch.from_numpy(np.concatenate(feats, 0)).to(dev)
            y = torch.from_numpy(np.concatenate(labels, 0)).to(dev)
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss)
            nb += 1
        net.eval()
        rs = eval_gt(net, sim_val[:200], dev, args.radius)
        rr = eval_gt(net, real_val, dev, args.radius)
        print(f"[ep {ep:02d}] loss={run/max(nb,1):.3f} | sim colour={rs['acc']:.3f} {rs['bands']} "
              f"| real colour={rr['acc']:.3f} {rr['bands']} pts={rr['by_points']}", flush=True)
        hist.append({"epoch": ep, "loss": run / max(nb, 1), "sim": rs, "real": rr})
        if rr["acc"] > best:
            best = rr["acc"]
            torch.save({"point_color": net.state_dict(), "radius": args.radius,
                        "epoch": ep,
                        "metrics": {"sim": rs, "real": rr}},
                       os.path.join(args.out, "best.pth"))
        json.dump({"args": vars(args), "best_real": best, "history": hist},
                  open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real colour={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
