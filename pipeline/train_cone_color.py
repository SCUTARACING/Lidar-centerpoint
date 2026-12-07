#!/usr/bin/env python3
"""锥桶级颜色分类（条纹/桶身强度比 + 强度统计），REPORT §23.3.

为什么用它：实测在真实数据上，**锥桶级物理特征 + 逻辑回归/小 MLP** 比
「逐点 MLP」和「BEV 颜色头」都强（val 0.75 vs 0.63/0.64）——颜色是"条纹相对桶身
亮/暗"的**锥桶级**属性，先聚合再分类才对。

流程：一次性把每帧每个 GT 锥桶的特征提出来缓存（`--cache`），再在缓存上训小网络，
秒级完成；评估按距离带与点数分档。

用法:
  python3 pipeline/train_cone_color.py --sim-root dataset_fsds_at128_tall \
      --real-root dataset_kitti --epochs 60 --out runs/cone_color
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.point_color import ConeColorNet, cone_features
from pipeline.scn_centerpoint import read_cone_labels
from pipeline.train_scn import build_items


def collect(items, radius=0.2, band=(0.15, 0.35), body=(0.02, 0.12), verbose=False):
    X, Y, R, N = [], [], [], []
    for it in items:
        pts = np.fromfile(it[0], np.float32).reshape(-1, 4)
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        for k in range(len(boxes)):
            f = cone_features(pts, boxes[k], radius, band, body)
            if f is None:
                continue
            X.append(f)
            Y.append(int(cls[k]))
            R.append(float(np.hypot(boxes[k, 0], boxes[k, 1])))
            d = np.hypot(pts[:, 0] - boxes[k, 0], pts[:, 1] - boxes[k, 1])
            N.append(int(((d < radius) & (pts[:, 2] > -0.1) & (pts[:, 2] < 0.6)).sum()))
    return (np.array(X, np.float32), np.array(Y, np.int64),
            np.array(R, np.float32), np.array(N, np.int32))


def band_stats(pred, y, r, n):
    out = {}
    for b, m in (("0-10", r < 10), ("10-20", (r >= 10) & (r < 20)),
                 ("20-35", (r >= 20) & (r < 35)), ("35+", r >= 35)):
        if m.sum():
            out[b] = round(float((pred[m] == y[m]).mean()), 3)
    pts = {}
    for b, m in (("<5", n < 5), ("5-15", (n >= 5) & (n <= 15)), (">15", n > 15)):
        if m.sum():
            pts[b] = round(float((pred[m] == y[m]).mean()), 3)
    return out, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--out", default="runs/cone_color")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    sim_val = [it for it in val_items if it[2]["src"] == "sim"]
    real_val = [it for it in val_items if it[2]["src"] == "real"]
    print(f"[data] train={len(train_items)} sim_val={len(sim_val)} real_val={len(real_val)}",
          flush=True)

    cache = os.path.join(args.out, "features.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        X, Y = d["X"], d["Y"]
        Xv_s, Yv_s, Rv_s, Nv_s = d["Xs"], d["Ys"], d["Rs"], d["Ns"]
        Xv_r, Yv_r, Rv_r, Nv_r = d["Xr"], d["Yr"], d["Rr"], d["Nr"]
        print(f"[cache] {cache}", flush=True)
    else:
        X, Y, _, _ = collect(train_items, args.radius)
        Xv_s, Yv_s, Rv_s, Nv_s = collect(sim_val, args.radius)
        Xv_r, Yv_r, Rv_r, Nv_r = collect(real_val, args.radius)
        np.savez(cache, X=X, Y=Y, Xs=Xv_s, Ys=Yv_s, Rs=Rv_s, Ns=Nv_s,
                 Xr=Xv_r, Yr=Yv_r, Rr=Rv_r, Nr=Nv_r)
        print(f"[cache] saved {cache}", flush=True)
    print(f"[samples] train={len(Y)} sim_val={len(Yv_s)} real_val={len(Yv_r)}", flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = ConeColorNet(X.shape[1], 32, 2).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-3)
    Xt = torch.from_numpy((X - mu) / sd).to(dev)
    Yt = torch.from_numpy(Y).to(dev)
    best = -1.0
    for ep in range(1, args.epochs + 1):
        net.train()
        # 特征抖动：ratio/强度加噪，模拟标定差异
        noise = torch.randn_like(Xt) * 0.05
        logits = net(Xt + noise)
        loss = F.cross_entropy(logits, Yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if ep % 5 == 0 or ep == args.epochs:
            net.eval()
            with torch.no_grad():
                ps = net(torch.from_numpy((Xv_s - mu) / sd).to(dev)).argmax(1).cpu().numpy()
                pr = net(torch.from_numpy((Xv_r - mu) / sd).to(dev)).argmax(1).cpu().numpy()
            acc_s = float((ps == Yv_s).mean())
            acc_r = float((pr == Yv_r).mean())
            bs, ptd = band_stats(pr, Yv_r, Rv_r, Nv_r)
            print(f"[ep {ep:02d}] loss={float(loss):.3f} sim={acc_s:.3f} real={acc_r:.3f} "
                  f"{bs} pts={ptd}", flush=True)
            if acc_r > best:
                best = acc_r
                torch.save({"cone_color": net.state_dict(), "mu": mu, "sd": sd,
                            "radius": args.radius, "epoch": ep,
                            "metrics": {"sim": acc_s, "real": acc_r,
                                        "bands": bs, "by_points": ptd}},
                           os.path.join(args.out, "best.pth"))
    json.dump({"best_real": best, "args": vars(args)},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
