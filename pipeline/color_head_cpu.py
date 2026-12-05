#!/usr/bin/env python3
"""CPU 版：强度 BEV 颜色头（与检测器解耦），在 GT 锥桶位置上评估颜色准确率 (REPORT §15).

为什么有 CPU 版：RTX 2000 Ada（eGPU）在 2026-12-03/04 两次进入 GSP 全芯片复位，
`nvidia-smi` 找不到设备；检测器（spconv）只能跑 GPU，但**颜色头本身很小**
（4→32→2 卷积，约 2 万参数），训练与"给定 GT 位置时的颜色判定"都能在 CPU 上跑完。

这里评估的是**颜色头的本体精度**（位置已知，只看颜色对不对），
端到端（检测框 + 颜色）需要 GPU 恢复后再用 `eval_color_head.py` 跑。

用法:
  python3 pipeline/color_head_cpu.py --sim-root dataset_fsds_at128_tall \
      --real-root dataset_kitti --epochs 6 --out runs/color_head_cpu
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.color_head import IntensityColorHead, intensity_bev
from pipeline.scn_centerpoint import CPConfig, focal_loss
from pipeline.train_scn import BANDS, ConeDataset, build_items, frame_weight, range_band


def collate_cpu(batch):
    feats, coords, tgts, boxes, clses, metas = zip(*batch)
    f = torch.cat([x for x in feats], 0)
    cs = []
    for b, c in enumerate(coords):
        if len(c) == 0:
            continue
        cs.append(torch.cat([torch.full((len(c), 1), b, dtype=torch.int32), c], 1))
    c = torch.cat(cs, 0) if cs else torch.zeros((0, 4), dtype=torch.int32)
    return f, c, list(tgts), list(boxes), list(clses), list(metas)


def color_at_boxes(head, feats, coords, boxes, cfg=CPConfig, band=(0.19, 0.30), device="cpu"):
    """给定 GT 框，返回每个框预测的颜色（在框中心 BEV 格子 3×3 上取均值再 argmax）."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    if coords.dim() == 2 and coords.shape[1] == 3:
        coords = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords.int()], 1)
    with torch.no_grad():
        logits = head(feats.to(device), coords.to(device), 1, cfg)   # (1,2,H,W)
    p = torch.sigmoid(logits)[0].cpu().numpy()
    H, W = p.shape[-2:]
    vx = cfg.voxel_size[0] * cfg.out_size_factor
    vy = cfg.voxel_size[1] * cfg.out_size_factor
    out = []
    for b in boxes.numpy():
        ix = int(np.floor((b[0] - cfg.pc_range[0]) / vx))
        iy = int(np.floor((b[1] - cfg.pc_range[1]) / vy))
        ix = min(max(ix, 0), W - 1)
        iy = min(max(iy, 0), H - 1)
        win = p[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].mean(axis=(1, 2))
        out.append(int(np.argmax(win)))
    return np.asarray(out, np.int64)


def evaluate(head, items, cfg, per_band=True, device="cpu"):
    ds = ConeDataset(items, train=False, cfg=cfg)
    bands = [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]
    hit = {b: 0 for b in bands}
    tot = {b: 0 for b in bands}
    all_hit = all_tot = 0
    for i in range(len(ds)):
        feats, coords, _t, boxes, clses, meta = ds[i]
        if len(boxes) == 0:
            continue
        pred = color_at_boxes(head, feats, coords, boxes, cfg, device=device)
        gt = clses.numpy()
        r = np.linalg.norm(boxes.numpy()[:, :2], axis=1)
        for k in range(len(gt)):
            b = range_band(float(r[k]))
            tot[b] += 1
            hit[b] += int(pred[k] == gt[k])
            all_tot += 1
            all_hit += int(pred[k] == gt[k])
    res = {"all": {"acc": round(all_hit / max(all_tot, 1), 4), "n": all_tot}}
    if per_band:
        for b in bands:
            if tot[b]:
                res[b] = {"acc": round(hit[b] / tot[b], 4), "n": tot[b]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--band-z0", type=float, default=0.19)
    ap.add_argument("--band-z1", type=float, default=0.30)
    ap.add_argument("--real-weight", type=float, default=4.8)
    ap.add_argument("--out", default="runs/color_head_cpu")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda（cuda 需要 torch>=2.7 支持 sm_120）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    Cfg2 = type("Cfg2", (CPConfig,), {"num_classes": 2})
    dev = args.device if args.device == "cpu" else "cuda:0"
    head = IntensityColorHead(4, 32, 2, band=(args.band_z0, args.band_z1)).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    total = max(len(build_items(real_root=args.real_root, sim_root=args.sim_root)[0])
                // args.batch * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.2)
    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    print(f"[data] train={len(train_items)} val={len(val_items)} device={dev}")
    rng = np.random.default_rng(args.seed)
    weights = np.asarray([frame_weight(it, args.real_weight) for it in train_items], float)
    weights /= weights.sum()
    ds = ConeDataset(train_items, train=True, cfg=Cfg2)
    idx = np.arange(len(ds))
    best = -1.0
    hist = []
    for ep in range(1, args.epochs + 1):
        head.train()
        order = rng.choice(idx, size=min(len(idx), len(idx)), replace=True, p=weights)
        t0, run, n = time.time(), 0.0, 0
        for s in range(0, len(order) - args.batch + 1, args.batch):
            batch = [ds[j] for j in order[s:s + args.batch]]
            feats, coords, tgts, boxes, clses, metas = collate_cpu(batch)
            logits = head(feats.to(dev), coords.to(dev), len(boxes), Cfg2)
            loss = 0.0
            for i in range(len(boxes)):
                gt = torch.from_numpy(tgts[i]["hm"]).to(dev).unsqueeze(0)
                loss = loss + focal_loss(logits[i:i + 1], gt)
            loss = loss / len(boxes)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if total > 0:
                sched.step()
            run += float(loss)
            n += 1
        head.eval()
        sim_v = [it for it in val_items if it[2]["src"] == "sim"]
        real_v = [it for it in val_items if it[2]["src"] == "real"]
        rs = evaluate(head, sim_v, Cfg2, device=dev)
        rr = evaluate(head, real_v, Cfg2, device=dev)
        print(f"[ep {ep:02d}] loss={run/max(n,1):.4f} ({time.time()-t0:.0f}s) | "
              f"sim color={rs['all']['acc']:.3f} (n={rs['all']['n']}) | "
              f"real color={rr['all']['acc']:.3f} (n={rr['all']['n']})", flush=True)
        hist.append({"epoch": ep, "loss": run / max(n, 1), "sim": rs, "real": rr})
        print(f"    bands real: " + " ".join(f"{b}:{rr[b]['acc']:.2f}(n={rr[b]['n']})" for b in rr if b not in ('all',)), flush=True)
        if rr["all"]["acc"] > best:
            best = rr["all"]["acc"]
            torch.save({"color_head": head.state_dict(), "epoch": ep,
                        "band": [args.band_z0, args.band_z1], "metrics": {"sim": rs, "real": rr}},
                       os.path.join(args.out, "best.pth"))
    json.dump({"epochs": args.epochs, "band": [args.band_z0, args.band_z1],
               "best_real_color": best, "history": hist,
               "note": "CPU 训练/评估；颜色准确率在 GT 位置上统计（位置已知，只看颜色）"},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real color={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
