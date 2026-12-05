#!/usr/bin/env python3
"""训练颜色头（冻结检测器），并验证检测指标不变 + 颜色准确率 (REPORT §15).

用法:
  python3 pipeline/train_color_head.py --det runs/scn_v2/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --epochs 8 --out runs/color_head
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.color_head import (ColorHead, DetectorWithColor, DetectorWithIntensityColor,
                                 IntensityColorHead, decode_det_with_color)
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import CPConfig, CenterPointSCN, focal_loss
from pipeline.train_scn import (BANDS, ConeDataset, build_items, collate, frame_weight,
                                match_frame, range_band)


def evaluate(model, loader, cfg, device):
    model.eval()
    det = {b: {"tp": 0, "fp": 0, "fn": 0} for b in [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]}
    col = {"hit": 0, "miss": 0}
    with torch.no_grad():
        for feats, coords, tgts, boxes, clses, metas in loader:
            out_det, out_col = model(feats.to(device), coords.to(device), len(boxes))
            preds = decode_det_with_color(out_det, out_col, cfg)
            for p, gt, gcls in zip(preds, boxes, clses):
                tp, fn, fp, hit, miss = match_frame(p, gt.numpy(), gt_cls=gcls.numpy())
                for b in tp:
                    det[b]["tp"] += 1
                for b in fn:
                    det[b]["fn"] += 1
                for b in fp:
                    det[b]["fp"] += 1
                col["hit"] += hit
                col["miss"] += miss
    rows = {}
    for b, s in det.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        rows[b] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                   "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    tp = sum(s["tp"] for s in det.values())
    fp = sum(s["fp"] for s in det.values())
    fn = sum(s["fn"] for s in det.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    rows["all"] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                   "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4),
                   "color_acc": round(col["hit"] / max(col["hit"] + col["miss"], 1), 4),
                   "color_n": col["hit"] + col["miss"]}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/scn_v2/best.pth")
    ap.add_argument("--feature", choices=("rpn", "intensity"), default="intensity",
                    help="颜色头读什么: rpn=检测器 RPN 特征; intensity=强度 BEV (推荐, 与检测器解耦)")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--real-weight", type=float, default=4.8)
    ap.add_argument("--out", default="runs/color_head")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = f"cuda:{resolve_device(args.device)}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    Cfg2 = type("Cfg2", (CPConfig,), {"num_classes": 2})
    det_ck = torch.load(args.det, map_location="cpu", weights_only=False)
    det_cfg = CPConfig if int((det_ck.get("cfg") or {}).get("num_classes", 1)) == 1 else \
        type("CfgDet", (CPConfig,), {"num_classes": int(det_ck["cfg"]["num_classes"])})
    det = CenterPointSCN(det_cfg).to(device)
    det.load_state_dict(det_ck["model"])
    print(f"[det] {args.det} epoch={det_ck.get('epoch')} (frozen)")
    if args.feature == "intensity":
        head = IntensityColorHead(4, 32, 2).to(device)
        model = DetectorWithIntensityColor(det, head).to(device)
    else:
        head = ColorHead(128, 64, 2).to(device)
        model = DetectorWithColor(det, head).to(device)

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    real_v = [it for it in val_items if it[2]["src"] == "real"]
    sim_v = [it for it in val_items if it[2]["src"] == "sim"]
    if args.limit_val:
        real_v, sim_v = real_v[: args.limit_val], sim_v[: args.limit_val]
    print(f"[data] train={len(train_items)} val_sim={len(sim_v)} val_real={len(real_v)}")
    tr = ConeDataset(train_items, train=True, cfg=Cfg2)
    vl = ConeDataset(val_items, train=False, cfg=Cfg2)
    weights = [frame_weight(it, args.real_weight) for it in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    tl = DataLoader(tr, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    vl_sim = DataLoader(ConeDataset(sim_v, train=False, cfg=Cfg2), batch_size=args.batch,
                        num_workers=args.workers, collate_fn=collate)
    vl_real = DataLoader(ConeDataset(real_v, train=False, cfg=Cfg2), batch_size=args.batch,
                         num_workers=args.workers, collate_fn=collate)

    # 先确认冻结检测器的检测指标（应当与 §14 的表一致：真实 map F1 0.892 @0.40）
    base = evaluate(model, vl_real, det_cfg, device)
    print(f"[baseline] real det F1={base['all']['f1']:.4f} P={base['all']['precision']:.4f} "
          f"R={base['all']['recall']:.4f} color={base['all']['color_acc']:.3f} "
          f"(head untrained, 颜色应接近随机)")

    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=0.0)
    total = max(len(tl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.2)
    best = -1.0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        n = 0
        for feats, coords, tgts, boxes, clses, metas in tl:
            f_ = feats.to(device, non_blocking=True)
            c_ = coords.to(device, non_blocking=True)
            if args.feature == "intensity":
                out_col = model.color_only(f_, c_, len(boxes))
            else:
                out_det, out_col = model(f_, c_, len(boxes))
            loss = 0.0
            for i in range(len(boxes)):
                gt = torch.from_numpy(tgts[i]["hm"]).to(device).unsqueeze(0)
                loss = loss + focal_loss(out_col[i:i + 1], gt)
            loss = loss / len(boxes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            n += 1
        dt = time.time() - t0
        rs = evaluate(model, vl_sim, det_cfg, device)
        rr = evaluate(model, vl_real, det_cfg, device)
        msg = (f"[ep {ep:02d}] loss={run/max(n,1):.4f} ({dt:.0f}s) | "
               f"sim color={rs['all']['color_acc']:.3f} detF1={rs['all']['f1']:.3f} | "
               f"real color={rr['all']['color_acc']:.3f} detF1={rr['all']['f1']:.3f}")
        hist.append({"epoch": ep, "loss": run / max(n, 1), "sim": rs, "real": rr})
        print(msg, flush=True)
        if rr["all"]["color_acc"] > best:
            best = rr["all"]["color_acc"]
            torch.save({"color_head": head.state_dict(), "epoch": ep, "det": args.det,
                        "feature": args.feature, "metrics": {"sim": rs, "real": rr}},
                       os.path.join(args.out, "best.pth"))
        torch.save({"color_head": head.state_dict(), "epoch": ep, "det": args.det,
                    "feature": args.feature}, os.path.join(args.out, f"ep{ep}.pth"))
    json.dump({"det": args.det, "feature": args.feature, "epochs": args.epochs, "best_real_color": best,
               "history": hist,
               "note": "颜色头训练时检测器完全冻结；detF1 应等于冻结检测器本身"},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real color acc={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
