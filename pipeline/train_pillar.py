#!/usr/bin/env python3
"""训练 pillar 版 CenterPoint（纯 torch，可在 RTX 50 系 sm_120 上跑；REPORT §19）.

与 `train_scn.py` 的唯一区别在数据/前向：
  * SCN:   voxelize -> (feats, coords) -> spconv 主干
  * pillar: 原始点列表 -> 柱状 BEV -> 2D 卷积主干
损失、目标、解码、后处理、评估口径、保存格式全部一致，所以 `sweep_score.py` /
`eval_color.py` 只要把建网换成 `CenterPointPillar` 就能复用。

用法:
  python3 pipeline/train_pillar.py --sim-root dataset_fsds_at128 --real-root dataset_kitti_1cls \
      --epochs 24 --batch 8 --out runs/pillar_at128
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
from pipeline.gpu import resolve_device
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.scn_centerpoint import (CPConfig, decode, focal_loss, postprocess, read_cone_labels)
from pipeline.train_scn import (BANDS, ConeDataset, build_items, frame_weight, match_frame,
                                range_band)


class PointDataset(ConeDataset):
    """返回原始点云而不是体素."""

    def __getitem__(self, i):
        bin_path, lab_path, meta = self.items[i]
        pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        if self.num_classes > 1:
            boxes, cls = read_cone_labels(lab_path, with_cls=True)
        else:
            boxes, cls = read_cone_labels(lab_path), np.zeros(0, np.int64)
        if self.train:
            if self.dr > 0 and meta.get("src") == "sim":
                from pipeline.sim_dr import apply_sim_dr
                pts, boxes = apply_sim_dr(pts, boxes, strength=self.dr)
            pts, boxes = self._augment(pts.copy(), boxes.copy())
        if len(boxes):
            keep = np.asarray([self._in_roi(b) for b in boxes], bool)
            boxes = boxes[keep]
            if len(cls):
                cls = cls[keep]
        from pipeline.scn_centerpoint import build_targets
        vx = self.cfg.voxel_size[0] * self.cfg.out_size_factor
        vy = self.cfg.voxel_size[1] * self.cfg.out_size_factor
        H = int(round((self.cfg.pc_range[4] - self.cfg.pc_range[1]) / vy))
        W = int(round((self.cfg.pc_range[3] - self.cfg.pc_range[0]) / vx))
        tgt = build_targets(boxes, self.cfg, H=H, W=W, cls=cls if len(cls) else None)
        return (torch.from_numpy(pts), tgt, torch.from_numpy(boxes),
                torch.from_numpy(cls.astype(np.int64)), meta)

    def _in_roi(self, b):
        c = self.cfg.pc_range
        return (c[0] <= b[0] <= c[3]) and (c[1] <= b[1] <= c[4]) and (c[2] <= b[2] <= c[5])


def collate_points(batch):
    pts, tgts, boxes, clses, metas = zip(*batch)
    return list(pts), list(tgts), list(boxes), list(clses), list(metas)


def compute_loss(out, tgt):
    dev = out["hm"].device
    hm = focal_loss(out["hm"], torch.from_numpy(tgt["hm"]).unsqueeze(0).to(dev))
    m = torch.from_numpy(tgt["mask"]).to(dev).bool().squeeze(0)      # (H,W)
    if m.any():
        def l1(pred, key, ch):
            t = torch.from_numpy(tgt[key]).to(dev)                   # (ch,H,W)
            return torch.nn.functional.l1_loss(
                pred[0].permute(1, 2, 0)[m], t.permute(1, 2, 0)[m])
        reg = l1(out["reg"], "reg", 2)
        hh = l1(out["height"], "height", 1)
        dd = l1(out["dim"], "dim", 3)
        rr = l1(out["rot"], "rot", 2)
    else:
        reg = hh = dd = rr = out["hm"].sum() * 0.0
    return hm + reg + hh + dd + rr, {"hm": float(hm), "reg": float(reg)}


@torch.no_grad()
def evaluate(net, loader, device, cfg=CPConfig):
    net.eval()
    stats = {src: {f"{lo}-{hi}": {"tp": 0, "fp": 0, "fn": 0} for lo, hi in BANDS}
             for src in ("sim", "real")}
    for src in stats:
        stats[src][">75"] = {"tp": 0, "fp": 0, "fn": 0}
    color = {src: {"hit": 0, "miss": 0} for src in stats}
    all_pred, all_gt = [], []
    for pts, _t, boxes, clses, metas in loader:
        pts = [p.to(device) for p in pts]
        out = net(pts, len(pts))
        preds = [postprocess(p, cfg) for p in decode(out, cfg)]
        # v3: 用颜色头给每个框判色（覆盖 decode 出来的占位类别）
        if "color_hm" in out:
            for i, p in enumerate(preds):
                if len(p) == 0:
                    continue
                probs = torch.sigmoid(out["color_hm"][i:i + 1])[0].cpu().numpy()
                Hh, Ww = probs.shape[-2:]
                labels = []
                for b in p:
                    ix = int(np.floor((b[0] - cfg.pc_range[0]) / 0.4))
                    iy = int(np.floor((b[1] - cfg.pc_range[1]) / 0.4))
                    ix = min(max(ix, 0), Ww - 1)
                    iy = min(max(iy, 0), Hh - 1)
                    win = probs[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].mean(axis=(1, 2))
                    labels.append(int(np.argmax(win)))
                p[:, 7] = np.asarray(labels)
        for p, gt, gcls, meta in zip(preds, boxes, clses, metas):
            gt = gt.numpy()
            tp, fn, fp, chit, cmiss = match_frame(
                p, gt, gt_cls=gcls.numpy() if int(cfg.num_classes) > 1 else None)
            st = stats[meta.get("src", "sim")]
            for b in tp:
                st[b]["tp"] += 1
            for b in fn:
                st[b]["fn"] += 1
            for b in fp:
                st[b]["fp"] += 1
            color[meta.get("src", "sim")]["hit"] += chit
            color[meta.get("src", "sim")]["miss"] += cmiss
            all_pred.append((meta["name"], p))
            all_gt.append((meta["name"], gt))
    res = {}
    for src, sd in stats.items():
        out = {}
        for b, s in sd.items():
            tp, fp, fn = s["tp"], s["fp"], s["fn"]
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            out[b] = {"tp": tp, "fp": fp, "fn": fn,
                      "precision": round(prec, 4), "recall": round(rec, 4),
                      "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4)}
        t_tp = sum(s["tp"] for s in sd.values())
        t_fp = sum(s["fp"] for s in sd.values())
        t_fn = sum(s["fn"] for s in sd.values())
        P = t_tp / max(t_tp + t_fp, 1)
        R = t_tp / max(t_tp + t_fn, 1)
        out["all"] = {"tp": t_tp, "fp": t_fp, "fn": t_fn, "precision": round(P, 4),
                      "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
        ch, cm = color[src]["hit"], color[src]["miss"]
        out["color_acc"] = round(ch / max(ch + cm, 1), 4)
        out["color_n"] = ch + cm
        res[src] = out
    net.train()
    return res, all_pred, all_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/pillar_at128")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sim-root", default="dataset_fsds_at128")
    ap.add_argument("--real-root", default="dataset_kitti_1cls")
    ap.add_argument("--num-classes", type=int, default=1, choices=(1, 2))
    ap.add_argument("--arch", choices=("v1", "v2", "v3"), default="v1",
                    help="v1=0.4m 均值池化; v2=0.2m + mean/max; v3=高度/ BEV 双分支 + 门控融合 + ResNet/FPN + 颜色头")
    ap.add_argument("--dr", type=float, default=0.0)
    ap.add_argument("--real-weight", type=float, default=1.5)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--init", default="", help="从已有 pillar checkpoint 续训")
    ap.add_argument("--color-only", action="store_true",
                    help="冻结主干/检测头，只训颜色头（给 v1/v2 权重补颜色能力）")
    ap.add_argument("--color-classes", type=int, default=0,
                    help="0=无颜色头；2=输出 2 通道颜色热图（与 V3 同格式）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.arch == "v3":
        # 检测 1 类 + 颜色 2 类：数据侧用 2 类目标（同时给出颜色标签）
        Cfg = PillarV3Config
        CfgData = type("CfgD3", (PillarV3Config,), {"num_classes": 2})
    else:
        Base = PillarConfig if args.arch == "v1" else PillarV2Config
        Cfg = Base if args.num_classes == 1 else type("CfgP2", (Base,), {"num_classes": 2})
        # 颜色训练需要 2 类标签；检测仍按 Cfg（1 类）解码
        CfgData = (type("CfgD2", (Base,), {"num_classes": 2})
                   if (args.color_only or args.color_classes) else Cfg)
    idx = resolve_device(args.device, require_spconv=False)
    args.device = f"cuda:{idx}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    if args.limit_val:
        val_items = val_items[: args.limit_val]
    print(f"[data] train={len(train_items)} val={len(val_items)}", flush=True)
    tr = PointDataset(train_items, train=True, cfg=CfgData, dr=args.dr)
    va = PointDataset(val_items, train=False, cfg=CfgData)
    weights = [frame_weight(it, args.real_weight) for it in train_items]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    tl = DataLoader(tr, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    collate_fn=collate_points, drop_last=True)
    vl = DataLoader(va, batch_size=args.batch, num_workers=args.workers,
                    collate_fn=collate_points)

    if args.arch == "v1":
        net = CenterPointPillar(Cfg, color_classes=args.color_classes).to(args.device)
    else:
        NetCls = CenterPointPillarV2 if args.arch == "v2" else CenterPointPillarV3
        net = NetCls(Cfg).to(args.device)
    if args.color_only:
        for p in net.parameters():
            p.requires_grad_(False)
        if hasattr(net, "color_head"):
            for p in net.color_head.parameters():
                p.requires_grad_(True)
        print("[color-only] 只训练颜色头，主干/检测头冻结", flush=True)
    if args.init:
        _ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = _ck["model"]
        own = net.state_dict()
        # 只加载形状一致的权重（换颜色头/换 arch 时自动跳过不匹配的层）
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        net.load_state_dict(sd, strict=False)
        print(f"[init] loaded {args.init} (epoch {_ck.get('epoch')})", flush=True)
    print(f"[model] pillar, params {sum(p.numel() for p in net.parameters())/1e6:.2f} M", flush=True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=0.01)
    total = max(len(tl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.25)
    best_f1, best_ep, hist, eval_hist = -1.0, -1, [], []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0, run, n = time.time(), 0.0, 0
        for pts, tgts, _b, _c, _m in tl:
            pts = [p.to(args.device, non_blocking=True) for p in pts]
            out = net(pts, len(pts))
            losses = []
            for i in range(len(pts)):
                oi = {k: v[i:i + 1] for k, v in out.items() if k != "color_hm"}
                tgt = tgts[i]
                if args.color_only:
                    col_gt = torch.from_numpy(tgt["hm"]).unsqueeze(0).to(args.device)
                    losses.append(focal_loss(out["color_hm"][i:i + 1], col_gt))
                    continue
                if args.arch == "v3":
                    det_tgt = dict(tgt)
                    det_tgt["hm"] = tgt["hm"].max(0, keepdims=True)
                    l, _ = compute_loss(oi, det_tgt)
                    col_gt = torch.from_numpy(tgt["hm"]).unsqueeze(0).to(args.device)
                    l = l + 0.5 * focal_loss(out["color_hm"][i:i + 1], col_gt)
                else:
                    l, _ = compute_loss(oi, tgt)
                losses.append(l)
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            sched.step()
            run += float(loss)
            n += 1
        dt = time.time() - t0
        msg = f"[ep {ep:02d}] loss={run/max(n,1):.3f} ({dt:.0f}s)"
        hist.append({"epoch": ep, "loss": run / max(n, 1), "sec": round(dt, 1)})
        if len(va) and (ep % args.eval_every == 0 or ep == args.epochs):
            res, _p, _g = evaluate(net, vl, args.device, Cfg)
            msg += (f" | sim F1={res['sim']['all']['f1']:.3f} "
                    f"| 20-35={res['sim']['20-35']['f1']:.3f} "
                    f"35-50={res['sim']['35-50']['f1']:.3f} 50-75={res['sim']['50-75']['f1']:.3f}"
                    f" || real F1={res['real']['all']['f1']:.3f}")
            if args.num_classes > 1:
                msg += (f" | color sim={res['sim']['color_acc']:.3f}"
                        f" real={res['real']['color_acc']:.3f} (n={res['real']['color_n']})")
            score = 0.5 * (res["sim"]["all"]["f1"] + res["real"]["all"]["f1"])
            cfg_dump = {k: getattr(Cfg, k) for k in
                        ("voxel_size", "pc_range", "out_size_factor", "num_classes",
                         "feature_num", "score_threshold", "nms_iou_threshold",
                         "nms_post_max_size", "pillar_res", "z_bins",
                         "color_classes")}
            ck = {"model": net.state_dict(), "cfg": cfg_dump, "epoch": ep,
                  "metrics": res, "args": vars(args), "backbone": "pillar",
                  "arch": args.arch}
            if args.save_every:
                torch.save(ck, os.path.join(args.out, f"ep{ep}.pth"))
            if score > best_f1:
                best_f1, best_ep = score, ep
                torch.save(ck, os.path.join(args.out, "best.pth"))
            json.dump(res, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
            eval_hist.append({"epoch": ep, "sim": res["sim"], "real": res["real"]})
        print(msg, flush=True)
    json.dump({"best_f1": best_f1, "best_epoch": best_ep, "history": hist,
               "eval_history": eval_hist, "args": vars(args),
               "train": len(train_items), "val": len(val_items)},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best F1={best_f1:.3f} @ ep {best_ep}")


if __name__ == "__main__":
    main()
