#!/usr/bin/env python3
"""颜色头 v2 训练（完全独立于 CenterPoint 检测分支；REPORT §22）.

特性:
  * 输入 = **完整点云**（11 个高度带 0.06–0.50 m 的强度比 + occupancy + 密度，共 23 通道）；
  * 结构 = 0.2 m 特征 → **stride-2 卷积** → 0.4 m 输出（不再 avg_pool，峰值不被稀释）；
  * 检测分支**冻结**、颜色头只读原始点云，梯度不回流检测；
  * 损失 = 全图 focal + **框中心 CE**（±0.2 m 抖动，直接对齐评估时"在框中心采样"的用法）；
  * 增广 = 条纹位置 ±0.04 m、逐带增益 0.7–1.4、gamma 0.8–1.25（+ 原有的点云几何/强度增广）；
  * 每轮打印颜色指标：整体、按距离带、按点数分档，训练中可直接看。

用法:
  python3 pipeline/train_color_head_v2.py --det runs/pillar_v3b/best.pth \
      --sim-root dataset_fsds_at128_tall --real-root dataset_kitti \
      --epochs 10 --out runs/pillar_v3b_color_v2
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.scn_centerpoint import CPConfig, focal_loss, read_cone_labels
from pipeline.train_pillar import PointDataset, collate_points
from pipeline.train_scn import build_items, frame_weight


def build_net(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck.get("arch") or "v1"
    Base = {"v1": PillarConfig, "v2": PillarV2Config, "v3": PillarV3Config}[arch]
    cfg = type("CfgC", (Base,), {"num_classes": int((ck.get("cfg") or {}).get("num_classes", 1)),
                                 "color_classes": 3})
    Net = {"v1": CenterPointPillar, "v2": CenterPointPillarV2,
           "v3": CenterPointPillarV3}[arch]
    net = Net(cfg) if arch != "v1" else Net(cfg, color_classes=2)
    own = net.state_dict()
    sd = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(sd, strict=False)
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.color_head.parameters():
        p.requires_grad_(True)
    net.to(device).eval()
    net.color_head.train()
    return net, cfg, arch, ck.get("epoch")


def sample_at(logits, x, y, res=0.4, cfg=CPConfig, window=1):
    """在 (x,y) 处采样 2 通道概率；logits (1,2,H,W)."""
    p = torch.sigmoid(logits)[0]
    H, W = p.shape[-2:]
    ix = int((float(x) - cfg.pc_range[0]) // res)
    iy = int((float(y) - cfg.pc_range[1]) // res)
    ix = min(max(ix, 0), W - 1)
    iy = min(max(iy, 0), H - 1)
    half = window // 2
    return p[:, max(iy - half, 0):iy + half + 1, max(ix - half, 0):ix + half + 1].mean((1, 2))


def colour_metrics(net, cfg, items, device, res=0.4):
    """GT 位置上的颜色指标：整体 / 距离带 / 点数分档."""
    tot = hit = unknown = 0
    by_band = {}
    by_pts = {"<5": [0, 0], "5-15": [0, 0], ">15": [0, 0]}
    with torch.no_grad():
        for it in items:
            pts_np = np.fromfile(it[0], np.float32).reshape(-1, 4)
            boxes, cls = read_cone_labels(it[1], with_cls=True)
            if len(boxes) == 0:
                continue
            pts = torch.from_numpy(pts_np).to(device)
            logits = net.color_head(pts, cfg)
            for k in range(len(boxes)):
                x, y = float(boxes[k, 0]), float(boxes[k, 1])
                pr = sample_at(logits, x, y, res, cfg, window=1)
                pred = int(torch.argmax(pr))
                if pred == 2:          # unknown：不判，不计入准确率
                    unknown += 1
                    continue
                ok = int(pred == int(cls[k]))
                r = float(np.hypot(x, y))
                band = ("0-10" if r < 10 else "10-20" if r < 20 else
                        "20-35" if r < 35 else "35+")
                b = by_band.setdefault(band, [0, 0])
                b[0] += ok
                b[1] += 1
                d = np.hypot(pts_np[:, 0] - x, pts_np[:, 1] - y)
                n = int(((d < 0.18) & (pts_np[:, 2] > -0.1) & (pts_np[:, 2] < 0.6)).sum())
                kk = "<5" if n < 5 else ("5-15" if n <= 15 else ">15")
                by_pts[kk][0] += ok
                by_pts[kk][1] += 1
                hit += ok
                tot += 1
    return {"acc": round(hit / max(tot, 1), 4), "n": tot, "unknown": unknown,
            "bands": {b: round(v[0] / max(v[1], 1), 3) for b, v in by_band.items() if v[1]},
            "by_points": {b: round(v[0] / max(v[1], 1), 3) for b, v in by_pts.items() if v[1]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/pillar_v3b/best.pth")
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--real-weight", type=float, default=4.8)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--jitter", type=float, default=0.2)
    ap.add_argument("--band-shift", type=float, default=0.04)
    ap.add_argument("--out", default="runs/pillar_v3b_color_v3")
    ap.add_argument("--min-points", type=int, default=5,
                    help="少于此点数的锥桶标为 unknown（第 3 类）")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"

    net, cfg, arch, det_ep = build_net(args.det, dev)
    print(f"[det] {args.det} arch={arch} epoch={det_ep} (冻结)  "
          f"颜色头参数 {sum(p.numel() for p in net.color_head.parameters())/1e3:.0f} k", flush=True)

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    sim_val = [it for it in val_items if it[2]["src"] == "sim"]
    real_val = [it for it in val_items if it[2]["src"] == "real"]
    data_cfg = type("CfgD", (cfg,), {"num_classes": 2})
    ds = PointDataset(train_items, train=True, cfg=data_cfg)
    w = [frame_weight(it, args.real_weight) for it in train_items]
    sampler = WeightedRandomSampler(w, num_samples=len(train_items), replacement=True)
    dl = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    collate_fn=collate_points, drop_last=True)
    n_real = sum(1 for it in train_items if it[2]["src"] == "real")
    print(f"[data] train={len(train_items)} (real={n_real}, 权重 {args.real_weight}) "
          f"sim_val={len(sim_val)} real_val={len(real_val)}", flush=True)

    opt = torch.optim.Adam(net.color_head.parameters(), lr=args.lr, weight_decay=0.01)
    total = max(len(dl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.2)
    best = -1.0
    hist = []
    for ep in range(1, args.epochs + 1):
        net.color_head.train()
        run_f = run_ce = 0.0
        nb = 0
        for pts_list, tgts, boxes, clses, _m in dl:
            loss = 0.0
            loss_ce = 0.0
            for pts, tgt, bx, cls in zip(pts_list, tgts, boxes, clses):
                pts_np = pts.numpy()
                pts = pts.to(dev)
                shift = float(torch.empty(1).uniform_(-args.band_shift, args.band_shift))
                gain = float(torch.empty(1).uniform_(0.7, 1.4))
                gamma = float(torch.empty(1).uniform_(0.8, 1.25))
                logits = net.color_head(pts, cfg, band_shift=shift, band_gain=gain,
                                        gamma=gamma)
                # 3 类目标：蓝/黄/unknown（少点锥桶），unknown 让模型学会"拒判"
                gt3 = torch.zeros(1, 3, 100, 190, device=dev)
                if len(bx):
                    for k in range(len(bx)):
                        cc = int(cls[k])
                        cnt_k = int(((np.hypot(pts_np[:, 0] - float(bx[k, 0]),
                                               pts_np[:, 1] - float(bx[k, 1])) < 0.2) &
                                     (pts_np[:, 2] > -0.1) & (pts_np[:, 2] < 0.6)).sum())
                        ch = cc if cnt_k >= args.min_points else 2
                        ix = int((float(bx[k, 0]) - cfg.pc_range[0]) // 0.4)
                        iy = int((float(bx[k, 1]) - cfg.pc_range[1]) // 0.4)
                        if 0 <= ix < 190 and 0 <= iy < 100:
                            for dy in range(-2, 3):
                                for dx in range(-2, 3):
                                    yy, xx = iy + dy, ix + dx
                                    if 0 <= yy < 100 and 0 <= xx < 190:
                                        gt3[0, ch, yy, xx] = max(
                                            float(gt3[0, ch, yy, xx]),
                                            float(np.exp(-(dx * dx + dy * dy) / 2.0)))
                loss = loss + focal_loss(logits, gt3)
                # 框中心 CE（带抖动）
                if len(bx):
                    j = (torch.rand(len(bx), 2, device=dev) * 2 - 1) * args.jitter
                    logit_centres = []
                    for k in range(len(bx)):
                        xi = float(bx[k, 0]) + float(j[k, 0])
                        yi = float(bx[k, 1]) + float(j[k, 1])
                        ix = int((xi - cfg.pc_range[0]) // 0.4)
                        iy = int((yi - cfg.pc_range[1]) // 0.4)
                        ix = min(max(ix, 0), 189)
                        iy = min(max(iy, 0), 99)
                        logit_centres.append(logits[0, :, iy, ix])
                    lc = torch.stack(logit_centres)
                    loss_ce = loss_ce + F.cross_entropy(lc, cls.to(dev).long()) / len(bx)
            nb += 1
            loss = loss / len(pts_list) + args.ce_weight * loss_ce / len(pts_list)
            run_f_frame = float(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_f += float(loss)
        net.color_head.eval()
        rs = colour_metrics(net, cfg, sim_val, dev)
        rr = colour_metrics(net, cfg, real_val, dev)
        print(f"[ep {ep:02d}] loss={run_f/max(nb,1):.3f} | sim colour={rs['acc']:.3f} "
              f"{rs['bands']} | real colour={rr['acc']:.3f} {rr['bands']} "
              f"pts={rr['by_points']}", flush=True)
        hist.append({"epoch": ep, "loss": run_f / max(nb, 1), "sim": rs, "real": rr})
        if rr["acc"] > best:
            best = rr["acc"]
            torch.save({"model": net.state_dict(), "cfg": vars(cfg) if False else {
                "voxel_size": cfg.voxel_size, "pc_range": cfg.pc_range,
                "out_size_factor": cfg.out_size_factor, "num_classes": cfg.num_classes,
                "color_classes": 2, "pillar_res": getattr(cfg, "pillar_res", 0.4),
                "score_threshold": cfg.score_threshold,
                "nms_iou_threshold": cfg.nms_iou_threshold,
                "nms_post_max_size": cfg.nms_post_max_size}, "epoch": ep,
                "arch": arch, "backbone": "pillar", "color_v": 2,
                "metrics": {"sim": rs, "real": rr}},
                os.path.join(args.out, "best.pth"))
        json.dump({"det": args.det, "arch": arch, "best_real": best, "history": hist,
                   "args": vars(args)},
                  open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real colour={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
