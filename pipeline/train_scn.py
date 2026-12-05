#!/usr/bin/env python3
"""训练/评估 复刻 lidar 仓库契约的 CenterPoint (VoxelNet+SCN, 单类, 无速度头).

数据:
  * dataset_kitti_1cls[_v2]  真实数据刚体传播扩充 (630 帧, 63 个视角)
      v1 = 框内 >=3 点可见性 (11 817 框); v2 = >=1 点 (15 961 框, 20-35 m 多 555%)
  * dataset_fsds_at128  FSDS + AT128 多赛道仿真 (逐帧 exact 标签, 含 35-75m 远锥桶)

划分:
  * 仿真按**赛道**划分, 验证赛道 (7/8/9 及其变体) 完全不参与训练 -> 无视角/地图泄漏
  * 真实数据沿用 build_expanded_dataset 的按关键帧分组划分

用法:
  python3 pipeline/train_scn.py --epochs 24 --batch 6 --out runs/scn_at128
  # 下一阶段: v2 标签 + 仿真域随机化
  python3 pipeline/train_scn.py --real-root dataset_kitti_1cls_v2 --dr \
      --epochs 24 --batch 8 --eval-every 2 --out runs/scn_v1_dr
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# DataLoader worker 共享内存: 用文件系统后端, 避免 tmpfs/共享内存不足时的 SIGBUS
mp.set_sharing_strategy("file_system")
from pipeline.gpu import resolve_device
from pipeline.scn_centerpoint import (CPConfig, CenterPointSCN, build_targets, compute_loss,
                                      decode, postprocess, read_cone_labels, voxelize)
from pipeline.sim_dr import apply_sim_dr

VAL_TRACKS = {"track7", "track8", "track9"}
BANDS = [(0, 10), (10, 20), (20, 35), (35, 50), (50, 75)]


def box_in_roi(b, cfg=CPConfig):
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    return (x0 < b[0] < x1) and (y0 < b[1] < y1) and (z0 < b[2] < z1)


class ConeDataset(Dataset):
    def __init__(self, items, train=True, cfg=CPConfig, dr=0.0):
        self.items = items
        self.train = train
        self.cfg = cfg
        self.dr = dr          # >0: 对仿真帧做域随机化 (幅度), 真实帧不动
        self.num_classes = int(getattr(cfg, "num_classes", 1))

    def __len__(self):
        return len(self.items)

    def _augment(self, pts, boxes):
        rng = np.random
        if rng.rand() < 0.5:                      # 左右翻转
            pts[:, 1] = -pts[:, 1]
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]
        if rng.rand() < 0.8:                      # 全局旋转
            th = rng.uniform(-math.pi / 4, math.pi / 4)
            c, s = math.cos(th), math.sin(th)
            R = np.array([[c, -s], [s, c]], np.float32)
            pts[:, :2] = pts[:, :2] @ R.T
            boxes[:, :2] = boxes[:, :2] @ R.T
            boxes[:, 6] += th
        if rng.rand() < 0.5:                      # 尺度
            sc = rng.uniform(0.95, 1.05)
            pts[:, :3] *= sc
            boxes[:, :3] *= sc
            boxes[:, 3:6] *= sc
        if rng.rand() < 0.5:                      # 平移
            t = rng.uniform(-0.4, 0.4, size=2)
            pts[:, :2] += t
            boxes[:, :2] += t
        # 强度增广: 仿真强度不是物理标定值, 防止网络过度依赖 intensity 通道
        pts[:, 3] *= rng.uniform(0.6, 1.4)
        if rng.rand() < 0.1:
            pts[:, 3] = 0.0
        return pts, boxes

    def __getitem__(self, i):
        bin_path, lab_path, meta = self.items[i]
        pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        if self.num_classes > 1:
            boxes, cls = read_cone_labels(lab_path, with_cls=True)
        else:
            boxes, cls = read_cone_labels(lab_path), np.zeros(0, np.int64)
        if self.train:
            if self.dr > 0 and meta.get("src") == "sim":
                pts, boxes = apply_sim_dr(pts, boxes, strength=self.dr)
            pts, boxes = self._augment(pts.copy(), boxes.copy())
        if len(boxes):
            keep = np.asarray([box_in_roi(b, self.cfg) for b in boxes], bool)
            boxes = boxes[keep]
            if len(cls):
                cls = cls[keep]
        coords, feats = voxelize(pts, self.cfg)
        tgt = build_targets(boxes, self.cfg, cls=cls if len(cls) else None)
        return (torch.from_numpy(feats), torch.from_numpy(coords.astype(np.int32)),
                tgt, torch.from_numpy(boxes),
                torch.from_numpy(cls.astype(np.int64)), meta)


def collate(batch):
    feats, coords, tgts, boxes, clses, metas = zip(*batch)
    f = torch.cat([x for x in feats], 0)
    cs = []
    for b, c in enumerate(coords):
        if len(c) == 0:
            continue
        bc = torch.full((len(c), 1), b, dtype=torch.int32)
        cs.append(torch.cat([bc, c], 1))
    c = torch.cat(cs, 0) if cs else torch.zeros((0, 4), dtype=torch.int32)
    return f, c, list(tgts), list(boxes), list(clses), list(metas)


def build_items(cfg=CPConfig, real_root="dataset_kitti_1cls", sim_root="dataset_fsds_at128"):
    train, val = [], []
    # ---- 仿真
    sim_bins = sorted(glob.glob(os.path.join(sim_root, "velodyne", "*.bin")))
    for b in sim_bins:
        name = os.path.basename(b)[:-4]
        track = name.split("_")[0]
        lab = b.replace("velodyne", "label_2").replace(".bin", ".txt")
        meta = {"src": "sim", "name": name, "track": track}
        (val if track in VAL_TRACKS else train).append((b, lab, meta))
    # ---- 真实
    real = real_root
    split = {}
    for s in ("train", "val"):
        p = os.path.join(real, "ImageSets", f"{s}.txt")
        if os.path.exists(p):
            split[s] = [l.strip() for l in open(p) if l.strip()]
        else:
            split[s] = []
    for s, names in split.items():
        for n in names:
            b = os.path.join(real, "velodyne", n + ".bin")
            l = os.path.join(real, "label_2", n + ".txt")
            if os.path.exists(b):
                item = (b, l, {"src": "real", "name": n, "track": "vargarda8"})
                (train if s == "train" else val).append(item)
    return train, val


def frame_weight(item, real_weight=1.5):
    """远处锥桶样本加权, 避免 35m+ 被近距离样本淹没."""
    lab = item[1]
    try:
        boxes = read_cone_labels(lab)
    except Exception:  # noqa: BLE001
        return 1.0
    base = real_weight if item[2].get("src") == "real" else 1.0
    if len(boxes) == 0:
        return base
    r = np.linalg.norm(boxes[:, :2], axis=1).max()
    return base * (1.0 + (r >= 25) * 0.5 + (r >= 35) * 0.8)


def match_frame(pred, gt, thr=0.5, gt_cls=None):
    """返回 per-GT 命中的 band、漏检 band、误报 band, 以及颜色对/错 (2 类时).

    颜色只在"位置命中"的 GT 上统计: 命中但类别错算 color_miss, 位置对且类别对算 color_hit。
    """
    tp_bands, fn_bands, fp_bands = [], [], []
    color_hit = color_miss = 0
    used = np.zeros(len(gt), bool)
    if len(gt) == 0:
        for p in pred:
            fp_bands.append(range_band(np.linalg.norm(p[:2])))
        return tp_bands, fn_bands, fp_bands, color_hit, color_miss
    order = np.argsort(-pred[:, 8]) if len(pred) else []
    for i in order:
        d = np.linalg.norm(gt[:, :2] - pred[i, :2], axis=1)
        d[used] = 1e9
        j = int(np.argmin(d))
        r_gt = float(np.linalg.norm(gt[j, :2]))
        if d[j] <= thr:
            used[j] = True
            tp_bands.append(range_band(r_gt))
            if gt_cls is not None and len(gt_cls):
                if int(pred[i, 7]) == int(gt_cls[j]):
                    color_hit += 1
                else:
                    color_miss += 1
        else:
            fp_bands.append(range_band(np.linalg.norm(pred[i, :2])))
    for j in np.where(~used)[0]:
        fn_bands.append(range_band(np.linalg.norm(gt[j, :2])))
    return tp_bands, fn_bands, fp_bands, color_hit, color_miss


def range_band(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return ">75"


@torch.no_grad()
def evaluate(net, loader, device, cfg=CPConfig):
    net.eval()
    stats = {src: {f"{lo}-{hi}": {"tp": 0, "fp": 0, "fn": 0} for lo, hi in BANDS}
             for src in ("sim", "real")}
    for src in stats:
        stats[src][">75"] = {"tp": 0, "fp": 0, "fn": 0}
    all_pred, all_gt = [], []
    color = {src: {"hit": 0, "miss": 0} for src in stats}
    for feats, coords, tgts, boxes, clses, metas in loader:
        out = net(feats.to(device), coords.to(device), len(boxes))
        preds = [postprocess(p, cfg) for p in decode(out, cfg)]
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
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            out[b] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4),
                      "recall": round(rec, 4), "f1": round(f1, 4)}
        tot_tp = sum(s["tp"] for s in sd.values())
        tot_fp = sum(s["fp"] for s in sd.values())
        tot_fn = sum(s["fn"] for s in sd.values())
        P = tot_tp / max(tot_tp + tot_fp, 1)
        R = tot_tp / max(tot_tp + tot_fn, 1)
        out["all"] = {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn,
                      "precision": round(P, 4), "recall": round(R, 4),
                      "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
        ch, cm = color[src]["hit"], color[src]["miss"]
        out["color_acc"] = round(ch / max(ch + cm, 1), 4)
        out["color_n"] = ch + cm
        res[src] = out
    net.train()
    return res, all_pred, all_gt


def plot_frame(path, pred, gt, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(gt[:, 0], gt[:, 1], s=20, facecolors="none", edgecolors="lime", label="GT")
    if len(pred):
        ax.scatter(pred[:, 0], pred[:, 1], s=14, c="red", marker="x", label="pred")
    ax.set_xlim(-2, 55)
    ax.set_ylim(-22, 22)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/scn_at128")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--only-real", action="store_true", help="只用真实数据 (用于 sim->real 微调)")
    ap.add_argument("--init", default="", help="从已有 checkpoint 初始化 (微调)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sim-root", default="dataset_fsds_at128")
    ap.add_argument("--num-classes", type=int, default=1, choices=(1, 2),
                    help="1 = 单类 Cone (部署契约); 2 = Cone_Blue/Cone_Yellow 颜色训练")
    ap.add_argument("--real-root", default="dataset_kitti_1cls",
                    help="真实数据根目录: dataset_kitti_1cls (v1, >=3 点) / dataset_kitti_1cls_v2 (>=1 点)")
    ap.add_argument("--dr", type=float, default=0.0,
                    help="仿真域随机化强度 (0 关闭, 1 标准; 见 pipeline/sim_dr.py)")
    ap.add_argument("--real-weight", type=float, default=1.5,
                    help="真实帧采样权重 (1.5 默认; 混合微调取 ~4.8 使 real:sim≈1:1)")
    ap.add_argument("--save-every", type=int, default=1,
                    help="每 N 次评估存一个 ep{N}.pth (0 只存 best)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    Cfg = CPConfig if args.num_classes == 1 else type("Cfg2", (CPConfig,), {"num_classes": 2})
    dev_idx = resolve_device(args.device)
    args.device = f"cuda:{dev_idx}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    if args.only_real:
        train_items = [it for it in train_items if it[2].get("src") == "real"]
    if args.limit_train:
        train_items = train_items[: args.limit_train]
    if args.limit_val:
        val_items = val_items[: args.limit_val]
    print(f"[data] train={len(train_items)} val={len(val_items)} real_root={args.real_root} "
          f"dr={args.dr} real_weight={args.real_weight}", flush=True)
    tr = ConeDataset(train_items, train=True, cfg=Cfg, dr=args.dr)
    va = ConeDataset(val_items, train=False, cfg=Cfg)
    weights = [frame_weight(it, args.real_weight) for it in train_items]
    n_real = sum(1 for it in train_items if it[2].get("src") == "real")
    print(f"[sampler] real={n_real} sim={len(train_items)-n_real} "
          f"expected real share={sum(w for w, it in zip(weights, train_items) if it[2]['src']=='real')/sum(weights):.3f}",
          flush=True)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)
    tl = DataLoader(tr, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.batch, num_workers=args.workers, collate_fn=collate)

    net = CenterPointSCN(Cfg).to(args.device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        print(f"[init] loaded {args.init} (epoch {ck.get('epoch')})")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=0.01)
    total = max(len(tl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total,
                                                pct_start=0.25)
    best_f1, best_epoch = -1.0, -1
    hist = []
    eval_hist = []
    for ep in range(1, args.epochs + 1):
        net.train()
        t0 = time.time()
        run = {"loss": 0.0, "hm": 0.0, "reg": 0.0, "dim": 0.0, "n": 0}
        for it, (feats, coords, tgts, boxes, _clses, metas) in enumerate(tl):
            feats = feats.to(args.device, non_blocking=True)
            coords = coords.to(args.device, non_blocking=True)
            out = net(feats, coords, len(boxes))
            losses = []
            for i in range(len(boxes)):
                mask = coords[:, 0] == i
                # 每个样本单独算 loss (head 是 batch 维共享的, 拆开算等价且能按样本平均)
                oi = {k: v[i:i + 1] for k, v in out.items()}
                l, parts = compute_loss(oi, tgts[i])
                losses.append(l)
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            sched.step()
            run["loss"] += float(loss)
            run["n"] += 1
        dt = time.time() - t0
        msg = f"[ep {ep:02d}] loss={run['loss']/max(run['n'],1):.3f} ({dt:.0f}s)"
        hist.append({"epoch": ep, "loss": run["loss"] / max(run["n"], 1), "sec": round(dt, 1)})
        if len(va) and (ep % args.eval_every == 0 or ep == args.epochs):
            res, preds, gts = evaluate(net, vl, args.device, Cfg)
            best_src = "sim" if res["sim"]["all"]["tp"] > 0 else "real"
            msg += (f" | sim F1={res['sim']['all']['f1']:.3f} "
                    f"P={res['sim']['all']['precision']:.3f} R={res['sim']['all']['recall']:.3f} "
                    f"| 20-35={res['sim']['20-35']['f1']:.3f} "
                    f"35-50={res['sim']['35-50']['f1']:.3f} 50-75={res['sim']['50-75']['f1']:.3f}"
                    f" || real F1={res['real']['all']['f1']:.3f}")
            if args.num_classes > 1:
                msg += (f" | color sim={res['sim']['color_acc']:.3f}"
                        f" real={res['real']['color_acc']:.3f} (n={res['real']['color_n']})")
            score = (0.5 * (res["sim"]["all"]["f1"] + res["real"]["all"]["f1"])
                     if res["sim"]["all"]["tp"] > 0 else res["real"]["all"]["f1"])
            cfg_dump = {k: getattr(Cfg, k) for k in
                        ("voxel_size", "pc_range", "out_size_factor", "num_classes",
                         "feature_num", "sparse_shape", "score_threshold",
                         "nms_iou_threshold", "nms_post_max_size")}
            if args.save_every and ep % args.save_every == 0:
                torch.save({"model": net.state_dict(), "cfg": cfg_dump, "epoch": ep,
                            "metrics": res, "args": vars(args)},
                           os.path.join(args.out, f"ep{ep}.pth"))
            if score > best_f1:
                best_f1, best_epoch = score, ep
                torch.save({"model": net.state_dict(), "cfg": cfg_dump, "epoch": ep,
                            "metrics": res, "args": vars(args)},
                           os.path.join(args.out, "best.pth"))
                torch.save({"model": net.state_dict(), "cfg": cfg_dump, "epoch": ep,
                            "metrics": res, "args": vars(args)},
                           os.path.join(args.out, f"best_ep{ep}.pth"))
                # 选一帧远处锥桶最多的样本可视化
                far = max(range(len(gts)), key=lambda i: (
                    np.linalg.norm(gts[i][1][:, :2], axis=1).max() if len(gts[i][1]) else 0))
                if len(gts[far][1]):
                    plot_frame(os.path.join(args.out, "pred_example.png"),
                               preds[far][1], gts[far][1],
                               f"val ep{ep} sim F1={res['sim']['all']['f1']:.3f} red=pred green=GT")
            json.dump(res, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
            eval_hist.append({"epoch": ep, "sim": res["sim"], "real": res["real"]})
        print(msg, flush=True)

    json.dump({"best_f1": best_f1, "best_epoch": best_epoch, "history": hist,
               "eval_history": eval_hist, "args": vars(args),
               "train": len(train_items), "val": len(val_items)},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best F1={best_f1:.3f} @ ep {best_epoch}")


if __name__ == "__main__":
    main()
