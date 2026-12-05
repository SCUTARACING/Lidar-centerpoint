#!/usr/bin/env python3
"""真实数据: 用**完整静态锥桶地图**而不是旧标签做参考评估.

背景: `cfs_vargarda8` 的旧标签在 20-35 m 只保留了 "框内 >=3 点" 的锥桶,
大量 1-2 点的远锥桶被当成"不可见"丢掉了。模型检出它们时会被算成 FP,
导致真实 20-35 m 的 precision 只有 0.10。本脚本:

  * GT = 完整地图里 ROI 内、且点云里至少 1 点的锥桶 (可见地图锥桶)
  * 预测与 GT 的距离 <= 0.4 m 记为命中
  * 同时报告与旧标签的差异 (多少 GT 是旧标签没有的)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.build_expanded_dataset import VargardaScene, PC_RANGE, CONE_DX, CONE_DY, CONE_DZ
from pipeline.scn_centerpoint import CenterPointSCN, decode, postprocess, voxelize
from pipeline.train_scn import BANDS, ConeDataset, build_items


def name_to_odom(sc):
    m = {}
    for f in sc.frames:
        m[f"{f['id']:06d}_keyframe"] = f["odom"]
        for i, u in enumerate(f.get("unlabeled_clouds", [])):
            m[f"{f['id']:06d}_sweep{i+1:02d}"] = u["odom"]
    return m


def visible_map_gt(sc, pts, odom, need=1):
    """完整地图在 odom 帧下、ROI 内、点云里至少 need 个点的锥桶中心 (M,3)."""
    xy = sc.project(odom)
    gt = []
    for k in range(len(xy)):
        x, y = float(xy[k, 0]), float(xy[k, 1])
        z = float(sc.z[k] + CONE_DZ / 2)
        if not (PC_RANGE[0] <= x <= PC_RANGE[3] and PC_RANGE[1] <= y <= PC_RANGE[4]
                and PC_RANGE[2] <= z <= PC_RANGE[5]):
            continue
        m = ((np.abs(pts[:, 0] - x) <= CONE_DX / 2) & (np.abs(pts[:, 1] - y) <= CONE_DY / 2)
             & (pts[:, 2] > 0.02) & (pts[:, 2] < 0.4))
        if m.sum() >= need:
            gt.append([x, y, z])
    return np.asarray(gt, np.float32).reshape(-1, 3)


def band_of(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return ">75"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/scn_at128/best_ep4.pth")
    ap.add_argument("--out", default="assets/eval_real_map.json")
    ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--real-root", default="dataset_kitti_1cls_v2",
                    help="用于统计'旧标签没有的 TP'的真实标签版本")
    ap.add_argument("--min-pts", type=int, default=1, help="地图锥桶可见性: 框内最少点数")
    args = ap.parse_args()
    _di = resolve_device(args.device)
    args.device = f"cuda:{_di}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    _Cfg = CPConfig if _ncls == 1 else type("Cfg2", (CPConfig,), {"num_classes": _ncls})
    net = CenterPointSCN(_Cfg).cuda()
    net.load_state_dict(ck["model"])
    net.eval()

    sc = VargardaScene("data")
    odom = name_to_odom(sc)
    real = [it for it in build_items(real_root=args.real_root)[1] if it[2]["src"] == "real"]
    ds = ConeDataset(real, train=False)
    bands = [f"{lo}-{hi}" for lo, hi in BANDS]
    st = {b: {"tp": 0, "fp": 0, "fn": 0, "unlabeled_hit": 0, "labeled_gt": 0}
          for b in bands}
    st[">75"] = {"tp": 0, "fp": 0, "fn": 0, "unlabeled_hit": 0, "labeled_gt": 0}
    for i in range(len(ds)):
        feats, coords, _tgt, boxes, _cls, meta = ds[i]
        name = meta["name"]
        if name not in odom:
            continue
        pts = np.fromfile(real[i][0], dtype=np.float32).reshape(-1, 4)[:, :3]
        fc = feats.cuda()
        cc = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords.int()], 1).cuda()
        with torch.no_grad():
            pred = postprocess(decode(net(fc, cc, 1))[0])
        gt = visible_map_gt(sc, pts, odom[name], need=args.min_pts)
        # 旧标签里的锥桶 (用于区分"旧标签没有的 GT")
        labeled = boxes.numpy() if len(boxes) else np.zeros((0, 7))
        used = np.zeros(len(gt), bool)
        order = np.argsort(-pred[:, 8]) if len(pred) else []
        for j in order:
            if len(gt) == 0:
                st[band_of(np.linalg.norm(pred[j, :2]))]["fp"] += 1
                continue
            d = np.linalg.norm(gt[:, :2] - pred[j, :2], axis=1)
            d[used] = 1e9
            k = int(np.argmin(d))
            b = band_of(float(np.linalg.norm(gt[k, :2])))
            if d[k] <= args.thr:
                used[k] = True
                st[b]["tp"] += 1
                if len(labeled):
                    dl = np.linalg.norm(labeled[:, :2] - gt[k, :2], axis=1).min()
                    if dl > 0.4:
                        st[b]["unlabeled_hit"] += 1
            else:
                st[b]["fp"] += 1
        for k in np.where(~used)[0]:
            b = band_of(float(np.linalg.norm(gt[k, :2])))
            st[b]["fn"] += 1
        for b in bands:
            bb = f"{b}"
            lo, hi = [float(v) for v in b.split("-")]
            st[bb]["labeled_gt"] += int(((np.linalg.norm(labeled[:, :2], axis=1) >= lo) &
                                         (np.linalg.norm(labeled[:, :2], axis=1) < hi)).sum()) if len(labeled) else 0
    res = {}
    for b, v in st.items():
        P = v["tp"] / max(v["tp"] + v["fp"], 1)
        R = v["tp"] / max(v["tp"] + v["fn"], 1)
        res[b] = {**v, "precision": round(P, 4), "recall": round(R, 4),
                  "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    tp = sum(v["tp"] for v in st.values()); fp = sum(v["fp"] for v in st.values())
    fn = sum(v["fn"] for v in st.values())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    res["all"] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    eff = 0.0
    for lo, hi in BANDS:
        b = f"{lo}-{hi}"
        if res[b]["f1"] >= 0.7 and res[b]["tp"] > 0:
            eff = float(hi)
        else:
            break
    res["effective_range_m"] = eff
    res["note"] = f"GT = visible map cones (>=1 pt, range<=75m); match dist <= {args.thr} m"
    json.dump(res, open(args.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
