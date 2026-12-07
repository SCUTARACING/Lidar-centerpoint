#!/usr/bin/env python3
"""score 阈值扫描: 在**不改模型**的前提下, 用真实地图复评 + 仿真验证集画出
P / R / F1 随部署 score 阈值 (0.05~0.6) 的曲线, 为部署选工作点.

背景 (REPORT §6.5): 部署契约 score=0.1 时真实 20-35 m 精度 0.62 / 召回 0.84,
仍有余量把阈值抬高换取精度。本脚本一次性把两个验证集的预测缓存下来
(低阈值 0.02 解码 + NMS), 再离线扫描阈值, 所以扫 10 个点的成本≈1 次评估。

GT 口径:
  * real: 完整静态锥桶地图 (ROI 内且框内 >=1 点的可见锥桶), 匹配距离 0.40 m
  * sim : 仿真精确标签, 匹配距离 0.50 m

用法:
  python3 pipeline/sweep_score.py --ckpt runs/scn_v1_dr/best.pth \
      --out runs/scn_v1_dr/sweep_score.json --png assets/score_sweep.png
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.build_expanded_dataset import VargardaScene
from pipeline.eval_real_map import band_of, name_to_odom, visible_map_gt
from pipeline.scn_centerpoint import (CPConfig, CenterPointSCN, decode, postprocess,
                                      read_cone_labels)
from pipeline.train_scn import (BANDS, VAL_TRACKS, ConeDataset, build_items, collate, match_frame)

REAL_MATCH = 0.40
SIM_MATCH = 0.50
DECODE_SCORE = 0.02      # 低阈值解码, 保证扫描上界足够


class LowScoreCfg(CPConfig):
    score_threshold = DECODE_SCORE


@torch.no_grad()
def predict_all(net, items, device, batch=8, workers=4, cfg=None, kind="scn"):
    """返回 [(pred(N,9), ...)] —— 与 items 顺序一致."""
    cfg = cfg or CPConfig
    if kind == "pillar":
        from pipeline.train_pillar import PointDataset, collate_points
        ds = PointDataset(items, train=False, cfg=cfg)
        dl = DataLoader(ds, batch_size=batch, num_workers=workers,
                        collate_fn=collate_points)
    else:
        ds = ConeDataset(items, train=False, cfg=cfg)
        dl = DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    preds = []
    for batch_ in dl:
        if kind == "pillar":
            pts, _t, boxes, _c, metas = batch_
            out = net([p.to(device) for p in pts], len(pts))
        else:
            feats, coords, _tgts, boxes, _c, metas = batch_
            out = net(feats.to(device), coords.to(device), len(boxes))
        for p in decode(out, LowScoreCfg):
            preds.append(postprocess(p, LowScoreCfg))
    assert len(preds) == len(items), (len(preds), len(items))
    return preds


def stats_from_pairs(pairs, thr_match, fp_by_gt=False):
    """pairs: [(pred, gt)] -> band 统计 (dict).

    fp_by_gt=True 时把未匹配的预测记到"最近 GT 的距离带", 与 eval_real_map.py 的
    真实地图复评口径完全一致 (FP 反映的是"这个距离带上的锥桶被误报");
    False 时用预测自身的距离带, 与 train_scn.match_frame 的仿真口径一致。
    """
    bands = [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]
    st = {b: {"tp": 0, "fp": 0, "fn": 0} for b in bands}
    if not fp_by_gt:
        for pred, gt in pairs:
            tp, fn, fp, _ch, _cm = match_frame(pred, gt, thr=thr_match)
            for b in tp:
                st[b]["tp"] += 1
            for b in fn:
                st[b]["fn"] += 1
            for b in fp:
                st[b]["fp"] += 1
        return st
    for pred, gt in pairs:
        if len(gt) == 0:
            for p in pred:
                st[band_of(np.linalg.norm(p[:2]))]["fp"] += 1
            continue
        used = np.zeros(len(gt), bool)
        for j in (np.argsort(-pred[:, 8]) if len(pred) else []):
            d = np.linalg.norm(gt[:, :2] - pred[j, :2], axis=1)
            d[used] = 1e9
            k = int(np.argmin(d))
            b = band_of(float(np.linalg.norm(gt[k, :2])))
            if d[k] <= thr_match:
                used[k] = True
                st[b]["tp"] += 1
            else:
                st[b]["fp"] += 1
        for k in np.where(~used)[0]:
            st[band_of(float(np.linalg.norm(gt[k, :2])))]["fn"] += 1
    return st


def finalize(st):
    res = {}
    for b, s in st.items():
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        P = tp / max(tp + fp, 1)
        R = tp / max(tp + fn, 1)
        res[b] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4),
                  "recall": round(R, 4), "f1": round(2 * P * R / max(P + R, 1e-9), 4)}
    tp = sum(s["tp"] for s in st.values())
    fp = sum(s["fp"] for s in st.values())
    fn = sum(s["fn"] for s in st.values())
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
    return res


def plot(curves, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for src, c in (("real", "C0"), ("sim", "C1")):
        if src not in curves:
            continue
        thrs = [c["thr"] for c in curves[src]]
        ax[0].plot(thrs, [c["f1"] for c in curves[src]], "-o", ms=3, c=c,
                   label=f"{src} overall F1")
        ax[0].plot(thrs, [c["precision"] for c in curves[src]], "--", lw=1, c=c,
                   label=f"{src} precision")
        ax[0].plot(thrs, [c["recall"] for c in curves[src]], ":", lw=1, c=c,
                   label=f"{src} recall")
        ax[1].plot(thrs, [c["20-35"] for c in curves[src]], "-o", ms=3, c=c,
                   label=f"{src} 20-35 m F1")
        if src == "sim":
            ax[1].plot(thrs, [c["35-50"] for c in curves[src]], "--", lw=1, c=c, alpha=0.6,
                       label="sim 35-50 m F1")
    ax[0].axvline(0.1, ls="--", c="gray", lw=1, label="deploy 0.1")
    ax[0].set_xlabel("score threshold")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("overall P/R/F1 vs score threshold")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    ax[1].axhline(0.7, ls="--", c="gray", lw=1)
    ax[1].axvline(0.1, ls="--", c="gray", lw=1)
    ax[1].set_xlabel("score threshold")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("far-range F1 vs score threshold")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/scn_at128/best_ep4.pth")
    ap.add_argument("--out", default="runs/scn_at128/sweep_score.json")
    ap.add_argument("--png", default="assets/score_sweep.png")
    ap.add_argument("--real-root", default="dataset_kitti_1cls_v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--thrs", default="0.05,0.075,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6")
    args = ap.parse_args()
    _di = resolve_device(args.device, require_spconv=False)
    args.device = f"cuda:{_di}"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
    kind = ck.get("backbone", "scn")
    if kind == "pillar":
        from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
        from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
        from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
        _arch = ck.get("arch") or "v1"
        _Base = {"v1": PillarConfig, "v2": PillarV2Config, "v3": PillarV3Config}[_arch]
        _attrs = {k: v for k, v in (ck.get("cfg") or {}).items() if k != "grid_size"}
        _Cfg = type("CfgP", (_Base,), {**_attrs, "num_classes": _ncls})
        _Net = {"v1": CenterPointPillar, "v2": CenterPointPillarV2,
                "v3": CenterPointPillarV3}[_arch]
        net = _Net(_Cfg).to(args.device)
    else:
        _Cfg = CPConfig if _ncls == 1 else type("Cfg2", (CPConfig,), {"num_classes": _ncls})
        net = CenterPointSCN(_Cfg).to(args.device)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[ckpt] {args.ckpt} epoch={ck.get('epoch')} backbone={kind}")

    train_items, val_items = build_items(real_root=args.real_root)
    sim_items = [it for it in val_items if it[2]["src"] == "sim"]
    real_items = [it for it in val_items if it[2]["src"] == "real"]
    print(f"[val] sim={len(sim_items)} real={len(real_items)}")

    # ---- sim: GT = 精确标签
    sim_preds = predict_all(net, sim_items, args.device, args.batch, args.workers,
                            cfg=_Cfg, kind=kind)
    sim_pairs = [(p, read_cone_labels(it[1])) for p, it in zip(sim_preds, sim_items)]

    # ---- real: GT = 完整地图可见锥桶
    sc = VargardaScene("data")
    odom = name_to_odom(sc)
    real_preds = predict_all(net, real_items, args.device, args.batch, args.workers,
                             cfg=_Cfg, kind=kind)
    real_pairs, real_lab_pairs = [], []
    for p, it in zip(real_preds, real_items):
        name = it[2]["name"]
        if name not in odom:
            continue
        pts = np.fromfile(it[0], dtype=np.float32).reshape(-1, 4)[:, :3]
        gt = visible_map_gt(sc, pts, odom[name], need=1)
        real_pairs.append((p, gt))
        real_lab_pairs.append((p, read_cone_labels(it[1])))
    print(f"[real] frames with map GT={len(real_pairs)}")

    thrs = [float(t) for t in args.thrs.split(",")]

    # ---- 阈值选择的泛化检查: 一半帧调阈值, 另一半帧评估 (避免"在评估集上调参")
    def f1_at(pairs, thr):
        sel = [(p[p[:, 8] >= thr] if len(p) else p, g) for p, g in pairs]
        return finalize(stats_from_pairs(sel, REAL_MATCH, True))["all"]["f1"]

    idx = np.arange(len(real_pairs))
    np.random.default_rng(0).shuffle(idx)
    half = len(idx) // 2
    split = {}
    for fold, (fit_idx, held_idx) in enumerate(((idx[:half], idx[half:]), (idx[half:], idx[:half]))):
        fit = [real_pairs[i] for i in fit_idx]
        held = [real_pairs[i] for i in held_idx]
        thr_fit = max(thrs, key=lambda t: f1_at(fit, t))
        split[f"fold{fold}"] = {
            "tuned_thr_on_fit_half": thr_fit,
            "heldout_f1_at_tuned": round(f1_at(held, thr_fit), 4),
            "heldout_f1_at_0.10": round(f1_at(held, 0.10), 4),
            "heldout_f1_at_0.25": round(f1_at(held, 0.25), 4),
            "heldout_f1_at_0.30": round(f1_at(held, 0.30), 4),
        }
    print("[split-half]", json.dumps(split, indent=1))
    result = {"ckpt": args.ckpt, "epoch": ck.get("epoch"), "split_half": split,
              "real_gt": "visible map cones (>=1 pt), match<=0.40 m",
              "sim_gt": "exact sim labels, match<=0.50 m", "thresholds": thrs}
    curves = {}
    for src, pairs, thr_match, lab_pairs in (
            ("real", real_pairs, REAL_MATCH, real_lab_pairs),
            ("sim", sim_pairs, SIM_MATCH, None)):
        fp_by_gt = src == "real"
        rows = []
        for t in thrs:
            sel = [(p[p[:, 8] >= t] if len(p) else p, g) for p, g in pairs]
            res = finalize(stats_from_pairs(sel, thr_match, fp_by_gt))
            row = {"thr": t, "f1": res["all"]["f1"], "precision": res["all"]["precision"],
                   "recall": res["all"]["recall"], "tp": res["all"]["tp"],
                   "fp": res["all"]["fp"], "fn": res["all"]["fn"],
                   "effective_range_m": res["effective_range_m"]}
            for b in [f"{lo}-{hi}" for lo, hi in BANDS]:
                row[b] = res[b]["f1"]
                row[f"{b}_p"] = res[b]["precision"]
                row[f"{b}_r"] = res[b]["recall"]
                row[f"{b}_tp"] = res[b]["tp"]
                row[f"{b}_fp"] = res[b]["fp"]
                row[f"{b}_fn"] = res[b]["fn"]
            if lab_pairs is not None:
                sel_l = [(p[p[:, 8] >= t] if len(p) else p, g) for p, g in lab_pairs]
                lr = finalize(stats_from_pairs(sel_l, thr_match, True))
                row["label_gt_f1"] = lr["all"]["f1"]
                row["label_gt_20-35"] = lr["20-35"]["f1"]
            rows.append(row)
        curves[src] = rows
        if src == "real":
            # 分带最优阈值 (部署可按距离分带落地): 上界估计 + 精确合并
            bands = [f"{lo}-{hi}" for lo, hi in BANDS]
            pick = {b: max(rows, key=lambda r: r[b]) for b in bands}
            tp = sum(pick[b][f"{b}_tp"] for b in bands)
            fp = sum(pick[b][f"{b}_fp"] for b in bands)
            fn = sum(pick[b][f"{b}_fn"] for b in bands)
            P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            result["per_band_best"] = {
                "note": "每个距离带单独取 F1 最优阈值后合并 (上界; 需按距离分带落地)",
                "thr": {b: pick[b]["thr"] for b in bands},
                "f1_by_band": {b: pick[b][b] for b in bands},
                "combined": {"tp": tp, "fp": fp, "fn": fn,
                             "precision": round(P, 4), "recall": round(R, 4),
                             "f1": round(2 * P * R / max(P + R, 1e-9), 4)}}
    result["curves"] = curves
    json.dump(result, open(args.out, "w"), indent=1)
    plot(curves, args.png)
    for src in curves:
        print(f"\n=== {src} ===")
        print(f"{'thr':>5} {'F1':>6} {'P':>6} {'R':>6} {'20-35':>6} {'35-50':>6} {'50-75':>6} {'eff':>4}")
        for r in curves[src]:
            print(f"{r['thr']:5.3f} {r['f1']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} "
                  f"{r['20-35']:6.3f} {r['35-50']:6.3f} {r['50-75']:6.3f} "
                  f"{r['effective_range_m']:4.0f}")
    pb = result.get("per_band_best")
    if pb:
        print(f"[per-band best] thr={pb['thr']} -> combined F1={pb['combined']['f1']:.3f} "
              f"P={pb['combined']['precision']:.3f} R={pb['combined']['recall']:.3f}")
    print(f"[out] {args.out}  [png] {args.png}")


if __name__ == "__main__":
    main()
