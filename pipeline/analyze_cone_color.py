#!/usr/bin/env python3
"""锥桶颜色在雷达点云里的可分性: 分颜色统计强度 / 点数 / 高度剖面.

背景 (REPORT §12): FSG 的黄色小锥反光条反射率远低于蓝色锥桶, 点云形态也不同,
所以理论上能从雷达区分颜色。本脚本给出"能不能分"的量化证据, 并用来校验仿真
是否复现了同样的材质差异 (真实 vs 仿真)。

用法:
  python3 pipeline/analyze_cone_color.py --root dataset_kitti --out assets/cone_color_real.json
  python3 pipeline/analyze_cone_color.py --root dataset_fsds_at128_2cls \
      --out assets/cone_color_sim2cls.json --pattern '*_*.txt'
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

BANDS = [(0, 10), (10, 20), (20, 35), (35, 50)]
ZBINS = np.linspace(0.0, 0.33, 12)


def band(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return ">50"


def read_boxes(path):
    out = []
    for line in open(path):
        q = line.split()
        if len(q) < 11:
            continue
        cls = q[0]
        if cls not in ("Cone_Blue", "Cone_Yellow", "Cone"):
            continue
        out.append((cls, float(q[4]), float(q[5]), float(q[8]), float(q[9])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--min-pts", type=int, default=1)
    ap.add_argument("--z-near", type=float, default=10.0,
                    help="统计高度剖面时只用到这个距离内的锥桶")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dump-rows", default="", help="把每个框的 (cls,r,n,i_med) 写成 JSONL, 供画图")
    args = ap.parse_args()

    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.root, "label_2", "*.txt")))
    if args.max_frames:
        names = names[: args.max_frames]
    recs, prof = [], {"Cone_Blue": [], "Cone_Yellow": [], "Cone": []}
    for n in names:
        b = os.path.join(args.root, "velodyne", n + ".bin")
        if not os.path.exists(b):
            continue
        pts = np.fromfile(b, dtype=np.float32).reshape(-1, 4)
        if len(pts) == 0:
            continue
        for cls, x, y, dx, dy in read_boxes(os.path.join(args.root, "label_2", n + ".txt")):
            r = float(np.hypot(x, y))
            m = ((np.abs(pts[:, 0] - x) <= dx / 2) & (np.abs(pts[:, 1] - y) <= dy / 2)
                 & (pts[:, 2] >= 0.02) & (pts[:, 2] <= 0.40))
            c = int(m.sum())
            rec = {"cls": cls, "r": r, "n": c}
            if c >= 1:
                sub = pts[m]
                rec.update({"i_med": float(np.median(sub[:, 3])),
                            "i_mean": float(sub[:, 3].mean()),
                            "i_p90": float(np.percentile(sub[:, 3], 90)),
                            "z_max": float(sub[:, 2].max()),
                            "z_mean": float(sub[:, 2].mean())})
            recs.append(rec)
            if c >= 8 and r <= args.z_near:
                h = np.histogram(pts[m, 2], ZBINS)[0] / c
                prof.setdefault(cls, []).append(h)

    def stats(sel):
        if not sel:
            return None
        n = np.array([x["n"] for x in sel])
        i_med = [x["i_med"] for x in sel if "i_med" in x]
        return {"boxes": len(sel), "npts_med": float(np.median(n)),
                "frac_ge2pts": round(float((n >= 2).mean()), 3),
                "i_med_med": round(float(np.median(i_med)), 3) if i_med else None,
                "i_p90_med": round(float(np.median([x["i_p90"] for x in sel if "i_p90" in x])), 3)
                if i_med else None,
                "z_max_med": round(float(np.median([x["z_max"] for x in sel if "z_max" in x])), 3)
                if i_med else None,
                "z_mean": round(float(np.mean([x["z_mean"] for x in sel if "z_mean" in x])), 3)
                if i_med else None}

    res = {"root": args.root, "frames": len(names), "min_pts": args.min_pts,
           "z_near_m": args.z_near, "bands": {}, "z_profile": {}}
    for b, _ in [(band(lo), None) for lo, _ in BANDS] + [(">50", None)]:
        for cls in ("Cone_Blue", "Cone_Yellow", "Cone"):
            sel = [x for x in recs if x["cls"] == cls and band(x["r"]) == b]
            if sel:
                res["bands"].setdefault(b, {})[cls] = stats(sel)
    for cls, hs in prof.items():
        if hs:
            h = np.mean(hs, 0)
            res["z_profile"][cls] = {"boxes": len(hs),
                                     "frac_per_bin": [round(float(v), 3) for v in h]}
    # 蓝/黄可分性: 近处中位强度比
    b0 = res["bands"].get("0-10", {})
    if "Cone_Blue" in b0 and "Cone_Yellow" in b0:
        ib, iy = b0["Cone_Blue"]["i_med_med"], b0["Cone_Yellow"]["i_med_med"]
        res["separation"] = {"i_med_blue": ib, "i_med_yellow": iy,
                             "ratio_yellow_over_blue": round(iy / ib, 3) if ib else None}
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    if args.dump_rows:
        with open(args.dump_rows, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
