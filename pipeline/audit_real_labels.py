#!/usr/bin/env python3
"""真实标签审计: v1 (>=3 点) vs v2 (>=1 点) 的差别到底是什么样的框.

背景: REPORT §11 发现用 v2 标签重训会让模型在真实数据上大量误报 (精度 0.73 -> 0.52),
因此需要弄清 v2 多出来的框是什么: 距离分布? 框内点数? 与已有框的距离?

输出: assets/v2_label_audit.json (+ 终端摘要)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.build_expanded_dataset import CONE_DX, CONE_DY, CONE_DZ  # noqa: E402

BANDS = [(0, 10), (10, 20), (20, 35), (35, 50), (50, 75)]


def read_xy(p):
    out = []
    for line in open(p):
        q = line.split()
        if len(q) >= 7:
            out.append([float(q[4]), float(q[5]), float(q[6])])
    return np.asarray(out, np.float32).reshape(-1, 3)


def points_in(pts, x, y):
    m = ((np.abs(pts[:, 0] - x) <= CONE_DX / 2) & (np.abs(pts[:, 1] - y) <= CONE_DY / 2)
         & (pts[:, 2] > 0.02) & (pts[:, 2] < 0.4))
    return int(m.sum())


def band(r):
    for lo, hi in BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return ">75"


def main(v1="dataset_kitti_1cls", v2="dataset_kitti_1cls_v2",
         out="assets/v2_label_audit.json"):
    names = sorted(os.path.basename(p)[:-4] for p in
                   __import__("glob").glob(os.path.join(v2, "label_2", "*.txt")))
    tot = {"frames": 0, "v1": 0, "v2": 0, "extra": 0}
    extra_pts, extra_r, extra_dnn, extra_band = [], [], [], []
    v1_pts = []
    for n in names:
        lab1 = os.path.join(v1, "label_2", n + ".txt")
        lab2 = os.path.join(v2, "label_2", n + ".txt")
        if not (os.path.exists(lab1) and os.path.exists(lab2)):
            continue
        pts = np.fromfile(os.path.join(v2, "velodyne", n + ".bin"),
                          dtype=np.float32).reshape(-1, 4)
        a, b = read_xy(lab1), read_xy(lab2)
        tot["frames"] += 1
        tot["v1"] += len(a)
        tot["v2"] += len(b)
        if not len(b):
            continue
        for i in range(len(a)):
            v1_pts.append(points_in(pts, a[i, 0], a[i, 1]))
        if not len(a):
            d = np.full(len(b), 1e9)
        else:
            d = np.linalg.norm(b[:, None, :2] - a[None, :, :2], axis=2).min(1)
        ex = np.where(d > 1e-3)[0]
        tot["extra"] += len(ex)
        for k in ex:
            c = points_in(pts, b[k, 0], b[k, 1])
            r = float(np.linalg.norm(b[k, :2]))
            extra_pts.append(c)
            extra_r.append(r)
            extra_band.append(band(r))
            extra_dnn.append(float(d[k]))
    ep = np.asarray(extra_pts)
    er = np.asarray(extra_r)
    ed = np.asarray(extra_dnn)
    vp = np.asarray(v1_pts)
    res = {
        **tot,
        "extra_share": round(tot["extra"] / max(tot["v2"], 1), 4),
        "extra_points": {"median": float(np.median(ep)), "mean": round(float(ep.mean()), 2),
                         "le1_frac": round(float((ep <= 1).mean()), 3),
                         "le2_frac": round(float((ep <= 2).mean()), 3),
                         "ge4_frac": round(float((ep >= 4).mean()), 3)},
        "extra_range_m": {"median": round(float(np.median(er)), 2),
                          "ge20_frac": round(float((er >= 20).mean()), 3),
                          "ge35_frac": round(float((er >= 35).mean()), 3)},
        "extra_bands": {b: int(sum(1 for x in extra_band if x == b)) for b in
                        [f"{lo}-{hi}" for lo, hi in BANDS] + [">75"]},
        "extra_dist_to_nearest_v1_box_m": {"median": round(float(np.median(ed)), 2),
                                           "min": round(float(ed.min()), 2)},
        "v1_points": {"median": float(np.median(vp)), "min": int(vp.min()),
                      "le2_frac": round(float((vp <= 2).mean()), 3)},
        "note": "extra = v2 有新框而 v1 没有; points 用部署锥桶尺寸 (0.23x0.23, z 0.02-0.40) 统计",
    }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
