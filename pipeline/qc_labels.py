#!/usr/bin/env python3
"""真实数据标注质量 QC: 标签中心 vs 点云质心偏移、每框点数、可见性."""
import glob
import json

import numpy as np


def main():
    files = sorted(glob.glob("dataset_kitti_1cls/velodyne/*.bin"))[::10]
    offs, npts = [], []
    for f in files:
        p = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3]
        lab = f.replace("velodyne", "label_2").replace(".bin", ".txt")
        for line in open(lab):
            q = line.split()
            if len(q) < 11:
                continue
            x, y, z = float(q[4]), float(q[5]), float(q[6])
            dx, dy, dz = float(q[8]), float(q[9]), float(q[10])
            m = ((np.abs(p[:, 0] - x) <= dx / 2 + 0.03) &
                 (np.abs(p[:, 1] - y) <= dy / 2 + 0.03) &
                 (p[:, 2] > max(0.03, z - dz / 2)) & (p[:, 2] < z + dz / 2))
            if m.sum() >= 3:
                offs.append([p[m, 0].mean() - x, p[m, 1].mean() - y,
                             np.hypot(x, y), int(m.sum())])
                npts.append(int(m.sum()))
    offs = np.array(offs)
    res = {"frames": len(files), "boxes_ge3pts": len(offs),
           "offset_median_m": np.median(np.abs(offs[:, :2]), axis=0).round(4).tolist(),
           "offset_p90_m": np.percentile(np.linalg.norm(offs[:, :2], axis=1), 90).round(4),
           "pts_median": float(np.median(npts)),
           "by_range": {}}
    for lo, hi in [(0, 10), (10, 20), (20, 35)]:
        s = (offs[:, 2] >= lo) & (offs[:, 2] < hi)
        if s.sum():
            res["by_range"][f"{lo}-{hi}"] = {
                "boxes": int(s.sum()),
                "offset_median_m": np.median(np.abs(offs[s, :2]), axis=0).round(4).tolist(),
                "pts_median": float(np.median(offs[s, 3])),
            }
    json.dump(res, open("assets/label_qc.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
