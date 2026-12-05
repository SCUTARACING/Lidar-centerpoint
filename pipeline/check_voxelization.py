#!/usr/bin/env python3
"""用 centerpoint_trt 的 Params 对扩充后的点云做体素化, 验证与推理端容量匹配."""
import glob, os, time
import numpy as np

PC_RANGE = (-0.5, -20.0, -3.0, 75.5, 20.0, 1.0)
VOXEL = (0.05, 0.05, 0.1)
MAX_PTS = 5
MAX_VOXELS = 150000

def voxelize(pts):
    m = ((pts[:, 0] >= PC_RANGE[0]) & (pts[:, 0] < PC_RANGE[3]) &
         (pts[:, 1] >= PC_RANGE[1]) & (pts[:, 1] < PC_RANGE[4]) &
         (pts[:, 2] >= PC_RANGE[2]) & (pts[:, 2] < PC_RANGE[5]))
    p = pts[m]
    idx = np.floor((p[:, :3] - np.array(PC_RANGE[:3])) / np.array(VOXEL)).astype(np.int64)
    keys = (idx[:, 0] * 100000 + idx[:, 1]) * 100000 + idx[:, 2]
    order = np.argsort(keys, kind='stable')
    keys, p = keys[order], p[order]
    uniq, start = np.unique(keys, return_index=True)
    counts = np.diff(np.append(start, len(keys)))
    return len(p), len(uniq), int(np.clip(counts, 0, MAX_PTS).sum()), counts.max()

if __name__ == "__main__":
    files = sorted(glob.glob("dataset_kitti/velodyne/*.bin"))
    print(f"frames={len(files)}")
    t0 = time.time()
    res = []
    for fn in files[:60]:
        pts = np.fromfile(fn, dtype=np.float32).reshape(-1, 4)
        res.append(voxelize(pts))
    res = np.array(res)
    print(f"ROI 内点数: 均值 {res[:,0].mean():.0f}  最大 {res[:,0].max()}")
    print(f"占用体素:   均值 {res[:,1].mean():.0f}  最大 {res[:,1].max()}  (max_voxels={MAX_VOXELS})")
    print(f"截断后写入: 均值 {res[:,2].mean():.0f}  (每体素 <= {MAX_PTS} 点)")
    print(f"单帧体素化耗时(含IO): {(time.time()-t0)/len(res)*1000:.1f} ms")
