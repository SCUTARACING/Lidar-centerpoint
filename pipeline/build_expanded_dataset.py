#!/usr/bin/env python3
"""从 cfs_vargarda8 (keyframe + unlabeled sweeps + 里程计) 构建 KITTI 格式的可训练数据集.

核心结论(由 build 时的校验保证):
  每个 label 文件是**同一张静态锥桶地图**在该帧车体系下的刚体变换,
  相邻帧之间 144 个锥桶一一对应且内点误差 ~1e-14。
  因此只要给出任意一帧的位姿 (x, y, yaw), 就能把整张地图精确投影成该帧的标签,
  从而把 63 个有标注关键帧扩充到全部 567+ 个 sweep。

用法:
  python3 pipeline/build_expanded_dataset.py --src data --out dataset_kitti --vis-check
"""
import argparse, json, math, os, sys
import numpy as np

CLASS_MAP = {"Cone_Blue": 0, "Cone_Yellow": 1}
CLASS_NAME = ["Cone_Blue", "Cone_Yellow"]
# 与 centerpoint_trt/src/include/common.h 中的 Params 保持一致
PC_RANGE = (-0.5, -20.0, -3.0, 75.5, 20.0, 1.0)
CONE_DX, CONE_DY, CONE_DZ = 0.23, 0.23, 0.33


def R(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def read_labels(path):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            out.append(([float(v) for v in p[:7]], p[7]))
    return out


class VargardaScene:
    def __init__(self, root):
        self.root = root
        meta = json.load(open(os.path.join(root, "metadata.json")))
        self.frames = meta["data"]
        # 以第 0 帧的位姿为基准, 拟合出地图常量 W (逐锥桶), 满足
        #   label_s = R(yaw_s - yaw_0) @ W + [x_s, y_s]
        f0 = self.frames[0]
        o0 = f0["odom"]
        self.p0 = np.array([o0["x"], o0["y"]])
        self.yaw0 = o0["yaw"]
        l0 = read_labels(os.path.join(root, f0["labels"]["file"]))
        self.xy = np.array([l[0][:2] for l in l0]) - self.p0
        self.z = np.array([l[0][2] for l in l0])
        self.cls = [l[1] for l in l0]
        self.dims = np.array([l[0][3:7] for l in l0])
        # 拟合正确性校验: 用该模型重建所有关键帧标签
        self.max_residual = 0.0
        for f in self.frames:
            gt = np.array([l[0][:2] for l in read_labels(os.path.join(root, f["labels"]["file"]))])
            self.max_residual = max(self.max_residual, float(np.abs(self.project(f["odom"]) - gt).max()))

    def project(self, odom):
        """把静态锥桶地图投影到 odom 对应帧的车体系."""
        return (R(odom["yaw"] - self.yaw0) @ self.xy.T).T + np.array([odom["x"], odom["y"]])

    # ---------------- 数据集遍历 ----------------
    def items(self):
        """(frame_id, kind, points_file, odom) —— keyframe 与 sweep 统一展开."""
        for f in self.frames:
            yield f["id"], "keyframe", f["pointcloud"]["file"], f["odom"]
            for i, u in enumerate(f.get("unlabeled_clouds", [])):
                yield f["id"], f"sweep{i+1:02d}", u["file"], u["odom"]

    def load_cloud(self, rel):
        return np.fromfile(os.path.join(self.root, rel), dtype=np.float32).reshape(-1, 4)


def in_range(xy, z):
    x, y = xy
    return (PC_RANGE[0] <= x <= PC_RANGE[3] and PC_RANGE[1] <= y <= PC_RANGE[4]
            and PC_RANGE[2] <= z <= PC_RANGE[5])


def visible(points, x, y, need=3, shrink=0.75):
    """可见性过滤: 锥桶框内至少要 need 个点, 否则视为被遮挡/未观测到, 不写标签."""
    hx, hy = CONE_DX * shrink, CONE_DY * shrink
    m = ((np.abs(points[:, 0] - x) <= hx) & (np.abs(points[:, 1] - y) <= hy)
         & (points[:, 2] >= -0.1) & (points[:, 2] <= CONE_DZ + 0.1))
    return int(m.sum()), int(m.sum()) >= need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data")
    ap.add_argument("--out", default="dataset_kitti")
    ap.add_argument("--vis-check", action="store_true", help="用可见性过滤标签")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--min-points", type=int, default=3,
                    help="可见性过滤阈值: 框内至少多少点才写标签 (默认 3; 远距离可用 1)")
    ap.add_argument("--merge-classes", action="store_true",
                    help="合并蓝/黄锥为单一 Cone 类, 与现场部署的 centerpoint_trt 单类模型一致")
    args = ap.parse_args()

    sc = VargardaScene(args.src)
    print(f"[fit] map entries={len(sc.xy)} 关键帧重建最大残差={sc.max_residual:.2e} m")
    if sc.max_residual > 1e-6:
        sys.exit("标定模型残差过大, 终止")

    for d in ("velodyne", "label_2", "ImageSets"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    stats = []
    items = list(sc.items())
    # 按关键帧 id 划分 train/val, 避免同一视角泄漏到两个 split
    kids = sorted({it[0] for it in items})
    val_ids = {k for i, k in enumerate(kids) if i % max(1, round(1 / args.val_ratio)) == 0}
    splits = {"train": [], "val": []}

    for kid, kind, rel, odom in items:
        pts = sc.load_cloud(rel)
        xy = sc.project(odom)
        name = f"{kid:06d}_{kind}"
        kept, vis_fail, out_fov = 0, 0, 0
        lines = []
        for i in range(len(xy)):
            x, y = float(xy[i, 0]), float(xy[i, 1])
            zc = float(sc.z[i]) + CONE_DZ / 2.0          # 底 -> 中心 (KITTI 约定)
            if not in_range((x, y), zc):
                out_fov += 1
                continue
            if args.vis_check:
                n, ok = visible(pts, x, y, need=args.min_points)
                if not ok:
                    vis_fail += 1
                    continue
            yaw = float(sc.dims[i, 3])
            cname = "Cone" if args.merge_classes else CLASS_NAME[CLASS_MAP[sc.cls[i]]]
            lines.append(f"{cname} -1 -1 -10 "
                         f"{x:.4f} {y:.4f} {zc:.4f} {yaw:.4f} "
                         f"{CONE_DX:.2f} {CONE_DY:.2f} {CONE_DZ:.2f} -1 -1 -10 -1 -1 -1\n")
        pts.astype(np.float32).tofile(os.path.join(args.out, "velodyne", name + ".bin"))
        with open(os.path.join(args.out, "label_2", name + ".txt"), "w") as fh:
            fh.writelines(lines)
        split = "val" if kid in val_ids else "train"
        splits[split].append(name)
        stats.append((name, kid, kind, len(pts), len(lines), out_fov, vis_fail))

    for s, names in splits.items():
        with open(os.path.join(args.out, "ImageSets", s + ".txt"), "w") as fh:
            fh.write("\n".join(names) + "\n")

    n_box = sum(s[4] for s in stats)
    print(f"[out] {args.out}: frames={len(stats)} (train={len(splits['train'])}, val={len(splits['val'])})")
    print(f"[out] boxes={n_box}  avg={n_box/max(1,len(stats)):.2f}/frame  "
          f"out_of_fov={sum(s[5] for s in stats)}  vis_rejected={sum(s[6] for s in stats)}")
    with open(os.path.join(args.out, "stats.json"), "w") as fh:
        json.dump({"frames": len(stats), "boxes": n_box,
                   "train": len(splits["train"]), "val": len(splits["val"]),
                   "map_residual_m": sc.max_residual,
                   "per_frame": [{"name": s[0], "kid": s[1], "kind": s[2], "points": s[3],
                                  "boxes": s[4], "out_fov": s[5], "vis_rej": s[6]} for s in stats]},
                  fh, indent=1)


if __name__ == "__main__":
    main()
