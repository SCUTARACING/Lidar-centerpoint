#!/usr/bin/env python3
"""FSDS 多赛道自动采数: 沿中心线布点 -> 传送车辆 -> 采 AT128 点云 + 精确锥桶标签.

设计要点
--------
* 位姿采样而不是闭环驾驶: FSDS 会周期性覆盖 simSetVehiclePose, 但单次传送后
  等待 0.2-0.4 s 采一帧是稳定的; 这样能在一条赛道上均匀覆盖整圈视角,
  不会像简单循迹那样跑出赛道。
* 标签来自我们自己的地图 CSV (精确坐标), 不是裁判状态; 逐框统计框内点数,
  只有"点云里确实看得到"的锥桶才写入标签 (远处 0 点的锥桶不进入训练集,
  否则会造成不可学习的假负样本)。
* 强度通道: FSDS 只输出 xyz (其 LidarBase 的输出结构里连 intensity 占位都没有),
  这里按"距离衰减 + 入射角"合成强度 (AT128 是 0-255 反射强度)。
* 锥桶颜色/材质 (--num-classes 2): 真实 FSG 赛道上黄色小锥的反光条反射率明显低于蓝色
  锥桶 (实测 0-10 m 中位强度 19 vs 41, 且点云 z 分布更集中在下半部), 因此在合成强度里
  加类别相关的材质模型: 黄色整体增益 ~0.45 + 上部按高度概率丢点 (复现"反光条回波弱、
  锥体看起来更矮"的形态), 标签写成 Cone_Blue / Cone_Yellow 两类。
  单类模式 (默认) 保持原行为, 只写 Cone 且强度与颜色无关。
* 输出 KITTI 格式 + 每帧 meta (距离分层点数统计), 供训练/评估使用.

用法 (需先启动 FSDS 并加载对应地图):
  python3 pipeline/fsds_gen_dataset.py --map maps/racetrack_dataset/track3.csv \
      --centerline maps/racetrack_dataset/track3.centerline.npz \
      --out dataset_fsds_at128 --poses 180 --spacing 1.0
"""
import argparse
import json
import math
import os
import time

import numpy as np

try:
    from .mini_rpc import MiniRPC
except ImportError:  # 直接执行
    from mini_rpc import MiniRPC

CONE_DX, CONE_DY, CONE_DZ = 0.23, 0.23, 0.33
Z_MIN, Z_MAX = -0.55, -0.55 + CONE_DZ      # 仿真里地面在雷达系 z=-0.55


def quat_to_R(q):
    w, x, y, z = q["w_val"], q["x_val"], q["y_val"], q["z_val"]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def synth_intensity(p, pt_cls=None, yellow_gain=0.45, bg_gain=1.0, scale=1.0):
    """合成强度: 距离衰减 * 入射角余弦 (+ 可选锥桶颜色增益) + 噪声.

    pt_cls: (N,) 0=blue / 1=yellow / -1=非锥桶. 单类模式传 None, 等价于旧行为.
    """
    r = np.linalg.norm(p[:, :3], axis=1)
    cos_el = np.clip(p[:, 2] / np.maximum(r, 1e-3), -1, 1)  # 越向下越接近 -1
    # 反射率 ~ 1/r^2 的软衰减 + 表面入射角
    val = 255.0 * np.exp(-r / 90.0) * (0.75 + 0.25 * np.abs(cos_el))
    if pt_cls is not None:
        gain = np.full(len(val), bg_gain, np.float32)   # 地面/墙/大橙锥: 低反射率
        gain[pt_cls >= 0] = 1.0                         # 锥桶本体
        gain[pt_cls == 1] = yellow_gain                 # 黄色锥桶反光条反射率低
        val = val * gain
    val = val * scale
    rng = np.random.default_rng(1234)
    val = np.clip(val + rng.normal(0, 4.0, len(val)), 0, 255)
    return val.astype(np.float32)


def cone_points_mask(pts, x, y, above_ground=True):
    m = ((np.abs(pts[:, 0] - x) <= CONE_DX / 2 + 0.02) &
         (np.abs(pts[:, 1] - y) <= CONE_DY / 2 + 0.02))
    if above_ground:
        m &= pts[:, 2] > 0.05
    return m


def classify_points(pts, rel_cones):
    """按锥桶框把每个点标记成 0=blue / 1=yellow / -1=其他 (地面/墙/大橙锥)."""
    cls = np.full(len(pts), -1, np.int8)
    for x, y, c in rel_cones:
        cls[cone_points_mask(pts, x, y)] = c
    return cls


def yellow_band_mask(pts, cls, z0, z1, keep_high):
    """黄色锥桶上部的"低反射率反光条": 按高度给保留概率, 越往上越容易被丢掉."""
    p_keep = np.ones(len(pts), np.float32)
    up = (cls == 1) & (pts[:, 2] > z0)
    t = np.clip((pts[:, 2] - z0) / max(z1 - z0, 1e-6), 0.0, 1.0)
    p_keep[up] = 1.0 - (1.0 - keep_high) * t[up]
    return p_keep


def load_map(csv_path):
    """返回 (N,3) 地图坐标 与 (N,) 颜色 id (0=blue, 1=yellow).

    big_orange 是起终点大门, 不属于锥桶类, 不参与训练; 但会被当障碍物参与点云。
    """
    xy, colors = [], []
    for line in open(csv_path):
        p = line.strip().split(",")
        if not p or p[0] not in ("yellow", "blue"):
            continue
        xy.append([float(p[1]), float(p[2])])
        colors.append(1 if p[0] == "yellow" else 0)
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.c_[xy, np.zeros(len(xy))], np.asarray(colors, np.int32)


def ground_to_zero(pts):
    """把地面平面校正到 z=0 (与真实数据集/标签 z=0.165 的约定一致).

    FSDS 里雷达安装高度约 0.55 m 且有小俯仰, 地面点在雷达系 z≈-0.55 且随距离漂移;
    不校正会让远距离锥桶框混入地面点, 也会让高度回归目标错位。
    """
    band = (pts[:, 2] > -0.9) & (pts[:, 2] < -0.25)
    if band.sum() < 500:
        return pts - np.array([0, 0, -0.55], np.float32), (0.0, 0.0, -0.55)
    A = np.c_[pts[band, 0], pts[band, 1], np.ones(int(band.sum()))]
    coef, *_ = np.linalg.lstsq(A, pts[band, 2], rcond=None)
    z = pts[:, 2] - (pts[:, 0] * coef[0] + pts[:, 1] * coef[1] + coef[2])
    out = pts.copy()
    out[:, 2] = z
    return out, tuple(float(v) for v in coef)


def fov_cones(cones_w, colors, lidar_pose, args):
    """把锥桶变换到雷达系, 返回 (M,3) [x, y, color] 供点分类用."""
    P = np.array([lidar_pose["position"]["x_val"], lidar_pose["position"]["y_val"],
                  lidar_pose["position"]["z_val"]], float)
    R = quat_to_R(lidar_pose["orientation"])
    rel = (R.T @ (cones_w - P).T).T
    rng = np.linalg.norm(rel[:, :2], axis=1)
    az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    keep = ((rel[:, 0] > args.roi_x[0]) & (rel[:, 0] < args.roi_x[1]) &
            (np.abs(rel[:, 1]) < args.roi_y) & (rng < args.max_range) &
            (np.abs(az) < args.hfov / 2 + 3.0))
    return np.c_[rel[keep, :2], colors[keep]]


def label_frame(pts, cones_w, colors, lidar_pose, args):
    P = np.array([lidar_pose["position"]["x_val"], lidar_pose["position"]["y_val"],
                  lidar_pose["position"]["z_val"]], float)
    R = quat_to_R(lidar_pose["orientation"])
    rel = (R.T @ (cones_w - P).T).T
    rng = np.linalg.norm(rel[:, :2], axis=1)
    az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    in_roi = ((rel[:, 0] > args.roi_x[0]) & (rel[:, 0] < args.roi_x[1]) &
              (np.abs(rel[:, 1]) < args.roi_y) & (rng < args.max_range) &
              (np.abs(az) < args.hfov / 2 + 3.0))
    # 点云已在 main 里把地面平面校正到 z=0, 这里只需要抬离地面 5 cm 就算锥体点
    above_ground = pts[:, 2] > 0.05

    lines, boxes = [], []
    for k in np.where(in_roi)[0]:
        x, y, _ = rel[k]
        m = ((np.abs(pts[:, 0] - x) <= CONE_DX / 2 + 0.02) &
             (np.abs(pts[:, 1] - y) <= CONE_DY / 2 + 0.02) & above_ground)
        npts = int(m.sum())
        if npts < args.min_pts:
            continue
        if args.num_classes >= 2:
            cname = "Cone_Yellow" if int(colors[k]) == 1 else "Cone_Blue"
        else:
            cname = "Cone"
        lines.append(f"{cname} -1 -1 -10 {x:.4f} {y:.4f} {CONE_DZ / 2:.4f} 0.0000 "
                     f"{CONE_DX:.2f} {CONE_DY:.2f} {CONE_DZ:.2f} -1 -1 -10 -1 -1 -1\n")
        boxes.append({"range": round(float(rng[k]), 2), "npts": npts,
                      "cls": cname, "az": round(float(az[k]), 1)})
    return lines, boxes, int(in_roi.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--centerline", required=True)
    ap.add_argument("--out", default="dataset_fsds_at128")
    ap.add_argument("--poses", type=int, default=180)
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0, help="起始弧长 (m)")
    ap.add_argument("--lat", type=float, default=1.0, help="横向随机偏移幅度 (m)")
    ap.add_argument("--yaw-jitter", type=float, default=6.0, help="航向抖动 (deg)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wait", type=float, default=180.0)
    ap.add_argument("--settle", type=float, default=0.30)
    ap.add_argument("--max-range", type=float, default=75.0)
    ap.add_argument("--min-pts", type=int, default=1)
    ap.add_argument("--num-classes", type=int, default=1, choices=(1, 2),
                    help="1 = 单类 Cone (原行为); 2 = Cone_Blue/Cone_Yellow + 锥桶材质模型")
    ap.add_argument("--yellow-gain", type=float, default=0.45,
                    help="黄色锥桶相对蓝色的强度增益 (实测 0-10 m 中位 19 vs 41 ≈ 0.46)")
    ap.add_argument("--bg-gain", type=float, default=1.0,
                    help="地面/非锥桶点的反射率增益 (真实地面强度中位 ~1.4, 锥桶 ~41/19)")
    ap.add_argument("--intensity-scale", type=float, default=1.0,
                    help="写盘前整体强度缩放 (默认 1.0; 2 类数据用 0.227 对齐真实锥桶量级)")
    ap.add_argument("--yellow-taper-z0", type=float, default=0.10)
    ap.add_argument("--yellow-taper-z1", type=float, default=0.25)
    ap.add_argument("--yellow-taper-keep", type=float, default=0.62,
                    help="黄色锥桶上部 (z>z1) 的点保留概率 (反光条回波弱)")
    ap.add_argument("--hfov", type=float, default=120.0)
    ap.add_argument("--roi-x", type=float, nargs=2, default=(-0.5, 75.5))
    ap.add_argument("--roi-y", type=float, default=20.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=41451)
    args = ap.parse_args()

    cl = np.load(args.centerline)
    xy, cyaw, cs = cl["xy"], cl["yaw"], cl["s"]
    length = float(cs[-1])
    if args.spacing <= 0:
        args.spacing = length / max(args.poses, 1)
    cones_w, cone_colors = load_map(args.map)
    name = os.path.splitext(os.path.basename(args.map))[0]
    for sub in ("velodyne", "label_2", "meta"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    t0 = time.time()
    while True:
        try:
            rpc = MiniRPC(args.host, args.port, timeout=20)
            if rpc.call("ping"):
                break
        except Exception as e:  # noqa: BLE001
            if time.time() - t0 > args.wait:
                raise SystemExit(f"connect timeout: {e}")
            time.sleep(1.0)
    rpc.call("enableApiControl", True, "FSCar")
    rpc.call("setCarControls", {"throttle": 0.0, "steering": 0.0, "brake": 1.0,
                                "handbrake": True, "gear_immediate": True}, "FSCar")

    rng = np.random.default_rng(args.seed)
    frames = []
    for k in range(args.poses):
        s = (args.start + k * args.spacing) % max(length - 1.0, 1.0)
        j = int(np.argmin(np.abs(cs - s)))
        p = xy[j].astype(float)
        yaw = float(cyaw[j])
        # 横向偏移 (沿法向) + 航向抖动
        lat = float(rng.uniform(-args.lat, args.lat))
        nvec = np.array([-math.sin(yaw), math.cos(yaw)])
        p = p + lat * nvec
        yaw += math.radians(float(rng.uniform(-args.yaw_jitter, args.yaw_jitter)))
        pose = {
            "position": {"x_val": float(p[0]), "y_val": float(p[1]), "z_val": 0.35, "is_valid": True},
            "orientation": {"w_val": math.cos(yaw / 2), "x_val": 0.0, "y_val": 0.0,
                            "z_val": math.sin(yaw / 2), "is_valid": True},
        }
        try:
            rpc.call("simSetVehiclePose", pose, True, "FSCar")
        except Exception as e:  # noqa: BLE001
            print(f"[{k}] setpose err {e}")
            continue
        time.sleep(args.settle)
        try:
            ld = rpc.call("getLidarData", "Lidar1", "FSCar")
            pts = np.asarray(ld["point_cloud"], dtype=np.float32).reshape(-1, 3)
        except Exception as e:  # noqa: BLE001
            print(f"[{k}] lidar err {e}")
            continue
        if len(pts) < 1000:
            continue
        pts, plane = ground_to_zero(pts)
        if args.num_classes >= 2:
            rel_cones = fov_cones(cones_w, cone_colors, ld["pose"], args)
            pt_cls = classify_points(pts, rel_cones)
            if args.yellow_taper_keep < 1.0:
                p_keep = yellow_band_mask(pts, pt_cls, args.yellow_taper_z0,
                                          args.yellow_taper_z1, args.yellow_taper_keep)
                keep = rng.random(len(pts)) < p_keep
                pts, pt_cls = pts[keep], pt_cls[keep]
            intensity = synth_intensity(pts, pt_cls, args.yellow_gain,
                                        args.bg_gain, args.intensity_scale)
        else:
            pt_cls = None
            intensity = synth_intensity(pts, scale=args.intensity_scale)
        lines, boxes, n_roi = label_frame(pts, cones_w, cone_colors, ld["pose"], args)
        if not lines:
            continue
        out = np.c_[pts, intensity].astype(np.float32)
        fname = f"{name}_{k:04d}"
        out.tofile(os.path.join(args.out, "velodyne", fname + ".bin"))
        open(os.path.join(args.out, "label_2", fname + ".txt"), "w").writelines(lines)
        d = np.array([b["range"] for b in boxes]) if boxes else np.zeros(1)
        meta = {
            "frame": fname, "map": name, "track": name.split("_")[0], "variant": name,
            "n_points": int(len(out)), "n_boxes": len(boxes), "n_cones_in_roi": n_roi,
            "lat": round(lat, 2), "ground_plane": [round(v, 4) for v in plane],
            "dist": {"min": round(float(d.min()), 2), "max": round(float(d.max()), 2)},
            "range_hist": {f"{lo}-{hi}": int(((d >= lo) & (d < hi)).sum())
                           for lo, hi in ((0, 10), (10, 20), (20, 35), (35, 50), (50, 75))},
            "boxes": boxes,
        }
        json.dump(meta, open(os.path.join(args.out, "meta", fname + ".json"), "w"))
        frames.append(meta)
        if k % 20 == 0:
            print(f"[{name}] {k}/{args.poses} pts={len(out)} boxes={len(boxes)} "
                  f"far35={sum(b['range'] >= 35 for b in boxes)}", flush=True)

    json.dump({"map": name, "frames": frames, "poses": args.poses},
              open(os.path.join(args.out, f"{name}.summary.json"), "w"))
    n35 = sum(1 for f in frames for b in f["boxes"] if b["range"] >= 35)
    print(f"[done] {name}: {len(frames)} frames, {sum(len(f['boxes']) for f in frames)} boxes, "
          f"{n35} boxes >=35m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
