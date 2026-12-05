#!/usr/bin/env python3
"""驾驶 FSDS 车辆并采集「点云 + 真值锥桶标签」，输出与真实数据集同格式的 KITTI 数据。

FSDS 激光只有 xyz 三通道，这里补一列 0 作为 intensity 占位（与 centerpoint_trt 的 4 特征对齐）。
"""
import argparse, json, math, os, time
import numpy as np
from mini_rpc import MiniRPC

CONE = (0.23, 0.23, 0.33)


def quat_to_R(q):
    w, x, y, z = q['w_val'], q['x_val'], q['y_val'], q['z_val']
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_frames")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--throttle", type=float, default=0.18)
    ap.add_argument("--steer", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--steer-gain", type=float, default=0.0,
                    help=">0 时用前方锥桶中心做简易循迹控制")
    ap.add_argument("--steer-sign", type=float, default=1.0)
    ap.add_argument("--max-range", type=float, default=60.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=41451)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rpc = MiniRPC(args.host, args.port, timeout=30)
    rpc.call("enableApiControl", True, "FSCar")
    cones_w = np.array([[c['x'], c['y']] for c in rpc.call("getRefereeState")["cones"]], float) / 100.0
    cones_w[:, 1] *= -1.0                      # 世界 y 与真实车体系相反, 翻回来
    print(f"[gt] referee cones={len(cones_w)}")

    rpc.call("setCarControls", {"throttle": args.throttle, "steering": args.steer, "brake": 0.0,
                                "handbrake": False, "gear_immediate": True}, "FSCar")
    meta = {"frames": [], "lidar": "Lidar1", "note": "FSDS synthetic; intensity=0 placeholder"}
    saved = 0
    for i in range(args.frames):
        t0 = time.time()
        if args.steer_gain > 0:
            st0 = rpc.call("getCarState", "FSCar")["kinematics_estimated"]
            P0 = np.array([st0["position"]["x_val"], st0["position"]["y_val"], 0.0])
            R0 = quat_to_R(st0["orientation"])
            rel0 = (R0.T @ (np.c_[cones_w, np.zeros(len(cones_w))] - P0).T).T
            ahead = rel0[(rel0[:, 0] > 4) & (rel0[:, 0] < 22) & (np.abs(rel0[:, 1]) < 10)]
            if len(ahead):
                ty = float(np.median(ahead[:, 1]))
                steer = float(np.clip(args.steer_sign * args.steer_gain * ty, -0.6, 0.6))
                rpc.call("setCarControls", {"throttle": args.throttle, "steering": steer, "brake": 0.0,
                                            "handbrake": False, "gear_immediate": True}, "FSCar")
        d = rpc.call("getLidarData", "Lidar1", "FSCar")
        p = np.asarray(d["point_cloud"], dtype=np.float32).reshape(-1, 3)
        pose = d["pose"]
        P = np.array([pose["position"]["x_val"], pose["position"]["y_val"], pose["position"]["z_val"]])
        R = quat_to_R(pose["orientation"])
        st = rpc.call("getCarState", "FSCar")

        rel = (R.T @ (np.c_[cones_w, np.zeros(len(cones_w))] - P).T).T
        rel[:, 2] += P[2]                      # 地面 -> z≈0, 与真实数据一致
        xyz = p.copy()
        xyz[:, 2] += P[2]
        if len(xyz) and xyz[:, 2].min() < -1.0:      # 去掉打到地面以下/自车的异常点
            xyz = xyz[xyz[:, 2] > -1.0]

        # 可见性过滤 + ROI
        lines = []
        for (x, y, _z) in rel:
            r = math.hypot(x, y)
            if r > args.max_range:
                continue
            m = (np.abs(xyz[:, 0]-x) <= CONE[0]/2) & (np.abs(xyz[:, 1]-y) <= CONE[1]/2) & \
                (xyz[:, 2] >= -0.05) & (xyz[:, 2] <= CONE[2]+0.05)
            if m.sum() < 2:
                continue
            lines.append(f"Cone -1 -1 -10 {x:.4f} {y:.4f} {CONE[2]/2:.4f} 0.0000 "
                         f"{CONE[0]:.2f} {CONE[1]:.2f} {CONE[2]:.2f} -1 -1 -10 -1 -1 -1\n")
        name = f"{i:04d}"
        out = np.c_[xyz, np.zeros(len(xyz), np.float32)].astype(np.float32)
        out.tofile(os.path.join(args.out, name + ".bin"))
        open(os.path.join(args.out, name + ".txt"), "w").writelines(lines)
        meta["frames"].append({"name": name, "pts": int(len(out)), "boxes": len(lines),
                               "world": P.tolist(), "speed": float(st.get("speed", 0.0)) if isinstance(st, dict) else 0.0})
        saved += 1
        print(f"[{i:02d}] pts={len(out):6d} boxes={len(lines):2d} speed={st.get('speed',0):5.1f} "
              f"world=({P[0]:6.1f},{P[1]:6.1f})", flush=True)
        time.sleep(max(0.0, args.dt - (time.time()-t0)))
    rpc.call("setCarControls", {"throttle": 0.0, "steering": 0.0, "brake": 1.0,
                                "handbrake": True, "gear_immediate": True}, "FSCar")
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    print(f"[done] {saved} frames -> {args.out}")


if __name__ == "__main__":
    main()
