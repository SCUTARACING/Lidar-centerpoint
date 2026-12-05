#!/usr/bin/env python3
"""连接 FSDS (AirSim RPC), 采集激光雷达点云 + 裁判真值锥桶, 保存为 npy/json.

用法: python3 pipeline/fsds_capture.py --out sim_capture --frames 20
"""
import argparse, json, os, time
import numpy as np
from mini_rpc import MiniRPC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=41451)
    ap.add_argument("--out", default="sim_capture")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--wait", type=float, default=120.0)
    ap.add_argument("--lidar", default="Lidar1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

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
    print(f"[rpc] connected after {time.time()-t0:.1f}s")

    rpc.call("enableApiControl", True, "FSCar")
    state = rpc.call("getCarState", "FSCar")
    print("[car] keys:", sorted(state.keys())[:12])

    cones = None
    try:
        ref = rpc.call("getRefereeState")
        cones = ref.get("cones", [])
        print(f"[referee] cones={len(cones)} sample={cones[:2]}")
        json.dump(ref, open(os.path.join(args.out, "referee.json"), "w"), indent=1, default=str)
    except Exception as e:  # noqa: BLE001
        print("[referee] unavailable:", e)

    meta = {"frames": [], "lidar": args.lidar}
    ok = 0
    for i in range(args.frames):
        try:
            ld = rpc.call("getLidarData", args.lidar, "FSCar")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}] lidar error: {e}")
            break
        pts = np.asarray(ld.get("point_cloud", []), dtype=np.float32).reshape(-1, 3)
        pose = ld.get("pose", {})
        fn = f"{i:04d}.npy"
        np.save(os.path.join(args.out, fn), pts)
        meta["frames"].append({"file": fn, "n": int(len(pts)),
                               "ts": int(ld.get("time_stamp", 0)),
                               "pose": pose,
                               "car": {k: v for k, v in rpc.call("getCarState", "FSCar").items()
                                       if k in ("speed", "position", "kinematics_estimated")}})
        ok += 1
        print(f"[{i}] n={len(pts):6d} z[{pts[:,2].min() if len(pts) else 0:.2f},"
              f"{pts[:,2].max() if len(pts) else 0:.2f}]")
        time.sleep(0.2)
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1, default=str)
    print(f"[done] saved {ok} frames -> {args.out}")


if __name__ == "__main__":
    main()
