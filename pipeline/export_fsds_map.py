#!/usr/bin/env python3
"""把 cfs_vargarda8 的静态锥桶地图导出成 FSDS custom map CSV.

FSDS 通过 `-CustomMapPath=<csv>` 直接把整张锥桶地图生成到仿真世界里,
因此仿真赛道与真实数据集**几何一致**, 可用于生成同分布的有标注激光点云.
"""
import argparse, json, os
import numpy as np
from build_expanded_dataset import VargardaScene, CLASS_NAME

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data")
    ap.add_argument("--out", default="maps/vargarda8_custom.csv")
    args = ap.parse_args()
    sc = VargardaScene(args.src)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    xy = sc.project(sc.frames[0]["odom"])       # 第 0 帧车体系 = 仿真世界坐标
    lines = []
    for i, (x, y) in enumerate(xy):
        tag = "blue" if CLASS_NAME[0] == sc.cls[i] else "yellow"
        lines.append(f"{tag},{x:.4f},{y:.4f},0.0,0.0,0.0,0.0")
    # FSDS 需要 2 或 4 个大橙锥来定义起终点线
    lines.append("big_orange,2.0,-8.0,0.0,0.0,0.0,0.0")
    lines.append("big_orange,2.0,8.0,0.0,0.0,0.0,0.0")
    open(args.out, "w").write("\n".join(lines) + "\n")
    print(f"[map] {len(lines)} cones -> {args.out} (blue={sc.cls.count('Cone_Blue')}, yellow={sc.cls.count('Cone_Yellow')})")

if __name__ == "__main__":
    main()
