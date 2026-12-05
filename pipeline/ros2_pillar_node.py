#!/usr/bin/env python3
"""ROS 2 节点：订阅 PointCloud2，用 pillar 权重检测锥桶并发布 Foxglove 可看的 MarkerArray.

用法（需要 ROS 2 Jazzy + 带 torch 的 python）::

  PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages \
  LD_LIBRARY_PATH=/opt/ros/jazzy/lib:$LD_LIBRARY_PATH \
  ~/venvs/cp50/bin/python pipeline/ros2_pillar_node.py \
      --ckpt runs/pillar_v2c/best.pth --thr 0.35 --device cuda:1

发布:
  /perception/lidar/pillar/markers   visualization_msgs/MarkerArray（锥桶柱体，蓝/黄）
  /perception/lidar/pillar/summary   std_msgs/String（JSON: 帧号/耗时/框数）

订阅:
  /rslidar_points (sensor_msgs/PointCloud2，字段需含 x,y,z,intensity)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

import torch

from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.scn_centerpoint import CPConfig, decode, postprocess

BLUE = (0.12, 0.47, 0.71)
YELLOW = (0.98, 0.82, 0.13)


def cloud_to_numpy(msg):
    """PointCloud2 -> (N,4) float32 [x,y,z,intensity]（按字段名取，缺失补 0）."""
    names = [f.name for f in msg.fields]
    if not {"x", "y", "z"}.issubset(names):
        return np.zeros((0, 4), np.float32)
    # PointCloud2 field datatypes: 1 INT8 2 UINT8 3 INT16 4 UINT16 5 INT32
    # 6 UINT32 7 FLOAT32 8 FLOAT64
    TYPE = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    dt = [(f.name, "<" + TYPE.get(f.datatype, "f4")) for f in msg.fields]
    n = msg.width * msg.height
    arr = np.frombuffer(msg.data, dtype=np.dtype(dt), count=n)
    out = np.zeros((n, 4), np.float32)
    for i, k in enumerate(("x", "y", "z")):
        out[:, i] = arr[k].astype(np.float32)
    if "intensity" in names:
        out[:, 3] = arr["intensity"].astype(np.float32)
    elif "i" in names:
        out[:, 3] = arr["i"].astype(np.float32)
    return out


class PillarNode(Node):
    def __init__(self, args):
        super().__init__("pillar_detector")
        self.args = args
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ncls = int((ck.get("cfg") or {}).get("num_classes", 1))
        cfg = PillarConfig if ncls == 1 else type("CfgP", (PillarConfig,), {"num_classes": ncls})
        self.cfg = cfg
        self.net = CenterPointPillar(cfg)
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.device = args.device if torch.cuda.is_available() else "cpu"
        self.net.to(self.device)
        self.thr = args.thr
        self.frame_no = 0
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(PointCloud2, args.topic, self.callback, qos)
        self.pub = self.create_publisher(MarkerArray, args.marker_topic, 5)
        self.pub_sum = self.create_publisher(String, args.summary_topic, 5)
        self.ctx = type("CfgLow", (cfg,), {"score_threshold": 0.02})
        self.get_logger().info(
            f"pillar node ready: ckpt={args.ckpt} ncls={ncls} thr={args.thr} "
            f"device={self.device} topic={args.topic}")

    @torch.no_grad()
    def callback(self, msg):
        t0 = time.time()
        pts = cloud_to_numpy(msg)
        if len(pts) == 0:
            return
        frame = msg.header.frame_id or self.args.frame
        x = torch.from_numpy(pts).to(self.device)
        out = self.net([x], 1)
        pred = postprocess(decode(out, self.ctx)[0], self.ctx)
        if len(pred):
            pred = pred[pred[:, 8] >= self.thr]
        self.frame_no += 1
        ma = MarkerArray()
        clear = Marker()
        clear.header.frame_id = frame
        clear.header.stamp = msg.header.stamp
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for i, b in enumerate(pred):
            m = Marker()
            m.header.frame_id = frame
            m.header.stamp = msg.header.stamp
            m.ns = "cones"
            m.id = i
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = float(b[0])
            m.pose.position.y = float(b[1])
            m.pose.position.z = float(b[2]) + 0.16
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.23
            m.scale.z = 0.33
            cls = int(b[7])
            r, g, bl = BLUE if cls == 0 else YELLOW
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, bl, 0.9
            ma.markers.append(m)
        self.pub.publish(ma)
        s = String()
        s.data = json.dumps({"frame": self.frame_no, "n": int(len(pred)),
                             "ms": round((time.time() - t0) * 1000, 1),
                             "yaw": [float(v) for v in pred[:, 6][:5]]})
        self.pub_sum.publish(s)
        if self.frame_no % 10 == 0:
            self.get_logger().info(
                f"frame {self.frame_no}: {len(pred)} cones, {(time.time()-t0)*1000:.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/pillar_v2c/best.pth")
    ap.add_argument("--topic", default="/rslidar_points")
    ap.add_argument("--marker-topic", default="/perception/lidar/pillar/markers")
    ap.add_argument("--summary-topic", default="/perception/lidar/pillar/summary")
    ap.add_argument("--frame", default="rslidar")
    ap.add_argument("--thr", type=float, default=0.35)
    ap.add_argument("--device", default="cuda:1")
    args, _ = ap.parse_known_args()
    rclpy.init()
    node = PillarNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
