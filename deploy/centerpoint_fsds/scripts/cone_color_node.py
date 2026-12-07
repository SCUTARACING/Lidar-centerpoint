#!/usr/bin/env python3
"""LiDAR cone colour perception node.

The deployed ``centerpoint_trt`` pipeline had no colour at all: every cone was
published with ``color = "u"``.  The FSDS 2-class model (``scn_color_fsg``)
already predicts blue/yellow, but a single-class model (``scn_v2``, the best
detection model) has no colour head.  This node is the LiDAR counterpart of the
camera-side colour handling:

* ``class``     trust the model class (2-class checkpoints);
* ``intensity`` derive the colour from the cone's reflectivity profile.  FSG
  cones are built from four material bands: blue cones have a bright white
  band, yellow cones a dark black band.  Inside a detection box the ratio
  ``p90(intensity) / median(intensity)`` is ~2 for blue and ~1.1 for yellow in
  the FSDS data (and the real AT128 data shows the same ordering), so a
  threshold on that ratio is a sensor-agnostic fallback;
* ``auto``      keep a valid model colour and use the intensity cue only when
  the model colour is unknown (the default; works for both checkpoints).

It republishes on the **existing** LiDAR topic names
(``/perception/lidar/cone_detections_middle`` and
``/perception/lidar/cone_detections``) so ``lidar_visual``, ``cone_tracker`` and
``3_fusion`` need no changes.
"""

from __future__ import annotations

import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from fsd_common_msgs.msg import Cone, ConeDetections

from centerpoint_bridge import _decode_cloud


class ConeColorNode(Node):
    def __init__(self) -> None:
        super().__init__("cone_color_node")
        self.declare_parameter("detections_in", "/perception/lidar/cone_detections_fsds_raw")
        self.declare_parameter(
            "detections_out",
            ["/perception/lidar/cone_detections_middle", "/perception/lidar/cone_detections"],
        )
        self.declare_parameter("cloud_topic", "/rslidar_points")
        self.declare_parameter("color_mode", "auto")  # auto | class | intensity
        self.declare_parameter("stripe_ratio_threshold", 1.5)
        self.declare_parameter("min_points_for_color", 3)
        self.declare_parameter("max_range_for_intensity_m", 35.0)
        self.declare_parameter("yellow_max_range_m", 25.0)
        self.declare_parameter("color_confidence_scale", 0.8)
        self.declare_parameter("summary_topic", "/lidar_fsds/color_summary")
        self.declare_parameter("cloud_max_age_s", 1.0)

        self._mode = str(self.get_parameter("color_mode").value)
        self._threshold = float(self.get_parameter("stripe_ratio_threshold").value)
        self._min_points = int(self.get_parameter("min_points_for_color").value)
        self._max_range = float(self.get_parameter("max_range_for_intensity_m").value)
        self._yellow_max_range = float(self.get_parameter("yellow_max_range_m").value)
        self._confidence_scale = float(self.get_parameter("color_confidence_scale").value)
        self._max_age = float(self.get_parameter("cloud_max_age_s").value)

        self._cloud: np.ndarray | None = None
        self._cloud_stamp = 0.0
        self._cloud_recv = 0.0
        self._frames = 0
        self._counts = {"b": 0, "y": 0, "u": 0}
        self._inferred = 0
        self._last_log = 0.0

        qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._out_pubs = [
            self.create_publisher(ConeDetections, topic, qos)
            for topic in self.get_parameter("detections_out").value
        ]
        self._summary_pub = self.create_publisher(
            String, str(self.get_parameter("summary_topic").value), 10)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("detections_in").value),
            self.on_detections, qos)
        self.create_subscription(
            PointCloud2, str(self.get_parameter("cloud_topic").value), self.on_cloud, qos)
        self.create_subscription(String, "/lidar_fsds/color_mode", self.on_mode, 10)
        self.create_timer(0.5, self.publish_summary)
        self.get_logger().info(
            f"cone colour node: mode={self._mode} threshold={self._threshold} "
            f"out={self.get_parameter('detections_out').value}")

    def on_mode(self, msg: String) -> None:
        mode = msg.data.strip().lower()
        if mode in ("auto", "class", "intensity"):
            self._mode = mode
            self.get_logger().info(f"colour mode -> {mode}")

    def on_cloud(self, msg: PointCloud2) -> None:
        try:
            self._cloud = _decode_cloud(msg)
            stamp = msg.header.stamp
            self._cloud_stamp = float(stamp.sec) + float(stamp.nanosec) * 1e-9
            self._cloud_recv = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f"failed to decode cloud: {exc}", throttle_duration_sec=2.0)

    def _intensity_color(self, cone: Cone) -> tuple[str, float]:
        if self._cloud is None:
            return "u", 0.0
        if time.monotonic() - self._cloud_recv > self._max_age:
            return "u", 0.0
        points = self._cloud
        x, y, z = cone.position.x, cone.position.y, cone.position.z
        rng = float(np.hypot(x, y))
        if rng > self._max_range:
            return "u", 0.0
        # The model's z is the box centre and the cone is ~0.33 m tall; use a
        # slightly generous window so the bright band is not clipped.
        half_x = 0.30
        half_y = 0.30
        half_z = 0.30
        mask = (
            (np.abs(points[:, 0] - x) <= half_x)
            & (np.abs(points[:, 1] - y) <= half_y)
            & (np.abs(points[:, 2] - z) <= half_z)
        )
        values = points[mask, 3]
        values = values[np.isfinite(values)]
        if len(values) < self._min_points:
            return "u", 0.0
        median = float(np.median(values))
        p90 = float(np.percentile(values, 90))
        if median <= 1e-6:
            return "u", 0.0
        ratio = p90 / median
        if ratio >= self._threshold:
            confidence = min(0.99, 0.5 + (ratio - self._threshold) * 0.4)
            return "b", confidence
        # Beyond ~25 m the white/black stripe signal collapses to 1–3 points;
        # declaring "yellow" there is a coin flip, so keep it unknown.
        if rng > self._yellow_max_range:
            return "u", 0.0
        confidence = min(0.99, 0.5 + (self._threshold - ratio) * 0.4)
        return "y", confidence

    def on_detections(self, msg: ConeDetections) -> None:
        out = ConeDetections()
        out.header = msg.header
        counts = {"b": 0, "y": 0, "u": 0}
        inferred = 0
        for source in msg.cone_detections:
            cone = Cone()
            cone.position = source.position
            cone.pose_confidence = source.pose_confidence
            cone.color = source.color
            cone.color_confidence = source.color_confidence
            need_guess = self._mode == "intensity" or (
                self._mode == "auto" and cone.color not in ("b", "y")
            )
            if need_guess:
                color, confidence = self._intensity_color(cone)
                inferred += 1
                if color in ("b", "y"):
                    cone.color = color
                    cone.color_confidence = max(
                        cone.color_confidence, confidence * self._confidence_scale)
            counts[cone.color if cone.color in counts else "u"] += 1
            out.cone_detections.append(cone)
        for publisher in self._out_pubs:
            publisher.publish(out)
        self._frames += 1
        self._counts = counts
        self._inferred = inferred
        now = time.monotonic()
        if now - self._last_log > 5.0:
            self._last_log = now
            self.get_logger().info(
                f"colour: b={counts['b']} y={counts['y']} u={counts['u']} "
                f"(intensity guesses={inferred}, mode={self._mode})")

    def publish_summary(self) -> None:
        self._summary_pub.publish(
            String(
                data=json.dumps(
                    {
                        "mode": self._mode,
                        "frames": self._frames,
                        "blue": self._counts.get("b", 0),
                        "yellow": self._counts.get("y", 0),
                        "unknown": self._counts.get("u", 0),
                        "inferred": self._inferred,
                        "stripe_ratio_threshold": self._threshold,
                    },
                    ensure_ascii=False,
                )
            )
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ConeColorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
