#!/usr/bin/env python3
"""LiDAR cone BEV layer for Foxglove.

Consumes the *existing* LiDAR detection topic
(``/perception/lidar/cone_detections_middle``) so it works with both the new
FSDS CenterPoint bridge and the original ``centerpoint_trt`` node.  It mirrors
the camera ``p7p_bev_viz`` layer:

* ``/perception/lidar/bev/markers``  coloured cones + outside distance labels,
  range rings and an ego marker;
* ``/perception/lidar/bev/compressed`` top-down JPEG with a legend, range
  rings and per-cone labels (this is what the Foxglove LiDAR panel shows);
* ``/perception/lidar/bev/summary`` JSON for the panel header.
"""

from __future__ import annotations

import copy
import json
import math
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

from fsd_common_msgs.msg import ConeDetections

COLOR_BGR = {
    "b": (255, 120, 40),
    "y": (40, 210, 255),
    "r": (40, 40, 230),
    "u": (185, 185, 185),
}
COLOR_RGB = {
    "b": (1.0, 0.35, 0.10),
    "y": (1.0, 0.85, 0.10),
    "r": (0.95, 0.15, 0.15),
    "u": (0.75, 0.75, 0.75),
}
COLOR_LABEL = {"b": "blue", "y": "yellow", "r": "red", "u": "unknown"}


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class LidarBevViz(Node):
    def __init__(self) -> None:
        super().__init__("lidar_bev_viz")
        self.declare_parameter("detections_topic", "/perception/lidar/cone_detections_middle")
        self.declare_parameter("markers_topic", "/perception/lidar/bev/markers")
        self.declare_parameter("image_topic", "/perception/lidar/bev/compressed")
        self.declare_parameter("summary_topic", "/perception/lidar/bev/summary")
        self.declare_parameter("target_frame", "rear_axle")
        self.declare_parameter("use_tf", True)
        self.declare_parameter("tf_timeout_s", 0.03)
        self.declare_parameter("max_range_m", 60.0)
        self.declare_parameter("meters_per_pixel", 0.10)
        self.declare_parameter("image_width_px", 720)
        self.declare_parameter("image_height_px", 720)
        self.declare_parameter("show_labels", True)
        self.declare_parameter("show_range_rings", True)
        self.declare_parameter("marker_size_m", 0.30)
        self.declare_parameter("label_scale_m", 0.7)
        self.declare_parameter("jpeg_quality", 85)
        self.declare_parameter("detail_topic", "/lidar_fsds/summary")

        self._target_frame = str(self.get_parameter("target_frame").value)
        self._use_tf = bool(self.get_parameter("use_tf").value)
        self._tf_timeout = Duration(seconds=float(self.get_parameter("tf_timeout_s").value))
        self._max_range = float(self.get_parameter("max_range_m").value)
        self._mpp = float(self.get_parameter("meters_per_pixel").value)
        self._width = int(self.get_parameter("image_width_px").value)
        self._height = int(self.get_parameter("image_height_px").value)
        self._show_labels = bool(self.get_parameter("show_labels").value)
        self._show_rings = bool(self.get_parameter("show_range_rings").value)
        self._marker_size = float(self.get_parameter("marker_size_m").value)
        self._label_scale = float(self.get_parameter("label_scale_m").value)
        self._quality = int(self.get_parameter("jpeg_quality").value)
        self._detail = {}
        self._last_count = 0
        self._last_log = 0.0
        self._frames = 0
        self._render_ms = 0.0

        qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._marker_pub = self.create_publisher(
            MarkerArray, str(self.get_parameter("markers_topic").value), qos)
        self._image_pub = self.create_publisher(
            CompressedImage, str(self.get_parameter("image_topic").value), qos)
        self._summary_pub = self.create_publisher(
            String, str(self.get_parameter("summary_topic").value), 10)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("detections_topic").value),
            self.on_detections, qos)
        self.create_subscription(String, str(self.get_parameter("detail_topic").value),
                                 self.on_detail, 10)
        if self._use_tf:
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self.get_logger().info(
            f"LiDAR BEV layer: detections={self.get_parameter('detections_topic').value} "
            f"target_frame={self._target_frame} range={self._max_range} m")

    def on_detail(self, msg: String) -> None:
        try:
            self._detail = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _to_target(self, cones: ConeDetections):
        frame = cones.header.frame_id or self._target_frame
        if not self._use_tf or frame == self._target_frame:
            return frame, [(c.position.x, c.position.y, c.position.z) for c in cones.cone_detections]
        try:
            transform = self._tf_buffer.lookup_transform(
                self._target_frame, frame, Time(), self._tf_timeout)
        except Exception as exc:
            self.get_logger().warn(
                f"no TF {self._target_frame}<-{frame}: {exc}; "
                f"using raw LiDAR-frame coordinates in {self._target_frame}",
                throttle_duration_sec=5.0)
            return self._target_frame, [
                (c.position.x, c.position.y, c.position.z)
                for c in cones.cone_detections
            ]
        points = []
        for cone in cones.cone_detections:
            source = Point(x=float(cone.position.x), y=float(cone.position.y), z=float(cone.position.z))
            stamped = PointStamped()
            stamped.header = copy.deepcopy(cones.header)
            stamped.point = source
            transformed = do_transform_point(stamped, transform)
            points.append((transformed.point.x, transformed.point.y, transformed.point.z))
        return self._target_frame, points

    def _publish_markers(self, header, frame, cones, points) -> None:
        markers = MarkerArray()
        clear = Marker()
        clear.header = copy.deepcopy(header)
        clear.header.frame_id = frame
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for index, (cone, (x, y, z)) in enumerate(zip(cones.cone_detections, points)):
            color = cone.color if cone.color in COLOR_RGB else "u"
            marker = Marker()
            marker.header = copy.deepcopy(header)
            marker.header.frame_id = frame
            marker.ns = "lidar_cones"
            marker.id = index
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = z
            marker.pose.orientation.w = 1.0
            marker.scale.x = self._marker_size
            marker.scale.y = self._marker_size
            marker.scale.z = 0.36
            marker.color.r, marker.color.g, marker.color.b = COLOR_RGB[color]
            marker.color.a = 0.9
            markers.markers.append(marker)

            if self._show_labels:
                label = Marker()
                label.header = copy.deepcopy(header)
                label.header.frame_id = frame
                label.ns = "lidar_labels"
                label.id = index
                label.type = Marker.TEXT_VIEW_FACING
                label.action = Marker.ADD
                label.pose.position.x = x
                label.pose.position.y = y - 0.55
                label.pose.position.z = z + 0.55
                label.pose.orientation.w = 1.0
                label.scale.z = self._label_scale
                label.color.r, label.color.g, label.color.b = COLOR_RGB[color]
                label.color.a = 0.95
                label.text = (
                    f"{COLOR_LABEL[color]} d={math.hypot(x, y):.1f}m "
                    f"c={cone.pose_confidence:.2f}")
                markers.markers.append(label)

        if self._show_rings:
            rings = Marker()
            rings.header = copy.deepcopy(header)
            rings.header.frame_id = frame
            rings.ns = "lidar_range_rings"
            rings.id = 0
            rings.type = Marker.LINE_LIST
            rings.action = Marker.ADD
            rings.scale.x = 0.02
            rings.color.r = 0.35
            rings.color.g = 0.65
            rings.color.b = 1.0
            rings.color.a = 0.45
            for radius in (5.0, 10.0, 20.0, 30.0, 45.0):
                if radius > self._max_range:
                    continue
                segments = 96
                for i in range(segments):
                    a0 = 2.0 * math.pi * i / segments
                    a1 = 2.0 * math.pi * (i + 1) / segments
                    rings.points.append(Point(x=radius * math.cos(a0), y=radius * math.sin(a0), z=0.02))
                    rings.points.append(Point(x=radius * math.cos(a1), y=radius * math.sin(a1), z=0.02))
            markers.markers.append(rings)

        ego = Marker()
        ego.header = copy.deepcopy(header)
        ego.header.frame_id = frame
        ego.ns = "lidar_ego"
        ego.id = 0
        ego.type = Marker.ARROW
        ego.action = Marker.ADD
        ego.pose.position.z = 0.1
        ego.pose.orientation.w = 1.0
        ego.scale.x = 0.9
        ego.scale.y = 0.16
        ego.scale.z = 0.16
        ego.color.r = 0.25
        ego.color.g = 0.9
        ego.color.b = 0.45
        ego.color.a = 0.95
        markers.markers.append(ego)
        self._marker_pub.publish(markers)

    def _render_image(self, cones, points, frame) -> np.ndarray:
        width, height = self._width, self._height
        image = np.full((height, width, 3), 18, dtype=np.uint8)
        cx = width // 2
        base = height - 40
        scale = 1.0 / self._mpp
        max_r = self._max_range

        # grid every 5 m
        grid = (48, 48, 48)
        for metres in range(5, int(max_r) + 1, 5):
            radius = int(metres * scale)
            if radius > height:
                break
            cv2.circle(image, (cx, base), radius, grid, 1)
        cv2.line(image, (cx, 0), (cx, height), (60, 60, 60), 1)
        cv2.line(image, (0, base), (width, base), (60, 60, 60), 1)
        cv2.putText(image, "x (forward)", (cx + 8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (150, 150, 150), 1, cv2.LINE_AA)
        for metres in (10, 20, 30, 50):
            if metres > max_r:
                continue
            y = base - int(metres * scale)
            if y < 0:
                continue
            cv2.putText(image, f"{metres}m", (cx + 6, y - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)

        counts = {"b": 0, "y": 0, "u": 0}
        for cone, (x, y, z) in zip(cones.cone_detections, points):
            color = cone.color if cone.color in COLOR_BGR else "u"
            counts[color] += 1
            px = int(cx - y * scale)
            py = int(base - x * scale)
            if not (0 <= px < width and 0 <= py < height):
                continue
            bgr = COLOR_BGR[color]
            radius = 5 if cone.pose_confidence >= 0.5 else 4
            cv2.circle(image, (px, py), radius, bgr, -1, cv2.LINE_AA)
            cv2.circle(image, (px, py), radius + 1, (15, 15, 15), 1, cv2.LINE_AA)
            if self._show_labels:
                text = f"{math.hypot(x, y):.1f}"
                cv2.putText(image, text, (px + 7, py - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, bgr, 1, cv2.LINE_AA)

        # ego marker
        cv2.rectangle(image, (cx - 7, base - 14), (cx + 7, base + 4), (60, 190, 110), -1)
        cv2.putText(image, "ego", (cx + 10, base - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (60, 190, 110), 1, cv2.LINE_AA)

        # header / legend
        if len(cones.cone_detections) == 0:
            cv2.putText(
                image,
                "No LiDAR detections in this bag",
                (width // 2 - 210, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (245, 190, 90),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                "recorded detections are empty / no /rslidar_points",
                (width // 2 - 250, height // 2 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (210, 160, 80),
                1,
                cv2.LINE_AA,
            )
        model = self._detail.get("model") or "lidar"
        thr = self._detail.get("score_threshold")
        header_text = f"{frame} | {model} | n={len(cones.cone_detections)}"
        if thr is not None:
            header_text += f" | thr={float(thr):.2f}"
        cv2.putText(image, header_text, (10, height - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (235, 235, 235), 1, cv2.LINE_AA)
        legend_y = 22
        for color, label in (("b", "blue"), ("y", "yellow"), ("u", "unknown")):
            cv2.circle(image, (width - 100, legend_y), 5, COLOR_BGR[color], -1, cv2.LINE_AA)
            cv2.putText(image, f"{label} {counts[color]}", (width - 88, legend_y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1, cv2.LINE_AA)
            legend_y += 18
        return image

    def on_detections(self, msg: ConeDetections) -> None:
        started = time.perf_counter()
        header = copy.deepcopy(msg.header)
        frame, points = self._to_target(msg)
        self._publish_markers(header, frame, msg, points)
        image = self._render_image(msg, points, frame)
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            out = CompressedImage()
            out.header = copy.deepcopy(header)
            out.header.frame_id = frame
            out.format = "jpeg"
            out.data = encoded.tobytes()
            self._image_pub.publish(out)
        self._frames += 1
        self._render_ms = (time.perf_counter() - started) * 1000.0
        counts = {"b": 0, "y": 0, "u": 0}
        for cone in msg.cone_detections:
            counts[cone.color if cone.color in counts else "u"] += 1
        self._last_count = len(msg.cone_detections)
        now = time.monotonic()
        if now - self._last_log > 5.0:
            self._last_log = now
            self.get_logger().info(
                f"BEV cones={self._last_count} b={counts['b']} y={counts['y']} "
                f"u={counts['u']} render={self._render_ms:.1f} ms frame={frame}")
        self._summary_pub.publish(
            String(
                data=json.dumps(
                    {
                        "frame_id": frame,
                        "detections": self._last_count,
                        "blue": counts["b"],
                        "yellow": counts["y"],
                        "unknown": counts["u"],
                        "render_ms": round(self._render_ms, 2),
                        "image_topic": self.get_parameter("image_topic").value,
                        "model": self._detail.get("model", ""),
                        "model_label": self._detail.get("model_label", ""),
                        "score_threshold": self._detail.get("score_threshold"),
                        "infer_ms": self._detail.get("infer_ms"),
                    },
                    ensure_ascii=False,
                )
            )
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarBevViz()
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
