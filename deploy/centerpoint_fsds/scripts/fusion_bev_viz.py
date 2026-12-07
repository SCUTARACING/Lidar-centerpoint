#!/usr/bin/env python3
"""Fusion view 2/2: LiDAR + camera P7P cones in a common BEV.

The node associates the LiDAR detections (FSDS CenterPoint, or the original
TRT model) with the camera P7P cones from
``/p7p/fused/cones`` (fallback: ``/p7p/<route>/cones``) using a greedy
nearest-neighbour gate with colour compatibility.  It publishes

* ``/fusion_visual/bev_markers``  MarkerArray: LiDAR cubes, P7P diamonds,
  association lines and residual labels;
* ``/fusion_visual/bev_fusion/compressed`` top-down JPEG (the "BEV" tab of the
  Foxglove fusion panel);
* ``/fusion_visual/summary`` JSON: LiDAR/camera/matched counts, match rate and
  mean XY residual for the panel header.

The camera-plane projection is handled by ``fusion_camera_projection.py``; the
two nodes share the same detection topics and calibration conventions.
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
from std_msgs.msg import Header, String
from tf2_geometry_msgs import do_transform_point
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

from fsd_common_msgs.msg import ConeDetections

COLOR_BGR = {
    "b": (255, 120, 40),
    "y": (40, 210, 255),
    "r": (40, 40, 230),
    "u": (190, 190, 190),
}
COLOR_RGB = {
    "b": (1.0, 0.35, 0.10),
    "y": (1.0, 0.85, 0.10),
    "r": (0.95, 0.15, 0.15),
    "u": (0.75, 0.75, 0.75),
}


def color_ok(first: str, second: str) -> bool:
    if first not in ("b", "y") or second not in ("b", "y"):
        return True
    return first == second


class FusionBevViz(Node):
    def __init__(self) -> None:
        super().__init__("fusion_bev_viz")
        self.declare_parameter("lidar_topic", "/perception/lidar/cone_detections_middle")
        self.declare_parameter("camera_topic", "/p7p/fused/cones")
        self.declare_parameter("camera_fallback_topic", "/p7p/auto/cones")
        self.declare_parameter("camera_fallback_topic_2", "/p7p/auto/cones_cam2")
        self.declare_parameter("markers_topic", "/fusion_visual/bev_markers")
        self.declare_parameter("image_topic", "/fusion_visual/bev_fusion/compressed")
        self.declare_parameter("summary_topic", "/fusion_visual/summary")
        self.declare_parameter("target_frame", "rear_axle")
        self.declare_parameter("use_tf", True)
        self.declare_parameter("tf_timeout_s", 0.03)
        self.declare_parameter("match_distance_m", 0.75)
        self.declare_parameter("max_message_age_s", 0.8)
        self.declare_parameter("max_range_m", 60.0)
        self.declare_parameter("meters_per_pixel", 0.10)
        self.declare_parameter("image_width_px", 760)
        self.declare_parameter("image_height_px", 760)
        self.declare_parameter("jpeg_quality", 85)
        self.declare_parameter("detail_topic", "/lidar_fsds/summary")

        self._target_frame = str(self.get_parameter("target_frame").value)
        self._use_tf = bool(self.get_parameter("use_tf").value)
        self._tf_timeout = Duration(seconds=float(self.get_parameter("tf_timeout_s").value))
        self._gate = float(self.get_parameter("match_distance_m").value)
        self._max_age = float(self.get_parameter("max_message_age_s").value)
        self._max_range = float(self.get_parameter("max_range_m").value)
        self._mpp = float(self.get_parameter("meters_per_pixel").value)
        self._width = int(self.get_parameter("image_width_px").value)
        self._height = int(self.get_parameter("image_height_px").value)
        self._quality = int(self.get_parameter("jpeg_quality").value)
        self._detail = {}

        self._lidar: ConeDetections | None = None
        self._lidar_recv = 0.0
        self._camera: ConeDetections | None = None
        self._camera_recv = 0.0
        self._camera_fallback: ConeDetections | None = None
        self._camera_fallback_recv = 0.0
        self._camera_fallback_2: ConeDetections | None = None
        self._camera_fallback_2_recv = 0.0
        self._frames = 0
        self._render_ms = 0.0
        self._stats = {}
        self._last_log = 0.0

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
            ConeDetections, str(self.get_parameter("lidar_topic").value), self.on_lidar, qos)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("camera_topic").value), self.on_camera, qos)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("camera_fallback_topic").value),
            self.on_camera_fallback, qos)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("camera_fallback_topic_2").value),
            self.on_camera_fallback_2, qos)
        self.create_subscription(String, str(self.get_parameter("detail_topic").value),
                                 self.on_detail, 10)
        if self._use_tf:
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self.create_timer(0.2, self.render)
        self.create_timer(0.5, self.publish_ego_if_idle)
        self.get_logger().info(
            f"fusion BEV: lidar={self.get_parameter('lidar_topic').value} "
            f"camera={self.get_parameter('camera_topic').value} gate={self._gate} m "
            f"frame={self._target_frame}")

    def publish_ego_if_idle(self) -> None:
        """Keep exactly one ego marker even when the bag has no LiDAR."""
        if (
            self._lidar is not None
            and time.monotonic() - self._lidar_recv <= self._max_age
        ):
            return
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self._target_frame
        markers = MarkerArray()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        ego = Marker()
        ego.header = header
        ego.ns = "fusion_ego"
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

    def on_detail(self, msg: String) -> None:
        try:
            self._detail = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def on_lidar(self, msg: ConeDetections) -> None:
        self._lidar = msg
        self._lidar_recv = time.monotonic()

    def on_camera(self, msg: ConeDetections) -> None:
        self._camera = msg
        self._camera_recv = time.monotonic()

    def on_camera_fallback(self, msg: ConeDetections) -> None:
        self._camera_fallback = msg
        self._camera_fallback_recv = time.monotonic()

    def on_camera_fallback_2(self, msg: ConeDetections) -> None:
        self._camera_fallback_2 = msg
        self._camera_fallback_2_recv = time.monotonic()

    def _to_target(self, cones: ConeDetections):
        frame = cones.header.frame_id or self._target_frame
        points = [(c.position.x, c.position.y, c.position.z) for c in cones.cone_detections]
        if not self._use_tf or frame == self._target_frame:
            return frame, points
        try:
            transform = self._tf_buffer.lookup_transform(
                self._target_frame, frame, Time(), self._tf_timeout)
        except Exception as exc:
            self.get_logger().warn(
                f"no TF {self._target_frame}<-{frame}: {exc}; "
                f"using raw LiDAR-frame coordinates in {self._target_frame}",
                throttle_duration_sec=5.0)
            return self._target_frame, points
        out = []
        for point in points:
            stamped = PointStamped()
            stamped.header = copy.deepcopy(cones.header)
            stamped.point = Point(x=float(point[0]), y=float(point[1]), z=float(point[2]))
            transformed = do_transform_point(stamped, transform)
            out.append((transformed.point.x, transformed.point.y, transformed.point.z))
        return self._target_frame, out

    def _active_camera(self):
        """Prefer cam1+cam2 fusion, fall back to the active route's cam1."""
        now = time.monotonic()
        if self._camera is not None and now - self._camera_recv <= self._max_age:
            return self._camera
        if (
            self._camera_fallback is not None
            and now - self._camera_fallback_recv <= self._max_age
        ):
            return self._camera_fallback
        if (
            self._camera_fallback_2 is not None
            and now - self._camera_fallback_2_recv <= self._max_age
        ):
            return self._camera_fallback_2
        return None

    def _associate(self, lidar_points, camera_points, camera_cones):
        candidates = []
        for i, first in enumerate(lidar_points):
            for j, second in enumerate(camera_points):
                distance = math.hypot(first[0] - second[0], first[1] - second[1])
                if distance > self._gate:
                    continue
                if not color_ok(
                    self._lidar.cone_detections[i].color,
                    camera_cones[j].color,
                ):
                    continue
                candidates.append((distance, i, j))
        candidates.sort()
        used_lidar = set()
        used_camera = set()
        matches = []
        for distance, i, j in candidates:
            if i in used_lidar or j in used_camera:
                continue
            used_lidar.add(i)
            used_camera.add(j)
            matches.append((i, j, distance))
        return matches, used_lidar, used_camera

    def render(self) -> None:
        if self._lidar is None:
            return
        now = time.monotonic()
        if now - self._lidar_recv > self._max_age:
            return
        camera_msg = self._active_camera()
        has_camera = camera_msg is not None
        frame, lidar_points = self._to_target(self._lidar)
        camera_points = []
        if has_camera:
            camera_frame, camera_points = self._to_target(camera_msg)
        else:
            camera_frame = frame

        matches, used_lidar, used_camera = (
            self._associate(lidar_points, camera_points, camera_msg.cone_detections)
            if has_camera
            else ([], set(), set())
        )
        residuals = [distance for _, _, distance in matches]
        stats = {
            "lidar": len(lidar_points),
            "camera": len(camera_points),
            "matched": len(matches),
            "lidar_only": len(lidar_points) - len(matches),
            "camera_only": len(camera_points) - len(matches),
            "match_rate": round(len(matches) / max(1, len(lidar_points)), 3),
            "residual_mean_m": round(float(np.mean(residuals)), 3) if residuals else None,
            "residual_p95_m": round(float(np.percentile(residuals, 95)), 3) if residuals else None,
            "gate_m": self._gate,
        }
        self._stats = stats
        started = time.perf_counter()
        header = copy.deepcopy(self._lidar.header)
        self._publish_markers(header, frame, lidar_points, camera_points,
                              matches, used_lidar, used_camera, camera_msg)
        image = self._render_image(lidar_points, camera_points, matches, used_lidar,
                                   used_camera, frame, stats)
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            message = CompressedImage()
            message.header = copy.deepcopy(header)
            message.header.frame_id = frame
            message.format = "jpeg"
            message.data = encoded.tobytes()
            self._image_pub.publish(message)
        self._frames += 1
        self._render_ms = (time.perf_counter() - started) * 1000.0
        self._summary_pub.publish(
            String(
                data=json.dumps(
                    dict(
                        stats,
                        frame_id=frame,
                        frames=self._frames,
                        render_ms=round(self._render_ms, 2),
                        lidar_frame=header.frame_id,
                        camera_frame=camera_frame,
                        model=self._detail.get("model", ""),
                        model_label=self._detail.get("model_label", ""),
                        score_threshold=self._detail.get("score_threshold"),
                    ),
                    ensure_ascii=False,
                )
            )
        )
        if now - self._last_log > 5.0:
            self._last_log = now
            self.get_logger().info(
                f"fusion BEV: lidar={stats['lidar']} camera={stats['camera']} "
                f"matched={stats['matched']} residual={stats['residual_mean_m']} m "
                f"render={self._render_ms:.1f} ms")

    def _publish_markers(self, header, frame, lidar_points, camera_points, matches,
                         used_lidar, used_camera, camera_msg) -> None:
        markers = MarkerArray()
        clear = Marker()
        clear.header = copy.deepcopy(header)
        clear.header.frame_id = frame
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        for index, (point, cone) in enumerate(
                zip(lidar_points, self._lidar.cone_detections)):
            color = cone.color if cone.color in COLOR_RGB else "u"
            marker = Marker()
            marker.header = copy.deepcopy(header)
            marker.header.frame_id = frame
            marker.ns = "fusion_lidar"
            marker.id = index
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = point
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = 0.30
            marker.scale.z = 0.36
            marker.color.r, marker.color.g, marker.color.b = COLOR_RGB[color]
            marker.color.a = 0.9
            markers.markers.append(marker)

        for index, (point, cone) in enumerate(
                zip(camera_points, camera_msg.cone_detections if camera_msg else [])):
            matched = index in used_camera
            marker = Marker()
            marker.header = copy.deepcopy(header)
            marker.header.frame_id = frame
            marker.ns = "fusion_camera"
            marker.id = index
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = point
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = 0.20
            marker.scale.z = 0.20
            if matched:
                marker.color.r, marker.color.g, marker.color.b = (0.2, 0.95, 0.55)
            else:
                marker.color.r, marker.color.g, marker.color.b = (0.2, 0.8, 1.0)
            marker.color.a = 0.55
            markers.markers.append(marker)

        links = Marker()
        links.header = copy.deepcopy(header)
        links.header.frame_id = frame
        links.ns = "fusion_links"
        links.id = 0
        links.type = Marker.LINE_LIST
        links.action = Marker.ADD
        links.scale.x = 0.03
        links.color.r, links.color.g, links.color.b, links.color.a = 0.2, 0.95, 0.55, 0.9
        for i, j, _ in matches:
            first = lidar_points[i]
            second = camera_points[j]
            links.points.append(Point(x=first[0], y=first[1], z=first[2]))
            links.points.append(Point(x=second[0], y=second[1], z=second[2]))
        markers.markers.append(links)

        for index, (i, j, distance) in enumerate(matches):
            label = Marker()
            label.header = copy.deepcopy(header)
            label.header.frame_id = frame
            label.ns = "fusion_labels"
            label.id = index
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            x, y, z = lidar_points[i]
            label.pose.position.x, label.pose.position.y, label.pose.position.z = x, y, z + 0.65
            label.pose.orientation.w = 1.0
            label.scale.z = 0.42
            label.color.r, label.color.g, label.color.b, label.color.a = 0.2, 0.95, 0.55, 1.0
            label.text = f"F {distance:.2f}m"
            markers.markers.append(label)

        # Ego indicator: the fusion layout uses a fixed world frame, so this
        # arrow is transformed through TF and moves with the vehicle even when
        # the bag has no /control/car_box or /visualization/slam/vehicle_pose.
        ego = Marker()
        ego.header = copy.deepcopy(header)
        ego.header.frame_id = frame
        ego.ns = "fusion_ego"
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

    def _render_image(self, lidar_points, camera_points, matches, used_lidar, used_camera,
                      frame, stats) -> np.ndarray:
        width, height = self._width, self._height
        image = np.full((height, width, 3), 18, dtype=np.uint8)
        cx = width // 2
        base = height - 46
        scale = 1.0 / self._mpp
        for metres in range(5, int(self._max_range) + 1, 5):
            radius = int(metres * scale)
            if radius > height:
                break
            cv2.circle(image, (cx, base), radius, (48, 48, 48), 1)
        cv2.line(image, (cx, 0), (cx, height), (60, 60, 60), 1)
        cv2.line(image, (0, base), (width, base), (60, 60, 60), 1)
        for metres in (10, 20, 30, 50):
            if metres > self._max_range:
                continue
            y = base - int(metres * scale)
            if y >= 0:
                cv2.putText(image, f"{metres}m", (cx + 6, y - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)

        def project(point):
            # ROS +y is left; image +x is right, so flip y to keep the BEV
            # view handedness identical to the 3D panel.
            return int(cx - point[1] * scale), int(base - point[0] * scale)

        for i, point in enumerate(lidar_points):
            if i in used_lidar:
                continue
            px, py = project(point)
            color = self._lidar.cone_detections[i].color
            bgr = COLOR_BGR.get(color, COLOR_BGR["u"])
            cv2.circle(image, (px, py), 5, bgr, -1, cv2.LINE_AA)
            if 0 <= px < width and 0 <= py < height:
                cv2.putText(image, f"{math.hypot(point[0], point[1]):.1f}", (px + 6, py - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, bgr, 1, cv2.LINE_AA)

        for j, point in enumerate(camera_points):
            if j in used_camera:
                continue
            px, py = project(point)
            cv2.drawMarker(image, (px, py), (255, 210, 60), cv2.MARKER_DIAMOND, 9, 1,
                           cv2.LINE_AA)

        for i, j, distance in matches:
            px0, py0 = project(lidar_points[i])
            px1, py1 = project(camera_points[j])
            cv2.line(image, (px0, py0), (px1, py1), (90, 240, 140), 1, cv2.LINE_AA)
            cv2.circle(image, (px0, py0), 6, (90, 240, 140), -1, cv2.LINE_AA)
            cv2.circle(image, (px0, py0), 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(image, f"{distance:.2f}", (px0 + 7, py0 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90, 240, 140), 1, cv2.LINE_AA)

        cv2.rectangle(image, (cx - 7, base - 14), (cx + 7, base + 4), (60, 190, 110), -1)

        title = (
            f"BEV fusion | L={stats['lidar']} C={stats['camera']} "
            f"M={stats['matched']} ({stats['match_rate'] * 100:.0f}%)")
        cv2.putText(image, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (240, 240, 240), 1, cv2.LINE_AA)
        residual = stats["residual_mean_m"]
        subtitle = (
            f"residual mean={residual:.2f} m | gate={stats['gate_m']:.2f} m | {frame}"
            if residual is not None
            else f"no matched pair | gate={stats['gate_m']:.2f} m | {frame}")
        cv2.putText(image, subtitle, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                    (200, 200, 200), 1, cv2.LINE_AA)
        if stats["lidar"] == 0:
            cv2.putText(image, "NO LIDAR INPUT (camera P7P only)",
                        (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (90, 190, 245), 1, cv2.LINE_AA)

        legend = (("lidar", COLOR_BGR["u"]), ("P7P", (255, 210, 60)), ("fused", (90, 240, 140)))
        for index, (text, color) in enumerate(legend):
            y = height - 26 + index * 0
            x = 12 + index * 110
            cv2.circle(image, (x, y), 5, color, -1, cv2.LINE_AA)
            cv2.putText(image, text, (x + 9, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (225, 225, 225), 1, cv2.LINE_AA)
        return image


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FusionBevViz()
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
