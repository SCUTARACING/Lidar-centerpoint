#!/usr/bin/env python3
"""Fusion view 1/2: project LiDAR cones onto the camera image plane.

This node is deliberately a *visualisation* node: the fusion association itself
stays in ``3_fusion``.  It takes the LiDAR detections (new FSDS CenterPoint
model or the original TRT model, same topic/message) and the camera stream,
projects every cone with the calibrated ``K [R|t]`` and draws

* a colour-coded box sized by the physical cone dimensions and range,
* the cone colour / range / score,
* optionally the camera detector's own 2-D boxes (when the bag contains
  ``/perception/camera/cone_detections_cam*``).

Outputs (per camera)::

    /fusion_visual/camera_projection/cam1            sensor_msgs/Image
    /fusion_visual/camera_projection/cam1/compressed sensor_msgs/CompressedImage
    /fusion_visual/camera_projection/summary         std_msgs/String (JSON)

Two instances are started by the launch file: ``camera_role:=right`` (cam1) and
``camera_role:=left`` (cam2), using the same calibration file as ``3_fusion``.
"""

from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String
import yaml

from fsd_common_msgs.msg import ConeDetections, YoloConeDetections

HERE = os.path.dirname(os.path.abspath(__file__))


def _default_camera_config() -> str:
    candidates = [os.path.join(os.path.dirname(HERE), "config", "camera_config.yaml")]
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.insert(
            0,
            os.path.join(
                get_package_share_directory("centerpoint_fsds"), "config", "camera_config.yaml"),
        )
    except Exception:
        pass
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return candidates[-1]


DEFAULT_CAMERA_CONFIG = _default_camera_config()

COLOR_BGR = {
    "b": (255, 120, 40),
    "y": (40, 210, 255),
    "r": (40, 40, 230),
    "u": (200, 200, 200),
}


def load_calibration(path: str, role: str):
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    parameters = document.get("/**", {}).get("ros__parameters", document)
    suffix = "right" if role == "right" else "left"
    intrinsic = np.asarray(parameters[f"intrinsic_matrix_{suffix}"], dtype=np.float64)
    extrinsic = np.asarray(parameters[f"extrinsic_matrix_{suffix}"], dtype=np.float64)
    if intrinsic.size != 9 or extrinsic.size != 12:
        raise ValueError("camera calibration must have 9 intrinsic and 12 extrinsic values")
    width = int(parameters.get("camera_width", 1624))
    height = int(parameters.get("camera_height", 620))
    return intrinsic.reshape(3, 3), extrinsic.reshape(3, 4), width, height


class FusionCameraProjection(Node):
    def __init__(self) -> None:
        super().__init__("fusion_camera_projection")
        self.declare_parameter("camera_role", "right")
        self.declare_parameter("camera_name", "cam1")
        self.declare_parameter("image_topic", "/perception/camera/mv_cam1/compressed")
        self.declare_parameter("image_kind", "auto")
        self.declare_parameter("raw_image_topic", "/perception/camera/mv_cam1")
        self.declare_parameter("detections_topic", "/perception/lidar/cone_detections_middle")
        self.declare_parameter("camera_detections_topic", "/perception/camera/cone_detections_cam1")
        self.declare_parameter("camera_cones_topic", "/p7p/fused/cones")
        self.declare_parameter("camera_cones_fallback_topic", "/p7p/auto/cones")
        self.declare_parameter("draw_camera_detections", True)
        self.declare_parameter("draw_camera_cones", True)
        self.declare_parameter("output_topic", "/fusion_visual/camera_projection/cam1")
        self.declare_parameter("summary_topic", "/fusion_visual/camera_projection/summary")
        self.declare_parameter("camera_config", DEFAULT_CAMERA_CONFIG)
        self.declare_parameter("max_detection_age_s", 0.6)
        self.declare_parameter("min_depth_m", 0.5)
        self.declare_parameter("max_depth_m", 75.0)
        self.declare_parameter("cone_width_m", 0.30)
        self.declare_parameter("cone_height_m", 0.36)
        self.declare_parameter("jpeg_quality", 85)

        role = str(self.get_parameter("camera_role").value)
        config_path = str(self.get_parameter("camera_config").value)
        self._intrinsic, self._extrinsic, self._width, self._height = load_calibration(
            config_path, role)
        self._camera_name = str(self.get_parameter("camera_name").value)
        self._image_kind = str(self.get_parameter("image_kind").value)
        self._draw_camera = bool(self.get_parameter("draw_camera_detections").value)
        self._draw_camera_cones = bool(self.get_parameter("draw_camera_cones").value)
        self._max_age = float(self.get_parameter("max_detection_age_s").value)
        self._min_depth = float(self.get_parameter("min_depth_m").value)
        self._max_depth = float(self.get_parameter("max_depth_m").value)
        self._cone_width = float(self.get_parameter("cone_width_m").value)
        self._cone_height = float(self.get_parameter("cone_height_m").value)
        self._quality = int(self.get_parameter("jpeg_quality").value)

        self._detections: ConeDetections | None = None
        self._det_recv = 0.0
        self._camera_detections: YoloConeDetections | None = None
        self._camera_recv = 0.0
        self._camera_cones: ConeDetections | None = None
        self._camera_cones_recv = 0.0
        self._camera_cones_fallback: ConeDetections | None = None
        self._camera_cones_fallback_recv = 0.0
        self._camera_projected = 0
        self._frames = 0
        self._projected = 0
        self._in_view = 0
        self._render_ms = 0.0
        self._last_log = 0.0

        qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._image_pub = self.create_publisher(
            Image, str(self.get_parameter("output_topic").value), qos)
        self._compressed_pub = self.create_publisher(
            CompressedImage, str(self.get_parameter("output_topic").value) + "/compressed", qos)
        self._summary_pub = self.create_publisher(
            String, str(self.get_parameter("summary_topic").value), 10)
        self.create_subscription(
            ConeDetections, str(self.get_parameter("detections_topic").value),
            self.on_detections, qos)
        if self._draw_camera:
            self.create_subscription(
                YoloConeDetections, str(self.get_parameter("camera_detections_topic").value),
                self.on_camera_detections, qos)
        if self._draw_camera_cones:
            self.create_subscription(
                ConeDetections, str(self.get_parameter("camera_cones_topic").value),
                self.on_camera_cones, qos)
            self.create_subscription(
                ConeDetections,
                str(self.get_parameter("camera_cones_fallback_topic").value),
                self.on_camera_cones_fallback,
                qos,
            )
        if self._image_kind in ("auto", "raw"):
            self.create_subscription(
                Image, str(self.get_parameter("raw_image_topic").value), self.on_raw, qos)
        if self._image_kind in ("auto", "compressed"):
            self.create_subscription(
                CompressedImage, str(self.get_parameter("image_topic").value),
                self.on_compressed, qos)
        self.create_timer(0.5, self.publish_summary)
        self.get_logger().info(
            f"fusion camera projection [{self._camera_name}/{role}]: "
            f"K={self._intrinsic.tolist()} image={self.get_parameter('image_topic').value}")

    def on_detections(self, msg: ConeDetections) -> None:
        self._detections = msg
        self._det_recv = time.monotonic()

    def on_camera_detections(self, msg: YoloConeDetections) -> None:
        self._camera_detections = msg
        self._camera_recv = time.monotonic()

    def on_camera_cones(self, msg: ConeDetections) -> None:
        self._camera_cones = msg
        self._camera_cones_recv = time.monotonic()

    def on_camera_cones_fallback(self, msg: ConeDetections) -> None:
        self._camera_cones_fallback = msg
        self._camera_cones_fallback_recv = time.monotonic()

    def _active_camera_cones(self):
        now = time.monotonic()
        if self._camera_cones is not None and now - self._camera_cones_recv <= self._max_age:
            return self._camera_cones
        if (
            self._camera_cones_fallback is not None
            and now - self._camera_cones_fallback_recv <= self._max_age
        ):
            return self._camera_cones_fallback
        return None

    def on_raw(self, msg: Image) -> None:
        try:
            if msg.encoding not in ("bgr8", "rgb8"):
                return
            rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
            image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3).copy()
            if msg.encoding == "rgb8":
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            self.get_logger().warn(f"failed to decode raw image: {exc}", throttle_duration_sec=2.0)
            return
        self._render(image, msg.header, raw=True)

    def on_compressed(self, msg: CompressedImage) -> None:
        try:
            buffer = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        except Exception as exc:
            self.get_logger().warn(f"failed to decode compressed image: {exc}",
                                   throttle_duration_sec=2.0)
            return
        if image is not None:
            self._render(image, msg.header, raw=False)

    def _render(self, image: np.ndarray, header, raw: bool) -> None:
        started = time.perf_counter()
        overlay = image.copy()
        projected = 0
        in_view = 0
        if self._detections is not None and time.monotonic() - self._det_recv <= self._max_age:
            for cone in self._detections.cone_detections:
                point = np.array(
                    [cone.position.x, cone.position.y, cone.position.z, 1.0],
                    dtype=np.float64)
                camera = self._extrinsic @ point
                depth = float(camera[2])
                if depth < self._min_depth or depth > self._max_depth:
                    continue
                projected += 1
                uv = self._intrinsic @ camera
                u = float(uv[0] / uv[2])
                v = float(uv[1] / uv[2])
                if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
                    continue
                in_view += 1
                color = cone.color if cone.color in COLOR_BGR else "u"
                bgr = COLOR_BGR[color]
                half_w = max(3.0, 0.5 * self._cone_width * self._intrinsic[0, 0] / depth)
                half_h = max(4.0, 0.5 * self._cone_height * self._intrinsic[1, 1] / depth)
                x0 = int(max(0, round(u - half_w)))
                x1 = int(min(image.shape[1] - 1, round(u + half_w)))
                y0 = int(max(0, round(v - half_h)))
                y1 = int(min(image.shape[0] - 1, round(v + half_h)))
                cv2.rectangle(overlay, (x0, y0), (x1, y1), bgr, 2)
                cv2.circle(overlay, (int(round(u)), int(round(v))), 2, (255, 255, 255), -1)
                label = f"{color.upper()} {depth:.1f}m {cone.pose_confidence:.2f}"
                cv2.putText(overlay, label, (x0, max(12, y0 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, bgr, 1, cv2.LINE_AA)

        camera_projected = 0
        camera_cones = self._active_camera_cones()
        if self._draw_camera_cones and camera_cones is not None:
            for cone in camera_cones.cone_detections:
                point = np.array(
                    [cone.position.x, cone.position.y, cone.position.z, 1.0],
                    dtype=np.float64)
                camera = self._extrinsic @ point
                depth = float(camera[2])
                if depth < self._min_depth or depth > self._max_depth:
                    continue
                uv = self._intrinsic @ camera
                u = float(uv[0] / uv[2])
                v = float(uv[1] / uv[2])
                if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
                    continue
                camera_projected += 1
                color = cone.color if cone.color in COLOR_BGR else "u"
                bgr = COLOR_BGR[color]
                cv2.drawMarker(overlay, (int(round(u)), int(round(v))), bgr,
                               cv2.MARKER_DIAMOND, 10, 1, cv2.LINE_AA)
                cv2.putText(overlay, f"P7P {depth:.1f}m", (int(round(u)) + 6, int(round(v)) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, bgr, 1, cv2.LINE_AA)

        if (
            self._draw_camera
            and self._camera_detections is not None
            and time.monotonic() - self._camera_recv <= self._max_age
        ):
            for cone in self._camera_detections.cone_detections:
                width = float(cone.width.data)
                height = float(cone.height.data)
                if width <= 0 or height <= 0:
                    continue
                x0 = int(round(float(cone.x.data) - width / 2.0))
                y0 = int(round(float(cone.y.data) - height / 2.0))
                color = cone.color.data if hasattr(cone.color, "data") else "u"
                bgr = COLOR_BGR.get(color, COLOR_BGR["u"])
                cv2.rectangle(overlay, (x0, y0), (x0 + int(width), y0 + int(height)),
                              bgr, 1, cv2.LINE_AA)
                cv2.putText(overlay, f"cam:{color}", (x0, max(12, y0 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, bgr, 1, cv2.LINE_AA)

        self._frames += 1
        self._projected = projected
        self._in_view = in_view
        self._camera_projected = camera_projected
        self._render_ms = (time.perf_counter() - started) * 1000.0
        header_text = (
            f"{self._camera_name} | lidar projected={projected} in_view={in_view} "
            f"| camera P7P={camera_projected} | frame {self._frames}")
        cv2.putText(overlay, header_text, (12, image.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2, cv2.LINE_AA)
        self._publish(overlay, header, raw)
        now = time.monotonic()
        if now - self._last_log > 5.0:
            self._last_log = now
            self.get_logger().info(
                f"{self._camera_name}: projected={projected} in_view={in_view} "
                f"render={self._render_ms:.1f} ms")

    def _publish(self, image: np.ndarray, header, raw: bool) -> None:
        # Always publish the compressed stream: the Foxglove fusion panel
        # subscribes to it even when the bag only records raw images.
        compressed = CompressedImage()
        compressed.header = header
        compressed.format = "jpeg"
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            compressed.data = encoded.tobytes()
            self._compressed_pub.publish(compressed)
        if raw:
            message = Image()
            message.header = header
            message.height, message.width = image.shape[:2]
            message.encoding = "bgr8"
            message.is_bigendian = 0
            message.step = int(image.shape[1] * 3)
            message.data = image.tobytes()
            self._image_pub.publish(message)

    def publish_summary(self) -> None:
        self._summary_pub.publish(
            String(
                data=json.dumps(
                    {
                        "camera": self._camera_name,
                        "frames": self._frames,
                        "projected": self._projected,
                        "in_view": self._in_view,
                        "camera_projected": self._camera_projected,
                        "matched": min(self._in_view, self._camera_projected),
                        "render_ms": round(self._render_ms, 2),
                        "image_topic": self.get_parameter("output_topic").value,
                    },
                    ensure_ascii=False,
                )
            )
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FusionCameraProjection()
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
