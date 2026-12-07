#!/usr/bin/env python3
"""ROS 2 bridge for the FSDS-trained CenterPoint model.

This is the drop-in replacement for ``centerpoint_trt``'s inference node: it
consumes ``sensor_msgs/PointCloud2`` on the same input topic (``/rslidar_points``
by default) and publishes ``fsd_common_msgs/ConeDetections`` with the same
message type, header frame and QoS.  The rest of the deployed LiDAR chain
(``lidar_visual``, ``cone_tracker``, ``3_fusion``) therefore keeps working
unchanged -- only the model behind the detections changes.

The actual inference runs in ``centerpoint_worker.py`` inside the ``cp`` conda
environment because ROS 2 Jazzy uses Python 3.12 while torch/spconv are built
for Python 3.10.  Images are not involved, so the binary pipe only carries the
point cloud (``float32 x,y,z,intensity``).

Topics
------
sub  ``cloud_topic``            (sensor_msgs/PointCloud2)
sub  ``/lidar_fsds/select_model`` (std_msgs/String: ``color`` | ``single``)
sub  ``/lidar_fsds/config``      (std_msgs/String JSON: score_threshold/nms_radius)
pub  ``detections_topic``       (fsd_common_msgs/ConeDetections, raw model output)
pub  ``/lidar_fsds/summary``    (std_msgs/String JSON for the Foxglove panel)
"""

from __future__ import annotations

import json
import os
import queue
import select
import struct
import subprocess
import threading
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String

from fsd_common_msgs.msg import Cone, ConeDetections

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WORKER = os.path.join(HERE, "centerpoint_worker.py")
DEFAULT_PYTHON = os.path.expanduser("~/anaconda3/envs/cp/bin/python")
PILLAR_WORKER = os.path.join(HERE, "pillar_worker.py")
PILLAR_PYTHON = os.path.expanduser("~/venvs/cp50/bin/python")


def _runs_dir() -> str:
    """FSDS 仓库的 runs/ 目录（权重直接复用，不在部署包里重复存放）."""
    env = os.environ.get("FSDS_RUNS")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(HERE)                      # deploy/centerpoint_fsds
    return os.path.abspath(os.path.join(here, "..", "..", "runs"))


def _models_dir() -> str:
    """Source tree, installed share/ or installed lib/ fallbacks."""
    candidates = [os.path.join(os.path.dirname(HERE), "models")]
    try:
        from ament_index_python.packages import get_package_share_directory

        candidates.insert(0, os.path.join(get_package_share_directory("centerpoint_fsds"), "models"))
    except Exception:
        pass
    candidates.append(
        os.path.join(os.path.dirname(os.path.dirname(HERE)), "share", "centerpoint_fsds", "models"))
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return candidates[-1]


MODELS_DIR = _models_dir()
RUNS_DIR = _runs_dir()


def _ckpt(run: str) -> str:
    return os.path.join(RUNS_DIR, run, "best.pth")
MODELS = {
    "pillar_v2f": {
        "label": "FSDS Pillar V2f (5060, ep8)",
        "path": _ckpt("pillar_v2f"),
        "num_classes": 1,
        "arch": "pillar_v2",
        "score_threshold": 0.25,
        "env": "pillar",
        "device": "cuda:1",
    },
    "pillar_v2c": {
        "label": "FSDS Pillar V2c (5060, 真实 F1 0.770)",
        "path": _ckpt("pillar_v2c"),
        "num_classes": 1,
        "arch": "pillar",
        "score_threshold": 0.35,
        "env": "pillar",
        "device": "cuda:1",
    },
    "pillar_v3b_profile": {
        "label": "FSDS Pillar V3b + 高度剖面颜色头（解耦，颜色 0.80）",
        "path": _ckpt("pillar_v3b_profile"),
        "num_classes": 1,
        "arch": "pillar_v3",
        "score_threshold": 0.20,
        "env": "pillar",
        "device": "cuda:1",
    },
    "pillar_v3b": {
        "label": "FSDS Pillar V3b (5060, 真实地图 F1 0.857)",
        "path": _ckpt("pillar_v3b"),
        "num_classes": 1,
        "arch": "pillar_v3",
        "score_threshold": 0.20,
        "env": "pillar",
        "device": "cuda:1",
    },
    "pillar_v3b_color": {
        "label": "FSDS Pillar V3b + 颜色头 (真实 F1 0.855 / 颜色 0.626)",
        "path": _ckpt("pillar_v3b_color"),
        "num_classes": 1,
        "arch": "pillar_v3",
        "score_threshold": 0.25,
        "env": "pillar",
        "device": "cuda:1",
    },
    "pillar_v2c_color": {
        "label": "FSDS Pillar V2c + 颜色头 (真实 F1 0.852 / 颜色 0.576)",
        "path": _ckpt("pillar_v2c_color2"),
        "num_classes": 1,
        "arch": "pillar",
        "score_threshold": 0.35,
        "env": "pillar",
        "device": "cuda:1",
    },
    "color": {
        "label": "FSDS 2 类颜色模型 (scn_color_fsg, ep24)",
        "path": _ckpt("scn_color_fsg"),
        "num_classes": 2,
        "arch": "scn",
        "score_threshold": 0.40,
        "env": "cp",
        "device": "cuda:0",
    },
    "single": {
        "label": "FSDS 单类模型 (scn_v2, ep22)",
        "path": _ckpt("scn_v2"),
        "num_classes": 1,
        "arch": "scn",
        "score_threshold": 0.40,
        "env": "cp",
        "device": "cuda:0",
    },
}


def _read_exact(fd: int, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _decode_cloud(msg: PointCloud2) -> np.ndarray:
    """Fast PointCloud2 -> (N, 4) float32 x,y,z,intensity."""
    fields = {field.name: field for field in msg.fields}
    if not all(name in fields for name in ("x", "y", "z")):
        raise ValueError("PointCloud2 is missing x/y/z fields")
    xyz = [fields[name] for name in ("x", "y", "z")]
    if any(field.datatype != PointField.FLOAT32 for field in xyz):
        raise ValueError("only float32 x/y/z PointCloud2 fields are supported")
    intensity = fields.get("intensity")
    if intensity is not None and intensity.datatype != PointField.FLOAT32:
        intensity = None
    names = ["x", "y", "z"] + (["intensity"] if intensity is not None else [])
    offsets = [fields["x"].offset, fields["y"].offset, fields["z"].offset]
    if intensity is not None:
        offsets.append(intensity.offset)
    dtype = np.dtype(
        {
            "names": names,
            "formats": ["<f4"] * len(names),
            "offsets": offsets,
            "itemsize": msg.point_step,
        }
    )
    count = int(msg.width) * int(msg.height)
    raw = np.frombuffer(msg.data, dtype=dtype, count=count)
    points = np.empty((count, 4), dtype=np.float32)
    points[:, 0] = raw["x"]
    points[:, 1] = raw["y"]
    points[:, 2] = raw["z"]
    points[:, 3] = raw["intensity"] if intensity is not None else 0.0
    return points


class CenterPointFsdsBridge(Node):
    def __init__(self) -> None:
        super().__init__("centerpoint_fsds_bridge")

        self.declare_parameter("cloud_topic", "/rslidar_points")
        self.declare_parameter(
            "detections_topic", "/perception/lidar/cone_detections_fsds_raw")
        self.declare_parameter("summary_topic", "/lidar_fsds/summary")
        self.declare_parameter("model", "pillar_v2f")
        self.declare_parameter("model_path", "")
        self.declare_parameter("worker_python", DEFAULT_PYTHON)
        self.declare_parameter("worker_script", DEFAULT_WORKER)
        self.declare_parameter("pillar_python", PILLAR_PYTHON)
        self.declare_parameter("pillar_worker_script", PILLAR_WORKER)
        self.declare_parameter("device", "cuda:0")
        self.declare_parameter("pillar_device", "cuda:1")
        self.declare_parameter(
            "color_model",
            _ckpt("cone_color"))
        self.declare_parameter("score_threshold", 0.25)
        self.declare_parameter("nms_radius", 0.45)
        self.declare_parameter("topk", 100)
        self.declare_parameter("warmup", True)
        self.declare_parameter("max_points", 300000)
        self.declare_parameter("roi_min", [-0.5, -20.0, -3.0])
        self.declare_parameter("roi_max", [75.5, 20.0, 1.0])
        self.declare_parameter("worker_start_timeout_s", 180.0)
        self.declare_parameter("max_fps", 0.0)
        self.declare_parameter("qos_depth", 5)

        self._model_name = str(self.get_parameter("model").value)
        self._configured_model_path = str(self.get_parameter("model_path").value)
        self._model_path = self._configured_model_path
        self._worker_python = str(self.get_parameter("worker_python").value)
        self._worker_script = str(self.get_parameter("worker_script").value) or DEFAULT_WORKER
        self._pillar_python = str(self.get_parameter("pillar_python").value) or PILLAR_PYTHON
        self._pillar_worker_script = (
            str(self.get_parameter("pillar_worker_script").value) or PILLAR_WORKER
        )
        self._device = str(self.get_parameter("device").value)
        self._pillar_device = str(self.get_parameter("pillar_device").value)
        self._score_threshold = float(self.get_parameter("score_threshold").value)
        self._nms_radius = float(self.get_parameter("nms_radius").value)
        self._topk = int(self.get_parameter("topk").value)
        self._warmup = bool(self.get_parameter("warmup").value)
        self._max_points = int(self.get_parameter("max_points").value)
        self._roi_min = np.asarray(self.get_parameter("roi_min").value, dtype=np.float32)
        self._roi_max = np.asarray(self.get_parameter("roi_max").value, dtype=np.float32)
        self._start_timeout = float(self.get_parameter("worker_start_timeout_s").value)
        self._max_fps = float(self.get_parameter("max_fps").value)
        self._qos_depth = int(self.get_parameter("qos_depth").value)

        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._worker: subprocess.Popen | None = None
        self._worker_ready = False
        self._worker_error = ""
        self._worker_meta: dict = {}
        self._restart_model: str | None = None
        self._next_restart = 0.0
        self._restart_failures = 0
        self._auto_restart = True
        self._frames = 0
        self._drops = 0
        self._detections = 0
        self._colors = {"b": 0, "y": 0, "u": 0}
        self._infer_ms = 0.0
        self._cloud_points = 0
        self._roi_points = 0
        self._last_stamp = None
        self._last_frame_id = ""
        self._last_accept = 0.0
        self._last_log = 0.0
        self._started_at = time.time()

        qos = QoSProfile(
            depth=self._qos_depth,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self._det_pub = self.create_publisher(
            ConeDetections, str(self.get_parameter("detections_topic").value), qos)
        self._summary_pub = self.create_publisher(
            String, str(self.get_parameter("summary_topic").value), 10)
        self._status_pub = self.create_publisher(String, "/lidar_fsds/bridge/status", 10)

        self._cloud_sub = self.create_subscription(
            PointCloud2, str(self.get_parameter("cloud_topic").value), self.on_cloud, qos)
        self.create_subscription(
            String, "/lidar_fsds/select_model", self.on_select_model, 10)
        self.create_subscription(String, "/lidar_fsds/config", self.on_config, 10)
        self.create_subscription(
            String, "/lidar_fsds/color_mode", self.on_color_mode, 10)

        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()
        self._summary_timer = self.create_timer(0.5, self.publish_summary)

        self.get_logger().info(
            f"CenterPoint FSDS bridge: cloud={self.get_parameter('cloud_topic').value} "
            f"model={self._model_name} device={self._device} thr={self._score_threshold}"
        )

    # ------------------------------------------------------------------ worker
    def _spawn_worker(self, model_name: str) -> None:
        # An explicitly configured model_path wins; otherwise resolve the
        # checkpoint for the requested model id.  Never reuse the previous
        # model's path when switching, which used to keep the old 2-class
        # checkpoint after selecting "single".
        entry = MODELS.get(model_name, MODELS["pillar_v2f"])
        model_path = self._configured_model_path or entry["path"]
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"model checkpoint not found: {model_path}")
        if entry["env"] == "pillar":
            python = self._pillar_python
            script = self._pillar_worker_script
            device = self._pillar_device
        else:
            python = self._worker_python
            script = self._worker_script
            device = self._device
        if not os.path.isfile(python):
            raise FileNotFoundError(f"worker python not found: {python}")
        if not os.path.isfile(script):
            raise FileNotFoundError(f"worker script not found: {script}")
        cmd = [
            python,
            script,
            "--model",
            model_name,
            "--model-path",
            model_path,
            "--arch",
            "auto" if entry["arch"] in ("pillar", "pillar_v2", "pillar_v3") else entry["arch"],
            "--device",
            device,
            "--color-model",
            str(self.get_parameter("color_model").value),
            "--score-threshold",
            str(self._score_threshold),
            "--nms-radius",
            str(self._nms_radius),
            "--topk",
            str(self._topk),
        ]
        if self._warmup:
            cmd.append("--warmup")
        self.get_logger().info("starting worker: " + " ".join(cmd))
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._worker = process
        self._worker_ready = False
        self._worker_error = ""
        deadline = time.time() + self._start_timeout
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"worker exited with code {process.returncode} during startup")
            ready, _, _ = select.select([process.stdout], [], [], 0.5)
            if not ready:
                continue
            response = self._read_response(process.stdout.fileno())
            if response is None:
                raise RuntimeError("worker closed stdout during startup")
            if not response.get("ok", False):
                raise RuntimeError(
                    f"worker startup failed: {response.get('error', 'unknown error')}")
            self._worker_meta = response
            self._worker_ready = True
            self._model_name = model_name
            self._model_path = model_path
            self._restart_failures = 0
            self._next_restart = 0.0
            self.get_logger().info(
                f"worker ready: epoch={response.get('epoch')} "
                f"classes={response.get('num_classes')} "
                f"load={response.get('load_ms', 0.0):.0f} ms "
                f"warmup={response.get('warmup_ms', 0.0):.0f} ms")
            return
        raise TimeoutError(f"worker did not become ready within {self._start_timeout:.0f} s")

    def _stop_worker(self) -> None:
        process = self._worker
        self._worker = None
        self._worker_ready = False
        if process is None:
            return
        try:
            process.stdin.close()
        except Exception:
            pass
        try:
            process.terminate()
            process.wait(timeout=3.0)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

    @staticmethod
    def _read_response(fd: int, timeout: float = 30.0) -> dict | None:
        ready, _, _ = select.select([fd], [], [], timeout)
        if not ready:
            return None
        header = _read_exact(fd, 4)
        if not header:
            return None
        (length,) = struct.unpack(">I", header)
        payload = _read_exact(fd, length)
        if not payload:
            return None
        return json.loads(payload.decode("utf-8"))

    def _send_cloud(self, points: np.ndarray) -> dict:
        if self._worker is None or self._worker.stdin is None:
            raise RuntimeError("worker is not running")
        n = int(len(points))
        header = struct.pack(">II", n, 4)
        body = np.ascontiguousarray(points, dtype="<f4").tobytes()
        payload = struct.pack(">I", 1 + len(header) + len(body)) + b"\x00" + header + body
        self._worker.stdin.write(payload)
        self._worker.stdin.flush()
        response = self._read_response(self._worker.stdout.fileno(), timeout=30.0)
        if response is None:
            raise TimeoutError("worker did not answer a point cloud request")
        return response

    def _send_config(self, config: dict) -> dict:
        if self._worker is None or self._worker.stdin is None:
            raise RuntimeError("worker is not running")
        raw = json.dumps(config).encode("utf-8")
        payload = struct.pack(">I", 1 + len(raw)) + b"\x01" + raw
        self._worker.stdin.write(payload)
        self._worker.stdin.flush()
        response = self._read_response(self._worker.stdout.fileno(), timeout=10.0)
        if response is None:
            raise TimeoutError("worker did not answer a config request")
        return response

    # ------------------------------------------------------------------ input
    def on_cloud(self, msg: PointCloud2) -> None:
        if self._max_fps > 0.0:
            now = time.monotonic()
            if now - self._last_accept < 1.0 / self._max_fps:
                return
            self._last_accept = now
        try:
            points = _decode_cloud(msg)
        except Exception as exc:
            self.get_logger().warn(f"failed to decode PointCloud2: {exc}", throttle_duration_sec=2.0)
            return
        self._cloud_points = int(len(points))
        if len(points) == 0:
            return
        mask = (
            (points[:, 0] >= self._roi_min[0])
            & (points[:, 0] < self._roi_max[0])
            & (points[:, 1] >= self._roi_min[1])
            & (points[:, 1] < self._roi_max[1])
            & (points[:, 2] >= self._roi_min[2])
            & (points[:, 2] < self._roi_max[2])
            & np.isfinite(points).all(axis=1)
        )
        points = points[mask]
        self._roi_points = int(len(points))
        if len(points) > self._max_points:
            stride = int(np.ceil(len(points) / self._max_points))
            points = points[::stride]
        item = (msg.header, points)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._drops += 1
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass

    def on_select_model(self, msg: String) -> None:
        name = msg.data.strip()
        if name not in MODELS:
            self.get_logger().warn(f"unknown model '{name}', expected {list(MODELS)}")
            return
        if name == self._model_name and self._worker_ready:
            return
        entry = MODELS[name]
        self._score_threshold = float(entry.get("score_threshold", self._score_threshold))
        self._restart_model = name
        self._restart_failures = 0
        self._auto_restart = True
        self._next_restart = 0.0
        self.get_logger().info(f"model switch requested: {name}")

    def on_config(self, msg: String) -> None:
        try:
            config = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f"bad /lidar_fsds/config JSON: {exc}")
            return
        if "score_threshold" in config:
            self._score_threshold = float(config["score_threshold"])
        if "nms_radius" in config:
            self._nms_radius = float(config["nms_radius"])
        if "max_fps" in config:
            self._max_fps = float(config["max_fps"])
        self._restart_failures = 0
        self._auto_restart = True
        self._next_restart = 0.0
        with self._lock:
            if self._worker_ready:
                try:
                    self._send_config(
                        {
                            "score_threshold": self._score_threshold,
                            "nms_radius": self._nms_radius,
                        }
                    )
                except Exception as exc:
                    self.get_logger().warn(f"failed to update worker config: {exc}")
        self.get_logger().info(
            f"config: score_threshold={self._score_threshold} nms_radius={self._nms_radius}")

    def on_color_mode(self, msg: String) -> None:
        # The color node consumes this topic directly; the bridge only logs it so
        # the operator can see the active mode in the launch log.
        self.get_logger().info(f"color mode -> {msg.data}")

    # ------------------------------------------------------------------ loop
    def _process_loop(self) -> None:
        try:
            self._spawn_worker(self._model_name)
        except Exception as exc:
            self._worker_error = str(exc)
            self._restart_failures = 1
            self._next_restart = time.monotonic() + 2.0
            self.get_logger().error(f"worker startup failed: {exc}")
        while not self._stop.is_set():
            restart = self._restart_model
            if restart is not None:
                self._restart_model = None
                with self._lock:
                    self._stop_worker()
                    try:
                        self._spawn_worker(restart)
                        self._worker_error = ""
                    except Exception as exc:
                        self._worker_error = str(exc)
                        self.get_logger().error(f"model switch failed: {exc}")
            try:
                header, points = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self._worker_ready:
                now = time.monotonic()
                if not self._auto_restart or now < self._next_restart:
                    continue
                if self._worker is None or self._worker.poll() is not None:
                    with self._lock:
                        self._stop_worker()
                        try:
                            self._spawn_worker(self._model_name)
                            self._worker_error = ""
                        except Exception as exc:
                            self._worker_error = str(exc)
                            self._restart_failures += 1
                            delay = min(30.0, 2.0 ** min(self._restart_failures, 5))
                            self._next_restart = time.monotonic() + delay
                            if self._restart_failures >= 5:
                                self._auto_restart = False
                                self.get_logger().error(
                                    f"worker restart paused after {self._restart_failures} "
                                    f"failures: {exc}. Select the model again or fix "
                                    f"the CUDA runtime, then retry.")
                            else:
                                self.get_logger().error(
                                    f"worker restart failed ({self._restart_failures}/5), "
                                    f"next retry in {delay:.0f}s: {exc}",
                                    throttle_duration_sec=5.0)
                continue
            started = time.perf_counter()
            try:
                with self._lock:
                    response = self._send_cloud(points)
            except Exception as exc:
                self._worker_error = str(exc)
                self.get_logger().error(f"inference failed: {exc}")
                with self._lock:
                    self._stop_worker()
                continue
            if not response.get("ok", False):
                self._worker_error = str(response.get("error", "worker error"))
                self.get_logger().warn(f"worker error: {self._worker_error}")
                continue
            detections = response.get("detections", [])
            stats = response.get("stats", {})
            self._infer_ms = float(stats.get("infer_ms", 0.0))
            self._worker_error = ""
            self._frames += 1
            self._detections = len(detections)
            counts = {"b": 0, "y": 0, "u": 0}
            for detection in detections:
                color = detection.get("color", "u")
                counts[color] = counts.get(color, 0) + 1
            self._colors = counts
            self._last_stamp = header.stamp
            self._last_frame_id = header.frame_id
            self._publish_detections(header, detections)
            elapsed = (time.perf_counter() - started) * 1000.0
            now = time.monotonic()
            if now - self._last_log > 5.0:
                self._last_log = now
                self.get_logger().info(
                    f"cone detections={len(detections)} "
                    f"(b={counts['b']} y={counts['y']} u={counts['u']}) "
                    f"infer={self._infer_ms:.1f} ms total={elapsed:.1f} ms "
                    f"points={stats.get('points', 0)} voxels={stats.get('voxels', 0)}")
        self._stop_worker()

    def _publish_detections(self, header, detections) -> None:
        message = ConeDetections()
        message.header = header
        for index, detection in enumerate(detections):
            cone = Cone()
            cone.position.x = float(detection["x"])
            cone.position.y = float(detection["y"])
            cone.position.z = float(detection["z"])
            cone.color = str(detection.get("color", "u"))
            cone.pose_confidence = float(detection.get("score", 0.0))
            cone.color_confidence = (
                float(detection.get("score", 0.0))
                if cone.color in ("b", "y")
                else 0.0
            )
            message.cone_detections.append(cone)
        self._det_pub.publish(message)

    def publish_summary(self) -> None:
        summary = {
            "ok": self._worker_ready and not self._worker_error,
            "ready": self._worker_ready,
            "error": self._worker_error,
            "model": self._model_name,
            "model_label": MODELS.get(self._model_name, {}).get("label", self._model_name),
            "model_path": self._model_path,
            "num_classes": self._worker_meta.get("num_classes", 0),
            "epoch": self._worker_meta.get("epoch", -1),
            "device": self._worker_meta.get("device", self._device),
            "arch": self._worker_meta.get("arch", ""),
            "score_threshold": self._score_threshold,
            "nms_radius": self._nms_radius,
            "frames": self._frames,
            "detections": self._detections,
            "blue": self._colors.get("b", 0),
            "yellow": self._colors.get("y", 0),
            "unknown": self._colors.get("u", 0),
            "infer_ms": round(self._infer_ms, 2),
            "cloud_points": self._cloud_points,
            "roi_points": self._roi_points,
            "dropped": self._drops,
            "restart_failures": self._restart_failures,
            "auto_restart": self._auto_restart,
            "retry_in_s": max(0.0, round(self._next_restart - time.monotonic(), 1)),
            "uptime_s": round(time.time() - self._started_at, 1),
            "frame_id": self._last_frame_id,
            "stamp": None
            if self._last_stamp is None
            else {"sec": int(self._last_stamp.sec), "nanosec": int(self._last_stamp.nanosec)},
            "models": [
                {
                    "id": key,
                    "label": value["label"],
                    "num_classes": value["num_classes"],
                    "arch": value.get("arch", ""),
                }
                for key, value in MODELS.items()
            ],
        }
        self._summary_pub.publish(String(data=json.dumps(summary, ensure_ascii=False)))
        self._status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "ready": self._worker_ready,
                        "error": self._worker_error,
                        "model": self._model_name,
                        "detections": self._detections,
                    },
                    ensure_ascii=False,
                )
            )
        )

    def destroy_node(self) -> bool:
        self._stop.set()
        self._stop_worker()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CenterPointFsdsBridge()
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
