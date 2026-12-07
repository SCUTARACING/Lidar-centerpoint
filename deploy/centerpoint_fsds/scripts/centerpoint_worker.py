#!/usr/bin/env python3
"""FSDS CenterPoint inference worker (runs in the ``cp`` conda environment).

The ROS 2 interpreter on this machine is Python 3.12; the FSDS training stack
(torch 2.4.1 + spconv-cu121) lives in ``~/anaconda3/envs/cp`` (Python 3.10), so
the ROS bridge starts this process instead of importing torch in-process.

Protocol (stdin/stdout, big endian)::

    request : <u32 length><u8 kind><payload>
        kind 0  point cloud: <u32 n><u32 features><float32[n*features]>
        kind 1  config JSON: {"score_threshold": 0.4, ...}
        kind 2  ping (empty)
    response: <u32 length><utf-8 json>

Every request gets exactly one JSON response.  The first response is sent as
soon as the model is loaded (``{"ok": true, "ready": true, ...}``), so the
bridge can wait for readiness before feeding point clouds.

Logging from torch/spconv is redirected to stderr *before* importing torch so
it can never corrupt the length-prefixed protocol on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

_PROTOCOL_FD = os.dup(1)
os.dup2(2, 1)
PROTOCOL = os.fdopen(_PROTOCOL_FD, "wb", buffering=0)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fsds_centerpoint as F  # noqa: E402


def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_request(stream):
    header = read_exact(stream, 4)
    if not header:
        return None
    (length,) = struct.unpack(">I", header)
    if length <= 0 or length > 64 * 1024 * 1024:
        raise ValueError(f"invalid request length {length}")
    payload = read_exact(stream, length)
    if not payload:
        return None
    return payload[0], payload[1:]


def write_response(payload):
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    PROTOCOL.write(struct.pack(">I", len(raw)))
    PROTOCOL.write(raw)
    PROTOCOL.flush()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="single")
    parser.add_argument("--arch", default="scn")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.40)
    parser.add_argument("--nms-radius", type=float, default=0.45)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--warmup-points", type=int, default=30000)
    return parser.parse_args()


def resolve_model(path, model):
    if path:
        return os.path.abspath(path)
    name = "scn_color_fsg_best.pth" if model == "color" else "scn_v2_best.pth"
    candidates = [
        os.path.join(os.path.dirname(HERE), "models"),
        os.path.join(os.path.dirname(os.path.dirname(HERE)), "share", "centerpoint_fsds", "models"),
    ]
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, name)):
            return os.path.join(candidate, name)
    return os.path.join(candidates[0], name)


def main():
    args = parse_args()
    model_path = resolve_model(args.model_path, args.model)
    if not os.path.isfile(model_path):
        write_response({"ok": False, "error": f"model not found: {model_path}"})
        return 2
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        write_response(
            {
                "ok": False,
                "error": "CUDA is not available in this process; spconv needs a GPU. "
                "Launch the stack through systemd-run (run_p7p_foxglove.sh does this).",
            }
        )
        return 3

    started = time.perf_counter()
    model, cfg, metadata = F.load_checkpoint(model_path, device=device)
    threshold = float(args.score_threshold)
    metadata.update(
        {
            "ok": True,
            "ready": True,
            "model": args.model,
            "device": device,
            "load_ms": (time.perf_counter() - started) * 1000.0,
            "score_threshold": threshold,
            "nms_radius": float(args.nms_radius),
        }
    )
    print(
        f"[centerpoint_worker] loaded {model_path} epoch={metadata['epoch']} "
        f"classes={metadata['num_classes']} device={device} "
        f"load={metadata['load_ms']:.0f} ms",
        file=sys.stderr,
        flush=True,
    )

    if args.warmup:
        rng = np.random.default_rng(0)
        n = max(1024, int(args.warmup_points))
        points = np.stack(
            [
                rng.uniform(1.0, 60.0, n),
                rng.uniform(-15.0, 15.0, n),
                rng.uniform(-1.0, 0.5, n),
                rng.uniform(0.0, 40.0, n),
            ],
            axis=1,
        ).astype(np.float32)
        _, stats = F.infer_points(
            points, model, cfg, device=device, score_threshold=threshold,
            topk=args.topk, nms_radius=args.nms_radius,
        )
        metadata["warmup_ms"] = stats.get("infer_ms", 0.0)
        print(f"[centerpoint_worker] warmup {metadata['warmup_ms']:.0f} ms",
              file=sys.stderr, flush=True)

    write_response(metadata)

    stream = sys.stdin.buffer
    while True:
        request = read_request(stream)
        if request is None:
            break
        kind, payload = request
        try:
            if kind == 0:
                if len(payload) < 8:
                    raise ValueError("point cloud payload is too short")
                n, features = struct.unpack(">II", payload[:8])
                expected = 8 + n * features * 4
                if features != 4:
                    raise ValueError(f"expected 4 features (xyzi), got {features}")
                if len(payload) != expected:
                    raise ValueError(
                        f"point cloud length mismatch: {len(payload)} != {expected}")
                points = np.frombuffer(payload[8:], dtype="<f4").reshape(n, features)
                detections, stats = F.infer_points(
                    points,
                    model,
                    cfg,
                    device=device,
                    score_threshold=threshold,
                    topk=args.topk,
                    nms_radius=args.nms_radius,
                )
                write_response(
                    {
                        "ok": True,
                        "detections": detections,
                        "stats": stats,
                        "meta": {
                            "model": args.model,
                            "path": model_path,
                            "num_classes": metadata["num_classes"],
                            "device": device,
                        },
                    }
                )
            elif kind == 1:
                config = json.loads(payload.decode("utf-8"))
                if "score_threshold" in config:
                    threshold = float(config["score_threshold"])
                if "nms_radius" in config:
                    args.nms_radius = float(config["nms_radius"])
                print(
                    f"[centerpoint_worker] config threshold={threshold} "
                    f"nms_radius={args.nms_radius}",
                    file=sys.stderr,
                    flush=True,
                )
                write_response(
                    {
                        "ok": True,
                        "config": {
                            "score_threshold": threshold,
                            "nms_radius": args.nms_radius,
                        },
                    }
                )
            elif kind == 2:
                write_response(
                    {
                        "ok": True,
                        "ready": True,
                        "model": args.model,
                        "num_classes": metadata["num_classes"],
                        "score_threshold": threshold,
                    }
                )
            else:
                raise ValueError(f"unknown request kind {kind}")
        except Exception as exc:  # keep the worker alive across bad frames
            write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
