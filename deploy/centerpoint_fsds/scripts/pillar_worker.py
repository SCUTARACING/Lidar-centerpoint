#!/usr/bin/env python3
"""Pillar CenterPoint inference worker (RTX 50 / sm_120 capable).

The SCN checkpoints in this module need spconv, which has no sm_120 kernel in
the ``cp`` environment.  The FSDS pillar checkpoints are pure PyTorch and run
in ``~/venvs/cp50`` (torch 2.7.1+cu128) on the RTX 5060.  This worker uses the
same stdin/stdout protocol as ``centerpoint_worker.py`` so the ROS bridge can
switch between SCN and pillar models without changing topics.

Supported checkpoints:
  * ``arch=pillar``  0.4 m pillar (runs/pillar_v2c/best.pth, 0.90 M)
  * ``arch=pillar_v2`` 0.2 m pillar + stem (runs/pillar_v2{d,e,f}/best.pth)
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
from pillar_centerpoint import CenterPointPillar, PillarConfig  # noqa: E402
from pillar_v2 import CenterPointPillarV2, PillarV2Config  # noqa: E402
from pillar_v3 import CenterPointPillarV3, PillarV3Config  # noqa: E402
from point_color import ConeColorNet, cone_features  # noqa: E402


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
    parser.add_argument("--model", default="pillar_v2f")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--arch", choices=("auto", "pillar", "pillar_v2", "pillar_v3"),
                        default="auto", help="pillar=V1, pillar_v2=0.2m, pillar_v3=双分支+FPN")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--score-threshold", type=float, default=0.30)
    parser.add_argument("--nms-radius", type=float, default=0.45)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--warmup-points", type=int, default=40000)
    parser.add_argument("--color-model", default="", help="锥桶级颜色分类器 (cone_color best.pth)")
    parser.add_argument("--color-radius", type=float, default=0.2)
    parser.add_argument("--color-min-points", type=int, default=5)
    return parser.parse_args()


def build_config(base, checkpoint_cfg):
    attrs = {}
    for name, value in dict(checkpoint_cfg).items():
        if name == "grid_size":
            continue
        attrs[name] = tuple(value) if isinstance(value, (list, tuple)) else value
    return type("DeployedPillarConfig", (base,), attrs)


def load_model(path, arch, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    key = "backbone.stem.0.weight"
    raw_arch = str(checkpoint.get("arch") or "").strip().lower()
    if raw_arch in ("v3", "pillar_v3", "pillar-v3", "pillarv3"):
        detected = "pillar_v3"
    elif raw_arch in ("v2", "pillar_v2", "pillar-v2", "pillarv2"):
        detected = "pillar_v2"
    elif raw_arch in ("v1", "pillar", "pillar_v1"):
        detected = "pillar"
    else:
        # 老权重没有 arch 字段：按权重形状猜（v3 有 gate/FPN，v2 有 stem）
        if any(k.startswith("backbone.gate.") for k in state):
            detected = "pillar_v3"
        elif key in state:
            detected = "pillar_v2"
        else:
            detected = "pillar"
    if arch != "auto":
        detected = arch
    checkpoint_cfg = checkpoint.get("cfg", {})
    color_classes = int(checkpoint_cfg.get("color_classes", 0))
    if "color_head.6.weight" in state:      # 从权重形状推断（旧 ckpt 的 cfg 没这个字段）
        color_classes = int(state["color_head.6.weight"].shape[0])
    if detected == "pillar_v3":
        base = PillarV3Config
        cfg = build_config(base, checkpoint_cfg)
        cfg = type("DeployedV3Cfg", (cfg,), {"color_classes": color_classes})
        model = CenterPointPillarV3(cfg)
    elif detected == "pillar_v2":
        base = PillarV2Config
        cfg = build_config(base, checkpoint_cfg)
        model = CenterPointPillarV2(cfg)
    else:
        base = PillarConfig
        cfg = build_config(base, checkpoint_cfg)
        model = CenterPointPillar(cfg, color_classes=color_classes)
    has_profile = any(k.startswith("color_clf.") for k in state)
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    color_ok = color_classes > 0 and all(
        k in keep for k in own if k.startswith("color_head."))
    model.load_state_dict(keep, strict=False)
    model.to(device)
    model.eval()
    metadata = {
        "ok": True,
        "ready": True,
        "arch": detected,
        "path": os.path.abspath(path),
        "epoch": int(checkpoint.get("epoch", -1)),
        "num_classes": int(cfg.num_classes),
        "classes": (
            list(F.CLASS_NAMES[: int(cfg.num_classes)])
            if int(cfg.num_classes) > 1
            else [F.SINGLE_CLASS_NAME]
        ),
        "colors": list(F.CLASS_COLORS[: int(cfg.num_classes)]),
        "score_threshold": float(cfg.score_threshold),
        "pc_range": list(cfg.pc_range),
        "pillar_res": float(getattr(cfg, "pillar_res", 0.4)),
        "color_classes": color_classes,
        "color_profile": bool(has_profile),
        "color_head_loaded": bool(color_ok),
        "device": device,
    }
    return model, cfg, metadata


def load_color_model(path, device):
    """锥桶级颜色分类器：返回 (fn(pts, box) -> (label, prob)) 或 None."""
    if not path or not os.path.isfile(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ConeColorNet(int(ck["mu"].shape[0]), 32, 2).to(device).eval()
    net.load_state_dict(ck["cone_color"])
    mu = torch.from_numpy(ck["mu"]).float().to(device)
    sd = torch.from_numpy(ck["sd"]).float().to(device)
    radius = float(ck.get("radius", 0.2))

    @torch.no_grad()
    def classify(points, box, min_points=5, radius_=radius):
        import numpy as _np
        f = cone_features(points, box, radius_)
        if f is None:
            return -1, 0.0
        d = _np.hypot(points[:, 0] - box[0], points[:, 1] - box[1])
        n = int(((d < radius_) & (points[:, 2] > -0.1) & (points[:, 2] < 0.6)).sum())
        if n < min_points:
            return -1, 0.0
        logits = net((torch.from_numpy(f).unsqueeze(0).to(device) - mu) / sd)
        p = torch.softmax(logits, 1)[0]
        return int(torch.argmax(p)), float(p.max())

    return classify


def infer(points, model, cfg, device, score_threshold, nms_radius, topk, color_clf=None,
          color_min_points=5):
    started = time.perf_counter()
    tensor = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).to(device)
    with torch.no_grad():
        out = model([tensor], 1)
        threshold = (
            float(score_threshold)
            if score_threshold is not None
            else float(cfg.score_threshold)
        )
        boxes = F.decode(out, cfg, topk=topk)[0]
        if len(boxes):
            boxes = boxes[boxes[:, 8] >= threshold]
            boxes = F._postprocess_radius(boxes, cfg, nms_radius)
        # 颜色：模型自带 color_hm 时在框中心采样（0=蓝 1=黄），覆盖单类占位 label
        color_probs = None
        if "color_hm" in out:
            color_probs = torch.sigmoid(out["color_hm"])[0].float().cpu().numpy()
    res = float(getattr(cfg, "pillar_res", 0.4))
    Hh, Ww = (color_probs.shape[-2:] if color_probs is not None else (0, 0))
    # 与检测**解耦**的颜色：模型自带的剖面头直接从点云聚类出候选并判色，再按位置关联
    clusters = None
    if getattr(model, "color_clf", None) is not None:
        clusters = model.classify_cloud(points)
    detections = []
    n_unknown = 0
    for box in boxes:
        label = int(round(float(box[7])))
        if clusters is not None:
            best_d, best_c = 1e9, None
            for c in clusters:
                dd = ((c[0] - float(box[0])) ** 2 + (c[1] - float(box[1])) ** 2) ** 0.5
                if dd < best_d:
                    best_d, best_c = dd, c
            if best_c is not None and best_d <= 0.35 and best_c[2] >= 0:
                label = int(best_c[2])
            else:
                label = -1
                n_unknown += 1
        elif color_clf is not None:
            # 优先用锥桶级颜色分类器（条纹/桶身强度比），点数不足 -> unknown
            clab, cprob = color_clf(points, box[:3], color_min_points)
            if clab >= 0:
                label = clab
            else:
                label = -1
                n_unknown += 1
        elif color_probs is not None:
            ix = int((float(box[0]) - cfg.pc_range[0]) // 0.4)
            iy = int((float(box[1]) - cfg.pc_range[1]) // 0.4)
            ix = min(max(ix, 0), Ww - 1)
            iy = min(max(iy, 0), Hh - 1)
            win = color_probs[:, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].mean(axis=(1, 2))
            label = int(np.argmax(win))
        detections.append(
            {
                "x": float(box[0]),
                "y": float(box[1]),
                "z": float(box[2]),
                "dx": float(box[3]),
                "dy": float(box[4]),
                "dz": float(box[5]),
                "yaw": float(box[6]),
                "label": label,
                "score": float(box[8]),
                "color": (F.class_color(label, 2)
                          if (clusters is not None or color_clf is not None
                              or color_probs is not None)
                          else F.class_color(label, int(cfg.num_classes))),
                "color_unknown": bool(label < 0),
            }
        )
    return detections, {
        "points": int(len(points)),
        "infer_ms": (time.perf_counter() - started) * 1000.0,
        "score_threshold": threshold,
        "nms_radius": nms_radius,
        "arch": "pillar",
    }


def main():
    args = parse_args()
    if not os.path.isfile(args.model_path):
        write_response({"ok": False, "error": f"model not found: {args.model_path}"})
        return 2
    device = args.device
    if device == "auto":
        device = "cuda:1" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        write_response(
            {
                "ok": False,
                "error": "CUDA is not available to the cp50 interpreter "
                f"({sys.executable}); use ~/venvs/cp50 and run inside systemd-run.",
            }
        )
        return 3
    started = time.perf_counter()
    model, cfg, metadata = load_model(args.model_path, args.arch, device)
    color_clf = load_color_model(args.color_model, device)
    metadata["color_model"] = os.path.abspath(args.color_model) if args.color_model else ""
    metadata["color_classifier"] = color_clf is not None
    threshold = float(args.score_threshold)
    metadata.update(
        {
            "model": args.model,
            "load_ms": (time.perf_counter() - started) * 1000.0,
            "score_threshold": threshold,
            "nms_radius": float(args.nms_radius),
        }
    )
    print(
        f"[pillar_worker] loaded {args.model_path} arch={metadata['arch']} "
        f"epoch={metadata['epoch']} classes={metadata['num_classes']} "
        f"device={device} load={metadata['load_ms']:.0f} ms",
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
        _, stats = infer(
            points, model, cfg, device, threshold, args.nms_radius, args.topk,
            color_clf, args.color_min_points)
        metadata["warmup_ms"] = stats.get("infer_ms", 0.0)
        print(f"[pillar_worker] warmup {metadata['warmup_ms']:.0f} ms",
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
                if features != 4:
                    raise ValueError(f"expected 4 features (xyzi), got {features}")
                expected = 8 + n * features * 4
                if len(payload) != expected:
                    raise ValueError(
                        f"point cloud length mismatch: {len(payload)} != {expected}")
                points = np.frombuffer(payload[8:], dtype="<f4").reshape(n, features)
                detections, stats = infer(
                    points, model, cfg, device, threshold, args.nms_radius, args.topk,
                    color_clf, args.color_min_points)
                write_response(
                    {
                        "ok": True,
                        "detections": detections,
                        "stats": stats,
                        "meta": {
                            "model": args.model,
                            "arch": metadata["arch"],
                            "path": args.model_path,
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
                    f"[pillar_worker] config threshold={threshold} "
                    f"nms_radius={args.nms_radius}",
                    file=sys.stderr,
                    flush=True,
                )
                write_response(
                    {"ok": True, "config": {"score_threshold": threshold,
                                            "nms_radius": args.nms_radius}}
                )
            elif kind == 2:
                write_response(
                    {"ok": True, "ready": True, "model": args.model,
                     "arch": metadata["arch"],
                     "num_classes": metadata["num_classes"],
                     "score_threshold": threshold}
                )
            else:
                raise ValueError(f"unknown request kind {kind}")
        except Exception as exc:  # keep worker alive across bad frames
            write_response({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
