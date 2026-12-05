#!/usr/bin/env python3
"""按 `docs/model_io_spec.md` 校验模型输入/输出契约.

用法:
  python3 pipeline/check_model_io.py --ckpt runs/pillar_v3b_color/best.pth
退出码: 0 通过；1 不通过（列出每项失败原因）
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.pillar_centerpoint import CenterPointPillar, PillarConfig
from pipeline.pillar_v2 import CenterPointPillarV2, PillarV2Config
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config
from pipeline.scn_centerpoint import CPConfig, decode, postprocess

H, W = 100, 190
REQUIRED = {"hm": 1, "reg": 2, "height": 1, "dim": 3, "rot": 2}


def build(ck):
    arch = ck.get("arch") or "v1"
    cfgd = ck.get("cfg") or {}
    cc = int(cfgd.get("color_classes", 0))
    sd = ck.get("model") or {}
    if cc == 0 and "color_head.6.weight" in sd:      # 从权重形状推断颜色头
        cc = int(sd["color_head.6.weight"].shape[0])
    Base, Net = {"v1": (PillarConfig, CenterPointPillar),
                 "v2": (PillarV2Config, CenterPointPillarV2),
                 "v3": (PillarV3Config, CenterPointPillarV3)}[arch]
    cfg = type("Cfg", (Base,), {"num_classes": int(cfgd.get("num_classes", 1))})
    if arch == "v1":
        net = Net(cfg, color_classes=cc)
    else:
        net = Net(type("CfgC", (Base,), {"num_classes": int(cfgd.get("num_classes", 1)),
                                         "color_classes": cc}))
    net.load_state_dict(ck["model"])
    net.eval()
    return net, arch, cc, cfg


def synth_points(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 60, n)
    y = rng.uniform(-15, 15, n)
    z = np.clip(rng.normal(0.15, 0.12, n), -0.2, 0.6)
    it = rng.uniform(0, 60, n)
    return torch.from_numpy(np.stack([x, y, z, it], 1).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    fails = []

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net, arch, cc, cfg = build(ck)
    net.to(args.device)
    pts = [synth_points(seed=0).to(args.device), synth_points(seed=1).to(args.device)]
    with torch.no_grad():
        out = net(pts, 2)
    print(f"[ckpt] {args.ckpt}  arch={arch}  color_classes={cc}  "
          f"params={sum(p.numel() for p in net.parameters())/1e6:.2f} M")

    # 1) 必需键与形状
    for k, c in REQUIRED.items():
        if k not in out:
            fails.append(f"缺少输出键 {k}")
            continue
        v = out[k]
        if tuple(v.shape) != (2, c, H, W):
            fails.append(f"{k} 形状 {tuple(v.shape)} != (2,{c},{H},{W})")
        if v.dtype != torch.float32:
            fails.append(f"{k} dtype {v.dtype} != float32")
    # 2) color_hm
    if cc:
        if "color_hm" not in out:
            fails.append("启用了颜色头但没有 color_hm")
        elif tuple(out["color_hm"].shape) != (2, 2, H, W):
            fails.append(f"color_hm 形状 {tuple(out['color_hm'].shape)} != (2,2,{H},{W})")
    elif "color_hm" in out:
        fails.append("color_classes=0 却输出了 color_hm")
    # 3) 数值范围
    if "reg" in out:
        r = out["reg"]
        if not torch.isfinite(r).all():
            fails.append("reg 含 NaN/Inf")
        if not (r.min() >= 0.0 and r.max() <= 1.0):
            fails.append(f"reg 超出 [0,1]: [{r.min():.3f},{r.max():.3f}]")
    if "hm" in out:
        p = out["hm"].sigmoid()
        if not (p.min() >= 0 and p.max() <= 1):
            fails.append("hm sigmoid 超出 [0,1]")
    # 4) 解码/后处理
    for i, b in enumerate(decode(out, cfg)):
        pb = postprocess(b, cfg)
        if len(pb) > cfg.nms_post_max_size:
            fails.append(f"第 {i} 帧框数 {len(pb)} > {cfg.nms_post_max_size}")
    # 5) 确定性
    with torch.no_grad():
        out2 = net(pts, 2)
    d = max(float((out[k] - out2[k]).abs().max()) for k in out)
    if d > 1e-4:
        fails.append(f"两次前向不一致: max diff {d:.2e}")

    if fails:
        print("\n❌ 不符合规范:")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("\n✅ 符合 docs/model_io_spec.md：输出键/形状/dtype、reg 范围、颜色通道、"
          "框数上限、确定性 全部通过")


if __name__ == "__main__":
    main()
