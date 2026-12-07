#!/usr/bin/env python3
"""把检测权重 (v3b) 与"高度剖面"颜色头合并成**一个**部署 checkpoint (REPORT §24).

用法:
  python3 pipeline/build_deploy_ckpt.py --det runs/pillar_v3b/best.pth \
      --color runs/profile_color/best.pth --out runs/pillar_v3b_profile/best.pth
"""
import argparse, sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.pillar_v3 import CenterPointPillarV3, PillarV3Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/pillar_v3b/best.pth")
    ap.add_argument("--color", default="runs/profile_color/best.pth")
    ap.add_argument("--out", default="runs/pillar_v3b_profile/best.pth")
    args = ap.parse_args()
    det = torch.load(args.det, map_location="cpu", weights_only=False)
    col = torch.load(args.color, map_location="cpu", weights_only=False)
    n_layers = int(col.get("n_layers", 10))
    cfg = {k: v for k, v in (det.get("cfg") or {}).items()}
    cfg.update({"color_classes": 2, "color_head": "profile",
                "color_n_layers": n_layers, "color_radius": float(col.get("radius", 0.25))})
    Cfg = type("CfgDeploy", (PillarV3Config,), cfg)
    net = CenterPointPillarV3(Cfg)
    own = net.state_dict()
    sd = {k: v for k, v in det["model"].items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(sd, strict=False)
    # 剖面分类器的权重是 ProfileColorNet（键名 net.*），挂到 head 下要加前缀
    net.color_clf.load_state_dict({"net." + k: v for k, v in col["profile_color"].items()},
                                  strict=False)
    net.color_clf.mu.copy_(torch.from_numpy(np.asarray(col["mu"])).float())
    net.color_clf.sd.copy_(torch.from_numpy(np.asarray(col["sd"])).float())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"model": net.state_dict(), "cfg": cfg, "epoch": det.get("epoch"),
                "arch": det.get("arch", "v3"), "backbone": "pillar",
                "color_head": "profile", "metrics": det.get("metrics", {})}, args.out)
    print(f"[out] {args.out}  color_layers={n_layers}  params="
          f"{sum(p.numel() for p in net.parameters())/1e6:.2f} M")


if __name__ == "__main__":
    main()
