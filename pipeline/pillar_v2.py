"""pillar 主干 v2：把 SCN 的优势（细粒度 + 强度细节）补回 pillar（REPORT §20）.

改进点（相对 `pillar_centerpoint.py`）:
  1. **0.2 m 柱**（SCN 用 0.05 m 体素，0.4 m 柱太粗）→ stride-2 stem 再回到 0.4 m 给 head；
  2. **逐点特征更丰富**: dx, dy, dz, intensity, z/0.35（归一化高度）；
  3. **mean + max 双池化**: 均值保留平均反射率（颜色），max 保留条纹峰值（结构）；
  4. **更宽的卷积**（256）和更多层，参数量接近 SCN 的 4.8 M。

解码/后处理与 SCN 完全一致（head 输出 100x190 @0.4 m）。
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.scn_centerpoint import CenterHead, CPConfig


class PillarV2Config(CPConfig):
    pillar_res = 0.2            # 柱状栅格 0.2 m（head 仍在 0.4 m）
    num_classes = 1
    max_pillar_pts = 0          # 不做截断（按需）


def grid_shape(cfg):
    res = getattr(cfg, "pillar_res", 0.2)
    W = int(round((cfg.pc_range[3] - cfg.pc_range[0]) / res))
    H = int(round((cfg.pc_range[4] - cfg.pc_range[1]) / res))
    return H, W


def pillar_features(pts, cfg):
    """(N,4) -> (iy, ix, feats[:, 5])，越界点丢弃."""
    res = getattr(cfg, "pillar_res", 0.2)
    x0, y0 = cfg.pc_range[0], cfg.pc_range[1]
    H, W = grid_shape(cfg)
    m = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + W * res) &
         (pts[:, 1] >= y0) & (pts[:, 1] < y0 + H * res) &
         (pts[:, 2] >= cfg.pc_range[2]) & (pts[:, 2] < cfg.pc_range[5]))
    p = pts[m]
    ix = torch.floor((p[:, 0] - x0) / res).long().clamp(0, W - 1)
    iy = torch.floor((p[:, 1] - y0) / res).long().clamp(0, H - 1)
    cx = x0 + (ix.float() + 0.5) * res
    cy = y0 + (iy.float() + 0.5) * res
    z = p[:, 2]
    feats = torch.stack([p[:, 0] - cx, p[:, 1] - cy, z, p[:, 3], z / 0.35], 1)
    return iy, ix, feats


class PillarBackboneV2(nn.Module):
    def __init__(self, cfg=CPConfig, in_ch=5, hidden=128, out_ch=256):
        super().__init__()
        self.cfg = cfg
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Linear(64, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True))
        # 0.2 m -> 0.4 m
        self.stem = nn.Sequential(
            nn.Conv2d(hidden * 2 + 1, out_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True))
        self.out_ch = out_ch

    def forward(self, pts_list, batch_size):
        H, W = grid_shape(self.cfg)
        dev = pts_list[0].device if pts_list else torch.device("cpu")
        bev = torch.zeros(batch_size, self.out_ch, H // 2, W // 2, device=dev)
        for b, pts in enumerate(pts_list):
            iy, ix, feats = pillar_features(pts, self.cfg)
            if len(feats) == 0:
                continue
            f = self.mlp(feats)                     # (N, hidden)
            idx = iy * W + ix
            cnt = torch.zeros(H * W, 1, device=dev).index_add_(
                0, idx, torch.ones(len(idx), 1, device=dev))
            s = torch.zeros(H * W, f.shape[1], device=dev).index_add_(0, idx, f)
            mean = (s / cnt.clamp(min=1)).T.reshape(1, f.shape[1], H, W)
            mx = torch.full((H * W, f.shape[1]), -1e4, device=dev)
            mx.index_reduce_(0, idx, f, "amax", include_self=True)
            # 空柱置 0（否则 -1e4 会污染 BN 统计）
            mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
            mx = mx.T.reshape(1, f.shape[1], H, W)
            dens = torch.log1p(cnt).T.reshape(1, 1, H, W) / 4.0
            bev[b:b + 1] = self.conv(self.stem(torch.cat([mean, mx, dens], 1)))
        return bev


class CenterPointPillarV2(nn.Module):
    def __init__(self, cfg=PillarV2Config):
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(getattr(cfg, "num_classes", 1))
        self.backbone = PillarBackboneV2(cfg)
        self.head = CenterHead(self.backbone.out_ch, 64, self.num_classes)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in (self.head.reg, self.head.height, self.head.dim, self.head.rot):
            nn.init.normal_(m.weight, 0, 0.001)
            nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.head.hm.weight, 0, 0.01)
        nn.init.constant_(self.head.hm.bias, -2.19)

    def forward(self, pts_list, batch_size):
        return self.head(self.backbone(pts_list, batch_size))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device(args.device)
    net = CenterPointPillarV2(PillarV2Config).to(dev)
    print("params %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    pts = [torch.randn(30000, 4, device=dev) * torch.tensor([30, 10, 0.5, 20], device=dev)
           for _ in range(args.batch)]
    out = net(pts, args.batch)
    print("out", {k: tuple(v.shape) for k, v in out.items()})
    sum(v.float().mean() for v in out.values()).backward()
    print("backward ok, mem %.1f GB" % (torch.cuda.max_memory_allocated(dev) / 1e9))
