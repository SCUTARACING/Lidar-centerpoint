"""纯 PyTorch 的 pillar 主干（方案 A）—— 不依赖 spconv，可在 RTX 50 系 (sm_120) 上训练/推理.

为什么要有它（REPORT §19）:
  * 现有 SCN 主干用 spconv，预编译轮子只编到 sm_90；sm_120 需要源码编译，而 cumm 源码已不可得，
    实测源码构建产出纯 Python 包（见 docs/portability.md）；
  * 纯 torch 稀疏卷积 shim 又不能用 `torch.searchsorted`（ONNX 导出直接报
    UnsupportedOperatorError），因此无法走 ONNX/TensorRT；
  * 所以 50 系的路线是把 **稀疏 3D 主干换成 pillar + 2D 卷积**：
    上游体素化/检测头/解码/后处理全部不变。

与 SCN 版的对应关系:
  | SCN 版                        | pillar 版                          |
  |-------------------------------|------------------------------------|
  | voxelize (0.05 m, xyzi)       | 点 -> 0.4 m 柱状 grid, 逐点特征     |
  | SparseConv3d x4 (下采样 8)     | Conv2d 若干层 (同分辨率)            |
  | z 上 max -> (128,100,190)     | 直接输出 (128,100,190)             |
  | CenterHead(reg/height/dim/rot/hm) | 同一个 CenterHead（直接复用）   |
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.scn_centerpoint import CPConfig, CenterHead


class PillarConfig(CPConfig):
    """与契约同一套 ROI/输出分辨率，只是把 CSR 体素换成 0.4 m 柱状栅格."""
    pillar_res = 0.4          # 与 out_size_factor*voxel=0.4 一致, 解码不用改
    max_pts_per_pillar = 48
    num_classes = 1


def grid_shape(cfg=CPConfig):
    res = getattr(cfg, "pillar_res", 0.4)
    W = int(round((cfg.pc_range[3] - cfg.pc_range[0]) / res))
    H = int(round((cfg.pc_range[4] - cfg.pc_range[1]) / res))
    return H, W


def pillar_features(pts, cfg=CPConfig):
    """(N,4) 原始点 -> (iy, ix, feats[dx,dy,dz,intensity])，越界点丢弃."""
    res = getattr(cfg, "pillar_res", 0.4)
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
    feats = torch.stack([p[:, 0] - cx, p[:, 1] - cy, p[:, 2], p[:, 3]], 1)
    return iy, ix, feats


class PillarBackbone(nn.Module):
    """逐点 MLP -> 柱内均值 -> 2D CNN. 全部是 Conv2d/index_add，ONNX/TRT 友好."""

    def __init__(self, cfg=CPConfig, in_ch=4, hidden=128, out_ch=256, n_conv=4):
        super().__init__()
        self.cfg = cfg
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Linear(64, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True))
        layers = []
        for i in range(n_conv):
            cin = hidden + (1 if i == 0 else 0)          # 第 0 层额外接点数通道
            cout = hidden if i < n_conv - 1 else out_ch
            layers += [nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                       nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        self.conv = nn.Sequential(*layers)
        self.out_ch = out_ch

    def forward(self, pts_list, batch_size):
        H, W = grid_shape(self.cfg)
        dev = pts_list[0].device if pts_list else torch.device("cpu")
        bev = torch.zeros(batch_size, self.out_ch, H, W, device=dev)
        # 逐帧构建（帧内点级 MLP 后 scatter 平均）
        for b, pts in enumerate(pts_list):
            iy, ix, feats = pillar_features(pts, self.cfg)
            if len(feats) == 0:
                continue
            f = self.mlp(feats)
            idx = iy * W + ix
            cnt = torch.zeros(H * W, 1, device=dev).index_add_(
                0, idx, torch.ones(len(idx), 1, device=dev))
            pooled = torch.zeros(H * W, f.shape[1], device=dev).index_add_(0, idx, f)
            pooled = (pooled / cnt.clamp(min=1)).T.reshape(1, f.shape[1], H, W)
            dens = torch.log1p(cnt).T.reshape(1, 1, H, W) / 4.0
            bev[b:b + 1] = self.conv(torch.cat([pooled, dens], 1))
        return bev


class CenterPointPillar(nn.Module):
    """pillar 主干 + CenterHead；可选颜色头（与检测解耦，输入 detach）。

    color_classes=0 时行为与旧版完全一致（旧 ckpt 可直接加载）；
    color_classes=2 时额外输出 `color_hm` (B,2,100,190)，格式与 PillarV3 相同。
    """

    def __init__(self, cfg=CPConfig, color_classes=0):
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(getattr(cfg, "num_classes", 1))
        self.color_classes = int(color_classes)
        self.backbone = PillarBackbone(cfg)
        self.head = CenterHead(self.backbone.out_ch, 64, self.num_classes)
        if self.color_classes:
            # 颜色头**完全独立**：读原始点的 7 通道分高度强度 BEV（0.2 m），
            # 不碰检测主干，输出 2 通道颜色热图（avg-pool 到 0.4 m，与 V3 同格式）
            from pipeline.color_head import intensity_bev_points
            self._intensity_bev = intensity_bev_points
            self.color_head = nn.Sequential(
                nn.Conv2d(7, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, self.color_classes, 1))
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
        if self.color_classes:
            nn.init.normal_(self.color_head[-1].weight, 0, 0.01)
            nn.init.constant_(self.color_head[-1].bias, -2.19)

    def forward(self, pts_list, batch_size, detach_color=True):
        bev = self.backbone(pts_list, batch_size)
        out = self.head(bev)
        if self.color_classes:
            cols = []
            for pts in pts_list:
                c = self.color_head(self._intensity_bev(pts, self.cfg).unsqueeze(0))
                cols.append(torch.nn.functional.avg_pool2d(c, 2))
            out["color_hm"] = torch.cat(cols, 0)
        return out


if __name__ == "__main__":
    # 快速自检: 前向 + 反向 + 在 50 系上跑
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    print("device:", dev, torch.cuda.get_device_name(dev) if dev.type == "cuda" else "")
    net = CenterPointPillar(PillarConfig).to(dev)
    print("params: %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    pts = [torch.randn(20000, 4, device=dev) * torch.tensor([30, 10, 0.5, 20], device=dev)
           for _ in range(2)]
    out = net(pts, 2)
    print("out:", {k: tuple(v.shape) for k, v in out.items()})
    loss = sum(v.float().mean() for v in out.values())
    loss.backward()
    print("backward ok, grad(hm):", float(net.head.hm.weight.grad.abs().mean()))
