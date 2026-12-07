"""pillar 主干 v3：高度分层 + BEV 双分支 + 门控融合 + ResNet/FPN 主干（REPORT §21）.

结构::

    点云 ─┬─ Height Branch: Z 分 7 层 (每层 occupancy + 平均强度) → Conv/Res → F_h
          └─ BEV  Branch : XY 柱统计 (均值/最大/密度/位置)      → Conv/Res → F_b
                                     │
                       F = σ(W_h F_h + W_b F_b) ⊙ F_h + (1-σ) ⊙ F_b
                                     │
        Stem(64) → Stage1(64,1×,×2) → Stage2(128,2×,×3,SE) → Stage3(256,4×,×4,SE)
                 → Stage4(256,8×,×2,SE) → FPN(64) → 128 → CenterHead + ColourHead

相对 v1/v2 的改进:
  * 高度不再被均值池化压扁：分层 occupancy/强度让网络能"看到"锥桶的垂直剖面（条纹）；
  * 门控融合让网络按场景自己决定高度特征与平面特征的权重；
  * ResNet + SE + FPN：小目标需要多尺度细节，不能只用最深层。
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.scn_centerpoint import CenterHead, CPConfig

Z_BINS = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
          (0.20, 0.25), (0.25, 0.30), (0.30, 0.36)]


class PillarV3Config(CPConfig):
    pillar_res = 0.4
    num_classes = 1
    color_classes = 2
    z_bins = tuple(Z_BINS)


def grid_shape(cfg):
    res = getattr(cfg, "pillar_res", 0.4)
    W = int(round((cfg.pc_range[3] - cfg.pc_range[0]) / res))
    H = int(round((cfg.pc_range[4] - cfg.pc_range[1]) / res))
    return H, W


def _scatter_mean_max_sum(values, idx, n_cells):
    """values (N,C), idx (N,) -> (mean (N,C), max (N,C), cnt (N,1)) 映射到 n_cells 个格子."""
    C = values.shape[1]
    cnt = torch.zeros(n_cells, 1, device=values.device, dtype=values.dtype)
    cnt.index_add_(0, idx, torch.ones(len(idx), 1, device=values.device, dtype=values.dtype))
    s = torch.zeros(n_cells, C, device=values.device, dtype=values.dtype)
    s.index_add_(0, idx, values)
    mean = s / cnt.clamp(min=1)
    mx = torch.full((n_cells, C), -1e4, device=values.device, dtype=values.dtype)
    mx.index_reduce_(0, idx, values, "amax", include_self=True)
    mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
    return mean, mx, cnt


def voxelize_inputs(pts, cfg):
    """返回 (bev (Cb,H,W), hgt (2*K,H,W)) 合并在 batch 维前."""
    res = getattr(cfg, "pillar_res", 0.4)
    bins = getattr(cfg, "z_bins", Z_BINS)
    x0, y0 = cfg.pc_range[0], cfg.pc_range[1]
    H, W = grid_shape(cfg)
    m = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + W * res) &
         (pts[:, 1] >= y0) & (pts[:, 1] < y0 + H * res) &
         (pts[:, 2] >= cfg.pc_range[2]) & (pts[:, 2] < cfg.pc_range[5]))
    p = pts[m]
    if len(p) == 0:
        return (torch.zeros(5, H, W, device=pts.device),
                torch.zeros(2 * len(bins), H, W, device=pts.device))
    ix = torch.floor((p[:, 0] - x0) / res).long().clamp(0, W - 1)
    iy = torch.floor((p[:, 1] - y0) / res).long().clamp(0, H - 1)
    idx = iy * W + ix
    cx = x0 + (ix.float() + 0.5) * res
    cy = y0 + (iy.float() + 0.5) * res
    # BEV 分支: dx, dy, intensity(均值), intensity(最大), 密度
    per_point = torch.stack([p[:, 0] - cx, p[:, 1] - cy, p[:, 3]], 1)
    mean, mx, cnt = _scatter_mean_max_sum(per_point, idx, H * W)
    bev = torch.zeros(5, H * W, device=p.device, dtype=p.dtype)
    bev[0] = mean[:, 0]
    bev[1] = mean[:, 1]
    bev[2] = mean[:, 2]
    bev[3] = mx[:, 2]
    bev[4] = torch.log1p(cnt[:, 0]) / 4.0
    # 高度分支: 每层 occupancy + 平均强度
    z = p[:, 2]
    hgt = torch.zeros(2 * len(bins), H * W, device=p.device, dtype=p.dtype)
    for b, (lo, hi) in enumerate(bins):
        sel = (z >= lo) & (z < hi)
        if sel.sum() == 0:
            continue
        mm, _, cc = _scatter_mean_max_sum(p[sel, 3:4], idx[sel], H * W)
        hgt[2 * b] = mm[:, 0]
        hgt[2 * b + 1] = torch.log1p(cc[:, 0]) / 3.0
    return bev.reshape(5, H, W), hgt.reshape(2 * len(bins), H, W)


class SEBlock(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, ch // r, 1),
                                nn.ReLU(inplace=True), nn.Conv2d(ch // r, ch, 1),
                                nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock(cout) if se else nn.Identity()
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = self.down(x) if self.down is not None else x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + idt, inplace=True)


class Branch(nn.Module):
    def __init__(self, cin, ch=64, n=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResBlock(ch, ch) for _ in range(n)])

    def forward(self, x):
        return self.body(self.inp(x))


class PillarV3Backbone(nn.Module):
    def __init__(self, cfg=PillarV3Config, ch=64):
        super().__init__()
        self.cfg = cfg
        nb = len(getattr(cfg, "z_bins", Z_BINS))
        self.bev_branch = Branch(5, ch, 2)
        self.hgt_branch = Branch(2 * nb, ch, 2)
        self.gate = nn.Sequential(nn.Conv2d(2 * ch, ch, 1, bias=False), nn.BatchNorm2d(ch),
                                  nn.ReLU(inplace=True), nn.Conv2d(ch, ch, 1), nn.Sigmoid())
        # ResNet 主干
        self.stem = nn.Sequential(nn.Conv2d(ch, 64, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.s1 = nn.Sequential(*[ResBlock(64, 64) for _ in range(2)])
        self.s2 = nn.Sequential(ResBlock(64, 128, 2, se=True), *[ResBlock(128, 128, se=True)
                                                                 for _ in range(2)])
        self.s3 = nn.Sequential(ResBlock(128, 256, 2, se=True), *[ResBlock(256, 256, se=True)
                                                                  for _ in range(3)])
        self.s4 = nn.Sequential(ResBlock(256, 256, 2, se=True), ResBlock(256, 256, se=True))
        # FPN
        self.lat = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256, 256)])
        self.fpn = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                 nn.Conv2d(64, 128, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.out_ch = 128

    def forward(self, bev_in, hgt_in):
        fb = self.bev_branch(bev_in)
        fh = self.hgt_branch(hgt_in)
        g = self.gate(torch.cat([fh, fb], 1))
        x = g * fh + (1 - g) * fb
        x = self.stem(x)
        c1 = self.s1(x)
        c2 = self.s2(c1)
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        l1, l2, l3, l4 = (self.lat[i](c) for i, c in enumerate((c1, c2, c3, c4)))
        size = l1.shape[-2:]
        p4 = l4
        p3 = l3 + F.interpolate(p4, size=l3.shape[-2:], mode="nearest")
        p2 = l2 + F.interpolate(p3, size=l2.shape[-2:], mode="nearest")
        p1 = l1 + F.interpolate(p2, size=l1.shape[-2:], mode="nearest")
        return self.fpn(F.interpolate(p1, size=size, mode="nearest"))


class CenterPointPillarV3(nn.Module):
    def __init__(self, cfg=PillarV3Config):
        super().__init__()
        self.cfg = cfg
        self.num_classes = int(getattr(cfg, "num_classes", 1))
        self.color_classes = int(getattr(cfg, "color_classes", 2))
        self.backbone = PillarV3Backbone(cfg)
        self.head = CenterHead(self.backbone.out_ch, 64, self.num_classes)
        # 通用颜色头：**完全独立**，读原始点的 7 通道分高度强度 BEV（0.2 m），
        # 不经检测主干、不回传梯度；输出 avg-pool 到 0.4 m，与检测头同分辨率
        self.color_mode = str(getattr(cfg, "color_head", "dense"))
        if self.color_mode == "profile":
            # 高度剖面颜色头：作为子模块挂在模型里，但只读原始点云（与检测解耦）
            from pipeline.profile_color import ProfileColorHead
            self.color_clf = ProfileColorHead.cold_start(
                n=int(getattr(cfg, "color_n_layers", 10)),
                radius=float(getattr(cfg, "color_radius", 0.25)))
        else:
            from pipeline.color_head_v2 import ColorHeadV2
            self.color_head = ColorHeadV2(nc=self.color_classes)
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


    def forward(self, pts_list, batch_size, detach_color=True):
        """detach_color=True 时颜色头只读特征、不回传梯度 —— 颜色学习不会扰动
        3D 中心/框的定位（用户要求：颜色头相对独立）。"""
        H, W = grid_shape(self.cfg)
        dev = pts_list[0].device if pts_list else torch.device("cpu")
        bev = torch.zeros(batch_size, 5, H, W, device=dev)
        hgt = torch.zeros(batch_size, 2 * len(self.cfg.z_bins), H, W, device=dev)
        for b, pts in enumerate(pts_list):
            bev[b], hgt[b] = voxelize_inputs(pts, self.cfg)
        feat = self.backbone(bev, hgt)
        out = self.head(feat)
        # 颜色头：只读原始点云，与 feat（检测特征）完全无关
        if self.color_classes > 0 and self.color_mode != "profile":
            out["color_hm"] = torch.cat([self.color_head(p, self.cfg) for p in pts_list], 0)
        return out

    def classify_cloud(self, pts):
        """与检测**解耦**的颜色接口：点云 -> [(x, y, colour, conf, n)]."""
        return self.color_clf.classify_cloud(pts)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device(args.device)
    net = CenterPointPillarV3(PillarV3Config).to(dev)
    print("params %.2f M" % (sum(p.numel() for p in net.parameters()) / 1e6))
    pts = [torch.randn(30000, 4, device=dev) * torch.tensor([30, 10, 0.5, 20], device=dev)
           for _ in range(args.batch)]
    out = net(pts, args.batch)
    print({k: tuple(v.shape) for k, v in out.items()})
    sum(v.float().mean() for v in out.values()).backward()
    print("backward ok, %.1f GB" % (torch.cuda.max_memory_allocated(dev) / 1e9))
