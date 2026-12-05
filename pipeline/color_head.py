#!/usr/bin/env python3
"""颜色检测头：在**冻结的检测器** BEV 特征上加一个蓝/黄分类头 (REPORT §15).

设计（用户要求：不动原检测头）：

    点云 -> SCN backbone -> BEV(128,100,190) -> RPN -> [原 CenterHead]  -> 检测框（完全不变）
                                            └-> [ColorHead]           -> 2 通道颜色热图

* 检测头/主干全部冻结（`requires_grad=False` + eval），所以**检测结果逐位不变**；
* 颜色头只看 BEV 特征，学到的是"这个位置的锥桶强度/形状规律像蓝还是像黄"；
* 推理时先按原检测头出框，再在框中心对应的 BEV 格子（3×3 均值）上比
  `sigmoid(c_blue)` 与 `sigmoid(c_yellow)`，argmax 作为该框的颜色。

这样部署端只需要多带一个 2 通道卷积分支，检测后处理的 score / NMS / 83 框上限都不用改。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.scn_centerpoint import CPConfig, decode, postprocess


class ColorHead(nn.Module):
    def __init__(self, in_ch=128, hidden=64, nc=2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=True),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.hm = nn.Conv2d(hidden, nc, 1)
        nn.init.normal_(self.hm.weight, 0, 0.01)
        nn.init.constant_(self.hm.bias, -2.19)

    def forward(self, bev):
        return self.hm(self.shared(bev))


def intensity_bev(feats, coords, cfg=CPConfig, band=(0.19, 0.30), base=(0.02, 0.12),
                  high=(0.30, 0.34), normalize=True):
    """从体素特征拼 4 通道强度 BEV (stride 8, 100x190):

        0: 下段桶身 平均强度
        1: 功能条纹 平均强度
        2: 上段桶身 平均强度
        3: 离地点密度 log1p(cnt)/5

    每个通道按**本帧**非零值的 95 分位归一化, 这样仿真/真实的绝对强度差
    (仿真锥桶 ~24 / 真实 ~17) 不会让颜色头学成"域分类器"。
    """
    B = int(coords[:, 0].max().item()) + 1 if len(coords) else 1
    H = cfg.sparse_shape[1] // cfg.out_size_factor   # 100
    W = cfg.sparse_shape[2] // cfg.out_size_factor   # 190
    R = cfg.out_size_factor
    dev, dt = feats.device, feats.dtype
    bev = torch.zeros(B, 4, H, W, device=dev, dtype=dt)
    if len(coords) == 0:
        return bev
    vz, vy, vx = coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()
    cy, cx = vy // R, vx // R
    zc = cfg.pc_range[2] + (vz.float() + 0.5) * cfg.voxel_size[2]
    inten = feats[:, 3]
    b = coords[:, 0].long()
    cnt = torch.zeros(B, 3, H, W, device=dev, dtype=dt)

    def add(mask, ch):
        if mask.sum() == 0:
            return
        flat = b[mask] * (4 * H * W) + ch * H * W + cy[mask] * W + cx[mask]
        bev.view(-1).index_add_(0, flat, inten[mask])
        flatc = b[mask] * (3 * H * W) + ch * H * W + cy[mask] * W + cx[mask]
        cnt.view(-1).index_add_(0, flatc, torch.ones_like(inten[mask]))

    add((zc >= base[0]) & (zc < base[1]), 0)
    add((zc >= band[0]) & (zc < band[1]), 1)
    add((zc >= high[0]) & (zc < high[1]), 2)
    bev[:, :3] = bev[:, :3] / cnt.clamp(min=1)
    bev[:, 3] = torch.log1p(cnt.sum(1)) / 5.0
    if normalize:
        for i in range(3):
            v = bev[:, i][bev[:, i] > 0]
            if v.numel() > 50:
                bev[:, i] = bev[:, i] / v.quantile(0.95).clamp(min=0.5)
    return bev


class IntensityColorHead(nn.Module):
    """读强度 BEV 的颜色头（4 -> 32 -> 2），与检测器完全解耦."""

    def __init__(self, in_ch=4, hidden=32, nc=2, band=(0.19, 0.30)):
        super().__init__()
        self.band = band
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, nc, 1))
        nn.init.normal_(self.net[-1].weight, 0, 0.01)
        nn.init.constant_(self.net[-1].bias, -2.19)

    def forward(self, feats, coords, batch_size, cfg=CPConfig):
        bev = intensity_bev(feats, coords, cfg, band=self.band)
        return self.net(bev)


class DetectorWithColor(nn.Module):
    """冻结检测器 + 颜色头。forward 返回 (检测头输出, 颜色 logits)。"""

    def __init__(self, detector, color_head):
        super().__init__()
        self.detector = detector
        self.color = color_head
        for p in self.detector.parameters():
            p.requires_grad_(False)
        self.detector.eval()

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()          # 冻结部分永远 eval（BN 不更新）
        return self

    def forward(self, feats, coords, batch_size):
        with torch.no_grad():
            bev = self.detector.forward_bev(feats, coords, batch_size)
        return self.detector.head(bev), self.color(bev)


class DetectorWithIntensityColor(nn.Module):
    """冻结检测器（出框）+ 强度 BEV 颜色头（出颜色）。"""

    def __init__(self, detector, color_head):
        super().__init__()
        self.detector = detector
        self.color = color_head
        for p in self.detector.parameters():
            p.requires_grad_(False)
        self.detector.eval()

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    def color_only(self, feats, coords, batch_size):
        return self.color(feats, coords, batch_size, self.detector.cfg)

    def forward(self, feats, coords, batch_size):
        with torch.no_grad():
            out_det = self.detector(feats, coords, batch_size)
        return out_det, self.color(feats, coords, batch_size, self.detector.cfg)


def color_logits_to_boxes(boxes, col_logits, cfg=CPConfig, window=3):
    """给检测框分配颜色: 在框中心 BEV 格子的 window×window 区域取均值后 argmax."""
    if len(boxes) == 0:
        return boxes
    b = boxes.copy()
    vx = cfg.voxel_size[0] * cfg.out_size_factor
    vy = cfg.voxel_size[1] * cfg.out_size_factor
    H, W = col_logits.shape[-2:]
    probs = torch.sigmoid(col_logits).cpu().numpy()[0]           # (2,H,W)
    r = window // 2
    labels = np.zeros(len(b), np.float32)
    for i, box in enumerate(b):
        ix = int(round((box[0] - cfg.pc_range[0]) / vx))
        iy = int(round((box[1] - cfg.pc_range[1]) / vy))
        ix = min(max(ix, 0), W - 1)
        iy = min(max(iy, 0), H - 1)
        x0, x1 = max(ix - r, 0), min(ix + r + 1, W)
        y0, y1 = max(iy - r, 0), min(iy + r + 1, H)
        score = probs[:, y0:y1, x0:x1].mean(axis=(1, 2))
        labels[i] = float(np.argmax(score))
    b[:, 7] = labels
    return b


def decode_det_with_color(out_det, out_col, cfg=CPConfig):
    """一帧的检测框（原后处理）+ 颜色标签."""
    res = []
    dets = decode(out_det, cfg)
    for i, d in enumerate(dets):
        boxes = postprocess(d, cfg)
        res.append(color_logits_to_boxes(boxes, out_col[i:i + 1], cfg))
    return res


# ---------------------------------------------------------------------------
# A1: 直接读**原始点**的 0.2 m 强度 BEV 颜色头（配合 pillar 检测器，纯 torch）
# ---------------------------------------------------------------------------

def intensity_bev_points(pts, cfg=CPConfig, res=0.2, bands=None, normalize=True):
    """(N,4) 原始点 -> 多高度带强度 BEV（默认 0.2 m，200x380，7 通道）。

    通道 0..5: 0.10–0.14 / 0.14–0.18 / 0.18–0.22 / 0.22–0.26 / 0.26–0.30 / 0.30–0.34 m
              的**带内平均强度 / 桶身参考强度**（比例，跨域尺度不变）
    通道 6:   点数密度 log1p(cnt)/5

    为什么要比例：仿真锥桶条纹亮/黄桶条纹暗的绝对强度差和真实域不同，
    但"条纹相对桶身的亮度比"是同一个物理量；分 6 个带是为了让网络自己找到
    真实锥桶条纹的实际高度（实测真实条纹在 0.26–0.31 m，比 WEMAS 的 0.12–0.22 高）。
    """
    import torch
    if bands is None:
        bands = [(0.10, 0.14), (0.14, 0.18), (0.18, 0.22),
                 (0.22, 0.26), (0.26, 0.30), (0.30, 0.34)]
    W = int(round((cfg.pc_range[3] - cfg.pc_range[0]) / res))
    H = int(round((cfg.pc_range[4] - cfg.pc_range[1]) / res))
    dev, dt = pts.device, pts.dtype
    nc = len(bands) + 1
    bev = torch.zeros(nc, H, W, device=dev, dtype=dt)
    m = ((pts[:, 0] >= cfg.pc_range[0]) & (pts[:, 0] < cfg.pc_range[3]) &
         (pts[:, 1] >= cfg.pc_range[1]) & (pts[:, 1] < cfg.pc_range[4]) &
         (pts[:, 2] >= cfg.pc_range[2]) & (pts[:, 2] < cfg.pc_range[5]))
    p = pts[m]
    if len(p) == 0:
        return bev
    ix = torch.floor((p[:, 0] - cfg.pc_range[0]) / res).long().clamp(0, W - 1)
    iy = torch.floor((p[:, 1] - cfg.pc_range[1]) / res).long().clamp(0, H - 1)
    z, inten = p[:, 2], p[:, 3]
    means = []
    cnt = torch.zeros(len(bands), H * W, device=dev, dtype=dt)
    for ch, (lo, hi) in enumerate(bands):
        sel = (z >= lo) & (z < hi)
        idx = iy[sel] * W + ix[sel]
        acc = torch.zeros(H * W, device=dev, dtype=dt).index_add_(0, idx, inten[sel])
        c = torch.zeros(H * W, device=dev, dtype=dt).index_add_(0, idx,
                                                               torch.ones_like(inten[sel]))
        cnt[ch] = c
        means.append((acc / c.clamp(min=1)).reshape(H, W))
    body = 0.5 * (means[0] + means[1])           # 桶身参考: 最低两个带
    for ch in range(len(bands)):
        bev[ch] = (means[ch] / (body + 0.5)).clamp(0, 3)
    bev[-1] = torch.log1p(cnt.sum(0)).reshape(H, W) / 5.0
    return bev


class PointIntensityColorHead(nn.Module):
    """原始点 -> 0.2 m 强度 BEV -> 2 通道颜色热图（与检测器解耦，纯 torch）。"""

    def __init__(self, in_ch=7, hidden=32, nc=2, res=0.2, band=None):
        super().__init__()
        self.res = res
        self.band = band
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, nc, 1))
        nn.init.normal_(self.net[-1].weight, 0, 0.01)
        nn.init.constant_(self.net[-1].bias, -2.19)

    def forward(self, pts, cfg=CPConfig):
        bev = intensity_bev_points(pts, cfg, res=self.res)
        return self.net(bev.unsqueeze(0))
