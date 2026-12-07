"""点级颜色分类 + 框内投票（REPORT §23）.

思路：颜色信息在**每一个点**上（条纹点强度高、桶身点强度低），不必先压成 BEV。
对每个检测框，取其邻域内的点，逐点判色，再投票得到锥桶颜色 —— 真实锥桶只有
12 个点时，12 票也足以形成多数。

点特征（相对框中心）：dx, dy, dz, intensity, z, intensity/框内均值
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointColorNet(nn.Module):
    def __init__(self, in_dim=6, hidden=64, nc=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, nc))

    def forward(self, x):
        return self.net(x)


def cone_point_mask(pts, box, radius=0.25, zmin=-0.15, zmax=0.60):
    d = np.hypot(pts[:, 0] - box[0], pts[:, 1] - box[1])
    return (d < radius) & (pts[:, 2] > zmin) & (pts[:, 2] < zmax)


def point_features(pts, box):
    """pts (M,4) 框内点 -> (M,6) 特征."""
    dx = pts[:, 0] - box[0]
    dy = pts[:, 1] - box[1]
    dz = pts[:, 2] - box[2]
    inten = pts[:, 3]
    mean = float(inten.mean()) + 1e-3
    return np.stack([dx, dy, dz, inten, pts[:, 2], inten / mean], 1).astype(np.float32)


@torch.no_grad()
def classify_box(net, pts, box, device="cpu", radius=0.25, min_points=3):
    """单框：返回 (label, prob, n_points)；点数不足返回 (-1, 0.5, n)."""
    m = cone_point_mask(pts, box, radius)
    n = int(m.sum())
    if n < min_points:
        return -1, 0.5, n
    feats = torch.from_numpy(point_features(pts[m], box)).to(device)
    logits = net(feats)
    p = torch.softmax(logits, 1).mean(0)              # 框内投票 = 概率平均
    return int(torch.argmax(p)), float(p.max()), n


@torch.no_grad()
def classify_boxes(net, pts, boxes, device="cpu", radius=0.25, min_points=3):
    return [classify_box(net, pts, b, device, radius, min_points) for b in boxes]


def training_samples(pts, boxes, cls, radius=0.25, rng=None):
    """从一帧里取出所有锥桶框内的点，返回 (feats (M,6), labels (M,))."""
    feats, labels = [], []
    for k, b in enumerate(boxes):
        m = cone_point_mask(pts, b, radius)
        if m.sum() < 1:
            continue
        feats.append(point_features(pts[m], b))
        labels.append(np.full(int(m.sum()), int(cls[k]), np.int64))
    if not feats:
        return np.zeros((0, 6), np.float32), np.zeros(0, np.int64)
    return np.concatenate(feats, 0), np.concatenate(labels, 0)


# ---------------------------------------------------------------------------
# 锥桶级特征 + 分类（实测比"逐点 MLP"和"BEV 颜色头"都强，REPORT §23.3）
# ---------------------------------------------------------------------------

def cone_features(pts, box, radius=0.20, band=(0.15, 0.35), body=(0.02, 0.12)):
    """单锥桶的物理特征：条纹/桶身强度比、各自均值、点数、距离.

    `pts` (N,4)，`box` = (x,y,z,...)。返回长度 7 的向量；可用点为 0 时返回 None。
    """
    d = np.hypot(pts[:, 0] - box[0], pts[:, 1] - box[1])
    near = d < radius
    if near.sum() < 2:
        return None
    z = pts[near, 2]
    inten = pts[near, 3]
    in_band = (z >= band[0]) & (z < band[1])
    in_body = (z >= body[0]) & (z < body[1])
    if in_band.sum() < 1 or in_body.sum() < 1:
        return None
    bm = float(inten[in_band].mean())
    dm = float(inten[in_body].mean())
    ratio = bm / (dm + 1e-3)
    r = float(np.hypot(box[0], box[1]))
    return np.array([ratio, np.log1p(bm), np.log1p(dm), in_band.sum(), in_body.sum(),
                     np.log1p(r), float(intensity_contrast(inten))], np.float32)


def intensity_contrast(inten):
    """锥桶内强度对比度 (std/mean)，辅助判断条纹是否存在."""
    m = float(inten.mean()) + 1e-3
    return float(inten.std() / m)


class ConeColorNet(nn.Module):
    def __init__(self, in_dim=7, hidden=32, nc=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, nc))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def classify_cone(net, pts, box, device="cpu", **kw):
    f = cone_features(pts, box, **kw)
    if f is None:
        return -1, 0.5
    logits = net(torch.from_numpy(f).unsqueeze(0).to(device))
    p = torch.softmax(logits, 1)[0]
    return int(torch.argmax(p)), float(p.max())
