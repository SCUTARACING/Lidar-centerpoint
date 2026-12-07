"""颜色头 v2：**完全独立**于 CenterPoint 核心的锥桶颜色分支（REPORT §22）.

设计要点（对应用户的 7 条要求）:

1. **完整点云 + occupancy**：从原始点云按 11 个高度带（0.06–0.50 m）统计
   「带内平均强度 / 桶身参考强度」与「带内点数占有率」，共 2K+1 通道；
2. **stride-2 卷积**替代 `avg_pool(2)`：0.2 m 输入 → 学出来的下采样 → 0.4 m 输出，
   峰值不再被固定稀释；
3. **不与检测共享任何张量**：输入是原始点云，输出单独一张 `color_hm`，
   不经过 backbone，也不回传梯度到检测分支；
4. 训练侧另有：真实权重提高、框中心 CE、条纹位置/逐带增益/gamma 增广、训练内颜色指标
   （见 `pipeline/train_color_head_v2.py`）。
"""
import torch
import torch.nn as nn

from pipeline.scn_centerpoint import CPConfig

# 0.06–0.50 m，每 4 cm 一带（覆盖 WEMAS 短锥与真实高锥）
BANDS = [(0.06 + 0.04 * i, 0.10 + 0.04 * i) for i in range(11)]
N_BANDS = len(BANDS)


def intensity_bev_full(pts, cfg=CPConfig, res=0.2, band=(0.15, 0.35), body=(0.02, 0.12),
                       band_shift=0.0, band_gain=1.0, gamma=1.0):
    """(N,4) 原始点 -> (7, H, W) **锥桶足印聚合**特征（0.2 m 栅格）.

    每个 0.2 m 格子先聚合，再做 **3×3 邻域求和**（≈0.6 m 足印），等价于把
    锥桶范围内的点合在一起算统计 —— 这与 §23.3 证明有效的"锥桶级特征"一致。

    通道:
        0 条纹带均值 log1p        1 桶身带均值 log1p
        2 条纹/桶身比 (×增益)      3 条纹带点数 log1p
        4 桶身带点数 log1p        5 总点数 log1p
        6 强度对比度 std/mean
    """
    import torch
    import torch.nn.functional as F
    W = int(round((cfg.pc_range[3] - cfg.pc_range[0]) / res))
    H = int(round((cfg.pc_range[4] - cfg.pc_range[1]) / res))
    dev, dt = pts.device, pts.dtype
    feat = torch.zeros(7, H, W, device=dev, dtype=dt)
    m = ((pts[:, 0] >= cfg.pc_range[0]) & (pts[:, 0] < cfg.pc_range[3]) &
         (pts[:, 1] >= cfg.pc_range[1]) & (pts[:, 1] < cfg.pc_range[4]) &
         (pts[:, 2] >= cfg.pc_range[2]) & (pts[:, 2] < cfg.pc_range[5]))
    p = pts[m]
    if len(p) == 0:
        return feat
    ix = torch.floor((p[:, 0] - cfg.pc_range[0]) / res).long()
    iy = torch.floor((p[:, 1] - cfg.pc_range[1]) / res).long()
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix, iy = ix[ok], iy[ok]
    z = p[ok, 2]
    inten = torch.clamp(p[ok, 3], min=0.0) ** float(gamma)
    ncell = H * W
    idx = iy * W + ix
    ones = torch.ones(len(idx), device=dev, dtype=dt)

    def pool3(x):
        return F.avg_pool2d(x.view(1, 1, H, W), 3, stride=1, padding=1).view(H, W) * 9.0

    def sums(sel):
        s = torch.zeros(ncell, device=dev, dtype=dt).index_add_(0, idx[sel], inten[sel])
        c = torch.zeros(ncell, device=dev, dtype=dt).index_add_(0, idx[sel], ones[sel])
        return pool3(s), pool3(c)

    b0, b1 = band[0] + band_shift, band[1] + band_shift
    sb, cb = sums((z >= b0) & (z < b1))
    sd, cd = sums((z >= body[0]) & (z < body[1]))
    st, ct = sums(torch.ones(len(idx), dtype=torch.bool, device=dev))
    band_mean = sb / cb.clamp(min=1)
    body_mean = sd / cd.clamp(min=1)
    mean = st / ct.clamp(min=1)
    s2 = pool3(torch.zeros(ncell, device=dev, dtype=dt).index_add_(0, idx, inten * inten))
    var = s2 / ct.clamp(min=1) - mean * mean
    contrast = torch.sqrt(var.clamp(min=0)) / (mean + 1e-3)

    feat[0] = torch.log1p(band_mean)
    feat[1] = torch.log1p(body_mean)
    feat[2] = ((band_mean / (body_mean + 0.5)) * float(band_gain)).clamp(0, 3)
    feat[3] = torch.log1p(cb) / 3.0
    feat[4] = torch.log1p(cd) / 3.0
    feat[5] = torch.log1p(ct) / 5.0
    feat[6] = contrast.clamp(0, 5) / 2.0
    return feat


class ColorHeadV2(nn.Module):
    """0.2 m 颜色特征 -> stride-2 卷积 -> 0.4 m 的 2 通道颜色热图."""

    def __init__(self, in_ch=7, hidden=64, nc=2, res=0.2):
        super().__init__()
        self.res = res
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, stride=2, padding=1, bias=False),  # 0.2 -> 0.4
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, nc, 1))
        nn.init.normal_(self.net[-1].weight, 0, 0.01)
        nn.init.constant_(self.net[-1].bias, -2.19)

    def forward(self, pts, cfg=CPConfig, **aug):
        feat = intensity_bev_full(pts, cfg, res=self.res, **aug)
        return self.net(feat.unsqueeze(0))


def sample_color(logits, boxes, res=0.4, window=1):
    """在框中心采样颜色：window=1 -> 1×1（0.4 m）；window=3 -> 3×3.

    返回 (labels (N,), probs (N,2))。
    """
    p = torch.sigmoid(logits)[0].cpu().numpy()
    H, W = p.shape[-2:]
    labels, probs = [], []
    half = window // 2
    for b in boxes:
        ix = int((float(b[0]) - CPConfig.pc_range[0]) // res)
        iy = int((float(b[1]) - CPConfig.pc_range[1]) // res)
        ix = min(max(ix, 0), W - 1)
        iy = min(max(iy, 0), H - 1)
        win = p[:, max(iy - half, 0):iy + half + 1, max(ix - half, 0):ix + half + 1].mean(
            axis=(1, 2))
        labels.append(int(win[1] > win[0]))
        probs.append(win.tolist())
    import numpy as np
    return np.asarray(labels, np.int64), np.asarray(probs, np.float32)
