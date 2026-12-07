import torch

from fsds_centerpoint import CPConfig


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


