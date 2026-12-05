#!/usr/bin/env python3
"""仿真域随机化 (sim -> real gap 缓解).

FSDS 是理想射线投射: 没有多回波、没有距离噪声、没有线束缺失、地面是完美平面,
远处锥桶总是落在规则的"地面环"上。模型可能把这些伪影当成线索, 一到真实数据就掉点。
这里在**训练时**对仿真帧注入几类与真实 AT128 相近的缺陷:

  1. 射线距离噪声   r' = r + N(0, (0.01 + 0.002 r)^2)           (1 cm + 0.2 % 距离)
  2. 线束缺失       按 0.2° 仰角量化, 随机丢 0~2 条水平线 + 一个水平扇区
  3. 地面扰动       只对 z<0.12 的地面点叠加低频起伏 + 逐点高度噪声, 破坏"完美地面环"
  4. 点随机丢弃     5%~15% 的点直接丢弃 (强度回波丢失)
  5. 强度扰动       已有增广 (乘以 [0.6,1.4] 增益 / 10% 置零) 在 train_scn 里

只改点云, 不改标签 (框中心来自地图精确坐标), 因此 DR 不引入标注误差。
"""
import numpy as np

from pipeline.build_expanded_dataset import CONE_DX, CONE_DY


def _randint(rng, lo, hi):
    """兼容 np.random 模块 (randint) 与 Generator (integers)."""
    return int(rng.integers(lo, hi)) if hasattr(rng, "integers") else int(rng.randint(lo, hi))


def _range_noise(p, rng, strength):
    r = np.linalg.norm(p[:, :2], axis=1)
    sigma = np.minimum(strength * (0.01 + 0.002 * r), 0.10 * strength)
    p[:, :2] += rng.normal(0.0, 1.0, size=(len(p), 2)) * sigma[:, None]


def _drop_scanlines(p, rng, strength):
    """按仰角量化成 0.2° 线, 随机丢 1~2 条整线; 再随机挖掉一个水平扇区."""
    r = np.maximum(np.linalg.norm(p[:, :2], axis=1), 1e-3)
    elev = np.degrees(np.arctan2(p[:, 2], r))
    line = np.round(elev / 0.2).astype(np.int32)
    uniq = np.unique(line)
    if len(uniq) > 8 and rng.random() < 0.5 * strength:
        k = _randint(rng, 1, 3)
        drop = rng.choice(uniq, size=min(k, len(uniq)), replace=False)
        p = p[~np.isin(line, drop)]
    if len(p) and rng.random() < 0.4 * strength:
        az = np.degrees(np.arctan2(p[:, 1], np.maximum(p[:, 0], 1e-3)))
        c = rng.uniform(-60, 60)
        w = rng.uniform(2.0, 8.0)
        p = p[np.abs(az - c) > w]
    return p


def _ground_warp(p, rng, strength):
    """地面点 (z<0.12) 加低频起伏 + 逐点高度噪声; 锥桶点不动."""
    g = p[:, 2] < 0.12
    if g.sum() < 50:
        return p
    x, y = p[g, 0], p[g, 1]
    lam = rng.uniform(8.0, 25.0)
    ph = rng.uniform(0, 2 * np.pi, size=2)
    amp = strength * rng.uniform(0.005, 0.025)
    dz = (amp * np.sin(2 * np.pi * x / lam + ph[0]) +
          amp * np.sin(2 * np.pi * y / (lam * 1.7) + ph[1]))
    dz = dz + rng.normal(0.0, strength * 0.01, size=g.sum())
    p[g, 2] += dz
    return p


def _drop_points(p, rng, strength):
    keep = rng.random(len(p)) > (strength * rng.uniform(0.05, 0.15))
    return p[keep]


def _visible_boxes(p, boxes, need=1):
    """丢点/丢线之后, 只保留框内仍有 >=need 个点的标签.

    远处锥桶在 AT128 上只有 1-2 个点, 丢点后可能一个点都不剩。若保留这些"无点正样本",
    等于教网络在空处出框 (实测会让真实数据误报翻 3 倍)。这与采数时"只保留至少 1 个点
    的锥桶"的可见性口径一致。
    """
    if boxes is None or len(boxes) == 0 or len(p) == 0:
        return boxes
    hx, hy = CONE_DX / 2, CONE_DY / 2
    keep = []
    for b in boxes:
        m = ((np.abs(p[:, 0] - b[0]) <= hx) & (np.abs(p[:, 1] - b[1]) <= hy)
             & (p[:, 2] > 0.02) & (p[:, 2] < 0.4))
        if m.sum() >= need:
            keep.append(True)
        else:
            keep.append(False)
    return boxes[np.asarray(keep, bool)]


def apply_sim_dr(pts, boxes, rng=None, strength=1.0, filter_labels=True):
    """对仿真帧做域随机化. pts (N,4) xyzi; boxes (M,7) 会被过滤到"仍有可见点"的标签."""
    if strength <= 0 or len(pts) == 0:
        return pts, boxes
    rng = rng if rng is not None else np.random
    p = _drop_scanlines(pts, rng, strength)
    if len(p) == 0:
        return pts, boxes
    p = _drop_points(p, rng, strength)
    if len(p) == 0:
        return pts, boxes
    _range_noise(p, rng, strength)
    p = _ground_warp(p, rng, strength)
    if filter_labels and boxes is not None and len(boxes):
        boxes = _visible_boxes(p, boxes)
    return p, boxes
