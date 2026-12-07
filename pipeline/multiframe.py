"""多帧点云累积：用相邻帧的锥桶标签估计刚体变换，把前 K 帧点云对齐到当前帧（REPORT §23）.

为什么需要：真实数据每个锥桶中位数只有 **12 个点**，颜色头（BEV 或逐点）都受限于点数；
锥桶是静止目标，连续 3–5 帧里的观测可以叠加成 40+ 个点。

没有 pose 怎么办：**用锥桶自身做对应点**。相邻两帧的 GT 锥桶是同一批物理目标，
最近邻匹配后做 2D 刚体配准（Umeyama，无尺度），即可把上一帧点云对齐到当前帧。
"""
import numpy as np


def match_cones(src, dst, gate=3.0):
    """src/dst: (N,2) 中心点；返回匹配对下标 (i_src, i_dst)，一对一贪心."""
    if len(src) == 0 or len(dst) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.linalg.norm(dst[:, None, :] - src[None, :, :], axis=2)
    si, di = [], []
    used = np.zeros(len(src), bool)
    for j in np.argsort(d.min(1)):
        i = int(np.argmin(np.where(used, 1e9, d[j])))
        if d[j, i] <= gate:
            si.append(i)
            di.append(j)
            used[i] = True
    return np.asarray(si, int), np.asarray(di, int)


def rigid_2d(src, dst, weights=None):
    """最小二乘 2D 刚体变换: dst ≈ R @ src + t（无缩放）."""
    if len(src) < 3:
        return np.eye(2), np.zeros(2)
    w = np.ones(len(src)) if weights is None else weights
    w = w / w.sum()
    cs = (src * w[:, None]).sum(0)
    cd = (dst * w[:, None]).sum(0)
    a = src - cs
    b = dst - cd
    H = (a * w[:, None]).T @ b
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cd - R @ cs
    return R, t


def estimate_align(src_xy, dst_xy, gate=3.0):
    """用两帧锥桶中心估计把 src 对齐到 dst 的 (R,t)；匹配不足时返回单位变换."""
    si, di = match_cones(src_xy, dst_xy, gate)
    if len(si) < 3:
        return np.eye(2), np.zeros(2)
    return rigid_2d(src_xy[si], dst_xy[di])


def align_points(pts, R, t):
    out = pts.copy()
    out[:, :2] = pts[:, :2] @ R.T + t
    return out


def accumulate(items, idx, k=3, load_points=None, load_boxes=None):
    """把 items[idx-k .. idx] 的点云对齐并拼到当前帧.

    返回 (pts (N,4), 使用的帧数, 各帧变换残差中位数[米]).
    """
    import numpy as np
    from pipeline.scn_centerpoint import read_cone_labels

    load_points = load_points or (lambda it: np.fromfile(it[0], np.float32).reshape(-1, 4))
    load_boxes = load_boxes or (lambda it: read_cone_labels(it[1]))

    cur = items[idx]
    cur_pts = load_points(cur)
    cur_boxes = load_boxes(cur)
    acc = [cur_pts]
    res = []
    R_chain = np.eye(2)
    t_chain = np.zeros(2)
    for back in range(1, k + 1):
        j = idx - back
        if j < 0:
            break
        if items[j][2].get("track") != cur[2].get("track"):
            break
        prev_pts = load_points(items[j])
        prev_boxes = load_boxes(items[j])
        # 把"上一帧"对齐到"当前帧"：用当前帧与上一帧的锥桶匹配（链式叠加）
        R, t = estimate_align(prev_boxes[:, :2], cur_boxes[:, :2])
        if np.allclose(R, np.eye(2)) and np.allclose(t, 0):
            break
        R_chain = R @ R_chain
        t_chain = R @ t_chain + t
        moved = align_points(prev_pts, R_chain, t_chain)
        # 残差：对齐后锥桶到最近锥桶的距离
        d = np.linalg.norm(cur_boxes[:, None, :2] - moved[None, :, :2], axis=2).min(1)
        acc.append(moved)
        res.append(float(np.median(d)))
    pts = np.concatenate(acc, 0) if acc else cur_pts
    return pts, len(acc), res
