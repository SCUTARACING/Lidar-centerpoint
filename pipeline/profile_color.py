"""沿高度分层的一维强度剖面颜色分类（REPORT §24）.

判据：锥桶反光条纹与桶身的反射率不同，沿高度的**归一化强度剖面**呈固定形状：
  蓝桶: 低-高-低（条纹在中间亮）
  黄桶: 高-低-高（条纹在中间暗）

实现：把锥桶点云按自身 z 范围均分 N 层，每层取平均强度并除以剖面最大值
（尺度无关），再加每层点数（缺失层可被网络识别），拼成 2N 维向量 → MLP → 2 类。
"""
import numpy as np
import torch
import torch.nn as nn


def cone_profile(pts, box, n=10, radius=0.25, z_min=0.0, z_max=0.55):
    """单锥桶的 (2N,) 剖面特征：前 N 维归一化平均强度，后 N 维 log 点数."""
    d = np.hypot(pts[:, 0] - box[0], pts[:, 1] - box[1])
    sel = (d < radius) & (pts[:, 2] > z_min) & (pts[:, 2] < z_max)
    if sel.sum() < 3:
        return None
    z = pts[sel, 2]
    it = np.clip(pts[sel, 3], 0, None)
    span = z_max - z_min
    lay = np.clip(((z - z_min) / span * n).astype(np.int64), 0, n - 1)
    sums = np.zeros(n)
    cnts = np.zeros(n)
    np.add.at(sums, lay, it)
    np.add.at(cnts, lay, 1.0)
    mean = sums / np.maximum(cnts, 1)
    peak = mean.max()
    norm = mean / (peak + 1e-3) if peak > 0 else mean
    return np.concatenate([norm, np.log1p(cnts) / 3.0]).astype(np.float32)


class ProfileColorNet(nn.Module):
    def __init__(self, n=10, hidden=64, nc=2):
        super().__init__()
        self.n = n
        self.net = nn.Sequential(
            nn.Linear(2 * n, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, nc))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def classify_cone(net, pts, box, device="cpu", n=10, radius=0.25):
    f = cone_profile(pts, box, n, radius)
    if f is None:
        return -1, 0.5
    logits = net(torch.from_numpy(f).unsqueeze(0).to(device))
    p = torch.softmax(logits, 1)[0]
    return int(torch.argmax(p)), float(p.max())


def cluster_cones(pts, res=0.10, z_min=0.06, z_max=0.7, min_pts=3,
                  max_height=0.9, max_footprint=0.45, conn=4):
    """**不依赖检测框**：直接从原始点云聚类出锥桶候选（连通域），返回中心列表."""
    m = (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
    p = pts[m]
    if len(p) < min_pts:
        return []
    ij = np.stack([np.floor(p[:, 0] / res).astype(np.int64),
                   np.floor(p[:, 1] / res).astype(np.int64)], 1)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    nc = len(keys)
    parent = np.arange(nc)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    index = {tuple(k): i for i, k in enumerate(keys)}
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)] if conn == 4 else \
           [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    for (cx, cy), i in index.items():
        for dx, dy in nbrs:
            j = index.get((cx + dx, cy + dy))
            if j is not None:
                union(i, j)
    roots = np.array([find(i) for i in range(nc)])
    comp_of_cell = roots
    comp = comp_of_cell[inv]                 # 每个点所属连通域
    out = []
    for rid in np.unique(comp):
        sel = comp == rid
        if sel.sum() < min_pts:
            continue
        q = p[sel]
        h = float(q[:, 2].max() - q[:, 2].min())
        ext_x = float(q[:, 0].max() - q[:, 0].min())
        ext_y = float(q[:, 1].max() - q[:, 1].min())
        if h > max_height or max(ext_x, ext_y) > max_footprint:
            continue
        out.append({"x": float(np.median(q[:, 0])), "y": float(np.median(q[:, 1])),
                    "n": int(sel.sum()), "h": h})
    return out


@torch.no_grad()
def classify_cloud(net, pts, device="cpu", n=10, radius=0.25, res=0.15,
                   min_pts=3, min_points_for_color=5):
    """**完全独立于检测**：点云 -> [(x, y, colour, conf, n)]."""
    res_list = []
    for c in cluster_cones(pts, res=res, min_pts=min_pts):
        box = (c["x"], c["y"], 0.0)
        f = cone_profile(pts, box, n, radius)
        if f is None or c["n"] < min_points_for_color:
            res_list.append((c["x"], c["y"], -1, 0.0, c["n"]))
            continue
        logits = net(torch.from_numpy(f).unsqueeze(0).to(device))
        p = torch.softmax(logits, 1)[0]
        res_list.append((c["x"], c["y"], int(torch.argmax(p)), float(p.max()), c["n"]))
    return res_list


class ProfileColorClassifier:
    """把网络 + 归一化参数打包，提供与检测**完全解耦**的接口."""

    def __init__(self, ckpt, device="cpu"):
        import torch as _t
        self.device = device
        self.n = int(ckpt.get("n_layers", 10))
        self.radius = float(ckpt.get("radius", 0.25))
        self.net = ProfileColorNet(self.n, 64, 2).to(device)
        self.net.load_state_dict(ckpt["profile_color"])
        self.net.eval()
        self.mu = _t.from_numpy(ckpt["mu"]).float().to(device)
        self.sd = _t.from_numpy(ckpt["sd"]).float().to(device)

    @torch.no_grad()
    def classify_box(self, pts, box):
        f = cone_profile(pts, box, self.n, self.radius)
        if f is None:
            return -1, 0.0
        logits = self.net((torch.from_numpy(f).unsqueeze(0).to(self.device) - self.mu) / self.sd)
        p = torch.softmax(logits, 1)[0]
        return int(torch.argmax(p)), float(p.max())

    @torch.no_grad()
    def classify_cloud(self, pts, res=0.10, min_pts=3, min_points_for_color=5):
        out = []
        for c in cluster_cones(pts, res=res, min_pts=min_pts):
            if c["n"] < min_points_for_color:
                out.append((c["x"], c["y"], -1, 0.0, c["n"]))
                continue
            lab, conf = self.classify_box(pts, (c["x"], c["y"], 0.0))
            out.append((c["x"], c["y"], lab, conf, c["n"]))
        return out


class ProfileColorHead(nn.Module):
    """作为**子模块**挂在检测模型里（同一 checkpoint），但运行路径完全独立：
    只读原始点云，不看检测特征/框。"""

    @classmethod
    def cold_start(cls, n=10, radius=0.25):
        """先建随机模块（供 load_state_dict 填充），再加载权重."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.n = int(n)
        obj.radius = float(radius)
        obj.net = ProfileColorNet(obj.n, 64, 2)
        obj.register_buffer("mu", torch.zeros(2 * obj.n))
        obj.register_buffer("sd", torch.ones(2 * obj.n))
        return obj

    def __init__(self, ckpt, device="cpu"):
        super().__init__()
        self.n = int(ckpt.get("n_layers", 10))
        self.radius = float(ckpt.get("radius", 0.25))
        self.net = ProfileColorNet(self.n, 64, 2)
        self.net.load_state_dict(ckpt["profile_color"])
        self.register_buffer("mu", torch.from_numpy(ckpt["mu"]).float())
        self.register_buffer("sd", torch.from_numpy(ckpt["sd"]).float())

    @torch.no_grad()
    def classify_box(self, pts, box):
        f = cone_profile(pts, box, self.n, self.radius)
        if f is None:
            return -1, 0.0
        x = (torch.from_numpy(f).unsqueeze(0).to(self.mu.device) - self.mu) / self.sd
        p = torch.softmax(self.net(x), 1)[0]
        return int(torch.argmax(p)), float(p.max())

    @torch.no_grad()
    def classify_cloud(self, pts, res=0.10, min_pts=3, min_points_for_color=5):
        out = []
        for c in cluster_cones(pts, res=res, min_pts=min_pts):
            if c["n"] < min_points_for_color:
                out.append((c["x"], c["y"], -1, 0.0, c["n"]))
                continue
            lab, conf = self.classify_box(pts, (c["x"], c["y"], 0.0))
            out.append((c["x"], c["y"], lab, conf, c["n"]))
        return out
