#!/usr/bin/env python3
# Deployment copy of FSDS/pipeline/scn_centerpoint.py.
# The network/target/decode definitions are kept byte-for-byte identical to the
# training code; only the deployment helpers at the end of the file were added.
"""CenterPoint (VoxelNet + SCN + CenterHead) 复刻 1_lidar-lidar_ros2_trt 的部署契约.

与仓库 `centerpoint_trt/src/include/common.h` / `postprocess_kernels.cu` 对齐的地方:
  * 点云 ROI: x[-0.5,75.5] y[-20,20] z[-3,1]
  * 体素 0.05 x 0.05 x 0.1, 每体素最多 5 点, 最多 150000 体素 (均值特征)
  * 输入 4 维 x,y,z,intensity; 单类 Cone
  * out_size_factor = 8  (0.4 m/BEV cell), 稀疏形状 [41, 800, 1520]
  * 只有 5 个输出头: reg(2) / height(1) / dim(3, log) / rot(2, sin+cos) / hm(1)
    **没有速度 head** (仓库把 vel 分支整体注释掉了)
  * 解码: x=(reg_x+ix)*out_size*0.05+pc_range, z=height, dim=exp, yaw=atan2
  * 后处理: score 0.1, BEV NMS IoU 0.2, 最多 83 个框

与仓库引擎的差异 (仓库只有 .plan, 没有训练代码/权重):
  * 3D 稀疏主干按 det3d `SpMiddleResNetFHD` 结构重建 (conv 16 -> 32/2 -> 64/2 -> 128/2 -> 128),
    在 stride 8 处沿 z 取 max 得到 BEV, 再接 CenterPoint 的 dense RPN + CenterHead;
    这是 CenterPoint 的标准做法, 保证 head 的输入分辨率/输出语义与 C++ 解码一致。
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import spconv.pytorch as spconv
except ImportError:  # pragma: no cover
    spconv = None


# ---------------------------------------------------------------- params
class CPConfig:
    voxel_size = (0.05, 0.05, 0.1)
    pc_range = (-0.5, -20.0, -3.0, 75.5, 20.0, 1.0)
    max_points_per_voxel = 5
    max_voxels = 150000
    out_size_factor = 8
    num_classes = 1
    feature_num = 4
    sparse_shape = (41, 800, 1520)      # z, y, x  (与仓库 sparse_shape 一致)
    score_threshold = 0.1
    nms_iou_threshold = 0.2
    nms_post_max_size = 83
    nms_pre_max_size = 1000

    @property
    def grid_size(self):
        x0, y0, z0, x1, y1, z1 = self.pc_range
        return (int((x1 - x0) / self.voxel_size[0]),
                int((y1 - y0) / self.voxel_size[1]),
                int((z1 - z0) / self.voxel_size[2]))


# ---------------------------------------------------------------- voxelize
def voxelize(points, cfg=CPConfig):
    """points (N,4) -> coords (M,3) int32 [z,y,x], feats (M,4) float32, 均值特征."""
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    p = points
    m = ((p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) &
         (p[:, 2] >= z0) & (p[:, 2] < z1))
    p = p[m]
    if len(p) == 0:
        return (np.zeros((0, 3), np.int32), np.zeros((0, 4), np.float32))
    vx, vy, vz = cfg.voxel_size
    gx = np.floor((p[:, 0] - x0) / vx).astype(np.int64)
    gy = np.floor((p[:, 1] - y0) / vy).astype(np.int64)
    gz = np.floor((p[:, 2] - z0) / vz).astype(np.int64)
    nx = cfg.sparse_shape[2]
    ny = cfg.sparse_shape[1]
    keys = (gz * ny + gy) * nx + gx
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    # 每个体素只保留前 max_points 个点 (与 CUDA kernel  accumulates 前 5 个点一致)
    uniq, first, counts = np.unique(ks, return_index=True, return_counts=True)
    rank = np.arange(len(ks), dtype=np.int64) - np.repeat(first, counts)
    keep = rank < cfg.max_points_per_voxel
    sel = order[keep]
    if len(sel) == 0:
        return (np.zeros((0, 3), np.int32), np.zeros((0, 4), np.float32))
    ukeys, inv = np.unique(keys[sel], return_inverse=True)
    if len(ukeys) > cfg.max_voxels:
        # 超出容量时按体素出现顺序截断 (仓库是直接丢弃多余的)
        ok = inv < cfg.max_voxels
        sel, inv, ukeys = sel[ok], inv[ok], ukeys[:cfg.max_voxels]
    feats = np.zeros((len(ukeys), cfg.feature_num), np.float32)
    np.add.at(feats, inv, p[sel][:, :cfg.feature_num])
    cnt = np.bincount(inv, minlength=len(ukeys)).astype(np.float32)
    feats /= np.maximum(cnt[:, None], 1.0)
    gz = (ukeys // (ny * nx)).astype(np.int32)
    gy = ((ukeys // nx) % ny).astype(np.int32)
    gx = (ukeys % nx).astype(np.int32)
    return np.stack([gz, gy, gx], 1), feats


# ---------------------------------------------------------------- network
def srelu(x):
    return x.replace_feature(F.relu(x.features))


class SConvBN(nn.Module):
    """spconv 卷积 + BN: BN 作用在 features 上 (SparseConvTensor 不能直接进 nn.BatchNorm)."""

    def __init__(self, conv, out_ch):
        super().__init__()
        self.conv = conv
        self.bn = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        x = self.conv(x)
        return x.replace_feature(self.bn(x.features))


class SparseResBlock(nn.Module):
    """稀疏残差块: stride>1 时用 SparseConv 下采样 (SCN 每个 stage 一次下采样)."""

    def __init__(self, inplanes, planes, stride=1, key=""):
        super().__init__()
        self.conv1 = SConvBN(
            spconv.SubMConv3d(inplanes, planes, 3, bias=False, indice_key=f"{key}a"), planes)
        if stride > 1:
            self.conv2 = SConvBN(
                spconv.SparseConv3d(planes, planes, 3, stride=stride, padding=1, bias=False), planes)
        else:
            self.conv2 = SConvBN(
                spconv.SubMConv3d(planes, planes, 3, bias=False, indice_key=f"{key}b"), planes)
        if stride > 1:
            self.down = SConvBN(
                spconv.SparseConv3d(inplanes, planes, 3, stride=stride, padding=1, bias=False), planes)
        elif inplanes != planes:
            self.down = SConvBN(
                spconv.SubMConv3d(inplanes, planes, 1, bias=False, indice_key=f"{key}c"), planes)
        else:
            self.down = None
    def forward(self, x):
        identity = self.down(x) if self.down is not None else x
        out = srelu(self.conv1(x))
        out = self.conv2(out)
        out = out.replace_feature(out.features + identity.features)
        return srelu(out)


class SCNBackbone(nn.Module):
    """det3d SpMiddleResNetFHD: 16 -> 32(s2) -> 64(s2) -> 128(s2) -> 128(s1)."""

    def __init__(self, in_channels=4):
        super().__init__()
        self.conv_input = SConvBN(
            spconv.SubMConv3d(in_channels, 16, 3, bias=False, indice_key="subm0"), 16)
        self.stage1 = SparseResBlock(16, 32, 2, "s1")
        self.stage2 = SparseResBlock(32, 64, 2, "s2")
        self.stage3 = SparseResBlock(64, 128, 2, "s3")
        self.stage4 = SparseResBlock(128, 128, 1, "s4")

    def forward(self, x):
        x = srelu(self.conv_input(x))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x


class BEVRPN(nn.Module):
    """SECOND/CenterPoint dense RPN: 3 个 stage, stride 1/2/4 后上采样回原分辨率."""

    def __init__(self, in_ch=128, out_ch=128):
        super().__init__()
        strides = (1, 2, 2)
        ups = (1, 2, 4)
        self.blocks = nn.ModuleList()
        self.deblocks = nn.ModuleList()
        ch = in_ch
        for i, (st, up) in enumerate(zip(strides, ups)):
            layers = [nn.Conv2d(ch, 128, 3, stride=st, padding=1, bias=False),
                      nn.BatchNorm2d(128), nn.ReLU(inplace=True)]
            for _ in range(4):
                layers += [nn.Conv2d(128, 128, 3, padding=1, bias=False),
                           nn.BatchNorm2d(128), nn.ReLU(inplace=True)]
            self.blocks.append(nn.Sequential(*layers))
            ch = 128
            self.deblocks.append(nn.Sequential(
                nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True)))
        self.out = nn.Sequential(
            nn.Conv2d(128 * 3, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = []
        for blk, de in zip(self.blocks, self.deblocks):
            x = blk(x)
            f = de(x)
            if f.shape[-2:] != (H, W):
                f = F.interpolate(f, size=(H, W), mode="nearest")
            feats.append(f)
        return self.out(torch.cat(feats, 1))


class CenterHead(nn.Module):
    def __init__(self, in_ch=128, hidden=64, num_classes=1):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=True),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.hm = nn.Conv2d(hidden, num_classes, 1)
        self.reg = nn.Conv2d(hidden, 2, 1)
        self.height = nn.Conv2d(hidden, 1, 1)
        self.dim = nn.Conv2d(hidden, 3, 1)
        self.rot = nn.Conv2d(hidden, 2, 1)

    def forward(self, x):
        x = self.shared(x)
        return {"hm": self.hm(x), "reg": self.reg(x), "height": self.height(x),
                "dim": self.dim(x), "rot": self.rot(x)}


class CenterPointSCN(nn.Module):
    def __init__(self, cfg=CPConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = SCNBackbone(4)
        self.rpn = BEVRPN(128, 128)
        self.head = CenterHead(128, 64, cfg.num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in (self.head.reg, self.head.height, self.head.dim, self.head.rot):
            nn.init.normal_(m.weight, 0, 0.001)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.hm.weight, 0, 0.01)
        nn.init.constant_(self.head.hm.bias, -2.19)

    def forward(self, batch_feats, batch_coords, batch_size):
        # batch_coords: (N, 4) [batch, z, y, x]
        x = spconv.SparseConvTensor(batch_feats, batch_coords,
                                    self.cfg.sparse_shape, batch_size)
        x = self.backbone(x)
        dense = x.dense()                     # [B, 128, Z', 100, 190]
        bev = dense.max(dim=2).values
        bev = self.rpn(bev)
        return self.head(bev)


CLS_NAMES = ("Cone_Blue", "Cone_Yellow")


def read_cone_labels(path, with_cls=False):
    """读取本项目的 KITTI 风格标签: `Cone -1 -1 -10 x y z 0 dx dy dz ...`.

    注意: 列顺序与标准 KITTI 不同 (loc 在前, dim 在后), 且锥桶无朝向 (yaw=0),
    与 cfs_vargarda8 / 仿真生成器保持一致。
    with_cls=True 时额外返回类别 id (0=Cone_Blue, 1=Cone_Yellow; 单类 `Cone` 记 0),
    用于 2 类颜色训练。
    """
    out, cls = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 11:
                continue
            x, y, z = float(p[4]), float(p[5]), float(p[6])
            dx, dy, dz = float(p[8]), float(p[9]), float(p[10])
            out.append([x, y, z, dx, dy, dz, 0.0])
            cls.append(1 if p[0] == "Cone_Yellow" else 0)
    boxes = np.asarray(out, np.float32).reshape(-1, 7)
    if with_cls:
        return boxes, np.asarray(cls, np.int64)
    return boxes


# ---------------------------------------------------------------- targets / loss
def gaussian_radius(det_size, min_overlap=0.7):
    h, w = det_size
    a1 = 1
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 - math.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))) / 2
    a2, b2, c2 = 4, -2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 - math.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))) / (2 * a2)
    return max(0.0, min(r1, r2))


def draw_gaussian(hm, cx, cy, radius):
    d = 2 * int(radius) + 1
    sigma = max(radius / 3.0, 0.5)
    x = np.arange(-int(radius), int(radius) + 1, dtype=np.float32)
    g = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (2 * sigma * sigma))
    H, W = hm.shape
    x0, y0 = int(cx) - int(radius), int(cy) - int(radius)
    x1, y1 = int(cx) + int(radius) + 1, int(cy) + int(radius) + 1
    gx0, gy0 = max(0, -x0), max(0, -y0)
    gx1, gy1 = g.shape[1] - max(0, x1 - W), g.shape[0] - max(0, y1 - H)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return
    hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1],
                                  g[gy0:gy1, gx0:gx1].reshape(y1 - y0, x1 - x0))


def build_targets(boxes, cfg=CPConfig, H=100, W=190, cls=None):
    """boxes: (N,7) x,y,z,dx,dy,dz,yaw; cls: (N,) 类别 id (默认全 0).

    返回 hm/inds/reg/height/dim/rot masks; 2 类时每个框只在自家通道上画高斯峰。
    """
    if cls is None:
        cls = np.zeros(len(boxes), np.int64)
    hm = np.zeros((cfg.num_classes, H, W), np.float32)
    inds = np.zeros((H, W), np.int64)
    reg = np.zeros((2, H, W), np.float32)
    height = np.zeros((1, H, W), np.float32)
    dim = np.zeros((3, H, W), np.float32)
    rot = np.zeros((2, H, W), np.float32)
    mask = np.zeros((H, W), np.float32)
    vx, vy = cfg.voxel_size[0] * cfg.out_size_factor, cfg.voxel_size[1] * cfg.out_size_factor
    for k, b in enumerate(boxes):
        x, y, z, dx, dy, dz, yaw = b
        cx = (x - cfg.pc_range[0]) / vx
        cy = (y - cfg.pc_range[1]) / vy
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < W and 0 <= iy < H):
            continue
        radius = max(gaussian_radius((dz / 0.4, dx / 0.4)), 2)
        draw_gaussian(hm[int(cls[k])], cx, cy, radius)
        mask[iy, ix] = 1
        inds[iy, ix] = 1
        reg[0, iy, ix] = cx - ix
        reg[1, iy, ix] = cy - iy
        height[0, iy, ix] = z
        dim[:, iy, ix] = np.log([dx, dy, dz])
        rot[0, iy, ix] = math.sin(yaw)
        rot[1, iy, ix] = math.cos(yaw)
    return {"hm": hm, "mask": mask, "reg": reg, "height": height, "dim": dim, "rot": rot}


def focal_loss(pred, gt):
    """CenterNet penalty-reduced focal loss (alpha=2, beta=4)."""
    pred = torch.clamp(pred.sigmoid(), 1e-4, 1 - 1e-4)
    pos = (gt == 1).float()
    neg = 1 - pos
    neg_weight = torch.pow(1 - gt, 4)
    pos_loss = -torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = -torch.log(1 - pred) * torch.pow(pred, 2) * neg_weight * neg
    npos = pos.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / npos


def compute_loss(out, tgt, weights=(1.0, 2.0, 1.0, 1.0, 1.0)):
    hm_loss = focal_loss(out["hm"], torch.from_numpy(tgt["hm"]).to(out["hm"].device).unsqueeze(0))
    mask = torch.from_numpy(tgt["mask"]).to(out["hm"].device).unsqueeze(0).unsqueeze(0)
    npos = mask.sum().clamp(min=1.0)
    reg = torch.from_numpy(tgt["reg"]).to(out["hm"].device).unsqueeze(0)
    height = torch.from_numpy(tgt["height"]).to(out["hm"].device).unsqueeze(0)
    dim = torch.from_numpy(tgt["dim"]).to(out["hm"].device).unsqueeze(0)
    rot = torch.from_numpy(tgt["rot"]).to(out["hm"].device).unsqueeze(0)
    reg_loss = (F.l1_loss(out["reg"] * mask, reg * mask, reduction="sum") / npos)
    h_loss = (F.l1_loss(out["height"] * mask, height * mask, reduction="sum") / npos)
    dim_loss = (F.l1_loss(out["dim"] * mask, dim * mask, reduction="sum") / npos)
    rot_loss = (F.l1_loss(out["rot"] * mask, rot * mask, reduction="sum") / npos)
    total = (weights[0] * hm_loss + weights[1] * reg_loss + weights[2] * h_loss +
             weights[3] * dim_loss + weights[4] * rot_loss)
    return total, {"hm": hm_loss.item(), "reg": reg_loss.item(), "h": h_loss.item(),
                   "dim": dim_loss.item(), "rot": rot_loss.item()}


# ---------------------------------------------------------------- decode / nms
def decode(out, cfg=CPConfig, topk=100):
    """-> list per batch of (N,9) [x,y,z,dx,dy,dz,yaw,label,score] 与仓库 DET_CHANNEL=9 一致."""
    hm = out["hm"].sigmoid()
    B, C, H, W = hm.shape
    hm_max = F.max_pool2d(hm, 3, stride=1, padding=1)
    hm = hm * (hm_max == hm).float()
    scores, inds = hm.view(B, C * H * W).topk(min(topk, C * H * W), dim=-1)
    vx = cfg.voxel_size[0] * cfg.out_size_factor
    vy = cfg.voxel_size[1] * cfg.out_size_factor
    res = []
    for b in range(B):
        sc = scores[b]
        keep = sc > cfg.score_threshold
        sc, idx = sc[keep], inds[b][keep]
        if len(sc) == 0:
            res.append(np.zeros((0, 9), np.float32))
            continue
        cls = (idx // (H * W)).long()          # 类别通道
        idx = idx % (H * W)                    # 通道内空间下标
        ix = (idx % W).float()
        iy = (idx // W).float()
        reg = out["reg"][b].view(2, -1)[:, idx]
        x = (reg[0] + ix) * vx + cfg.pc_range[0]
        y = (reg[1] + iy) * vy + cfg.pc_range[1]
        z = out["height"][b].view(-1)[idx]
        dim = torch.exp(out["dim"][b].view(3, -1)[:, idx])
        rot = out["rot"][b].view(2, -1)[:, idx]
        yaw = torch.atan2(rot[0], rot[1])
        outb = torch.stack([x, y, z, dim[0], dim[1], dim[2], yaw,
                            cls.float(), sc], 1).cpu().numpy()
        res.append(outb)
    return res


def distance_nms(boxes, radius=0.45):
    """锥桶间距 >1m, 用中心距抑制 (仓库用 BEV IoU 0.2, 对 0.23m 小目标等效)."""
    if len(boxes) == 0:
        return boxes
    order = boxes[:, 8].argsort()[::-1]
    keep = []
    pts = boxes[order, :2]
    for i in range(len(order)):
        if all(np.linalg.norm(pts[i] - pts[j]) > radius for j in keep):
            keep.append(i)
    return boxes[order][keep]


def postprocess(boxes, cfg=CPConfig):
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    m = ((boxes[:, 0] > x0) & (boxes[:, 0] < x1) & (boxes[:, 1] > y0) &
         (boxes[:, 1] < y1) & (boxes[:, 2] > z0) & (boxes[:, 2] < z1))
    boxes = boxes[m]
    if len(boxes) == 0:
        return boxes
    # 按类别分别做中心距抑制 (2 类时同位置的异类框才不会被互相压掉)
    labels = boxes[:, 7]
    uniq = np.unique(labels)
    if len(uniq) <= 1:
        boxes = distance_nms(boxes, radius=0.45)
        return boxes[:cfg.nms_post_max_size]
    keep = [distance_nms(boxes[labels == c], radius=0.45) for c in uniq]
    out = np.concatenate([k for k in keep if len(k)], 0)
    out = out[np.argsort(-out[:, 8])]
    return out[:cfg.nms_post_max_size]


# ---------------------------------------------------------------- deployment helpers
# The block below is the only part added for the ROS 2 deployment submodule.  It
# keeps the training/eval definitions above byte-for-byte identical to
# ``FSDS/pipeline/scn_centerpoint.py`` so a checkpoint trained there can be
# loaded without any conversion step.
CLASS_NAMES = ("Cone_Blue", "Cone_Yellow")
CLASS_COLORS = ("b", "y")
SINGLE_CLASS_NAME = "Cone"
COLOR_NAMES = {"b": "blue", "y": "yellow", "u": "unknown", "": "unknown"}


def build_config(checkpoint_cfg):
    """Build a CPConfig subclass from the checkpoint's serialized config."""
    attrs = {}
    for name, value in dict(checkpoint_cfg).items():
        if name == "grid_size":
            continue
        attrs[name] = tuple(value) if isinstance(value, (list, tuple)) else value
    return type("DeployedCPConfig", (CPConfig,), attrs)


def load_checkpoint(path, device="cuda:0"):
    """Load an FSDS checkpoint and return (model, cfg, metadata).

    ``path`` must be a checkpoint written by ``FSDS/pipeline/train_scn.py``:
    ``{"model": state_dict, "cfg": {...}, "epoch": int, "metrics": {...}}``.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = build_config(checkpoint.get("cfg", {}))
    model = CenterPointSCN(cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    metadata = {
        "path": os.path.abspath(path),
        "epoch": int(checkpoint.get("epoch", -1)),
        "num_classes": int(cfg.num_classes),
        "classes": (
            list(CLASS_NAMES[: cfg.num_classes])
            if int(cfg.num_classes) > 1
            else [SINGLE_CLASS_NAME]
        ),
        "colors": list(CLASS_COLORS[: cfg.num_classes]),
        "score_threshold": float(getattr(cfg, "score_threshold", 0.1)),
        "pc_range": list(cfg.pc_range),
        "voxel_size": list(cfg.voxel_size),
        "sparse_shape": list(cfg.sparse_shape),
    }
    return model, cfg, metadata


def class_color(label, num_classes=None):
    """Class id -> fsd_common_msgs color code ('b'/'y'/'u').

    A single-class checkpoint predicts the generic ``Cone`` class, not a colour,
    so it must stay ``u`` (the colour node may fill it from intensity).
    """
    if num_classes is not None and int(num_classes) <= 1:
        return "u"
    index = int(label)
    if 0 <= index < len(CLASS_COLORS):
        return CLASS_COLORS[index]
    return "u"


def _postprocess_radius(boxes, cfg, radius):
    """Same as postprocess() but with a configurable centre-distance NMS."""
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    mask = (
        (boxes[:, 0] > x0) & (boxes[:, 0] < x1)
        & (boxes[:, 1] > y0) & (boxes[:, 1] < y1)
        & (boxes[:, 2] > z0) & (boxes[:, 2] < z1)
    )
    boxes = boxes[mask]
    if len(boxes) == 0:
        return boxes
    labels = boxes[:, 7]
    uniq = np.unique(labels)
    if len(uniq) <= 1:
        return distance_nms(boxes, radius=radius)[: cfg.nms_post_max_size]
    keep = [distance_nms(boxes[labels == c], radius=radius) for c in uniq]
    out = np.concatenate([k for k in keep if len(k)], 0)
    out = out[np.argsort(-out[:, 8])]
    return out[: cfg.nms_post_max_size]


def infer_points(points, model, cfg, device="cuda:0", score_threshold=None,
                 topk=100, nms_radius=0.45):
    """Run one point cloud through the deployed model.

    ``points`` is an (N, 4) float32 ``x,y,z,intensity`` array in LiDAR frame.
    Returns ``(detections, stats)`` where each detection is a dict with
    ``x y z dx dy dz yaw label score color``.
    """
    import time as _time

    started = _time.perf_counter()
    coords, feats = voxelize(points, cfg)
    if len(coords) == 0:
        return [], {
            "voxels": 0,
            "points": int(len(points)),
            "infer_ms": 0.0,
        }
    batch_coords = np.concatenate(
        [np.zeros((len(coords), 1), np.int32), coords.astype(np.int32)], axis=1)
    with torch.no_grad():
        out = model(
            torch.from_numpy(feats.astype(np.float32)).to(device),
            torch.from_numpy(batch_coords).to(device),
            1,
        )
        threshold = (
            float(score_threshold)
            if score_threshold is not None
            else float(cfg.score_threshold)
        )
        boxes = decode(out, cfg, topk=topk)[0]
        boxes = boxes[boxes[:, 8] >= threshold] if len(boxes) else boxes
        boxes = _postprocess_radius(boxes, cfg, nms_radius) if len(boxes) else boxes
    detections = []
    for box in boxes:
        label = int(round(float(box[7])))
        detections.append(
            {
                "x": float(box[0]),
                "y": float(box[1]),
                "z": float(box[2]),
                "dx": float(box[3]),
                "dy": float(box[4]),
                "dz": float(box[5]),
                "yaw": float(box[6]),
                "label": label,
                "score": float(box[8]),
                "color": class_color(label, getattr(cfg, "num_classes", 99)),
            }
        )
    return detections, {
        "voxels": int(len(coords)),
        "points": int(len(points)),
        "infer_ms": (_time.perf_counter() - started) * 1000.0,
        "score_threshold": threshold,
        "nms_radius": nms_radius,
    }
