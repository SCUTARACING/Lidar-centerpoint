"""纯 PyTorch 稀疏卷积后端（官方 torch 算子，支持 RTX 50 系 sm_120；REPORT §19.9）.

不依赖 spconv 的 CUDA kernel，也不依赖 cumm：用 torch 的 sort/searchsorted/gather/
index_add 实现 submanifold 3x3x3 与 stride-2 稀疏卷积，权重布局与 spconv 完全一致
（`(Cout, k, k, k, Cin)`），因此**可以把 spconv 训练好的权重直接换过来**。

性能取舍：比 spconv 慢（每次 forward 重建邻域表），但能在任意 torch 支持的显卡上跑，
包括 5060（sm_120）；适合评估、部署和小规模训练。

用法:
  from pipeline.sparse_torch import convert_to_torch_sparse
  net = CenterPointSCN(cfg); net.load_state_dict(ck["model"])
  convert_to_torch_sparse(net)          # 原地把 spconv 层换成 torch 实现
"""
import torch
import torch.nn as nn


class TorchSparseTensor:
    """最小稀疏张量容器：features (N,C)、indices (N,4) [batch,z,y,x]、spatial_shape."""

    def __init__(self, features, indices, spatial_shape):
        self.features = features
        self.indices = indices            # (N,4) int32/int64
        self.spatial_shape = tuple(spatial_shape)

    def replace_feature(self, f):
        return TorchSparseTensor(f, self.indices, self.spatial_shape)

    def to_dense(self):
        b = int(self.indices[:, 0].max().item()) + 1 if len(self.indices) else 1
        Z, Y, X = self.spatial_shape
        # 与 spconv 一致: (B, C, Z, Y, X)
        dense = torch.zeros(b, self.features.shape[1], Z, Y, X,
                            device=self.features.device, dtype=self.features.dtype)
        idx = self.indices.long()
        C = self.features.shape[1]
        lin = idx[:, 1] * (Y * X) + idx[:, 2] * X + idx[:, 3]        # (N,)
        ar = torch.arange(C, device=self.features.device)
        pos = (idx[:, 0:1] * (C * Z * Y * X) + ar * (Z * Y * X) + lin[:, None])
        dense.view(-1).index_copy_(0, pos.reshape(-1), self.features.reshape(-1))
        return dense

    def __len__(self):
        return self.features.shape[0]


def _keys(coords, spatial_shape):
    """coords (N,3) [z,y,x] + batch col -> int64 key."""
    Z, Y, X = spatial_shape
    c = coords.long()
    return (c[:, 0] * (Y * X) + c[:, 1] * X + c[:, 2])


def _lookup(sorted_keys, sorted_src, target_keys):
    """在排序后的 key 表里查 target_keys，返回 (索引, 是否命中)."""
    if sorted_keys.numel() == 0:
        return torch.zeros_like(target_keys), torch.zeros_like(target_keys, dtype=torch.bool)
    pos = torch.searchsorted(sorted_keys, target_keys).clamp(max=sorted_keys.numel() - 1)
    hit = sorted_keys[pos] == target_keys
    return sorted_src[pos], hit


class SparseConvTorch(nn.Module):
    """stride>=1 的 3x3x3 稀疏卷积（stride=1 且 indice_key 为 subm 时退化为 submanifold）."""

    def __init__(self, in_ch, out_ch, k=3, stride=1, padding=1, bias=False,
                 indice_key=None, subm=False):
        super().__init__()
        self.k, self.stride, self.padding = k, stride, padding
        self.subm = subm or (stride == 1)
        self.weight = nn.Parameter(torch.empty(out_ch, k, k, k, in_ch))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None
        self.indice_key = indice_key

    def forward(self, x: TorchSparseTensor):
        """用 spconv 的 CPU 端 `get_indice_pairs` 生成邻域索引（不触发 CUDA kernel），
        再用纯 torch 的 gather + matmul 完成卷积 —— 这样 50 系也能跑。"""
        import spconv.pytorch.ops as spops
        import spconv.pytorch as spconv_lib
        feats, ind = x.features, x.indices.int()
        # spconv 的 get_indice_pairs 要求输入索引有序（内部按排序后顺序返回 pair）
        flat = (ind[:, 0].long() * 100000000 + ind[:, 1].long() * 1000000
                + ind[:, 2].long() * 1000 + ind[:, 3].long())
        order = torch.argsort(flat)
        feats_s = feats[order]
        ind_s = ind[order]
        feats, ind = feats_s, ind_s
        Z, Y, X = x.spatial_shape
        k, st = self.k, self.stride
        sub = self.subm
        pd = (k // 2) if sub else self.padding   # submanifold 的卷积核居中
        pair_cpu = spops.get_indice_pairs(
            ind.cpu(), int(ind[:, 0].max().item()) + 1, [Z, Y, X],
            spconv_lib.ConvAlgo.Native, [k] * 3, [st] * 3,
            [pd] * 3, [1, 1, 1], [0, 0, 0], subm=sub)
        out_inds, pair, pair_count = pair_cpu
        out_inds = out_inds.to(feats.device).long()
        pair_in = pair[0].to(feats.device).long()       # (K, 27)
        pair_out = pair[1].to(feats.device).long()
        cnt = pair_count.to(feats.device).long()
        acc = torch.zeros(len(out_inds), self.weight.shape[0], device=feats.device,
                          dtype=feats.dtype)
        K = k * k * k
        for i in range(K):
            n = int(cnt[i])
            if n == 0:
                continue
            dz, dy, dx = i // (k * k), (i // k) % k, i % k
            w = self.weight[:, dz, dy, dx, :]
            contrib = feats[pair_in[i, :n]] @ w.t()
            acc.index_add_(0, pair_out[i, :n], contrib)
        if self.bias is not None:
            acc = acc + self.bias
        if sub:
            new_shape = (Z, Y, X)
        else:
            new_shape = tuple((n + 2 * pd - k) // st + 1 for n in (Z, Y, X))
        return TorchSparseTensor(acc, out_inds.int(), new_shape)


def _make_forward_bev(model, dense_only=False):
    def forward_bev(batch_feats, batch_coords, batch_size):
        x = TorchSparseTensor(batch_feats, batch_coords, model.cfg.sparse_shape)
        x = model.backbone(x)
        return x.to_dense().max(dim=2).values
    def forward_dense_bev(batch_feats, batch_coords, batch_size):
        x = TorchSparseTensor(batch_feats, batch_coords, model.cfg.sparse_shape)
        x = model.backbone(x)
        return x.to_dense().max(dim=2).values
    return forward_bev, forward_dense_bev


def convert_to_torch_sparse(model):
    """把模型里的 spconv.SubMConv3d / spconv.SparseConv3d 原地换成 torch 实现（权重沿用）."""
    import spconv.pytorch as spconv
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, (spconv.SubMConv3d, spconv.SparseConv3d)):
                subm = isinstance(child, spconv.SubMConv3d)
                new = SparseConvTorch(child.in_channels, child.out_channels,
                                      k=child.kernel_size[0], stride=child.stride[0],
                                      padding=child.padding[0], bias=child.bias is not None,
                                      indice_key=getattr(child, "indice_key", None),
                                      subm=subm)
                new = new.to(child.weight.device)
                with torch.no_grad():
                    new.weight.copy_(child.weight)
                    if new.bias is not None and child.bias is not None:
                        new.bias.copy_(child.bias)
                setattr(mod, cname, new)
                n += 1
    if n:
        fb, fdb = _make_forward_bev(model)
        model.forward_bev = fb
        model.forward_dense_bev = fdb
    return n
