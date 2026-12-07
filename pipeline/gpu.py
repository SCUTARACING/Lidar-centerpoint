#!/usr/bin/env python3
"""选择可用的训练 GPU，并在两块卡之间自动回退.

本机两块卡：
  * RTX 2000 Ada (sm_89, 16 GB) —— 主力；但是 **eGPU（OCuLink 热插拔槽）**，
    偶发 GSP 全芯片复位（`nvidia-smi` 报 `Unable to determine the device handle`），
    只能重启机器恢复；
  * RTX 5060 Laptop (sm_120, 8 GB) —— 内置卡；默认的 torch 2.4.1+cu121 / spconv-cu121
    **没有 sm_120 kernel**，需要单独的兼容环境（见 `docs/gpu_fallback.md`）。

所以这里不做"按编号挑卡"，而是：
  1. 按 compute capability 排序（优先 sm < 10 的卡）；
  2. 对每块卡跑一个**最小 spconv 卷积探针**，kernel 起不来就跳过；
  3. 都不可用时给出明确的处置办法，而不是一句 "no GPU"。
"""
import torch

_PROBE_CACHE = {}


def _probe(idx):
    """在 cuda:<idx> 上跑一次最小 SparseConv3d，验证 spconv kernel 真的可用."""
    if idx in _PROBE_CACHE:
        return _PROBE_CACHE[idx]
    try:
        import spconv.pytorch as spconv
        dev = f"cuda:{idx}"
        feats = torch.rand(16, 4, device=dev)
        inds = torch.tensor([[0, 5, 100, 100], [0, 5, 100, 101], [0, 5, 101, 100],
                             [0, 6, 100, 100], [0, 6, 101, 101], [0, 7, 102, 102],
                             [0, 8, 103, 103], [0, 9, 104, 104],
                             [0, 10, 105, 105], [0, 11, 106, 106],
                             [0, 12, 107, 107], [0, 13, 108, 108],
                             [0, 14, 109, 109], [0, 15, 110, 110],
                             [0, 16, 111, 111], [0, 17, 112, 112]],
                            dtype=torch.int32, device=dev)
        conv = spconv.SparseConv3d(4, 8, 3, padding=1, indice_key="probe").to(dev)
        out = conv(spconv.SparseConvTensor(feats, inds, [41, 800, 1520], 1))
        ok = out.features.shape[0] > 0
        torch.cuda.synchronize(idx)
    except Exception:  # noqa: BLE001
        ok = False
    _PROBE_CACHE[idx] = ok
    return ok


def resolve_device(spec="auto", verbose=True, require_spconv=True):
    """返回可用的 cuda 序号（并 set_device）.

    spec:
      "auto"     优先 sm<10，其次其它卡；都会先跑 spconv 探针
      "cuda:N"   指定卡；探针失败则报错并提示 fallback 环境
      "cpu"      返回 None（调用方自己处理 CPU 路径）
    require_spconv=False 时跳过 spconv 探针（pillar/纯 torch 模型在 sm_120 上也能用）
    """
    if spec == "cpu":
        return None
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA 不可用（可能是 eGPU 掉卡）。处置：\n"
            "  1) 重启机器恢复 RTX 2000 Ada；或\n"
            "  2) 用兼容 sm_120 的环境在 RTX 5060 上跑：见 docs/gpu_fallback.md；或\n"
            "  3) 只做颜色头/数据分析等 CPU 能跑的部分：pipeline/color_head_cpu.py")

    n = torch.cuda.device_count()
    caps = [torch.cuda.get_device_capability(i) for i in range(n)]
    if spec in (None, "", "auto"):
        order = sorted(range(n), key=lambda i: (caps[i][0] >= 10, i))
    else:
        order = [int(spec.split(":")[-1]) if ":" in spec else int(spec)]

    order = [i for i in order if 0 <= i < n] or list(range(n))
    tried = []
    for idx in order:
        tried.append((idx, caps[idx]))
        if (not require_spconv) or _probe(idx):
            if verbose:
                print(f"[device] cuda:{idx} = {torch.cuda.get_device_name(idx)} "
                      f"(sm_{caps[idx][0]}{caps[idx][1]})", flush=True)
            torch.cuda.set_device(idx)
            return idx
    detail = ", ".join(f"cuda:{i}(sm_{c[0]}{c[1]})" for i, c in tried)
    raise SystemExit(
        f"没有可用的 GPU kernel：{detail}\n"
        "  * RTX 2000 Ada (sm_89) 掉卡 → 重启机器；\n"
        "  * RTX 5060 (sm_120) 需要兼容环境（torch cu128 + 自编 spconv）：见 docs/gpu_fallback.md")
