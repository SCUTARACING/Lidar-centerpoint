#!/usr/bin/env python3
"""检查"这台机器能不能直接跑本项目的 CenterPoint-SCN 权重"。

做四件事：
  1. 打印 torch / CUDA / spconv 版本与驱动；
  2. 列出每块 GPU 的 compute capability；
  3. 对每块卡跑一个最小 spconv 卷积探针（kernel 是否真的可用）；
  4. 加载 checkpoint，逐层核对 state_dict 的 key 与 shape 是否和代码里的模型一致。

用法:
  python3 pipeline/check_env.py                       # 只看环境
  python3 pipeline/check_env.py --ckpt runs/scn_v2/best.pth
  python3 pipeline/check_env.py --ckpt runs/scn_color_tall_b/best.pth   # 2 类权重
退出码: 0 可用；1 有阻塞（会打印原因与建议）
"""
import argparse
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.scn_centerpoint import CPConfig, CenterPointSCN


def env_info():
    print("=" * 68)
    print("环境")
    print(f"  python      {sys.version.split()[0]}")
    print(f"  torch       {torch.__version__}  (built for CUDA {torch.version.cuda})")
    try:
        import spconv
        print(f"  spconv      {spconv.__version__}")
    except Exception as e:  # noqa: BLE001
        print(f"  spconv      ❌ 未安装或导入失败: {e}")
        return
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        print(f"  driver      {out.stdout.strip().splitlines()[0] if out.stdout.strip() else '?'}")
    except Exception:  # noqa: BLE001
        print("  driver      ?")


def device_info():
    print("-" * 68)
    print("GPU")
    n = torch.cuda.device_count()
    if n == 0:
        print("  ❌ torch 看不到任何 CUDA 设备")
        return False
    import spconv.pytorch as spconv
    any_ok = False
    for i in range(n):
        cap = torch.cuda.get_device_capability(i)
        name = torch.cuda.get_device_name(i)
        try:
            f = torch.rand(16, 4, device=f"cuda:{i}")
            ind = torch.tensor([[0, 5, 10, 10], [0, 5, 10, 11], [0, 6, 10, 10], [0, 6, 11, 11]],
                               dtype=torch.int32, device=f"cuda:{i}")
            conv = spconv.SparseConv3d(4, 8, 3, padding=1, indice_key=f"probe{i}").to(f"cuda:{i}")
            conv(spconv.SparseConvTensor(f, ind, [41, 800, 1520], 1))
            torch.cuda.synchronize(i)
            print(f"  cuda:{i}  {name:<38} sm_{cap[0]}{cap[1]}  ✅ spconv 可用")
            any_ok = True
        except Exception as e:  # noqa: BLE001
            msg = str(e).split("\n")[0][:90]
            print(f"  cuda:{i}  {name:<38} sm_{cap[0]}{cap[1]}  ❌ {msg}")
    return any_ok


def check_ckpt(path):
    print("-" * 68)
    print(f"权重  {path}")
    if not os.path.exists(path):
        print("  ❌ 文件不存在")
        return False
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or {}
    ncls = int(cfg.get("num_classes", 1))
    Cfg = CPConfig if ncls == 1 else type("CfgN", (CPConfig,), {"num_classes": ncls})
    sd = ck.get("model") or {}
    ref = CenterPointSCN(Cfg).state_dict()
    missing = [k for k in ref if k not in sd]
    extra = [k for k in sd if k not in ref]
    shape_bad = [k for k in ref if k in sd and tuple(sd[k].shape) != tuple(ref[k].shape)]
    print(f"  epoch={ck.get('epoch')}  num_classes={ncls}  参数 {sum(v.numel() for v in sd.values())/1e6:.2f} M")
    print(f"  权重张量 {len(sd)} 个；缺失 {len(missing)}，多余 {len(extra)}，shape 不符 {len(shape_bad)}")
    if missing[:3]:
        print(f"    缺失示例: {missing[:3]}")
    if shape_bad[:3]:
        print(f"    shape 不符示例: {shape_bad[:3]}")
    ok = not missing and not extra and not shape_bad
    print("  " + ("✅ 与当前代码完全匹配" if ok else "❌ 与当前代码不匹配（权重/代码版本不一致）"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()
    env_info()
    gpu_ok = device_info()
    ck_ok = check_ckpt(args.ckpt) if args.ckpt else True
    print("=" * 68)
    if gpu_ok and ck_ok:
        print("结论: 这台机器可以直接跑本项目权重。")
        sys.exit(0)
    print("结论: 不能直接跑，原因见上。处置：")
    if not gpu_ok:
        print("  * 显卡架构没有对应的 spconv kernel：")
        print("      - sm_75~90（T4/V100/A100/RTX30/40/Ada）: 装 spconv-cu11x 对应轮子即可")
        print("      - sm_100/120（B200/RTX 50xx）: PyPI 轮子不含该架构，需要源码编译")
        print("        （bash pipeline/setup_sm120_env.sh --from-source）")
        print("  * 或者换不带稀疏卷积的 pillar 变体（pipeline/centerpoint_pillar.py）")
    if not ck_ok:
        print("  * 权重与代码版本不一致：用训练时同一份 pipeline/ 代码，")
        print("    或按 WEIGHTS.md 里记录的 run 目录与 commit 重新导出。")
    sys.exit(1)


if __name__ == "__main__":
    main()
