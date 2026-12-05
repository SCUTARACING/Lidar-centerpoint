# GPU 使用与回退预案

本机两块 NVIDIA 卡，用途和能力完全不同：

| | RTX 2000 Ada | RTX 5060 Laptop |
|---|---|---|
| compute capability | **sm_89** | **sm_120**（Blackwell） |
| 显存 | 16 GB | 8 GB |
| 位置 | eGPU（OCuLink 热插拔槽，`0000:05:00.0`） | 内置（`0000:02:00.0`） |
| 主环境 `cp`（torch 2.4.1+cu121 / spconv-cu121） | ✅ 可用 | ❌ 无 sm_120 kernel |
| 备注 | 偶尔 GSP 全芯片复位，只能重启恢复 | 需要单独的兼容环境 |

## 1. 最常见故障：eGPU 掉卡，但**整个 CUDA 都会挂**

内核日志（`journalctl -k`）会看到：

```
NVRM: nvAssertFailedNoLog: ... (status == NV_ERR_GPU_IN_FULLCHIP_RESET) @ rs_client.c:844
NVRM: rpcRmApiFree_GSP: GspRmFree failed: ...
```

此时 `nvidia-smi` 还能列出 5060，但对 2000 Ada 报
`Unable to determine the device handle for GPU1 (0000:05:00.0): Unknown Error`，
并且 **`torch.cuda.device_count()` 变成 0** —— 因为驱动枚举失败，5060 也一起用不了。
`nvidia-smi --gpu-reset -i 1` 也无效（设备已经不在驱动里）。

处置：

```bash
sudo reboot          # 唯一可靠的非硬件手段；重启后 eGPU 重新枚举
```

（如果有 root 且只是 PCIe 链路抖动，也可以
`echo 1 | sudo tee /sys/bus/pci/devices/0000:05:00.0/remove` 后 `sudo sh -c 'echo 1 > /sys/bus/pci/rescan'`，
但驱动已处于 GSP 复位状态时通常仍需重启。）

## 2. 回退到 5060：需要单独环境

`cp` 环境的 spconv 只编译到 sm_90。**实测复核（2026-12-04）**：PyPI 的
`spconv-cu126` 轮子里 `core_cc*.so` 只有

```
ELF: sm_52 / sm_60 / sm_70 / sm_75 / sm_80 / sm_86 / sm_89 / sm_90
PTX: sm_90
```

**没有 sm_120 cubin，也没有可用于 JIT 的 ≥ compute_120 PTX**（PTX 的 major 版本必须匹配），
所以在 5060 上跑 SCN **必须从源码编译** `cumm` + `spconv`（目标 `TORCH_CUDA_ARCH_LIST=12.0`）：

```bash
bash pipeline/setup_sm120_env.sh                # torch 2.7.1+cu128 + 预编译 spconv-cu126（sm≤90 可用）
bash pipeline/setup_sm120_env.sh --from-source  # 额外尝试源码编译 sm_120（耗时长、未验证）
```

> 源码构建的前提是 nvcc 与 torch 的 CUDA 版本一致：本机 nvcc 是 **13.0**，
> 而 torch cu128 自带 12.8 运行时；两者混用在 `cumm` 的 CMake 阶段容易失败。
> 更稳的组合是 torch **cu130** + nvcc 13.0，但 `cumm 0.7.11` 对 torch ≥ 2.9 的支持未验证。
> 结论：**5060 跑 SCN 目前属于"可尝试、未验证"**；主力仍是重启恢复 2000 Ada。

装好后训练/评估都用这套解释器：

```bash
~/venvs/cp50/bin/python pipeline/train_scn.py ... --device cuda:0
```

> 8 GB 显存的取舍：`--batch 8` 的 SCN 训练约 4.5–6 GB，可以跑，但比 2000 Ada 慢；
> 建议 5060 上只做**评估/短训练**（例如颜色头 8 轮、2 类模型 12 轮）。

## 3. 代码里怎么选卡

所有脚本都用 `--device auto`（默认）调用 `pipeline/gpu.py::resolve_device`：

1. 先按 compute capability 排序（优先 sm<10）；
2. 对每块卡跑一个**最小 spconv 卷积探针**，kernel 起不来就跳过；
3. 都不可用时抛出带处置建议的错误，而不是一句 "no GPU"。

```bash
python3 -c "import sys;sys.path.insert(0,'.');from pipeline.gpu import resolve_device;print(resolve_device('auto'))"
```

## 4. 完全没 GPU 时还能做什么

| 任务 | CPU 可行？ | 脚本 |
|---|---|---|
| 数据集统计/标签审计 | ✅ | `analyze_datasets.py`、`audit_real_labels.py`、`analyze_cone_color.py`、`cone_material.py` |
| 强度 BEV 颜色头（训练 + GT 位置评估） | ✅ | `color_head_cpu.py` |
| 模型推理/检测评估 | ❌（spconv 仅 CUDA） | 需要 GPU（2000 Ada，或 5060 + 自编 sm_120 spconv） |
| torch-only 的小网络（颜色头等） | ✅（5060 也可，装 `~/venvs/cp50` 后 `--device cuda:0`） | `color_head_cpu.py`（CPU）/ 换解释器即 GPU |
| 报告图/对比图 | ✅ | `make_assets.py`、`make_model_report.py`、`make_color_head_assets.py` |
