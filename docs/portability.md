# 换机器 / 换显卡能不能直接跑？

## 一句话

**权重本身是纯 `state_dict`，跟显卡无关；能不能跑取决于 spconv 有没有编译出这张卡的 kernel。**

本项目的检测网络是 `VoxelNet(SCN) + BEV-RPN + CenterHead`（`pipeline/scn_centerpoint.py`），
其中 SCN 主干用 **spconv** 实现稀疏 3D 卷积。spconv 的 CUDA kernel 是按 compute capability
**静态编译**进 wheel 的，所以换卡时要看目标卡的架构在不在编译列表里。

## 兼容性矩阵（实测）

| 目标 GPU | compute capability | 能否直接用当前环境 `cp`（torch 2.4.1+cu121 / spconv-cu121 2.3.8） | 做法 |
|---|---|---|---|
| Tesla T4 / RTX 20 系 | sm_75 | ✅ | 装同一套环境即可 |
| A100 / A30 | sm_80 | ✅ | 同上 |
| RTX 30 系 / A10 / A40 | sm_86 | ✅ | 同上 |
| **RTX 40 系 / RTX 2000 Ada（本机）** | sm_89 | ✅（已实测） | 同上 |
| H100 / H800 | sm_90 | ✅ | 同上 |
| **RTX 50 系 / B200** | sm_120 / sm_100 | ❌ `no kernel image is available` | 见下方「方案 B」；已实现 pillar 主干（`pipeline/pillar_centerpoint.py`）可在 50 系跑 |
| 无 GPU（纯 CPU） | — | ❌ spconv 的 SCN 需要 CUDA | 见「方案 C」 |

> 本机实测（`python3 pipeline/check_env.py --ckpt runs/scn_v2/best.pth`）：
> ```
> cuda:0  RTX 2000 Ada Generation   sm_89   ✅ spconv 可用
> cuda:1  RTX 5060 Laptop GPU       sm_120  ❌ no kernel image is available
> 权重 epoch=22 num_classes=1 4.84 M 参数，203 个张量，缺失 0 / 多余 0 / shape 不符 0
> ✅ 与当前代码完全匹配
> ```

## 方案 A：同架构或更老的卡（最常见）

```bash
# 1) 复制仓库（含 pipeline/ 与 runs/）
# 2) 建环境：与训练时同版本最稳
conda create -n cp python=3.10 -y
conda activate cp
pip install torch==2.4.1 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install spconv-cu121==2.3.8 numpy msgpack pyyaml matplotlib
# 3) 自检 + 直接评估
python pipeline/check_env.py --ckpt runs/scn_v2/best.pth
python pipeline/eval_color.py --ckpt runs/scn_color_fsg/best.pth \
    --sim-root dataset_fsds_at128_fsg --real-root dataset_kitti
```

注意：
* **driver 版本**要 ≥ 该 CUDA 运行时要求（cu121 需要 ≥ 525，且允许 minor version 兼容）；
* 2 类权重（`cfg.num_classes=2`）要用支持 2 类的代码（本仓库已支持，脚本会从 ckpt 读 `num_classes`）；
* 换卡后 **score 阈值要重标**（§11.2/§14.3），不同 batch/精度会轻微改变分数分布。

## 方案 B：Blackwell（sm_120 / sm_100）

PyPI 上的 `spconv-cu118/cu126` 都**不含** sm_120（可 `cuobjdump --list-elf` 验证，只到 sm_90），
所以要么自己编，要么换实现：

```bash
# B1. 源码编译 spconv（需要 nvcc 与 torch 的 CUDA 版本对齐）
bash pipeline/setup_sm120_env.sh --from-source   # torch cu128 + TORCH_CUDA_ARCH_LIST=12.0
python pipeline/check_env.py --ckpt runs/scn_v2/best.pth   # 用新环境跑，确认 ✅

# B2. 换不带稀疏卷积的变体（无需编译，但要重训）
python pipeline/train_scn.py ...   # 若改用 pillar：pipeline/centerpoint_pillar.py
```

> **2026-12-04 实测（最终：50 系工具链止步于 cumm 的 nvrtc JIT）**
>
> 修到能 `import spconv.pytorch` 之后，剩下的全部问题都集中到 **cumm 的运行时 JIT**：
> * `SparseConv3d`（非 submanifold）无论 `algo=Native` 还是 `MaskImplicitGemm`，
>   最终都要调 cumm 的 gemm kernel → 运行时用 nvrtc 现场编译；
> * cumm 的 nvrtc include 列表在**编译期**烘焙进 `core_cc`，运行时没有配置入口，
>   所以 `cuda/std/cassert` 找不到、`__builtin_huge_valf` 未定义等问题只能改源码重编；
> * 改完 nvrtc 垫片后又会撞上 `nvrtc: invalid value for --gpu-architecture`
>   （wheel 自带的 nvrtc 12.6 不认识 sm_120；换成源码编的 cumm 又回到 include 问题）。
>
> 结论：**50 系要跑本项目，必须由上游把 cumm 的 nvrtc 垫片/kernel 生成与 CUDA 12.8 + sm_120
> 适配好并重新发版**，或者用不带稀疏卷积的模型（pillar）。本机已经把能验证的都验证了：
> CUDA 12.8 工具链、sm_120 cubin 产出、模块可 import；再往下是上游级别的持续维护工作。
>
> **建议**：50 系支持到此为止，主力用 sm_89（2000 Ada）；如确需 50 系，走 pillar 变体。

## 方案 C：没有 GPU

spconv 的 SCN **不能在 CPU 上跑**（实测会直接尝试初始化 CUDA）。可选：
* 用纯 torch 的 pillar 变体（`pipeline/centerpoint_pillar.py`，无需 spconv）；
* 或只跑不依赖检测器的部分（数据统计、标签审计、强度 BEV 颜色头：`color_head_cpu.py`）。

## 方案 D：部署到 TensorRT / 车端

仓库 `1_lidar-lidar_ros2_trt` 用的是 `.plan` 引擎（单类契约）。本项目权重是 PyTorch：
* 导出 ONNX（spconv 支持 `to_onnx`，或把 SCN 换成 pillar 后再导）；
* 或按 `docs/centerpoint_contract.md` 把权重转成 TensorRT engine（需要 TRT 版本与目标卡匹配）。

## 换机器时的检查清单

1. `python3 pipeline/check_env.py --ckpt <权重>` → 四行：torch / spconv / 每张卡探针 / 权重匹配；
2. 显存：训练 batch 8 约 4.5–6 GB；8 GB 卡（如 5060）建议 batch ≤ 6 或只做评估；
3. 数据路径：`dataset_fsds_at128*`、`dataset_kitti*` 目录结构不变即可；
4. 阈值：按 `WEIGHTS.md` 里该权重记录的阈值（v2 → 0.40，2 类 → 0.35/0.50）。
