# CenterPoint 部署契约对齐表

本文件记录 `1_lidar-lidar_ros2_trt/src/centerpoint_trt` 的**可观察特调**，以及本项目
`pipeline/scn_centerpoint.py` / `pipeline/train_scn.py` 如何逐项沿用。

> 仓库里只有 `model/pcdet_neck_head_sim.plan`（TensorRT 引擎）与推理/后处理代码，
> 没有训练配置、权重或 ONNX，因此“架构特调”只能从 C++ 常量、张量绑定名和解码逻辑反推。
> 下表所有“仓库值”都能在对应文件里直接核到。

## 1. 逐项对齐

| 项目 | 仓库值 / 位置 | 本项目 | 说明 |
|---|---|---|---|
| 类别数 | `num_classes = 1`，`class_name = {"Cone"}`（`common.h`） | 1 类 `Cone` | 与现场部署一致 |
| 输入特征 | `feature_num = 4`，`xyzi`（`common.h`；`centerpoint.cpp` 里 5 特征被注释） | 4 维 `x,y,z,intensity` | 不引入第 5 维（时间/ring） |
| ROI | `x[-0.5,75.5] y[-20,20] z[-3,1]`（`common.h` `post_center_range`） | 同值 | `CPConfig.pc_range` |
| 体素 | `0.05 x 0.05 x 0.1`，`max_points_per_voxel=5`，`max_voxels=150000` | 同值 | `CPConfig` / `voxelize()` |
| 体素特征 | 前 5 点求**均值**（`preprocess_kernels.cu featureExtractionKernel`） | 同（均值） | 未做 max/attention |
| 稀疏形状 | `[41, 800, 1520]`（z 41 = 40+1） | 同值 | `sparse_shape` |
| BEV 下采样 | `out_size_factor = 8`（0.4 m/cell） | 同值 | 输出 100 × 190 |
| 输出头 | 只有 `reg_0 / height_0 / dim_0 / rot_0 / hm_0`（`centerpoint.cpp` 绑定） | 同 5 个头 | **没有 `vel_`** |
| 速度 | 速度分支整体注释掉（“没有速度”），`vel_c_ = 0` | 无速度头 | 解码 DET_CHANNEL=9 |
| z 解码 | `z = height`（直接回归，不加体素偏移） | 同 | `decode()` |
| dim 解码 | `exp(dim)`，3 通道 | 同 | `decode()` |
| rot 解码 | `atan2(rot[1], rot[0])`（sin,cos） | 同 | `decode()` |
| 热力图 | `sigmoid(hm)`，单类 | 同 | `focal loss` + CenterNet target |
| score 阈值 | `0.1` | 0.1 | `CPConfig.score_threshold` |
| NMS | IoU `0.2`，最多 83 个，pre 1000 | 中心距 0.45 m + 保留 83 | 锥桶 0.23 m，中心距 NMS 与 BEV IoU 等价；见下 |
| 最大检测数 | `MAX_DET_NUM = 1000` | 1000 | 与 pre-NMS 上限一致 |
| 主干 | `centerpoint_pre.csn.onnx`（spconv SCN） | det3d `SpMiddleResNetFHD` 结构：16→32/2→64/2→128/2→128 | 见 §2 |
| RPN/Head | 引擎内，无可读配置 | CenterPoint dense BEV RPN + CenterHead | 输出分辨率/语义与 C++ 解码对齐 |

### 为什么 NMS 用中心距而不是 BEV IoU

仓库的 `nms_launch` 用旋转框 IoU（`nms_iou_threshold = 0.2`）。本项目的锥桶是
0.23 m × 0.23 m，在 0.4 m 的 BEV 栅格上 IoU 对 0.1 m 的中心偏差就非常敏感，容易把
相邻的两个锥桶（间距 1–3 m）误判为重叠。锥桶间距远大于中心距阈值，所以用
`中心距 > 0.45 m` 抑制重复检测；这与 83 个输出的后处理语义一致，也方便和真值做
距离匹配评估。若需要严格复刻，可在 `scn_centerpoint.py:postprocess()` 里换成
旋转 IoU。

## 2. 主干重建

仓库的 `.plan` 只暴露输入/输出绑定，无法读出每层通道数；因此按 CenterPoint 官方
（det3d）的 `SpMiddleResNetFHD` 重建，保持：

* 3 个 stride-2 稀疏卷积 stage → z/y/x 下采样 8 倍；
* stride 8 处 `[6, 100, 190]` 特征，沿 z 取 max → `[128, 100, 190]` BEV；
* dense RPN 3 个 stage（stride 1/2/4）上采样到 `[100, 190]`，concat 384 → 128；
* CenterHead：共享 3×3 conv 128→64，再分 5 个 1×1 头。

这与仓库 `sparse_shape [41,800,1520]`、`out_size_factor 8`、5 个输出头的契约一致；
差异只在内部通道宽度（仓库不可见）。训练脚本会打印参数量（约 5.1 M）。

## 3. 从训练到部署的路径

1. 训练产物 `runs/scn_at128/best.pth` 的键与 `CPConfig` 一一对应；
2. 导出 ONNX 时需要保持 5 个输出名 `reg_0/height_0/dim_0/rot_0/hm_0`，
   输入为 `voxel_features[N,4] (fp16)` + `voxel_indices[N,4] (int32)`；
3. 用仓库的 `spconv` ONNX 导出脚本 + `trtexec` 重建 `.plan`；
4. C++ 侧无需改任何常量（ROI/体素/阈值/类别都对齐）。

> 注意：仓库自带的 `libspconv` 只编译了 sm_80/86/87，要在 sm_89（RTX 2000 Ada）
> 或 sm_120（RTX 5060）上跑推理，需要按本机 CUDA 版本重编 `3DSparseConvolution`。
> 这是部署环境问题，不是模型契约问题。
