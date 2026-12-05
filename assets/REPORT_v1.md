# FSDS 部署 + 雷达 CenterPoint 数据集扩充与训练可行性评估

> 评估对象：`1_lidar-lidar_ros2_trt`（雷达感知工程） · `cfs_vargarda8.zip`（示例数据集） · FSDS v2.2.0（仿真器）
> 评估日期：2026-12-01 · 全部结论都有可复现实验与日志支撑（见 `assets/`、`assets/logs/`）

---

## 0. 结论速览

| 问题 | 结论 | 关键证据 |
|---|---|---|
| FSDS 能否安装部署 | ✅ 能，已部署并成功加载赛道 | `install/` 内 v2.2.0 二进制启动、`LoadMap(/Game/customMap)` 成功 |
| FSDS 能否**在本机**产出数据 | ✅ 能（GPU 恢复后） | RTX 5060 上跑通，采集 57 帧带自动标注的仿真点云 |
| 示例数据集能否扩充 | ✅ 能，63 → **630 帧 / 11 817 框** | 标签是静态锥桶地图的刚体投影，拟合残差 **2.8e-14 m** |
| 扩充后的**多样性** | ⚠️ 低：仍是 **63 个独立视角**的短时邻域 | 567 个 sweep 相对关键帧位移中位 4.1 m、最大 21.9 m；赛道/光照/天气全不变 |
| 能否训练 CenterPoint | ✅ 能，已训出可用检测器 | RTX 2000 Ada 上 5.3 min / 20 epoch，val **F1 0.796**（<10 m 0.89） |

**一句话**：数据集可以扩充（已实际扩充 10 倍并验证几何正确）；GPU 恢复后 FSDS 跑通并采到 57 帧带自动标注的仿真点云；CenterPoint（pillar 版）已在 RTX 2000 Ada 上训完，验证集 **F1 0.796**，10 m 内 0.89。

> 2026-12-01 更新：GPU 恢复（沙箱外 `cuInit=0`，RTX 5060 8 GB + RTX 2000 Ada 16 GB），FSDS 与训练链路均已重跑，修订了此前因设备不可用得出的"无法产出/无法训练"结论。

---

## 1. 环境核查

### 1.1 最终状态（沙箱外，GPU 正常）

| 项目 | 实测结果 |
|---|---|
| OS | Ubuntu 24.04.4, kernel 7.0.0-44 |
| GPU | RTX 5060 Laptop **8 GB**（sm_120）+ RTX 2000 Ada **16 GB**（sm_89），驱动 580.178.04 |
| CUDA | 13.0（nvcc 可用）；另建 conda 环境装 torch 2.4.1+cu121 用于训练 |
| Vulkan | 4 个设备，FSDS 选用 `NVIDIA GeForce RTX 5060 Laptop GPU` |
| ROS | 仅 `jazzy`（conda 内）；FSDS 的 ROS2 bridge 面向 Foxy/Humble，本次未使用（采数走 RPC） |

```text
$ nvidia-smi
| 0  NVIDIA GeForce RTX 5060 ...   8151MiB |
| 1  NVIDIA RTX 2000 Ada Gene...  16380MiB |
$ python3 -c "...cuInit(0)"
0
$ grep "Device 0" fsds.log
LogVulkanRHI: Display: Device 0: NVIDIA GeForce RTX 5060 Laptop GPU
```

### 1.2 沙箱内的假象（重要，避免误判）

在 DSH 的 workspace-write 沙箱里执行同样的命令时，`nvidia-smi` 报 `Failed to initialize NVML`、`cuInit` 返回 **304**、Vulkan 只枚举到 llvmpipe。
**这是沙箱限制了设备访问造成的假象**，不是机器故障——同一台机器在沙箱外一切正常（见 1.1）。
后续所有 GPU 相关工作（FSDS 渲染、训练）都在沙箱外执行。

> 另注：`/dev/dri/*` 属 `root:video/render` 且当前用户不在组内，Intel 核显仍不可用；
> 但 NVIDIA 卡工作正常，不影响 FSDS 与训练。

---

## 2. FSDS 部署结果

**已完成**：
- 下载官方 `fsds-v2.2.0-linux.zip`（492 MB）→ 解压到 `install/`（`Engine/` + `FSOnline/` + `Blocks`）
- 雷达配置 `install/settings_lidar.json`：64 线 / 60 000 点 / 10 Hz / 垂直 FOV +5~-25° / 水平 360°
- 启动（注意 `-settings` 必须用空格分隔，写成 `-settings=...` 会报 `parse error`）：

```bash
cd install
./FSDS.sh -settings "$PWD/settings_lidar.json" \
          -CustomMapPath="$PWD/../maps/vargarda8_custom.csv" \
          -windowed -ResX=1280 -ResY=720 -vulkan
```

**运行验证**（GPU 恢复后，日志 `assets/logs/`）：

```text
LogVulkanRHI: Display: Device 0: NVIDIA GeForce RTX 5060 Laptop GPU
Took 2.44 seconds to LoadMap(/Game/customMap)
[custom_cones] Loading file: .../maps/vargarda8_custom.csv   ← 146 行锥桶被读取
getLidarData -> 48 778 点/帧；getRefereeState -> 146 个真值锥桶
```

> GPU 恢复前，同一套部署在 llvmpipe 软渲染下会在 `libvulkan_lvp.so` 里 SIGSEGV——
> 那条崩溃日志保留在 `assets/logs/fsds_custommap_crash.log`，仅作为"没有 GPU 就跑不起来"的对照。

**关于"德国赛赛场"**：FSDS 2.2.0 自带的地图只有
`CompetitionMap1/2/3`（FS-Online 2020 赛道）、`CompetitionMapTestday1-3`、`TrainingMap`、`Skidpad`、`Acceleration`、`customMap`。
**没有 FSG / Hockenheim 的赛道包**。但 FSDS 提供了更实用的入口——`-CustomMapPath=<csv>` 可以直接把任意锥桶布局生成到仿真世界里，格式为：

```csv
tag,x,y,direction,x_variance,y_variance,xy_covariance
blue,47.96,83.40,0.0,0.0,0.0,0.0
```

因此只要有 FSG 赛道的锥桶坐标表（或 `maps/` 里的赛道 CSV），就能让 FSDS 跑那条赛道，**不需要 Unreal Engine**。

（对比：GPU 恢复前同一套部署在 llvmpipe 下会崩在 `libvulkan_lvp.so`，见 `assets/logs/fsds_custommap_crash.log`。）

---

### 2.1 仿真数据采集结果（GPU 恢复后）

在 RTX 5060 上以 `-CustomMapPath` 加载由真实数据集导出的赛道（146 锥桶），
雷达改为 64 线 / 60 000 点 / 10 Hz（`install/settings_lidar.json`），用 RPC 驾驶车辆并采数：

| 项 | 结果 |
|---|---|
| 单帧点数 | 约 48 800（地面环 + 锥桶回波） |
| 可用帧 | 57 帧（两段行驶，每帧 12–47 个自动标注框） |
| 标签来源 | 裁判真值锥桶坐标（cm）+ 雷达位姿 → 车体系，**无需人工标注** |
| 标签质量 | 78.3% 的框有 ≥2 个锥体点（z>0.05），中位 3 点/框，12.1% 为 0 点 |

产物在 `dataset_sim/`，可视化见 `assets/sim_labels_overlay.png`。

**注意事项**（写进流程里）：
- 自定义地图加载器会把 CSV 的 y 取反，所以仿真世界是真实赛道的**镜像**（对训练等价于左右翻转增广）；
- FSDS 点云**没有 intensity**，采集脚本补了一列 0 占位；
- 车辆不会自动循迹：两段采集分别在跑出赛道后停止产生标签，要规模化采数需要写闭环控制器（或改用 `simSetVehiclePose`，但 FSDS 会覆盖该调用）。

## 3. 雷达代码解析（模型对数据的要求）

`1_lidar-lidar_ros2_trt` 是 ROS2 工程，感知主链路是 `centerpoint_trt`（NVIDIA MIT [CUDA-CenterPoint](https://github.com/tianweiy/CenterPoint) 的 TensorRT 移植）：

| 项 | 值（`src/centerpoint_trt/src/include/common.h`） |
|---|---|
| 类别 | **1 类**：`Cone` |
| 点云 ROI | x∈[-0.5, 75.5], y∈[-20, 20], z∈[-3, 1] |
| 体素 | 0.05 × 0.05 × 0.1，每体素 ≤5 点，≤150 000 体素 |
| 特征 | **4 维 x,y,z,intensity** |
| 输入/输出 | 订阅 `/rslidar_points` → 发布 `/perception/lidar/cone_detections_middle` |
| 后处理 | score 0.1，NMS IoU 0.2，最多 83 个目标 |
| 模型文件 | `model/pcdet_neck_head_sim.plan`（TensorRT，**只有推理引擎**） |

**关键发现**：
1. 仓库里**没有训练代码**——`pcdet.egg-info` 只是安装残留，`qat/` 是 INT8 量化，`.pth` 权重全无。要重训必须引入 OpenPCDet。
2. 自带的 `libspconv` 只支持 `sm_80/86/87`（A30/Orin），**不支持本机 sm_89 / sm_120**，所以连推理引擎都要重新编译。
3. 训练好的模型要落到 TRT，必须保持"单类 + ROI + 4 特征"这套契约，否则 `export_neck_head.py` → `build.trt.sh` 链路对不上。

---

## 4. 示例数据集解析（`cfs_vargarda8`）

| 项 | 数值 |
|---|---|
| 关键帧 | 63 帧（带标注） |
| 无标注 sweep | 567 帧（每个关键帧 9 帧；帧间隔中位 0.06 s，窗口中位 0.45 s、最大 1.55 s） |
| 位姿 | 每帧都有 `odom(x, y, yaw, vx, vy, yawrate)` |
| 每帧标签 | 固定 **144** 个（70 黄 + 74 蓝），格式 `x y z dx dy dz yaw class`，尺寸 0.23×0.23×0.33 |
| 点云 | ~65 000 点/帧，`float32 × 4`（x,y,z,intensity 0–255） |
| 关键帧间隔 | 中位 0.56 s |

### 4.1 决定性发现：标签不是"逐帧检测结果"，而是**整张赛道地图**

- 63 个标签文件全是 144 行、类别计数完全相同（70/74）；
- 任取两帧，144 个锥桶**逐行一一对应**，且**两两点距矩阵完全相等**（最大差 0.0）；
- 用 Procrustes 拟合任意两帧，残差为 **0.00 m**。

也就是说：`label` = 同一张静态锥桶地图在该帧车体系下的刚体变换。由此可以精确反推出位姿关系：

```text
l_s = R(yaw_s − yaw_0) · (l_0 − p_0) + p_s
```

用这条公式重建全部 63 个关键帧，最大残差 **2.84e-14 m**（机器精度）。→ **任意一帧只要给出 odom，就能生成精确标签**。

### 4.2 点云质量（这决定了能训什么）

对每个标注框统计框内点数：

| 距离 | 每锥桶点数（中位） | 说明 |
|---|---|---|
| 0–10 m | 35 | 可用 |
| 10–20 m | 5 | 偏稀 |
| 20–30 m | 3 | 基本不可用 |

标签在 ROI 内的距离分布：**40.4% < 10 m，56.7% 在 10–20 m，2.9% 在 20–40 m，> 40 m 为 0**。
→ 数据实际只覆盖 **~20 m**，而模型 ROI 开到了 75.5 m；远方目标既无点也无标签。

---

## 5. 数据集扩充：已实际完成并验证

脚本：`pipeline/build_expanded_dataset.py`（刚体传播 + ROI 过滤 + 可见性过滤）

```bash
python3 pipeline/build_expanded_dataset.py --vis-check                    # 2 类，dataset_kitti/
python3 pipeline/build_expanded_dataset.py --vis-check --merge-classes    # 1 类，dataset_kitti_1cls/（对齐部署模型）
```

| 产出 | 数值 |
|---|---|
| 帧数 | 63 → **630**（63 关键帧 + 567 sweep），10× |
| 框数 | **11 817**（蓝 6 146 / 黄 5 671；单类版同名合并） |
| 每帧框数 | 平均 18.76，最多 42，19 帧为空 |
| 过滤 | 超出 ROI 丢弃 63 870；可见性不足（框内 <3 点）丢弃 15 033 = **ROI 内 56.0% 的锥桶在点云里根本看不到** |
| 划分 | 按关键帧分组，train 500 / val 130（同视角不跨集） |
| 体素化校验 | ROI 内 52.8k 点/帧 → **10.3k 占用体素**（上限 150k），耗时 4.5 ms/帧 |

保留下来的标签与点云是一致的：抽样 875 个框，**只有 0.6% 的框内 0 点**，中位 7 点/框、13.4% 少于 3 点。

标签-点云对齐效果见 `assets/expanded_labels_overlay.png`（红框为传播出的标签）。

**这解决了"量"的问题，但没有解决"多样性"**：567 个 sweep 相对其关键帧的位移中位 4.1 m、最大 21.9 m，本质上仍是 63 个视角的短时邻域（赛道、光照、天气、车型全部不变）。对单类锥桶检测可以起到时序增强作用，但不能替代新场景。

**传播正确性校验**：抽样 875 个传播框，98.7% 的框内有 ≥2 个点；若只统计**锥体高度以上**的点（z>0.05，排除地面），仍有 **89.0%** 的框有 ≥2 点、中位 5 点/框。说明标签与点云在几何上一致，扩充没有引入错位。

---

## 6. 用 FSDS 合成数据扩充：可行，但有 3 个硬约束

**可行路径（已在本次搭好）**：
1. 把数据集里的真实锥桶地图导出成 FSDS 自定义地图 → `maps/vargarda8_custom.csv`（`pipeline/export_fsds_map.py`）；
   → 仿真赛道与真实数据**几何一致**，这是降低域差异最有效的一招。
2. `-CustomMapPath` 直接进图，跳过菜单。
3. 用 RPC 采集：`pipeline/fsds_capture.py`（已实现，含 `getLidarData` + `getRefereeState` 真值锥桶）。
4. 因为地图 CSV 是我们自己的，锥桶坐标就是**完美标签**，不需要人工标注。

**硬约束**：

| 约束 | 实测/依据 | 后果 |
|---|---|---|
| 无强度通道 | FSDS 文档：每点仅 `[x,y,z]`（`docs/lidar.md`）；本项目采集时补 0 占位 | 模型要 4 维 xyzi → 需合成强度（常数/按入射角），否则域差大 |
| 传感器模型不同 | AirSim 是射线投射，无真实反射/多回波/噪声；64 线 60k 点时锥桶中位仅 3 点/框 | 需 sim2real 增强，且分辨率要调高 |
| 无 FSG 赛道 | 自带地图无 Hockenheim | 需 FSG 锥桶坐标 CSV（或自己建图） |

（GPU 恢复后"本机无法渲染"这条已不再成立，删除。）

**判断**：FSDS 适合做**预训练 + 增广**（尤其"同赛道几何"），不适合单独用来训练量产模型。推荐策略：`sim 预训练 → 真实数据微调`，且真实数据仍是瓶颈。

---

## 7. CenterPoint 训练：已实际跑通并给出指标

| 层 | 状态 | 说明 |
|---|---|---|
| 数据 | ✅ | 630 帧 / 11.8k 框，KITTI 格式 |
| 硬件 | ✅ | RTX 2000 Ada（sm_89, 16 GB），torch 2.4.1+cu121 |
| 代码 | ⚠️ 部分 | 仓库仍无训练代码；OpenPCDet 的 spconv 依赖在当前驱动/torch 组合下崩溃（SIGFPE），改用**纯 PyTorch 的 pillar + CenterHead** 实现完成训练 |

### 7.1 训练配置

- 实现：`pipeline/centerpoint_pillar.py`（PointPillars 式 pillar 编码 + BEV 2D backbone + CenterHead：
  heatmap/offset/z/dim/rot 五头，CenterNet focal loss + L1，预测解码 + BEV NMS）；
- ROI 与部署模型一致：`x∈[-0.5,75.5], y∈[-20,20], z∈[-3,1]`，pillar 0.2 m，最多 16 点/pillar；
- 数据：`dataset_kitti_1cls`，train 500 / val 130（按关键帧分组，无视角泄漏）；
- 训练：20 epoch，batch 4，每轮随机 400 帧，Adam lr 1e-3，余弦退火，**5.3 分钟**跑完。

### 7.2 验证结果（130 帧未见视角，中心距离阈值 0.5 m）

| 指标 | 数值 |
|---|---|
| 总体 | **P = 0.700 / R = 0.921 / F1 = 0.796** |
| 中心定位误差（中位） | **0.217 m** |
| < 10 m | P 0.832 / R 0.955 / **F1 0.890** |
| 10–20 m | P 0.745 / R 0.907 / **F1 0.818** |
| > 20 m | P 0.169 / R 0.816 / **F1 0.280** |

预测可视化见 `assets/centerpoint_pred.png`（绿=真值，红=预测）。

**解读**：
1. 扩充后的数据集**确实能训出可用的锥桶检测器**，10 m 内 F1 0.89、20 m 内 0.82；
2. 20 m 外明显掉点（F1 0.28）——与第 4.2 节的统计一致：>20 m 的标签只占 2.9%，且每锥桶只有 3 个点；
3. 这是 **pillar 版本**（0.2 m），不是仓库里 VoxelNet+SCN（0.05 m 体素）那一版；后者需要能工作的 `spconv`（见 7.3）。

### 7.3 为什么没用 OpenPCDet

- `spconv-cu120 2.3.6` 在本机 CUDA 13 驱动 + torch 2.4.1 下，一执行稀疏卷积就 **SIGFPE 崩溃**（换 torch 2.10+cu13 同样崩）；
- OpenPCDet 0.6 的 `CenterHead` 依赖 spconv 做 3D 稀疏主干，因此改走纯 PyTorch 的 pillar 实现；
- 仓库里的 `pipeline/openpcdet/*.yaml` 仍然是按部署模型的 ROI/体素写好的，等 spconv 可用（例如换 CUDA 12.1 驱动栈或换 Orin/A30 机器）即可直接用来训 VoxelNet 版。

### 7.4 历史记录：CPU 弱基线

GPU 恢复前用 0.25 m BEV + 小 CNN 在 CPU 上跑过一版（`pipeline/cpu_baseline_train.py`），12 epoch 后 val F1 仅 0.04——
分辨率太粗、模型太弱，只能说明"能拟合训练集"，不能作为结论。现在的 GPU 结果（F1 0.796）才是有效的。

## 8. 结论与后续建议

**已达成**：
1. FSDS 部署 + 自定义赛道 + RPC 采数（57 帧带真值）；
2. 真实数据集扩充 63 → 630 帧（几何一致性 2.8e-14 m，标签-点云对齐 89%+）；
3. CenterPoint 训练跑通，val F1 0.796。

**建议的下一步**：
1. **补 20 m 外的数据**：F1 从 0.89（<10 m）掉到 0.28（>20 m），而部署 ROI 到 75.5 m。
   要么采集远距离标注，要么把推理 ROI 收缩到 25–30 m 并重新导出 TRT。
2. **换成 VoxelNet+SCN 版**：需要可用的 spconv（目前 cu120 在 CUDA 13 驱动下 SIGFPE）。
   可行的做法是换 CUDA 12.x 驱动栈的机器（或 Orin/A30），用 `pipeline/openpcdet/*.yaml` 直接训。
3. **仿真数据规模化**：当前 57 帧只够验证流程。要量产需要闭环控制器（现在的简易循迹跑几十帧就出赛道）。
4. **颜色分类**：当前部署模型是单类 `Cone`；若要用蓝/黄，用 `dataset_kitti`（2 类）重训，
   并同步改 `cone_tracker` 的颜色逻辑。

## 9. 交付物清单

```
FSDS/
├── REPORT.md                         # 本报告
├── install/                          # FSDS v2.2.0 部署（Blocks + FSOnline + settings_lidar.json）
├── maps/vargarda8_custom.csv         # 由真实数据集导出的 FSDS 自定义赛道（146 锥桶）
├── data/                             # 解压后的 cfs_vargarda8
├── dataset_kitti/                    # 扩充数据集（2 类，630 帧，KITTI 格式）
├── dataset_kitti_1cls/               # 扩充数据集（1 类，对齐部署模型）
├── dataset_sim/                      # FSDS 仿真采集（57 帧，带真值标签）
├── runs/centerpoint_pillar/          # 训练产物（best.pth / result.json / eval.json）
├── pipeline/
│   ├── build_expanded_dataset.py     # 刚体传播扩建数据集
│   ├── export_fsds_map.py            # 数据集 → FSDS 自定义地图
│   ├── fsds_capture.py               # FSDS RPC 采数（单帧/探测）
│   ├── fsds_collect_dataset.py       # FSDS 驾驶采数（带真值标签入库）
│   ├── mini_rpc.py                   # 轻量 msgpack-rpc 客户端
│   ├── check_voxelization.py         # 体素化容量校验
│   ├── centerpoint_pillar.py         # 训练/评估（pillar + CenterHead，纯 PyTorch）
│   ├── eval_centerpoint_pillar.py    # 验证集指标 + 可视化
│   ├── cpu_baseline_train.py         # 早期 CPU 弱基线（已被 GPU 结果取代）
│   └── openpcdet/                    # OpenPCDet 训练配置（dataset + model yaml）
└── assets/                           # 可视化与日志证据（含 centerpoint_pred.png）
```
