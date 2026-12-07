# centerpoint_fsds — FSDS 训练 CenterPoint 的雷达部署子模块

> **本目录现在是 FSDS 仓库的一部分**（2026-12-07 从 `yolo-ros2bag/1_lidar/src/` 迁入）。
> 权重不再复制一份：桥接默认从 `FSDS/runs/<run>/best.pth` 读取，可用环境变量
> `FSDS_RUNS` 覆盖。可用模型：`pillar_v3b_profile`（检测 0.857 + 颜色 0.843）、
> `pillar_v3b`、`pillar_v2c`、`scn_v2`、`scn_color_fsg`、`pillar_v2c_color2`。
>
> 快速启动（需 ROS 2 Jazzy）::
>
>   colcon build --packages-select centerpoint_fsds
>   source install/setup.bash
>   ros2 launch centerpoint_fsds centerpoint_fsds.launch.py \
>       model:=pillar_v3b_profile \
>       pillar_python:=$HOME/venvs/cp50/bin/python \
>       pillar_device:=cuda:1 score_threshold:=0.20

本包把 `FSDS/` 工作区训练出的 CenterPoint-SCN 模型接回 `yolo-ros2bag/1_lidar`
在线链路。设计目标与相机侧的 `2_camera/p7p_slover` 对齐：**新开一个独立子模块，
不改原 `centerpoint_trt` / `lidar_visual` / `cone_tracker` 的一行代码**。

```
FSDS 训练产物 (.pth)
      │  centerpoint_worker.py（cp / SCN）或 pillar_worker.py（cp50 / 5060）
      ▼
centerpoint_bridge.py  ── /perception/lidar/cone_detections_fsds_raw
      │
cone_color_node.py     ── /perception/lidar/cone_detections_middle   ← 原 lidar_visual / cone_tracker 直接消费
                       └─ /perception/lidar/cone_detections          ← 原 3_fusion 直接消费
      │
lidar_bev_viz.py       ── /perception/lidar/bev/{markers,compressed,summary}
fusion_camera_projection.py ── /fusion_visual/camera_projection/cam{1,2}[/compressed]
fusion_bev_viz.py      ── /fusion_visual/{bev_markers,bev_fusion/compressed,summary}
```

## 1. 为什么不是直接改 `centerpoint_trt`

原部署包只有 `model/pcdet_neck_head_sim.plan`（TensorRT 引擎）与 C++ 后处理，训练
代码和权重都不在仓库里；FSDS 的产物是 PyTorch + spconv 的 `.pth`。本机当前也
没有 TensorRT Python 包/`trtexec`，不能在沙盒里重新导出 `.plan`。

因此新模块采用与相机 `p7p_slover` 相同的“桥 + worker”结构：

* **worker** 跑在 `~/anaconda3/envs/cp`（Python 3.10，torch 2.4.1+cu121，
  spconv-cu121 2.3.8）里，只负责模型加载和推理；
* **bridge** 跑在 ROS 2 Jazzy（Python 3.12）里，负责 `PointCloud2` 与
  `ConeDetections` 的转换、二进制管道、话题发布；
* 输出话题、消息类型、`header.frame_id`、QoS 全部沿用原链路，所以
  `lidar_visual`、`cone_tracker`、`3_fusion` **不需要改**。真正替换的只有调用的模型。

## 2. 模型

| 模型 | 权重 | 环境/设备 | 阈值 | 用途 |
|---|---|---|---|---|
| `pillar_v2f` | `models/pillar_v2f_best.pth` | `cp50` / **5060 (cuda:1)** | **0.25** | **默认**；纯 torch pillar V2，5060 可跑，真实 F1 0.658 |
| `pillar_v2c` | `models/pillar_v2c_best.pth` | `cp50` / **5060 (cuda:1)** | **0.35** | 0.4 m pillar，真实地图 F1 0.770，5060 可跑 |
| `color` | `models/scn_color_fsg_best.pth` | `cp` / 2000 Ada (cuda:0) | **0.40** | 颜色优先；颜色准确率 0.976（真实标签），检测 F1 0.858 |
| `single` | `models/scn_v2_best.pth` | `cp` / 2000 Ada (cuda:0) | **0.40** | SCN 检测优先（真实地图 F1 0.892，20–35 m 0.800） |

四个权重分别来自 `FSDS/runs/{scn_color_fsg,scn_v2,pillar_v2f,pillar_v2c}/best.pth`，
`models/*_deploy.json` 保留原始部署说明。pillar 模型是纯 PyTorch，不需要 spconv，
由 `pillar_worker.py` 在 `~/venvs/cp50`（torch 2.7.1+cu128）里跑 RTX 5060；
SCN 模型由 `centerpoint_worker.py` 在 `cp`（torch 2.4.1+cu121）里跑 2000 Ada。
面板下拉框可实时切换，桥会自动选择解释器/脚本/设备。**换模型必须同时换阈值**：v2 用 0.1 会掉到
0.679，0.40 才是 0.892；2 类模型也按 0.40 标定。

模型结构与 `FSDS/pipeline/scn_centerpoint.py` 完全一致（VoxelNet + SCN + BEV RPN +
CenterHead，4 维 xyzi、0.05 m 体素、ROI `x[-0.5,75.5] y[-20,20] z[-3,1]`、
无速度头），`scripts/fsds_centerpoint.py` 是它的部署副本，仅追加了
`load_checkpoint / infer_points / class_color` 三个函数。

## 3. 颜色感知

`0_fsd_common` 的 `Cone` 本来有 `color` 字段，但原 `centerpoint_trt` 永远发
`color = "u"`；`1_lidar` 里也没有可用的颜色分类节点（README 提到的
`coneside_classifier` 已不在仓库中）。`cone_color_node.py` 补上这一环：

* `color_mode=class`：信任 2 类模型输出（蓝 `b` / 黄 `y`）；
* `color_mode=intensity`：只用点云强度。FSG 锥桶是四段材质，蓝桶有白色反光条、
  黄桶有黑色反光条，框内 `p90(intensity) / median(intensity)` 在 FSDS 数据里
  蓝桶约 **2.0**、黄桶约 **1.1**（真实 AT128 同向），默认阈值 **1.5**；
  距离 >35 m 或点数 <3 时判为未知，避免远距离误判；
* `color_mode=auto`（默认）：模型已给出 `b/y` 就保留，否则用强度条纹补色。
  这样单类 v2 模型也能给出颜色，2 类模型则完全不改模型结果。

颜色节点发布到 **原有话题名**：

```
/perception/lidar/cone_detections_middle   （原 lidar_visual / cone_tracker 用）
/perception/lidar/cone_detections          （原 3_fusion 用）
```

> 如果同时启动原 `cone_tracker`（它自己会发 `/perception/lidar/cone_detections`），
> 把颜色节点的 `detections_out` 改成只保留 `middle`，避免和 tracker 重复发布。

## 4. 话题

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| sub | `/rslidar_points` | `sensor_msgs/PointCloud2` | 与原 `centerpoint_trt` 相同 |
| sub | `/lidar_fsds/select_model` | `std_msgs/String` | `color` / `single`，桥会重启 worker |
| sub | `/lidar_fsds/config` | `std_msgs/String` | JSON：`score_threshold`、`nms_radius` |
| sub | `/lidar_fsds/color_mode` | `std_msgs/String` | `auto` / `class` / `intensity` |
| pub | `/perception/lidar/cone_detections_fsds_raw` | `fsd_common_msgs/ConeDetections` | 模型原始输出 |
| pub | `/perception/lidar/cone_detections_middle` | 同上 | **兼容原链路** |
| pub | `/perception/lidar/cone_detections` | 同上 | **兼容原 3_fusion** |
| pub | `/lidar_fsds/summary` | `std_msgs/String` | 面板用 JSON：模型/阈值/检测数/颜色数/耗时 |
| pub | `/perception/lidar/bev/markers` | `visualization_msgs/MarkerArray` | 彩色锥桶 + 距离标签 + 距离环 |
| pub | `/perception/lidar/bev/compressed` | `sensor_msgs/CompressedImage` | 俯视 BEV 图 |
| pub | `/fusion_visual/camera_projection/cam{1,2}/compressed` | 同上 | 投影到相机平面 |
| pub | `/fusion_visual/bev_markers` | `MarkerArray` | 融合 BEV marker |
| pub | `/fusion_visual/bev_fusion/compressed` | 同上 | 融合 BEV 图 |
| pub | `/fusion_visual/summary` | `std_msgs/String` | 融合统计 JSON |

## 5. 编译与运行

```bash
cd yolo-ros2bag
source /opt/ros/jazzy/setup.bash
colcon build --packages-select centerpoint_fsds \
  --build-base build_centerpoint_fsds \
  --install-base install
source install/setup.bash

# 需要 GPU（spconv）；在 agent 沙盒里 CUDA 不可用，用 systemd-run 或直接开终端
ros2 launch centerpoint_fsds centerpoint_fsds.launch.py \
  model:=pillar_v2f pillar_device:=cuda:1 score_threshold:=0.25
```

与相机 P7P 一起跑（推荐，Foxglove 一个 WebSocket 看全部）：

```bash
cd yolo-ros2bag/tools/p7p_foxglove
./run_p7p_foxglove.sh --bag ../../rosbag2_2026_10_18-11_56_33 --offset 4
# 默认 --lidar（GPU 下）；--no-lidar 退回纯相机栈
```

`run_p7p_foxglove.sh` 的 GPU 路径会自动用 `systemd-run --user` 启动整条链路，
worker 因此能访问 `/dev/nvidia*`（agent 沙盒本身会拦截 NVML/CUDA）。

## 6. 与 Foxglove 的接线

* 扩展新增两个面板：`p7p.lidar-panel`、`p7p.fusion-panel`；
* 布局新增：
  * `tools/p7p_foxglove/layouts/lidar_layout.json`（“雷达 CenterPoint 可视化”）
  * `tools/p7p_foxglove/layouts/fusion_layout.json`（“雷达×相机融合可视化”）
  * `tools/p7p_foxglove/layouts/fsac_perception_layout.json`（顶层 Tab：
    **相机 P7P / 雷达 / 融合**，与现有相机 P7P 面板平行）
* 融合面板有两个视图：
  * **投影到相机平面**：`fusion_camera_projection.py` 用 `3_fusion/config/camera_config.yaml`
    的 `K[R|t]` 把 LiDAR 锥桶画到 cam1/cam2 图像上，并叠加 P7P 相机锥桶；
  * **投影到 BEV**：`fusion_bev_viz.py` 在 `rear_axle` 下做最近邻 + 颜色一致性关联，
    画 LiDAR 实心点、P7P 空心菱形、匹配连线与 XY 残差。

## 7. 融合关联与坐标

* LiDAR 与 P7P 都输出 `fsd_common_msgs/ConeDetections`；关联是贪心最近邻，
  门限 `match_distance_m=0.75`，颜色冲突时拒绝匹配（`b` vs `y`）；
* 默认目标帧 `rear_axle`，缺失 TF 时退回消息自带 frame 并打 warning；
* 相机投影使用 **P7P 的标定**（`2_camera/p7p_slover/config/p7p_depth.yaml`，
  右/cam1、左/cam2），这样相机平面融合视图和 P7P 面板是同一套 `K[R|t]`；
  `config/camera_config.yaml` 保存的就是这组值。`3_fusion/config/camera_config.yaml`
  的主点较旧（cy≈45 px），只作为 `config/camera_config_3fusion.yaml` 保留参考。
  换车/换相机时 P7P 与本模块两处都要更新。

## 8. 仿真地图颜色验证（FSDS 数据集）

当前实车包没有 FSG 规格的小黄锥桶，颜色不是这条包的硬指标；为了不让“颜色感知”
只停留在代码层面，用 **FSDS 仿真地图**（`FSDS/dataset_fsds_at128_fsg`）做了独立验证。
验证脚本在 `test/validate_color_sim.py`，用未参与训练的 `track7/8/9` 前 60 帧：

```bash
~/anaconda3/envs/cp/bin/python test/validate_color_sim.py \
  --dataset ../../../../FSDS/dataset_fsds_at128_fsg \
  --tracks track7,track8,track9 --frames 60 \
  --out /tmp/color_sim.json --png /tmp/color_sim.png
```

结果（2 类 `color` 模型，score 0.40，匹配 0.50 m）：

| 距离带 | 检测 F1 | 颜色准确率 | 强度条纹补色准确率 / 覆盖率 |
|---|---|---|---|
| 0–10 m | 1.000 | 1.000 | 0.502 / 1.00 |
| 10–20 m | 0.998 | 0.996 | 0.729 / 1.00 |
| 20–35 m | 0.990 | 0.979 | 0.725 / 0.64 |
| 35–50 m | 0.954 | 0.958 | — / 0（距离截断） |
| 50–75 m | 0.912 | 0.786 | — / 0（距离截断） |
| 全部 | **0.981** | **0.967** | 0.657 / 0.67 |

![仿真地图颜色验证](docs/color_sim_validation.png)

结论：

* 2 类模型的颜色是主路径，0.967 的总体颜色准确率与 FSDS 报告一致；
* 强度条纹补色只是单类模型的兜底，20–35 m 只有 0.725，不能替代 2 类模型；
* 当前实车包没有小黄锥，颜色可以先保持 `auto`（有模型颜色就用），不必为它
  调整阈值或重训；以后换 FSG 地图/新数据时再跑这个脚本复核。

## 9. 已知边界

* `color` 模型远距离召回低于 `single`（20–35 m 0.426 vs 0.800），需要远距离检测时
  切 `single`；当前实车包没有小黄锥，`single` 是更合适的检测工作点；
* 强度补色阈值来自 FSDS/真实数据的统计先验，不是逐车标定；换传感器/曝光策略后
  应重跑 `FSDS/pipeline/analyze_cone_color.py` 重新定 `stripe_ratio_threshold`；
* worker 需要 CUDA；CPU 下 spconv 会报 `cudaGetDeviceCount`，`run_p7p_foxglove.sh`
  在 `--cpu` 时会自动关闭 LiDAR 栈；
* 不改 `3_fusion` 的融合算法，只做可视化；若要在线融合输出，继续使用
  `3_fusion` 的 `/perception/fusion/cone_fusion`。
