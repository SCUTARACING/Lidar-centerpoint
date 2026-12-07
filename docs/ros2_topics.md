# 雷达（LiDAR）检出的 ROS 2 话题清单

依据仓库 `~/Document/GitHub/yolo-ros2bag/1_lidar/src/centerpoint_fsds` 的实际代码整理
（`centerpoint_bridge.py` / `cone_color_node.py` / `lidar_bev_viz.py` /
`fusion_camera_projection.py` / `fusion_bev_viz.py` 与
`launch/centerpoint_fsds.launch.py`）。**括号里是代码中的默认值/参数名。**

---

## 1. 数据流

```mermaid
flowchart LR
  A[/rslidar_points<br/>PointCloud2/] --> B[centerpoint_bridge<br/>（模型推理，含 pillar）]
  B -->|/perception/lidar/cone_detections_fsds_raw<br/>ConeDetections| C[cone_color_node]
  A --> C
  C -->|/perception/lidar/cone_detections_middle<br/>/perception/lidar/cone_detections| D[lidar_bev_viz]
  C --> D
  D -->|/perception/lidar/bev/markers<br/>MarkerArray| E[Foxglove / RViz 3D]
  D -->|/perception/lidar/bev/compressed<br/>CompressedImage| E
  B -->|/lidar_fsds/summary| D
  F[/perception/camera/mv_cam1,cam2/] --> G[fusion_camera_projection]
  C --> G
  G -->|/fusion_visual/camera_projection/cam1,cam2| H[Foxglove 图像]
```

---

## 2. 需要订阅的话题（输入）

| 话题 | 类型 | 谁订阅 | QoS / 备注 |
|---|---|---|---|
| **`/rslidar_points`** | `sensor_msgs/msg/PointCloud2` | `centerpoint_bridge`、`cone_color_node` | **BEST_EFFORT**、depth 5、VOLATILE；参数 `cloud_topic` |
| `/perception/lidar/cone_detections_fsds_raw` | `fsd_common_msgs/msg/ConeDetections` | `cone_color_node` | 桥接节点的**原始模型输出**（未判色）；参数 `detections_in` |
| `/perception/lidar/cone_detections_middle` | `fsd_common_msgs/msg/ConeDetections` | `lidar_bev_viz`、`fusion_camera_projection`、`analyze_fusion_bag.py` | 判色后的主输出；参数 `detections_topic` |
| `/perception/camera/mv_cam1/compressed`、`.../mv_cam2/compressed` | `sensor_msgs/msg/CompressedImage` | `fusion_camera_projection` | 相机投影用；`image_topic_cam1/2`（也可用 raw） |
| `/perception/camera/cone_detections_cam1`、`cam2` | `fsd_common_msgs/msg/ConeDetections` | `fusion_camera_projection` | 相机锥桶；`camera_detections_topic` |
| `/p7p/fused/cones`（回退 `/p7p/auto/cones`） | `fsd_common_msgs/msg/ConeDetections` | `fusion_camera_projection` | 融合锥桶；`camera_cones_topic` |
| `/lidar_fsds/select_model` | `std_msgs/msg/String` | `centerpoint_bridge` | 运行时切换模型（`single`/`color`/`pillar`…） |
| `/lidar_fsds/config` | `std_msgs/msg/String` | `centerpoint_bridge` | JSON 在线改阈值/NMS/topk |
| `/lidar_fsds/color_mode` | `std_msgs/msg/String` | `centerpoint_bridge`、`cone_color_node` | `auto` / `class` / `intensity` |
| `/lidar_fsds/summary` | `std_msgs/msg/String` | `lidar_bev_viz` | 桥接摘要（帧号/耗时/框数） |

---

## 3. 输出的话题（发布）

| 话题 | 类型 | 发布者 | 说明 |
|---|---|---|---|
| **`/perception/lidar/cone_detections_fsds_raw`** | `ConeDetections` | `centerpoint_bridge` | 模型原始输出（`detections_topic`，BEST_EFFORT）；**锥桶主数据** |
| `/lidar_fsds/summary` | `String` | `centerpoint_bridge` | JSON：`{"ok":…,"n":…,"ms":…}` |
| `/lidar_fsds/bridge/status` | `String` | `centerpoint_bridge` | 模型加载/切换状态（"pillar ready"…） |
| **`/perception/lidar/cone_detections_middle`** | `ConeDetections` | `cone_color_node` | **判色后的主输出**（下游融合/规划用这个） |
| `/perception/lidar/cone_detections` | `ConeDetections` | `cone_color_node` | 同上（第二路，兼容旧订阅者） |
| `/lidar_fsds/color_summary` | `String` | `cone_color_node` | 颜色判定统计 |
| **`/perception/lidar/bev/markers`** | `visualization_msgs/msg/MarkerArray` | `lidar_bev_viz` | Foxglove 3D 显示锥桶（柱体、带颜色） |
| `/perception/lidar/bev/compressed` | `sensor_msgs/msg/CompressedImage` | `lidar_bev_viz` | BEV 俯视渲染图（JPEG） |
| `/perception/lidar/bev/summary` | `String` | `lidar_bev_viz` | 可视化摘要 |
| `/fusion_visual/camera_projection/cam1`、`cam2` | `Image` / `CompressedImage` | `fusion_camera_projection` | 相机图上叠加锥桶投影 |
| `/fusion_visual/camera_projection/cam1/summary` 等 | `String` | `fusion_camera_projection` | 投影摘要 |

---

## 4. 消息结构

```
# fsd_common_msgs/msg/ConeDetections
std_msgs/Header header
fsd_common_msgs/Cone[] cone_detections

# fsd_common_msgs/msg/Cone
geometry_msgs/Point position          # x,y,z（米，后轴坐标系）
string color                          # "blue" / "yellow" / "unknown"
float64 pose_confidence
float64 color_confidence
```

注意：消息里**没有尺寸/朝向**（与部署契约的 9 通道不同）；框的 dx/dy/dz/yaw 在模型侧解码后
不进入该消息，只有中心点 + 颜色 + 置信度。

---

## 5. 推理进程（非 ROS 话题，但要知道）

`centerpoint_bridge` 不直接跑模型，而是**拉起一个子进程**用 stdin/stdout 二进制协议通信
（避免在 ROS 的 Python 3.12 里 import torch/spconv）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `model` | `pillar_v2f` | `single` / `color`（SCN+spconv，`cp` 环境）/ `pillar`（纯 torch，`cp50` 环境） |
| `model_path` | 空 | 权重 `.pth` 路径（**必填**） |
| `worker_python` | `~/anaconda3/envs/cp/bin/python` | SCN 走这个（torch 2.4.1+cu121） |
| `pillar_python` | `~/venvs/cp50/bin/python` | **pillar 走这个**（torch 2.7.1+cu128，支持 sm_120） |
| `pillar_device` | `cuda:1` | 50 系卡 |
| `score_threshold` | `0.25`（launch 可覆盖） | 换模型必须重标 |
| `nms_radius` / `topk` | `0.45` / `100` | 中心距 NMS、top-k |
| `roi_min` / `roi_max` | `[-0.5,-20,-3]` / `[75.5,20,1]` | 与 `CPConfig.pc_range` 一致 |
| **`--color-model`** | `models/cone_color_best.pth` | **锥桶级颜色分类器**（条纹/桶身强度比 + MLP）；<5 点输出 `u` |
| `--color-radius` / `--color-min-points` | `0.2` / `5` | 取点半径、最少点数 |

协议：`<u32 长度><u8 kind><payload>`，`kind 0` 点云（`<u32 n><u32 4><float32[n*4]>`），
`kind 1` 配置 JSON，`kind 2` ping；返回 `<u32 长度><utf8 json>`。

**全部模型已接入（2026-12-05）**：`pillar_worker.py` 支持

| `--arch` | 模型类 | 权重示例 |
|---|---|---|
| `pillar`（=v1） | `CenterPointPillar` | `pillar_v2c`、`pillar_v2c_color` |
| `pillar_v2` | `CenterPointPillarV2`（0.2 m） | `pillar_v2e/v2f` |
| **`pillar_v3`** | `CenterPointPillarV3`（双分支 + FPN） | `pillar_v3b`、`pillar_v3b_color` |

* `--arch auto` 时按 ckpt 的 `arch` 字段自动识别（老权重按权重形状猜）；
* 带颜色头的权重（`color_head.6.weight` 存在）会在框中心采样 `color_hm` → `color`
  给 `b`/`y`；不带颜色头的仍返回 `u`，由 `cone_color_node` 按强度补色；
* 权重形状不匹配的层会被**跳过**（例如旧颜色头 → 新独立强度头），并记录
  `color_head_loaded` 标识，避免加载失败。

桥接节点 `centerpoint_bridge.py` 的模型表新增：

| `model:=` | 权重 | 阈值 | 说明 |
|---|---|---|---|
| `pillar_v3b` | `models/pillar_v3b_best.pth` | 0.20 | 真实地图 F1 **0.857**（推荐） |
| `pillar_v3b_color` | `models/pillar_v3b_color_best.pth` | 0.25 | 检测 0.855 + 颜色 0.626 |
| `pillar_v2c_color` | `models/pillar_v2c_color_best.pth` | 0.35 | 检测 0.852 + 颜色 0.576 |
| `pillar_v2f` / `pillar_v2c` / `color` / `single` | 原有 | 0.25 / 0.35 / 0.40 / 0.40 | SCN 走 `cp` 环境 |

---

## 6. 用新权重跑起来（示例）

```bash
# 1) 用 v2c（已支持）：纯 torch，跑在 5060
ros2 launch centerpoint_fsds centerpoint_fsds.launch.py \
    model:=pillar \
    model_path:=$HOME/Document/GitHub/FSDS/runs/pillar_v2c/best.pth \
    pillar_python:=$HOME/venvs/cp50/bin/python \
    pillar_device:=cuda:1 \
    score_threshold:=0.35

# 2) 播放数据包（本仓库工具）
ros2 bag play ~/Document/GitHub/yolo-ros2bag/rosbag2_2026_10_18-14_23_24 --loop

# 3) Foxglove：打开工作区布局，3D 面板里添加 /perception/lidar/bev/markers
```

---

## 7. 与实验节点（`FSDS/pipeline/ros2_pillar_node.py`）的区别

| | 部署链路（`centerpoint_fsds`） | 实验节点（本仓库） |
|---|---|---|
| 是否发布 `ConeDetections` | ✅ 是（下游融合依赖） | ❌ 只发 MarkerArray |
| 颜色 | `cone_color_node` 按 intensity/class 规则判色 | 模型内 `color_hm`（V3/V2C 颜色版） |
| 用途 | 实车/回放的生产链路 | 快速看检测效果（Foxglove 3D） |
| 话题 | 见 §2/§3 | 订阅 `/rslidar_points`；发布 `/perception/lidar/bev/markers`（可直接复用布局） |
