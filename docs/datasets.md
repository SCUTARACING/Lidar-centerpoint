# 数据集清单与用途

所有数据集都在仓库根目录 `/home/furina-de-fountain/Document/GitHub/FSDS/dataset_*`，
统一格式：`velodyne/*.bin`（float32 `x,y,z,intensity`）+ `label_2/*.txt`
（`class x y z dx dy dz yaw`）+ `ImageSets/{train,val}.txt`。

## 1. 仿真数据（FSDS + AT128P）

| 目录 | 帧数 | 框数 | 类别 | 生成方式 | 大小 |
|---|---|---|---|---|---|
| `dataset_fsds_at128` | 3 490 | 124 279 | 单类 `Cone` | `run_sim_collect.sh dataset_fsds_at128 1`（9 条真实赛道 41 个变体，强度与颜色无关） | 4.0 G |
| `dataset_fsds_at128_2cls_v2` | 3 490 | 123 437 | 蓝 61.9k / 黄 61.5k | `run_sim_collect.sh dataset_fsds_at128_2cls_v2 2`（早期"整体增益"颜色模型，**已被取代**） | 4.0 G |
| `dataset_fsds_at128_fsg` | 3 490 | 120 468 | 蓝 61.9k / 黄 58.6k | FSG/WEMAS 分区材质，条纹 **0.12–0.22 m**（`cone_material.py`） | 4.0 G |
| **`dataset_fsds_at128_tall`** | 3 490 | 122 781 | 蓝 61.9k / 黄 60.9k | 同上，条纹按真实赛道移到 **0.19–0.30 m**（`--band-z0 0.19 --band-z1 0.30`） | 4.0 G |
| `dataset_sim` | 57 | 1 317 | 单类 | 最早的 1 条赛道冒烟集 | 43 M |

仿真数据的坐标系、传感器参数见 `docs/at128.md`；赛道来源见 `docs/racetrack_maps.md`。

## 2. 真实数据

| 目录 | 帧数 | 框数 | 类别 | 说明 | 大小 |
|---|---|---|---|---|---|
| `dataset_kitti` | 630 | 11 817 | 蓝 6 146 / 黄 5 671 | 真实 2 类标注（颜色训练/评估用） | 586 M |
| `dataset_kitti_1cls` | 630 | 11 817 | 单类 `Cone` | 由 `build_expanded_dataset.py --vis-check --merge-classes` 生成，**≥3 点可见性**（v1 标签，训练用） | 586 M |
| `dataset_kitti_1cls_v2` | 630 | **15 961** | 单类 `Cone` | **≥1 点可见性**（v2 标签），远距离锥桶补标，`20–35 m` 标签 339 → 2 222 | 586 M |

> 真实数据来自 `~/Document/GitHub/yolo-ros2bag` 的实车 ROS bag，经
> `pipeline/build_expanded_dataset.py` 转成 KITTI 格式。**三种标签口径不可混比**
> （完整地图 GT / v2 标签 / v1 标签），评估时以 `sweep_score.py` 的"地图 GT"为准。

## 3. 最新模型用到的数据

| 模型 / run | 仿真 | 真实 | 轮数 | 备注 |
|---|---|---|---|---|
| **`scn_v2`**（单类交付，0.892） | `dataset_fsds_at128` | `dataset_kitti_1cls_v2` | 24 | SCN + v2 标签 |
| `scn_v1_dr` / `scn_v2_dr` | `dataset_fsds_at128` | `_1cls` / `_1cls_v2` | 24 | 域随机化对照 |
| `scn_color_fsg`（2 类，颜色 0.976） | `dataset_fsds_at128_fsg` | `dataset_kitti` | 24 | FSG 材质 |
| `scn_color_tall_b`（2 类，颜色 0.984） | `dataset_fsds_at128_tall` | `dataset_kitti` | 12+12 | 条纹对齐 |
| **`pillar_v2c`**（50 系最佳 v1，0.770） | `dataset_fsds_at128` | `dataset_kitti_1cls_v2` | 10（续训） | 从 `pillar_v2b` 续 |
| **`pillar_v3b`**（50 系最佳，0.857） | `dataset_fsds_at128_tall` | `dataset_kitti` | 20 | v3 双分支 |
| `pillar_v3b_color` | `dataset_fsds_at128_tall` | `dataset_kitti` | 8（只训颜色头） | 冻结 v3b |
| `pillar_v2c_color2` | `dataset_fsds_at128_tall` | `dataset_kitti` | 8（只训颜色头） | 冻结 v2c |
| `pillar_v2e` / `pillar_v2f` | `dataset_fsds_at128` | `dataset_kitti_1cls_v2` | 20 / 12 | v2 架构对照 |
| `pillar_color_tall`（模型内 2 类） | `dataset_fsds_at128_tall` | `dataset_kitti` | 24 | 已被独立颜色头取代 |

* **单类检测**用 `_v2` 标签的真实集（更全，远距离召回高）；
* **颜色**必须用 `dataset_kitti`（2 类标签）+ 带颜色的仿真集（`_tall` / `_fsg`）；
* `dataset_fsds_at128_2cls_v2` 只用于早期探针 `scn_color`，**新模型不再使用**。

## 4. 重新生成

```bash
# 仿真（单类 / 2 类）
bash pipeline/run_sim_collect.sh dataset_fsds_at128 1
bash pipeline/run_sim_collect.sh dataset_fsds_at128_tall 2 "--band-z0 0.19 --band-z1 0.30"

# 材质改造（已有单类数据 -> 2 类材质模型）
python3 pipeline/cone_material.py --src dataset_fsds_at128 --dst dataset_fsds_at128_tall \
    --band-z0 0.19 --band-z1 0.30

# 真实数据（KITTI 格式转换 + 单类化）
python3 pipeline/build_expanded_dataset.py --vis-check --merge-classes --out dataset_kitti_1cls
```

## 5. 训练时的数据划分

`pipeline/train_scn.py::build_items`：

* 仿真：按赛道名分，`VAL_TRACKS = {7,8,9}` 为验证集（**未见赛道**），其余 1–6 训练；
* 真实：按 `ImageSets/{train,val}.txt` 划分（约 500 / 130 帧）；
* 采样：`frame_weight` 对"最远锥桶 ≥25 m / ≥35 m"的帧加权，`--real-weight` 控制真实帧占比。
