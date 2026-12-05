# 数据与本地资源清单

GitHub 仓库**只跟踪**训练/评估代码、模型权重（每个 run 的 `best.pth`）、训练日志与指标、
文档与图。以下资源体积过大或属于仿真环境，**仅保留在本地**，不进入 git。

> 为什么压缩包也不进仓库：GitHub 单文件上限 100 MB、Release 资产上限 2 GB，
> 而 `dataset_fsds_at128_tall.zip` 有 3.4 GB，无法通过普通 git / Release 上传。

## 1. 数据集压缩包（本地保留）

| 文件 | 大小 | SHA256 | 解压后 | 内容 |
|---|---|---|---|---|
| `dataset_fsds_at128_tall.zip` | 3.4 GB | `12546a65cf2f3fe56a51edbdcf66ee877773fa8064cda316b3038701a9018c53` | 4 233 048 514 B / 10 475 文件 | **仿真最新版**：`dataset_fsds_at128_tall/`，3 490 帧、122 781 框（蓝 61.9k / 黄 60.9k），FSG 分区材质、条纹 0.19–0.30 m（`velodyne/*.bin` + `label_2/*.txt` + `ImageSets/` + `material_stats.json`） |
| `dataset_kitti.zip` | 243 MB | `a0b94a376335a291ddab10e56495a3593e08f1b29b1b4939b78cfd65f3980f3d` | 611 106 656 B / 1 267 文件 | **真实数据最新版**：`dataset_kitti/`，630 帧、11 817 框（蓝 6 146 / 黄 5 671），2 类标签，颜色训练/评估用 |

校验：

```bash
sha256sum dataset_fsds_at128_tall.zip dataset_kitti.zip
```

恢复：

```bash
unzip dataset_fsds_at128_tall.zip     # -> dataset_fsds_at128_tall/
unzip dataset_kitti.zip               # -> dataset_kitti/

# 单类检测用的派生标签（仓库不含，脚本可复现）
#   v1（≥3 点可见性）
python3 pipeline/build_expanded_dataset.py --vis-check --merge-classes --out dataset_kitti_1cls
#   v2（≥1 点可见性，交付模型 scn_v2 / pillar_v3b 使用）
python3 pipeline/build_expanded_dataset.py --vis-check --min-points 1 --merge-classes \
        --out dataset_kitti_1cls_v2
```

`cfs_vargarda8.zip`（278 MB，Vargarda8 原始 MCAP 导出，labels/points/unlabeled_pc）是
上述真实数据的**上游来源**，已解压为 `data/`，属于历史版本，不再单独保留压缩包。

## 2. 仅本地、不进入仓库的资源

| 路径 | 体积 | 说明 |
|---|---|---|
| `Formula-Student-Driverless-Simulator/` | 2.7 G | FSDS 仿真器源码（自带 .git），采数用 |
| `install/` | 1.1 G | FSDS v2.2.0 运行包、`settings_at128.json` 等传感器/地图配置 |
| `OpenPCDet/` | 11 M | 第三方检测框架（自带 .git），仅作参考 |
| `1_lidar-lidar_ros2_trt/` | 341 M | 部署侧 ROS 2 + TensorRT 仓库（权重契约来源），非训练代码 |
| `maps/` | 1 M | 41 个 FSDS 地图 CSV / 中心线（由 `pipeline/racetrack_maps.py` 生成） |
| `fsd_racetrack_dataset/` | 656 K | 上游赛道地图数据集（LGPLv3，自带 .git） |
| `data/` | 674 M | `cfs_vargarda8.zip` 解压后的原始真实数据 |
| `dataset_fsds_at128*/`、`dataset_kitti*/`、`dataset_sim/` | 各 4 G / 586 M | 未压缩数据集 |
| `sim_capture*/`、`sim_drive*/`、`sim_frames/`、`sim_probe/`、`sim_try/` | 共 ~100 M | 仿真采集/调试临时帧 |
| `.venv/`、`.tmp/` | 87 M | 本地 Python 环境与 pip 缓存 |
| `cfs_vargarda8.zip`、`pipeline.zip` | 278 M / 604 K | 原始数据包（历史版本）、代码快照 |

## 3. 权重与日志的纳管规则

* `runs/<run>/best.pth`：每个训练方案的最佳权重，**纳入仓库**（27 个，共 335 MB）；
* `runs/<run>/ep*.pth`、`best_ep*.pth`：逐轮中间权重，**仅本地**（共 3.0 GB）；
* `runs/<run>/*.json`（`eval*.json` / `result.json` / `deploy.json` / `sweep_score.json` /
  `select.json`）：训练与评估日志，纳入仓库；
* `runs/scn_color_fsg/best/`：TensorBoard 事件，训练日志，纳入仓库；
* `runs/weights_index.json`：全部 run 的权重索引（由 `pipeline/make_weight_registry.py` 生成）。
