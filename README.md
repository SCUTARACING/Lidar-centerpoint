# FSDS 多赛道仿真 · AT128 数据集 · CenterPoint-SCN

本工作区把 **FSDS（Formula Student Driverless Simulator）** 扩展成一条可复现的数据生产线：

* **赛道**：把 [fsd_racetrack_dataset](https://github.com/iv461/fsd_racetrack_dataset) 的
  9 条真实赛道（StarkStrom Augsburg，LGPLv3）转成 41 个 FSDS 自定义地图变体；
* **传感器**：按实车 **Hesai AT128P**（128 线、120°×25.4°、10 Hz、0.1° 水平）配置仿真雷达；
* **数据**：26 个地图、3 490 帧、124 279 个锥桶框，其中 **27 562 个框在 35 m 外**
  （真实数据 35 m 外为 0 框）；
* **模型**：按部署仓库 `1_lidar-lidar_ros2_trt` 的 CenterPoint 契约复刻训练
  （单类、4 维 xyzi、0.05 m 体素、out_size_factor 8、**无速度头**）；
* **结果（基线）**：在**未参与训练**的仿真赛道上，35–50 m F1 = **0.967**、50–75 m = **0.891**；
  真实数据用完整地图复评，20–35 m F1 = **0.716**、有效距离 **35 m**
  （旧标签漏标了 20–35 m 的 339 个真实锥桶）。
* **锥桶颜色（REPORT §12/§13）**：原仿真没有材质差异、训练是单类。已按 FSG/WEMAS 小锥
  分区规范重做回波：底座/下段桶身/条纹/上段桶身四段反射率（蓝桶白条 0.85、黄桶黑条 0.10），
  `1/R^1.2` 衰减 + 条纹 SNR 截断 —— 仿真里蓝桶呈现**强度峰**、黄桶呈现**强度谷**，
  白条 30–45 m 仍可见（80%）、黑条 15 m 外丢失（0%）。
  24 轮 2 类训练结果：真实**颜色准确率 0.976**（随机 0.52），检测 F1 0.858；
  代价是远距离召回下降（20–35 m 0.426 vs 单类 0.800）。
* **结果（迭代，REPORT §11）**：用 ≥1 点可见性的 v2 标签重训 + 把 score 从 0.1 重标定到 **0.40**，
  真实地图 F1 **0.809 → 0.892**、20–35 m **0.716 → 0.800**，仿真未见赛道 0.987；
  域随机化把仿真 50–75 m 提到 **0.928**。**换模型必须重标定阈值**，否则会误判为退化。
  v2 与 DR 叠加没有协同（真实 0.877、仿真 50–75 m 0.817），交付仍用 v2 单独。

完整结论、指标和局限见 **[REPORT.md](REPORT.md)**；所有版本的指标口径与横向对比见
**§14**（图：`assets/model_compare.png`）。

> **仓库范围**：本 GitHub 仓库只包含训练/评估代码、每个 run 的 `best.pth`、训练日志与指标、
> 文档与图。仿真软件（FSDS、`install/`）、地图（`maps/`、`fsd_racetrack_dataset/`）、
> 未压缩数据集与数据集压缩包**仅保留在本地**，路径、校验和与恢复方式见 [DATA.md](DATA.md)。
> 下表列出这些目录是为了说明工作区全貌，克隆仓库后它们并不存在。

## 目录

| 路径 | 内容 |
|---|---|
| `REPORT.md` | 总报告（结论 / 指标 / 复现 / 待办） |
| `WEIGHTS.md` | **权重清单**：每次训练的方案/环境/超参/指标/权重位置（自动生成） |
| `docs/racetrack_maps.md` | 赛道地图转换、变体、坐标约定 |
| `deploy/centerpoint_fsds/` | **ROS 2 部署包**：桥接节点 + pillar worker + 颜色判色（权重复用 `runs/`） |
| `docs/at128.md` | AT128 传感器建模与验证 |
| `docs/centerpoint_contract.md` | 与部署仓库的逐项对齐表 |
| `docs/portability.md` | **换机器/换显卡**：能不能直接跑、各架构怎么做 |
| `docs/model_io_spec.md` | **模型输入/输出契约**（强制）：键名/形状/解码/权重格式/改造规则 |
| `docs/ros2_topics.md` | **雷达检出的 ROS 2 话题清单**：订阅/发布/消息结构/启动方式 |
| `docs/datasets.md` | **数据集清单**：目录/帧数/标签口径/各模型用到哪些 |
| `docs/color_head_review.md` | **颜色头复盘**：锥顶丢弃/峰值稀释等 8 个问题与改进 |
| `docs/color_head_review.md` | **颜色头复盘**：锥顶丢弃/峰值稀释等 8 个问题与改进方案 |
| `pipeline/check_model_io.py` | 按契约自检（新模型合入前必须通过） |
| `maps/racetrack_dataset/` | FSDS 地图 CSV、中心线、meta |
| `dataset_fsds_at128/` | 仿真数据集（KITTI 风格 + 每帧 meta） |
| `dataset_kitti_1cls/` | 真实数据扩充集（630 帧，≥3 点可见性，训练用） |
| `dataset_kitti_1cls_v2/` | 真实数据补全标签（≥1 点，15 961 框） |
| `dataset_fsds_at128_2cls_v2/` | 蓝/黄两类仿真（3 490 帧，整体增益版，§12 对照） |
| `dataset_fsds_at128_fsg/` | 蓝/黄两类仿真（FSG 分区材质，3 490 帧 / 120 468 框，§13 最终版） |
| `runs/scn_color_fsg/` | 2 类颜色模型（ep24，颜色准确率 0.976，`deploy.json`） |
| `runs/scn_color_tall/` `runs/scn_color_tall_b/` | 条纹按真实赛道再校（0.19–0.30 m）后的 2 类模型 |
| `runs/color_head/` | 冻结检测器 + 外挂颜色头（§15，待训练） |
| `runs/scn_at128/` | 基线 SCN 权重（v1 标签，ep4）与分距离指标 |
| `runs/scn_v2/` | 迭代：v2 标签重训（ep22），`deploy.json` 给出部署阈值 0.40 |
| `runs/scn_v1_dr/` | 迭代：仿真域随机化（ep18）+ 阈值扫描 |
| `runs/scn_mix/` | 迭代：real:sim 1:1 混合微调（ep4）+ 阈值扫描 |
| `runs/scn_v2_dr/` | 迭代：v2 + DR 叠加（ep14，真实 0.877，无协同） |
| `pipeline/` | 全部脚本（见 `pipeline/README.md`） |

## 快速开始

```bash
# 生成地图
python3 pipeline/racetrack_maps.py

# 采集（需要 GPU + DISPLAY，自动重启 FSDS）
bash pipeline/run_sim_collect.sh dataset_fsds_at128

# 训练 + 分距离评估
~/anaconda3/envs/cp/bin/python pipeline/train_scn.py --epochs 24 --batch 8 --out runs/scn_at128
~/anaconda3/envs/cp/bin/python pipeline/eval_scn.py --ckpt runs/scn_at128/best_ep4.pth --out runs/scn_at128

# 下一阶段迭代：v2 重训 / 域随机化 / 混合微调 + 阈值扫描（REPORT §11）
bash pipeline/run_iter2.sh

# 部署阈值扫描（换模型必须重跑）
~/anaconda3/envs/cp/bin/python pipeline/sweep_score.py --ckpt runs/scn_v2/best.pth \
    --out runs/scn_v2/sweep_score.json --png assets/score_sweep_v2.png
```

> `nvidia-smi`/CUDA 在**文件沙箱内**会报 `Unknown Error (cuInit=999)`，这是沙箱不允许访问
> `/dev/nvidia*`，不是显卡坏了；训练/评估要在沙箱外跑。
> 训练脚本默认 `cuda:0` = RTX 2000 Ada（sm_89）；`cuda:1` 是 RTX 5060（sm_120），
> 当前 torch/spconv 没有该架构 kernel，脚本会直接报错提示。
