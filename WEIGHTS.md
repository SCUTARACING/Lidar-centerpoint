# 权重清单（WEIGHTS）

> 自动生成：`python3 pipeline/make_weight_registry.py`。数字来自各 run 目录里的
> `result.json` / `sweep_score.json` / `eval_color.json`，不要手改本文件。

## 0. 通用训练环境

| 项 | 值 |
|---|---|
| Python | `~/anaconda3/envs/cp/bin/python` |
| torch | 2.4.1+cu121 |
| spconv | spconv-cu121 2.3.8 |
| GPU | RTX 2000 Ada 16 GB (sm_89) |
| 备注 | 全部 GPU 训练都用这套环境；5060 (sm_120) 的回退环境见 docs/gpu_fallback.md |

## 1. 一览表

真实指标默认是**完整地图 GT**（匹配 0.40 m）；颜色准确率来自 `eval_color.json`（标签 GT）。


| run | 方案 | 轮数 | 权重 | 真实 F1 | thr | 20–35 m | 仿真 50–75 m | 颜色 | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| `centerpoint_pillar` | 上一版 pillar 模型（0.2 m 体素，仅真实数据） | — | `best.pth` | — | — | — | — | — | 历史对照（§6.3） |
| `color_head` | 冻结检测器 + 颜色头（RPN 特征），8 轮 | 8 | `best.pth …` | 0.862 | 0.50 | 0.376 | — | 0.528 | ❌ 学不出颜色（特征无颜色信息，§15.3） |
| `color_head_int` | 冻结检测器 + 强度 BEV 颜色头（4 通道，0.4 m 栅格），8 轮 | 8 | `best.pth …` | 0.863 | 0.50 | 0.380 | — | 0.626 | 颜色 0.62（真实）/0.73（仿真），受限栅格；详见 §15.3 |
| `cone_color` | （未登记） | — | `best.pth` | — | — | — | — | 0.691 | ? |
| `pillar_at128` | pillar 主干 + 单类（v1 标签，第一版 0.22 M） | 24 | `best.pth …` | 0.578 | 0.15 | 0.694 | 0.889 | — | 50 系验证用（§19.2） |
| `pillar_color_head` | A1：0.2 m 强度 BEV 颜色头（7 通道，分带强度比），8 轮 | — | `best.pth` | — | — | — | — | 0.649 | 颜色 0.94（仿真）/0.65（真实，GT 位置）；端到端见 §19.6 |
| `pillar_color_tall` | pillar 主干 + 2 类头（条纹 0.19–0.30），50 系可训 | 24 | `best.pth …` | 0.546 | 0.50 | 0.158 | — | 0.549 | 50 系可行但真实掉点（检测 0.55 / 颜色 0.55，见 §19.5） |
| `pillar_v2` | pillar 主干 + 单类（0.90 M + v2 标签，未跑完） | — | `best.pth …` | — | — | — | — | — | 被 2 类训练打断（ep12） |
| `pillar_v2b` | pillar 单类 0.90 M + v2 标签（从 ep12 续训） | — | `best.pth …` | — | — | — | — | — | 50 系检测器（续训中） |
| `pillar_v2c` | pillar 单类 0.90 M + v2 标签（续训到总 ep18） | 10 | `best.pth …` | 0.770 | 0.35 | 0.586 | 0.399 | — | A1 检测器：真实地图 F1 0.770 @0.35 / 20–35 m 0.586（§19.8） |
| `pillar_v2c_color` | v2c 检测器 + 颜色头接在主干特征上（已弃用） | 8 | `best.pth …` | — | — | — | — | — | 颜色 0.32/0.34（主干特征无颜色，§21.4） |
| `pillar_v2c_color2` | v2c 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m BEV） | 8 | `best.pth …` | — | — | — | — | — | 仿真颜色 0.965 / 真实 0.576；检测不变（真实 F1 0.852） |
| `pillar_v2d` | （未登记） | 20 | `best.pth …` | — | — | — | — | — | ? |
| `pillar_v2e` | pillar v2：0.2 m 柱 + mean/max 双池化 + 1.93 M（20 轮） | 14 | `best.pth …` | 0.627 | 0.25 | 0.627 | 0.747 | — | 仿真 0.980/真实 0.627（§20.4，未采用） |
| `pillar_v2f` | pillar v2 + 真实权重 3.0 + 域随机化 0.5（12 轮） | 12 | `best.pth …` | 0.658 | 0.25 | 0.541 | 0.414 | — | 真实 0.658，仍低于 v1（§20.4） |
| `pillar_v3` | （未登记） | — | `best.pth …` | — | — | — | — | — | ? |
| `pillar_v3b` | pillar v3：高度/BEV 双分支 + 门控融合 + ResNet/SE/FPN（20 轮） | 20 | `best.pth …` | 0.857 | 0.20 | 0.632 | 0.872 | — | 真实地图 F1 0.857（SCN 的 96%），§21.5 |
| `pillar_v3b_color` | pillar v3 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m） | 8 | `best.pth …` | — | — | — | — | — | 仿真颜色 0.946 / 真实 0.626；检测不变 |
| `pillar_v3b_color_v2` | （未登记） | 10 | `best.pth` | — | — | — | — | — | ? |
| `pillar_v3b_color_v3` | （未登记） | 5 | `best.pth` | — | — | — | — | — | ? |
| `pillar_v3b_color_v4` | （未登记） | 10 | `best.pth` | — | — | — | — | — | ? |
| `pillar_v3b_color_v5` | （未登记） | 3 | `best.pth` | — | — | — | — | — | ? |
| `pillar_v3b_profile` | （未登记） | — | `best.pth` | 0.857 | 0.20 | 0.632 | 0.872 | — | ? |
| `point_color_v3b` | （未登记） | 8 | `best.pth` | — | — | — | — | 0.633 | ? |
| `profile_color` | （未登记） | — | `best.pth` | — | — | — | — | — | ? |
| `scn_at128` | 单类 SCN 基线（v1 标签，无 DR） | 16 | `best.pth …` | 0.809 | 0.10 | 0.716 | 0.898 | — | 历史基线（§6） |
| `scn_at128_realft` | 基线 ep4 上做 real-only 微调 | 5 | `best.pth` | 0.675* | — | — | 0.803 | — | 失败案例（§6.4） |
| `scn_color` | 2 类（整体增益材质，§12 版），6 轮探针 | 6 | `best.pth …` | — | — | — | — | 0.741 | 探针，已被 §13 取代 |
| `scn_color_fsg` | 2 类 + FSG 分区材质（条纹 0.12–0.22） | 24 | `best.pth …` | 0.858 | 0.35 | 0.508 | 0.810 | 0.976 | 对照（§13.4） |
| `scn_color_tall` | 2 类 + 条纹按真实赛道 0.19–0.30（前 12 轮） | — | `best.pth …` | — | — | — | — | — | 中间产物 |
| `scn_color_tall_b` | 2 类 + 条纹 0.19–0.30（从 ep12 续训 12 轮，共 24 轮） | 12 | `best.pth …` | 0.853 | 0.40 | 0.532 | 0.840 | 0.984 | 对照（§15.4） |
| `scn_mix` | 混合微调（real:sim≈1:1, lr 1e-4，从基线 ep4 出发） | 4 | `best.pth …` | 0.878 | 0.30 | 0.584 | 0.926 | — | 对照（§11.5） |
| `scn_v1_dr` | 单类 + 域随机化（距离噪声/丢线/地面扰动） | 24 | `best.pth …` | 0.869 | 0.30 | 0.697 | 0.889 | — | 对照（§11.4） |
| `scn_v2` | 单类 + v2 标签（≥1 点可见性） | 24 | `best.pth …` | 0.892 | 0.40 | 0.800 | 0.902 | — | ★ 默认交付（score 0.40） |
| `scn_v2_dr` | v2 标签 + 域随机化（叠加） | 24 | `best.pth …` | 0.878 | 0.40 | 0.690 | 0.664 | — | 对照，无协同（§11.4.1） |

## 2. 逐次训练明细

### centerpoint_pillar

- **方案**：上一版 pillar 模型（0.2 m 体素，仅真实数据）
- **数据**：`dataset_kitti_1cls`
- **状态**：历史对照（§6.3）
- **目录**：`runs/centerpoint_pillar`
- **权重**：`best.pth`

### color_head

- **方案**：冻结检测器 + 颜色头（RPN 特征），8 轮
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：❌ 学不出颜色（特征无颜色信息，§15.3）
- **目录**：`runs/color_head`
- **训练**：8 轮
- **权重**：`best.pth`, `ep1.pth`(ep1), `ep2.pth`(ep2), `ep3.pth`(ep3), `ep4.pth`(ep4), `ep5.pth`(ep5) …共 9 个
- **真实（标签 GT，匹配 0.40 m）**：thr 0.50 → F1 **0.862** (P 0.807 / R 0.925), 20–35 m 0.376
- **颜色**：thr 0.50 → 准确率 **0.528** (n=2361, 随机 0.52)

### color_head_int

- **方案**：冻结检测器 + 强度 BEV 颜色头（4 通道，0.4 m 栅格），8 轮
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：颜色 0.62（真实）/0.73（仿真），受限栅格；详见 §15.3
- **目录**：`runs/color_head_int`
- **训练**：8 轮
- **权重**：`best.pth`, `ep1.pth`(ep1), `ep2.pth`(ep2), `ep3.pth`(ep3), `ep4.pth`(ep4), `ep5.pth`(ep5) …共 9 个
- **真实（标签 GT，匹配 0.40 m）**：thr 0.50 → F1 **0.863** (P 0.808 / R 0.925), 20–35 m 0.380
- **颜色**：thr 0.50 → 准确率 **0.626** (n=2361, 随机 0.52)

### cone_color

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/cone_color`
- **超参**：epochs=60, lr=0.003, real_root=dataset_kitti
- **权重**：`best.pth`
- **颜色**：thr 0.10 → 准确率 **0.691** (n=1279, 随机 0.52)（训练内评估，阈值 0.1）

### pillar_at128

- **方案**：pillar 主干 + 单类（v1 标签，第一版 0.22 M）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls`
- **状态**：50 系验证用（§19.2）
- **目录**：`runs/pillar_at128`
- **超参**：epochs=24, batch=8, lr=0.003, workers=4, eval_every=2, dr=0.0, real_root=dataset_kitti_1cls, num_classes=1
- **训练**：24 轮，训练内 best ep18 (mean sim/real F1=0.707)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep14.pth`(ep14), `ep16.pth`(ep16), `ep18.pth`(ep18) …共 13 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.15 → F1 **0.578** (P 0.504 / R 0.677), 20–35 m 0.694, 有效距离 0 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.964，35–50 m 0.951，50–75 m 0.889；该模型自身最优 0.972
- **分半验证（阈值泛化）**：[0.576, 0.579]

### pillar_color_head

- **方案**：A1：0.2 m 强度 BEV 颜色头（7 通道，分带强度比），8 轮
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：颜色 0.94（仿真）/0.65（真实，GT 位置）；端到端见 §19.6
- **目录**：`runs/pillar_color_head`
- **超参**：epochs=8, batch=8, lr=0.003, real_root=dataset_kitti
- **权重**：`best.pth`
- **颜色**：thr 0.10 → 准确率 **0.649** (n=2551, 随机 0.52)（训练内评估，阈值 0.1）

### pillar_color_tall

- **方案**：pillar 主干 + 2 类头（条纹 0.19–0.30），50 系可训
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：50 系可行但真实掉点（检测 0.55 / 颜色 0.55，见 §19.5）
- **目录**：`runs/pillar_color_tall`
- **超参**：epochs=24, batch=8, lr=0.002, workers=4, eval_every=2, dr=0.0, real_root=dataset_kitti, num_classes=2
- **训练**：24 轮，训练内 best ep18 (mean sim/real F1=0.583)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep14.pth`(ep14), `ep16.pth`(ep16), `ep18.pth`(ep18) …共 13 个
- **真实（标签 GT，匹配 0.40 m）**：thr 0.50 → F1 **0.546** (P 0.408 / R 0.826), 20–35 m 0.158
- **颜色**：thr 0.50 → 准确率 **0.549** (n=2108, 随机 0.52)

### pillar_v2

- **方案**：pillar 主干 + 单类（0.90 M + v2 标签，未跑完）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：被 2 类训练打断（ep12）
- **目录**：`runs/pillar_v2`
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep2.pth`(ep2), `ep4.pth`(ep4), `ep6.pth`(ep6) …共 7 个

### pillar_v2b

- **方案**：pillar 单类 0.90 M + v2 标签（从 ep12 续训）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：50 系检测器（续训中）
- **目录**：`runs/pillar_v2b`
- **权重**：`best.pth`, `ep2.pth`(ep2)

### pillar_v2c

- **方案**：pillar 单类 0.90 M + v2 标签（续训到总 ep18）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：A1 检测器：真实地图 F1 0.770 @0.35 / 20–35 m 0.586（§19.8）
- **目录**：`runs/pillar_v2c`
- **超参**：epochs=10, batch=8, lr=0.0008, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti_1cls_v2, init=runs/pillar_v2b/best.pth, num_classes=1
- **训练**：10 轮，训练内 best ep6 (mean sim/real F1=0.802)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep2.pth`(ep2), `ep4.pth`(ep4), `ep6.pth`(ep6), `ep8.pth`(ep8)
- **真实（地图 GT，匹配 0.40 m）**：thr 0.35 → F1 **0.770** (P 0.761 / R 0.780), 20–35 m 0.586, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.845，35–50 m 0.587，50–75 m 0.399；该模型自身最优 0.930
- **分半验证（阈值泛化）**：[0.771, 0.764]

### pillar_v2c_color

- **方案**：v2c 检测器 + 颜色头接在主干特征上（已弃用）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：颜色 0.32/0.34（主干特征无颜色，§21.4）
- **目录**：`runs/pillar_v2c_color`
- **超参**：epochs=8, batch=8, lr=0.001, workers=2, eval_every=1, dr=0.0, real_root=dataset_kitti, init=runs/pillar_v2c/best.pth, num_classes=1
- **训练**：8 轮，训练内 best ep6 (mean sim/real F1=0.753)
- **权重**：`best.pth`, `ep1.pth`(ep1), `ep2.pth`(ep2), `ep3.pth`(ep3), `ep4.pth`(ep4), `ep5.pth`(ep5) …共 9 个

### pillar_v2c_color2

- **方案**：v2c 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m BEV）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：仿真颜色 0.965 / 真实 0.576；检测不变（真实 F1 0.852）
- **目录**：`runs/pillar_v2c_color2`
- **超参**：epochs=8, batch=8, lr=0.001, workers=2, eval_every=1, dr=0.0, real_root=dataset_kitti, init=runs/pillar_v2c/best.pth, num_classes=1
- **训练**：8 轮，训练内 best ep3 (mean sim/real F1=0.763)
- **权重**：`best.pth`, `ep1.pth`(ep1), `ep2.pth`(ep2), `ep3.pth`(ep3), `ep4.pth`(ep4), `ep5.pth`(ep5) …共 9 个

### pillar_v2d

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v2d`
- **超参**：epochs=20, batch=6, lr=0.002, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti_1cls_v2, init=, num_classes=1
- **训练**：20 轮，训练内 best ep18 (mean sim/real F1=0.532)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep14.pth`(ep14), `ep16.pth`(ep16), `ep18.pth`(ep18) …共 11 个

### pillar_v2e

- **方案**：pillar v2：0.2 m 柱 + mean/max 双池化 + 1.93 M（20 轮）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：仿真 0.980/真实 0.627（§20.4，未采用）
- **目录**：`runs/pillar_v2e`
- **超参**：epochs=14, batch=6, lr=0.0015, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti_1cls_v2, init=/tmp/pv2_fix/best.pth, num_classes=1
- **训练**：14 轮，训练内 best ep14 (mean sim/real F1=0.796)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep14.pth`(ep14), `ep2.pth`(ep2), `ep4.pth`(ep4) …共 8 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.25 → F1 **0.627** (P 0.550 / R 0.729), 20–35 m 0.627, 有效距离 0 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.967，35–50 m 0.934，50–75 m 0.747；该模型自身最优 0.980
- **分半验证（阈值泛化）**：[0.609, 0.64]

### pillar_v2f

- **方案**：pillar v2 + 真实权重 3.0 + 域随机化 0.5（12 轮）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：真实 0.658，仍低于 v1（§20.4）
- **目录**：`runs/pillar_v2f`
- **超参**：epochs=12, batch=6, lr=0.002, workers=2, eval_every=2, dr=0.5, real_root=dataset_kitti_1cls_v2, init=, num_classes=1
- **训练**：12 轮，训练内 best ep8 (mean sim/real F1=0.796)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep2.pth`(ep2), `ep4.pth`(ep4), `ep6.pth`(ep6) …共 7 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.25 → F1 **0.658** (P 0.567 / R 0.784), 20–35 m 0.541, 有效距离 10 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.789，35–50 m 0.603，50–75 m 0.414；该模型自身最优 0.968
- **分半验证（阈值泛化）**：[0.648, 0.668]

### pillar_v3

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3`
- **权重**：`best.pth`, `ep2.pth`(ep2)

### pillar_v3b

- **方案**：pillar v3：高度/BEV 双分支 + 门控融合 + ResNet/SE/FPN（20 轮）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：真实地图 F1 0.857（SCN 的 96%），§21.5
- **目录**：`runs/pillar_v3b`
- **超参**：epochs=20, batch=6, lr=0.002, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti, init=, num_classes=1
- **训练**：20 轮，训练内 best ep10 (mean sim/real F1=0.869)
- **权重**：`best.pth`, `ep10.pth`(ep10), `ep12.pth`(ep12), `ep14.pth`(ep14), `ep16.pth`(ep16), `ep18.pth`(ep18) …共 11 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.20 → F1 **0.857** (P 0.847 / R 0.866), 20–35 m 0.632, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.960，35–50 m 0.916，50–75 m 0.872；该模型自身最优 0.967
- **分半验证（阈值泛化）**：[0.852, 0.859]

### pillar_v3b_color

- **方案**：pillar v3 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：仿真颜色 0.946 / 真实 0.626；检测不变
- **目录**：`runs/pillar_v3b_color`
- **超参**：epochs=8, batch=6, lr=0.001, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti, init=runs/pillar_v3b/best.pth, num_classes=1
- **训练**：8 轮，训练内 best ep4 (mean sim/real F1=0.868)
- **权重**：`best.pth`, `ep2.pth`(ep2), `ep4.pth`(ep4), `ep6.pth`(ep6), `ep8.pth`(ep8)

### pillar_v3b_color_v2

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3b_color_v2`
- **超参**：epochs=10, batch=8, lr=0.002, workers=2, real_root=dataset_kitti
- **训练**：10 轮
- **权重**：`best.pth`

### pillar_v3b_color_v3

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3b_color_v3`
- **超参**：epochs=10, batch=8, lr=0.002, workers=2, real_root=dataset_kitti
- **训练**：5 轮
- **权重**：`best.pth`

### pillar_v3b_color_v4

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3b_color_v4`
- **超参**：epochs=10, batch=8, lr=0.002, workers=2, real_root=dataset_kitti
- **训练**：10 轮
- **权重**：`best.pth`

### pillar_v3b_color_v5

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3b_color_v5`
- **超参**：epochs=10, batch=8, lr=0.002, workers=2, real_root=dataset_kitti
- **训练**：3 轮
- **权重**：`best.pth`

### pillar_v3b_profile

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/pillar_v3b_profile`
- **权重**：`best.pth`
- **真实（地图 GT，匹配 0.40 m）**：thr 0.20 → F1 **0.857** (P 0.847 / R 0.866), 20–35 m 0.632, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.960，35–50 m 0.916，50–75 m 0.872；该模型自身最优 0.967
- **分半验证（阈值泛化）**：[0.852, 0.859]

### point_color_v3b

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/point_color_v3b`
- **超参**：epochs=8, lr=0.003, real_root=dataset_kitti
- **训练**：8 轮
- **权重**：`best.pth`
- **颜色**：thr 0.10 → 准确率 **0.633** (n=2551, 随机 0.52)（训练内评估，阈值 0.1）

### profile_color

- **方案**：（未登记）
- **数据**：`?`
- **状态**：?
- **目录**：`runs/profile_color`
- **超参**：epochs=80, lr=0.003, real_root=dataset_kitti
- **权重**：`best.pth`

### scn_at128

- **方案**：单类 SCN 基线（v1 标签，无 DR）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls`
- **状态**：历史基线（§6）
- **目录**：`runs/scn_at128`
- **训练**：16 轮，训练内 best ep4 (mean sim/real F1=0.860)
- **权重**：`best.pth`, `best_ep4.pth`(ep4)
- **真实（地图 GT，匹配 0.40 m）**：thr 0.10 → F1 **0.809** (P 0.737 / R 0.898), 20–35 m 0.716, 有效距离 35 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.981，35–50 m 0.968，50–75 m 0.898；该模型自身最优 0.981
- **分半验证（阈值泛化）**：[0.809, 0.809]
- **分距离（v2 标签口径）**：仿真 F1 0.980（50–75 m 0.891），真实 F1 0.738

### scn_at128_realft

- **方案**：基线 ep4 上做 real-only 微调
- **数据**：`dataset_kitti_1cls`
- **状态**：失败案例（§6.4）
- **目录**：`runs/scn_at128_realft`
- **训练**：5 轮，训练内 best ep4 (mean sim/real F1=0.788)
- **权重**：`best.pth`
- **分距离（v2 标签口径）**：仿真 F1 0.902（50–75 m 0.803），真实 F1 0.675

### scn_color

- **方案**：2 类（整体增益材质，§12 版），6 轮探针
- **数据**：`dataset_fsds_at128_2cls_v2 + dataset_kitti`
- **状态**：探针，已被 §13 取代
- **目录**：`runs/scn_color`
- **超参**：epochs=6, batch=8, lr=0.003, workers=4, eval_every=2, dr=0.0, real_root=dataset_kitti, only_real=False, init=, num_classes=2
- **训练**：6 轮，训练内 best ep6 (mean sim/real F1=0.588)
- **权重**：`best.pth`, `best_ep2.pth`(ep2), `best_ep4.pth`(ep4), `best_ep6.pth`(ep6), `ep2.pth`(ep2), `ep4.pth`(ep4) …共 7 个
- **颜色**：thr 0.10 → 准确率 **0.741** (n=2528, 随机 0.52)（训练内评估，阈值 0.1）

### scn_color_fsg

- **方案**：2 类 + FSG 分区材质（条纹 0.12–0.22）
- **数据**：`dataset_fsds_at128_fsg + dataset_kitti`
- **状态**：对照（§13.4）
- **目录**：`runs/scn_color_fsg`
- **超参**：epochs=24, batch=8, lr=0.003, workers=4, eval_every=2, dr=0.0, real_root=dataset_kitti, only_real=False, init=, num_classes=2
- **训练**：24 轮，训练内 best ep24 (mean sim/real F1=0.668)
- **权重**：`best.pth`, `best_ep10.pth`(ep10), `best_ep12.pth`(ep12), `best_ep16.pth`(ep16), `best_ep18.pth`(ep18), `best_ep2.pth`(ep2) …共 22 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.35 → F1 **0.858** (P 0.877 / R 0.840), 20–35 m 0.508, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.880，35–50 m 0.894，50–75 m 0.810；该模型自身最优 0.912
- **分半验证（阈值泛化）**：[0.862, 0.849]
- **颜色**：thr 0.40 → 准确率 **0.976** (n=2389, 随机 0.52)

### scn_color_tall

- **方案**：2 类 + 条纹按真实赛道 0.19–0.30（前 12 轮）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：中间产物
- **目录**：`runs/scn_color_tall`
- **权重**：`best.pth`, `best_ep10.pth`(ep10), `best_ep2.pth`(ep2), `best_ep4.pth`(ep4), `best_ep8.pth`(ep8), `ep10.pth`(ep10) …共 11 个

### scn_color_tall_b

- **方案**：2 类 + 条纹 0.19–0.30（从 ep12 续训 12 轮，共 24 轮）
- **数据**：`dataset_fsds_at128_tall + dataset_kitti`
- **状态**：对照（§15.4）
- **目录**：`runs/scn_color_tall_b`
- **超参**：epochs=12, batch=8, lr=0.001, workers=2, eval_every=2, dr=0.0, real_root=dataset_kitti, only_real=False, init=runs/scn_color_tall/ep12.pth, num_classes=2
- **训练**：12 轮，训练内 best ep12 (mean sim/real F1=0.694)
- **权重**：`best.pth`, `best_ep10.pth`(ep10), `best_ep12.pth`(ep12), `best_ep2.pth`(ep2), `best_ep8.pth`(ep8), `ep10.pth`(ep10) …共 11 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.40 → F1 **0.853** (P 0.887 / R 0.822), 20–35 m 0.532, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.927，35–50 m 0.923，50–75 m 0.840；该模型自身最优 0.931
- **分半验证（阈值泛化）**：[0.859, 0.848]
- **颜色**：thr 0.50 → 准确率 **0.984** (n=2187, 随机 0.52)

### scn_mix

- **方案**：混合微调（real:sim≈1:1, lr 1e-4，从基线 ep4 出发）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls`
- **状态**：对照（§11.5）
- **目录**：`runs/scn_mix`
- **超参**：epochs=4, batch=8, lr=0.0001, workers=4, eval_every=1, dr=0.0, real_root=dataset_kitti_1cls, only_real=False, init=runs/scn_at128/best_ep4.pth
- **训练**：4 轮，训练内 best ep4 (mean sim/real F1=0.811)
- **权重**：`best.pth`, `best_ep1.pth`(ep1), `best_ep2.pth`(ep2), `best_ep3.pth`(ep3), `best_ep4.pth`(ep4), `ep1.pth`(ep1) …共 9 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.30 → F1 **0.878** (P 0.881 / R 0.875), 20–35 m 0.584, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.988，35–50 m 0.975，50–75 m 0.926；该模型自身最优 0.988
- **分半验证（阈值泛化）**：[0.88, 0.876]
- **完整地图复评（`eval_real_map.py`，阈值 0.10）**：F1 0.765，20–35 m 0.594，有效距离 20 m —— 该脚本默认 0.1，不是本模型的部署阈值，仅作旧口径参考
- **分距离（v2 标签口径）**：仿真 F1 0.961（50–75 m 0.853），真实 F1 0.798

### scn_v1_dr

- **方案**：单类 + 域随机化（距离噪声/丢线/地面扰动）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls`
- **状态**：对照（§11.4）
- **目录**：`runs/scn_v1_dr`
- **超参**：epochs=24, batch=8, lr=0.003, workers=4, eval_every=2, dr=1.0, real_root=dataset_kitti_1cls, only_real=False, init=
- **训练**：24 轮，训练内 best ep18 (mean sim/real F1=0.816)
- **权重**：`best.pth`, `best_ep12.pth`(ep12), `best_ep18.pth`(ep18), `best_ep2.pth`(ep2), `best_ep4.pth`(ep4), `ep10.pth`(ep10) …共 17 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.30 → F1 **0.869** (P 0.852 / R 0.886), 20–35 m 0.697, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.985，35–50 m 0.974，50–75 m 0.889；该模型自身最优 0.986
- **分半验证（阈值泛化）**：[0.872, 0.865]
- **完整地图复评（`eval_real_map.py`，阈值 0.10）**：F1 0.755，20–35 m 0.646，有效距离 20 m —— 该脚本默认 0.1，不是本模型的部署阈值，仅作旧口径参考
- **分距离（v2 标签口径）**：仿真 F1 0.977（50–75 m 0.879），真实 F1 0.798

### scn_v2

- **方案**：单类 + v2 标签（≥1 点可见性）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：★ 默认交付（score 0.40）
- **目录**：`runs/scn_v2`
- **超参**：epochs=24, batch=8, lr=0.003, workers=4, eval_every=2, dr=0.0, real_root=dataset_kitti_1cls_v2, only_real=False, init=
- **训练**：24 轮，训练内 best ep22 (mean sim/real F1=0.847)
- **权重**：`best.pth`, `best_ep18.pth`(ep18), `best_ep2.pth`(ep2), `best_ep22.pth`(ep22), `best_ep4.pth`(ep4), `ep10.pth`(ep10) …共 17 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.40 → F1 **0.892** (P 0.842 / R 0.950), 20–35 m 0.800, 有效距离 35 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.987，35–50 m 0.974，50–75 m 0.902；该模型自身最优 0.988
- **分半验证（阈值泛化）**：[0.895, 0.89]
- **完整地图复评（`eval_real_map.py`，阈值 0.10）**：F1 0.679，20–35 m 0.638，有效距离 0 m —— 该脚本默认 0.1，不是本模型的部署阈值，仅作旧口径参考
- **分距离（v2 标签口径）**：仿真 F1 0.969（50–75 m 0.879），真实 F1 0.727

### scn_v2_dr

- **方案**：v2 标签 + 域随机化（叠加）
- **数据**：`dataset_fsds_at128 + dataset_kitti_1cls_v2`
- **状态**：对照，无协同（§11.4.1）
- **目录**：`runs/scn_v2_dr`
- **超参**：epochs=24, batch=8, lr=0.003, workers=4, eval_every=2, dr=1.0, real_root=dataset_kitti_1cls_v2, only_real=False, init=
- **训练**：24 轮，训练内 best ep6 (mean sim/real F1=0.855)
- **权重**：`best.pth`, `best_ep2.pth`(ep2), `best_ep4.pth`(ep4), `best_ep6.pth`(ep6), `best_map.pth`, `ep10.pth`(ep10) …共 17 个
- **真实（地图 GT，匹配 0.40 m）**：thr 0.40 → F1 **0.878** (P 0.876 / R 0.880), 20–35 m 0.690, 有效距离 20 m
- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 0.972，35–50 m 0.954，50–75 m 0.664；该模型自身最优 0.985
- **分半验证（阈值泛化）**：[0.878, 0.877]
- **完整地图复评（`eval_real_map.py`，阈值 0.10）**：F1 0.661，20–35 m 0.601，有效距离 0 m —— 该脚本默认 0.1，不是本模型的部署阈值，仅作旧口径参考
- **分距离（v2 标签口径）**：仿真 F1 0.949（50–75 m 0.816），真实 F1 0.707

## 3. 交付映射（当前结论）

| 用途 | 权重 | 阈值 | 依据 |
|---|---|---|---|
| 通用锥桶检测（默认） | `runs/scn_v2/best.pth`（ep22） | **0.40** | 真实地图 F1 0.892 / 20–35 m 0.800 |
| 要颜色（2 类头） | `runs/scn_color_fsg/best.pth`（ep24） | 0.35 | 颜色 0.976，检测 0.858 |
| 要颜色（条纹对齐版） | `runs/scn_color_tall_b/best.pth` | 0.50 | 颜色 0.984，检测 0.876 |
| 只要精度 | `runs/scn_mix/best.pth`（ep4） | 0.30 | P 0.881，20–35 m 0.584 |
| 只看仿真远距离 | `runs/scn_v1_dr/best.pth`（ep18 @0.25） | 0.25 | 仿真 50–75 m 0.928 |
| 颜色头（实验） | `runs/color_head_cpu/best.pth` | — | 强度 BEV 颜色头，CPU 可训；端到端待 GPU |

## 4. 追加新记录

训练完直接把 `--out` 指到 `runs/<新名字>`，然后：

```bash
python3 pipeline/make_weight_registry.py     # 自动扫描 runs/*/ 并重写 WEIGHTS.md
```

新 run 若不在 `SCHEMES` 里会显示「（未登记）」——在 `pipeline/make_weight_registry.py`
的 `SCHEMES` 字典补一行（方案说明 / 数据 / 状态）即可，数字仍然全部自动读取。

