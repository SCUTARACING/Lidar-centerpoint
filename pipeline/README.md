# pipeline — 赛道地图 / AT128 仿真采数 / CenterPoint 训练

依赖：Python 3.10+、numpy、scipy（可选）、matplotlib。训练另需
`~/anaconda3/envs/cp`（torch 2.4.1+cu121、spconv-cu121 2.3.8）。
仿真采数需要可用的 GPU（FSDS 用 Vulkan）与 `DISPLAY`。

## 0. 一键流程

```bash
# 1) 9 条真实赛道 -> FSDS 地图 + 变体 + 中心线
python3 pipeline/racetrack_maps.py

# 2) 用 AT128 配置逐条赛道采数 (自动重启 FSDS, 26 个地图)
bash pipeline/run_sim_collect.sh dataset_fsds_at128

# 3) 强度对齐 + 统计
python3 pipeline/scale_sim_intensity.py
python3 pipeline/summarize_sim.py
python3 pipeline/analyze_datasets.py

# 4) 训练 (VoxelNet+SCN, 单类, 无速度头)
~/anaconda3/envs/cp/bin/python pipeline/train_scn.py \
    --epochs 24 --batch 8 --workers 8 --eval-every 4 --out runs/scn_at128

# 5) 分距离评估 (未见过赛道 + 真实 val)
~/anaconda3/envs/cp/bin/python pipeline/eval_scn.py \
    --ckpt runs/scn_at128/best_ep4.pth --out runs/scn_at128
# 5.1) 真实数据用完整地图复评 (旧标签远距离漏标)
~/anaconda3/envs/cp/bin/python pipeline/eval_real_map.py \
    --ckpt runs/scn_at128/best_ep4.pth --out assets/eval_real_map.json

# 6) 报告图
python3 pipeline/make_assets.py
```

## 1. 真实数据集扩充

```bash
python3 pipeline/build_expanded_dataset.py --vis-check              # 2 类
python3 pipeline/build_expanded_dataset.py --vis-check --merge-classes --out dataset_kitti_1cls
```

原理：`cfs_vargarda8` 的每个 label 文件都是**同一张静态锥桶地图**的刚体位姿投影，
拟合 `l_s = R(yaw_s−yaw_0)·(l_0−p_0)+p_s` 后为 567 个无标注 sweep 生成精确标签
（启动时自动校验 63 个关键帧，残差 >1e-6 m 直接终止）。

输出：`dataset_kitti_1cls/{velodyne,label_2,ImageSets}`，630 帧、11 817 框。
标签列顺序为本项目约定：`Cone -1 -1 -10 x y z 0 dx dy dz ...`（loc 在前、dim 在后，锥桶无朝向）。

## 2. 赛道地图

```bash
python3 pipeline/racetrack_maps.py --src fsd_racetrack_dataset/dataset \
        --out maps/racetrack_dataset
python3 pipeline/plot_tracks.py     # assets/tracks_overview.png
```

细节见 `docs/racetrack_maps.md`。

## 3. AT128 仿真采数

`install/settings_at128.json`：128 线 / 120°×25.4° / 10 Hz / 153 600 发/帧
（= 128×1200，水平 0.1°），与实车 Hesai AT128 对齐。

`pipeline/fsds_gen_dataset.py` 沿中心线布点（可横向偏移 ±0.8 m、航向抖动 ±5°），
传送到位姿后采一帧，标签来自地图 CSV 的精确坐标；只保留点云里**至少 1 个点**的锥桶，
并逐框统计点数。地面平面先校正到 z=0，避免远处锥桶把地面点算进去。

`pipeline/run_sim_collect.sh` 自动逐地图重启 FSDS、等待 RPC、采数、关闭。

## 4. 训练 / 评估

`pipeline/scn_centerpoint.py` 复刻仓库契约（单类、4 维 xyzi、0.05 m 体素、
out_size_factor 8、无速度头），见 `docs/centerpoint_contract.md`。

划分：仿真按**赛道**划分，`track7/8/9` 及其变体只做验证；真实数据沿用按关键帧分组。
`train_scn.py` 同时输出 sim/real 两套分距离指标，checkpoint 按两者平均 F1 选择。

`pipeline/eval_scn.py` 给出最终分距离表、有效识别距离（连续 F1≥0.7 的最远带）
和远处锥桶预测可视化。

### 4.1 下一阶段（迭代训练）新增开关

| 开关 | 作用 |
|---|---|
| `--real-root dataset_kitti_1cls_v2` | 真实标签换成 ≥1 点可见性版本（20–35 m 标签 339 → 2 222） |
| `--dr 1.0` | 仿真域随机化，见 `sim_dr.py`：射线距离噪声（≤10 cm）、丢 1–2 条扫描线、挖水平扇区、5–15% 点丢弃、地面低频起伏。只作用于 `src=sim` 的训练帧，验证集不加 |
| `--real-weight 1.5` | 真实帧采样权重；混合微调取 **4.8** 让 real:sim ≈ 1:1 |
| `--save-every 1` | 每次评估都存 `ep{N}.pth`，便于事后按地图复评挑权重 |
| `--device cuda:0` | **必须是 cuda:0**：CUDA 枚举顺序里 cuda:0 = RTX 2000 Ada (sm_89)，cuda:1 是 RTX 5060 (sm_120)，当前 torch/spconv 无 sm_120 kernel |

```bash
# 四个实验（REPORT §11）：v2 / v1+DR / 混合微调 / v2+DR 叠加
bash pipeline/run_iter2.sh

# 单跑一个 + 阈值扫描
~/anaconda3/envs/cp/bin/python pipeline/train_scn.py --real-root dataset_kitti_1cls_v2 \
    --dr 1.0 --epochs 24 --batch 8 --workers 4 --eval-every 2 --out runs/scn_v1_dr
~/anaconda3/envs/cp/bin/python pipeline/sweep_score.py --ckpt runs/scn_v1_dr/best.pth \
    --out runs/scn_v1_dr/sweep_score.json --png assets/score_sweep.png
```

`sweep_score.py` 用低阈值（0.02）解码 + NMS 一次，再离线扫 0.05–0.6 的部署 score，
同时给真实（完整地图 GT，匹配 0.40 m）与仿真（精确标签，匹配 0.50 m）的 P/R/F1；
真实的分带口径与 `eval_real_map.py` 完全一致（未匹配预测记到最近 GT 的距离带）。

### 4.2 锥桶颜色（蓝/黄，REPORT §12）

```bash
# 两类仿真数据: 保留地图 CSV 的 yellow/blue, 加黄色锥桶低反射率材质, 并按真实量级标定强度
bash pipeline/run_sim_collect.sh dataset_fsds_at128_2cls_v2 2 \
    "--bg-gain 0.035 --intensity-scale 0.227"

# 颜色可分性统计 (真实 vs 仿真) + 对比图
python3 pipeline/analyze_cone_color.py --root dataset_kitti \
    --out assets/cone_color_real.json --dump-rows assets/cone_color_real.jsonl
python3 pipeline/analyze_cone_color.py --root dataset_fsds_at128_2cls_v2 \
    --out assets/cone_color_sim2cls.json --dump-rows assets/cone_color_sim2cls.jsonl
python3 pipeline/make_color_assets.py

# FSG 分区材质 (REPORT §13): 重算强度 + 条纹按 SNR 丢点
python3 pipeline/cone_material.py --src dataset_fsds_at128_2cls_v2 \
    --dst dataset_fsds_at128_fsg --gain 760 --drop 2.0 --range-exponent 1.2 --band-density 1.8
python3 pipeline/make_color_assets.py

# 2 类评估 (检测 F1 + 颜色准确率, 按距离分带)
~/anaconda3/envs/cp/bin/python pipeline/eval_color.py \
    --ckpt runs/scn_color_fsg/best.pth --sim-root dataset_fsds_at128_fsg \
    --real-root dataset_kitti --out runs/scn_color_fsg/eval_color.json

# 所有版本指标汇总 + 对比图 (REPORT §14)
python3 pipeline/make_model_report.py

# 3D 点云可视化 (交互查看器 + 报告图)
python3 pipeline/vis_cone_cloud.py --scene-real-frame 000027_keyframe

# 2 类训练 (Cone_Blue=0, Cone_Yellow=1)
~/anaconda3/envs/cp/bin/python pipeline/train_scn.py \
    --sim-root dataset_fsds_at128_2cls_v2 --real-root dataset_kitti \
    --num-classes 2 --epochs 24 --batch 8 --workers 4 --out runs/scn_color
```

注意：两类数据集**已经包含**强度缩放（`--intensity-scale`），不要再跑 `scale_sim_intensity.py`。
2 类权重的 `cfg.num_classes=2` 存在 checkpoint 里，`eval_scn.py` / `sweep_score.py` /
`eval_real_map.py` 会自动按它建网；后处理改成逐类 NMS（同一位置蓝/黄不会互相压制）。

## 5. 其它

| 脚本 | 用途 |
|---|---|
| `check_voxelization.py` | 体素容量校验（与 `centerpoint_trt` 的 Params 对齐） |
| `sim_dr.py` | 仿真域随机化（点丢弃 / 线束缺失 / 距离噪声 / 地面扰动） |
| `sweep_score.py` | 部署 score 阈值扫描（真实地图复评 + 仿真分距离） |
| `analyze_cone_color.py` | 蓝/黄锥桶的强度、点数、z 剖面可分性 |
| `make_color_assets.py` | 颜色可分性对比图 `assets/cone_color_signature.png` |
| `vis_cone_cloud.py` | 蓝/黄锥桶点云 3D 可视化（交互 HTML + 四联 PNG） |
| `cone_material.py` | FSG 分区材质/回波模型（四段反射率 + 1/R^α + 条纹 SNR 截断），可重算已有数据集 |
| `make_model_report.py` | 汇总所有版本指标并出对比图（`assets/model_compare.*`、`assets/color_compare.png`） |
| `gpu.py` | 选可用 GPU（`--device auto`：能力排序 + spconv 探针 + 自动回退） |
| `check_env.py` | 换机器自检：torch/spconv 版本、每张卡的 spconv 探针、权重与代码是否匹配 |
| `check_model_io.py` | 按 `docs/model_io_spec.md` 校验模型输出契约（新模型必跑） |
| `setup_sm120_env.sh` | 为 RTX 5060 (sm_120) 从源码编译 torch cu128 + spconv 的环境（见 `docs/gpu_fallback.md`） |
| `color_head_cpu.py` | 无 GPU 时的强度 BEV 颜色头训练/评估（CPU） |
| `vis_detections_color.py` | 2 类模型 BEV 识别可视化（`assets/det_bev_color.png`） |
| `eval_color.py` | 2 类权重评估：检测 F1 + 颜色准确率（按距离分带、按阈值扫描） |
| `run_iter2.sh` | 下一阶段四个实验 + 全部评估 + 报告图，一键复现 |
| `make_iter_assets.py` | 迭代训练对比图（版本 × 距离带 F1、阈值曲线） |
| `export_fsds_map.py` | 把 cfs_vargarda8 的锥桶地图导出成 FSDS CSV（单赛道旧流程） |
| `fsds_capture.py` / `fsds_collect_dataset.py` | 早期 64 线采数脚本（已被 `fsds_gen_dataset.py` 取代） |
| `cpu_baseline_train.py` | 早期 CPU 弱基线（已被 GPU SCN 结果取代） |
| `profile_color.py` | **高度剖面颜色**：10 层归一化强度 + 点数 → MLP；并从点云聚类判色（与检测解耦） |
| `build_deploy_ckpt.py` | 把 v3b 检测 + 剖面颜色头合并成一个部署 checkpoint |
| `train_profile_color.py` | 剖面颜色分类器训练（真实权重 1.5） |
| `color_head_v2.py` | BEV 颜色头 v2（锥桶足印聚合 7 通道 + stride-2 卷积） |
| `train_color_head_v2.py` | BEV 颜色头 v2 训练（冻结检测器，含 unknown 类） |
| `point_color.py` | 点级颜色分类 + 投票；含锥桶级物理特征分类器 |
| `train_point_color.py` / `train_cone_color.py` | 点级 / 锥桶级颜色训练 |
| `multiframe.py` | 多帧点云配准累积（离线分析用，**未进模型**） |
| `eval_pillar_integrated.py` | 检测 + 颜色端到端评估（1×1 采样窗、分距离/点数） |
| `openpcdet/*.yaml` | OpenPCDet 参考配置（单类、无速度头、ROI 对齐），换到 CUDA 12.x 机器可直接用 |
