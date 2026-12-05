# 模型输入 / 输出规范（Pillar 系列 v2c / v3，2026-12-05）

> **此后所有模型改造必须遵守本规范**。任何破坏性改动必须先升版本号、同步更新本文档，
> 并让 `pipeline/check_model_io.py` 通过。参照实现：`runs/pillar_v3b_color`（V3 + 颜色）
> 与 `runs/pillar_v2c_color2`（V1 + 颜色）。

---

## 1. 输入

### 1.1 点云

| 项 | 规范 |
|---|---|
| 类型 | `torch.float32`，形状 `(N, 4)` |
| 列 | `x, y, z, intensity`（米；intensity 为原始回波强度，不做归一化假设） |
| 坐标系 | 车体后轴中心，**x 向前、y 向左、z 向上**（与部署仓库一致） |
| 单位 | 米 |
| 有效性 | 允许含 NaN？**不允许**；调用方先过滤。越界点由模型内部丢弃 |
| ROI | `x ∈ [-0.5, 75.5]`，`y ∈ [-20, 20]`，`z ∈ [-3, 1]`（`CPConfig.pc_range`） |

### 1.2 批处理

模型 forward 签名：

```python
out = net(pts_list, batch_size)          # pts_list: list[tensor (Ni,4)]
```

* `pts_list` 长度 = `batch_size`，每帧点数可不同；
* 帧间**不做** padding；所有张量由模型内部构造；
* 输入点**无需排序**，顺序不影响输出。

---

## 2. 中间表示（实现细节，外部不必依赖，但改动需同步本文档）

| 架构 | 栅格 | 通道 |
|---|---|---|
| **V1 / V2C**（`pillar_centerpoint.py`） | 0.4 m 柱，`100 × 190` | dx, dy, dz, intensity（+ 点数密度通道） |
| **V3**（`pillar_v3.py`） | 0.4 m 柱 + **7 个高度层**（0.00–0.05 … 0.30–0.36 m） | BEV 分支 5 通道；高度分支每层 2 通道（occupancy、平均强度） |

* BEV 栅格方向：`H = 100`（y，-20→20 m），`W = 190`（x，-0.5→75.5 m）；
* 网格索引：`iy = floor((y - y0) / 0.4)`，`ix = floor((x - x0) / 0.4)`；
* 高度层只对 `z ∈ [0, 0.36]` 分层，超出部分不参与高度特征。

---

## 3. 输出（**强制契约**）

forward 返回 `dict[str, tensor]`，所有张量 batch 维一致：

| key | 形状 | dtype | 含义 |
|---|---|---|---|
| `hm` | `(B, 1, 100, 190)` | float32 | 检测中心热图，**sigmoid 前**的 logits |
| `reg` | `(B, 2, 100, 190)` | float32 | 中心亚格偏移，`[0,1)` 量纲（相对 0.4 m 格） |
| `height` | `(B, 1, 100, 190)` | float32 | 中心 z（米，绝对高度） |
| `dim` | `(B, 3, 100, 190)` | float32 | `log(dx, dy, dz)` |
| `rot` | `(B, 2, 100, 190)` | float32 | `(sin θ, cos θ)`，θ 为偏航角 |
| `color_hm` | `(B, 2, 100, 190)` | float32 | **可选**，颜色热图 logits：通道 0 = 蓝，1 = 黄；必须在 0.4 m 分辨率 |

约定：

* `hm` **单类**（`num_classes=1`），类别由颜色头给出；不再用 2 类 `hm` 做颜色；
* `color_hm` 与 `hm` **同分辨率**；颜色头输入是**原始点的强度 BEV**（V3 为 7 通道 0.2 m，
  V2C 同），**不经过检测主干、不回传梯度**——颜色训练不得改动检测权重；
* 所有输出都在 `0.4 m` 分辨率，**不允许**出现 0.2 m / 0.8 m 的混合分辨率输出；
* 未启用颜色头时（`color_classes=0`）**不得**输出 `color_hm` 键。

---

## 4. 解码与后处理（`pipeline/scn_centerpoint.py`）

### 4.1 框解码

```python
vx = voxel_size[0] * out_size_factor      # 0.4
cx = (reg[0] + ix) * vx + pc_range[0]
cy = (reg[1] + iy) * vy + pc_range[1]
cz = height
dx, dy, dz = exp(dim)
yaw = atan2(rot[1], rot[0])
score = sigmoid(hm)
```

### 4.2 框格式（与部署 `DET_CHANNEL=9` 一致）

`[x, y, z, dx, dy, dz, yaw, label, score]`，`label` 恒为 0（单类）；颜色由颜色头另行给出。

### 4.3 后处理

| 步骤 | 值 |
|---|---|
| 热图 sigmoid + 3×3 局部极大 | `decode()` |
| top-k | 100（`topk`） |
| ROI 过滤 | `pc_range` |
| NMS | 中心距 **0.45 m** |
| 每帧上限 | **83**（`nms_post_max_size`） |
| 部署阈值 | V3: 0.20；V2C: 0.35（见 `WEIGHTS.md`，换模型必须重标） |

### 4.4 颜色判定

```python
ix = floor((x - pc_range[0]) / 0.4); iy = floor((y - pc_range[1]) / 0.4)
p = sigmoid(color_hm)[0]                    # (2,H,W)
win = p[:, iy-1:iy+2, ix-1:ix+2].mean((1,2))
label = 0 if win[0] >= win[1] else 1        # 0=蓝, 1=黄
```

* 窗口固定 3×3（±1 格）；不得改成更大窗口（会串到相邻锥桶）；
* 颜色**只用于**已接受的检测框，**不参与** NMS/阈值。

---

## 5. 权重文件格式

```python
torch.save({
  "model":  state_dict,        # 含 color_head.*（若启用）
  "cfg":    {...},             # voxel_size / pc_range / out_size_factor / num_classes /
                               # feature_num / score_threshold / nms_* / pillar_res /
                               # z_bins / color_classes
  "epoch":  int,
  "metrics": {...},
  "args":   {...},
  "backbone": "pillar",
  "arch":   "v1" | "v2" | "v3",   # 建网依据
}, path)
```

* 加载方**必须**以 `arch` 决定模型类、以 `cfg.color_classes` 决定是否带颜色头；
* 兼容旧权重：`load_state_dict(..., strict=False)`，且**跳过 shape 不一致的键**
  （见 `train_pillar.py` 的 init 逻辑）；
* 新模型必须写入 `arch` 与 `color_classes`，否则评测脚本无法建网。

---

## 6. 类与 API 契约

| 类 | 文件 | 构造 | forward |
|---|---|---|---|
| `CenterPointPillar` | `pillar_centerpoint.py` | `(cfg, color_classes=0)` | `(pts_list, B, detach_color=True)` |
| `CenterPointPillarV2` | `pillar_v2.py` | `(cfg)` | 同上 |
| `CenterPointPillarV3` | `pillar_v3.py` | `(cfg)` | 同上 |

所有模型必须：

1. 接受 `list[Tensor(N,4)]` + `int`，返回上表 dict；
2. 在 `eval()` 下**确定性**（同输入同输出，误差 < 1e-4）；
3. 支持 `cpu` 与 `cuda`；
4. 不依赖除 `torch` / `numpy` 以外的 GPU 专用库（**禁止 spconv**，50 系要能跑）。

---

## 7. 改造规则（强制）

| 允许的改动 | 必须做的事 |
|---|---|
| 换主干 / 加分支 / 改损失 | 保持 §3 的键名与形状；不改分辨率 |
| 加新输出（如 `speed_hm`） | 只能在**末尾追加键**，不得改名或改形状；文档登记 |
| 改分辨率 / 改类别数 / 改框格式 | **破坏性**：升 `arch` 版本号（v4…），同步改解码/C++ 契约/本文档 |
| 换颜色头输入 | 允许（如 0.1 m 栅格），但输出必须仍是 `(B,2,100,190)` 且判定流程不变 |
| 改预处理 | 必须保证 §1.1 输入不变；模型内部可自行变换 |

**验收**：每个新模型入库前运行

```bash
python3 pipeline/check_model_io.py --ckpt runs/<新run>/best.pth
```

它会加载权重、跑一条合成点云，逐项检查：输出键/形状/dtype、热图取值范围、
`reg ∈ [0,1]`、颜色通道数、解码框数 ≤ 83、二次前向确定性。
不通过 **不允许** 合入。
