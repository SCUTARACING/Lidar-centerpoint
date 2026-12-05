# FSD Racetrack Dataset → FSDS 自定义赛道

数据源：<https://github.com/iv461/fsd_racetrack_dataset>（StarkStrom Augsburg，
LGPLv3；9 条真实赛道，SLAM 锥桶地图 + 人工标注左右边界，位置精度 0.2–0.3 m）。

代码：`pipeline/racetrack_maps.py`

## 1. 原始格式

```yaml
# dataset/cone_map_3.yaml        每个锥桶: id -> [x, y] (m)
52: [15.770, 24.090]
...
# dataset/boundaries_3.yaml      左右边界 = 锥桶 id 的有序列表
left:  [52, 53, ...]
right: [ ... ]
```

注意：`left/right` 两个列表的**起点、方向、锥桶间距都不一致**（SLAM 建图 + 人工标注），
不能按下标直接配对（实测下标配对的宽度中位数会被放大到 5–12 m）。

## 2. 配对与中心线

对每个左边界锥桶 `L_i`，向**右边界折线**做最近点投影，得到垂足 `P_i`：

* 中心线 `C_i = (L_i + P_i) / 2`
* 赛道宽度 `W_i = |L_i − P_i|`（实测中位数 3.3–4.2 m，符合 FSG 赛道）
* 投影距离 > 12 m 的点视为异常并丢弃

然后用弧长等距（0.5 m）重采样、圆周滑动平均去抖，得到可跟踪的中心线
（闭合间隙 0.3–0.9 m）。曲率用三点圆估计，最小半径 4.3–7.2 m，低速可通行。

产物：

```
maps/racetrack_dataset/
├── trackN.csv                     # FSDS 自定义地图 (yellow=左, blue=右, 起点 2 个大橙锥)
├── trackN.centerline.npz          # x,y,yaw,s,width,curvature (循迹/布点用)
├── trackN.meta.json               # 长度/宽度/锥桶数/变体列表
└── summary.json
```

## 3. 复杂度变体

| 变体 | 做法 | 目的 |
|---|---|---|
| `base` | 原始赛道 | 真实几何 |
| `mirror` | y → −y | 左右翻转，等价增广，改变弯向 |
| `wide` | 左右边界沿法向外移 +0.8 m | 高速赛道，横向偏移更大 |
| `narrow` | 内移 −0.5 m（宽度 <2.6 m 时跳过） | 窄赛道，贴近 FSG 走线 |
| `chicane` | 直道段（曲率 < 0.02）叠加横向正弦偏移（幅值 1.6 m、波长 42 m），边界锥桶跟随平移 | 增加连续 S 弯，提高技术难度 |

9 条赛道共生成 **41 个地图变体**（base 9、mirror 9、wide 9、chicane 9、narrow 5）。
实际用于采数的是 26 个：base 9 + mirror 9 + chicane 5 + wide 3，
每条赛道覆盖整圈（base 180 个位姿，变体 110 个）。

`assets/tracks_overview.png` 是 9 条基础赛道的总览。

## 4. FSDS 加载与坐标约定

```bash
cd install
./FSDS.sh -CustomMapPath="$PWD/../maps/racetrack_dataset/track3.csv" \
          -settings "$PWD/settings_at128.json" -windowed -vulkan
```

* CSV 列：`tag,x,y,direction,x_variance,y_variance,xy_covariance`
* 自定义地图加载器会做一次 y 镜像；**标签生成用同一张 CSV 的坐标 + 雷达位姿反算**，
  所以镜像不影响标注正确性（相当于多了一次左右翻转域增强）。
* 起终点用两个 `big_orange` 大锥桶标出；它们**不进入 `Cone` 标签**。
* 地图里的 `left` 映射为 `yellow`、`right` 映射为 `blue`，与 FSG 惯例一致；
  单类模型仍按 1 类训练。

## 5. 校验

* 9 条赛道全部被 FSDS 成功加载（`assets/logs/collect/*.log` 里有 `Loading file`）；
* 中心线闭合、曲率、宽度统计见 `maps/racetrack_dataset/summary.json`；
* 每帧标注的锥桶都与点云对齐（26 个地图、3490 帧全部通过逐框点数检查，
  见 `assets/dataset_stats.json`）。
