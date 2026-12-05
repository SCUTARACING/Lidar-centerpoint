#!/usr/bin/env python3
"""FSG/WEMAS 锥桶材质与 905 nm 回波模型 (REPORT §13).

依据 (用户给定的 FSG 标准件参数, 小锥高 325 mm):

    锥桶垂直分区 (自地面):
      0.000-0.035  m  方形加厚底座 (塑料, 与桶身同材质)
      0.035-0.120  m  下段桶身
      0.120-0.220  m  功能条纹 (宽 0.10 m)
      0.220-0.325  m  上段桶身

    材质反射率 (905 nm, 漫反射近似):
      白色反光条 (蓝/橙桶)  0.85  逆反射, 不做微棱镜增益
      哑光黑条   (黄桶)     0.10  纯漫反射, 无镜面
      塑料桶身   蓝/橙      0.40
      塑料桶身   黄         0.60
      地面/其它             0.03

回波强度:  I = K · ρ · η · (1/R²)      η = 0.75 + 0.25·|cos(入射角)|
SNR 截断:  I 低于 `--drop` 的点直接丢弃 —— 复现"黄桶黑条在 >15 m 回波丢失、
蓝桶白条 >20 m 仍可见"的物理现象。

两种用法:
  * 重新采数时由 `fsds_gen_dataset.py --material fsg` 直接调用 `synth()`。
  * 改造已有数据集 (点云几何不变, 只重算强度并按 SNR 丢点):
      python3 pipeline/cone_material.py --src dataset_fsds_at128_2cls_v2 \
              --dst dataset_fsds_at128_fsg --gain 7000 --drop 2.0
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

H_CONE = 0.325
Z_BASE = 0.035
Z_BAND = (0.120, 0.220)

REFL = {
    "blue":   {"body": 0.40, "band": 0.85},
    "yellow": {"body": 0.60, "band": 0.10},
    "orange": {"body": 0.40, "band": 0.85},
    "ground": {"body": 0.03, "band": 0.03},
}
CLS_NAME = {0: "blue", 1: "yellow", 2: "orange", -1: "ground"}


def region_of(z, band=Z_BAND, base=Z_BASE):
    """0=底座(≤base) 1=下段桶身 2=条纹 3=上段桶身 (返回布尔数组组)."""
    z = np.asarray(z)
    return (z <= base,
            (z > base) & (z < band[0]),
            (z >= band[0]) & (z < band[1]),
            z >= band[1])


def reflectivity(classes, z, band=Z_BAND, base=Z_BASE, spec=None):
    """classes: 0=blue 1=yellow 2=orange -1=ground; 返回逐点反射率."""
    spec = spec or REFL
    cls = np.asarray(classes)
    rho = np.full(len(z), spec["ground"]["body"], np.float32)
    _b, _lo, is_band, _up = region_of(z, band, base)
    for cid, name in CLS_NAME.items():
        if name == "ground":
            continue
        m = cls == cid
        if not m.any():
            continue
        rho[m] = spec[name]["body"]
        rho[m & is_band] = spec[name]["band"]
    return rho


def synth(points_xyz, classes, gain=1200.0, drop=2.5, band=Z_BAND, base=Z_BASE,
          spec=None, rng=None, noise=0.06, clip=255.0, exponent=1.2):
    """返回 (intensity, keep_mask): 逐点强度 + 是否通过 SNR 截断.

    points_xyz: (N,3) 传感器系, 地面 z=0; classes: (N,) 见 reflectivity.

    * 距离衰减 I ∝ 1/R^exponent。`exponent=2` 是纯物理的 1/R²; 实测 AT128 的 intensity
      是**做过距离补偿**的 (0-10 m 中位 41 / 10-20 m 16 / 20-35 m 10, 只有 ~6 倍动态范围),
      纯 1/R² 会把近处锥桶压成饱和 255、远处又过暗, 所以默认 1.2 (按实测标定);
    * SNR 硬截断只作用于**功能条纹**(反射率最低的锥面): 黄桶黑条的回波在 ~16 m 外
      低于噪声底而丢失; 地面点在真实数据 40 m 外仍有微弱回波, 所以只衰减不截断。
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    p = np.asarray(points_xyz, np.float32)
    r = np.linalg.norm(p[:, :2], axis=1)
    r2 = np.maximum(r, 0.5) ** exponent
    cos_el = np.clip(np.abs(p[:, 2]) / np.maximum(np.linalg.norm(p, axis=1), 1e-3), 0.0, 1.0)
    eta = 0.75 + 0.25 * cos_el
    rho = reflectivity(classes, p[:, 2], band, base, spec)
    raw = gain * rho * eta / r2
    is_band = region_of(p[:, 2], band, base)[2]
    keep = ~(is_band & (raw < drop))
    inten = np.clip(raw * (1.0 + rng.normal(0.0, noise, len(raw))), 0.0, clip)
    return inten.astype(np.float32), keep


# ---------------------------------------------------------------- 改造已有数据集
def _labels(path):
    out = []
    for line in open(path):
        q = line.split()
        if len(q) >= 11 and q[0] in ("Cone_Blue", "Cone_Yellow"):
            out.append([float(q[4]), float(q[5]), float(q[6]), float(q[8]), float(q[9]), float(q[10]),
                        0.0 if q[0] == "Cone_Blue" else 1.0])
    return np.asarray(out, np.float32).reshape(-1, 7)


def upsample_band(pts, cls, band=Z_BAND, base=Z_BASE, factor=1.8, rng=None):
    """条纹是一圈"圆柱领", 正对雷达的投影面积比锥面大 -> 回波点更密.

    对已有数据集做近似: 把条纹区的点按 factor 复制一份 (带 1 cm 抖动).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    if factor <= 1.0:
        return pts, cls
    is_band = (cls >= 0) & region_of(pts[:, 2], band, base)[2]
    idx = np.where(is_band)[0]
    if len(idx) == 0:
        return pts, cls
    n = int(len(idx) * (factor - 1.0))
    pick = rng.choice(idx, size=n, replace=True)
    extra = pts[pick].copy()
    extra[:, :2] += rng.normal(0, 0.01, size=(n, 2)).astype(np.float32)
    return np.vstack([pts, extra]), np.r_[cls, cls[pick]]


def rematerialize(src, dst, gain=1200.0, drop=2.5, band=Z_BAND, seed=0, band_factor=1.8,
                  exponent=1.2):
    os.makedirs(os.path.join(dst, "velodyne"), exist_ok=True)
    os.makedirs(os.path.join(dst, "label_2"), exist_ok=True)
    os.makedirs(os.path.join(dst, "meta"), exist_ok=True)
    rng = np.random.default_rng(seed)
    frames = sorted(glob.glob(os.path.join(src, "velodyne", "*.bin")))
    dropped = 0
    relost = 0
    kept_boxes = 0
    for f in frames:
        name = os.path.basename(f)[:-4]
        pts = np.fromfile(f, dtype=np.float32).reshape(-1, 4)
        lab = _labels(os.path.join(src, "label_2", name + ".txt"))
        cls = np.full(len(pts), -1, np.int8)
        for b in lab:
            m = ((np.abs(pts[:, 0] - b[0]) <= 0.14) & (np.abs(pts[:, 1] - b[1]) <= 0.14)
                 & (pts[:, 2] >= 0.01) & (pts[:, 2] <= H_CONE + 0.02))
            cls[m] = int(b[6])
        if band_factor > 1.0:
            xyz, cls = upsample_band(pts[:, :3].copy(), cls, band, Z_BASE, band_factor, rng)
            inten, keep = synth(xyz, cls, gain=gain, drop=drop, band=band, rng=rng,
                                exponent=exponent)
            pts = np.c_[xyz, np.zeros(len(xyz), np.float32)]
        else:
            inten, keep = synth(pts[:, :3], cls, gain=gain, drop=drop, band=band, rng=rng,
                                exponent=exponent)
        dropped += int((~keep).sum())
        out = np.c_[pts[keep, :3], inten[keep]].astype(np.float32)
        lines = []
        for b in lab:
            m = ((np.abs(out[:, 0] - b[0]) <= 0.22) & (np.abs(out[:, 1] - b[1]) <= 0.22)
                 & (out[:, 2] >= 0.01) & (out[:, 2] <= H_CONE + 0.02))
            if m.sum() < 1:
                relost += 1
                continue
            kept_boxes += 1
            cname = "Cone_Yellow" if int(b[6]) == 1 else "Cone_Blue"
            lines.append(f"{cname} -1 -1 -10 {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} 0.0000 "
                         f"{b[3]:.2f} {b[4]:.2f} {b[5]:.2f} -1 -1 -10 -1 -1 -1\n")
        out.tofile(os.path.join(dst, "velodyne", name + ".bin"))
        open(os.path.join(dst, "label_2", name + ".txt"), "w").writelines(lines)
        src_meta = os.path.join(src, "meta", name + ".json")
        if os.path.exists(src_meta):
            meta = json.load(open(src_meta))
            meta["n_points"] = int(len(out))
            meta["n_boxes"] = len(lines)
            json.dump(meta, open(os.path.join(dst, "meta", name + ".json"), "w"))
    stats = {"frames": len(frames), "gain": gain, "drop": drop, "exponent": exponent,
             "band": list(band), "base": Z_BASE, "height": H_CONE,
             "points_dropped": dropped, "labels_removed_no_points": relost,
             "labels_kept": kept_boxes}
    json.dump(stats, open(os.path.join(dst, "material_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset_fsds_at128_2cls_v2")
    ap.add_argument("--dst", default="dataset_fsds_at128_fsg")
    ap.add_argument("--gain", type=float, default=1200.0)
    ap.add_argument("--range-exponent", type=float, default=1.2,
                    help="距离衰减指数: 2.0 = 纯 1/R² (物理), 1.2 = 按 AT128 实测标定")
    ap.add_argument("--drop", type=float, default=2.5,
                    help="条纹的 SNR 截断阈值 (强度计数); 黄桶黑条 ~16 m 外丢失")
    ap.add_argument("--band-density", type=float, default=1.8,
                    help="条纹区点的密度增益 (圆柱领投影面积更大), 1.0 = 不增强")
    ap.add_argument("--band-z0", type=float, default=Z_BAND[0])
    ap.add_argument("--band-z1", type=float, default=Z_BAND[1])
    args = ap.parse_args()
    rematerialize(args.src, args.dst, args.gain, args.drop,
                  (args.band_z0, args.band_z1), band_factor=args.band_density,
                  exponent=args.range_exponent)


if __name__ == "__main__":
    main()
