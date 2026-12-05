#!/usr/bin/env python3
"""fsd_racetrack_dataset -> FSDS 自定义锥桶地图 + 变体 + 可循迹中心线.

数据源 (StarkStrom Augsburg, LGPLv3):
  dataset/cone_map_<i>.yaml   {cone_id: [x, y]}           真实 SLAM 锥桶地图 (精度 0.2-0.3 m)
  dataset/boundaries_<i>.yaml {left: [ids], right: [ids]}  人工标注的左右边界 (保证顺序)

FSDS 通过 `-CustomMapPath=<csv>` 直接按 CSV 生成锥桶世界, 因此我们把
  * 左边界 -> yellow
  * 右边界 -> blue
  * 起终点 -> 2 个大橙锥 (big_orange)
写入 `maps/racetrack_dataset/`.

同时输出每条赛道的:
  * `*.meta.json`          长度/宽度/曲率/锥桶数等
  * `*.centerline.npz`     x, y, yaw, s, width, curvature (循迹控制器用)

复杂度变体 (闭环采集时扩充赛道种类):
  base      原始赛道
  mirror    y 取反 (等价左右翻转)
  wide      两侧各外移 +0.8 m  (高速/宽赛道)
  narrow    两侧各内移 -0.5 m  (窄赛道, 更贴近 FSG 走线)
  chicane   直道上叠加横向正弦偏移, 形成连续 S 弯 (技术型赛道)

用法:
  python3 pipeline/racetrack_maps.py --src fsd_racetrack_dataset/dataset --out maps/racetrack_dataset
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np
import yaml


# ---------------------------------------------------------------- geometry
def resample_polyline(pts, step=0.5):
    """按弧长等距重采样一条折线 (包含首尾)."""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = max(2, int(round(total / step)) + 1)
    si = np.linspace(0.0, total, n)
    x = np.interp(si, s, pts[:, 0])
    y = np.interp(si, s, pts[:, 1])
    return np.c_[x, y], si


def project_to_polyline(P, A, B):
    """把点投影到折线 (A,B 为线段端点), 返回 (距离, 投影点)."""
    AB = B - A
    L2 = (AB ** 2).sum(1)
    L2[L2 < 1e-9] = 1e-9
    AP = P[:, None, :] - A[None, :, :]
    t = np.clip((AP * AB[None]).sum(-1) / L2[None], 0, 1)
    C = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(P[:, None, :] - C, axis=-1)
    j = d.argmin(1)
    return d[np.arange(len(P)), j], C[np.arange(len(P)), j]


def smooth_closed(pts, k=9):
    """闭合折线的滑动平均 (圆周), 去 SLAM 抖动, 保证可跟踪."""
    if len(pts) < k:
        return pts
    ker = np.ones(k) / k
    out = np.empty_like(pts)
    for d in range(2):
        col = pts[:, d]
        out[:, d] = np.convolve(np.r_[col[-k:], col, col[:k]], ker, mode="same")[k:-k]
    return out


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def centerline_from_boundaries(L, R):
    """左边界点向"右边界折线"作垂足配对: 中点即中心线, 垂距即赛道宽度.

    两份边界列表的起点/方向/锥桶间距并不一致 (SLAM 建图 + 人工标注),
    所以不能用下标直接配对; 用最近点投影对左右边界做几何匹配。
    """
    A, B = R[:-1], R[1:]
    proj_width, proj_pt = project_to_polyline(L, A, B)
    keep = proj_width < 12.0
    Lk, Pk, Wk = L[keep], proj_pt[keep], proj_width[keep]
    mid = 0.5 * (Lk + Pk)
    # 按左边界顺序就是沿赛道顺序; 去掉重复点后重采样
    step = np.linalg.norm(np.diff(mid, axis=0), axis=1)
    if len(mid) < 8 or step.sum() < 20:
        raise RuntimeError("boundary pairing failed")
    # 反投影弧长 -> 等距 0.5 m
    s_raw = np.r_[0, np.cumsum(step)]
    n = max(8, int(round(s_raw[-1] / 0.5)) + 1)
    si = np.linspace(0, s_raw[-1], n)
    mid = np.c_[np.interp(si, s_raw, mid[:, 0]), np.interp(si, s_raw, mid[:, 1])]
    width = np.interp(si, s_raw, Wk)
    mid = smooth_closed(mid)
    d = np.roll(mid, -3, axis=0) - np.roll(mid, 3, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    a, b, c = np.roll(mid, 6, axis=0), mid, np.roll(mid, -6, axis=0)
    ab = np.linalg.norm(b - a, axis=1)
    bc = np.linalg.norm(c - b, axis=1)
    ca = np.linalg.norm(a - c, axis=1)
    area = 0.5 * np.abs(np.cross(b - a, c - a))
    curv = np.where(area > 1e-9, 4 * area / np.maximum(ab * bc * ca, 1e-9), 0.0)
    return {
        "xy": mid, "left": Lk, "right": Pk, "width": width, "yaw": yaw,
        "s": s, "curvature": curv, "align_err": float(np.median(proj_width)),
    }


def offset_boundary(side_pts, center_pts, delta):
    """沿"中心线->边界"方向把边界锥桶整体外移/内移 delta 米."""
    # 对每个边界点找最近中心线点
    d2 = ((side_pts[:, None, :] - center_pts[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(1)
    v = side_pts - center_pts[j]
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    norm[norm < 1e-6] = 1.0
    return side_pts + delta * v / norm


def chicane_shift(center_pts, yaw, s, amp=1.6, wavelength=42.0, gate=1.0):
    """直道段叠加横向正弦偏移 (曲率小的地方), 形成连续 S 弯."""
    curv = np.abs(np.gradient(np.unwrap(yaw), s))
    straight = curv < 0.02
    env = np.clip((0.02 - curv) / 0.02, 0, 1) * straight
    # 平滑包络, 避免突变
    k = 15
    env = np.convolve(np.r_[env[-k:], env, env[:k]], np.ones(k) / k, mode="same")[k:-k]
    lat = amp * np.sin(2 * np.pi * s / wavelength) * env * gate
    n = np.c_[-np.sin(yaw), np.cos(yaw)]
    return center_pts + lat[:, None] * n, lat


# ---------------------------------------------------------------- io
def load_track(src, idx):
    m = yaml.safe_load(open(os.path.join(src, f"cone_map_{idx}.yaml")))
    b = yaml.safe_load(open(os.path.join(src, f"boundaries_{idx}.yaml")))
    P = {int(k): np.array(v, float) for k, v in m.items()}
    L = np.array([P[int(k)] for k in b["left"]], float)
    R = np.array([P[int(k)] for k in b["right"]], float)
    return P, L, R


def write_fsds_csv(path, left, right, extra=()):
    lines = []
    for x, y in left:
        lines.append(f"yellow,{x:.4f},{y:.4f},0.0,0.0,0.0,0.0")
    for x, y in right:
        lines.append(f"blue,{x:.4f},{y:.4f},0.0,0.0,0.0,0.0")
    for tag, x, y in extra:
        lines.append(f"{tag},{x:.4f},{y:.4f},0.0,0.0,0.0,0.0")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="fsd_racetrack_dataset/dataset")
    ap.add_argument("--out", default="maps/racetrack_dataset")
    ap.add_argument("--variants", default="base,mirror,narrow,wide,chicane")
    ap.add_argument("--only", default="", help="逗号分隔的赛道号, 默认全部 1-9")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    want = args.variants.split(",")
    tracks = [int(x) for x in args.only.split(",")] if args.only else list(range(1, 10))
    summary = {}
    for idx in tracks:
        P, L, R = load_track(args.src, idx)
        cl = centerline_from_boundaries(L, R)
        base_mid = cl["xy"]
        width = cl["width"]
        ok = (width > 2.5) & (width < 14.0)
        meta = {
            "source": f"fsd_racetrack_dataset/cone_map_{idx}.yaml",
            "track_id": idx,
            "cones_total": len(P),
            "left_cones": len(L), "right_cones": len(R),
            "length_m": round(float(cl["s"][-1]), 2),
            "width_median": round(float(np.median(width)), 3),
            "width_min": round(float(width.min()), 3),
            "width_max": round(float(width.max()), 3),
            "alignment_err": round(float(cl["align_err"]), 3),
            "min_radius_m": round(float(1.0 / max(np.percentile(cl["curvature"], 95), 1e-6)), 2),
            "valid_fraction": round(float(ok.mean()), 3),
            "variants": {},
        }
        for var in want:
            if var == "base":
                Lv, Rv, mid, yaw = L, R, base_mid, cl["yaw"]
            elif var == "mirror":
                Lv, Rv, mid, yaw = L.copy(), R.copy(), base_mid.copy(), cl["yaw"].copy()
                Lv[:, 1] *= -1
                Rv[:, 1] *= -1
                mid[:, 1] *= -1
                yaw = -yaw
            elif var in ("wide", "narrow"):
                delta = 0.8 if var == "wide" else -0.5
                Lv = offset_boundary(L, base_mid, delta)
                Rv = offset_boundary(R, base_mid, delta)
                clv = centerline_from_boundaries(Lv, Rv)
                mid, yaw = clv["xy"], clv["yaw"]
                if var == "narrow" and np.median(clv["width"]) < 2.6:
                    continue
            elif var == "chicane":
                mid = base_mid.copy()
                mid, lat = chicane_shift(mid, cl["yaw"], cl["s"])
                shift = mid - base_mid
                # 每个边界锥桶按其最近中心线点的偏移量平移, 保持"中心线两侧等宽"
                def _shift_side(side):
                    d2 = ((side[:, None, :] - base_mid[None, :, :]) ** 2).sum(-1)
                    j = d2.argmin(1)
                    return side + shift[j]
                Lv = _shift_side(L)
                Rv = _shift_side(R)
                yaw = cl["yaw"].copy()
            else:
                continue

            name = f"track{idx}" + ("" if var == "base" else f"_{var}")
            # 起终点大橙锥: 沿起始点法向两侧
            y0 = yaw[0]
            nvec = np.array([-math.sin(y0), math.cos(y0)])
            half = np.median(width) / 2 + 0.9
            gates = [("big_orange", *(mid[0] + nvec * half)), ("big_orange", *(mid[0] - nvec * half))]
            write_fsds_csv(os.path.join(args.out, name + ".csv"), Lv, Rv, gates)
            np.savez(
                os.path.join(args.out, name + ".centerline.npz"),
                xy=mid.astype(np.float32), yaw=yaw.astype(np.float32),
                s=np.cumsum(np.r_[0, np.linalg.norm(np.diff(mid, axis=0), axis=1)]).astype(np.float32),
                width=np.median(width) * np.ones(len(mid), np.float32),
                curvature=cl["curvature"].astype(np.float32),
            )
            meta["variants"][var] = {
                "file": name + ".csv",
                "cones": int(len(Lv) + len(Rv) + 2),
                "centerline_pts": int(len(mid)),
            }
        json.dump(meta, open(os.path.join(args.out, f"track{idx}.meta.json"), "w"), indent=1, ensure_ascii=False)
        summary[f"track{idx}"] = meta
        print(f"[track{idx}] cones={len(P)} L={len(L)} R={len(R)} len={meta['length_m']}m "
              f"width={meta['width_median']}m variants={list(meta['variants'])}")

    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    n = sum(len(v["variants"]) for v in summary.values())
    print(f"[done] {len(summary)} tracks, {n} map variants -> {args.out}")


if __name__ == "__main__":
    main()
