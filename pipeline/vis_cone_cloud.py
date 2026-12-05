#!/usr/bin/env python3
"""蓝/黄锥桶雷达点云的 3D 可视化 (REPORT §12.6).

把若干个"近处（4-12 m）、点足够多"的锥桶点云对齐到锥桶自身坐标系
（原点 = 锥桶中心，z = 离地高度），按**强度**着色叠在一起画出来：
同一类的锥桶形状/回波位置一致，叠起来就能直接看出"蓝锥亮、黄锥暗"以及形状差异。

产出:
  * assets/cone_cloud_3d.png   四联图：真实/仿真 × 蓝/黄，强度色标统一 0-80
  * assets/cone_cloud_3d.html  自包含交互查看器（拖拽旋转、滚轮缩放、切换数据集）

用法:
  python3 pipeline/vis_cone_cloud.py \
      --real dataset_kitti --sim dataset_fsds_at128_2cls_v2 \
      --out-png assets/cone_cloud_3d.png --out-html assets/cone_cloud_3d.html
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

BAND = (4.0, 12.0)
RADIUS = 0.14          # 取锥桶框附近 (m): 0.23 框 + 一点裕量, 避免把地面点算进来
ZRANGE = (0.03, 0.42)
VMIN, VMAX = 0.0, 80.0
CLS = {"Cone_Blue": 0, "Cone_Yellow": 1}


def read_boxes(path):
    out = []
    for line in open(path):
        q = line.split()
        if len(q) < 11 or q[0] not in CLS:
            continue
        out.append((q[0], float(q[4]), float(q[5]), float(q[8]), float(q[9])))
    return out


def collect(root, per_class=8, seed=0, max_frames=400):
    """返回 {cls: (N,4) [dx,dy,z,intensity], meta}."""
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, "label_2", "*.txt")))
    if max_frames:
        names = names[:max_frames]
    rng = np.random.default_rng(seed)
    cand = {k: [] for k in CLS}
    for n in names:
        b = os.path.join(root, "velodyne", n + ".bin")
        if not os.path.exists(b):
            continue
        pts = np.fromfile(b, dtype=np.float32).reshape(-1, 4)
        if len(pts) < 1000:
            continue
        for cls, x, y, dx, dy in read_boxes(os.path.join(root, "label_2", n + ".txt")):
            r = float(np.hypot(x, y))
            if not (BAND[0] <= r < BAND[1]):
                continue
            m = ((np.abs(pts[:, 0] - x) <= RADIUS) & (np.abs(pts[:, 1] - y) <= RADIUS)
                 & (pts[:, 2] >= ZRANGE[0]) & (pts[:, 2] <= ZRANGE[1]))
            if m.sum() < 8:
                continue
            sub = pts[m].copy()
            sub[:, 0] -= x
            sub[:, 1] -= y
            cand[cls].append(sub)
    out, meta = {}, {}
    for cls, lst in cand.items():
        if not lst:
            continue
        idx = rng.choice(len(lst), size=min(per_class, len(lst)), replace=False)
        arr = np.concatenate([lst[i] for i in idx], 0)
        out[cls] = arr
        meta[cls] = {"cones": len(idx), "points": int(len(arr)),
                     "i_med": float(np.median(arr[:, 3])),
                     "npts_per_cone": float(np.mean([len(lst[i]) for i in idx]))}
    return out, meta


def _box(ax, dx=0.23, dy=0.23, dz=0.33, color="k"):
    for z in (0.0, dz / 2):
        xs = [-dx / 2, dx / 2, dx / 2, -dx / 2, -dx / 2]
        ys = [-dy / 2, -dy / 2, dy / 2, dy / 2, -dy / 2]
        ax.plot(xs, ys, [z] * 5, color=color, lw=0.8, alpha=0.6)
    for sx in (-dx / 2, dx / 2):
        for sy in (-dy / 2, dy / 2):
            ax.plot([sx, sx], [sy, sy], [0, dz / 2], color=color, lw=0.8, alpha=0.6)


def plot_png(real, sim, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    fig = plt.figure(figsize=(11, 9))
    rows = [("real", real), ("sim", sim)]
    cols = ["Cone_Blue", "Cone_Yellow"]
    for i, (rname, data) in enumerate(rows):
        for j, cls in enumerate(cols):
            ax = fig.add_subplot(2, 2, i * 2 + j + 1, projection="3d")
            d = data[0].get(cls)
            if d is None or len(d) == 0:
                ax.set_title(f"{rname} {cls} (无数据)")
                continue
            sc = ax.scatter(d[:, 0], d[:, 1], d[:, 2], c=np.clip(d[:, 3], VMIN, VMAX),
                            cmap="viridis", vmin=VMIN, vmax=VMAX, s=3, alpha=0.55, linewidths=0)
            _box(ax)
            m = data[1][cls]
            ax.set_title(f"{rname} {cls.split('_')[1].lower()}  median i={m['i_med']:.0f}  "
                         f"({m['cones']} cones / {m['npts_per_cone']:.0f} pts each)", fontsize=9)
            ax.set_xlim(-0.2, 0.2)
            ax.set_ylim(-0.2, 0.2)
            ax.set_zlim(0.0, 0.36)
            ax.set_box_aspect((1, 1, 0.9))
            ax.set_xlabel("dx (m)", fontsize=7)
            ax.set_ylabel("dy (m)", fontsize=7)
            ax.set_zlabel("z above ground (m)", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.view_init(elev=18, azim=-60)
            if i == 0 and j == 0:
                cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
                cb = fig.colorbar(sc, cax=cax)
                cb.set_label("intensity", fontsize=8)
                cb.ax.tick_params(labelsize=7)
    fig.suptitle("cone point clouds aligned to cone frame (4-12 m, colour = intensity)", fontsize=11)
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[png] {out}")


HTML = """<!doctype html>
<html lang="zh"><meta charset="utf-8"><title>cone cloud 3d</title>
<style>
 body{margin:0;background:#0d0d0f;color:#ddd;font:13px/1.5 system-ui,sans-serif}
 #wrap{display:flex;flex-direction:column;height:100vh}
 #bar{padding:8px 12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;background:#1b1b1e}
 button{background:#2a2a2e;color:#ddd;border:1px solid #444;border-radius:4px;padding:4px 10px;cursor:pointer}
 button.on{background:#3a6ea5;border-color:#3a6ea5;color:#fff}
 canvas{flex:1;display:block;cursor:grab}
 #hint{opacity:.65}
 .lg{display:inline-flex;align-items:center;gap:4px}
</style>
<div id="wrap"><div id="bar">
 <b>锥桶点云 3D</b><span id="hint">拖拽旋转 · 滚轮缩放 · 右键平移</span>
 <span id="tabs"></span>
 <label class="lg"><input type="checkbox" id="box" checked> 锥桶框</label>
 <label class="lg"><input type="checkbox" id="ground" checked> 地面/参考线</label>
 <span id="stat" style="opacity:.8"></span>
</div><canvas id="cv"></canvas></div>
<script>
const PTS = __PTS__, BOX = __BOX__, META = __META__;
const tabs = Object.keys(PTS);
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const tabBox = document.getElementById('tabs');
let cur = tabs[0], yaw = -0.9, pitch = 0.35, zoom = 1, panx = 0, pany = 0;
let drag = 0, lx = 0, ly = 0;
tabs.forEach(k => { const b = document.createElement('button'); b.textContent = k;
  b.onclick = () => { cur = k; location.hash = encodeURIComponent(k); resetView(); };
  tabBox.appendChild(b); });
(function(){ const h = decodeURIComponent((location.hash||'').slice(1)); if (PTS[h]) cur = h; })();
const cb = document.getElementById('box'), cg = document.getElementById('ground');
cb.onchange = paint; cg.onchange = paint;
const CSSB = '#3b7dd8', CSSY = '#e8c22a';
let yaw0 = -0.9, pitch0 = 0.35, zoom0 = 1;
function resetView(){ const m = META[cur] || {};
  yaw = (m.yaw === undefined ? -0.9 : m.yaw);
  pitch = (m.pitch === undefined ? 0.35 : m.pitch);
  zoom = 1; panx = pany = 0; paint(); }
const S = [[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]];
function viridis(t){
  t = Math.max(0, Math.min(1, t)); const f = t*(S.length-1), i = Math.floor(f), r = f-i;
  const a = S[i], b = S[Math.min(i+1, S.length-1)];
  return `rgb(${a[0]+(b[0]-a[0])*r|0},${a[1]+(b[1]-a[1])*r|0},${a[2]+(b[2]-a[2])*r|0})`;
}
function projected(p, w, h){
  const m = META[cur] || {center:[0,0,0.17], range:0.5};
  let x = p[0]-m.center[0], y = p[1]-m.center[1], z = p[2]-m.center[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy*x - sy*y, y1 = sy*x + cy*y;
  const depth = y1*cp - z*sp;          // 进入屏幕方向
  const vert  = y1*sp + z*cp;          // 屏幕竖直方向
  const k = Math.min(w, h)/(2*m.range) * zoom;
  return [w/2 + panx + x1*k, h/2 + pany - vert*k, depth];
}
function seg(a, b, col, lw){
  ctx.strokeStyle = col; ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}
function paint(){
  const w = cv.width = cv.clientWidth, h = cv.height = cv.clientHeight;
  ctx.fillStyle = '#0d0d0f'; ctx.fillRect(0, 0, w, h);
  [...tabBox.children].forEach(b => b.classList.toggle('on', b.textContent === cur));
  const d = PTS[cur] || [];
  const scene = cur.indexOf('scene') === 0;
  if (cg.checked){
    if (scene){  // 10 m 栅格, z=0
      const m = META[cur] || {center:[0,0,0], range:16};
      const c = m.center, R = m.range;
      for (let g = -R; g <= R; g += 5){
        seg(projected([c[0]+g, c[1]-R, 0], w, h), projected([c[0]+g, c[1]+R, 0], w, h), '#242428', 1);
        seg(projected([c[0]-R, c[1]+g, 0], w, h), projected([c[0]+R, c[1]+g, 0], w, h), '#242428', 1);
      }
      seg(projected([0,0,0],w,h), projected([6,0,0],w,h), '#666', 2);   // 车辆朝向
    } else {     // 锥桶局部: 地面 + 0.115 m 参考方框投影
      for (let i = -3; i <= 3; i++){
        seg(projected([i*0.1,-0.3,0],w,h), projected([i*0.1,0.3,0],w,h), '#2a2a2e', 1);
        seg(projected([-0.3,i*0.1,0],w,h), projected([0.3,i*0.1,0],w,h), '#2a2a2e', 1);
      }
    }
  }
  if (cb.checked){
    const dz = 0.33, dx = 0.115, dy = 0.115;
    const list = scene ? (BOX[cur] || []) : [{c:'b', x:0, y:0}];
    for (const b of list){
      const col = b.c === 'y' ? CSSY : (b.c === 'b' ? CSSB : '#888');
      const x0 = b.x, y0 = b.y, z1 = b.zh || dz;
      const C = [[x0-dx,y0-dy,0],[x0+dx,y0-dy,0],[x0+dx,y0+dy,0],[x0-dx,y0+dy,0],
                 [x0-dx,y0-dy,z1],[x0+dx,y0-dy,z1],[x0+dx,y0+dy,z1],[x0-dx,y0+dy,z1]].map(p=>projected(p,w,h));
      [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
        .forEach(([a,b2]) => seg(C[a], C[b2], col, scene ? 1.6 : 1));
      if (scene){ const q = projected([x0, y0, 0.02], w, h);
        ctx.fillStyle = col; ctx.fillRect(q[0]-1.5, q[1]-1.5, 3, 3); }
    }
  }
  const pts = d.map(p => { const q = projected(p, w, h); return [q[0], q[1], q[2], p[3], p[2]]; });
  pts.sort((a,b) => a[2]-b[2]);
  const kbase = Math.min(w,h)/(2*((META[cur]||{range:0.5}).range)) * zoom;
  for (const p of pts){
    // 场景模式: 地面压暗, 离地点统一用亮色 (强度色标留给锥桶局部四个 tab)
    ctx.fillStyle = scene ? (p[4] < 0.03 ? '#232327' : '#ffb347') : viridis(p[3]/80);
    const r = scene ? Math.max(1.6, Math.min(3.0, kbase*0.075))
                    : Math.max(1.6, Math.min(6.0, kbase*0.0025));
    ctx.fillRect(p[0]-r/2, p[1]-r/2, r, r);
  }
  const gx = w-150, gy = h-24;
  const g = ctx.createLinearGradient(gx, gy, gx+130, gy);
  for (let i = 0; i <= 10; i++) g.addColorStop(i/10, viridis(i/10));
  ctx.fillStyle = g; ctx.fillRect(gx, gy, 130, 10);
  ctx.fillStyle = '#bbb'; ctx.font = '11px system-ui';
  ctx.fillText('intensity 0', gx, gy-6); ctx.fillText('80', gx+116, gy-6);
  document.getElementById('stat').textContent =
    cur + ' · ' + d.length + ' pts · yaw ' + yaw.toFixed(2) + ' pitch ' + pitch.toFixed(2);
}
cv.addEventListener('mousedown', e => { drag = e.button === 2 ? 2 : 1; lx = e.clientX; ly = e.clientY;
  cv.style.cursor = 'grabbing'; e.preventDefault(); });
window.addEventListener('mouseup', () => { drag = 0; cv.style.cursor = 'grab'; });
window.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('mousemove', e => {
  if (!drag) return;
  if (drag === 1){ yaw += (e.clientX-lx)*0.01; pitch += (e.clientY-ly)*0.01;
    pitch = Math.max(-1.4, Math.min(1.4, pitch)); }
  else { panx += e.clientX-lx; pany += e.clientY-ly; }
  lx = e.clientX; ly = e.clientY; paint();
});
cv.addEventListener('wheel', e => { e.preventDefault(); zoom *= e.deltaY > 0 ? 0.92 : 1.08;
  zoom = Math.max(0.2, Math.min(12, zoom)); paint(); }, {passive:false});
window.addEventListener('resize', paint);
resetView();
</script></html>
"""


def _scene(root, name, stride=4, max_pts=24000):
    """整个场景的点云 (降采样) + 锥桶框 (按类别上色)."""
    b = os.path.join(root, "velodyne", name + ".bin")
    pts = np.fromfile(b, dtype=np.float32).reshape(-1, 4)
    if len(pts) > max_pts:
        pts = pts[:: max(1, len(pts) // max_pts)]
    boxes = []
    for cls, x, y, dx, dy in read_boxes(os.path.join(root, "label_2", name + ".txt")):
        r = float(np.hypot(x, y))
        if r > 60:
            continue
        boxes.append({"c": "b" if CLS[cls] == 0 else "y", "x": round(x, 3),
                      "y": round(y, 3), "zh": 0.33})
    return pts, boxes


def write_html(real, sim, out, real_scene=None, sim_scene=None):
    pts, boxes, meta = {}, {}, {}
    for name, arrs, cls in (("real Blue", real, "Cone_Blue"), ("real Yellow", real, "Cone_Yellow"),
                            ("sim Blue", sim, "Cone_Blue"), ("sim Yellow", sim, "Cone_Yellow")):
        v = arrs.get(cls)
        if v is None or len(v) == 0:
            continue
        pts[name] = [[round(float(x), 4) for x in row] for row in v[:, :4]]
        meta[name] = {"center": [0.0, 0.0, 0.17], "range": 0.42, "yaw": -0.9, "pitch": 0.35}
    for tag, sc in (("scene sim", sim_scene), ("scene real", real_scene)):
        if sc is None:
            continue
        p, bx = sc
        pts[tag] = [[round(float(x), 3) for x in row] for row in p[:, :4]]
        boxes[tag] = bx
        bx_x = np.array([b["x"] for b in bx]) if bx else np.array([0.0])
        bx_y = np.array([b["y"] for b in bx]) if bx else np.array([0.0])
        cx = float(np.clip(np.median(bx_x), 4.0, 25.0))
        cy = float(np.median(bx_y))
        meta[tag] = {"center": [cx, cy, 0.0], "range": 14.0, "yaw": -1.5708, "pitch": 0.7}
    html = HTML.replace("__PTS__", json.dumps(pts, separators=(",", ":")))
    html = html.replace("__BOX__", json.dumps(boxes, separators=(",", ":")))
    html = html.replace("__META__", json.dumps(meta, separators=(",", ":")))
    open(out, "w").write(html)
    print(f"[html] {out}  ({os.path.getsize(out)/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="dataset_kitti")
    ap.add_argument("--sim", default="dataset_fsds_at128_fsg")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--out-png", default="assets/cone_cloud_3d.png")
    ap.add_argument("--out-html", default="assets/cone_cloud_3d.html")
    ap.add_argument("--scene-sim-frame", default="track7_0001")
    ap.add_argument("--scene-real-frame", default="")
    args = ap.parse_args()
    real = collect(args.real, args.per_class, seed=0, max_frames=args.max_frames)
    sim = collect(args.sim, args.per_class, seed=1, max_frames=args.max_frames)
    for name, (arrs, meta) in (("real", real), ("sim", sim)):
        for cls, m in meta.items():
            print(f"[{name}] {cls}: {m['cones']} cones, {m['points']} pts, "
                  f"median i={m['i_med']:.1f}, pts/cone={m['npts_per_cone']:.0f}")
    plot_png(real, sim, args.out_png)
    sim_scene = _scene(args.sim, args.scene_sim_frame) if args.scene_sim_frame else None
    real_scene = _scene(args.real, args.scene_real_frame) if args.scene_real_frame else None
    write_html(real[0], sim[0], args.out_html, real_scene, sim_scene)


if __name__ == "__main__":
    main()
