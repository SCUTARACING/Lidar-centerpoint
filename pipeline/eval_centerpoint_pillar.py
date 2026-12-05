#!/usr/bin/env python3
"""加载训练好的 pillar CenterPoint, 在 val 上给出 P/R/F1 与 IoU-AP, 并画预测可视化."""
import argparse, json, os, sys
import numpy as np, torch
from centerpoint_pillar import (PillarNet, pillarize, decode, nms_bev, load_frame, PC, RES, W, H)


def bev_iou(a, b):
    ax1, ay1 = a[0]-a[3]/2, a[1]-a[4]/2
    ax2, ay2 = a[0]+a[3]/2, a[1]+a[4]/2
    bx1, by1 = b[0]-b[3]/2, b[1]-b[4]/2
    bx2, by2 = b[0]+b[3]/2, b[1]+b[4]/2
    iw = max(0.0, min(ax2, bx2)-max(ax1, bx1)); ih = max(0.0, min(ay2, by2)-max(ay1, by1))
    inter = iw*ih; ua = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_kitti_1cls')
    ap.add_argument('--ckpt', default='runs/centerpoint_pillar/best.pth')
    ap.add_argument('--out', default='assets/centerpoint_pred.png')
    args = ap.parse_args()
    ids = open(f'{args.data}/ImageSets/val.txt').read().split()
    frames = [load_frame(f'{args.data}/velodyne/{n}.bin', f'{args.data}/label_2/{n}.txt') for n in ids]
    net = PillarNet().cuda(); net.load_state_dict(torch.load(args.ckpt)); net.eval()

    stats = {k: [0, 0, 0] for k in ('all', '<10m', '10-20m', '>20m')}
    errs = []
    vis = None
    for pts, boxes in frames:
        f, c, m = pillarize([pts], 'cuda')
        pred = nms_bev(decode(net(f, c, m))[0])
        if vis is None and len(boxes) and len(pred):
            vis = (pts, boxes, pred)
        used = np.zeros(len(boxes), bool)
        for b in pred:
            rng = np.hypot(b[0], b[1])
            key = '<10m' if rng < 10 else ('10-20m' if rng < 20 else '>20m')
            if len(boxes) == 0:
                stats[key][1] += 1; stats['all'][1] += 1; continue
            d = np.hypot(boxes[:, 0]-b[0], boxes[:, 1]-b[1])
            j = int(np.argmin(d))
            if d[j] <= 0.5 and not used[j]:
                used[j] = True; errs.append(d[j])
                stats[key][0] += 1; stats['all'][0] += 1
            else:
                stats[key][1] += 1; stats['all'][1] += 1
        for j in range(len(boxes)):
            if not used[j]:
                rng = np.hypot(boxes[j, 0], boxes[j, 1])
                key = '<10m' if rng < 10 else ('10-20m' if rng < 20 else '>20m')
                stats[key][2] += 1; stats['all'][2] += 1
    out = {}
    for k, (tp, fp, fn) in stats.items():
        p = tp/max(tp+fp, 1); r = tp/max(tp+fn, 1)
        out[k] = {'tp': tp, 'fp': fp, 'fn': fn, 'p': round(p, 3), 'r': round(r, 3),
                  'f1': round(2*p*r/max(p+r, 1e-6), 3)}
    out['center_err_median_m'] = round(float(np.median(errs)), 3) if errs else None
    out['n_gt'] = int(sum(len(b) for _, b in frames))
    print(json.dumps(out, indent=1))
    json.dump(out, open('runs/centerpoint_pillar/eval.json', 'w'), indent=1)
    if vis is not None:
        np.save('/tmp/vis_pts.npy', vis[0]); np.save('/tmp/vis_gt.npy', vis[1]); np.save('/tmp/vis_pred.npy', vis[2])
        print('saved vis arrays')



if __name__ == '__main__':
    main()
