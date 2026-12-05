#!/usr/bin/env python3
"""纯 PyTorch 的 CenterPoint(PointPillars + CenterHead) 训练/评估。

与 1_lidar 里部署的 VoxelNet+SCN 版本同为「BEV 中心点检测」范式：
  pillar 特征 -> BEV 2D backbone -> center heatmap + 中心偏移 + z + 尺寸 + 朝向

用法:
  python pipeline/centerpoint_pillar.py --data dataset_kitti_1cls --epochs 40 --bs 4
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PC = (-0.5, -20.0, 75.5, 20.0)          # 与 centerpoint_trt Params 一致
RES = 0.2
MAXP, MAXPTS = 20000, 16
STRIDE = 1
W = int(round((PC[2]-PC[0])/RES)); H = int(round((PC[3]-PC[1])/RES))
CONE_D = (0.23, 0.23, 0.33)


# ---------------- 数据 ----------------
def load_frame(binp, labp):
    p = np.fromfile(binp, dtype=np.float32).reshape(-1, 4)
    m = ((p[:, 0] >= PC[0]) & (p[:, 0] < PC[2]) & (p[:, 1] >= PC[1]) & (p[:, 1] < PC[3])
         & (p[:, 2] >= -3) & (p[:, 2] < 1))
    p = p[m]
    boxes = []
    for line in open(labp):
        q = line.split()
        if not q:
            continue
        x, y, z = float(q[4]), float(q[5]), float(q[6])
        if PC[0] <= x < PC[2] and PC[1] <= y < PC[3]:
            boxes.append([x, y, z, float(q[8]), float(q[9]), float(q[10]), float(q[7])])
    return p, np.array(boxes, np.float32).reshape(-1, 7)


def pillarize(batch_pts, device):
    """batch_pts: list of (N,4) numpy -> (B,P,M,7) feats, (B,P,2) coords, (B,P) mask, P 按批内最大有效 pillar 数"""
    B = len(batch_pts)
    per = []
    for pts in batch_pts:
        if len(pts) == 0:
            per.append(None); continue
        ix = np.clip(((pts[:, 0] - PC[0]) / RES).astype(np.int64), 0, W - 1)
        iy = np.clip(((pts[:, 1] - PC[1]) / RES).astype(np.int64), 0, H - 1)
        cell = ix * H + iy
        order = np.argsort(cell, kind='stable')
        cell, pts = cell[order], pts[order]
        uniq, start_i, counts = np.unique(cell, return_index=True, return_counts=True)
        if len(uniq) > MAXP:
            sel = np.linspace(0, len(uniq) - 1, MAXP).astype(np.int64)
            uniq, start_i, counts = uniq[sel], start_i[sel], counts[sel]
        pid = np.repeat(np.arange(len(uniq)), counts)
        rank = np.arange(len(cell)) - np.repeat(start_i, counts)
        keep = rank < MAXPTS
        pid, rank, sp = pid[keep], rank[keep], pts[keep]
        # 相对 pillar 中心(格心) 的偏移, 与 PointPillars 一致, 无需 add.at
        cx = (uniq // H) * RES + PC[0] + RES / 2
        cy = (uniq % H) * RES + PC[1] + RES / 2
        d = np.stack([sp[:, 0] - cx[pid], sp[:, 1] - cy[pid], sp[:, 2],
                      sp[:, 3], sp[:, 0], sp[:, 1], sp[:, 2]], 1).astype(np.float32)
        per.append((d, pid, rank, uniq))
    P = max([0] + [len(u) for _, _, _, u in [x for x in per if x is not None]])
    feats = np.zeros((B, P, MAXPTS, 7), np.float32)
    coords = np.zeros((B, P, 2), np.int64)
    mask = np.zeros((B, P), np.float32)
    for b, item in enumerate(per):
        if item is None:
            continue
        d, pid, rank, uniq = item
        feats[b, pid, rank] = d
        coords[b, :len(uniq), 0] = uniq // H
        coords[b, :len(uniq), 1] = uniq % H
        mask[b, :len(uniq)] = 1.0
    return (torch.from_numpy(feats).to(device), torch.from_numpy(coords).to(device),
            torch.from_numpy(mask).to(device))


class PillarNet(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.pfn = nn.Sequential(nn.Linear(7, ch), nn.BatchNorm1d(ch), nn.ReLU(inplace=True),
                                 nn.Linear(ch, ch), nn.BatchNorm1d(ch), nn.ReLU(inplace=True))
        def blk(i, o, s=1):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(blk(ch, 64), blk(64, 64))
        self.b2 = nn.Sequential(blk(64, 128, 2), blk(128, 128))
        self.b3 = nn.Sequential(blk(128, 256, 2), blk(256, 256))
        self.up2 = blk(256, 128)
        self.up1 = blk(128, 64)
        self.head = nn.Sequential(blk(64, 64), nn.Conv2d(64, 1+2+1+3+2, 1))

    def forward(self, feats, coords, mask):
        B, P, M, _ = feats.shape
        x = self.pfn(feats.reshape(B*P*M, 7)).reshape(B, P, M, -1)
        x = (x * mask[:, :, None, None]).max(dim=2).values     # (B,P,C)
        C = x.shape[-1]
        dense = torch.zeros(B, C, W, H, device=x.device, dtype=x.dtype)
        flat = dense.view(B, C, W*H)
        idx = (coords[..., 0]*H + coords[..., 1]).view(B, P, 1).expand(B, P, C)
        flat.scatter_(2, idx.permute(0, 2, 1), x.permute(0, 2, 1))
        x = self.b1(dense)
        s1 = x
        x = self.b2(x)
        s2 = x
        x = self.b3(x)
        x = self.up2(F.interpolate(x, size=s2.shape[-2:], mode='bilinear', align_corners=False)) + s2
        x = self.up1(F.interpolate(x, size=s1.shape[-2:], mode='bilinear', align_corners=False)) + s1
        return self.head(x)


# ---------------- 目标 & 损失 ----------------
def make_targets(boxes, device):
    hm = torch.zeros(1, W, H, device=device)
    off = torch.zeros(2, W, H, device=device)
    zp = torch.zeros(1, W, H, device=device)
    dim = torch.zeros(3, W, H, device=device)
    rot = torch.zeros(2, W, H, device=device)
    msk = torch.zeros(1, W, H, device=device)
    for b in boxes:
        cx, cy = (b[0]-PC[0])/RES, (b[1]-PC[1])/RES
        ix, iy = int(cx), int(cy)
        if not (0 <= ix < W and 0 <= iy < H):
            continue
        hm[0, ix, iy] = 1.0
        off[:, ix, iy] = torch.tensor([cx-ix, cy-iy], device=device)
        zp[0, ix, iy] = float(b[2])
        dim[:, ix, iy] = torch.tensor([float(v) for v in b[3:6]], device=device)
        rot[0, ix, iy] = math.sin(float(b[6])); rot[1, ix, iy] = math.cos(float(b[6]))
        msk[0, ix, iy] = 1.0
    # gaussian 半径 2
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            src = hm[0].roll((dx, dy), (0, 1))
            hm[0] = torch.maximum(hm[0], src*math.exp(-(dx*dx+dy*dy)/(2*1.0**2)))
    return hm, off, zp, dim, rot, msk


def focal_loss(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1-1e-4)
    pos = (gt >= 0.99).float(); neg = 1-pos
    pos_loss = -torch.log(p)*((1-p)**2)*pos
    neg_loss = -torch.log(1-p)*(p**2)*((1-gt)**4)*neg
    return (pos_loss.sum()+neg_loss.sum())/pos.sum().clamp(min=1)


# ---------------- 解码 / 评估 ----------------
@torch.no_grad()
def decode(out, thresh=0.25, topk=100):
    hm = torch.sigmoid(out[:, 0:1])
    pooled = F.max_pool2d(hm, 3, 1, 1)
    peaks = (hm == pooled) & (hm > thresh)
    bs, _, Wg, Hg = hm.shape
    res = []
    for b in range(bs):
        ix, iy = torch.nonzero(peaks[b, 0], as_tuple=True)
        if len(ix) == 0:
            res.append(np.zeros((0, 7), np.float32)); continue
        sc = hm[b, 0, ix, iy]
        o = out[b]
        ox = o[1, ix, iy]; oy = o[2, ix, iy]
        z = o[3, ix, iy]
        dim = torch.stack([o[4, ix, iy], o[5, ix, iy], o[6, ix, iy]], 1)
        r = torch.atan2(o[7, ix, iy], o[8, ix, iy])
        cx = (ix.float()+ox)*RES+PC[0]; cy = (iy.float()+oy)*RES+PC[1]
        boxes = torch.stack([cx, cy, z, dim[:, 0], dim[:, 1], dim[:, 2], r], 1)
        k = min(topk, len(sc))
        top = torch.topk(sc, k).indices
        res.append(torch.cat([boxes[top], sc[top, None]], 1).cpu().numpy())
    return res


def nms_bev(boxes, iou_thr=0.2):
    """在 BEV 上做 greedy NMS. boxes: (N,8) [x,y,z,w,l,h,rot,score]"""
    if len(boxes) == 0:
        return boxes
    import torch, torchvision
    b = torch.from_numpy(boxes[:, :7].astype('float32'))
    sc = torch.from_numpy(boxes[:, 7].astype('float32'))
    xyxy = torch.stack([b[:, 0]-b[:, 3]/2, b[:, 1]-b[:, 4]/2,
                        b[:, 0]+b[:, 3]/2, b[:, 1]+b[:, 4]/2], 1)
    keep = torchvision.ops.nms(xyxy, sc, iou_thr).numpy()
    return boxes[np.sort(keep)]


def evaluate(model, data, device, thr=0.25, dist=0.5):
    model.eval()
    tp = fp = fn = 0
    for pts, boxes in data:
        f, c, m = pillarize([pts], device)
        out = model(f, c, m)
        pred = nms_bev(decode(out, thr)[0])
        if len(boxes) == 0:
            fp += len(pred); continue
        used = np.zeros(len(boxes), bool)
        for b in pred:
            if len(boxes) == 0:
                fp += 1; continue
            dd = np.hypot(boxes[:, 0]-b[0], boxes[:, 1]-b[1])
            j = int(np.argmin(dd))
            if dd[j] <= dist and not used[j]:
                used[j] = True; tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    p = tp/max(tp+fp, 1); r = tp/max(tp+fn, 1)
    return p, r, 2*p*r/max(p+r, 1e-6)


def build(data_dir, split, limit=None):
    out = []
    ids = open(os.path.join(data_dir, 'ImageSets', split+'.txt')).read().split()
    if limit:
        ids = ids[:limit]
    for n in ids:
        out.append(load_frame(os.path.join(data_dir, 'velodyne', n+'.bin'),
                              os.path.join(data_dir, 'label_2', n+'.txt')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset_kitti_1cls')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--limit-train', type=int, default=0)
    ap.add_argument('--epoch-frames', type=int, default=300)
    ap.add_argument('--out', default='runs/centerpoint_pillar')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    dev = 'cuda'
    t0 = time.time()
    tr = build(args.data, 'train', args.limit_train or None)
    va = build(args.data, 'val')
    print(f'[data] train={len(tr)} val={len(va)} load {time.time()-t0:.1f}s', flush=True)

    model = PillarNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    best = -1
    sub = min(len(tr), args.epoch_frames)
    for ep in range(args.epochs):
        model.train(); idx = np.random.choice(len(tr), sub, replace=False); tot = 0.0
        for i in range(0, len(idx), args.bs):
            sel = [tr[j] for j in idx[i:i+args.bs]]
            f, c, m = pillarize([s[0] for s in sel], dev)
            out = model(f, c, m)
            loss = 0.0
            for b in range(len(sel)):
                hm, off, zp, dim, rot, msk = make_targets(sel[b][1], dev)
                loss = loss + focal_loss(out[b:b+1, 0:1], hm[None])
                w = msk[None]
                loss = loss + 5.0*((torch.sigmoid(out[b:b+1, 1:3])-off[None]).abs()*w).sum()/(w.sum()+1e-6)
                loss = loss + 2.0*((torch.sigmoid(out[b:b+1, 3:4])-zp[None]).abs()*w).sum()/(w.sum()+1e-6)
                loss = loss + 2.0*((out[b:b+1, 4:7]-dim[None]).abs()*w).sum()/(w.sum()+1e-6)
                loss = loss + 6.0*((out[b:b+1, 7:9]-rot[None]).abs()*w).sum()/(w.sum()+1e-6)
            loss = loss/len(sel)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)*len(sel)
        sched.step()
        p, r, f1 = evaluate(model, va, dev)
        print(f'[ep {ep+1:2d}] loss={tot/len(tr):.4f} val P={p:.3f} R={r:.3f} F1={f1:.3f} ({time.time()-t0:.0f}s)', flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), os.path.join(args.out, 'best.pth'))
    json.dump({'val_precision': p, 'val_recall': r, 'val_f1': f1, 'best_f1': best,
               'epochs': args.epochs, 'train': len(tr), 'val': len(va)},
              open(os.path.join(args.out, 'result.json'), 'w'), indent=1)
    print(f'[done] best F1={best:.3f}')


if __name__ == '__main__':
    main()
