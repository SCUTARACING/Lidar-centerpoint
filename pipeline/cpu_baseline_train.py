#!/usr/bin/env python3
"""CPU 上的 CenterPoint 风格 BEV 热力图基线 —— 只用于验证"扩充后的数据可学"。

不是仓库里的 TensorRT CenterPoint，也不是 OpenPCDet 实现：
输入 3 通道 BEV（占据/最大高度/平均强度），预测锥桶中心热力图，
用 CenterNet focal loss 训练，中心距离 <0.5 m 视为命中。

用法: python pipeline/cpu_baseline_train.py --epochs 15
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn as nn

PC = (-0.5, -20.0, 75.5, 20.0)
RES = 0.25
W = int(round((PC[2] - PC[0]) / RES))   # 304
H = int(round((PC[3] - PC[1]) / RES))   # 160


def load_bev(bin_path, lab_path):
    p = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    m = ((p[:, 0] >= PC[0]) & (p[:, 0] < PC[2]) & (p[:, 1] >= PC[1]) & (p[:, 1] < PC[3])
         & (p[:, 2] >= -3) & (p[:, 2] < 1))
    p = p[m]
    ix = np.clip(((p[:, 0] - PC[0]) / RES).astype(np.int32), 0, W - 1)
    iy = np.clip(((p[:, 1] - PC[1]) / RES).astype(np.int32), 0, H - 1)
    occ = np.zeros((W, H), np.float32)
    hz = np.full((W, H), -3.0, np.float32)
    it = np.zeros((W, H), np.float32)
    np.add.at(occ, (ix, iy), 1.0)
    np.maximum.at(hz, (ix, iy), p[:, 2])
    np.add.at(it, (ix, iy), p[:, 3] / 255.0)
    it = np.divide(it, np.maximum(occ, 1))
    hz = np.clip((hz + 3.0) / 4.0, 0, 1)
    bev = np.stack([np.clip(occ / 20.0, 0, 1), hz, it], 0)

    hm = np.zeros((W, H), np.float32)
    ctr = []
    for line in open(lab_path):
        q = line.split()
        if not q:
            continue
        x, y = float(q[4]), float(q[5])
        if not (PC[0] <= x < PC[2] and PC[1] <= y < PC[3]):
            continue
        cx, cy = (x - PC[0]) / RES, (y - PC[1]) / RES
        icx, icy = int(cx), int(cy)
        ctr.append((cx, cy))
        r = 3
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                gx, gy = icx + dx, icy + dy
                if 0 <= gx < W and 0 <= gy < H:
                    hm[gx, gy] = max(hm[gx, gy], np.exp(-(dx * dx + dy * dy) / (2 * 1.2 ** 2)))
    return bev, hm, np.array(ctr, np.float32).reshape(-1, 2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.d1 = nn.Sequential(blk(3, 32), blk(32, 32))
        self.d2 = nn.Sequential(nn.MaxPool2d(2), blk(32, 64), blk(64, 64))
        self.d3 = nn.Sequential(nn.MaxPool2d(2), blk(64, 128), blk(128, 128))
        self.u2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), blk(128, 64))
        self.u1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), blk(64, 32))
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        return self.out(self.u1(self.u2(x3)))


def focal_loss(pred_logit, gt):
    pred = torch.sigmoid(pred_logit).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = 1 - pos
    neg_w = torch.pow(1 - gt, 4)
    pos_loss = -torch.log(pred) * torch.pow(1 - pred, 2) * pos
    neg_loss = -torch.log(1 - pred) * torch.pow(pred, 2) * neg_w * neg
    npos = pos.sum().clamp(min=1)
    return (pos_loss.sum() + neg_loss.sum()) / npos


@torch.no_grad()
def evaluate(net, data, thresh=0.3, dist=0.5):
    net.eval()
    tp = fp = fn = 0
    for bev, hm, ctr in data:
        logit = net(torch.from_numpy(bev)[None])
        p = torch.sigmoid(logit)[0, 0].numpy()
        peaks = (p == torch.nn.functional.max_pool2d(torch.from_numpy(p)[None, None], 3, 1, 1)[0, 0].numpy()) & (p > thresh)
        px = np.argwhere(peaks)
        gt = ctr / 1.0  # cell coords
        used = np.zeros(len(gt), bool)
        for a, b in px:
            if len(gt) == 0:
                fp += 1
                continue
            d = np.hypot(gt[:, 0] - b, gt[:, 1] - a) * RES
            j = int(np.argmin(d))
            if d[j] <= dist and not used[j]:
                used[j] = True
                tp += 1
            else:
                fp += 1
        fn += int((~used).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    return prec, rec, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_kitti_1cls")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(16)

    def build(split):
        out = []
        for name in open(os.path.join(args.data, "ImageSets", split + ".txt")).read().split():
            bev, hm, ctr = load_bev(os.path.join(args.data, "velodyne", name + ".bin"),
                                    os.path.join(args.data, "label_2", name + ".txt"))
            out.append((bev, hm, ctr))
        return out

    t0 = time.time()
    tr, va = build("train"), build("val")
    print(f"[data] train={len(tr)} val={len(va)} 预计算 {time.time()-t0:.1f}s", flush=True)

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(tr)
    for ep in range(args.epochs):
        net.train()
        idx = np.random.permutation(n)
        tot = 0.0
        for i in range(0, n, args.bs):
            batch = idx[i:i + args.bs]
            x = torch.from_numpy(np.stack([tr[j][0] for j in batch]))
            y = torch.from_numpy(np.stack([tr[j][1] for j in batch]))[:, None]
            loss = focal_loss(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(batch)
        prec, rec, f1 = evaluate(net, va)
        print(f"[ep {ep+1:2d}] loss={tot/n:.4f}  val P={prec:.3f} R={rec:.3f} F1={f1:.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    json.dump({"frames_train": len(tr), "frames_val": len(va), "epochs": args.epochs,
               "final": {"precision": prec, "recall": rec, "f1": f1}},
              open(os.path.join(args.data, "cpu_baseline_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
