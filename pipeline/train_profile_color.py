#!/usr/bin/env python3
"""训练"沿高度分层强度剖面"颜色分类器（REPORT §24）.

特征：每锥桶按 z 均分 N 层，归一化平均强度 + 点数 → 2N 维 → MLP。
数据：v3b 使用的同一批（仿真 tall + 真实 kitti），真实权重 1.5。
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.gpu import resolve_device
from pipeline.profile_color import ProfileColorNet, cone_profile
from pipeline.scn_centerpoint import read_cone_labels
from pipeline.train_scn import build_items


def collect(items, n=10, radius=0.25):
    X, Y, R, N = [], [], [], []
    for it in items:
        pts = np.fromfile(it[0], np.float32).reshape(-1, 4)
        boxes, cls = read_cone_labels(it[1], with_cls=True)
        for k in range(len(boxes)):
            f = cone_profile(pts, boxes[k], n, radius)
            if f is None:
                continue
            X.append(f)
            Y.append(int(cls[k]))
            R.append(float(np.hypot(boxes[k, 0], boxes[k, 1])))
            d = np.hypot(pts[:, 0] - boxes[k, 0], pts[:, 1] - boxes[k, 1])
            N.append(int(((d < radius) & (pts[:, 2] > -0.1) & (pts[:, 2] < 0.6)).sum()))
    return (np.array(X, np.float32), np.array(Y, np.int64),
            np.array(R, np.float32), np.array(N, np.int32))


def stats(pred, y, r, n):
    out, pts = {}, {}
    for b, m in (("0-10", r < 10), ("10-20", (r >= 10) & (r < 20)),
                 ("20-35", (r >= 20) & (r < 35)), ("35+", r >= 35)):
        if m.sum(): out[b] = round(float((pred[m] == y[m]).mean()), 3)
    for b, m in (("<5", n < 5), ("5-15", (n >= 5) & (n <= 15)), (">15", n > 15)):
        if m.sum(): pts[b] = round(float((pred[m] == y[m]).mean()), 3)
    return out, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default="dataset_fsds_at128_tall")
    ap.add_argument("--real-root", default="dataset_kitti")
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--out", default="runs/profile_color")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = f"cuda:{resolve_device(args.device, require_spconv=False)}"

    train_items, val_items = build_items(real_root=args.real_root, sim_root=args.sim_root)
    sim_val = [it for it in val_items if it[2]["src"] == "sim"]
    real_val = [it for it in val_items if it[2]["src"] == "real"]
    cache = os.path.join(args.out, "features.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        X, Y = d["X"], d["Y"]
        Xs, Ys, Rs, Ns = d["Xs"], d["Ys"], d["Rs"], d["Ns"]
        Xr, Yr, Rr, Nr = d["Xr"], d["Yr"], d["Rr"], d["Nr"]
    else:
        X, Y, _, _ = collect(train_items, args.n_layers, args.radius)
        Xs, Ys, Rs, Ns = collect(sim_val, args.n_layers, args.radius)
        Xr, Yr, Rr, Nr = collect(real_val, args.n_layers, args.radius)
        np.savez(cache, X=X, Y=Y, Xs=Xs, Ys=Ys, Rs=Rs, Ns=Ns, Xr=Xr, Yr=Yr, Rr=Rr, Nr=Nr)
    print(f"[samples] train={len(Y)} sim_val={len(Ys)} real_val={len(Yr)} n_layers={args.n_layers}",
          flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-6
    net = ProfileColorNet(args.n_layers, 64, 2).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-3)
    Xt = torch.from_numpy((X - mu) / sd).to(dev)
    Yt = torch.from_numpy(Y).to(dev)
    best = -1.0
    for ep in range(1, args.epochs + 1):
        net.train()
        logits = net(Xt + torch.randn_like(Xt) * 0.03)
        loss = F.cross_entropy(logits, Yt)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == args.epochs:
            net.eval()
            with torch.no_grad():
                ps = net(torch.from_numpy((Xs - mu) / sd).to(dev)).argmax(1).cpu().numpy()
                pr = net(torch.from_numpy((Xr - mu) / sd).to(dev)).argmax(1).cpu().numpy()
            acc_s, acc_r = float((ps == Ys).mean()), float((pr == Yr).mean())
            bs, bp = stats(pr, Yr, Rr, Nr)
            print(f"[ep {ep:03d}] loss={float(loss):.3f} sim={acc_s:.3f} real={acc_r:.3f} {bs} pts={bp}",
                  flush=True)
            if acc_r > best:
                best = acc_r
                torch.save({"profile_color": net.state_dict(), "mu": mu, "sd": sd,
                            "n_layers": args.n_layers, "radius": args.radius,
                            "epoch": ep, "metrics": {"sim": acc_s, "real": acc_r}},
                           os.path.join(args.out, "best.pth"))
    json.dump({"best_real": best, "args": vars(args)},
              open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print(f"[done] best real={best:.3f} -> {args.out}/best.pth")


if __name__ == "__main__":
    main()
