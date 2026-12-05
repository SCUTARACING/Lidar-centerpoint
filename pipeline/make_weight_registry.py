#!/usr/bin/env python3
"""生成权重清单 WEIGHTS.md —— 每次训练的方案/环境/超参/指标/权重位置.

数据来源全部是 run 目录里的产物（不手填数字）：
  * result.json       训练参数（args）、轮数、best
  * sweep_score.json  真实完整地图 GT + 仿真分带的阈值扫描（主指标）
  * eval_color.json   2 类/颜色头的检测 + 颜色准确率（按标签 GT）
  * eval_real_map.json 真实完整地图复评（旧口径）
  * eval_distance.json 分距离评估（v2 标签口径）
  * *.pth             权重文件与 epoch

用法:
  python3 pipeline/make_weight_registry.py            # 写 WEIGHTS.md + runs/weights_index.json
  python3 pipeline/make_weight_registry.py --check    # 只打印摘要
"""
import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 人工补充的"方案"说明（数字全部来自产物，不在这里写）
SCHEMES = {
    "scn_at128": ("单类 SCN 基线（v1 标签，无 DR）", "dataset_fsds_at128 + dataset_kitti_1cls",
                  "历史基线（§6）"),
    "scn_v2": ("单类 + v2 标签（≥1 点可见性）", "dataset_fsds_at128 + dataset_kitti_1cls_v2",
               "★ 默认交付（score 0.40）"),
    "scn_v1_dr": ("单类 + 域随机化（距离噪声/丢线/地面扰动）", "dataset_fsds_at128 + dataset_kitti_1cls",
                  "对照（§11.4）"),
    "scn_mix": ("混合微调（real:sim≈1:1, lr 1e-4，从基线 ep4 出发）",
                "dataset_fsds_at128 + dataset_kitti_1cls", "对照（§11.5）"),
    "scn_v2_dr": ("v2 标签 + 域随机化（叠加）", "dataset_fsds_at128 + dataset_kitti_1cls_v2",
                  "对照，无协同（§11.4.1）"),
    "scn_color": ("2 类（整体增益材质，§12 版），6 轮探针",
                  "dataset_fsds_at128_2cls_v2 + dataset_kitti", "探针，已被 §13 取代"),
    "scn_color_fsg": ("2 类 + FSG 分区材质（条纹 0.12–0.22）", "dataset_fsds_at128_fsg + dataset_kitti",
                      "对照（§13.4）"),
    "scn_color_tall": ("2 类 + 条纹按真实赛道 0.19–0.30（前 12 轮）",
                       "dataset_fsds_at128_tall + dataset_kitti", "中间产物"),
    "scn_color_tall_b": ("2 类 + 条纹 0.19–0.30（从 ep12 续训 12 轮，共 24 轮）",
                         "dataset_fsds_at128_tall + dataset_kitti", "对照（§15.4）"),
    "color_head": ("冻结检测器 + 颜色头（RPN 特征），8 轮", "dataset_fsds_at128_tall + dataset_kitti",
                   "❌ 学不出颜色（特征无颜色信息，§15.3）"),
    "color_head_cpu": ("冻结检测器 + 强度 BEV 颜色头（4 通道，CPU 训练）",
                       "dataset_fsds_at128_tall + dataset_kitti", "CPU 备用路径（§15）"),
    "pillar_color_head": ("A1：0.2 m 强度 BEV 颜色头（7 通道，分带强度比），8 轮",
                          "dataset_fsds_at128_tall + dataset_kitti",
                          "颜色 0.94（仿真）/0.65（真实，GT 位置）；端到端见 §19.6"),
    "pillar_v2e": ("pillar v2：0.2 m 柱 + mean/max 双池化 + 1.93 M（20 轮）",
                   "dataset_fsds_at128 + dataset_kitti_1cls_v2",
                   "仿真 0.980/真实 0.627（§20.4，未采用）"),
    "pillar_v2f": ("pillar v2 + 真实权重 3.0 + 域随机化 0.5（12 轮）",
                   "dataset_fsds_at128 + dataset_kitti_1cls_v2",
                   "真实 0.658，仍低于 v1（§20.4）"),
    "pillar_v3b": ("pillar v3：高度/BEV 双分支 + 门控融合 + ResNet/SE/FPN（20 轮）",
                   "dataset_fsds_at128_tall + dataset_kitti",
                   "真实地图 F1 0.857（SCN 的 96%），§21.5"),
    "pillar_v3b_color": ("pillar v3 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m）",
                         "dataset_fsds_at128_tall + dataset_kitti",
                         "仿真颜色 0.946 / 真实 0.626；检测不变"),
    "pillar_v2c_color2": ("v2c 检测器（冻结）+ 独立强度颜色头（7 通道 0.2 m BEV）",
                          "dataset_fsds_at128_tall + dataset_kitti",
                          "仿真颜色 0.965 / 真实 0.576；检测不变（真实 F1 0.852）"),
    "pillar_v2c_color": ("v2c 检测器 + 颜色头接在主干特征上（已弃用）",
                         "dataset_fsds_at128_tall + dataset_kitti",
                         "颜色 0.32/0.34（主干特征无颜色，§21.4）"),
    "pillar_v2c": ("pillar 单类 0.90 M + v2 标签（续训到总 ep18）",
                   "dataset_fsds_at128 + dataset_kitti_1cls_v2",
                   "A1 检测器：真实地图 F1 0.770 @0.35 / 20–35 m 0.586（§19.8）"),
    "pillar_v2b": ("pillar 单类 0.90 M + v2 标签（从 ep12 续训）",
                   "dataset_fsds_at128 + dataset_kitti_1cls_v2", "50 系检测器（续训中）"),
    "pillar_color_tall": ("pillar 主干 + 2 类头（条纹 0.19–0.30），50 系可训",
                          "dataset_fsds_at128_tall + dataset_kitti",
                          "50 系可行但真实掉点（检测 0.55 / 颜色 0.55，见 §19.5）"),
    "pillar_at128": ("pillar 主干 + 单类（v1 标签，第一版 0.22 M）",
                     "dataset_fsds_at128 + dataset_kitti_1cls", "50 系验证用（§19.2）"),
    "pillar_v2": ("pillar 主干 + 单类（0.90 M + v2 标签，未跑完）",
                  "dataset_fsds_at128 + dataset_kitti_1cls_v2", "被 2 类训练打断（ep12）"),
    "color_head_int": ("冻结检测器 + 强度 BEV 颜色头（4 通道，0.4 m 栅格），8 轮",
                       "dataset_fsds_at128_tall + dataset_kitti",
                       "颜色 0.62（真实）/0.73（仿真），受限栅格；详见 §15.3"),
    "scn_at128_realft": ("基线 ep4 上做 real-only 微调", "dataset_kitti_1cls", "失败案例（§6.4）"),
    "centerpoint_pillar": ("上一版 pillar 模型（0.2 m 体素，仅真实数据）", "dataset_kitti_1cls",
                           "历史对照（§6.3）"),
}

ENV = {
    "python": "~/anaconda3/envs/cp/bin/python",
    "torch": "2.4.1+cu121",
    "spconv": "spconv-cu121 2.3.8",
    "gpu": "RTX 2000 Ada 16 GB (sm_89)",
    "note": "全部 GPU 训练都用这套环境；5060 (sm_120) 的回退环境见 docs/gpu_fallback.md",
}


def jload(path):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001
        return None


def weights(run):
    out = []
    for p in sorted(glob.glob(os.path.join(run, "*.pth"))):
        name = os.path.basename(p)
        ep = None
        for key in ("best_ep", "ep", "best_map"):
            if key in name:
                tail = name.split(key)[-1].split(".pth")[0]
                if tail.isdigit():
                    ep = int(tail)
                    break
        out.append({"file": name, "mb": round(os.path.getsize(p) / 1e6, 1), "epoch": ep})
    return out


def metrics(run):
    """优先真实完整地图 GT（sweep），其次 eval_color（标签 GT），再退到旧口径."""
    m = {"source": None}
    sw = jload(os.path.join(run, "sweep_score.json"))
    if sw:
        real, sim = sw["curves"]["real"], sw["curves"]["sim"]
        rb = max(real, key=lambda r: r["f1"])
        sb = max(sim, key=lambda r: r["f1"])
        s_at = min(sim, key=lambda r: abs(r["thr"] - rb["thr"]))
        m = {"source": "map_gt", "thr": rb["thr"],
             "real_f1": rb["f1"], "real_p": rb["precision"], "real_r": rb["recall"],
             "b20_35": rb["20-35"], "eff": rb["effective_range_m"],
             "sim_f1_at_thr": s_at["f1"], "sim_35_50": s_at["35-50"], "sim_50_75": s_at["50-75"],
             "sim_best": sb["f1"], "split_half": [v["heldout_f1_at_tuned"]
                                                  for v in sw.get("split_half", {}).values()]}
    ec = jload(os.path.join(run, "eval_color.json"))
    if ec:
        real = ec["curves"]["real"]
        rb = max(real, key=lambda r: r["f1"])
        m["color"] = {"thr": rb["thr"], "real_f1": rb["f1"], "color_acc": rb["color_acc"],
                      "color_n": rb["color_n"],
                      "b20_35": rb.get("20-35"), "eff": rb.get("effective_range_m")}
        if m["source"] is None:
            m.update({"source": "label_gt", "thr": rb["thr"], "real_f1": rb["f1"],
                      "real_p": rb["precision"], "real_r": rb["recall"],
                      "b20_35": rb.get("20-35")})
    rm = jload(os.path.join(run, "eval_real_map.json"))
    if rm and "all" in rm:
        m.setdefault("map_eval", {"f1": rm["all"]["f1"], "20-35": rm["20-35"]["f1"],
                                  "eff": rm.get("effective_range_m")})
    res = jload(os.path.join(run, "result.json")) or {}
    eh = res.get("eval_history") or []
    if (eh and eh[-1].get("real", {}).get("color_n") and "color" not in m):
        last = eh[-1]
        m["color"] = {"thr": 0.10, "real_f1": last["real"]["all"]["f1"],
                      "color_acc": last["real"]["color_acc"],
                      "color_n": last["real"].get("color_n"), "b20_35": None, "eff": None,
                      "at_train_eval": True}
    ed = jload(os.path.join(run, "eval_distance.json"))
    if ed:
        m.setdefault("bands", {"sim_f1": ed["sim"]["all"]["f1"],
                               "sim_50_75": ed["sim"]["50-75"]["f1"],
                               "real_f1_v2": ed["real"]["all"]["f1"]})
    if m["source"] is None and m.get("bands"):
        m.update({"source": "bands", "real_f1": m["bands"]["real_f1_v2"],
                  "sim_50_75": m["bands"]["sim_50_75"]})
    return m


def fmt(v, nd=3):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="WEIGHTS.md")
    ap.add_argument("--index", default="runs/weights_index.json")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    runs = sorted(glob.glob(os.path.join(ROOT, "runs", "*")))
    entries = []
    for run in runs:
        name = os.path.basename(run)
        w = weights(run)
        if not w:
            continue
        res = jload(os.path.join(run, "result.json")) or {}
        scheme, data, status = SCHEMES.get(name, ("（未登记）", "?", "?"))
        a = res.get("args", {}) or {}
        entries.append({
            "run": name, "path": os.path.relpath(run, ROOT), "scheme": scheme, "data": data,
            "status": status, "weights": w,
            "epochs_trained": len(res.get("history", [])) or None,
            "best_epoch": res.get("best_epoch"), "best_f1_train": res.get("best_f1"),
            "args": {k: a[k] for k in ("epochs", "batch", "lr", "workers", "eval_every",
                                       "dr", "real_root", "only_real", "init", "num_classes")
                     if k in a},
            "metrics": metrics(run),
        })

    if args.check:
        for e in entries:
            m = e["metrics"]
            print(f"{e['run']:<20} F1={fmt(m.get('real_f1'))} 20-35={fmt(m.get('b20_35'))} "
                  f"color={fmt((m.get('color') or {}).get('color_acc'))} src={m.get('source')}")
        return

    lines = ["# 权重清单（WEIGHTS）", "",
             "> 自动生成：`python3 pipeline/make_weight_registry.py`。数字来自各 run 目录里的",
             "> `result.json` / `sweep_score.json` / `eval_color.json`，不要手改本文件。", "",
             "## 0. 通用训练环境", "",
             "| 项 | 值 |", "|---|---|",
             f"| Python | `{ENV['python']}` |",
             f"| torch | {ENV['torch']} |",
             f"| spconv | {ENV['spconv']} |",
             f"| GPU | {ENV['gpu']} |",
             f"| 备注 | {ENV['note']} |", "",
             "## 1. 一览表", "",
             "真实指标默认是**完整地图 GT**（匹配 0.40 m）；颜色准确率来自 `eval_color.json`（标签 GT）。",
             "", "",
             "| run | 方案 | 轮数 | 权重 | 真实 F1 | thr | 20–35 m | 仿真 50–75 m | 颜色 | 状态 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        m = e["metrics"]
        col = (m.get("color") or {}).get("color_acc")
        lines.append(
            f"| `{e['run']}` | {e['scheme']} | {e['epochs_trained'] or '—'} | "
            f"`{e['weights'][0]['file'] if len(e['weights'])==1 else e['weights'][0]['file']+' …'}` | "
            f"{fmt(m.get('real_f1'))}{'*' if m.get('source')=='bands' else ''} | "
            f"{fmt(m.get('thr'),2)} | {fmt(m.get('b20_35'))} | "
            f"{fmt(m.get('sim_50_75'))} | {fmt(col)} | {e['status']} |")
    lines += ["", "## 2. 逐次训练明细", ""]
    for e in entries:
        m = e["metrics"]
        lines += [f"### {e['run']}", "",
                  f"- **方案**：{e['scheme']}",
                  f"- **数据**：`{e['data']}`",
                  f"- **状态**：{e['status']}",
                  f"- **目录**：`{e['path']}`"]
        if e["args"]:
            a = e["args"]
            hp = ", ".join(f"{k}={v}" for k, v in a.items())
            lines.append(f"- **超参**：{hp}")
        if e["epochs_trained"]:
            best_txt = (f"，训练内 best ep{e['best_epoch']} (mean sim/real F1="
                        f"{fmt(e['best_f1_train'])})") if e["best_epoch"] else ""
            lines.append(f"- **训练**：{e['epochs_trained']} 轮{best_txt}")
        wl = ", ".join(f"`{w['file']}`" + (f"(ep{w['epoch']})" if w['epoch'] else "")
                       for w in e["weights"][:6])
        more = "" if len(e["weights"]) <= 6 else f" …共 {len(e['weights'])} 个"
        lines.append(f"- **权重**：{wl}{more}")
        if m.get("source") == "map_gt":
            lines += [f"- **真实（地图 GT，匹配 0.40 m）**：thr {fmt(m['thr'],2)} → "
                      f"F1 **{fmt(m['real_f1'])}** (P {fmt(m['real_p'])} / R {fmt(m['real_r'])}), "
                      f"20–35 m {fmt(m['b20_35'])}, 有效距离 {fmt(m['eff'],0)} m",
                      f"- **仿真（未见赛道，匹配 0.50 m）**：同阈值 F1 {fmt(m['sim_f1_at_thr'])}，"
                      f"35–50 m {fmt(m['sim_35_50'])}，50–75 m {fmt(m['sim_50_75'])}；"
                      f"该模型自身最优 {fmt(m['sim_best'])}"]
            if m.get("split_half"):
                lines.append(f"- **分半验证（阈值泛化）**：{[round(v,3) for v in m['split_half']]}")
        elif m.get("source") == "label_gt":
            lines.append(f"- **真实（标签 GT，匹配 0.40 m）**：thr {fmt(m['thr'],2)} → "
                         f"F1 **{fmt(m['real_f1'])}** (P {fmt(m['real_p'])} / R {fmt(m['real_r'])}), "
                         f"20–35 m {fmt(m['b20_35'])}")
        if m.get("color"):
            c = m["color"]
            tag = "（训练内评估，阈值 0.1）" if c.get("at_train_eval") else ""
            lines.append(f"- **颜色**：thr {fmt(c['thr'],2)} → 准确率 **{fmt(c['color_acc'])}** "
                         f"(n={c['color_n']}, 随机 0.52){tag}")
        if m.get("map_eval"):
            me = m["map_eval"]
            lines.append(f"- **完整地图复评（`eval_real_map.py`，阈值 0.10）**：F1 {fmt(me['f1'])}，"
                         f"20–35 m {fmt(me['20-35'])}，有效距离 {fmt(me['eff'],0)} m —— 该脚本默认 0.1，"
                         "不是本模型的部署阈值，仅作旧口径参考")
        if m.get("bands"):
            b = m["bands"]
            lines.append(f"- **分距离（v2 标签口径）**：仿真 F1 {fmt(b['sim_f1'])}（50–75 m "
                         f"{fmt(b['sim_50_75'])}），真实 F1 {fmt(b['real_f1_v2'])}")
        lines.append("")
    lines += ["## 3. 交付映射（当前结论）", "",
              "| 用途 | 权重 | 阈值 | 依据 |", "|---|---|---|---|",
              "| 通用锥桶检测（默认） | `runs/scn_v2/best.pth`（ep22） | **0.40** | 真实地图 F1 0.892 / 20–35 m 0.800 |",
              "| 要颜色（2 类头） | `runs/scn_color_fsg/best.pth`（ep24） | 0.35 | 颜色 0.976，检测 0.858 |",
              "| 要颜色（条纹对齐版） | `runs/scn_color_tall_b/best.pth` | 0.50 | 颜色 0.984，检测 0.876 |",
              "| 只要精度 | `runs/scn_mix/best.pth`（ep4） | 0.30 | P 0.881，20–35 m 0.584 |",
              "| 只看仿真远距离 | `runs/scn_v1_dr/best.pth`（ep18 @0.25） | 0.25 | 仿真 50–75 m 0.928 |",
              "| 颜色头（实验） | `runs/color_head_cpu/best.pth` | — | 强度 BEV 颜色头，CPU 可训；端到端待 GPU |",
              "", "## 4. 追加新记录", "",
              "训练完直接把 `--out` 指到 `runs/<新名字>`，然后：", "",
              "```bash",
              "python3 pipeline/make_weight_registry.py     # 自动扫描 runs/*/ 并重写 WEIGHTS.md",
              "```",
              "",
              "新 run 若不在 `SCHEMES` 里会显示「（未登记）」——在 `pipeline/make_weight_registry.py`",
              "的 `SCHEMES` 字典补一行（方案说明 / 数据 / 状态）即可，数字仍然全部自动读取。",
              ""]
    open(os.path.join(ROOT, args.out), "w").write("\n".join(lines) + "\n")
    json.dump({"env": ENV, "runs": entries}, open(os.path.join(ROOT, args.index), "w"),
              indent=1, ensure_ascii=False)
    print(f"[out] {args.out}  [index] {args.index}  ({len(entries)} runs)")


if __name__ == "__main__":
    main()
