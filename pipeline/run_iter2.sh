#!/usr/bin/env bash
# 下一阶段迭代训练 (REPORT §11) 一键复现:
#   E1  v2 标签 (>=1 点可见性) 重训          -> runs/scn_v2
#   E2  v1 标签 + 仿真域随机化               -> runs/scn_v1_dr
#   E3  从基线 ep4 混合微调 (real:sim≈1:1)   -> runs/scn_mix
#   E4  v2 + DR 叠加 (检验是否协同)          -> runs/scn_v2_dr
#   评估: 分距离指标 / 完整地图复评 / score 阈值扫描 (含分半验证) / 报告图
#
# 用法:
#   bash pipeline/run_iter2.sh              # 全跑 (~3.5 h, 需要 GPU)
#   bash pipeline/run_iter2.sh --skip-train # 只重跑评估与报告图
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/anaconda3/envs/cp/bin/python"
cd "$ROOT"
mkdir -p assets/logs/iter2

COMMON="--epochs 24 --batch 8 --workers 4 --eval-every 2 --save-every 1 --seed 0"

if [ "${1:-}" != "--skip-train" ]; then
  echo "== E1: v2 标签重训 =="
  $PY pipeline/train_scn.py $COMMON --real-root dataset_kitti_1cls_v2 --dr 0 \
      --out runs/scn_v2 2>&1 | tee assets/logs/iter2/scn_v2.log

  echo "== E2: v1 + 域随机化 =="
  $PY pipeline/train_scn.py $COMMON --real-root dataset_kitti_1cls --dr 1.0 \
      --out runs/scn_v1_dr 2>&1 | tee assets/logs/iter2/scn_v1_dr.log

  echo "== E3: 从基线 ep4 混合微调 (real:sim ~ 1:1, lr 1e-4) =="
  $PY pipeline/train_scn.py --init runs/scn_at128/best_ep4.pth \
      --real-root dataset_kitti_1cls --epochs 4 --batch 8 --workers 4 \
      --lr 1e-4 --real-weight 4.8 --eval-every 1 --save-every 1 \
      --out runs/scn_mix 2>&1 | tee assets/logs/iter2/scn_mix.log

  echo "== E4: v2 + DR 叠加 =="
  $PY pipeline/train_scn.py $COMMON --real-root dataset_kitti_1cls_v2 --dr 1.0 \
      --out runs/scn_v2_dr 2>&1 | tee assets/logs/iter2/scn_v2_dr.log
fi

echo "== 按真实地图复评在逐轮权重里选点 =="
for r in scn_v2 scn_v1_dr scn_mix scn_v2_dr; do
  $PY pipeline/select_ckpt.py --run "runs/$r"
done

echo "== 分距离指标 (sim 未见赛道 + real v2 标签) =="
for r in scn_v2 scn_v1_dr scn_mix scn_v2_dr; do
  $PY pipeline/eval_scn.py --ckpt "runs/$r/best.pth" --out "runs/$r" \
      --real-root dataset_kitti_1cls_v2
done
$PY pipeline/eval_scn.py --ckpt runs/scn_at128/best_ep4.pth --out runs/scn_at128/v2gt \
    --real-root dataset_kitti_1cls_v2

echo "== score 阈值扫描 (含分半验证) =="
$PY pipeline/sweep_score.py --ckpt runs/scn_at128/best_ep4.pth \
    --out runs/scn_at128/sweep_score.json --png assets/score_sweep_baseline.png
for r in scn_v2 scn_v1_dr scn_mix scn_v2_dr; do
  $PY pipeline/sweep_score.py --ckpt "runs/$r/best.pth" \
      --out "runs/$r/sweep_score.json" --png "assets/score_sweep_${r#scn_}.png"
done

echo "== 完整地图复评 =="
for r in scn_v2 scn_v1_dr scn_mix scn_v2_dr; do
  $PY pipeline/eval_real_map.py --ckpt "runs/$r/best.pth" \
      --out "runs/$r/eval_real_map.json"
done

echo "== v2+DR 的交付权重是地图复评选出的 ep14 (REPORT §11.4.1) =="
cp -f runs/scn_v2_dr/ep14.pth runs/scn_v2_dr/best_map.pth
$PY pipeline/sweep_score.py --ckpt runs/scn_v2_dr/best_map.pth \
    --out runs/scn_v2_dr/sweep_score.json --png assets/score_sweep_v2_dr.png
$PY pipeline/eval_scn.py --ckpt runs/scn_v2_dr/best_map.pth --out runs/scn_v2_dr \
    --real-root dataset_kitti_1cls_v2
$PY pipeline/eval_real_map.py --ckpt runs/scn_v2_dr/best_map.pth \
    --out runs/scn_v2_dr/eval_real_map.json

echo "== 标签审计 + 报告图 =="
python3 pipeline/audit_real_labels.py
python3 pipeline/make_iter_assets.py
echo "[done] 结果汇总见 REPORT.md §11"
