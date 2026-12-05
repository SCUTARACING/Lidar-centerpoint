#!/usr/bin/env bash
# GPU 复位后的一键补跑: 最终评估 -> real-only 微调 -> 再评估 -> 报告图
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=~/anaconda3/envs/cp/bin/python
cd "$ROOT"

echo "== 1. eval base ep4 =="
$PY pipeline/eval_scn.py --ckpt runs/scn_at128/best_ep4.pth --out runs/scn_at128

echo "== 2. real-only finetune =="
$PY pipeline/train_scn.py --init runs/scn_at128/best_ep4.pth --only-real \
    --epochs 5 --lr 3e-4 --batch 8 --workers 8 --eval-every 1 \
    --out runs/scn_at128_realft

echo "== 3. eval finetuned =="
if [ -f runs/scn_at128_realft/best.pth ]; then
  $PY pipeline/eval_scn.py --ckpt runs/scn_at128_realft/best.pth --out runs/scn_at128_realft
fi

echo "== 4. assets =="
python3 pipeline/make_assets.py -- 2>/dev/null || python3 pipeline/make_assets.py
echo "[done]"
