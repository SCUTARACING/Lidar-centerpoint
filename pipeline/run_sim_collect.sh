#!/usr/bin/env bash
# 批量: 逐条赛道/变体启动 FSDS -> 采 AT128 数据 -> 关闭, 循环.
# 用法: bash pipeline/run_sim_collect.sh [out_dir] [num_classes]
#   num_classes=1 (默认): 单类 Cone, 强度与颜色无关 (旧行为)
#   num_classes=2: Cone_Blue/Cone_Yellow + 黄色锥桶低反射率材质模型 (REPORT §12)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dataset_fsds_at128}"
NCLS="${2:-1}"
EXTRA="${3:-}"          # 额外传给生成器的参数, 例如 "--bg-gain 0.035 --intensity-scale 0.227"
LOGDIR="$ROOT/assets/logs/collect"
MAPDIR="$ROOT/maps/racetrack_dataset"
mkdir -p "$OUT" "$LOGDIR"

wait_rpc() {
  local tries=0
  until python3 - "$ROOT" <<'PY'
import sys, time
sys.path.insert(0, sys.argv[1])
from pipeline.mini_rpc import MiniRPC
try:
    r = MiniRPC("127.0.0.1", 41451, timeout=3)
    sys.exit(0 if r.call("ping") else 1)
except Exception:
    sys.exit(1)
PY
  do
    tries=$((tries+1)); sleep 2
    if [ $tries -gt 45 ]; then echo "[warn] rpc timeout"; return 1; fi
  done
  return 0
}

start_sim() {
  local map="$1" name="$2"
  pkill -f '[B]locks FSOnline' 2>/dev/null
  sleep 2
  ( cd "$ROOT/install" && DISPLAY=:0 ./FSDS.sh \
      -settings "$ROOT/install/settings_at128.json" \
      -CustomMapPath="$map" -windowed -ResX=1280 -ResY=720 -vulkan \
      > "$LOGDIR/$name.log" 2>&1 & )
  wait_rpc || { echo "[error] $name rpc start failed"; return 1; }
  sleep 1
  grep -q "Loading file" "$LOGDIR/$name.log" || echo "[warn] $name: no 'Loading file' in log"
}

collect() {
  local name="$1" poses="$2" spacing="$3"
  local map="$MAPDIR/$name.csv" cl="$MAPDIR/$name.centerline.npz"
  [ -f "$map" ] || { echo "[skip] $name"; return; }
  echo "=== $name poses=$poses spacing=$spacing $(date +%H:%M:%S)"
  start_sim "$map" "$name" || return
  python3 "$ROOT/pipeline/fsds_gen_dataset.py" \
      --map "$map" --centerline "$cl" --out "$OUT" \
      --poses "$poses" --spacing "$spacing" --lat 0.8 --yaw-jitter 5 --settle 0.28 \
      --num-classes "$NCLS" $EXTRA \
      >> "$LOGDIR/$name.collect.log" 2>&1
  echo "[map done] $name $(tail -1 "$LOGDIR/$name.collect.log")"
  pkill -f '[B]locks FSOnline' 2>/dev/null
  sleep 2
}

# 9 条基础赛道, 每个全覆盖一圈
for i in 1 2 3 4 5 6 7 8 9; do
  collect "track$i" 180 0
done
# 镜像
for i in 1 2 3 4 5 6 7 8 9; do
  collect "track${i}_mirror" 110 0
done
# 技术型 (连续 S 弯)
for i in 1 2 4 5 9; do
  collect "track${i}_chicane" 110 0
done
# 加宽 (高速)
for i in 3 6 7; do
  collect "track${i}_wide" 110 0
done

pkill -f '[B]locks FSOnline' 2>/dev/null
echo "[all done] $(date +%H:%M:%S)"
