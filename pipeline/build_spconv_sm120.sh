#!/usr/bin/env bash
# 为 RTX 50 系（sm_120）从源码编译 spconv 的 CUDA 扩展 (AOT，非 JIT)。
#
# 关键点（踩过的坑都在这）：
#   1. 只 `pip install spconv` 得到的是**纯 Python 包**，CUDA kernel 走运行期 JIT；
#      要产出 `spconv/core_cc*.so` 必须设 `SPCONV_DISABLE_JIT=1` 才会走 PCCMBuild。
#   2. spconv 只在 `CUMM_CPU_ONLY_BUILD == False` 时才编 CUDA 扩展，
#      所以要装 **cumm-cu126**（而不是纯 `cumm`）。
#   3. nvcc 的 CUDA 版本要和 torch 的 CUDA 版本对齐（torch cu128 → nvcc 12.8）；
#      系统只有 13.0，pip 的 nvidia-cuda-nvcc-cu12 也没有 nvcc，所以用 runfile 装到 $HOME。
#   4. `TORCH_CUDA_ARCH_LIST=12.0` 决定编出哪些 cubin；编完必须用
#      `cuobjdump --list-elf` 确认出现 sm_120。
#
# 前置：
#   - CUDA 12.8 toolkit（默认 $HOME/cuda-12.8，可用 CUDA_HOME 覆盖）
#   - venv 里有 torch cu128 + cumm-cu126（见 pipeline/setup_sm120_env.sh）
#   - spconv 源码（默认 /tmp/spconv_src，可 git clone https://github.com/traveller59/spconv）
#
# 用法:
#   bash pipeline/build_spconv_sm120.sh [venv] [spconv_src] [arch]
set -eu
VENV="${1:-$HOME/venvs/cp50}"
SRC="${2:-/tmp/spconv_src}"
ARCH="${3:-12.0}"
CUDA_HOME="${CUDA_HOME:-$HOME/cuda-12.8}"
PY="$VENV/bin/python"

echo "== 0) 环境检查"
[ -x "$PY" ] || { echo "缺少 venv: $VENV"; exit 1; }
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "缺少 nvcc: $CUDA_HOME/bin/nvcc"; exit 1; }
[ -d "$SRC" ] || { echo "缺少 spconv 源码: $SRC"; exit 1; }
NVCC_VER=$("$CUDA_HOME/bin/nvcc" --version | tail -2 | grep -oE 'release [0-9.]+' | awk '{print $2}')
TORCH_CUDA=$("$PY" -c "import torch;print(torch.version.cuda)")
echo "   nvcc $NVCC_VER   torch cuda $TORCH_CUDA"
case "$NVCC_VER" in
  12.8*) ;;
  *) echo "  ⚠️  nvcc 版本 $NVCC_VER 与 torch cu$TORCH_CUDA 不一致，pybind 扩展可能链接失败" ;;
esac
"$PY" - <<'PY'
from cumm.constants import CUMM_CPU_ONLY_BUILD
print("   cumm CPU_ONLY:", CUMM_CPU_ONLY_BUILD)
assert not CUMM_CPU_ONLY_BUILD, "装了纯 cumm，请先 pip install cumm-cu126"
PY

echo "== 1) AOT 编译 spconv (SPCONV_DISABLE_JIT=1, TORCH_CUDA_ARCH_LIST=$ARCH)"
cd "$SRC"
rm -rf build
SPCONV_DISABLE_JIT=1 \
CUDA_HOME="$CUDA_HOME" \
CUMM_CUDA_VERSION="$TORCH_CUDA" \
TORCH_CUDA_ARCH_LIST="$ARCH" \
MAX_JOBS="${MAX_JOBS:-$(nproc)}" \
PATH="$CUDA_HOME/bin:$PATH" \
"$PY" setup.py build_ext --inplace

echo "== 2) 检查编出来的 cubin 架构"
SO=$(ls "$SRC"/spconv/core_cc*.so 2>/dev/null | head -1 || true)
if [ -z "$SO" ]; then echo "   ❌ 没有生成 spconv/core_cc*.so"; exit 1; fi
echo "   $SO"
CUOBJ="$CUDA_HOME/bin/cuobjdump"; [ -x "$CUOBJ" ] || CUOBJ=cuobjdump
"$CUOBJ" --list-elf "$SO" | grep -E "sm_" | sed 's/.*\.\(sm_[0-9]*\)\.cubin.*/   cubin \1/' | sort -u | tail -8
if ! "$CUOBJ" --list-elf "$SO" | grep -q "sm_120"; then
  echo "   ❌ 没有 sm_120 cubin，编译未生效"; exit 1
fi
echo "   ✅ 找到 sm_120 cubin"

echo "== 3) 安装到 venv 并跑探针"
"$PY" -m pip install --force-reinstall --no-deps --no-build-isolation "$SRC"
"$PY" pipeline/check_env.py --ckpt runs/scn_v2/best.pth || true
echo "[done] 说明：这个 spconv 只在 $ARCH 上有 cubin，其它架构需要重新按对应 ARCH 编"
