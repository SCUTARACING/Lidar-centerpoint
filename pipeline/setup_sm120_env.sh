#!/usr/bin/env bash
# 为 RTX 5060 Laptop (sm_120) 建一套可用环境 (REPORT §16).
#
# 为什么需要单独一套:
#   主环境 cp 是 torch 2.4.1+cu121 + spconv-cu121, 只编译到 sm_90;
#   RTX 5060 是 sm_120 (Blackwell), 需要 CUDA 12.8+ 的 torch 和有 sm_120 kernel 的 spconv。
#   PyPI 上的 spconv 轮子 (cu118/cu126) 都不含 sm_120, 所以必须**从源码编译**。
#
# 前置: nvcc >= 12.8 (本机 /usr/local/cuda-13.0), 约 6 GB 磁盘.
# 用法: bash pipeline/setup_sm120_env.sh [env_dir]
set -eu
ENVDIR="${1:-$HOME/venvs/cp50}"
TORCH_VER="${TORCH_VER:-2.7.1}"
CUDA_TAG="${CUDA_TAG:-cu128}"
ARCH="${ARCH:-12.0}"

echo "== 1) venv: $ENVDIR"
mkdir -p "$(dirname "$ENVDIR")"
[ -x "$ENVDIR/bin/python" ] || python3 -m venv "$ENVDIR"

echo "== 2) torch $TORCH_VER+$CUDA_TAG (wheel 自带 CUDA 运行时)"
"$ENVDIR/bin/pip" install -q --upgrade pip
"$ENVDIR/bin/pip" install "torch==${TORCH_VER}" --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"

echo "== 3) 基础依赖"
"$ENVDIR/bin/pip" install -q numpy msgpack pyyaml

echo "== 4) spconv 2.3.8 (预编译 cu126 轮子, 只含 sm<=90)"
"$ENVDIR/bin/pip" install -q "spconv-cu126==2.3.8"
echo "   注意: 预编译轮子没有 sm_120 cubin/PTX, 在 5060 上仍会 'no kernel image'."
echo "   要真正支持 sm_120 必须从源码编译 cumm+spconv (--from-source)."

if [ "${2:-}" = "--from-source" ] || [ "${FROM_SOURCE:-0}" = "1" ]; then
  echo "== 4b) 尝试源码编译 cumm+spconv for sm_$ARCH (未验证, 可能失败)"
  export TORCH_CUDA_ARCH_LIST="$ARCH"
  export CUMM_CUDA_VERSION="${CUMM_CUDA_VERSION:-12.8}"
  "$ENVDIR/bin/pip" install --no-build-isolation --no-binary cumm,cumm-cu126 \
      "cumm==0.7.11" -v || echo "[warn] cumm 源码编译失败"
  "$ENVDIR/bin/pip" install --no-build-isolation --no-binary spconv \
      "spconv==2.3.8" -v || echo "[warn] spconv 源码编译失败"
fi

echo "== 5) 验证 (需要 GPU 可用)"
"$ENVDIR/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
if torch.cuda.device_count():
    print(0, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
import spconv.pytorch as spconv
dev = "cuda:0"
f = torch.rand(16, 4, device=dev)
i = torch.tensor([[0,5,10,10],[0,5,10,11],[0,6,10,10],[0,6,11,11]], dtype=torch.int32, device=dev)
c = spconv.SparseConv3d(4, 8, 3, padding=1, indice_key="p").to(dev)
o = c(spconv.SparseConvTensor(f, i, [41,800,1520], 1))
print("spconv OK", tuple(o.features.shape))
PY
echo "[done] 用国内环境跑训练时: $ENVDIR/bin/python pipeline/train_scn.py ... --device cuda:0"
