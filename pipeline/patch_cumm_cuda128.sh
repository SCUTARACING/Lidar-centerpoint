#!/usr/bin/env bash
# 让 cumm 0.7.11 能在 CUDA 12.8 / sm_120 下编译 spconv（REPORT §18）。
#
# 背景：cumm 0.7.11 是 2024 年的代码，CUDA 12.8 改了几处：
#   1) __float2half_rn/__hadd 等返回 __half 类类型，half_t 的 float/int 构造产生二义；
#   2) TV_HARDWARE_ACC_CUDA 只在定义了 TV_CUDA 时开启，nvcc 命令行没传；
#   3) 支持架构列表只到 9.0，传 CUMM_CUDA_ARCH_LIST=12.0 会直接报 Unknown arch；
#   4) CUDA include/lib 路径硬编码 /usr/local/cuda（本机是 13.0），要读 CUDA_HOME。
#
# 用法: bash pipeline/patch_cumm_cuda128.sh [venv]
set -eu
VENV="${1:-$HOME/venvs/cp50}"
P="$VENV/lib/python3."*/site-packages/cumm
P=$(ls -d $P 2>/dev/null | head -1)
[ -n "$P" ] || { echo "找不到 cumm: $VENV"; exit 1; }
echo "patch cumm at $P"

python3 - "$P" <<'PY'
import sys, pathlib
root = pathlib.Path(sys.argv[1])
half = root / "include/tensorview/gemm/dtypes/half.h"
s = half.read_text()
if "CUDA 12.8: __float2half_rn" not in s:
    s = s.replace("""#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    return half_t(__float2half_rn(flt));""",
"""#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
    // CUDA 12.8: __float2half_rn 返回 __half（类类型），直接构造 half_t 会与
    // half_t(float)/half_t(int) 重载冲突。改为按位转换。
    return bitcast(__half_as_ushort(__float2half_rn(flt)));""", 1)
    s = s.replace("""#if defined(TV_HARDWARE_ACC_CUDA)
  TV_HOST_DEVICE_INLINE
  explicit half_t(half const &x)
      : storage(reinterpret_cast<uint16_t const &>(x)) {}
#endif""",
"""#if defined(TV_HARDWARE_ACC_CUDA)
  TV_HOST_DEVICE_INLINE
  explicit half_t(half const &x)
      : storage(reinterpret_cast<uint16_t const &>(x)) {}
#endif
  // CUDA 12.8: __hadd/__float2half_rn 等返回 __half（不是 half），
  // 没有精确匹配的构造时会与 half_t(float/int/unsigned) 产生二义。
#if defined(__CUDACC__) && (__CUDACC_VER_MAJOR__ >= 10) && !defined(TV_HARDWARE_ACC_CUDA)
  TV_HOST_DEVICE_INLINE
  half_t(__half const &x) { memcpy(&storage, &x, sizeof(uint16_t)); }
#endif""", 1)
    half.write_text(s)
    print("  patched half.h")
defs = root / "include/tensorview/core/defs.h"
s = defs.read_text()
if "defined(__CUDACC__)" not in s:
    s = s.replace("""#ifdef TV_CUDA
#define TV_ENABLE_HARDWARE_ACC
#endif""", """#if defined(TV_CUDA) || defined(__CUDACC__)
#define TV_ENABLE_HARDWARE_ACC
#endif""", 1)
    defs.write_text(s)
    print("  patched defs.h")
common = root / "common.py"
s = common.read_text()
if "10.0', '12.0'" not in s:
    s = s.replace("""        '8.6', '8.9', '9.0'
    ]""", """        '8.6', '8.9', '9.0', '10.0', '12.0'   # 10.0/12.0: Blackwell (RTX 50 系)
    ]""", 1)
    s = s.replace('            linux_cuda_root = Path("/usr/local/cuda")',
                  '            linux_cuda_root = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))', 1)
    if "\nimport os" not in s:
        s = s.replace("import collections", "import collections\nimport os", 1)
    common.write_text(s)
    print("  patched common.py")
PY
echo "[done] 现在用 CUMM_CUDA_ARCH_LIST=12.0 CUDA_HOME=$HOME/cuda-12.8 重新编 spconv 即可"
