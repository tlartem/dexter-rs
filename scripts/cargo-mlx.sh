#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export MLX_SYS_PREBUILT="$ROOT/.native/mlx/mlx"
CMAKE_BIN="$ROOT/.native/cmake/cmake/data/bin"
if [ ! -x "$CMAKE_BIN/cmake" ] || [ ! -f "$MLX_SYS_PREBUILT/lib/libmlx.dylib" ]; then
    echo 'Run sh scripts/setup.sh first. No global installation is needed.' >&2
    exit 1
fi
export PATH="$CMAKE_BIN:$PATH"
export MLX_SYS_SYSTEM_SDK=1
export MACOSX_DEPLOYMENT_TARGET=26.0
export DYLD_FALLBACK_LIBRARY_PATH="$MLX_SYS_PREBUILT/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C link-arg=-Wl,-rpath,$MLX_SYS_PREBUILT/lib"
export RUSTDOCFLAGS="$RUSTFLAGS"
# On M5 the NAX matmul kernels run F32 as TF32 by default (~1e-3 error), which
# breaks the scalar-reference tests. Runtime keeps the default, as upstream does.
if [ "${1-}" = test ]; then
    export MLX_ENABLE_TF32="${MLX_ENABLE_TF32-0}"
fi
cd "$ROOT"
exec cargo "$@"
