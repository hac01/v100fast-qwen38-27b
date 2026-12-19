#!/usr/bin/env bash
# Clone pinned llama.cpp, apply v100fast Volta (sm_70) patch + overlay, and build.
#
# Profiles:
#   qwen38 (default) — Ajay9o9/llama.cpp@4703b7d + patches/v100fast-stage9.patch + overlay/
#   qwen4            — ggml-org/llama.cpp@7258196 (b13023) + patches/v100fast-qwen4.patch + overlay/
#   nemochonk        — ggml-org/llama.cpp@775593b (PR #35028+#35052) + patches/v100fast-nemochonk.patch + overlay/
#
# Usage:
#   scripts/build.sh                             # build qwen38 into ./engine
#   scripts/build.sh --profile qwen4             # build qwen4 into ./engine-qwen4
#   scripts/build.sh --profile nemochonk         # build nemochonk (Nano-95B & Flash-422B) into ./engine-nemochonk
#   scripts/build.sh --profile qwen4 --stock     # build unpatched upstream baseline into ./engine-qwen4-stock
#   scripts/build.sh [ENGINE_DIR]                # legacy positional arg (profile=qwen38)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PROFILE="${V100FAST_PROFILE:-qwen38}"
STOCK=0
ENGINE_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --stock)   STOCK=1; shift ;;
    --dir)     ENGINE_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--profile qwen38|qwen4|nemochonk] [--stock] [--dir ENGINE_DIR]"
      exit 0 ;;
    *)
      if [ -z "$ENGINE_DIR" ]; then
        ENGINE_DIR="$1"; shift
      else
        echo "Unknown argument: $1" >&2; exit 1
      fi ;;
  esac
done

case "$PROFILE" in
  qwen38)
    BASE_REPO="https://github.com/Ajay9o9/llama.cpp.git"
    BASE_COMMIT="4703b7d6ffc3a5978f9b6956ad2420052e172f8b"
    PATCH_FILE="$REPO_DIR/patches/v100fast-stage9.patch"
    DEFAULT_DIR="$REPO_DIR/engine"
    ;;
  qwen4)
    BASE_REPO="https://github.com/ggml-org/llama.cpp.git"
    BASE_COMMIT="7258196bf3df9cd7d78e8a00111f5412cf8c55da"
    PATCH_FILE="$REPO_DIR/patches/v100fast-qwen4.patch"
    DEFAULT_DIR="$REPO_DIR/engine-qwen4"
    ;;
  nemochonk|nemochonk-nano|nemochonk-flash)
    BASE_REPO="https://github.com/ggml-org/llama.cpp.git"
    BASE_COMMIT="775593b4b5dd531f7c80b028a4197d08a851a9a7"
    PATCH_FILE="$REPO_DIR/patches/v100fast-nemochonk.patch"
    DEFAULT_DIR="$REPO_DIR/engine-nemochonk"
    ;;
  *)
    echo "Unknown --profile '$PROFILE' (expected: qwen38, qwen4, nemochonk)" >&2
    exit 1
    ;;
esac

if [ -z "$ENGINE_DIR" ]; then
  if [ "$STOCK" -eq 1 ]; then
    ENGINE_DIR="${DEFAULT_DIR}-stock"
  else
    ENGINE_DIR="$DEFAULT_DIR"
  fi
fi

SRC_DIR="$ENGINE_DIR/src"
BUILD_DIR="$ENGINE_DIR/build"

if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

mkdir -p "$ENGINE_DIR"

if [ ! -d "$SRC_DIR/.git" ]; then
  echo "==> [$PROFILE] Fetching pinned base commit $BASE_COMMIT from $BASE_REPO"
  mkdir -p "$SRC_DIR"
  git -C "$SRC_DIR" init -q
  git -C "$SRC_DIR" remote add origin "$BASE_REPO"
  git -C "$SRC_DIR" fetch --depth 1 origin "$BASE_COMMIT"
  git -C "$SRC_DIR" checkout -q FETCH_HEAD
else
  echo "==> [$PROFILE] Resetting existing source checkout in $SRC_DIR to $BASE_COMMIT"
  git -C "$SRC_DIR" checkout -q -- .
  git -C "$SRC_DIR" clean -fdq
  if [ "$(git -C "$SRC_DIR" rev-parse HEAD)" != "$BASE_COMMIT" ]; then
    git -C "$SRC_DIR" remote set-url origin "$BASE_REPO"
    git -C "$SRC_DIR" fetch --depth 1 origin "$BASE_COMMIT"
    git -C "$SRC_DIR" checkout -q FETCH_HEAD
  fi
fi

if [ "$STOCK" -eq 0 ]; then
  echo "==> [$PROFILE] Applying tracked-file patch: $(basename "$PATCH_FILE")"
  git -C "$SRC_DIR" apply --check "$PATCH_FILE"
  git -C "$SRC_DIR" apply "$PATCH_FILE"

  echo "==> [$PROFILE] Copying sm_70 CUDA kernel overlay"
  cp -a "$REPO_DIR/overlay/." "$SRC_DIR/"
else
  echo "==> [$PROFILE] Building UNPATCHED stock baseline (--stock)"
fi

echo "==> [$PROFILE] Configuring CMake for NVIDIA Volta (sm_70)"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_SCHED_MAX_COPIES=6 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_WEBUI=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF

NPROC="$(nproc 2>/dev/null || echo 4)"
echo "==> [$PROFILE] Building llama-server, llama-bench, and test-backend-ops with -j$NPROC"
cmake --build "$BUILD_DIR" --target llama-server llama-bench test-backend-ops -j"$NPROC"

echo "==> [$PROFILE] Build complete:"
ls -lh "$BUILD_DIR/bin/llama-server" "$BUILD_DIR/bin/llama-bench" "$BUILD_DIR/bin/test-backend-ops" "$BUILD_DIR/bin/libggml-cuda.so"
