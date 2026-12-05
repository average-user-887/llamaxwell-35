#!/usr/bin/env bash
# Build llama-server (+ quantize, perplexity, test-backend-ops) for Maxwell sm_52 in a CUDA 12.8 docker image.
# Usage: scripts/qwen4/build.sh [repo_dir]      (default: repo root containing this script)
# Env: OUT (output dir, default <repo>/out-qwen4), CUDA_IMAGE, JOBS, CPUSET (optional docker --cpuset-cpus), ARCH
set -euo pipefail
REPO=$(readlink -f "${1:-$(dirname "$0")/../..}")
OUT=${OUT:-$REPO/out-qwen4}
CUDA_IMAGE=${CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}
JOBS=${JOBS:-4}
ARCH=${ARCH:-52-real}
mkdir -p "$OUT"
docker run --rm ${CPUSET:+--cpuset-cpus "$CPUSET"} -v "$REPO":/src -v "$OUT":/out -w /src \
  -e U="$(id -u):$(id -g)" -e JOBS="$JOBS" -e ARCH="$ARCH" "$CUDA_IMAGE" bash -c '
set -e
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends gcc-14 g++-14 cmake git libssl-dev >/dev/null
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
cmake -B build -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined -DCMAKE_BUILD_TYPE=Release .
CPUT=$(cmake --build build --target help | grep -oE "ggml-cpu-[a-z0-9]+" | sort -u | tr "\n" " ")
cmake --build build --config Release -j"$JOBS" --target llama-server llama-quantize llama-perplexity test-backend-ops ggml-cuda $CPUT
cp -a build/bin/llama-server build/bin/llama-quantize build/bin/llama-perplexity build/bin/test-backend-ops /out/
cp -a build/bin/*.so* /out/ 2>/dev/null || true
(cd /out && sha256sum * > sha256sums.txt)
chown -R "$U" /out build
'
echo "built: $OUT (see sha256sums.txt)"
