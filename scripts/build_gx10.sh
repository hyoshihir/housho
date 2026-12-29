#!/usr/bin/env bash
# One-command build & verification script for HOUSHO on NVIDIA GX10 / DGX Spark (GB10, sm_121, ARM64).
# Usage:
#   ./scripts/build_gx10.sh [build_dir]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-${ROOT_DIR}/build-gx10}"
CUDA_NVCC="${CUDA_NVCC:-/usr/local/cuda/bin/nvcc}"

if [[ ! -x "${CUDA_NVCC}" ]]; then
  CUDA_NVCC="$(command -v nvcc)"
fi

echo "=== HOUSHO GX10 (GB10 / sm_121 / ARM64) Build ==="
echo "Root:      ${ROOT_DIR}"
echo "Build dir: ${BUILD_DIR}"
echo "nvcc:      $(${CUDA_NVCC} --version | tail -n 1)"
echo "Arch:      $(uname -m)"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DHOUSHO_REFERENCE_BACKEND=OFF \
  -DHOUSHO_TARGET_GX10=ON \
  -DCMAKE_CUDA_COMPILER="${CUDA_NVCC}"

cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "=== Running standalone unit & CUDA kernel checks (no checkpoint required) ==="
"${BUILD_DIR}/test_experience"
"${BUILD_DIR}/native_chat_template_test"
"${BUILD_DIR}/glimmer_i4_check"
"${BUILD_DIR}/glimmer_attn_check"

echo ""
echo "=== GX10 build & checks passed! ==="
echo "Next steps:"
echo "  # Glimmer 1.5 30B INT4 decode benchmark:"
echo "  ${BUILD_DIR}/glimmer_decode_bench <glimmer_checkpoint_dir> --int4"
echo ""
echo "  # Glimmer continuous-batching engine:"
echo "  ${BUILD_DIR}/glimmer_engine <glimmer_checkpoint_dir> --int4 --seqs 8 --ctx 65536"
echo ""
echo "  # Qwen3.8 Flash Next native agent benchmark (128 GiB Unified Memory uses 16 GiB KV pool by default):"
echo "  ${BUILD_DIR}/native_cuda_agent_bench <qwen38.gguf> ${ROOT_DIR}/tests/data/long_code.tokens --agents 32,64 --seconds 60"
