#!/usr/bin/env bash
# Start housho-serve on a 24 GB consumer GPU (tested target: RTX 4090, SM89, WSL2).
# - HOUSHO_MUSE_TC_BIG=0: the large prefill tiling needs ~140 KB of shared memory per block; SM89 allows ~99 KB.
# - Small K/V pool and few sequences: the Q4_K weights alone take ~15.7 GB of the 24 GB.
# Usage: scripts/serve_rtx4090.sh [port]   (defaults to the Terminal Hub "api" port)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-${PORT:-20561}}"
export HOUSHO_MUSE_TC_BIG="${HOUSHO_MUSE_TC_BIG:-0}"
export HOUSHO_NATIVE_KV_GIB="${HOUSHO_NATIVE_KV_GIB:-3}"
# KV tiers below the GPU pool: pinned host RAM, then a disk file (disk tier needs the host tier).
# The disk file is unlinked on open, so it lives only while the server runs; the GiB values are hard caps.
export HOUSHO_KV_HOST_GIB="${HOUSHO_KV_HOST_GIB:-8}"
export HOUSHO_KV_DISK_GIB="${HOUSHO_KV_DISK_GIB:-16}"
export HOUSHO_KV_DISK_PATH="${HOUSHO_KV_DISK_PATH:-$PWD/serve-data/kv-disk.pages}"
export HOUSHO_NATIVE_BATCH="${HOUSHO_NATIVE_BATCH:-256}"
# The admission check asks the sliding-window pool for a whole prompt + its generation, although the ring keeps only
# the window. The automatic split gives 4 x 33 + 8 = 140 pages (~8.9k tokens); 520 pages (~1.3 GB) admit one full
# 16k context beside short ones.
export HOUSHO_MUSE_KV_LOCAL_PAGES="${HOUSHO_MUSE_KV_LOCAL_PAGES:-520}"
exec ./build-native/housho-serve \
  --host 127.0.0.1 --port "$PORT" \
  --seqs "${SEQS:-5}" --snapshots "${SNAPSHOTS:-1}" \
  --ctx-per-seq "${CTX_PER_SEQ:-16384}" \
  --prefill-chunk "${PREFILL_CHUNK:-256}" \
  --data "${DATA_DIR:-serve-data}" \
  ${HOUSHO_MODEL:+--model "$HOUSHO_MODEL"}
