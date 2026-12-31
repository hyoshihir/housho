#!/usr/bin/env bash
# HOUSHO's chat API on llama.cpp + DFlash, RTX 4090 (24 GB). See docs/rtx4090-llamacpp-gate.md.
#   llama-server on $UPSTREAM_PORT (default 20563): Muse Glimmer CHiPS-Abliterated V2 (uncensored) UD-IQ4_XS + DFlash drafter, 4 slots on one unified
#     64k KV pool with the full sliding-window cache (so that slots can copy each other's prompts), 6 drafted tokens,
#     16 GiB RAM prompt cache, disk prompt cache in $DATA_DIR/kvcache/<model> (contexts survive a restart)
#   housho-gate on $1 (default 20561): session_id / fork_from / cancel / stats
# Usage: scripts/serve_llamacpp_rtx4090.sh [port]    (switch models with scripts/housho_model.sh)    env: WEB_PORT (also serve there, e.g. 20560), LLAMA_BIN, MODEL, KV_DIR, DRAFT, SLOTS, CTX, NMAX, CACHE_RAM, DATA_DIR,
#   LANE (1: share the GPU via ComfyUI's queue, default; 0: own it), LANE_IDLE_S (600), LANE_YIELD_S (3),
#   LANE_YIELD_ACTIVE_S (25: the same gap in a continuing conversation), LANE_HOLD_MAX_S (120: longest wait of a ComfyUI prompt before new requests must wait for it), LANE_PREFETCH (4 threads, 0: off), LANE_VISION_CTX (49152: pictures on the GPU with this context, 0: always on the CPU), HOUSHO_COMFY
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${1:-20561}; UPSTREAM_PORT=${UPSTREAM_PORT:-20563}
# llama.cpp a730967 + patches/llama.cpp-a730967-share-prompt-swa.patch; the unpatched build aborts when a new chat
# shares the start of a restored one (housho-xek).
LLAMA_BIN=${LLAMA_BIN:-$HOME/workspace/llama.cpp-xek/build/bin}
G=$HOME/models/muse/gguf
# Uncensored edit of the Unsloth UD-IQ4_XS (Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF, V3 weights,
# same layout and byte count; only 36/731 tensors changed, so the drafter and projector still match).
# The original censored file is $G/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf (MODEL=... to go back).
MODEL=${MODEL:-$G/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-UD-IQ4_XS.gguf}
DRAFT=${DRAFT:-$G/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}
DATA_DIR=${DATA_DIR:-serve-data}
# Disk prompt cache and the lane's /props cache are per model: KV written by other weights must never be restored.
STEM=$(basename "$MODEL" .gguf)
KV_DIR=${KV_DIR:-$DATA_DIR/kvcache/$STEM}
mkdir -p "$KV_DIR"
disk=(); [ "${CACHE_DISK:-1}" = 1 ] && disk=(--cache-disk "$KV_DIR" --cache-disk-max-size "${CACHE_DISK_MIB:-32768}")
vision=()
# Keep the projector in system RAM to leave the 24 GiB GPU for generation (the lane moves it to the GPU for pictures).
projector=${MMPROJ-"$G/mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"}
if [[ -f "$projector" ]]; then
  vision=(--mmproj "$projector" --no-mmproj-offload)
elif [[ -n "${MMPROJ:-}" ]]; then
  echo "Projector not found: $projector" >&2
  exit 1
fi
llama=("$LLAMA_BIN/llama-server" -m "$MODEL" -ngl 99 -fa on --jinja
  "${vision[@]}"
  -c "${CTX:-65536}" -np "${SLOTS:-4}" --kv-unified --swa-full
  --spec-type draft-dflash -md "$DRAFT" -ngld 99 --spec-draft-n-max "${NMAX:-6}"
  --cache-ram "${CACHE_RAM:-16384}" "${disk[@]}"
  --metrics --host 127.0.0.1)
if [ "${LANE:-1}" = 1 ]; then
  # Share the GPU through ComfyUI's queue (scripts/gpu_lane.py + comfy/housho_gpu_lease): llama-server runs on
  # UPSTREAM_PORT+1 only while a HoushoGpuLease job holds the queue, and stops when idle (LANE_IDLE_S) or when
  # ComfyUI has a pending prompt (after a LANE_YIELD_S gap, LANE_YIELD_ACTIVE_S in a conversation, or
  # once it has waited LANE_HOLD_MAX_S). LANE=0: llama-server owns the GPU (benchmarks).
  python3 -I scripts/gpu_lane.py --port "$UPSTREAM_PORT" --upstream-port "$((UPSTREAM_PORT + 1))" \
    --idle "${LANE_IDLE_S:-600}" --yield "${LANE_YIELD_S:-3}" --yield-active "${LANE_YIELD_ACTIVE_S:-25}" --hold-max "${LANE_HOLD_MAX_S:-120}" \
    --prefetch "${LANE_PREFETCH:-4}" --vision-ctx "${LANE_VISION_CTX:-49152}" --log "$DATA_DIR/llama-server.log" \
    --cache-file "$DATA_DIR/lane_cache-$STEM.json" \
    -- "${llama[@]}" --port "$((UPSTREAM_PORT + 1))" >> "$DATA_DIR/gpu_lane.log" 2>&1 &
else
  "${llama[@]}" --port "$UPSTREAM_PORT" > "$DATA_DIR/llama-server.log" 2>&1 &
fi
LP=$!
GP=
# bash runs a trap only after the foreground command ends, so both children run in the background
trap 'kill $GP $LP 2>/dev/null; wait $GP $LP 2>/dev/null' EXIT INT TERM
for i in $(seq 1 180); do
  curl -s -m2 "http://127.0.0.1:$UPSTREAM_PORT/health" | grep -q ok && break
  kill -0 $LP 2>/dev/null || { tail -20 "$DATA_DIR/llama-server.log"; exit 1; }
  sleep 1
done
extra=(); [ -n "${WEB_PORT:-}" ] && extra=(--extra-port "$WEB_PORT")
python3 -I scripts/housho_gate.py --port "$PORT" "${extra[@]}" --upstream "http://127.0.0.1:$UPSTREAM_PORT" --state "$DATA_DIR/gate_sessions.json" &
GP=$!
wait $GP
