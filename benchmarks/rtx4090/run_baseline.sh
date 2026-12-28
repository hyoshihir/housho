#!/usr/bin/env bash
# Plain llama-server + DFlash (its own prompt cache: RAM 8 GiB default, slot checkpoints) under agent_cache_bench.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); OUT=${1:-$H/gate}; mkdir -p "$OUT"
$H/llama_server_dflash.sh 20561 > "$OUT/server_baseline.log" 2>&1 & P=$!
trap 'kill $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && break; sleep 2; done
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/VRAM server: /'
python3 -I $H/agent_cache_bench.py http://127.0.0.1:20561 chat "$OUT/baseline_chat.json"
