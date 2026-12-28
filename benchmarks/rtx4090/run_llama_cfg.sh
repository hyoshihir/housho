#!/usr/bin/env bash
# llama-server + DFlash with extra args under agent_cache_bench (plain chat client).
# Usage: run_llama_cfg.sh <name> [llama-server args...]   -> gate/<name>_chat.json, gate/server_<name>.log
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); OUT=$H/gate; mkdir -p "$OUT"; NAME=$1; shift
$H/llama_server_dflash.sh 20561 "$@" > "$OUT/server_$NAME.log" 2>&1 & P=$!
trap 'kill $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && break; sleep 2; done
curl -s -m2 http://127.0.0.1:20561/health | grep -q ok || { echo "server $NAME did not start"; tail -15 "$OUT/server_$NAME.log"; exit 1; }
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed "s/^/VRAM $NAME: /"
grep -h "prompt sharing" "$OUT/server_$NAME.log"
python3 -I $H/agent_cache_bench.py http://127.0.0.1:20561 chat "$OUT/${NAME}_chat.json" ${WORKLOADS:-w1,w2}
