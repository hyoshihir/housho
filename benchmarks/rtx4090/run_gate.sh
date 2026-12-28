#!/usr/bin/env bash
# housho-gate + tuned llama-server (scripts/serve_llamacpp_rtx4090.sh) under agent_cache_bench in session mode:
# W4 and W2, then a restart of both processes and W3 (its first turns were seen in W4: from the disk cache).
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); OUT=$H/gate
export DATA_DIR=$OUT/gate-data; rm -rf "$DATA_DIR"; mkdir -p "$DATA_DIR"
cd "$R"
up() { scripts/serve_llamacpp_rtx4090.sh 20561 > "$OUT/gate_$1.log" 2>&1 & P=$!
       for i in $(seq 1 180); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && return 0; sleep 1; done; return 1; }
down() { kill $P; wait $P 2>/dev/null; sleep 3; }
trap 'kill $P 2>/dev/null' EXIT
up run1 || { tail "$OUT/gate_run1.log"; exit 1; }
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/VRAM gate: /'
python3 -I $H/agent_cache_bench.py http://127.0.0.1:20561 session "$OUT/gate_session.json" w4,w2
curl -s http://127.0.0.1:20561/v1/stats > "$OUT/gate_stats_run1.json"
down; du -sh "$DATA_DIR/kvcache"
up run2 || { tail "$OUT/gate_run2.log"; exit 1; }
python3 -I $H/agent_cache_bench.py http://127.0.0.1:20561 session "$OUT/gate_session_restart.json" w3
curl -s http://127.0.0.1:20561/v1/stats > "$OUT/gate_stats_run2.json"
down
