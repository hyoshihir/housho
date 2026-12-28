#!/usr/bin/env bash
# One GPU session: tuned llama-server + DFlash vs housho-serve (session_id / fork_from) on W4 (16 agents) and W2
# (fork), plus decode_bench on housho-serve.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); OUT=$H/gate
U="--kv-unified --swa-full --spec-draft-n-max 6 --cache-ram 16384"
WORKLOADS=w4,w2 $H/run_llama_cfg.sh tuned_w4 $U
cd "$R"
scripts/serve_rtx4090.sh 20561 > "$OUT/server_housho.log" 2>&1 & P=$!
trap 'kill $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:20561/v1/models >/dev/null 2>&1 && break; sleep 2; done
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/VRAM housho: /'
python3 -I $H/agent_cache_bench.py http://127.0.0.1:20561 session "$OUT/housho_session.json" w4,w2
python3 -I $H/decode_bench.py http://127.0.0.1:20561 housho | tee -a "$OUT/sweep_draft.jsonl"
