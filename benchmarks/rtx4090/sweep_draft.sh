#!/usr/bin/env bash
# DFlash draft length sweep (unified KV, full SWA cache) with decode_bench.py. Output: gate/sweep_draft.jsonl
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); OUT=$H/gate; mkdir -p "$OUT"
for n in ${NMAX:-3 6 10 15}; do
  $H/llama_server_dflash.sh 20561 --kv-unified --swa-full --spec-draft-n-max $n "$@" > "$OUT/server_nmax$n.log" 2>&1 & P=$!
  for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && break; sleep 2; done
  python3 -I $H/decode_bench.py http://127.0.0.1:20561 "nmax=$n $*" | tee -a "$OUT/sweep_draft.jsonl"
  kill $P; wait $P 2>/dev/null; sleep 3
done
