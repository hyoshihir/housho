#!/usr/bin/env bash
# llama.cpp on the RTX 4090 under the same load as housho / housho3090: llama-bench, then llama-server
# (4 slots x 16k) without and with DFlash speculative decoding. Usage: compare_llamacpp.sh <out dir>
set -uo pipefail
OUT=$1; mkdir -p "$OUT"
L=/home/hayas/workspace/llama.cpp/build/bin
G=~/models/muse/gguf
IQ=$G/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf; Q4=$G/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; DF=$G/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
S=/tmp/claude-1000/-home-hayas-workspace-housho/35647976-a13a-43b6-8395-5296eead4af2/scratchpad
H=/home/hayas/workspace/housho/benchmarks/rtx4090
wait_up() { for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:20561/health | grep -q ok && return 0; sleep 2; done; return 1; }
stop() { kill $1 2>/dev/null; wait $1 2>/dev/null; sleep 3; }

echo "== llama-bench"
$L/llama-bench -m $IQ -m $Q4 -ngl 99 -fa 1 -p 512,2048 -n 128 -r 2 -o md 2>&1 | grep -E '^\|' | tee "$OUT/llama_bench.md"

for mode in plain dflash; do
  extra=(); [ $mode = dflash ] && extra=(--spec-type draft-dflash -md $DF -ngld 99)
  echo "== llama-server UD-IQ4_XS, 4 slots, $mode"
  $L/llama-server -m $IQ -ngl 99 -fa on -c 65536 -np 4 --jinja --host 127.0.0.1 --port 20561 "${extra[@]}" > "$OUT/server_$mode.log" 2>&1 &
  P=$!
  if ! wait_up; then echo "server ($mode) did not start"; tail -20 "$OUT/server_$mode.log"; stop $P; continue; fi
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/VRAM /'
  python3 -I $S/bench2.py 2>&1 | tee "$OUT/bench2_$mode.txt"
  TEMPLATE_KWARGS=1 python3 -I $S/prefill.py 2>&1 | tee "$OUT/prefill_$mode.txt"
  TEMPLATE_KWARGS=1 python3 -I $H/usecase_team.py 20561 "$OUT/usecase_team_llamacpp_$mode.md" 2>&1 | tee "$OUT/usecase_$mode.txt"
  grep -iE 'draft acceptance|accept' "$OUT/server_$mode.log" | tail -3
  stop $P
done
echo "== done"
