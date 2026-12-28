#!/bin/bash
# muse-int, RECALL BATTERY PILOT (made-up lab sessions, not benchmark tasks; development measurement): layout hybrid, working memory 4096.
# Registered in docs/muse-memory-tiers.md before the run. 6 main + 2 decoy sessions, 8 concurrent, context budget 12000, official sampling,
# binary bin_serve20, session seed 20261231. Stated: up to 30 minutes (session deadline 1500 s + model load).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=$W/results/muse-int/recall_pilot; JOB=recall_D4096
cd $W || exit 1
[ -e $OUT/$JOB.json ] && { echo "$JOB exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "cooled: $($Q)"; sha256sum $S/int/bin_serve20/housho-serve; cat $S/int/bin_serve20/commit.txt
mkdir -p $OUT/$JOB
unset HOUSHO_PREFIX_AUTO_LCP; export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48
$S/int/bin_serve20/housho-serve --model $M --seqs 16 --ctx-per-seq 65536 --port 8191 --data $OUT/$JOB/serve --snapshots 4 --prefill-chunk 1024 > $OUT/$JOB/serve.log 2>&1 &
SRV=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8191/v1/stats > /dev/null && break; kill -0 $SRV 2>/dev/null || { echo "housho-serve did not start"; tail -5 $OUT/$JOB/serve.log; exit 1; }; sleep 2; done
echo "server up $(date -Is) gpu $($Q)"
curl -sf -m 5 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_before.json
SERVE_TEST_TMP=$S/int/c3/pw timeout -s INT 1620 python3 benchmarks/recall/run_battery.py --url http://127.0.0.1:8191 --data $OUT/$JOB/serve --out $OUT/$JOB.json --layout hybrid --wm 4096 --tag pilot
echo "battery exit $? $(date -Is) gpu $($Q)"
curl -sf -m 5 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_after.json
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); print({k: a.get(k) for k in a if isinstance(a.get(k), (int, float))})" $OUT/$JOB/stats_after.json | cut -c1-1500
kill $SRV 2>/dev/null; for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
echo "server log lines with error/exception/nan/KV cache is full: $(grep -ciE "error|exception|nan|KV cache is full" $OUT/$JOB/serve.log)"
echo "end $(date -Is) gpu $($Q)"
