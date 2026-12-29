#!/bin/bash
# muse-int, RECALL BATTERY, RETRIEVAL VARIANT, INTERVENTION 2x2 + B reference (made-up lab sessions, not benchmark tasks; development measurement): arm C + value pin (pin_fetched 2048).
# Registered in docs/muse-memory-tiers.md section 13 before queuing. 6 retrieval + 2 decoy sessions, 8 concurrent, context budget 12000, stall_turns 1000 (log written, never a stall), official sampling,
# binary bin_serve22 (one binary for the five arms; not comparable with 3zzl1-5), session seed 20261231. Stated: up to 30 minutes (session deadline 1500 s + model load).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
OUT=$W/results/muse-int/recall_pin; JOB=recall_Cv
cd $W || exit 1
[ -e $OUT/$JOB.json ] && { echo "$JOB exists: not run again"; exit 0; }
[ -x $S/int/bin_serve22/housho-serve ] && [ -s $M ] && grep -q "def retrieval" benchmarks/recall/lab.py && grep -q "pin-format" benchmarks/recall/run_battery.py && [ "$(sha256sum < $S/int/bin_serve22/housho-serve | cut -c1-64)" = 5d8333d49bb0ce8dffd370a698b7b852c2cdf7e9f4a93e0da7d880acf7141553 ] && [ -s $S/int/bin_serve22/preflight.txt ] || { echo "PRE-FLIGHT FAILED: frozen server, model, lab variant, harness option or the recorded CPU pre-flight is missing"; exit 3; }
echo "pre-flight ok: $(tail -n 1 $S/int/bin_serve22/preflight.txt | cut -c1-120)"
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
if ss -ltn | grep -q ":8191 "; then echo "port 8191 is taken by another program: not started"; exit 5; fi
echo "start $(date -Is) gpu $($Q)"
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "cooled: $($Q)"; sha256sum $S/int/bin_serve22/housho-serve; cat $S/int/bin_serve22/commit.txt
mkdir -p $OUT/$JOB
unset HOUSHO_PREFIX_AUTO_LCP; export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48
$S/int/bin_serve22/housho-serve --model $M --seqs 16 --ctx-per-seq 65536 --port 8191 --data $OUT/$JOB/serve --snapshots 4 --prefill-chunk 1024 > $OUT/$JOB/serve.log 2>&1 &
SRV=$!
for i in $(seq 1 150); do curl -sf -m 2 http://127.0.0.1:8191/v1/stats > /dev/null && break; kill -0 $SRV 2>/dev/null || { echo "housho-serve did not start"; tail -5 $OUT/$JOB/serve.log; exit 1; }; sleep 2; done
echo "server up $(date -Is) gpu $($Q)"
curl -sf -m 5 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_before.json
SERVE_TEST_TMP=$S/int/c3/pw timeout -s INT 1620 python3 benchmarks/recall/run_battery.py --url http://127.0.0.1:8191 --data $OUT/$JOB/serve --out $OUT/$JOB.json --layout external --wm 2048 --variant retrieval --stall-turns 1000 --tag pnCv --pin-fetched 2048
echo "battery exit $? $(date -Is) gpu $($Q)"
curl -sf -m 5 http://127.0.0.1:8191/v1/stats > $OUT/$JOB/stats_after.json
python3 -I -c "import json,sys; a=json.load(open(sys.argv[1])); print({k: a.get(k) for k in a if isinstance(a.get(k), (int, float))})" $OUT/$JOB/stats_after.json | cut -c1-1500
kill $SRV 2>/dev/null; for i in $(seq 1 20); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
echo "server log lines with error/exception/nan/KV cache is full: $(grep -ciE "error|exception|nan|KV cache is full" $OUT/$JOB/serve.log)"
python3 -I -c "import json,sys; s=json.load(open(sys.argv[1]))[\"summary\"]; print({k: s[k] for k in (\"sessions_run\",\"contamination_hit_sessions\",\"contamination_hit_sessions_strict\",\"invalid\",\"variant\",\"stall_turns\",\"layout\",\"wm\",\"turns\",\"generated\",\"fetches\",\"fetch_chars\",\"compactions\",\"rows_again\")})" $OUT/$JOB.json
python3 -I scripts/recall_pilot_carrier.py $OUT --variant retrieval 2>&1 | cut -c1-600
echo "end $(date -Is) gpu $($Q)"
