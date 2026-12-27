#!/bin/bash
# muse-int, GPU confirmation of the AUTO_LCP replay (docs/muse-reprefill-study.md section 2, registered before the run): trace of the recorded
# default run, setting default, 16 snapshot places (cost and gain of the existing knob). Synthetic tokens, greedy; no agent, no Docker, no task. Stated: longer than 20 minutes (limit 3000 s).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v12; T=$W/tests/data/traces/muse_lcpd_s16ef_p16_on.trace.json; O=$W/results/muse-int/replay/lcp_gpu; mkdir -p $O
[ -e $O/lcpd_s16.json ] && { echo "lcpd_s16 exists: not run again"; exit 0; }
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "cooled: $($Q)"
export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48
unset HOUSHO_PREFIX_AUTO_LCP
echo "HOUSHO_PREFIX_AUTO_LCP=${HOUSHO_PREFIX_AUTO_LCP-unset}"
timeout 3000 $TR $M $T --recorded-clock 1.0 --snapshots 16 --seqs 48 --prefill-chunk 1024 --out $O/lcpd_s16.json --label lcpd_s16 > $O/lcpd_s16.txt 2> $O/lcpd_s16.err
echo "exit $? $(date -Is) gpu $($Q)"
grep -E "^EVENTS|^RESULT" $O/lcpd_s16.txt | cut -c1-900; tail -n 3 $O/lcpd_s16.err | cut -c1-300
python3 -I $W/scripts/replay_events_report.py $O/*.json
[ -e $O/lcpd.json ] && python3 -I $W/scripts/replay_events_report.py --diff $O/lcpd.json $O/lcpd_s16.json; python3 -I -c "import json,sys; [print(p.split(chr(47))[-1], {k:json.load(open(p))[\"stats\"].get(k) for k in (\"kv_free_positions\",\"snapshot_evictions\",\"mem_defers\",\"mem_waits\")}) for p in sys.argv[1:]]" $O/*.json
echo "end $(date -Is) gpu $($Q)"
