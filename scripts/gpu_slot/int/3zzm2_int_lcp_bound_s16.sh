#!/bin/bash
# muse-int, POOL-BOUND confirmation of snapshot places (docs/muse-reprefill-study.md section 8, registered before queuing): replay of the recorded default run, 16 places,
# Local pool set explicitly to 620 pages so that it binds. Synthetic tokens, greedy; no agent, no Docker, no task. Stated: longer than 20 minutes (limit 3000 s).
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
TR=$S/int/bin/trace_replay.v12; T=$W/tests/data/traces/muse_lcpdef_p16_on.trace.json; O=$W/results/muse-int/replay/lcp_gpu_bound; REF=$W/results/muse-int/replay/lcp_gpu; mkdir -p $O
[ -e $O/lcpd_L620_s16.json ] && { echo "lcpd_L620_s16 exists: not run again"; exit 0; }
[ -s $T ] && [ -x $TR ] && [ -s $M ] && [ -s $REF/lcpd.json ] && [ "$(strings $TR | grep -c HOUSHO_MUSE_KV_LOCAL_PAGES)" -ge 1 ] || { echo "PRE-FLIGHT FAILED: trace, binary, model or the 4-place result is missing ($T)"; exit 3; }
echo "pre-flight ok: $(ls -l $T | cut -c1-200)"
if pgrep -x housho-serve > /dev/null; then echo "a housho-serve is running: not started"; exit 4; fi
echo "start $(date -Is) gpu $($Q)"; sha256sum $TR
for i in $(seq 1 60); do [ "$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader)" -le 68 ] && break; sleep 10; done
echo "cooled: $($Q)"
export HOUSHO_PREFIX_WAIT=1 HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_LOCAL_PAGES=620
echo "HOUSHO_MUSE_KV_LOCAL_PAGES=$HOUSHO_MUSE_KV_LOCAL_PAGES (Local pool set explicitly: 593 pages were the 4-place peak, 642 the 16-place peak, of 1648)"
unset HOUSHO_PREFIX_AUTO_LCP
echo "HOUSHO_PREFIX_AUTO_LCP=${HOUSHO_PREFIX_AUTO_LCP-unset}"
timeout 3000 $TR $M $T --recorded-clock 1.0 --snapshots 16 --seqs 48 --prefill-chunk 1024 --out $O/lcpd_L620_s16.json --label lcpd_L620_s16 > $O/lcpd_L620_s16.txt 2> $O/lcpd_L620_s16.err
echo "exit $? $(date -Is) gpu $($Q)"
grep -E "^EVENTS|^RESULT" $O/lcpd_L620_s16.txt | cut -c1-900; tail -n 3 $O/lcpd_L620_s16.err | cut -c1-300
python3 -I $W/scripts/replay_events_report.py $O/*.json
python3 -I -c "import json,sys; [print(p.split(chr(47))[-1], {k:json.load(open(p))[\"stats\"].get(k) for k in (\"kv_free_positions\",\"snapshot_evictions\",\"mem_defers\",\"mem_waits\")}) for p in sys.argv[1:]]" $O/*.json
echo "end $(date -Is) gpu $($Q)"
python3 -I -c "
import json,sys
for p in sys.argv[1:]:
    d=json.load(open(p)); k=d['engine_memory']['kv_pools']; g=d['gpu']; G=k['global']; L=k['local']
    print(p.split('/')[-1], 'wall_s %.1f ms_per_step %.1f' % (d['wall_s'], d['ms_per_step']), 'hash', d['hash'], 'again_s %.1f' % d['stats']['prefill_again_row_share_s'],
      '| K/V in use at end GiB: global %.2f local %.2f' % (G['gpu_bytes_in_use']/2**30, L['gpu_bytes_in_use']/2**30),
      '| K/V in use peak at fit checks GiB: global %.2f local %.2f' % ((G['pages_total']-G['pages_free_min_at_fit_checks'])*G['page_bytes']/2**30, (L['pages_total']-L['pages_free_min_at_fit_checks'])*L['page_bytes']/2**30),
      '| reserved (process) MiB: model loaded %s, end %s' % (g['model_loaded']['process_used_mib'], g['after']['process_used_mib']),
      '| temp %s->%s max %s throttled %.3f' % (g['at_start']['temp_c'], g['after']['temp_c'], g['max_temp_c'], g['throttled_fraction']), '| fit refused: global only %d, local only %d, both %d' % (G['fit_refused_this_pool_only'], L['fit_refused_this_pool_only'], G['fit_refused_both_pools']), '| pages total global %d local %d' % (G['pages_total'], L['pages_total']), '| mem_defers %s mem_waits %s evictions %s' % (d['stats'].get('mem_defers'), d['stats'].get('mem_waits'), d['stats'].get('snapshot_evictions')))
" $REF/lcpd.json $REF/lcpd_s16.json $O/*.json
echo "end2 $(date -Is)"
