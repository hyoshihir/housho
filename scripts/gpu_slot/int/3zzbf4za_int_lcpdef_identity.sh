#!/bin/bash
# muse-int: REGRESSION for HOUSHO_PREFIX_AUTO_LCP default ON (Muse), part (a): INDEPENDENT tasks, reply equality switch off against default (PROTOCOL addendum 10, rule written before the run). Synthetic, not Terminal-Bench.
# Binary v33 = the commit of the default change. Official sampling, fixed seeds. Every run its own process from <= 68 C. Stated: up to 50 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/hier_bench.v33
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=$W/results/coop/raw/hierscale; mkdir -p $OUT
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128 HOUSHO_NATIVE_KV_GIB=48
run() { # tag, timeout, args...
  local tag=$1 to=$2; shift 2
  for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "$tag: cooled: $($Q)"
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active,memory.used --format=csv,noheader,nounits; sleep 5; done ) > $OUT/$tag.gpu.csv &
  local tp=$!
  timeout $to $BIN $M --material $W/benchmarks/coop/data/material.txt --out $OUT/$tag.json "$@" 2>&1 | grep -E "HIER|^  |^    |rror|what\(\)" | cut -c1-1200
  echo "$tag: exit ${PIPESTATUS[0]} $(date -Is) gpu $($Q)"
  kill $tp 2>/dev/null
  python3 -I - $OUT/$tag.gpu.csv $tag <<'PY'
import sys
rows = [[x.strip() for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") >= 5]
load = [r for r in rows if float(r[4]) >= 50] or rows
if load:
    t = [float(r[1]) for r in load]; ck = [float(r[2]) for r in load]; p = [float(r[3]) for r in load]
    print("%s: GPU under load (%d samples of 5 s): temperature %.0f-%.0f C, clock min %.0f mean %.0f MHz, power mean %.0f max %.0f W, throttle reasons %s"
          % (sys.argv[2], len(load), min(t), max(t), min(ck), sum(ck) / len(ck), sum(p) / len(p), max(p), " ".join(sorted(set(r[5] for r in load)))))
PY
}
C="--levels 2048,8192,4096 --branch 1,1,2"
unset HOUSHO_PREFIX_AUTO_LCP HOUSHO_PREFIX_AUTO_FULL HOUSHO_PREFIX_WAIT HOUSHO_MUSE_KV_REF_CTX HOUSHO_MUSE_KV_SPLIT_SURPLUS
X="--mode mixed --workers 32 --long-every 4 --long 16384 --short 2048 --max-tokens 128"
# 32 independent tasks (8 x 16K + 24 x 2K, nothing in common above the system turn), each declaring ITS OWN prefix:
# order off, default, default, off
HOUSHO_PREFIX_AUTO_LCP=0 run g_ind32_declare_off1 500 $X --declare
run g_ind32_declare_default1 500 $X --declare
run g_ind32_declare_default2 500 $X --declare
HOUSHO_PREFIX_AUTO_LCP=0 run g_ind32_declare_off2 500 $X --declare
# the same tasks declaring nothing
HOUSHO_PREFIX_AUTO_LCP=0 run g_ind32_plain_off 500 $X
run g_ind32_plain_default 500 $X
# the switch still switches: three-level cell, one declared boundary. =0 must give the old path (29,854 rows),
# the default the shared one (19,455 rows); reply hash 700a90b3ecca5a02 in both
C="--levels 2048,8192,4096 --branch 1,1,2"
HOUSHO_PREFIX_AUTO_LCP=0 run g_w32_auto_off 400 --mode tree --arm auto $C --workers 32
run g_w32_auto_default 400 --mode tree --arm auto $C --workers 32
# case list with the new default (128-row passes, strict page table, greedy): no failed check allowed
for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "case list: cooled: $($Q)"
sha256sum $S/int/bin/prefix_wait_test.v33
HOUSHO_NATIVE_BATCH=128 HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 800 $S/int/bin/prefix_wait_test.v33 $M --n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096 2>&1 | grep -vE "^    backend" | grep -E '^case|^  [a-z]|^    ok|FAIL|PREFIX|family default|variable unset|rror|what\(\)' | cut -c1-300
echo "case list exit ${PIPESTATUS[0]} gpu $($Q)"
python3 -I - $OUT <<'PY'
import json, sys, glob, os
for f in sorted(glob.glob(sys.argv[1] + "/g_*.json")):
    j = json.load(open(f)); t = os.path.basename(f)[:-5]
    v = [float(l.split(",")[6]) for l in open(f[:-5] + ".gpu.csv") if l.count(",") >= 6]
    print("REG %s | replies %s | rows %s | wall %.1f s | plan %.4f s, snapshot copies %.4f s | completed %s errors %s | waits %s auto waits %s auto parks %s time-outs %s give-ups %s | peak memory.used %.0f MiB" % (
        t, j.get("replies_hash"), j.get("prompt_rows_evaluated"), j.get("wall_s", 0), j.get("step_plan_s") or 0, j.get("snapshot_copy_s") or 0, j.get("completed"), j.get("errors"),
        j.get("prefix_waits"), j.get("prefix_auto_waits"), j.get("prefix_auto_parks"), j.get("prefix_wait_timeouts"), j.get("prefix_auto_giveups"), max(v) if v else -1))
PY
echo "end $(date -Is) gpu $($Q)"
