#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): pool split, HOUSHO_MUSE_KV_SPLIT_SURPLUS=1 (default off): budget the capped Global pool cannot use goes to the Local pool (PROTOCOL addendum 9, added 2026-12-27)
# Same workloads and REF 65536 as slot 3zzbf3d, where 71 of 128 contexts ended with "KV cache is full". Every run its own process from <= 68 C. Stated: up to 60 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-muse-int
BIN=$S/int/bin/hier_bench.v32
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
C="--levels 2048,8192,4096 --branch 1,1,2"
X="--mode mixed --workers 128 --long-every 0 --short 2048 --max-tokens 128"
export HOUSHO_MUSE_KV_REF_CTX=65536 HOUSHO_MUSE_KV_SPLIT_SURPLUS=1
run u_ind128_ref64k_surplus 700 $X
run u_hier128_ref64k_surplus 700 --mode tree --arm hier $C --workers 128
run u_mix128_ref64k_surplus 1000 --mode mixed --workers 128 --long-every 4 --long 16384 --short 2048 --max-tokens 128
# Long contexts that need the Global pool (8 x 32,768 + 120 x 2,048; the benchmark's positions per sequence are then
# 32K+, so the Global pool is NOT capped and there is no surplus): default ref, switch off then on. Expected: the
# same pool sizes and the same replies; refusals per pool reported.
unset HOUSHO_MUSE_KV_REF_CTX
HOUSHO_MUSE_KV_SPLIT_SURPLUS=0 run u_long128_refdefault_off 1100 --mode mixed --workers 128 --long-every 16 --long 32768 --short 2048 --max-tokens 128
HOUSHO_MUSE_KV_SPLIT_SURPLUS=1 run u_long128_refdefault_surplus 1100 --mode mixed --workers 128 --long-every 16 --long 32768 --short 2048 --max-tokens 128
# what each run got and used: pool capacities, pages in use, fewest free, refusals per pool, replies, peak memory.used
python3 -I - $OUT <<'PY'
import json, sys, glob, os
for f in sorted(glob.glob(sys.argv[1] + "/u_*.json")):
    j = json.load(open(f)); kv = j.get("kv", {}); t = os.path.basename(f)[:-5]
    v = [float(l.split(",")[6]) for l in open(f[:-5] + ".gpu.csv") if l.count(",") >= 6]
    out = ["POOLS " + t, "completed %s errors %s deferrals %s wall %.1f s" % (j.get("completed"), j.get("errors"), j.get("mem_defers"), j.get("wall_s", 0)), "replies " + str(j.get("replies_hash")), "peak memory.used %.0f MiB" % (max(v) if v else -1)]
    for p in ("global", "local"):
        k = kv.get(p, {})
        out.append("%s: capacity %s pages (%.2f GB), in use %.2f GB, fewest free %s, refused this pool only %s, both %s" % (p, k.get("pages_total"), k.get("pages_total", 0) * k.get("page_bytes", 0) / 1e9, k.get("gpu_bytes_in_use", 0) / 1e9, k.get("pages_free_min_at_fit_checks"), k.get("fit_refused_this_pool_only"), k.get("fit_refused_both_pools")))
    print(" | ".join(out))
PY
echo "end $(date -Is) gpu $($Q)"
