#!/bin/bash
# muse-int, COOPERATIVE workload (not Terminal-Bench): pool split, the workload the surplus switch cannot help (120 x 2K + 8 x 32K, 48 GiB; 99 of 128 at the default reference in slot 3zzbf4z) with the EXISTING HOUSHO_MUSE_KV_REF_CTX lowered to 16,384. No new mechanism.
# Binary v32 as in 3zzbf4z (built before the AUTO_LCP default change; nothing declared here). One run, own process from <= 68 C. Stated: up to 20 minutes.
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
unset HOUSHO_MUSE_KV_SPLIT_SURPLUS HOUSHO_PREFIX_AUTO_LCP
HOUSHO_MUSE_KV_REF_CTX=16384 run v_long128_ref16k 1100 --mode mixed --workers 128 --long-every 16 --long 32768 --short 2048 --max-tokens 128
python3 -I - $OUT <<'PY'
import json, sys, glob, os
for f in sorted(glob.glob(sys.argv[1] + "/v_*.json")):
    j = json.load(open(f)); kv = j.get("kv", {}); t = os.path.basename(f)[:-5]
    v = [float(l.split(",")[6]) for l in open(f[:-5] + ".gpu.csv") if l.count(",") >= 6]
    out = ["POOLS " + t, "completed %s errors %s deferrals %s wall %.1f s" % (j.get("completed"), j.get("errors"), j.get("mem_defers"), j.get("wall_s", 0)), "replies %016x" % int(j.get("replies_hash")), "peak memory.used %.0f MiB" % (max(v) if v else -1)]
    for p in ("global", "local"):
        k = kv.get(p, {})
        out.append("%s: capacity %s pages (%.2f GB), in use %.2f GB, fewest free %s, refused this pool only %s, both %s" % (p, k.get("pages_total"), k.get("pages_total", 0) * k.get("page_bytes", 0) / 1e9, k.get("gpu_bytes_in_use", 0) / 1e9, k.get("pages_free_min_at_fit_checks"), k.get("fit_refused_this_pool_only"), k.get("fit_refused_both_pools")))
    print(" | ".join(out))
PY
echo "end $(date -Is) gpu $($Q)"
