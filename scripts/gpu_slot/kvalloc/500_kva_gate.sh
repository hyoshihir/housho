#!/bin/bash
# muse-kvalloc, correctness gate BEFORE any workload (PROTOCOL-kvalloc.md sections 4, 5): shared arena (HOUSHO_MUSE_KV_SHARED=1)
# under the fork / snapshot / copy-on-write / eviction matrix and the random stress with page-table check and poison;
# negative controls; default path of this branch against the base commit's binary; fixed / auto / dynamic greedy identity.
# Synthetic, NOT Terminal-Bench. Stated: up to 45 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
export OMP_NUM_THREADS=8
K=$S/kva/ring; IDS=/home/shi3z/git/housho-ext/muse-study/ref/long2675.hf_ids.txt
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN $BASE $RING
PAT="^IDENT|^CLEAN|^MATRIX|^STRESS|STOPPED|EXCEPTION|DIFFERENT|NaN/Inf:|MUSE_KV_RING_CHECK|FAILED|FAULT|HOUSHO_MUSE_KV_SHARED"
rc() { dir=$1; name=$2; to=$3; shift 3; echo "=== $name: $*"; nice -n 10 timeout $to $RING $M --ids $IDS --out $K/$dir "$@" > $K/$dir/$name.log 2>&1; echo "EXIT $name $? $(date -Is) gpu $($Q)"; grep -E "$PAT" $K/$dir/$name.log | sort | uniq -c | cut -c1-600 | head -16; }
grep -q "MUSE_KV_RING_CHECK clean ok" $K/full/clean.log || { echo "SKIPPED: no clean references"; exit 4; }
export HOUSHO_MUSE_KV_SHARED=1
rc full matrix_shared 700 --mode matrix --ring 1 --many 4
rc t4 stress_shared_s2 300 --layers 4 --mode stress --ring 1 --window 200 --ops 4000 --seed 2
rc t4 stress_shared_s7 300 --layers 4 --mode stress --ring 1 --window 200 --ops 4000 --seed 7
HOUSHO_MUSE_KV_SHARED_AFFINITY=1 rc t4 stress_shared_aff_s3 300 --layers 4 --mode stress --ring 1 --window 200 --ops 4000 --seed 3
echo "--- negative controls with the arena on: each of the three must end FAILED / EXCEPTION"
rc neg counts 60 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault counts
rc neg early 60 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault early
rc neg stale 60 --layers 4 --mode stress --ring 1 --window 200 --ops 300 --seed 1 --fault stale
unset HOUSHO_MUSE_KV_SHARED
echo "--- default path against the base commit (rule 1), and the arena on the same workload (rule 2): replies hash"
X="--mode mixed --workers 24 --long-every 6 --long 8192 --short 2048 --max-tokens 64"
run $BASE id_base_sampled 400 "HOUSHO_NATIVE_KV_GIB=48" $X
run $BIN id_mine_sampled 400 "HOUSHO_NATIVE_KV_GIB=48" $X
run $BIN id_shared_sampled 400 "HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_SHARED=1" $X
run $BASE id_base_greedy 400 "HOUSHO_NATIVE_KV_GIB=48" $X --greedy
run $BIN id_mine_greedy 400 "HOUSHO_NATIVE_KV_GIB=48" $X --greedy
run $BIN id_shared_greedy 400 "HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_SHARED=1 HOUSHO_MUSE_KV_CHECK=1" $X --greedy
echo "--- kvmix, greedy, three arms (rule 2): per-context hashes"
G="--mode kvmix --waves 2048:12,8192:2,16384:1 --max-tokens 64 --greedy"
run $BIN idk_fixed_greedy 400 "HOUSHO_NATIVE_KV_GIB=48" $G
run $BIN idk_auto_greedy 400 "HOUSHO_NATIVE_KV_GIB=48" $G --declare-mix
run $BIN idk_dynamic_greedy 400 "HOUSHO_NATIVE_KV_GIB=48 HOUSHO_MUSE_KV_SHARED=1" $G
python3 -I - $OUT <<'PY'
import json, sys, os
d = sys.argv[1]
def h(t):
    p = os.path.join(d, t + ".json")
    return json.load(open(p)) if os.path.exists(p) else None
for a, b in (("id_base_sampled", "id_mine_sampled"), ("id_base_sampled", "id_shared_sampled"), ("id_base_greedy", "id_mine_greedy"), ("id_base_greedy", "id_shared_greedy")):
    x, y = h(a), h(b)
    if not x or not y: print("GATE identity %s vs %s: MISSING" % (a, b)); continue
    print("GATE identity %s vs %s: %s (%016x / %016x), completed %s / %s" % (a, b, "EQUAL" if x["replies_hash"] == y["replies_hash"] else "DIFFERENT", int(x["replies_hash"]), int(y["replies_hash"]), x["completed"], y["completed"]))
ref = h("idk_fixed_greedy")
for b in ("idk_auto_greedy", "idk_dynamic_greedy"):
    y = h(b)
    if not ref or not y: print("GATE identity kvmix %s: MISSING" % b); continue
    rh = {c["id"]: c["reply_hash"] for c in ref["contexts_detail"] if c["reason"] != "error"}
    yh = {c["id"]: c["reply_hash"] for c in y["contexts_detail"] if c["reason"] != "error"}
    both = sorted(set(rh) & set(yh))
    print("GATE identity kvmix fixed vs %s: %d contexts completed in both, %d different" % (b, len(both), sum(rh[k] != yh[k] for k in both)))
PY
echo "end $(date -Is) gpu $($Q)"
