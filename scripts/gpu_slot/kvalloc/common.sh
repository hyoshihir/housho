# muse-kvalloc slot scripts: shared settings (sourced). Synthetic workload, NOT Terminal-Bench. benchmarks/coop/PROTOCOL-kvalloc.md
S=/tmp/claude-1000/s/361883821474/scratchpad; W=/home/shi3z/git/housho-kvalloc
BIN=$S/kva/bin/hier_bench.kva2; BASE=$S/kva/bin/hier_bench.base_f0bc284; RING=$S/kva/bin/muse_kv_ring_check.kva2
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used,power.draw --format=csv,noheader"
OUT=$S/kva/raw; mkdir -p $OUT
export HOUSHO_NATIVE_BATCH=1024 HOUSHO_DECODE_BATCH=128
SW="HOUSHO_MUSE_KV_SHARED_CAP HOUSHO_MUSE_KV_REF_CTX HOUSHO_MUSE_KV_SPLIT_SURPLUS HOUSHO_MUSE_KV_SPLIT_AUTO HOUSHO_MUSE_KV_SHARED HOUSHO_MUSE_KV_SHARED_AFFINITY HOUSHO_KV_HOST_GIB HOUSHO_PREFIX_AUTO_LCP"
cool() { for i in $(seq 90); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "$1: cooled: $($Q)"; }
# run <binary> <tag> <timeout s> <"VAR=value ..." or ""> <arguments ...>: its own process from <= 68 C, GPU sampled every 5 s
run() {
  local bin=$1 tag=$2 to=$3 envs=$4; shift 4
  cool $tag
  ( while true; do nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active,memory.used --format=csv,noheader,nounits; sleep 5; done ) > $OUT/$tag.gpu.csv &
  local tp=$!
  ( for v in $SW; do unset $v; done; for e in $envs; do export "$e"; done
    timeout $to $bin $M --material $W/benchmarks/coop/data/material.txt --out $OUT/$tag.json "$@" 2>&1 | grep -E "HIER mixed workers|KVMIX|^  (global|local|both|arena|replies)|rror|what\(\)|HOUSHO_MUSE_KV" | cut -c1-700; echo "$tag: exit ${PIPESTATUS[0]}" )
  echo "$tag: end $(date -Is) gpu $($Q)"
  kill $tp 2>/dev/null
}
# arm <scenario> <arm> <budget GiB> <rep> <timeout>: one cell of the protocol (names as benchmarks/coop/kvmix.py)
# EXTRA="--hold 0": further arguments of the benchmark for every arm of the slot
# GREEDY=--greedy (with a repetition label g<n>): the greedy identity run of a cell; never a capacity row
arm() {
  local sc=$1 a=$2 b=$3 r=$4 to=$5 waves envs="" extra=""
  waves=$(python3 -I -c "import sys; sys.path.insert(0, '$W/benchmarks/coop'); import kvmix; print(kvmix.SCENARIOS['$sc'])")
  case $a in
    fixed_default) ;;
    fixed_ref16k) envs="HOUSHO_MUSE_KV_REF_CTX=16384" ;;
    auto) extra="--declare-mix" ;;
    auto_stale) envs="HOUSHO_MUSE_KV_SPLIT_AUTO=2048:48" ;;
    dynamic) envs="HOUSHO_MUSE_KV_SHARED=1" ;;
    dynamic_affinity) envs="HOUSHO_MUSE_KV_SHARED=1 HOUSHO_MUSE_KV_SHARED_AFFINITY=1" ;;
    dynamic_cap) envs="HOUSHO_MUSE_KV_SHARED=1 HOUSHO_MUSE_KV_SHARED_CAP=1" ;;
  esac
  run $BIN ${sc}__${a}__b${b}__r${r} $to "HOUSHO_NATIVE_KV_GIB=$b $envs" --mode kvmix --waves "$waves" --max-tokens 128 --deadline $((to - 60)) $extra $GREEDY $EXTRA
}
