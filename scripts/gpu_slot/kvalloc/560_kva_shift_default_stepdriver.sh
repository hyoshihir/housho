#!/bin/bash
# muse-kvalloc, re-run of the DEFAULT fixed arm of shift (12 GiB, official sampling) with the step-indexed workload driver
# (PROTOCOL-kvalloc.md section 9; binary hier_bench.kva3 = engine sources of kva2 + benchmarks/coop/hier_bench.cpp of the driver fix).
# 3 processes, labels d1 - d3, each from <= 68 C. Synthetic, NOT Terminal-Bench. Stated: up to 30 minutes of wall time, about 20 of GPU work.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
BIN=$S/kva/bin/hier_bench.kva3
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
for r in d1 d2 d3; do arm shift fixed_default 12 $r 560; done
echo "end $(date -Is) gpu $($Q)"
