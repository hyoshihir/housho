#!/bin/bash
# muse-kvalloc, synthetic mixed-context workload (NOT Terminal-Bench): scenario few_long, K/V budget 48 GiB, repetition 1, arms in this order: fixed_default auto dynamic
# benchmarks/coop/PROTOCOL-kvalloc.md. Every run its own process from <= 68 C. Stated: up to 45 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
arm few_long fixed_default 48 1 900
arm few_long auto 48 1 900
arm few_long dynamic 48 1 900
echo "end $(date -Is) gpu $($Q)"
