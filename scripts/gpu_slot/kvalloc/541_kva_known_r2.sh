#!/bin/bash
# muse-kvalloc, synthetic mixed-context workload (NOT Terminal-Bench): scenario known_120x2k_8x32k, K/V budget 48 GiB, repetition 2, arms in this order: dynamic fixed_ref16k
# benchmarks/coop/PROTOCOL-kvalloc.md. Every run its own process from <= 68 C. Stated: up to 45 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
arm known_120x2k_8x32k dynamic 48 2 1200
arm known_120x2k_8x32k fixed_ref16k 48 2 1200
echo "end $(date -Is) gpu $($Q)"
