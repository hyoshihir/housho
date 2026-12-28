#!/bin/bash
# muse-kvalloc, synthetic mixed-context workload (NOT Terminal-Bench): scenario many_short, K/V budget 12 GiB, repetition 3, arms in this order: fixed_ref16k dynamic fixed_default auto
# benchmarks/coop/PROTOCOL-kvalloc.md. Every run its own process from <= 68 C. Stated: up to 60 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
arm many_short fixed_ref16k 12 3 900
arm many_short dynamic 12 3 900
arm many_short fixed_default 12 3 900
arm many_short auto 12 3 900
echo "end $(date -Is) gpu $($Q)"
