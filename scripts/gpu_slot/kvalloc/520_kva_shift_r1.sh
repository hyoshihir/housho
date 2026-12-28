#!/bin/bash
# muse-kvalloc, synthetic mixed-context workload (NOT Terminal-Bench): scenario shift, K/V budget 12 GiB, repetition 1, arms in this order: fixed_default fixed_ref16k auto auto_stale dynamic
# benchmarks/coop/PROTOCOL-kvalloc.md. Every run its own process from <= 68 C. Stated: up to 80 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
arm shift fixed_default 12 1 1000
arm shift fixed_ref16k 12 1 1000
arm shift auto 12 1 1000
arm shift auto_stale 12 1 1000
arm shift dynamic 12 1 1000
echo "end $(date -Is) gpu $($Q)"
