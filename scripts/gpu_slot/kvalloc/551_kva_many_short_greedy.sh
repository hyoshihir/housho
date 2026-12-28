#!/bin/bash
# muse-kvalloc (restored on the coordinator's instruction; it was planned before the identity slot 550 and had been withdrawn), ANSWER IDENTITY under greedy decoding on a workload cell (PROTOCOL-kvalloc.md rule 2 and section 7): scenario many_short, 12 GiB,
# arms fixed_ref16k, auto, dynamic. Not a capacity or speed row. Synthetic, NOT Terminal-Bench. Stated: up to 50 minutes.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
GREEDY=--greedy
arm many_short fixed_ref16k 12 g1 900
arm many_short auto 12 g1 900
arm many_short dynamic 12 g1 900
echo "end $(date -Is) gpu $($Q)"
