#!/bin/bash
# muse-kvalloc, ANSWER IDENTITY RUN, not a capacity row (PROTOCOL-kvalloc.md section 8): the 72 contexts of many_short, official sampling,
# under conditions where the DEFAULT fixed split completes all of them, so that every context has a counterpart in all four arms.
# A budget that does this with idle contexts held is 64 GiB (CPU page model) and does not fit the card beside the weights; instead every
# context is released the moment it ends (--hold 0) at 24 GiB (CPU page model: 72 / 72 in the default arm). Repetition label i1.
# Every arm from <= 68 C. Synthetic, NOT Terminal-Bench. Stated: up to 45 minutes of wall time, about 26 minutes of GPU work.
source /home/shi3z/git/housho-kvalloc/scripts/gpu_slot/kvalloc/common.sh
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
EXTRA="--hold 0"
arm many_short fixed_default 24 i1 700
arm many_short dynamic 24 i1 700
arm many_short auto 24 i1 700
arm many_short fixed_ref16k 24 i1 700
echo "end $(date -Is) gpu $($Q)"
