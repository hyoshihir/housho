#!/bin/bash
# muse-int (binary v30, the one of slot 3zzbf2f): re-run of the prefix_wait_test case list of 3zzbf2f with the corrected
# set-up. In 3zzbf2f the list ran with 1,024-row passes and four virtual-clock ownership checks FAILED (the creator
# finishes the 2,415-token prefix in 3 passes, before the test's stall / cancel). Here the pass is 128 rows (19 passes).
# (a) case list, defaults (the automatic cases set their switches themselves): every check expected to pass.
# (b) the same list with HOUSHO_PREFIX_AUTO_FULL=1 in the environment, i.e. the ownership cases run under the switch.
#     Fixed in advance from the CPU run of the same command (scripted engine): the ownership checks pass; exactly three
#     checks that assert switch-OFF row counts are expected to fail under the switch ("two creators: each prefix
#     evaluated once, none shared across", "the first context of each group evaluated its own prefix", "switch off:
#     each declared prefix once per scope (3 times), nothing automatic"). Any other FAIL is a failure of the switch.
# Greedy, strict page table. Every check line is printed. Stated: up to 30 minutes.
S=/tmp/claude-1000/s/361883821474/scratchpad
BIN=$S/int/bin/prefix_wait_test.v30
M=/home/shi3z/models/muse/gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
Q="nvidia-smi -i 0 --query-gpu=temperature.gpu,clocks.sm,memory.used --format=csv,noheader"
echo "start $(date -Is) gpu $($Q)"; sha256sum $BIN
export HOUSHO_NATIVE_BATCH=128 HOUSHO_DECODE_BATCH=128
unset HOUSHO_PREFIX_WAIT HOUSHO_PREFIX_WAIT_PROGRESS HOUSHO_PREFIX_WAIT_MAX_S HOUSHO_PREFIX_WAIT_VCLOCK HOUSHO_PREFIX_WAIT_TEST_OLD HOUSHO_PREFIX_AUTO_LCP HOUSHO_PREFIX_AUTO_FULL
cool() { for i in $(seq 60); do t=$(nvidia-smi -i 0 --query-gpu=temperature.gpu --format=csv,noheader); [ "$t" -le 68 ] && break; sleep 10; done; echo "cooled: $($Q)"; }
A="--n 16 --prefix 2415 --suffix 64 --gen 16 --chunk 128 --ctx-per-seq 4096"
F='^case|^  [a-z]|^    ok|FAIL|PREFIX|handovers|takeovers|together|waves|switch o|NOTE|rror|what\(\)'
cool; echo "=== (a) case list, defaults, 128 rows per pass"
HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 800 $BIN $M $A 2>&1 | grep -vE "^    backend" | grep -E "$F" | cut -c1-400
echo "(a) exit ${PIPESTATUS[0]} gpu $($Q)"
cool; echo "=== (b) the same with HOUSHO_PREFIX_AUTO_FULL=1 in the environment (three switch-off row-count checks expected to FAIL, see the header)"
HOUSHO_PREFIX_AUTO_FULL=1 HOUSHO_NATIVE_KV_GIB=12 HOUSHO_MUSE_KV_CHECK=1 HOUSHO_KV_POISON=1 timeout 800 $BIN $M $A 2>&1 | grep -vE "^    backend" | grep -E "$F" | cut -c1-400
echo "(b) exit ${PIPESTATUS[0]} gpu $($Q)"
echo "end $(date -Is) gpu $($Q)"
