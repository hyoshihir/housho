#!/bin/bash
# Writes queue wrappers of the preliminary five-arm stage into the shared GPU queue directory (lane 6).
#   gen_pre_queue.sh <queue dir> <binary dir> p0                       the plumbing check
#   gen_pre_queue.sh <queue dir> <binary dir> <block: P1..P4> [T]      one block of five slots (T for P2, P4)
# Blocks, seeds and arm order: docs/test-time-scaling-protocol.md, addendum 1, A4. Nothing is started here.
set -u
QD=${1:?queue dir}; BIN=${2:?binary dir}; B=${3:?p0 or P1..P4}; T=${4:-0}
W=$(cd "$(dirname "$0")/../../.." && pwd)
wrap() {   # <file name> <environment> <arguments of run_pre.sh>
    printf '#!/bin/bash\n# tts-eval, PRELIMINARY five-arm stage on development tasks (not an official score): %s\ncd %s || exit 1\n%s BIN=%s exec scripts/gpu_slot/tts/run_pre.sh %s\n' "$3" "$W" "$2" "$BIN" "$3" > "$QD/$1"
    chmod +x "$QD/$1"; echo "queued $1"
}
case $B in
    p0) wrap 600_tts_pre_p0_plumbing.sh "PRE_TASKS=interleaved-vigenere,glycan-ms2-elucidation PRE_WALL_S=900" "p0 5 wall 7" ;;
    P1) i=0; for a in 1 2 3 4 5; do i=$((i + 1)); wrap 61${i}_tts_pre_P1_W_s1101_arm$a.sh "" "P1_W_s1101_arm$a $a wall 1101"; done ;;
    P1r2) wrap 612r_tts_pre_P1_W_s1101_arm2r.sh "" "P1_W_s1101_arm2r 2 wall 1101" ;;        # repeat of the arm 2 slot (addendum 1b)
    P2) [ "$T" -gt 0 ] || { echo "P2 needs T"; exit 2; }; i=0; for a in 2 3 4 5 1; do i=$((i + 1)); wrap 62${i}_tts_pre_P2_T_s1101_arm$a.sh "" "P2_T_s1101_arm$a $a token 1101 $T"; done ;;
    P3) i=0; for a in 3 4 5 1 2; do i=$((i + 1)); wrap 63${i}_tts_pre_P3_W_s2202_arm$a.sh "" "P3_W_s2202_arm$a $a wall 2202"; done ;;
    P4) [ "$T" -gt 0 ] || { echo "P4 needs T"; exit 2; }; i=0; for a in 4 5 1 2 3; do i=$((i + 1)); wrap 64${i}_tts_pre_P4_T_s2202_arm$a.sh "" "P4_T_s2202_arm$a $a token 2202 $T"; done ;;
    # addendum 2 (owner's refinement): arm 1 against the hierarchical arms 4b and 5b; arms 2-5 keep their P1 runs
    Q1) wrap 631_tts_pre_Q1_W_s1101_arm5b.sh "" "Q1_W_s1101_arm5b 5b wall 1101"; wrap 632_tts_pre_Q1_W_s1101_arm4b.sh "" "Q1_W_s1101_arm4b 4b wall 1101" ;;
    Q2) [ "$T" -gt 0 ] || { echo "Q2 needs T"; exit 2; }; i=0; for a in 4b 5b 1; do i=$((i + 1)); wrap 64${i}_tts_pre_Q2_T_s1101_arm$a.sh "" "Q2_T_s1101_arm$a $a token 1101 $T"; done ;;
    Q3) i=0; for a in 5b 1 4b; do i=$((i + 1)); wrap 65${i}_tts_pre_Q3_W_s2202_arm$a.sh "" "Q3_W_s2202_arm$a $a wall 2202"; done ;;
    Q4) [ "$T" -gt 0 ] || { echo "Q4 needs T"; exit 2; }; i=0; for a in 1 4b 5b; do i=$((i + 1)); wrap 66${i}_tts_pre_Q4_T_s2202_arm$a.sh "" "Q4_T_s2202_arm$a $a token 2202 $T"; done ;;
    # addendum 3 (owner's redesign): calibration of the single agent on the pilot set, then arms A-D there
    C1) wrap 671_tts_cal_C1_W_s1101_arm1.sh "PRE_SET=pilot" "C1_W_s1101_arm1 1 wall 1101" ;;
    # addendum 3a: plumbing check of the adaptive fork (two pilot tasks outside the calibration set; triggers lowered so that a fork happens)
    X0) wrap 672_tts_af_X0_plumbing.sh "PRE_SET=pilot PRE_TASKS=large-scale-text-editing,qemu-startup PRE_WALL_S=700 PRE_TSTAR=20000 PRE_AF_EXTRA='{\"af_same_error\":1,\"af_fail_streak\":1,\"af_gap_turns\":1}'" "${X0_ID:-X0} D wall 7" ;;
    # blocks E: W* T* G* from the calibration (arguments 4-6); E1..E4 as registered
    E1) i=0; for a in C D 4b; do i=$((i + 1)); wrap 68${i}_tts_af_E1_W_s1101_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E1_W_s1101_arm$a $a wall 1101"; done ;;
    E2) i=0; for a in 1 C; do i=$((i + 1)); wrap 69${i}_tts_af_E2_W_s2202_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E2_W_s2202_arm$a $a wall 2202"; done ;;
    E3) wrap 693_tts_af_E3_T_s1101_armC.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E3_T_s1101_armC C token 1101 $5" ;;
    E4) wrap 694_tts_af_E4_G_s1101_armC.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "E4_G_s1101_armC C gpu 1101 ${6:?G*}" ;;
    # addendum 3c: arm C2 (binary of 3c) and the second seed of arm A; F1..F4 in the order of priority
    F1) wrap 695_tts_af_F1_W_s2202_arm1.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F1_W_s2202_arm1 1 wall 2202"; wrap 696_tts_af_F1_W_s2202_armC2.sh "PRE_SET=pilot PRE_WALL_S=$4 PRE_TSTAR=$5" "F1_W_s2202_armC2 C2 wall 2202" ;;
    F2) wrap 697_tts_af_F2_W_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F2_W_s1101_armC2 C2 wall 1101" ;;
    F3) wrap 698_tts_af_F3_T_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F3_T_s1101_armC2 C2 token 1101 $5" ;;
    F4) wrap 699_tts_af_F4_G_s1101_armC2.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "F4_G_s1101_armC2 C2 gpu 1101 ${6:?G*}" ;;
    # addendum 4: answers to a stall, arms SA..SF (the owner's A..F of 2026-12-28). Y0: plumbing check of the fork at a stall (in no table).
    Y0) wrap 6a0_tts_stall_Y0_plumbing.sh "PRE_SET=pilot PRE_TASKS=large-scale-text-editing,qemu-startup PRE_WALL_S=700 PRE_TSTAR=${5:?T*} PRE_AF_EXTRA='{\"stall_turns\":4}'" "Y0_plumbing SD wall 7" ;;
    # addendum 4a: screen of the 14 eligible experience-training tasks with arm SA, two passes; the third slot of a pass is
    # filled to six at once with four pilot tasks (equal load; their results are the calibration check of the merged binary)
    R1|R2) sd=6606; [ "$B" = R2 ] && sd=7707; n=${B#R}
        wrap 6a${n}1_tts_screen_${B}a_s$sd.sh "PRE_SET=devwide PRE_TASKS=mteb-retrieve,path-tracing,portfolio-optimization,llm-inference-batching-scheduler,build-pov-ray,distribution-search PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "${B}a_s$sd SA wall $sd"
        wrap 6a${n}2_tts_screen_${B}b_s$sd.sh "PRE_SET=devwide PRE_TASKS=reshard-c4-data,compile-compcert,feal-linear-cryptanalysis,feal-differential-cryptanalysis,protein-assembly,bn-fit-modify PRE_WALL_S=$4 PRE_TSTAR=$5" "${B}b_s$sd SA wall $sd"
        wrap 6a${n}3_tts_screen_${B}c_s$sd.sh "PRE_SET=devwide PRE_TASKS=make-mips-interpreter,mteb-leaderboard,mailman,custom-memory-heap-crash,rstan-to-pystan,fix-ocaml-gc PRE_WALL_S=$4 PRE_TSTAR=$5" "${B}c_s$sd SA wall $sd" ;;
    # S1: equal wall clock, arms SA SB SC SD, three seeds, order rotated
    S1) i=0; for x in 3303:SA 3303:SB 3303:SC 3303:SD 4404:SD 4404:SC 4404:SB 4404:SA 5505:SB 5505:SD 5505:SA 5505:SC; do i=$((i + 1)); sd=${x%%:*}; a=${x##*:};
            wrap 6b$(printf %02d $i)_tts_stall_S1_W_s${sd}_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "S1_W_s${sd}_arm$a $a wall $sd"; done ;;
    S2) i=0; for x in 3303:SC 3303:SD 3303:SA 3303:SB 4404:SB 4404:SA 4404:SD 4404:SC 5505:SD 5505:SB 5505:SC 5505:SA; do i=$((i + 1)); sd=${x%%:*}; a=${x##*:};
            wrap 6c$(printf %02d $i)_tts_stall_S2_T_s${sd}_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "S2_T_s${sd}_arm$a $a token $sd $5"; done ;;
    S3) i=0; for x in 3303:SD 3303:SA 3303:SB 3303:SC 4404:SA 4404:SD 4404:SC 4404:SB 5505:SC 5505:SA 5505:SB 5505:SD; do i=$((i + 1)); sd=${x%%:*}; a=${x##*:};
            wrap 6d$(printf %02d $i)_tts_stall_S3_G_s${sd}_arm$a.sh "PRE_SET=pilot PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "S3_G_s${sd}_arm$a $a gpu $sd ${6:?G*}"; done ;;
    # K-Ia (addenda 5, 5a part 2, 5b): equal wall clock, arms K1 K3 K4 K4L, three seeds; the four arms of a seed adjacent, arm order
    # rotated over the seeds; each arm and seed is two slots of six (a: six comparison tasks; b: four + the two "first success" probe tasks)
    K0) wrap 6k00_tts_K0_plumbing.sh "PRE_SET=pilot PRE_TASKS=large-scale-text-editing,qemu-startup PRE_WALL_S=700 PRE_TSTAR=${5:?T*}" "K0_plumbing K4L wall 7" ;;   # the detector on the native binary, in no table
    K1) i=0; for x in 8101:K1 8101:K3 8101:K4 8101:K4L 8202:K3 8202:K4 8202:K4L 8202:K1 8303:K4 8303:K4L 8303:K1 8303:K3; do sd=${x%%:*}; a=${x##*:};
            i=$((i + 1)); wrap 6k$(printf %02d $i)_tts_K1a_W_s${sd}_arm$a.sh "PRE_SET=devwide PRE_TASKS=mailman,custom-memory-heap-crash,rstan-to-pystan,fix-ocaml-gc,mteb-retrieve,path-tracing PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "KIa_W_s${sd}_arm${a}_a $a wall $sd"
            i=$((i + 1)); wrap 6k$(printf %02d $i)_tts_K1a_W_s${sd}_arm$a.sh "PRE_SET=devwide PRE_TASKS=build-pov-ray,compile-compcert,protein-assembly,bn-fit-modify,dna-assembly,install-windows-3.11 PRE_WALL_S=$4 PRE_TSTAR=$5" "KIa_W_s${sd}_arm${a}_b $a wall $sd"; done ;;
    # KS (addendum 5c): ONE plumbing slot through the sealed harness (HOUSHO_SEAL=1), arm K3's settings, three tasks solved by every
    # arm at every seed of K-Ia, two sessions each. In no table of any arm; never compared with K-Ia.
    KS) wrap 6s01_tts_KS_seal_plumbing.sh "HOUSHO_SEAL=1 PRE_ATTEMPTS=2 PRE_SET=devwide PRE_TASKS=bn-fit-modify,mteb-retrieve,rstan-to-pystan PRE_WALL_S=${4:?W*} PRE_TSTAR=${5:?T*}" "KS_seal_plumbing K3 wall 9404" ;;
    *) echo "unknown block $B"; exit 2 ;;
esac
