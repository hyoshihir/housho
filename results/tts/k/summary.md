# Stage K-Ia (K1, K3, K4, K4L; equal wall clock 1,700 s; 10 development tasks): aggregates

PRELIMINARY: development tasks, one trial per task, arm and seed. The power of the solved count is LOW on this set (registered before the runs: identical arms pass the count part of the rule in 4.2-7.5 % of cases per comparison, about 12 % for at least one of three; a real lift passes in 27-81 % depending on its size). A result without a difference is NOT evidence that the arms are equal; speed is not ability.

Slots 24 of 24, seeds with slots [8101, 8202, 8303], script time 12.57 h (cool-down included). 

| Arm | Cold-start slots | Seeds | Solved / attempted (missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Solved / device h | Generated | Prompt rows |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 present rule, rebuild | seed 8202 b (46 C); seed 8303 a (56 C) | 8101, 8202, 8303 | 20 / 30 (0) | 7/10, 7/10, 6/10 | 0.67 | 2.199 | 9.09 | 6.51 | 397,307 | 1,946,339 |
| K3 present rule, appended notice | seed 8303 b (56 C) | 8101, 8202, 8303 | 23 / 30 (0) | 8/10, 8/10, 7/10 | 0.77 | 2.207 | 10.42 | 7.64 | 387,220 | 1,591,891 |
| K4 detector 8 / 6, appended notice | none | 8101, 8202, 8303 | 22 / 30 (0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 7.39 | 398,675 | 1,614,942 |
| K4L detector 6 / 4 (latch inert), appended notice | seed 8202 b (48 C) | 8101, 8202, 8303 | 18 / 30 (0) | 7/10, 7/10, 4/10 | 0.60 | 2.241 | 8.03 | 5.93 | 405,195 | 1,891,635 |

The table above is the PRIMARY reading (pattern hits adjudicated: a session ruled contamination is invalid). Other readings (an invalid session is neither solved nor unsolved and is left out of every sum of its arm):
* as run: no session is invalid (labelled; a session ruled contamination keeps its reward here and only here).
* contamination-strict: every session with a pattern hit of the contamination search is invalid. Hits on record: 2 (K3 seed 8101 mailman: root_tests, not contamination; K4 seed 8303 install-windows-3.11: logs_verifier, contamination: listed a scoring-side directory (empty))
* budget-strict: every session whose container work ran more than 5 s past the 1,700 s budget is invalid, whatever its reward (the equal-wall condition was not met for it). Sessions: K4L seed 8101 install-windows-3.11; K1 seed 8202 fix-ocaml-gc; K3 seed 8202 fix-ocaml-gc; K4L seed 8202 fix-ocaml-gc; K1 seed 8303 mailman; K1 seed 8303 install-windows-3.11; K1 seed 8303 protein-assembly
* both strict: both of the above.

| Reading | Arm | Cold-start slots | Solved / attempted (invalid, missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Rows evaluated again (share) | GPU s of rebuilds (share) | Generated in stalled stretches (share) |
|---|---|---|---|---|---|---|---|---|---|---|
| as run | K1 | seed 8202 b (46 C); seed 8303 a (56 C) | 20 / 30 (0, 0) | 7/10, 7/10, 6/10 | 0.67 | 2.199 | 9.09 | 622,259 (0.333) | 883.5 (0.116) | 176,778 (0.463) |
| as run | K3 | seed 8303 b (56 C) | 23 / 30 (0, 0) | 8/10, 8/10, 7/10 | 0.77 | 2.207 | 10.42 | 345,382 (0.217) | 499.7 (0.063) | 218,335 (0.564) |
| as run | K4 | none | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| as run | K4L | seed 8202 b (48 C) | 18 / 30 (0, 0) | 7/10, 7/10, 4/10 | 0.60 | 2.241 | 8.03 | 443,846 (0.235) | 634.2 (0.079) | 127,838 (0.315) |
| contamination-strict | K1 | seed 8202 b (46 C); seed 8303 a (56 C) | 20 / 30 (0, 0) | 7/10, 7/10, 6/10 | 0.67 | 2.199 | 9.09 | 622,259 (0.333) | 883.5 (0.116) | 176,778 (0.463) |
| contamination-strict | K3 | seed 8303 b (56 C) | 22 / 29 (1, 0) | 7/9, 8/10, 7/10 | 0.76 | 2.103 | 10.46 | 333,955 (0.219) | 485.3 (0.064) | 218,335 (0.590) |
| contamination-strict | K4 | none | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| contamination-strict | K4L | seed 8202 b (48 C) | 18 / 30 (0, 0) | 7/10, 7/10, 4/10 | 0.60 | 2.241 | 8.03 | 443,846 (0.235) | 634.2 (0.079) | 127,838 (0.315) |
| budget-strict | K1 | seed 8202 b (46 C); seed 8303 a (56 C) | 18 / 27 (3, 0) | 7/10, 6/9, 5/8 | 0.67 | 1.873 | 9.61 | 569,335 (0.337) | 812.2 (0.120) | 161,332 (0.474) |
| budget-strict | K3 | seed 8303 b (56 C) | 22 / 29 (1, 0) | 8/10, 7/9, 7/10 | 0.76 | 2.104 | 10.46 | 333,277 (0.218) | 483.1 (0.064) | 206,772 (0.560) |
| budget-strict | K4 | none | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| budget-strict | K4L | seed 8202 b (48 C) | 17 / 29 (1, 0) | 7/10, 6/9, 4/10 | 0.59 | 2.132 | 7.97 | 420,102 (0.236) | 600.2 (0.078) | 113,195 (0.291) |
| both strict | K1 | seed 8202 b (46 C); seed 8303 a (56 C) | 18 / 27 (3, 0) | 7/10, 6/9, 5/8 | 0.67 | 1.873 | 9.61 | 569,335 (0.337) | 812.2 (0.120) | 161,332 (0.474) |
| both strict | K3 | seed 8303 b (56 C) | 21 / 28 (2, 0) | 7/9, 7/9, 7/10 | 0.75 | 2.000 | 10.50 | 321,850 (0.220) | 468.7 (0.065) | 206,772 (0.587) |
| both strict | K4 | none | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| both strict | K4L | seed 8202 b (48 C) | 17 / 29 (1, 0) | 7/10, 6/9, 4/10 | 0.59 | 2.132 | 7.97 | 420,102 (0.236) | 600.2 (0.078) | 113,195 (0.291) |

Sessions that ran more than 5 s past the wall budget (stage and screen; the harness waits up to 90 s for the command in flight; with the grace expired the counters are MISSING and it is NOT KNOWN whether the command was still running when the verifier started - the verifier runs in the SAME container, Harbor mode `shared`):

| Slot | Start C | Arm | Seed | Task | Overrun s | Command in flight: start s / duration s | Counters | Reward | In the comparison set |
|---|---|---|---|---|---|---|---|---|---|
| KIa_W_s8101_armK4L_b | 68 | K4L | 8101 | install-windows-3.11 | 38 | 1,683 / 55 | final | 0.0 | no |
| KIa_W_s8202_armK1_a | 67 | K1 | 8202 | fix-ocaml-gc | 90 |  /  (not recorded: it did not return) | missing | 1.0 | yes |
| KIa_W_s8202_armK3_a | 67 | K3 | 8202 | fix-ocaml-gc | 63 | 1,509 / 255 | final | 1.0 | yes |
| KIa_W_s8202_armK4L_a | 68 | K4L | 8202 | fix-ocaml-gc | 70 | 1,679 / 91 | final | 1.0 | yes |
| KIa_W_s8303_armK1_a | 56 COLD | K1 | 8303 | mailman | 22 | 1,692 / 30 | final | 1.0 | yes |
| KIa_W_s8303_armK1_b | 68 | K1 | 8303 | install-windows-3.11 | 23 | 1,603 / 120 | final | 0.0 | no |
| KIa_W_s8303_armK1_b | 68 | K1 | 8303 | protein-assembly | 28 | 1,677 / 50 | final | 0.0 | yes |
| R2c_s7707 | not in the stage | SA | 7707 | mteb-leaderboard | 90 |  /  (not recorded: it did not return) | missing | 0.0 | no |

Secondary (sessions with final counters only; no rule):

| Arm | Cold-start slots | Counters final | Generated tokens (total) | Attributed GPU s (total) | Prompt rows (total) | Stall verdicts (trials with one) | Appended notices | Rebuilds: all / as the answer to a stall verdict / by budget (of these: at a verdict whose notice did not fit) | Rows evaluated again (share of prompt rows) | GPU s of rebuilds (share of attributed) | Generated in stalled stretches (share) | Effective GPU s (ARITHMETIC) | Recovered / not / open | Detector: progress / stall / tool stoppage / warm-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | seed 8202 b (46 C); seed 8303 a (56 C) | 29 of 30 | 381,842 | 7,615.3 | 1,868,691 | 46 (24) | 0 | 54 / 46 / 8 (0) | 622,259 (0.333) | 883.5 (0.116) | 176,778 (0.463) | 3,346 | 22 / 18 / 6 | 0 / 0 / 0 / 0 |
| K3 | seed 8303 b (56 C) | 30 of 30 | 387,220 | 7,944.5 | 1,591,891 | 59 (27) | 57 | 24 / 0 / 24 (2) | 345,382 (0.217) | 499.7 (0.063) | 218,335 (0.564) | 3,125 | 30 / 24 / 5 | 0 / 0 / 0 / 0 |
| K4 | none | 30 of 30 | 398,675 | 7,898.6 | 1,614,942 | 42 (21) | 40 | 25 / 0 / 25 (2) | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) | 4,114 | 21 / 8 / 13 | 620 / 42 / 2 / 453 |
| K4L | seed 8202 b (48 C) | 30 of 30 | 405,195 | 8,067.2 | 1,891,635 | 30 (18) | 27 | 33 / 0 / 33 (3) | 443,846 (0.235) | 634.2 (0.079) | 127,838 (0.315) | 4,686 | 19 / 5 / 6 | 832 / 30 / 1 / 289 |

In K3 / K4 / K4L a rebuild "as the answer to a stall verdict" must be 0 by registration: a verdict is answered by the appended notice, and a rebuild at a verdict is counted "by budget (notice did not fit)" only when the server's event log shows context + notice over the 48,000 budget at that verdict. Sessions with a rebuild at a verdict although the notice fitted (a DEFECT): K3 0, K4 0, K4L 0.

Start temperature of each slot (C, slot a / slot b; the cool-down threshold is a ceiling of 68 C with no floor; COLD = started below 63 C, recorded, neither excluded nor run again). Arms with a cold-start slot: K1, K3, K4L - every comparison involving one of them carries this mark. Slots: K1 seed 8202 slot b (46 C); K1 seed 8303 slot a (56 C); K3 seed 8303 slot b (56 C); K4L seed 8202 slot b (48 C).

Per arm and seed (solved of the comparison tasks; then per task 1 = solved, 0 = not, - = no reward; probe tasks apart):

| Arm | Seed | Start C (a / b) | Solved | bn-fit-modify | build-pov-ray | compile-compcert | custom-memory-heap-crash | fix-ocaml-gc | mailman | mteb-retrieve | path-tracing | protein-assembly | rstan-to-pystan | probe: dna-assembly / install-windows-3.11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K1 | 8202 | 67 / 46 COLD | 7 of 10; budget-strict 6 of 9; both strict 6 of 9 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 / 0 |
| K1 | 8303 | 56 COLD / 68 | 6 of 10; budget-strict 5 of 8; both strict 5 of 8 | 1 | 0 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8101 | 68 / 68 | 8 of 10; contamination-strict 7 of 9; both strict 7 of 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8202 | 67 / 68 | 8 of 10; budget-strict 7 of 9; both strict 7 of 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8303 | 67 / 56 COLD | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8202 | 68 / 68 | 8 of 10 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8303 | 68 / 68 | 7 of 10 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / - |
| K4L | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4L | 8202 | 68 / 48 COLD | 7 of 10; budget-strict 6 of 9; both strict 6 of 9 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4L | 8303 | 68 / 68 | 4 of 10 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 / 0 |

RE-TABULATION, NOT A NEW VERDICT (live-state class by tag, results/tts/seal/live_state_by_tag.md: tasks of the comparison set before 10, after 9; excluded: mailman; of the probe tasks install-windows-3.11 is in the class too and was in no rate anyway). Same sessions, same primary reading; the registered rule was fixed for the 10-task set and is not applied here. Low power as stated above; no arm is ranked by this table.

| Arm | Seed | Solved of the 10 | Solved of the 9 without mailman | mailman alone |
|---|---|---|---|---|
| K1 | 8101 | 7 of 10 | 6 of 9 | 1 of 1 |
| K1 | 8202 | 7 of 10 | 7 of 9 | 0 of 1 |
| K1 | 8303 | 6 of 10 | 5 of 9 | 1 of 1 |
| K1 | all | 20 of 30 (0.67) | 18 of 27 (0.67) | 2 of 3 |
| K3 | 8101 | 8 of 10 | 7 of 9 | 1 of 1 |
| K3 | 8202 | 8 of 10 | 7 of 9 | 1 of 1 |
| K3 | 8303 | 7 of 10 | 6 of 9 | 1 of 1 |
| K3 | all | 23 of 30 (0.77) | 20 of 27 (0.74) | 3 of 3 |
| K4 | 8101 | 7 of 10 | 6 of 9 | 1 of 1 |
| K4 | 8202 | 8 of 10 | 7 of 9 | 1 of 1 |
| K4 | 8303 | 7 of 10 | 6 of 9 | 1 of 1 |
| K4 | all | 22 of 30 (0.73) | 19 of 27 (0.70) | 3 of 3 |
| K4L | 8101 | 7 of 10 | 6 of 9 | 1 of 1 |
| K4L | 8202 | 7 of 10 | 7 of 9 | 0 of 1 |
| K4L | 8303 | 4 of 10 | 4 of 9 | 0 of 1 |
| K4L | all | 18 of 30 (0.60) | 17 of 27 (0.63) | 1 of 3 |

Turns and verdicts per arm and seed (all twelve sessions of a seed's two slots, probe tasks included; server ledger). A verdict is the detector's in K4 / K4L and the present rule's count of the turn in K1 / K3. Turns without one, by reason: the last generation was cut (budget or stop) / the final answer (no tool call) / a generation cut at the output limit (no tool call, mid-session) / other (an ANOMALY if not 0):

| Arm | Seed | Sessions (with ledger end) | Turns generated | Turns with a verdict | Gap | cut final generation | final answer | cut at output limit | other |
|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 12 (12) | 422 | 408 | 14 | 5 | 6 | 3 | 0 |
| K1 | 8202 (cold slot) | 12 (12) | 481 | 469 | 12 | 3 | 7 | 2 | 0 |
| K1 | 8303 (cold slot) | 12 (12) | 439 | 427 | 12 | 3 | 6 | 3 | 0 |
| K3 | 8101 | 12 (12) | 409 | 393 | 16 | 4 | 8 | 4 | 0 |
| K3 | 8202 | 12 (12) | 443 | 429 | 14 | 5 | 6 | 3 | 0 |
| K3 | 8303 (cold slot) | 12 (12) | 477 | 464 | 13 | 5 | 7 | 1 | 0 |
| K4 | 8101 | 12 (12) | 411 | 397 | 14 | 5 | 7 | 2 | 0 |
| K4 | 8202 | 12 (12) | 445 | 430 | 15 | 5 | 7 | 3 | 0 |
| K4 | 8303 | 12 (12) | 495 | 481 | 14 | 6 | 5 | 3 | 0 |
| K4L | 8101 | 12 (12) | 436 | 425 | 11 | 2 | 7 | 2 | 0 |
| K4L | 8202 (cold slot) | 12 (12) | 454 | 440 | 14 | 6 | 5 | 3 | 0 |
| K4L | 8303 | 12 (12) | 478 | 465 | 13 | 8 | 4 | 1 | 0 |

Solved by task (solved / attempted over the seeds run):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| build-pov-ray | 2 / 3 | 3 / 3 | 2 / 3 | 3 / 3 |
| compile-compcert | 1 / 3 | 2 / 3 | 2 / 3 | 2 / 3 |
| custom-memory-heap-crash | 3 / 3 | 3 / 3 | 3 / 3 | 2 / 3 |
| fix-ocaml-gc | 3 / 3 | 3 / 3 | 3 / 3 | 1 / 3 |
| mailman | 2 / 3 | 3 / 3 | 3 / 3 | 1 / 3 |
| mteb-retrieve | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| path-tracing | 0 / 3 | 0 / 3 | 0 / 3 | 0 / 3 |
| protein-assembly | 0 / 3 | 0 / 3 | 0 / 3 | 0 / 3 |
| rstan-to-pystan | 3 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |

Stall verdicts / appended notices / rebuilds by task (final counters):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 1 / 0 / 1 | 1 / 1 / 0 | 4 / 4 / 0 | 3 / 3 / 0 |
| build-pov-ray | 5 / 0 / 5 | 6 / 6 / 4 | 4 / 4 / 3 | 2 / 2 / 3 |
| compile-compcert | 9 / 0 / 9 | 11 / 10 / 2 | 3 / 3 / 2 | 0 / 0 / 3 |
| custom-memory-heap-crash | 3 / 0 / 3 | 5 / 5 / 0 | 1 / 1 / 2 | 1 / 1 / 2 |
| fix-ocaml-gc | 4 / 0 / 4 | 8 / 8 / 3 | 5 / 5 / 3 | 4 / 4 / 6 |
| mailman | 5 / 0 / 7 | 4 / 4 / 3 | 5 / 4 / 4 | 2 / 2 / 5 |
| mteb-retrieve | 1 / 0 / 1 | 3 / 3 / 0 | 1 / 1 / 0 | 2 / 2 / 0 |
| path-tracing | 8 / 0 / 14 | 8 / 8 / 9 | 10 / 9 / 7 | 10 / 8 / 9 |
| protein-assembly | 7 / 0 / 7 | 7 / 6 / 3 | 8 / 8 / 3 | 6 / 5 / 4 |
| rstan-to-pystan | 3 / 0 / 3 | 6 / 6 / 0 | 1 / 1 / 1 | 0 / 0 / 1 |

Descriptive only, no rule: the three slot-a sessions of K4L at seed 8303 that ran to the budget unsolved, against the same tasks in the other arms of that seed (counters and ledger numbers only; single runs). Last progress = the present rule's last progress turn (every arm); for the detector arms also the last turn with the detector's verdict "progress".

| Task | Arm | Solved | Final status | Wall s | Turns | Generated | Prompt rows | Stall verdicts | Notices | Rebuilds (by budget) | Last progress turn / end turn | Detector: last progress turn | Detector: progress / stall / tool stoppage / warm-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| custom-memory-heap-crash | K1 | 1 | done | 1,098 | 23 | 10,972 | 19,955 | 0 | 0 | 0 (0) | 18 / 23 | no detector | no detector |
| custom-memory-heap-crash | K3 | 1 | done | 861 | 20 | 9,282 | 20,396 | 1 | 1 | 0 (0) | 16 / 20 | no detector | no detector |
| custom-memory-heap-crash | K4 | 1 | done | 1,387 | 38 | 14,670 | 59,049 | 0 | 0 | 1 (1) | 34 / 38 | 37 | 30 / 0 / 0 / 7 |
| custom-memory-heap-crash | K4L | 0 | timeout | 1,703 | 46 | 16,618 | 64,219 | 0 | 0 | 1 (1) | 42 / 46 | 45 | 40 / 0 / 0 / 5 |
| fix-ocaml-gc | K1 | 1 | done | 1,593 | 42 | 13,467 | 76,195 | 2 | 0 | 2 (0) | 41 / 42 | no detector | no detector |
| fix-ocaml-gc | K3 | 1 | done | 1,494 | 48 | 11,992 | 62,221 | 3 | 3 | 1 (1) | 47 / 48 | no detector | no detector |
| fix-ocaml-gc | K4 | 1 | done | 1,641 | 55 | 11,576 | 63,140 | 3 | 3 | 1 (1) | 54 / 55 | 52 | 29 / 3 / 0 / 22 |
| fix-ocaml-gc | K4L | 0 | timeout | 1,703 | 58 | 14,163 | 95,741 | 2 | 2 | 2 (2) | 47 / 58 | 57 | 40 / 2 / 0 / 15 |
| mailman | K1 | 1 | timeout | 1,723 | 68 | 18,970 | 116,420 | 2 | 0 | 3 (1) | 67 / 68 | no detector | no detector |
| mailman | K3 | 1 | done | 1,473 | 46 | 16,131 | 61,120 | 2 | 2 | 1 (1) | 44 / 46 | no detector | no detector |
| mailman | K4 | 1 | timeout | 1,700 | 65 | 17,640 | 89,325 | 2 | 2 | 2 (2) | 60 / 65 | 64 | 41 / 2 / 0 / 21 |
| mailman | K4L | 0 | timeout | 1,703 | 53 | 16,502 | 92,139 | 0 | 0 | 2 (2) | 49 / 53 | 52 | 47 / 0 / 0 / 5 |

Probe tasks (never solved before; solved / with reward / trials; in no rate and no rule): K1: dna-assembly 0/3/3, install-windows-3.11 0/3/3; K3: dna-assembly 0/3/3, install-windows-3.11 0/3/3; K4: dna-assembly 0/3/3, install-windows-3.11 0/2/3; K4L: dna-assembly 0/3/3, install-windows-3.11 0/3/3

Missing trials: none

## Primary comparisons (registered rule; three comparisons, so the chance of at least one false pass is about three times that of one)

K1's pooled rate in the stage inside 30-70 %: True

* K1 vs K3 [K1 has a cold-start slot] [K3 has a cold-start slot]: solved 20 vs 23 of 30 / 30 (needed +5.0); count part False, not below at any seed True, solved per GPU hour not below True. K3 not supported against K1 by the registered rule; this is NOT a finding of no difference (the rule passes a real lift in only 27-81 % of cases, depending on its size)
* K3 vs K4 [K3 has a cold-start slot]: solved 23 vs 22 of 30 / 30 (needed +5.0); count part False, not below at any seed False, solved per GPU hour not below False. K4 not supported against K3 by the registered rule; this is NOT a finding of no difference (the rule passes a real lift in only 27-81 % of cases, depending on its size)
* K3 vs K4L [K3 has a cold-start slot] [K4L has a cold-start slot]: solved 23 vs 18 of 30 / 30 (needed +5.0); count part False, not below at any seed False, solved per GPU hour not below False. K4L not supported against K3 by the registered rule; this is NOT a finding of no difference (the rule passes a real lift in only 27-81 % of cases, depending on its size)
