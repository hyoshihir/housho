# Stage K-Ia (K1, K3, K4, K4L; equal wall clock 1,700 s; 10 development tasks): aggregates

PRELIMINARY: development tasks, one trial per task, arm and seed. The power of the solved count is LOW on this set (registered before the runs: identical arms pass the count part of the rule in 4.2-7.5 % of cases per comparison, about 12 % for at least one of three; a real lift passes in 27-81 % depending on its size). A result without a difference is NOT evidence that the arms are equal; speed is not ability.

Slots 18 of 24, seeds with slots [8101, 8202, 8303], script time 9.50 h (cool-down included). **INCOMPLETE: no pooled verdict is drawn from a part of the stage; the rows below are single runs.**

| Arm | Seeds | Solved / attempted (missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Solved / device h | Generated | Prompt rows |
|---|---|---|---|---|---|---|---|---|---|
| K1 present rule, rebuild | 8101, 8202 | 14 / 20 (0) | 7/10, 7/10 | 0.70 | 1.465 | 9.56 | 6.83 | 266,659 | 1,299,951 |
| K3 present rule, appended notice | 8101, 8202 | 16 / 20 (0) | 8/10, 8/10 | 0.80 | 1.440 | 11.11 | 7.90 | 254,695 | 1,018,689 |
| K4 detector 8 / 6, appended notice | 8101, 8202, 8303 | 22 / 30 (0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 7.39 | 398,675 | 1,614,942 |
| K4L detector 6 / 4 (latch inert), appended notice | 8101, 8202 | 14 / 20 (0) | 7/10, 7/10 | 0.70 | 1.483 | 9.44 | 6.81 | 269,967 | 1,217,294 |

The table above is the PRIMARY reading (pattern hits adjudicated: a session ruled contamination is invalid). Other readings (an invalid session is neither solved nor unsolved and is left out of every sum of its arm):
* as run: no session is invalid (labelled; a session ruled contamination keeps its reward here and only here).
* contamination-strict: every session with a pattern hit of the contamination search is invalid. Hits on record: 2 (K3 seed 8101 mailman: root_tests, not contamination; K4 seed 8303 install-windows-3.11: logs_verifier, contamination: listed a scoring-side directory (empty))
* budget-strict: every session whose container work ran more than 5 s past the 1,700 s budget is invalid, whatever its reward (the equal-wall condition was not met for it). Sessions: K4L seed 8101 install-windows-3.11; K1 seed 8202 fix-ocaml-gc; K3 seed 8202 fix-ocaml-gc; K4L seed 8202 fix-ocaml-gc
* both strict: both of the above.

| Reading | Arm | Solved / attempted (invalid, missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Rows evaluated again (share) | GPU s of rebuilds (share) | Generated in stalled stretches (share) |
|---|---|---|---|---|---|---|---|---|---|
| as run | K1 | 14 / 20 (0, 0) | 7/10, 7/10 | 0.70 | 1.465 | 9.56 | 417,599 (0.342) | 597.9 (0.120) | 114,470 (0.456) |
| as run | K3 | 16 / 20 (0, 0) | 8/10, 8/10 | 0.80 | 1.440 | 11.11 | 215,647 (0.212) | 312.5 (0.060) | 133,886 (0.526) |
| as run | K4 | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| as run | K4L | 14 / 20 (0, 0) | 7/10, 7/10 | 0.70 | 1.483 | 9.44 | 280,721 (0.231) | 398.6 (0.075) | 74,306 (0.275) |
| contamination-strict | K1 | 14 / 20 (0, 0) | 7/10, 7/10 | 0.70 | 1.465 | 9.56 | 417,599 (0.342) | 597.9 (0.120) | 114,470 (0.456) |
| contamination-strict | K3 | 15 / 19 (1, 0) | 7/9, 8/10 | 0.79 | 1.336 | 11.23 | 204,220 (0.215) | 298.2 (0.062) | 133,886 (0.563) |
| contamination-strict | K4 | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| contamination-strict | K4L | 14 / 20 (0, 0) | 7/10, 7/10 | 0.70 | 1.483 | 9.44 | 280,721 (0.231) | 398.6 (0.075) | 74,306 (0.275) |
| budget-strict | K1 | 13 / 19 (1, 0) | 7/10, 6/9 | 0.68 | 1.381 | 9.41 | 417,599 (0.342) | 597.9 (0.120) | 114,470 (0.456) |
| budget-strict | K3 | 15 / 19 (1, 0) | 8/10, 7/9 | 0.79 | 1.337 | 11.22 | 203,542 (0.213) | 295.9 (0.061) | 122,323 (0.517) |
| budget-strict | K4 | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| budget-strict | K4L | 13 / 19 (1, 0) | 7/10, 6/9 | 0.68 | 1.374 | 9.46 | 256,977 (0.232) | 364.5 (0.074) | 59,663 (0.235) |
| both strict | K1 | 13 / 19 (1, 0) | 7/10, 6/9 | 0.68 | 1.381 | 9.41 | 417,599 (0.342) | 597.9 (0.120) | 114,470 (0.456) |
| both strict | K3 | 14 / 18 (2, 0) | 7/9, 7/9 | 0.78 | 1.233 | 11.35 | 192,115 (0.216) | 281.5 (0.063) | 122,323 (0.557) |
| both strict | K4 | 22 / 30 (0, 0) | 7/10, 8/10, 7/10 | 0.73 | 2.194 | 10.03 | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) |
| both strict | K4L | 13 / 19 (1, 0) | 7/10, 6/9 | 0.68 | 1.374 | 9.46 | 256,977 (0.232) | 364.5 (0.074) | 59,663 (0.235) |

Sessions that ran more than 5 s past the wall budget (stage and screen; the harness waits up to 90 s for the command in flight; with the grace expired the counters are MISSING and it is NOT KNOWN whether the command was still running when the verifier started - the verifier runs in the SAME container, Harbor mode `shared`):

| Slot | Arm | Seed | Task | Overrun s | Command in flight: start s / duration s | Counters | Reward | In the comparison set |
|---|---|---|---|---|---|---|---|---|
| KIa_W_s8101_armK4L_b | K4L | 8101 | install-windows-3.11 | 38 | 1,683 / 55 | final | 0.0 | no |
| KIa_W_s8202_armK1_a | K1 | 8202 | fix-ocaml-gc | 90 |  /  (not recorded: it did not return) | missing | 1.0 | yes |
| KIa_W_s8202_armK3_a | K3 | 8202 | fix-ocaml-gc | 63 | 1,509 / 255 | final | 1.0 | yes |
| KIa_W_s8202_armK4L_a | K4L | 8202 | fix-ocaml-gc | 70 | 1,679 / 91 | final | 1.0 | yes |
| R2c_s7707 | SA | 7707 | mteb-leaderboard | 90 |  /  (not recorded: it did not return) | missing | 0.0 | no |

Secondary (sessions with final counters only; no rule):

| Arm | Counters final | Generated tokens (total) | Attributed GPU s (total) | Prompt rows (total) | Stall verdicts (trials with one) | Appended notices | Rebuilds: all / as the answer to a stall verdict / by budget (of these: at a verdict whose notice did not fit) | Rows evaluated again (share of prompt rows) | GPU s of rebuilds (share of attributed) | Generated in stalled stretches (share) | Effective GPU s (ARITHMETIC) | Recovered / not / open | Detector: progress / stall / tool stoppage / warm-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 19 of 20 | 251,194 | 4,972.2 | 1,222,303 | 29 (15) | 0 | 35 / 29 / 6 (0) | 417,599 (0.342) | 597.9 (0.120) | 114,470 (0.456) | 2,180 | 15 / 11 / 3 | 0 / 0 / 0 / 0 |
| K3 | 20 of 20 | 254,695 | 5,182.5 | 1,018,689 | 36 (17) | 35 | 15 / 0 / 15 (1) | 215,647 (0.212) | 312.5 (0.060) | 133,886 (0.526) | 2,261 | 17 / 16 / 3 | 0 / 0 / 0 / 0 |
| K4 | 30 of 30 | 398,675 | 7,898.6 | 1,614,942 | 42 (21) | 40 | 25 / 0 / 25 (2) | 344,883 (0.214) | 493.7 (0.063) | 162,906 (0.409) | 4,114 | 21 / 8 / 13 | 620 / 42 / 2 / 453 |
| K4L | 20 of 20 | 269,967 | 5,337.8 | 1,217,294 | 18 (13) | 16 | 21 / 0 / 21 (2) | 280,721 (0.231) | 398.6 (0.075) | 74,306 (0.275) | 3,380 | 13 / 2 / 3 | 535 / 18 / 1 / 190 |

In K3 / K4 / K4L a rebuild "as the answer to a stall verdict" must be 0 by registration: a verdict is answered by the appended notice, and a rebuild at a verdict is counted "by budget (notice did not fit)" only when the server's event log shows context + notice over the 48,000 budget at that verdict. Sessions with a rebuild at a verdict although the notice fitted (a DEFECT): K3 0, K4 0, K4L 0.

Start temperature of each slot (C, slot a / slot b; the cool-down threshold is a ceiling of 68 C with no floor; COLD = started below 63 C, recorded, neither excluded nor run again). Arms with a cold-start slot: K1, K4L - every comparison involving one of them carries this mark. Slots: K1 seed 8202 slot b (46 C); K4L seed 8202 slot b (48 C).

Per arm and seed (solved of the comparison tasks; then per task 1 = solved, 0 = not, - = no reward; probe tasks apart):

| Arm | Seed | Start C (a / b) | Solved | bn-fit-modify | build-pov-ray | compile-compcert | custom-memory-heap-crash | fix-ocaml-gc | mailman | mteb-retrieve | path-tracing | protein-assembly | rstan-to-pystan | probe: dna-assembly / install-windows-3.11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K1 | 8202 | 67 / 46 COLD | 7 of 10; budget-strict 6 of 9; both strict 6 of 9 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8101 | 68 / 68 | 8 of 10; contamination-strict 7 of 9; both strict 7 of 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8202 | 67 / 68 | 8 of 10; budget-strict 7 of 9; both strict 7 of 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8202 | 68 / 68 | 8 of 10 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8303 | 68 / 68 | 7 of 10 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / - |
| K4L | 8101 | 68 / 68 | 7 of 10 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4L | 8202 | 68 / 48 COLD | 7 of 10; budget-strict 6 of 9; both strict 6 of 9 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 0 / 0 |

Turns and verdicts per arm and seed (all twelve sessions of a seed's two slots, probe tasks included; server ledger). A verdict is the detector's in K4 / K4L and the present rule's count of the turn in K1 / K3. Turns without one, by reason: the last generation was cut (budget or stop) / the final answer (no tool call) / a generation cut at the output limit (no tool call, mid-session) / other (an ANOMALY if not 0):

| Arm | Seed | Sessions (with ledger end) | Turns generated | Turns with a verdict | Gap | cut final generation | final answer | cut at output limit | other |
|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 12 (12) | 422 | 408 | 14 | 5 | 6 | 3 | 0 |
| K1 | 8202 (cold slot) | 12 (12) | 481 | 469 | 12 | 3 | 7 | 2 | 0 |
| K3 | 8101 | 12 (12) | 409 | 393 | 16 | 4 | 8 | 4 | 0 |
| K3 | 8202 | 12 (12) | 443 | 429 | 14 | 5 | 6 | 3 | 0 |
| K4 | 8101 | 12 (12) | 411 | 397 | 14 | 5 | 7 | 2 | 0 |
| K4 | 8202 | 12 (12) | 445 | 430 | 15 | 5 | 7 | 3 | 0 |
| K4 | 8303 | 12 (12) | 495 | 481 | 14 | 6 | 5 | 3 | 0 |
| K4L | 8101 | 12 (12) | 436 | 425 | 11 | 2 | 7 | 2 | 0 |
| K4L | 8202 (cold slot) | 12 (12) | 454 | 440 | 14 | 6 | 5 | 3 | 0 |

Solved by task (solved / attempted over the seeds run):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 2 / 2 | 2 / 2 | 3 / 3 | 2 / 2 |
| build-pov-ray | 2 / 2 | 2 / 2 | 2 / 3 | 2 / 2 |
| compile-compcert | 1 / 2 | 2 / 2 | 2 / 3 | 2 / 2 |
| custom-memory-heap-crash | 2 / 2 | 2 / 2 | 3 / 3 | 2 / 2 |
| fix-ocaml-gc | 2 / 2 | 2 / 2 | 3 / 3 | 1 / 2 |
| mailman | 1 / 2 | 2 / 2 | 3 / 3 | 1 / 2 |
| mteb-retrieve | 2 / 2 | 2 / 2 | 3 / 3 | 2 / 2 |
| path-tracing | 0 / 2 | 0 / 2 | 0 / 3 | 0 / 2 |
| protein-assembly | 0 / 2 | 0 / 2 | 0 / 3 | 0 / 2 |
| rstan-to-pystan | 2 / 2 | 2 / 2 | 3 / 3 | 2 / 2 |

Stall verdicts / appended notices / rebuilds by task (final counters):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 4 / 0 | 2 / 2 / 0 |
| build-pov-ray | 3 / 0 / 3 | 3 / 3 / 2 | 4 / 4 / 3 | 1 / 1 / 2 |
| compile-compcert | 6 / 0 / 6 | 8 / 7 / 1 | 3 / 3 / 2 | 0 / 0 / 2 |
| custom-memory-heap-crash | 3 / 0 / 3 | 4 / 4 / 0 | 1 / 1 / 2 | 1 / 1 / 1 |
| fix-ocaml-gc | 2 / 0 / 2 | 5 / 5 / 2 | 5 / 5 / 3 | 2 / 2 / 4 |
| mailman | 3 / 0 / 4 | 2 / 2 / 2 | 5 / 4 / 4 | 2 / 2 / 3 |
| mteb-retrieve | 0 / 0 / 0 | 2 / 2 / 0 | 1 / 1 / 0 | 2 / 2 / 0 |
| path-tracing | 5 / 0 / 10 | 5 / 5 / 6 | 10 / 9 / 7 | 5 / 4 / 6 |
| protein-assembly | 5 / 0 / 5 | 3 / 3 / 2 | 8 / 8 / 3 | 3 / 2 / 2 |
| rstan-to-pystan | 2 / 0 / 2 | 4 / 4 / 0 | 1 / 1 / 1 | 0 / 0 / 1 |

Probe tasks (never solved before; solved / with reward / trials; in no rate and no rule): K1: dna-assembly 0/2/2, install-windows-3.11 0/2/2; K3: dna-assembly 0/2/2, install-windows-3.11 0/2/2; K4: dna-assembly 0/3/3, install-windows-3.11 0/2/3; K4L: dna-assembly 0/2/2, install-windows-3.11 0/2/2

Missing trials: none

## Primary comparisons (registered rule; three comparisons, so the chance of at least one false pass is about three times that of one)

K1's pooled rate in the stage inside 30-70 %: not known yet

* K1 vs K3 [K1 has a cold-start slot]: not complete (three seeds of both arms are needed)
* K3 vs K4: not complete (three seeds of both arms are needed)
* K3 vs K4L [K4L has a cold-start slot]: not complete (three seeds of both arms are needed)
