# Stage K-Ia (K1, K3, K4, K4L; equal wall clock 1,700 s; 10 development tasks): aggregates

PRELIMINARY: development tasks, one trial per task, arm and seed. The power of the solved count is LOW on this set (registered before the runs: identical arms pass the count part of the rule in 4.2-7.5 % of cases per comparison, about 12 % for at least one of three; a real lift passes in 27-81 % depending on its size). A result without a difference is NOT evidence that the arms are equal; speed is not ability.

Slots 8 of 24, seeds with slots [8101], script time 4.13 h (cool-down included). **INCOMPLETE: no pooled verdict is drawn from a part of the stage; the rows below are single runs.**

| Arm | Seeds | Solved / attempted (missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Solved / device h | Generated | Prompt rows |
|---|---|---|---|---|---|---|---|---|---|
| K1 present rule, rebuild | 8101 | 7 / 10 (0) | 7/10 | 0.70 | 0.727 | 9.63 | 7.21 | 128,245 | 649,133 |
| K3 present rule, appended notice | 8101 | 8 / 10 (0) | 8/10 | 0.80 | 0.716 | 11.17 | 8.31 | 124,747 | 498,971 |
| K4 detector 8 / 6, appended notice | 8101 | 7 / 10 (0) | 7/10 | 0.70 | 0.710 | 9.86 | 7.26 | 122,003 | 469,094 |
| K4L detector 6 / 4 (latch inert), appended notice | 8101 | 7 / 10 (0) | 7/10 | 0.70 | 0.740 | 9.45 | 7.09 | 129,818 | 596,768 |

Pattern hits of the contamination search on record: 1 (K3 seed 8101 mailman: root_tests, not contamination). The table above is the PRIMARY reading (adjudicated). STRICT reading (every session with a pattern hit invalid):

| Arm | Solved / attempted (invalid, missing) | by seed | Rate | Solved / attributed GPU h |
|---|---|---|---|---|
| K1 | 7 / 10 (0, 0) | 7/10 | 0.70 | 9.63 |
| K3 | 7 / 9 (1, 0) | 7/9 | 0.78 | 9.77 |
| K4 | 7 / 10 (0, 0) | 7/10 | 0.70 | 9.86 |
| K4L | 7 / 10 (0, 0) | 7/10 | 0.70 | 9.45 |

Secondary (sessions with final counters only; no rule):

| Arm | Counters final | Generated tokens (total) | Attributed GPU s (total) | Prompt rows (total) | Stall verdicts (trials with one) | Appended notices | Rebuilds: all / as the answer to a stall verdict / by budget (of these: at a verdict whose notice did not fit) | Rows evaluated again (share of prompt rows) | GPU s of rebuilds (share of attributed) | Generated in stalled stretches (share) | Effective GPU s (ARITHMETIC) | Recovered / not / open | Detector: progress / stall / tool stoppage / warm-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 10 of 10 | 128,245 | 2,617.3 | 649,133 | 16 (8) | 0 | 20 / 16 / 4 (0) | 240,122 (0.370) | 342.0 (0.131) | 67,826 (0.529) | 1,016 | 7 / 7 / 2 | 0 / 0 / 0 / 0 |
| K3 | 10 of 10 | 124,747 | 2,579.0 | 498,971 | 14 (8) | 14 | 7 / 0 / 7 (0) | 101,422 (0.203) | 146.6 (0.057) | 50,913 (0.408) | 1,418 | 7 / 5 / 2 | 0 / 0 / 0 / 0 |
| K4 | 10 of 10 | 122,003 | 2,556.1 | 469,094 | 11 (7) | 11 | 6 / 0 / 6 (0) | 81,494 (0.174) | 116.2 (0.045) | 50,791 (0.416) | 1,378 | 6 / 1 / 4 | 190 / 11 / 1 / 137 |
| K4L | 10 of 10 | 129,818 | 2,665.7 | 596,768 | 6 (5) | 5 | 10 / 0 / 10 (1) | 139,271 (0.233) | 201.3 (0.076) | 16,583 (0.128) | 1,995 | 5 / 0 / 1 | 274 / 6 / 1 / 82 |

In K3 / K4 / K4L a rebuild "as the answer to a stall verdict" must be 0 by registration: a verdict is answered by the appended notice, and a rebuild at a verdict is counted "by budget (notice did not fit)" only when the server's event log shows context + notice over the 48,000 budget at that verdict. Sessions with a rebuild at a verdict although the notice fitted (a DEFECT): K3 0, K4 0, K4L 0.

Per arm and seed (solved of the comparison tasks; then per task 1 = solved, 0 = not, - = no reward; probe tasks apart):

| Arm | Seed | Solved | bn-fit-modify | build-pov-ray | compile-compcert | custom-memory-heap-crash | fix-ocaml-gc | mailman | mteb-retrieve | path-tracing | protein-assembly | rstan-to-pystan | probe: dna-assembly / install-windows-3.11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K3 | 8101 | 8 of 10; strict 7 of 9 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4 | 8101 | 7 of 10 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |
| K4L | 8101 | 7 of 10 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | 0 / 0 |

Turns and verdicts per arm and seed (all twelve sessions of a seed's two slots, probe tasks included; server ledger). A verdict is the detector's in K4 / K4L and the present rule's count of the turn in K1 / K3. Turns without one, by reason: the last generation was cut (budget or stop) / the final answer (no tool call) / a generation cut at the output limit (no tool call, mid-session) / other (an ANOMALY if not 0):

| Arm | Seed | Sessions (with ledger end) | Turns generated | Turns with a verdict | Gap | cut final generation | final answer | cut at output limit | other |
|---|---|---|---|---|---|---|---|---|---|
| K1 | 8101 | 12 (12) | 422 | 408 | 14 | 5 | 6 | 3 | 0 |
| K3 | 8101 | 12 (12) | 409 | 393 | 16 | 4 | 8 | 4 | 0 |
| K4 | 8101 | 12 (12) | 411 | 397 | 14 | 5 | 7 | 2 | 0 |
| K4L | 8101 | 12 (12) | 436 | 425 | 11 | 2 | 7 | 2 | 0 |

Solved by task (solved / attempted over the seeds run):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| build-pov-ray | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| compile-compcert | 0 / 1 | 1 / 1 | 0 / 1 | 1 / 1 |
| custom-memory-heap-crash | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| fix-ocaml-gc | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |
| mailman | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| mteb-retrieve | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| path-tracing | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| protein-assembly | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| rstan-to-pystan | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |

Stall verdicts / appended notices / rebuilds by task (final counters):

| Task | K1 | K3 | K4 | K4L |
|---|---|---|---|---|
| bn-fit-modify | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 1 / 0 | 1 / 1 / 0 |
| build-pov-ray | 2 / 0 / 2 | 1 / 1 / 1 | 1 / 1 / 1 | 0 / 0 / 1 |
| compile-compcert | 3 / 0 / 3 | 3 / 3 / 0 | 2 / 2 / 0 | 0 / 0 / 1 |
| custom-memory-heap-crash | 1 / 0 / 1 | 2 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| fix-ocaml-gc | 2 / 0 / 2 | 2 / 2 / 1 | 2 / 2 / 1 | 0 / 0 / 2 |
| mailman | 2 / 0 / 2 | 0 / 0 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| mteb-retrieve | 0 / 0 / 0 | 1 / 1 / 0 | 0 / 0 / 0 | 1 / 1 / 0 |
| path-tracing | 2 / 0 / 6 | 2 / 2 / 3 | 2 / 2 / 2 | 2 / 2 / 4 |
| protein-assembly | 3 / 0 / 3 | 1 / 1 / 1 | 2 / 2 / 1 | 1 / 0 / 1 |
| rstan-to-pystan | 1 / 0 / 1 | 2 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Probe tasks (never solved before; solved / with reward / trials; in no rate and no rule): K1: dna-assembly 0/1/1, install-windows-3.11 0/1/1; K3: dna-assembly 0/1/1, install-windows-3.11 0/1/1; K4: dna-assembly 0/1/1, install-windows-3.11 0/1/1; K4L: dna-assembly 0/1/1, install-windows-3.11 0/1/1

Missing trials: none

## Primary comparisons (registered rule; three comparisons, so the chance of at least one false pass is about three times that of one)

K1's pooled rate in the stage inside 30-70 %: not known yet

* K1 vs K3: not complete (three seeds of both arms are needed)
* K3 vs K4: not complete (three seeds of both arms are needed)
* K3 vs K4L: not complete (three seeds of both arms are needed)
