# Disk per task and planned concurrency (sealed harness)

MEASURED 2026-12-29. agent_layer_bytes: the larger of the two sessions of the plumbing slot (addendum 5c), three tasks only; null = never measured. verifier_write_bytes: peak writable layer of the verifier container in a do-nothing dry run under the sealed class (sampled every 3 s; one run; a verifier on a solved state may write more).

| Task | Image | Agent layer at its end | Verifier container's own writes | Planned alone (2 L + V, measured x 1.5, default where unmeasured) |
|---|---|---|---|---|
| bn-fit-modify | 651MB | 0.42 GB | 0.46 GB | 2.0 GB |
| build-pov-ray | 388MB | not measured | 0.43 GB | 12.6 GB |
| compile-compcert | 78.1MB | not measured | 0.26 GB | 12.4 GB |
| custom-memory-heap-crash | 4.23GB | not measured | 0.24 GB | 12.4 GB |
| dna-assembly | 78.1MB | not measured | 0.24 GB | 12.4 GB |
| fix-ocaml-gc | 1.14GB | not measured | 0.78 GB | 13.2 GB |
| install-windows-3.11 | 1.55GB | not measured | 0.83 GB | 13.2 GB |
| mailman | 421MB | not measured | 0.22 GB | 12.3 GB |
| mteb-retrieve | 12.6GB | 0.19 GB | 6.78 GB | 10.7 GB |
| path-tracing | 1.08GB | not measured | 0.27 GB | 12.4 GB |
| protein-assembly | 120MB | not measured | 0.17 GB | 12.3 GB |
| rstan-to-pystan | 141MB | 2.89 GB | 0.23 GB | 9.0 GB |

Option A candidates (official agent limit >= 1,800 s, not on the live-state list): 27; with a measured verifier figure: 9; with a measured agent layer: 2.

Slots for ONE screening pass of these candidates (SIMULATION of the planner; 0.52 h per slot as in K-Ia; unplanned: 5 slots, 2.6 h):

| Free disk | Assumption for what is not measured | Slots | Sessions at once | Excluded in advance | GPU h per pass |
|---|---|---|---|---|---|
| 28.8 GB | table as it is: unmeasured layer 6 GB, unmeasured verifier 7 GB | 8 | 1-2 | 18 (portfolio-optimization, llm-inference-batching-scheduler, distribution-search, reshard-c4-data, feal-linear-cryptanalysis, feal-differential-cryptanalysis, make-mips-interpreter, mteb-leaderboard, circuit-fibsqrt, schemelike-metacircular-eval, dna-insert, mcmc-sampling-stan, regex-chess, path-tracing-reverse, winning-avg-corewars, video-processing, sam-cell-seg, train-fasttext) | 4.2 |
| 28.8 GB | verifier writes measured first by the CPU dry run (HYPOTHESIS: 0.8 GB where not yet measured); layer default 6 GB | 26 | 1-2 | 0 | 13.5 |
| 28.8 GB | the same, layer default 4.3 GB (largest measured x 1.5) | 14 | 1-2 | 0 | 7.3 |
| 28.8 GB | second pass: layers known (HYPOTHESIS: 1 GB where not yet measured) | 6 | 2-6 | 0 | 3.1 |
| 60.0 GB | table as it is: unmeasured layer 6 GB, unmeasured verifier 7 GB | 8 | 2-4 | 0 | 4.2 |
| 60.0 GB | verifier writes measured first by the CPU dry run (HYPOTHESIS: 0.8 GB where not yet measured); layer default 6 GB | 5 | 3-6 | 0 | 2.6 |
| 60.0 GB | the same, layer default 4.3 GB (largest measured x 1.5) | 5 | 3-6 | 0 | 2.6 |
| 60.0 GB | second pass: layers known (HYPOTHESIS: 1 GB where not yet measured) | 5 | 3-6 | 0 | 2.6 |
| 100.0 GB | table as it is: unmeasured layer 6 GB, unmeasured verifier 7 GB | 5 | 3-6 | 0 | 2.6 |
| 100.0 GB | verifier writes measured first by the CPU dry run (HYPOTHESIS: 0.8 GB where not yet measured); layer default 6 GB | 5 | 3-6 | 0 | 2.6 |
| 100.0 GB | the same, layer default 4.3 GB (largest measured x 1.5) | 5 | 3-6 | 0 | 2.6 |
| 100.0 GB | second pass: layers known (HYPOTHESIS: 1 GB where not yet measured) | 5 | 3-6 | 0 | 2.6 |
