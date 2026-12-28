# Global / Local K/V: fixed split, start-up automatic split, run-time dynamic division

Branch `muse-kvalloc` (base `muse-int` f0bc284). Design: `docs/muse-kv-dynamic-alloc.md`. Protocol and pass rules,
written before the GPU runs: `benchmarks/coop/PROTOCOL-kvalloc.md`. Synthetic workload (`hier_bench --mode kvmix`):
**not Terminal-Bench**, not pooled with real-agent numbers. All new switches are OFF by default.

Marks: **MEASURED-GPU** / **MEASURED-CPU** (the engine's own page manager, `src/native/cuda/kv.cu`, built for the
CPU against a shim of its CUDA calls and driven by the scripted engine: it decides which steps fit exactly as the GPU
engine does, but computes no value and has no clock) / **ARITHMETIC** / **HYPOTHESIS**.

## 1. CPU results (MEASURED-CPU unless marked)

### 1.1 The page model against the GPU

| 120 x 2K + 8 x 32K, 48 GiB | GPU (earlier slots) | CPU page model |
|---|---|---|
| fixed, default reference | 99 / 128 | 99 / 128 |
| fixed, 16K reference | 128 / 128, Local 4,640 pages, Global 46,572 | 128 / 128, Local 4,640, Global 46,572 |

The refusals are those of contexts that stay alive and idle after their turn while later prompts wait
(`scheduler.cpp:1731`); with every context released the moment it ends (`--hold 0`) the same workload completes
128 / 128 in every arm, with 41 memory deferrals in the default arm against 0 in the arena arm.

### 1.2 Ownership and content test (`tests/kv_arena_test.cpp`, log `cpu_ownership_test.log`)

Seeded random schedules of steps, forks, snapshots, releases, evictions to host and prefetches over two pools, run
three ways (two fixed pools; a tight arena; an arena with the fixed pools' bytes), with `KvManager::check()` and the
arena's check after every operation and every row a step may read compared with what was written: 6 configurations
(host tier on / off, events completing late, affinity on / off), 30,000 operations each, **0 rows different of
513 million compared**, chunks changed pool 1,441 - 7,993 times per run, no page in use after the last release.
With the same bytes the arena refused 0 steps in every configuration (the two fixed half-and-half pools: 0 - 14).
Negative control (a chunk given back with one page still in use): caught by `check()` and, with the check off, by
the row comparison (2 of 2).

What this cannot show: errors of ordering between CUDA streams (the shim runs every copy at the call). That is the
GPU gate's job (section 2).

**Failed first version, on record.** Affinity that preferred a new chunk to a hole in another sequence's chunk let
the Global pool take 342 of 360 chunks with a quarter of its pages in use; Local was refused 9,505 of 16,466 steps
where the fixed pools refused none. Cause found with the test above; holes are now always used before a pool grows.

### 1.3 Mixed-context sweep (`cpu_sweep.csv`, 148 rows; `fig1_cpu_sweep.png`)

![Figure 1](fig1_cpu_sweep.png)

Contexts completed of contexts submitted, no host tier, one run per cell. **All rows are from the step-indexed
workload driver** (section 1.5; the earlier version of this table came from the first driver, whose wave changes
raced with the scheduler: 10 cells of the two multi-wave scenarios differ from it, the one-wave scenarios do not).
With this driver a cell is the same in every process and at every step time tried (0 - 300 ms).

| scenario | budget | fixed default | fixed 16K | auto (declared) | auto (first wave) | dynamic |
|---|---:|---:|---:|---:|---:|---:|
| many_short (72) | 8 GiB | 11 | 30 | 61 | | 64 |
| many_short (72) | 12 GiB | 15 | 44 | 72 | | 72 |
| many_short (72) | 24 GiB | 29 | 72 | 72 | | 72 |
| many_short (72) | 48 GiB | 55 | 72 | 72 | | 72 |
| few_long (12) | 8 GiB | 9 | 12 | 12 | | 12 |
| few_long (12) | 12 - 48 GiB | 12 | 12 | 12 | | 12 |
| shift (94) | 8 GiB | 26 | 82 | 94 | 86 | 94 |
| shift (94) | 12 GiB | 36 | 94 | 94 | 94 | 94 |
| shift (94) | 24 GiB | 81 | 94 | 94 | 94 | 94 |
| shift_extreme (118) | 6 GiB | 36 | 54 | 111 | 111 | 117 |
| shift_extreme (118) | 8 GiB | 44 | 93 | 118 | 118 | 118 |
| short_only (96 x 2K) | 12 GiB | 96 | **45** | 96 | | 96 |
| known 120 x 2K + 8 x 32K | 24 GiB | 51 | 88 | 128 | | 128 |

Readings:

* The fixed split is the limit, not the budget: in every refusing cell the steps refused were refused by ONE pool
  while the other had room (columns `steps_refused_*`; e.g. many_short at 12 GiB, default: 12,049 Local-only, 0
  Global-only, 0 both; peak K/V in use 2.0 GB of 12).
* **A 16K reference is not a safe constant**: on 96 x 2K with slots of 3,200 positions it completes 45 of 96 where
  the default reference completes all (the reference is then LONGER than any context and strands Global pages).
* **Start-up automatic with the mix declared is within 0 - 6 contexts of dynamic everywhere**; the difference shows
  only where the phases of a run need opposite pools and the budget is under what either phase needs with the other
  (shift_extreme at 6 GiB: 111 against 117). With an out-of-date mix (first wave only) it loses 8 contexts in one
  cell (shift at 8 GiB: 86 against 94) and nothing in the others. (The first driver gave 85 for shift_extreme at
  6 GiB; that figure was an artefact of the race and is withdrawn.)
* Dynamic needs no parameter and was never below any other arm in the sweep.
* With a 16 GiB host tier (`--host-gib 16`; many_short and shift at 8 and 12 GiB) fixed 16K, auto and dynamic all
  complete everything (default: 34 / 36 of 72, 88 / 90 of 94); bytes sent to host at 8 GiB, many_short: fixed 16K
  3.63 GB, auto 1.81 GB, dynamic 1.93 GB; shift: 1.18 GB, 0, 0. Eviction ACROSS pools is not implemented (design
  note, section 6).

### 1.4 Fragmentation, movement, overhead

| cell (dynamic) | chunks that changed pool (to Global / to Local) | Global holes, most (pages / share of its pages then) | page bookkeeping, host s (other arm -> dynamic) | of it the arena |
|---|---|---|---|---|
| many_short, 12 GiB | 848 / 0 | 3 / 66.7 % | 0.0308 (auto) -> 0.0518 | 0.0014 |
| shift, 12 GiB | 1,142 / 1,059 | 536 / 66.7 % | 0.0337 (auto) -> 0.0448 | 0.0025 |
| shift_extreme, 6 GiB | 1,335 / 1,242 | 431 / 66.7 % | 0.0556 (auto) -> 0.0580 | 0.0027 |
| known, 48 GiB | 1,448 / 0 | 3 / 66.7 % | 0.1564 (16K) -> 0.1897 | 0.0028 |

The share is taken at the instant it was largest, and 66.7 % is its ceiling (a held chunk with one page of three in
use); it is reached whenever the pool is down to a few chunks. The stranded bytes matter: at most 536 pages =
0.46 GB in shift at 12 GiB (the first driver, which submitted the next wave earlier in wall time, gave 259), and
they are lost to Local only, never to Global. No completed count was lower for it in any cell.
`HOUSHO_MUSE_KV_SHARED_AFFINITY` changed neither completed counts nor the hole counts in any cell (rows
`dynamic_affinity`): **not worth having**; by the protocol it is not run on the GPU.
The bookkeeping time is host time of the real page-manager code without its CUDA calls: under 0.2 s over a run of
38,000 fit checks and steps in the largest cell, of which the arena is 0.003 s. These are host times of single
runs on a loaded machine (other sweeps ran beside them), not a comparison between arms.

### 1.5 Workload-driver defect (shift, default arm) and its fix

GPU slots 520 - 522, default fixed arm of shift at 12 GiB: 34 / 34 / 35 of 94 completed, different refusal counts
and waiting times. Cause, mechanism and the statements made before the re-run: `PROTOCOL-kvalloc.md` section 9.
Table `driver_defect/shift_default_b12.csv`:

| engine | driver | processes | completed (processes) | wave-1 contexts completed |
|---|---|---:|---|---|
| GPU | first (5 ms polling) | 3 | 34 (2), 35 (1) | 50 51; 49 50 51 |
| CPU page model | first, step time 0 - 300 ms | 21 | 32 (1), 33 (14), 34 (1), 36 (5) | none; 51; 50 51; 48 - 51 |
| CPU page model | step-indexed, step time 0 - 300 ms | 21 | 36 (21) | 48 - 51 |

* The first driver submitted a wave and released the previous wave's idle contexts one call at a time from its own
  thread; a scheduler step that ran in between saw long prompts beside idle contexts that still held the Local pool
  and refused them. How many of the four long prompts were refused (4, 3, 2, 1 or 0) was thread timing.
* The CPU table's 33 and the GPU's 34 - 35 are outcomes of the same race, reproduced on the CPU with one binary.
* The 34 contexts completed in all three GPU repetitions have identical replies (0 different): no reply depended on
  the run; the set the driver got admitted did. **Benchmark defect, not an engine finding.**
* The step-indexed driver gives one result on the CPU model (36, 716 steps, 14,454 Local-only refused steps, wave
  changes after 2,048 and 2,526 generated tokens) in 27 processes. The GPU re-run of the default arm
  (`560_kva_shift_default_stepdriver.sh`): 36 / 36 / 36, section 2.2; a checked consequence, not the proof.
* One-wave workloads (many_short, few_long, known, the identity slot) have no wave change: completed sets and hashes
  are unaffected (first-step composition is not, section 2.2, open points). The
  94 / 94 arms of shift on the GPU keep their completed sets; their waiting times carry the note "first driver".

### 1.6 Arena-size cap (`HOUSHO_MUSE_KV_SHARED_CAP=1`, default off; CPU only so far)

The uncapped arena allocates the whole budget (few_long at 48 GiB, MEASURED-GPU: reserved VRAM 64,267 MiB against
33,767 MiB for the fixed split, same 4.44 GB of K/V in use). The cap limits the arena to what both pools could
reference, the same bound the fixed split applies.

| cell (CPU page model) | fixed default | dynamic | dynamic + cap |
|---|---:|---:|---:|
| few_long, 48 GiB: pool bytes (ARITHMETIC: pages x page bytes) | 19.551 GB | 51.537 GB | 19.553 GB |
| few_long, 8 / 12 / 16 / 24 / 48 GiB: completed of 12 | 9 / 12 / 12 / 12 / 12 | 12 in all | 12 in all |
| many_short, 8 / 12 / 16 / 24 / 48 GiB: completed of 72 | 11 / 15 / 20 / 29 / 55 | 64 / 72 / 72 / 72 / 72 | 64 / 72 / 72 / 72 / 72 |

* Ownership test: with the capped arena all 24 slots reach their maximum length with 0 refused steps (an arena of
  700 chunks, under the 744 needed, refuses 143: the check can fail); the random schedule gives the same steps,
  rows and 0 refusals as the arena three times the tight one, in all 6 configurations (`cpu_ownership_test.log`).
* The cap binds only when the budget exceeds what the slots can reference (few_long at 24 and 48 GiB here); in the other
  cells it changes nothing, including the pool bytes.
* Not measured on the GPU: the 19.553 GB is arithmetic, and reserved VRAM is a different quantity (it includes
  weights and work buffers). No VRAM figure is claimed for the cap.

## 2. GPU results (MEASURED-GPU)

### 2.1 Correctness gate (slot `500_kva_gate.sh`, log `slot_logs/500_kva_gate.sh.log`, binary `hier_bench.kva2`)

| check | result |
|---|---|
| fork / snapshot / copy-on-write / eviction matrix, whole model, arena on, page-table check and poison on | 21,120 positions against clean executions, **0 different**, 0 NaN / Inf, 448 invariant checks, no page leaked |
| random stress, 4,000 operations, 4 layers, window 200, arena on (seeds 2, 7; seed 3 with affinity) | 2,985 / 3,317 / 3,572 positions verified against clean recomputation, **0 different**, 4,001 invariant checks each, no leak |
| negative controls with the arena on (`counts`, `early`, `stale`) | all three fail as required (page accounting; page-table check; illegal memory access through a stale entry) |
| rule 1: default path of this branch against the binary built from base commit f0bc284 (mixed 20 x 2K + 4 x 8K, 64 tokens) | replies hash **equal**: official sampling e05e9ca98f07be73, greedy 91874d163afa2ffa; 24 / 24 completed in both |
| rule 2: arena against the base binary, same workload (greedy run with the page-table check on) | **equal**, sampled and greedy |
| rule 2: kvmix 12 x 2K + 2 x 8K + 1 x 16K, greedy, fixed vs automatic vs dynamic | 15 contexts completed in each, **0 different** per-context reply hashes |

The ring checks started at 77 - 83 C (they compare bits, not speed); the identity runs started at <= 68 C.

### 2.2 Workload cells (`gpu_runs.csv`, `gpu_identity.csv`, `fig2_gpu.png`; slot logs 510 - 560)

Official sampling, 128 generated tokens per context, every run its own process cooled to <= 68 C first. Values are
repetition 1 / 2 / 3. Generated tok/s is generated tokens over the wall time of the run (prompt tokens are not in
it). In every run: Global-only refused steps 0, refused by both 0, bytes evicted to host 0 (no host tier). The four
memory quantities are separate columns; reserved VRAM is the sampler's peak `memory.used` and includes 427 MiB that
was on the card before the process. All of these were run with the FIRST workload driver except the block marked
"step-indexed driver" (section 1.5). A speed figure whose start temperature is more than 5 C from its partner's is
**not comparable** (many_short: dynamic r2 at 50 C, fixed 16K r3 at 50 C; shift: default r1 at 51 C).

![Figure 2](fig2_gpu.png)

Figure 2: repetitions 1 - 3; the default-arm bar of shift is the step-indexed re-run (36 / 36 / 36, slot 560) and
the defective first-driver rows (34 / 34 / 35) are drawn apart as red crosses, named in a note under the panel. Generated
tok/s is not comparable between arms that complete different numbers of contexts. Means include the repetitions marked
not comparable above.

The three K/V columns are three different peaks: each pool's own largest use and the largest SUM at one instant
(CSV: `global_kv_in_use_max_gb`, `local_kv_in_use_max_gb`, `total_kv_in_use_peak_of_sum_gb`). The pools peak at
different moments when the mix changes during a run, so the third is not the sum of the first two (shift, default,
slot 560: 2.198 and 1.350 against 2.557; an earlier report line of mine gave these as "total" without that label).

**many_short (72 contexts), 12 GiB**

| arm | completed | Local-only refused steps | generated tok/s | TTFT p95 s | wait mean s | Global hole pages, most | K/V management s | start C | mean clock MHz | mean W | K/V in use GB: Global peak / Local peak / peak of the sum | reserved VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_default | 15 / 15 / 15 | 12010 / 12006 / 12009 | 42.3 / 42.0 / 42.1 | 38.4 / 38.6 / 38.5 | 3.70 / 3.72 / 3.71 |  | 0.05 / 0.05 / 0.05 | 67 / 68 / 68 | 1307 / 1300 / 1305 | 298 / 289 / 276 | 0.745 / 1.265 / 2.011 | 27457 |
| fixed_ref16k | 44 / 44 / 44 | 8993 / 8964 / 8993 | 36.4 / 35.7 / 40.6 | 142.7 / 145.7 / 126.7 | 12.22 / 12.47 / 11.10 |  | 0.18 / 0.22 / 0.16 | 67 / 68 / 50 | 1136 / 1099 / 1283 | 222 / 215 / 259 | 2.150 / 3.711 / 5.862 | 27461 |
| auto | 72 / 72 / 72 | 149 / 149 / 149 | 23.5 / 23.4 / 23.1 | 179.1 / 182.8 / 183.3 | 1.79 / 1.81 / 1.82 |  | 0.56 / 0.57 / 0.58 | 68 / 68 / 68 | 1062 / 1066 / 1032 | 199 / 200 / 196 | 4.233 / 6.073 / 10.305 | 27457 |
| dynamic | 72 / 72 / 72 | 0 / 0 / 0 | 23.5 / 25.0 / 23.4 | 179.4 / 157.3 / 177.1 | 0.29 / 0.29 / 0.31 | 3 / 3 / 3 | 0.52 / 0.48 / 0.54 | 68 / 50 / 68 | 1066 / 1136 / 1063 | 202 / 221 / 201 | 4.233 / 6.073 / 10.305 | 27457 |

**shift (94 contexts, three waves), 12 GiB**

| arm | completed | Local-only refused steps | generated tok/s | TTFT p95 s | wait mean s | Global hole pages, most | K/V management s | start C | mean clock MHz | mean W | K/V in use GB: Global peak / Local peak / peak of the sum | reserved VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_default | 34 / 34 / 35 | 18941 / 18943 / 14438 | 17.7 / 16.2 / 13.7 | 202.9 / 224.7 / 150.1 | 20.35 / 22.40 / 4.09 |  | 0.25 / 0.27 / 0.64 | 51 / 69 / 68 | 1209 / 1085 / 1083 | 236 / 201 / 198 | 1.758 / 1.350 / 3.108 | 27479 |
| fixed_ref16k | 94 / 94 / 94 | 1511 / 1508 / 1510 | 23.9 / 23.4 / 23.5 | 100.7 / 104.0 / 103.5 | 8.82 / 8.87 / 8.79 |  | 0.33 / 0.38 / 0.33 | 67 / 68 / 68 | 1053 / 1038 / 1022 | 193 / 190 / 193 | 2.198 / 3.796 / 5.212 | 27475 |
| auto | 94 / 94 / 94 | 0 / 0 / 0 | 23.6 / 23.6 / 23.4 | 104.1 / 103.5 / 105.7 | 0.16 / 0.09 / 0.15 |  | 1.01 / 1.03 / 1.04 | 68 / 67 / 68 | 1042 / 1035 / 1030 | 196 / 191 / 193 | 2.198 / 4.049 / 5.562 | 27471 |
| auto_stale | 94 / 94 / 94 | 0 / 0 / 0 | 23.6 / 23.4 / 23.5 | 103.6 / 104.3 / 105.1 | 0.14 / 0.14 / 0.12 |  | 1.01 / 1.04 / 1.02 | 68 / 68 / 68 | 1036 / 1024 / 1039 | 193 / 192 / 193 | 2.198 / 4.049 / 5.562 | 27479 |
| dynamic | 94 / 94 / 94 | 0 / 0 / 0 | 23.6 / 23.5 / 23.4 | 103.8 / 105.7 / 104.5 | 0.15 / 0.28 / 0.14 | 258 / 258 / 258 | 1.01 / 1.02 / 1.03 | 68 / 68 / 68 | 1042 / 1029 / 1036 | 195 / 194 / 192 | 2.198 / 4.049 / 5.562 | 27475 |

The default-arm row above is the defective-driver row (section 1.5). **Default arm, step-indexed driver** (slot
560, binary `hier_bench.kva3`, labels d1 - d3):

| arm | completed | Local-only refused steps | generated tok/s | TTFT p95 s | wait mean s | Global hole pages, most | K/V management s | start C | mean clock MHz | mean W | K/V in use GB: Global peak / Local peak / peak of the sum | reserved VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_default | 36 / 36 / 36 | 14454 / 14454 / 14454 | 12.2 / 12.2 / 12.1 | 200.6 / 201.6 / 202.3 | 4.01 / 3.97 / 3.97 |  | 0.86 / 0.84 / 0.88 | 68 / 69 / 68 | 1094 / 1084 / 1079 | 194 / 196 / 200 | 2.198 / 1.350 / 2.557 | 27479 |

Against the requirement registered before the run (PROTOCOL section 9): same completed set in the three processes
(yes: 36 contexts, the same 36), same wave positions (yes: after 2,048 tokens / 48 ended and 2,526 / 50), same reply
hash per context (yes), `non_atomic_submissions` 0 (yes); also 716 steps and 14,454 Local-only refused steps in all
three. **Requirement met.** The CPU page model's prediction (36; contexts 0 - 15, 48 - 51, 52 - 66, 68; 716 steps;
14,454 refused steps) is matched exactly. This agreement is a checked consequence; the cause rests on section 1.5.
The other four arms of shift were NOT re-run with the new driver: their completed sets cannot change (94 of 94),
their waiting times are first-driver figures.

**few_long (12 contexts), 48 GiB: the no-regression case**

| arm | completed | Local-only refused steps | generated tok/s | TTFT p95 s | wait mean s | Global hole pages, most | K/V management s | start C | mean clock MHz | mean W | K/V in use GB: Global peak / Local peak / peak of the sum | reserved VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_default | 12 / 12 / 12 | 0 / 0 / 0 | 3.3 / 3.3 / 3.3 | 457.8 / 458.1 / 458.4 | 0.43 / 0.43 / 0.43 |  | 0.33 / 0.33 / 0.33 | 68 / 68 / 68 | 1071 / 1065 / 1068 | 190 / 192 / 194 | 3.432 / 1.012 / 4.444 | 33767 |
| auto | 12 / 12 / 12 | 0 / 0 / 0 | 3.3 / 3.3 / 3.3 | 461.1 / 457.1 / 457.9 | 0.43 / 0.43 / 0.43 |  | 0.34 / 0.33 / 0.33 | 68 / 68 / 68 | 1065 / 1073 / 1063 | 192 / 194 / 194 | 3.432 / 1.012 / 4.444 | 33767 |
| dynamic | 12 / 12 / 12 | 0 / 0 / 0 | 3.3 / 3.3 / 3.3 | 458.9 / 458.7 / 459.9 | 0.43 / 0.43 / 0.43 | 3 / 3 / 3 | 0.33 / 0.34 / 0.34 | 68 / 68 / 68 | 1072 / 1073 / 1068 | 195 / 190 / 194 | 3.432 / 1.012 / 4.444 | 64267 |

**known 120 x 2K + 8 x 32K (128 contexts), 48 GiB: no-regression against the tuned fixed split**

| arm | completed | Local-only refused steps | generated tok/s | TTFT p95 s | wait mean s | Global hole pages, most | K/V management s | start C | mean clock MHz | mean W | K/V in use GB: Global peak / Local peak / peak of the sum | reserved VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_ref16k | 128 / 128 / 128 | 1608 / 1608 / 1596 | 24.9 / 24.6 / 24.8 | 651.6 / 659.1 / 654.8 | 10.92 / 11.02 / 10.74 |  | 1.70 / 1.72 / 1.74 | 68 / 68 / 68 | 998 / 984 / 995 | 191 / 187 / 190 | 7.306 / 10.796 / 18.103 | 64365 |
| dynamic | 128 / 128 / 128 | 0 / 0 / 0 | 25.1 / 25.1 / 24.9 | 646.1 / 646.8 / 651.0 | 0.41 / 0.41 / 0.41 | 3 / 3 / 3 | 2.05 / 2.10 / 2.12 | 68 / 68 / 68 | 1000 / 990 / 993 | 191 / 193 / 189 | 7.306 / 10.796 / 18.103 | 64365 |

**Speed / capacity verdict (MEASURED-GPU, synthetic):**

* many_short at 12 GiB: completed 15 -> 44 (fixed 16K) -> 72 of 72 (start-up automatic and dynamic), 3 of 3
  repetitions each. Total generated tok/s falls from 42 to 23 because 4.8 times as many contexts, including the
  long ones, are served; that is not a like-for-like speed. Automatic against dynamic at the same 72: tok/s within
  1.5 % (comparable repetitions), mean wait 1.8 s against 0.3 s.
* shift at 12 GiB: completed 36 of 94 (default, step-indexed driver) against 94 of 94 for fixed 16K, automatic
  (also with the first wave's mix only) and dynamic; fixed 16K waits 8.8 s on average against 0.1 - 0.3 s.
* few_long and known at 48 GiB: nothing gained in completed contexts (12 of 12, 128 of 128 in every arm) and
  nothing lost: tok/s within 1 % (few_long) and +0.6 to +1.9 % for dynamic (known); known: mean wait 10.9 s ->
  0.41 s, K/V management 1.7 s -> 2.1 s of a 655 s run.
* Cost of dynamic: reserved VRAM where the fixed split is capped below the budget (section 2.3); Global holes of
  at most 258 pages (0.22 GB) in shift and 630 pages (0.54 GB) in the identity run with `--hold 0`; management
  time +0.0 to +0.7 s per run against the fixed arm that completes the same contexts (largest: shift, 1.0 s against 0.35 s).
* Start-up automatic with the mix declared equalled dynamic in completed contexts in every GPU cell; the CPU sweep
  shows where it does not (section 1.3).

**Answer identity verdict (per-context reply hashes; compared / different / no counterpart):**

| workload | sampling | reference -> arm | compared | different | no counterpart |
|---|---|---|---:|---:|---:|
| many_short 12 GiB, r1 - r3 | official | default -> fixed 16K, auto, dynamic | 15 | 0 | 57 |
| many_short 12 GiB, r1 - r3 | official | fixed 16K -> auto, dynamic | 44 | 0 | 28 |
| many_short 12 GiB, g1 (slot 551) | greedy | fixed 16K -> auto, dynamic | 44 | 0 | 28 |
| many_short 24 GiB `--hold 0`, i1 (slot 550, identity run, not a capacity row) | official | default -> fixed 16K, auto, dynamic | 72 | 0 | 0 |
| shift 12 GiB, r1 - r3 | official | fixed 16K -> auto, auto (first wave), dynamic | 94 | 0 | 0 |
| shift 12 GiB, r1 / r2 / r3 (first driver) | official | default -> the four others | 34 / 34 / 35 | 0 | 60 / 60 / 59 |
| shift 12 GiB, d1 - d3 (step-indexed) against dynamic r1 | official | default -> dynamic | 36 | 0 | 58 |
| few_long 48 GiB, r1 - r3 | official | default -> auto, dynamic | 12 | 0 | 0 |
| known 48 GiB, r1 - r3 | official | fixed 16K -> dynamic | 128 | 0 | 0 |
| gate (slot 500) | greedy and official | base f0bc284 -> this branch default; fixed -> auto, dynamic | 24; 15 | 0 | 0 |

0 different in every comparison. Greedy identity against the DEFAULT fixed arm on a workload cell rests on the
gate's 15 contexts only.

**Open / unexplained:**

* Refused fit-check counts vary by a few between repetitions of one-wave cells with identical completed sets, step
  counts and hashes (known, fixed 16K: 1,608 / 1,608 / 1,596; many_short default: 12,010 / 12,006 / 12,009). In
  known r3 only 6 contexts waited more than 0.5 s for their first batch against 125 in r1 and r2, i.e. the first
  step saw a different number of the call-by-call submissions of the first driver. That is the same driver defect
  acting on the first wave (shown for known; HYPOTHESIS for many_short); it is not re-measured with the new driver.
* The CPU page model matched the GPU in every completed count and, for slot 560, step and refusal counts; it has
  no clock, so no time in section 1 is a measurement of the engine.

### 2.3 Reserved VRAM of the uncapped arena: breakdown (few_long, 48 GiB; `gpu_runs.csv`, slot logs 530 - 532)

| MiB | fixed default | start-up automatic | dynamic (arena) | basis |
|---|---:|---:|---:|---|
| Global pool: 20,860 pages x 851,968 B | 16,948.8 | 16,948.8 | | ARITHMETIC from the logged pool sizes |
| Local pool: 696 pages x 2,555,904 B | 1,696.5 | 1,696.5 | | ARITHMETIC from the logged pool sizes |
| arena: 20,164 chunks x 2,555,904 B | | | 49,149.8 | ARITHMETIC from the logged arena size |
| on the card before the process starts | 427 | 427 | 427 | MEASURED-GPU (sampler, idle) |
| weights + workspace + CUDA context, not separated in these logs | 14,694.8 | 14,694.8 | 14,690.3 | remainder |
| sampler's peak `memory.used` | 33,767 | 33,767 | 64,267 | MEASURED-GPU, same in 3 repetitions |

Dynamic minus fixed: 30,500 MiB measured; arena minus the two fixed pools 30,504.5 MiB (ARITHMETIC); remainder
-4.5 MiB (0.015 %; page tables of the fixed pools and allocation granularity are candidates, not established).
The difference is explained by "arena = whole budget, fixed Global pool capped at what the slots can reference":
the declared mix does not change the capped pools (696 / 20,860 in both fixed arms). Cross-checks: gate cells
35,599 - 22,191 = 13,408 MiB measured against 13,414 arithmetic; known workload at 48 GiB, where the fixed split
is not capped, 64,365 MiB in both arms. The split of the 14.69 GiB remainder into weights and workspace is NOT in
these logs (the kvmix output stores only the K/V part of the engine's memory report); the smallest probe is one
model load per arm with the full report written out, about 2 minutes of GPU time. Not run.

## 3. Recommendation (from the measured cells only; no default changes)

**No default is changed by this branch.** Every switch here is off unless set; the default path gives the replies
of the base commit (gate, 24 of 24 hashes equal). What follows is what the measured cells support, not a setting.

| measured cell (GPU, synthetic) | fixed with a reference length | start-up automatic (mix declared) | run-time dynamic |
|---|---|---|---|
| many_short, 12 GiB | default 15 of 72; 16K 44 of 72 | 72 of 72 | 72 of 72 |
| shift, 12 GiB | default 36 of 94; 16K 94 of 94, mean wait 8.8 s | 94 of 94, wait 0.1 - 0.2 s (also with the first wave's mix only) | 94 of 94, wait 0.1 - 0.3 s |
| few_long, 48 GiB | default 12 of 12 | 12 of 12, same pools as the default | 12 of 12, +30,500 MiB reserved VRAM |
| known, 48 GiB | 16K 128 of 128, mean wait 10.9 s | not run on the GPU in this lane | 128 of 128, wait 0.41 s, tok/s +0.6 to +1.9 % |

* **A fixed reference length** is supported only where it was tuned for the mix: 16K is right for known and for
  shift, short of both other arms on many_short (44 of 72), and on the CPU model worse than the default on an
  all-short load (45 of 96 against 96). It is not a safe constant.
* **Start-up automatic** is supported by every cell it was run in: it completes what dynamic completes (72, 94, 12)
  at the same tok/s (within 1.5 % at comparable start temperatures), reserves no more VRAM than the fixed split,
  and adds no run-time mechanism. It needs the mix; where the mix it was given was wrong, the GPU cell still
  completed 94 of 94, and the CPU model shows one cell where it does not (shift at 8 GiB: 86 against 94).
* **Run-time dynamic** is supported by every cell and needs no parameter. What it buys OVER automatic, measured:
  shorter waits on many_short (0.3 s against 1.8 s mean) and no Local-only refused steps (0 against 149); on shift
  nothing (waits 0.1 - 0.3 s in both). Against the tuned fixed split on known: wait 10.9 s -> 0.41 s and +0.6 to
  +1.9 % generated tok/s; automatic was not run on that cell, so "dynamic over automatic" is not measured there.
  On the CPU model only: up to 6 more contexts than automatic when the budget is under what either phase needs
  (shift_extreme at 6 GiB, 117 against 111).
* **What dynamic costs, measured:** reserved VRAM equal to the whole budget where the fixed split is capped below
  it (few_long at 48 GiB: 64,267 against 33,767 MiB; fully accounted for by the arena size, section 2.3); K/V
  management +0.0 to +0.7 s per run (largest: shift, 1.0 s against 0.35 s for fixed 16K; equal to automatic's
  1.0 s there); Global hole pages of at most 258 (0.22 GB, shift) and 630 (0.54 GB, identity run with contexts
  released as they end), usable by Global but not by Local. No step was refused because of holes.
* **Reading:** on these cells the cheapest arm that removes the refusals is start-up automatic when the mix is
  known in advance; dynamic is the arm to prefer when it is not known or changes, and its measured advantage over
  automatic is waiting time, not capacity or throughput.

**Unmeasured, so not part of the recommendation:**

* the arena-size cap on the GPU (CPU: pool bytes 19.553 GB against 51.537 GB, arithmetic; no VRAM figure);
* eviction across pools with the host tier (not implemented; within-pool host tier on the CPU model only);
* any real-agent load: everything here is the synthetic kvmix workload, not Terminal-Bench;
* greedy identity of a workload cell against the DEFAULT fixed arm (official sampling: 72 of 72 equal in the
  identity run; greedy: against fixed 16K only, 44 of 72, and the gate's 15 contexts);
* the four completing arms of shift with the step-indexed driver (their waits are first-driver figures), and
  start-up automatic on the known workload;
* the split of the 14.69 GiB of non-K/V reserved memory into weights and workspace.
