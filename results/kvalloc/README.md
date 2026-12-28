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
  (`560_kva_shift_default_stepdriver.sh`) is pending; agreement there is a consequence to check, not the proof.
* One-wave workloads (many_short, few_long, known, the identity slot) have no wave change and are unaffected. The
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

### 2.2 Workload cells

Pending (slots `510` - `542`). Nothing is claimed until measured.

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
