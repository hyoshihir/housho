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

### 1.3 Mixed-context sweep (`cpu_sweep.csv`, 138 rows; `fig1_cpu_sweep.png`)

![Figure 1](fig1_cpu_sweep.png)

Contexts completed of contexts submitted, no host tier, one run per cell (the page model is deterministic up to the
5 ms polling of the driver):

| scenario | budget | fixed default | fixed 16K | auto (declared) | auto (first wave) | dynamic |
|---|---:|---:|---:|---:|---:|---:|
| many_short (72) | 8 GiB | 11 | 30 | 61 | | 64 |
| many_short (72) | 12 GiB | 15 | 44 | 72 | | 72 |
| many_short (72) | 24 GiB | 29 | 72 | 72 | | 72 |
| many_short (72) | 48 GiB | 55 | 72 | 72 | | 72 |
| few_long (12) | 8 GiB | 9 | 12 | 12 | | 12 |
| few_long (12) | 12 - 48 GiB | 12 | 12 | 12 | | 12 |
| shift (94) | 8 GiB | 22 | 82 | 94 | 93 | 94 |
| shift (94) | 12 GiB | 33 | 94 | 94 | 94 | 94 |
| shift (94) | 24 GiB | 81 | 94 | 94 | 94 | 94 |
| shift_extreme (118) | 6 GiB | 32 | 49 | 111 | 85 | 117 |
| shift_extreme (118) | 8 GiB | 41 | 93 | 118 | 109 | 118 |
| short_only (96 x 2K) | 12 GiB | 96 | **45** | 96 | | 96 |
| known 120 x 2K + 8 x 32K | 24 GiB | 51 | 88 | 128 | | 128 |

Readings:

* The fixed split is the limit, not the budget: in every refusing cell the steps refused were refused by ONE pool
  while the other had room (columns `steps_refused_*`; e.g. many_short at 12 GiB, default: 11,991 Local-only, 0
  Global-only, 0 both; peak K/V in use 2.0 GB of 12).
* **A 16K reference is not a safe constant**: on 96 x 2K with slots of 3,200 positions it completes 45 of 96 where
  the default reference completes all (the reference is then LONGER than any context and strands Global pages).
* **Start-up automatic with the mix declared is within 0 - 6 contexts of dynamic everywhere**; the difference shows
  only where the phases of a run need opposite pools and the budget is under what either phase needs with the other
  (shift_extreme at 6 GiB: 111 against 117). With an out-of-date mix (first wave only) it falls to 85.
* Dynamic needs no parameter and was never below any other arm in the sweep.
* With a 16 GiB host tier (`--host-gib 16`; many_short and shift at 8 and 12 GiB) fixed 16K, auto and dynamic all
  complete everything; bytes sent to host at 8 GiB, many_short: fixed 16K 3.63 GB, auto 1.81 GB, dynamic 2.11 GB;
  shift: 1.27 GB, 0, 0. Eviction ACROSS pools is not implemented (design note, section 6).

### 1.4 Fragmentation, movement, overhead

| cell (dynamic) | chunks that changed pool (to Global / to Local) | Global holes, most (pages / share of its pages then) | page bookkeeping, host s (fixed default -> dynamic) | of it the arena |
|---|---|---|---|---|
| many_short, 12 GiB | 853 / 0 | 3 / 11.1 % | 0.0206 (auto) -> 0.0250 | 0.0006 |
| shift, 12 GiB | 1,179 / 1,090 | 259 / 33.6 % | 0.0365 (auto) -> 0.0449 | 0.0023 |
| shift_extreme, 6 GiB | 1,517 / 1,421 | 29 / 11.1 % | 0.0277 (auto) -> 0.0260 | 0.0009 |
| known, 48 GiB | 1,452 / 0 | 3 / 0.7 % | 0.0917 (16K) -> 0.1008 | 0.0009 |

The share is taken at the instant it was largest, which is when the Global pool is small; the stranded bytes are
259 pages = 0.22 GB at most. `HOUSHO_MUSE_KV_SHARED_AFFINITY` changed neither completed counts nor the hole counts
in any cell (rows `dynamic_affinity`): **not worth having**; by the protocol it is not run on the GPU.
The bookkeeping time is host time of the real page-manager code without its CUDA calls: about 0.1 s over a run of
38,000 fit checks and steps in the largest cell, +0.009 s for the arena.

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
