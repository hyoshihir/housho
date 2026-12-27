# Cooperative workload: results (NOT Terminal-Bench; development measurements)

Protocol and metric definitions: `benchmarks/coop/PROTOCOL.md`. Table: `summary.csv` (one row per cell, written by
`benchmarks/coop/summarize.py` from the per-cell JSON files, which stay untracked in `raw/`). Slot logs:
`results/muse-int/slot_logs/3zzb*_int_coop_*.log`.

**Status: every ratio from the single runs is PROVISIONAL.** Each cell was one run, several cells per process on a
GPU at 84-85 C with the clock between 675 and 1,320 MHz; drivers v16 and v18; and the `unaware` arm (called
`independent` before driver v20) used another prompt layout (assignment before the material) and generated fewer
tokens per worker (mean 204-206 against 286-306 at 2K). The repeated measurements (protocol addendum 2: 6 conditions
x 3 arms x 3 repetitions, identical token sequences, one build, each arm its own process from <= 68 C) replace them
as the basis of every comparison; their rows carry `driver` = v20 and are aggregated in `repeats.csv`.

## Repeated measurements (protocol addendum 2; `repeats.csv`) - the basis of every comparison

6 conditions x 3 arms x 3 repetitions = 54 runs, driver v20, every run its own process started at 67-68 C, arm order
rotated, official sampling, identical token sequences. In every condition the three arms produced the SAME replies
(equal reply hash, equal generated tokens in all 9 runs of a condition), all assignments succeeded (0 errors): the
arms differ in time and memory only, and reuse is identical to uncached evaluation under the official sampling too.
Cells: mean (min-max) over 3 repetitions. Wall per assignment = wall / completed assignments (total elapsed time
divided by assignments). "Done" = time from the start of the cell to an assignment's completion (p50 / p95 over the
workers, then mean and range over the repetitions).

| condition | arm | prompt rows | generated | wall s | wall / assignment s | done p50 s | done p95 s | clock MHz | temp C | power W |
|---|---|---|---|---|---|---|---|---|---|---|
| 2,048 x 32, private 128 | independent | 72270 | 9142 | 75.2 (73.8-77.5) | 2.35 | 63.2 (62.1-65.3) | 67.1 (65.7-69.7) | 1253 | 68-85 | 255 |
| 2,048 x 32, private 128 | auto | 8785 | 9142 | 34.4 (30.8-41.4) | 1.07 | 24.2 (21.1-30.4) | 27.1 (23.6-34.2) | 1390 | 60-82 | 264 |
| 2,048 x 32, private 128 | fork | 8785 | 9142 | 32.0 (30.9-34.1) | 1.00 | 22.2 (21.1-24.2) | 24.8 (23.7-26.9) | 1389 | 68-81 | 279 |
| | **independent / fork** | 8.2 x rows | equal | **2.35 x** (2.16-2.51) | | 2.85 x | | | | |
| 2,048 x 64, private 128 | independent | 144600 | 19610 | 143.3 (137.3-150.1) | 2.24 | 130.6 (124.6-137.2) | 137.6 (131.6-144.3) | 1095 | 67-85 | 220 |
| 2,048 x 64, private 128 | auto | 15550 | 19610 | 42.6 (42.2-43.4) | 0.67 | 31.6 (31.2-32.4) | 37.5 (37.1-38.4) | 1364 | 68-84 | 289 |
| 2,048 x 64, private 128 | fork | 15550 | 19610 | 42.5 (42.2-42.8) | 0.66 | 31.4 (31.1-31.7) | 37.4 (37.1-37.8) | 1360 | 67-84 | 292 |
| | **independent / fork** | 9.3 x rows | equal | **3.37 x** (3.21-3.55) | | 4.17 x | | | | |
| 2,048 x 32, private 2,048 | independent | 133700 | 8374 | 139.6 (138.1-140.4) | 4.36 | 121.6 (120.4-122.5) | 126.3 (124.9-127.1) | 1147 | 68-85 | 224 |
| 2,048 x 32, private 2,048 | auto | 70220 | 8374 | 89.2 (86.2-93.0) | 2.79 | 72.1 (69.2-75.5) | 77.0 (73.9-80.8) | 1263 | 68-85 | 251 |
| 2,048 x 32, private 2,048 | fork | 70220 | 8374 | 87.9 (86.3-90.9) | 2.75 | 70.6 (69.3-72.7) | 75.7 (74.0-78.7) | 1257 | 67-85 | 250 |
| | **independent / fork** | 1.9 x rows | equal | **1.59 x** (1.52-1.63) | | 1.72 x | | | | |
| 8,192 x 32, private 128 | independent | 268900 | 8777 | 289.0 (285.7-291.8) | 9.03 | 277.3 (274.0-280.0) | 283.7 (280.5-286.7) | 1077 | 68-85 | 206 |
| 8,192 x 32, private 128 | auto | 14930 | 8777 | 48.3 (38.9-67.0) | 1.51 | 36.7 (28.6-52.9) | 42.2 (32.9-60.7) | 1385 | 68-83 | 268 |
| 8,192 x 32, private 128 | fork | 14930 | 8777 | 40.2 (38.8-42.8) | 1.25 | 29.7 (28.6-31.9) | 34.2 (32.8-36.9) | 1384 | 68-84 | 263 |
| | **independent / fork** | 18.0 x rows | equal | **7.19 x** (6.68-7.53) | | 9.32 x | | | | |
| 8,192 x 32, private 2,048 | independent | 330300 | 7666 | 368.5 (362.8-375.1) | 11.52 | 353.0 (348.4-357.8) | 360.6 (354.9-367.4) | 1051 | 67-85 | 202 |
| 8,192 x 32, private 2,048 | auto | 76370 | 7666 | 118.7 (110.0-135.3) | 3.71 | 105.5 (97.6-120.3) | 110.3 (101.3-127.2) | 1222 | 67-85 | 238 |
| 8,192 x 32, private 2,048 | fork | 76370 | 7666 | 121.2 (108.4-146.6) | 3.79 | 106.9 (96.2-128.2) | 112.8 (100.0-138.4) | 1212 | 68-85 | 244 |
| | **independent / fork** | 4.3 x rows | equal | **3.04 x** (2.47-3.46) | | 3.30 x | | | | |
| 16,384 x 8, private 128 | independent | 132800 | 2061 | 164.9 (159.3-168.4) | 20.61 | 162.8 (157.2-166.3) | 164.9 (159.3-168.4) | 1092 | 68-85 | 214 |
| 16,384 x 8, private 128 | auto | 18070 | 2061 | 30.9 (29.9-32.7) | 3.86 | 29.0 (28.1-30.8) | 30.9 (29.9-32.7) | 1373 | 67-81 | 275 |
| 16,384 x 8, private 128 | fork | 18070 | 2061 | 32.3 (30.0-36.9) | 4.04 | 30.4 (28.1-35.0) | 32.3 (30.0-36.9) | 1367 | 68-81 | 289 |
| | **independent / fork** | 7.3 x rows | equal | **5.11 x** (4.32-5.62) | | 5.35 x | | | | |

Reading it:

- Measured wall ratio independent / fork (equal prompts, equal generated tokens): see the bold rows. The ratio in
  prompt rows is larger than the ratio in wall time because the generated tokens (equal in all arms) cost the same.
- The independent arm runs longer and therefore hotter: its mean clock is 1,050-1,250 MHz against 1,360-1,390 MHz
  for the short arms (throttle reasons 0x4 and 0x20 during load, power 200-255 W against 250-290 W). Part of its wall
  time is thermal; all arms started from <= 68 C, which is the condition a user gets.
- `wall_ms_per_work_row` (in `repeats.csv`) is LOWER for the independent arm (0.9-1.2 ms against 1.1-2.0 ms): a
  prompt row in a 1,024-row chunk is cheaper than a generated row in a decode step, so "rows per second" favours
  the arm that evaluates redundant prompt rows. It is a cost-per-row figure, not a productivity figure.
- Automatic sharing (single flight) against preload-and-fork: same rows, same replies; wall within the run-to-run
  range in every condition (2K x 64: 42.6 against 42.5 s; the single-run difference of 27 % was not reproduced).
  Outliers exist in both arms (auto 67.0 s at 8K x 32 and 41.4 s at 2K x 32, fork 146.6 s at 8K x 32 private 2,048);
  the 67.0 s run had 26-60 % GPU utilisation during decoding; a re-run with the scheduler's time accounts printed
  (`3zzb9e1zz`) gave 38.8 s auto against 38.9 s fork with the scheduler busy 38.5 of 38.8 s, so the cause was outside
  the mechanism (not identified; other lanes share the host).

## Common material before the fork or loaded by each worker after it (from the repeats; arithmetic on measured values)

- Material every worker needs: before the fork. 2,048 extra tokens held privately by each of 32 workers cost
  +55.9 s wall at 2K (87.9 against 32.0 s) and +81.0 s at 8K (121.2 against 40.2 s); the same tokens in the common
  part cost about 1.2-1.5 s once (preload 1.2 s per 2K, 6.2 s per 8K).
- Material only some workers need: preloading M tokens costs M rows once plus a longer context for ALL workers
  (fork 8K x 32 against fork 2K x 32, same assignments: +8.2 s wall, of which 5.0 s preload; done p50 29.7 against
  22.2 s); loading it after the fork costs k x M rows for the k workers that need it. In prompt rows the preload wins
  from k = 2; in wall time for the whole group it wins when k x (M / 813 rows/s) exceeds the extra decode cost of the
  longer context for the others - at these sizes from about k = 2-3 of 32. In K/V memory the preload is M positions
  once against k x M.
- The same token run appended to DIFFERENT histories shares nothing (its K/V depends on everything before it): a
  result that several workers load after their histories diverged is evaluated once per worker, whatever the order.
- Not measured here: whether unneeded common material changes SUCCESS (all assignments succeeded in every arm; the
  assignments of this workload are too easy to show it).

## Three-level cell (protocol addendum 3; one run per arm, each its own process from <= 68 C; logs `3zzbca`, `3zzbcb`)

2,048 system + 8,192 project + 2 groups x 4,096 group material, 16 workers per group (32), one assignment each. The
existing fork mechanism expresses the levels as a fork of a fork of a fork: no new manager was written.

| arm | prompt rows | preload s | all started s | wall s | done p50 / p95 s | global K/V GB | replies |
|---|---|---|---|---|---|---|---|
| `uncached3` (every worker evaluates all levels) | 460,920 | 0 | 587.7 | 598.4 | 590.1 / 596.7 | 6.23 | reference |
| `flat3` (levels 1+2 shared, group level private) | 143,480 | 8.2 | 196.0 | 215.9 | 211.3 / 214.6 | 2.01 | equal |
| `auto3` (ONE declared boundary, single flight) | 30,840 | 0 | 28.0 | 47.0 | 42.1 / 45.8 | 0.51 | equal |
| `hier` (three levels shared) | 20,600 | 17.0 | 19.6 | 37.9 | 33.2 / 36.7 | 0.37 | equal |

Official sampling, 6,439 generated tokens in every arm, 32 of 32 succeeded in every arm; the reply hash is equal in
all four arms under the official sampling and, in a separate greedy run of all four arms, token-identical to the
uncached arm (7,310 tokens). Measured ratios against uncached: hier 22.4 x fewer rows, 15.8 x less wall; against
flat: 7.0 x fewer rows, 5.7 x less wall. One run per arm: provisional as a timing, exact as a row count.
The automatic arm evaluates levels 1+2 once per group (10,240 rows more than `hier`): one declared boundary cannot
express two levels. Several boundaries per job would close that gap; it is not built, because no real-agent prompt
measured so far has more than one common level (census section 8).

## Hierarchy scaling and automatic sharing (protocol addenda 4-9; GPU, each run its own process from <= 68 C)

Three repetitions of the main conditions (slots `3zzbf1y`-`3zzbf3z`); the star design is queued. Everything here is MEASURED on
the A100 with the Muse engine unless a row says "scripted engine (CPU)". Tables: `hier_runs.csv` (one row per run),
`hier_main.csv` (mean / min / max per cell); figures `docs/figures/engine-opt/hier_*.png`
(`scripts/hier_scaling_report.py`). Centre cell: levels 2,048 + 8,192 + 2 x 4,096, 32 workers, 256 generated tokens
per worker, official sampling. Runs are sustained-load runs: 73-85 C, the clock falls under load (column
`clock_mean_mhz`); the two long arms run at a mean of 946-1,010 MHz, the short ones at 1,320-1,370 MHz.

**Two definitions of "flat".** In the three-level cell above (addendum 3) `flat3` shared levels 1+2 and kept only the
group level private: 215.9 s (single run). In addendum 4 `flat` shares level 1 ONLY (2,048 tokens): 536.2 / 502.9 s.
The two are different arms and must not be compared with each other.

| centre cell, 32 workers | prompt rows | all started s (range) | wall s (r1 / r2 / r3) | wall s mean | Global K/V GB | Local K/V GB | Global + Local GB | peak `memory.used` MiB | reply hash |
|---|---|---|---|---|---|---|---|---|---|
| `uncached` | 464,704 | 538.8-573.8 | 596.4 / 560.7 / 570.6 | 575.9 | 6.298 | 2.699 | 8.997 | 27,583 | reference |
| `flat` (level 1 shared) | 396,287 | 478.9-515.6 | 536.2 / 502.9 / 499.4 | 512.8 | 5.401 | 2.783 | 8.184 | 27,583 | equal |
| `auto` (one declared boundary, single flight) | 29,854 | 26.7-26.8 | 46.4 / 46.0 / 46.1 | 46.2 | 0.523 | 0.578 | 1.101 | 27,583 | equal |
| `hier` (fork of a fork of a fork) | 19,455 | 18.3 | 37.1 / 37.1 / 37.1 | 37.1 | 0.387 | 0.746 | 1.133 | 27,583 | equal |

Measured ratios, hier against uncached: 23.9 x fewer rows; wall 15.5 x on the means (per repetition 16.1, 15.1,
15.4); against `flat` 13.8 x (14.4, 13.5, 13.5); against `auto` 1.24 x. The long arms vary between repetitions with
the clock the hot card allows (mean 946-1,022 MHz); the short arms do not (37.06-37.14 s). The single run of the
three-level cell above gave 15.8 x with a slightly different prompt (20,600 rows); the two agree. Global K/V in
use falls 16.3 x, Global + Local 7.9 x, and the peak `memory.used` of the process does NOT change (27,583 MiB in
every arm: the pools are reserved at start; peak sampled in repetitions 2 and 3, the sampler of repetition 1 did
not record it). The K/V reduction is a reduction of pool pages in use, i.e. of capacity consumed; it is not a
reduction of VRAM. Local K/V is larger with `hier` than with `auto` (0.746 against 0.578 GB): every level boundary
that is not a multiple of the 64-position page leaves one partly filled window page per fork.

| 128 workers (same levels) | prompt rows | all started s | wall s (r1 / r2 / r3) | mean | Global GB | Local GB | peak `memory.used` MiB |
|---|---|---|---|---|---|---|---|
| `auto` | 32,446 | 30.0-30.1 | 79.7 / 78.8 / 78.3 | 79.0 | 0.932 | 1.805 | 54,731 |
| `hier` | 22,047 | 21.3 | 68.7 / 68.4 / 68.5 | 68.5 | 0.796 | 1.973 | 54,731 |

| depth, 32 workers, one chain of 14,336 common tokens | rows | preload s | wall s (r1 / r2 / r3) | Global GB | Local GB | peak MiB |
|---|---|---|---|---|---|---|
| 1 level | 15,359 | 12.8 | 32.8 / 32.8 / 32.9 | 0.330 | 0.493 | 26,737 |
| 8 levels (fork of ... a fork) | 15,359 | 12.9 | 33.0 / 32.9 / 32.9 | 0.336 | 1.007 | 28,717 |

Depth costs 0.1 s of 32.8 s and 0.51 GB of Local K/V (one window page set per level); replies equal (same hash).
Fork cost: 0.010 s for 32 workers, 0.045 s for 128 (all levels together); release 0.0001-0.0005 s.

### Star design around the centre cell (addendum 4; single runs, slots `3zzbf4y`, `3zzbf5y`; binary v24, switch off)

One factor changed at a time; replies equal across the arms of a row (same hash) wherever both ran.

| changed | value | `hier`: rows, wall s | `auto`: rows, wall s | `flat` (level 1 shared): rows, wall s | `uncached`: rows, wall s | `hier` Global / Local GB | peak `memory.used` MiB |
|---|---|---|---|---|---|---|---|
| workers | 8 | 18,807; 26.4 | 29,206; 34.9 | 100,727; 118.7 | 116,176; 130.2 | 0.284 / 0.439 | 20,799 |
| | 16 | 19,023; 30.2 | 29,422; 38.7 | 199,247; 245.9 | 232,352; 273.6 | 0.318 / 0.541 | 23,059 |
| | 32 (centre, mean of 3) | 19,455; 37.1 | 29,854; 46.2 | 396,287; 512.8 | 464,704; 575.9 | 0.387 / 0.746 | 27,583 |
| | 64 | 20,319; 44.4 | 30,718; 53.8 | NOT MEASURED (the run hit its 1,000 s limit) | not run | 0.523 / 1.155 | 36,635 |
| | 128 (mean of 3) | 22,047; 68.5 | 32,446; 79.0 | not run | not run | 0.796 / 1.973 | 54,731 |
| | 256 | 25,503; 126.4 | 35,902; 137.0 | not run | not run | 1.341 / 3.608 | 64,479 |
| depth (14,336 common tokens in one chain) | 1 / 2 / 3 / 4 / 8 levels | 15,359 rows each; 32.8 / 32.8 / 32.9 / 32.9 / 32.9 | - | - | - | Local 0.493 / 0.577 / 0.661 / 0.746 / 1.007 | 26,737 / 27,019 / 27,299 / 27,583 / 28,717 |
| level 1 (system) length | 8,192 | 25,599; 49.2 | - | 402,431; 618.7 | - | 0.468 / 0.746 | 31,015 |
| | 16,384 | 33,791; 69.1 | - | 410,623; 775.8 | - | 0.577 / 0.746 | 35,591 |
| group level length | 1,024 | 13,311; 29.0 | - | 297,983; 358.3 | - | 0.305 / 0.664 | 25,867 |
| | 16,384 | 44,031; 81.9 | - | NOT MEASURED (the slot ended two minutes into this run; no exit line, cause not determined) | - | 0.713 / 0.746 | 34,447 |

Measured ratios of `hier` against `uncached` grow with the workers: 4.9 x (8), 9.1 x (16), 15.5 x (32); against
`flat`: 4.5 x, 8.1 x, 13.8 x at the same counts, 12.6 x and 11.2 x with a longer system level, 12.4 x with a short
group level. From 8 to 256 workers the hierarchy's rows rise by 36 % (one assignment each) and its wall from 26.4
to 126.4 s, which is generation: 256 tokens per worker. Depth costs Local K/V (about 0.07-0.08 GB per extra
level) and no time. Peak `memory.used` differs between rows because the benchmark sizes the pools from the
positions per sequence and the number of workers; within a row it is the same in every arm.

### Automatic sharing of common beginnings (`HOUSHO_PREFIX_AUTO_LCP=1`, default off; addendum 7)

The workers declare ONE boundary each (as `auto`); nothing tells the engine about the levels.

| workers | arm | prompt rows | all started s | wall s (runs) | Global GB | Local GB | plan time s (whole run) | snapshot copies s | reply hash |
|---|---|---|---|---|---|---|---|---|---|
| 32 | `hier` (explicit) | 19,455 | 18.3 | 37.2, 37.0, 37.0 | 0.387 | 0.746 | 0.0012-0.0015 | 0 | 700a90b3ecca5a02 |
| 32 | `auto` | 29,854 | 26.7-26.8 | 46.8, 46.1, 45.8 | 0.523 | 0.578 | 0.011 | 0.0005 | equal |
| 32 | `auto` + switch | 19,455 | 18.2-18.3 | 37.3, 37.0, 37.1 | 0.386 | 0.662 | 0.013 | 0.0007 | equal |
| 64 | `hier` | 20,319 | 19.3 | 44.3 | 0.523 | 1.155 | 0.0024 | 0 | cf21716b4da6921d |
| 64 | `auto` | 30,718 | 27.8 | 53.9 | 0.659 | 0.987 | 0.025 | 0.0005 | equal |
| 64 | `auto` + switch | 20,319 | 19.2 | 44.3 | 0.522 | 1.070 | 0.027 | 0.0007 | equal |
| 128 | `hier` | 22,047 | 21.3-21.4 | 70.3, 67.8, 68.3 | 0.796 | 1.973 | 0.0074-0.0077 | 0 | 40d13cabc1361b30 |
| 128 | `auto` | 32,446 | 30.0-30.1 | 81.7, 79.0, 78.6 | 0.932 | 1.805 | 0.054-0.055 | 0.0006 | equal |
| 128 | `auto` + switch | 22,047 | 21.3-21.4 | 70.7, 67.9, 68.3 | 0.795 | 1.889 | 0.056-0.058 | 0.0008 | equal |
| 256 | `hier` | 25,503 | 25.4 | 125.8 | 1.341 | 3.609 | 0.038 | 0 | e28ada7d01abcbf3 |
| 256 | `auto` | 35,902 | 34.6 | 137.1 | 1.477 | 3.440 | 0.125 | 0.0005 | equal |
| 256 | `auto` + switch | 25,503 | 25.3 | 126.1 | 1.340 | 3.525 | 0.131 | 0.0007 | equal |
| 64, tree of 16 groups under 4 (levels 2,048 / 4,096 / 4,096) | `hier` | 85,855 | 87.5 | 114.6 | 1.410 | 2.589 | 0.0048 | 0 | 2288c5c206004435 |
| the same | `auto` + switch | 85,855 | 86.3 | 114.2 | 1.406 | 2.167 | 0.030 | 0.0044 | equal |

Three repetitions at 32 and 128 workers (slots `3zzbf2b`, `3zzbf2e`, `3zzbf3c`), single runs elsewhere. Peak
`memory.used` is the same in all arms of a worker count (27,583 / 36,635 / 54,731 / 64,479 MiB at 32 / 64 / 128 /
256). With the switch the rows are those of the explicit hierarchy at every worker count and in the 16-group
tree, the replies are equal, and the management cost (planning + snapshot copies) is at most 0.13 s of a run (256
workers: 0.131 s against 0.125 s for plain `auto`). Cause counters (`HOUSHO_PREFIX_AUTO_DIAG=1`): at 32 workers
plain `auto` misses 10,399 rows (1,024 "late" + 9,375 "concurrent"); with the switch 0 rows at 32 workers and 0 in
the 16-group tree.

Reading rule of addendum 7, MAIN conditions (mean of 3):

| condition | 32 workers | 128 workers |
|---|---|---|
| (a) reply hash equal to `hier` and `auto` in all repetitions | yes | yes |
| (b) rows within 1 % of `hier` | 19,455 = 19,455 | 22,047 = 22,047 |
| (c) mean wall not above `auto`, and within the range of `hier` + 5 % | 37.13 s; `auto` 46.25; `hier` 37.0-37.2 | 68.97 s; `auto` 79.75; `hier` 67.8-70.3 |
| (d) first-token p95 (from the start of the run) not worse than `auto` | 18.2-18.3 s against 26.7-26.8 | 21.3-21.4 s against 30.0-30.1 |
| (e) errors / time-outs / give-ups | 0 / 0 / 0 | 0 / 0 / 0 |
| CPU case list | ALL PASS | |
| GPU case list (defaults, 128-row passes; slot `3zzbf3za` block (a)) | ALL PASS: 121 checks ok, 0 failed | |

(a)-(e) hold in both main conditions and both case lists pass: by the rule registered in advance the switch was
PROPOSED as default on, and not switched then. 2026-12-27: the owner decided the default; it is ON for Muse from
the commit of protocol addendum 10 (`HOUSHO_PREFIX_AUTO_LCP=0` = the path before), with the regression of that
addendum (independent tasks) queued as slots `3zzbf4za`-`3zzbf4zc`. Every run in this file up to here was made
with binaries in which the default was off. Earlier state of
the last row, kept for the record: the list of slot `3zzbf2f` (1,024-row passes) reported FAILED (4), four
virtual-clock ownership checks, a set-up flaw; block (a) of `3zzbf3za` is that list with 128-row passes. (d): both
arms submit every worker at the start of the run, so the per-worker first-token time counts from the start in both.
Limit of the evidence: the ownership cases of block (a) run with the switch off (the "auto lcp" case sets it
itself); with the switch on they ran on the GPU only inside block (b) below, and on the CPU.

### No declared boundary (`HOUSHO_PREFIX_AUTO_FULL=1`, default off; addendum 8; slot `3zzbf2f`)

| case | prompt rows | wall s | reply hash / check |
|---|---|---|---|
| centre cell, NO worker declares anything, 32 workers (2 runs) | 19,335 | 37.0, 36.9 | 700a90b3ecca5a02 = `hier` (19,455 rows, 37.0 s in the same slot) |
| the same, 128 workers | 21,543 | 67.1 | 40d13cabc1361b30 = `hier` |
| 8 prompts of two groups in two scopes, together | 8,963 = the token trie (29,488 in full) | - | replies equal; no sharing across scopes |
| the same, arriving in three waves | 12,585 = the trie of what was present | - | replies equal |
| NO common beginning: 32 independent prompts (8 x 16,384 + 24 x 512), on / off / off / on | 149,312 in all four | 165.2 / 166.7 / 167.0 / 166.3 | hash equal; plan time 6.0-6.1 ms on, 5.6 ms off (whole run) |

Without a common beginning the switch costs nothing measurable (the "on" walls lie inside the "off" pair's spread
of the same slot). The same slot ran the whole `prefix_wait_test` list with 1,024-row passes: every sharing case
passes; four checks of the virtual-clock ownership case fail there because the creator finishes the 2,415-token
prefix in three passes before the test's intended stall - the set-up flaw already recorded for slot `3zzbf2a`
(the case passes with 128-row passes on the binary before the switch, slot `3zzbf2a1`). The result stays recorded
as FAILED (4).

Re-run with 128-row passes, slot `3zzbf3za` (binary v30, strict page table, greedy), reported per block:

| block | checks ok | checks failed | ownership (virtual clock) checks |
|---|---|---|---|
| (a) defaults - the GPU case list of the AUTO_LCP rule (addendum 7) | 121 | 0 | all pass |
| (b) `HOUSHO_PREFIX_AUTO_FULL=1` in the environment - about AUTO_FULL only | 118 | 3, exactly the three fixed in advance | all 19 pass |

Block (b), ownership under the switch: creator advances - right does not move, prefix evaluated once (3,469
rows); creator cancelled - right moves to exactly one waiter (takeovers 1, time-outs 0, 4,813 rows); creator
stands still - handed over exactly once (hand-overs 1, 14 waiters from the new creator's snapshot, 5,884 rows);
every waiter cancelled / all cancelled - evaluation stops (2,479 and 1,408 rows of a 2,415-token prefix);
nothing held at the end in each. The three failed checks assert switch-OFF row counts ("two creators: each prefix
evaluated once, none shared across", "the first context of each group evaluated its own prefix", "switch off:
each declared prefix once per scope (3 times), nothing automatic") and fail because the switch shares the common
beginning there too (8,963 rows instead of 11,378, replies equal): expected, and listed as failed checks of the
block. With this run `HOUSHO_PREFIX_AUTO_FULL` is ownership-verified on the GPU for these cases; it stays default
off and is not proposed as a default (addendum 8 has no such rule; contexts that are not fresh are not covered).

### Fit estimate default (`HOUSHO_MUSE_KV_FIT_CAP`, default ON since 2026-12-26) and fairness (addendum 5)

Mixed workload, 32 independent workers, short 512 tokens, every 4th (8th) long; order on, off, off, on.

| workload | switch | memory deferrals | mean admission rank long / short | wall s |
|---|---|---|---|---|
| 8 x 16,384 + 24 x 512 | on | 0 / 0 | 16.6 / 15.1, 16.5 / 15.2 | 172.0, 174.1 |
| | off | 4 / 4 | 18.6 / 14.5, 20.1 / 14.0 | 170.3, 171.3 |
| 4 x 32,768 + 28 x 512 | on | 0 / 0 | 17.8 / 15.2, 17.3 / 15.3 | 226.7, 225.7 |
| | off | 4 / 4 | 18.8 / 15.0, 19.0 / 15.0 | 226.4, 226.4 |

Ranks count from 0; the long prompts ARRIVE at mean rank 17.0 (16K workload) and 19.0 (32K workload). With the
estimate no step is refused for memory and the long prompts are admitted at 16.5-16.6 (16K) and 17.3-17.8 (32K),
i.e. not later than they arrived; without it four admissions are deferred and the 16K long prompts move back to
18.6-20.1 (32K: 18.8-19.0). Wall and replies are unchanged (hash equal in all four runs of a workload).

### Dynamic groups (addendum 5; slots `3zzbe3`, `3zzbf2z1`)

Root -> group A (4 workers) -> group B created while A generates -> one worker cancelled -> root released while
descendants live -> group C forked from a worker of A after its turn -> A ends -> declared-prefix snapshot reuse
-> everything ends. Third run (`3zzbf2z1`), with the strict page-table check (`HOUSHO_MUSE_KV_CHECK=1`) and
without: ALL checks pass, 11 of 11 replies equal to uncached evaluation (greedy), cells in use 8,439 -> 8,097 when
group A ends (C keeps the 4,410 positions of its parent), no cell and no K/V page referenced at the end, 19.1 s.
The two earlier runs each reported one FAILED check, both in the benchmark's checks and with 11 of 11 replies
equal: run 1 (`3zzbe3`) demanded an unchanged cell count across the release of the root while group B's
workers were generating (check corrected in 8746f33 to "not fewer, the groups keep their histories"); run 2 (`3zzbf1z1`, plain mode)
read `Stats::kv_free`, which is as of the last step, after the reference runs (f8fbb9d: the final check asks the
pools). The scripted engine (CPU) runs the same sequence in `hier_bench_mock`.

### Global / Local pool split (addendum 9; slot `3zzbf3d`, binary v31; 48 GiB budget, 128 workers)

Four different quantities, kept apart: pool CAPACITY (pages reserved at start), pages IN USE, fewest free pages
seen at a fit check, and steps refused because ONE pool had no room while the other had.

| workload | `ref` | Local pool pages (GB) | Global pool pages (GB) | completed | errors | deferrals | wall s | Local: fewest free / refused (Local only) | Global: fewest free / refused (Global only) | Global in use GB |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 independent 2K prompts | 65,536 | 1,916 (4.90) | 37,400 (31.86) | 57 | 71 "KV cache is full" | 77 | 100.2 | 35 / 25,226 | 35,291 / 0 | 1.64 |
| the same, second run | 65,536 | 1,916 | 37,400 | 57 | 71 | 77 | 101.6 | 35 / 25,226 | 35,291 / 0 | 1.64 |
| the same | default (benchmark's positions per sequence) | 4,640 (11.86) | 37,400 | 128 | 0 | 3 | 250.7 | 416 / 714 | 32,664 / 0 | 3.88 |
| the same | 16,384 | 4,640 | 37,400 | 128 | 0 | 3 | 251.0 | 416 / 714 | 32,664 / 0 | 3.88 |
| three-level cell, `hier`, 128 workers | 65,536 | 1,919 | 34,300 | 128 | 0 | - | 68.0 | 1,147 / 0 | 33,366 / 0 | 0.80 |
| the same | default | 4,776 | 34,300 | 128 | 0 | - | 67.8 | 4,004 / 0 | 33,366 / 0 | 0.80 |
| 96 x 2K + 32 x 16K | 65,536 | 1,916 | 37,400 | 57 | 71 | 81 | 345.1 | 35 / 35,901 | 32,379 / 0 | 4.28 |
| the same | default | 4,640 | 37,400 | 128 | 0 | 13 | 857.6 | 416 / 5,042 | 25,496 / 0 | 9.60 |

MEASURED: the fixed split limits capacity, and always on the Local side. With the split for 64K-position
sequences the Local pool holds the windows of 57 contexts (57 x 33 pages = 1,881 of 1,916) while 94 % of the
Global pool is free; the other 71 contexts end with an explicit error, because the benchmark keeps finished
contexts alive and nothing can make room (the scheduler's rule for "nothing running, nothing fits"; READ FROM THE CODE, not measured: while
anything is still generating, such prompts are deferred, not failed). No step was refused for the Global pool in any run. With shared
prefixes (`hier`) neither pool is near its limit at 128 workers. Reply hashes are equal between `ref` settings
wherever all 128 completed.

| workload (48 GiB) | best measured setting | what it gives |
|---|---|---|
| many short independent contexts (2K) | `HOUSHO_MUSE_KV_REF_CTX` <= 16,384 (or the benchmark default) | 128 of 128 against 57 of 128 |
| short + long mixed (2K / 16K) | the same | 128 of 128 against 57; Local still the binding pool (5,042 Local-only refusals, Global 68 % free) |
| shared three-level prefix, 128 workers | either | no difference (68.0 / 67.8 s) |

Not built: moving capacity between the pools at run time (separate allocations, different page sizes).

**Surplus switch** (`HOUSHO_MUSE_KV_SPLIT_SURPLUS=1`, default off, sizes only; slot `3zzbf4z`, binary v32, MEASURED).
Found while reading the split: when the Global pool is capped at what the slots could ever reference, the rest of
the budget stayed unallocated (36.8 of 51.5 GB of pool capacity in the first row above). The switch gives that
rest to the Local pool, up to the window of every slot. Capacity, in use, refusals and VRAM are separate columns:

| workload, 48 GiB, 128 workers | `ref` | switch | Local capacity pages (GB) | Global capacity pages (GB) | completed | errors | Local-only refusals / fewest free | Global-only refusals / fewest free | peak `memory.used` MiB | reply hash |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 independent 2K | 65,536 | off (`3zzbf3d`) | 1,916 (4.90) | 37,400 (31.86) | 57 | 71 | 25,226 / 35 | 0 / 35,291 | 50,273 | (incomplete) |
| | 65,536 | ON | 4,640 (11.86) | 37,400 (31.86) | 128 | 0 | 714 / 416 | 0 / 32,664 | 56,913 | 362d7122b38c587a = the complete switch-off run at the default `ref` |
| 96 x 2K + 32 x 16K | 65,536 | off | 1,916 | 37,400 | 57 | 71 | 35,901 / 35 | 0 / 32,379 | 50,273 | (incomplete) |
| | 65,536 | ON | 4,640 | 37,400 | 128 | 0 | 5,042 / 416 | 0 / 25,496 | 56,913 | 1b328ced7553cb6c = the complete switch-off run |
| three-level cell, `hier` | 65,536 | off | 1,919 | 34,300 | 128 | 0 | 0 / 1,147 | 0 / 33,366 | 47,767 | 40d13cabc1361b30 |
| | 65,536 | ON | 4,776 | 34,300 | 128 | 0 | 0 / 4,004 | 0 / 33,366 | 54,731 | 40d13cabc1361b30 (equal) |
| 120 x 2K + 8 x 32K (Global NOT capped: no surplus) | default | off | 3,301 (8.44) | 50,589 (43.10) | 99 | 29 | 19,021 / 34 | 0 / 44,046 | 64,365 | e219d9269a194a88 |
| | default | ON | 3,301 | 50,589 | 99 | 29 | 19,021 / 34 | 0 / 44,046 | 64,365 | e219d9269a194a88 (equal) |

- The two switch-off rows at the 64K reference are two different runs of slot `3zzbf3d`, not one repeated: the 2K
  workload (`s_ind128_ref64k`: wall 100.2 s, 77 deferrals, 25,226 Local-only refusals, hash 8485b78c4de592e9) and
  the 2K / 16K mix (`s_mix128_ref64k`: wall 345.1 s, 81 deferrals, 35,901 Local-only refusals, hash
  47c80005a70035f2). Completed (57), errors (71) and peak `memory.used` (50,273 MiB) coincide because the same
  thing binds in both: the Local pool of 1,916 pages holds 57 windows of 33 pages whatever the context length, and
  the reserved pools are the same size.
- The owner's question: with the 64K reference on 48 GiB, the 128 independent 2K contexts that gave 57 completed /
  71 "KV cache is full" now ALL complete (128 / 128, 252.4 s; 250.7 s for the switch-off run at the default
  `ref`), with Local 4,640 pages (11.86 GB) instead of 1,916 and Global unchanged at 37,400 pages. Replies are
  equal to the switch-off run that completed. Nothing was refused for the Global pool in any run (fewest free
  Global pages: 25,496 of 37,400 in the mix with 16K contexts).
- It costs VRAM, by design: peak `memory.used` rises from 50,273 to 56,913 MiB (the budget that was requested and
  not allocated before). Pages IN USE do not change with the switch; capacity does.
- It does NOT help where the Global pool is not capped. With 8 contexts of 32K among 128 the split is the same
  with and without it, and Local runs out again: 99 completed, 29 errors, while 87 % of the Global pool is free.
  There the lever is the existing `HOUSHO_MUSE_KV_REF_CTX`. MEASURED with 16,384 (slot `3zzbf4zd`, one run): 128 of
  128 completed, 0 errors, 6 deferrals, 657.6 s; Local 4,640 pages (11.86 GB), Global 46,572 pages (39.68 GB);
  Local-only refusals 1,592 (fewest free 416), Global-only refusals 0 (fewest free 37,996; 6.80 GB in use); peak
  `memory.used` 64,365 MiB as before (the whole budget was already allocated). Its replies are not comparable
  with the 99-context runs. A lower reference is the answer here, or a split that does not assume every
  slot is as long as the longest - not built, and by the numbers the next thing worth building for many short
  contexts beside a few long ones.
- ARITHMETIC for the 48 GiB server split recorded earlier (Local 3.92 GiB = 1,647 pages): about 49 windows of
  2,048 positions - not measured with real agents; the largest real-agent run so far had 16.

### Regression for `HOUSHO_PREFIX_AUTO_LCP` default ON (protocol addendum 10)

Part (a), synthetic, slot `3zzbf4za` (binaries v33 = commit b06bc67; MEASURED on the GPU, sustained load 83 C):

| workload | setting | reply hash | prompt rows | wall s | plan s / snapshot copies s | completed / errors | peak `memory.used` MiB |
|---|---|---|---|---|---|---|---|
| 32 independent tasks, each declaring its own prefix | `=0` (two runs) | 814b4a38a07f318e | 186,176 | 198.4, 198.0 | 0.0067-0.0070 / 0.0008 | 32 / 0 | 27,429 |
| | default (two runs) | equal | 186,176 | 199.1, 198.7 | 0.0069-0.0071 / 0.0008-0.0009 | 32 / 0 | 27,429 |
| the same tasks, nothing declared | `=0` | equal | 186,176 | 198.7 | 0.0080 / 0 | 32 / 0 | 27,429 |
| | default | equal | 186,176 | 200.4 | 0.0082 / 0 | 32 / 0 | 27,429 |
| three-level cell, one declared boundary, 32 workers | `=0` | 700a90b3ecca5a02 | 29,854 (the path before) | 46.2 | 0.0113 / 0.0005 | 32 / 0 | 27,583 |
| | default | equal | 19,455 | 37.2 | 0.0133 / 0.0008 | 32 / 0 | 27,583 |
| `prefix_wait_test` case list, new default, 128-row passes | | | | | | ALL PASS, 127 checks, 0 failed | |

On independent tasks the default does nothing visible: no wait, no automatic wait or park, no time-out or give-up
in any run; rows identical; wall 198.7-199.1 s against 198.0-198.4 s (declared) and 200.4 against 198.7 s
(undeclared), one to two runs each - a difference of 0.3-0.9 % that these few runs cannot separate from run-to-run
variation. Rules (1)-(3) of the addendum: PASS.

Part (b), REAL AGENTS, one pair (slots `3zzbf4zb`, `3zzbf4zc`; 16 agents, server `bin_serve16` in both arms;
DEVELOPMENT measurements, not official scores; Terminal-Bench tasks, kept apart from the cooperative tables above):

| arm | solved | agent time-outs | wall s | of it after the last step (verifier, teardown) | generated | prompt rows | evaluated again | ms/step | snapshot hits / misses | prefix waits / time-outs | peak `memory.used` MiB | K/V in use peak: Global / Local GiB | temperature C (mean), clock mean MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `HOUSHO_PREFIX_AUTO_LCP=0` | 8 / 16 | 8 | 2,325 | 22.6 | 190,251 | 609,978 | 156,681 = 25.7 % | 94.3 | 31 / 1 | 0 / 0 | 59,137 | 4.06 / 1.45 | 69-85 (83.5), 1,150 |
| default (unset) | 7 / 16 | 9 | 2,487 | 100.4 | 190,402 | 709,634 | 220,738 = 31.1 % | 98.7 | 36 / 1 | 2 / 0 | 59,137 | 3.89 / 1.44 | 68-86 (83.5), 1,139 |

Rule (4): no new error class - the only harness exception in both arms is the agent time-out (8 and 9), 0 server
log lines with error / exception / NaN / "KV cache is full" in both, no prefix-wait time-out, no memory deferral,
"no anomaly" from `agent_run_health.py` in both: PASS. Rule (5): wall(default) - wall(off) = +162 s, within the
624 s bound and also within the 189 s range of the other arm (of the 162 s, 78 s are verifier / teardown time
after the last step): PASS. All five rules pass; no revert is proposed.

What one pair does and does not show: no gross regression. The arms are not ranked: 7 against 8 solved and +162 s
are inside what repeated runs of ONE arm gave before (3-6 and 5-7 solved; 2,289-3,042 s). The default run
evaluated 99,656 more prompt rows, 64,057 of them compaction rebuilds (31.1 % evaluated again, 0.1 point above
the 23.8-31.0 % of the six earlier runs), with 480 turns against 451 and the same generated tokens. The counters
do not point at the switch (snapshot misses 1 in both arms: every rebuilt context started from the parked system
prompt in both), but one sampled pair cannot exclude a contribution; the cause is NOT established. If this is to
be settled, it needs repeated pairs.

## Arms

| arm | prompt | sharing |
|---|---|---|
| `unaware` | assignment FIRST, then private notes, then the common material | none possible |
| `independent` | identical to fork / auto (common, private, assignment) | none (no declared prefix) |
| `auto` | identical | declared prefix + `HOUSHO_PREFIX_WAIT=1` (single flight) |
| `fork` | identical | common part preloaded once, workers forked from it |
| `uncached3`, `flat3`, `hier`, `auto3` | three-level cell (addendum 3) | none / 1 level / 3 levels / one declared boundary |

## Columns

| column | meaning |
|---|---|
| `arm`, `common_tokens`, `children`, `private_tokens` | the cell: arm, common prefix L, workers N, private notes P per worker |
| `logical_prompt_tokens` | prompt tokens the workers hold in their contexts (submitted + inherited): what an engine without sharing would evaluate |
| `prompt_rows_evaluated` | PHYSICAL prompt rows the GPU evaluated |
| `dedup_ratio` | 1 - physical / logical prompt rows |
| `physical_prefill_tok_s`, `logical_prefill_tok_s` | prompt rows evaluated / wall; logical prompt tokens / wall. The logical rate is NOT a speed of the engine |
| `physical_decode_tok_s`, `logical_decode_tok_s` | generated tokens / wall; equal (no generated token is shared) |
| `repeated_rows`, `common_evaluations` | rows of the common part evaluated more than once; times the common part was evaluated |
| `preload_s` | fork arms: time to evaluate the shared levels before the first worker is created |
| `all_started_s`, `ttft_p50_s`, `ttft_p95_s`, `ttft_max_s` | time from the start of the cell to the first generated token of the last / median / p95 / last worker (preload included) |
| `wall_s` | start of the cell to the last worker's result; model loading excluded |
| `generated`, `tok_s_wall` | generated tokens of all workers; generated / wall (wall-clock generation rate) |
| `completed`, `success`, `errors` | turns that ended within 1,024 tokens; of them with the expected declaration in the visible answer; scheduler errors |
| `wall_s_per_completed`, `wall_s_per_success` | `wall_s` / completed (/ success): TOTAL elapsed time divided by assignments, not the duration of one assignment |
| `kv_positions_used` | K/V positions allocated at the end of the cell |
| `generated_per_completed`, `prompt_rows_per_completed`, `work_rows_per_completed` | per assignment: generated tokens; physical prompt rows; their sum (rows the GPU computed) |
| `wall_ms_per_work_row` | `wall_s` / (prompt rows + generated tokens): the work-normalised cost |
| `done_mean_s`, `done_p50_s`, `done_p95_s` | per assignment: start of the cell -> its completion (driver v19 on; empty before) |
| `own_mean_s`, `own_p50_s`, `own_p95_s` | per assignment: the first batch carrying the worker's job -> its completion (v19 on) |
| `driver` | driver build of the row |
| `global_*`, `local_*` | K/V pools at the end of the prompt phase: bytes in use, bytes saved by sharing, share ratio |
| `census_*` | `HOUSHO_DUP_CENSUS` counters of the decode phase (rows whose context shares positions, positions shared) |
| `mean_generated_per_worker`, `mean_reasoning_tokens` | per worker: generated tokens, of them reasoning |

## Cells not run

- `unaware` (old independent layout), private 128: 16K x 64, 32K x 32, 32K x 64 (1.0-2.1 M prompt rows each, 20-45
  minutes each at the measured 800 rows/s); private 512 and 2,048: 16K and 32K at every N.
- `auto`: private 512 and 2,048 (it evaluates the same rows as `fork`; covered by repeat conditions 2 and 4).
- `independent` (identical prompt): only the six repeat conditions.
- N = 8 and 64 at private 512 / 2,048 in every arm.
