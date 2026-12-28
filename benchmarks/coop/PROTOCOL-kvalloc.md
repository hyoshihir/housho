# Addendum: Global / Local K/V division under mixed context lengths (branch `muse-kvalloc`)

Written 2026-12-28, before the first GPU run of this branch. Rules are not relaxed afterwards; a run that breaks one
stays in the tables with its cause. Synthetic workload (`hier_bench --mode kvmix`, material of `benchmarks/coop`):
**not Terminal-Bench**, never pooled with real-agent numbers. The 51 evaluation tasks and hidden tests are not used.

## 1. Arms (all switches default OFF; the default path is arm `fixed_default`)

| arm | switches | kind |
|---|---|---|
| `fixed_default` | none | fixed split, reference = the slot's maximum length |
| `fixed_ref16k` | `HOUSHO_MUSE_KV_REF_CTX=16384` | fixed split, the reference that gave 128 / 128 before |
| `auto` | `HOUSHO_MUSE_KV_SPLIT_AUTO=<mix of the whole run>` (`--declare-mix`) | start-up automatic |
| `auto_stale` | `HOUSHO_MUSE_KV_SPLIT_AUTO=<mix of the first wave only>` | start-up automatic from an observation that goes out of date (scenario `shift` only) |
| `dynamic` | `HOUSHO_MUSE_KV_SHARED=1` | run-time dynamic (shared arena) |
| `dynamic_affinity` | + `HOUSHO_MUSE_KV_SHARED_AFFINITY=1` | CPU page model only unless it differs there from `dynamic` by more than 2 completed contexts or 5 points of fragmentation |

## 2. Workloads (`benchmarks/coop/kvmix.py`, `SCENARIOS`)

Context lengths are material tokens (the system turn and the question come on top); every context generates up to
128 tokens with the **official sampling** (temperature 1.0, top_p 0.95, top_k 64; seed fixed per context). A context
stays alive and idle after its turn (as an agent between turns) until the next wave has been submitted.

| scenario | waves | prompt tokens (arithmetic) | K/V budget on the GPU |
|---|---|---:|---|
| `many_short` | 64 x 2K, 4 x 8K, 2 x 16K, 1 x 32K, 1 x 64K | ~296 K | 12 GiB (scarce) |
| `few_long` | 4 x 2K, 2 x 8K, 2 x 16K, 2 x 32K, 2 x 64K | ~254 K | 48 GiB (**the fixed split suffices**: no-regression case) |
| `shift` | 48 x 2K; then 3 x 32K + 1 x 64K; then 40 x 2K + 2 x 8K (next wave when half of the current has ended) | ~360 K | 12 GiB |
| `known_120x2k_8x32k` | 120 x 2K + 8 x 32K | ~508 K | 48 GiB (the earlier measurement: 99 / 128 default, 128 / 128 at 16K) |

Budgets were chosen from the CPU page model's sweep (8 / 12 / 16 / 24 / 48 GiB, `results/kvalloc/cpu_sweep.csv`)
as the points where the arms differ; the sweep itself is reported whole, including budgets where nothing differs.

## 3. What is recorded per run (`kvmix.py summarize`; an absent value is an empty cell, never 0)

completed, refused (contexts; of them "KV cache is full"), steps refused per pool (Global only / Local only / both),
generated tokens and generated tok/s over the wall time (prompt tokens never enter it), first-token time p95, wait
(submission to first pass) mean and p95, memory deferrals, **the four memory quantities kept apart**: Global K/V in
use (peak at fit checks), Local K/V in use (peak), both together (peak of the sum), reserved VRAM (peak
`memory.used`, GPU only); fragmentation (largest share of the Global pool's held pages that were holes; arena arms
only), bytes evicted to host, host time of the page bookkeeping (`kv_mgmt_s`: fit checks + begin / use / append +
trims), of the arena itself (`allocator_s`) and of scheduler planning; GPU temperature range, clock mean / min, power
mean under load. CPU page model rows carry no time values.

## 4. Procedure

* GPU only through the slot queue (`scripts/gpu_slot/kvalloc/`), frozen copies of the binaries with their SHA-256.
* Every run is its own process and starts at <= 68 C. Main conditions: 3 repetitions, arm order rotated per
  repetition (r1: A B C D, r2: D C B A, r3: B D A C) to limit thermal bias. Cold / sustained: every run starts cooled
  and runs into throttling; the temperature range and clock are in the table instead of a separate cold run.
* Correctness gate BEFORE any workload slot (slot `500`): `muse_kv_ring_check` matrix (forks, snapshots, copy on
  write, eviction to host and return) and stress with `HOUSHO_MUSE_KV_SHARED=1`, page-table check and poison on,
  against the clean references; the three negative controls must still fail.

## 5. Pass rules

1. **Default path bit-identical.** `fixed_default` of this branch gives the same per-context reply hashes as the
   binary built from the base commit `f0bc284`, greedy and official sampling, on the same workload. Any difference
   fails the branch.
2. **Dynamic and automatic paths give the fixed path's output.** For every context that completes in two arms, the
   reply hash is equal (greedy AND official sampling). One differing context fails the arm; it is then not offered
   as a variant of anything.
3. **Gate.** Matrix and stress: 0 positions different, no NaN, invariants hold, no leak (no referenced page after
   the last release, arena back to all chunks free); negative controls fail as required.
4. **No regression where the fixed split suffices** (`few_long` at 48 GiB; `known_120x2k_8x32k` against
   `fixed_ref16k`): completed must be equal; the difference in generated tok/s and first-token p95 is STATED with the
   spread of the 3 repetitions. A difference inside that spread is reported as "not distinguishable", outside it as
   a regression or gain of that size. No threshold is declared "acceptable" in advance.
5. **A gain is claimed only as measured**: completed / refused counts per arm with all repetitions shown. If
   repetitions disagree on completed counts, the range is reported and the cause looked for before scaling up.
6. An anomaly (hang, exception, differing hash, a leak) stops the batch: no retry that hides it.

## 6. What would make the mechanism "not worth it"

If `auto` equals `dynamic` on every scenario including `shift` and `auto_stale`, the arena buys nothing a start-up
choice does not; if `dynamic` costs measurable tok/s where the fixed split suffices, that cost is the price. Both
outcomes are reported as such.

## 7. Reporting form (added 2026-12-28 after the gate, before any workload cell was read; adopted from a reviewer)

No rule above changes. The workload results are reported as **two sections with two verdicts**:

* **Speed / capacity**: completed, refused per pool, generated tok/s, first-token p95, wait, fragmentation, eviction
  volume, management overhead, with temperature.
* **Answer identity**: per-context reply hashes across fixed / start-up automatic / dynamic on the contexts that
  complete in the arms compared; contexts compared, contexts different, and contexts that could not be compared at
  all (refused in one arm: no counterpart). Official sampling and greedy are labelled as such.

A capacity gain is never stated as established without the identity section beside it.

## 8. Comparability of the identity check, and thermal confounds (added 2026-12-28 on a reviewer's point; no pass rule changes)

* Against the default fixed arm only the contexts it completes can be compared: 15 of 72 in `many_short`, 34 - 35
  of 94 in `shift`. ONE identity slot is added (`550_kva_many_short_identity.sh`): the 72 contexts of `many_short`,
  official sampling, four arms, under conditions where the default fixed split completes all. The budget that does
  so with idle contexts held is 64 GiB on the CPU page model and does not fit the card; the slot therefore releases
  every context when it ends (`--hold 0`) at 24 GiB. It is an identity run: nothing is refused, so it is not a
  capacity row and its speed is not reported as a result. The greedy workload slot planned before this point
  (`many_short`, 12 GiB, arms `fixed_ref16k` / `auto` / `dynamic`, label `g1`) was withdrawn by me for a few hours
  to keep the added GPU work under 30 minutes; that was a mistake (the cap applied to newly added work only) and it
  is restored unchanged as `551_kva_many_short_greedy.sh`.
* Every arm starts from the same threshold (cooled to <= 68 C); its start temperature (first sample), mean clock
  and mean power are recorded per run. A speed figure whose start temperature differs from its comparison
  partner's by more than 5 C is marked **not comparable** in the report.

## 9. Defect of the workload driver found on `shift`, default arm (added 2026-12-28, before the re-run is queued)

Slots 520 - 522, default fixed arm: 34 / 34 / 35 of 94 completed. Cause (from the raw files, the driver's source
and a CPU reproduction; the raw files hold wall-clock times and no step index, so the step at which the admitted
sets part cannot be read from them):

* The first driver polled futures every 5 ms on its own thread and, when a wave was due, submitted the next wave
  one `create` / `generate` call at a time and only then released the previous wave's idle contexts, again one call
  at a time. The scheduler drains its command queue between steps, so a step can run between two of these calls.
* In this cell wave 1 (3 x 32K + 1 x 64K) becomes due at the moment nothing decodes and the 16 idle contexts of
  wave 0 still hold the Local pool. A step that sees a wave-1 prompt before the releases refuses it at once ("KV
  cache is full": nothing decodes and nothing fits beside the idle contexts). How many of the four are seen in
  that state is decided by thread timing: 2 in r1 and r2 (contexts 48, 49 end at the wave's submission time,
  27.36 s and 28.03 s), 1 in r3 (context 48 only).
* Two immediate refusals of four also meet `--next-at 0.5`, so in r1 / r2 wave 2 was submitted in the same instant
  as wave 1 (27.36 / 27.36 s; 28.03 / 28.04 s), in r3 only after a second long context had ended (281.61 s). That
  is the whole difference in steps (614 / 614 / 683), refusals, waiting time and whole-run hash.
* Same binary, same settings, CPU page model, 21 processes (step time 0 - 300 ms): 32, 33, 34 or 36 completed,
  with 0, 1, 2 or 4 of wave 1 surviving. The CPU table's 33 and the GPU's 34 - 35 are the same race with a
  different outcome, not a difference between the page model and the card.
* The contexts completed in all three GPU repetitions (34) have identical replies (0 different): the engine's
  output per context did not depend on the run; the set of contexts the DRIVER got admitted did.

This is a benchmark defect, not an engine finding: admission is a function of the scheduler's state at a step, and
the state depended on when the driver's calls arrived. Fix (driver only, commits `d548917`, `881216f`; the engine
sources of binary `hier_bench.kva3` are those of `kva2`): wave changes happen at scheduler ticks (inside a token
callback, so all commands of a change are drained together before the next step) or, when nothing can run, from
the driver thread with the scheduler held in a trigger context's `on_scheduled` callback until every command of
the change is queued. The output records the logical position of every wave change (tokens generated, contexts
ended) and `non_atomic_submissions`.

CPU page model with the new driver, 27 processes, step time 0 - 300 ms: every one 36 / 94, 716 steps, 14,454
Local-only refused steps, waves at (0 tokens, 0 ended), (2,048, 48), (2,526, 50).

Re-run on the GPU: `560_kva_shift_default_stepdriver.sh`, default arm of `shift` only, 12 GiB, official sampling,
3 processes (labels d1 - d3), each from <= 68 C. Stated time: up to 30 minutes of wall time, about 20 of GPU work.
Stated before the run:

* Requirement: the three repetitions have the same completed set, the same wave positions, the same reply hash per
  context, and `non_atomic_submissions` = 0. If they differ, admission in the engine depends on something other
  than the command order, which is an engine finding; the lane stops scaling up and looks for it.
* Prediction of the CPU page model (not a requirement): 36 completed, contexts 0 - 15, 48 - 51, 52 - 66 and 68. A
  reproducible GPU result that differs from it is a discrepancy of the page model and is reported as one.
* Agreement of the re-run is not by itself the proof of the cause; the proof is the mechanism above and the CPU
  reproduction of both behaviours from the two drivers.

Consequences for the cells already run with the first driver: `many_short`, `few_long`, `known` and the identity
slot have one wave (no wave change; correction after slot 542: the first wave too was submitted call by call, so the
composition of the first step and the count of refused fit checks vary slightly, completed sets and hashes do not). `shift`, the four arms that complete 94 / 94: the
completed set cannot differ, but their waiting times were measured with wave changes that were not atomic; they
are reported with that note. The default-arm rows of 520 - 522 stay on record as defective-driver rows.
