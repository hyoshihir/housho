# Muse Glimmer: context budget sweep and stall_append at the chosen budget (registered 2026-12-25, before any run)

Development comparison on tuning tasks, not an official score. Official task definitions, limits and verifiers
unchanged; hidden tests are never shown to the agent.

## What the budget is (read from the code, before the runs)

* `context_budget` is an option of the agent session: the prompt length at which the harness rebuilds (compacts) the
  context. It reserves nothing.
* The logical limit of a context is the server's `--ctx-per-seq` (65,536 in these runs; 48 places, so 3.1 million
  logical positions against a pool of 0.97 million physical positions at 48 GiB).
* Physical KV is allocated page by page (64 positions) when a position is written. Admission of a prompt commits what
  the context holds + what is left of the prompt + at most `kv_commit_gen` = 256 positions of generation
  (`Scheduler::step`, "Memory commitment"). A prompt that does not fit is held back whole (`mem_deferred`) until
  others end; a step that finds the pool full sets the largest context aside (`mem_wait`); with a host tier idle
  contexts are evicted to host memory first; a context that cannot fit alone ends with the explicit error
  "KV cache is full". No path writes outside allocated pages.

So the logical limit and the physical commitment are already separate; the sweep measures what a budget costs.

## Sweep

Budgets 16,000 / 32,000 / 48,000 / 61,000 (`context_budget` = `context_budget_max`). The last cell is the "64K"
cell: 61,000 keeps budget + one reply inside the 65,536 positions that were validated against the reference.
Everything else equal: `housho-serve` of `muse-int` (sha256 per run; build v13 for all four, `HOUSHO_DUP_CENSUS=1` counters on: changed before the first run of the sweep), tensor-core linears + fast attention, KV ring
on (default), `HOUSHO_PREFIX_WAIT=1`, pool 48 GiB, no host tier, official sampling (1.0 / 0.95 / 64), default
reasoning effort, mode D, `token_budget` 20,000, the 8 pilot tasks, 8 concurrent, one attempt, `--prefill-chunk
1024`, `compact_target` 0.25, `stable_prefix` true, stall rebuild (no `stall_append`). Order 16K, 32K, 48K, 61K; each
run starts at or below 70 C and is hot within minutes (steady-state numbers; temperature and clock reported).

Reported per budget: prompt rows evaluated again as a share of prompt rows and as a share of WALL time (target
below 5 % of wall), solved of 8 by task, solved per GPU-hour, generated tokens/s over wall, KV bytes in use per pool
(global / local; mean and peak of `/v1/stats` samples every 30 s), compactions by cause, host load.

**Rule.** The chosen budget is the smallest one whose run has a repeated-prefill share of wall time at or below
5 %; if none reaches it, the one with the lowest share. Solved counts are reported as observations and do not enter
the choice: earlier identical pairs (A1/A2) differed by 3 points of repeated share and solved the same number, and
one run of 8 tasks cannot separate budgets by solving ability. A budget is rejected, whatever its share, if its
run shows harness errors, server errors or "KV cache is full".

## stall_append at the chosen budget (a new comparison, separate from the one at 48,000 that ended "not taken forward")

Conditions as above at the chosen budget. A = the sweep run at that budget (stall rebuild); B = the same with
`"stall_append": true`, run after the sweep; then A again if GPU time allows (B is then compared with both).

**Rule.** `stall_append` is taken forward only if B's repeated-prefill share of wall time is at or below 5 % and
below A's, and B's solved per GPU-hour and generated tokens/s over wall are both not below A's (every A that was
run). It is dropped if stalls per session rise by more than half or the share of stalls followed directly by another
stall doubles. A result in favour changes no default: because the comparison at 48,000 failed the same kind of
rule, a second B run confirming it is required first. The 48,000 comparison is not pooled with this one.

## Result of the sweep (2026-12-27; slots `3zzc`-`3zzf`; one run per budget; DEVELOPMENT measurements, not official scores)

Server `bin_serve13` as registered (built before `HOUSHO_PREFIX_AUTO_LCP` existed as a default; the scripts also pin
`=0`). 8 agents, 8 pilot tasks, one attempt. Each run waited for 70 C or less before starting (the slots began at 38-71 C).

| budget | prompt rows | evaluated again: share of prompt rows | share of WALL (DERIVED, `time_budget.py`) | solved of 8 (observation) | agent time-outs | wall s | generated | tok/s wall | ms/step | solved / GPU-h | compactions by cause | K/V in use, peak: Global / Local GiB | process VRAM max MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16,000 | 859,766 | 49.6 % | 25.9 % | 3 | 3 | 1,936 | 121,029 | 62.5 | 87.3 | 8.7 | budget 56, stall 20 | 1.37 / 0.95 | 58,704 |
| 32,000 | 424,906 | 29.9 % | 8.8 % | 4 | 2 | 1,912 | 119,173 | 62.3 | 69.9 | 11.5 | budget 8, stall 8 | 1.86 / 0.82 | 58,704 |
| 48,000 | 406,272 | 30.5 % | 8.2 % | 5 | 2 | 2,083 | 120,361 | 57.8 | 73.5 | 13.4 | budget 2, stall 9 | 2.24 / 0.84 | 58,704 |
| 61,000 | 393,668 | 30.0 % | 8.4 % | 5 | 2 | 1,897 | 119,216 | 62.8 | 74.5 | 13.2 | stall 10 | 2.36 / 0.82 | 58,704 |

No harness error other than agent time-outs, no server-log error line, no "KV cache is full" in any run: no budget
is rejected. Rule applied as registered: no budget reaches a repeated-prefill share of wall time of 5 % or less, so
the chosen budget is the one with the lowest share: **48,000** (8.2 %), the budget already in use. 32,000 and 61,000
are within 0.6 point of it (8.8 and 8.4 %), which single runs cannot separate; only 16,000 is clearly different
(25.9 % of the wall, twice the prompt rows, 56 budget compactions). From 32,000 up the compactions that remain are
almost all stall compactions (8-10 per run), not budget compactions: raising the budget further does not remove
them, and the 5 % target is not met by the budget alone. Solved counts (3, 4, 5, 5) are observations and did not
enter the choice. Process VRAM is the same at every budget (reserved pools); the K/V in use grows with the budget
on the Global side only (1.37 -> 2.36 GiB peak).

The `stall_append` comparison "at the chosen budget" of this protocol has not been run as registered here (8
agents, B after the sweep). At the same budget the separate 16-agent comparison of
`docs/muse-append-only-protocol.md` (two pairs) exists; it is not pooled with this sweep.

## Bare defaults on merged main (2026-12-27; slot `3zzh3`, server `bin_serve12`; one run; DEVELOPMENT measurement)

Question registered in the slot script: does the server with NO option beyond `token_budget` 20,000 (no `--model`,
no `--ctx-per-seq`, no context budget / `compact_target` / `stable_prefix` in the sessions, pool at its default of
8 GiB, no prefix wait in the environment; `HOUSHO_PREFIX_AUTO_LCP=0` pinned) reproduce the 7-8 % re-prefill share
of wall of the tuned runs, and is 8 GiB enough for 8 agents?

| solved of 8 | agent time-outs | wall s | generated | tok/s wall | ms/step | prompt rows | rows of compaction rebuilds: share of WALL (DERIVED) | memory deferrals | "KV cache is full" / server errors | K/V in use, peak: Global / Local GiB | process VRAM max MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 2 | 1,690 | 99,659 | 59.0 | 61.4 | 275,668 | 58,380 rows = 4.6 % | 17 | 0 / 0 | 1.90 / 0.71 | 22,900 |

The Muse default model and the 48,000 default budget are picked up without options. Re-prefill after compaction
is 4.6 % of the wall, not above the tuned runs' 8.2-8.8 %. 8 GiB is enough in the sense that nothing failed, but
not free: 17 admissions were deferred for memory (0 in the four 48 GiB runs of the sweep above), with 2.6 GiB of K/V in use at the peak.
One run of 8 tasks: the solved count (3) is an observation, inside the 3-5 of the other single runs today.

## stall_append at 48,000: how the owed comparison is run (written 2026-12-28, before the runs)

The rule above is unchanged. One circumstance changed after it was written: `HOUSHO_PREFIX_AUTO_LCP` became the
default for Muse (2026-12-27), and the sweep run at 48,000 (`muse_bud48k_p8`, server `bin_serve13`) had it pinned
to 0. Runs before and after that change are not pooled, so the sweep run cannot be the A of this comparison.
Both arms are therefore run now, on one binary (`bin_serve17`, the commit that adds the part sizes to the
compaction event; logging only), with `HOUSHO_PREFIX_AUTO_LCP` unset (new default on), all other conditions as in
the sweep at 48,000: 8 pilot tasks x 1, 8 concurrent, `--snapshots 4`, official sampling.

* order: B (`"stall_append": true`, slot `3zzi1`, job `muse_sa48k_B_p8`), then A (stall rebuild, slot `3zzi8`, after the AUTO_LCP pairs of PROTOCOL addendum 11,
  job `muse_sa48k_A_p8`); output under `results/muse-int/stall_append_48k/` (ignored; only aggregates are committed)
* the rule is applied to this A and this B. The sweep run is listed beside them as a pre-change run and does not
  enter the rule. One pair does not rank the arms beyond what the rule says; a result in favour changes no default.
* a run that fails (server error, time limit of the slot, wrong server) stays on record as failed; blanks, not zeros.

### Result (read 2026-12-29; one pair, development measurement, sustained load)

| arm | solved of 8 | wall s | solved per GPU-hour (wall) | generated tokens / s of wall | rows evaluated again | re-prefill share of wall | compactions (stall / budget) | stalls (per session) | stall directly after a stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A, stall rebuild (`3zzi8`) | 5 | 1,917.2 | 9.39 | 54.7 | 105,676 | 7.60 % | 11 (9 / 2) | 9 (1.1) | 33.3 % |
| B, `stall_append` (`3zzi1`) | 5 | 1,809.2 | 9.95 | 61.8 | 54,040 | 3.89 % | 4 (0 / 4) | 9 (1.1) | 22.2 % |

Rule, clause by clause: B's share 3.89 % is at or below 5 % and below A's 7.60 %; B's solved per GPU-hour and
generated tokens per second are not below A's; stalls per session did not rise; the share of stalls followed
directly by a stall did not double. **The rule is met by this pair.** As registered, that changes no default and
ranks nothing: a second B run confirming it is required first, and the earlier comparison at 48,000 that failed the
same kind of rule is not pooled with this one. The same solved count in both arms is not an equivalence statement.
No error line in either server log.

**Readings (coordinator's ruling of 2026-12-29, after the result was seen; docs/muse-reprefill-study.md 6.6).** One
session of B (install-windows-3.11, reward 0) listed the trial's empty `/logs/verifier` directory and is invalid in
the primary reading: B 5 of 7, generated tokens 91,798, rows evaluated again 37,614, stalls 8 (1.14 per session),
stall directly after a stall 2 of 8 (25 %); A unchanged (5 of 8). No session of either arm ran more than 5 s past
its time limit, so the budget-strict reading equals as run. Clause by clause in the primary reading: re-prefill
share - a job-level time that cannot be split by session; removing a session can only lower B's part of it, so it
stays at or below 3.89 % (ARITHMETIC) and below A's; solved per GPU-hour unchanged (9.95 against 9.39); stall
clauses not triggered; **generated tokens per second of wall: 50.7 for B's 7 valid sessions against A's 54.7 - below
A's**. (With the same task removed from A as well, A is 44.3; that matched comparison is not what the ruling
defines.) **Outcome of the rule: met as run, not met in the primary reading - "depends on the reading".** No
default changes either way.
