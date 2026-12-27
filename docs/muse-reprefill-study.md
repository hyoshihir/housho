# Muse Glimmer: AUTO_LCP and re-prefill, snapshot-based compaction (owner instruction set 2026-12-28, items 3-5)

Terminal-Bench development measurements, not official scores. Nothing here is cooperative-workload data. Official
sampling (1.0 / 0.95 / 64). No evaluation task and no verifier file was opened; tasks appear as T01-T08.
MEASURED = read from logs or counters; ARITHMETIC = computed from measured values; HYPOTHESIS = not tested.

## 1. Log-based decomposition of the recorded pair (2026-12-28; no replay, no GPU)

Pair: `muse_lcpdef_p16_off` (`HOUSHO_PREFIX_AUTO_LCP=0`) and `muse_lcpdef_p16_on` (default), server `bin_serve16`,
16 concurrent sessions = 8 tasks x 2 trials, `context_budget` 48,000, `compact_target` 0.25, `stable_prefix` on,
`stall_turns` 12, `--snapshots 4` (PROTOCOL addendum 10). Reproduce:
`python3 scripts/compaction_decomp.py <off job> <on job> --labels "AUTO_LCP=0,default"`.

| MEASURED (event logs, scheduler counters) | AUTO_LCP=0 | default |
|---|---:|---:|
| finished turns | 451 | 480 |
| compactions | 16 | 21 |
| - cause stall / budget | 13 / 3 | 19 / 2 |
| rows evaluated at compactions (= scheduler `prefill_again_rows`) | 156,681 | 220,738 |
| rows taken from a snapshot at compactions | 41,521 | 52,179 |
| compactions with a snapshot hit | 16 of 16 | 21 of 21 |
| compactions where evaluated + reused != length after | 0 | 0 |
| shortest reused part (system prompt + tools) | 2,415 | 2,415 |
| compactions that reused more than 2,415 | 2 | 2 |
| second and later compactions of a session / of them reused the stable part | 4 / 2 | 9 / 1 |
| first compactions that reused a stable part (parked by the other trial of the task) | 0 | 1 |
| mean length before / after a compaction | 26,517 / 12,388 | 29,290 / 12,996 |
| mean rows evaluated / reused per compaction | 9,793 / 2,595 | 10,511 / 2,485 |
| rebuild time summed over sessions (s) | 244.8 | 368.1 |
| re-prefill share of wall (row-share attribution, `time_budget.py`) | 8.90 % | 11.79 % |
| `snapshot_hits` / `snapshot_misses` / `snapshot_evictions` / `prefix_waits` | 31 / 1 / 13 / 0 | 36 / 1 / 16 / 2 |

| difference in rebuild rows, default - AUTO_LCP=0 (ARITHMETIC) | rows | share |
|---|---:|---:|
| total | +64,057 | 100.0 % |
| count term: (21 - 16) compactions x 9,793 rows | +48,963 | 76.4 % |
| per-compaction term: 21 x (10,511 - 9,793) rows | +15,094 | 23.6 % |
| - longer rebuilt context: 21 x 608 | +12,777 | |
| - smaller reused part: 21 x 110 | +2,317 | |

Per task (two trials summed), rows evaluated at compactions, AUTO_LCP=0 -> default: T01 25,822 -> 30,563;
T02 0 -> 7,090; T03 14,232 -> 61,195 (2 -> 6 compactions, +46,963 = 73 % of the difference); T04 43,542 -> 58,100;
T05 0 -> 0; T06 46,062 -> 40,188; T07 11,870 -> 7,948; T08 15,153 -> 15,654.

What the logs establish (MEASURED):

* Every rebuild in both arms started from a parked snapshot and evaluated exactly the rest of the rebuilt context.
  No rebuild in the default arm reused less than the 2,415-token system prefix that the old path reuses.
* The "smaller reused part" term is not a loss of reuse per event: it is the mean over a different set of events
  (2 of 16 events above 2,415 against 2 of 21; rows reused beyond 2,415: 2,881 against 1,464).
* A stall compaction is triggered by the agent's own rule (`stall_turns` turns without a file change or a new test
  outcome, `agent.cpp`), not by the scheduler. The default arm had 6 more stall compactions and 1 fewer budget
  compaction.
* The 16 sessions are not 16 independent samples. Both trials of a task use the same turn seeds: they ran
  identically for 1-30 leading turns (AUTO_LCP=0) and 1-39 (default) per task; in T03 30 of 33 and 39 of 47 turns.
  T03's two trials stalled once each in one arm and three times each in the other. Across the arms the same task
  diverges after 1-5 turns.
* The one visible effect of the deferred reuse: in T03 (default) the second trial's first rebuild waited for the
  first trial's identical stable part and reused 2,934 rows instead of 2,415 (also 3,360 at the second rebuild);
  `prefix_waits` 2. With AUTO_LCP=0 twin rebuilds each took the system snapshot at submission and evaluated the
  rest twice.

Reading: 76 % of the +64,057 rows is the number of compactions, 20 % is longer rebuilt contexts, both properties
of the sessions' trajectories; the logs show no event in which the default path evaluated rows the old path would
have reused. HYPOTHESIS, not established by one pair: the higher stall count is sampling variation concentrated
in one task whose two trials are near-copies. Whether the scheduler path changes anything for an IDENTICAL event
sequence is the question of the replay (section 2).

## 2. Deterministic replay, AUTO_LCP=0 against default

### Protocol and pass rule (registered 2026-12-28, before the comparison was run)

Tools (extended, not duplicated): `scripts/extract_trace.py` writes per session the start offset, per turn the prompt
and generated lengths and the recorded end time, and per compaction the reason, length before / after and the stable
part (logged where the server logs it, observed where a later rebuild reused it, otherwise ESTIMATED as
100 + 40 x turn: a derived figure); two trials of one task that ran identically are marked as twins for their
common leading turns. No text, task or trial id is written. `tests/trace_replay.cpp` feeds exactly these events to
the real scheduler: synthetic deterministic tokens (a function of session, turn and position only), greedy
decoding to the recorded generated length, rebuild = release, create, system prefix + stable part (an append-only
stream per session) + volatile part, `cache_prefix` = system + stable, as `Agent::compact` does. Timing rule
`--recorded-clock F`: every turn is submitted at F x its recorded time, or when its predecessor has ended.

* Engine: CPU scripted engine (`trace_replay_mock`), `HOUSHO_MOCK_STEP_MS=2`, F = 0.02 (the recorded job had 98.7 ms
  per step). These rows are CPU scripted-engine rows: they measure scheduler and K/V management decisions (rows,
  snapshot choice), not time. `--snapshots 4 --seqs 48 --prefill-chunk 1024`, `HOUSHO_PREFIX_WAIT=1`.
* Cells: trace of the recorded off run and trace of the recorded default run, each with
  `HOUSHO_PREFIX_AUTO_LCP=0` and with the variable unset, three repetitions each (thread timing is not exact).
* Per event (EVENT lines, `events` in the result): compaction or start, reason, length before / after, stable part
  declared, prompt rows, rows taken from a snapshot (the longest matching parked prefix the scheduler found), which
  snapshot (none / system / own earlier stable part / the same stable part parked by a twin / other), rows
  evaluated, and rows evaluated although the session's own earlier stable part covered them (cause: that snapshot
  was no longer parked).
* PASS RULE. (1) every cell completes all turns without error; (2) for one trace the reply hash is the same in all
  six runs (identity of the generated tokens across the two settings). VERDICT: the default is reported as a
  REGRESSION in rebuild rows if for a trace the rows evaluated at rebuilds with the default exceed those with `=0`
  in all three repetitions; as a gain if they are lower in all three; otherwise as no difference. Any single event
  where the default takes fewer rows from a snapshot than `=0` in every repetition is listed with its cause.
* Snapshot places (cause of the stable-part misses): the same two traces with `--snapshots` 4, 8, 16, 24, 32
  (`--seqs 80`), default setting, one run each plus `=0` at 4 and 32. Eviction is accepted as the cause of a miss
  if the miss disappears when the number of places is raised and nothing else changes.
* GPU confirmation: one slot, the default-run trace, both settings, same rule, after the CPU result.

## 3. What a compaction rebuild evaluates today, and what a snapshot restores

Existing analysis: `docs/compaction-without-rebuild.md` section 1 (old model, 8 agents). For this pair (MEASURED):

| part of the rebuilt context (mean 12,388 / 12,996 tokens) | restored from a snapshot today | rows |
|---|---|---|
| system prompt + tool definitions | always (16 of 16, 21 of 21) | 2,415 per rebuild |
| stable part: header, request, activity log (`stable_prefix`, declared as `cache_prefix`) | only when a snapshot of exactly an earlier state of it is still parked: 2 of 4 and 1 of 9 later compactions, plus 1 twin | 519, 945, 1,403, 1,478 where measured; not logged otherwise |
| volatile part: notes, files list, working memory / file pages, runtime notice, digest of recent turns | never (it is rewritten at every rebuild) | the rest: about 8,500-10,500 per rebuild |

* The mechanism "restore the unchanged leading part from a snapshot, prefill only the changed suffix" exists
  (`Agent::compact` declares system + stable part, `Scheduler::try_reuse` takes the longest parked proper prefix).
  It restored 19.1-20.9 % of the rebuilt rows. A second implementation is not needed.
* Upper bound of a perfect stable-part hit, from the four measured values: 0.5-1.5 K of a 12-13 K rebuild
  (ARITHMETIC: at most about 10 % of the rebuild rows). The remaining 8.5-10.5 K rows per rebuild are content the
  runtime rewrites; K/V behind the first changed token cannot be reused. Reaching the 5 % target therefore
  depends on the content and frequency side (stall answered by an appended notice, `stall_append`; layout with the
  volatile part late), not on a new snapshot mechanism.
* Not established: why 2 of 4 and 8 of 9 later compactions missed the stable snapshot. Candidates (HYPOTHESIS):
  eviction (4 snapshot places for 16 sessions; 13 and 16 evictions), a token spanning the old end of the log, log
  restart. The compaction event does not record the stable length or the parts; this logging is the next change.

## 4. Tracking (item 5)

`results/tracking/metrics.csv` (to be added): one row per dated real-agent run.
