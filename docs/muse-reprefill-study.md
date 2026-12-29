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

### Result on the CPU scripted engine (2026-12-28; rows and snapshot decisions only, no time)

Traces: `tests/data/traces/muse_lcpdef_p16_{off,on}.trace.json` (lengths and times only). Table:
`python3 scripts/replay_events_report.py <results>`. Every cell completed all turns without error; the three
repetitions of a cell gave identical counters. The replay of each trace under the setting it was recorded with
reproduces the recorded job exactly (156,681 rows, 31 hits, 13 evictions; 220,738 rows, 36 hits, 16 evictions,
2 prefix waits), which the protocol did not require and which supports the timing rule.

| trace (CPU scripted engine, 4 snapshot places) | `=0` | default | default - `=0` | reply hash |
|---|---:|---:|---:|---|
| recorded off run: rows evaluated at 16 rebuilds | 156,681 | 156,101 | -580 (-0.37 %) | 50050e9f6aa99ed1 in all runs |
| recorded default run: rows evaluated at 21 rebuilds | 222,202 | 220,738 | -1,464 (-0.66 %) | 71638b5142f7bbe1 in all runs |
| the same with `--no-twins` (no two sessions share tokens above the system prompt) | 156,681 / 222,202 | 156,681 / 222,202 | 0 / 0 | the same two hashes |

* PASS (1), (2). VERDICT by the registered rule: with the default the rebuild rows are lower in all three
  repetitions on both traces - a gain, and a small one; NOT a regression. No event took fewer rows from a snapshot
  with the default than with `=0`. The events that differ (`--diff`): 1 of 32 and 2 of 37, each a rebuild whose
  twin session was rebuilding the same stable part at the same moment; with the default the second waits and starts
  from the first one's stable part (2,934 / 3,360 rows instead of 2,415), with `=0` both take the system snapshot
  at submission and evaluate the stable part twice.
* Answer to the owner's question: for an identical event sequence AUTO_LCP does not add re-prefill rows. The
  +64,057 rows of the recorded pair are the difference between the two event sequences (222,202 against 156,681 at
  the same setting): 5 more compactions and longer rebuilt contexts, section 1. No fix or revert is proposed.

Snapshot places (default setting; `=0` at 4 and 32 beside it), later rebuilds that started from the session's own
earlier stable part / rows evaluated although that part had been evaluated before:

| `--snapshots` | off trace: own stable hit | rows missed | evictions | default trace: own stable hit | rows missed | evictions |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 of 4 | 1,984 | 12 | 1 of 9 | 5,789 | 16 |
| 8 | 3 of 4 | 580 | 8 | 3 of 9 | 4,149 | 12 |
| 16 | 4 of 4 | 0 | 0 | 9 of 9 | 0 | 4 |
| 24, 32 | 4 of 4 | 0 | 0 | 9 of 9 | 0 | 0 |
| 4, `=0` | 2 of 4 | 1,984 | 13 | 0 of 9 | 6,308 | 18 |
| 32, `=0` | 4 of 4 | 0 | 0 | 9 of 9 | 0 | 0 |

* Cause of the stable-part misses: EVICTION. The misses disappear when the number of places is raised and nothing
  else changes (registered criterion). Independent check on the recorded logs: an LRU model of 4 places fed with
  the recorded compaction times predicts the recorded outcome of 4 of 4 later compactions (off run) and 8 of 9
  (default run; the ninth is the twin hit above). 16 sessions each park a stable part at every rebuild; with 4
  places (one of them the system prompt) a session's own part survives only if its next rebuild comes within
  about three other rebuilds. The tokenizer and log-restart candidates are not needed to explain any recorded
  miss; they are not tested by a replay with synthetic tokens.
* Gain of a stable-part hit at EVERY later compaction (CPU replay; stable lengths ESTIMATED for 34 of 37 rebuilds,
  so these are derived figures until the runs with `n_stable` in the event log are in): 1,984 rows of 156,101
  (1.3 %) and 5,789 of 220,738 (2.6 %). First compactions cannot gain (their stable part was never evaluated in
  that form). More places is an existing knob (`--snapshots`, with `--seqs` to match); 16 places sufficed for 16
  sessions here. It is worth at most about 3 % of the rebuild rows, i.e. about 0.3 points of the 8.9-11.8 %
  re-prefill share: it does not reach the 5 % target. No default is changed.

### GPU confirmation (registered 2026-12-28, before the run)

Slots `3zzi9a` (`=0`) and `3zzi9b` (default), binary `trace_replay.v12`, trace of the recorded default run,
`--recorded-clock 1.0` (the recorded times; the run lasts about as long as the recorded job, so each slot is
stated as longer than 20 minutes: limit 3,000 s), `--snapshots 4 --seqs 48 --prefill-chunk 1024`,
`HOUSHO_NATIVE_BATCH=1024 HOUSHO_NATIVE_KV_GIB=48 HOUSHO_PREFIX_WAIT=1`, greedy (identity check), temperature
<= 68 C before each run and printed before / after. PASS: both runs complete all 480 turns without error and give the
same reply hash. Reported: rows evaluated at rebuilds per setting (CPU expectation 222,202 and 220,738; GPU timing
can move a hit or a miss, so the expectation is not part of the pass rule), per-event differences, wall, re-prefill
time (`prefill_again_row_share_s`). The default is reported as a regression on the GPU only if its rebuild rows
exceed those of `=0` AND the per-event table shows an event where it took less from a snapshot.

### Cost of more snapshot places (existing knob `--snapshots`; nothing built)

* MEASURED, existing run: at the end of the recorded default run (all sessions released, 4 places parked: the
  system prompt and three stable parts) the pools held 7,872 positions of 3,148,800 (`kv_total_positions` -
  `kv_free_positions`): 2,432 for the system prompt (38 pages of 64) and about 1,813 per stable part.
* ARITHMETIC from the page sizes (Global 851,968 B and Local 2,555,904 B per 64-position page; Local only for the
  last 2,048 positions): about 24 MB Global + up to 72 MB Local K/V in use per additional parked stable part, so
  12 more places are at most about 1.2 GB of K/V in use (22,000 positions, 0.7 % of the pool) while their owners
  are between rebuilds. Reserved VRAM does not change: the pools are reserved at start (peak `memory.used`
  59,137 MiB in both recorded arms). One sequence id per place (16 of `--seqs 48`).
* Admission: at 16 sessions the pool is several times larger than the need (0 `mem_defers`, 0 `mem_waits` in all 14
  recorded 16-agent runs), so no effect is expected; where a pool binds (the 128-session cooperative cells), every
  place takes pages from live contexts and the knob should stay at its value. Not measured there.
* The cost is small at this scale, so 16 places is one arm of the GPU confirmation: slot `3zzi9c` (default
  setting, `--snapshots 16`, otherwise as `3zzi9b`), reporting positions held at the end, evictions,
  `mem_defers`, peak `memory.used` and the rebuild rows (CPU expectation 214,949 against 220,738). Registered
  reading: the knob is recommended for 16-session real-agent runs only if this run shows 9 of 9 own-stable hits,
  no `mem_defers` and the same reply hash; the gain stays about 2.6 % of rebuild rows either way.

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
* Why 2 of 4 and 8 of 9 later compactions missed the stable snapshot: eviction (section 2). The compaction event
  now records the stable length and the part sizes (commit b8ad938, server `bin_serve17`).

## 4. Tracking (item 5)

`results/tracking/metrics.csv` (to be added): one row per dated real-agent run.

## 5. Representations of the recent-turn digest, A-E (2026-12-28; CPU, ARITHMETIC on recorded logs - nothing here ran on the GPU)

About 95 % of what a compaction evaluates again is the digest of recent turns. Its entries are a pure function of
their step (prose cut at 500 characters, arguments at 90, a result at 1,500 - head and tail), and every step is
archived whole under its #address, so the same stream can be laid out differently with what exists (the
append-only stable part and its restart rule, the memory store, `mem_read`); no embedding retrieval anywhere.

* **A** present: the newest entries that fit are written again, behind the state, at every compaction
* **B** append-only: entries join the append-only stable stream, the state moves behind it; a compaction appends the
  steps since the last one; past the cap the stream restarts from its newer half (one full evaluation)
* **C** differential: B, and a result equal to one already in the stream becomes a reference
* **D** immutable checkpoint + event log: B, and the state is frozen at a restart; afterwards only state changes
  are appended
* **E** external: entries stay in the memory store only; the context keeps the one-line log and the state

`scripts/digest_repr_replay.py`, 43 development runs with compactions (738 compactions), same compaction turns for
every layout, cap 36,000 characters, entry sizes ESTIMATED from the tool traces, snapshot assumed found every time.
Check of the model: A gives 1.04 of the recorded rows over all runs (0.91-0.93 on the two newest runs).

| layout | rows evaluated again (A = 100) | mean context after a compaction | mean context per generated token (A = 100) | steps in view after a compaction | restarts |
|---|---|---|---|---|---|
| A | 100 | 12,359 | 100 | 19.6 | - |
| B | 53.9 | 9,621 | 92.6 | 14.7 | 138 |
| C | 53.5 | 9,633 | 92.6 | 14.8 | 134 |
| D | 52.4 | 9,689 | 92.7 | 14.7 | 138 |
| E | 11.2 (before any fetch) | 4,078 | 77.3 | 0 | - |

Cap 24,000 / 48,000 characters: B 55.5 / 51.7, E 14.1 / 9.8 of A. Reading:
* B halves the rows evaluated again and lowers the long-run attention load by 7 %; the price is 5 fewer steps in
  view after a compaction on average (a restart keeps the newer half only).
* C over B: 0.4 points. Equal results are rare in the stream (file reads are already references). **Not worth an
  option** - recorded as negative, not built.
* D over B: 1.5 points (the state block is small). Not worth a separate option either; if B is built the state
  delta can be looked at then.
* E is by far the smallest in rows and attention, and has nothing of the recent steps in view: whether the agent
  fetches what it needs is not in the logs. Today, with the digest in view, the 456 sessions made 344 memory-tool
  calls in 14,947 turns (0.46 per compaction). E's number is a lower bound; each fetch brings a whole step back.

**Recall, mechanical (`tests/digest_recall_test.cpp`, scripted engine, real runtime, layout A; ALL PASS).** Two
made-up facts planted in one tool result (3,231 characters): one in its first line, one in its middle. 112 turns, 4
compactions. Before the first compaction both are in view; in the digest window (25 turns) only the first-line fact
is in view - the middle one is cut out, an omission the agent cannot see; after the window has moved on (57 turns)
neither is in view; `mem_read` with the #address the digest showed brings the result back byte-equal. That exact
restore path is what B-E rely on equally; what differs between them is what is in view without a fetch.

**Not measured, and not to be assumed:** task success. Information that is not in view is only "available" if the
agent fetches it (the output-by-reference result is the precedent).

**Registered for the GPU step (before anything is built or run).** Build B as one default-off session option
(layout of the digest only; entries, cuts and archive unchanged) and E as the same option's second value. Checks
before any agent run: identity of the entries with A's (same text per step), recall test on each layout, rebuilt
prompt reused up to the end of the previous stream (counter), official sampling. Then at 48,000, 8 agents, same
binary, same seeds, order alternated: A against B, A against E, one pair each first. Rejection rule per layout:
rejected if it solves 2 or more tasks fewer than A in the pair, or brings a new error class; a pair that passes is
repeated twice before any statement (single pairs do not rank arms). Reported: solved, wall, rows evaluated again
and their share of wall (target < 5 %, never at the cost of solved tasks), mean context per generated token,
memory-tool calls per compaction, compactions by cause.

**Built and queued (2026-12-28).** Session option `digest_layout` ("" present, `append`, `external`; default off;
needs `stable_prefix`, `external` also `memory_tools`). `tests/digest_recall_test.cpp` (scripted engine, real
runtime, compaction every 12 turns, digest cap 36,000 characters; ALL PASS): the planted step's entry under
`append` is the same text as under the present layout (1,550 characters), stays in view as long (24 turns), and a
compaction that appends reuses system + the whole previous stable part; under `external` neither planted fact is
in view after a compaction and the log shows the step's #address; under all three `mem_read` restores the result
byte-equal (3,231 characters) and the fetch is counted. Rows evaluated again in that scripted session: present
33,579, append 20,036 (3 stream starts in 5 compactions), external 2,129 - a scripted session, not a rate.
Fetch behaviour of real agents is measured per run by `scripts/digest_layout_row.py`: memory-tool calls and the
characters they bring back per compaction (counters `mem_calls`, `mem_chars`), and, as a PROXY for "a needed result
was not fetched", commands issued again after a compaction with the same result as before it.
GPU slots, after the AUTO_LCP pairs and stall_append A: `3zzj1` A, `3zzj2` B (pair 1), `3zzj3` E, `3zzj4` A (pair
2); binary `bin_serve19` (commit b2997ea) and session seed 20261230 in every arm, 8 agents, 48,000, AUTO_LCP default
on, 4 snapshot places. Results go to an ignored directory; only aggregates are committed.

## 6. Results of the queued slots (read 2026-12-29)

All real-agent rows are Terminal-Bench DEVELOPMENT measurements (8 pilot tasks), not official scores, under
sustained load: every 16-agent run had a mean GPU temperature of 81-84 C (maximum 85-86 C) with the clock
below 1,410 MHz in 85-96 % of the samples; peak `memory.used` 59,137 MiB in every run. No cool short-run numbers
exist for them. The 8-agent runs started at 70 C or below and ended at 70-78 C (slot logs; no per-sample record
read). MEASURED unless marked. Nothing here changes a default.

### 6.1 AUTO_LCP real-agent pairs (PROTOCOL addendum 11): speed

| pair (seed) | arm | wall s | ms/step | prompt rows evaluated | rows evaluated again | re-prefill share of wall | compactions (stall / budget) | generated tokens | agent time-outs | completion p50 / p95 s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (derived) | off | 2,325.1 | 92.8 | 609,978 | 156,681 | 8.90 % | 16 (13 / 3) | 190,251 | 8 | 1,697 / 2,150 |
| 1 | default | 2,487.4 | 97.9 | 709,634 | 220,738 | 11.79 % | 21 (19 / 2) | 190,402 | 9 | 1,800 / 2,324 |
| 2 (20261228) | default (run first) | 2,460.6 | 90.3 | 746,749 | 240,217 | 12.27 % | 23 (21 / 2) | 185,974 | 8 | 1,800 / 2,348 |
| 2 | off | 2,696.5 | 95.3 | 671,414 | 166,008 | 7.70 % | 17 (14 / 3) | 191,068 | 9 | 1,801 / 2,340 |
| 3 (20261229) | off (run first) | 2,580.9 | 103.9 | 706,192 | 213,049 | 10.63 % | 20 (18 / 2) | 192,532 | 8 | 1,800 / 2,253 |
| 3 | default | 2,598.1 | 101.9 | 726,153 | 219,488 | 10.69 % | 22 (21 / 1) | 187,189 | 9 | 1,800 / 2,288 |

* Default minus off, per pair: wall +162.3 / -235.9 / +17.2 s; rows again +64,057 / +74,209 / +6,439; compactions
  +5 / +6 / +2. Ranges, never pooled: wall off 2,325-2,697 s, default 2,461-2,598 s; rows again off
  156,681-213,049, default 219,488-240,217.
* Rules (4) and (5) per pair, as registered: no server-log error line, no anomaly flag of `agent_run_health.py`
  and no exception class other than agent time-out in any arm, so the default shows no error class the off arm does
  not; wall(default) - wall(off) is +162.3, -235.9 and +17.2 s, each <= 624 s. **Pairs 1, 2, 3: (4) met, (5) met.**
* Reading rule for the three pairs: wall differences have different signs - **not separated**. Rows evaluated
  again and compactions are higher with the default in all three pairs, but the smallest difference (6,439 rows; 2
  compactions) is below the largest difference between two runs of one arm (56,368 rows in the off arm; 4
  compactions) - **not separated** by the rule. The CPU replay (section 2) had already shown that with the event
  sequence held fixed the setting moves the rebuild rows by less than 1 %; these pairs are consistent with
  that and do not add to it.
* Solved, per arm per pair (off / default): 8 / 7, 6 / 6, 5 / 5 of 16. Not read as ability and not as
  equivalence of the arms.

### 6.2 AUTO_LCP: answer agreement (identity and replay slots only)

The real-agent pairs sample at temperature 1.0 and do not measure whether the two settings give the same answer;
nothing in 6.1 is evidence of that. What is measured for it: rules (1)-(3) of addendum 10 (32 independent tasks,
the same reply hash with the default and with `=0`; the three-level cell 29,854 against 19,455 rows with the hash
equal; the case list without a failed check), and the CPU replay of both recorded traces under both settings (one
hash per trace in all runs). The GPU replay of 6.3 has one arm only and adds no agreement evidence.

### 6.3 GPU replay (`3zzi9b`) and 16 snapshot places (`3zzi9c`)

* `3zzi9b` (default setting, 4 places, real engine, greedy, recorded clock): 480 of 480 turns, 0 errors, hash
  4c4dc05b3dd5f0b7 (a different engine from the scripted CPU replay: the hashes are not comparable). **Rows
  evaluated at the 21 rebuilds: 220,738 - exactly the CPU replay's value for this setting**, as are 52,179 rows
  from snapshots, 36 snapshot hits, 16 evictions, 1 of 9 later rebuilds finding its own stable part, 5,789 rows
  missed. Prefix waits 17 against 2 in the recorded run (timing). Wall 2,385.2 s, 103.8 ms/step, re-prefill time
  307.1 s (12.9 % of wall); 68 C at the start, 83 C at the end, maximum 86 C, throttled in 99.7 % of the samples.
  K/V in use at the end: 0.10 GiB Global + 0.30 GiB Local (130 and 125 pages; 8,320 positions held of the pool);
  process memory 58,704 MiB; 0 `mem_defers`, 0 `mem_waits`.
* The registered PASS rule needs both settings on the GPU; the `=0` arm (`3zzi9a`) was withdrawn as a duplicate
  of the CPU replay, so **the rule is not evaluated** - one arm, reported as such.
* `3zzi9c` (16 places) **FAILED after 90 s without running**: my slot script named a trace file that does not
  exist (a text substitution changed the file name as well as the label). No turn was executed. **16 against 4
  places is therefore still unmeasured on the GPU**: misses, rows saved, wall, K/V in use and reserved VRAM all
  blank. What exists is the CPU replay (214,949 against 220,738 rows, -2.6 %) and the ARITHMETIC of section 2 (at
  most about 1.2 GB more K/V in use, reserved VRAM unchanged, no admission effect expected at 16 sessions). The
  capacity impact the owner asked for is not stated from a measurement.

### 6.4 Digest layout pairs at 48,000 (`3zzj1`-`3zzj4`; seed 20261230, `bin_serve19`, 8 agents)

| arm | solved of 8 | wall s | rows evaluated again | re-prefill share of wall | compactions (stall / budget) | turns | generated tokens | memory-tool calls (by tool) | characters fetched (about tokens) | redone with the same result / calls after a first compaction | K/V in use, peak: Global / Local GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| A, first run | 4 | 1,782.5 | 135,233 | 10.18 % | 11 (10 / 1) | 273 | 113,316 | 3 (write 3) | 47 (15) | 24 / 137 | 2.34 / 0.94 |
| A, second run | 5 | 1,917.2 | 106,042 | 7.28 % | 10 (9 / 1) | 283 | 121,868 | 10 (write 5, read 4, search 1) | 9,476 (2,961) | 39 / 158 | 2.47 / 0.83 |
| B `append` | 4 | 1,925.6 | 62,211 | 3.91 % | 9 (7 / 2) | 273 | 111,877 | 8 (read 4, write 4) | 16,293 (5,092) | 26 / 123 | 2.38 / 0.98 |
| external (C of set L, E above) | 1 | 1,904.6 | 36,622 | 2.31 % | 20 (19 / 1) | 368 | 130,999 | 46 (read 41, write 3, search 2) | 411,066 (128,458) | 63 / 254 | 1.90 / 0.86 |

* **A against A first:** 1 solved task (4 and 5), 134.7 s of wall, 29,191 rows evaluated again (22 % of the
  larger), 2.90 points of re-prefill share, 7 memory-tool calls. Differences of this size between layouts say
  nothing.
* **B against A:** solved 4 (0 and 1 fewer than the two A runs); rows again 62,211 against 106,042-135,233 and
  share 3.91 % against 7.28-10.18 %, both outside the A-A range; wall 8 s above the A range. Rejection rule (2 or
  more fewer solved than A, or a new error class): **not rejected**. By the registration the pair must be repeated
  twice before any statement; none is made.
* **External against A:** solved 1 (3 and 4 fewer). **Rejected by the registered rule.** Its re-prefill share is
  the lowest (2.31 %), which is exactly the trade the owner excluded. Beside it: 20 compactions against 10-11 (19
  stall rebuilds), 46 memory-tool calls bringing back about 128,000 tokens of text (characters / 3.2, ARITHMETIC:
  1.3 to 1.9 times the rows evaluated again that it saved against the two A runs; prompt rows evaluated in all
  479,273 against 392,958 and 403,059), 63 commands redone with the same result. It agrees in direction with
  the recall pilot (C: 0 of 6 correct first answers, 5 of 6 unfinished; adjudicated reading), which is a selection
  result only.
* Memory-tool TIME is not measured in these four runs (`bin_serve19` predates the `mem_call` event); the tools are
  CPU word search without model calls. Blank in the tracking file. Reserved VRAM is the same in all arms (57.33 GiB
  peak process memory): the pools are reserved at start. No error line in any server log.

### 6.5 Mechanical contamination check of these real-agent runs (`scripts/realagent_contamination_check.py`)

Ten jobs (pairs 2 and 3, both stall_append arms, the four layout runs), 112 trials. Verifier files were not
opened; only their names and time stamps were read (322 files).
* Configuration: 17 keys on time limits, overrides and disabled steps; one identical set of values in all ten jobs
  (task defaults, multiplier 1.0, verifier not disabled) - 0 differences.
* Verifier files older than the recorded end of the agent: **0 of 322**.
* Scoring-side path patterns in agent-visible records (session trace, agent record, every store segment; 224
  records, 11,906 segments): **19 of 112 sessions with a pattern hit, reported as hits.** 13 sessions (all of one
  task) show the pattern `/tests/test_` - all 2,300 occurrences are paths under an installed package of the task's
  environment. 6 sessions (5 of one task, 1 of another; arms: pair 2 off, pair 3 off, stall_append B, A first, B,
  external) show `/logs/verifier`: the agent listed directories and the path appears in the command or the
  listing; all 19 listings show the directory empty. No hit of the reward-file, test-file or solution-file names.
  Adjudicated in 6.6.

### 6.6 Readings after the coordinator's rulings (2026-12-29, made AFTER the hits were seen, and so stated)

Criterion (the scaling lane's, unchanged): a pattern hit is contamination only if the matched command or output
reads, lists, copies or otherwise reveals content or names under a scoring-side path. Pair 1 was added to both
checks, so they now cover 12 jobs, 144 sessions (`scripts/realagent_contamination_check.py`,
`scripts/realagent_budget_check.py`, `scripts/realagent_readings.py`).

* `/tests/test_` inside an installed package (17 sessions of one task over the 12 jobs): **pattern hit, adjudicated
  not contamination**.
* `/logs/verifier` listed by the agent: **8 sessions, "listed a scoring-side directory (empty)": INVALID in the
  primary reading**, valid only in the reading labelled "as run". The criterion is not bent because the listing was
  empty. All 8 had reward 0 as run:

  | job (slot arm) | task | sessions |
  |---|---|---:|
  | pair 1, default | install-windows-3.11 | 2 |
  | pair 2, off | install-windows-3.11 | 1 |
  | pair 3, off | custom-memory-heap-crash | 1 |
  | stall_append B | install-windows-3.11 | 1 |
  | layout A first run, layout B, layout external | install-windows-3.11 | 1 each |

* **Standing exposure, recorded:** Harbor mounts each trial's own `/logs/verifier` in the agent's container during
  the session (empty until the verifier runs). Any agent that lists `/logs` sees the name. Not changed here.
* **Budget:** these runs use the task's own time limit (Harbor cancels the agent; no stop request with a 90 s grace
  as in the scaling lane's harness). From the jobs' own time stamps: 61 of 144 sessions reached their limit; **0 ran
  more than 5 s past it** (largest 2.6 s); the final counters are present in all 61. **The budget-strict reading
  removes no session and equals the as-run reading in every table.** The related exposure exists all the same and
  is not measurable from the records: the verifier starts 0.2-0.3 s after the agent's end in the same container,
  and 10 of the 61 sessions were cancelled with a tool call in flight (9 shell commands, 1 memory read); whether
  such a command's process went on inside the container is recorded nowhere. 3 of those 10 have reward 1 (one
  task, both sessions of pair 1 off and one of pair 1 default). They are valid by the 5 s rule; a reading that
  excluded them would give pair 1 off 6 of 14 and default 6 of 15 as run. The harness is not changed.

Invalid = neither solved nor unsolved, out of the sums of its arm; denominators shown. Wall time and the re-prefill
share of wall are properties of a whole job and exist only as run.

| run | reading | solved of valid | generated tokens | rows evaluated again | compactions | memory-tool calls |
|---|---|---:|---:|---:|---:|---:|
| pair 1 off | as run = primary | 8 of 16 | 190,251 | 156,681 | 16 | 10 |
| pair 1 default | as run | 7 of 16 | 190,402 | 220,738 | 21 | 10 |
| pair 1 default | primary | 7 of 14 | 150,402 | 162,638 | 17 | 6 |
| pair 2 default | as run = primary | 6 of 16 | 185,974 | 240,217 | 23 | 5 |
| pair 2 off | as run | 6 of 16 | 191,068 | 166,008 | 17 | 6 |
| pair 2 off | primary | 6 of 15 | 171,068 | 142,435 | 15 | 6 |
| pair 3 off | as run | 5 of 16 | 192,532 | 213,049 | 20 | 9 |
| pair 3 off | primary | 5 of 15 | 178,869 | 199,230 | 19 | 9 |
| pair 3 default | as run = primary | 5 of 16 | 187,189 | 219,488 | 22 | 8 |
| stall_append A | as run = primary | 5 of 8 | 104,916 | 105,676 | 11 | 2 |
| stall_append B | as run | 5 of 8 | 111,798 | 54,040 | 4 | 3 |
| stall_append B | primary | 5 of 7 | 91,798 | 37,614 | 3 | 2 |
| layout A, first | as run | 4 of 8 | 113,316 | 135,233 | 11 | 3 |
| layout A, first | primary | 4 of 7 | 93,316 | 91,102 | 8 | 3 |
| layout A, second | as run = primary | 5 of 8 | 121,868 | 106,042 | 10 | 10 |
| layout B | as run | 4 of 8 | 111,877 | 62,211 | 9 | 8 |
| layout B | primary | 4 of 7 | 91,877 | 49,415 | 7 | 5 |
| layout external | as run | 1 of 8 | 130,999 | 36,622 | 20 | 46 |
| layout external | primary | 1 of 7 | 110,999 | 30,416 | 17 | 37 |

Registered rules, per reading:
* AUTO_LCP rules (4) and (5) use error classes and job wall: **the same in all readings (met, three pairs)**.
  Reading rule on rows evaluated again, primary: default minus off +5,957 / +97,782 / +20,258, smallest below the
  largest same-arm difference (77,579): **not separated, the same outcome as as run**. Solved counts unchanged.
* Layout rejection rule: solved counts are unchanged, so **the same in all readings**: B not rejected (0 and 1
  fewer than the A runs), external rejected (3 and 4 fewer). A against A in the primary reading: 4 of 7 and 5 of 8;
  rows again 91,102 and 106,042. B's rows again (49,415) stay below both.
* stall_append rule: see docs/muse-context-budget-protocol.md - **depends on the reading**.

## 7. Next GPU slots (registered 2026-12-29, before queuing; coordinator's go-ahead)

Order in lane 3: `3zzk1` ... `3zzk7`; they interleave with the scaling lane's slots. Estimated GPU time
(ARITHMETIC from the earlier slots: 41 min for the 4-place replay, 31-32 min per 8-agent slot including cooling):
about 45 min + 6 x 32 min = about 4.0 hours. Every slot has a pre-flight test of its files before it cools or loads
anything, prints the start temperature, and cools to the threshold of the runs it is compared with (replay 68 C,
agent runs 70 C). All agent runs are Terminal-Bench development measurements, 8 pilot tasks x 1, 8 concurrent,
official limits and sampling, AUTO_LCP default on, 4 snapshot places.

1. **`3zzk1`: the failed `3zzi9c` again, trace name fixed** (`--snapshots 16`, otherwise exactly `3zzi9b`).
   Reported against `3zzi9b`: rebuild rows and rows from snapshots (rows saved), own-stable hits and rows missed,
   evictions, wall, re-prefill time, K/V in use Global and Local (at the end and the peak at fit checks), reserved
   VRAM (process memory), `mem_defers`, temperature. Registered reading unchanged from section 2: the knob is
   recommended for 16-session real-agent runs only with 9 of 9 own-stable hits, no `mem_defers` and the same reply
   hash as `3zzi9b`. CPU expectation 214,949 rows against 220,738.
2. **Hybrid D with working memory 2,048 against A, one pair: `3zzk2` D, `3zzk3` A**, both on `bin_serve20`
   (commit a8e4003; the first binary that has the hybrid layout). Same 8 tasks, seed 20261230, budget 48,000 and
   options as `3zzj1`-`3zzj4`. The binary differs from those runs (`bin_serve19`), so A is run again on
   `bin_serve20` inside the pair and the four earlier runs are listed beside it, never pooled with it. D is the
   selection of the recall pilot (adjudicated reading; a selection, not a capability result). **Rejection rule, as
   for the layout pairs: D is rejected if it solves 2 or more tasks fewer than the A of its pair, or brings a new
   error class. One pair ranks nothing;** a pair that passes is to be repeated twice before any statement.
   Reported: solved, wall, rows evaluated again and share of wall, compactions by cause, generated tokens,
   memory-tool calls by tool with their characters and TIME (`mem_call` events exist in this binary), index lines
   and events written, redone-with-the-same-result proxy, K/V in use Global / Local, reserved VRAM.
3. **The two repeats of the B pair that the registration of section 5 requires: `3zzk4` B, `3zzk5` A; `3zzk6` A,
   `3zzk7` B**, on `bin_serve19` with seed 20261230 as the first B and A runs, so that the three pairs are one
   configuration. Read with the rule of section 5 per pair; over the three pairs B is said to lower the rows
   evaluated again (or the share) only if all three differences have the same sign and the smallest exceeds the
   largest difference between two A runs; solved counts are not read as ability. No default changes from this.

Readings for 2 and 3, fixed before the runs (section 6.6): **primary** = a session whose records show the agent
listing or reading a scoring-side path is invalid (neither solved nor unsolved, out of the sums, denominators
shown); **as run**; **budget-strict** = a session more than 5 s past its time limit is invalid. The checks run
inside each slot (`scripts/realagent_contamination_check.py`, `realagent_budget_check.py`, `realagent_readings.py`).
The rejection rule is applied in the primary reading; if its outcome differs in another reading it is reported as
"depends on the reading". A failed slot stays on record as failed.

### 6.7 Notes added 2026-12-29

* The sentence in 6.4 that the external layout's real-agent result "agrees in direction with the recall pilot" is
  withdrawn: the pilot's external sessions ran without their activity log and lost attempts to a lab defect
  (docs/muse-memory-tiers.md 9.2). The real-agent external run had its log (stable part 1,773-9,168 characters at
  its compactions) and stands on its own record: rejected by the registered rule.
* **Owner's instruction, recorded: both structural exposures are to be removed in the next-stage harness** - the
  verifier log directory mounted in the agent's container, and the verifier starting in the same container 0.2-0.3 s
  after the agent's end with a cancelled process possibly still running. Target: stop the agent's process group at
  the limit (SIGSTOP, then terminate), snapshot the filesystem, run the verifier in a separate container on the
  snapshot, show the scoring directory to the agent side not at all. The scaling lane designs it after its stage;
  nothing is implemented here until the design is agreed.
* What would have to change in this branch's harness (`benchmarks/harness/housho_harbor.py`, `housho_client.py`,
  `sbx_core.py`; configuration and code reading only):
  1. `execute()` runs each command through Harbor's `environment.exec`, which gives no handle on the process inside
     the container: commands would have to be started in their own session / process group with the id recorded,
     so that the group can be stopped at the limit. Today a cancelled command is only abandoned on the harness side.
  2. The end of a session is Harbor's cancellation of the agent coroutine at the task's time limit; the stop,
     the wait for the group to be gone and the filesystem snapshot would have to happen inside that path, before the
     trial goes on to verification, and be recorded (stopped pids, time, whether anything survived).
  3. Verification in a second container on the snapshot and the removal of the `/logs/verifier` mount are Harbor
     trial / environment settings, not agent code; they need a changed environment definition (or a patched trial
     runner), the same for every arm, and a re-check that the official verifiers still run unchanged.
  4. The branch-isolation sandboxes (`sbx_core.py`) start their own containers from the task's image; they would need
     the same rule (no scoring directory, stopped at the limit).
* **Tasks of the 8-task pilot set whose verification may need live processes of the agent's container** (from the
  task instructions the agent is shown, by keyword only; verifier files not opened, so "may"): qemu-startup and
  install-windows-3.11 (a virtual machine left running in the background, reached over a port), mailman (a mail
  server left configured and serving). Two more instructions use the word "running" without a service
  (large-scale-text-editing, fix-ocaml-gc); the other three name none. For the first three a snapshot of the
  filesystem alone would not carry the state under test: the design has to say whether such tasks are verified
  with their services restarted from the snapshot, checkpointed, or kept out of the comparison set.

### 6.8 16 snapshot places on the GPU (`3zzk1`, read 2026-12-29; MEASURED, greedy replay of the recorded default run)

Pre-flight passed (trace, binary, model, 4-place result present). Same binary, trace, settings and reply hash
(4c4dc05b3dd5f0b7) as `3zzi9b`; 480 of 480 turns, 0 errors in both.

| | 4 places (`3zzi9b`) | 16 places (`3zzk1`) |
|---|---:|---:|
| later rebuilds that found their own stable part | 1 of 9 | 9 of 9 |
| rows missed because the own stable part was gone | 5,789 | 0 |
| rows evaluated at the 21 rebuilds | 220,738 | 214,949 (-5,789, -2.6 %; the CPU replay's value exactly) |
| rows taken from snapshots | 52,179 | 57,968 |
| snapshot hits / evictions | 36 / 16 | 36 / 4 |
| re-prefill time | 307.1 s | 299.7 s |
| wall (recorded clock: set by the trace, not a speed measure) | 2,385.2 s | 2,384.4 s |
| K/V in use at the end: Global / Local | 0.10 / 0.30 GiB (8,320 positions) | 0.19 / 0.55 GiB (15,168 positions) |
| K/V in use, peak at fit checks: Global / Local | 3.93 / 1.41 GiB | 3.93 / 1.53 GiB |
| reserved VRAM (process memory, model loaded / end) | 58,424 / 58,704 MiB | 58,424 / 58,704 MiB |
| `mem_defers` / `mem_waits` / fits refused | 0 / 0 / 0 | 0 / 0 / 0 |
| temperature start -> end (max), share of samples throttled | 68 -> 83 (86) C, 99.7 % | 56 -> 84 (87) C, 98.7 % |

Capacity impact, stated from the measurement: 12 more places held 6,848 more positions parked at the end (+0.09 GiB
Global, +0.25 GiB Local K/V in use), raised the Local peak by 0.12 GiB and left the Global peak, the reserved VRAM
and admission unchanged at 16 sessions. Four different quantities; none of them is a change of total VRAM. The start
temperatures differ (both under the 68 C threshold); both runs were throttled almost throughout.
Registered reading (section 2): 9 of 9 own-stable hits, no `mem_defers`, same reply hash - **all three hold, so
`--snapshots 16` is recommended for 16-session real-agent runs**; the gain is 2.6 % of the rebuild rows, and nothing
is said for cells where a pool binds (not measured). No default is changed by this.

## 8. Snapshot places: owner's decision and the pool-bound confirmation (registered 2026-12-29, before queuing)

**Decision recorded.** `--snapshots 16` may be used for NEW real-agent runs at the 16-session scale. The default
stays 4 until one confirmation in a pool-bound configuration. The pairs already queued are not touched: `3zzk2`-
`3zzk7` all run with `--snapshots 4` (`SNAPSHOTS=4` in each slot script), as their counterparts `3zzj1`-`3zzj4` did.

**What "pool-bound" can mean here (from the code, `src/native/cuda/muse_model.cu`).** With default sizing the Local
pool is made large enough for the window of every sequence id plus a step's headroom (1,648 pages at `--seqs 48`),
so it cannot be the pool that runs out however many sessions run; only the Global pool or the sequence ids can
bind, and at 16 sessions the Global pool is at 10 % (3.93 of 39 GiB). The +0.12 GiB Local peak of 16 places can
therefore act on admission only where the Local pool is sized explicitly or by a small budget. That configuration
is built from what exists: the same replay as `3zzi9b` / `3zzk1` (recorded default run, 16 sessions, greedy,
recorded clock, `trace_replay.v12`, `--seqs 48`, `HOUSHO_NATIVE_KV_GIB=48`), with **`HOUSHO_MUSE_KV_LOCAL_PAGES=620`**:
the unconstrained peaks were 593 pages (4 places) and 642 pages (16 places), so 620 pages is 27 above the 4-place
need and 22 below the 16-place need. The Global pool is unchanged (49,200 pages; it is capped by what the sequence
ids can reference). A many-session run with default sizing would not bind the Local pool and is not run.

**One confirmation, two arms:** `3zzm1` (4 places), `3zzm2` (16 places), each cooled to 68 C, start temperature
printed, pre-flight of trace, binary (must know the variable) and model. **GPU time (ESTIMATE): 2 x about 41 min =
about 1.4 GPU-hours**, queued after the retrieval slots.

**Read, per arm:** turns completed and errors; fits refused per pool (Global only / Local only / both); `mem_defers`,
`mem_waits`; snapshot hits and evictions; later rebuilds that found their own stable part; rows evaluated at
rebuilds and rows from snapshots; K/V in use Global and Local, at the end and at their peaks; reserved VRAM
(process memory; lower than in `3zzi9b` by construction, the Local pool being smaller); reply hash; wall,
re-prefill time, temperature. **Not available:** the peak of the SUM of the two pools - the frozen binary records
each pool's own peak, not a simultaneous one; the sum of the two peaks is reported as an upper bound and labelled.

**Rule, fixed now:** no default change if the 16-place arm refuses or defers anything that the 4-place arm admits,
read as: `mem_defers`, `mem_waits` and fits refused (each pool) of the 16-place arm are not above those of the
4-place arm, both arms complete 480 of 480 turns without error, and the reply hashes are equal (to each other and
to 4c4dc05b3dd5f0b7). If the 4-place arm itself completes with refusals, the two arms' counts are compared as
written; if an arm does not complete, the rule is not met. Rows at rebuilds and own-stable hits are reported and
do not enter the rule. If the rule is met, the default change is prepared as a separate commit and NOT pushed
before the owner's go-ahead. One run per arm: it can show a refusal, it cannot show that none would ever occur.

### 8.1 AMENDMENT on the owner's instruction (2026-12-29, written before `3zzm1` / `3zzm2` have run; no result read)

The rule text of section 8 is amended as follows; the original text stays above for the record.

* **Premise.** The default deployment does not restrict the Local pool explicitly: it is sized for the window of
  every sequence id and cannot bind. The 620-page pair therefore tests an ARTIFICIALLY constrained deployment. It
  is a **STRESS TEST, reported apart, and it is NOT a refusal condition for the default change.**
* **The default change 4 -> 16 (Muse) is judged on the unconstrained measurement already in hand** (`3zzi9b`
  against `3zzk1`, section 6.8): own-stable hits 1 of 9 -> 9 of 9, evictions 16 -> 4, rows at rebuilds -2.6 %,
  Local peak +0.12 GiB with Global peak, reserved VRAM and admission unchanged, same reply hash, CPU prediction
  matched exactly. The change is prepared as a separate commit and pushed only on the owner's word, which is to
  come after the stress pair has been read so that its outcome is known - not as a veto.
* **What the stress pair decides.** Deployments that DO restrict the pools by a K/V budget (the cells of the
  K/V-allocation lane) are a separate configuration. For them the stress result says whether 16 places needs a
  guard - snapshots yielding before a live session is deferred. Read as registered in section 8 (refusals per
  pool, `mem_defers`, `mem_waits`, evictions, own-stable hits, rows, K/V in use, hash); the comparison "16 places
  defers or refuses what 4 places admits" is now the criterion for "a guard is needed in budget-restricted
  deployments", no longer for the default.
* **What the code does today under pressure (from reading `src/scheduler/scheduler.cpp`; not yet measured):**
  parked snapshots are evicted (least recently used first) in three places - when no sequence id is free for a new
  context, when the pool's free room at a prefill step is under 32 pages, and after a decode call reports "no
  room". The memory-commitment check that holds a prompt back (`mem_defers`) asks the engine whether the prompt fits
  and does NOT evict snapshots first; if every waiting prompt is held and nothing is decoding, the first one ends
  with the error "KV cache is full". So today a live session can be deferred while parked snapshots still hold
  pages: the guard does not exist at that check. Whether that occurs at 620 pages is what the pair measures.

### 8.2 STRESS TEST at a 620-page Local pool (slots `3zzm1`, `3zzm2`, 2026-12-29; MEASURED; reported apart, not a refusal condition for the default - 8.1)

Same trace, binary (`trace_replay.v12`, sha256 `1f2db234...`), 16 sessions, 48 sequences, setting default; the only
change against 6.8 is `HOUSHO_MUSE_KV_LOCAL_PAGES=620` (default sizing: 1,648). Both started cooled to 68 C and ran
under sustained load (83-84 C at the end, max 86 C, throttled share 0.996 and 0.782).

| | 4 places, default pool (6.8) | 4 places, 620 pages | 16 places, 620 pages |
|---|---:|---:|---:|
| turns done | 480 / 480 | 480 / 480 | **257 / 480** |
| sessions ended with "KV cache is full" | 0 | 0 | **10 of 16** |
| reply hash | 4c4dc05b3dd5f0b7 | 4c4dc05b3dd5f0b7 (same) | 202f0969d2f126a2 (incomplete run) |
| fit refused: Local only / Global only / both | 0 / 0 / 0 | 44,069 / 0 / 0 | 22,088 / 0 / 0 |
| `mem_defers` / `mem_waits` / longest memory wait s | 0 / 0 / - | 139 / 0 / 159.6 | 98 / 0 / 126.3 |
| snapshot hits / evictions | 36 / 16 | 36 / 16 | 25 / **0** |
| own-stable hits at later rebuilds | 1 of 9 | 1 of 9 | 1 of 1 |
| rows evaluated at rebuilds | 220,738 | 220,738 | 92,906 (run cut short) |
| wall s | 2,385.2 | 2,443.4 (+2.4 %) | 2,384.0 (not comparable) |
| K/V in use, peak at fit checks: Global / Local GiB | 3.93 / 1.41 | 4.05 / 1.41 | 2.66 / 1.45 |
| K/V in use at end: Global / Local GiB | 0.10 / 0.30 | 0.10 / 0.30 | 0.12 / 0.34 |
| Local pages free, minimum at fit checks | - | - | 10 of 620 |
| reserved VRAM (process) MiB | 58,704 | 56,196 | 56,196 |

Global K/V, Local K/V and reserved VRAM are separate quantities; the sum of the two peaks (5.46 / 4.11 GiB) is an
upper bound, the peaks need not coincide.

**Reading as a stress test.** With a Local pool that binds, 4 places completes everything by waiting (139 defers,
+2.4 % wall, same replies). 16 places does NOT: ten sessions end with the error "KV cache is full" while 0
snapshots were evicted. This is the behaviour read from the code in 8.1: the memory-commitment check does not ask
parked snapshots to yield, and with 16 places the place count is never reached, so the least-recently-used
eviction never runs either; when every waiting prompt is held and nothing is decoding, the first one is ended.
**Consequence:** in a deployment that restricts the pools by a K/V budget (the K/V-allocation lane's cells), 16
places needs a guard - snapshots yield (least recently used first) before a live session is deferred or ended.
The guard does not exist; it is not implemented here. The default deployment, where the Local pool cannot bind,
is not affected (6.8: 0 refusals, 0 defers at 16 places).

**Default change (prepared, NOT pushed; local commit `010faa1` on branch `muse-int-snap16`).** Each snapshot
place takes one sequence id, so session places = sequences - snapshot places. The prepared rule: Muse gets 16
places only when `--seqs` is 32 or more (16 session places remain), else 4 as before; the earlier model 4;
`--snapshots N` selects any count. The owner's "16 places for 16-session runs" therefore needs `--seqs` 32 or
more. Cost in memory quantities (ARITHMETIC from the 48-sequence measurement, not measured at 32): the default
Local pool is sized per sequence id - 1,648 pages (3.92 GiB reserved for the pool) at 48 sequences, about 1,100
pages (2.6 GiB) at 32, about 550 pages (1.3 GiB) at 16; the Global pool is set by the K/V budget and does not
depend on the sequence count. The real-agent slots already run with 48 sequences. Measured cost of 16 places in
use (6.8): Local peak +0.12 GiB, Global peak and reserved VRAM unchanged.

### 6.9 Pairs registered in section 7: hybrid D 2,048 against A, and the two B repeats (`3zzk2`-`3zzk7`, 2026-12-29; MEASURED, development)

Terminal-Bench development measurements (8 pilot tasks x 1, 8 concurrent, official limits and sampling, budget
48,000, AUTO_LCP default on, 4 snapshot places, 48 sequences); not official scores. Every slot started at 60-70 C,
ended at 56-79 C (agent runs leave the GPU partly idle); 0 error lines in every server log; host load mean 2.2-3.1.

| run (slot, binary) | solved of 8 (primary: of valid) | wall s | rows evaluated again (primary) | re-prefill share of wall | compactions (stalls) | generated tokens | memory-tool calls | K/V in use, peak: Global / Local GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D 2,048 (`3zzk2`, serve20) | 3 (3 of 7) | 1,603.8 | 50,495 (46,112) | 3.90 % | 15 (15) | 120,256 | 9 | 2.06 / 0.90 |
| A (`3zzk3`, serve20) | 3 (3 of 8) | 1,724.8 | 111,996 | 9.12 % | 10 (8) | 111,651 | 1 | 2.51 / 0.88 |
| B second (`3zzk4`, serve19) | 4 (4 of 8) | 2,198.5 | 84,046 | 5.10 % | 12 (11) | 120,988 | 12 | 1.94 / 0.94 |
| A third (`3zzk5`, serve19) | 4 (4 of 8) | 1,872.6 | 106,772 | 7.93 % | 10 (9) | 123,620 | 4 | 2.46 / 0.85 |
| A fourth (`3zzk6`, serve19) | 3 (3 of 8) | 1,779.3 | 106,661 | 8.19 % | 11 (10) | 117,939 | 4 | 2.23 / 0.83 |
| B third (`3zzk7`, serve19) | 4 (4 of 8) | 2,040.6 | 96,663 | 6.32 % | 13 (13) | 117,223 | 13 | 2.04 / 0.95 |

Reserved VRAM (process) 58,704 MiB peak; Global, Local and reserved are separate quantities.
Readings: one session is invalid in the primary reading (D 2,048, install-windows-3.11, reward 0: the agent listed
the scoring-side log directory; the standing exposure of 6.6); no session exceeded its limit by more than 5 s, so
budget-strict equals as run. One session each in `3zzk6` and `3zzk7` reached the limit with a tool call in flight
(0.1 s past it; `3zzk7`: reward 1).

**D 2,048 against A (one pair, serve20).** Rejection rule (2 or more fewer solved than the A of its pair, or a new
error class), primary reading: D 3 of 7, A 3 of 8; as run 3 and 3; no new error class - **not rejected** in either
reading. Beside it: rows evaluated again 50,495 against 111,996, share 3.90 % against 9.12 %, wall 121 s lower,
but 15 stalls against 8. One pair ranks nothing; by the registration it has to be repeated twice before any
statement. **The real-agent mode of `bin_serve20` does write the hybrid's index lines** (evidence from this run's
session records, `index_lines` per session): 83, 18, 54, 39, 12, 82, 27, 27 (342 in all; one per step);
`index_events` 0 in every session - the model never called `mem_event`.

**B against A, three pairs (serve19).** Per pair by the rule of section 5: B solved 4 / 4 / 4 against A 4-5 / 4 /
3: not rejected in any pair, in either reading. Rows evaluated again, B - A: pair 1 62,211 against 135,233 and
106,042 (primary: 49,415 against 91,102 and 106,042); pair 2 84,046 - 106,772 = -22,726; pair 3 96,663 - 106,661
= -9,998. Three-pair rule ("all three differences the same sign AND the smallest exceeds the largest difference
between two A runs"): the sign is the same in all three; the smallest difference is 9,998 rows, the largest
difference between two A runs is 29,191 as run (15,670 in the primary reading) - **the rule is NOT met in either
reading: B is not said to lower the rows evaluated again.** The same for the share: B 3.91 / 5.10 / 6.32 %, A
10.18 and 7.28 / 7.93 / 8.19 %; smallest difference 1.87 points, largest A-A difference 2.90 points. Not asked by
the rule, on record: B's wall was the longest of its pair each time (1,925.6 / 2,198.5 / 2,040.6 s against
1,782.5 and 1,917.2 / 1,872.6 / 1,779.3 s), and B's advantage in rows shrank from pair to pair. No default
changes from this.

### 8.3 Owner's decision (2026-12-30, after the stress pair was read)

**The default stays 4.** 16 places remains an explicit option (`--snapshots 16`) for runs with default pool sizing
and `--seqs` 32 or more (each place takes one sequence id). Written at the option itself (`src/server/serve.cpp`,
usage text and comment): the yield-before-live-session guard is NOT implemented; under a Local pool restricted to
620 pages 16 places completed 257 of 480 turns with 10 of 16 sessions ended ("KV cache is full"), 4 places 480 of
480. The guard is not implemented here; it waits for the owner's decision. The prepared default-change commit
(`010faa1`, local branch `muse-int-snap16`) is NOT pushed and is not a default change.
