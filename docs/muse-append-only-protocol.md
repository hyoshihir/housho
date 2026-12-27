# Muse Glimmer: append-only context, step A and B (registered 2026-12-25 07:50, before any run of it)

Development comparison on the 8 tuning tasks, not an official score. Official task definitions, limits and
verifiers unchanged; hidden tests are never shown to the agent and no verifier output is read for this work beyond
the reward. Target of the programme: repeated prefill at or below 10 % of wall time in real agent load, never
bought with the solved count.

This is a NEW comparison. The 8-agent comparison at 48,000 (`docs/muse-stall-append-protocol.md`) ended "not taken
forward" under its own rule and is not pooled with this one or reinterpreted. The comparison "at the chosen budget"
registered in `docs/muse-context-budget-protocol.md` stays as written and is separate (8 agents).

## Why again (measured, `docs/muse-duplication-census.md`)

With 16 agents at 48,000 (`muse_p16_b48k_pfx`) 28.3 % of the prompt rows were evaluated again (10.8 % of wall) and
91 % of those rows followed a stall (19 stall rebuilds, 1 budget rebuild). Stall rebuilds came far below the budget
(context 12K-36K in `muse_stall_A2`). The stall rebuild is the largest remaining duplicate.

## The append-only configuration

Everything already evaluated stays evaluated until the budget is reached:
`context_budget` = `context_budget_max` = 48,000, `compact_target` 0.25, `stable_prefix` true, and
`"stall_append": true` (the stall notice is appended after the tool results; no rebuild on a stall).
Server: `housho-serve` build v13 of `muse-int` (sha256 per run), ring on, `HOUSHO_PREFIX_WAIT=1`,
`HOUSHO_DUP_CENSUS=1` (counters only), pool 48 GiB, 48 places x 65,536, 4 snapshots, `--prefill-chunk 1024`,
official sampling (1.0 / 0.95 / 64), default reasoning strength, mode D, `token_budget` 20,000.

## Step A: stall rebuild (A) against appended notice (B), 16 concurrent, 8 tasks x 2 attempts

* A = the configuration above WITHOUT `stall_append`. `muse_p16_b48k_pfx` (run before this registration, build v9,
  otherwise the same options) is reported beside the new runs but does not enter the rule.
* B = the configuration above.
* Order B1, A1, B2, A2 (four runs of about 45 minutes; each starts at or below 70 C and is hot within minutes).
  If GPU time allows only one pair, the rule below is applied to that pair and the result is called provisional.

Reported per run: rows evaluated again (share of prompt rows, share of wall), by cause; solved of 16 by task;
solved per GPU-hour; generated tokens/s over wall; stalls, stalls directly followed by another stall, appended
notices; time-outs (AgentTimeoutError share); largest context; KV in use per pool; census counters; host load;
temperature and clock.

**Rule.** `stall_append` becomes part of the append-only configuration only if ALL hold:
1. in every pair, B's repeated-prefill share of wall time is at or below 10 % and below A's;
2. solved, summed over the B runs, is not below solved summed over the A runs (same number of runs each);
3. solved per GPU-hour and generated tokens/s over wall, each averaged over the B runs, are not below the A average;
4. stalls per session in B are at most 1.5 times A's, and the share of stalls directly followed by another stall
   is at most twice A's;
5. no run shows harness errors other than time-outs, server errors or "KV cache is full"; B's time-out share is
   not above A's by more than 2 trials of 16 (averaged).
If 1 holds and 2-5 are mixed, the result is "repeated prefill removed, not adopted": no default changes.
A result in favour changes no default by itself; it sets the configuration for steps B-D.

## Step B: stable part first, volatile part late (audit before any run; a run only if the audit finds tokens to win)

Audit items, from the code and the compaction events of existing runs: order of the rebuilt prompt
(system prompt + tools | header, request, activity log | requests, notes, pins, files, notice, working memory, file
pages, recent activity), where the declared prefix ends (`cache_prefix`), how often a rebuild reused more than the
system prompt, why not when not (snapshot evicted with 4 snapshots; token boundary), and the tokens a full hit rate
would save. A change is made only behind a switch, and only if the audit shows at least 2 % of prompt rows to win;
otherwise the numbers are recorded and nothing is built.

## Step A result (2026-12-27, runs in the registered order B1, A1, B2, A2; slots `3zzbf2d5`-`3zzbf2d8`)

DEVELOPMENT measurements on the 8 pilot tasks x 2, 16 agents, not official scores. One binary (`bin_serve13`),
every run started at or below 70 C and was hot within minutes. Logs: `results/muse-int/slot_logs/`.

| | B1 | A1 | B2 | A2 |
|---|---:|---:|---:|---:|
| solved of 16 | 10 | 4 | 6 | 7 |
| agent time-outs | 8 | 9 | 10 | 10 |
| wall s | 2,239 | 2,456 | 2,399 | 2,252 |
| generated tokens; tokens/s over wall | 192,180; 85.8 | 180,714; 73.6 | 184,963; 77.1 | 188,204; 83.6 |
| prompt rows evaluated | 513,686 | 739,769 | 590,178 | 645,858 |
| rows evaluated again: share of rows; share of wall (DERIVED by row share) | 18.2 %; 5.5 % | 27.9 %; 11.4 % | 17.6 %; 6.0 % | 27.4 %; 10.3 % |
| new prompt rows: share of wall (DERIVED) | 36.4 % | 39.6 % | 39.0 % | 38.3 % |
| decode-only steps: share of wall (MEASURED) | 53.5 % | 46.4 % | 49.9 % | 48.9 % |
| solved per GPU-hour | 23.41 | 9.06 | 13.71 | 16.70 |
| stalls; appended; rebuilds stall + budget | 21; 21; 0 + 7 | 16; 0; 16 + 2 | 14; 13; 1 + 7 | 14; 0; 14 + 2 |
| stalls directly followed by another stall | 14.3 % | 25.0 % | 14.3 % | 21.4 % |
| ms per step | 93.0 | 104.5 | 100.0 | 103.0 |
| K/V in use, peak: Global; Local (GiB) | 5.03; 1.34 | 3.92; 1.44 | 5.17; 1.34 | 4.27; 1.44 |
| server errors / "KV cache is full" | 0 | 0 | 0 | 0 |

The registered rule, applied as written:

| condition | values | holds |
|---|---|---|
| 1. in every pair B's repeated-prefill share of wall <= 10 % and below A's | 5.5 % against 11.4 %; 6.0 % against 10.3 % | yes |
| 2. solved summed over B not below A | 16 against 11 | yes |
| 3. solved per GPU-hour and tokens/s over wall, B average not below A average | 18.56 against 12.88; 81.5 against 78.6 | yes |
| 4. stalls per session at most 1.5 x A; stall-after-stall share at most 2 x A | 1.09 against 0.94 (1.17 x); 14.3 % against 23.3 % | yes |
| 5. no harness error but time-outs, no server error; B's time-outs not above A's by more than 2 | none; 9.0 against 9.5 | yes |

**All five hold: `stall_append` becomes part of the append-only configuration** (the configuration of steps B-D).
By the protocol this changes no default. Not pooled with, and not a reinterpretation of, the 8-agent comparison
at 48,000 that ended "not taken forward" (there B's share of rows was 17 %, as here; that rule put its limit on a
different quantity). What it does: rows evaluated again fall from 27.4-27.9 % to 17.6-18.2 % of prompt rows and
from 10.3-11.4 % to 5.5-6.0 % of the wall; the K/V held is larger (Global peak 5.0-5.2 against 3.9-4.3 GiB).
What it does not show: the solved counts (10 and 6 against 4 and 7) overlap between the arms and vary as much
inside an arm; with unseeded sampling and 16 trials per run they are observations, not a measured difference in
solving ability. The rows still evaluated again are the budget rebuilds (7 per run) - above the < 5 % target of
rows; of wall the share is at 5.5-6.0 %.

Two effects in separate columns (rows, MEASURED):

| | B1 | A1 | B2 | A2 |
|---|---:|---:|---:|---:|
| rows not evaluated: start from a parked prefix snapshot (initial prefix sharing, single flight on in all four; fewer rebuilds also mean fewer such starts) | 53,130 | 82,312 | 56,716 | 76,356 |
| rows evaluated again after a rebuild (what the appended notice reduces) | 93,414 | 206,362 | 103,700 | 176,915 |
| tool-output reduction (output by reference: dropped, not active) | 0 | 0 | 0 | 0 |
