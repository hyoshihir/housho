# Long-term tracking of real-agent runs

`metrics.csv`: one row per recorded real-agent job of the Muse Glimmer integration branch, written by
`scripts/tracking_metrics.py` (re-run it after every new job; it only reads job directories, which stay outside the
repository). `stall_survey.csv`: per job, the stalls and their attributed cost (`scripts/stall_survey.py`,
`docs/muse-stall-survey.md`).

Every row is a Terminal-Bench DEVELOPMENT measurement on the 8 pilot tasks with official sampling - not an official
score, not an evaluation-set result, and not cooperative-workload data. Rows differ in configuration (column
`session_options`, `auto_lcp`, `family`, number of trials = concurrent agents): compare rows of one family and one
setting only, and do not average across `auto_lcp` values. A failed or cut-off run keeps its row with EMPTY cells;
an empty cell is "not measured", never 0.

The four tracked indicators:

| indicator | columns | definition |
|---|---|---|
| solved per GPU-hour | `solved_per_gpu_hour_wall`, `solved_per_gpu_hour_busy` | solved / job wall time and solved / time inside the engine; the one GPU is held for the whole job, so the wall figure is the cost figure |
| time in new prefill and in re-prefill | `prefill_new_s`, `prefill_again_s`, `prefill_again_share_of_wall_pct` | scheduler counters: step time x share of the step's rows that are new prompt rows / rows of compaction rebuilds (MEASURED step time, ATTRIBUTED by row share) |
| completed on the mixed-context workload | `mixed_context_completed` | to be filled from branch `muse-kvalloc`; EMPTY until measured there |
| success rate under a fixed GPU-time budget | `solved_within_900s`, `solved_within_1200s` and the two rates | trials with reward 1 whose agent ended within the budget after the job start, over all trials. ARITHMETIC on per-trial end times: the runs were not cut at the budget, and the verifier ran after the agent ended |

Also kept: `stall_gpu_s_attributed` (GPU time in the 12-turn windows that ended with a stall), `prefill_rows`,
`prefill_again_rows`, `agent_timeouts`. `auto_lcp`: `0` = pinned off in the slot script, `default (on)` = variable
unset on a binary with the default on, `off (binary before the default change)` = binary built before 2026-12-27.

## Indicators added with instruction set L (2026-12-28)

Reported per run from now on, blank where a run did not record them (never 0): repeat-of-past-failure rate and
recall-failure rate (recall battery, `docs/muse-memory-tiers.md`), memory-fetch calls / characters / time
(`mem_calls`, `mem_chars`, `mem_s`), context per generated token (attention cost), VRAM as the four quantities
(Global K/V, Local K/V, total K/V in use, reserved). Costs of memory access, index lines and recorded events are
inside the generated-token, row and time totals of the run.

## memory_indicators.csv (added 2026-12-29)

`python3 scripts/memory_indicators.py -o results/tracking/memory_indicators.csv --pilot <recall pilot dir> --logs <slot log dir> <job dirs>`.
One row per run: memory-tool calls, characters and approximate tokens fetched, the redone-instead-of-fetched proxy,
K/V in use (Global and Local, mean and peak, from the slot's `/v1/stats` samples), their summed peak (an upper bound:
the two peaks need not coincide) and reserved VRAM (peak process memory) as four separate columns. Recall-pilot rows
are made-up lab sessions on the adjudicated reading (strict reading: invalid; docs/muse-memory-tiers.md sections
7-8) and carry the repeat-of-past-failure and recall-failure counts; real-agent rows leave those EMPTY (no
mechanical measure exists there yet), as they do memory-tool time for runs made before the `mem_call` event and
context per generated token. Mixed-context completion stays EMPTY until measured on `muse-kvalloc`.
