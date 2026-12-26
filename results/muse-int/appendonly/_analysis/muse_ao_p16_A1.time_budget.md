## muse_ao_p16_A1

wall 2456.2 s, GPU busy 2414.3 s (idle 1.7 %), 180714 generated + 739769 prefill tokens, 73.6 tok/s wall, 74.9 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1140.4 | 46.43 | MEASURED | pure_decode_step_s (22125 steps) |
| decode: decoding rows of mixed steps | 19.4 | 0.79 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 1259.6 s MEASURED, 964 steps) |
| new prefill | 973.5 | 39.64 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 14.4 s MEASURED) |
| re-prefill after compaction | 281.0 | 11.44 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (206362 of 739769 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.17) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.1 | 0.25 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.225 s, whole-vocabulary reads 0.000 s, host sampling 1.330 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (180714 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.034 (stop conditions, latency records) + finish_s 0.003 (458 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.030 + post_history_s 0.038 (of it snapshot_copy_s 0.002) + post_rest_s 0.001; the five rows sum to post_step_s = 6.192 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 2.1 | 0.09 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 35.4 s MEASURED) |
| GPU idle, no job: before the first step | 4.0 | 0.16 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 35.4 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 29.9 | 1.22 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 35.4 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 35.4 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.1 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2456.3 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1134.5 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1134.5, 'E2 pure-decode curve': 1174.5, 'E2 scaled by clock': 1489.7}; error +-177.6 s; rows rule (not used) 473.0 s; c = 1.730 ms per prompt token; telemetry check: 0.341 of samples work without emitting tokens (estimated prefill 51.1 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1551.9 s, model calls 25001.6 s, rebuilds 357.0 s, session queue 4.4 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.70 time-weighted (DERIVED), 7.81 per decode step (DERIVED); 104.5 ms per step; decode alone 50.2 ms per decode step and 155.8 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 10 | 0.0 | 14.4 | 0.6 |
| 1 | 2848 | 12.3 | 252.3 | 10.4 |
| 2-4 | 7498 | 32.5 | 353.1 | 14.6 |
| 5-8 | 1811 | 7.8 | 214.2 | 8.9 |
| 9-16 | 10932 | 47.3 | 1580.3 | 65.5 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 485 | 0.21 | 0.09 | 0.83 | 3.62 | 2.66 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 467 | 3.01 | 3.62 | 7.55 | 15.77 | 22.88 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 23099 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2414.329 | 104.5209 | 99.74 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 118.847 | 5.1451 | 4.91 |  | 149441 | engine_enqueue_s (of it preparing uploads 0.398 s) |
| - of it: host waiting for the GPU to finish the step | 2295.310 | 99.3684 | 94.82 | 23093 | 31 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.225 | 0.1396 | 0.13 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.2249 (180714 calls); rows: greedy 0, candidates 180714, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.171 | 0.1373 | 0.13 | 23093 | 32076 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.330 | 0.0576 | 0.05 |  |  | host_sample_s 1.3298 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.067 | 0.0029 | 0.00 |  |  | callback_s 0.0306 (180714 on_token calls: agent budgets) + token_process_s 0.0340 (stop conditions, records) + finish_s 0.0026 (458 jobs) |
| scheduler (planning, accounts, histories) | 1.789 | 0.0774 | 0.07 |  |  | step_plan_s 0.219 (rotate_s 0.001, defrag_s 0.168, of it relocation_s 0.159) + post_account_s 0.030 + post_history_s 0.038 + post_rest_s 0.001 + rest of token_choice_s 1.501 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 4.7 | 6.6 |
| 2-4 | 20.7 | 27.2 |
| 5-8 | 6.6 | 7.1 |
| 9-16 | 68.0 | 59.1 |
| mean | 10.52 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1733.7 | 1.0 % | 97.9 % | 0.9 % | 33.3 % | 5.2 % | 59.4 % |
| s10 | custom-memory-heap-crash | 1805.1 | 0.6 % | 97.7 % | 1.1 % | 34.6 % | 4.7 % | 58.4 % |
| s11 | fix-ocaml-gc | 2034.2 | 15.8 % | 82.5 % | 1.4 % | 29.7 % | 5.6 % | 47.2 % |
| s12 | install-windows-3.11 | 2422.4 | 9.3 % | 88.9 % | 1.3 % | 41.5 % | 6.6 % | 40.9 % |
| s13 | large-scale-text-editing | 1199.8 | 0.1 % | 98.8 % | 0.6 % | 31.2 % | 1.1 % | 66.5 % |
| s14 | qemu-startup | 899.9 | 0.3 % | 98.8 % | 0.6 % | 31.5 % | 6.5 % | 60.8 % |
| s15 | mailman | 1805.1 | 0.8 % | 97.0 % | 1.5 % | 34.2 % | 7.4 % | 55.4 % |
| s16 | rstan-to-pystan | 1501.2 | 16.9 % | 81.5 % | 1.1 % | 26.3 % | 3.7 % | 51.6 % |
| s2 | dna-assembly | 1805.1 | 0.7 % | 98.5 % | 0.5 % | 34.9 % | 0.9 % | 62.6 % |
| s3 | fix-ocaml-gc | 1926.4 | 14.9 % | 82.6 % | 2.2 % | 28.6 % | 5.8 % | 48.2 % |
| s4 | large-scale-text-editing | 1199.6 | 0.1 % | 99.1 % | 0.7 % | 31.2 % | 0.8 % | 67.1 % |
| s5 | install-windows-3.11 | 2415.2 | 7.3 % | 91.5 % | 0.8 % | 41.6 % | 5.6 % | 44.3 % |
| s6 | mailman | 1805.1 | 0.8 % | 97.9 % | 0.9 % | 34.4 % | 6.2 % | 57.3 % |
| s7 | qemu-startup | 899.7 | 0.5 % | 98.1 % | 0.9 % | 31.3 % | 4.2 % | 62.6 % |
| s8 | rstan-to-pystan | 1762.8 | 10.0 % | 88.6 % | 1.0 % | 29.4 % | 3.9 % | 55.3 % |
| s9 | dna-assembly | 1805.1 | 1.6 % | 96.9 % | 1.0 % | 34.1 % | 3.0 % | 59.8 % |

Thermal (MEASURED, telemetry): throttled 99.7 % of the working samples (thermal 98.7 %), mean clock 1112 of 1410 MHz, mean 84.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 73.6 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 74.9 | 1.02 | decode_tokens / busy_s |
| no time with every agent in a tool | 73.6 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 83.1 | 1.13 | wall - re-prefill |
| no re-prefill and no GPU idle | 84.7 | 1.15 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 150.4 | 2.04 | wall - prefill |
| decode only at the measured rows per step | 155.8 | 2.12 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.11 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 74.7 | 1.01 | step/rows + 4.09 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 73.4 | 1.00 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.35 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 90.9 | 1.24 | step/rows + 4.09 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 89.3 | 1.21 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.60 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 101.1 | 1.37 | step/rows + 4.09 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 99.3 | 1.35 | the line above x busy_s / wall |
