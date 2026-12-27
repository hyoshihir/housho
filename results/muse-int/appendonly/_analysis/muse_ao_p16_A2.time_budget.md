## muse_ao_p16_A2

wall 2251.7 s, GPU busy 2216.7 s (idle 1.6 %), 188204 generated + 645858 prefill tokens, 83.6 tok/s wall, 84.9 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1101.8 | 48.93 | MEASURED | pure_decode_step_s (20621 steps) |
| decode: decoding rows of mixed steps | 19.3 | 0.86 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 1102.9 s MEASURED, 897 steps) |
| new prefill | 863.0 | 38.33 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 12.0 s MEASURED) |
| re-prefill after compaction | 232.6 | 10.33 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (176915 of 645858 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.18) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.2 | 0.28 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.124 s, whole-vocabulary reads 0.000 s, host sampling 1.388 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (188204 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.043 (stop conditions, latency records) + finish_s 0.003 (465 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.043 + post_history_s 0.048 (of it snapshot_copy_s 0.002) + post_rest_s 0.002; the five rows sum to post_step_s = 6.404 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 0.1 | 0.00 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 28.3 s MEASURED) |
| GPU idle, no job: before the first step | 3.7 | 0.17 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 28.3 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 25.0 | 1.11 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 28.3 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 28.3 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.1 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2251.6 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1194.1 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1194.1, 'E2 pure-decode curve': 1130.0, 'E2 scaled by clock': 1419.8}; error +-144.9 s; rows rule (not used) 499.2 s; c = 1.583 ms per prompt token; telemetry check: 0.318 of samples work without emitting tokens (estimated prefill 48.7 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1855.7 s, model calls 24249.7 s, rebuilds 280.1 s, session queue 4.0 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 10.35 time-weighted (DERIVED), 8.72 per decode step (DERIVED); 103.0 ms per step; decode alone 52.1 ms per decode step and 167.9 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 9 | 0.0 | 12.0 | 0.5 |
| 1 | 1016 | 4.7 | 125.9 | 5.7 |
| 2-4 | 6749 | 31.4 | 289.3 | 13.1 |
| 5-8 | 2391 | 11.1 | 269.9 | 12.2 |
| 9-16 | 11362 | 52.8 | 1519.6 | 68.5 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 491 | 0.18 | 0.09 | 0.83 | 3.62 | 2.64 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 475 | 2.39 | 3.62 | 7.55 | 15.77 | 13.63 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 21527 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2216.660 | 102.9712 | 99.70 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 110.825 | 5.1482 | 4.98 |  | 145290 | engine_enqueue_s (of it preparing uploads 0.400 s) |
| - of it: host waiting for the GPU to finish the step | 2105.610 | 97.8125 | 94.71 | 21520 | 35 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.124 | 0.1451 | 0.14 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.1244 (188204 calls); rows: greedy 0, candidates 188204, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.059 | 0.1421 | 0.14 | 21520 | 35845 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.388 | 0.0645 | 0.06 |  |  | host_sample_s 1.3880 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.090 | 0.0042 | 0.00 |  |  | callback_s 0.0442 (188204 on_token calls: agent budgets) + token_process_s 0.0427 (stop conditions, records) + finish_s 0.0028 (465 jobs) |
| scheduler (planning, accounts, histories) | 2.039 | 0.0947 | 0.09 |  |  | step_plan_s 0.238 (rotate_s 0.001, defrag_s 0.176, of it relocation_s 0.165) + post_account_s 0.043 + post_history_s 0.048 + post_rest_s 0.002 + rest of token_choice_s 1.709 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 1.6 | 2.3 |
| 2-4 | 17.4 | 23.5 |
| 5-8 | 8.5 | 9.1 |
| 9-16 | 72.6 | 65.1 |
| mean | 11.09 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1695.2 | 0.9 % | 97.6 % | 1.2 % | 38.0 % | 4.9 % | 54.7 % |
| s10 | dna-assembly | 1801.4 | 1.0 % | 97.9 % | 0.8 % | 39.0 % | 1.2 % | 57.7 % |
| s11 | install-windows-3.11 | 2213.9 | 5.8 % | 92.5 % | 1.1 % | 47.1 % | 5.4 % | 40.0 % |
| s12 | fix-ocaml-gc | 1849.4 | 21.0 % | 77.7 % | 0.9 % | 30.8 % | 4.6 % | 42.3 % |
| s13 | large-scale-text-editing | 1201.0 | 1.7 % | 97.1 % | 1.0 % | 35.0 % | 1.2 % | 60.9 % |
| s14 | qemu-startup | 899.9 | 0.7 % | 96.8 % | 1.8 % | 36.0 % | 2.1 % | 58.7 % |
| s15 | mailman | 1801.4 | 1.0 % | 97.4 % | 1.0 % | 38.5 % | 5.9 % | 52.9 % |
| s16 | rstan-to-pystan | 1801.4 | 18.0 % | 80.4 % | 1.2 % | 29.4 % | 3.7 % | 47.3 % |
| s2 | dna-assembly | 1801.4 | 3.4 % | 95.3 % | 1.0 % | 37.7 % | 1.0 % | 56.5 % |
| s3 | fix-ocaml-gc | 1821.7 | 20.7 % | 77.7 % | 1.1 % | 29.1 % | 6.1 % | 42.6 % |
| s4 | large-scale-text-editing | 1201.0 | 1.9 % | 97.2 % | 0.6 % | 34.6 % | 0.8 % | 61.8 % |
| s5 | install-windows-3.11 | 2222.9 | 4.9 % | 93.7 % | 1.0 % | 46.9 % | 6.1 % | 40.7 % |
| s6 | qemu-startup | 899.7 | 0.3 % | 99.1 % | 0.5 % | 36.5 % | 2.3 % | 60.3 % |
| s7 | mailman | 1801.4 | 0.9 % | 97.5 % | 1.0 % | 38.6 % | 8.0 % | 50.8 % |
| s8 | rstan-to-pystan | 1687.1 | 19.7 % | 78.6 % | 1.3 % | 28.9 % | 3.1 % | 46.5 % |
| s9 | custom-memory-heap-crash | 1801.4 | 0.7 % | 97.4 % | 1.1 % | 38.8 % | 4.8 % | 53.8 % |

Thermal (MEASURED, telemetry): throttled 99.6 % of the working samples (thermal 98.4 %), mean clock 1122 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 83.6 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 84.9 | 1.02 | decode_tokens / busy_s |
| no time with every agent in a tool | 83.6 | 1.00 | wall - idle_all_in_tool |
| no re-prefill | 93.2 | 1.12 | wall - re-prefill |
| no re-prefill and no GPU idle | 94.9 | 1.13 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 162.8 | 1.95 | wall - prefill |
| decode only at the measured rows per step | 167.9 | 2.01 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 1.85 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 81.5 | 0.97 | step/rows + 3.43 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 80.2 | 0.96 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 2.94 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 101.2 | 1.21 | step/rows + 3.43 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 99.6 | 1.19 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.05 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 114.0 | 1.36 | step/rows + 3.43 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 112.2 | 1.34 | the line above x busy_s / wall |
