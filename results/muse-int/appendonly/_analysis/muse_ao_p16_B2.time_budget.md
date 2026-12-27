## muse_ao_p16_B2

wall 2399.4 s, GPU busy 2296.1 s (idle 4.3 %), 184963 generated + 590178 prefill tokens, 77.1 tok/s wall, 80.6 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1196.8 | 49.88 | MEASURED | pure_decode_step_s (22124 steps) |
| decode: decoding rows of mixed steps | 19.4 | 0.81 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 1077.0 s MEASURED, 821 steps) |
| new prefill | 935.2 | 38.98 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 22.3 s MEASURED) |
| re-prefill after compaction | 144.7 | 6.03 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (103700 of 590178 prompt rows) |
| scheduler: planning a step | 0.3 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.19) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.3 | 0.26 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.275 s, whole-vocabulary reads 0.000 s, host sampling 1.362 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (184963 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.042 (stop conditions, latency records) + finish_s 0.003 (472 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.041 + post_history_s 0.040 (of it snapshot_copy_s 0.001) + post_rest_s 0.002; the five rows sum to post_step_s = 6.467 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 57.1 | 2.38 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 96.5 s MEASURED) |
| GPU idle, no job: before the first step | 3.6 | 0.15 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 96.5 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 36.3 | 1.51 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 96.5 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 96.5 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.1 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2399.4 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1147.1 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1147.1, 'E2 pure-decode curve': 1176.8, 'E2 scaled by clock': 1465.6}; error +-159.3 s; rows rule (not used) 546.8 s; c = 1.947 ms per prompt token; telemetry check: 0.303 of samples work without emitting tokens (estimated prefill 45.0 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1886.0 s, model calls 24446.4 s, rebuilds 201.9 s, session queue 4.2 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 9.99 time-weighted (DERIVED), 8.04 per decode step (DERIVED); 100.0 ms per step; decode alone 53.0 ms per decode step and 152.1 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 19 | 0.1 | 22.3 | 1.0 |
| 1 | 4165 | 18.1 | 217.1 | 9.4 |
| 2-4 | 5490 | 23.9 | 265.3 | 11.6 |
| 5-8 | 2042 | 8.9 | 285.9 | 12.4 |
| 9-16 | 11248 | 49.0 | 1505.6 | 65.6 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 489 | 0.21 | 0.09 | 0.40 | 3.62 | 2.87 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 481 | 2.73 | 3.62 | 7.55 | 15.77 | 17.73 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 22964 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2296.106 | 99.9872 | 99.71 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 114.827 | 5.0003 | 4.99 |  | 126570 | engine_enqueue_s (of it preparing uploads 0.389 s) |
| - of it: host waiting for the GPU to finish the step | 2181.052 | 94.9770 | 94.71 | 22954 | 32 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.275 | 0.1426 | 0.14 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.2746 (184963 calls); rows: greedy 0, candidates 184963, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.212 | 0.1399 | 0.14 | 22954 | 33023 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.362 | 0.0593 | 0.06 |  |  | host_sample_s 1.3622 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.089 | 0.0039 | 0.00 |  |  | callback_s 0.0442 (184963 on_token calls: agent budgets) + token_process_s 0.0419 (stop conditions, records) + finish_s 0.0031 (472 jobs) |
| scheduler (planning, accounts, histories) | 1.995 | 0.0869 | 0.09 |  |  | step_plan_s 0.254 (rotate_s 0.001, defrag_s 0.194, of it relocation_s 0.183) + post_account_s 0.041 + post_history_s 0.040 + post_rest_s 0.002 + rest of token_choice_s 1.658 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 8.0 | 11.2 |
| 2-4 | 13.8 | 18.3 |
| 5-8 | 6.7 | 7.1 |
| 9-16 | 71.5 | 63.3 |
| mean | 10.77 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1800.0 | 0.7 % | 97.7 % | 1.3 % | 38.1 % | 6.4 % | 53.2 % |
| s10 | custom-memory-heap-crash | 1799.8 | 0.7 % | 97.2 % | 1.6 % | 38.2 % | 5.7 % | 53.3 % |
| s11 | install-windows-3.11 | 2359.5 | 10.0 % | 89.1 % | 0.8 % | 44.9 % | 5.1 % | 39.1 % |
| s12 | fix-ocaml-gc | 1898.3 | 17.7 % | 78.4 % | 2.2 % | 29.7 % | 5.4 % | 43.3 % |
| s13 | large-scale-text-editing | 1201.1 | 1.7 % | 97.4 % | 0.8 % | 36.5 % | 0.8 % | 60.1 % |
| s14 | qemu-startup | 901.7 | 0.3 % | 98.5 % | 0.5 % | 35.2 % | 1.8 % | 61.6 % |
| s15 | mailman | 1799.9 | 3.4 % | 94.9 % | 1.1 % | 36.1 % | 5.8 % | 53.0 % |
| s16 | rstan-to-pystan | 1601.7 | 22.5 % | 75.8 % | 1.1 % | 28.6 % | 2.5 % | 44.7 % |
| s2 | dna-assembly | 1799.5 | 0.9 % | 98.2 % | 0.6 % | 38.6 % | 1.1 % | 58.5 % |
| s3 | fix-ocaml-gc | 1914.2 | 18.5 % | 79.8 % | 1.2 % | 29.4 % | 5.3 % | 45.1 % |
| s4 | install-windows-3.11 | 2244.5 | 5.5 % | 92.8 % | 1.2 % | 47.2 % | 4.7 % | 40.9 % |
| s5 | large-scale-text-editing | 1201.1 | 0.1 % | 99.3 % | 0.4 % | 37.5 % | 1.3 % | 60.5 % |
| s6 | mailman | 1799.6 | 0.7 % | 96.3 % | 2.0 % | 38.0 % | 6.2 % | 52.1 % |
| s7 | rstan-to-pystan | 1649.3 | 19.5 % | 78.8 % | 1.4 % | 29.3 % | 2.6 % | 46.9 % |
| s8 | qemu-startup | 901.7 | 0.3 % | 98.4 % | 0.7 % | 34.9 % | 5.5 % | 58.0 % |
| s9 | dna-assembly | 1799.8 | 0.7 % | 98.7 % | 0.5 % | 38.6 % | 1.3 % | 58.7 % |

Thermal (MEASURED, telemetry): throttled 98.6 % of the working samples (thermal 97.2 %), mean clock 1132 of 1410 MHz, mean 83.9 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 77.1 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 80.6 | 1.04 | decode_tokens / busy_s |
| no time with every agent in a tool | 79.0 | 1.02 | wall - idle_all_in_tool |
| no re-prefill | 82.0 | 1.06 | wall - re-prefill |
| no re-prefill and no GPU idle | 86.0 | 1.12 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 140.2 | 1.82 | wall - prefill |
| decode only at the measured rows per step | 152.1 | 1.97 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 2.01 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 81.4 | 1.06 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 77.9 | 1.01 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 3.19 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 101.0 | 1.31 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 96.6 | 1.25 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 4.39 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 113.7 | 1.48 | step/rows + 3.19 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 108.8 | 1.41 | the line above x busy_s / wall |
