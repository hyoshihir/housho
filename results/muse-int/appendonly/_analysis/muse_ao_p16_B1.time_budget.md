## muse_ao_p16_B1

wall 2239.1 s, GPU busy 2154.7 s (idle 3.8 %), 192180 generated + 513686 prefill tokens, 85.8 tok/s wall, 89.2 tok/s busy

| part of the wall time | s | % of wall | kind | how |
|---|---:|---:|---|---|
| decode: steps with decoding rows only | 1197.7 | 53.49 | MEASURED | pure_decode_step_s (22411 steps) |
| decode: decoding rows of mixed steps | 17.1 | 0.77 | DERIVED | decode_row_share_s: mixed step time x decoding rows / rows (attribution by rows; mixed_step_s = 950.1 s MEASURED, 744 steps) |
| new prefill | 815.8 | 36.44 | DERIVED | prefill_new_row_share_s: step time x new prompt rows / rows (attribution by rows; prefill_only_step_s = 6.9 s MEASURED) |
| re-prefill after compaction | 124.0 | 5.54 | DERIVED | prefill_again_row_share_s: step time x rows of compaction rebuilds / rows (93414 of 513686 prompt rows) |
| scheduler: planning a step | 0.2 | 0.01 | MEASURED | step_plan_s (of it rotate_s 0.00, defrag_s 0.17) |
| after decode: token choice (GPU calls, their readbacks, host sampling) | 6.3 | 0.28 | MEASURED | token_choice_s; inside it: Engine::argmax 0.000 s, Engine::candidates 3.284 s, whole-vocabulary reads 0.000 s, host sampling 1.393 s (the last three summed over sampling threads) |
| after decode: whole-vocabulary readback and capture at delivery | 0.0 | 0.00 | MEASURED | deliver_logits_s 0.000 + capture_s 0.000 + deliver_sample_s 0.000 (capture_topk and unchosen tokens: tests and probes, not greedy production rows) |
| after decode: on_token callbacks (agent code) | 0.0 | 0.00 | MEASURED | callback_s (192180 calls) |
| after decode: scheduler's per-token work and finishing jobs | 0.0 | 0.00 | MEASURED | token_process_s 0.039 (stop conditions, latency records) + finish_s 0.003 (458 jobs ended) |
| after decode: accounts, histories, snapshots | 0.1 | 0.00 | MEASURED | post_account_s 0.034 + post_history_s 0.035 (of it snapshot_copy_s 0.001) + post_rest_s 0.001; the five rows sum to post_step_s = 6.472 |
| scheduler: queued commands | 0.0 | 0.00 | MEASURED | cmd_s |
| GPU idle: jobs exist but none can run | 0.0 | 0.00 | MEASURED | idle_blocked_s: scheduler asleep while jobs exist that cannot run (no seat 0.0 s, KV memory 0.0 s, paused or not admitted 0.0 s) |
| GPU idle, no job: every live agent waits for a tool | 48.8 | 2.18 | DERIVED | timeline of tool calls (session.json trace t, dur_s) over session lives, inside [first step, last step] (part of idle_no_job_s = 77.5 s MEASURED) |
| GPU idle, no job: before the first step | 3.7 | 0.16 | DERIVED | first_step_unix_ms - time of stats_before.json (part of idle_no_job_s = 77.5 s MEASURED) |
| GPU idle, no job: after the last step (verifier, teardown) | 25.7 | 1.15 | DERIVED | time of stats_after.json - last_step_unix_ms (part of idle_no_job_s = 77.5 s MEASURED) |
| GPU idle, no job: no session alive between steps | 0.0 | 0.00 | DERIVED | timeline: no session between started and ended (part of idle_no_job_s = 77.5 s MEASURED) |
| GPU idle, no job: an agent is alive and not in a tool, yet no job is queued | -0.5 | -0.02 | DERIVED | idle_no_job_s minus the timeline rows above: tokenising, HTTP, building prompts, tool relay outside the traced time |
| scheduler loop time under no counter | 0.1 | 0.00 | DERIVED | wall - busy_s - step_plan_s - post_step_s - cmd_s - idle_s (taking the lock, the tail of refused passes, clock skew of the stats reads) |
| **sum** | 2239.0 | 100.00 | | |

Split source: scheduler counters; the model below is for comparison only (its decode time: 1216.8 s).

Attribution (scheduler counters (step kinds MEASURED, rows inside a step by row share)): decode time by estimate {'E1 rebuild-calibrated': 1216.8, 'E2 pure-decode curve': 1197.5, 'E2 scaled by clock': 1498.8}; error +-150.7 s; rows rule (not used) 585.6 s; c = 1.826 ms per prompt token; telemetry check: 0.280 of samples work without emitting tokens (estimated prefill 42.0 % of wall).

Not in the split (overlapping, per agent, MEASURED): tool wait 1770.5 s, model calls 23005.2 s, rebuilds 170.6 s, session queue 4.6 s. mem_waits 0, mem_defers 0.

Decoding rows per step: 10.05 time-weighted (DERIVED), 8.28 per decode step (DERIVED); 93.0 ms per step; decode alone 52.5 ms per decode step and 158.2 tok/s (DERIVED). Histogram: below.

| decoding rows in a step (MEASURED) | steps | share of steps | s | share of step time |
|---|---:|---:|---:|---:|
| 0 | 9 | 0.0 | 6.9 | 0.3 |
| 1 | 3227 | 13.9 | 151.0 | 7.0 |
| 2-4 | 5005 | 21.6 | 225.5 | 10.5 |
| 5-8 | 4001 | 17.3 | 457.1 | 21.2 |
| 9-16 | 10922 | 47.1 | 1314.2 | 61.0 |
| 17-32 | 0 | 0.0 | 0.0 | 0.0 |
| 33+ | 0 | 0.0 | 0.0 | 0.0 |

| wait per job (MEASURED, log buckets) | n | mean s | p50 < s | p90 < s | p99 < s | max s (server life) |
|---|---:|---:|---:|---:|---:|---:|
| queue_wait: submit -> first step that carried the job | 473 | 0.18 | 0.09 | 0.19 | 3.62 | 3.22 |
| park_wait: one stay without a seat | 0 | n/a | n/a | n/a | n/a | 0.00 |
| ttft: submit -> first generated token | 466 | 2.55 | 3.62 | 7.55 | 15.77 | 21.32 |

Transfer waits inside busy_s (MEASURED, engine timers): KV 0.00 s, state 0.00 s (state: only with HOUSHO_STATE_XFER_SYNC=1); transfer stream busy 0.00 s.

Per step (MEASURED, 23164 steps; parts exported). per step = total / steps (all steps: the counters are not kept per step kind). pct_of_step: of busy_s + step_plan_s + post_step_s. Rows with 'inside' are parts of that row. Top-level rows sum to that total when one sampling thread ran; with several, the thread-summed parts (whole-vocabulary reads, host sampling) can exceed their wall time.

| part of a step | total s | ms per step | % of step | count | bytes per step | how |
|---|---:|---:|---:|---:|---:|---|
| GPU compute (decode call) | 2154.729 | 93.0206 | 99.69 |  |  | busy_s: host time inside Engine::decode, which ends with the step's one blocking readback |
| - of it: host launching the step | 110.863 | 4.7860 | 5.13 |  | 114259 | engine_enqueue_s (of it preparing uploads 0.340 s) |
| - of it: host waiting for the GPU to finish the step | 2043.671 | 88.2262 | 94.55 | 23161 | 33 | engine_readback_s: the wait in the argmax readback (4 bytes per output row) |
| - of it: state / KV transfer waits | 0.000 | 0.0000 | 0.00 | 0 | 0 | kv_host_wait_s 0.000 + kv_compute_stall_s 0.000 + state_sync_wait_s 0.000 (state: timed only with HOUSHO_STATE_XFER_SYNC=1; asynchronous waits happen on the GPU, untimed). Bytes: state and KV, both directions; count: states moved |
| - of it: graph capture | 0.000 | 0.0000 | 0.00 | 0 |  | graph_capture_s (0 captures, 0 reuses, 0 evictions, 0 cached); launches take graph_launch_s 0.000 s |
| token choice on GPU (host view) | 3.284 | 0.1418 | 0.15 |  |  | choice_argmax_s 0.0000 (0 calls, host array reads) + choice_candidates_s 3.2838 (192180 calls); rows: greedy 0, candidates 192180, whole vocabulary 0, forced 0 |
| - of it: GPU->host: candidates (one copy per sampling step) | 3.223 | 0.1391 | 0.15 | 23161 | 34016 | candidates_readback_s |
| GPU->host: whole-vocabulary rows (one copy per row) | 0.000 | 0.0000 | 0.00 | 0 | 0 | choice_logits_s 0.0000 + deliver_logits_s 0.0000 as the caller saw them; the copies alone: logits_readback_s 0.0000 |
| host sampling | 1.393 | 0.0601 | 0.06 |  |  | host_sample_s 1.3931 (candidates or whole vocabulary) + deliver_sample_s 0.0000 + capture_s 0.0000 (capture_topk: 0 rows) |
| CPU token processing | 0.083 | 0.0036 | 0.00 |  |  | callback_s 0.0409 (192180 on_token calls: agent budgets) + token_process_s 0.0391 (stop conditions, records) + finish_s 0.0027 (458 jobs) |
| scheduler (planning, accounts, histories) | 1.940 | 0.0838 | 0.09 |  |  | step_plan_s 0.228 (rotate_s 0.001, defrag_s 0.174, of it relocation_s 0.164) + post_account_s 0.034 + post_history_s 0.035 + post_rest_s 0.001 + rest of token_choice_s 1.642 (thread start and join; 0 when the thread sums exceed the wall time) |

| agents outside a tool call (ESTIMATED, upper bound of rows) | share of time | share of steps |
|---|---:|---:|
| 1 | 6.1 | 8.6 |
| 2-4 | 10.8 | 14.5 |
| 5-8 | 15.3 | 16.8 |
| 9-16 | 67.8 | 60.0 |
| mean | 10.77 | |

| agent | task | life s | tool wait (M) | in GPU steps (M) | waits for GPU/host (D) | own tokens (E) | own prefill (E) | behind others' prefill (E) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | custom-memory-heap-crash | 1756.1 | 1.1 % | 98.0 % | 0.6 % | 41.5 % | 6.0 % | 50.6 % |
| s10 | dna-assembly | 1799.8 | 0.8 % | 98.4 % | 0.5 % | 43.5 % | 0.8 % | 54.1 % |
| s11 | fix-ocaml-gc | 1706.4 | 16.9 % | 80.6 % | 1.9 % | 33.0 % | 5.5 % | 42.1 % |
| s12 | install-windows-3.11 | 2209.7 | 13.0 % | 86.0 % | 0.7 % | 47.5 % | 5.3 % | 33.3 % |
| s13 | large-scale-text-editing | 1199.8 | 2.0 % | 97.3 % | 0.6 % | 40.3 % | 0.8 % | 56.2 % |
| s14 | mailman | 1799.8 | 2.3 % | 96.2 % | 1.2 % | 41.4 % | 6.1 % | 48.7 % |
| s15 | qemu-startup | 899.9 | 0.2 % | 99.2 % | 0.5 % | 39.6 % | 2.3 % | 57.3 % |
| s16 | rstan-to-pystan | 1432.1 | 17.8 % | 79.7 % | 1.8 % | 32.0 % | 3.4 % | 44.4 % |
| s2 | dna-assembly | 1799.5 | 0.7 % | 98.0 % | 1.0 % | 43.4 % | 1.4 % | 53.2 % |
| s3 | fix-ocaml-gc | 1742.6 | 18.7 % | 79.5 % | 1.4 % | 32.5 % | 5.2 % | 41.9 % |
| s4 | install-windows-3.11 | 2154.1 | 8.4 % | 90.0 % | 1.2 % | 48.7 % | 5.0 % | 36.3 % |
| s5 | large-scale-text-editing | 1199.6 | 1.9 % | 97.0 % | 1.0 % | 40.5 % | 0.9 % | 55.5 % |
| s6 | mailman | 1799.6 | 3.0 % | 95.5 % | 1.1 % | 40.8 % | 5.5 % | 49.2 % |
| s7 | qemu-startup | 899.7 | 0.3 % | 98.8 % | 0.7 % | 39.3 % | 2.4 % | 57.1 % |
| s8 | rstan-to-pystan | 1537.5 | 14.8 % | 83.7 % | 1.1 % | 33.5 % | 2.4 % | 47.8 % |
| s9 | custom-memory-heap-crash | 1098.1 | 1.2 % | 97.0 % | 1.2 % | 39.4 % | 2.6 % | 55.0 % |

Thermal (MEASURED, telemetry): throttled 99.6 % of the working samples (thermal 98.5 %), mean clock 1126 of 1410 MHz, mean 84.0 C.

What-if: ARITHMETIC on the numbers above, NOT a measurement.

| case | tok/s | x measured | how |
|---|---:|---:|---|
| as measured | 85.8 | 1.00 | decode_tokens / wall |
| no GPU idle at all | 89.2 | 1.04 | decode_tokens / busy_s |
| no time with every agent in a tool | 87.7 | 1.02 | wall - idle_all_in_tool |
| no re-prefill | 90.9 | 1.06 | wall - re-prefill |
| no re-prefill and no GPU idle | 94.6 | 1.10 | busy_s - re-prefill |
| no prefill of any kind (decode + idle only) | 147.9 | 1.72 | wall - prefill |
| decode only at the measured rows per step | 158.2 | 1.84 | estimated decode time |
| 8 decoding rows, pure decode (51.6 ms/step) | 155.0 | 1.81 | rows / step time; no prefill, no idle |
| 8 decoding rows + this job's prefill per token | 88.2 | 1.03 | step/rows + 2.67 prefill tokens x c per generated token; no idle |
| 8 decoding rows + this job's prefill and idle share | 84.9 | 0.99 | the line above x busy_s / wall |
| 16 decoding rows, pure decode (65.0 ms/step) | 246.2 | 2.87 | rows / step time; no prefill, no idle |
| 16 decoding rows + this job's prefill per token | 111.7 | 1.30 | step/rows + 2.67 prefill tokens x c per generated token; no idle |
| 16 decoding rows + this job's prefill and idle share | 107.5 | 1.25 | the line above x busy_s / wall |
| 32 decoding rows, pure decode (94.5 ms/step) | 338.6 | 3.95 | rows / step time; no prefill, no idle |
| 32 decoding rows + this job's prefill per token | 127.5 | 1.49 | step/rows + 2.67 prefill tokens x c per generated token; no idle |
| 32 decoding rows + this job's prefill and idle share | 122.7 | 1.43 | the line above x busy_s / wall |
