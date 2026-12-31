# housho (Muse Glimmer) vs wrapper qwen3.8 — 2026-12-31

`python3 benchmarks/model_compare/run.py` — 18 auto-graded tasks (7 math/logic, 4 Japanese incl. one format task,
6 coding graded by hidden tests, 1 JSON extraction), one run each, each model with its own defaults, max_tokens 12000.
Raw: `results-20261231.json`.

| | score | median wall time | total wall time | output tokens | tokens / wall second (excl. m1) |
|---|---|---|---|---|---|
| housho: Muse-Glimmer-1.5-30B-UD-IQ4_XS + DFlash, llama-server behind gpu_lane | 18/18 | 6.9 s | 414 s | 21,918 | 141 |
| qwen3.8: Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS via ComfyUI LLM Wrapper (20391) | 18/18 | 60.1 s | 1,038 s | 25,080 | 24 |

- Quality: no difference on this set. Both solved every task, so the set is too easy to separate them.
- Time: qwen3.8 wall times include the wrapper's per-request load and release (~10 s) and waits behind other
  ComfyUI jobs (the queue was shared with other agents' QueuedLLM jobs). housho's m1 (284 s) includes the lane's
  start (waiting for the queue, then the llama-server load).
- The housho model was switched to an abliterated Muse Glimmer after this run; these numbers are for the original.

## Hard set — 2026-12-31 (`hard.py`, 21 tasks, max_tokens 16000, lane cold at start)

housho here is the abliterated model `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-UD-IQ4_XS` (switched in after the
first run). Raw: `results-hard-20261231.json`.

| | math+logic (7) | Japanese (5) | code (8) | extract (1) | total | median | total time | cut at 16000 |
|---|---|---|---|---|---|---|---|---|
| housho | 7 | 5 | 7 | 1 | **20/21** | 19.6 s | 774 s | 1 (hc6) |
| qwen3.8 | 7 | 5 | 3 | 1 | **16/21** | 41.8 s | 1,876 s | 5 (hc1, hc2, hc4, hc5, hc6) |

- Every failure on both sides is a reply cut at 16,000 tokens while still reasoning, never a wrong answer or a
  failing test. qwen3.8 reasons much longer on code (hc3-hc8: 8-16k tokens, 2-4 min each).
- Cold start: the first housho request took the lease in 0.8 s and llama-server was ready in 13.6 s (weights still in
  the page cache; not a dropped-cache start); hm1 took 32 s in all. qwen3.8 loads and releases the model on every
  request (~10 s each).
- Other agents shared the GPU during the run; one housho lease waited 134 s for the queue (outside the bench's
  housho part).
