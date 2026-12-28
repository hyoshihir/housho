# HOUSHO's chat API on llama.cpp + DFlash (RTX 4090)

On the RTX 4090 the native engine is slower than llama.cpp (see [rtx4090.md](rtx4090.md)), and DFlash speculative
decoding adds about 2x more for a single stream. This page keeps HOUSHO's chat API and its context reuse (sessions,
fork, places for idle sessions) and runs the model in llama-server:

```
scripts/serve_llamacpp_rtx4090.sh 20561      # llama-server on 20563 + housho-gate on 20561, ~25 s to ready, ~23 GB VRAM
python3 tests/housho_gate_test.py            # gateway rules on a scripted upstream (CPU)
```

`scripts/housho_gate.py` accepts housho-serve's chat requests unchanged (`session_id`, `fork_from`,
`POST /v1/chat/cancel`, `DELETE /v1/chat/sessions/<id>`, `GET /v1/stats`) and adds the `housho` block to each reply
(`context`: new / continued / fork / started again, `evaluated_prompt_tokens`, `reused_context_tokens`, draft counts).
HOUSHO's agent runtime (`/v1/sessions` with tool execution) stays on the native engine.

All numbers: one run each, 2026-12-28, llama.cpp `a730967`, UD-IQ4_XS + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`,
4 slots, 64k context, greedy, reasoning `low`. Raw data in [benchmarks/rtx4090/gate/](../benchmarks/rtx4090/gate/).

## What makes it fast

| Setting | Why |
|---|---|
| `--kv-unified` | One KV pool for all slots. Needed for prompt sharing between slots; also decodes faster when slots run together (per-request generation 35.9 -> 50.8 tok/s in W1). |
| `--swa-full` | Muse Glimmer has 39 sliding-window layers. Without the full-size SWA cache llama-server disables prompt sharing (`not supported with a sliding window`), and a prompt cache entry carries up to 32 window checkpoints (~1.5 GB for a 5.6k-token prompt, against ~190 MB with it). Costs ~2.5 GB of VRAM at 64k (1 KB per token per layer). |
| `--spec-draft-n-max 6` | The default is 3, but the drafter is trained on blocks of 16: mean accepted length was capped at ~2.8. 6 is best for 1 and 4 requests (table below). |
| `--cache-ram 16384` | RAM tier: idle slots are saved there when their place is needed, and loaded back by prefix. |
| `--cache-disk serve-data/kvcache` | Disk tier: prompts dropped from RAM, and all slots at shutdown, are written there and survive a restart. |

## Generation speed (`decode_bench.py`: code, Japanese, English email, JSON; up to 400 tokens)

| | 4 tasks one at a time | 4 tasks at once | draft acceptance |
|---|---|---|---|
| housho-serve (native, Q4_K) | 41.6 tok/s | 147.7 tok/s | - |
| llama.cpp + DFlash, n_max 3 (default) | 106.2 | 257.3 | 0.55 |
| **llama.cpp + DFlash, n_max 6** | **132.2** | **267.9** | 0.40 |
| llama.cpp + DFlash, n_max 10 | 134.5 | 237.9 | 0.28 |
| llama.cpp + DFlash, n_max 15 | 137.0 | 235.6 | 0.20 |

(The rows with llama.cpp use `--kv-unified --swa-full`.)

## Context reuse (`agent_cache_bench.py`)

W1: 8 agents with their own ~5-8k-token document, 4 turns each, at most 4 requests in flight. W2: one parent reads a
13.5k-token document, then 4 branches start from it at once (`fork_from`), 2 more turns each. W4: 16 agents taking
turns in arrival order on 4 places (~100k tokens of context, more than the GPU pool holds).

| | llama-server default (`-np 4`) | tuned (this page) | through housho-gate | housho-serve native |
|---|---|---|---|---|
| W1 | 45.2 s | 33.0 s | | |
| W2 (fork x4) | 28.3 s, 54.3k prompt tokens evaluated | 11.6 s, 14.0k | 11.3 s, 14.0k | 26.4 s; the 4th fork fails (409: no place) |
| W4 (16 agents) | | 67.2 s, 93.8k | 68.3 s, 93.8k | 330.7 s, 372.1k: every turn starts again |
| W3 (8 agents) after a restart | | 34.4 s cold | 21.3 s, 1.4k evaluated (contexts from the disk tier) | |

- **Fork / delay hits.** With per-slot KV, the 3 branches that did not get the parent's slot evaluated the whole
  13.5k-token parent again (5-6 s each). With prompt sharing they wait for the slot that holds the prefix and copy it
  (`copying the first 13685 tokens of the prompt from slot 1`). housho-serve's fork is as cheap (16-19 tokens
  evaluated), but with `--seqs 5 --snapshots 1` only 3 forks fit next to the parent.
- **Sessions > places.** housho-serve's chat sessions have no host tier: an idle session that gives its place away
  starts again, so W4 evaluates every turn's whole context. llama-server saves the slot to RAM and loads it back:
  the 48 later turns of W4 evaluated 2.9k tokens in all, with 56 ms mean prompt time.
- **Restart.** A 6-8k-token context loads from the disk tier in 31-95 ms (190-215 MB per entry) instead of 1.6-2.9 s
  of prefill.

## Relation to Strata (OSDI '26)

Strata ([paper](https://arxiv.org/abs/2508.18572)) caches long contexts in GPU, host and SSD tiers and finds that
loading becomes the bottleneck: it makes large transfers by decoupling the GPU and host layouts, and its scheduler
handles delay hits (concurrent requests for a context that is still missing) and hides load latency. On this machine:

- Tiers: GPU slot -> RAM cache -> disk cache, from llama-server. With `--swa-full` an entry is one contiguous state
  (no window checkpoints), so a load is a few large copies: 190-215 MB in 31-95 ms.
- Delay hits: llama-server's prompt sharing makes concurrent requests wait for the slot that computes or holds the
  shared prefix and copy it, instead of computing it again (W2).
- Not done: Strata's batch balancing (mixing loads and prefills so the GPU does not stall). In these runs loads took
  <0.1 s per turn, against ~2.5 s of generation, so it would change little here.

## Limits

- The gateway decides "continued" from llama-server's reuse count (at least 90% of the session's previous prompt);
  the reuse itself is by token prefix, whatever the session id.
- `--cache-disk` is marked experimental in llama.cpp.
- ~23 GB of VRAM: nothing else can use the GPU while it runs.
