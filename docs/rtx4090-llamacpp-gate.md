# HOUSHO's chat API on llama.cpp + DFlash (RTX 4090)

On the RTX 4090 the native engine is slower than llama.cpp (see [rtx4090.md](rtx4090.md)), and DFlash speculative
decoding adds about 2x more for a single stream. This page keeps HOUSHO's chat API and its context reuse (sessions,
fork, places for idle sessions) and runs the model in llama-server:

```
scripts/serve_llamacpp_rtx4090.sh 20561      # GPU lane on 20563 (llama-server on 20564 on demand) + housho-gate on 20561, ~23 GB VRAM while up
python3 tests/housho_gate_test.py            # gateway rules on a scripted upstream (CPU)
```

`scripts/housho_gate.py` accepts housho-serve's chat requests unchanged (`session_id`, `fork_from`,
`POST /v1/chat/cancel`, `DELETE /v1/chat/sessions/<id>`, `GET /v1/stats`) and adds the `housho` block to each reply
(`context`: new / continued / fork / started again, `evaluated_prompt_tokens`, `reused_context_tokens`, draft counts).
Agent sessions (`/v1/sessions`, the harness protocol of housho-serve) run in `scripts/housho_gate_agent.py`; see
"Agent sessions" below.
The live view (`GET /ui`, `GET /v1/live`) and `"warm": true` work as on housho-serve; see "Live view and warm" below.

All numbers: one run each, 2026-12-28, llama.cpp `a730967`, UD-IQ4_XS + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M`,
4 slots, 64k context, greedy, reasoning `low`. Raw data in [benchmarks/rtx4090/gate/](../benchmarks/rtx4090/gate/).

## Sharing the GPU with ComfyUI (`scripts/gpu_lane.py`)

By default (`LANE=1`) llama-server does not own the GPU. `scripts/gpu_lane.py` listens on 20563 and starts
llama-server on 20564 only while a `HoushoGpuLease` job (`comfy/housho_gpu_lease/`, a ComfyUI custom node) is
running in ComfyUI's queue. That job unloads ComfyUI's models first, and after housho releases it, it holds the
queue until VRAM is back at its baseline. The lane stops llama-server after `LANE_IDLE_S` (600) idle seconds, or
earlier when ComfyUI has a pending prompt (next section).
Requests are relayed byte for byte, so streaming and cancel-by-close are unchanged. While the lane is down,
`/health`, `/props`, and `/v1/models` answer without waking it.
A first request after a stop waits for the queue plus the restart: about 5 s warm and 11 s cold on a quiet machine (table below; 5-18 s seen in service). Contexts come
back from `--cache-disk`. Tests: `python3 tests/gpu_lane_test.py` (fake ComfyUI + fake llama-server, CPU).

### When the lane yields to ComfyUI

With a pending prompt in ComfyUI's queue, the lane stops llama-server at the first of these:

| Case | Yields after | Setting |
|---|---|---|
| A single request, or the first one after a long pause | 3 s without a request | `LANE_YIELD_S` |
| A continuing conversation (its last request came within 25 s after the one before it, also across a stop, or overlapped it) | 25 s without a request | `LANE_YIELD_ACTIVE_S` |
| Any use of llama-server | 120 s after the lane saw the pending prompt: running requests finish, new ones wait for the next lease | `LANE_HOLD_MAX_S` |
| A client that stops reading its reply | cancelled after 60 s in which nothing could be sent to it; socket buffers take a few MB first, so ordinary replies finish anyway. housho-gate has the same limit for its own clients, which also frees the session (housho-7og) | `--send-timeout` of `gpu_lane.py` and `housho_gate.py` (no variable) |

So the longest wait for ComfyUI is about 120 s plus the requests that are running at that moment (a running request is
never cut, however long it is; noticing the prompt and a profile switch can add a few seconds). Before, requests that
overlapped could hold the GPU without a limit. The lane cannot tell a finished conversation from a pause, so after a
conversation of two or more requests ComfyUI waits up to 22 s longer than before. `LANE_YIELD_ACTIVE_S=3` gives the old
gap back. GET requests (`/slots`, `/metrics` from the monitor page) do not count as use, neither here
nor for `LANE_IDLE_S`; one that is running when llama-server stops is cut. `/apply-template` and `/tokenize` calls are not
counted as turns of a conversation.

Where the defaults come from (`benchmarks/rtx4090/lane_yield_replay.py` on the service's logs of 2026-12-31, 29 yields
followed by another request, 10 of them between 03:20 and 03:35). Each yield is judged on its own:

| Gap for a continuing conversation | Yields avoided, 03:20-03:35 | Yields avoided, all | Held in vain, all |
|---|---|---|---|
| 10 s | 2 of 10 | 2 of 29 | 19 |
| 15 s | 4 | 6 | 16 |
| 20 s | 4 | 7 | 15 |
| **25 s** | **8** | **12** | **12** |
| 30 s, 45 s | 8 | 12 | 12 |
| 60 s | 9 | 15 | 10 |

After these yields the next request came 9-23 s after the last one, or 50 s and more, never in between, so 25 s is the
shortest gap that catches the first group. It does not catch every pause: of the 41 pauses of 3 s or more while
llama-server stayed up, 37 % ended within 25 s and 51 % within 60 s. The limit of 120 s is a judgement: between 03:20 and 03:35 llama-server was up
for a median of 17 s per start, and each start cost a median of 24 s (queue and load). With jobs always
waiting, one cycle is then about 120 + 24 s: at most 6-7 starts in those 15 minutes instead of 11. With 60 s it would
be 11 again (estimates, not measured). Other
ComfyUI jobs that day took a median of 4 s, 14 s at the 75th percentile, and 347 s at most.

### A lease prompt that lost its lane

When `POST /prompt` times out, or a start fails later, the lane looks for its lease id in `GET /queue` and deletes the
prompt, or releases the lease if it is already running. It keeps looking for 60 s, because the prompt can enter the
queue after the timeout. If all of that fails, the node gives the GPU back after 60 s without a heartbeat.
On SIGTERM the lane stops llama-server first and then removes its leases (about 10 s at most for the leases). If ComfyUI
restarts or its queue is cleared while a request waits, the request gets a 503.

Checked on the real ComfyUI and GPU (2026-12-31, two runs, `LANE_HOLD_MAX_S=45`): a one-off yielded after 4 s, chats
12 s apart were not cut with a job pending, and a steady conversation yielded after 45 s; its next chat took 7-8 s
(new lease and load). With `POST /prompt` delayed by a proxy, both a late answer and a late prompt were released within 2 s of
being found.

### Start-up time: page cache prefetch

llama.cpp's mmap load reads a cold model through page faults, at ~0.5 GB/s on WSL2; parallel reads reach ~2 GB/s.
So the lane reads the model, drafter, and projector (19.2 GB) into the page cache with 4 threads (`LANE_PREFETCH`,
0: off) from the moment it asks for the lease, and checks again when the lease is granted, because part of it can be
evicted during a long wait. Chunks already cached are skipped (`mincore`).

Seconds from the grant to `/health` (each run listed; CPU under 30 % busy before the run):

| | cold | warm |
|---|---|---|
| mmap, no prefetch (before) | 60.7, 105.1 | 4.9 |
| **mmap + prefetch (default)** | **11.0, 10.5** | **5.0** |
| `--load-mode dio` | 11.0, 12.0 | 10.1, 11.5 |

`benchmarks/rtx4090/cold_start_bench.py`, 2026-12-31, stopped after 11 of 18 runs (one of them is marked invalid in the
raw data). With the CPU saturated by a video render, one prefetch start took 49 s.

### Pictures: the vision profile

The projector (1.9B parameters) takes about a minute per picture on the CPU and 0.6 s on the GPU, but beside the
64k context it does not fit in 24 GB. So the lane runs llama-server in one of two profiles (`LANE_VISION_CTX`,
default 49152; 0: always on the CPU):

- **text**: 64k context, projector on the CPU.
- **vision**: 48k context, projector on the GPU. A request with a picture switches to it if its context fits (an
  estimate, with room for the reply). If it does not fit, it runs in text, on the CPU. If the estimate was too low
  and llama-server refuses the prompt, the lane runs it again in text.

A switch waits for the requests in flight, keeps the ComfyUI lease, and takes about 5 s. Vision also serves text
requests until one does not fit. Both profiles load the same files, so cached contexts carry over through the disk tier
(12,362 of 13,415 tokens reused in the test). Vision is not used when other programs hold over 2300 MiB of VRAM,
measured by the node when it grants the lease; the profile of a start is chosen then (housho-j1d).

One picture, 1185 prompt tokens, time to the first token (2026-12-31, three pictures per row):

| Projector | Context | Time | Text generation | VRAM peak |
|---|---|---|---|---|
| CPU, 4 threads (text profile) | 64k | 62-63 s | 131 tok/s | 22.5 GB |
| CPU, 8 threads | 64k | 40-41 s | 128 | 22.5 GB |
| CPU, 4 threads, `--image-max-tokens 512` | 64k | 26 s | 132 | 22.5 GB |
| GPU | 64k | 9.5-10.1 s | 115 (VRAM full) | 24.0 GB |
| **GPU (vision profile)** | **48k** | **0.6-0.7 s** | 133 | 23.2 GB |

### Patched llama.cpp (housho-xek)

Stock `a730967` aborts (`pos_min == -1, but n_past > 0`) and fails every request in flight when a new request copies
its prompt start from a slot that no longer has those cells in the sliding-window cache. `--swa-full` only sizes that
cache: a context restored from disk has just its last ~2048 positions, and older cells are reused. The patch
(`patches/llama.cpp-a730967-share-prompt-swa.patch`) copies only when the donor still has the whole window; if not, the
new request evaluates the shared part itself (3.5k tokens: about 1.3 s). The service runs the patched build:

```
git -C ~/workspace/llama.cpp worktree add -b housho-xek ~/workspace/llama.cpp-xek a730967
cd ~/workspace/llama.cpp-xek && git apply ~/workspace/housho/patches/llama.cpp-a730967-share-prompt-swa.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc && cmake --build build -j 7 --target llama-server
```

`benchmarks/rtx4090/kv_restore_crash.py` reproduces it (2026-12-31): stock crashed in 2/2 `idle:late`, 1/1
`vision:late`, 1/1 `vision:short`, and 1/1 `none:full`; patched, 0 crashes in 6 trials of the same kinds.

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

## Team use case (`usecase_team.py`, 4 requests from 4 people)

| | 4 requests one by one | 4 at once |
|---|---|---|
| housho-serve native | 85.9 s | 36.3 s |
| llama-server + DFlash, default settings | 36.3 s | 17.5 s |
| **housho-gate + tuned llama-server** | **33.8 s** | **14.4 s** |

Answers: [benchmarks/rtx4090/gate/usecase_team_gate.md](../benchmarks/rtx4090/gate/usecase_team_gate.md) (not checked by hand
this time).

## Agent sessions

`scripts/housho_gate_agent.py` speaks housho-serve's harness protocol (`POST /v1/sessions`, `GET .../next`,
`POST .../result`, `GET`, `POST .../stop`, `DELETE`), so `benchmarks/harness/housho_client.py` and
`run_local_task.py` work unchanged. The agent has housho's tools with the same names, descriptions and parameters
(read_file, write_file, edit_file, delete_file, list_dir, run, run_background, set_notes; with `agents` != 1 also
fork, spawn, join, yield, cancel). Every file operation is a shell command relayed to the harness, as in
housho-serve's remote workspace. A fork worker starts with its lead's messages and the same tool list, so its prompt
is copied from the lead's slot instead of evaluated. Over `context_budget` (48k tokens) old tool outputs become
stubs and the notes are repeated.

Not ported (housho-serve only): memory tools (`mem_*`), the experience archive, thought forks and BTF, adaptive and
dynamic thinking budgets, file ownership between workers, branch sandboxes, ledger files. A session that asks for
them runs without them and lists them in `result.unsupported_options`.

Task: an inventory module and a Markdown report with unittest tests in a `python:3.12-slim` container without
network (`benchmarks/rtx4090/agent/task_inventory.txt`), judged by a hidden check (`check_inventory.py`).
Reasoning `xhigh` (housho's default for Muse Glimmer), one run each:

| | status, hidden check | wall | turns | generated tokens |
|---|---|---|---|---|
| native, agents 1 | done, pass | 112.6 s | 6 | 4,035 |
| native, agents 3 | done, pass | 147.2 s | 7 | 5,140 |
| **gate, agents 1** | done, pass | **37.0 s** | 7 | 5,294 |
| gate, agents 3 | done, pass | 38.5 s | 8 | 5,486 |
| **gate, agents 3, told to fork** | done, pass | **29.5 s** | 6 | 5,600 |

With agents 3 the model did the small task itself (as the prompt advises for small or coupled work). Told to fork,
it forked 2 workers: they evaluated 2.5k prompt tokens and took 48.9k from the lead's context (2 slot copies in the
llama-server log). Draft acceptance in the agent runs: 0.54-0.58.

## Live view and warm

![live view on llama.cpp](gate-live-ui.png)

`http://<host>:20561/ui` is housho-serve's live page (read from `src/server/live_ui.inc` at start, so both stay the
same). `scripts/housho_gate_live.py` builds `/v1/live` and the page's `/v1/stats` fields from llama-server's `/slots`
(busy or not, tokens in the slot, tokens generated, task id) and `/metrics` (prompt tokens per batch, generated
tokens per finished task, `llama_decode()` calls as steps; the serve script passes `--metrics`), GPU numbers from
`nvidia-smi`, and the gateway's own requests (owner, start, time to first token). One cell is one slot; an idle slot
that keeps a context is "保持". The gateway streams its agents' model calls and asks for `return_progress` on streamed
chat requests, so prefill progress and the text being written show for those (the progress chunks are not relayed
unless the client asked for them). Requests are matched to slots by order (llama-server numbers tasks in arrival
order); requests sent to llama-server directly can shift this. There is no "memory wait" or "shared-prefix wait"
state: llama-server does not report them.

`"warm": true` (housho-code sends it when it resumes or takes over a session): the messages end with an assistant
message; the gateway renders them followed by two different user turns (`/apply-template`), and evaluates what both
start with (the text the next request starts with) with `/completion`, `n_predict` 0. Measured (one run): 8,005
tokens warmed in 2.25 s; the next turn evaluated 9 tokens, reused 8,005, first token 0.03 s. The same warm request
again answers `{"warm": "already"}` at once.

## Chat page

`/` (and `/chat`) is a chat page (`scripts/housho_gate_chat.html`, no dependencies): one HOUSHO session per
conversation, so a follow-up continues in the slot; streamed answer with the reasoning folded; reasoning strength;
stop (`/v1/chat/cancel`); the `housho` block under each answer (new / continued, tokens evaluated and reused, time
to first token, tok/s). Conversations are kept in the browser (localStorage). With
`WEB_PORT=20560 scripts/serve_llamacpp_rtx4090.sh 20561` the workspace's web preview opens it; all its requests
are relative, so it works under a path prefix.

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
- With `--cache-disk`, llama-server writes its RAM cache to disk when it stops (several GB): the port stays in use
  for a while after the process is signalled. Wait for it before starting another server on that port
  (`run_agent_compare.sh` does). housho-serve used to exit with status 0 and no message when its port was taken; it
  now says `cannot listen on ...` and exits with 1.
