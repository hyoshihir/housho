# HOUSHO Production Operations & Rollback Criteria (`HOUSHO_MUSE_ATTN=tc`)

Applies to production `housho-serve` instances running `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` on `tsuginosuke` (commit `3f7a763`+):
- **`:8400` (GPU 7)**: `housho-code` / agent sessions (`--session-dir /mnt/ssd/zelpm/data/housho-sessions`, co-resident with Haru)
- **`:8402` (GPU 6)**: ZELPM live website (`--session-dir /mnt/ssd/zelpm/data/housho-sessions-site`, `HOUSHO_LIVE_HIDE_TEXT=1`, owner: 灯さん)

## 1. Post-Cutover Live Verification (2026-12-29 21:46Z)

### Long-Context (`~28.4K` tokens/req) & 4-Way Concurrent Live HTTP Test (`:8400`, GPU 7)
- **Single `~28.4K`-token prompt + 96 decode tokens**: `1/1 OK`, `16.94 s` wall (~`1,950 tok/s` prefill vs ~`850–1,000 tok/s` on old `fast`).
- **4-way concurrent `~28.4K`-token prompts (`~113.6K` prompt tokens simultaneously)**: **`4/4 OK` (`0%` error rate)** in `66.53 s` wall.
- **Aggregate `/v1/stats` (`:8400`, 145,483 prefill tokens across 140 prefill-only steps)**:
  - Sustained live prefill: **`1,838 tok/s`** (`145,483 / 79.17 s`), pure decode (`253` steps at `ctx ~ 28.4K`): **`21.56 ms/step`** mean.
  - **VRAM & Workspace Pressure**: GPU 7 used `55,863 → 55,865 MiB` (**`+2 MiB` peak delta** for `g_tc` partial buffer; `gpu_process_used == gpu_peak_process_used == 30,260 MiB`; `25,288 MiB` free for Haru). `mem_defers=0`, `mem_waits=0`, `kv_compute_stalls=0`, `evictions=0`, `pages_dropped=0`, ring KV recycled `2,089` local pages cleanly.
  - **Why `tc` uses LESS VRAM than `fast`**: `fast` allocated a `272 MiB` score workspace (`g_ws.S`), whereas `tc` allocates only `T × n_head × S × (128+2) × 4 B` (`<= 4 MiB` even at `B=64, ctx=1M`), saving ~`260 MiB` on `:8402` (`30,277 MiB` vs `30,536 MiB` pre-upgrade).

### Live ZELPM Production Traffic (`:8402`, GPU 6, first ~30 min after cutover)
- **43 / 43 requests OK** (`cancelled=0`, `15` active sessions, `56,905` prefill tokens, `203,154` reused context tokens, `3,721` generated tokens: `1,218` reasoning / `1,230` tool calls / `1,273` visible).
- Mean TTFT: **`1.46 s`** (`ttft_max = 11.72 s`), pure decode (`1,628` steps): **`21.19 ms/step`** mean.
- `mem_defers=0`, `mem_waits=0`, `kv_compute_stalls=0`, `evictions=0`, `gpu_process_used == gpu_peak_process_used == 30,262 MiB` (`50,875 MiB` free on GPU 6).

## 2. Pre-Agreed Rollback Criteria (Revert to `HOUSHO_MUSE_ATTN=fast` Immediately)

Execute rollback **immediately without waiting for approval** if ANY of the following triggers fires:

| Category | Rollback Trigger Threshold | Verification / Comparison |
|---|---|---|
| **1. CUDA / HTTP Error Rate** | Any CUDA runtime / illegal memory / OOM error (`>= 1`), OR HTTP 5xx / internal timeout error rate **`>= 1%` over any 5-minute window** (or `>= 3` consecutive server failures) | Check `/mnt/ssd/zelpm/data/logs/housho-{8400,8402}.log` and `/v1/stats` |
| **2. Output / Tool-Call Anomaly** | Any `NaN`/empty/garbled output, unexpected repetition loop, OR JSON/tool-call parse failure rate **`>= +3 pp` above baseline** confirmed reproducible under `tc` and absent under `HOUSHO_MUSE_ATTN=fast` | Replay failing prompt with `HOUSHO_MUSE_ATTN=fast` |
| **3. Latency Regression** | P95 TTFT or P95 inter-token latency **worse by `>= 20%`** vs `fast` baseline over a 10-minute window at comparable load/context | Compare `/v1/stats` `ttft_hist` / `pure_decode_step_s` |
| **4. VRAM / Session Pressure** | `mem_defers > 0` or `mem_waits > 0` or unexpected `evictions > 0` under `<= 20` sessions, OR GPU free VRAM drops below **`2.0 GiB`** (protecting co-resident Haru on GPU 7) | Check `nvidia-smi` and `/v1/stats` `memory` / `agent_tiers` |

## 3. Instant 1-Command Rollback Procedure

No rebuild is required. Set `HOUSHO_MUSE_ATTN=fast` and restart the affected port via `/mnt/ssd/zelpm/scripts/run_llm.sh`:

```bash
# Example: rollback :8402 (ZELPM site, GPU 6) to old `fast` attention kernel
kill -TERM $(pgrep -f "[h]ousho-serve.*--port 8402")
sleep 3
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8402 LLM_GPU=6 LLM_HIDE_TEXT=1 \
  LLM_SESSION_DIR=/mnt/ssd/zelpm/data/housho-sessions-site \
  LLM_DATA=/mnt/ssd/zelpm/data/housho-site \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &

# Example: rollback :8400 (housho-code, GPU 7) to old `fast` attention kernel
kill -TERM $(pgrep -f "[h]ousho-serve.*--port 8400")
sleep 3
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8400 LLM_GPU=7 LLM_HIDE_TEXT=0 \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
```

*(Full binary fallback is also preserved at `/mnt/raid6/housho-main/build-native/housho-serve.pre-tc.bak`.)*

## Site load measurements after the tc kernels (zelpm `scripts/load_test.py`, :8402 on GPU 6, 2026-12-29/30)

Conditions: Muse-Glimmer 30B Q4_K, 1M-context settings, no kc_probe on the GPU unless stated, `--seqs 24 --snapshots 4`, visitors simulated in-process with 6-12 s think time. First word = time to the first spoken word.

| `--levels` / `--turns` | runs | first word median / p90 |
|---|---|---|
| 8 / 2 | 4 (warm) | 3.7-4.0 / 5.1-8.3 s |
| 8 / 2, first run after restart or a long idle | 2 | 15.0-15.1 / 21.0-22.5 s |
| 1 / 3 | 2 | 6.0 / 5.4 s |
| 4 / 3 | 2 | 7.5-8.4 / 13.4-15.0 s |
| 8 / 3 | 2 | 8.9-9.7 / 14.3-14.8 s |

Against the rollback criteria: (A) no errors, (D) no memory waits or evictions seen. (C) is not decided: the old-kernel run with the same conditions (8 / 2, no kc_probe) was 5.7-6.2 / 7.5-12.8 s, so the new kernels are faster, not slower. The first request after a restart or a long idle period is slow (about 15 s, cause not isolated); warm up the server (zelpm gateway does) before comparing.
