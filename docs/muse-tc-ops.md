# HOUSHO Production Operations & Rollback Criteria (`HOUSHO_MUSE_ATTN=tc`)

Applies to production `housho-serve` instances running `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` on `tsuginosuke` (commit `3f7a763`+):
- **`:8400` (GPU 7)**: `housho-code` / agent sessions (`--session-dir /mnt/ssd/zelpm/data/housho-sessions`, co-resident with Haru)
- **`:8402` (GPU 6)**: ZELPM live website (`--session-dir /mnt/ssd/zelpm/data/housho-sessions-site`, `HOUSHO_LIVE_HIDE_TEXT=1`, owner: 灯さん)

## 1. Live Production Telemetry Time-Series (`scripts/monitor_muse_tc.py`)

Automated snapshots logged to `/mnt/ssd/zelpm/data/logs/muse-tc-monitor.jsonl` via `python3 /mnt/raid6/housho-main/scripts/monitor_muse_tc.py`:

| Snapshot (UTC) | Port (Role) | Uptime | Reqs (`Cancel`) | Prefill (`tok/s`) | Pure Decode (`ms/step`) | TTFT mean / max | `def / wait / evict` | VRAM proc / peak (`free`) | Rollback Alerts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2026-12-29T21:48Z` | `:8400` (`housho-code`) | `0.5h` | `6` (`0`) | `1,838` (`~28.4K × 4` conc) | `21.56` | `— / 64.34 s` | `0 / 0 / 0` | `30,260 / 30,260 MiB` (`25.3 GiB`) | `[]` |
| `2026-12-29T21:48Z` | `:8402` (`zelpm-site`) | `0.5h` | `43` (`0`) | `4,158` | `21.19` | `1.46 / 11.72 s` | `0 / 0 / 0` | `30,262 / 30,262 MiB` (`50.9 GiB`) | `[]` |
| `2026-12-30T01:14Z` | `:8400` (`housho-code`) | `3.92h` | `26` (`0`) | `1,755` | `21.63` | `11.55 / 64.34 s` | `0 / 0 / 0` | `30,260 / 30,260 MiB` (`25.3 GiB`) | `[]` |
| `2026-12-30T01:14Z` | `:8402` (`zelpm-site`) | `3.92h` | `57` (`0`) | `3,882` | `21.20` | `1.92 / 11.72 s` | `1 / 0 / 0` | `30,262 / 30,262 MiB` (`50.9 GiB`) | `[]` |
| **`2026-12-30T07:15Z`** | **`:8400` (`housho-code`)** | **`9.94h`** | **`332` (`0`)** | **`2,353`** | **`21.85`** | **`2.05 / 162.92 s`** | **`0 / 0 / 0`** | **`30,262 / 30,262 MiB` (`25.3 GiB`)** | **`[]`** |
| **`2026-12-30T07:15Z`** | **`:8402` (`zelpm-site`)** | **`9.94h`** | **`88` (`0`)** | **`4,055`** | **`21.23`** | **`1.39 / 11.72 s`** | **`1 / 0 / 0`** | **`30,262 / 30,262 MiB` (`50.9 GiB`)** | **`[]`** |

- **10-hour summary**: **`420` real production requests (`332 + 88`)**, **`0` errors/cancellations**, **`0` evictions**, **`0` `mem_waits`**, **`0` rollback alerts**. Note `:8402` recorded `mem_defers=1` briefly at `contexts=20` (slot cap `24 - 4 = 20`) with `0` waits/evictions; VRAM stayed completely flat (`30,262 MiB` peak == current, saving ~`260 MiB` vs old `fast`'s `272 MiB` score workspace).
- **Long-context stress (`:8400`, `~28.4K` tokens/req × 4 concurrent = `~113.6K` prompt tokens)**: `4/4 OK` (`66.53 s` wall), GPU 7 VRAM grew by only `+2 MiB` (`g_tc` partial buffer), `2,089` local ring-KV pages recycled cleanly.

## 2. JSON & Tool-Call Parse Success Rate A/B (`fast` vs `tc`, Staging `:8404`, `max_tokens=1024`)

Evaluated 24 diverse prompts (12 strict EN/JA JSON extraction + 12 OpenAI `tools` function calls, half short & half `~2.2K` context, 4-way concurrent, `temperature=0.0`) on the exact production `housho-serve` binary via `run_llm.sh`:

| Task Suite (`n=12` each) | `fast` Parse / Schema | `tc` Parse / Schema | Delta vs `+3 pp` Criterion | Wall Time (`fast` → `tc`) |
|---|---|---|---|---|
| **JSON Extraction** | `12/12` (`100.0%`) / `12/12` (`100.0%`) | `12/12` (`100.0%`) / `12/12` (`100.0%`) | **`+0.0 pp`** (PASS) | `191.56 s → 156.95 s` (**`1.22×`**) |
| **OpenAI Tool Calls** | `6/12` (`50.0%`) / `6/12` (`50.0%`) | `6/12` (`50.0%`) / `6/12` (`50.0%`) | **`+0.0 pp`** (PASS) | *(same 24-prompt run)* |

- **Exact output string/tool-call agreement**: **`22 / 24` (`91.7%`)**; generation breakdown: `fast` `{reasoning: 12,122, tool_call: 487, visible: 585}` vs `tc` `{reasoning: 11,858, tool_call: 487, visible: 534}` (**identical `487` tool-call tokens**).

## 3. Pre-Agreed Rollback Criteria (Revert to `HOUSHO_MUSE_ATTN=fast` Immediately)

Execute rollback **immediately without waiting for approval** if ANY of the following triggers fires:

| Category | Rollback Trigger Threshold | Verification / Comparison |
|---|---|---|
| **1. CUDA / HTTP Error Rate** | Any CUDA runtime / illegal memory / OOM error (`>= 1`), OR HTTP 5xx / internal timeout error rate **`>= 1%` over any 5-minute window** (or `>= 3` consecutive server failures) | Check `/mnt/ssd/zelpm/data/logs/housho-{8400,8402}.log` and `/v1/stats` |
| **2. Output / Tool-Call Anomaly** | Any `NaN`/empty/garbled output, unexpected repetition loop, OR JSON/tool-call parse failure rate **`>= +3 pp` above baseline** confirmed reproducible under `tc` and absent under `HOUSHO_MUSE_ATTN=fast` | Replay failing prompt with `HOUSHO_MUSE_ATTN=fast` |
| **3. Latency Regression** | P95 TTFT or P95 inter-token latency **worse by `>= 20%`** vs `fast` baseline over a 10-minute window at comparable load/context | Compare `/v1/stats` `ttft_hist` / `pure_decode_step_s` |
| **4. VRAM / Session Pressure** | `mem_defers > 0` (sustained) or `mem_waits > 0` or unexpected `evictions > 0` under `<= 20` sessions, OR GPU free VRAM drops below **`2.0 GiB`** (protecting co-resident Haru on GPU 7) | Check `nvidia-smi` and `scripts/monitor_muse_tc.py` |

## 4. Rehearsed Instant Rollback Procedure (PID-File Based)

> **Rehearsal fix (2026-12-30):** Live rehearsal on staging `:8404` caught a bug in the earlier `pgrep -f` command — `pgrep -f` can match the operator's own shell wrapper and self-terminate before restarting the server. Always use the PID file written by `run_llm.sh` (`/mnt/ssd/zelpm/data/housho-<PORT>.pid`), wait with a `kill -0` loop, and verify `HOUSHO_MUSE_ATTN=fast` in `/proc/$NEW_PID/environ`. Rehearsed total rollback downtime: **`8 s`** (`2 s` SIGTERM exit + `6–8 s` ready).

```bash
# Example A: rollback :8402 (ZELPM site, GPU 6) to old `fast` attention kernel
PID=$(cat /mnt/ssd/zelpm/data/housho-8402.pid)
kill -TERM "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8402 LLM_GPU=6 LLM_HIDE_TEXT=1 \
  LLM_SESSION_DIR=/mnt/ssd/zelpm/data/housho-sessions-site \
  LLM_DATA=/mnt/ssd/zelpm/data/housho-site \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:8402/v1/models >/dev/null && break; sleep 1; done
NEW_PID=$(cat /mnt/ssd/zelpm/data/housho-8402.pid)
tr '\0' '\n' < "/proc/$NEW_PID/environ" | grep '^HOUSHO_MUSE_ATTN='

# Example B: rollback :8400 (housho-code, GPU 7) to old `fast` attention kernel
PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
kill -TERM "$PID"
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
setsid env HOUSHO_MUSE_ATTN=fast LLM_PORT=8400 LLM_GPU=7 LLM_HIDE_TEXT=0 \
  /mnt/ssd/zelpm/scripts/run_llm.sh </dev/null >/dev/null 2>&1 &
for i in $(seq 1 40); do curl -s -m 2 http://127.0.0.1:8400/v1/models >/dev/null && break; sleep 1; done
NEW_PID=$(cat /mnt/ssd/zelpm/data/housho-8400.pid)
tr '\0' '\n' < "/proc/$NEW_PID/environ" | grep '^HOUSHO_MUSE_ATTN='
```

*(Full binary fallback is also preserved at `/mnt/raid6/housho-main/build-native/housho-serve.pre-tc.bak`.)*
