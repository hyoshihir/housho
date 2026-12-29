# P1 Extension Design Memo: GQA 4:1 / 8:1 M-Packing & Correctness-First Verification Plan

## 1. Background & Architectural Constraint

The production P1 decode kernel `k_attn_decode_gqa<FULL>` in `src/native/cuda/glimmer_gpu.cu` exploits Muse Glimmer 1.5 30B's exact `GQA = NH / NKV = 32 / 2 = 16` ratio:

- Each CTA (`4 warps = 128 threads`, `36 KiB` XOR-swizzled SMEM, `0 B` register spills) holds `Q[16][128]` in registers for all 16 query heads sharing 1 KV head, streams `BN = 64` KV vectors once via `cp.async`, and computes `Q@K^T` and `P@V` using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
- Because `GQA = 16` equals the Tensor Core `M = 16` tile height, all 16 M-rows are 100% utilized on a single token with a 16× reduction in KV cache DRAM traffic.

Other mainstream architectures have smaller GQA ratios:
- **GQA = 8:1**: Llama3-70B (`NH=64, NKV=8, HD=128`), Llama3-8B (`32/4, HD=128`), Qwen2.5-72B (`64/8, HD=128`)
- **GQA = 4:1**: Mistral-24B (`32/8, HD=128`), Llama3.1-405B (`128/8 → 16:1`, already exact)
- **GQA = 5:1 / 2:1**: Qwen2.5-32B (`40/8`), Gemma2-9B/27B (`16/8` or `32/16`, `HD=256`)

## 2. Two Distinct Decode Regimes & Exact `mma.m16n8k16` M-Packing Design

### Regime A: Independent-Sequence Decode (Distinct KV Caches per Batch Item)
When `B` sequences in a decode batch have **independent KV caches**, packing multiple tokens into the same `M = 16` tile cannot share a single `sK`/`sV` tile in SMEM (each sequence needs its own KV vectors).

- **Roofline observation:** Long-context decode attention is overwhelmingly **memory-bandwidth bound**, not Tensor Core compute bound. Even at `GQA = 4:1` or `8:1`, arithmetic intensity of `Q@K^T + P@V` is only `~4–8 FLOPs/byte` vs A100's BF16 ridge point (`~161 FLOPs/byte`) and GB10's ridge point (`>300 FLOPs/byte`).
- **Design (Phase 1 — Padded-M Template `k_attn_decode_gqa<FULL, GQA, HD>`):**
  - Parameterize `GQA ∈ {4, 8, 16}` (compile-time template) with the exact same `mma.m16n8k16` instruction and `36 KiB` SMEM layout.
  - Populate active rows `0 <= m < GQA` from `Q`, zero-fill padded rows `GQA <= m < 16` during register load, and guard final output writes and `pacc`/`pml` stores with `if (m < GQA)`.
  - **Bandwidth gain:** Still achieves the full **8× KV DRAM reduction** (`GQA=8:1`) and **4× KV DRAM reduction** (`GQA=4:1`) with zero extra SMEM and zero cross-sequence synchronization.
  - **Register optimization for `GQA <= 8`:** In `mma.m16n8k16`, lane `g = lane_id / 4` owns `(m0 = g, m1 = g + 8)`. When `GQA <= 8`, `m1 >= 8` is purely padding, so the online softmax state (`mi`, `li`), `P` rescale, and warp-reduction SMEM writes only execute for `m0` (halving softmax scalar ops and `pacc`/`pml` traffic!).

### Regime B: Shared-Prefix Multi-Token Decode (HOUSHO Thought Fork / Speculative Decode / Beam Search)
When `T_pack = 16 / GQA` query tokens (`T_pack = 2` for `8:1`, `T_pack = 4` for `4:1`) attend to the **same shared KV prefix** (e.g., forked agent branches sharing an ancestor KV page, or speculative draft verification tokens):

- **Exact M-Row Packing:** Pack `T_pack` tokens sharing `(seq_prefix, kv_head)` into `M = 16`:
  - `row m = t * GQA + q_sub`, where `t = m / GQA ∈ [0, T_pack)` and `q_sub = m % GQA`.
  - For **`GQA = 8:1` (`T_pack = 2`)**: lane `g = lane_id / 4` naturally maps `m0 = g` → `(token 0, head g)` and `m1 = g + 8` → `(token 1, head g)`. No lane shuffling is required; `m0` and `m1` already maintain independent `(m_i, l_i, O_i)` accumulators!
  - For **`GQA = 4:1` (`T_pack = 4`)**: `m0 = g` maps to `token (g / 4), head (g % 4)` (tokens 0 & 1) and `m1 = g + 8` maps to `token (2 + g / 4), head (g % 4)` (tokens 2 & 3).
- **Per-Row Causal / Tree Masking:** Each packed token `t` carries its own `pos[t]` (and optional tree/SWA mask bitmask `mask[t]` for the trailing `T_pack` self-positions), applied per `(m0, m1)` before `expf` in the `Q@K^T` epilogue:
  - Shared prefix keys `j <= shared_end` are unmasked for all `T_pack` tokens (or clipped per-row by SWA `j >= pos[t] - WIN + 1`).
  - Trailing branch/draft keys `j > shared_end` are masked per `(t, j)` using a 32-bit causal/tree mask word.
- **Bandwidth gain:** Achieves the full **16× KV DRAM reduction** over the shared prefix even on `GQA = 4:1` or `8:1` models, with `0 B` additional SMEM (`36 KiB`).
- **CUDA Graph compatibility:** `d_pack_seq[cta]` and `d_pack_pos[cta][T_pack]` live in pre-allocated device buffers (same pattern as `d_pos`/`d_seq`), keeping launch topology constant for CUDA Graph capture.

### Summary Comparison

| Regime / Option | Target GQA | KV DRAM Reduction | Extra SMEM | Requires Shared Prefix? | Implementation Order |
|---|---|---:|---:|---|---|
| Existing P1 (`Glimmer`) | `16:1` | `16×` | `0 B` | No | Implemented |
| **Phase 1: Padded-M (`GQA <= 8`)** | `4:1`, `8:1` | `4×` / `8×` | `0 B` | No (any batch) | **1st (lowest risk)** |
| **Phase 2: Shared-Prefix M-Pack** | `4:1` (`T=4`), `8:1` (`T=2`) | `16×` | `0 B` | Yes (fork / spec-decode) | **2nd (after Phase 1)** |

*(Note: Models with `HD=256` such as Gemma2-9B/27B additionally require doubling the K-dimension loop from `8` to `16` MMA steps and halving `BN` from `64` to `32` to fit within GB10's `100 KiB` SMEM limit.)*

## 3. Correctness-First Verification Plan (Gate Before Any Benchmarking)

No speed claim or default enablement is permitted until **all 6 verification stages pass** on both A100 (`sm_80`) and GX10 (`sm_121`):

1. **Independent CPU FP64 Reference (`tests/glimmer_attn_check.cpp` extension):**
   - Generalize `cpu_attn_ref` to accept runtime `(NH, NKV, HD, WIN)` and per-token causal/tree masks.
   - Verify scalar GPU reference matches CPU FP64 (`rel L2 < 1e-4` in FP32-Q path) before comparing P1.
2. **Phase 1 Padded-M Boundary Suite (`GQA ∈ {4, 8, 16}`, Full-Attn & SWA-1024 separated):**
   - Cases per `(GQA, FULL/SWA)`: `B ∈ {1, 4, 16, 32}`, `ctx ∈ {0, 1, 31, 32, 100, 1023, 1024, 1535, 3000}`, plus heterogeneous per-sequence `pos` (`0..3000`) in one batch.
   - **Padding isolation sentinel test:** Fill output buffer with non-zero canary bit patterns outside `0..GQA-1` and verify zero writes occur past `NH * HD` (catching any unguarded `m >= GQA` store).
3. **Phase 2 Shared-Prefix M-Packing Mask Suite (`T_pack ∈ {2, 4}`):**
   - Test identical `pos` across packed tokens, staggered `pos` (`pos[t] = base + t`, speculative draft), branching tree masks (HOUSHO Thought Fork where tokens 0..3 share `0..P-1` and diverge at `P..P+3`), and partial packs (`active_T < T_pack`, e.g., 3 active branches in a `4:1` pack).
   - Explicitly test SWA-1024 boundary straddling where `pos[0] = 1023` (unclipped) and `pos[1] = 1024` (clipped) reside inside the **same `M=16` tile**.
4. **Numerical & Determinism Acceptance Criteria:**
   - `NaN/Inf = 0` across all cases.
   - Run-to-run bitwise determinism `det_diff = 0` across repeated launches with identical inputs.
   - Worst-case `rel L2 < 5.0e-3` vs both scalar FP32 reference and CPU FP64 reference (matching existing `GQA=16:1` bound `~2.7e-3`).
   - `ptxas -v`: `0 B` stack frame / spill stores / spill loads on both `sm_80` and `sm_121`.
5. **CUDA Graph Capture & Replay Test:**
   - Capture decode step with `cudaStreamBeginCapture`, replay with mutated `d_pos`/`d_seq` (crossing `ctx=1023→1024` and ring wrap), and verify bitwise match against eager execution.
6. **Empirical Gate Calibration (Only After Stages 1–5 Pass):**
   - Run 11-rep interleaved `[IQR]` sweep over `(B, ctx)` separately for `GQA=4:1` and `GQA=8:1` on idle A100, shared A100, and idle GX10 (since smaller `GQA` reduces KV savings from `16×` to `4×–8×`, the scalar→GQA crossover will shift higher than `GQA=16:1`), lock measured points into a mechanical gate regression test, and document foregone idle-GPU savings transparently.
