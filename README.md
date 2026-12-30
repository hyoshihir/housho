# HOUSHO (鳳翔)

A single-process, native runtime for LLM agents: one model instance on one GPU, one inference scheduler, an agent
runtime that owns the agents' state, and no external inference server. The goal is not tokens per second for
their own sake: it is to get more solved tasks out of the *same* model weights through the system around them
(context that does not thrash, cheap forks of a reasoning state, search guided by verification, memory of past
work). Speed is the means.

Model: Qwen3.8 Flash Next, GGUF UD-IQ4_XS, unmodified weights; Muse Glimmer 1.5 30B (BF16 / INT4). Hardware: NVIDIA A100 80GB (`sm_80`) and NVIDIA DGX Spark / GX10 (GB10 `sm_121`, ARM64 Grace, 121.63 GiB unified LPDDR5X).
Inference path: HOUSHO's own CUDA engine. No llama.cpp, GGML, PyTorch or vLLM in it; llama.cpp appears only as a
numerical reference in tests. The earlier llama.cpp-based backend is [history](docs/history-llamacpp-backend.md).

## NVIDIA DGX Spark (GX10 / GB10 `sm_121`) & A100 (`sm_80`) INT4 Optimization Results (2026-12-28)

Full hardware profile, kernel details (`k_dequant` 128-bit coalesced SMEM transpose, `ldmatrix.x4`, `group=128` fused `k_gemm_g128`, GB10 `KP=1` spill-free dispatch), and GX10 build instructions (`./scripts/build_gx10.sh`): [docs/gx10-port.md](docs/gx10-port.md).

**Measurement methodology & conditions (strictly separated by benchmark type):**
- **Full Glimmer 30B real projection shapes** (`52 layers + lm_head`, `FF=21504`, `V=262144`, **14.92 GB** INT4 weights): **11 interleaved repetitions** per `n` with cold L2 flush (`64 MiB` on GB10 / `128 MiB` on A100), reporting **median `[p25–p75]` (IQR)** so `i4_gemm`, `cuBLAS` BF16 alone, and `k_dequant + cuBLAS` share identical GPU conditions.
- **GX10 (`gx10-b872`)**: NVIDIA GB10 (`sm_121`, 48 SMs, 100 KiB SMEM/SM, 24 MiB L2, 121.63 GiB unified LPDDR5X ~273 GB/s, CUDA 13.0.88), **idle (0% util before run, 28→38 °C, 2.41→2.59 GHz)**.
- **A100 (`tsuginosuke` GPU 6)**: NVIDIA A100 80GB PCIe (`sm_80`, 108 SMs, 164 KiB SMEM/SM, 40 MiB L2, 1,935 GB/s HBM2e, CUDA 12.9.86). **Note:** all 8 GPUs on `tsuginosuke` were actively serving other workloads during measurement; GPU 6 was shared (`90–100% util`, `1410 MHz`, `78 °C`, `295 W`), so absolute A100 times are conservative lower bounds on idle performance.

### 1. Full Glimmer 30B Real Projection Shapes (14.92 GB, 11-rep interleaved median `[IQR]`)

- **Coalesced `k_dequant` (14.92 GB INT4 → 57.14 GB BF16, 0 mismatches vs host decode):**
  - **A100**: `158.67 ms` (454 GB/s) → **`52.09 ms [52.04–53.23]` (1,382 GB/s, 3.05x faster)**
  - **GX10/GB10**: **`319.82 ms [316.55–321.57]` (225.1 GB/s, ~82% of 273 GB/s peak)**

| Tokens `n` | GX10 `i4_gemm` (full 14.92 GB) | A100 `i4_gemm` (full 14.92 GB) | A100 `deq+cuBLAS` | A100 `cuBLAS` BF16 only (same run) | A100 selected path |
|---:|---:|---:|---:|---:|---|
| 1 | `75.14 [74.93–75.69] ms` (**13.3 tok/s**) | `17.25 [17.20–17.31] ms` (**58.0 tok/s**) | `90.74 ms` (11.0) | `38.49 [38.43–40.69] ms` (26.0) | `i4_gemm` (**58.0 tok/s**) |
| 8 | `76.17 [75.98–76.25] ms` (**105.0 tok/s**) | `17.75 [17.69–17.76] ms` (**450.7 tok/s**) | `91.19 ms` (87.7) | `39.09 [38.88–39.69] ms` (204.7) | `i4_gemm` (**450.7 tok/s**) |
| 16 | `76.67 [76.49–76.81] ms` (**208.7 tok/s**) | `20.03 [19.92–20.08] ms` (**798.8 tok/s**) | `91.61 ms` (174.6) | `39.99 [39.46–41.48] ms` (400.1) | `i4_gemm` (**798.8 tok/s**) |
| 32 | `80.69 [80.55–80.92] ms` (**396.6 tok/s**) | `26.74 [26.68–26.74] ms` (**1,196.9 tok/s**) | `93.11 ms` (343.7) | `42.12 [42.07–42.12] ms` (759.7) | `i4_gemm` (**1,196.9 tok/s**) |
| **64** | `90.11 [89.68–90.84] ms` (**710.3 tok/s**) | **`39.95 [39.90–40.01] ms` (1,601.9 tok/s)** | `97.92 ms` (653.6) | `44.66 [42.56–44.75] ms` (1,433.0) | `i4_gemm` (**beats cuBLAS BF16 by +11.8%**, non-overlapping IQR) |
| **96** | `157.98 [157.44–158.60] ms` (607.7 tok/s) | **`68.01 [67.98–68.05] ms` (1,411.6 tok/s)** | `100.79 [100.34–100.85] ms` (952.5) | `47.41 ms` (2,024.8) | `i4_gemm` (+48.2% vs `deq+cuBLAS`) |
| **128** | `169.27 [168.73–170.73] ms` (**756.2 tok/s**) | **`81.14 [81.06–81.25] ms` (1,577.6 tok/s)** | `101.38 [101.26–101.45] ms` (1,262.6) | `48.20 ms` (2,655.6) | `i4_gemm` (+24.9% vs `deq+cuBLAS`; **2.55x** vs pre-opt 207.4 ms) |
| **160** | `238.29 [237.11–257.87] ms` (671.5 tok/s) | **`109.09 [108.68–109.14] ms` (1,466.6 tok/s)** | `119.92 [119.41–120.05] ms` (1,334.2) | `64.11 ms` (2,495.7) | `i4_gemm` (+9.9% vs `deq+cuBLAS`; crossover is `160→192`) |
| **192** | `250.89 [249.09–260.96] ms` (**765.3 tok/s**) | `122.68 [122.46–123.79] ms` (1,565.1) | **`120.64 [120.10–121.02] ms` (1,591.5 tok/s)** | `64.96 ms` (2,955.6) | `deq+cuBLAS` (threshold `160` switches cleanly here) |
| **256** | `328.95 [328.43–329.80] ms` (**778.2 tok/s**) | `157.27 [156.85–164.45] ms` (1,627.8) | **`117.01 [116.63–123.99] ms` (2,187.9 tok/s)** | `66.19 [66.03–68.57] ms` (3,867.7) | `deq+cuBLAS` (+34.4% vs fused; 57–79% shared GPU 6) |
| **384** | `516.54 [494.64–520.95] ms` (743.4 tok/s) | `247.10 [234.52–377.38] ms` (1,554.0) | **`142.80 [135.62–143.18] ms` (2,689.0 tok/s)** | `84.75 [84.64–89.61] ms` (4,531.0) | `deq+cuBLAS` (+73.0% vs fused; 57–79% shared GPU 6) |
| **512** | `649.34 [648.01–654.69] ms` (**788.5 tok/s**) | `327.36 [312.35–455.49] ms` (1,564.0) | **`167.47 [167.19–177.35] ms` (3,057.3 tok/s)** | `118.40 [116.17–123.73] ms` (4,324.3) | `deq+cuBLAS` (+95.5% vs fused; 1.66x vs pre-opt 277.9 ms) |

- **GX10 high-`n` crossover verification (`n=448..768`, 11-rep interleaved median `[IQR]`, idle GB10, full 14.92 GB shapes):**
  - `n=448`: fused `566.98 [565.71–569.40] ms` (790.1 tok/s) vs `deq+cuBLAS` `714.66 [709.38–735.24] ms` (626.9) — **fused +26.0%**
  - `n=512`: fused `649.34 [648.01–654.69] ms` (788.5 tok/s) vs `deq+cuBLAS` `716.66 [715.45–721.72] ms` (714.4) — **fused +10.4%**
  - `n=576`: fused `726.68 [725.48–732.99] ms` (792.6 tok/s) vs `deq+cuBLAS` `749.49 [744.04–754.85] ms` (768.5) — **fused +3.1%**
  - `n=640`: fused `806.18 [803.97–812.20] ms` (793.9 tok/s) vs `deq+cuBLAS` `814.04 [813.03–830.93] ms` (786.2) — **boundary (+1.0%)**
  - `n=768`: fused `966.24 [964.25–967.48] ms` (794.8 tok/s) vs `deq+cuBLAS` **`853.34 [850.54–864.49] ms` (900.0 tok/s)** — **`deq+cuBLAS` +13.2%**
  - This confirms GX10 default `HOUSHO_I4_DEQUANT_THRESHOLD=512` (the default `max_tokens` ceiling) stays on fused INT4 across all standard prefill steps and switches to `deq+cuBLAS` for larger custom chunks (`>=768`).
- **A100 `n=64..512` re-check (quieter shared GPU 6: 57–79% util, 66–68 °C, 11-rep median `[IQR]`):** confirms `n=64` fused `40.01 [39.96–40.07] ms` vs `cuBLAS` BF16 alone `42.81 [42.66–44.75] ms` (+7.0%, non-overlapping IQR), crossover cleanly at `n=160→192` (`104.52 vs 115.17 ms` at `n=160`; `117.95 vs 115.45 ms` at `n=192`), and `n=512` `deq+cuBLAS` at `167.47 [167.19–177.35] ms` (**3,057.3 tok/s**).

### 2. Standalone `glimmer_i4_check` (Compact Shapes: `FF=19968`, `V=202048`, Cold L2)

Kept strictly separate from the full 14.92 GB shapes above:
- **GX10 (`gx10-b872`, idle)**: `n=1: 59.54 ms (16.8 tok/s)`, `n=8: 58.24 ms (137.4 tok/s)`, `n=16: 58.69 ms (272.6 tok/s)`, `n=32: 63.37 ms (505.0 tok/s)`, **`n=64: 76.40 ms (837.7 tok/s)`** (vs initial port `128.97 ms`, **1.69x faster**; `rel L2 ~1e-7`, 0 mismatches, 0 B register spills).
- **A100 (`tsuginosuke` GPU 6, shared)**: `glimmer_i4_check` passes (`group=128` & `group=64`, `k_dequant` 0 mismatches, determinism 0 mismatches, `rel L2 9.7e-8`); single-run `n=64` ranged `45.16–69.68 ms` depending on background job load.

### 3. Generality Check: Qwen3.8 Matrix Shapes & `q8_dense`

- **INT4 kernel generality (`glimmer_i4.cu` tested on non-Glimmer Qwen3.8 shapes + non-64-multiple fallback):**
  Verified `10240×4096` (`qkv`), `4096×4096` (`o`), `12288×4096` (`ffn`), `4096×6144` (`down`), `151936×4096` (`lm_head`), and `3088×4096` (`out % 64 != 0` fallback) on **both A100 and GX10**: **0 mismatches** on `k_dequant` vs host decode (`1,181–1,378 GB/s` on A100; `195–230 GB/s` on GX10), **0 determinism mismatches**, `rel L2 = 7.9e-8..9.9e-8` (A100) / `1.1e-7..1.8e-7` (GX10). *(Note: Qwen3.8's native GGUF engine uses `dense.cu`/`moe.cu`; locally available Qwen3.8 GGUF files use custom quantization tensor types outside `housho`'s standard GGUF reader.)*
- **Qwen3.8 `q8_dense` on GX10 (`HOUSHO_Q8_SPLIT=8` → GB10 default `4`, 64 MiB L2 flush):**
  - `qkv` `10240×4096` (44.6 MB): `T=1`: 0.228 → **0.210 ms (+8.6%, 212.4 GB/s / ~78% theoretical peak)**; `T=16`: 0.245 → **0.231 ms (+6.1%)**.
  - `ffn` `12288×4096` (53.5 MB): `T=1`: 0.277 → **0.262 ms (+5.7%, 204.1 GB/s)**; `T=16`: 0.378 → **0.279 ms (+35.5%)**.

### 4. Clean-Checkout & End-to-End Verification (`Muse-Glimmer-1.5-30B` INT4 Checkpoint)

Verified from a **fresh `git clone --branch glimmer-native-port`** built for dual `sm_80;121` (CUDA 12.9.86) and run on `/mnt/raid6/models/Muse-Glimmer-1.5-30B` (`--int4`) on A100 GPU 6:
- **Standalone suite (clean checkout):** `test_experience` (12/12 PASS), `native_chat_template_test` (12/12 PASS), `glimmer_i4_check` (`group=128` & `64`, 0 mismatches, `rel L2 9.7e-8`, OK).
- **E2E prefill + decode consistency (clean checkout):** Greedy `argmax` token IDs match **identically (6/6)** between fused default (`HOUSHO_I4_DEQUANT_THRESHOLD=160`) and dequant+cuBLAS reference (`HOUSHO_I4_DEQUANT_THRESHOLD=64`) at `n=64` (`tok=272`), `n=128` (`tok=220`), `n=160` (`tok=91`), `n=192` (`tok=617`), `n=256` (`tok=27422`), `n=512` (`tok=198`), and decode `B=1, 16, 32, 64` (`tok=198`), with `0` determinism mismatches.
- **E2E speed (shared GPU 6):** Prefill `n=256` reached **`150.68 ms` (`1,698.9 tok/s`)**, decode `B=32` (`ctx=100`) reached **`32.80 [32.67–33.03] ms` (`975.7 tok/s`)** (vs idle baseline `35.7 ms / 898 tok/s` in [docs/glimmer-port.md](docs/glimmer-port.md)); shared-GPU contention caused variance on `B=16/64` (`24.2–44.7 ms` / `77.9–93.5 ms`), so idle-GPU E2E decode numbers should be re-recorded when an A100 frees up.

### 5. Follow-up Verification (2026-12-29): Cross-Arch Generality, 90s Thermal Stability, 2nd GPU Unit, `yata` Parallel Run & Non-GEMM Roofline

- **Cross-architecture & quantization generality (`group=128` & `group=64`) + bug fix & mechanical property test:** Testing **Llama3-70B**, **DeepSeek-V3/4**, **Mistral-24B**, and **Gemma2-odd** (`3088×2304`, `6192×4096`) exposed an `i4_alloc` vs `i4_gemm` dispatch contract mismatch (`in % 256 == 0 && in % 512 != 0` or `out % 32 != 0`). Fixed via `in512`/`out32`/`out64` guards, `out <= 0 || in <= 0` rejection, and explicit `m.out % (16 * R) == 0` assertions; added a mechanical boundary property test in `glimmer_i4_check` enumerating `16/32/64/128/256/512` boundaries (**96 accepted + 912 rejected shapes, 768 `i4_gemm` launches**: 0 dequant mismatches, 0 determinism mismatches, max `rel L2 = 9.55e-8` on both A100 and GX10).
- **P0 Implemented — Tiled Tensor Core Prefill FlashAttention-2 (`HOUSHO_GLIMMER_PREFILL_FA2`, default `1`):**
  - **Correctness locked first (`glimmer_attn_check`, Full-Attention 13L & SWA-1024 39L verified separately):** All **22 prefill boundary cases** (12 Full-Attn + 10 SWA-1024) pass on **both A100 and GX10** (`0` NaN/Inf, `0` determinism mismatches, worst `rel L2 = 2.78e-3` FULL / `2.90e-3` SWA, 0 B register spills).
  - **Empirically calibrated small-`n` dispatch threshold (100-point off-grid sweep `rlen=15..64 × pos=64..448` + corner check on idle GX10 & 56%-shared A100, 11-rep median `[IQR]`):** Under 56%-shared A100 contention, losses appeared at `rlen=32, pos=128` (`0.93x`) and `rlen=16, pos=384` (`0.98x`), whereas `rlen=32, pos>=192` (`1.36x`) and `rlen=16, pos>=448` (`1.18x`) did not lose under that shared-load condition (note: contention ratios depend on co-resident workload and are not universal thresholds). Conservatively tightened to **`rlen >= 64 || (rlen >= 32 && pos >= 192) || (rlen >= 16 && pos >= 448)`** (0 losses across all 100 boundary points on both idle GX10 and 56%-shared A100; trade-off on idle GX10 where FA2 already won: foregoes `1.06–3.75 ms` of 52L attention savings across the dropped band `rlen=32..63, pos=128..191` and `rlen=16..31, pos=384..447`, e.g. `rlen=32 pos=128`: `2.26→1.20 ms` / `rlen=63 pos=128`: `4.39→1.20 ms`).
  - **52-layer prefill attention kernel speedup (11-rep median `[IQR]`, idle 0% GPUs — strictly qualified by `ctx` & `n`):**
    - **A100 GPU 7 (idle, `sm_80`)**: `ctx=0, n=512` `42.5 → 4.30 [4.30–4.31] ms` (**9.9x**); `ctx=2560, n=512` `335.6 → 13.19 [12.98–13.35] ms` (**25.4x–25.8x**; Full `21.4x`, SWA `27.2x`).
    - **GX10 / GB10 (idle, `sm_121`)**: `ctx=0, n=512` `55.3 → 8.44 [8.34–8.47] ms` (**6.6x**); `ctx=2560, n=512` `466.2 → 20.19 [20.13–20.26] ms` (**23.1x**; Full `20.4x`, SWA `24.2x`).
  - **Real `Muse-Glimmer-1.5-30B` INT4 E2E verification on IDLE A100 GPU 7 (`0% util`, `FA2=0` vs `FA2=1`):**
    - Multi-turn `n=512` prefill (`ctx=0→3072`): `ctx=0→512` `216.97 → 177.33 ms (2,887.3 tok/s, 1.22x)` and **`ctx=2560→3072` `511.60 ms (1,000.8 tok/s)` → `187.42 ms (2,731.8 tok/s)` (`2.73x` idle E2E)**.
    - Permanent 3-prompt × 256-token regression (`tests/glimmer_e2e_regression.cpp` — `128`, `512`, `1536` SWA+ring prompts): matched `768 / 768` greedy tokens on these 3 fixed prompts (`max_logit_diff = 0.033–0.073`, `top5 = 5/5`; regression check only, not a general greedy-match guarantee on arbitrary long text).
- **P1 Implemented — Tensor Core GQA 16:1 KV-Shared Decode Attention (`HOUSHO_GLIMMER_DECODE_GQA`, default `1`):**
  - Glimmer's `NH=32, NKV=2` (16 query heads per KV head) matches `mma.m16n8k16`'s exact `M=16` tile: 1 CTA (`4 warps = 128 threads`, `36 KiB` XOR-swizzled SMEM, `0 B` register spills, CUDA-graph safe).
  - **Empirically calibrated short-`ctx`/small-`B` gate (72+ off-grid boundary points `B=1..16 × ctx=32..1024`, 11-rep median `[IQR]`):** Under 56%-shared A100 contention, losses appeared at `B=16, ctx=32` (`0.84x`), `B=4, ctx=256` (`0.95x`), and `B=1, ctx=512/640` (`0.86x/0.92x`), whereas `B=16, ctx>=100` (`1.18x`), `B=4, ctx>=384` (`1.18x`), and `B=1, ctx>=1024` (`1.11x`) did not lose under that shared-load condition (condition-dependent, not universal thresholds). Conservatively tightened to **`(n >= 16 && max_pos >= 100) || (n >= 4 && max_pos >= 384) || max_pos >= 1024`** (separate CUDA graph key bit; trade-off on idle GX10 where GQA already won: foregoes `0.51–1.30 ms` of 52L attention savings in the dropped band `B=4..15 ctx=256..383` and `B=1..3 ctx=512..1023`, e.g. `B=4 ctx=256`: `1.07→0.56 ms` / `B=15 ctx=256`: `2.29→0.99 ms`, `<1.7%` of a ~`76 ms` GX10 decode step).
  - **Correctness locked separately for Full-Attention & SWA-1024 in `glimmer_attn_check`:** All **16 decode boundary cases** pass on **both A100 and GX10** (`0` NaN/Inf, `0` determinism mismatches, worst `rel L2 = 2.76e-3` FULL / `2.74e-3` SWA).
  - **52-layer decode attention kernel speedup (11-rep median `[IQR]`, idle 0% GPUs):**
    - **A100 GPU 7 (idle, `sm_80`)**: `B=16 ctx=3000` `14.10 → 1.92 [1.86–1.92] ms` (**7.4x**); **`B=32 ctx=3000` `23.68 → 3.05 [3.05–3.10] ms` (`7.8x`)**; `B=64 ctx=3000` `45.19 → 6.18 [6.16–6.22] ms` (**7.3x**).
    - **GX10 / GB10 (idle, `sm_121`)**: `B=16 ctx=3000` `23.01 → 4.34 [4.30–4.39] ms` (**5.3x**); **`B=32 ctx=3000` `48.58 → 14.48 [14.43–14.54] ms` (`3.4x`)**; `B=64 ctx=3000` `103.96 → 31.90 [31.82–31.99] ms` (**3.3x**).
  - **Real `Muse-Glimmer-1.5-30B` INT4 E2E Single-Step Decode on IDLE A100 GPU 7 (CUDA Graphs, 11-rep median — attribution: P1 alone, FA2 inactive during decode):**
    - `B=32, ctx=100`: `27.06 ms (1,182.5 tok/s)` → **`26.36 ms (1,214.1 tok/s)` (`1.03x`)**
    - `B=16, ctx=3000`: `32.73 ms (488.9 tok/s)` → **`21.45 ms (746.0 tok/s)` (`1.53x` E2E)**
    - **`B=32, ctx=3000`: `48.28 ms (662.8 tok/s)` → `28.70 [28.43–28.71] ms (1,115.0 tok/s)` (`1.68x` E2E)** — only `+2.3 ms` over `ctx=100`!
- **P2 Implemented — Prefill-Only Half-Traffic BF16-Intermediate `SwiGLU` / `post_add_norm` + L2-Hot Chunked `wgu` (`HOUSHO_GLIMMER_P2_OPT`, default `1`):**
  - Added `i4_gemm_bf16`, division-free `k_swiglu_vec` (0 bitwise mismatches vs scalar across `n=1..512`), `k_swiglu_bf16`, and `k_post_add_norm_bf16` (residual stream `x` and MMA accumulation stay strictly FP32; halves `gu` and `tmp` intermediate DRAM traffic; L2-hot 64-token chunking for `wgu+SwiGLU` on GX10 while keeping `wo`/`wdown` unchunked so weights stay L2-warm). **Scope: prefill speedup only** (on decode `B=32 c3000`, P2 delta is within measurement noise: A100 `27.62 → 27.52 ms`, GX10 `83.32 → 83.45 ms`).
  - **GX10 / GB10 (idle, 11-rep median `[IQR]`):** `52L wgu+SwiGLU n=512` `313.41 → 294.07 [292.74–294.55] ms` (**saved `19.34 ms`**); `n=256` saved `14.27 ms`; standalone `SwiGLU 52L n=512` `23.15 → 15.05 ms` (**1.54x**); `104× post_add_norm n=512` `23.61 → 20.63 ms` (**-2.98 ms**).
  - **A100 GPU 7 (idle, real 30B E2E, short burst):** `prefill n=512 c0` `176.73 [176.56–177.51]` → **`173.12 [172.33–173.18] ms` (`2,957.5 tok/s`, -3.61 ms, non-overlapping IQR)**; `P2_long_1536` (`3×512`) `543.9 → 530.4 ms` (**-13.5 ms**); combined P0+P1+P2 matched `768 / 768` greedy tokens on the 3 fixed regression prompts (`glimmer_e2e_regression`).

![P0 Prefill FlashAttention-2 52-Layer Speedup: A100 vs GX10](docs/fig_p0_fa2_prefill.png)

![Real 30B Idle A100 E2E Multi-Turn Prefill Curve (FA2=0 vs FA2=1)](docs/fig_p0_e2e_prefill_curve.png)

![P1 Decode GQA 16:1 KV-Shared Tensor Core Speedup: A100 vs GX10](docs/fig_p1_decode_gqa.png)

![P1 Gate Calibration & P2 GX10 Half-Traffic Savings](docs/fig_p2_and_gates.png)
- **Representative 10-minute (600s) full-model (P0+P1+P2) thermal steady-state throughput (idle start, 30s time-series; `%` unified on throughput `tok/s` basis, negative = slower):**
  - **A100 80GB PCIe (GPU 7, idle start, `2,107` cycles, Driver `580.178.04` / CUDA `12.9.86`):** `47 °C → 76–78 °C` plateau at `T~210s`, SM clock `1380–1410 MHz` (no throttling), power `279–294 W` (prefill) / `130–170 W` (decode). **Steady-state representative (`last60`):** `prefill n=512 c2560` **`3,024 tok/s`** (`169.29 ms`; down from cold-start `first60` `3,094 tok/s` / `165.47 ms`, **`-2.26%` throughput**, flat `169.2–169.3 ms` across `T=330..600s`); `decode B=32 c3000` **`1,123 tok/s`** (`28.50 ms`; down from `first60` `1,141 tok/s` / `28.04 ms`, **`-1.61%` throughput**).
  - **GX10 / GB10 (idle start, `627` cycles, Driver `580.159.03` / CUDA `13.0.88`):** `49 °C → 68–71 °C` plateau at `T~330s`, SM clock `2574 → 2528–2509 MHz` (no throttling), power `62.4–67.0 W`. **Steady-state representative (`last60`):** `prefill n=512 c2560` **`826 tok/s`** (`619.95 ms`; from `first60` `826.7 tok/s` / `619.32 ms`, **`-0.10%` throughput**); `decode B=32 c3000` **`381 tok/s`** (`84.10 ms`; from `first60` `380.3 tok/s` / `84.15 ms`, **`+0.06%` throughput**).
- **Full 52-layer `GlimmerGpu` E2E separated P0 / P1 / P2 ablation (short-burst cold-start 7-rep median `[IQR]`, idle 0% GPUs via `create_synthetic`; steady-state representative values are the 10-min soak numbers above):**
  - **A100 GPU 7**: `prefill n=512 c2560`: Baseline `482.83` → `+P0` `169.87` (**P0 `-313.0 ms`**) → `+P1` `170.04` (`0 ms`) → `+P2` `166.75 ms` (short-burst `3,071 tok/s`, **P2 prefill `-3.3 ms`**; steady-state **`3,024 tok/s`**). `decode B=32 c3000`: Baseline `47.50` → `+P0` `47.46` (`0 ms`) → `+P1` **`27.62 ms` (P1 `-19.8 ms`, `1.72x`)** → `+P2` `27.52 ms` (short-burst `1,163 tok/s`, P2 delta `-0.10 ms` within noise — no decode speedup; steady-state **`1,123 tok/s`**).
  - **GX10 / GB10**: `prefill n=512 c2560`: Baseline `1,081.02` → `+P0` `641.37` (**P0 `-439.7 ms`, `1.69x`**) → `+P1` `643.73` (`0 ms`) → `+P2` `617.06 ms` (short-burst `830 tok/s`, **P2 prefill `-26.7 ms`**, total `1.75x`; steady-state **`826 tok/s`**). `decode B=32 c3000`: Baseline `119.50` → `+P0` `119.74` (`0 ms`) → `+P1` **`83.32 ms` (P1 `-36.4 ms`, `1.43x`)** → `+P2` `83.45 ms` (short-burst `384 tok/s`, P2 delta `+0.13 ms` within noise — no decode speedup; steady-state **`381 tok/s`**).
  - `glimmer_use_prefill_fa2` / `glimmer_use_decode_gqa` gates are shared in `glimmer_attn.h` and checked mechanically across **104 measured boundary points** (52 P0 + 52 P1, 0 fail on both A100 and GX10) in `glimmer_attn_check`. *Scope note:* this 104-point suite is a regression check on the 104 measured `(n, pos)` / `(B, ctx)` points and does not guarantee optimal dispatch for unmeasured shapes or context lengths.
  - **8-prompt × 512-token (4,096 generated tokens) P2 BF16 logit, KL & Top-k distribution study (real 30B checkpoint, A100 GPU 6 — no greedy-match guarantee; stacked approximations compound):** Across 8 diverse real prompts (English docs, CUDA C++, Rust, Python, Markdown tables, JSON/CMake, Japanese tech docs, math/reasoning; 4 prompts at `1,152` tokens triggering SWA-1024 wrap):
    - **Combined stack (`P0+P1+P2` vs `Baseline`) — greedy token match drops to `2,721 / 4,096` (`66.4%`, `Full512 = 3/8`):** Stacking P2 on top of P0+P1 compounds BF16 rounding error (`MaxDiff` med `0.264` / max `0.593`, `RelL2` med `3.42e-3`, `KL` med `8.25e-6` nats, `Top1 = 8/8`, `Top5 = 5/5` on all 8/8, `Top10` min `9/10` / med `10/10`), reducing exact 512-step greedy agreement below either component alone (`P0+P1` vs `Baseline`: `3,289 / 4,096` [`80.3%`], `Full512 = 4/8`, `RelL2` med `3.04e-3`, `KL` med `7.14e-6`; **P2 isolated** `P0+P1+P2` vs `P0+P1`: `3,318 / 4,096` [`81.0%`], `Full512 = 5/8`, `MaxDiff` med `0.247` / max `0.603`, `RelL2` med `3.16e-3`, `KL` med `8.93e-6`).
    - **Divergence mechanism:** Across all 3 comparisons and 4,096 generated tokens, every `first_div` flip occurred exclusively at near-50/50 top-1/top-2 ties (**margin `0.0068–0.0917`**, vs typical step median margin `3.58–12.67`). Switches `HOUSHO_GLIMMER_{PREFILL_FA2,DECODE_GQA,P2_OPT}=0` retain exact FP32-path reproducibility.
  - **Cross-architecture P0 / P1 / P2 check — separating shape applicability vs actual speedup:**
    - **Shape/correctness applicability (P2, 8/8 PASS on A100 & GX10):** `i4_gemm_bf16 + SwiGLU-BF16` ran with `0` NaN, `0` determinism diff, and `rel L2 = 3.32e-3–3.43e-3` across **Llama3-70B**, **Mistral-24B**, **DeepSeek-V3**, and **Gemma2-odd** × `group={128, 64}`. P0 FA2 applies directly to any `HD=128` GQA model; P1 GQA-16:1 maps `M=16` to 16 Q-heads and needs M-packing adaptation for `GQA=4:1/8:1` models.
    - **Actual speedup (does NOT speed up every applicable shape):** On idle GX10 (1L `n=512`), P2 speeds up activation-heavy shapes (**Gemma2 `+37.5%/+33.1%`**, **Mistral `+11.4%/+10.6%`**, **DeepSeek-V3 `+7.6%/+7.6%`**), but gives **no speedup (`+0.0%`) on weight-dominated `Llama3-70B g=128`** (`+5.5%` at `g=64`) where 235 MB weights overwhelm the 24 MiB L2 cache. On compute-bound A100 fused `i4_gemm`, 7 of 8 cases were flat (`-1.6%..+1.6%`, `Llama3-70B g=128 +10.8%`).
  - **Automated doc-claim verification (`scripts/check_doc_claims.py`):** Mechanically verifies throughput-sign arithmetic, P2 prefill-only attribution, absence of unconditional greedy-match wording, and gate-scope caveats on every commit (`PASS`).
  - **Follow-up deep verification (2026-12-30 04:25 JST / 2026-12-29 19:25 UTC, +7.5h from Run #1):**
    - **Teacher-forced 4,096-position flip decomposition & 52-layer residual drift (real 30B INT4, A100 GPU 6):** Feeding Baseline's exact trajectory (removing autoregressive cascade) revealed **identical `11 / 4,096` (`0.27%`, `99.73%` exact agreement) independent flips** for both `P0+P1` and `P0+P1+P2` vs Baseline (`7 / 4,096` [`0.17%`] for P2 isolated), with **zero non-tie flips (`margin > 0.2`: `0/4,096`, max flipped margin `0.1106`)** — confirming the autoregressive drop to `2,721/4,096` (`66.4%`) was caused by early-step cascade from single razor-thin ties (e.g. `05_md_tables` step 19, `margin=0.0293`). At actual decode step 19 (`L51` `RelL2`: `5.54e-3` `P0+P1` / `5.90e-3` `P0+P1+P2` / `5.93e-3` `P2-only`), per-layer attribution is smooth and uniform across layer types (`13 FULL` `+1.09e-3` [`+8.4e-5/L`] vs `39 SWA` `+4.81e-3` [`+1.23e-4/L`]) and diminishing across depth (`Early L0–15`: `+2.92e-3` [49%], `Mid L16–35`: `+1.45e-3` [25%], `Late L36–51`: `+1.53e-3` [26%]), confirming zero exponential amplification.
    - **A100 gate sensitivity across 4 distinct 100%-contention profiles (`GPU 4 mixed llama+kc+vLLM`, `GPU 5 vLLM`, `GPU 6 housho-site`, `GPU 7 housho+Haru`):** `rlen=64, pos=0..16` lost identically (`0.82–0.83x` at `pos=0`, `0.90–0.91x` at `pos=16`) across all 4 profiles, while `rlen=64, pos>=48` (`1.13–1.14x`) and `rlen>=96, pos=0` (`1.23–1.26x`) won cleanly across all 4. P0 gate was therefore finalized to **`rlen >= 96 || (rlen >= 64 && pos >= 48) || (rlen >= 32 && pos >= 192) || (rlen >= 16 && pos >= 448)`** (111 mechanical gate points: 59 P0 + 52 P1, 0 fail on **both A100 and GX10**; exact reproduction commands in [docs/gx10-port.md §20](docs/gx10-port.md)). P1 gate had **0/9 losses across all contention profiles**.
    - **Next-JST-day (+7.5h) 10-min thermal soak & 104-pt gate repeatability:** Both A100 GPU 4 and GX10 passed all 104 gate points (`0 fail`). On **idle GX10 (cold `27 °C` start → `38 °C` at `T=0s` → `68–70 °C` plateau, locked `2528 MHz`, `67–68 W`)**, steady-state throughput reproduced Run #1 within **`0.27%` prefill / `0.60%` decode**: `827.5 → 823.7 tok/s (-0.46% throughput)` prefill and `378.3 → 378.2 tok/s (-0.03% throughput)` decode. *(A100 GPU 4 started at `1%` util but experienced co-resident `llama-server` load during the run — `74%` util / `179 W` persisted after exit — so its `1,682 / 612 tok/s` output is recorded as shared/invalid for idle A100 repeatability; true idle A100 independent-day repeatability remains pending.)*
    - **P1 `GQA=4:1/8:1` M-packing design memo & correctness-first verification plan:** [docs/p1-gqa-mpack-design.md](docs/p1-gqa-mpack-design.md).

![P2 BF16 Precision Distribution (8 Prompts × 512 Tok) & Cross-Arch Generality](docs/fig_p2_logit_dist.png)

![4,096-Pos Flip Decomposition, Contention Sensitivity & GX10 Repeatability](docs/fig_followup_deepdive.png)

![10-Minute Thermal Steady-State Soak: A100 vs GX10](docs/fig_thermal_600s.png)

![Full 52-Layer Separated P0/P1/P2 E2E Ablation: A100 vs GX10](docs/fig_e2e_ablation.png)
- **2nd physical A100 spot-check (`GPU 4` PCI `0000:AB:00.0` vs `GPU 6` `0000:CF:00.0`, 7-rep median `[IQR]`):** Identical `n=64` cuBLAS beat (`40.07 [39.90–41.12]` vs `45.15 ms`, +12.7%), identical `160→192` crossover (`n=160`: `110.33 vs 120.85 ms`; `n=192`: `123.76 vs 121.76 ms`), and `n=512` `deq+cuBLAS` `178.77 ms` (`2,864 tok/s`).
- **`yata` parallel integration functional check:** Acquired resource leases (`gpu:a100:4`, `gpu:gx10:0`) and ran `glimmer_i4_check` concurrently across both nodes via `yata` (`4.56 s` wall-clock, `RC=0`, 0 mismatches on both nodes; automatic OSC 133 `CommandBlock` + Tantivy artifact capture & search verified; A100 GPU 4 was 78% shared so treated as functional/correctness verification only, not a performance benchmark).
- **Non-GEMM E2E bottleneck breakdown (52 layers, 11-rep median) & next optimization priority:**
  1. **P0 (CRITICAL) — Tiled FlashAttention-2 prefill kernel (`k_attn`):** At `prefill n=512, ctx=2560→3072`, scalar per-query `k_attn` consumes **`621.6 ms` (`77.6%` of `800.6 ms` total) on A100** and **`442.5 ms` (`39.0%` of `1,134.4 ms`) on GX10**. Tiled Tensor Core prefill cuts attention ~10–20×.
  2. **P1 (HIGH) — GQA 16:1 KV-group sharing in decode `k_attn`:** Currently 16 Q-heads re-read identical KV cache vectors separately; at `decode B=32, ctx=3000`, `k_attn` is **`23.3 ms` (`44.2%` of `52.7 ms`) on A100** and **`47.2 ms` (`36.5%` of `129.3 ms`) on GX10**.
  3. **P2 (MEDIUM) — Vectorized `k_swiglu` + reduced-pass `k_post_add_norm` on GX10:** At `prefill n=512` on 273 GB/s LPDDR5X, `norms+swiglu` take **`41.0 ms`** (vs `9.0 ms` on A100). (`k_qkprep` and `tail` are `<1%`.)

![90-Second Sustained Thermal Stability: A100 vs GX10](docs/fig_sustained_90s.png)

![GEMM vs Non-GEMM Bottleneck Breakdown (52 Layers)](docs/fig_nongemm_bottlenecks.png)

![Verified 11-rep Median + IQR: A100 vs GX10](docs/fig_verified_median_iqr.png)

![Qwen3.8 q8_dense on NVIDIA GB10](docs/fig2_qwen_q8_gb10.png)

## Status (2026-12-20)

**No official benchmark score exists yet.** What is measured, what is only implemented, and what is missing:

| Part | State |
|---|---|
| Native CUDA engine (48 layers, 512 experts, delta-net state) | validated against the CPU reference; **416.8 generated tok/s sustained for six minutes** with 128 synthetic agents (contexts below 768 positions, greedy, GPU thermally throttled at 84 °C). 800 and 1,000 tok/s are not reached |
| GPU sampling (temperature, top-k, top-p, repetition penalty, per-agent seeds) | token sequences identical to the host path; reproducible per seed |
| Agent runtime on the native engine | regression test passes (30 checks, run 7, exit code 0 recorded separately) |
| Session server `housho-serve` + Harbor adapter | runs official Terminal-Bench 4.1 tasks end to end, graded by the official verifier |
| Terminal-Bench 4.1 | smoke run 1 (5 tasks): reward 0/5, **invalid as a measurement** (runtime defect, see below). Smoke run 2 and baseline attempt 1 (modes B and D) were **interrupted on request before any trial finished** and count as neither failure nor completion ([record](results/official_benchmarks/terminal_bench/interrupted_20261220/README.md)). No official score exists. A development comparison on eight fixed tasks is running. |
| Virtual context (runtime-kept working memory, file pages, adaptive budget, stall detection) | implemented; effect on a benchmark not measured |
| Thinking budget (runtime closes an over-long deliberation instead of discarding the turn) | in the baseline configuration; effect not measured yet |
| Adaptive reasoning (thinking paused at checkpoints and resumed in place, or closed when it repeats itself; separate answer budget) | implemented; never run on the model |
| Thought fork (branches continue from copied attention cache and recurrent state) | implemented; never run on the model |
| Verifier-guided search (prune stalled or error-repeating branches, restart with what failed) | implemented; never run on the model |
| Experience memory (episodes and strategies distilled from them, searched by the agent, no embeddings; store frozen before evaluation) | implemented; never run on the model |
| Chunk-wise delta rule for prefill | run on the GPU: **no speed-up** (0.90x to 1.01x), outputs differ from the sequential rule within float16-state rounding; not enabled ([report](docs/native-prefill.md)) |
| Adaptive thought fork (branch count from free capacity, distinct lines of attack, continue in the winner's state) | implemented; never run on the model |
| Lean compaction (deliberation not kept in context, low-water mark, append-only prefix) | functional check on a throw-away task passes after two fixes; the path right after a compaction has a regression test that has not been run yet; effect on real tasks not measured ([analysis](docs/prefill-amplification.md)) |
| Useful throughput | measured for smoke run 1: mean batch 2.43, half of the tokens discarded ([analysis](docs/useful-throughput.md)) |
| Attention kernels (register-tiled scores and weighted sum, indexer keys pooled per run) | **bitwise identical logits**; 8,192-token prompt 570 -> 817 tok/s, generation at 16 sequences 224 -> 259 tok/s; no measurable effect in the 17-agent mixed load ([report](docs/attention-kernels.md)) |
| MoE expert groups of 16 tokens | bitwise identical logits; +4 % on an 8,192-token prompt ([report](docs/native-prefill.md)) |
| Virtual context memory: attention pages on GPU and pinned host memory, eviction under pressure, prefetch | single context: logits bitwise identical after evict/restore at 4K to 64K; restoring 65,536 positions takes 102 ms against 112 s of prompt evaluation. Through the scheduler under memory pressure it failed on 2026-12-20 (illegal memory access with the host tier, an endless wait without it); the causes were a restore that stopped half way and prompts that deadlocked in a full pool, both fixed the same day. Now tested: randomized eviction, restore, fork and aborted transfers against an engine that never evicts (24,000 operations, logits bitwise identical, memory checker clean), and nine staged pressure cases through the scheduler in which every job finishes or ends with an explicit error. **Not shown: any effect on task success or throughput in agent runs**; on the development tasks the tier was enabled but never triggered ([report](docs/virtual-context-memory.md), [failure and fix](docs/vcm-memory-pressure-p0.md)) |
| Server-side ledger: per task, session and branch counters (thinking, answer, tool call, prefill by kind, discarded, thought-fork branches, probes, KV eviction and restore, GPU pass time), written every 2 s and at SIGTERM | sums equal the scheduler's totals exactly; records survive a harness deadline, an abandoned harness, SIGTERM and SIGKILL (at most one period old); same greedy output as the binary before it ([docs/token-ledger.md](docs/token-ledger.md)) | Checked in runs of minutes with up to six sessions. Answer and tool-call tokens are a division by characters; per-session GPU time is either overlapping (measured) or an attribution |
| Pilot sweep of thinking budgets and thought forks on 8 development tasks (tuning data, one run per condition) | no condition is distinguishable: the unchanged baseline alone solved 1 of 8 and 4 of 8 in two runs; state inheritance cut prompt tokens evaluated per branch by 40 %, with no fork ending in an adopted branch ([report](docs/sweep-pilot-comparison.md)) |
| Thought fork of AIR: why it did not help (71 branches of the pilot run) and the next design, Budgeted Thought Fork | branches overlap, are stopped at a fixed 8 to 9 turns, get no verification target, and their partial results are discarded ([analysis](docs/thought-fork-failure-analysis.md)); BTF is implemented behind a flag and **not yet run** ([design](docs/budgeted-thought-fork.md)) |
| Branch isolation for forks: a sandbox per branch (mount, PID, IPC and network namespace, OverlayFS root, the task container's cgroup and capabilities), no parallel fork on running state; Budgeted Thought Fork, second version | isolation: 36 of 36 checks on each of 10 images including all 8 development task images, 16 of 16 on the harness relay, no GPU needed ([branch-isolation.md](docs/branch-isolation.md)). The fork itself ([design](docs/budgeted-thought-fork.md)) is implemented behind options and **not yet run on the GPU**; its comparison is registered and not started ([protocol](docs/btf-experiment-protocol.md)) |
| 17-agent mixed load test | 86 to 87 % of prompt tokens are rebuilds after compaction; halving the rebuild doubles generation (39.6 -> 85.5 tok/s); 1,024-token steps give 70.8 tok/s; bounding steps for decode latency gives 16.0 and is not adopted ([report](docs/mixed-load.md)) |
| Development comparison A/B/C (context 12,000 / 28,000 / 60,000 + host tier; 8 tasks, 45 minutes each) | **0 of 8 solved in all three**: a runtime-efficiency measurement only. Prompt tokens recomputed after compaction 378,914 -> 254,565 -> 114,621 (67 % -> 60 % -> 40 %); generated tok/s 90.3 -> 97.7 -> 102.0; the host tier was never triggered. No effect on solving shown ([report](docs/dev-abc-comparison.md), [what the agents did](docs/failure-analysis.md)) |
| Dynamic thinking budget, adaptive intelligence runtime, productivity probe, experience comparison | implemented; **not yet run on the model**; protocol and stopping rules registered before any run ([protocol](docs/think-budget-protocol.md)) |
| SWE-bench Verified, SWE-Atlas-QnA, Terminal-Bench-Science | not run |
| FrontierCode-AA, Vals Code Migration | not evaluated: tasks or tests are not public |

Method and conditions: [docs/benchmark-methodology.md](docs/benchmark-methodology.md).
Results as they come: [docs/benchmark-results.md](docs/benchmark-results.md).

### What the first official smoke run found

All five sessions failed for a reason that had nothing to do with the tasks: a turn's thinking ran into the
4,000-token output limit, the runtime discarded the whole turn, and the model started the same deliberation
again. 63–97 % of the generated tokens were thrown away. Like the file re-read loop found in the in-house
benchmark, this is state the model had built being dropped by the runtime. The fix keeps the thinking in the
context and lets the same turn continue
([run record](results/official_benchmarks/terminal_bench/tb41_smoke_D_n5_k1/README.md)).

### Reproducibility

Text the runtime shows the model carries no wall-clock time, process number or device detail. Two sessions with
the same input and seed, batched together on the GPU, were identical in all 26 commands and 3,150 tokens
([record](results/official_benchmarks/dev_smoke/repro/README.md)). Runs started minutes apart differ because the
task container's own clock is visible in tool output.

## Native engine

The engine in `src/native` is written from scratch: own GGUF
reader, CPU reference of the model, CUDA kernels for the A100, tokenizer and chat template; no llama.cpp or GGML code
in the library or in the binaries built on it. The agent runtime (scheduler, agent control, memory, tools) now also
builds on it (`housho_rt_native`) and passes its own tests with the real model. Results of the old backend and of this engine are kept separate.

- [Memory layout, recurrent state, prefill, many agents](docs/native-memory-and-agents.md) (2026-12-19/20):
  - IQ3_S expert matrices are read as stored (3.4375 bits/weight) inside the Tensor Core kernel, bitwise equal to
    the 4-bit expansion: engine allocation 68.27 -> **60.21 GiB**.
  - Recurrent state per sequence 112.5 -> **58.6 MiB** (float16 delta-net matrices, float32 update). Against a
    one-bit perturbation of the float32 state, float16 storage differs by 1.2-4x in KL and less than 0.4% in
    perplexity over 6,144 tokens of code, English and Japanese; retrieval and two-hop questions at 3,700 tokens
    score 60/96 with either format. bfloat16 and int8 were measured and rejected. The default is provisional until
    the software benchmark has been compared.
  - States leave the GPU for pinned host memory only when a buffer is needed; fork shares K/V pages and the state
    snapshot (fork call 23-32 us, 58.6 MiB copied at the child's first step).
  - Prompt evaluation in runs of one sequence: 25.7 -> 626 tok/s (runs of 128) and 746 tok/s (runs of 1,024),
    bitwise equal to token-by-token evaluation.
  - Generated tokens/s, prompt tokens never counted: 313 / 416 / 476 / 508 / 494 for 64 / 96 / 128 / 192 / 256
    logical agents that generate bursts and wait for tools (128 states on the GPU), and **416.8 tok/s over six
    minutes** with 128 logical agents, GPU thermally throttled at 84 C. Limits of this result: synthetic agents,
    contexts below 768 positions, greedy decoding. 800 and 1,000 tok/s are not reached.
  - Runtime scheduler on the native engine, agents forked from a 1,047-token prefix, 256 tokens each: 25.9 tok/s for
    1 agent, 252 for 16, 338 for 32, 454 for 64 (inter-token latency p50 39 / 65 / 95 / 141 ms).
- [Native CUDA engine: first whole-model version](docs/native-cuda-engine.md): validation against the native CPU
  reference (top-1 equal at 96/96, 93/96, 93/96 positions on code, English, Japanese; batch invariance and fork
  bitwise exact), kernels, the first throughput numbers (277 tok/s sustained for 32 sequences x 4,096 tokens with
  contexts past 2,051 positions).
- [Precision sensitivity](docs/precision-sensitivity.md): one operand at FP16/BF16/INT8, everything else FP32.
- [Native engine correctness](docs/native-engine-correctness.md) (CPU reference against the old backend),
  [measurement files](results/native_cuda/README.md), [expert routing of real text](results/moe_routing/README.md).

![Native engine: memory, agents, prefill](docs/figures/native_scaling.png)

![Stored-state precision](docs/figures/native_state_precision.png)

![Native CUDA throughput, first version](docs/figures/native_cuda_throughput.png)

![Precision sensitivity](docs/figures/precision_sensitivity.png)

## Build

CUDA 12; no llama.cpp needed for the `*_native`, `native_*` and `housho-serve` targets:

```
cmake -S . -B build-native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-native -j
./build-native/test_correctness_native <model.gguf>
./build-native/test_agent_native <model.gguf>
./build-native/native_cuda_agent_bench <model.gguf> tests/data/long_code.tokens --agents 64,128,256 --seconds 90
```

Official benchmark through Harbor (0.30.0), tasks of Terminal-Bench 4.1.0 cloned at tag `v4.1.0`:

```
scripts/run_terminal_bench.sh <model.gguf> smoke D 5 1      # subset, mode, concurrent tasks, attempts
python3 scripts/summarize_harbor_job.py results/official_benchmarks/terminal_bench/<job>
```

## Known limitations

- No official benchmark score yet; every architecture claim above marked "not measured" is exactly that.
- The in-house software benchmark (runs 1–5 in `results/swe_history`) is kept for regression tests only. Run 5 on
  the native engine passed stage 1 in every condition and nothing after it; E8 was interrupted on request.
- A context that does not fit the KV pool waits for memory; a context alone in the pool that still does not fit
  fails after one retry.
- Memory addresses shown to cooperating agents depend on thread interleaving, so multi-agent runs are not
  bit-reproducible.
- The GPU spends most of a long run in thermal throttling (84 °C, about 1,300 MHz instead of 1,410 MHz). No safety
  limit has been changed.
- One GPU: the three Terminal-Bench tasks that need a GPU of their own are not run and are counted as unsolved in
  the 66-task figure.
- Only Qwen3.8 Flash Next UD-IQ4_XS has been tested.
