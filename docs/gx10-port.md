# HOUSHO Port & Optimization for NVIDIA GX10 / DGX Spark (GB10, `sm_121`, ARM64)

This document summarizes the portability fixes and Blackwell (`sm_121`) + Unified Memory optimizations added so HOUSHO (`glimmer-native-port`: both **Muse Glimmer 1.5 30B** and **Qwen3.8 Flash Next** native CUDA engines) builds and runs natively on GX10 while preserving bitwise-identical A100 (`sm_80`) behavior.

## Hardware Profile: A100 80GB (`sm_80`) vs GX10 / GB10 (`sm_121`)

| Property | A100 80GB PCIe (`sm_80`) | GX10 / GB10 (`sm_121`) | Impact on HOUSHO |
|---|---|---|---|
| Host CPU | x86_64 | 20-core ARM64 Grace (`Cortex-X925` + `Cortex-A725`, `aarch64`) | `char` is unsigned by default on ARM64; page size may be 4 KB or 64 KB; `-mcpu=native` |
| Compute Capability | `sm_80` | `sm_121` (Blackwell) | Hardcoded `CUDA_ARCHITECTURES 80` failed with `cudaErrorNoKernelImageForDevice` |
| SM Count | 108 SMs | 48 SMs | Wave quantization thresholds (`2 * num_sms`) and split-K/split-key counts |
| Max Dynamic SMEM/SM | 164 KiB | 100 KiB (`101,376 B` opt-in / blk) | `glimmer_i4` `n=33..64` (`KP=4`, 72 KiB) dropped to 1 block/SM on GB10 |
| L2 Cache | 40 MiB | 24 MiB | Tighter activation reuse budget |
| Memory Architecture | 80 GiB discrete HBM2e (~1,935 GB/s) | 121.63 GiB unified LPDDR5X (~273 GB/s) | Heavily bandwidth-bound; NVML `nvmlDeviceGetMemoryInfo` returns `NOT_SUPPORTED`; host KV tier copies LPDDR5X→LPDDR5X |

## Changes Implemented

### 1. Build System & ARM64 Portability ([CMakeLists.txt](file:///mnt/ssd/housho/CMakeLists.txt))
- Replaced hardcoded `CUDA_ARCHITECTURES 80` with configurable `HOUSHO_CUDA_ARCH` (defaults to `native` on CMake >= 3.24, or `121` via `-DHOUSHO_TARGET_GX10=ON`, or multi-arch `"80;121"`).
- Added `-fsigned-char` across C++ and CUDA host compilers so `char` semantics match x86_64 on ARM64 Linux.
- Switched `src/native/glimmer_ref.cpp` to `-O3 -mcpu=native` on `aarch64`/`arm64`.
- Added `/usr/lib/aarch64-linux-gnu` and CUDA stub hints for `find_library(NVML_LIB nvidia-ml)`.

### 2. Device Capability Detection & Unified Memory Policy
- Added [device_info.h](file:///mnt/ssd/housho/include/housho/native/cuda/device_info.h) caching `sm_major`, `num_sms`, `max_smem_optin`, `integrated`, `can_map_host_memory`, `l2_bytes`, and `total_global_mem`.
- **[telemetry.cpp](file:///mnt/ssd/housho/src/telemetry/telemetry.cpp)**: Falls back to `/proc/meminfo` (`MemTotal` / `MemAvailable`) and `/proc/self/status` (`VmRSS`) when `nvmlDeviceGetMemoryInfo` or process VRAM queries return unsupported/zero on GB10 unified memory.
- **[engine_native.cpp](file:///mnt/ssd/housho/src/inference/engine_native.cpp)**: Scales default `HOUSHO_NATIVE_KV_GIB` from `8.0` to `16.0` GiB on 128 GiB unified-memory GX10 (while keeping OS headroom) and keeps host KV tiering off by default on unified memory.
- **[model.cu](file:///mnt/ssd/housho/src/native/cuda/model.cu)**: Uses `sysconf(_SC_PAGESIZE)` instead of hardcoded `4096` for `madvise`/`mincore` (safe on 64 KB ARM64 kernels), and uses `cudaHostAllocMapped` on integrated GPUs.

### 3. GB10 Blackwell (`sm_121`) Kernel Optimizations (Bitwise-Identical FP32 Math)
- **[glimmer_i4.cu](file:///mnt/ssd/housho/src/native/cuda/glimmer_i4.cu)**:
  - Rewrote `k_dequant` to use bank-conflict-free shared-memory transpose (`DQ_STRIDE = 72`) and 128-bit (`uint4`) coalesced cache-line writes (bitwise identical to host decode, **0 mismatches**): **3.05x faster on A100** (`158.67 ms` → **`52.09 ms [52.04–53.23]`, 1,382 GB/s**) and **`319.82 ms [316.55–321.57]` (225.1 GB/s / 82% peak) on GB10**.
  - Added `ldmatrix.sync.aligned.m8n8.x4.shared.b16` inside `k_gemm` (4x fewer SMEM load instructions for even `NT`) and a dedicated `group == 128` fused kernel `k_gemm_g128` (halving scale/zero loads, `acc` FMAs, and `__syncthreads()` barriers), accelerating A100 `n=64` to **`39.95 ms [39.90–40.01]` (1,601.9 tok/s — +11.8% faster than `cuBLAS` BF16 alone `44.66 ms [42.56–44.75]` in the same interleaved run)** and boosting GX10 `glimmer_i4_check` `n=64` to **`76.40 ms` (837.7 tok/s)**.
  - Guarded the shared-memory `KP` reduction with `if constexpr (KP > 1)` and added dedicated GB10 (`sm_121`, 48 SMs, 100 KiB SMEM) kernel dispatch (0 register spills on all active kernels verified via `ptxas -v`).
  - Added `__ldg` read-only cache loads for INT4 weights, scales, and zero points, and per-device `cudaFuncSetAttribute` caching.
- **[glimmer_gpu.cu](file:///mnt/ssd/housho/src/native/cuda/glimmer_gpu.cu)**:
  - Vectorized `k_attn` KV cache reads using 64-bit `uint2` (`load_w4`) loads (4x fewer LDG instructions) and vectorized `k_argmax` using 128-bit `float4` loads across `V=262,144`.
  - SM-aware split-key count `S` in `k_attn` (`2/4/8` on <=64 SMs vs `4/8/16` on 108 SMs, overridable via `HOUSHO_GLIMMER_ATTN_SPLIT`), halving `pacc`/`pml` DRAM traffic on GB10.
  - Pre-allocated pinned (`cudaHostAllocMapped` on integrated) host staging buffers in `GlimmerGpu::Impl` removing per-step pageable host allocations and bounce copies.
  - Bandwidth-aware INT4 dequantization crossover (`HOUSHO_I4_DEQUANT_THRESHOLD`): default **`512`** on GX10 and **`160`** on A100 (verified via 11-rep interleaved sweep across `n=96/128/160/192`: on A100, fused wins at `n=96` `68.0 vs 100.8 ms`, `n=128` `81.1 vs 101.4 ms`, `n=160` `109.1 vs 119.9 ms`, and `deq+cuBLAS` takes over at `n=192` `120.6 vs 122.7 ms`).
- **[dense.cu](file:///mnt/ssd/housho/src/native/cuda/dense.cu)**:
  - Defaults `q8_forward` warp split to `4` on `<= 64` SMs (doubling occupancy & halving SMEM reduction on GB10) while keeping `8` on A100 (`HOUSHO_Q8_SPLIT` overrides).
- **[moe.cu](file:///mnt/ssd/housho/src/native/cuda/moe.cu)**:
  - Defaults `HOUSHO_MOE_GROUP` to `16` on GX10 (reading active expert weights half as often for multi-token groups, bitwise identical) while keeping `8` on discrete GPUs.

## Quick Start on GX10 (`gx10-b872-1`)

```bash
# Sync source tree from tsuginosuke (excluding x86_64 build directories)
rsync -avz --exclude 'build*' shi3z@100.126.237.55:/mnt/ssd/housho/ ~/housho/
cd ~/housho

# Build natively for sm_121 + ARM64 and run standalone CUDA kernel checks
chmod +x scripts/build_gx10.sh
./scripts/build_gx10.sh
```

## Runtime Tuning Variables on GX10

| Env Var | Default on GX10 | Description |
|---|---|---|
| `HOUSHO_NATIVE_KV_GIB` | `16.0` | Qwen3.8 unified KV pool size in GiB |
| `HOUSHO_MOE_GROUP` | `16` | Tokens per expert group (`8` or `16`) |
| `HOUSHO_Q8_SPLIT` | `4` | Warps per tile in `q8_dense` (`4`–`16`) |
| `HOUSHO_I4_DEQUANT_THRESHOLD` | `512` (A100: `160`) | Token count above which Glimmer INT4 expands to BF16 cuBLAS |
| `HOUSHO_GLIMMER_ATTN_SPLIT` | auto (`2`/`4`/`8`) | Override split-key count in Glimmer `k_attn` |

## Measured Benchmarks (11-rep Interleaved Median `[p25–p75]` IQR, 2026-12-28)

### 1. Standalone `glimmer_i4_check` (Compact Shapes: `FF=19968`, `V=202048`, Cold L2) — GX10 (`gx10-b872`, idle)

| Batch `n` | Initial port (A100 defaults) | Stage A (GB10 `KP=1`) | **Stage B (`+ ldmatrix.x4`)** | Speedup | Throughput |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.93 ms | 58.73 ms | **59.54 ms** | 0.99x | 16.8 tok/s |
| 8 | 59.64 ms | 59.59 ms | **58.24 ms** | +2.4% | 137.4 tok/s |
| 16 | 60.92 ms | 60.02 ms | **58.69 ms** | +3.8% | 272.6 tok/s |
| 32 | 73.65 ms | 64.59 ms | **63.37 ms** | **+16.2%** | **505.0 tok/s** |
| 64 | 128.97 ms | 80.60 ms | **76.40 ms** | **+68.8% (1.69x)** | **837.7 tok/s** |

*(All shapes verified `rel L2 ~1e-7`, 0 mismatches on `k_dequant` and determinism, 0 B register spills on all active GB10 kernels.)*

### 2. Full Glimmer 30B Real Projection Shapes (14.92 GB, `FF=21504`, `V=262144`) — 11-rep Interleaved Median `[IQR]`

- **GX10 (`gx10-b872`, idle, 64 MiB L2 flush):** `k_dequant` = `319.82 [316.55–321.57] ms` (`225.1 GB/s`).
- **A100 (`tsuginosuke` GPU 6, shared 90–100% util / 1410 MHz / 78 °C / 295 W, 128 MiB L2 flush):** `k_dequant` = `52.09 [52.04–53.23] ms` (`1,382.2 GB/s`, 3.05x faster than pre-opt `158.67 ms`).

| Tokens `n` | GX10 `i4_gemm` | A100 `i4_gemm` | A100 `deq+cuBLAS` | A100 `cuBLAS` BF16 only |
|---:|---:|---:|---:|---:|
| 1 | `75.14 [74.93–75.69]` (13.3) | `17.25 [17.20–17.31]` (58.0) | `90.74` (11.0) | `38.49 [38.43–40.69]` (26.0) |
| 8 | `76.17 [75.98–76.25]` (105.0) | `17.75 [17.69–17.76]` (450.7) | `91.19` (87.7) | `39.09 [38.88–39.69]` (204.7) |
| 16 | `76.67 [76.49–76.81]` (208.7) | `20.03 [19.92–20.08]` (798.8) | `91.61` (174.6) | `39.99 [39.46–41.48]` (400.1) |
| 32 | `80.69 [80.55–80.92]` (396.6) | `26.74 [26.68–26.74]` (1,196.9) | `93.11` (343.7) | `42.12 [42.07–42.12]` (759.7) |
| **64** | `90.11 [89.68–90.84]` (**710.3**) | **`39.95 [39.90–40.01]` (1,601.9)** | `97.92` (653.6) | `44.66 [42.56–44.75]` (1,433.0) |
| **96** | `157.98 [157.44–158.60]` (607.7) | **`68.01 [67.98–68.05]` (1,411.6)** | `100.79 [100.34–100.85]` (952.5) | `47.41` (2,024.8) |
| **128** | `169.27 [168.73–170.73]` (**756.2**) | **`81.14 [81.06–81.25]` (1,577.6)** | `101.38 [101.26–101.45]` (1,262.6) | `48.20` (2,655.6) |
| **160** | `238.29 [237.11–257.87]` (671.5) | **`109.09 [108.68–109.14]` (1,466.6)** | `119.92 [119.41–120.05]` (1,334.2) | `64.11` (2,495.7) |
| **192** | `250.89 [249.09–260.96]` (**765.3**) | `122.68 [122.46–123.79]` (1,565.1) | **`120.64 [120.10–121.02]` (1,591.5)** | `64.96` (2,955.6) |
| 256 | `328.95 [328.43–329.80]` (**778.2**) | `157.27 [156.85–164.45]` (1,627.8) | **`117.01 [116.63–123.99]` (2,187.9)** | `66.19 [66.03–68.57]` (3,867.7) |
| 384 | `516.54 [494.64–520.95]` (743.4) | `247.10 [234.52–377.38]` (1,554.0) | **`142.80 [135.62–143.18]` (2,689.0)** | `84.75 [84.64–89.61]` (4,531.0) |
| **512** | `649.34 [648.01–654.69]` (**788.5**) | `327.36 [312.35–455.49]` (1,564.0) | **`167.47 [167.19–177.35]` (3,057.3)** | `118.40 [116.17–123.73]` (4,324.3) |

*(Times in ms; tok/s in parentheses. A100 `n=256/384/512` from 57–79% shared GPU 6 11-rep sweep.)*

#### GX10 High-`n` Crossover Verification (`n=448..768`, 11-rep Median `[IQR]`, idle GB10)

| Tokens `n` | GX10 `i4_gemm` | GX10 `deq+cuBLAS` | GX10 `cuBLAS` BF16 only | Winner |
|---:|---:|---:|---:|---|
| 448 | **`566.98 [565.71–569.40]` (790.1)** | `714.66 [709.38–735.24]` (626.9) | `395.97` | Fused (`+26.0%`) |
| 512 | **`649.34 [648.01–654.69]` (788.5)** | `716.66 [715.45–721.72]` (714.4) | `402.51` | Fused (`+10.4%`, default threshold) |
| 576 | **`726.68 [725.48–732.99]` (792.6)** | `749.49 [744.04–754.85]` (768.5) | `430.13` | Fused (`+3.1%`) |
| 640 | **`806.18 [803.97–812.20]` (793.9)** | `814.04 [813.03–830.93]` (786.2) | `499.60` | Boundary (`+1.0%`) |
| 768 | `966.24 [964.25–967.48]` (794.8) | **`853.34 [850.54–864.49]` (900.0)** | `535.77` | `deq+cuBLAS` (`+13.2%`) |

### 3. Generality Verification: Qwen3.8 Matrix Shapes & Non-64 Fallback (A100 & GX10)

All 6 non-Glimmer shapes (`10240×4096`, `4096×4096`, `12288×4096`, `4096×6144`, `151936×4096`, and `3088×4096` fallback) passed on **both A100 and GX10** with `k_dequant` **0 mismatches** vs host decode (`1,181–1,378 GB/s` A100; `195–230 GB/s` GX10), **0 determinism mismatches**, and `rel L2 = 7.9e-8..9.9e-8` (A100) / `1.1e-7..1.8e-7` (GX10).

### 4. Qwen3.8 Flash Next `q8_dense` (`HOUSHO_Q8_SPLIT=8` vs GB10 default `4`, 64 MiB L2 flush)

| Matrix Shape | `T=1` (split=8 → **4**) | `T=8` (split=8 → **4**) | `T=16` (split=8 → **4**) |
|---|---|---|---|
| `qkv` `10240×4096` (44.6 MB) | 0.228 ms → **0.210 ms (+8.6%, 212.4 GB/s)** | 0.235 ms → **0.219 ms (+7.3%)** | 0.245 ms → **0.231 ms (+6.1%)** |
| `ffn` `12288×4096` (53.5 MB) | 0.277 ms → **0.262 ms (+5.7%, 204.1 GB/s)** | 0.281 ms → **0.267 ms (+5.2%)** | 0.378 ms → **0.279 ms (+35.5%)** |
