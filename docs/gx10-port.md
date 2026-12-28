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
  - Guarded the shared-memory `KP` reduction with `if constexpr (KP > 1)` so `KP=1` launches with zero reduction barrier/SMEM overhead.
  - Added dedicated GB10 (`sm_121`, 48 SMs, 100 KiB SMEM) kernel dispatch tuned directly on `gx10-b872` silicon (0 register spills on all active kernels verified via `ptxas -v`):
    - `n=1..8`: `launch<2, 1, 4, 2, 2>` (64 regs, 18 KiB SMEM)
    - `n=9..16`: `launch<2, 2, 4, 2, 2>` (75 regs, 36 KiB SMEM)
    - `n=17..32`: `launch<4, 4, 1, 2, 2>` (95 regs, 18 KiB SMEM, eliminating the 24B/32B register spills of `KP=4`)
    - `n=33..64`: `launch<8, 8, 1, 2, 1>` for wide projections (`wgu`, `lm_head`, >= 2 waves on 48 SMs) and `launch<4, 8, 1, 1, 2>` (18 KiB SMEM) for narrower projections (`wqkvg`, `wo`, `wdown`)
  - Added `__ldg` read-only cache loads for INT4 weights, scales, and zero points, and per-device `cudaFuncSetAttribute` caching.
- **[glimmer_gpu.cu](file:///mnt/ssd/housho/src/native/cuda/glimmer_gpu.cu)**:
  - Vectorized `k_attn` KV cache reads using 64-bit `uint2` (`load_w4`) loads (4x fewer LDG instructions) and vectorized `k_argmax` using 128-bit `float4` loads across `V=262,144`.
  - SM-aware split-key count `S` in `k_attn` (`2/4/8` on <=64 SMs vs `4/8/16` on 108 SMs, overridable via `HOUSHO_GLIMMER_ATTN_SPLIT`), halving `pacc`/`pml` DRAM traffic on GB10.
  - Pre-allocated pinned (`cudaHostAllocMapped` on integrated) host staging buffers in `GlimmerGpu::Impl` removing per-step pageable host allocations and bounce copies.
  - Bandwidth-aware INT4 dequantization crossover (`HOUSHO_I4_DEQUANT_THRESHOLD`, default **`512`** on GX10 vs `64` on A100) avoiding 572 MB BF16 scratch round-trips over 273 GB/s LPDDR5X during prefill chunks (`n=65..512`, up to **3.29x faster** at `n=128`).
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
| `HOUSHO_I4_DEQUANT_THRESHOLD` | `512` | Token count above which Glimmer INT4 expands to BF16 cuBLAS |
| `HOUSHO_GLIMMER_ATTN_SPLIT` | auto (`2`/`4`/`8`) | Override split-key count in Glimmer `k_attn` |

## Measured Benchmarks on Real GX10 / GB10 Silicon (`gx10-b872`, CUDA 13.0.88, `sm_121`)

### 1. Glimmer 1.5 30B INT4 Projections — `glimmer_i4_check` (52 layers + `lm_head`, cold L2)

| Batch `n` | Before (A100 defaults) | **After (GB10-tuned)** | Speedup | Throughput |
|---:|---:|---:|---:|---:|
| 1 | 58.93 ms | **58.93 ms** | 1.00x | **17.0 tok/s** |
| 8 | 59.64 ms | **59.45 ms** | +0.3% | **134.6 tok/s** |
| 16 | 60.92 ms | **59.95 ms** | +1.6% | **266.9 tok/s** |
| 32 | 73.65 ms | **64.63 ms** | **+14.0%** | **495.1 tok/s** |
| 64 | 128.97 ms | **82.02 ms** | **+57.2% (1.57x)** | **780.3 tok/s** |

*(All shapes verified `rel L2 ~1e-7`, 0 mismatches on determinism, 0 bytes register spills on all GB10 kernels.)*

### 2. Full Glimmer 30B Projections (14.92 GB weights, `FF=21504`, `V=262144`, 64 MiB L2 flush) — Fused INT4 vs Dequant+cuBLAS

| Tokens `n` | Before (A100 path) | **After (GB10 fused INT4)** | Speedup | Throughput | Eff. BW |
|---:|---:|---:|---:|---:|---:|
| 1 | 76.65 ms | **76.57 ms** | 1.00x | 13.1 tok/s | **194.8 GB/s** |
| 8 | 77.37 ms | **76.23 ms** | +1.5% | 104.9 tok/s | **195.7 GB/s** |
| 16 | 78.77 ms | **77.35 ms** | +1.8% | 206.8 tok/s | **192.9 GB/s** |
| 32 | 92.28 ms | **81.35 ms** | **+13.4%** | **393.4 tok/s** | **183.4 GB/s** |
| 64 | 143.65 ms | **91.74 ms** | **+56.6% (1.57x)** | **697.6 tok/s** | **162.6 GB/s** |
| 128 | 569.42 ms (`dq+cuBLAS`) | **173.14 ms** | **3.29x** | **739.3 tok/s** | 86.2 GB/s |
| 192 | 619.10 ms (`dq+cuBLAS`) | **261.61 ms** | **2.37x** | **733.9 tok/s** | 57.0 GB/s |
| 256 | 615.08 ms (`dq+cuBLAS`) | **343.70 ms** | **1.79x** | **744.8 tok/s** | 43.4 GB/s |
| 384 | 651.69 ms (`dq+cuBLAS`) | **506.42 ms** | **1.29x** | **758.3 tok/s** | 29.5 GB/s |
| 512 | 723.30 ms (`dq+cuBLAS`) | **668.80 ms** | **1.08x** | **765.6 tok/s** | 22.3 GB/s |

### 3. Qwen3.8 Flash Next `q8_dense` (`HOUSHO_Q8_SPLIT=8` vs GB10 default `4`, 64 MiB L2 flush)

| Matrix Shape | `T=1` (split=8 → **4**) | `T=8` (split=8 → **4**) | `T=16` (split=8 → **4**) |
|---|---|---|---|
| `qkv` `10240×4096` (44.6 MB) | 0.228 ms → **0.210 ms (+8.6%, 212.4 GB/s)** | 0.235 ms → **0.219 ms (+7.3%)** | 0.245 ms → **0.231 ms (+6.1%)** |
| `ffn` `12288×4096` (53.5 MB) | 0.277 ms → **0.262 ms (+5.7%, 204.1 GB/s)** | 0.281 ms → **0.267 ms (+5.2%)** | 0.378 ms → **0.279 ms (+35.5%)** |
