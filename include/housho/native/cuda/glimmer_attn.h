// Glimmer 30B attention kernels (scalar reference + tiled Tensor Core FlashAttention-2 prefill).
// Exposed so standalone correctness & boundary tests (tests/glimmer_attn_check.cpp) exercise the exact production kernels.
#pragma once

#include "housho/native/glimmer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace housho::native::cuda {

// Single source of truth for empirically calibrated P0/P1 dispatch gates (11-rep median [IQR] on idle GX10 and
// 56%-shared A100; tightened conservatively so no observed loss occurred under that shared-GPU contention,
// trading 0.51-3.75 ms of idle-GX10 52L attention gain in the tightened edge band — not a universal threshold).
// Verified mechanically by tests/glimmer_attn_check.cpp against 104 measured crossover points.
inline bool glimmer_use_prefill_fa2(int run_len, int pos_start) {
    return (run_len >= 64) || (run_len >= 32 && pos_start >= 192) || (run_len >= 16 && pos_start >= 448);
}

inline bool glimmer_use_decode_gqa(int batch_n, int max_pos) {
    return (batch_n >= 16 && max_pos >= 100) || (batch_n >= 4 && max_pos >= 384) || (max_pos >= 1024);
}

// Reference scalar split-key attention (k_attn + k_attn_merge), deterministic.
void glimmer_attn_scalar(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                         const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                         int n, bool full, int slots, int split_s,
                         float * pacc, float * pml, __nv_bfloat16 * out, cudaStream_t stream);

// Tiled FlashAttention-2 prefill attention for a contiguous sequence run [run_start, run_start + run_len)
// where d_seq[t] is constant across the run and d_pos[t] = d_pos[run_start] + (t - run_start).
// Supports both Full-Attention (full=true) and SWA-1024 (full=false, ring buffer length `slots`).
void glimmer_attn_prefill_fa2(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                              const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                              int run_start, int run_len, bool full, int slots,
                              __nv_bfloat16 * out, cudaStream_t stream);

// GQA 16:1 KV-shared decode attention (1 CTA per (item, kv_head, split_s), 16 warps = 512 threads).
// Shares each KV cache vector across all 16 query heads via double-buffered SMEM (exact FP32 Q*K and softmax).
void glimmer_attn_decode_gqa(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                             const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                             int n, bool full, int slots, int split_s,
                             float * pacc, float * pml, __nv_bfloat16 * out, cudaStream_t stream);

// P2 SwiGLU & post-add-norm kernels (FP32 vs BF16-intermediate half-traffic path).
void glimmer_swiglu_scalar(const float * gu, __nv_bfloat16 * act, int n, cudaStream_t stream);
void glimmer_swiglu_vec(const float * gu, __nv_bfloat16 * act, int n, cudaStream_t stream);
void glimmer_swiglu_bf16(const __nv_bfloat16 * gu, __nv_bfloat16 * act, int n, cudaStream_t stream);

}  // namespace housho::native::cuda
