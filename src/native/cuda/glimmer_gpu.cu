#include "housho/native/cuda/device_info.h"
#include "housho/native/cuda/glimmer_attn.h"
#include "housho/native/cuda/glimmer_gpu.h"
#include "housho/native/cuda/glimmer_i4.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

using C = GlimmerConfig;
using bf16 = __nv_bfloat16;

constexpr int H = C::hidden, FF = C::ffn, NH = C::n_head, NKV = C::n_kv, HD = C::head_dim, V = C::vocab;
constexpr int QD = NH * HD;          // 4096
constexpr int KD = NKV * HD;         // 256
constexpr int QKVG = QD + KD + KD + QD;   // fused projection output per token: q, k, v, gate

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char * what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cublas ") + what + " failed: " + std::to_string((int) s));
}

// ---- kernels -------------------------------------------------------------------------------------------------

__device__ float block_sum(float v, float * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x / 32, nw = blockDim.x / 32;
    __syncthreads();
    if (threadIdx.x % 32 == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; ++i) s += sh[i];
    return s;
}

// x[t] = rms(embedding row) without weight
__global__ void k_embed(const bf16 * emb, const int * tok, float * x) {
    __shared__ float sh[32];
    const bf16 * e = emb + (size_t) tok[blockIdx.x] * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float f = __bfloat162float(e[i]);
        ss += f * f;
    }
    const float r = rsqrtf(block_sum(ss, sh) / H + C::rms_eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) x[(size_t) blockIdx.x * H + i] = __bfloat162float(e[i]) * r;
}

// One row of the residual stream per block, 416 threads x 4 float4 = 6656 values, loaded once into registers.
constexpr int NB = 416;
static_assert(NB * 16 == H, "row layout");

__device__ __forceinline__ void load_row(const float * row, float4 (&v)[4], float & ss) {
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ((const float4 *) row)[threadIdx.x + i * NB];
        ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }
}

__device__ __forceinline__ float4 load_w4(const bf16 * w, size_t idx4) {
    const uint2 u = ((const uint2 *) w)[idx4];
    const __nv_bfloat162 a = *(const __nv_bfloat162 *) &u.x, b = *(const __nv_bfloat162 *) &u.y;
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

__device__ __forceinline__ void store_bf16x4(bf16 * out, size_t idx4, float a, float b, float c, float d) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(a, b), hi = __floats2bfloat162_rn(c, d);
    ((uint2 *) out)[idx4] = make_uint2(*(uint32_t *) &lo, *(uint32_t *) &hi);
}

// out = bf16( x * rsqrt(mean(x^2)+eps) * (1 + w) )
__global__ void __launch_bounds__(NB) k_cnorm(const float * x, const bf16 * w, float eps, bf16 * out) {
    __shared__ float sh[32];
    float4 v[4];
    float ss;
    load_row(x + (size_t) blockIdx.x * H, v, ss);
    const float r = rsqrtf(block_sum(ss, sh) / H + eps);
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w, i4);
        store_bf16x4(out + (size_t) blockIdx.x * H, i4, v[i].x * r * (1.f + g.x), v[i].y * r * (1.f + g.y), v[i].z * r * (1.f + g.z),
                     v[i].w * r * (1.f + g.w));
    }
}

// x += cnorm(tmp, w_post, post_eps); then, when w_next is given, out = bf16(cnorm(x, w_next, eps)): the end of one
// sub-layer and the start of the next in one pass over the row.
__global__ void __launch_bounds__(NB) k_post_add_norm(const float * tmp, const bf16 * w_post, float post_eps, float * x, const bf16 * w_next,
                                                      float eps, bf16 * out) {
    __shared__ float sh[32];
    float4 t[4], xv[4];
    float ss;
    load_row(tmp + (size_t) blockIdx.x * H, t, ss);
    const float r1 = rsqrtf(block_sum(ss, sh) / H + post_eps);
    float ss2 = 0.f;
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_post, i4);
        float4 o = ((const float4 *) (x + (size_t) blockIdx.x * H))[i4];
        o.x += t[i].x * r1 * (1.f + g.x);
        o.y += t[i].y * r1 * (1.f + g.y);
        o.z += t[i].z * r1 * (1.f + g.z);
        o.w += t[i].w * r1 * (1.f + g.w);
        ((float4 *) (x + (size_t) blockIdx.x * H))[i4] = o;
        xv[i] = o;
        ss2 += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
    if (!w_next) return;
    const float r2 = rsqrtf(block_sum(ss2, sh) / H + eps);
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_next, i4);
        store_bf16x4(out + (size_t) blockIdx.x * H, i4, xv[i].x * r2 * (1.f + g.x), xv[i].y * r2 * (1.f + g.y), xv[i].z * r2 * (1.f + g.z),
                     xv[i].w * r2 * (1.f + g.w));
    }
}

// P2: Half-traffic BF16-tmp post_add_norm (reads tmp in bf16 via load_w4 = 2x less tmp DRAM traffic,
// while keeping the residual stream x strictly in FP32 so residual accumulation never loses precision).
__global__ void __launch_bounds__(NB) k_post_add_norm_bf16(const bf16 * __restrict__ tmp, const bf16 * __restrict__ w_post, float post_eps,
                                                           float * __restrict__ x, const bf16 * __restrict__ w_next, float eps, bf16 * __restrict__ out) {
    __shared__ float sh[32];
    float4 t[4], xv[4];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        t[i] = load_w4(tmp + (size_t) blockIdx.x * H, i4);
        ss += t[i].x * t[i].x + t[i].y * t[i].y + t[i].z * t[i].z + t[i].w * t[i].w;
    }
    const float r1 = rsqrtf(block_sum(ss, sh) / H + post_eps);
    float ss2 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_post, i4);
        float4 o = ((const float4 *) (x + (size_t) blockIdx.x * H))[i4];
        o.x += t[i].x * r1 * (1.f + g.x);
        o.y += t[i].y * r1 * (1.f + g.y);
        o.z += t[i].z * r1 * (1.f + g.z);
        o.w += t[i].w * r1 * (1.f + g.w);
        ((float4 *) (x + (size_t) blockIdx.x * H))[i4] = o;
        xv[i] = o;
        ss2 += o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    }
    if (!w_next) return;
    const float r2 = rsqrtf(block_sum(ss2, sh) / H + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int i4 = threadIdx.x + i * NB;
        const float4 g = load_w4(w_next, i4);
        store_bf16x4(out + (size_t) blockIdx.x * H, i4, xv[i].x * r2 * (1.f + g.x), xv[i].y * r2 * (1.f + g.y), xv[i].z * r2 * (1.f + g.z),
                     xv[i].w * r2 * (1.f + g.w));
    }
}

// q/k per-head RMS norm, q scale, RoPE (sliding layers), K and V into the cache. grid (n, 36), block 128.
// Heads 0..31: q, 32..33: k, 34..35: v.
__global__ void k_qkprep(const float * qkvg, const int * pos, const int * seq, bool rope, bool full, int slots,
                         float * q_out, bf16 * kc, bf16 * vc) {
    __shared__ float sh[32];
    __shared__ float rot[HD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float * base = qkvg + (size_t) t * QKVG;
    const int p = pos[t], s = seq[t];
    const int slot = full ? p : p % slots;
    const size_t cache_at = ((size_t) s * slots + slot) * KD;
    if (h >= NH + NKV) {
        const int vh = h - NH - NKV;
        vc[cache_at + vh * HD + d] = __float2bfloat16(base[QD + KD + vh * HD + d]);
        return;
    }
    float x = h < NH ? base[h * HD + d] : base[QD + (h - NH) * HD + d];
    const float r = rsqrtf(block_sum(x * x, sh) / HD + C::rms_eps);
    x *= r;
    if (h < NH) x *= C::qk_scale;
    if (rope) {
        rot[d] = x;
        __syncthreads();
        const int i = d & (HD / 2 - 1);
        const float ang = (float) p * powf(C::rope_theta, -2.0f * i / HD);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        const float o = rot[d ^ (HD / 2)];
        x = d < HD / 2 ? x * cs - o * sn : x * cs + o * sn;
    }
    if (h < NH) q_out[(size_t) t * QD + h * HD + d] = x;
    else kc[cache_at + (h - NH) * HD + d] = __float2bfloat16(x);
}

// Attention of one (item, head) per block: 4 warps split the keys, merged with online-softmax statistics.
// The output is multiplied by sigmoid(gate) and stored as bf16 for o_proj. grid (n, 32), block 128.
// Split over the keys (grid z = S blocks per (item, head), keys interleaved over the 4*S warps) so that one long sequence
// fills the GPU; k_attn_merge combines the partial softmax states in a fixed order (deterministic).
__global__ void k_attn(const float * q, const int * pos, const int * seq, const bf16 * kc, const bf16 * vc, bool full,
                       int slots, float * pacc, float * pml) {
    __shared__ float sm[4], sl[4];
    __shared__ float sacc[4][HD];
    const int t = blockIdx.x, head = blockIdx.y, w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int kvh = head / (NH / NKV);
    const int p = pos[t], s = seq[t];
    const int j0 = full ? 0 : max(0, p - C::window + 1);
    float qv[4];
    for (int i = 0; i < 4; ++i) qv[i] = q[(size_t) t * QD + head * HD + lane * 4 + i];
    const float scale = rsqrtf((float) HD);
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int S = gridDim.z;
    for (int j = j0 + blockIdx.z * 4 + w; j <= p; j += 4 * S) {
        const int slot = full ? j : j % slots;
        const size_t at4 = (((size_t) s * slots + slot) * KD + kvh * HD) / 4 + lane;
        const float4 kf = load_w4(kc, at4);
        const float4 vf = load_w4(vc, at4);
        float dot = qv[0] * kf.x + qv[1] * kf.y + qv[2] * kf.z + qv[3] * kf.w;
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float sc = dot * scale;
        const float mn = fmaxf(m, sc);
        const float a = __expf(m - mn), e = __expf(sc - mn);
        l = l * a + e;
        acc[0] = acc[0] * a + e * vf.x;
        acc[1] = acc[1] * a + e * vf.y;
        acc[2] = acc[2] * a + e * vf.z;
        acc[3] = acc[3] * a + e * vf.w;
        m = mn;
    }
    if (lane == 0) sm[w] = m, sl[w] = l;
    for (int i = 0; i < 4; ++i) sacc[w][lane * 4 + i] = acc[i];
    __syncthreads();
    const int d = threadIdx.x;
    float M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float L = 0.f, o = 0.f;
    if (M != -INFINITY)
        for (int i = 0; i < 4; ++i) {
            const float e = sm[i] == -INFINITY ? 0.f : __expf(sm[i] - M);
            L += sl[i] * e;
            o += sacc[i][d] * e;
        }
    const size_t at = ((size_t) t * NH + head) * S + blockIdx.z;
    pacc[at * HD + d] = o;
    if (d == 0) pml[at * 2] = M, pml[at * 2 + 1] = L;
}

// out = bf16( softmax-weighted merge of the S partial states * sigmoid(gate) ), grid (n, 32), block 128
__global__ void k_attn_merge(const float * qkvg, const float * pacc, const float * pml, int S, bf16 * out) {
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const size_t base = ((size_t) t * NH + head) * S;
    float M = -INFINITY;
    for (int i = 0; i < S; ++i) M = fmaxf(M, pml[(base + i) * 2]);
    float L = 0.f, o = 0.f;
    for (int i = 0; i < S; ++i) {
        const float mi = pml[(base + i) * 2];
        const float e = mi == -INFINITY ? 0.f : __expf(mi - M);
        L += pml[(base + i) * 2 + 1] * e;
        o += pacc[(base + i) * HD + d] * e;
    }
    const float g = qkvg[(size_t) t * QKVG + QD + 2 * KD + head * HD + d];
    out[(size_t) t * QD + head * HD + d] = __float2bfloat16(o / L / (1.0f + __expf(-g)));
}

// ---- Tiled Tensor Core FlashAttention-2 prefill kernel (Full-Attention & SWA-1024) -----------------------------
// Each CTA handles BM=64 query tokens of one contiguous sequence run for one query head (4 warps = 128 threads,
// 16 query rows per warp), streaming KV in BN=64 tiles with 48 KiB XOR-swizzled SMEM (sQ + sK + sV, 2 CTAs/SM on
// GB10 100 KiB and 3 CTAs/SM on A100 164 KiB). P stays in registers (exact mma.m16n8k16 A-fragment layout).

__device__ __forceinline__ void fa_mma16816(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fa_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void fa_cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void fa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void fa_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

constexpr int FA_BM = 64;
constexpr int FA_BN = 64;
constexpr int FA_SMEM_BYTES = 3 * FA_BM * HD * 2;  // 49,152 B = 48 KiB

template <bool FULL>
__global__ void __launch_bounds__(128)
k_attn_prefill_fa2(const float * __restrict__ q, const float * __restrict__ qkvg,
                   const int * __restrict__ d_pos, const int * __restrict__ d_seq,
                   const bf16 * __restrict__ kc, const bf16 * __restrict__ vc,
                   int run_start, int run_len, int slots, bf16 * __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 * sQ = (bf16 *) smem_raw;                    // [64][128] XOR-swizzled
    bf16 * sK = sQ + FA_BM * HD;                      // [64][128] XOR-swizzled
    bf16 * sV = sK + FA_BN * HD;                      // [64][128] XOR-swizzled

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int kvh = head / (NH / NKV);

    const int q_base = run_start + (int) blockIdx.x * FA_BM;
    const int run_end = run_start + run_len;
    const int q_end = q_base + FA_BM < run_end ? q_base + FA_BM : run_end;
    const int n_q = q_end - q_base;
    if (n_q <= 0) return;

    // Read sequence slot & start position from device memory (CUDA-graph safe).
    const int s = d_seq[q_base];
    const int p_min = d_pos[q_base];
    const int p_max = p_min + n_q - 1;
    const int k_begin = FULL ? 0 : (p_min - C::window + 1 > 0 ? p_min - C::window + 1 : 0);
    const int k_end = p_max + 1;

    // Stage Q tile [64][128] FP32 -> BF16 into XOR-swizzled sQ (1024 uint4 chunks / 128 threads = 8 each).
#pragma unroll
    for (int idx = tid; idx < FA_BM * 16; idx += 128) {
        const int r = idx >> 4, c8 = idx & 15;
        const int c_swiz = c8 ^ (r & 7);
        const int qi = q_base + r;
        if (qi < q_end) {
            const float * qp = q + (size_t) qi * QD + head * HD + c8 * 8;
            const float4 f0 = ((const float4 *) qp)[0];
            const float4 f1 = ((const float4 *) qp)[1];
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
            ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(*(const uint32_t *) &b0, *(const uint32_t *) &b1,
                                                         *(const uint32_t *) &b2, *(const uint32_t *) &b3);
        } else {
            ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
        }
    }

    const float scale = rsqrtf((float) HD);
    const int r0 = warp * 16 + g;
    const int r1 = r0 + 8;
    const int qp0 = p_min + r0;
    const int qp1 = p_min + r1;
    const bool v0 = (q_base + r0) < q_end;
    const bool v1 = (q_base + r1) < q_end;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O[dt][0] = O[dt][1] = O[dt][2] = O[dt][3] = 0.f;

    const int q_ld_row = warp * 16 + (lane & 15);
    const int q_ld_swiz = q_ld_row & 7;
    const int q_ld_c_bit = lane >> 4;
    const int k_ld_row_off = ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_c_bit = (lane >> 3) & 1;
    const int v_ld_row_off = lane & 15;
    const int v_ld_c_bit = lane >> 4;

    const size_t seq_kv_base = (size_t) s * slots * KD + kvh * HD;
    int slot0 = FULL ? k_begin : (k_begin % slots);

    for (int k0 = k_begin; k0 < k_end; k0 += FA_BN) {
        // 1) Async-copy sK for [k0, k0+64)
#pragma unroll
        for (int idx = tid; idx < FA_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (j < k_end) {
                int slot = FULL ? j : (slot0 + r);
                if (!FULL && slot >= slots) slot -= slots;
                fa_cp_async16(sK + (r * 16 + c_swiz) * 8, kc + seq_kv_base + (size_t) slot * KD + c8 * 8);
            } else {
                ((uint4 *) sK)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        fa_cp_commit();

        // 2) Async-copy sV for [k0, k0+64) (overlapped with Q @ K^T!)
#pragma unroll
        for (int idx = tid; idx < FA_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (j < k_end) {
                int slot = FULL ? j : (slot0 + r);
                if (!FULL && slot >= slots) slot -= slots;
                fa_cp_async16(sV + (r * 16 + c_swiz) * 8, vc + seq_kv_base + (size_t) slot * KD + c8 * 8);
            } else {
                ((uint4 *) sV)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        fa_cp_commit();
        if (!FULL) {
            slot0 += FA_BN;
            if (slot0 >= slots) slot0 -= slots;
        }

        // Wait for sK while sV continues in flight
        fa_cp_wait<1>();
        __syncthreads();

        // 3) GEMM-1: S[16][64] = Q[16][128] @ K[64][128]^T
        float S[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;

#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const int qc8 = (kd * 2 + q_ld_c_bit) ^ q_ld_swiz;
            fa_ldmatrix_x4(a0, a1, a2, a3, sQ + (q_ld_row * 16 + qc8) * 8);
#pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const int kr = kp * 16 + k_ld_row_off;
                const int kc8 = (kd * 2 + k_ld_c_bit) ^ (kr & 7);
                uint32_t b00, b01, b10, b11;
                fa_ldmatrix_x4(b00, b01, b10, b11, sK + (kr * 16 + kc8) * 8);
                fa_mma16816(S[kp * 2],     a0, a1, a2, a3, b00, b01);
                fa_mma16816(S[kp * 2 + 1], a0, a1, a2, a3, b10, b11);
            }
        }

        // 4) Scale + exact Full / SWA-1024 causal/window mask
        const bool need_mask = (k0 + FA_BN - 1 > p_min) || (!FULL && (k0 < p_max - C::window + 1)) || (k0 + FA_BN > k_end);
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (!need_mask) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j][0] *= scale; S[j][1] *= scale; S[j][2] *= scale; S[j][3] *= scale;
                tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1]));
                tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3]));
            }
        } else {
            const int wlo0 = FULL ? 0 : (qp0 - C::window + 1);
            const int wlo1 = FULL ? 0 : (qp1 - C::window + 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col0 = k0 + j * 8 + 2 * t;
                const int col1 = col0 + 1;
                const bool ok00 = v0 && col0 < k_end && col0 <= qp0 && (FULL || col0 >= wlo0);
                const bool ok01 = v0 && col1 < k_end && col1 <= qp0 && (FULL || col1 >= wlo0);
                const bool ok10 = v1 && col0 < k_end && col0 <= qp1 && (FULL || col0 >= wlo1);
                const bool ok11 = v1 && col1 < k_end && col1 <= qp1 && (FULL || col1 >= wlo1);
                S[j][0] = ok00 ? S[j][0] * scale : -INFINITY;
                S[j][1] = ok01 ? S[j][1] * scale : -INFINITY;
                S[j][2] = ok10 ? S[j][2] * scale : -INFINITY;
                S[j][3] = ok11 ? S[j][3] * scale : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1]));
                tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3]));
            }
        }
        // Row-wise max across the 4 lanes sharing row g / g+8 (t=0..3)
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m0, tm0);
        const float mn1 = fmaxf(m1, tm1);
        const float a0_sc = (m0 == -INFINITY) ? 0.f : __expf(m0 - mn0);
        const float a1_sc = (m1 == -INFINITY) ? 0.f : __expf(m1 - mn1);

        // Rescale running O and l (guarding against -INF - (-INF) NaN)
        l0 *= a0_sc;
        l1 *= a1_sc;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            O[dt][0] *= a0_sc; O[dt][1] *= a0_sc;
            O[dt][2] *= a1_sc; O[dt][3] *= a1_sc;
        }

        // Compute P = exp(S - mn), accumulate rowsum, and pack P directly into BF16 MMA A-fragments!
        float sum0 = 0.f, sum1 = 0.f;
        uint32_t P_frag[4][4];
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int j0 = kp * 2, j1 = kp * 2 + 1;
            const float p00 = (S[j0][0] == -INFINITY) ? 0.f : __expf(S[j0][0] - mn0);
            const float p01 = (S[j0][1] == -INFINITY) ? 0.f : __expf(S[j0][1] - mn0);
            const float p02 = (S[j0][2] == -INFINITY) ? 0.f : __expf(S[j0][2] - mn1);
            const float p03 = (S[j0][3] == -INFINITY) ? 0.f : __expf(S[j0][3] - mn1);
            const float p10 = (S[j1][0] == -INFINITY) ? 0.f : __expf(S[j1][0] - mn0);
            const float p11 = (S[j1][1] == -INFINITY) ? 0.f : __expf(S[j1][1] - mn0);
            const float p12 = (S[j1][2] == -INFINITY) ? 0.f : __expf(S[j1][2] - mn1);
            const float p13 = (S[j1][3] == -INFINITY) ? 0.f : __expf(S[j1][3] - mn1);
            sum0 += p00 + p01 + p10 + p11;
            sum1 += p02 + p03 + p12 + p13;
            const __nv_bfloat162 f0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 f1 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 f2 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 f3 = __floats2bfloat162_rn(p12, p13);
            P_frag[kp][0] = *(const uint32_t *) &f0;
            P_frag[kp][1] = *(const uint32_t *) &f1;
            P_frag[kp][2] = *(const uint32_t *) &f2;
            P_frag[kp][3] = *(const uint32_t *) &f3;
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0;
        l1 += sum1;
        m0 = mn0;
        m1 = mn1;

        // Wait for sV before GEMM-2
        fa_cp_wait<0>();
        __syncthreads();

        // 5) GEMM-2: O[16][128] += P[16][64] @ V[64][128]
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int vr = kp * 16 + v_ld_row_off;
            const int v_swiz = vr & 7;
            const uint32_t pa0 = P_frag[kp][0], pa1 = P_frag[kp][1], pa2 = P_frag[kp][2], pa3 = P_frag[kp][3];
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc8 = (dp * 2 + v_ld_c_bit) ^ v_swiz;
                uint32_t vb00, vb01, vb10, vb11;
                fa_ldmatrix_x4_trans(vb00, vb01, vb10, vb11, sV + (vr * 16 + vc8) * 8);
                fa_mma16816(O[dp * 2],     pa0, pa1, pa2, pa3, vb00, vb01);
                fa_mma16816(O[dp * 2 + 1], pa0, pa1, pa2, pa3, vb10, vb11);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize O by 1/l, multiply by sigmoid(gate), store bf16x2
    const float inv_l0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv_l1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int qi0 = q_base + r0;
    const int qi1 = q_base + r1;
    if (v0) {
        const float * g0 = qkvg + (size_t) qi0 * QKVG + QD + 2 * KD + head * HD;
        bf16 * o0 = out + (size_t) qi0 * QD + head * HD;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + 2 * t;
            const float y0 = O[dt][0] * inv_l0 / (1.f + __expf(-g0[d0]));
            const float y1 = O[dt][1] * inv_l0 / (1.f + __expf(-g0[d0 + 1]));
            *(__nv_bfloat162 *) (o0 + d0) = __floats2bfloat162_rn(y0, y1);
        }
    }
    if (v1) {
        const float * g1 = qkvg + (size_t) qi1 * QKVG + QD + 2 * KD + head * HD;
        bf16 * o1 = out + (size_t) qi1 * QD + head * HD;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + 2 * t;
            const float y0 = O[dt][2] * inv_l1 / (1.f + __expf(-g1[d0]));
            const float y1 = O[dt][3] * inv_l1 / (1.f + __expf(-g1[d0 + 1]));
            *(__nv_bfloat162 *) (o1 + d0) = __floats2bfloat162_rn(y0, y1);
        }
    }
}

// ---- P1: Tensor Core GQA 16:1 KV-Shared Decode Attention (Full-Attention & SWA-1024) --------------------------
// Glimmer has NH=32, NKV=2 -> exactly 16 query heads per KV head, matching mma.m16n8k16's M=16 tile!
// One CTA per (item, kv_head, split_s) with 4 warps (128 threads) holds Q[16][128] permanently in registers,
// streams BN=64 KV pairs via 128-bit cp.async into 36 KiB XOR-swizzled SMEM (overlapping sV with Q@K^T), and
// splits the 64 keys across the 4 warps (16 keys/warp) using Tensor Core mma.m16n8k16 for both Q@K^T and P@V.

constexpr int DEC_BN = 64;

template <bool FULL>
__global__ void __launch_bounds__(128)
k_attn_decode_gqa(const float * __restrict__ q, const int * __restrict__ d_pos, const int * __restrict__ d_seq,
                  const bf16 * __restrict__ kc, const bf16 * __restrict__ vc,
                  int slots, float * __restrict__ pacc, float * __restrict__ pml) {
    __shared__ __align__(16) bf16 sK[DEC_BN * HD];        // 16 KiB (reused for 4-warp O reduction)
    __shared__ __align__(16) bf16 sV[DEC_BN * HD];        // 16 KiB (contiguous with sK -> 32 KiB = 4*16*128 float)
    __shared__ __align__(16) bf16 sQ[16 * HD];            //  4 KiB (reused for 4-warp (m,l) reduction)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int item = blockIdx.x;
    const int kvh = blockIdx.y;        // 0..1
    const int sp = blockIdx.z;         // 0..S-1
    const int S = gridDim.z;
    const int head0 = kvh * 16;

    const int p = d_pos[item];
    const int s = d_seq[item];
    const int j0 = FULL ? 0 : (p - C::window + 1 > 0 ? p - C::window + 1 : 0);
    const int total_keys = p - j0 + 1;
    const int chunk = (total_keys + S - 1) / S;
    const int k_start = j0 + sp * chunk;
    const int k_end = (k_start + chunk < p + 1) ? (k_start + chunk) : (p + 1);

    if (k_start >= k_end) {
#pragma unroll
        for (int qh = 0; qh < 16; ++qh) {
            const size_t at = ((size_t) item * NH + head0 + qh) * S + sp;
            pacc[at * HD + tid] = 0.f;
            if (tid == 0) pml[at * 2] = -INFINITY, pml[at * 2 + 1] = 0.f;
        }
        return;
    }

    // 1) Stage Q[16][128] (all 16 Q-heads sharing kvh) FP32 -> BF16 into XOR-swizzled sQ (256 chunks / 128 threads = 2 each)
#pragma unroll
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int r = idx >> 4, c8 = idx & 15;
        const int c_swiz = c8 ^ (r & 7);
        const float * qp = q + (size_t) item * QD + (head0 + r) * HD + c8 * 8;
        const float4 f0 = ((const float4 *) qp)[0];
        const float4 f1 = ((const float4 *) qp)[1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
        ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(*(const uint32_t *) &b0, *(const uint32_t *) &b1,
                                                     *(const uint32_t *) &b2, *(const uint32_t *) &b3);
    }
    __syncthreads();

    // Load Q[16][128] permanently into registers (32 regs/thread) so sQ is never read again inside the KV loop!
    uint32_t qf[8][4];
    const int q_ld_row = lane & 15;
    const int q_ld_swiz = q_ld_row & 7;
    const int q_ld_c_bit = lane >> 4;
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int qc8 = (kd * 2 + q_ld_c_bit) ^ q_ld_swiz;
        fa_ldmatrix_x4(qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], sQ + (q_ld_row * 16 + qc8) * 8);
    }

    const float scale = rsqrtf((float) HD);
    const int k_ld_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int k_ld_swiz = k_ld_row & 7;
    const int k_ld_c_bit = (lane >> 3) & 1;
    const int v_ld_row = warp * 16 + (lane & 15);
    const int v_ld_swiz = v_ld_row & 7;
    const int v_ld_c_bit = lane >> 4;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.f, l1 = 0.f;
    float O[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O[dt][0] = O[dt][1] = O[dt][2] = O[dt][3] = 0.f;

    const size_t seq_kv_base = (size_t) s * slots * KD + kvh * HD;
    int slot0 = FULL ? k_start : (k_start % slots);

    for (int k0 = k_start; k0 < k_end; k0 += DEC_BN) {
        // Async-copy sK[64][128]
#pragma unroll
        for (int idx = tid; idx < DEC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (j < k_end) {
                int slot = FULL ? j : (slot0 + r);
                if (!FULL && slot >= slots) slot -= slots;
                fa_cp_async16(sK + (r * 16 + c_swiz) * 8, kc + seq_kv_base + (size_t) slot * KD + c8 * 8);
            } else {
                ((uint4 *) sK)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        fa_cp_commit();

        // Async-copy sV[64][128] (overlapped with Q @ K^T!)
#pragma unroll
        for (int idx = tid; idx < DEC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (j < k_end) {
                int slot = FULL ? j : (slot0 + r);
                if (!FULL && slot >= slots) slot -= slots;
                fa_cp_async16(sV + (r * 16 + c_swiz) * 8, vc + seq_kv_base + (size_t) slot * KD + c8 * 8);
            } else {
                ((uint4 *) sV)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        fa_cp_commit();
        if (!FULL) {
            slot0 += DEC_BN;
            if (slot0 >= slots) slot0 -= slots;
        }

        fa_cp_wait<1>();
        __syncthreads();

        const int wk0 = k0 + warp * 16;
        uint32_t pa0 = 0, pa1 = 0, pa2 = 0, pa3 = 0;
        if (wk0 < k_end) {
            // GEMM-1: S[16][16] = Q[16][128] @ K[warp*16..+15][128]^T
            float S0[4] = {0.f, 0.f, 0.f, 0.f};
            float S1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int kc8 = (kd * 2 + k_ld_c_bit) ^ k_ld_swiz;
                uint32_t b00, b01, b10, b11;
                fa_ldmatrix_x4(b00, b01, b10, b11, sK + (k_ld_row * 16 + kc8) * 8);
                fa_mma16816(S0, qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], b00, b01);
                fa_mma16816(S1, qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], b10, b11);
            }
            if (wk0 + 16 <= k_end) {
                S0[0] *= scale; S0[1] *= scale; S0[2] *= scale; S0[3] *= scale;
                S1[0] *= scale; S1[1] *= scale; S1[2] *= scale; S1[3] *= scale;
            } else {
                const int c0 = wk0 + 2 * t, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
                S0[0] = c0 < k_end ? S0[0] * scale : -INFINITY;
                S0[1] = c1 < k_end ? S0[1] * scale : -INFINITY;
                S0[2] = c0 < k_end ? S0[2] * scale : -INFINITY;
                S0[3] = c1 < k_end ? S0[3] * scale : -INFINITY;
                S1[0] = c2 < k_end ? S1[0] * scale : -INFINITY;
                S1[1] = c3 < k_end ? S1[1] * scale : -INFINITY;
                S1[2] = c2 < k_end ? S1[2] * scale : -INFINITY;
                S1[3] = c3 < k_end ? S1[3] * scale : -INFINITY;
            }
            float tm0 = fmaxf(fmaxf(S0[0], S0[1]), fmaxf(S1[0], S1[1]));
            float tm1 = fmaxf(fmaxf(S0[2], S0[3]), fmaxf(S1[2], S1[3]));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float mn0 = fmaxf(m0, tm0);
            const float mn1 = fmaxf(m1, tm1);
            const float a0_sc = (m0 == -INFINITY) ? 0.f : __expf(m0 - mn0);
            const float a1_sc = (m1 == -INFINITY) ? 0.f : __expf(m1 - mn1);
            l0 *= a0_sc;
            l1 *= a1_sc;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                O[dt][0] *= a0_sc; O[dt][1] *= a0_sc;
                O[dt][2] *= a1_sc; O[dt][3] *= a1_sc;
            }
            const float p00 = (S0[0] == -INFINITY) ? 0.f : __expf(S0[0] - mn0);
            const float p01 = (S0[1] == -INFINITY) ? 0.f : __expf(S0[1] - mn0);
            const float p02 = (S0[2] == -INFINITY) ? 0.f : __expf(S0[2] - mn1);
            const float p03 = (S0[3] == -INFINITY) ? 0.f : __expf(S0[3] - mn1);
            const float p10 = (S1[0] == -INFINITY) ? 0.f : __expf(S1[0] - mn0);
            const float p11 = (S1[1] == -INFINITY) ? 0.f : __expf(S1[1] - mn0);
            const float p12 = (S1[2] == -INFINITY) ? 0.f : __expf(S1[2] - mn1);
            const float p13 = (S1[3] == -INFINITY) ? 0.f : __expf(S1[3] - mn1);
            float sum0 = p00 + p01 + p10 + p11;
            float sum1 = p02 + p03 + p12 + p13;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 += sum0;
            l1 += sum1;
            m0 = mn0;
            m1 = mn1;

            const __nv_bfloat162 f0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 f1 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 f2 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 f3 = __floats2bfloat162_rn(p12, p13);
            pa0 = *(const uint32_t *) &f0;
            pa1 = *(const uint32_t *) &f1;
            pa2 = *(const uint32_t *) &f2;
            pa3 = *(const uint32_t *) &f3;
        }

        fa_cp_wait<0>();
        __syncthreads();

        if (wk0 < k_end) {
            // GEMM-2: O[16][128] += P[16][16] @ V[warp*16..+15][128]
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc8 = (dp * 2 + v_ld_c_bit) ^ v_ld_swiz;
                uint32_t vb00, vb01, vb10, vb11;
                fa_ldmatrix_x4_trans(vb00, vb01, vb10, vb11, sV + (v_ld_row * 16 + vc8) * 8);
                fa_mma16816(O[dp * 2],     pa0, pa1, pa2, pa3, vb00, vb01);
                fa_mma16816(O[dp * 2 + 1], pa0, pa1, pa2, pa3, vb10, vb11);
            }
        }
        __syncthreads();
    }

    // 4-warp reduction reusing sK (warps 0..1: 4096 floats), sV (warps 2..3: 4096 floats), and sQ (4*16*2 floats)
    float * sO_w = (warp < 2 ? (float *) sK : (float *) sV) + (warp & 1) * (16 * HD);
    float * sML = (float *) sQ;      // [4][16][2]
    if (t == 0) {
        sML[(warp * 16 + g) * 2] = m0;
        sML[(warp * 16 + g) * 2 + 1] = l0;
        sML[(warp * 16 + g + 8) * 2] = m1;
        sML[(warp * 16 + g + 8) * 2 + 1] = l1;
    }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + 2 * t;
        sO_w[g * HD + d0] = O[dt][0];
        sO_w[g * HD + d0 + 1] = O[dt][1];
        sO_w[(g + 8) * HD + d0] = O[dt][2];
        sO_w[(g + 8) * HD + d0 + 1] = O[dt][3];
    }
    __syncthreads();

    const float * sO0 = (const float *) sK;
    const float * sO1 = (const float *) sV;
    const int d = tid;  // 0..127
#pragma unroll
    for (int qh = 0; qh < 16; ++qh) {
        const float mw0 = sML[(0 * 16 + qh) * 2], lw0 = sML[(0 * 16 + qh) * 2 + 1];
        const float mw1 = sML[(1 * 16 + qh) * 2], lw1 = sML[(1 * 16 + qh) * 2 + 1];
        const float mw2 = sML[(2 * 16 + qh) * 2], lw2 = sML[(2 * 16 + qh) * 2 + 1];
        const float mw3 = sML[(3 * 16 + qh) * 2], lw3 = sML[(3 * 16 + qh) * 2 + 1];
        const float M = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
        float L = 0.f, o = 0.f;
        if (M != -INFINITY) {
            const float e0 = mw0 == -INFINITY ? 0.f : __expf(mw0 - M);
            const float e1 = mw1 == -INFINITY ? 0.f : __expf(mw1 - M);
            const float e2 = mw2 == -INFINITY ? 0.f : __expf(mw2 - M);
            const float e3 = mw3 == -INFINITY ? 0.f : __expf(mw3 - M);
            L = lw0 * e0 + lw1 * e1 + lw2 * e2 + lw3 * e3;
            o = sO0[(0 * 16 + qh) * HD + d] * e0 + sO0[(1 * 16 + qh) * HD + d] * e1
              + sO1[(0 * 16 + qh) * HD + d] * e2 + sO1[(1 * 16 + qh) * HD + d] * e3;
        }
        const size_t at = ((size_t) item * NH + head0 + qh) * S + sp;
        pacc[at * HD + d] = o;
        if (d == 0) pml[at * 2] = M, pml[at * 2 + 1] = L;
    }
}

// act = bf16( silu(gate) * up ); gu rows are [gate (FF) | up (FF)]
__global__ void k_swiglu(const float * gu, bf16 * act, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * FF) return;
    const size_t t = i / FF, c = i % FF;
    const float g = gu[t * 2 * FF + c], u = gu[t * 2 * FF + FF + c];
    act[i] = __float2bfloat16(g / (1.0f + __expf(-g)) * u);
}

// P2: Division-free 128-bit float4 read + 64-bit uint2 bf16x4 coalesced write SwiGLU (bitwise identical to k_swiglu).
static_assert(FF % 4 == 0, "FF must be a multiple of 4 for k_swiglu_vec");
__global__ void __launch_bounds__(256) k_swiglu_vec(const float * __restrict__ gu, bf16 * __restrict__ act) {
    const size_t c4 = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (c4 >= (size_t) (FF / 4)) return;
    const size_t t = (size_t) blockIdx.y;
    const float * row = gu + t * (2 * FF);
    const float4 g = ((const float4 *) row)[c4];
    const float4 u = ((const float4 *) (row + FF))[c4];
    store_bf16x4(act + t * FF, c4,
                 g.x / (1.0f + __expf(-g.x)) * u.x,
                 g.y / (1.0f + __expf(-g.y)) * u.y,
                 g.z / (1.0f + __expf(-g.z)) * u.z,
                 g.w / (1.0f + __expf(-g.w)) * u.w);
}

// P2: Half-traffic BF16-intermediate SwiGLU (reads gate & up in bf16x4 = 2x less gu DRAM traffic on GB10/A100).
__global__ void __launch_bounds__(256) k_swiglu_bf16(const bf16 * __restrict__ gu, bf16 * __restrict__ act) {
    const size_t c4 = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (c4 >= (size_t) (FF / 4)) return;
    const size_t t = (size_t) blockIdx.y;
    const bf16 * row = gu + t * (2 * FF);
    const float4 g = load_w4(row, c4);
    const float4 u = load_w4(row + FF, c4);
    store_bf16x4(act + t * FF, c4,
                 g.x / (1.0f + __expf(-g.x)) * u.x,
                 g.y / (1.0f + __expf(-g.y)) * u.y,
                 g.z / (1.0f + __expf(-g.z)) * u.z,
                 g.w / (1.0f + __expf(-g.w)) * u.w);
}

// final norm of the wanted rows: bf16( x * rsqrt(mean+eps) * w )
__global__ void k_final_norm(const float * x, const int * rows, const bf16 * w, bf16 * out) {
    __shared__ float sh[32];
    const float * row = x + (size_t) rows[blockIdx.x] * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += row[i] * row[i];
    const float r = rsqrtf(block_sum(ss, sh) / H + C::rms_eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        out[(size_t) blockIdx.x * H + i] = __float2bfloat16(row[i] * r * __bfloat162float(w[i]));
}

__global__ void k_softcap(float * z, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] = C::softcap * tanhf(z[i] * C::logit_mult / C::softcap);
}

__global__ void k_argmax(const float * z, int * out) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    const float4 * row4 = (const float4 *) (z + (size_t) blockIdx.x * V);
    float v = -INFINITY;
    int idx = 0;
    for (int i4 = threadIdx.x; i4 < V / 4; i4 += blockDim.x) {
        const float4 f = row4[i4];
        const int base = i4 * 4;
        if (f.x > v) v = f.x, idx = base;
        if (f.y > v) v = f.y, idx = base + 1;
        if (f.z > v) v = f.z, idx = base + 2;
        if (f.w > v) v = f.w, idx = base + 3;
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

}  // namespace

// ---- public attention entry points (shared with tests/glimmer_attn_check.cpp) ---------------------------------

void glimmer_attn_scalar(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                         const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                         int n, bool full, int slots, int split_s,
                         float * pacc, float * pml, __nv_bfloat16 * out, cudaStream_t stream) {
    if (n <= 0) return;
    k_attn<<<dim3(n, NH, split_s), 128, 0, stream>>>(q, d_pos, d_seq, kc, vc, full, slots, pacc, pml);
    k_attn_merge<<<dim3(n, NH), 128, 0, stream>>>(qkvg, pacc, pml, split_s, out);
}

void glimmer_attn_prefill_fa2(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                              const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                              int run_start, int run_len, bool full, int slots,
                              __nv_bfloat16 * out, cudaStream_t stream) {
    if (run_len <= 0) return;
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    static bool configured[16] = {};
    if (!configured[dev_id]) {
        ck(cudaFuncSetAttribute(k_attn_prefill_fa2<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM_BYTES), "fa2 smem");
        ck(cudaFuncSetAttribute(k_attn_prefill_fa2<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA_SMEM_BYTES), "fa2 smem");
        configured[dev_id] = true;
    }
    const dim3 grid((run_len + FA_BM - 1) / FA_BM, NH);
    if (full) {
        k_attn_prefill_fa2<true><<<grid, 128, FA_SMEM_BYTES, stream>>>(q, qkvg, d_pos, d_seq, kc, vc, run_start, run_len, slots, out);
    } else {
        k_attn_prefill_fa2<false><<<grid, 128, FA_SMEM_BYTES, stream>>>(q, qkvg, d_pos, d_seq, kc, vc, run_start, run_len, slots, out);
    }
}

void glimmer_attn_decode_gqa(const float * q, const float * qkvg, const int * d_pos, const int * d_seq,
                             const __nv_bfloat16 * kc, const __nv_bfloat16 * vc,
                             int n, bool full, int slots, int split_s,
                             float * pacc, float * pml, __nv_bfloat16 * out, cudaStream_t stream) {
    if (n <= 0) return;
    const dim3 grid(n, NKV, split_s);
    if (full) {
        k_attn_decode_gqa<true><<<grid, 128, 0, stream>>>(q, d_pos, d_seq, kc, vc, slots, pacc, pml);
    } else {
        k_attn_decode_gqa<false><<<grid, 128, 0, stream>>>(q, d_pos, d_seq, kc, vc, slots, pacc, pml);
    }
    k_attn_merge<<<dim3(n, NH), 128, 0, stream>>>(qkvg, pacc, pml, split_s, out);
}

void glimmer_swiglu_scalar(const float * gu, __nv_bfloat16 * act, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_swiglu<<<(unsigned) (((size_t) n * FF + 255) / 256), 256, 0, stream>>>(gu, act, n);
}

void glimmer_swiglu_vec(const float * gu, __nv_bfloat16 * act, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_swiglu_vec<<<dim3((FF / 4 + 255) / 256, (unsigned) n), 256, 0, stream>>>(gu, act);
}

void glimmer_swiglu_bf16(const __nv_bfloat16 * gu, __nv_bfloat16 * act, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_swiglu_bf16<<<dim3((FF / 4 + 255) / 256, (unsigned) n), 256, 0, stream>>>(gu, act);
}

// ---- engine ----------------------------------------------------------------------------------------------------

struct GlimmerGpu::Impl {
    Options opt;
    int slots_swa = 0;            // ring length of the sliding layers
    int num_sms = 108;
    int attn_split_override = 0;
    bool prefill_fa2 = true;
    bool decode_gqa = true;
    bool p2_opt = true;
    int i4_dequant_threshold = I4_MAX_TOKENS;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    size_t bytes = 0;

    // A projection: bf16 weights, or the INT4 form (glimmer_i4.h)
    struct Linear {
        bf16 * w = nullptr;
        I4Matrix q;
        bool i4 = false;
        int out = 0, in = 0;
    };
    struct Layer {
        bf16 *w_in, *w_pa, *w_pf, *w_po;      // norms
        Linear wqkvg, wo, wgu, wdown;         // fused q|k|v|gate, o, fused gate|up, down
        bf16 *kc, *vc;                         // caches of all sequence slots
    };
    std::vector<Layer> layers;
    bf16 *emb = nullptr, *w_final = nullptr;
    Linear lm_head;
    std::vector<void *> owned;                 // every cudaMalloc made through alloc()
    std::vector<I4Matrix> i4_owned;
    void * cublas_ws = nullptr;                // fixed workspace: cuBLAS must not allocate while a graph is captured
    std::map<long, cudaGraphExec_t> graphs;    // whole-step graphs by (items, wanted rows), for steps of up to 64 items
    std::map<long, int> seen;
    bf16 * scratch = nullptr;                  // dequantised weights for steps of more than 64 tokens
    size_t scratch_elems = 0;

    // step buffers
    float *x = nullptr, *tmp = nullptr, *qkvg = nullptr, *q = nullptr, *gu = nullptr, *logits_d = nullptr;
    float *pacc = nullptr, *pml = nullptr;
    bf16 *hb = nullptr, *attb = nullptr, *actb = nullptr, *hfin = nullptr;
    int *d_tok = nullptr, *d_pos = nullptr, *d_seq = nullptr, *d_rows = nullptr, *d_arg = nullptr;
    int *h_tok = nullptr, *h_pos = nullptr, *h_seq = nullptr, *h_rows = nullptr, *h_arg = nullptr;

    std::vector<float> logits_h;
    std::vector<int> argmax_h;
    int n_wanted = 0;
    double ms = 0;
    std::vector<int> cap_layers;
    std::vector<float> cap_embed;
    std::map<int, std::vector<float>> cap;

    template <class T> T * alloc(size_t n) {
        void * p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        bytes += n * sizeof(T);
        owned.push_back(p);
        return (T *) p;
    }
    bf16 * upload(const uint16_t * host, size_t n) {
        bf16 * d = alloc<bf16>(n);
        ck(cudaMemcpy(d, host, n * 2, cudaMemcpyHostToDevice), "upload");
        return d;
    }
    const uint16_t * tensor(const SafeTensors & st, const std::string & name, size_t numel) {
        const StTensor & t = st.get(name);
        if (t.dtype != StDtype::BF16 || (size_t) t.numel() != numel) throw std::runtime_error("glimmer: unexpected tensor " + name);
        return (const uint16_t *) t.data;
    }
    bf16 * upload_cat(const SafeTensors & st, const std::vector<std::pair<std::string, size_t>> & parts) {
        size_t total = 0;
        for (auto & p : parts) total += p.second;
        bf16 * d = alloc<bf16>(total);
        size_t off = 0;
        for (auto & p : parts) {
            ck(cudaMemcpy(d + off, tensor(st, p.first, p.second), p.second * 2, cudaMemcpyHostToDevice), "upload");
            off += p.second;
        }
        return d;
    }

    // Load the listed tensors (stacked in rows) as one projection of shape [out][in].
    Linear make_linear(const SafeTensors & st, const std::vector<std::pair<std::string, size_t>> & parts, int out, int in, bool i4) {
        Linear l;
        l.out = out, l.in = in, l.i4 = i4;
        size_t total = 0;
        for (auto & p : parts) total += p.second;
        if (total != (size_t) out * in) throw std::runtime_error("glimmer: projection shape mismatch");
        if (!i4) {
            l.w = upload_cat(st, parts);
            return l;
        }
        bf16 * tmp = nullptr;
        ck(cudaMalloc(&tmp, total * 2), "cudaMalloc");
        size_t off = 0;
        for (auto & p : parts) {
            ck(cudaMemcpy(tmp + off, tensor(st, p.first, p.second), p.second * 2, cudaMemcpyHostToDevice), "upload");
            off += p.second;
        }
        i4_alloc(l.q, out, in, opt.group);
        i4_quantize(l.q, tmp, stream);
        ck(cudaStreamSynchronize(stream), "quantize");
        cudaFree(tmp);
        bytes += l.q.bytes();
        i4_owned.push_back(l.q);
        return l;
    }

    // Synthetic non-zero linear projection with identical layout/bytes to real weights (for E2E timing/thermal tests).
    Linear make_linear_synthetic(int out, int in, bool i4) {
        Linear l;
        l.out = out, l.in = in, l.i4 = i4;
        if (!i4) {
            l.w = alloc<bf16>((size_t) out * in);
            ck(cudaMemset(l.w, 0x3C, (size_t) out * in * 2), "syn w");
            return l;
        }
        i4_alloc(l.q, out, in, opt.group);
        const size_t groups = (size_t) (out / 16) * (in / opt.group) * 16;
        ck(cudaMemset(l.q.q, 0x5A, (size_t) out * in / 2), "syn q");
        ck(cudaMemset(l.q.scale, 0x20, groups * 2), "syn scale");
        ck(cudaMemset(l.q.zero, 8, groups), "syn zero");
        bytes += l.q.bytes();
        i4_owned.push_back(l.q);
        return l;
    }

    // Y[n][out] (float32) = X[n][in] (bf16) * W[out][in]^T
    void gemm(const Linear & l, const bf16 * X, int n, float * Y) {
        if (!l.i4) {
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, l.w, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_32F, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx");
            return;
        }
        if (n <= I4_MAX_TOKENS) {
            i4_gemm(l.q, X, n, Y, stream);
        } else if (n > i4_dequant_threshold && (size_t) l.out * l.in <= scratch_elems) {
            // many tokens: the step is compute bound, so expand the weights once and let cuBLAS do the product
            i4_dequant(l.q, scratch, stream);
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, scratch, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_32F, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx");
        } else {
            for (int c = 0; c < n; c += I4_MAX_TOKENS)
                i4_gemm(l.q, X + (size_t) c * l.in, std::min(I4_MAX_TOKENS, n - c), Y + (size_t) c * l.out, stream);
        }
    }

    // Same FP32 MMA accumulation, writing BF16 output (halves intermediate DRAM traffic for gu and tmp!).
    void gemm_bf16(const Linear & l, const bf16 * X, int n, bf16 * Y) {
        if (!l.i4) {
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, l.w, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_16BF, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx bf16");
            return;
        }
        if (n <= I4_MAX_TOKENS) {
            i4_gemm_bf16(l.q, X, n, Y, stream);
        } else if (n > i4_dequant_threshold && (size_t) l.out * l.in <= scratch_elems) {
            i4_dequant(l.q, scratch, stream);
            const float alpha = 1.f, beta = 0.f;
            ckb(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, l.out, n, l.in, &alpha, scratch, CUDA_R_16BF, l.in, X, CUDA_R_16BF, l.in, &beta, Y,
                             CUDA_R_16BF, l.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "GemmEx bf16");
        } else {
            for (int c = 0; c < n; c += I4_MAX_TOKENS)
                i4_gemm_bf16(l.q, X + (size_t) c * l.in, std::min(I4_MAX_TOKENS, n - c), Y + (size_t) c * l.out, stream);
        }
    }
};

GlimmerGpu::GlimmerGpu(const SafeTensors & st, const Options & opt) : p_(new Impl) {
    Impl & m = *p_;
    m.opt = opt;
    if (opt.max_tokens < 1 || opt.n_seq < 1 || opt.ctx_max < 1) throw std::runtime_error("glimmer: bad options");
    ck(cudaSetDevice(opt.device), "cudaSetDevice");
    const auto & dev = device_info(opt.device);
    m.num_sms = dev.num_sms;
    if (const char * e = getenv("HOUSHO_GLIMMER_ATTN_SPLIT")) m.attn_split_override = std::max(0, atoi(e));
    if (const char * e = getenv("HOUSHO_GLIMMER_PREFILL_FA2")) m.prefill_fa2 = (atoi(e) != 0);
    if (const char * e = getenv("HOUSHO_GLIMMER_DECODE_GQA")) m.decode_gqa = (atoi(e) != 0);
    if (const char * e = getenv("HOUSHO_GLIMMER_P2_OPT")) m.p2_opt = (atoi(e) != 0);
    // Bandwidth-aware INT4 dequantization crossover (verified by 11-rep interleaved median+IQR sweep):
    // - GX10/GB10 (273 GB/s LPDDR5X): fused INT4 beats dequant+cuBLAS through n=512 (662 ms vs 719 ms).
    // - A100 (1935 GB/s HBM2e): with g128+ldmatrix.x4 (~40.0 ms/64 tok) vs coalesced dequant (~52.1 ms)+cuBLAS,
    //   fused INT4 wins through n=160 (n=96: 68.0 vs 100.8 ms, n=128: 81.1 vs 101.4 ms, n=160: 109.1 vs 119.9 ms)
    //   and dequant+cuBLAS takes over at n=192 (120.6 vs 122.7 ms).
    if (const char * e = getenv("HOUSHO_I4_DEQUANT_THRESHOLD")) {
        m.i4_dequant_threshold = std::max(I4_MAX_TOKENS, atoi(e));
    } else {
        m.i4_dequant_threshold = dev.is_gx10() ? 512 : 160;
    }
    ck(cudaStreamCreate(&m.stream), "stream");
    ck(cudaEventCreate(&m.ev0), "event");
    ck(cudaEventCreate(&m.ev1), "event");
    ckb(cublasCreate(&m.cublas), "create");
    ckb(cublasSetStream(m.cublas, m.stream), "setstream");
    m.cublas_ws = m.alloc<char>(64u << 20);
    ckb(cublasSetWorkspace(m.cublas, m.cublas_ws, 64u << 20), "workspace");
    m.slots_swa = C::window + std::max(opt.max_tokens, opt.swa_slack);

    const std::string L = "model.language_model.";
    m.emb = m.upload(m.tensor(st, L + "embed_tokens.weight", (size_t) V * H), (size_t) V * H);
    m.lm_head = m.make_linear(st, {{"lm_head.weight", (size_t) V * H}}, V, H, opt.int4 && opt.lm_head_int4);
    m.w_final = m.upload(m.tensor(st, L + "norm.weight", H), H);

    m.layers.resize(C::n_layer);
    for (int l = 0; l < C::n_layer; ++l) {
        const std::string p = L + "layers." + std::to_string(l) + ".";
        Impl::Layer & y = m.layers[l];
        y.w_in = m.upload(m.tensor(st, p + "input_layernorm.weight", H), H);
        y.w_pa = m.upload(m.tensor(st, p + "post_attention_layernorm.weight", H), H);
        y.w_pf = m.upload(m.tensor(st, p + "pre_feedforward_layernorm.weight", H), H);
        y.w_po = m.upload(m.tensor(st, p + "post_feedforward_layernorm.weight", H), H);
        y.wqkvg = m.make_linear(st, {{p + "self_attn.q_proj.weight", (size_t) QD * H},
                                     {p + "self_attn.k_proj.weight", (size_t) KD * H},
                                     {p + "self_attn.v_proj.weight", (size_t) KD * H},
                                     {p + "self_attn.gate_proj.weight", (size_t) QD * H}}, QKVG, H, opt.int4);
        y.wo = m.make_linear(st, {{p + "self_attn.o_proj.weight", (size_t) H * QD}}, H, QD, opt.int4);
        y.wgu = m.make_linear(st, {{p + "mlp.gate_proj.weight", (size_t) FF * H}, {p + "mlp.up_proj.weight", (size_t) FF * H}}, 2 * FF, H, opt.int4);
        y.wdown = m.make_linear(st, {{p + "mlp.down_proj.weight", (size_t) H * FF}}, H, FF, opt.int4);
        const size_t slots = C::is_full(l) ? (size_t) opt.ctx_max : (size_t) m.slots_swa;
        y.kc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        y.vc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        ck(cudaMemset(y.kc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
        ck(cudaMemset(y.vc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
    }

    if (opt.int4) {
        m.scratch_elems = (size_t) 2 * FF * H;
        m.scratch = m.alloc<bf16>(m.scratch_elems);
    }
    const size_t T = opt.max_tokens;
    m.x = m.alloc<float>(T * H);
    m.tmp = m.alloc<float>(T * H);
    m.qkvg = m.alloc<float>(T * QKVG);
    m.q = m.alloc<float>(T * QD);
    m.gu = m.alloc<float>(T * 2 * FF);
    m.hb = m.alloc<bf16>(T * H);
    m.attb = m.alloc<bf16>(T * QD);
    m.pacc = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * HD);
    m.pml = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * 2);
    m.actb = m.alloc<bf16>(T * FF);
    m.hfin = m.alloc<bf16>(T * H);
    m.logits_d = m.alloc<float>(T * (size_t) V);
    m.d_tok = m.alloc<int>(T);
    m.d_pos = m.alloc<int>(T);
    m.d_seq = m.alloc<int>(T);
    m.d_rows = m.alloc<int>(T);
    m.d_arg = m.alloc<int>(T);
    const unsigned int pflags = dev.pinned_alloc_flags();
    ck(cudaHostAlloc(&m.h_tok, T * sizeof(int), pflags), "pinned tok");
    ck(cudaHostAlloc(&m.h_pos, T * sizeof(int), pflags), "pinned pos");
    ck(cudaHostAlloc(&m.h_seq, T * sizeof(int), pflags), "pinned seq");
    ck(cudaHostAlloc(&m.h_rows, T * sizeof(int), pflags), "pinned rows");
    ck(cudaHostAlloc(&m.h_arg, T * sizeof(int), pflags), "pinned arg");
}

std::unique_ptr<GlimmerGpu> GlimmerGpu::create_synthetic(const Options & opt) {
    struct Maker : GlimmerGpu {
        Maker(const Options & o) : GlimmerGpu(o, true) {}
    };
    return std::make_unique<Maker>(opt);
}

GlimmerGpu::GlimmerGpu(const Options & opt, bool /*synthetic*/) : p_(new Impl) {
    Impl & m = *p_;
    m.opt = opt;
    if (opt.max_tokens < 1 || opt.n_seq < 1 || opt.ctx_max < 1) throw std::runtime_error("glimmer: bad options");
    ck(cudaSetDevice(opt.device), "cudaSetDevice");
    const auto & dev = device_info(opt.device);
    m.num_sms = dev.num_sms;
    if (const char * e = getenv("HOUSHO_GLIMMER_ATTN_SPLIT")) m.attn_split_override = std::max(0, atoi(e));
    if (const char * e = getenv("HOUSHO_GLIMMER_PREFILL_FA2")) m.prefill_fa2 = (atoi(e) != 0);
    if (const char * e = getenv("HOUSHO_GLIMMER_DECODE_GQA")) m.decode_gqa = (atoi(e) != 0);
    if (const char * e = getenv("HOUSHO_GLIMMER_P2_OPT")) m.p2_opt = (atoi(e) != 0);
    if (const char * e = getenv("HOUSHO_I4_DEQUANT_THRESHOLD")) {
        m.i4_dequant_threshold = std::max(I4_MAX_TOKENS, atoi(e));
    } else {
        m.i4_dequant_threshold = dev.is_gx10() ? 512 : 160;
    }
    ck(cudaStreamCreate(&m.stream), "stream");
    ck(cudaEventCreate(&m.ev0), "event");
    ck(cudaEventCreate(&m.ev1), "event");
    ckb(cublasCreate(&m.cublas), "create");
    ckb(cublasSetStream(m.cublas, m.stream), "setstream");
    m.cublas_ws = m.alloc<char>(64u << 20);
    ckb(cublasSetWorkspace(m.cublas, m.cublas_ws, 64u << 20), "workspace");
    m.slots_swa = C::window + std::max(opt.max_tokens, opt.swa_slack);

    m.emb = m.alloc<bf16>((size_t) V * H);
    ck(cudaMemset(m.emb, 0x3C, (size_t) V * H * 2), "syn emb");
    m.lm_head = m.make_linear_synthetic(V, H, opt.int4 && opt.lm_head_int4);
    m.w_final = m.alloc<bf16>(H);
    ck(cudaMemset(m.w_final, 0x3C, (size_t) H * 2), "syn norm");

    m.layers.resize(C::n_layer);
    for (int l = 0; l < C::n_layer; ++l) {
        Impl::Layer & y = m.layers[l];
        y.w_in = m.alloc<bf16>(H); ck(cudaMemset(y.w_in, 0, (size_t) H * 2), "syn n");
        y.w_pa = m.alloc<bf16>(H); ck(cudaMemset(y.w_pa, 0, (size_t) H * 2), "syn n");
        y.w_pf = m.alloc<bf16>(H); ck(cudaMemset(y.w_pf, 0, (size_t) H * 2), "syn n");
        y.w_po = m.alloc<bf16>(H); ck(cudaMemset(y.w_po, 0, (size_t) H * 2), "syn n");
        y.wqkvg = m.make_linear_synthetic(QKVG, H, opt.int4);
        y.wo = m.make_linear_synthetic(H, QD, opt.int4);
        y.wgu = m.make_linear_synthetic(2 * FF, H, opt.int4);
        y.wdown = m.make_linear_synthetic(H, FF, opt.int4);
        const size_t slots = C::is_full(l) ? (size_t) opt.ctx_max : (size_t) m.slots_swa;
        y.kc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        y.vc = m.alloc<bf16>((size_t) opt.n_seq * slots * KD);
        ck(cudaMemset(y.kc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
        ck(cudaMemset(y.vc, 0, (size_t) opt.n_seq * slots * KD * 2), "memset");
    }

    if (opt.int4) {
        m.scratch_elems = (size_t) 2 * FF * H;
        m.scratch = m.alloc<bf16>(m.scratch_elems);
    }
    const size_t T = opt.max_tokens;
    m.x = m.alloc<float>(T * H);
    m.tmp = m.alloc<float>(T * H);
    m.qkvg = m.alloc<float>(T * QKVG);
    m.q = m.alloc<float>(T * QD);
    m.gu = m.alloc<float>(T * 2 * FF);
    m.hb = m.alloc<bf16>(T * H);
    m.attb = m.alloc<bf16>(T * QD);
    m.pacc = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * HD);
    m.pml = m.alloc<float>(std::max<size_t>(4 * T, 128) * NH * 2);
    m.actb = m.alloc<bf16>(T * FF);
    m.hfin = m.alloc<bf16>(T * H);
    m.logits_d = m.alloc<float>(T * (size_t) V);
    m.d_tok = m.alloc<int>(T);
    m.d_pos = m.alloc<int>(T);
    m.d_seq = m.alloc<int>(T);
    m.d_rows = m.alloc<int>(T);
    m.d_arg = m.alloc<int>(T);
    const unsigned int pflags = dev.pinned_alloc_flags();
    ck(cudaHostAlloc(&m.h_tok, T * sizeof(int), pflags), "pinned tok");
    ck(cudaHostAlloc(&m.h_pos, T * sizeof(int), pflags), "pinned pos");
    ck(cudaHostAlloc(&m.h_seq, T * sizeof(int), pflags), "pinned seq");
    ck(cudaHostAlloc(&m.h_rows, T * sizeof(int), pflags), "pinned rows");
    ck(cudaHostAlloc(&m.h_arg, T * sizeof(int), pflags), "pinned arg");
}

GlimmerGpu::~GlimmerGpu() {
    if (!p_) return;
    Impl & m = *p_;
    cudaDeviceSynchronize();
    for (auto & g : m.graphs) cudaGraphExecDestroy(g.second);
    for (void * q : m.owned) cudaFree(q);
    for (I4Matrix & q : m.i4_owned) i4_free(q);
    if (m.h_tok) cudaFreeHost(m.h_tok);
    if (m.h_pos) cudaFreeHost(m.h_pos);
    if (m.h_seq) cudaFreeHost(m.h_seq);
    if (m.h_rows) cudaFreeHost(m.h_rows);
    if (m.h_arg) cudaFreeHost(m.h_arg);
    if (m.cublas) cublasDestroy(m.cublas);
    if (m.ev0) cudaEventDestroy(m.ev0);
    if (m.ev1) cudaEventDestroy(m.ev1);
    if (m.stream) cudaStreamDestroy(m.stream);
}

void GlimmerGpu::step(const std::vector<GlimmerItem> & items) {
    Impl & m = *p_;
    const int n = (int) items.size();
    if (n < 1 || n > m.opt.max_tokens) throw std::runtime_error("glimmer: step size out of range");
    int nw = 0;
    int max_pos = 0;
    for (int i = 0; i < n; ++i) {
        const GlimmerItem & it = items[i];
        if (it.token < 0 || it.token >= V) throw std::runtime_error("glimmer: token id out of range");
        if (it.seq < 0 || it.seq >= m.opt.n_seq) throw std::runtime_error("glimmer: sequence slot out of range");
        if (it.pos < 0 || it.pos >= m.opt.ctx_max) throw std::runtime_error("glimmer: position beyond ctx_max");
        m.h_tok[i] = it.token, m.h_pos[i] = it.pos, m.h_seq[i] = it.seq;
        if (it.pos > max_pos) max_pos = it.pos;
        if (it.want_logits) m.h_rows[nw++] = i;
    }
    ck(cudaMemcpyAsync(m.d_tok, m.h_tok, (size_t) n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaMemcpyAsync(m.d_pos, m.h_pos, (size_t) n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaMemcpyAsync(m.d_seq, m.h_seq, (size_t) n * 4, cudaMemcpyHostToDevice, m.stream), "copy");
    ck(cudaEventRecord(m.ev0, m.stream), "event");

    m.n_wanted = nw;
    if (nw > 0) ck(cudaMemcpyAsync(m.d_rows, m.h_rows, (size_t) nw * 4, cudaMemcpyHostToDevice, m.stream), "copy");

    // Partition items into maximal contiguous sequence runs (constant seq, pos increasing by +1).
    // Empirically calibrated P0 FA2 crossover (11-rep median [IQR] on idle A100 GPU 7 & idle GX10):
    // - rlen >= 64: FA2 wins at every ctx (including ctx=0: 1.10x A100, 1.53x GX10).
    // - 32 <= rlen < 64: FA2 wins once pos >= 128 (A100 1.16x..1.65x, GX10 1.92x..2.76x; loses at ctx=64 on A100).
    // - 16 <= rlen < 32: FA2 wins unconditionally once pos >= 384 (A100 1.11x..1.46x, GX10 2.07x..2.69x; loses/ties at 128..256 on A100).
    struct SeqRun { int start; int len; bool use_fa2; };
    std::vector<SeqRun> runs;
    bool has_fa2_run = false;
    if (m.prefill_fa2 && n >= 16) {
        int rs = 0;
        while (rs < n) {
            int re = rs + 1;
            while (re < n && items[re].seq == items[rs].seq && items[re].pos == items[re - 1].pos + 1) ++re;
            const int rlen = re - rs;
            const int p0 = items[rs].pos;
            const bool run_fa2 = glimmer_use_prefill_fa2(rlen, p0);
            if (run_fa2) has_fa2_run = true;
            runs.push_back({rs, rlen, run_fa2});
            rs = re;
        }
    }
    // Empirically calibrated P1 GQA decode gate (eliminates fixed-cost overhead on short-ctx small-B):
    const bool use_gqa = m.decode_gqa && glimmer_use_decode_gqa(n, max_pos);

    auto choose_split = [&](int count, bool gqa) -> int {
        const int max_s = (int) (std::max<size_t>(4 * (size_t) m.opt.max_tokens, 128) / (size_t) std::max(1, count));
        int s_pick;
        if (m.attn_split_override > 0) {
            s_pick = m.attn_split_override;
        } else if (gqa) {
            s_pick = m.num_sms <= 64 ? (count >= 32 ? 2 : count >= 16 ? 4 : count >= 4 ? 8 : 16)
                                     : (count >= 32 ? 4 : count >= 16 ? 8 : count >= 4 ? 16 : 32);
        } else {
            s_pick = m.num_sms <= 64 ? (count >= 16 ? 2 : count >= 4 ? 4 : 8)
                                     : (count >= 16 ? 4 : count >= 4 ? 8 : 16);
        }
        return std::max(1, std::min(s_pick, max_s));
    };

    auto launch_all = [&]() {
    k_embed<<<n, 256, 0, m.stream>>>(m.emb, m.d_tok, m.x);
    m.cap.clear();
    if (!m.cap_layers.empty()) {
        m.cap_embed.resize((size_t) n * H);
        ck(cudaMemcpyAsync(m.cap_embed.data(), m.x, (size_t) n * H * 4, cudaMemcpyDeviceToHost, m.stream), "capture");
        ck(cudaStreamSynchronize(m.stream), "capture");
    }

    k_cnorm<<<n, NB, 0, m.stream>>>(m.x, m.layers[0].w_in, C::rms_eps, m.hb);
    for (int l = 0; l < C::n_layer; ++l) {
        const Impl::Layer & y = m.layers[l];
        const bool full = C::is_full(l);
        const int slots = full ? m.opt.ctx_max : m.slots_swa;

        m.gemm(y.wqkvg, m.hb, n, m.qkvg);
        k_qkprep<<<dim3(n, NH + 2 * NKV), HD, 0, m.stream>>>(m.qkvg, m.d_pos, m.d_seq, !full, full, slots, m.q, y.kc, y.vc);
        if (!has_fa2_run) {
            const int S = choose_split(n, use_gqa);
            if (use_gqa) {
                glimmer_attn_decode_gqa(m.q, m.qkvg, m.d_pos, m.d_seq, y.kc, y.vc, n, full, slots, S, m.pacc, m.pml, m.attb, m.stream);
            } else {
                glimmer_attn_scalar(m.q, m.qkvg, m.d_pos, m.d_seq, y.kc, y.vc, n, full, slots, S, m.pacc, m.pml, m.attb, m.stream);
            }
        } else {
            for (const SeqRun & r : runs) {
                if (r.use_fa2) {
                    glimmer_attn_prefill_fa2(m.q, m.qkvg, m.d_pos, m.d_seq, y.kc, y.vc, r.start, r.len, full, slots, m.attb, m.stream);
                } else {
                    const bool r_gqa = m.decode_gqa && glimmer_use_decode_gqa(r.len, items[r.start + r.len - 1].pos);
                    const int Sr = choose_split(r.len, r_gqa);
                    if (r_gqa) {
                        glimmer_attn_decode_gqa(m.q + (size_t) r.start * QD, m.qkvg + (size_t) r.start * QKVG,
                                                m.d_pos + r.start, m.d_seq + r.start, y.kc, y.vc,
                                                r.len, full, slots, Sr, m.pacc, m.pml, m.attb + (size_t) r.start * QD, m.stream);
                    } else {
                        glimmer_attn_scalar(m.q + (size_t) r.start * QD, m.qkvg + (size_t) r.start * QKVG,
                                            m.d_pos + r.start, m.d_seq + r.start, y.kc, y.vc,
                                            r.len, full, slots, Sr, m.pacc, m.pml, m.attb + (size_t) r.start * QD, m.stream);
                    }
                }
            }
        }
        const bool last = l + 1 == C::n_layer;
        const bool chunked_wgu = m.p2_opt && y.wgu.i4 && n > I4_MAX_TOKENS && n <= m.i4_dequant_threshold;
        if (m.p2_opt && n > I4_MAX_TOKENS) {
            // P2 half-traffic BF16-intermediate path (keeps residual x strictly in FP32 and MMA in FP32):
            // - wo / wdown stay unchunked so their weights stay L2-warm while tmp traffic drops 2x (bf16).
            // - wgu + SwiGLU uses L2-hot 64-token chunking when running i4_gemm (saves 19.34 ms on GX10 n=512!).
            bf16 * tmp_b = (bf16 *) m.tmp;
            bf16 * gu_b = (bf16 *) m.gu;
            m.gemm_bf16(y.wo, m.attb, n, tmp_b);
            k_post_add_norm_bf16<<<n, NB, 0, m.stream>>>(tmp_b, y.w_pa, C::post_eps, m.x, y.w_pf, C::rms_eps, m.hb);

            if (chunked_wgu) {
                for (int c = 0; c < n; c += I4_MAX_TOKENS) {
                    const int nc = std::min(I4_MAX_TOKENS, n - c);
                    i4_gemm_bf16(y.wgu.q, m.hb + (size_t) c * H, nc, gu_b, m.stream);
                    glimmer_swiglu_bf16(gu_b, m.actb + (size_t) c * FF, nc, m.stream);
                }
            } else {
                m.gemm_bf16(y.wgu, m.hb, n, gu_b);
                glimmer_swiglu_bf16(gu_b, m.actb, n, m.stream);
            }

            m.gemm_bf16(y.wdown, m.actb, n, tmp_b);
            k_post_add_norm_bf16<<<n, NB, 0, m.stream>>>(tmp_b, y.w_po, C::post_eps, m.x, last ? nullptr : m.layers[l + 1].w_in, C::rms_eps, m.hb);
        } else {
            m.gemm(y.wo, m.attb, n, m.tmp);
            k_post_add_norm<<<n, NB, 0, m.stream>>>(m.tmp, y.w_pa, C::post_eps, m.x, y.w_pf, C::rms_eps, m.hb);

            m.gemm(y.wgu, m.hb, n, m.gu);
            if (m.p2_opt) glimmer_swiglu_vec(m.gu, m.actb, n, m.stream);
            else glimmer_swiglu_scalar(m.gu, m.actb, n, m.stream);
            m.gemm(y.wdown, m.actb, n, m.tmp);
            k_post_add_norm<<<n, NB, 0, m.stream>>>(m.tmp, y.w_po, C::post_eps, m.x, last ? nullptr : m.layers[l + 1].w_in, C::rms_eps, m.hb);
        }

        if (std::find(m.cap_layers.begin(), m.cap_layers.end(), l) != m.cap_layers.end()) {
            std::vector<float> & dst = m.cap[l];
            dst.resize((size_t) n * H);
            ck(cudaMemcpyAsync(dst.data(), m.x, (size_t) n * H * 4, cudaMemcpyDeviceToHost, m.stream), "capture");
            ck(cudaStreamSynchronize(m.stream), "capture");
        }
    }

    if (nw > 0) {
        k_final_norm<<<nw, 256, 0, m.stream>>>(m.x, m.d_rows, m.w_final, m.hfin);
        m.gemm(m.lm_head, m.hfin, nw, m.logits_d);
        k_softcap<<<(unsigned) (((size_t) nw * V + 255) / 256), 256, 0, m.stream>>>(m.logits_d, (size_t) nw * V);
        k_argmax<<<nw, 256, 0, m.stream>>>(m.logits_d, m.d_arg);
    }
    };

    // Steps of up to 64 items repeat with the same shape while decoding: run the whole kernel sequence as one graph.
    // The first step of a shape runs directly (it sets up kernel attributes), the second captures the graph.
    const bool graphable = m.cap_layers.empty() && n <= I4_MAX_TOKENS && !has_fa2_run;
    if (!graphable) {
        launch_all();
    } else {
        const long key = ((long) (use_gqa ? 1 : 0) << 24) | ((long) n * 4096 + nw);
        auto it = m.graphs.find(key);
        if (it == m.graphs.end()) {
            if (m.seen[key]++ == 0) {
                launch_all();
            } else {
                cudaGraph_t graph;
                ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeThreadLocal), "capture");
                launch_all();
                ck(cudaStreamEndCapture(m.stream, &graph), "capture");
                cudaGraphExec_t exec;
                ck(cudaGraphInstantiate(&exec, graph, 0), "graph instantiate");
                cudaGraphDestroy(graph);
                it = m.graphs.emplace(key, exec).first;
                ck(cudaGraphLaunch(it->second, m.stream), "graph launch");
            }
        } else {
            ck(cudaGraphLaunch(it->second, m.stream), "graph launch");
        }
    }
    ck(cudaEventRecord(m.ev1, m.stream), "event");
    ck(cudaGetLastError(), "kernel launch");
    ck(cudaEventSynchronize(m.ev1), "step");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, m.ev0, m.ev1), "event");
    m.ms = ms;
    m.logits_h.resize((size_t) nw * V);
    m.argmax_h.resize(nw);
    if (nw > 0) {
        ck(cudaMemcpyAsync(m.h_arg, m.d_arg, (size_t) nw * 4, cudaMemcpyDeviceToHost, m.stream), "argmax copy");
        ck(cudaMemcpyAsync(m.logits_h.data(), m.logits_d, (size_t) nw * V * 4, cudaMemcpyDeviceToHost, m.stream), "logits copy");
        ck(cudaStreamSynchronize(m.stream), "readback");
        memcpy(m.argmax_h.data(), m.h_arg, (size_t) nw * 4);
    }
}

int GlimmerGpu::n_wanted() const { return p_->n_wanted; }
const std::vector<float> & GlimmerGpu::logits() const { return p_->logits_h; }
const std::vector<int> & GlimmerGpu::argmax() const { return p_->argmax_h; }
void GlimmerGpu::capture(const std::vector<int> & layers) { p_->cap_layers = layers; }
const std::vector<float> & GlimmerGpu::captured_embed() const { return p_->cap_embed; }
const std::vector<float> & GlimmerGpu::captured_layer(int layer) const {
    const auto it = p_->cap.find(layer);
    if (it == p_->cap.end()) throw std::runtime_error("glimmer: layer not captured");
    return it->second;
}
size_t GlimmerGpu::device_bytes() const { return p_->bytes; }
double GlimmerGpu::last_step_ms() const { return p_->ms; }

}  // namespace housho::native::cuda
