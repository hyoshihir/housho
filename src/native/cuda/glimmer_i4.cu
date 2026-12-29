#include "housho/native/cuda/device_info.h"
#include "housho/native/cuda/glimmer_i4.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

using bf16 = __nv_bfloat16;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Word index of the 4 k-steps (one uint4) of lane `lane` in block `kb` of slab `rs`.
__host__ __device__ inline size_t vec_index(int rs, int kb, int KB, int lane) { return ((size_t) rs * KB + kb) * 32 + lane; }

// ---- quantiser: one warp per (row, group) -----------------------------------------------------------------------

constexpr int NCAND = 16;

__global__ void k_quant(const bf16 * w, int out, int in, int group, uint32_t * q, __half * scale, uint8_t * zero) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    const int NG = in / group, KB = in / 64;
    const long task = warp;
    if (task >= (long) out * NG) return;
    const int row = (int) (task / NG), grp = (int) (task % NG);
    const int per = group / 32;                    // elements per lane: 4 (group 128) or 2 (group 64)
    float v[4];
    const bf16 * src = w + (size_t) row * in + (size_t) grp * group + lane * per;
    float mn = INFINITY, mx = -INFINITY;
    for (int i = 0; i < per; ++i) {
        v[i] = __bfloat162float(src[i]);
        mn = fminf(mn, v[i]);
        mx = fmaxf(mx, v[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    mn = fminf(mn, 0.f);
    mx = fmaxf(mx, 0.f);

    float best_err = INFINITY, best_s = 1.f;
    int best_z = 0;
    for (int c = 0; c < NCAND; ++c) {
        const float shrink = 1.0f - 0.03f * c;
        const float lo = mn * shrink, hi = mx * shrink;
        float s = (hi - lo) / 15.0f;
        if (!(s > 1e-30f)) s = 1e-30f;
        s = __half2float(__float2half(s));          // the scale is stored as float16
        if (s == 0.f) s = 6e-8f;
        const int z = (int) fminf(fmaxf(rintf(-lo / s), 0.f), 15.f);
        float err = 0.f;
        for (int i = 0; i < per; ++i) {
            const int qq = (int) fminf(fmaxf(rintf(v[i] / s) + z, 0.f), 15.f);
            const float d = v[i] - (float) (qq - z) * s;
            err += d * d;
        }
        for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xffffffffu, err, o);
        if (err < best_err) best_err = err, best_s = s, best_z = z;
    }

    const int rs = row >> 4, rr = row & 15, half = rr >> 3, g = rr & 7;
    for (int i = 0; i < per; ++i) {
        const int k = grp * group + lane * per + i;
        const int qq = (int) fminf(fmaxf(rintf(v[i] / best_s) + best_z, 0.f), 15.f);
        const int kb = k >> 6, kr = k & 63, ks = kr >> 4, kk = kr & 15;
        const int hi = kk >> 3, t = (kk & 7) >> 1, e = kk & 1;
        const int l = g * 4 + t, reg = half + 2 * hi;
        atomicOr(&q[vec_index(rs, kb, KB, l) * 4 + ks], (uint32_t) qq << (4 * reg + 16 * e));
    }
    if (lane == 0) {
        const size_t at = ((size_t) rs * NG + grp) * 16 + rr;
        scale[at] = __float2half(best_s);
        zero[at] = (uint8_t) best_z;
    }
}

// ---- dequantiser to bf16 ----------------------------------------------------------------------------------------

// One warp per (rs, kb) 16x64 tile: unpacks via bank-conflict-free shared memory (stride 72 bf16 = 144 B)
// and writes 128-byte coalesced uint4 cache lines per row, bitwise identical to the host decode.
constexpr int DQ_WARPS = 8;
constexpr int DQ_STRIDE = 72;

__global__ void __launch_bounds__(DQ_WARPS * 32)
k_dequant(const uint4 * __restrict__ q, const __half * __restrict__ scale, const uint8_t * __restrict__ zero, int out, int in, int group,
          bf16 * __restrict__ w) {
    __shared__ __align__(16) bf16 smem[DQ_WARPS][16][DQ_STRIDE];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t tile = (size_t) blockIdx.x * DQ_WARPS + warp;
    const int KB = in / 64, NG = in / group;
    if (tile >= (size_t) (out / 16) * KB) return;
    const int kb = (int) (tile % KB), rs = (int) (tile / KB);
    const int g = lane >> 2, t = lane & 3;
    const int grp = (kb * 64) / group;
    const size_t at = ((size_t) rs * NG + grp) * 16;
    const float s0 = __half2float(__ldg(&scale[at + g]));
    const float s8 = __half2float(__ldg(&scale[at + g + 8]));
    const int z0 = __ldg(&zero[at + g]);
    const int z8 = __ldg(&zero[at + g + 8]);
    const uint4 word = __ldg(&q[tile * 32 + lane]);
    const uint32_t ws[4] = {word.x, word.y, word.z, word.w};
    bf16 (*sm)[DQ_STRIDE] = smem[warp];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t wk = ws[ks];
        const int c0 = ks * 16 + 2 * t;
        const int c1 = c0 + 8;
        *(__nv_bfloat162 *) &sm[g][c0] =
            __floats2bfloat162_rn((float) ((int) ((wk >> 0) & 15) - z0) * s0, (float) ((int) ((wk >> 16) & 15) - z0) * s0);
        *(__nv_bfloat162 *) &sm[g + 8][c0] =
            __floats2bfloat162_rn((float) ((int) ((wk >> 4) & 15) - z8) * s8, (float) ((int) ((wk >> 20) & 15) - z8) * s8);
        *(__nv_bfloat162 *) &sm[g][c1] =
            __floats2bfloat162_rn((float) ((int) ((wk >> 8) & 15) - z0) * s0, (float) ((int) ((wk >> 24) & 15) - z0) * s0);
        *(__nv_bfloat162 *) &sm[g + 8][c1] =
            __floats2bfloat162_rn((float) ((int) ((wk >> 12) & 15) - z8) * s8, (float) ((int) ((wk >> 28) & 15) - z8) * s8);
    }
    __syncwarp();
    const int r_lane = lane >> 3, c8 = lane & 7;
    const size_t base_col = (size_t) kb * 64;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        const int rr = rb * 4 + r_lane;
        const size_t row = (size_t) rs * 16 + rr;
        ((uint4 *) (w + row * in + base_col))[c8] = ((const uint4 *) &sm[rr][0])[c8];
    }
}

// ---- fused GEMM --------------------------------------------------------------------------------------------------

struct Stage {
    uint4 w;
    float s0, s8;          // scale of the rows g and g+8 of the slab
    uint32_t z0, z8;       // bf16 pair (128 + zero) of the rows g and g+8
};

__device__ __forceinline__ uint32_t dq(uint32_t x, int shift, uint32_t zz) {
    // two codes (nibble at `shift` and the one 16 bits above) -> bf16 pair 128+code, minus 128+zero: exact integers
    uint32_t v = ((x >> shift) & 0x000F000Fu) | 0x43004300u;
    __nv_bfloat162 r = __hsub2(*(__nv_bfloat162 *) &v, *(__nv_bfloat162 *) &zz);
    return *(uint32_t *) &r;
}

__device__ __forceinline__ void mma16816(float * c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

__device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

constexpr int XS_STRIDE = 72;  // bf16 per staged activation row (64 + 8: no bank conflicts)

__device__ __forceinline__ void store_out(float * dst, float v) { *dst = v; }
__device__ __forceinline__ void store_out(bf16 * dst, float v) { *dst = __float2bfloat16(v); }

// Each warp of a slab takes U consecutive 64-column blocks per iteration; one iteration therefore covers KP*U blocks, and
// the activations of the next iteration are fetched (cp.async) while the current one is computed.
template <int R, int NT, int KP, int U, int DEPTH, typename OutT = float>
__global__ void __launch_bounds__(32 * R * KP) k_gemm(const uint4 * __restrict__ wq, const __half * __restrict__ scale,
                                                      const uint8_t * __restrict__ zero, const bf16 * __restrict__ x, int in, int n, int out,
                                                      int group, OutT * __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 * xs = (bf16 *) smem_raw;                       // [2][KP*U][NT*8][XS_STRIDE]
    float * red = (float *) smem_raw;                    // reused after the loop: [R][KP-1][NT*4][32]
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int kp = warp % KP, sl = warp / KP;
    const int g = lane >> 2, t = lane & 3;
    const int rs = blockIdx.x * R + sl;
    const int KB = in / 64, NG = in / group, iters = KB / (KP * U);
    constexpr int KQ = KP * U;

    auto fetch = [&](int it, int u) {
        Stage s;
        const int kb = it * KQ + kp * U + u;
        s.w = __ldg(&wq[vec_index(rs, kb, KB, lane)]);
        const size_t at = ((size_t) rs * NG + (kb * 64) / group) * 16;
        s.s0 = __half2float(__ldg(&scale[at + g]));
        s.s8 = __half2float(__ldg(&scale[at + g + 8]));
        s.z0 = (0x4300u | __ldg(&zero[at + g])) * 0x00010001u;
        s.z8 = (0x4300u | __ldg(&zero[at + g + 8])) * 0x00010001u;
        return s;
    };

    float tot[NT][4];
    for (int j = 0; j < NT; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.f;

    // activations of iteration `it` -> buffer `buf`: KQ blocks of 64 columns for the tokens below n (the rows past n are
    // zeroed once, below, and never written)
    const size_t buf_elems = (size_t) KQ * NT * 8 * XS_STRIDE;
    auto stage_x = [&](int it, int buf) {
        for (int idx = tid; idx < KQ * NT * 8 * 8; idx += blockDim.x) {
            const int kq = idx / (NT * 8 * 8), rem = idx % (NT * 8 * 8), tok = rem / 8, c = rem % 8;
            if (tok < n)
                cp_async16(xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8,
                           x + (size_t) tok * in + (size_t) (it * KQ + kq) * 64 + c * 8);
        }
    };
    for (int idx = tid; idx < 2 * KQ * NT * 8 * 8; idx += blockDim.x) {
        const int buf = idx / (KQ * NT * 8 * 8), r = idx % (KQ * NT * 8 * 8), kq = r / (NT * 8 * 8), rem = r % (NT * 8 * 8);
        const int tok = rem / 8, c = rem % 8;
        if (tok >= n) *(uint4 *) (xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8) = make_uint4(0, 0, 0, 0);
    }
    stage_x(0, 0);
    cp_async_commit();

    Stage st[DEPTH][U];
#pragma unroll
    for (int d = 0; d < DEPTH; ++d)
#pragma unroll
        for (int u = 0; u < U; ++u) st[d][u] = fetch(d < iters ? d : 0, u);
    for (int base = 0; base < iters; base += DEPTH) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            const int it = base + d;
            if (it >= iters) break;
            if (it + 1 < iters) {
                stage_x(it + 1, (it + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const bf16 * xb = xs + (it & 1) * buf_elems;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const Stage cur = st[d][u];
                float acc[NT][4];
                for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
                const uint32_t words[4] = {cur.w.x, cur.w.y, cur.w.z, cur.w.w};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t a0 = dq(words[ks], 0, cur.z0), a1 = dq(words[ks], 4, cur.z8), a2 = dq(words[ks], 8, cur.z0),
                                   a3 = dq(words[ks], 12, cur.z8);
                    if constexpr (NT % 2 == 0) {
                        const int m_id = lane >> 3, r_id = lane & 7;
                        const bf16 * x_u = xb + ((size_t) (kp * U + u) * NT * 8 + (m_id >> 1) * 8 + r_id) * XS_STRIDE + ks * 16 + (m_id & 1) * 8;
#pragma unroll
                        for (int jp = 0; jp < NT; jp += 2) {
                            uint32_t b00, b01, b10, b11;
                            ldmatrix_x4(b00, b01, b10, b11, x_u + (size_t) jp * 8 * XS_STRIDE);
                            mma16816(acc[jp], a0, a1, a2, a3, b00, b01);
                            mma16816(acc[jp + 1], a0, a1, a2, a3, b10, b11);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            const bf16 * xr = xb + ((size_t) (kp * U + u) * NT * 8 + j * 8 + g) * XS_STRIDE + ks * 16 + 2 * t;
                            mma16816(acc[j], a0, a1, a2, a3, *(const uint32_t *) xr, *(const uint32_t *) (xr + 8));
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    tot[j][0] += acc[j][0] * cur.s0;
                    tot[j][1] += acc[j][1] * cur.s0;
                    tot[j][2] += acc[j][2] * cur.s8;
                    tot[j][3] += acc[j][3] * cur.s8;
                }
            }
            __syncthreads();
            if (it + DEPTH < iters)
#pragma unroll
                for (int u = 0; u < U; ++u) st[d][u] = fetch(it + DEPTH, u);
        }
    }

    // add the KP partial sums of each slab in a fixed order, then write
    if constexpr (KP > 1) {
        if (kp > 0) {
            float * dst = red + (((size_t) sl * (KP - 1) + (kp - 1)) * NT * 4) * 32;
            for (int j = 0; j < NT; ++j)
                for (int i = 0; i < 4; ++i) dst[(j * 4 + i) * 32 + lane] = tot[j][i];
        }
        __syncthreads();
        if (kp == 0) {
            for (int p = 0; p < KP - 1; ++p) {
                const float * src = red + (((size_t) sl * (KP - 1) + p) * NT * 4) * 32;
                for (int j = 0; j < NT; ++j)
                    for (int i = 0; i < 4; ++i) tot[j][i] += src[(j * 4 + i) * 32 + lane];
            }
        }
    }
    if (kp == 0) {
        for (int j = 0; j < NT; ++j) {
            const int tok0 = j * 8 + 2 * t, r0 = rs * 16 + g;
            if (tok0 < n) store_out(&y[(size_t) tok0 * out + r0], tot[j][0]), store_out(&y[(size_t) tok0 * out + r0 + 8], tot[j][2]);
            if (tok0 + 1 < n) store_out(&y[(size_t) (tok0 + 1) * out + r0], tot[j][1]), store_out(&y[(size_t) (tok0 + 1) * out + r0 + 8], tot[j][3]);
        }
    }
}

template <int R, int NT, int KP, int U, int DEPTH, typename OutT>
void launch(const I4Matrix & m, const bf16 * x, int n, OutT * y, cudaStream_t s) {
    if (m.out <= 0 || m.out % (16 * R)) throw std::runtime_error("i4: out is not a multiple of 16 * R");
    if (m.in <= 0 || (m.in / 64) % (KP * U)) throw std::runtime_error("i4: in is not a multiple of 64 * KP * U");
    const size_t xs_bytes = (size_t) 2 * KP * U * NT * 8 * XS_STRIDE * 2;
    const size_t red_bytes = KP > 1 ? (size_t) R * (KP - 1) * NT * 4 * 32 * 4 : 0;
    const size_t smem = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    static bool configured[16] = {};
    if (!configured[dev_id]) {
        ck(cudaFuncSetAttribute(k_gemm<R, NT, KP, U, DEPTH, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem attribute");
        configured[dev_id] = true;
    }
    k_gemm<R, NT, KP, U, DEPTH, OutT><<<m.out / 16 / R, 32 * R * KP, smem, s>>>((const uint4 *) m.q, m.scale, m.zero, x, m.in, n, m.out, m.group, y);
}

// Group-128 fused GEMM: processes 2 consecutive 64-column blocks (1 full quantization group of 128) per iteration per warp,
// halving scale/zero loads, acc scale-accumulate FMAs, and __syncthreads() barriers while using ldmatrix.x4 for B operands.
struct Stage128 {
    uint4 w0, w1;
    float s0, s8;
    uint32_t z0, z8;
};

template <int R, int NT, int KP, int DEPTH, typename OutT = float>
__global__ void __launch_bounds__(32 * R * KP)
k_gemm_g128(const uint4 * __restrict__ wq, const __half * __restrict__ scale, const uint8_t * __restrict__ zero,
            const bf16 * __restrict__ x, int in, int n, int out, OutT * __restrict__ y) {
    static_assert(NT % 2 == 0, "NT must be even for ldmatrix.x4");
    constexpr int KQ = KP * 2;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    bf16 * xs = (bf16 *) smem_raw;
    float * red = (float *) smem_raw;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kp = warp % KP, sl = warp / KP;
    const int g = lane >> 2, t = lane & 3;
    const int rs = blockIdx.x * R + sl;
    const int KB = in / 64, NG = in / 128, iters = KB / KQ;

    auto fetch = [&](int it) {
        Stage128 s;
        const int kb0 = it * KQ + kp * 2;
        s.w0 = __ldg(&wq[vec_index(rs, kb0, KB, lane)]);
        s.w1 = __ldg(&wq[vec_index(rs, kb0 + 1, KB, lane)]);
        const size_t at = ((size_t) rs * NG + (kb0 >> 1)) * 16;
        s.s0 = __half2float(__ldg(&scale[at + g]));
        s.s8 = __half2float(__ldg(&scale[at + g + 8]));
        s.z0 = (0x4300u | __ldg(&zero[at + g])) * 0x00010001u;
        s.z8 = (0x4300u | __ldg(&zero[at + g + 8])) * 0x00010001u;
        return s;
    };

    float tot[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.f;

    const size_t buf_elems = (size_t) KQ * NT * 8 * XS_STRIDE;
    auto stage_x = [&](int it, int buf) {
        for (int idx = tid; idx < KQ * NT * 64; idx += blockDim.x) {
            const int kq = idx / (NT * 64), rem = idx % (NT * 64), tok = rem >> 3, c = rem & 7;
            if (tok < n)
                cp_async16(xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8,
                           x + (size_t) tok * in + (size_t) (it * KQ + kq) * 64 + c * 8);
        }
    };
    for (int idx = tid; idx < 2 * KQ * NT * 64; idx += blockDim.x) {
        const int buf = idx / (KQ * NT * 64), r = idx % (KQ * NT * 64), kq = r / (NT * 64), rem = r % (NT * 64);
        const int tok = rem >> 3, c = rem & 7;
        if (tok >= n) *(uint4 *) (xs + buf * buf_elems + ((size_t) kq * NT * 8 + tok) * XS_STRIDE + c * 8) = make_uint4(0, 0, 0, 0);
    }
    stage_x(0, 0);
    cp_async_commit();

    Stage128 st[DEPTH];
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) st[d] = fetch(d < iters ? d : 0);

    const int m_id = lane >> 3, r_id = lane & 7;
    const int ld_tok_base = (m_id >> 1) * 8 + r_id;
    const int ld_c_off = (m_id & 1) * 8;

    for (int base = 0; base < iters; base += DEPTH) {
#pragma unroll
        for (int d = 0; d < DEPTH; ++d) {
            const int it = base + d;
            if (it >= iters) break;
            if (it + 1 < iters) {
                stage_x(it + 1, (it + 1) & 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const bf16 * xb = xs + (it & 1) * buf_elems;
            const Stage128 cur = st[d];
            float acc[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

            const uint32_t words[8] = {cur.w0.x, cur.w0.y, cur.w0.z, cur.w0.w, cur.w1.x, cur.w1.y, cur.w1.z, cur.w1.w};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const bf16 * x_u = xb + ((size_t) (kp * 2 + u) * NT * 8 + ld_tok_base) * XS_STRIDE + ld_c_off;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t wk = words[u * 4 + ks];
                    const uint32_t a0 = dq(wk, 0, cur.z0), a1 = dq(wk, 4, cur.z8), a2 = dq(wk, 8, cur.z0), a3 = dq(wk, 12, cur.z8);
#pragma unroll
                    for (int jp = 0; jp < NT; jp += 2) {
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(b00, b01, b10, b11, x_u + (size_t) jp * 8 * XS_STRIDE + ks * 16);
                        mma16816(acc[jp], a0, a1, a2, a3, b00, b01);
                        mma16816(acc[jp + 1], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                tot[j][0] += acc[j][0] * cur.s0;
                tot[j][1] += acc[j][1] * cur.s0;
                tot[j][2] += acc[j][2] * cur.s8;
                tot[j][3] += acc[j][3] * cur.s8;
            }
            __syncthreads();
            if (it + DEPTH < iters) st[d] = fetch(it + DEPTH);
        }
    }

    if constexpr (KP > 1) {
        if (kp > 0) {
            float * dst = red + (((size_t) sl * (KP - 1) + (kp - 1)) * NT * 4) * 32;
            for (int j = 0; j < NT; ++j)
                for (int i = 0; i < 4; ++i) dst[(j * 4 + i) * 32 + lane] = tot[j][i];
        }
        __syncthreads();
        if (kp == 0) {
            for (int p = 0; p < KP - 1; ++p) {
                const float * src = red + (((size_t) sl * (KP - 1) + p) * NT * 4) * 32;
                for (int j = 0; j < NT; ++j)
                    for (int i = 0; i < 4; ++i) tot[j][i] += src[(j * 4 + i) * 32 + lane];
            }
        }
    }
    if (kp == 0) {
        for (int j = 0; j < NT; ++j) {
            const int tok0 = j * 8 + 2 * t, r0 = rs * 16 + g;
            if (tok0 < n) store_out(&y[(size_t) tok0 * out + r0], tot[j][0]), store_out(&y[(size_t) tok0 * out + r0 + 8], tot[j][2]);
            if (tok0 + 1 < n) store_out(&y[(size_t) (tok0 + 1) * out + r0], tot[j][1]), store_out(&y[(size_t) (tok0 + 1) * out + r0 + 8], tot[j][3]);
        }
    }
}

template <int R, int NT, int KP, int DEPTH, typename OutT>
void launch_g128(const I4Matrix & m, const bf16 * x, int n, OutT * y, cudaStream_t s) {
    if (m.out <= 0 || m.out % (16 * R)) throw std::runtime_error("i4: out is not a multiple of 16 * R");
    if (m.in <= 0 || (m.in / 64) % (KP * 2)) throw std::runtime_error("i4: in is not a multiple of 128 * KP");
    const size_t xs_bytes = (size_t) 2 * KP * 2 * NT * 8 * XS_STRIDE * 2;
    const size_t red_bytes = KP > 1 ? (size_t) R * (KP - 1) * NT * 4 * 32 * 4 : 0;
    const size_t smem = xs_bytes > red_bytes ? xs_bytes : red_bytes;
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    static bool configured[16] = {};
    if (!configured[dev_id]) {
        ck(cudaFuncSetAttribute(k_gemm_g128<R, NT, KP, DEPTH, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem attribute");
        configured[dev_id] = true;
    }
    k_gemm_g128<R, NT, KP, DEPTH, OutT><<<m.out / 16 / R, 32 * R * KP, smem, s>>>((const uint4 *) m.q, m.scale, m.zero, x, m.in, n, m.out, y);
}

}  // namespace

size_t I4Matrix::bytes() const {
    const size_t groups = (size_t) (out / 16) * (in / group) * 16;
    return (size_t) out * in / 2 + groups * 3;
}

void i4_alloc(I4Matrix & m, int out, int in, int group) {
    if (out <= 0 || in <= 0 || out % 16 || in % 256 || (group != 64 && group != 128)) throw std::runtime_error("i4: unsupported shape " + std::to_string(out) + "x" + std::to_string(in));
    m.out = out, m.in = in, m.group = group;
    const size_t groups = (size_t) (out / 16) * (in / group) * 16;
    ck(cudaMalloc(&m.q, (size_t) out * in / 2), "i4 alloc");
    ck(cudaMalloc(&m.scale, groups * 2), "i4 alloc");
    ck(cudaMalloc(&m.zero, groups), "i4 alloc");
}

void i4_free(I4Matrix & m) {
    cudaFree(m.q);
    cudaFree(m.scale);
    cudaFree(m.zero);
    m = I4Matrix();
}

void i4_quantize(const I4Matrix & m, const bf16 * w, cudaStream_t s) {
    ck(cudaMemsetAsync(m.q, 0, (size_t) m.out * m.in / 2, s), "memset");
    const long tasks = (long) m.out * (m.in / m.group);
    const long threads = tasks * 32;
    k_quant<<<(unsigned) ((threads + 255) / 256), 256, 0, s>>>(w, m.out, m.in, m.group, m.q, m.scale, m.zero);
    ck(cudaGetLastError(), "i4 quantize");
}

void i4_dequant(const I4Matrix & m, bf16 * w, cudaStream_t s) {
    const size_t tiles = (size_t) (m.out / 16) * (m.in / 64);
    k_dequant<<<(unsigned) ((tiles + DQ_WARPS - 1) / DQ_WARPS), DQ_WARPS * 32, 0, s>>>((const uint4 *) m.q, m.scale, m.zero, m.out, m.in, m.group, w);
    ck(cudaGetLastError(), "i4 dequant");
}

// Configuration per token count, from the sweep in glimmer_i4_check (cold-cache weights, shapes of the model): few tokens are
// latency bound and want more weight bytes in flight per iteration (blocks per warp U), many tokens are limited by the
// activation tiles and registers, so one block per iteration.
template <typename OutT>
void i4_gemm_impl(const I4Matrix & m, const bf16 * x, int n, OutT * y, cudaStream_t s) {
    if (n < 1 || n > I4_MAX_TOKENS) throw std::runtime_error("i4_gemm: 1..64 tokens");
    const auto & dev = device_info();
    const bool in512 = (m.in % 512) == 0;
    const bool out32 = (m.out % 32) == 0;
    const bool out64 = (m.out % 64) == 0;
    if (!out32) {
        if (n <= 8) launch<1, 1, 4, 1, 2>(m, x, n, y, s);
        else if (n <= 16) launch<1, 2, 2, 2, 2>(m, x, n, y, s);
        else if (n <= 32) launch<1, 4, 2, 2, 2>(m, x, n, y, s);
        else launch<1, 8, 2, 1, 2>(m, x, n, y, s);
        ck(cudaGetLastError(), "i4 gemm");
        return;
    }
    if (dev.is_gx10()) {
        if (n <= 8) in512 ? launch<2, 1, 4, 2, 2>(m, x, n, y, s) : launch<2, 1, 4, 1, 2>(m, x, n, y, s);
        else if (n <= 16) in512 ? launch<2, 2, 4, 2, 2>(m, x, n, y, s) : launch<2, 2, 2, 2, 2>(m, x, n, y, s);
        else if (n <= 32) {
            if (out64) launch<4, 4, 1, 2, 2>(m, x, n, y, s);
            else launch<2, 4, 2, 2, 2>(m, x, n, y, s);
        } else {
            if (m.out % 128 == 0 && m.out / 16 / 8 >= 2 * dev.num_sms) launch<8, 8, 1, 2, 1>(m, x, n, y, s);
            else if (out64) launch<4, 8, 1, 1, 2>(m, x, n, y, s);
            else launch<2, 8, 2, 1, 2>(m, x, n, y, s);
        }
        ck(cudaGetLastError(), "i4 gemm");
        return;
    }
    const bool wide = out64 && (m.out / 16 / 4 >= 2 * dev.num_sms);
    const bool g128 = m.group == 128 && out64;
    if (n <= 8) {
        if (in512) wide ? launch<4, 1, 4, 2, 2>(m, x, n, y, s) : launch<2, 1, 4, 2, 2>(m, x, n, y, s);
        else wide ? launch<4, 1, 4, 1, 2>(m, x, n, y, s) : launch<2, 1, 4, 1, 2>(m, x, n, y, s);
    } else if (n <= 16) {
        if (g128) launch_g128<4, 2, 2, 2>(m, x, n, y, s);
        else if (in512) wide ? launch<4, 2, 2, 4, 2>(m, x, n, y, s) : launch<2, 2, 2, 4, 2>(m, x, n, y, s);
        else launch<2, 2, 2, 2, 2>(m, x, n, y, s);
    } else if (n <= 32) {
        g128 ? launch_g128<4, 4, 2, 2>(m, x, n, y, s) : launch<2, 4, 4, 1, 2>(m, x, n, y, s);
    } else if (g128 && dev.max_smem_optin >= 73728) {
        launch_g128<4, 8, 2, 2>(m, x, n, y, s);
    } else if (out64) {
        launch<4, 8, 2, 1, 2>(m, x, n, y, s);
    } else if (dev.max_smem_optin < 147456) {
        launch<2, 8, 2, 1, 2>(m, x, n, y, s);
    } else {
        launch<2, 8, 4, 1, 2>(m, x, n, y, s);
    }
    ck(cudaGetLastError(), "i4 gemm");
}

void i4_gemm(const I4Matrix & m, const bf16 * x, int n, float * y, cudaStream_t s) { i4_gemm_impl<float>(m, x, n, y, s); }
void i4_gemm_bf16(const I4Matrix & m, const bf16 * x, int n, bf16 * y, cudaStream_t s) { i4_gemm_impl<bf16>(m, x, n, y, s); }

}  // namespace housho::native::cuda
