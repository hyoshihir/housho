// Muse Glimmer on the GPU: the fast attention kernel (see cuda/muse_attn.h for the arithmetic, which is that of
// k_attn in muse_layer.cu operation by operation).
//
// Why the ref kernel is slow, and what is different here:
//   * ref: every query head reads K itself, twice (maximum pass, weight pass), one row per thread: a warp's load
//     touches 32 rows (32 cache lines for 64 bytes used), and the 16 query heads of a K/V head repeat it. V is read
//     once per query head, with a page-table lookup and an integer division per element.
//     Traffic per row and layer: 32 heads x (2 K + 1 V) x 256 B per position = 24.6 kB per position, 96 % of it
//     duplicated.
//   * here: a block serves HPB query heads of one K/V head for one row. Page by page (64 positions) it copies the
//     page's K rows of the K/V head into shared memory with 16-byte loads along the rows (transposed, so that the
//     score threads read without bank conflicts), computes the scores of all its heads for the 64 positions, and in
//     the second pass also copies the V rows and adds them up in position order. One page-table lookup per thread
//     and page. A thread carries HPT heads: one K value is loaded once for HPT products.
//     Traffic per row and layer: (16 / HPB) x 2 K/V heads x (2 K + 1 V) x 256 B = 1.5 kB per position at HPB = 16.
// Threads of a block: (HPB / HPT) groups x 64; thread (g, sl) owns
//   scores   position sl of the page, heads g * HPT .. g * HPT + HPT - 1 (a chain of 128 fused multiply-adds each)
//   sums     output elements sl and sl + 64 of the same heads (chains over the positions, in position order)
//   total    (sl < HPT) the sum of the weights of head g * HPT + sl
// The two passes exist because the exact maximum must be known before the first weight; scores are computed again
// in the second pass by the same instructions on the same values.
#include "housho/native/cuda/muse_attn.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace housho::native::cuda {

namespace {

constexpr int HD = 128;     // values per head
constexpr int PL = 64;      // positions per page
constexpr int KS = 66;      // stride (in float16) of a row of the transposed K page: 33 words, so that a warp's
                            // 32 stores of one position (j ascending) fall into 32 different banks

struct DevArgs {
    const __half * K, * V;
    const int * table, * slots, * pos;
    int max_pages, n_attn, page_len, kv_width, layer;
    int n_head, per_kv, window;
    float scale;
};

// The one place of this file that turns (sequence, position) into an address of the pool: the K or V row of
// position s (all K/V heads) of the layer. The rows of one page follow each other at a distance of kv_width; the
// kernel calls this once per page and thread, with the first row of the page it needs.
__device__ __forceinline__ const __half * attn_row(const DevArgs & A, const int * tab, const __half * base, int s) {
    return base + ((((size_t) tab[s / A.page_len] * A.n_attn + A.layer) * A.page_len) + s % A.page_len) * A.kv_width;
}

constexpr int LB = 8;      // 16-byte loads issued before their values are stored: a thread does not wait for each one

// Rows j0 .. j1 of the page that holds position s0 (a multiple of 64), values of K/V head kvh, into shared memory.
// K transposed: Kt[j * KS + row].
template <int NT> __device__ __forceinline__ void load_k(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, __half * Kt) {
    const __half * src = attn_row(A, tab, A.K, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int u = threadIdx.x; u < n; u += LB * NT) {
        uint4 x[LB];
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
        }
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) {
                const int r = ub / (HD / 8), c = ub % (HD / 8) * 8;
                const __half * xh = (const __half *) &x[b];
                for (int e = 0; e < 8; ++e) Kt[(c + e) * KS + j0 + r] = xh[e];
            }
        }
    }
}
// V as stored: Vs[row * HD + i].
template <int NT> __device__ __forceinline__ void load_v(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, __half * Vs) {
    const __half * src = attn_row(A, tab, A.V, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int u = threadIdx.x; u < n; u += LB * NT) {
        uint4 x[LB];
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
        }
        for (int b = 0; b < LB; ++b) {
            const int ub = u + b * NT;
            if (ub < n) *(uint4 *) (Vs + (j0 + ub / (HD / 8)) * HD + ub % (HD / 8) * 8) = x[b];
        }
    }
}
// load_v in two steps, so that a page's loads are under way while the previous page is being added up: fetch issues
// the thread's 16-byte loads of the page (at most LBV: a block has at least 64 threads, a page 1,024 such units),
// store writes them to shared memory.
constexpr int LBV = 16;
template <int NT> __device__ __forceinline__ void fetch_v(const DevArgs & A, const int * tab, int kvh, int s0, int j0, int j1, uint4 * x) {
    const __half * src = attn_row(A, tab, A.V, s0 + j0) + (size_t) kvh * HD;
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int b = 0; b < LBV; ++b) {
        const int ub = threadIdx.x + b * NT;
        if (ub < n) x[b] = *(const uint4 *) (src + (size_t) (ub / (HD / 8)) * A.kv_width + ub % (HD / 8) * 8);
    }
}
template <int NT> __device__ __forceinline__ void store_v(int j0, int j1, const uint4 * x, __half * Vs) {
    const int n = (j1 - j0 + 1) * (HD / 8);
    for (int b = 0; b < LBV; ++b) {
        const int ub = threadIdx.x + b * NT;
        if (ub < n) *(uint4 *) (Vs + (j0 + ub / (HD / 8)) * HD + ub % (HD / 8) * 8) = x[b];
    }
}
// The scores of position sl of the page in shared memory for the heads hg .. hg + HPT - 1 of the block.
template <int HPT> __device__ __forceinline__ void scores(const float * qs, const __half * Kt, int hg, int sl, float scale, float * sc) {
    float a[HPT];
    for (int x = 0; x < HPT; ++x) a[x] = 0.0f;
    for (int j = 0; j < HD; ++j) {
        const float k = __half2float(Kt[j * KS + sl]);
        for (int x = 0; x < HPT; ++x) a[x] = __fmaf_rn(qs[(hg + x) * HD + j], k, a[x]);
    }
    for (int x = 0; x < HPT; ++x) sc[x] = __fmul_rn(a[x], scale);
}
// The maxima the 64 threads of a group hold for their heads, reduced over the threads; result back in m.
template <int HPT> __device__ __forceinline__ void reduce_max(float * w, int hg, int sl, float * m) {
    __syncthreads();
    for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = m[x];
    __syncthreads();
    for (int wd = PL >> 1; wd > 0; wd >>= 1) {
        if (sl < wd)
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = fmaxf(w[(hg + x) * PL + sl], w[(hg + x) * PL + sl + wd]);
        __syncthreads();
    }
    for (int x = 0; x < HPT; ++x) m[x] = w[(hg + x) * PL];
}
// The sums of one page: weights w[head][row] and V rows in shared memory; thread (hg, sl) adds to its chains.
template <int HPT> __device__ __forceinline__ void add_page(const float * w, const __half * Vs, int hg, int sl, int j0, int j1, float * acc0, float * acc1, float & total) {
    for (int j = j0; j <= j1; ++j) {
        const float v0 = __half2float(Vs[j * HD + sl]), v1 = __half2float(Vs[j * HD + sl + PL]);
        for (int x = 0; x < HPT; ++x) {
            const float wj = w[(hg + x) * PL + j];
            acc0[x] = __fmaf_rn(wj, v0, acc0[x]);
            acc1[x] = __fmaf_rn(wj, v1, acc1[x]);
        }
        if (sl < HPT) total = __fadd_rn(total, w[(hg + sl) * PL + j]);
    }
}
template <int HPT> __device__ __forceinline__ void finish(float * tots, int hg, int sl, size_t qat, const float * gate, float * out, const float * acc0, const float * acc1, float total) {
    if (sl < HPT) tots[hg + sl] = total;
    __syncthreads();
    for (int x = 0; x < HPT; ++x) {
        const float tot = tots[hg + x];
        const size_t at = qat + (size_t) (hg + x) * HD + sl;
        const double g0 = 1.0 / (1.0 + exp(-(double) gate[at])), g1 = 1.0 / (1.0 + exp(-(double) gate[at + PL]));
        out[at] = (float) ((double) __fdiv_rn(acc0[x], tot) * g0);
        out[at + PL] = (float) ((double) __fdiv_rn(acc1[x], tot) * g1);
    }
}

// ---- streaming: both passes in one block per (row, HPB heads); no workspace outside the block
template <int HPB, int HPT> __global__ void k_attn_fast(DevArgs A, const float * q, const float * gate, float * out) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ float tots[HPB];
    __shared__ __align__(16) __half Kt[HD * KS];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;      // position in the page; first head (in the block) of the thread
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];

    // pass 1: the maximum score of every head
    float m[HPT];
    for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
    const int pg0 = lo / PL, pg1 = p / PL;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's scores are done (first page: qs is complete)
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) m[x] = fmaxf(m[x], sc[x]);
        }
    }
    reduce_max<HPT>(w, hg, sl, m);

    // pass 2: weights, sums in position order
    float acc0[HPT], acc1[HPT], total = 0.0f;
    for (int x = 0; x < HPT; ++x) acc0[x] = 0.0f, acc1[x] = 0.0f;
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // everything read from shared memory for the previous page (or the maxima)
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        load_v<NT>(A, tab, kvh, s0, j0, j1, Vs);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], m[x]));
        }
        __syncthreads();
        add_page<HPT>(w, Vs, hg, sl, j0, j1, acc0, acc1, total);
    }
    finish<HPT>(tots, hg, sl, qat, gate, out, acc0, acc1, total);
}

// ---- split: the scores of a step are kept in a workspace S[row][head][position - first position of the row's
// first page] (float32, exactly the values the streaming kernel computes twice), so that
//   k_attn_scores   one block per (row, HPB heads, chunk of cp pages): scores and their maximum per head and chunk.
//                   The chunks of a row run in parallel: a single long context spreads over the whole GPU.
//   k_attn_sum      one block per (row, HPB heads): the maximum over the chunks (order-free), then page by page the
//                   weights expf(score - m) and the sums in position order.
// The same operations on the same values in the same order as the streaming kernel: bit-identical results.
template <int HPB, int HPT> __global__ void k_attn_scores(DevArgs A, const float * q, float * S, float * mx, int sp_cap, int cp, int n_chunks) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ __align__(16) __half Kt[HD * KS];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x, chunk = blockIdx.z;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int pg0 = lo / PL, pg1 = p / PL, pga = pg0 + chunk * cp;
    float * mxo = mx + ((size_t) t * A.n_head + h0) * n_chunks + chunk;
    if (pga > pg1) {
        if (tid < HPB) mxo[(size_t) tid * n_chunks] = -INFINITY;
        return;
    }
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];
    float m[HPT];
    for (int x = 0; x < HPT; ++x) m[x] = -INFINITY;
    float * So = S + ((size_t) t * A.n_head + h0 + hg) * sp_cap + sl;
    for (int pg = pga; pg <= min(pg1, pga + cp - 1); ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        __syncthreads();
        if (sl >= j0 && sl <= j1) {
            float sc[HPT];
            scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
            for (int x = 0; x < HPT; ++x) {
                m[x] = fmaxf(m[x], sc[x]);
                So[(size_t) x * sp_cap + (pg - pg0) * PL] = sc[x];
            }
        }
    }
    reduce_max<HPT>(w, hg, sl, m);
    if (sl == 0)
        for (int x = 0; x < HPT; ++x) mxo[(size_t) (hg + x) * n_chunks] = m[x];
}

template <int HPB, int HPT> __global__ void k_attn_sum(DevArgs A, const float * S, const float * mx, int sp_cap, int n_chunks, const float * gate, float * out) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float w[HPB * PL];
    __shared__ float tots[HPB];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    const int pg0 = lo / PL, pg1 = p / PL;
    // the maximum of the thread's heads over the chunks (order-free; every thread reads the few values itself)
    float m[HPT];
    for (int x = 0; x < HPT; ++x) {
        const float * mh = mx + ((size_t) t * A.n_head + h0 + hg + x) * n_chunks;
        float v = -INFINITY;
        for (int c = 0; c < n_chunks; ++c) v = fmaxf(v, mh[c]);
        m[x] = v;
    }
    const float * Si = S + ((size_t) t * A.n_head + h0 + hg) * sp_cap + sl;
    float acc0[HPT], acc1[HPT], total = 0.0f;
    for (int x = 0; x < HPT; ++x) acc0[x] = 0.0f, acc1[x] = 0.0f;
    // The V rows and scores of a page are requested one page ahead (registers), stored and used when their turn comes.
    uint4 vx[LBV];
    float sc[HPT];
    auto ahead = [&](int pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        fetch_v<NT>(A, tab, kvh, s0, j0, j1, vx);
        if (sl >= j0 && sl <= j1)
            for (int x = 0; x < HPT; ++x) sc[x] = Si[(size_t) x * sp_cap + (pg - pg0) * PL];
    };
    ahead(pg0);
    for (int pg = pg0; pg <= pg1; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's weights and V rows have been used
        store_v<NT>(j0, j1, vx, Vs);
        if (sl >= j0 && sl <= j1)
            for (int x = 0; x < HPT; ++x) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], m[x]));
        if (pg < pg1) ahead(pg + 1);
        __syncthreads();
        add_page<HPT>(w, Vs, hg, sl, j0, j1, acc0, acc1, total);
    }
    finish<HPT>(tots, hg, sl, qat, gate, out, acc0, acc1, total);
}

// ---- flash family (HOUSHO_MUSE_ATTN=flash): online softmax over pages, segments merged. ANOTHER summation order
// than ref/fast, so other bits; within the family a row's result is a function of the row's inputs only.
// The arithmetic of a row and head, with score(s) as above:
//   segment g = the row's attended positions in the pages g * 8 .. g * 8 + 7 (absolute page index: boundaries at
//   multiples of 512 positions from position 0, whatever the step, the chunking or the window start)
//   within a segment, page by page (ascending), from M = -inf, a[i] = 0, t = 0:
//     mp = max of the page's scores;  Mn = max(M, mp);  f = expf(M - Mn);  a[i] = a[i] * f;  t = t * f;  M = Mn
//     for the page's positions s ascending:  w = expf(score(s) - M);  a[i] = fma(w, V[s][i], a[i]);  t = t + w
//   over the segments (ascending), from M = -inf, A[i] = 0, T = 0:
//     Mn = max(M, m_g);  fa = expf(M - Mn);  fb = expf(m_g - Mn);  A[i] = fma(a_g[i], fb, A[i] * fa);
//     T = fma(t_g, fb, T * fa);  M = Mn
//   out[i] = fl32(fl64(A[i] / T) * sigmoid64(gate[i]))
// Two forms of the same operations in the same order (bit-identical; checked by the benchmark and the model check):
//   k_flash        one block per (row, HPB heads) walks the segments; no workspace; K and V are read once
//   k_flash_seg    one block per (row, HPB heads, segment) writes (m_g, t_g, a_g) to the workspace: the segments of
//   k_flash_merge  a long context run in parallel on all SMs; then one block per (row, 4 heads) merges
constexpr int SEG = 8;
constexpr int PW = 2 + HD;      // floats of a partial: m, t, a[128]

// the maxima of the thread's heads over the 64 threads (two warps) of its group
template <int HPT> __device__ __forceinline__ void group_max(float * red, int hg, int sl, float * v) {
    for (int x = 0; x < HPT; ++x)
        for (int o = 16; o > 0; o >>= 1) v[x] = fmaxf(v[x], __shfl_xor_sync(0xffffffffu, v[x], o));
    if ((sl & 31) == 0)
        for (int x = 0; x < HPT; ++x) red[(hg + x) * 2 + (sl >> 5)] = v[x];
    __syncthreads();
    for (int x = 0; x < HPT; ++x) v[x] = fmaxf(red[(hg + x) * 2], red[(hg + x) * 2 + 1]);
}

// One segment (pages pa .. pb) for the block's heads: M, a0, a1 (elements sl and sl + 64) per head of the thread,
// t for head hg + sl (threads sl < HPT).
template <int HPB, int HPT>
__device__ __forceinline__ void flash_segment(const DevArgs & A, const int * tab, int kvh, int lo, int p, int pa, int pb, const float * qs, __half * Kt, __half * Vs, float * w, float * red,
                                              int hg, int sl, float * M, float * a0, float * a1, float & t) {
    constexpr int NT = HPB / HPT * PL;
    for (int x = 0; x < HPT; ++x) M[x] = -INFINITY, a0[x] = 0.0f, a1[x] = 0.0f;
    t = 0.0f;
    for (int pg = pa; pg <= pb; ++pg) {
        const int s0 = pg * PL, j0 = max(lo, s0) - s0, j1 = min(p, s0 + PL - 1) - s0;
        __syncthreads();        // the previous page's weights and V rows have been used
        load_k<NT>(A, tab, kvh, s0, j0, j1, Kt);
        load_v<NT>(A, tab, kvh, s0, j0, j1, Vs);
        __syncthreads();
        const bool in = sl >= j0 && sl <= j1;
        float sc[HPT], mp[HPT];
        if (in) scores<HPT>(qs, Kt, hg, sl, A.scale, sc);
        for (int x = 0; x < HPT; ++x) mp[x] = in ? sc[x] : -INFINITY;
        group_max<HPT>(red, hg, sl, mp);
        for (int x = 0; x < HPT; ++x) {
            const float Mn = fmaxf(M[x], mp[x]), f = expf(__fsub_rn(M[x], Mn));
            a0[x] = __fmul_rn(a0[x], f), a1[x] = __fmul_rn(a1[x], f);
            if (x == sl) t = __fmul_rn(t, f);
            M[x] = Mn;
            if (in) w[(hg + x) * PL + sl] = expf(__fsub_rn(sc[x], Mn));
        }
        __syncthreads();
        add_page<HPT>(w, Vs, hg, sl, j0, j1, a0, a1, t);
    }
}
// a segment's partial into the running state
__device__ __forceinline__ void flash_merge(float & M, float & A0, float & A1, float ms, float a0, float a1) {
    const float Mn = fmaxf(M, ms), fa = expf(__fsub_rn(M, Mn)), fb = expf(__fsub_rn(ms, Mn));
    A0 = __fmaf_rn(a0, fb, __fmul_rn(A0, fa));
    A1 = __fmaf_rn(a1, fb, __fmul_rn(A1, fa));
    M = Mn;
}
__device__ __forceinline__ void flash_merge_t(float M, float & T, float ms, float t) {      // M: before the merge
    const float Mn = fmaxf(M, ms), fa = expf(__fsub_rn(M, Mn)), fb = expf(__fsub_rn(ms, Mn));
    T = __fmaf_rn(t, fb, __fmul_rn(T, fa));
}

template <int HPB, int HPT> __global__ void k_flash(DevArgs A, const float * q, const float * gate, float * out) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ float tots[HPB];
    __shared__ float red[HPB * 2];
    __shared__ __align__(16) __half Kt[HD * KS];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];
    const int pg0 = lo / PL, pg1 = p / PL;
    float M[HPT], A0[HPT], A1[HPT], T = 0.0f;
    for (int x = 0; x < HPT; ++x) M[x] = -INFINITY, A0[x] = 0.0f, A1[x] = 0.0f;
    for (int sg = pg0 / SEG; sg <= pg1 / SEG; ++sg) {
        float ms[HPT], a0[HPT], a1[HPT], ts;
        flash_segment<HPB, HPT>(A, tab, kvh, lo, p, max(pg0, sg * SEG), min(pg1, sg * SEG + SEG - 1), qs, Kt, Vs, w, red, hg, sl, ms, a0, a1, ts);
        for (int x = 0; x < HPT; ++x) {
            if (x == sl) flash_merge_t(M[x], T, ms[x], ts);
            flash_merge(M[x], A0[x], A1[x], ms[x], a0[x], a1[x]);
        }
    }
    finish<HPT>(tots, hg, sl, qat, gate, out, A0, A1, T);
}

template <int HPB, int HPT> __global__ void k_flash_seg(DevArgs A, const float * q, float * P, int n_seg) {
    constexpr int NT = HPB / HPT * PL;
    __shared__ float qs[HPB * HD];
    __shared__ float w[HPB * PL];
    __shared__ float red[HPB * 2];
    __shared__ __align__(16) __half Kt[HD * KS];
    __shared__ __align__(16) __half Vs[PL * HD];
    const int t = blockIdx.y, h0 = blockIdx.x * HPB, kvh = h0 / A.per_kv, tid = threadIdx.x;
    const int sl = tid % PL, hg = tid / PL * HPT;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int pg0 = lo / PL, pg1 = p / PL, sg = pg0 / SEG + (int) blockIdx.z;
    if (sg > pg1 / SEG) return;
    const int * tab = A.table + (size_t) A.slots[t] * A.max_pages;
    const size_t qat = ((size_t) t * A.n_head + h0) * HD;
    for (int e = tid; e < HPB * HD; e += NT) qs[e] = q[qat + e];
    float ms[HPT], a0[HPT], a1[HPT], ts;
    flash_segment<HPB, HPT>(A, tab, kvh, lo, p, max(pg0, sg * SEG), min(pg1, sg * SEG + SEG - 1), qs, Kt, Vs, w, red, hg, sl, ms, a0, a1, ts);
    for (int x = 0; x < HPT; ++x) {
        float * o = P + (((size_t) t * A.n_head + h0 + hg + x) * n_seg + blockIdx.z) * PW;
        if (sl == 0) o[0] = ms[x];
        if (sl == x) o[1] = ts;
        o[2 + sl] = a0[x], o[2 + PL + sl] = a1[x];
    }
}

// one block per (row, 4 heads), 256 threads: thread (head, sl) merges the elements sl and sl + 64 of its head
__global__ void k_flash_merge(DevArgs A, const float * P, int n_seg, const float * gate, float * out) {
    const int t = blockIdx.y, h = blockIdx.x * 4 + threadIdx.x / PL, sl = threadIdx.x % PL;
    const int p = A.pos[t], lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int ns = p / PL / SEG - lo / PL / SEG + 1;
    const float * in = P + ((size_t) t * A.n_head + h) * n_seg * PW;
    float M = -INFINITY, A0 = 0.0f, A1 = 0.0f, T = 0.0f;
    for (int g = 0; g < ns; ++g) {
        const float * o = in + (size_t) g * PW;
        const float ms = o[0];
        flash_merge_t(M, T, ms, o[1]);
        flash_merge(M, A0, A1, ms, o[2 + sl], o[2 + PL + sl]);
    }
    const size_t at = ((size_t) t * A.n_head + h) * HD + sl;
    const double g0 = 1.0 / (1.0 + exp(-(double) gate[at])), g1 = 1.0 / (1.0 + exp(-(double) gate[at + PL]));
    out[at] = (float) ((double) __fdiv_rn(A0, T) * g0);
    out[at + PL] = (float) ((double) __fdiv_rn(A1, T) * g1);
}

const int kShapes[][2] = {{1, 1}, {2, 1}, {2, 2}, {4, 1}, {4, 2}, {4, 4}, {8, 2}, {8, 4}, {8, 8}, {16, 2}, {16, 4}, {16, 8}, {16, 16}, {0, 0}};

struct SplitWs {
    const float * q, * gate;
    float * out, * S, * mx;
    int sp_cap, cp, n_chunks, T;
};
template <int HPB, int HPT> void launch(int kind, const DevArgs & A, const SplitWs & w) {
    const unsigned nt = HPB / HPT * PL, bx = (unsigned) (A.n_head / HPB);
    if (kind == 0) k_attn_fast<HPB, HPT><<<dim3(bx, (unsigned) w.T), nt, 0, hs()>>>(A, w.q, w.gate, w.out);
    else if (kind == 3) k_flash<HPB, HPT><<<dim3(bx, (unsigned) w.T), nt, 0, hs()>>>(A, w.q, w.gate, w.out);
    else if (kind == 4) k_flash_seg<HPB, HPT><<<dim3(bx, (unsigned) w.T, (unsigned) w.n_chunks), nt, 0, hs()>>>(A, w.q, w.S, w.n_chunks);
    else if (kind == 1) k_attn_scores<HPB, HPT><<<dim3(bx, (unsigned) w.T, (unsigned) w.n_chunks), nt, 0, hs()>>>(A, w.q, w.S, w.mx, w.sp_cap, w.cp, w.n_chunks);
    else k_attn_sum<HPB, HPT><<<dim3(bx, (unsigned) w.T), nt, 0, hs()>>>(A, w.S, w.mx, w.sp_cap, w.n_chunks, w.gate, w.out);
}
void launch_shape(int hpb, int hpt, int kind, const DevArgs & A, const SplitWs & w) {
    if (hpb < 1 || A.per_kv % hpb || A.n_head % hpb) throw std::logic_error("muse_attn_fast: heads per block must divide the query heads per K/V head");
    switch (hpb * 100 + hpt) {
#define HOUSHO_SHAPE(B, H) case B * 100 + H: launch<B, H>(kind, A, w); break;
        HOUSHO_SHAPE(1, 1) HOUSHO_SHAPE(2, 1) HOUSHO_SHAPE(2, 2) HOUSHO_SHAPE(4, 1) HOUSHO_SHAPE(4, 2) HOUSHO_SHAPE(4, 4) HOUSHO_SHAPE(8, 2) HOUSHO_SHAPE(8, 4) HOUSHO_SHAPE(8, 8)
        HOUSHO_SHAPE(16, 2) HOUSHO_SHAPE(16, 4) HOUSHO_SHAPE(16, 8) HOUSHO_SHAPE(16, 16)
#undef HOUSHO_SHAPE
        default: throw std::logic_error("muse_attn_fast: shape not built");
    }
}

int env_int(const char * name, int dflt) {
    const char * e = getenv(name);
    return e && *e ? atoi(e) : dflt;
}

// ---- Tensor Core family (HOUSHO_MUSE_ATTN=tc): P0 Paged-KV FP16 FA2 Prefill + P1 Paged-KV FP16 GQA-16:1 Decode ----
// Uses native FP16 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 directly on main's 64-position
// paged FP16 KV pool (page_len == 64 == BN), so every 64-key tile is a single contiguous page with zero per-token
// page-table lookups, zero 272 MiB score-workspace cliff (works up to 1M context), and strict ring-KV/poison safety.

__device__ __forceinline__ __half clamp_f2h(float v) {
    return __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
}

__device__ __forceinline__ __half2 clamp_f2h2(float a, float b) {
    return __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
}

__device__ __forceinline__ void tc_mma16816_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tc_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void tc_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void tc_cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void tc_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void tc_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

constexpr int TC_BM = 64;
constexpr int TC_BN = 64; // exact match with PL == 64!
constexpr int TC_FA2_SMEM = 3 * TC_BM * HD * 2; // 49,152 B = 48 KiB

__global__ void __launch_bounds__(128)
k_muse_prefill_fa2(DevArgs A, const float * __restrict__ q, const float * __restrict__ gate, float * __restrict__ out,
                   int run_start, int run_len) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half * sQ = (__half *) smem_raw;              // [64][128] XOR-swizzled
    __half * sK = sQ + TC_BM * HD;                  // [64][128] XOR-swizzled
    __half * sV = sK + TC_BN * HD;                  // [64][128] XOR-swizzled

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int head = blockIdx.y;
    const int kvh = head / A.per_kv;
    const size_t q_stride = (size_t) A.n_head * HD;

    const int q_base = run_start + (int) blockIdx.x * TC_BM;
    const int run_end = run_start + run_len;
    const int q_end = q_base + TC_BM < run_end ? q_base + TC_BM : run_end;
    const int n_q = q_end - q_base;
    if (n_q <= 0) return;

    const int slot = A.slots[q_base];
    const int p_min = A.pos[q_base];
    const int p_max = p_min + n_q - 1;
    const bool full = (A.window <= 0);
    const int lo_min = full ? 0 : max(0, p_min - A.window + 1);
    const int pg_start = lo_min / PL;
    const int pg_end = p_max / PL;
    const int * tab = A.table + (size_t) slot * A.max_pages;

    // 1) Stage Q[64][128] FP32 -> FP16 into XOR-swizzled sQ
#pragma unroll
    for (int idx = tid; idx < TC_BM * 16; idx += 128) {
        const int r = idx >> 4, c8 = idx & 15;
        const int c_swiz = c8 ^ (r & 7);
        const int qi = q_base + r;
        if (qi < q_end) {
            const float * qp = q + (size_t) qi * q_stride + (size_t) head * HD + c8 * 8;
            const float4 f0 = ((const float4 *) qp)[0];
            const float4 f1 = ((const float4 *) qp)[1];
            const __half2 h0 = clamp_f2h2(f0.x, f0.y);
            const __half2 h1 = clamp_f2h2(f0.z, f0.w);
            const __half2 h2 = clamp_f2h2(f1.x, f1.y);
            const __half2 h3 = clamp_f2h2(f1.z, f1.w);
            ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(*(const uint32_t *) &h0, *(const uint32_t *) &h1,
                                                         *(const uint32_t *) &h2, *(const uint32_t *) &h3);
        } else {
            ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
        }
    }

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

    for (int pg = pg_start; pg <= pg_end; ++pg) {
        const int k0 = pg * PL;
        const __half * k_page = attn_row(A, tab, A.K, k0) + (size_t) kvh * HD;
        const __half * v_page = attn_row(A, tab, A.V, k0) + (size_t) kvh * HD;
        const bool full_page_valid = (k0 >= lo_min) && (k0 + PL - 1 <= p_max);

        // Async-copy sK[64][128] (one contiguous page!)
#pragma unroll
        for (int idx = tid; idx < TC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (full_page_valid || (j >= lo_min && j <= p_max)) {
                tc_cp_async16(sK + (r * 16 + c_swiz) * 8, k_page + (size_t) r * A.kv_width + c8 * 8);
            } else {
                ((uint4 *) sK)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        tc_cp_commit();

        // Async-copy sV[64][128] overlapped with Q@K^T
#pragma unroll
        for (int idx = tid; idx < TC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (full_page_valid || (j >= lo_min && j <= p_max)) {
                tc_cp_async16(sV + (r * 16 + c_swiz) * 8, v_page + (size_t) r * A.kv_width + c8 * 8);
            } else {
                ((uint4 *) sV)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        tc_cp_commit();

        tc_cp_wait<1>();
        __syncthreads();

        // GEMM-1: S[16][64] = Q[16][128] @ K[64][128]^T
        float S[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a0, a1, a2, a3;
            const int qc8 = (kd * 2 + q_ld_c_bit) ^ q_ld_swiz;
            tc_ldmatrix_x4(a0, a1, a2, a3, sQ + (q_ld_row * 16 + qc8) * 8);
#pragma unroll
            for (int kp = 0; kp < 4; ++kp) {
                const int kr = kp * 16 + k_ld_row_off;
                const int kc8 = (kd * 2 + k_ld_c_bit) ^ (kr & 7);
                uint32_t b00, b01, b10, b11;
                tc_ldmatrix_x4(b00, b01, b10, b11, sK + (kr * 16 + kc8) * 8);
                tc_mma16816_f16(S[kp * 2],     a0, a1, a2, a3, b00, b01);
                tc_mma16816_f16(S[kp * 2 + 1], a0, a1, a2, a3, b10, b11);
            }
        }

        // Scale + exact Full / SWA causal/window mask
        const bool need_mask = (k0 + PL - 1 > p_min) || (!full && (k0 < p_max - A.window + 1));
        float tm0 = -INFINITY, tm1 = -INFINITY;
        if (!need_mask) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                S[j][0] *= A.scale; S[j][1] *= A.scale; S[j][2] *= A.scale; S[j][3] *= A.scale;
                tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1]));
                tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3]));
            }
        } else {
            const int wlo0 = full ? 0 : max(0, qp0 - A.window + 1);
            const int wlo1 = full ? 0 : max(0, qp1 - A.window + 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col0 = k0 + j * 8 + 2 * t;
                const int col1 = col0 + 1;
                const bool ok00 = v0 && col0 <= qp0 && col0 >= wlo0;
                const bool ok01 = v0 && col1 <= qp0 && col1 >= wlo0;
                const bool ok10 = v1 && col0 <= qp1 && col0 >= wlo1;
                const bool ok11 = v1 && col1 <= qp1 && col1 >= wlo1;
                S[j][0] = ok00 ? S[j][0] * A.scale : -INFINITY;
                S[j][1] = ok01 ? S[j][1] * A.scale : -INFINITY;
                S[j][2] = ok10 ? S[j][2] * A.scale : -INFINITY;
                S[j][3] = ok11 ? S[j][3] * A.scale : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(S[j][0], S[j][1]));
                tm1 = fmaxf(tm1, fmaxf(S[j][2], S[j][3]));
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float mn0 = fmaxf(m0, tm0);
        const float mn1 = fmaxf(m1, tm1);
        const float a0_sc = (m0 == -INFINITY) ? 0.f : expf(m0 - mn0);
        const float a1_sc = (m1 == -INFINITY) ? 0.f : expf(m1 - mn1);
        l0 *= a0_sc; l1 *= a1_sc;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            O[dt][0] *= a0_sc; O[dt][1] *= a0_sc;
            O[dt][2] *= a1_sc; O[dt][3] *= a1_sc;
        }

        float sum0 = 0.f, sum1 = 0.f;
        uint32_t P_frag[4][4];
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int j0 = kp * 2, j1 = kp * 2 + 1;
            const float p00 = (S[j0][0] == -INFINITY) ? 0.f : expf(S[j0][0] - mn0);
            const float p01 = (S[j0][1] == -INFINITY) ? 0.f : expf(S[j0][1] - mn0);
            const float p02 = (S[j0][2] == -INFINITY) ? 0.f : expf(S[j0][2] - mn1);
            const float p03 = (S[j0][3] == -INFINITY) ? 0.f : expf(S[j0][3] - mn1);
            const float p10 = (S[j1][0] == -INFINITY) ? 0.f : expf(S[j1][0] - mn0);
            const float p11 = (S[j1][1] == -INFINITY) ? 0.f : expf(S[j1][1] - mn0);
            const float p12 = (S[j1][2] == -INFINITY) ? 0.f : expf(S[j1][2] - mn1);
            const float p13 = (S[j1][3] == -INFINITY) ? 0.f : expf(S[j1][3] - mn1);
            sum0 += p00 + p01 + p10 + p11;
            sum1 += p02 + p03 + p12 + p13;
            const __half2 f0 = __floats2half2_rn(p00, p01);
            const __half2 f1 = __floats2half2_rn(p02, p03);
            const __half2 f2 = __floats2half2_rn(p10, p11);
            const __half2 f3 = __floats2half2_rn(p12, p13);
            P_frag[kp][0] = *(const uint32_t *) &f0;
            P_frag[kp][1] = *(const uint32_t *) &f1;
            P_frag[kp][2] = *(const uint32_t *) &f2;
            P_frag[kp][3] = *(const uint32_t *) &f3;
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0; l1 += sum1;
        m0 = mn0; m1 = mn1;

        tc_cp_wait<0>();
        __syncthreads();

        // GEMM-2: O[16][128] += P[16][64] @ V[64][128]
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int vr = kp * 16 + v_ld_row_off;
            const int v_swiz = vr & 7;
            const uint32_t pa0 = P_frag[kp][0], pa1 = P_frag[kp][1], pa2 = P_frag[kp][2], pa3 = P_frag[kp][3];
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc8 = (dp * 2 + v_ld_c_bit) ^ v_swiz;
                uint32_t vb00, vb01, vb10, vb11;
                tc_ldmatrix_x4_trans(vb00, vb01, vb10, vb11, sV + (vr * 16 + vc8) * 8);
                tc_mma16816_f16(O[dp * 2],     pa0, pa1, pa2, pa3, vb00, vb01);
                tc_mma16816_f16(O[dp * 2 + 1], pa0, pa1, pa2, pa3, vb10, vb11);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize O by 1/l, multiply by FP64 sigmoid(gate), store FP32
    const double inv_l0 = l0 > 0.f ? 1.0 / (double) l0 : 0.0;
    const double inv_l1 = l1 > 0.f ? 1.0 / (double) l1 : 0.0;
    const int qi0 = q_base + r0;
    const int qi1 = q_base + r1;
    if (v0) {
        const size_t base = (size_t) qi0 * q_stride + (size_t) head * HD;
        const float * g0 = gate + base;
        float * o0 = out + base;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + 2 * t;
            o0[d0]     = (float) ((double) O[dt][0] * inv_l0 / (1.0 + exp(-(double) g0[d0])));
            o0[d0 + 1] = (float) ((double) O[dt][1] * inv_l0 / (1.0 + exp(-(double) g0[d0 + 1])));
        }
    }
    if (v1) {
        const size_t base = (size_t) qi1 * q_stride + (size_t) head * HD;
        const float * g1 = gate + base;
        float * o1 = out + base;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d0 = dt * 8 + 2 * t;
            o1[d0]     = (float) ((double) O[dt][2] * inv_l1 / (1.0 + exp(-(double) g1[d0])));
            o1[d0 + 1] = (float) ((double) O[dt][3] * inv_l1 / (1.0 + exp(-(double) g1[d0 + 1])));
        }
    }
}

// P1: Paged-KV FP16 GQA-16:1 Tensor Core Decode (split-K across pages, zero 272 MiB score-workspace limit)
__global__ void __launch_bounds__(128)
k_muse_decode_gqa_tc(DevArgs A, const float * __restrict__ q, const int * __restrict__ row_idx,
                     float * __restrict__ pacc, float * __restrict__ pml) {
    __shared__ __align__(16) __half sK[TC_BN * HD];  // 16 KiB (reused for 4-warp O reduction)
    __shared__ __align__(16) __half sV[TC_BN * HD];  // 16 KiB
    __shared__ __align__(16) __half sQ[16 * HD];     //  4 KiB (reused for 4-warp (m,l) reduction)

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int di = blockIdx.x;
    const int item = row_idx ? row_idx[di] : di;
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    const int S = gridDim.z;
    const int head0 = kvh * 16;
    const size_t q_stride = (size_t) A.n_head * HD;

    const int p = A.pos[item];
    const int slot = A.slots[item];
    const int lo = A.window > 0 ? max(0, p - A.window + 1) : 0;
    const int pg0 = lo / PL;
    const int pg1 = p / PL;
    const int n_pages = pg1 - pg0 + 1;
    const int pages_per_sp = (n_pages + S - 1) / S;
    const int sp_pg0 = pg0 + sp * pages_per_sp;
    const int sp_pg1 = min(pg1 + 1, sp_pg0 + pages_per_sp);

    if (sp_pg0 >= sp_pg1) {
#pragma unroll
        for (int qh = 0; qh < 16; ++qh) {
            const size_t at = ((size_t) di * A.n_head + head0 + qh) * S + sp;
            pacc[at * HD + tid] = 0.f;
            if (tid == 0) pml[at * 2] = -INFINITY, pml[at * 2 + 1] = 0.f;
        }
        return;
    }

    // Stage Q[16][128] FP32 -> FP16 into XOR-swizzled sQ
#pragma unroll
    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int r = idx >> 4, c8 = idx & 15;
        const int c_swiz = c8 ^ (r & 7);
        const float * qp = q + (size_t) item * q_stride + (size_t) (head0 + r) * HD + c8 * 8;
        const float4 f0 = ((const float4 *) qp)[0];
        const float4 f1 = ((const float4 *) qp)[1];
        const __half2 h0 = clamp_f2h2(f0.x, f0.y);
        const __half2 h1 = clamp_f2h2(f0.z, f0.w);
        const __half2 h2 = clamp_f2h2(f1.x, f1.y);
        const __half2 h3 = clamp_f2h2(f1.z, f1.w);
        ((uint4 *) sQ)[r * 16 + c_swiz] = make_uint4(*(const uint32_t *) &h0, *(const uint32_t *) &h1,
                                                     *(const uint32_t *) &h2, *(const uint32_t *) &h3);
    }
    __syncthreads();

    uint32_t qf[8][4];
    const int q_ld_row = lane & 15;
    const int q_ld_swiz = q_ld_row & 7;
    const int q_ld_c_bit = lane >> 4;
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int qc8 = (kd * 2 + q_ld_c_bit) ^ q_ld_swiz;
        tc_ldmatrix_x4(qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], sQ + (q_ld_row * 16 + qc8) * 8);
    }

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

    const int * tab = A.table + (size_t) slot * A.max_pages;
    for (int pg = sp_pg0; pg < sp_pg1; ++pg) {
        const int k0 = pg * PL;
        const __half * k_page = attn_row(A, tab, A.K, k0) + (size_t) kvh * HD;
        const __half * v_page = attn_row(A, tab, A.V, k0) + (size_t) kvh * HD;
        const bool full_page_valid = (k0 >= lo) && (k0 + PL - 1 <= p);

#pragma unroll
        for (int idx = tid; idx < TC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (full_page_valid || (j >= lo && j <= p)) {
                tc_cp_async16(sK + (r * 16 + c_swiz) * 8, k_page + (size_t) r * A.kv_width + c8 * 8);
            } else {
                ((uint4 *) sK)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        tc_cp_commit();

#pragma unroll
        for (int idx = tid; idx < TC_BN * 16; idx += 128) {
            const int r = idx >> 4, c8 = idx & 15;
            const int c_swiz = c8 ^ (r & 7);
            const int j = k0 + r;
            if (full_page_valid || (j >= lo && j <= p)) {
                tc_cp_async16(sV + (r * 16 + c_swiz) * 8, v_page + (size_t) r * A.kv_width + c8 * 8);
            } else {
                ((uint4 *) sV)[r * 16 + c_swiz] = make_uint4(0, 0, 0, 0);
            }
        }
        tc_cp_commit();

        tc_cp_wait<1>();
        __syncthreads();

        const int wk0 = k0 + warp * 16;
        const bool warp_active = (wk0 <= p) && (wk0 + 15 >= lo);
        uint32_t pa0 = 0, pa1 = 0, pa2 = 0, pa3 = 0;
        if (warp_active) {
            float S0[4] = {0.f, 0.f, 0.f, 0.f};
            float S1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int kc8 = (kd * 2 + k_ld_c_bit) ^ k_ld_swiz;
                uint32_t b00, b01, b10, b11;
                tc_ldmatrix_x4(b00, b01, b10, b11, sK + (k_ld_row * 16 + kc8) * 8);
                tc_mma16816_f16(S0, qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], b00, b01);
                tc_mma16816_f16(S1, qf[kd][0], qf[kd][1], qf[kd][2], qf[kd][3], b10, b11);
            }
            if (full_page_valid || (wk0 >= lo && wk0 + 15 <= p)) {
                S0[0] *= A.scale; S0[1] *= A.scale; S0[2] *= A.scale; S0[3] *= A.scale;
                S1[0] *= A.scale; S1[1] *= A.scale; S1[2] *= A.scale; S1[3] *= A.scale;
            } else {
                const int c0 = wk0 + 2 * t, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
                const bool ok0 = (c0 >= lo && c0 <= p), ok1 = (c1 >= lo && c1 <= p);
                const bool ok2 = (c2 >= lo && c2 <= p), ok3 = (c3 >= lo && c3 <= p);
                S0[0] = ok0 ? S0[0] * A.scale : -INFINITY;
                S0[1] = ok1 ? S0[1] * A.scale : -INFINITY;
                S0[2] = ok0 ? S0[2] * A.scale : -INFINITY;
                S0[3] = ok1 ? S0[3] * A.scale : -INFINITY;
                S1[0] = ok2 ? S1[0] * A.scale : -INFINITY;
                S1[1] = ok3 ? S1[1] * A.scale : -INFINITY;
                S1[2] = ok2 ? S1[2] * A.scale : -INFINITY;
                S1[3] = ok3 ? S1[3] * A.scale : -INFINITY;
            }
            float tm0 = fmaxf(fmaxf(S0[0], S0[1]), fmaxf(S1[0], S1[1]));
            float tm1 = fmaxf(fmaxf(S0[2], S0[3]), fmaxf(S1[2], S1[3]));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float mn0 = fmaxf(m0, tm0);
            const float mn1 = fmaxf(m1, tm1);
            const float a0_sc = (m0 == -INFINITY) ? 0.f : expf(m0 - mn0);
            const float a1_sc = (m1 == -INFINITY) ? 0.f : expf(m1 - mn1);
            l0 *= a0_sc; l1 *= a1_sc;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                O[dt][0] *= a0_sc; O[dt][1] *= a0_sc;
                O[dt][2] *= a1_sc; O[dt][3] *= a1_sc;
            }
            const float p00 = (S0[0] == -INFINITY) ? 0.f : expf(S0[0] - mn0);
            const float p01 = (S0[1] == -INFINITY) ? 0.f : expf(S0[1] - mn0);
            const float p02 = (S0[2] == -INFINITY) ? 0.f : expf(S0[2] - mn1);
            const float p03 = (S0[3] == -INFINITY) ? 0.f : expf(S0[3] - mn1);
            const float p10 = (S1[0] == -INFINITY) ? 0.f : expf(S1[0] - mn0);
            const float p11 = (S1[1] == -INFINITY) ? 0.f : expf(S1[1] - mn0);
            const float p12 = (S1[2] == -INFINITY) ? 0.f : expf(S1[2] - mn1);
            const float p13 = (S1[3] == -INFINITY) ? 0.f : expf(S1[3] - mn1);
            float sum0 = p00 + p01 + p10 + p11;
            float sum1 = p02 + p03 + p12 + p13;
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 += sum0; l1 += sum1;
            m0 = mn0; m1 = mn1;

            const __half2 f0 = __floats2half2_rn(p00, p01);
            const __half2 f1 = __floats2half2_rn(p02, p03);
            const __half2 f2 = __floats2half2_rn(p10, p11);
            const __half2 f3 = __floats2half2_rn(p12, p13);
            pa0 = *(const uint32_t *) &f0;
            pa1 = *(const uint32_t *) &f1;
            pa2 = *(const uint32_t *) &f2;
            pa3 = *(const uint32_t *) &f3;
        }

        tc_cp_wait<0>();
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int vc8 = (dp * 2 + v_ld_c_bit) ^ v_ld_swiz;
                uint32_t vb00, vb01, vb10, vb11;
                tc_ldmatrix_x4_trans(vb00, vb01, vb10, vb11, sV + (v_ld_row * 16 + vc8) * 8);
                tc_mma16816_f16(O[dp * 2],     pa0, pa1, pa2, pa3, vb00, vb01);
                tc_mma16816_f16(O[dp * 2 + 1], pa0, pa1, pa2, pa3, vb10, vb11);
            }
        }
        __syncthreads();
    }

    // 4-warp reduction reusing sK / sV / sQ
    float * sO_w = (warp < 2 ? (float *) sK : (float *) sV) + (warp & 1) * (16 * HD);
    float * sML = (float *) sQ;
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
    const int d = tid;
#pragma unroll
    for (int qh = 0; qh < 16; ++qh) {
        const float mw0 = sML[(0 * 16 + qh) * 2], lw0 = sML[(0 * 16 + qh) * 2 + 1];
        const float mw1 = sML[(1 * 16 + qh) * 2], lw1 = sML[(1 * 16 + qh) * 2 + 1];
        const float mw2 = sML[(2 * 16 + qh) * 2], lw2 = sML[(2 * 16 + qh) * 2 + 1];
        const float mw3 = sML[(3 * 16 + qh) * 2], lw3 = sML[(3 * 16 + qh) * 2 + 1];
        const float M = fmaxf(fmaxf(mw0, mw1), fmaxf(mw2, mw3));
        float L = 0.f, o = 0.f;
        if (M != -INFINITY) {
            const float e0 = mw0 == -INFINITY ? 0.f : expf(mw0 - M);
            const float e1 = mw1 == -INFINITY ? 0.f : expf(mw1 - M);
            const float e2 = mw2 == -INFINITY ? 0.f : expf(mw2 - M);
            const float e3 = mw3 == -INFINITY ? 0.f : expf(mw3 - M);
            L = lw0 * e0 + lw1 * e1 + lw2 * e2 + lw3 * e3;
            o = sO0[(0 * 16 + qh) * HD + d] * e0 + sO0[(1 * 16 + qh) * HD + d] * e1
              + sO1[(0 * 16 + qh) * HD + d] * e2 + sO1[(1 * 16 + qh) * HD + d] * e3;
        }
        const size_t at = ((size_t) di * A.n_head + head0 + qh) * S + sp;
        pacc[at * HD + d] = o;
        if (d == 0) pml[at * 2] = M, pml[at * 2 + 1] = L;
    }
}

__global__ void __launch_bounds__(128)
k_muse_decode_gqa_merge(const float * __restrict__ pacc, const float * __restrict__ pml,
                        const float * __restrict__ gate, const int * __restrict__ row_idx,
                        int n_head, int S, float * __restrict__ out) {
    const int di = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int item = row_idx ? row_idx[di] : di;
    const size_t base = ((size_t) di * n_head + head) * S;

    float M = -INFINITY;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pml[(base + s) * 2]);
    double L = 0.0, O = 0.0;
    if (M != -INFINITY) {
        for (int s = 0; s < S; ++s) {
            const float ms = pml[(base + s) * 2];
            const float ls = pml[(base + s) * 2 + 1];
            if (ms != -INFINITY && ls > 0.f) {
                const double w = exp((double) (ms - M));
                L += (double) ls * w;
                O += (double) pacc[(base + s) * HD + d] * w;
            }
        }
    }
    const size_t oat = ((size_t) item * n_head + head) * HD + d;
    const double g = 1.0 / (1.0 + exp(-(double) gate[oat]));
    out[oat] = (float) ((L > 0.0 ? O / L : 0.0) * g);
}

struct TcStepState {
    struct Run { int start, len, pos0; };
    bool valid = false;
    int T = 0;
    std::vector<Run> prefill_runs;
    std::vector<int> dec_rows;
    int dec_max_pos = -1;
    int * d_dec_rows = nullptr;
    size_t d_dec_cap = 0;
    float * d_pacc = nullptr;
    float * d_pml = nullptr;
    size_t pacc_cap = 0;
    bool fa2_attr_set = false;
} g_tc;

void ensure_tc_partial(size_t need_items) {
    if (need_items <= g_tc.pacc_cap) return;
    if (g_tc.d_pacc) cudaFree(g_tc.d_pacc);
    if (g_tc.d_pml) cudaFree(g_tc.d_pml);
    if (cudaMalloc(&g_tc.d_pacc, need_items * HD * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_tc.d_pml, need_items * 2 * sizeof(float)) != cudaSuccess)
        throw std::runtime_error("muse_attn_tc: partial buffer allocation failed");
    g_tc.pacc_cap = need_items;
}

void ensure_tc_dec_rows(int n_dec) {
    if ((size_t) n_dec > g_tc.d_dec_cap) {
        if (g_tc.d_dec_rows) cudaFree(g_tc.d_dec_rows);
        if (cudaMalloc(&g_tc.d_dec_rows, (size_t) n_dec * sizeof(int)) != cudaSuccess)
            throw std::runtime_error("muse_attn_tc: dec_rows allocation failed");
        g_tc.d_dec_cap = (size_t) n_dec;
    }
    if (cudaMemcpyAsync(g_tc.d_dec_rows, g_tc.dec_rows.data(), (size_t) n_dec * sizeof(int), cudaMemcpyHostToDevice, hs()) != cudaSuccess)
        throw std::runtime_error("muse_attn_tc: dec_rows upload failed");
}

inline bool tc_use_prefill_fa2(int run_len, int pos0) {
    return (run_len >= 64) || (run_len >= 32 && pos0 >= 192) || (run_len >= 16 && pos0 >= 448);
}

inline bool tc_use_decode_gqa(int n_dec, int max_pos) {
    return (n_dec >= 16 && max_pos >= 100) || (n_dec >= 4 && max_pos >= 384) || (max_pos >= 1024);
}

// The score workspace of the split kernels: allocated once, at the first step that uses it, at its full fixed size
// (HOUSHO_MUSE_ATTN_WS_MB, default 272 MiB: the scores of 1,024 rows over a 2,048-position window, + 1/64 of it for the chunk maxima). Steps whose scores do not fit
// (rows x 32 heads x positions x 4 B) use the streaming kernel.
struct ScoreWs {
    float * S = nullptr, * mx = nullptr;
    size_t floats = 0;
} g_ws;
int g_step_max_pos = -1;
int g_ws_auto_mb = 0;

bool ensure_ws() {
    if (g_ws.S) return true;
    // HOUSHO_MUSE_ATTN_WS_MB: a size in MiB (default 272), 0 = no workspace (streaming kernel only), or "auto" =
    // the size the model asked for from its configuration (muse_attn_ws_auto), never below 272
    const char * e = getenv("HOUSHO_MUSE_ATTN_WS_MB");
    const size_t mb = e && std::string(e) == "auto" ? (size_t) std::max(272, g_ws_auto_mb) : (size_t) std::max(0, env_int("HOUSHO_MUSE_ATTN_WS_MB", 272));
    if (!mb) return false;
    g_ws.floats = mb * 1048576 / 4;
    if (cudaMalloc(&g_ws.S, g_ws.floats * 4) != cudaSuccess || cudaMalloc(&g_ws.mx, g_ws.floats / PL * 4) != cudaSuccess)
        throw std::runtime_error("muse_attn_fast: score workspace allocation failed (HOUSHO_MUSE_ATTN_WS_MB)");
    return true;
}

} // namespace

const int (* muse_attn_shapes())[2] { return kShapes; }
size_t muse_attn_ws_bytes() { return g_ws.S ? g_ws.floats * 4 + g_ws.floats / PL * 4 : 0; }
void muse_attn_step(int max_pos) {
    g_step_max_pos = max_pos;
    g_tc.valid = false;
}

void muse_attn_step_batch(const int * h_slots, const int * h_pos, int T) {
    g_tc.valid = false;
    g_tc.T = T;
    g_tc.prefill_runs.clear();
    g_tc.dec_rows.clear();
    g_tc.dec_max_pos = -1;
    if (T <= 0 || !h_slots || !h_pos) {
        g_step_max_pos = -1;
        return;
    }
    int mp = -1;
    for (int i = 0; i < T; ++i)
        if (h_pos[i] > mp) mp = h_pos[i];
    g_step_max_pos = mp;

    int i = 0;
    while (i < T) {
        int j = i + 1;
        while (j < T && h_slots[j] == h_slots[i] && h_pos[j] == h_pos[j - 1] + 1) ++j;
        const int len = j - i;
        if (tc_use_prefill_fa2(len, h_pos[i])) {
            g_tc.prefill_runs.push_back({i, len, h_pos[i]});
        } else {
            for (int k = i; k < j; ++k) {
                g_tc.dec_rows.push_back(k);
                if (h_pos[k] > g_tc.dec_max_pos) g_tc.dec_max_pos = h_pos[k];
            }
        }
        i = j;
    }
    if (!g_tc.prefill_runs.empty() && !g_tc.dec_rows.empty()) {
        ensure_tc_dec_rows((int) g_tc.dec_rows.size());
    }
    g_tc.valid = true;
}

int muse_attn_mode() {
    static const int m = [] {
        const char * e = getenv("HOUSHO_MUSE_ATTN");
        if (!e || !*e || std::string(e) == "tc") return kMuseAttnTc;
        if (std::string(e) == "fast") return kMuseAttnFast;
        if (std::string(e) == "ref") return kMuseAttnRef;
        if (std::string(e) == "flash") return kMuseAttnFlash;
        throw std::runtime_error("HOUSHO_MUSE_ATTN: ref, fast, flash or tc expected");
    }();
    return m;
}
const char * muse_attn_name(int mode) {
    if (mode == kMuseAttnTc) return "tc (Tensor Core FP16 paged FA2 prefill + GQA-16:1 decode, fallback to fast on short decode)";
    if (mode == kMuseAttnFlash) return "flash (EXPERIMENTAL: online softmax by page, 512-position segments merged; other bits than ref)";
    return mode == kMuseAttnFast ? "fast (a page of K/V in shared memory per block of query heads; the ref arithmetic)" : "ref (one block per row and query head)";
}

void muse_attn_ws_auto(int rows, int n_head, long positions) {
    // scores of `rows` rows over `positions` positions (4 B per head and position) + 1/64 of it for the chunk maxima,
    // capped at 2 GiB
    const double mib = (double) rows * n_head * (double) positions * 4.0 * (1.0 + 1.0 / 64) / 1048576.0;
    g_ws_auto_mb = (int) std::min(2048.0, std::ceil(mib) + 1);
}

void muse_attn_fast(const MuseAttnArgs & a, const float * q, const float * gate, float * out, int T, const MuseAttnPlan & plan_in) {
    if (a.hd != HD || a.page_len != PL || a.kv_width % 8) throw std::logic_error("muse_attn_fast: heads of 128 values and pages of 64 positions expected");
    if (T < 1) return;
    static const int env_split = env_int("HOUSHO_MUSE_ATTN_SPLIT", -1);
    MuseAttnPlan pl = plan_in;
    if (pl.split < 0) pl.split = env_split;
    if (pl.max_pos < 0) pl.max_pos = g_step_max_pos;
    DevArgs A;
    A.K = (const __half *) a.K, A.V = (const __half *) a.V, A.table = a.table, A.slots = a.slots, A.pos = a.pos;
    A.max_pages = a.max_pages, A.n_attn = a.n_attn, A.page_len = a.page_len, A.kv_width = a.kv_width, A.layer = a.layer;
    A.n_head = a.n_head, A.per_kv = a.per_kv, A.window = a.window, A.scale = a.scale;
    SplitWs w{q, gate, out, nullptr, nullptr, 0, 0, 0, T};
    // pages a row of this step can attend to: all up to the largest position, or the window's
    const int pages = pl.max_pos < 0 ? 0 : a.window > 0 ? std::min(pl.max_pos / PL + 1, (a.window + PL - 2) / PL + 1) : pl.max_pos / PL + 1;
    const int groups = a.n_head / a.per_kv;
    if (pl.family < 0) {
        const int mode = muse_attn_mode();
        pl.family = mode == kMuseAttnTc ? 2 : (mode == kMuseAttnFlash ? 1 : 0);
    }
    if (pl.family == 2) {
        const bool have_batch = g_tc.valid && g_tc.T == T;
        // Pure prefill / mixed step with FA2 runs
        if (have_batch && !g_tc.prefill_runs.empty()) {
            if (!g_tc.fa2_attr_set) {
                cudaFuncSetAttribute(k_muse_prefill_fa2, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_FA2_SMEM);
                g_tc.fa2_attr_set = true;
            }
            for (const auto & r : g_tc.prefill_runs) {
                const int n_qblk = (r.len + TC_BM - 1) / TC_BM;
                k_muse_prefill_fa2<<<dim3((unsigned) n_qblk, (unsigned) a.n_head), 128, TC_FA2_SMEM, hs()>>>(A, q, gate, out, r.start, r.len);
            }
            const int n_dec = (int) g_tc.dec_rows.size();
            if (n_dec > 0 && a.per_kv == 16) {
                const int dec_pages = g_tc.dec_max_pos < 0 ? 1 : (a.window > 0 ? std::min(g_tc.dec_max_pos / PL + 1, (a.window + PL - 2) / PL + 1) : g_tc.dec_max_pos / PL + 1);
                int S = n_dec >= 32 ? 4 : n_dec >= 16 ? 8 : n_dec >= 4 ? 16 : 32;
                S = std::max(1, std::min(S, dec_pages));
                ensure_tc_partial((size_t) n_dec * a.n_head * S);
                k_muse_decode_gqa_tc<<<dim3((unsigned) n_dec, (unsigned) groups, (unsigned) S), 128, 0, hs()>>>(A, q, g_tc.d_dec_rows, g_tc.d_pacc, g_tc.d_pml);
                k_muse_decode_gqa_merge<<<dim3((unsigned) n_dec, (unsigned) a.n_head), 128, 0, hs()>>>(g_tc.d_pacc, g_tc.d_pml, gate, g_tc.d_dec_rows, a.n_head, S, out);
                return;
            }
            if (n_dec == 0) return;
            // Non-16 GQA mixed fallback: run full fast kernel on all rows (rare non-Glimmer case)
        }
        // Pure decode step (or caller did not call muse_attn_step_batch)
        const int dec_mp = have_batch ? g_tc.dec_max_pos : pl.max_pos;
        if (a.per_kv == 16 && dec_mp >= 0 && tc_use_decode_gqa(T, dec_mp)) {
            const int dec_pages = a.window > 0 ? std::min(dec_mp / PL + 1, (a.window + PL - 2) / PL + 1) : dec_mp / PL + 1;
            int S = T >= 64 ? 2 : T >= 32 ? 4 : T >= 16 ? 8 : T >= 4 ? 16 : 32;
            if (T <= 2 && dec_pages >= 64) S = 64;
            S = std::max(1, std::min(S, dec_pages));
            ensure_tc_partial((size_t) T * a.n_head * S);
            k_muse_decode_gqa_tc<<<dim3((unsigned) T, (unsigned) groups, (unsigned) S), 128, 0, hs()>>>(A, q, nullptr, g_tc.d_pacc, g_tc.d_pml);
            k_muse_decode_gqa_merge<<<dim3((unsigned) T, (unsigned) a.n_head), 128, 0, hs()>>>(g_tc.d_pacc, g_tc.d_pml, gate, nullptr, a.n_head, S, out);
            return;
        }
        // Short decode below P1 gate falls through to fast (zero overhead!)
        pl.family = 0;
    }
    if (pl.family == 1) {
        // segments a row can have: its pages lie in at most (pages + 6) / 8 + 1 segments
        const int n_seg = (pages + SEG - 2) / SEG + 1;
        bool par = pl.split != 0 && pages > 0 && a.n_head % 4 == 0 && ensure_ws() && (size_t) T * a.n_head * n_seg * PW <= g_ws.floats;
        if (pl.split > 0 && !par) throw std::runtime_error("muse_attn_fast: the parallel flash form was asked for but its partials do not fit the workspace");
        if (pl.split < 0 && (T > 64 || n_seg < 2)) par = false;    // many rows fill the GPU without it
        int b = pl.b1, t = pl.t1;
        if (!par) {
            if (!b) {
                if (T <= 2) b = 2, t = 1;
                else if (T <= 16) b = 4, t = 2;
                else if (T <= 64) b = 8, t = 4;
                else b = 16, t = 8;
            }
            launch_shape(b, t, 3, A, w);
            return;
        }
        if (!b) {
            if ((long) T * groups * n_seg >= 432) b = 16, t = 8;
            else b = 8, t = 4;
        }
        w.S = g_ws.S, w.n_chunks = n_seg;
        launch_shape(b, t, 4, A, w);
        k_flash_merge<<<dim3((unsigned) (a.n_head / 4), (unsigned) T), 4 * PL, 0, hs()>>>(A, g_ws.S, n_seg, gate, out);
        return;
    }
    const bool split = pl.split != 0 && pages > 0 && ensure_ws() && (size_t) T * a.n_head * pages * PL <= g_ws.floats;
    if (pl.split > 0 && !split) throw std::runtime_error("muse_attn_fast: the split kernels were asked for but the scores do not fit the workspace (or the largest position is unknown)");
    if (!split) {
        int b = pl.b1, t = pl.t1;
        if (!b) {
            static const int eb = env_int("HOUSHO_MUSE_ATTN_SHAPE_B", 0), et = env_int("HOUSHO_MUSE_ATTN_SHAPE_T", 0);
            b = eb, t = et;
        }
        if (!b) {
            // by the number of rows, from tests/muse_attn_bench.cu
            if (T <= 2) b = 2, t = 1;
            else if (T <= 16) b = 4, t = 1;
            else if (T <= 64) b = 8, t = 4;
            else b = 16, t = 8;
        }
        launch_shape(b, t, 0, A, w);
        return;
    }
    w.S = g_ws.S, w.mx = g_ws.mx, w.sp_cap = pages * PL;
    int b1 = pl.b1, t1 = pl.t1, b2 = pl.b2, t2 = pl.t2, cp = pl.cp;
    const long tiles = (long) T * groups * pages;       // (row, K/V head, page) units of score work
    if (!b1) {
        // enough blocks to occupy the SMs, else the fewest instructions per score
        if (tiles >= 432) b1 = 16, t1 = 8;
        else b1 = 8, t1 = 4;
    }
    if (!cp) cp = tiles >= 8192 ? 4 : 1;
    if (!b2) {
        // few rows: many small blocks (the sums of a row are chains over its context: they spread over the SMs
        // only by head); many rows: the fewest loads and instructions per row
        if (T <= 2) b2 = 2, t2 = 1;
        else if (T <= 32) b2 = 4, t2 = 2;
        else if (T <= 128) b2 = 8, t2 = 4;
        else b2 = 16, t2 = 8;
    }
    w.cp = cp, w.n_chunks = (pages + cp - 1) / cp;
    if (pl.only != 2) launch_shape(b1, t1, 1, A, w);
    if (pl.only != 1) launch_shape(b2, t2, 2, A, w);
}

} // namespace housho::native::cuda
