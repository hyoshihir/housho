// Correctness, boundary, determinism, and speed verification for Glimmer 30B attention:
// Locks down Full-Attention (13 layers) and SWA-1024 (39 layers) separately against the production scalar
// reference (k_attn + k_attn_merge) and an independent CPU FP64 reference on boundary shapes.
//
// Usage:
//   CUDA_VISIBLE_DEVICES=4 ./glimmer_attn_check [--bench]
#include "housho/native/cuda/glimmer_attn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace housho::native::cuda;

namespace {

using C = housho::native::GlimmerConfig;
using bf16 = __nv_bfloat16;

constexpr int NH = C::n_head;      // 32
constexpr int NKV = C::n_kv;       // 2
constexpr int HD = C::head_dim;    // 128
constexpr int QD = NH * HD;        // 4096
constexpr int KD = NKV * HD;       // 256
constexpr int QKVG = QD + 2 * KD + QD; // 8704
constexpr int WIN = C::window;     // 1024

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Independent CPU FP64 exact attention for a single contiguous run (verifies scalar reference too).
std::vector<float> cpu_attn_ref(const std::vector<float> & q, const std::vector<float> & qkvg,
                                const std::vector<uint16_t> & kc, const std::vector<uint16_t> & vc,
                                int run_start, int run_len, int seq_id, int p0, bool full, int slots) {
    std::vector<float> out((size_t) run_len * QD, 0.f);
    const double scale = 1.0 / std::sqrt((double) HD);
    for (int ti = 0; ti < run_len; ++ti) {
        const int t = run_start + ti;
        const int p = p0 + ti;
        const int j0 = full ? 0 : std::max(0, p - WIN + 1);
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / NKV);
            std::vector<double> scores(p - j0 + 1);
            double mx = -INFINITY;
            for (int j = j0; j <= p; ++j) {
                const int slot = full ? j : j % slots;
                const size_t kbase = ((size_t) seq_id * slots + slot) * KD + kvh * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d)
                    dot += (double) q[(size_t) t * QD + h * HD + d] * (double) from_bf16(kc[kbase + d]);
                scores[j - j0] = dot * scale;
                if (scores[j - j0] > mx) mx = scores[j - j0];
            }
            double sum_e = 0.0;
            for (double & s : scores) {
                s = std::exp(s - mx);
                sum_e += s;
            }
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int j = j0; j <= p; ++j) {
                    const int slot = full ? j : j % slots;
                    const size_t vbase = ((size_t) seq_id * slots + slot) * KD + kvh * HD;
                    acc += (scores[j - j0] / sum_e) * (double) from_bf16(vc[vbase + d]);
                }
                const double g = (double) qkvg[(size_t) t * QKVG + QD + 2 * KD + h * HD + d];
                out[(size_t) ti * QD + h * HD + d] = from_bf16(to_bf16((float) (acc / (1.0 + std::exp(-g)))));
            }
        }
    }
    return out;
}

struct Case {
    const char * name;
    bool full;
    int ctx_start;
    int run_len;
    int run_start;
    int seq_id;
    int slots;
    bool check_cpu;
};

struct Metrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t nan_inf = 0;
    size_t det_diff = 0;
    double cpu_rel_l2 = -1.0;
};

int bad = 0;

Metrics run_case(const Case & cs, std::mt19937 & rng, int n_seq, int max_slots,
                 float * d_q, float * d_qkvg, int * d_pos, int * d_seq,
                 bf16 * d_kc, bf16 * d_vc, float * d_pacc, float * d_pml,
                 bf16 * d_out_ref, bf16 * d_out_fa2, bf16 * d_out_fa2_2) {
    const int n_total = cs.run_start + cs.run_len + 7; // include leading & trailing sentinel tokens!
    const int slots = cs.slots;
    if (slots > max_slots || cs.seq_id >= n_seq) throw std::runtime_error("case exceeds test buffer");

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h_q((size_t) n_total * QD);
    std::vector<float> h_qkvg((size_t) n_total * QKVG);
    for (float & v : h_q) v = nd(rng) * 0.8f;
    for (float & v : h_qkvg) v = nd(rng) * 1.2f;

    std::vector<int> h_pos(n_total, 0), h_seq(n_total, 0);
    for (int i = 0; i < cs.run_len; ++i) {
        h_pos[cs.run_start + i] = cs.ctx_start + i;
        h_seq[cs.run_start + i] = cs.seq_id;
    }

    // Fill KV cache slots for seq_id with deterministic random BF16 values (including wrap-around slots!).
    const size_t kv_elems = (size_t) n_seq * slots * KD;
    std::vector<uint16_t> h_kc(kv_elems, 0), h_vc(kv_elems, 0);
    // Only fill seq_id's slice to stay fast, plus poison neighboring seqs with large values to catch seq indexing bugs!
    for (int s = 0; s < n_seq; ++s) {
        const size_t base = (size_t) s * slots * KD;
        if (s == cs.seq_id) {
            for (size_t i = 0; i < (size_t) slots * KD; ++i) {
                h_kc[base + i] = to_bf16(nd(rng) * 0.8f);
                h_vc[base + i] = to_bf16(nd(rng) * 0.8f);
            }
        } else {
            const uint16_t poison = to_bf16(77.0f);
            for (size_t i = 0; i < (size_t) slots * KD; ++i) h_kc[base + i] = poison, h_vc[base + i] = poison;
        }
    }

    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "copy q");
    ck(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 4, cudaMemcpyHostToDevice), "copy qkvg");
    ck(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice), "copy pos");
    ck(cudaMemcpy(d_seq, h_seq.data(), h_seq.size() * 4, cudaMemcpyHostToDevice), "copy seq");
    ck(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice), "copy kc");
    ck(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice), "copy vc");

    // Fill outputs with sentinel pattern 0x7E00 (NaN) to ensure every element in [run_start, run_start+run_len) is written
    // and sentinel regions outside the run are NEVER overwritten!
    std::vector<uint16_t> sentinel((size_t) n_total * QD, 0x3F80); // 1.0f sentinel
    ck(cudaMemcpy(d_out_ref, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice), "init ref");
    ck(cudaMemcpy(d_out_fa2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice), "init fa2");
    ck(cudaMemcpy(d_out_fa2_2, sentinel.data(), sentinel.size() * 2, cudaMemcpyHostToDevice), "init fa2_2");

    // 1. Production scalar reference on the exact run slice
    glimmer_attn_scalar(d_q + (size_t) cs.run_start * QD,
                        d_qkvg + (size_t) cs.run_start * QKVG,
                        d_pos + cs.run_start,
                        d_seq + cs.run_start,
                        d_kc, d_vc,
                        cs.run_len, cs.full, slots, 4,
                        d_pacc, d_pml,
                        d_out_ref + (size_t) cs.run_start * QD, 0);

    // 2. Production FA2 prefill kernel (twice, for bitwise determinism check!)
    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc,
                             cs.run_start, cs.run_len, cs.full, slots, d_out_fa2, 0);
    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc,
                             cs.run_start, cs.run_len, cs.full, slots, d_out_fa2_2, 0);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<uint16_t> out_ref((size_t) n_total * QD), out_fa2((size_t) n_total * QD), out_fa2_2((size_t) n_total * QD);
    ck(cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * 2, cudaMemcpyDeviceToHost), "copy out_ref");
    ck(cudaMemcpy(out_fa2.data(), d_out_fa2, out_fa2.size() * 2, cudaMemcpyDeviceToHost), "copy out_fa2");
    ck(cudaMemcpy(out_fa2_2.data(), d_out_fa2_2, out_fa2_2.size() * 2, cudaMemcpyDeviceToHost), "copy out_fa2_2");

    // Verify sentinel bounds untouched
    size_t oob_writes = 0;
    for (int t = 0; t < n_total; ++t) {
        if (t >= cs.run_start && t < cs.run_start + cs.run_len) continue;
        for (int i = 0; i < QD; ++i)
            oob_writes += (out_fa2[(size_t) t * QD + i] != 0x3F80);
    }
    if (oob_writes > 0) {
        fprintf(stderr, "  FAIL [%s]: out-of-bounds writes = %zu\n", cs.name, oob_writes);
        bad++;
    }

    Metrics m;
    double e2 = 0.0, r2 = 0.0;
    const size_t off = (size_t) cs.run_start * QD;
    const size_t cnt = (size_t) cs.run_len * QD;
    for (size_t i = 0; i < cnt; ++i) {
        const uint16_t u1 = out_fa2[off + i], u2 = out_fa2_2[off + i], ur = out_ref[off + i];
        if (u1 != u2) m.det_diff++;
        const float f1 = from_bf16(u1), fr = from_bf16(ur);
        if (!std::isfinite(f1)) {
            m.nan_inf++;
            continue;
        }
        const double d = (double) f1 - (double) fr;
        e2 += d * d;
        r2 += (double) fr * (double) fr;
        if (std::fabs(d) > m.max_abs) m.max_abs = std::fabs(d);
    }
    m.rel_l2 = r2 > 0.0 ? std::sqrt(e2 / r2) : std::sqrt(e2);

    if (cs.check_cpu) {
        const auto cpu = cpu_attn_ref(h_q, h_qkvg, h_kc, h_vc, cs.run_start, cs.run_len, cs.seq_id, cs.ctx_start, cs.full, slots);
        double ce2 = 0.0, cr2 = 0.0;
        for (size_t i = 0; i < cnt; ++i) {
            const double d = (double) from_bf16(out_fa2[off + i]) - (double) cpu[i];
            ce2 += d * d;
            cr2 += (double) cpu[i] * (double) cpu[i];
        }
        m.cpu_rel_l2 = cr2 > 0.0 ? std::sqrt(ce2 / cr2) : std::sqrt(ce2);
    }
    return m;
}

double bench_median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double bench_q(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[(size_t) (p * (v.size() - 1))];
}

}  // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (strcmp(argv[i], "--bench") == 0) do_bench = true;

    try {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0), "props");
        printf("=== Glimmer Attention Check (%s, sm_%d%d, %d SMs) ===\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        const int n_seq = 64;
        const int max_slots = 4096;
        const int max_n = 600;
        float * d_q, * d_qkvg, * d_pacc, * d_pml;
        int * d_pos, * d_seq;
        bf16 * d_kc, * d_vc, * d_out_ref, * d_out_fa2, * d_out_fa2_2;
        ck(cudaMalloc(&d_q, (size_t) max_n * QD * 4), "malloc q");
        ck(cudaMalloc(&d_qkvg, (size_t) max_n * QKVG * 4), "malloc qkvg");
        ck(cudaMalloc(&d_pos, (size_t) max_n * 4), "malloc pos");
        ck(cudaMalloc(&d_seq, (size_t) max_n * 4), "malloc seq");
        ck(cudaMalloc(&d_kc, (size_t) n_seq * max_slots * KD * 2), "malloc kc");
        ck(cudaMalloc(&d_vc, (size_t) n_seq * max_slots * KD * 2), "malloc vc");
        ck(cudaMalloc(&d_pacc, (size_t) 2048 * NH * HD * 4), "malloc pacc");
        ck(cudaMalloc(&d_pml, (size_t) 2048 * NH * 2 * 4), "malloc pml");
        ck(cudaMalloc(&d_out_ref, (size_t) max_n * QD * 2), "malloc out_ref");
        ck(cudaMalloc(&d_out_fa2, (size_t) max_n * QD * 2), "malloc out_fa2");
        ck(cudaMalloc(&d_out_fa2_2, (size_t) max_n * QD * 2), "malloc out_fa2_2");

        // Strictly separate Full-Attention (13 layers) and SWA-1024 (39 layers) boundary suites!
        const std::vector<Case> cases = {
            // --- Full-Attention (causal mask only, slot = j) ---
            {"FULL ctx=0    n=1   (single tok)",       true,  0,    1,   0,  0, 4096, true},
            {"FULL ctx=0    n=16  (1 warp row)",       true,  0,   16,   0,  0, 4096, true},
            {"FULL ctx=0    n=17  (non-16 tail)",      true,  0,   17,   0,  0, 4096, true},
            {"FULL ctx=0    n=63  (BM-1)",             true,  0,   63,   0,  0, 4096, false},
            {"FULL ctx=0    n=64  (BM exact)",         true,  0,   64,   0,  0, 4096, false},
            {"FULL ctx=0    n=65  (BM+1)",             true,  0,   65,   0,  0, 4096, false},
            {"FULL ctx=0    n=129 (2*BM+1)",           true,  0,  129,   0,  0, 4096, false},
            {"FULL ctx=0    n=512 (full prefill)",     true,  0,  512,   0,  0, 4096, false},
            {"FULL ctx=63   n=17  (mid-tile causal)",  true,  63,  17,   0,  1, 4096, true},
            {"FULL ctx=64   n=65  (aligned+1 causal)", true,  64,  65,   0,  2, 4096, false},
            {"FULL ctx=2560 n=512 (multi-turn 3072)",  true,  2560, 512, 0,  0, 4096, false},
            {"FULL off=19   n=100 seq=3 ctx=120",      true,  120, 100, 19,  3, 4096, false},

            // --- SWA-1024 (causal + sliding window W=1024 + ring buffer slot = j % slots) ---
            {"SWA  ctx=0    n=1   (single tok)",       false, 0,    1,   0,  0, 1536, true},
            {"SWA  ctx=0    n=17  (under win)",        false, 0,   17,   0,  0, 1536, true},
            {"SWA  ctx=0    n=65  (under win BM+1)",   false, 0,   65,   0,  0, 1536, false},
            {"SWA  ctx=1023 n=2   (EXACT W boundary)", false, 1023, 2,   0,  0, 1536, true},
            {"SWA  ctx=1020 n=16  (cross W in warp)",  false, 1020, 16,  0,  1, 1536, true},
            {"SWA  ctx=990  n=128 (cross W in CTA)",   false, 990, 128,  0,  2, 1536, false},
            {"SWA  ctx=1024 n=64  (all clipped)",      false, 1024, 64,  0,  0, 1536, false},
            {"SWA  ctx=1500 n=128 (ring wrap @1536)",  false, 1500, 128, 0,  1, 1536, false},
            {"SWA  ctx=2560 n=512 (ring wrap @3072)",  false, 2560, 512, 0,  0, 1536, false},
            {"SWA  off=31   n=77  seq=3 ctx=1510",     false, 1510, 77, 31,  3, 1536, false},
        };

        std::mt19937 rng(42);
        // Tight acceptance criteria (BF16 MMA vs FP32-Q scalar, both outputting BF16 where 1 ULP ~ 3.9e-3):
        const double max_rel_l2_limit = 5.0e-3;
        printf("%-39s | %-9s | %-9s | %-6s | %-4s | %-9s | %s\n",
               "Case", "rel_L2", "max_abs", "NaNInf", "Det", "vs_CPU64", "Result");
        printf("--------------------------------------------------------------------------------------------------------\n");
        double worst_full = 0.0, worst_swa = 0.0;
        for (const Case & cs : cases) {
            const Metrics m = run_case(cs, rng, n_seq, max_slots, d_q, d_qkvg, d_pos, d_seq,
                                       d_kc, d_vc, d_pacc, d_pml, d_out_ref, d_out_fa2, d_out_fa2_2);
            const bool ok = (m.rel_l2 <= max_rel_l2_limit) && (m.nan_inf == 0) && (m.det_diff == 0) &&
                            (m.cpu_rel_l2 < 0.0 || m.cpu_rel_l2 <= max_rel_l2_limit);
            if (!ok) bad++;
            if (cs.full) worst_full = std::max(worst_full, m.rel_l2);
            else worst_swa = std::max(worst_swa, m.rel_l2);
            char cpubuf[16];
            if (m.cpu_rel_l2 >= 0.0) snprintf(cpubuf, sizeof cpubuf, "%.3e", m.cpu_rel_l2);
            else snprintf(cpubuf, sizeof cpubuf, "   -");
            printf("%-39s | %.3e | %.3e | %6zu | %4zu | %-9s | %s\n",
                   cs.name, m.rel_l2, m.max_abs, m.nan_inf, m.det_diff, cpubuf, ok ? "ok" : "FAIL");
        }
        printf("--------------------------------------------------------------------------------------------------------\n");
        printf("Summary: worst FULL rel_L2 = %.3e, worst SWA rel_L2 = %.3e (limit %.1e) -> %s\n",
               worst_full, worst_swa, max_rel_l2_limit, bad ? "FAIL" : "ALL PASS");

        // --- P1 Decode GQA 16:1 KV-Shared Attention Correctness & Boundary Suite (Full & SWA-1024 separated) ---
        printf("\n=== P1 Decode GQA 16:1 Correctness & Boundary Suite (Full-Attn vs SWA-1024) ===\n");
        struct DecCase {
            const char * name;
            bool full;
            int B;
            int ctx_base;
            int slots;
            int split_s;
            bool hetero;
        };
        const std::vector<DecCase> dec_cases = {
            // Full-Attention decode boundaries
            {"DEC FULL B=1  ctx=0    S=16 (single)",    true,  1,    0,    4096, 16, false},
            {"DEC FULL B=1  ctx=1    S=16 (2 keys)",    true,  1,    1,    4096, 16, false},
            {"DEC FULL B=1  ctx=31   S=4  (BK exact)",  true,  1,    31,   4096,  4, false},
            {"DEC FULL B=1  ctx=32   S=4  (BK+1)",      true,  1,    32,   4096,  4, false},
            {"DEC FULL B=16 ctx=100  S=8",              true,  16,   100,  4096,  8, false},
            {"DEC FULL B=32 ctx=3000 S=4  (long ctx)",  true,  32,   3000, 4096,  4, false},
            {"DEC FULL B=64 ctx=1024 S=4",              true,  64,   1024, 4096,  4, false},
            {"DEC FULL B=16 hetero   S=8  (0..3000)",   true,  16,   0,    4096,  8, true},
            // SWA-1024 decode boundaries (window edge 1023->1024 & ring wrap 1535->1536->1537!)
            {"DEC SWA  B=1  ctx=0    S=16 (single)",    false, 1,    0,    1536, 16, false},
            {"DEC SWA  B=1  ctx=1023 S=8  (exact W)",   false, 1,    1023, 1536,  8, false},
            {"DEC SWA  B=1  ctx=1024 S=8  (W+1 clip)",  false, 1,    1024, 1536,  8, false},
            {"DEC SWA  B=4  ctx=1535 S=8  (ring wrap)", false, 4,    1535, 1536,  8, false},
            {"DEC SWA  B=16 ctx=100  S=8",              false, 16,   100,  1536,  8, false},
            {"DEC SWA  B=32 ctx=3000 S=4  (long wrap)", false, 32,   3000, 1536,  4, false},
            {"DEC SWA  B=64 ctx=2048 S=4",              false, 64,   2048, 1536,  4, false},
            {"DEC SWA  B=16 hetero   S=8  (0..3000)",   false, 16,   0,    1536,  8, true},
        };
        const int hetero_pos[16] = {0, 1, 15, 31, 32, 63, 64, 100, 1022, 1023, 1024, 1025, 1535, 1536, 1537, 2999};
        // Populate random KV cache across all 64 seqs once (fast!)
        {
            std::normal_distribution<float> nd(0.f, 0.8f);
            std::vector<uint16_t> hkc((size_t) 64 * 4096 * KD), hvc((size_t) 64 * 4096 * KD);
            for (size_t i = 0; i < hkc.size(); ++i) hkc[i] = to_bf16(nd(rng)), hvc[i] = to_bf16(nd(rng));
            ck(cudaMemcpy(d_kc, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice), "dec kc");
            ck(cudaMemcpy(d_vc, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice), "dec vc");
        }
        printf("%-39s | %-9s | %-9s | %-6s | %-4s | %s\n", "Decode Case", "rel_L2", "max_abs", "NaNInf", "Det", "Result");
        printf("-------------------------------------------------------------------------------------------\n");
        const double dec_rel_l2_limit = 5.0e-3; // BF16 Tensor Core MMA vs FP32-Q scalar (same bar as P0 FA2!)
        double worst_dec_full = 0.0, worst_dec_swa = 0.0;
        for (const DecCase & dc : dec_cases) {
            std::normal_distribution<float> nd(0.f, 0.8f);
            std::vector<float> hq((size_t) dc.B * QD), hqkvg((size_t) dc.B * QKVG);
            for (float & v : hq) v = nd(rng);
            for (float & v : hqkvg) v = nd(rng);
            std::vector<int> hpos(dc.B), hseq(dc.B);
            for (int b = 0; b < dc.B; ++b) {
                hseq[b] = (b * 3 + 1) % 64;
                hpos[b] = dc.hetero ? hetero_pos[b % 16] : (dc.ctx_base + (dc.B > 1 ? (b % 3) : 0));
            }
            ck(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "dec q");
            ck(cudaMemcpy(d_qkvg, hqkvg.data(), hqkvg.size() * 4, cudaMemcpyHostToDevice), "dec qkvg");
            ck(cudaMemcpy(d_pos, hpos.data(), dc.B * 4, cudaMemcpyHostToDevice), "dec pos");
            ck(cudaMemcpy(d_seq, hseq.data(), dc.B * 4, cudaMemcpyHostToDevice), "dec seq");

            glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, dc.B, dc.full, dc.slots, 4, d_pacc, d_pml, d_out_ref, 0);
            glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, dc.B, dc.full, dc.slots, dc.split_s, d_pacc, d_pml, d_out_fa2, 0);
            glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, dc.B, dc.full, dc.slots, dc.split_s, d_pacc, d_pml, d_out_fa2_2, 0);
            ck(cudaDeviceSynchronize(), "dec sync");

            std::vector<uint16_t> oref((size_t) dc.B * QD), og1((size_t) dc.B * QD), og2((size_t) dc.B * QD);
            ck(cudaMemcpy(oref.data(), d_out_ref, oref.size() * 2, cudaMemcpyDeviceToHost), "dec oref");
            ck(cudaMemcpy(og1.data(), d_out_fa2, og1.size() * 2, cudaMemcpyDeviceToHost), "dec og1");
            ck(cudaMemcpy(og2.data(), d_out_fa2_2, og2.size() * 2, cudaMemcpyDeviceToHost), "dec og2");

            double e2 = 0.0, r2 = 0.0, max_a = 0.0;
            size_t nans = 0, det = 0;
            for (size_t i = 0; i < oref.size(); ++i) {
                if (og1[i] != og2[i]) det++;
                float f1 = from_bf16(og1[i]), fr = from_bf16(oref[i]);
                if (!std::isfinite(f1)) { nans++; continue; }
                double d = (double) f1 - (double) fr;
                e2 += d * d; r2 += (double) fr * (double) fr;
                if (std::fabs(d) > max_a) max_a = std::fabs(d);
            }
            double l2 = r2 > 0.0 ? std::sqrt(e2 / r2) : std::sqrt(e2);
            bool ok = (l2 <= dec_rel_l2_limit) && (nans == 0) && (det == 0);
            if (!ok) bad++;
            if (dc.full) worst_dec_full = std::max(worst_dec_full, l2);
            else worst_dec_swa = std::max(worst_dec_swa, l2);
            printf("%-39s | %.3e | %.3e | %6zu | %4zu | %s\n", dc.name, l2, max_a, nans, det, ok ? "ok" : "FAIL");
        }
        printf("-------------------------------------------------------------------------------------------\n");
        printf("Decode Summary: worst FULL rel_L2 = %.3e, worst SWA rel_L2 = %.3e (limit %.1e) -> %s\n",
               worst_dec_full, worst_dec_swa, dec_rel_l2_limit, bad ? "FAIL" : "ALL PASS");

        // --- P2 SwiGLU Vectorized Bitwise Identity Check ---
        printf("\n=== P2 SwiGLU Vectorized Bitwise Identity Check ===\n");
        {
            constexpr int FF = C::ffn;
            const int max_sw_n = 512;
            float * d_gu = nullptr;
            bf16 * d_a1 = nullptr, * d_a2 = nullptr;
            ck(cudaMalloc(&d_gu, (size_t) max_sw_n * 2 * FF * 4), "sw gu");
            ck(cudaMalloc(&d_a1, (size_t) max_sw_n * FF * 2), "sw a1");
            ck(cudaMalloc(&d_a2, (size_t) max_sw_n * FF * 2), "sw a2");
            std::normal_distribution<float> nd(0.f, 4.f);
            std::vector<float> h_gu((size_t) max_sw_n * 2 * FF);
            for (size_t i = 0; i < h_gu.size(); ++i) h_gu[i] = nd(rng);
            // Edge values: +/-50, +/-0, small values
            h_gu[0] = 50.f; h_gu[1] = -50.f; h_gu[2] = 0.f; h_gu[3] = -0.f;
            ck(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4, cudaMemcpyHostToDevice), "sw copy");
            size_t total_diff = 0;
            for (int sn : {1, 17, 64, 129, 512}) {
                glimmer_swiglu_scalar(d_gu, d_a1, sn, 0);
                glimmer_swiglu_vec(d_gu, d_a2, sn, 0);
                ck(cudaDeviceSynchronize(), "sw sync");
                std::vector<uint16_t> b1((size_t) sn * FF), b2((size_t) sn * FF);
                ck(cudaMemcpy(b1.data(), d_a1, b1.size() * 2, cudaMemcpyDeviceToHost), "sw b1");
                ck(cudaMemcpy(b2.data(), d_a2, b2.size() * 2, cudaMemcpyDeviceToHost), "sw b2");
                size_t d = 0;
                for (size_t i = 0; i < b1.size(); ++i) d += (b1[i] != b2[i]);
                total_diff += d;
                printf("  SwiGLU n=%3d | bitwise mismatches = %zu | %s\n", sn, d, d == 0 ? "ok" : "FAIL");
            }
            if (total_diff > 0) bad++;
            if (do_bench && total_diff == 0) {
                cudaEvent_t a, b; ck(cudaEventCreate(&a), "ev"); ck(cudaEventCreate(&b), "ev");
                for (int sn : {64, 512}) {
                    for (int w = 0; w < 3; ++w) { glimmer_swiglu_scalar(d_gu, d_a1, sn, 0); glimmer_swiglu_vec(d_gu, d_a2, sn, 0); }
                    ck(cudaDeviceSynchronize(), "sw w");
                    std::vector<double> t_sc, t_vc;
                    for (int r = 0; r < 11; ++r) {
                        float ms;
                        cudaEventRecord(a); glimmer_swiglu_scalar(d_gu, d_a1, sn, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); t_sc.push_back(ms * 52.0);
                        cudaEventRecord(a); glimmer_swiglu_vec(d_gu, d_a2, sn, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); t_vc.push_back(ms * 52.0);
                    }
                    printf("  SwiGLU 52L n=%3d (warm): Scalar %5.2f -> Vec %5.2f [%5.2f-%5.2f] ms (%4.2fx)\n",
                           sn, bench_median(t_sc), bench_median(t_vc), bench_q(t_vc, 0.25), bench_q(t_vc, 0.75), bench_median(t_sc) / bench_median(t_vc));
                }
                cudaEventDestroy(a); cudaEventDestroy(b);
            }
            cudaFree(d_gu); cudaFree(d_a1); cudaFree(d_a2);
        }

        // --- Mechanical P0/P1 Gate Predicate Consistency Test (104 measured boundary points) ---
        // Locks empirically measured (n, pos) and (B, ctx) crossover & off-grid corner points against
        // glimmer_use_prefill_fa2 / glimmer_use_decode_gqa so future edits cannot silently reintroduce losses.
        // Note: regression check over these 104 measured points; does not guarantee optimal dispatch on unmeasured points.
        printf("\n=== P0/P1 Gate Predicate Consistency Check ===\n");
        {
            struct P0Pt { int n; int pos; bool expect_fa2; };
            const P0Pt p0_pts[] = {
                {1, 0, false}, {15, 384, false}, {15, 2560, false},
                {16, 0, false}, {16, 64, false}, {16, 96, false}, {16, 127, false}, {16, 128, false},
                {16, 192, false}, {16, 256, false}, {16, 320, false}, {16, 384, false}, {16, 447, false},
                {16, 448, true}, {16, 512, true}, {16, 2560, true},
                {17, 384, false}, {17, 448, true},
                {24, 0, false}, {24, 64, false}, {24, 128, false}, {24, 256, false}, {24, 384, false}, {24, 448, true}, {24, 512, true},
                {31, 128, false}, {31, 384, false}, {31, 448, true},
                {32, 0, false}, {32, 64, false}, {32, 96, false}, {32, 128, false}, {32, 191, false},
                {32, 192, true}, {32, 256, true}, {32, 384, true}, {32, 512, true},
                {33, 128, false}, {33, 192, true},
                {48, 0, false}, {48, 64, false}, {48, 128, false}, {48, 192, true}, {48, 256, true}, {48, 512, true},
                {63, 128, false}, {63, 192, true},
                {64, 0, false}, {64, 16, false}, {64, 32, false}, {64, 47, false}, {64, 48, true}, {64, 64, true}, {64, 128, true}, {64, 512, true},
                {80, 0, false}, {96, 0, true}, {128, 0, true}, {512, 2560, true},
            };
            int p0_fail = 0;
            for (const auto & pt : p0_pts) {
                const bool got = glimmer_use_prefill_fa2(pt.n, pt.pos);
                if (got != pt.expect_fa2) {
                    fprintf(stderr, "  GATE FAIL P0(n=%d, pos=%d): got=%d expect=%d\n", pt.n, pt.pos, got, pt.expect_fa2);
                    p0_fail++;
                }
            }
            struct P1Pt { int B; int ctx; bool expect_gqa; };
            const P1Pt p1_pts[] = {
                {1, 32, false}, {1, 64, false}, {1, 100, false}, {1, 256, false}, {1, 512, false}, {1, 640, false}, {1, 768, false}, {1, 1023, false}, {1, 1024, true}, {1, 3000, true},
                {2, 32, false}, {2, 100, false}, {2, 256, false}, {2, 512, false}, {2, 768, false}, {2, 1024, true}, {2, 3000, true},
                {3, 128, false}, {3, 256, false}, {3, 384, false}, {3, 512, false}, {3, 1024, true},
                {4, 32, false}, {4, 100, false}, {4, 256, false}, {4, 383, false}, {4, 384, true}, {4, 512, true}, {4, 1024, true}, {4, 3000, true},
                {6, 256, false}, {6, 384, true},
                {8, 32, false}, {8, 100, false}, {8, 256, false}, {8, 384, true}, {8, 512, true}, {8, 1024, true}, {8, 3000, true},
                {12, 256, false}, {12, 384, true},
                {15, 256, false}, {15, 384, true},
                {16, 0, false}, {16, 32, false}, {16, 64, false}, {16, 99, false}, {16, 100, true}, {16, 384, true}, {16, 3000, true},
                {32, 100, true}, {64, 3000, true},
            };
            int p1_fail = 0;
            for (const auto & pt : p1_pts) {
                const bool got = glimmer_use_decode_gqa(pt.B, pt.ctx);
                if (got != pt.expect_gqa) {
                    fprintf(stderr, "  GATE FAIL P1(B=%d, ctx=%d): got=%d expect=%d\n", pt.B, pt.ctx, got, pt.expect_gqa);
                    p1_fail++;
                }
            }
            if (p0_fail || p1_fail) bad += p0_fail + p1_fail;
            printf("  P0 gate points: %zu checked (%d fail) | P1 gate points: %zu checked (%d fail) -> %s\n",
                   sizeof(p0_pts) / sizeof(p0_pts[0]), p0_fail,
                   sizeof(p1_pts) / sizeof(p1_pts[0]), p1_fail,
                   (p0_fail + p1_fail) == 0 ? "ok" : "FAIL");
        }

        if (do_bench && bad == 0) {
            printf("\n=== 11-rep Interleaved Benchmark (per-layer & 52-layer = 13*FULL + 39*SWA) ===\n");
            const int S_def = (prop.multiProcessorCount <= 64) ? 2 : 4;
            cudaEvent_t a, b;
            ck(cudaEventCreate(&a), "ev");
            ck(cudaEventCreate(&b), "ev");
            struct BenchCfg { const char * name; int ctx; int n; };
            const BenchCfg bcfgs[] = {
                {"prefill_n512_c0    (ctx 0->512)",      0,    512},
                {"prefill_n512_c2560 (ctx 2560->3072)",  2560, 512},
                {"prefill_n256_c2560 (ctx 2560->2816)",  2560, 256},
                {"prefill_n128_c2560 (ctx 2560->2688)",  2560, 128},
                {"prefill_n64_c2560  (ctx 2560->2624)",  2560,  64},
            };
            for (const auto & bc : bcfgs) {
                std::vector<int> h_pos(bc.n), h_seq(bc.n, 0);
                for (int i = 0; i < bc.n; ++i) h_pos[i] = bc.ctx + i;
                ck(cudaMemcpy(d_pos, h_pos.data(), bc.n * 4, cudaMemcpyHostToDevice), "pos");
                ck(cudaMemcpy(d_seq, h_seq.data(), bc.n * 4, cudaMemcpyHostToDevice), "seq");
                const int reps = 11;
                std::vector<double> sc_full, fa_full, sc_swa, fa_swa;
                // Warmup
                for (int w = 0; w < 3; ++w) {
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, bc.n, true, 4096, S_def, d_pacc, d_pml, d_out_ref, 0);
                    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, 0, bc.n, true, 4096, d_out_fa2, 0);
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, bc.n, false, 1536, S_def, d_pacc, d_pml, d_out_ref, 0);
                    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, 0, bc.n, false, 1536, d_out_fa2, 0);
                }
                ck(cudaDeviceSynchronize(), "warmup");
                for (int r = 0; r < reps; ++r) {
                    float ms;
                    cudaEventRecord(a);
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, bc.n, true, 4096, S_def, d_pacc, d_pml, d_out_ref, 0);
                    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
                    sc_full.push_back(ms);

                    cudaEventRecord(a);
                    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, 0, bc.n, true, 4096, d_out_fa2, 0);
                    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
                    fa_full.push_back(ms);

                    cudaEventRecord(a);
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, bc.n, false, 1536, S_def, d_pacc, d_pml, d_out_ref, 0);
                    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
                    sc_swa.push_back(ms);

                    cudaEventRecord(a);
                    glimmer_attn_prefill_fa2(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, 0, bc.n, false, 1536, d_out_fa2, 0);
                    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
                    fa_swa.push_back(ms);
                }
                const double sf = bench_median(sc_full), ff = bench_median(fa_full);
                const double ss = bench_median(sc_swa),  fs = bench_median(fa_swa);
                const double sc52 = 13.0 * sf + 39.0 * ss;
                const double fa52 = 13.0 * ff + 39.0 * fs;
                const double fa52_p25 = 13.0 * bench_q(fa_full, 0.25) + 39.0 * bench_q(fa_swa, 0.25);
                const double fa52_p75 = 13.0 * bench_q(fa_full, 0.75) + 39.0 * bench_q(fa_swa, 0.75);
                printf("%-36s | FULL: %6.2f -> %5.2f ms (%5.1fx) | SWA: %6.2f -> %5.2f ms (%5.1fx) | 52L: %6.1f -> %5.2f [%5.2f-%5.2f] ms (%5.1fx)\n",
                       bc.name, sf, ff, sf / ff, ss, fs, ss / fs, sc52, fa52, fa52_p25, fa52_p75, sc52 / fa52);
            }

            printf("\n=== P1 Decode GQA 16:1 11-rep Interleaved Benchmark (52-layer = 13*FULL + 39*SWA) ===\n");
            struct DecBench { const char * name; int B; int ctx; };
            const DecBench dbcfgs[] = {
                {"decode_B1_c3000  (B=1,  ctx=3000)", 1,  3000},
                {"decode_B16_c100  (B=16, ctx=100)",  16, 100},
                {"decode_B16_c3000 (B=16, ctx=3000)", 16, 3000},
                {"decode_B32_c100  (B=32, ctx=100)",  32, 100},
                {"decode_B32_c3000 (B=32, ctx=3000)", 32, 3000},
                {"decode_B64_c3000 (B=64, ctx=3000)", 64, 3000},
            };
            const bool is_small_gpu = prop.multiProcessorCount <= 64;
            for (const auto & db : dbcfgs) {
                std::vector<int> hpos(db.B, db.ctx), hseq(db.B);
                for (int b = 0; b < db.B; ++b) hseq[b] = b;
                ck(cudaMemcpy(d_pos, hpos.data(), db.B * 4, cudaMemcpyHostToDevice), "db pos");
                ck(cudaMemcpy(d_seq, hseq.data(), db.B * 4, cudaMemcpyHostToDevice), "db seq");
                const int S_sc = is_small_gpu ? (db.B >= 16 ? 2 : db.B >= 4 ? 4 : 8) : (db.B >= 16 ? 4 : db.B >= 4 ? 8 : 16);
                const int S_gq = is_small_gpu ? (db.B >= 32 ? 2 : db.B >= 16 ? 4 : db.B >= 4 ? 8 : 16)
                                              : (db.B >= 32 ? 4 : db.B >= 16 ? 8 : db.B >= 4 ? 16 : 32);
                const int reps = 11;
                std::vector<double> sf, gf, ss, gs;
                for (int w = 0; w < 3; ++w) {
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, true, 4096, S_sc, d_pacc, d_pml, d_out_ref, 0);
                    glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, true, 4096, S_gq, d_pacc, d_pml, d_out_fa2, 0);
                    glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, false, 1536, S_sc, d_pacc, d_pml, d_out_ref, 0);
                    glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, false, 1536, S_gq, d_pacc, d_pml, d_out_fa2, 0);
                }
                ck(cudaDeviceSynchronize(), "dec warmup");
                for (int r = 0; r < reps; ++r) {
                    float ms;
                    cudaEventRecord(a); glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, true, 4096, S_sc, d_pacc, d_pml, d_out_ref, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); sf.push_back(ms);
                    cudaEventRecord(a); glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, true, 4096, S_gq, d_pacc, d_pml, d_out_fa2, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); gf.push_back(ms);
                    cudaEventRecord(a); glimmer_attn_scalar(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, false, 1536, S_sc, d_pacc, d_pml, d_out_ref, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); ss.push_back(ms);
                    cudaEventRecord(a); glimmer_attn_decode_gqa(d_q, d_qkvg, d_pos, d_seq, d_kc, d_vc, db.B, false, 1536, S_gq, d_pacc, d_pml, d_out_fa2, 0); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b); gs.push_back(ms);
                }
                const double sfm = bench_median(sf), gfm = bench_median(gf);
                const double ssm = bench_median(ss), gsm = bench_median(gs);
                const double sc52 = 13.0 * sfm + 39.0 * ssm;
                const double gq52 = 13.0 * gfm + 39.0 * gsm;
                const double gq52_p25 = 13.0 * bench_q(gf, 0.25) + 39.0 * bench_q(gs, 0.25);
                const double gq52_p75 = 13.0 * bench_q(gf, 0.75) + 39.0 * bench_q(gs, 0.75);
                printf("%-36s | FULL: %5.2f -> %4.2f ms (%4.1fx) | SWA: %5.2f -> %4.2f ms (%4.1fx) | 52L: %5.2f -> %5.2f [%5.2f-%5.2f] ms (%4.1fx)\n",
                       db.name, sfm, gfm, sfm / gfm, ssm, gsm, ssm / gsm, sc52, gq52, gq52_p25, gq52_p75, sc52 / gq52);
            }
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }

        cudaFree(d_q); cudaFree(d_qkvg); cudaFree(d_pos); cudaFree(d_seq);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pacc); cudaFree(d_pml);
        cudaFree(d_out_ref); cudaFree(d_out_fa2); cudaFree(d_out_fa2_2);
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
