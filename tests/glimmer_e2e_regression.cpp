// Multi-prompt 256-token autoregressive greedy regression test for Muse Glimmer 1.5 30B (INT4).
// Verifies scalar baseline (FA2=0, GQA=0) vs optimized path (FA2=1, GQA=1) across 3 distinct prompts:
//   Prompt 0: short prompt (128 tokens) -> 256 greedy tokens (tests short ctx & small-n gate)
//   Prompt 1: medium prompt (512 tokens) -> 256 greedy tokens (tests 1x512 FA2 prefill + GQA decode)
//   Prompt 2: long multi-turn prompt (1536 tokens = 3x512) -> 256 greedy tokens (crosses SWA-1024 + ring wrap 1536!)
//
// Usage:
//   CUDA_VISIBLE_DEVICES=7 ./glimmer_e2e_regression /mnt/raid6/models/Muse-Glimmer-1.5-30B [--gen 256]
#include "housho/native/cuda/glimmer_gpu.h"
#include "housho/native/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace housho::native;
using namespace housho::native::cuda;

namespace {

struct PromptSpec {
    const char * name;
    std::vector<int> tokens;
};

struct PromptRes {
    std::vector<float> prefill_logits;
    std::vector<int> gen_tokens;
    double prefill_ms = 0.0;
};

int topk_overlap(const std::vector<float> & a, const std::vector<float> & b, int k) {
    auto topk = [&](const std::vector<float> & v) {
        std::vector<int> idx(v.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int i, int j) { return v[i] > v[j]; });
        idx.resize(k);
        return idx;
    };
    auto ta = topk(a), tb = topk(b);
    int hit = 0;
    for (int x : ta)
        if (std::find(tb.begin(), tb.end(), x) != tb.end()) ++hit;
    return hit;
}

std::vector<PromptRes> run_suite(const char * dir, bool opt_on, const std::vector<PromptSpec> & prompts, int gen_len) {
    setenv("HOUSHO_GLIMMER_PREFILL_FA2", opt_on ? "1" : "0", 1);
    setenv("HOUSHO_GLIMMER_DECODE_GQA", opt_on ? "1" : "0", 1);
    setenv("HOUSHO_GLIMMER_P2_OPT", opt_on ? "1" : "0", 1);
    SafeTensors st(dir);
    GlimmerGpu::Options opt;
    opt.device = 0;
    opt.n_seq = (int) prompts.size();
    opt.ctx_max = 2048;
    opt.max_tokens = 512;
    opt.int4 = true;
    opt.group = 128;
    GlimmerGpu gpu(st, opt);

    std::vector<PromptRes> out(prompts.size());
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto & toks = prompts[pi].tokens;
        const int n = (int) toks.size();
        double pms = 0.0;
        for (int from = 0; from < n; from += opt.max_tokens) {
            const int to = std::min(n, from + opt.max_tokens);
            std::vector<GlimmerItem> items;
            items.reserve(to - from);
            for (int i = from; i < to; ++i) items.push_back({toks[i], i, (int) pi, i == n - 1});
            gpu.step(items);
            pms += gpu.last_step_ms();
        }
        out[pi].prefill_ms = pms;
        out[pi].prefill_logits = gpu.logits();
        int next_tok = gpu.argmax()[0];
        out[pi].gen_tokens.reserve(gen_len);
        for (int s = 0; s < gen_len; ++s) {
            out[pi].gen_tokens.push_back(next_tok);
            gpu.step({{next_tok, n + s, (int) pi, true}});
            next_tok = gpu.argmax()[0];
        }
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <checkpoint dir> [--gen N]\n", argv[0]);
        return 2;
    }
    int gen_len = 256;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen_len = atoi(argv[++i]);
    }
    try {
        // 3 distinct deterministic prompts covering different token distributions & context lengths
        std::vector<PromptSpec> prompts(3);
        prompts[0].name = "P0_short_128  (prose-range)";
        prompts[0].tokens.resize(128);
        for (int i = 0; i < 128; ++i) prompts[0].tokens[i] = 300 + ((i * 41 + 7) % 4000);

        prompts[1].name = "P1_med_512    (code-range)";
        prompts[1].tokens.resize(512);
        for (int i = 0; i < 512; ++i) prompts[1].tokens[i] = 2000 + ((i * 97 + 31) % 18000);

        prompts[2].name = "P2_long_1536  (SWA+ring)";
        prompts[2].tokens.resize(1536);
        for (int i = 0; i < 1536; ++i) prompts[2].tokens[i] = 150 + ((i * 73 + 19) % 12000);

        printf("=== Glimmer 30B Multi-Prompt %d-Token Greedy Regression (Baseline vs Optimized) ===\n", gen_len);
        const auto r0 = run_suite(argv[1], false, prompts, gen_len);
        const auto r1 = run_suite(argv[1], true, prompts, gen_len);

        int bad = 0;
        printf("%-28s | %-15s | %-8s | %-9s | %-4s | %-5s | %-11s | %s\n",
               "Prompt", "Prefill (ms)", "MaxDiff", "RelL2", "Top5", "Top10", "GreedyMatch", "Result");
        printf("------------------------------------------------------------------------------------------------------------\n");
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            const auto & a = r0[pi].prefill_logits, & b = r1[pi].prefill_logits;
            double max_d = 0, e2 = 0, ref2 = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = std::fabs((double) a[i] - (double) b[i]);
                if (d > max_d) max_d = d;
                e2 += d * d;
                ref2 += (double) a[i] * (double) a[i];
            }
            const double rel = std::sqrt(e2 / std::max(ref2, 1e-30));
            const int t5 = topk_overlap(a, b, 5), t10 = topk_overlap(a, b, 10);
            int matched = 0, first_div = -1;
            for (int s = 0; s < gen_len; ++s) {
                if (r0[pi].gen_tokens[s] == r1[pi].gen_tokens[s]) ++matched;
                else if (first_div < 0) first_div = s;
            }
            // Allow tight logit drift (rel L2 < 1e-2) and report exact greedy match + first divergence step
            const bool ok = (rel <= 1.0e-2) && (t5 >= 4) && (first_div < 0 || first_div >= 32);
            if (!ok) bad++;
            printf("%-28s | %6.1f -> %5.1f | %8.4f | %.3e | %d/5  | %2d/10 | %3d/%d (%3d) | %s\n",
                   prompts[pi].name, r0[pi].prefill_ms, r1[pi].prefill_ms, max_d, rel, t5, t10,
                   matched, gen_len, first_div, ok ? "ok" : "FAIL");
        }
        printf("------------------------------------------------------------------------------------------------------------\n");
        printf(bad ? "FAIL\n" : "ALL PASS\n");
        return bad ? 1 : 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
