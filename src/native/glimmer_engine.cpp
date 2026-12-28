// Glimmer engine process: token ids in, token ids out, continuous batching over the native CUDA engine.
// No tokenizer, no chat template, no HTTP: scripts/glimmer_serve.py puts those in front (tokenizers + jinja2 only).
//
//   CUDA_VISIBLE_DEVICES=6 glimmer_engine <checkpoint dir> [--int4] [--seqs N] [--ctx N] [--group N]
//
// Protocol, one command per line on stdin, one event per line on stdout (all numbers decimal):
//   gen <id> <max_new> <temp> <top_p> <min_p> <seed> <n_stop> <stop ids...> <n_prompt> <prompt ids...>
//   cancel <id>
//   quit
//   -> ready <slots> <ctx>                      once, after the weights are loaded
//   -> tok <id> <token>                         per generated token
//   -> done <id> <reason> <prompt> <reused> <gen>   reason: stop | length | cancel | error:<text>
//
// A slot keeps the tokens it has processed. A new prompt that starts with them (or differs only in the last <= 4096 of
// them: positions are overwritten in place and the window ring is large enough) continues from there, so an agent that
// appends to its conversation only pays for the new part.
#include "housho/native/cuda/glimmer_gpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

using namespace housho::native;
using namespace housho::native::cuda;

namespace {

struct Request {
    long id = 0;
    int max_new = 0;
    float temp = 1.f, top_p = 1.f, min_p = 0.f;
    uint64_t seed = 0;
    std::vector<int> stop, prompt;
};

struct Slot {
    std::vector<int> tokens;       // processed positions, 0..tokens.size()-1
    bool active = false;
    Request req;
    int fed = 0;                   // prompt tokens already processed (starting at the reused prefix)
    int reused = 0, generated = 0;
    int pending = -1;              // sampled token still to be fed
    std::mt19937_64 rng;
    long last_use = 0;
};

std::mutex g_mu;
std::condition_variable g_cv;
std::deque<Request> g_queue;
std::vector<long> g_cancel;
bool g_quit = false;

void reader() {
    std::string line;
    char buf[1 << 20];
    while (fgets(buf, sizeof buf, stdin)) {
        std::string l(buf);
        // very long lines (prompts) come in several fgets pieces
        while (!l.empty() && l.back() != '\n' && fgets(buf, sizeof buf, stdin)) l += buf;
        std::istringstream in(l);
        std::string cmd;
        in >> cmd;
        std::lock_guard<std::mutex> lk(g_mu);
        if (cmd == "gen") {
            Request r;
            int ns = 0, np = 0;
            in >> r.id >> r.max_new >> r.temp >> r.top_p >> r.min_p >> r.seed >> ns;
            r.stop.resize(ns);
            for (int & s : r.stop) in >> s;
            in >> np;
            r.prompt.resize(np);
            for (int & t : r.prompt) in >> t;
            g_queue.push_back(std::move(r));
        } else if (cmd == "cancel") {
            long id;
            in >> id;
            g_cancel.push_back(id);
        } else if (cmd == "quit") {
            g_quit = true;
        }
        g_cv.notify_all();
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_quit = true;
    g_cv.notify_all();
}

// temperature, min_p, top_p over one logits row; temp <= 0 means the argmax
int sample(const float * z, int V, const Request & r, std::mt19937_64 & rng, int argmax) {
    if (r.temp <= 0.f) return argmax;
    float mx = -INFINITY;
    for (int i = 0; i < V; ++i) mx = std::max(mx, z[i]);
    const float inv = 1.f / r.temp;
    // candidates: probability above min_p * max (or 1e-6 * max), sorted for top_p
    const float floor_ratio = std::max(r.min_p, 1e-6f);
    std::vector<std::pair<float, int>> c;
    for (int i = 0; i < V; ++i) {
        const float p = std::exp((z[i] - mx) * inv);       // relative to the max, which has 1
        if (p >= floor_ratio) c.push_back({p, i});
    }
    std::sort(c.begin(), c.end(), [](auto & a, auto & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    double total = 0;
    for (auto & x : c) total += x.first;
    size_t keep = c.size();
    if (r.top_p < 1.f) {
        double acc = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            acc += c[i].first;
            if (acc >= r.top_p * total) { keep = i + 1; break; }
        }
    }
    double kt = 0;
    for (size_t i = 0; i < keep; ++i) kt += c[i].first;
    double u = std::uniform_real_distribution<double>(0.0, kt)(rng);
    for (size_t i = 0; i < keep; ++i) {
        u -= c[i].first;
        if (u <= 0) return c[i].second;
    }
    return c[keep - 1].second;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <checkpoint dir> [--int4] [--seqs N] [--ctx N] [--group N]\n", argv[0]);
        return 2;
    }
    try {
        GlimmerGpu::Options opt;
        opt.n_seq = 8;
        opt.ctx_max = 65536;
        opt.max_tokens = 512;
        opt.swa_slack = 4608;
        for (int i = 2; i < argc; ++i) {
            if (!strcmp(argv[i], "--int4")) opt.int4 = true;
            else if (!strcmp(argv[i], "--seqs") && i + 1 < argc) opt.n_seq = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) opt.ctx_max = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--group") && i + 1 < argc) opt.group = atoi(argv[++i]);
        }
        SafeTensors st(argv[1]);
        GlimmerGpu gpu(st, opt);
        std::vector<Slot> slots(opt.n_seq);
        std::unordered_map<long, int> by_id;
        long clock = 0;
        constexpr int ROLLBACK = 4096;
        printf("ready %d %d\n", opt.n_seq, opt.ctx_max);
        fflush(stdout);
        std::thread(reader).detach();

        auto finish = [&](int s, const std::string & why) {
            Slot & sl = slots[s];
            printf("done %ld %s %zu %d %d\n", sl.req.id, why.c_str(), sl.req.prompt.size(), sl.reused, sl.generated);
            fflush(stdout);
            by_id.erase(sl.req.id);
            sl.active = false;
        };

        for (;;) {
            // admit requests, handle cancels
            {
                std::unique_lock<std::mutex> lk(g_mu);
                bool any_active = false;
                for (auto & s : slots) any_active |= s.active;
                if (!any_active && g_queue.empty() && !g_quit) g_cv.wait(lk, [&] { return !g_queue.empty() || g_quit || !g_cancel.empty(); });
                if (g_quit && g_queue.empty()) {
                    bool busy = false;
                    for (auto & s : slots) busy |= s.active;
                    if (!busy) break;
                }
                for (long id : g_cancel) {
                    auto it = by_id.find(id);
                    if (it != by_id.end()) finish(it->second, "cancel");
                    else
                        for (auto q = g_queue.begin(); q != g_queue.end(); ++q)
                            if (q->id == id) { printf("done %ld cancel 0 0 0\n", id); fflush(stdout); g_queue.erase(q); break; }
                }
                g_cancel.clear();
                while (!g_queue.empty()) {
                    // a free slot: best reusable prefix first, else the least recently used
                    Request & r = g_queue.front();
                    int best = -1, best_common = -1;
                    for (int s = 0; s < opt.n_seq; ++s) {
                        if (slots[s].active) continue;
                        const auto & t = slots[s].tokens;
                        size_t c = 0;
                        while (c < t.size() && c < r.prompt.size() && t[c] == r.prompt[c]) ++c;
                        const bool ok = c == t.size() || (t.size() - c <= (size_t) ROLLBACK);
                        const int val = ok ? (int) c : 0;
                        if (best < 0 || val > best_common || (val == best_common && slots[s].last_use < slots[best].last_use)) best = s, best_common = val;
                    }
                    if (best < 0) break;
                    Slot & sl = slots[best];
                    if ((int) r.prompt.size() + r.max_new + 8 > opt.ctx_max || r.prompt.empty()) {
                        printf("done %ld error:prompt_too_long %zu 0 0\n", r.id, r.prompt.size());
                        fflush(stdout);
                        g_queue.pop_front();
                        continue;
                    }
                    int reuse = std::min<int>(best_common, (int) r.prompt.size() - 1);   // the last prompt token is always run for its logits
                    sl.tokens.resize(std::max(reuse, 0));
                    sl.req = std::move(r);
                    g_queue.pop_front();
                    sl.active = true;
                    sl.fed = sl.reused = std::max(reuse, 0);
                    sl.generated = 0;
                    sl.pending = -1;
                    sl.rng.seed(sl.req.seed ? sl.req.seed : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() + best);
                    sl.last_use = ++clock;
                    by_id[sl.req.id] = best;
                }
            }

            // build one step: every decoding slot contributes its pending token; the rest of the budget prefill
            std::vector<GlimmerItem> items;
            struct Want { int slot; };
            std::vector<Want> wants;
            int n_decode = 0;
            for (int s = 0; s < opt.n_seq; ++s)
                if (slots[s].active && slots[s].pending >= 0) ++n_decode;
            const int budget = n_decode > 0 ? std::max(64 - n_decode, 8) : opt.max_tokens;
            int used_prefill = 0;
            for (int s = 0; s < opt.n_seq; ++s) {
                Slot & sl = slots[s];
                if (!sl.active) continue;
                if (sl.pending >= 0) {
                    items.push_back({sl.pending, (int) sl.tokens.size(), s, true});
                    sl.tokens.push_back(sl.pending);
                    wants.push_back({s});
                    sl.pending = -1;
                } else if (sl.fed < (int) sl.req.prompt.size() && used_prefill < budget) {
                    const int total = (int) sl.req.prompt.size();
                    const int take = std::min(total - sl.fed, budget - used_prefill);
                    for (int k = 0; k < take; ++k) {
                        const bool last = sl.fed + k == total - 1;
                        items.push_back({sl.req.prompt[sl.fed + k], sl.fed + k, s, last});
                        if (last) wants.push_back({s});
                        sl.tokens.push_back(sl.req.prompt[sl.fed + k]);
                    }
                    sl.fed += take;
                    used_prefill += take;
                }
            }
            if (items.empty()) continue;

            try {
                gpu.step(items);
            } catch (const std::exception & e) {
                std::string m = e.what();
                std::replace(m.begin(), m.end(), ' ', '_');
                for (int s = 0; s < opt.n_seq; ++s)
                    if (slots[s].active) { slots[s].tokens.clear(); finish(s, "error:" + m); }
                continue;
            }
            const int V = (int) (gpu.logits().size() / std::max(1, gpu.n_wanted()));
            for (size_t w = 0; w < wants.size(); ++w) {
                Slot & sl = slots[wants[w].slot];
                const int tok = sample(gpu.logits().data() + w * V, V, sl.req, sl.rng, gpu.argmax()[w]);
                ++sl.generated;
                const bool stop = std::find(sl.req.stop.begin(), sl.req.stop.end(), tok) != sl.req.stop.end();
                if (stop) {
                    // the stop token is emitted so that the caller can see which one ended the turn
                    printf("tok %ld %d\n", sl.req.id, tok);
                    finish(wants[w].slot, "stop");
                } else {
                    printf("tok %ld %d\n", sl.req.id, tok);
                    if (sl.generated >= sl.req.max_new || (int) sl.tokens.size() + 2 >= opt.ctx_max) finish(wants[w].slot, "length");
                    else sl.pending = tok;
                }
            }
            fflush(stdout);
        }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
