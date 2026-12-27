// Trace replay: the SHAPE of saved real-agent sessions on the scheduler and the engine, without Docker, tools or an
// agent. The trace (scripts/extract_trace.py <job dir>) holds, per session, its start offset and per turn the prompt
// tokens, the generated tokens, the tool time before the next turn and the compactions. One thread per session does
// what the agent's thread did:
//   turn        generate(context, <prompt tokens>, max_tokens = <logged generated tokens>, greedy, end-of-sequence
//               ignored), so every generation has exactly the logged length; then sleep the logged tool time
//   compaction  release the context, create a new one, evaluate <reused + evaluated> tokens with max_tokens = 0 and
//               cache_prefix = the system prefix (the agent's rebuild: the prefix comes from the parked snapshot)
//               A trace whose compaction carries "stable" and "after" (extract_trace.py, 2026-12-28) is replayed as the
//               agent does it with stable_prefix: system prefix + S tokens of the session's stable stream (it only
//               grows at its end, so an earlier rebuild's stable part is a proper prefix of a later one) + the rest
//               up to the logged length after, cache_prefix = system prefix + S.
//   twins       a session with "twin": {"of": id, "turns": N} has the tokens of that session in its first N turns, in
//               every rebuild before turn N, and in the part of its stable stream that existed at the last such
//               rebuild (two trials of one task with equal seeds run identically until they diverge).
// Every rebuild and every session start is one EVENT line and one entry of "events" in the result: length before and
// after, declared stable part, prompt rows, rows taken from a snapshot (the longest matching parked prefix the
// scheduler found), which snapshot that was (by its length), and the rows a hit on the session's own previous stable
// part would have saved. Only the scheduler differs between two runs of one trace: the event sequence is the trace.
// The first turn of every session starts with the same system prefix (2,152 tokens in the measured jobs) and asks for
// a snapshot after it, as the agent does, so later sessions and all rebuilds reuse it.
//
// Token values are synthetic and deterministic: the tokens of a fixed text, read from an offset that depends only on
// (session, copy, turn). What a session evaluates therefore does not depend on timing or on the scheduling policy, and
// with greedy decoding neither does what it generates, PROVIDED the engine's arithmetic for one sequence does not
// depend on the other rows of a step. The hash printed at the end tests exactly that across policies.
//
//   trace_replay <model.gguf> <trace.json> [--replicate N] [--stagger S] [--tool-scale F] [--no-tool-wait]
//       [--start-scale F] [--max-turns N] [--max-sessions N] [--time-limit S] [--seqs N] [--ctx-per-seq N]
//       [--snapshots N] [--prefill-chunk N] [--prefill-policy 0|1] [--target-step-ms MS] [--tokens FILE]
//       [--agents N] [--max-active N] [--rotate-quantum-tokens N] [--rotate-max-wait S]
//       [--out result.json] [--label TEXT] [--recorded-clock F] [--no-twins]
// Environment as for housho-serve: HOUSHO_NATIVE_BATCH (set it to 1024 to match the measured jobs),
// HOUSHO_NATIVE_KV_GIB, HOUSHO_STATE_SEATS, HOUSHO_PREFILL_POLICY, HOUSHO_STEP_LOG, ...
#include "housho/engine.h"
#include "housho/scheduler.h"
#include "housho/telemetry.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace housho;
using json = nlohmann::json;

namespace {

struct Turn {
    int prompt = 0, gen = 0;
    double tool_s = 0, end_s = 0;
    bool compact = false;
    int c_eval = 0, c_reused = 0;
    int c_stable = -1, c_before = 0, c_after = 0;   // c_stable >= 0: rebuild with a declared stable part
    std::string c_reason;
};
struct Event {                                  // one rebuild or session start, as the scheduler answered it
    int session = 0, turn = 0, before = 0, after = 0, stable = -1, n_prompt = 0, cached = 0;
    double t = 0, dur = 0;
    std::string reason;
};
struct Session {
    std::string id;
    double start_s = 0;
    int copy = 0, index = 0;
    int twin = -1, twin_turns = 0, twin_stable = 0;   // index of the session whose leading turns it repeats
    std::string twin_id;
    std::vector<Turn> turns;
};
struct Outcome {
    double start = 0, end = 0;               // seconds since the replay started
    int turns_done = 0, compactions = 0;
    long gen = 0, prompt = 0, cached = 0, rebuild_eval = 0;
    uint64_t hash = 1469598103934665603ull;  // FNV-1a over the generated tokens, in order
    std::vector<uint64_t> turn_hash;         // the hash after each finished turn
    std::vector<float> ttft_s, tpot_ms, itl_ms, queue_s, rebuild_s;
    std::vector<Event> events;
    std::string error;
};

// Text the synthetic tokens come from: ordinary prose, shell and code, so that expert routing sees token statistics
// like an agent's context and not random ids. It is cycled; nothing in it comes from a recorded session.
const char * const kCorpus =
    "The runtime keeps one model on the device and gives every agent a context of its own. A context is a history of "
    "tokens, a place in the sequence memory and, while it generates, one job. When a tool finishes, its output is "
    "appended to the context and evaluated before the next token can be sampled.\n"
    "$ ls -la /app && wc -l src/*.c\n"
    "total 48\ndrwxr-xr-x 1 root root 4096 Oct 28 09:14 .\n-rw-r--r-- 1 root root 2172 Oct 28 09:14 Makefile\n"
    "-rw-r--r-- 1 root root 9120 Oct 28 09:14 main.c\n  312 src/heap.c\n  128 src/util.c\n  440 total\n"
    "static int heap_push(struct heap * h, int key) {\n    if (h->n == h->cap) {\n        size_t cap = h->cap ? h->cap * 2 : 16;\n"
    "        int * p = realloc(h->v, cap * sizeof *p);\n        if (!p) return -1;\n        h->v = p;\n        h->cap = cap;\n    }\n"
    "    size_t i = h->n++;\n    while (i > 0 && h->v[(i - 1) / 2] > key) {\n        h->v[i] = h->v[(i - 1) / 2];\n        i = (i - 1) / 2;\n    }\n"
    "    h->v[i] = key;\n    return 0;\n}\n"
    "The test fails on the third case: expected 17, got 23. The loop reads one element past the end when the count is "
    "odd, so the comparison uses a value that was never written. Fix the bound, rebuild, run the tests again.\n"
    "$ make -j4 test 2>&1 | tail -n 20\ncc -O2 -Wall -c src/heap.c -o build/heap.o\ncc -O2 -Wall -c src/util.c -o build/util.o\n"
    "running 12 tests\ntest push_pop ... ok\ntest grow ... ok\ntest odd_count ... FAILED\n"
    "def load(path):\n    with open(path) as f:\n        rows = [line.rstrip().split(',') for line in f if line.strip()]\n"
    "    return {r[0]: float(r[1]) for r in rows[1:]}\n\nfor name, value in sorted(load('results.csv').items()):\n"
    "    print(f'{name:20s} {value:8.3f}')\n"
    "{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/heap.c\", \"offset\": 120, \"limit\": 80}}\n"
    "Plan: 1. reproduce the failure with the smallest input. 2. read the function that builds the index. 3. change one "
    "thing, measure, keep it only if the result is better. 4. write down what was learned before the context is rebuilt.\n";

inline uint64_t fnv(uint64_t h, Token t) {
    for (int i = 0; i < 4; ++i) h = (h ^ (uint64_t) ((uint32_t) t >> (8 * i) & 0xff)) * 1099511628211ull;
    return h;
}

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

double pct(std::vector<float> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[(size_t) std::min<double>((double) v.size() - 1, p * (double) v.size())];
}

json dist(const std::vector<float> & v) {
    double sum = 0, mx = 0;
    for (float x : v) sum += x, mx = std::max<double>(mx, x);
    return {{"n", v.size()}, {"mean", v.empty() ? 0.0 : sum / (double) v.size()}, {"p50", pct(v, 0.50)}, {"p95", pct(v, 0.95)}, {"p99", pct(v, 0.99)}, {"max", mx}};
}

json hist_json(const WaitHist & h) {
    return {{"hist", std::vector<uint64_t>(h.n, h.n + WaitHist::kBuckets)}, {"count", h.count}, {"sum_s", h.sum_s}, {"max_s", h.max_s}};
}

// The scheduler's counters under the names /v1/stats of housho-serve uses (src/server/serve.cpp).
json stats_json(const Stats & st) {
    json out = {
        {"decode_tokens", st.decode_tokens}, {"prefill_tokens", st.prefill_tokens}, {"cached_tokens", st.cached_tokens}, {"forks", st.forks},
        {"busy_s", st.busy_s}, {"steps", st.steps}, {"decode_steps", st.decode_steps}, {"decode_step_s", st.decode_step_s},
        {"batch_time_s", st.batch_time_s}, {"snapshot_hits", st.snapshot_hits}, {"snapshot_misses", st.snapshot_misses}, {"prefix_waits", st.prefix_waits}, {"census_requests", st.census_requests}, {"census_same_context", st.census_same_context}, {"census_same_request", st.census_same_request},
        {"census_fresh", st.census_fresh}, {"census_fresh_tokens", st.census_fresh_tokens}, {"census_fresh_reused", st.census_fresh_reused}, {"census_fresh_lcp", st.census_fresh_lcp},
        {"census_decode_rows", st.census_decode_rows}, {"census_rows_sharing", st.census_rows_sharing}, {"census_shared_positions", st.census_shared_positions},
        {"census_sharing_positions", st.census_sharing_positions}, {"census_decode_positions", st.census_decode_positions}, {"tier_running", st.tier_now[0]}, {"tier_ready", st.tier_now[1]}, {"tier_blocked", st.tier_now[2]}, {"tier_dormant", st.tier_now[3]}, {"tier_finished", st.tier_finished},
        {"tier_evictions_dormant", st.tier_evictions_dormant}, {"tier_evictions_blocked", st.tier_evictions_blocked}, {"tier_evictions_forced", st.tier_evictions_forced}, {"tier_kept_soon", st.tier_kept_soon},
        {"tier_kept_fresh", st.tier_kept_fresh}, {"tier_restores", st.tier_restores}, {"tier_restores_within_5s", st.tier_restores_soon}, {"tier_mem_wait_max_s", st.tier_mem_wait_max_s},
        {"tier_blocked_to_dormant", st.tier_transitions[2][3]}, {"tier_dormant_to_running", st.tier_transitions[3][0]}, {"tier_dormant_to_ready", st.tier_transitions[3][1]}, {"mem_defers", st.mem_defers}, {"mem_waits", st.mem_waits}, {"prefix_wait_takeovers", st.prefix_wait_takeovers}, {"prefix_wait_timeouts", st.prefix_wait_timeouts}, {"prefix_wait_unshared", st.prefix_wait_unshared}, {"prefix_wait_s", st.prefix_wait_s}, {"prefix_wait_max_s", st.prefix_wait_max_s}, {"prefix_wait_hits", st.prefix_wait_hits},
        {"snapshot_evictions", st.snapshot_evictions}, {"live_contexts", st.live_contexts}, {"cells_unique", st.cells_unique},
        {"cells_logical", st.cells_logical}, {"kv_free_positions", st.kv_free}, {"mem_waits", st.mem_waits}, {"mem_waiting", st.mem_waiting},
        {"rows_sat_out", st.rows_sat_out}, {"rows_forced", st.rows_forced}, {"service_gap_max_steps", st.service_gap_max_steps},
        {"service_gap_max_s", st.service_gap_max_s}, {"step_cost_scale", st.step_cost_scale},
        {"mem_defers", st.mem_defers}, {"mem_deferred", st.mem_deferred}, {"runs", st.runs}, {"relocations", st.relocations},
        {"fit_a_ms", st.fit_a_ms}, {"fit_b_ms", st.fit_b_ms},
        {"prefill_rows", st.prefill_rows}, {"pure_decode_steps", st.pure_decode_steps}, {"pure_decode_step_s", st.pure_decode_step_s},
        {"mixed_steps", st.mixed_steps}, {"mixed_step_s", st.mixed_step_s}, {"mixed_decode_rows", st.mixed_decode_rows},
        {"prefill_only_steps", st.prefill_only_steps}, {"prefill_only_step_s", st.prefill_only_step_s},
        {"prefill_again_rows", st.prefill_again_rows}, {"prefill_again_row_share_s", st.prefill_again_row_share_s},
        {"prefill_new_row_share_s", st.prefill_new_row_share_s}, {"decode_row_share_s", st.decode_row_share_s},
        {"decode_rows_hist_buckets", json::array({"0", "1", "2-4", "5-8", "9-16", "17-32", "33+"})},
        {"decode_rows_hist_steps", std::vector<uint64_t>(st.rows_hist_steps, st.rows_hist_steps + Stats::kRowBuckets)},
        {"decode_rows_hist_s", std::vector<double>(st.rows_hist_s, st.rows_hist_s + Stats::kRowBuckets)},
        {"step_plan_s", st.step_plan_s}, {"rotate_s", st.rotate_s}, {"defrag_s", st.defrag_s}, {"relocation_s", st.relocation_s},
        {"post_step_s", st.post_step_s}, {"snapshot_copy_s", st.snapshot_copy_s}, {"cmd_s", st.cmd_s},
        {"idle_s", st.idle_s}, {"idle_no_job_s", st.idle_no_job_s}, {"idle_blocked_s", st.idle_blocked_s},
        {"idle_blocked_seat_s", st.idle_blocked_seat_s}, {"idle_blocked_kv_s", st.idle_blocked_kv_s}, {"idle_blocked_other_s", st.idle_blocked_other_s},
        {"idle_waits", st.idle_waits}, {"park_wait_s", st.park_wait_s}, {"park_wait_max_s", st.park_wait_max_s}, {"parks", st.parks},
        {"rotations", st.rotations}, {"rotated_out", st.rotated_out}, {"seat_state_evictions", st.seat_state_evictions},
        {"idle_state_evictions", st.idle_state_evictions}, {"seats_blocking", st.seats_blocking}};
    out["wait_hist_edges_s"] = std::vector<double>(WaitHist::edges(), WaitHist::edges() + WaitHist::kBuckets - 1);
    const json q = hist_json(st.queue_wait), p = hist_json(st.park_wait), t = hist_json(st.ttft);
    for (const char * k : {"hist", "count", "sum_s", "max_s"}) {
        out[std::string("queue_wait_") + k] = q[k];
        out[std::string("park_wait_") + k] = p[k];
        out[std::string("ttft_") + k] = t[k];
    }
    // parts of post_step_s and of step_plan_s (Stats, scheduler.h), the same keys as /v1/stats
    const json parts = json::parse(time_parts_json(st), nullptr, false);
    if (parts.is_object()) out.update(parts);
    return out;
}

// stats_json plus the engine's host/GPU boundary counters (Engine::io_report), as /v1/stats has them
json stats_json(const Stats & st, const Engine & eng) {
    json out = stats_json(st);
    const json io = json::parse(eng.io_report(), nullptr, false);
    if (io.is_object()) out.update(io);
    return out;
}

json gpu_json(const GpuMemory & g) {
    return {{"temp_c", g.temperature_c}, {"sm_clock_mhz", g.sm_clock_mhz}, {"mem_clock_mhz", g.mem_clock_mhz}, {"power_w", g.power_mw / 1000.0},
            {"throttle", throttle_reason_names(g.throttle_reasons)}, {"process_used_mib", (double) g.process_used / 1048576.0}};
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <trace.json> [--replicate N] [--stagger S] [--tool-scale F] [--no-tool-wait] [--start-scale F]\n"
                             "       [--max-turns N] [--max-sessions N] [--time-limit S] [--seqs N] [--ctx-per-seq N] [--snapshots N]\n"
                             "       [--prefill-chunk N] [--prefill-policy 0|1] [--target-step-ms MS] [--tokens FILE] [--out result.json] [--label TEXT]\n", argv[0]);
        return 2;
    }
    int replicate = 1, max_turns = 0, max_sessions = 0, seqs = 0, ctx_per_seq = 65536, snapshots = 4, agents = 0;
    double stagger = 7.0, tool_scale = 1.0, start_scale = 1.0, time_limit = 0;
    std::string out_path, tokens_path, label;
    bool no_twins = false;
    double rec_clock = 0;
    SchedConfig sc;
    sc.prefill_chunk = 1024;                                     // as the measured jobs (--prefill-chunk 1024)
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--replicate") replicate = std::max(1, atoi(val()));
        else if (a == "--stagger") stagger = atof(val());       // seconds between the starts of consecutive copies
        else if (a == "--tool-scale") tool_scale = atof(val());
        else if (a == "--no-tool-wait") tool_scale = 0;
        else if (a == "--start-scale") start_scale = atof(val());
        else if (a == "--max-turns") max_turns = atoi(val());    // per session (0: all): the same work for every policy
        else if (a == "--max-sessions") max_sessions = atoi(val());
        else if (a == "--time-limit") time_limit = atof(val());  // no turn starts after this many seconds (0: none)
        else if (a == "--seqs") seqs = atoi(val());
        else if (a == "--ctx-per-seq") ctx_per_seq = atoi(val());
        else if (a == "--snapshots") snapshots = atoi(val());
        else if (a == "--prefill-chunk") sc.prefill_chunk = atoi(val());
        else if (a == "--prefill-policy") sc.prefill_policy = atoi(val());
        else if (a == "--target-step-ms") sc.target_step_ms = (float) atof(val());
        else if (a == "--agents") agents = atoi(val());                                    // keep the first N sessions after replication
        else if (a == "--max-active") sc.max_active = atoi(val());                         // jobs admitted at once, first come first served
        else if (a == "--rotate-quantum-tokens") sc.rotate_quantum_tokens = atoi(val());   // residency rotation (engines with a host tier)
        else if (a == "--rotate-max-wait") sc.rotate_max_wait_s = (float) atof(val());
        else if (a == "--tokens") tokens_path = val();           // token ids to read the synthetic text from, instead of the built-in text
        else if (a == "--out") out_path = val();
        else if (a == "--label") label = val();
        else if (a == "--recorded-clock") rec_clock = atof(val());   // F > 0: turn k+1 (and a rebuild before it) is submitted at F x the
                                                                     // recorded end of turn k on the session clock, or as soon as turn k has
                                                                     // ended here: the recorded arrival order, whatever the scheduler does
        else if (a == "--no-twins") no_twins = true;             // every session has its own tokens throughout
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }

    // ---- trace ----
    json tr;
    {
        std::ifstream f(argv[2]);
        if (!f) { std::fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
        tr = json::parse(f, nullptr, false);
        if (tr.is_discarded() || !tr.contains("sessions")) { std::fprintf(stderr, "%s: not a trace\n", argv[2]); return 2; }
    }
    const int sys_prefix = tr.value("system_prefix", 2152);
    std::vector<Session> sessions;
    {
        int n_base = 0;
        for (const json & s : tr["sessions"]) {
            if (max_sessions > 0 && n_base >= max_sessions) break;
            n_base++;
            Session b;
            b.id = s.value("id", "a" + std::to_string(n_base));
            b.start_s = s.value("start_s", 0.0);
            for (const json & t : s["turns"]) {
                if (max_turns > 0 && (int) b.turns.size() >= max_turns) break;
                Turn u;
                u.prompt = t.value("prompt", 0);
                u.gen = t.value("gen", 0);
                u.tool_s = t.value("tool_s", 0.0);
                u.end_s = t.value("end_s", 0.0);
                if (t.contains("compact")) {
                    u.compact = true;
                    u.c_eval = t["compact"].value("evaluated", 0);
                    u.c_reused = t["compact"].value("reused", 0);
                    u.c_before = t["compact"].value("before", 0);
                    u.c_after = t["compact"].value("after", 0);
                    u.c_reason = t["compact"].value("reason", "");
                    if (t["compact"].contains("stable") && u.c_after > 0) u.c_stable = t["compact"].value("stable", 0);
                }
                b.turns.push_back(u);
            }
            if (s.contains("twin")) b.twin_id = s["twin"].value("of", ""), b.twin_turns = s["twin"].value("turns", 0);
            if (!b.turns.empty()) sessions.push_back(std::move(b));
        }
        const size_t base = sessions.size();
        for (size_t k = 0; k < base; ++k) {
            Session & b = sessions[k];
            for (size_t j = 0; j < k && !b.twin_id.empty(); ++j) if (sessions[j].id == b.twin_id) b.twin = (int) j;
            if (b.twin < 0) b.twin_turns = 0;
            for (size_t j = 0; j < b.turns.size() && (int) j < b.twin_turns; ++j) if (b.turns[j].compact && b.turns[j].c_stable > 0) b.twin_stable = b.turns[j].c_stable;
        }
        for (int r = 1; r < replicate; ++r) {
            for (size_t k = 0; k < base; ++k) {
                Session c = sessions[k];
                c.copy = r;
                c.id += "." + std::to_string(r);
                c.start_s += r * stagger;
                if (c.twin >= 0) c.twin += r * (int) base;      // the copy's twin is the same copy of the other session
                sessions.push_back(std::move(c));
            }
        }
        if (agents > 0 && (size_t) agents < sessions.size()) sessions.resize((size_t) agents);   // --agents: exactly this many logical agents
        if (no_twins) for (Session & c : sessions) c.twin = -1, c.twin_turns = c.twin_stable = 0;
        for (size_t k = 0; k < sessions.size(); ++k) sessions[k].index = (int) k;
    }
    if (sessions.empty()) { std::fprintf(stderr, "no sessions in the trace\n"); return 2; }
    const int n_ses = (int) sessions.size();
    if (seqs <= 0) seqs = n_ses + snapshots + 2;

    // ---- engine and scheduler, as housho-serve builds them ----
    EngineConfig ec;
    ec.kv_unified = false;
    ec.quiet = true;
    ec.model_path = argv[1];
    ec.n_seq_max = seqs;
    ec.n_ctx = seqs * ctx_per_seq;
    sc.max_snapshots = snapshots;
    GpuMonitor gpu;
    const GpuMemory g_start = gpu.read();
    Engine eng(ec);
    Scheduler sched(eng, sc);
    gpu.start(200);

    std::vector<Token> corpus;
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        int t;
        while (f >> t) corpus.push_back(t);
    } else {
        corpus = eng.tokenize(kCorpus);
    }
    if (corpus.size() < 64) { std::fprintf(stderr, "token source too short (%zu tokens)\n", corpus.size()); return 2; }
    // n tokens of the text from an offset that depends only on the key
    auto synth = [&corpus](uint64_t key, int n, std::vector<Token> & out) {
        size_t at = (size_t) (mix64(key) % corpus.size());
        for (int i = 0; i < n; ++i) out.push_back(corpus[(at + (size_t) i) % corpus.size()]);
    };
    std::vector<Token> prefix;                                   // the system prompt: the same tokens for every session
    synth(0x5157e11ull, sys_prefix, prefix);

    std::fprintf(stderr, "trace_replay: %s, %d sessions (%d copies), system prefix %d, seqs %d, n_batch %d, state seats %d, prefill_chunk %d, tool scale %.3g\n",
                 tr.value("source_job", "?").c_str(), n_ses, replicate, sys_prefix, seqs, eng.config().n_batch, eng.state_seats(), sc.prefill_chunk, tool_scale);

    std::vector<Outcome> outc((size_t) n_ses);
    std::atomic<long> turns_done{0};
    std::atomic<int> running{n_ses};
    const auto t0 = std::chrono::steady_clock::now();
    auto now_s = [t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto sleep_until = [&](double t) {
        const double d = t - now_s();
        if (d > 0) std::this_thread::sleep_for(std::chrono::duration<double>(d));
    };
    const GpuMemory g_before = gpu.read();

    auto run = [&](const Session & s) {
        Outcome & o = outc[(size_t) s.index];
        sleep_until(s.start_s * (rec_clock > 0 ? rec_clock : start_scale));
        o.start = now_s();
        const double clock0 = s.start_s * rec_clock;
        const uint64_t skey = mix64((uint64_t) s.index * 1000003ull + 17);   // the session's own text (copies differ)
        const uint64_t bkey = s.twin >= 0 ? mix64((uint64_t) s.twin * 1000003ull + 17) : skey;   // its twin's text
        auto tkey = [&](size_t k) { return (int) k < s.twin_turns ? bkey : skey; };
        CtxId ctx = sched.create();
        for (size_t k = 0; k < s.turns.size(); ++k) {
            const Turn & u = s.turns[k];
            if (time_limit > 0 && now_s() >= time_limit) break;
            if (rec_clock > 0 && k > 0) sleep_until(clock0 + s.turns[k - 1].end_s * rec_clock);
            if (u.compact) {
                // the agent's rebuild: old context released first, then a new one evaluates prefix + rebuilt text
                sched.release(ctx);
                ctx = sched.create();
                std::vector<Token> p = prefix;
                GenParams gp;
                gp.max_tokens = 0;
                gp.cache_prefix = sys_prefix;
                if (u.c_stable >= 0) {
                    // stable stream: position i has the twin's token below twin_stable, the session's own above
                    const size_t a0 = (size_t) (mix64(bkey ^ 0x57ab1e57ab1eull) % corpus.size()), a1 = (size_t) (mix64(skey ^ 0x57ab1e57ab1eull) % corpus.size());
                    for (int i = 0; i < u.c_stable; ++i) p.push_back(corpus[((i < s.twin_stable ? a0 : a1) + (size_t) i) % corpus.size()]);
                    synth(tkey(k) ^ mix64(0xc0000000ull + k), std::max(1, u.c_after - sys_prefix - u.c_stable), p);
                    gp.cache_prefix = sys_prefix + u.c_stable;
                } else {
                    synth(tkey(k) ^ mix64(0xc0000000ull + k), std::max(1, u.c_eval), p);
                }
                gp.prefill_again = true;
                const double t_sub = now_s();
                const GenResult r = sched.generate(ctx, std::move(p), gp).get();
                o.events.push_back({s.index, (int) k, u.c_before, u.c_after, u.c_stable, r.n_prompt, r.n_prompt_cached, t_sub, now_s() - t_sub, u.c_reason});
                if (r.reason == StopReason::Error) { o.error = "rebuild before turn " + std::to_string(k + 1) + ": " + r.error; break; }
                o.compactions++;
                o.prompt += r.n_prompt;
                o.cached += r.n_prompt_cached;
                o.rebuild_eval += r.n_prompt - r.n_prompt_cached;
                o.rebuild_s.push_back((float) r.t_total);
            }
            std::vector<Token> p;
            GenParams gp;
            int n = std::max(1, u.prompt);
            if (k == 0 && n > sys_prefix) {
                p = prefix;
                n -= sys_prefix;
                gp.cache_prefix = sys_prefix;
            }
            synth(tkey(k) ^ mix64(k + 1), n, p);
            gp.max_tokens = u.gen;                               // exactly the logged length
            gp.temperature = 0;
            gp.ignore_eog = true;
            const double t_sub = now_s();
            const GenResult r = sched.generate(ctx, std::move(p), gp).get();
            if (k == 0) o.events.push_back({s.index, 0, 0, r.n_prompt, -1, r.n_prompt, r.n_prompt_cached, t_sub, r.ttft, "start"});
            if (r.reason == StopReason::Error) { o.error = "turn " + std::to_string(k + 1) + ": " + r.error; break; }
            for (Token t : r.tokens) o.hash = fnv(o.hash, t);
            o.turn_hash.push_back(o.hash);
            o.gen += (long) r.tokens.size();
            o.prompt += r.n_prompt;
            o.cached += r.n_prompt_cached;
            o.queue_s.push_back((float) r.t_queue);
            if (!r.tokens.empty()) {
                o.ttft_s.push_back((float) r.ttft);
                if (r.tokens.size() > 1) o.tpot_ms.push_back((float) ((r.t_total - r.ttft) * 1e3 / (double) (r.tokens.size() - 1)));
                o.itl_ms.insert(o.itl_ms.end(), r.itl_ms.begin(), r.itl_ms.end());
            }
            o.turns_done++;
            turns_done++;
            if (rec_clock <= 0 && u.tool_s * tool_scale > 0 && k + 1 < s.turns.size()) std::this_thread::sleep_for(std::chrono::duration<double>(u.tool_s * tool_scale));
        }
        sched.release(ctx);
        o.end = now_s();
        running--;
    };
    std::vector<std::thread> th;
    for (const Session & s : sessions) th.emplace_back(run, std::cref(s));
    {   // progress on stderr, one line a minute
        double next = 60;
        while (running.load() > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            if (now_s() >= next) {
                const GpuMemory g = gpu.read();
                std::fprintf(stderr, "  %5.0f s: %d sessions running, %ld turns done, %lu generated, %u C, %u MHz\n", now_s(), running.load(), turns_done.load(),
                             (unsigned long) sched.generated(), g.temperature_c, g.sm_clock_mhz);
                next += 60;
            }
        }
    }
    for (auto & t : th) t.join();
    const double wall = now_s();
    const GpuMemory g_after = gpu.read();
    const Stats st = sched.stats();

    // ---- report ----
    std::vector<float> ttft, tpot, itl, queue, rebuild, done_s;
    long gen = 0, prompt = 0, cached = 0, turns = 0, turns_trace = 0, errors = 0, compactions = 0;
    uint64_t all_hash = 1469598103934665603ull;
    json per = json::array();
    for (int k = 0; k < n_ses; ++k) {
        const Outcome & o = outc[(size_t) k];
        ttft.insert(ttft.end(), o.ttft_s.begin(), o.ttft_s.end());
        tpot.insert(tpot.end(), o.tpot_ms.begin(), o.tpot_ms.end());
        itl.insert(itl.end(), o.itl_ms.begin(), o.itl_ms.end());
        queue.insert(queue.end(), o.queue_s.begin(), o.queue_s.end());
        rebuild.insert(rebuild.end(), o.rebuild_s.begin(), o.rebuild_s.end());
        done_s.push_back((float) (o.end - o.start));
        gen += o.gen, prompt += o.prompt, cached += o.cached, turns += o.turns_done, compactions += o.compactions;
        turns_trace += (long) sessions[(size_t) k].turns.size();
        errors += !o.error.empty();
        for (int i = 0; i < 8; ++i) all_hash = (all_hash ^ (o.hash >> (8 * i) & 0xff)) * 1099511628211ull;   // sessions in trace order
        char hx[20];
        std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long) o.hash);
        std::vector<std::string> th_hex;
        for (uint64_t h : o.turn_hash) {
            char b[20];
            std::snprintf(b, sizeof b, "%016llx", (unsigned long long) h);
            th_hex.push_back(b);
        }
        per.push_back({{"id", sessions[(size_t) k].id}, {"start_s", o.start}, {"end_s", o.end}, {"completion_s", o.end - o.start},
                       {"turns", o.turns_done}, {"turns_in_trace", sessions[(size_t) k].turns.size()}, {"compactions", o.compactions},
                       {"generated", o.gen}, {"prompt", o.prompt}, {"prompt_cached", o.cached}, {"rebuild_evaluated", o.rebuild_eval},
                       {"ttft_s", dist(o.ttft_s)}, {"tpot_ms", dist(o.tpot_ms)}, {"itl_ms", dist(o.itl_ms)}, {"hash", hx}, {"turn_hashes", th_hex},
                       {"error", o.error}});
    }
    char all_hx[20];
    std::snprintf(all_hx, sizeof all_hx, "%016llx", (unsigned long long) all_hash);
    // ---- events: which snapshot answered each rebuild ----
    json evs = json::array();
    long ev_rebuilds = 0, ev_rows = 0, ev_cached = 0, ev_later = 0, ev_later_own = 0, ev_twin_hits = 0, ev_missed_rows = 0, ev_none = 0, ev_beyond = 0;
    {
        std::vector<Event> all;
        for (const Outcome & o : outc) all.insert(all.end(), o.events.begin(), o.events.end());
        std::stable_sort(all.begin(), all.end(), [](const Event & a, const Event & b) { return a.t < b.t; });
        std::vector<int> prev_stable((size_t) n_ses, -1);
        for (const Event & e : all) {
            const bool start = e.reason == "start";
            const int prev = start ? -1 : prev_stable[(size_t) e.session];
            const char * kind = e.cached == 0 ? "none" : e.cached == sys_prefix ? "system" : prev >= 0 && e.cached == sys_prefix + prev ? "own_stable" :
                                e.stable >= 0 && e.cached == sys_prefix + e.stable ? "same_stable" : "other";
            const int ideal = prev > 0 ? sys_prefix + prev : sys_prefix;      // the longest part this session itself has evaluated before
            const int missed = std::max(0, ideal - e.cached);
            if (!start) {
                ev_rebuilds++, ev_rows += e.n_prompt - e.cached, ev_cached += e.cached, ev_missed_rows += missed;
                ev_none += e.cached == 0, ev_beyond += e.cached > sys_prefix;
                if (prev >= 0) ev_later++, ev_later_own += e.cached >= sys_prefix + prev && prev > 0;
                ev_twin_hits += std::string(kind) == "same_stable" || (prev < 0 && e.cached > sys_prefix);
                if (e.stable >= 0) prev_stable[(size_t) e.session] = e.stable;
            }
            evs.push_back({{"session", sessions[(size_t) e.session].id}, {"turn", e.turn}, {"event", start ? "start" : "compaction"}, {"reason", e.reason}, {"before", e.before},
                           {"after", e.after}, {"stable", e.stable}, {"prompt_rows", e.n_prompt}, {"from_snapshot", e.cached}, {"evaluated", e.n_prompt - e.cached},
                           {"snapshot", kind}, {"own_previous", ideal}, {"missed_rows", missed}, {"t_s", e.t}, {"dur_s", e.dur}});
            std::printf("EVENT %s %s turn %d reason %s before %d after %d stable %d prompt_rows %d from_snapshot %d evaluated %d snapshot %s own_previous %d missed_rows %d t %.2f\n",
                        sessions[(size_t) e.session].id.c_str(), start ? "start" : "compaction", e.turn, e.reason.c_str(), e.before, e.after, e.stable, e.n_prompt, e.cached,
                        e.n_prompt - e.cached, kind, ideal, missed, e.t);
        }
    }
    const json ev_sum = {{"rebuilds", ev_rebuilds}, {"rebuild_rows_evaluated", ev_rows}, {"rebuild_rows_from_snapshot", ev_cached}, {"rebuilds_without_snapshot", ev_none},
                         {"rebuilds_beyond_system_prefix", ev_beyond}, {"later_rebuilds", ev_later}, {"later_rebuilds_own_stable_hit", ev_later_own},
                         {"rebuilds_from_another_sessions_stable", ev_twin_hits}, {"rows_missed_vs_own_previous_stable", ev_missed_rows}};
    std::printf("EVENTS %s\n", ev_sum.dump().c_str());
    const char * pol = std::getenv("HOUSHO_PREFILL_POLICY");
    json res = {
        {"label", label}, {"trace", tr.value("source_job", "")}, {"sessions", n_ses}, {"replicate", replicate}, {"tool_scale", tool_scale},
        {"max_turns", max_turns}, {"time_limit_s", time_limit}, {"prefill_policy_env", pol ? pol : "fixed"},
        {"config", {{"seqs", seqs}, {"ctx_per_seq", ctx_per_seq}, {"n_batch", eng.config().n_batch}, {"state_seats", eng.state_seats()},
                    {"prefill_chunk", sc.prefill_chunk}, {"prefill_policy", sc.prefill_policy}, {"target_step_ms", sc.target_step_ms}, {"snapshots", snapshots}}},
        {"wall_s", wall}, {"turns", turns}, {"turns_in_trace", turns_trace}, {"complete", turns == turns_trace && errors == 0}, {"errors", errors},
        {"compactions", compactions}, {"generated_tokens", gen}, {"prompt_tokens", prompt}, {"prompt_cached_tokens", cached},
        {"prompt_evaluated_tokens", st.prefill_tokens},
        {"generated_tok_s", (double) gen / wall}, {"prompt_tok_s", (double) st.prefill_tokens / wall},
        {"total_tok_s", (double) (gen + (long) st.prefill_tokens) / wall}, {"gpu_busy_share", st.busy_s / wall},
        {"mean_decode_rows", st.busy_s > 0 ? st.batch_time_s / st.busy_s : 0.0}, {"ms_per_step", st.steps ? st.busy_s * 1e3 / (double) st.steps : 0.0},
        {"ttft_s", dist(ttft)}, {"tpot_ms", dist(tpot)}, {"itl_ms", dist(itl)}, {"queue_s", dist(queue)}, {"rebuild_s", dist(rebuild)},
        {"completion_s", dist(done_s)}, {"hash", all_hx},
        {"gpu", {{"at_start", gpu_json(g_start)}, {"model_loaded", gpu_json(g_before)}, {"after", gpu_json(g_after)}, {"max_temp_c", gpu.max_temperature()},
                 {"min_sm_clock_mhz", gpu.min_sm_clock()}, {"throttled_fraction", gpu.throttled_fraction()}}},
        {"stats", stats_json(st, eng)}, {"engine_memory", json::parse(eng.memory_report(), nullptr, false)}, {"per_session", per},
        {"events", evs}, {"event_summary", ev_sum}};
    if (!out_path.empty()) std::ofstream(out_path) << res.dump(1) << "\n";

    std::printf("STATS %s\n", res["stats"].dump().c_str());
    for (const json & p : per) {
        std::printf("AGENT %s turns %d/%d completion_s %.1f generated %ld ttft_s p50 %.2f p95 %.2f p99 %.2f tpot_ms p50 %.1f p95 %.1f p99 %.1f hash %s%s%s\n",
                    p["id"].get<std::string>().c_str(), p["turns"].get<int>(), p["turns_in_trace"].get<int>(), p["completion_s"].get<double>(), p["generated"].get<long>(),
                    p["ttft_s"]["p50"].get<double>(), p["ttft_s"]["p95"].get<double>(), p["ttft_s"]["p99"].get<double>(),
                    p["tpot_ms"]["p50"].get<double>(), p["tpot_ms"]["p95"].get<double>(), p["tpot_ms"]["p99"].get<double>(), p["hash"].get<std::string>().c_str(),
                    p["error"].get<std::string>().empty() ? "" : " ERROR ", p["error"].get<std::string>().c_str());
    }
    std::printf("RESULT policy %s sessions %d turns %ld/%ld errors %ld wall_s %.1f generated_tok_s %.2f prompt_tok_s %.2f total_tok_s %.2f gpu_busy_share %.3f "
                "mean_decode_rows %.2f ms_per_step %.1f steps %lu pure_decode/mixed/prefill_only %lu/%lu/%lu "
                "ttft_s p50 %.2f p95 %.2f p99 %.2f tpot_ms p50 %.1f p95 %.1f p99 %.1f itl_ms p50 %.1f p95 %.1f p99 %.1f max %.0f "
                "completion_s p50 %.0f max %.0f hash %s temp_c %u->%u max %u clock_mhz %u->%u min %u throttled %.3f\n",
                pol ? pol : "fixed", n_ses, turns, turns_trace, errors, wall, (double) gen / wall, (double) st.prefill_tokens / wall,
                (double) (gen + (long) st.prefill_tokens) / wall, st.busy_s / wall, st.busy_s > 0 ? st.batch_time_s / st.busy_s : 0.0,
                st.steps ? st.busy_s * 1e3 / (double) st.steps : 0.0, (unsigned long) st.steps, (unsigned long) st.pure_decode_steps, (unsigned long) st.mixed_steps,
                (unsigned long) st.prefill_only_steps, pct(ttft, 0.5), pct(ttft, 0.95), pct(ttft, 0.99), pct(tpot, 0.5), pct(tpot, 0.95), pct(tpot, 0.99),
                pct(itl, 0.5), pct(itl, 0.95), pct(itl, 0.99), res["itl_ms"]["max"].get<double>(), pct(done_s, 0.5), res["completion_s"]["max"].get<double>(), all_hx,
                g_before.temperature_c, g_after.temperature_c, gpu.max_temperature(), g_before.sm_clock_mhz, g_after.sm_clock_mhz, gpu.min_sm_clock(),
                gpu.throttled_fraction());
    return errors ? 1 : 0;
}
