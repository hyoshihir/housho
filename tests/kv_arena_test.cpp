// CPU test of the K/V page managers on the shared arena (HOUSHO_MUSE_KV_SHARED; docs/muse-kv-dynamic-alloc.md).
// The managers are the engine's own code (src/native/cuda/kv.cu) built against tests/cuda_shim: every row written is
// real memory, so a chunk that changed pool while a page of it was still referenced shows as a changed row.
//
//   kv_arena_test [--ops N] [--seed S] [--host 0|1] [--affinity 0|1] [--fault 0|1] [--chunks N]
//
// 1 arena: random take / give with reservations and holds; invariants after every call.
// 2 split: the fixed split equals the numbers measured on the GPU (the arithmetic was moved, not changed), the
//   start-up automatic split for the mixes of the protocol.
// 3 pools: a seeded schedule of step / fork / snapshot / release / evict / prefetch over two pools, three ways:
//   FIXED (two pools of their own, never short), SHARED (one small arena: chunks move between the pools all the time)
//   and SHARED with the same budget as FIXED. After every operation: KvManager::check() of both pools and the arena;
//   at every step: every row the step may read (Global: all positions; Local: the window) is read through the device
//   page table and compared with what was written for that position of that lineage. All three must agree with the
//   record, hence with each other. --fault 1: the negative control (a chunk given back early) must be caught.
#include "housho/native/cuda/muse_kv_pools.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>

using namespace housho::native;
using namespace housho::native::cuda;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static void test_arena(uint64_t seed) {
    std::mt19937_64 rng(seed);
    KvArena a(200, 3, 1);
    a.set_min(0, 20), a.set_min(1, 30);
    std::vector<int> have[2];
    for (int i = 0; i < 200000; ++i) {
        const int c = (int) (rng() % 2);
        if (rng() % 97 == 0) a.set_hold((int) (rng() % 2), (int) (rng() % 10));
        if (rng() % 89 == 0) a.set_hold(0, 0), a.set_hold(1, 0);
        if (rng() % 5 < 3) {
            const int g = a.grantable(c), k = a.take(c);
            CHECK((k >= 0) == (g > 0), "take and grantable disagree");
            if (k >= 0) {
                CHECK(a.owner(k) == c, "owner after take");
                have[c].push_back(k);
                // the other pool's reservation is still free
                CHECK(a.chunks_free() >= std::max(0, a.min(1 - c) - a.owned(1 - c)), "take entered the other pool's reservation");
            }
        } else if (!have[c].empty()) {
            const size_t at = rng() % have[c].size();
            a.give(c, have[c][at]);
            have[c][at] = have[c].back(), have[c].pop_back();
        }
        if (i % 1000 == 0) a.check();
        CHECK(a.owned(0) == (int) have[0].size() && a.owned(1) == (int) have[1].size(), "owned counts");
    }
    bool threw = false;
    try { a.give(0, have[1].empty() ? a.take(1) : have[1][0]); } catch (const std::logic_error &) { threw = true; }
    CHECK(threw, "a chunk given back by the pool that does not have it must throw");
    std::printf("arena: 200,000 random calls, invariants hold; takes %ld / %ld, chunks that changed pool %ld / %ld, refused %ld / %ld\n", a.takes(0), a.takes(1), a.moved_to(0), a.moved_to(1), a.refused(0), a.refused(1));
}

static void test_split() {
    // hier_bench mixed, 128 workers + 8, 48 GiB, as in slots 3zzbf3d / 3zzbf4z / 3zzbf4zd (GPU-measured pool sizes)
    MuseKvSplitIn in;
    in.n_local = 39, in.n_global = 13, in.n_slots = 136, in.max_tokens = 1024, in.window = 2048;
    in.max_positions = 32768 + 128 + 1024;
    in.pages = std::min<long>(((long) in.n_slots * in.max_positions + 63) / 64 + in.n_slots, (long) (48.0 * 1024.0 / 3.25));
    long L = 0, G = 0;
    muse_kv_split(in, 16384, false, &L, &G);
    std::printf("split: fixed, reference 16,384: local %ld global %ld pages (GPU slot 3zzbf4zd: 4,640 / 46,572)\n", L, G);
    CHECK(L == 4640 && G == 46572, "the fixed split differs from the measured one");
    for (const char * mix : {"2048:120,32768:8", "2048:128", "65536:8", "2048:112,8192:8,16384:4,32768:3,65536:1"}) {
        long aL = 0, aG = 0;
        MuseKvSplitIn i2 = in;
        i2.max_positions = 65536 + 1152, i2.pages = (long) (48.0 * 1024.0 / 3.25);
        CHECK(muse_kv_split_auto(i2, MuseKvMix::parse(mix), &aL, &aG), "auto split");
        const double bytes = (double) aL * 39 + (double) aG * 13, budget = (double) i2.pages * 52;
        std::printf("split: automatic, mix %-42s local %6ld global %6ld pages, %.1f %% of the budget\n", mix, aL, aG, 100 * bytes / budget);
        CHECK(bytes <= budget, "the automatic split exceeds the budget");
    }
}

// ---- two pools as MuseGpu drives them ---------------------------------------------------------------------------------
struct Pools {
    static constexpr int PG = 2, PL = 6, W = 2, PAGE = 8, WINDOW = 40;     // planes, kv_width, positions per page, window
    int n_slots;
    KvArena * arena = nullptr;
    void * ak = nullptr, * av = nullptr;
    KvManager * g = nullptr, * l = nullptr;
    void * xs = (void *) 1, * xl = (void *) 2;
    std::vector<int> len;
    std::vector<std::vector<uint32_t>> rec;        // per slot: the tag written at every position
    uint32_t next_tag = 1;
    long refused = 0, rows_checked = 0, steps = 0;
    Pools(int slots, int max_pos, bool shared, int budget_chunks, int host_pages, bool affinity, bool fault) : n_slots(slots), len((size_t) slots, 0), rec((size_t) slots) {
        if (shared) {
            arena = new KvArena(budget_chunks, PL / PG, 1);
            arena->set_min(0, 2), arena->set_min(1, 4);
            const size_t b = (size_t) budget_chunks * PL * PAGE * W * 2;
            ak = malloc(b), av = malloc(b);
            memset(ak, 0xee, b), memset(av, 0xee, b);
            g = new KvManager(PG, W, 0, budget_chunks * (PL / PG), slots, max_pos, PAGE, host_pages, host_pages ? xs : nullptr, arena, 0, ak, av, nullptr);
            l = new KvManager(PL, W, 0, budget_chunks, slots, max_pos, PAGE, host_pages, host_pages ? xl : nullptr, arena, 1, ak, av, nullptr);
            g->set_affinity(affinity), g->set_arena_fault(fault);
        } else {
            // the same bytes as two pools of their own: half each
            g = new KvManager(PG, W, 0, budget_chunks / 2 * (PL / PG), slots, max_pos, PAGE, host_pages, host_pages ? xs : nullptr);
            l = new KvManager(PL, W, 0, budget_chunks - budget_chunks / 2, slots, max_pos, PAGE, host_pages, host_pages ? xl : nullptr);
        }
        g->set_strict_table(true), l->set_window(WINDOW), l->set_window_step(64);
        for (KvManager * k : {g, l}) k->set_poison(true), k->set_poison_on_free(true);
    }
    ~Pools() { delete g; delete l; delete arena; free(ak), free(av); }
    static uint16_t * row(const KvManager & k, bool v, int slot, int pos, int plane) {
        const KvPoolDev & d = k.dev();
        const int page = d.table[(size_t) slot * d.max_pages_per_seq + pos / d.page_len];
        if (page < 0 || page >= k.pages_total()) return nullptr;
        return (uint16_t *) (v ? d.v : d.k) + ((((size_t) page * d.n_attn + plane) * d.page_len) + pos % d.page_len) * d.kv_width;
    }
    static uint16_t val(uint32_t tag, int plane, bool v, int w) { return (uint16_t) ((tag * 2654435761u + (uint32_t) plane * 40503u + (v ? 977u : 0u) + (uint32_t) w * 131u) >> 7); }
    bool fits(const std::vector<int> & s, const std::vector<int> & n) const {
        if (arena) return muse_kv_joint(*g, *l, *arena, s, n).fits;
        return g->step_fits(s, n) && l->step_fits(s, n);
    }
    // one step: the sequences get n[i] new positions; before "the kernels", everything they may read is compared
    bool step(const std::vector<int> & s, const std::vector<int> & n) {
        if (!fits(s, n)) { ++refused; return false; }
        MuseKvJoint j;
        if (arena) j = muse_kv_joint(*g, *l, *arena, s, n);
        for (KvManager * k : {g, l}) {
            if (arena) arena->set_hold(1, k == g ? j.chunks_local : 0);
            k->begin_step(s);
            for (int x : s) k->use(x);
            for (size_t i = 0; i < s.size(); ++i)
                for (int t = 0; t < n[i]; ++t) k->append(s[i]);
        }
        for (size_t i = 0; i < s.size(); ++i) {
            const int slot = s[i];
            // "kernels": write the new rows through the page tables
            for (int t = 0; t < n[i]; ++t) {
                const int pos = len[(size_t) slot] + t;
                const uint32_t tag = next_tag++;
                rec[(size_t) slot].push_back(tag);
                for (int v = 0; v < 2; ++v) {
                    for (int p = 0; p < PG; ++p) { uint16_t * r = row(*g, v, slot, pos, p); if (!r) { CHECK(false, "no global page for a new row"); return false; } for (int w = 0; w < W; ++w) r[w] = val(tag, p, v, w); }
                    for (int p = 0; p < PL; ++p) { uint16_t * r = row(*l, v, slot, pos, p); if (!r) { CHECK(false, "no local page for a new row"); return false; } for (int w = 0; w < W; ++w) r[w] = val(tag, 100 + p, v, w); }
                }
            }
            len[(size_t) slot] += n[i];
            // read back what a step at the new length reads: Global everything, Local the window of the last position
            const int L = len[(size_t) slot], from_l = std::max(0, L - WINDOW);
            for (int pos = 0; pos < L; ++pos) {
                const uint32_t tag = rec[(size_t) slot][(size_t) pos];
                for (int v = 0; v < 2; ++v) {
                    for (int p = 0; p < PG; ++p) { const uint16_t * r = row(*g, v, slot, pos, p); ++rows_checked; if (!r || r[0] != val(tag, p, v, 0) || r[W - 1] != val(tag, p, v, W - 1)) { CHECK(false, "global row of slot %d position %d differs from what was written", slot, pos); return false; } }
                    if (pos < from_l) continue;
                    for (int p = 0; p < PL; ++p) { const uint16_t * r = row(*l, v, slot, pos, p); ++rows_checked; if (!r || r[0] != val(tag, 100 + p, v, 0) || r[W - 1] != val(tag, 100 + p, v, W - 1)) { CHECK(false, "local row of slot %d position %d differs from what was written", slot, pos); return false; } }
                }
            }
        }
        for (int x : s) l->trim(x);
        ++steps;
        return true;
    }
    void fork(int src, int dst) { g->fork(src, dst), l->fork(src, dst), len[(size_t) dst] = len[(size_t) src], rec[(size_t) dst] = rec[(size_t) src]; }
    void release(int s) { g->release(s), l->release(s), len[(size_t) s] = 0, rec[(size_t) s].clear(); }
    void evict(int s) { g->evict(s), l->evict(s); }
    void prefetch(int s) { if (g->restore(s, false)) l->restore(s, false); }
    void check() const {
        g->check(), l->check();
        if (arena) arena->check();
        for (int s = 0; s < n_slots; ++s)
            if (g->length(s) != len[(size_t) s] || l->length(s) != len[(size_t) s]) throw std::logic_error("lengths differ");
    }
};

struct Outcome { long steps = 0, refused = 0, rows = 0; uint64_t trace = 1469598103934665603ull; bool threw = false; std::string what; long moved = 0; double frag = 0; };

static Outcome run_schedule(uint64_t seed, int ops, bool shared, int chunks, int host, bool affinity, bool fault, bool do_check) {
    const int S = 24, MAXPOS = 600;
    Pools P(S, MAXPOS, shared, chunks, host, affinity, fault);
    std::mt19937_64 rng(seed);
    Outcome o;
    try {
        for (int i = 0; i < ops; ++i) {
            const int op = (int) (rng() % 100), a = (int) (rng() % S), b = (int) (rng() % S);
            if (op < 55) {              // a step of 1..4 sequences, a prompt chunk or single rows
                std::vector<int> s, n;
                const int k = 1 + (int) (rng() % 4);
                for (int q = 0; q < k; ++q) {
                    const int x = (int) (rng() % S);
                    if (std::find(s.begin(), s.end(), x) != s.end()) continue;
                    const int add = rng() % 3 == 0 ? 1 + (int) (rng() % 60) : 1;
                    if (P.len[(size_t) x] + add > MAXPOS) continue;
                    s.push_back(x), n.push_back(add);
                }
                if (!s.empty()) P.step(s, n);
            } else if (op < 70) {       // fork or snapshot (a fork that is not stepped for a while)
                if (P.len[(size_t) a] > 0 && P.len[(size_t) b] == 0 && a != b) P.fork(a, b);
            } else if (op < 85) {
                if (P.len[(size_t) a] > 0) P.release(a);
            } else if (op < 93) {
                P.evict(a);
            } else {
                P.prefetch(a);
            }
            if (do_check) P.check();
            if (fails) break;
        }
        for (int s = 0; s < S; ++s) P.release(s);
        if (do_check) P.check();
        if (P.arena) {
            // with the host tier a page waits for its event before it is free: wait for them (a step's allocation does)
            CHECK(P.g->pages_in_use() == 0 && P.l->pages_in_use() == 0, "pages in use after the last release");
        }
    } catch (const std::exception & e) {
        o.threw = true, o.what = e.what();
    }
    o.steps = P.steps, o.refused = P.refused, o.rows = P.rows_checked;
    if (P.arena) o.moved = P.arena->moved_to(0) + P.arena->moved_to(1);
    return o;
}

int main(int argc, char ** argv) {
    int ops = 60000, host = 0, affinity = 0, fault = 0, chunks = 420;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--ops") ops = atoi(argv[i + 1]);
        else if (a == "--seed") seed = (uint64_t) atoll(argv[i + 1]);
        else if (a == "--host") host = atoi(argv[i + 1]);
        else if (a == "--affinity") affinity = atoi(argv[i + 1]);
        else if (a == "--fault") fault = atoi(argv[i + 1]);
        else if (a == "--chunks") chunks = atoi(argv[i + 1]);
    }
    const int host_pages = host ? 4000 : 0;
    if (fault) {
        // negative control: twice, with and without the bookkeeping check; both must notice
        const Outcome a = run_schedule(seed, ops, true, chunks, host_pages, affinity, true, true);
        const int f0 = fails;
        fails = 0;
        const Outcome b = run_schedule(seed, ops, true, chunks, host_pages, affinity, true, false);
        const bool caught_b = fails > 0 || b.threw;
        fails = 0;
        std::printf("fault (a chunk given back with a page in use): with check(): %s (%s); without: %s\n", a.threw || f0 ? "caught" : "NOT CAUGHT", a.threw ? a.what.c_str() : "content", caught_b ? "caught by the row comparison or a later error" : "NOT CAUGHT");
        const bool ok = (a.threw || f0) && caught_b;
        std::printf("%s\n", ok ? "NEGATIVE CONTROL OK" : "NEGATIVE CONTROL FAILED");
        return ok ? 0 : 1;
    }
    test_arena(seed);
    test_split();
    // FIXED with room for everything; SHARED tight (a third of it); SHARED with the same bytes
    const Outcome f = run_schedule(seed, ops, false, chunks * 3, host_pages, false, false, true);
    CHECK(!f.threw, "fixed: %s", f.what.c_str());
    const Outcome t = run_schedule(seed, ops, true, chunks, host_pages, affinity, false, true);
    CHECK(!t.threw, "shared, tight: %s", t.what.c_str());
    const Outcome w = run_schedule(seed, ops, true, chunks * 3, host_pages, affinity, false, true);
    CHECK(!w.threw, "shared, wide: %s", w.what.c_str());
    // the arena-size cap (HOUSHO_MUSE_KV_SHARED_CAP): no more chunks than both pools could ever reference
    MuseKvSplitIn ci;
    ci.n_local = Pools::PL, ci.n_global = Pools::PG, ci.n_slots = 24, ci.max_positions = 600, ci.max_tokens = 60, ci.page_len = Pools::PAGE, ci.window = Pools::WINDOW;
    ci.pages = 1L << 30;
    const long capped = muse_kv_arena_chunks(ci, true);
    CHECK(capped == (24L * 75 + 24 + 2) / 3 + 24L * ci.lps() + ci.headroom(), "arena cap arithmetic");
    ci.pages = 100;
    CHECK(muse_kv_arena_chunks(ci, true) == muse_kv_arena_chunks(ci, false) && muse_kv_arena_chunks(ci, false) == 100 * 8 / 6, "a budget below the cap must not change");
    for (const int n_ch : {(int) capped, 700}) {   // every slot grown to its maximum length at once (4 sequences x up to 15 rows a step): the capped arena must never refuse; 700 chunks (fewer than the 744 that this needs) must, or the test tests nothing
        Pools P(24, 600, true, n_ch, 0, false, false);
        for (int round = 0; round < 60; ++round) {
            for (int s0 = 0; s0 < 24; s0 += 4) {
                std::vector<int> sq, n;
                for (int x = s0; x < s0 + 4; ++x) { const int add = std::min(15, 600 - P.len[(size_t) x]); if (add > 0) sq.push_back(x), n.push_back(add); }
                if (!sq.empty()) P.step(sq, n);
            }
        }
        P.check();
        bool full = true;
        for (int x = 0; x < 24; ++x) full = full && P.len[(size_t) x] == 600;
        std::printf("cap: %d chunks%s; all 24 slots at 600 positions: %s, %ld steps refused, global %d + local %d pages in use, %d chunks free\n", n_ch, n_ch == (int) capped ? " (the cap)" : " (negative control)", full ? "reached" : "not reached", P.refused, (int) P.g->pages_in_use(), (int) P.l->pages_in_use(), P.arena->chunks_free());
        if (n_ch == (int) capped) CHECK(full && P.refused == 0, "the capped arena could not hold every slot at its maximum length");
        else CHECK(!full && P.refused > 0, "negative control: an arena that is too small held everything");
        for (int x = 0; x < 24; ++x) P.release(x);
    }
    const Outcome cp = run_schedule(seed, ops, true, (int) capped, host_pages, affinity, false, true);
    CHECK(!cp.threw, "shared, capped: %s", cp.what.c_str());
    std::printf("pools (seed %llu, %d operations, host tier %s, affinity %s, event lag %s):\n", (unsigned long long) seed, ops, host ? "on" : "off", affinity ? "on" : "off", getenv("HOUSHO_SHIM_EVENT_LAG") ? getenv("HOUSHO_SHIM_EVENT_LAG") : "0");
    std::printf("  fixed  (%4d chunks' bytes): %ld steps, %ld refused, %ld rows compared\n", chunks * 3, f.steps, f.refused, f.rows);
    std::printf("  shared (%4d chunks)       : %ld steps, %ld refused, %ld rows compared, %ld chunks changed pool\n", chunks, t.steps, t.refused, t.rows, t.moved);
    std::printf("  shared (%4d chunks)       : %ld steps, %ld refused, %ld rows compared, %ld chunks changed pool\n", chunks * 3, w.steps, w.refused, w.rows, w.moved);
    std::printf("  shared (%4ld chunks, CAP)  : %ld steps, %ld refused, %ld rows compared, %ld chunks changed pool\n", capped, cp.steps, cp.refused, cp.rows, cp.moved);
    CHECK(cp.refused <= w.refused, "the capped arena refused a step that the arena three times its size did not");
    CHECK(t.moved > 0, "the tight arena never moved a chunk between the pools: the test did not test that");
    CHECK(w.refused <= f.refused, "the shared arena refused more steps than the fixed pools with the same bytes");
    std::printf("%s\n", fails ? "FAILED" : "ALL PASS");
    return fails != 0;
}
