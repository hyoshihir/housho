// Global / Local K/V of Muse Glimmer: how the byte budget is divided between the two page pools.
// Pure C++ (no CUDA): used by the GPU engine (cuda/muse_model.cu, cuda/kv.cu) and by the CPU scripted engine and its
// tests. See docs/muse-kv-dynamic-alloc.md.
//
//   muse_kv_split()       the FIXED split of the engine (one reference length), moved here unchanged
//   muse_kv_split_auto()  START-UP AUTOMATIC split from a declared or observed mix of context lengths
//                         (HOUSHO_MUSE_KV_SPLIT_AUTO, default off)
//   KvArena               RUN-TIME DYNAMIC: one physical allocator of chunks that both pools take from and give back
//                         to (HOUSHO_MUSE_KV_SHARED, default off)
//
// Why one allocator can serve both pools without touching a kernel: a page of a pool is n_planes x 64 positions x
// kv_width float16 for K and the same for V, and a kernel addresses it as base + page * n_planes * 64 * kv_width.
// The Local pool has 39 planes and the Global pool 13: a Local page is exactly 3 Global pages. With ONE buffer and
// the SAME base pointer for both pools, chunk c (39 plane-pages) is Local page c or Global pages 3c, 3c+1, 3c+2.
// Which of the two it is is bookkeeping on the host: no boundary exists that would have to move, and no row is copied
// when a chunk changes pool (it changes pool only while every page in it is free).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace housho::native {

struct MuseKvSplitIn {
    long pages = 0;          // budget in pages of all planes (EngineOptions::kv_pages)
    int n_local = 0, n_global = 0;      // planes
    int n_slots = 0, max_positions = 0, max_tokens = 0, page_len = 64, window = 0;
    int lps() const { return std::min((max_positions + page_len - 1) / page_len, (window - 1 + page_len - 1) / page_len + 1); }
    long headroom() const { return (max_tokens + page_len - 1) / page_len + std::min(n_slots, max_tokens); }
    long max_pages_seq() const { return (max_positions + page_len - 1) / page_len; }
};

// The fixed split (the arithmetic of MuseGpu's constructor as it was, statement for statement): the number of
// sequences of `ref` positions is largest. surplus: HOUSHO_MUSE_KV_SPLIT_SURPLUS.
inline void muse_kv_split(const MuseKvSplitIn & in, long ref, bool surplus, long * local, long * global) {
    const int n_local = in.n_local, n_global = in.n_global, n_layer = in.n_local + in.n_global, page_len = in.page_len, n_slots_ = in.n_slots;
    const int max_pages_seq = (int) in.max_pages_seq();
    const int lps = in.lps();
    const long headroom = in.headroom();
    const double gps = (double) ((ref + page_len - 1) / page_len);
    const double budget = (double) in.pages * n_layer;
    const double n_seq = std::max(0.0, budget - (double) headroom * n_local) / ((double) n_local * lps + (double) n_global * gps);
    long L = std::min((long) (n_seq * lps), (long) n_slots_ * lps) + headroom;
    L = std::max(1L, std::min(L, (long) ((budget - n_global) / n_local)));
    long G = std::max(1L, (long) ((budget - (double) L * n_local) / n_global));
    G = std::min(G, (long) n_slots_ * max_pages_seq + n_slots_);       // more could never be referenced
    if (surplus) {
        const long l_all = (long) n_slots_ * lps + headroom;
        const long l_room = (long) ((budget - (double) G * n_global) / n_local);
        L = std::max(L, std::min(l_all, l_room));
    }
    *local = L, *global = G;
}

// A mix of context lengths: "2048:120,32768:8" = 120 contexts of 2,048 positions and 8 of 32,768 held at the same time.
struct MuseKvMix {
    std::vector<std::pair<long, long>> item;      // (positions, contexts)
    static MuseKvMix parse(const std::string & s) {
        MuseKvMix m;
        size_t at = 0;
        while (at < s.size()) {
            size_t e = s.find(',', at);
            if (e == std::string::npos) e = s.size();
            const std::string t = s.substr(at, e - at);
            const size_t c = t.find(':');
            const long len = atol(t.c_str()), n = c == std::string::npos ? 1 : atol(t.c_str() + c + 1);
            if (len > 0 && n > 0) m.item.push_back({len, n});
            at = e + 1;
        }
        return m;
    }
};

// Start-up automatic split. Pages the mix needs at once: Local = every context's window (or all of it when shorter)
// + a step's headroom, Global = every position + one spare page per context (a private copy of a shared last page).
// If the mix fits the budget, the rest is divided in the proportion of the two needs (room for the same mix, scaled);
// if it does not fit, both are scaled down in that proportion. Caps as in the fixed split. With a mix of one length
// this is the fixed split's rule ("as many sequences of that length as possible") up to rounding.
inline bool muse_kv_split_auto(const MuseKvSplitIn & in, const MuseKvMix & mix, long * local, long * global) {
    if (mix.item.empty() || in.n_local <= 0 || in.n_global <= 0) return false;
    const long lps = in.lps(), headroom = in.headroom();
    double l_need = 0, g_need = 0;
    for (const auto & it : mix.item) {
        const long pages = std::min((it.first + in.page_len - 1) / in.page_len, in.max_pages_seq());
        l_need += (double) it.second * (double) std::min(lps, pages);
        g_need += (double) it.second * (double) (pages + 1);
    }
    const double budget = (double) in.pages * (in.n_local + in.n_global) - (double) headroom * in.n_local;
    if (budget <= 0 || l_need <= 0 || g_need <= 0) return false;
    const double f = budget / (l_need * in.n_local + g_need * in.n_global);
    const long l_cap = (long) in.n_slots * lps + headroom, g_cap = (long) in.n_slots * in.max_pages_seq() + in.n_slots;
    long L = std::min((long) (l_need * f) + headroom, l_cap), G = std::min((long) (g_need * f), g_cap);
    // what one pool cannot use (its cap) goes to the other
    const double total = (double) in.pages * (in.n_local + in.n_global);
    if (L == l_cap) G = std::min(g_cap, (long) ((total - (double) L * in.n_local) / in.n_global));
    else if (G == g_cap) L = std::min(l_cap, (long) ((total - (double) G * in.n_global) / in.n_local));
    *local = std::max(1L, L), *global = std::max(1L, G);
    return true;
}

// Size of the shared arena in chunks (a chunk = one Local page). Without the cap: the whole budget. With it
// (HOUSHO_MUSE_KV_SHARED_CAP=1, default off): at most what the two pools could ever reference together, the same two
// caps the fixed split applies (Global: every slot at its maximum length + one spare page each; Local: every slot's
// window + a step's headroom). A budget larger than that is then not allocated, as with the fixed split.
inline long muse_kv_arena_chunks(const MuseKvSplitIn & in, bool cap) {
    const long sub = in.n_local / in.n_global;
    long chunks = in.pages * (in.n_local + in.n_global) / in.n_local;
    if (cap) {
        const long g_cap = (long) in.n_slots * in.max_pages_seq() + in.n_slots, l_cap = (long) in.n_slots * in.lps() + in.headroom();
        chunks = std::min(chunks, (g_cap + sub - 1) / sub + l_cap);
    }
    return std::max(1L, chunks);
}

// One physical allocator for both pools. A chunk is the larger page (Local); client c cuts a chunk into sub(c) pages
// of its own (Global: 3, Local: 1). The arena only records who has which chunk; the page managers keep their pages,
// reference counts, tiers and events exactly as with a pool of their own, and hand a chunk back only when all of its
// pages are on their free list (so after every event that guarded any of them has completed).
class KvArena {
  public:
    static constexpr int kClients = 2;      // 0: Global, 1: Local (as everywhere in the Muse code)
    KvArena(int n_chunks, int sub_global, int sub_local) : owner_((size_t) n_chunks, -1), last_((size_t) n_chunks, -1) {
        sub_[0] = sub_global, sub_[1] = sub_local;
        for (int c = n_chunks - 1; c >= 0; --c) free_.push_back(c);
    }
    int chunks() const { return (int) owner_.size(); }
    int chunks_free() const { return (int) free_.size(); }
    int sub(int client) const { return sub_[client]; }
    int owned(int client) const { return owned_[client]; }
    int owner(int chunk) const { return owner_[(size_t) chunk]; }
    // Minimum reservation: chunks the OTHER client can never take from this one (it may still be using fewer).
    void set_min(int client, int chunks) { min_[client] = std::max(0, chunks); }
    int min(int client) const { return min_[client]; }
    // Held for one step: chunks the other client must leave free until the hold is lifted (see MuseGpu::decode).
    void set_hold(int client, int chunks) { hold_[client] = std::max(0, chunks); }
    // Chunks `client` could take now: the free ones less what is set aside for the other client.
    int grantable(int client) const {
        const int o = 1 - client;
        return std::max(0, (int) free_.size() - std::max(0, min_[o] - owned_[o]) - hold_[o]);
    }
    int take(int client) {                  // a chunk, or -1
        if (grantable(client) <= 0) { ++refused_[client]; return -1; }
        const int c = free_.back();
        free_.pop_back();
        owner_[(size_t) c] = client;
        ++owned_[client], ++takes_[client];
        if (last_[(size_t) c] >= 0 && last_[(size_t) c] != client) ++moved_[client];      // it was the other pool's before
        owned_max_[client] = std::max(owned_max_[client], owned_[client]);
        free_min_ = free_min_ < 0 ? (int) free_.size() : std::min(free_min_, (int) free_.size());
        return c;
    }
    void give(int client, int chunk) {
        if (chunk < 0 || chunk >= chunks() || owner_[(size_t) chunk] != client) throw std::logic_error("kv arena: chunk " + std::to_string(chunk) + " given back by a pool that does not have it");
        owner_[(size_t) chunk] = -1, last_[(size_t) chunk] = client;
        --owned_[client], ++gives_[client];
        free_.push_back(chunk);
    }
    long takes(int client) const { return takes_[client]; }
    long gives(int client) const { return gives_[client]; }
    long moved_to(int client) const { return moved_[client]; }      // chunks taken that the other pool had used last
    long refused(int client) const { return refused_[client]; }
    int owned_max(int client) const { return owned_max_[client]; }
    int free_min() const { return free_min_; }
    // Host time spent in the allocator's own work (take / give and the page managers' chunk bookkeeping).
    double seconds = 0;
    struct Timer {
        KvArena * a;
        std::chrono::steady_clock::time_point t0;
        explicit Timer(KvArena * arena) : a(arena), t0(std::chrono::steady_clock::now()) {}
        ~Timer() { if (a) a->seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    };
    void check() const {                    // throws std::logic_error
        std::vector<char> seen(owner_.size(), 0);
        int n[kClients] = {0, 0};
        for (int c : free_) {
            if (c < 0 || c >= chunks() || seen[(size_t) c]++) throw std::logic_error("kv arena: chunk " + std::to_string(c) + " is free twice or out of range");
            if (owner_[(size_t) c] != -1) throw std::logic_error("kv arena: chunk " + std::to_string(c) + " is free and owned");
        }
        for (int c = 0; c < chunks(); ++c) {
            if (owner_[(size_t) c] >= 0) ++n[owner_[(size_t) c]];
            else if (!seen[(size_t) c]) throw std::logic_error("kv arena: chunk " + std::to_string(c) + " is lost");
        }
        for (int k = 0; k < kClients; ++k)
            if (n[k] != owned_[k]) throw std::logic_error("kv arena: owned count of pool " + std::to_string(k) + " is wrong");
    }

  private:
    std::vector<int> owner_, last_, free_;
    int sub_[kClients] = {1, 1}, owned_[kClients] = {0, 0}, min_[kClients] = {0, 0}, hold_[kClients] = {0, 0}, owned_max_[kClients] = {0, 0};
    long takes_[kClients] = {0, 0}, gives_[kClients] = {0, 0}, moved_[kClients] = {0, 0}, refused_[kClients] = {0, 0};
    int free_min_ = -1;
};

}  // namespace housho::native
