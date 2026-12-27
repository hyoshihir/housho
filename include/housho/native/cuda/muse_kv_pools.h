// The two page pools of Muse Glimmer on one shared arena (HOUSHO_MUSE_KV_SHARED=1, default off): what the GPU engine
// (cuda/muse_model.cu) and the CPU scripted engine's page model (inference/engine_mock.cpp) both need, in one place.
// No CUDA call here. See docs/muse-kv-dynamic-alloc.md and housho/native/kv_arena.h.
#pragma once

#include "housho/native/cuda/kv.h"
#include "housho/native/kv_arena.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace housho::native::cuda {

// Admission of a step for both pools together. Each pool first uses what it has itself (free pages, pages being
// freed, pages that evicting other sequences frees); what is still missing comes from the arena in whole chunks.
// The step fits when the arena can grant both shortfalls at once and neither grant enters the other's reservation.
struct MuseKvJoint {
    bool fits = false, len_ok = true;
    int chunks_global = 0, chunks_local = 0;        // chunks each pool will take from the arena at most
    bool short_global = false, short_local = false; // which pool could not be served (for the refusal counters)
};
inline MuseKvJoint muse_kv_joint(const KvManager & g, const KvManager & l, const KvArena & a, const std::vector<int> & slots, const std::vector<int> & new_positions) {
    MuseKvJoint j;
    j.len_ok = g.step_len_ok(slots, new_positions) && l.step_len_ok(slots, new_positions);
    const int sg = g.step_need(slots, new_positions) - g.pages_own_avail(slots), sl = l.step_need(slots, new_positions) - l.pages_own_avail(slots);
    j.chunks_global = sg > 0 ? (sg + a.sub(0) - 1) / a.sub(0) : 0;
    j.chunks_local = sl > 0 ? (sl + a.sub(1) - 1) / a.sub(1) : 0;
    j.short_global = j.chunks_global > a.grantable(0), j.short_local = j.chunks_local > a.grantable(1);
    if (!j.short_global && !j.short_local && j.chunks_global + j.chunks_local > a.chunks_free()) {
        // each alone could be served, both together not: the pool that asks for more bytes is named
        (j.chunks_global >= j.chunks_local ? j.short_global : j.short_local) = true;
    }
    j.fits = j.len_ok && !j.short_global && !j.short_local;
    return j;
}

// Pages of 64 positions of a NEW short context that can still be appended (what Engine::kv_free_positions() reports):
// each costs one Global and one Local page, 1 + 3 arena units of the 3 a chunk has; the Global pool's own holes count
// as units too. A long context costs less per position (its Local need stops at the window), so this is a lower bound.
inline int muse_kv_shared_pages_free(const KvManager & g, const KvManager & l, const KvArena & a) {
    const long units = (long) a.chunks_free() * a.sub(0) + (g.pages_owned() - g.pages_in_use()) + g.pages_reclaimable() + (long) (l.pages_owned() - l.pages_in_use() + l.pages_reclaimable()) * a.sub(0);
    return (int) (units / (a.sub(0) + 1));
}

// Fragmentation of the arena: pages that are free but cannot serve the other pool because their chunk is partly in
// use (only a pool with several pages per chunk has any), as a share of the pages that pool has.
inline double muse_kv_frag(const KvManager & g) {
    const int owned = g.pages_owned();
    return owned > 0 ? (double) (owned - g.pages_in_use()) / (double) owned : 0.0;
}

// Counters of the fit checks and the fit check itself, for one or two pools with or without an arena (the GPU engine
// and the CPU page model ask the same code). Counting only: nothing reads these to decide anything.
struct MuseKvWatch {
    long fit_refused[3] = {0, 0, 0};    // steps refused: global only (local had room), local only (global had room), both
    int free_min[2] = {-1, -1};         // fewest free pages seen at a fit check: global, local
    int use_max[2] = {0, 0};            // most GPU pages in use seen at a fit check: global, local
    size_t use_max_bytes = 0;           // most bytes in use in both pools together, at a fit check
    double mgmt_s = 0;                  // host time of the page bookkeeping (fit checks; the callers add begin / use / append / trim)
    long fit_checks = 0;
    double frag_max = 0;                // arena: largest share of the global pool's pages that were holes, at a fit check
    long holes_max = 0;
    size_t byte_scale = 1;              // CPU page model only: its rows are narrower than the model's by this factor
    bool step_fits(const KvManager * kv, const KvManager * kvl, const KvArena * arena, const std::vector<int> & slots, const std::vector<int> & new_positions) {
        const auto t0 = std::chrono::steady_clock::now();
        bool g, l;
        if (arena) {
            const MuseKvJoint j = muse_kv_joint(*kv, *kvl, *arena, slots, new_positions);
            g = !j.short_global && j.len_ok, l = !j.short_local && j.len_ok;
            frag_max = std::max(frag_max, muse_kv_frag(*kv)), holes_max = std::max(holes_max, (long) (kv->pages_owned() - kv->pages_in_use()));
        } else {
            g = kv->step_fits(slots, new_positions), l = !kvl || kvl->step_fits(slots, new_positions);
        }
        if (!g || !l) fit_refused[!g && !l ? 2 : !g ? 0 : 1]++;
        const int fg = arena ? (kv->pages_owned() - kv->pages_in_use()) + arena->grantable(0) * arena->sub(0) : kv->pages_total() - kv->pages_in_use() + kv->pages_reclaimable();
        if (free_min[0] < 0 || fg < free_min[0]) free_min[0] = fg;
        size_t bytes = (size_t) kv->pages_in_use() * kv->page_bytes();
        use_max[0] = std::max(use_max[0], kv->pages_in_use());
        if (kvl) {
            const int fl = arena ? arena->grantable(1) : kvl->pages_total() - kvl->pages_in_use() + kvl->pages_reclaimable();
            if (free_min[1] < 0 || fl < free_min[1]) free_min[1] = fl;
            use_max[1] = std::max(use_max[1], kvl->pages_in_use());
            bytes += (size_t) kvl->pages_in_use() * kvl->page_bytes();
        }
        use_max_bytes = std::max(use_max_bytes, bytes);
        mgmt_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ++fit_checks;
        return g && l;
    }
    // the fields every report of a pool carries after its own (i: 0 global, 1 local)
    std::string pool_json(int i, const KvManager & k) const {
        char b[300];
        snprintf(b, sizeof b, ",\"fit_refused_this_pool_only\":%ld,\"fit_refused_both_pools\":%ld,\"pages_free_min_at_fit_checks\":%d,\"gpu_pages_in_use_max_at_fit_checks\":%d,\"pages_owned\":%d",
                 fit_refused[i], fit_refused[2], free_min[i], use_max[i], k.pages_owned());
        return b;
    }
    std::string tail_json(const KvArena * arena, size_t chunk_bytes) const;
};

inline std::string muse_kv_arena_json(const KvArena & a, size_t chunk_bytes, double frag_max, long holes_max) {
    char b[900];
    snprintf(b, sizeof b, "{\"chunks\":%d,\"chunk_bytes\":%zu,\"chunks_free\":%d,\"chunks_free_min\":%d,\"chunks_global\":%d,\"chunks_local\":%d,\"chunks_global_max\":%d,\"chunks_local_max\":%d,"
             "\"min_global\":%d,\"min_local\":%d,\"takes_global\":%ld,\"takes_local\":%ld,\"gives_global\":%ld,\"gives_local\":%ld,\"moved_to_global\":%ld,\"moved_to_local\":%ld,"
             "\"refused_global\":%ld,\"refused_local\":%ld,\"allocator_s\":%.6f,\"global_frag_max\":%.6f,\"global_hole_pages_max\":%ld}",
             a.chunks(), chunk_bytes, a.chunks_free(), a.free_min(), a.owned(0), a.owned(1), a.owned_max(0), a.owned_max(1), a.min(0), a.min(1), a.takes(0), a.takes(1), a.gives(0), a.gives(1),
             a.moved_to(0), a.moved_to(1), a.refused(0), a.refused(1), a.seconds, frag_max, holes_max);
    return b;
}

inline std::string MuseKvWatch::tail_json(const KvArena * arena, size_t chunk_bytes) const {
    // both pools: bytes in use at the fit check where their sum was largest; host time of the page bookkeeping
    char b[200];
    snprintf(b, sizeof b, ",\"gpu_bytes_in_use_max_at_fit_checks\":%zu,\"kv_mgmt_s\":%.6f,\"kv_fit_checks\":%ld", use_max_bytes * byte_scale, mgmt_s, fit_checks);
    std::string s = b;
    if (arena) s += ",\"arena\":" + muse_kv_arena_json(*arena, chunk_bytes * byte_scale, frag_max, holes_max);
    return s;
}

// One pool's report with the field names of MuseGpu::kv_pools_json (the fields the benchmarks read), for the CPU
// page model. Bytes are scaled to the model's row width.
inline std::string muse_kv_pool_json_basic(const char * name, int i, const KvManager & k, int planes, const MuseKvWatch & w) {
    const KvTierStats & t = k.tier_stats();
    const size_t pb = k.page_bytes() * w.byte_scale;
    const int in_use = k.pages_in_use(), refd = k.pages_referenced(), sh = k.pages_shared_total();
    const long refs = k.refs_total();
    char b[1200];
    snprintf(b, sizeof b, ",\"%s\":{\"layers\":%d,\"page_bytes\":%zu,\"pages_total\":%d,\"pages_free\":%d,\"pages_pending\":%d,\"gpu_pages_in_use\":%d,\"gpu_bytes_in_use\":%zu,"
             "\"pages_referenced\":%d,\"pages_shared\":%d,\"pages_private\":%d,\"references\":%ld,\"bytes_saved_by_sharing\":%zu,\"copies_on_write\":%ld,"
             "\"evictions\":%ld,\"restores\":%ld,\"auto_evictions\":%ld,\"pages_to_host\":%ld,\"pages_to_gpu\":%ld,\"bytes_to_host\":%zu,\"bytes_to_gpu\":%zu,\"host_pages_in_use\":%d",
             name, planes, pb, k.pages_total(), k.pages_free(), k.pages_pending(), in_use, (size_t) in_use * pb, refd, sh, refd - sh, refs, (size_t) (refs - refd) * pb, k.copies_on_write(),
             t.evictions, t.restores, t.auto_evictions, t.pages_to_host, t.pages_to_gpu, t.bytes_to_host * w.byte_scale, t.bytes_to_gpu * w.byte_scale, t.host_pages_in_use);
    return std::string(b) + w.pool_json(i, k) + "}";
}

}  // namespace housho::native::cuda
