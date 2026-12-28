#!/usr/bin/env python3
"""Mixed-context K/V workload (hier_bench --mode kvmix): scenarios, arms, CPU sweep and the summary table.

  kvmix.py sweep <hier_bench_mock> <model.gguf> <out-dir> [--budgets 8,12,..] [--scenarios a,b] [--arms a,b] [--reps N]
        runs the scenarios on the CPU page model (scripted engine): which steps fit, which pool refuses, what moves.
        Times of these rows are NOT measurements of the engine.
  kvmix.py identity <dir> [<dir> ...] > identity.csv
        answer identity, a table of its own: per-context reply hashes between arms, contexts compared / different /
        without a counterpart (refused in one of the two arms).
  kvmix.py summarize <dir> [<dir> ...] > table.csv
        one row per <scenario>__<arm>__b<budget>__r<rep>.json; GPU rows take temperature, clock, power and
        memory.used from the <same name>.gpu.csv a slot script writes. A value that does not exist is an empty cell.

Protocol: benchmarks/coop/PROTOCOL-kvalloc.md. Synthetic workload: not Terminal-Bench, never pooled with real agents.
"""
import csv, glob, json, os, subprocess, sys

# positions:contexts per wave; waves separated by ';' (the next wave starts when half of the current one has ended)
SCENARIOS = {
    "many_short": "2048:64,8192:4,16384:2,32768:1,65536:1",
    "few_long": "2048:4,8192:2,16384:2,32768:2,65536:2",
    "shift": "2048:48;32768:3,65536:1;2048:40,8192:2",
    "shift_extreme": "2048:56;32768:6;2048:56",      # each phase alone needs most of an 8 GiB budget, in opposite pools
    "known_120x2k_8x32k": "2048:120,32768:8",
    "short_only": "2048:96",
}
# arm -> (environment, extra arguments)
ARMS = {
    "fixed_default": ({}, []),
    "fixed_ref16k": ({"HOUSHO_MUSE_KV_REF_CTX": "16384"}, []),
    "auto": ({}, ["--declare-mix"]),
    "auto_stale": ({"HOUSHO_MUSE_KV_SPLIT_AUTO": "2048:48"}, []),      # scenario shift: the mix of its first wave only
    "dynamic": ({"HOUSHO_MUSE_KV_SHARED": "1"}, []),
    "dynamic_cap": ({"HOUSHO_MUSE_KV_SHARED": "1", "HOUSHO_MUSE_KV_SHARED_CAP": "1"}, []),      # arena no larger than both pools could reference
    "dynamic_affinity": ({"HOUSHO_MUSE_KV_SHARED": "1", "HOUSHO_MUSE_KV_SHARED_AFFINITY": "1"}, []),
}
SWITCHES = ["HOUSHO_MUSE_KV_SHARED_CAP", "HOUSHO_MUSE_KV_REF_CTX", "HOUSHO_MUSE_KV_SPLIT_SURPLUS", "HOUSHO_MUSE_KV_SPLIT_AUTO", "HOUSHO_MUSE_KV_SHARED", "HOUSHO_MUSE_KV_SHARED_AFFINITY", "HOUSHO_KV_HOST_GIB"]


def sweep(argv):
    binary, model, out = argv[0], argv[1], argv[2]
    opt = dict(zip(argv[3::2], argv[4::2]))
    budgets = opt.get("--budgets", "8,12,16,24,32,48").split(",")
    scen = opt.get("--scenarios", "many_short,few_long,shift").split(",")
    arms = opt.get("--arms", ",".join(a for a in ARMS if a not in ("auto_stale", "dynamic_cap"))).split(",")
    reps = int(opt.get("--reps", "1"))
    host = opt.get("--host-gib", "")
    material = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "material.txt")
    os.makedirs(out, exist_ok=True)
    for s in scen:
        for b in budgets:
            for a in arms:
                for r in range(1, reps + 1):
                    env = dict(os.environ)
                    for k in SWITCHES:
                        env.pop(k, None)
                    env.update(ARMS[a][0])
                    env.update({"HOUSHO_MOCK_KV_MUSE_GIB": b, "HOUSHO_MOCK_STEP_MS": opt.get("--step-ms", "5"), "HOUSHO_NATIVE_BATCH": "1024", "HOUSHO_DECODE_BATCH": "128"})
                    if host:
                        env["HOUSHO_KV_HOST_GIB"] = host
                    tag = "%s__%s__b%s__r%d" % (s, a, b, r)
                    cmd = [binary, model, "--material", material, "--mode", "kvmix", "--waves", SCENARIOS[s], "--max-tokens", "128", "--deadline", "600", "--out", os.path.join(out, tag + ".json")] + ARMS[a][1]
                    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    line = [l for l in p.stdout.splitlines() if l.startswith("KVMIX contexts")]
                    print(tag, "|", line[0][:150] if line else "NO RESULT (exit %d) %s" % (p.returncode, p.stderr[-300:]), flush=True)


COLS = ["engine", "scenario", "arm", "budget_gib", "host_tier_gib", "rep", "contexts", "completed", "refused", "refused_kv_full", "steps_refused_global_only", "steps_refused_local_only", "steps_refused_both",
        "generated_tokens", "generated_tok_s_wall", "wall_s", "ttft_p95_s", "wait_mean_s", "wait_p95_s", "mem_defers", "prompt_rows",
        "global_kv_in_use_max_gb", "local_kv_in_use_max_gb", "total_kv_in_use_peak_of_sum_gb", "reserved_vram_peak_mib", "global_capacity_pages", "local_capacity_pages", "kv_reserved_arithmetic_gb",
        "frag_global_holes_max_share", "frag_global_hole_pages_max", "evicted_to_host_gb", "kv_mgmt_s", "arena_allocator_s", "sched_plan_s", "chunks_moved_to_global", "chunks_moved_to_local",
        "gpu_temp_start_c", "gpu_temp_min_c", "gpu_temp_max_c", "gpu_clock_mean_mhz", "gpu_clock_min_mhz", "gpu_power_mean_w", "replies_hash", "file"]


def row_of(path):
    j = json.load(open(path))
    if j.get("mode") != "kvmix":
        return None
    name = os.path.basename(path)[:-5]
    parts = name.split("__")
    kv = j.get("kv_pools", {})
    g, l, a = kv.get("global", {}), kv.get("local", {}), kv.get("arena")
    r = {c: "" for c in COLS}
    r.update(engine="cpu-page-model" if kv.get("cpu_page_model") else "gpu", scenario=parts[0], arm=parts[1] if len(parts) > 1 else "", file=name,
             budget_gib=parts[2][1:] if len(parts) > 2 else "", rep=parts[3][1:] if len(parts) > 3 else "",
             contexts=j["contexts"], completed=j["completed"], refused=j["refused"], refused_kv_full=j["refused_kv_full"], generated_tokens=j["generated"], wall_s="%.2f" % j["wall_s"],
             mem_defers=j["mem_defers"], prompt_rows=j["prompt_rows_evaluated"], sched_plan_s="%.4f" % j["step_plan_s"], replies_hash="%016x" % int(j["replies_hash"]))
    r["host_tier_gib"] = (j.get("switches", {}).get("HOUSHO_KV_HOST_GIB") or "0")
    gpu = r["engine"] == "gpu"
    if gpu:      # times are measurements only on the GPU
        r["generated_tok_s_wall"] = "%.2f" % j["tok_s_wall"]
        for k_out, k_in in (("ttft_p95_s", "ttft_p95_s"), ("wait_mean_s", "wait_mean_s"), ("wait_p95_s", "wait_p95_s")):
            if k_in in j:
                r[k_out] = "%.3f" % j[k_in]
    if g:
        r["steps_refused_global_only"], r["steps_refused_local_only"], r["steps_refused_both"] = g.get("fit_refused_this_pool_only", ""), l.get("fit_refused_this_pool_only", ""), g.get("fit_refused_both_pools", "")
        r["global_kv_in_use_max_gb"] = "%.3f" % (g.get("gpu_pages_in_use_max_at_fit_checks", 0) * g["page_bytes"] / 1e9)
        r["local_kv_in_use_max_gb"] = "%.3f" % (l.get("gpu_pages_in_use_max_at_fit_checks", 0) * l["page_bytes"] / 1e9)
        r["total_kv_in_use_peak_of_sum_gb"] = "%.3f" % (kv.get("gpu_bytes_in_use_max_at_fit_checks", 0) / 1e9)
        r["evicted_to_host_gb"] = "%.3f" % ((g.get("bytes_to_host", 0) + l.get("bytes_to_host", 0)) / 1e9)
        r["kv_mgmt_s"] = "%.4f" % kv.get("kv_mgmt_s", 0)
        if not a:
            r["global_capacity_pages"], r["local_capacity_pages"] = g["pages_total"], l["pages_total"]
            r["kv_reserved_arithmetic_gb"] = "%.3f" % ((g["pages_total"] * g["page_bytes"] + l["pages_total"] * l["page_bytes"]) / 1e9)      # pool sizes x page bytes: arithmetic, not memory.used
        else:
            r["kv_reserved_arithmetic_gb"] = "%.3f" % (a["chunks"] * a["chunk_bytes"] / 1e9)
    if a:
        r["frag_global_holes_max_share"], r["frag_global_hole_pages_max"] = "%.4f" % a["global_frag_max"], a["global_hole_pages_max"]
        r["arena_allocator_s"], r["chunks_moved_to_global"], r["chunks_moved_to_local"] = "%.4f" % a["allocator_s"], a["moved_to_global"], a["moved_to_local"]
    gc = path[:-5] + ".gpu.csv"
    if gpu and os.path.exists(gc):
        rows = [[x.strip() for x in ln.split(",")] for ln in open(gc) if ln.count(",") >= 6]
        if rows:
            r["reserved_vram_peak_mib"] = "%.0f" % max(float(x[6]) for x in rows)
            r["gpu_temp_start_c"] = "%.0f" % float(rows[0][1])      # first sample: the temperature the run started from
            load = [x for x in rows if float(x[4]) >= 50] or rows
            t, ck, pw = [float(x[1]) for x in load], [float(x[2]) for x in load], [float(x[3]) for x in load]
            r.update(gpu_temp_min_c="%.0f" % min(t), gpu_temp_max_c="%.0f" % max(t), gpu_clock_mean_mhz="%.0f" % (sum(ck) / len(ck)), gpu_clock_min_mhz="%.0f" % min(ck), gpu_power_mean_w="%.0f" % (sum(pw) / len(pw)))
    return r


def summarize(dirs):
    w = csv.DictWriter(sys.stdout, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            r = row_of(f)
            if r:
                w.writerow(r)


ICOLS = ["engine", "scenario", "budget_gib", "rep", "sampling", "reference_arm", "arm", "contexts", "completed_reference", "completed_arm", "compared", "different", "no_counterpart"]


def identity(dirs):
    """Answer identity, kept apart from capacity: per-context reply hashes of every arm against every FIXED arm of the
    same scenario / budget / repetition, and over the contexts that completed in ALL arms of that cell. A context
    refused in one of the two arms has no counterpart and is counted as such, not as equal."""
    cells = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            j = json.load(open(f))
            parts = os.path.basename(f)[:-5].split("__")
            if j.get("mode") != "kvmix" or len(parts) < 4:
                continue
            ok = {c["id"]: c["reply_hash"] for c in j["contexts_detail"] if c["reason"] not in ("error", "cancelled")}
            key = ("cpu-page-model" if j.get("kv_pools", {}).get("cpu_page_model") else "gpu", parts[0], parts[2][1:], parts[3][1:], "greedy" if j.get("greedy") else "official")
            cells.setdefault(key, {})[parts[1]] = (j["contexts"], ok)
    w = csv.DictWriter(sys.stdout, fieldnames=ICOLS, lineterminator="\n")
    w.writeheader()
    for key in sorted(cells):
        arms = cells[key]
        base = dict(zip(ICOLS[:5], key))
        for ref in [a for a in arms if a.startswith("fixed")]:
            for a in arms:
                if a == ref:
                    continue
                n, x = arms[ref]
                y = arms[a][1]
                both = set(x) & set(y)
                w.writerow(dict(base, reference_arm=ref, arm=a, contexts=n, completed_reference=len(x), completed_arm=len(y), compared=len(both),
                                different=sum(x[k] != y[k] for k in both), no_counterpart=n - len(both)))
        if len(arms) > 1:
            n = next(iter(arms.values()))[0]
            every = set.intersection(*[set(v[1]) for v in arms.values()])
            diff = sum(len({v[1][k] for v in arms.values()}) > 1 for k in every)
            w.writerow(dict(base, reference_arm="(all arms)", arm="+".join(sorted(arms)), contexts=n, completed_reference="", completed_arm="", compared=len(every), different=diff, no_counterpart=n - len(every)))


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "sweep":
        sweep(sys.argv[2:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "identity":
        identity(sys.argv[2:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "summarize":
        summarize(sys.argv[2:])
    else:
        sys.exit(__doc__)
