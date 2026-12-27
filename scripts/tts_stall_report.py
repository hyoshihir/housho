#!/usr/bin/env python3
"""Aggregates of the stall comparison (docs/test-time-scaling-protocol.md, addendum 4): arms SA..SF = the owner's arms
A..F of 2026-12-28 (NOT the arms A..D / C2 of addenda 3-3d).

    scripts/tts_stall_report.py [results/tts/gpu] [--out results/tts/stall]

Reads slot.json (conditions and the arms' own records, no text) and trials.csv (the reward Harbor recorded, the
server's ledger sums) of the slots `tts_S*`. It never opens a verifier directory, a test log, a session trace or a
task statement. The three budget conditions are never put in one table. A trial without a reward is MISSING; a
counter that was not recorded is blank and is left out of sums (the number of trials it is known for is printed)."""
import argparse, csv, glob, json, os, statistics, sys, tomllib

ARMS = {"SA": "SA rebuild at a stall (owner's A)", "SB": "SB notice appended (owner's B)", "SC": "SC strategy change, same agent (owner's C)",
        "SD": "SD fork into 2 at the stall (owner's D)", "SE": "SE fork into 4 at the stall (owner's E)", "SF": "SF return to the last progress (owner's F)"}
BUDGETS = {"wall": "Equal wall clock", "token": "Equal generated tokens", "gpu": "Equal attributed GPU seconds"}
NOTE = ("PRELIMINARY: development tasks (six pilot tasks), 6 trials per slot, one slot per arm and seed. No ranking follows from single runs; a small "
        "sample that shows no difference is NOT evidence that the arms are equally capable; speed is not ability.")
TB2 = os.path.expanduser(os.environ.get("TB2", "~/git/housho-ext/tb2/terminal-bench"))


def fnum(v):
    return None if v in (None, "") else float(v)


def difficulty(task):
    try:
        return tomllib.load(open(os.path.join(TB2, task, "task.toml"), "rb")).get("metadata", {}).get("difficulty")   # declared metadata only
    except Exception:
        return None


def load(root):
    slots, trials = [], []
    for d in sorted(glob.glob(os.path.join(root, "tts_S*"))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json")))
            rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        except Exception:
            continue
        if str(slot.get("arm5")) not in ARMS or slot.get("superseded"):
            continue
        slots.append(slot)
        own = {a["trial"]: a for a in slot.get("trials") or []}
        for r in rows:
            a = own.get(r["trial"]) or {}
            tot, bud = a.get("totals") or {}, a.get("budget") or {}
            ss = a.get("sessions") or []
            s0 = ss[0] if ss else {}
            final = s0.get("counters") == "final"
            sc = (s0.get("stall_cost") or {}) if final else {}
            fk = s0.get("fork") or {}
            led = fk.get("ledger") or {}
            reward = fnum(r.get("reward"))
            g = lambda k: sc.get(k) if final else None
            t = {"slot": slot["slot"], "budget": slot["budget"], "seed": slot["seed"], "arm": str(slot["arm5"]), "task": r["task"], "difficulty": difficulty(r["task"]),
                 "reward": reward, "solved": None if reward is None else int(reward >= 1), "exception": r.get("exception") or "",
                 "final_status": a.get("final_status"), "stopped_by": s0.get("stopped_by"), "wall_used_s": bud.get("wall_used_s"),
                 "generated": tot.get("generated_tokens"), "prompt_rows": tot.get("prompt_rows"), "gpu_row_share_s": tot.get("gpu_row_share_s"),
                 "counters_final": int(final), "stop_grace_s": s0.get("stop_grace_s"),
                 # stalls (the session's own counters: blank when not final)
                 "stalls": g("stalls"), "stall_turns": g("turns"), "stall_gpu_s": g("gpu_s"), "stall_generated": g("generated"), "stall_prompt": g("prompt"),
                 "recovered": g("recovered"), "not_recovered": g("not_recovered"), "open": g("open"),
                 "appends": g("appends"), "rebuilds_stall": g("rebuilds_stall"), "strategy": g("strategy"), "rewinds": g("rewinds"), "rewind_no_snapshot": g("rewind_no_snapshot"),
                 "rewind_dropped": g("rewind_dropped"), "forks": g("forks"), "fork_branches": g("fork_branches"), "fork_adopted": g("fork_adopted"), "fork_passed": g("fork_passed"),
                 "fork_refused": g("fork_refused"), "refused_why": g("refused_why"),
                 # re-prefill: rows from the server's ledger (complete), attributed GPU seconds from the session (blank when not final)
                 "reprefill_rows": fnum(r.get("led_pf_re_compaction")), "reprefill_gpu_s": g("rebuild_gpu_s"), "reprefill_stall_gpu_s": g("rebuild_stall_gpu_s"),
                 # forks: the server's ledger (complete also for a stopped session)
                 "fork_ledger_branches": led.get("branches") if fk else (0 if final or s0 else None), "fork_generated": led.get("generated_tokens") if fk else 0,
                 "fork_prefill": led.get("prefill_tokens") if fk else 0, "fork_gpu_s": led.get("gpu_row_share_s") if fk else 0, "fork_inherited": led.get("fork_inherited_tokens") if fk else 0,
                 "fork_wasted_generated": fk.get("wasted_generated") if fk and final else (0 if not fk else None), "fork_wasted_gpu_s": fk.get("wasted_gpu_s") if fk and final else (0 if not fk else None),
                 "sandbox_ops_failed": (a.get("sandbox_ops") or {}).get("failed")}
            trials.append(t)
    return slots, trials


def sm(ts, k):
    xs = [t[k] for t in ts if t.get(k) is not None]
    return sum(xs) if xs else None


def known(ts, k):
    return sum(1 for t in ts if t.get(k) is not None)


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * p / 100
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 1)


def agg(slots, trials, budget):
    out = {}
    for arm in ARMS:
        ss = [s for s in slots if s["budget"] == budget and str(s["arm5"]) == arm]
        ts = [t for t in trials if t["budget"] == budget and t["arm"] == arm]
        if not ss:
            continue
        att = [t for t in ts if t["solved"] is not None]
        sol = [t for t in att if t["solved"]]
        seeds = sorted({s["seed"] for s in ss})
        per_seed = {sd: [sum(t["solved"] for t in att if t["seed"] == sd), sum(1 for t in att if t["seed"] == sd)] for sd in seeds}
        dev_h = sum(s["slot_wall_s"] for s in ss) / 3600
        gpu = sm(ts, "gpu_row_share_s")
        rates = [v[0] / v[1] for v in per_seed.values() if v[1]]
        o = {"slots": [s["slot"] for s in ss], "seeds": seeds, "repetitions": len(ss), "trials": len(ts), "attempted": len(att), "solved": len(sol), "missing": len(ts) - len(att),
             "missing_trials": [f"{t['task']} (seed {t['seed']})" + (": " + t["exception"] if t["exception"] else "") for t in ts if t["solved"] is None],
             "solved_by_seed": per_seed, "rate": round(len(sol) / len(att), 3) if att else None, "rate_range": [round(min(rates), 3), round(max(rates), 3)] if rates else None,
             "by_task": {k: [sum(t["solved"] for t in att if t["task"] == k), sum(1 for t in att if t["task"] == k)] for k in sorted({t["task"] for t in ts})},
             "by_difficulty": {d: [sum(t["solved"] for t in att if t["difficulty"] == d), sum(1 for t in att if t["difficulty"] == d)] for d in ("medium", "hard")},
             "device_hours": round(dev_h, 3), "solved_per_device_hour": round(len(sol) / dev_h, 2) if dev_h and att else None,
             "attributed_gpu_hours": None if gpu is None else round(gpu / 3600, 3), "solved_per_attributed_gpu_hour": round(len(sol) / (gpu / 3600), 2) if gpu and att else None,
             "generated_total": sm(ts, "generated"), "prompt_rows_total": sm(ts, "prompt_rows"),
             "generated_per_solved_trial": round(sm(sol, "generated") / len(sol)) if sol and sm(sol, "generated") is not None else None,
             "generated_total_per_solved": round(sm(ts, "generated") / len(sol)) if sol and sm(ts, "generated") is not None else None,
             "completion_s_solved_p50": pct([t["wall_used_s"] for t in sol if t["wall_used_s"] is not None], 50),
             "completion_s_solved_p95": pct([t["wall_used_s"] for t in sol if t["wall_used_s"] is not None], 95),
             "end_s_all_p50": pct([t["wall_used_s"] for t in ts if t["wall_used_s"] is not None], 50), "end_s_all_p95": pct([t["wall_used_s"] for t in ts if t["wall_used_s"] is not None], 95),
             "ended": {k: sum(1 for t in ts if str(t["final_status"]) == k) for k in sorted({str(t["final_status"]) for t in ts})},
             "counters_final": sum(t["counters_final"] for t in ts),
             "stalls": sm(ts, "stalls"), "trials_with_stall": sum(1 for t in ts if t["stalls"]), "stall_turns": sm(ts, "stall_turns"),
             "stall_gpu_s": None if sm(ts, "stall_gpu_s") is None else round(sm(ts, "stall_gpu_s"), 1), "stall_generated": sm(ts, "stall_generated"),
             "stall_gpu_share": round(sm(ts, "stall_gpu_s") / sm([t for t in ts if t["stall_gpu_s"] is not None], "gpu_row_share_s"), 3) if sm(ts, "stall_gpu_s") is not None and sm([t for t in ts if t["stall_gpu_s"] is not None], "gpu_row_share_s") else None,
             "answered": {k: sm(ts, k) for k in ("rebuilds_stall", "appends", "strategy", "forks", "rewinds")},
             "recovered": sm(ts, "recovered"), "not_recovered": sm(ts, "not_recovered"), "open": sm(ts, "open"),
             "reprefill_rows": sm(ts, "reprefill_rows"), "reprefill_gpu_s": None if sm(ts, "reprefill_gpu_s") is None else round(sm(ts, "reprefill_gpu_s"), 1),
             "reprefill_stall_gpu_s": None if sm(ts, "reprefill_stall_gpu_s") is None else round(sm(ts, "reprefill_stall_gpu_s"), 1),
             "forks": sm(ts, "forks"), "forks_by_ledger": sum(1 for t in ts if t["fork_ledger_branches"]), "fork_branches": sm(ts, "fork_ledger_branches"),
             "fork_refused": sm(ts, "fork_refused"), "refused_why": sorted({w for t in ts for w in (t["refused_why"] or "").split(",") if w}),
             "fork_generated": sm(ts, "fork_generated"), "fork_prefill": sm(ts, "fork_prefill"), "fork_gpu_s": None if sm(ts, "fork_gpu_s") is None else round(sm(ts, "fork_gpu_s"), 1),
             "fork_wasted_generated": sm(ts, "fork_wasted_generated"), "fork_wasted_known_trials": known(ts, "fork_wasted_generated"),
             "fork_adopted": sm(ts, "fork_adopted"), "fork_passed": sm(ts, "fork_passed"),
             "solved_with_fork": sum(1 for t in sol if t["fork_ledger_branches"]), "solved_without_fork": sum(1 for t in sol if not t["fork_ledger_branches"]),
             "rewinds": sm(ts, "rewinds"), "rewind_no_snapshot": sm(ts, "rewind_no_snapshot"), "rewind_dropped": sm(ts, "rewind_dropped"),
             "sandbox_ops_failed": sm(ts, "sandbox_ops_failed")}
        out[arm] = o
    return out


def cell(v, f="{:,.0f}"):
    return "" if v is None else (f.format(v) if isinstance(v, (int, float)) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="results/tts/gpu")
    ap.add_argument("--out", default="results/tts/stall")
    a = ap.parse_args()
    slots, trials = load(a.root)
    os.makedirs(a.out, exist_ok=True)
    if trials:
        with open(os.path.join(a.out, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trials[0].keys())); w.writeheader(); w.writerows(trials)
    keys = ["slot", "arm5", "budget", "seed", "token_budget", "wall_budget_s", "tasks_at_once", "slot_wall_s", "script_s", "cooldown_s", "run_exit", "source"]
    gk = ["temperature_c_before_cooldown", "temperature_c_start", "temperature_c_max", "temperature_c_mean_steady", "clock_mhz_min", "clock_mhz_mean_load", "power_w_mean_load", "vram_peak_mib"]
    with open(os.path.join(a.out, "slots.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys + gk)
        for s in slots: w.writerow([s.get(k) for k in keys] + [(s.get("gpu") or {}).get(k) for k in gk])
    summary = {"note": NOTE, "slots": len(slots), "trials": len(trials), "script_hours": round(sum(s.get("script_s") or 0 for s in slots) / 3600, 3), "budgets": {}}
    md = ["# Stall comparison (arms SA..SF on six pilot tasks): aggregates", "", NOTE, "",
          "Arms SA..SF are the owner's arms A..F of 2026-12-28. They are NOT the arms A..D / C2 of the earlier stage (results/tts/af).", "",
          f"Slots {len(slots)}, trials {len(trials)}, script time {summary['script_hours']:.2f} h (cool-down included).", ""]
    for b, title in BUDGETS.items():
        tab = agg(slots, trials, b)
        if not tab:
            continue
        summary["budgets"][b] = tab
        md += [f"## {title}", "",
               "| Arm | Repetitions (seeds) | Solved / attempted | by seed | rate, range over seeds | medium | hard | Solved / device h | Solved / attributed GPU h | Generated per solved trial | Generated (all) / solved | Completion s of solved p50 / p95 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, v in tab.items():
            d = v["by_difficulty"]
            md.append(f"| {ARMS[arm]} | {v['repetitions']} ({', '.join(str(s) for s in v['seeds'])}) | {v['solved']} / {v['attempted']} | {', '.join(f'{x[0]}/{x[1]}' for x in v['solved_by_seed'].values())} | "
                      f"{cell(v['rate'], '{:.2f}')}, {cell(v['rate_range'][0], '{:.2f}')}-{cell(v['rate_range'][1], '{:.2f}')} | {d['medium'][0]} / {d['medium'][1]} | {d['hard'][0]} / {d['hard'][1]} | "
                      f"{cell(v['solved_per_device_hour'], '{:.2f}')} | {cell(v['solved_per_attributed_gpu_hour'], '{:.2f}')} | {cell(v['generated_per_solved_trial'])} | {cell(v['generated_total_per_solved'])} | "
                      f"{cell(v['completion_s_solved_p50'])} / {cell(v['completion_s_solved_p95'])} |")
        md += ["", "| Arm | Counters final (trials) | Stalls (trials with one) | GPU s in stalled stretches (share of attributed) | Answered: rebuild / append / strategy / fork / return | Recovered / not / open | "
               "Re-prefill rows | Re-prefill GPU s (after stalls) | Forks (branches) | Fork refused | Fork: generated / prompt rows / GPU s | Not adopted: generated (known for) | Fork yield: adopted / own check passed | Solved with / without fork |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, v in tab.items():
            an = v["answered"]
            md.append(f"| {arm} | {v['counters_final']} of {v['trials']} | {cell(v['stalls'])} ({v['trials_with_stall']}) | {cell(v['stall_gpu_s'])} ({cell(v['stall_gpu_share'], '{:.2f}')}) | "
                      f"{cell(an['rebuilds_stall'])} / {cell(an['appends'])} / {cell(an['strategy'])} / {cell(an['forks'])} / {cell(an['rewinds'])} | "
                      f"{cell(v['recovered'])} / {cell(v['not_recovered'])} / {cell(v['open'])} | {cell(v['reprefill_rows'])} | {cell(v['reprefill_gpu_s'])} ({cell(v['reprefill_stall_gpu_s'])}) | "
                      f"{v['forks_by_ledger']} trials ({cell(v['fork_branches'])}) | {cell(v['fork_refused'])} {','.join(v['refused_why'])} | {cell(v['fork_generated'])} / {cell(v['fork_prefill'])} / {cell(v['fork_gpu_s'])} | "
                      f"{cell(v['fork_wasted_generated'])} ({v['fork_wasted_known_trials']}) | {cell(v['fork_adopted'])} / {cell(v['fork_passed'])} | {v['solved_with_fork']} / {v['solved_without_fork']} |")
        md.append("")
        for arm, v in tab.items():
            md.append(f"* {arm}: by task {v['by_task']}; ended {v['ended']}; missing: {'; '.join(v['missing_trials']) or 'none'}; generated {cell(v['generated_total'])}, prompt rows {cell(v['prompt_rows_total'])}, "
                      f"attributed GPU h {cell(v['attributed_gpu_hours'], '{:.3f}')}, device h {v['device_hours']:.2f}; end of all trials p50 / p95 {cell(v['end_s_all_p50'])} / {cell(v['end_s_all_p95'])} s; "
                      f"failed sandbox operations {cell(v['sandbox_ops_failed'])}" + (f"; returns {cell(v['rewinds'])}, no state to return to {cell(v['rewind_no_snapshot'])}, tokens left behind {cell(v['rewind_dropped'])}" if arm == "SF" else ""))
        md.append("")
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
