#!/usr/bin/env python3
"""Aggregates of stage K-Ia (docs/test-time-scaling-protocol.md, addenda 5, 5a, 5b): arms K1, K3, K4, K4L under equal
wall clock on the 10-task comparison set.

    scripts/tts_k_report.py [results/tts/gpu] [--out results/tts/k]

Reads slot.json (conditions and the sessions' own counters, no text) and trials.csv (the reward Harbor recorded, the
server's ledger sums) of the slots `tts_KIa_*`. It never opens a verifier directory, a test log, a session trace or a
task statement. A trial without a reward is MISSING; a counter that was not returned is blank and left out of sums
(the number of trials it is known for is printed). The two probe tasks are reported apart and enter no rate."""
import argparse, csv, glob, json, os, sys

ARMS = {"K1": "K1 present rule, rebuild", "K3": "K3 present rule, appended notice", "K4": "K4 detector 8 / 6, appended notice", "K4L": "K4L detector 6 / 4 (latch inert), appended notice"}
PRIMARY = [("K1", "K3"), ("K3", "K4"), ("K3", "K4L")]
PROBE = ("dna-assembly", "install-windows-3.11")
NOTE = ("PRELIMINARY: development tasks, one trial per task, arm and seed. The power of the solved count is LOW on this set (registered before the runs: "
        "identical arms pass the count part of the rule in 4.2-7.5 % of cases per comparison, about 12 % for at least one of three; a real lift passes in 27-81 % "
        "depending on its size). A result without a difference is NOT evidence that the arms are equal; speed is not ability.")
SEEDS_REGISTERED = (8101, 8202, 8303)


PATTERN = "tts_KIa_*"          # the slot directories that are tabulated (and checked against the trial registry)

def fnum(v):
    return None if v in (None, "") else float(v)


def turn_account(d):
    """Per task of a slot, from the inference server's ledger (numbers only): turns generated, turns that got a verdict
    (detector arms: `gain` events; other arms: the turns the present rule counted, rebuilt from the counter values at its
    resets), and how the last turn ended."""
    out = {}
    for f in glob.glob(os.path.join(d, "serve", "ledger", "s*.turns.jsonl")):
        try:
            led = json.load(open(f[:-12] + ".json"))
            tr = [json.loads(x) for x in open(f)]
            ev = [json.loads(x) for x in open(f[:-12] + ".events.jsonl")]
        except Exception:
            continue
        main = [t for t in tr if t.get("branch_id") == "a1"]
        out[str(led.get("task_id"))] = {"turns": len(main), "last_stop": main[-1]["stop"] if main else None, "status": led.get("status"),
                                        "gain_events": sum(1 for e in ev if e["event"] == "gain"),
                                        "rule_counted": sum(e.get("turns_since_progress", 0) for e in ev if e["event"] in ("progress", "stall", "end")),
                                        "ended": any(e["event"] == "end" for e in ev),
                                        "end_turn": next((e["turn"] for e in ev if e["event"] == "end"), None),
                                        # present rule's last progress (every arm): the end event's turn minus its turns since progress
                                        "last_progress_turn": next((e["turn"] - e.get("turns_since_progress", 0) for e in ev if e["event"] == "end"), None),
                                        # detector's last turn with the verdict "progress" (K4 / K4L only)
                                        "last_detector_progress_turn": max((e["turn"] for e in ev if e["event"] == "gain" and e.get("verdict") == "progress"), default=None),
                                        # a stall answered by a rebuild: did the notice fit? (the runtime's own test: context + (pending + notice) / 3 > budget)
                                        "stall_rebuild_nofit": sum(1 for e in ev if e["event"] == "stall" and e.get("answered") == "rebuild" and
                                                                   e["context_len"] + (e["pending_chars"] + e["notice_chars"]) // 3 > e["context_budget"]),
                                        "stall_rebuild_fit": sum(1 for e in ev if e["event"] == "stall" and e.get("answered") == "rebuild" and
                                                                 e["context_len"] + (e["pending_chars"] + e["notice_chars"]) // 3 <= e["context_budget"])}
    return out


def load_hits(path):
    """Pattern hits of the contamination search and their rulings (results/tts/k/adjudication.json)."""
    try:
        return {(h["slot"], h["task"]): h for h in json.load(open(path))["hits"]}
    except Exception:
        return {}


OVERRUN_S = 5.0     # budget-strict: container work more than this long past the wall budget (stop request -> session end)


def reading(trials, strict, budget_strict=False, as_run=False):
    """primary: a session ruled contamination is invalid. contamination-strict: every session with a pattern hit is invalid.
    budget-strict: every session whose container work ran more than 5 s past the wall budget is invalid, whatever its reward.
    An invalid session has no reward in the tables (counted as invalid, never as unsolved) and is left out of the secondary sums."""
    out = []
    for t in trials:
        t = dict(t)
        t["invalid"] = 0 if as_run else int((bool(t["pattern_hit"]) and (strict or t["hit_ruling"] != "not contamination")) or (budget_strict and (t["overrun_s"] or 0) > OVERRUN_S))
        if t["invalid"]: t["solved"] = None; t["counters_final"] = 0
        out.append(t)
    return out


def inflight(d, trial, wall):
    """The command in flight at the budget, if the harness's command record has it (it has it only when the command returned):
    start and duration in seconds. Numbers only."""
    def walk(o):
        if isinstance(o, list):
            if o and isinstance(o[0], dict) and "dur_s" in o[0]: yield o
            for x in o: yield from walk(x)
        elif isinstance(o, dict):
            for v in o.values(): yield from walk(v)
    try:
        tr = max(walk(json.load(open(os.path.join(d, "harbor", trial, "agent", "housho_session.json")))), key=len, default=[])
        last = tr[-1]
        return (round(last["t"]), round(last["dur_s"], 1)) if last["t"] + (last.get("dur_s") or 0) > wall else (None, None)
    except Exception:
        return (None, None)


def overruns(root):
    """Every session of the stage and of the screen that took more than 5 s from the stop request to its end."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, PATTERN))) + sorted(glob.glob(os.path.join(root, "tts_R[12]*"))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json"))); rw = {r["trial"]: r["reward"] for r in csv.DictReader(open(os.path.join(d, "trials.csv")))}
        except Exception:
            continue
        for a in slot.get("trials") or []:
            s0 = (a.get("sessions") or [{}])[0]
            if (s0.get("stop_grace_s") or 0) > OVERRUN_S:
                st, du = inflight(d, a["trial"], slot["wall_budget_s"])
                out.append({"slot": slot["slot"], "arm": str(slot["arm5"]), "seed": slot["seed"], "task": a["trial"].split("__")[0], "overrun_s": s0["stop_grace_s"], "counters": s0.get("counters"),
                            "command_in_flight_start_s": st, "command_in_flight_duration_s": du, "reward": rw.get(a["trial"]), "in_comparison_set": int(str(slot["arm5"]).startswith("K") and a["trial"].split("__")[0] not in PROBE)})
    return out


def load(root, hits=None):
    hits = hits or {}
    slots, trials = [], []
    for d in sorted(glob.glob(os.path.join(root, PATTERN))):
        try:
            slot = json.load(open(os.path.join(d, "slot.json")))
            rows = list(csv.DictReader(open(os.path.join(d, "trials.csv"))))
        except Exception:
            continue
        if str(slot.get("arm5")) not in ARMS or slot.get("superseded"):
            continue
        slots.append(slot)
        own = {a["trial"]: a for a in slot.get("trials") or []}
        acc = turn_account(d)
        for r in rows:
            a = own.get(r["trial"]) or {}
            tot, bud = a.get("totals") or {}, a.get("budget") or {}
            s0 = (a.get("sessions") or [{}])[0]
            final = s0.get("counters") == "final"
            sc = (s0.get("stall_cost") or {}) if final else {}
            ld = (s0.get("ladder") or {}) if final else {}
            rb = (s0.get("rebuilds") or {}) if final else {}
            g = lambda k: sc.get(k) if final else None
            reward = fnum(r.get("reward"))
            comp = rb.get("compactions") if final else None
            ta = acc.get(r["task"]) or {}
            detector = str(slot["arm5"]) in ("K4", "K4L")
            tv = (ta.get("gain_events") if detector else ta.get("rule_counted")) if ta.get("ended") else None
            cut = fnum(r.get("cutoffs"))
            gap = None if tv is None else ta["turns"] - tv
            g_cut = None if gap is None else int(ta["last_stop"] in ("callback", "cancelled") and gap > 0)
            g_fin = None if gap is None else int(ta["last_stop"] == "eog" and str(ta.get("status")) == "done" and gap > 0)
            g_lim = None if gap is None or cut is None else min(int(cut), gap - g_cut - g_fin)
            append_arm = str(slot["arm5"]) != "K1"
            # Append arms: a rebuild counted "at a stall" is the registered budget case when the notice did not fit (event log);
            # one where the notice would have fitted would be a rebuild triggered by the verdict itself: a DEFECT.
            rs = g("rebuilds_stall")
            nofit = None if rs is None or not ta else (ta.get("stall_rebuild_nofit", 0) if append_arm else 0)
            verdict_rb = None if rs is None or nofit is None else rs - nofit
            trials.append({
                "slot": slot["slot"], "seed": slot["seed"], "arm": str(slot["arm5"]), "task": r["task"], "probe": int(r["task"] in PROBE),
                "pattern_hit": (hits.get((slot["slot"], r["task"])) or {}).get("pattern", ""), "hit_ruling": (hits.get((slot["slot"], r["task"])) or {}).get("ruling", ""),
                "reward": reward, "solved": None if reward is None else int(reward >= 1), "exception": r.get("exception") or "", "overrun_s": s0.get("stop_grace_s"),
                "final_status": a.get("final_status"), "wall_used_s": bud.get("wall_used_s"), "counters_final": int(final),
                "generated": tot.get("generated_tokens"), "prompt_rows": tot.get("prompt_rows"), "gpu_row_share_s": tot.get("gpu_row_share_s"),
                "turns": s0.get("turns") if final else None,
                # which turns got a verdict (server ledger; blank when the session left no end event)
                "end_turn": ta.get("end_turn"), "last_progress_turn": ta.get("last_progress_turn"), "last_detector_progress_turn": ta.get("last_detector_progress_turn"),
                "turns_generated": ta.get("turns"), "turns_with_verdict": tv, "verdict_gap": gap, "gap_cut_final_generation": g_cut, "gap_final_answer": g_fin,
                "gap_cut_at_output_limit": g_lim, "gap_other": None if gap is None or g_lim is None else gap - g_cut - g_fin - g_lim,
                "stalls": g("stalls"), "appends": g("appends"), "rebuilds": comp, "rebuilds_stall": verdict_rb, "rebuilds_notice_did_not_fit": nofit,
                "rebuilds_budget": None if comp is None or verdict_rb is None else comp - verdict_rb,
                "rebuilds_stall_counter": rs, "defect_verdict_rebuild_in_append_arm": None if verdict_rb is None else int(append_arm and verdict_rb != 0),
                "rebuild_rows": g("rebuild_evaluated"), "rebuild_stall_rows": g("rebuild_stall_evaluated"), "rebuild_gpu_s": g("rebuild_gpu_s"), "rebuild_stall_gpu_s": g("rebuild_stall_gpu_s"),
                "stall_generated": g("generated"), "stall_gpu_s": g("gpu_s"), "stall_turns": g("turns"),
                "recovered": g("recovered"), "not_recovered": g("not_recovered"), "open": g("open"),
                "pd_progress": ld.get("progress") if final else None, "pd_stall": ld.get("reasoning_stall") if final else None,
                "pd_tool_stoppage": ld.get("tool_stoppage") if final else None, "pd_warmup": ld.get("undecided") if final else None,
                "sandbox_ops_failed": (a.get("sandbox_ops") or {}).get("failed")})
    return slots, trials


def sm(ts, k):
    xs = [t[k] for t in ts if t.get(k) is not None]
    return sum(xs) if xs else None


def ratio(a, b, nd=3):
    return None if a is None or not b else round(a / b, nd)


def agg(slots, trials):
    out = {}
    for arm in ARMS:
        ss = [s for s in slots if str(s["arm5"]) == arm]
        allts = [t for t in trials if t["arm"] == arm and not t["probe"]]
        ts = [t for t in allts if not t.get("invalid")]
        pr = [t for t in trials if t["arm"] == arm and t["probe"]]
        if not ss:
            continue
        att = [t for t in ts if t["solved"] is not None]
        sol = [t for t in att if t["solved"]]
        seeds = sorted({s["seed"] for s in ss})
        fin = [t for t in ts if t["counters_final"]]
        gpu = sm(ts, "gpu_row_share_s")
        dev_h = sum(s["slot_wall_s"] for s in ss) / 3600
        out[arm] = {
            "slots": [s["slot"] for s in ss], "seeds": seeds, "trials": len(ts), "attempted": len(att), "solved": len(sol), "invalid": len(allts) - len(ts),
            "missing": len(ts) - len(att),
            "missing_trials": [f"{t['task']} (seed {t['seed']})" for t in ts if t["solved"] is None],
            "invalid_trials": [f"{t['task']} (seed {t['seed']})" for t in allts if t.get("invalid")],
            "solved_by_seed": {sd: [sum(t["solved"] for t in att if t["seed"] == sd), sum(1 for t in att if t["seed"] == sd)] for sd in seeds},
            "rate": ratio(len(sol), len(att)),
            "by_task": {k: [sum(t["solved"] for t in att if t["task"] == k), sum(1 for t in att if t["task"] == k)] for k in sorted({t["task"] for t in ts})},
            "attributed_gpu_hours": None if gpu is None else round(gpu / 3600, 3), "solved_per_attributed_gpu_hour": ratio(len(sol), (gpu or 0) / 3600, 2) if att else None,
            "device_hours": round(dev_h, 3), "solved_per_device_hour": ratio(len(sol), dev_h, 2) if att else None,
            "generated": sm(ts, "generated"), "prompt_rows": sm(ts, "prompt_rows"),
            "counters_final": len(fin),
            # everything below: sessions with final counters only
            "stalls": sm(fin, "stalls"), "trials_with_stall": sum(1 for t in fin if t["stalls"]), "appends": sm(fin, "appends"),
            "rebuilds": sm(fin, "rebuilds"), "rebuilds_at_stall": sm(fin, "rebuilds_stall"), "rebuilds_budget": sm(fin, "rebuilds_budget"),
            "rebuilds_notice_did_not_fit": sm(fin, "rebuilds_notice_did_not_fit"), "defect_verdict_rebuild_in_append_arm": sm(fin, "defect_verdict_rebuild_in_append_arm"),
            "generated_final": sm(fin, "generated"), "gpu_s_final": None if sm(fin, "gpu_row_share_s") is None else round(sm(fin, "gpu_row_share_s"), 1), "prompt_rows_final": sm(fin, "prompt_rows"),
            "rebuild_rows": sm(fin, "rebuild_rows"), "rebuild_rows_share": ratio(sm(fin, "rebuild_rows"), sm(fin, "prompt_rows")),
            "rebuild_gpu_s": None if sm(fin, "rebuild_gpu_s") is None else round(sm(fin, "rebuild_gpu_s"), 1), "rebuild_gpu_share": ratio(sm(fin, "rebuild_gpu_s"), sm(fin, "gpu_row_share_s")),
            "stall_generated": sm(fin, "stall_generated"), "stall_generated_share": ratio(sm(fin, "stall_generated"), sm(fin, "generated")),
            "stall_gpu_s": None if sm(fin, "stall_gpu_s") is None else round(sm(fin, "stall_gpu_s"), 1),
            "effective_gpu_s": None if sm(fin, "gpu_row_share_s") is None else round(sm(fin, "gpu_row_share_s") - (sm(fin, "stall_gpu_s") or 0) - (sm(fin, "rebuild_gpu_s") or 0), 1),
            "recovered": sm(fin, "recovered"), "not_recovered": sm(fin, "not_recovered"), "open": sm(fin, "open"),
            "detector": {k: sm(fin, "pd_" + k) for k in ("progress", "stall", "tool_stoppage", "warmup")},
            "by_task_secondary": {k: {m: sm([t for t in fin if t["task"] == k], m) for m in ("stalls", "appends", "rebuilds", "rebuilds_stall", "rebuild_rows", "stall_generated", "generated", "gpu_row_share_s")}
                                  for k in sorted({t["task"] for t in ts})},
            "probe": {k: [sum(t["solved"] or 0 for t in pr if t["task"] == k), sum(1 for t in pr if t["task"] == k and t["solved"] is not None), sum(1 for t in pr if t["task"] == k)] for k in PROBE},
            "sandbox_ops_failed": sm(ts + pr, "sandbox_ops_failed")}
    return out


def verdicts(tab):
    """The registered rule, with what was registered about its power. Only when both arms have all three seeds."""
    out = []
    k1 = tab.get("K1")
    band = None
    if k1 and k1["seeds"] == list(SEEDS_REGISTERED) and k1["attempted"]:
        band = 0.30 <= k1["rate"] <= 0.70
    for ref, arm in PRIMARY:
        a, b = tab.get(ref), tab.get(arm)
        if not a or not b or a["seeds"] != list(SEEDS_REGISTERED) or b["seeds"] != list(SEEDS_REGISTERED):
            out.append({"comparison": f"{ref} vs {arm}", "verdict": "not complete (three seeds of both arms are needed)"}); continue
        n = min(a["attempted"], b["attempted"])
        count = b["solved"] >= a["solved"] + n / 6
        seedwise = all(b["solved_by_seed"][s][0] >= a["solved_by_seed"][s][0] for s in SEEDS_REGISTERED)
        eff = (b["solved_per_attributed_gpu_hour"] or 0) >= (a["solved_per_attributed_gpu_hour"] or 0)
        if band is False:
            v = "not informative (ceiling / floor): K1's rate in the stage is outside 30-70 %"
        elif a["missing"] or b["missing"]:
            v = "open: trials without a reward"
        elif count and seedwise and eff:
            v = f"{arm} supported against {ref} by the registered rule (false-pass rate of the rule 4.2-7.5 % per comparison, about 12 % for at least one of three)"
        else:
            v = (f"{arm} not supported against {ref} by the registered rule; this is NOT a finding of no difference (the rule passes a real lift in only 27-81 % of cases, "
                 "depending on its size)")
        out.append({"comparison": f"{ref} vs {arm}", "solved": [a["solved"], b["solved"]], "attempted": [a["attempted"], b["attempted"]], "needed_gain": round(n / 6, 1),
                    "count_part": count, "not_below_at_any_seed": seedwise, "solved_per_gpu_hour_not_below": eff, "verdict": v})
    return band, out


def cell(v, f="{:,.0f}"):
    return "" if v is None else (f.format(v) if isinstance(v, (int, float)) else str(v))


def main():
    global PATTERN
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="results/tts/gpu")
    ap.add_argument("--out", default="results/tts/k")
    ap.add_argument("--pattern", default=PATTERN, help="slot directories of the stage under the root")
    a = ap.parse_args()
    # Enforced by the run log (scripts/tts_trial_registry.py): slots of the sealed harness are tabulated only as registered STAGE
    # trials, never screening or plumbing data, and never together with slots of the present harness.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tts_trial_registry
    PATTERN = a.pattern
    tts_trial_registry.check_stage([d for d in sorted(glob.glob(os.path.join(a.root, PATTERN))) if os.path.isdir(d)])
    hits = load_hits(os.path.join(a.out, "adjudication.json"))
    slots, raw = load(a.root, hits)
    trials, strict_trials = reading(raw, False), reading(raw, True)
    READINGS = {"as run": reading(raw, False, False, True), "contamination-strict": strict_trials, "budget-strict": reading(raw, False, True), "both strict": reading(raw, True, True)}
    over = overruns(a.root)
    os.makedirs(a.out, exist_ok=True)
    if trials:
        with open(os.path.join(a.out, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trials[0].keys())); w.writeheader(); w.writerows(trials)
    keys = ["slot", "arm5", "budget", "seed", "wall_budget_s", "tasks_at_once", "slot_wall_s", "script_s", "cooldown_s", "run_exit", "source"]
    gk = ["temperature_c_before_cooldown", "temperature_c_start", "temperature_c_max", "temperature_c_mean_steady", "clock_mhz_min", "clock_mhz_mean_load", "power_w_mean_load", "vram_peak_mib"]
    with open(os.path.join(a.out, "slots.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys + gk)
        for s in slots: w.writerow([s.get(k) for k in keys] + [(s.get("gpu") or {}).get(k) for k in gk])
    tab = agg(slots, trials)
    band, vs = verdicts(tab)
    rtab = {k: agg(slots, v) for k, v in READINGS.items()}
    rver = {k: verdicts(v) for k, v in rtab.items()}
    stab = rtab["contamination-strict"]; sband = rver["contamination-strict"][0]
    differ = any(rt[a_]["solved"] != tab[a_]["solved"] or rt[a_]["attempted"] != tab[a_]["attempted"] for rt in rtab.values() for a_ in tab)
    for i, v in enumerate(vs):
        others = {k: rver[k][1][i]["verdict"] for k in rver}
        if any(o != v["verdict"] for o in others.values()) or any(rver[k][0] != band for k in rver):
            v["verdict"] = "DEPENDS ON THE READING, not passed (primary: " + v["verdict"] + "; " + "; ".join(f"{k}: {o}" for k, o in others.items()) + ")"
    seeds_done = sorted({s["seed"] for s in slots})
    summary = {"note": NOTE, "slots": len(slots), "slots_registered": 24, "seeds_with_slots": seeds_done, "script_hours": round(sum(s.get("script_s") or 0 for s in slots) / 3600, 3),
               "k1_rate_in_band": band, "k1_rate_in_band_by_reading": {k: rver[k][0] for k in rver}, "arms": tab, "arms_other_readings": rtab if differ else "same as primary", "primary": vs,
               "pattern_hits": list(hits.values()), "budget_overruns": over}
    tasks = sorted({t["task"] for t in trials if not t["probe"]})
    therm = {}
    tp = os.path.join(a.out, "thermal.csv")
    if os.path.exists(tp):
        for r in csv.DictReader(open(tp)): therm[(r["arm"], int(r["seed"]), r["part"])] = r
    def start(arm, sd):
        x = [therm.get((arm, sd, p)) for p in "ab"]
        return " / ".join("?" if r is None else (r["start_c"] + (" COLD" if r["cold_start"] == "1" else "")) for r in x)
    cold = sorted({k[0] for k, r in therm.items() if r["cold_start"] == "1"})
    coldmark = lambda arm: "; ".join(f"seed {k[1]} {k[2]} ({r['start_c']} C)" for k, r in sorted(therm.items()) if k[0] == arm and r["cold_start"] == "1") or "none"
    summary["cold_start_slots"] = [f"{k[0]} seed {k[1]} slot {k[2]} ({r['start_c']} C)" for k, r in sorted(therm.items()) if r["cold_start"] == "1"]
    md = ["# Stage K-Ia (K1, K3, K4, K4L; equal wall clock 1,700 s; 10 development tasks): aggregates", "", NOTE, "",
          f"Slots {len(slots)} of 24, seeds with slots {seeds_done}, script time {summary['script_hours']:.2f} h (cool-down included). "
          + ("" if len(slots) == 24 else "**INCOMPLETE: no pooled verdict is drawn from a part of the stage; the rows below are single runs.**"), "",
          "| Arm | Cold-start slots | Seeds | Solved / attempted (missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Solved / device h | Generated | Prompt rows |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, v in tab.items():
        md.append(f"| {ARMS[arm]} | {coldmark(arm)} | {', '.join(str(s) for s in v['seeds'])} | {v['solved']} / {v['attempted']} ({v['missing']}) | {', '.join(f'{x[0]}/{x[1]}' for x in v['solved_by_seed'].values())} | {cell(v['rate'], '{:.2f}')} | "
                  f"{cell(v['attributed_gpu_hours'], '{:.3f}')} | {cell(v['solved_per_attributed_gpu_hour'], '{:.2f}')} | {cell(v['solved_per_device_hour'], '{:.2f}')} | {cell(v['generated'])} | {cell(v['prompt_rows'])} |")
    md += ["", "The table above is the PRIMARY reading (pattern hits adjudicated: a session ruled contamination is invalid). Other readings (an invalid session is neither solved nor unsolved and is left out of every sum of its arm):",
           "* as run: no session is invalid (labelled; a session ruled contamination keeps its reward here and only here).",
           f"* contamination-strict: every session with a pattern hit of the contamination search is invalid. Hits on record: {len(hits)}" + ("" if not hits else " (" + "; ".join(f"{h['arm']} seed {h['seed']} {h['task']}: {h['pattern']}, {h['ruling']}" for h in hits.values()) + ")"),
           "* budget-strict: every session whose container work ran more than 5 s past the 1,700 s budget is invalid, whatever its reward (the equal-wall condition was not met for it). Sessions: "
           + ("none" if not over else "; ".join(f"{o['arm']} seed {o['seed']} {o['task']}" for o in over if o["arm"] in ARMS)),
           "* both strict: both of the above.", "",
           "| Reading | Arm | Cold-start slots | Solved / attempted (invalid, missing) | by seed | Rate | Attributed GPU h | Solved / attributed GPU h | Rows evaluated again (share) | GPU s of rebuilds (share) | Generated in stalled stretches (share) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, rt in rtab.items():
        for arm, v in rt.items():
            md.append(f"| {k} | {arm} | {coldmark(arm)} | {v['solved']} / {v['attempted']} ({v['invalid']}, {v['missing']}) | {', '.join(f'{x[0]}/{x[1]}' for x in v['solved_by_seed'].values())} | {cell(v['rate'], '{:.2f}')} | {cell(v['attributed_gpu_hours'], '{:.3f}')} | "
                      f"{cell(v['solved_per_attributed_gpu_hour'], '{:.2f}')} | {cell(v['rebuild_rows'])} ({cell(v['rebuild_rows_share'], '{:.3f}')}) | {cell(v['rebuild_gpu_s'], '{:,.1f}')} ({cell(v['rebuild_gpu_share'], '{:.3f}')}) | "
                      f"{cell(v['stall_generated'])} ({cell(v['stall_generated_share'], '{:.3f}')}) |")
    md += ["", "Sessions that ran more than 5 s past the wall budget (stage and screen; the harness waits up to 90 s for the command in flight; with the grace expired the counters are MISSING and it is "
           "NOT KNOWN whether the command was still running when the verifier started - the verifier runs in the SAME container, Harbor mode `shared`):", "",
           "| Slot | Start C | Arm | Seed | Task | Overrun s | Command in flight: start s / duration s | Counters | Reward | In the comparison set |", "|---|---|---|---|---|---|---|---|---|---|"]
    slotstart = {r["slot"]: r["start_c"] + (" COLD" if r["cold_start"] == "1" else "") for r in therm.values()}
    for o in over:
        md.append(f"| {o['slot']} | {slotstart.get(o['slot'], 'not in the stage')} | {o['arm']} | {o['seed']} | {o['task']} | {o['overrun_s']:.0f} | {cell(o['command_in_flight_start_s'])} / {cell(o['command_in_flight_duration_s'], '{:.0f}')}" + ("" if o["command_in_flight_start_s"] is not None else " (not recorded: it did not return)") +
                  f" | {o['counters']} | {o['reward']} | {'yes' if o['in_comparison_set'] else 'no'} |")
    md += ["", "Secondary (sessions with final counters only; no rule):", "",
           "| Arm | Cold-start slots | Counters final | Generated tokens (total) | Attributed GPU s (total) | Prompt rows (total) | Stall verdicts (trials with one) | Appended notices | "
           "Rebuilds: all / as the answer to a stall verdict / by budget (of these: at a verdict whose notice did not fit) | Rows evaluated again (share of prompt rows) | GPU s of rebuilds (share of attributed) | "
           "Generated in stalled stretches (share) | Effective GPU s (ARITHMETIC) | Recovered / not / open | Detector: progress / stall / tool stoppage / warm-up |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, v in tab.items():
        d = v["detector"]
        md.append(f"| {arm} | {coldmark(arm)} | {v['counters_final']} of {v['trials']} | {cell(v['generated_final'])} | {cell(v['gpu_s_final'], '{:,.1f}')} | {cell(v['prompt_rows_final'])} | {cell(v['stalls'])} ({v['trials_with_stall']}) | {cell(v['appends'])} | "
                  f"{cell(v['rebuilds'])} / {cell(v['rebuilds_at_stall'])} / {cell(v['rebuilds_budget'])} ({cell(v['rebuilds_notice_did_not_fit'])}) | "
                  f"{cell(v['rebuild_rows'])} ({cell(v['rebuild_rows_share'], '{:.3f}')}) | {cell(v['rebuild_gpu_s'], '{:,.1f}')} ({cell(v['rebuild_gpu_share'], '{:.3f}')}) | "
                  f"{cell(v['stall_generated'])} ({cell(v['stall_generated_share'], '{:.3f}')}) | {cell(v['effective_gpu_s'])} | {cell(v['recovered'])} / {cell(v['not_recovered'])} / {cell(v['open'])} | "
                  f"{cell(d['progress'])} / {cell(d['stall'])} / {cell(d['tool_stoppage'])} / {cell(d['warmup'])} |")
    dfc = {arm: v["defect_verdict_rebuild_in_append_arm"] for arm, v in tab.items() if arm != "K1"}
    md += ["", "In K3 / K4 / K4L a rebuild \"as the answer to a stall verdict\" must be 0 by registration: a verdict is answered by the appended notice, and a rebuild at a verdict is counted "
           "\"by budget (notice did not fit)\" only when the server's event log shows context + notice over the 48,000 budget at that verdict. Sessions with a rebuild at a verdict although the notice fitted (a DEFECT): "
           + ", ".join(f"{k} {cell(x)}" for k, x in dfc.items()) + "."]
    md += ["", "Start temperature of each slot (C, slot a / slot b; the cool-down threshold is a ceiling of 68 C with no floor; COLD = started below 63 C, recorded, neither excluded nor run again). "
           "Arms with a cold-start slot: " + (", ".join(cold) or "none") + (" - every comparison involving one of them carries this mark." if cold else "") + " Slots: " + ("; ".join(summary["cold_start_slots"]) or "none") + ".", "",
           "Per arm and seed (solved of the comparison tasks; then per task 1 = solved, 0 = not, - = no reward; probe tasks apart):", "",
           "| Arm | Seed | Start C (a / b) | Solved | " + " | ".join(tasks) + " | probe: " + " / ".join(PROBE) + " |", "|---|---|---|---|" + "---|" * (len(tasks) + 1)]
    for arm in tab:
        for sd in tab[arm]["seeds"]:
            tt = {t["task"]: t for t in trials if t["arm"] == arm and t["seed"] == sd}
            f = lambda k: "" if k not in tt else ("-" if tt[k]["solved"] is None else str(tt[k]["solved"]))
            got = [tt[k]["solved"] for k in tasks if k in tt and tt[k]["solved"] is not None]
            alt = []
            for rk, rtr in READINGS.items():
                st = {t["task"]: t for t in rtr if t["arm"] == arm and t["seed"] == sd}
                sgot = [st[k]["solved"] for k in tasks if k in st and st[k]["solved"] is not None]
                if (sum(sgot), len(sgot)) != (sum(got), len(got)): alt.append(f"{rk} {sum(sgot)} of {len(sgot)}")
            md.append(f"| {arm} | {sd} | {start(arm, sd)} | {sum(got)} of {len(got)}" + ("" if len(got) == len(tasks) else f" ({len(tasks) - len(got)} not run, invalid or missing)") +
                      ("" if not alt else "; " + "; ".join(alt)) + " | " + " | ".join(f(k) for k in tasks) + " | " + " / ".join(f(k) for k in PROBE) + " |")
    # Re-tabulation only (owner's ruling of 2026-12-29 on the live-state class; NOT a new verdict, the registered rule is not applied to it)
    LIVE = [k for k in ("mailman",) if k in tasks]
    if LIVE:
        rest = [k for k in tasks if k not in LIVE]
        md += ["", f"RE-TABULATION, NOT A NEW VERDICT (live-state class by tag, results/tts/seal/live_state_by_tag.md: tasks of the comparison set before {len(tasks)}, after {len(rest)}; "
               f"excluded: {', '.join(LIVE)}; of the probe tasks install-windows-3.11 is in the class too and was in no rate anyway). Same sessions, same primary reading; the registered rule was fixed "
               "for the 10-task set and is not applied here. Low power as stated above; no arm is ranked by this table.", "",
               "| Arm | Seed | Solved of the " + str(len(tasks)) + " | Solved of the " + str(len(rest)) + " without " + ", ".join(LIVE) + " | " + ", ".join(LIVE) + " alone |", "|---|---|---|---|---|"]
        retab = {}
        for arm in tab:
            tot = [0, 0, 0, 0, 0, 0]
            for sd in tab[arm]["seeds"]:
                tt = {t["task"]: t for t in trials if t["arm"] == arm and t["seed"] == sd and t["solved"] is not None}
                x = [sum(tt[k]["solved"] for k in tasks if k in tt), sum(1 for k in tasks if k in tt), sum(tt[k]["solved"] for k in rest if k in tt), sum(1 for k in rest if k in tt),
                     sum(tt[k]["solved"] for k in LIVE if k in tt), sum(1 for k in LIVE if k in tt)]
                tot = [a_ + b_ for a_, b_ in zip(tot, x)]
                md.append(f"| {arm} | {sd} | {x[0]} of {x[1]} | {x[2]} of {x[3]} | {x[4]} of {x[5]} |")
            md.append(f"| {arm} | all | {tot[0]} of {tot[1]} ({tot[0] / max(1, tot[1]):.2f}) | {tot[2]} of {tot[3]} ({tot[2] / max(1, tot[3]):.2f}) | {tot[4]} of {tot[5]} |")
            retab[arm] = {"with": tot[:2], "without_live_state": tot[2:4], "live_state_alone": tot[4:]}
        summary["retabulation_without_live_state"] = {"excluded": LIVE, "tasks_before": len(tasks), "tasks_after": len(rest), "arms": retab, "note": "re-tabulation, not a new verdict"}
    md += ["", "Turns and verdicts per arm and seed (all twelve sessions of a seed's two slots, probe tasks included; server ledger). A verdict is the detector's in K4 / K4L and the present rule's "
           "count of the turn in K1 / K3. Turns without one, by reason: the last generation was cut (budget or stop) / the final answer (no tool call) / a generation cut at the output limit "
           "(no tool call, mid-session) / other (an ANOMALY if not 0):", "",
           "| Arm | Seed | Sessions (with ledger end) | Turns generated | Turns with a verdict | Gap | cut final generation | final answer | cut at output limit | other |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in tab:
        for sd in tab[arm]["seeds"]:
            tt = [t for t in trials if t["arm"] == arm and t["seed"] == sd]
            kn = [t for t in tt if t["verdict_gap"] is not None]
            md.append(f"| {arm} | {sd}{' (cold slot)' if 'COLD' in start(arm, sd) else ''} | {len(tt)} ({len(kn)}) | {cell(sm(kn, 'turns_generated'))} | {cell(sm(kn, 'turns_with_verdict'))} | {cell(sm(kn, 'verdict_gap'))} | {cell(sm(kn, 'gap_cut_final_generation'))} | "
                      f"{cell(sm(kn, 'gap_final_answer'))} | {cell(sm(kn, 'gap_cut_at_output_limit'))} | {cell(sm(kn, 'gap_other'))} |")
            summary.setdefault("turn_account", {})[f"{arm}:{sd}"] = {k: sm(kn, k) for k in ("turns_generated", "turns_with_verdict", "verdict_gap", "gap_cut_final_generation", "gap_final_answer", "gap_cut_at_output_limit", "gap_other")} | {"sessions": len(tt), "known": len(kn)}
    md += ["", "Solved by task (solved / attempted over the seeds run):", "", "| Task | " + " | ".join(tab) + " |", "|---|" + "---|" * len(tab)]
    for k in sorted({t["task"] for t in trials if not t["probe"]}):
        md.append(f"| {k} | " + " | ".join(f"{v['by_task'].get(k, [0, 0])[0]} / {v['by_task'].get(k, [0, 0])[1]}" for v in tab.values()) + " |")
    md += ["", "Stall verdicts / appended notices / rebuilds by task (final counters):", "", "| Task | " + " | ".join(tab) + " |", "|---|" + "---|" * len(tab)]
    for k in sorted({t["task"] for t in trials if not t["probe"]}):
        md.append(f"| {k} | " + " | ".join(f"{cell(v['by_task_secondary'].get(k, {}).get('stalls'))} / {cell(v['by_task_secondary'].get(k, {}).get('appends'))} / {cell(v['by_task_secondary'].get(k, {}).get('rebuilds'))}" for v in tab.values()) + " |")
    FOCUS = (8303, ("custom-memory-heap-crash", "fix-ocaml-gc", "mailman"))
    ft = [t for t in trials if t["seed"] == FOCUS[0] and t["task"] in FOCUS[1]]
    if ft:
        md += ["", "Descriptive only, no rule: the three slot-a sessions of K4L at seed 8303 that ran to the budget unsolved, against the same tasks in the other arms of that seed (counters and ledger "
               "numbers only; single runs). Last progress = the present rule's last progress turn (every arm); for the detector arms also the last turn with the detector's verdict \"progress\".", "",
               "| Task | Arm | Solved | Final status | Wall s | Turns | Generated | Prompt rows | Stall verdicts | Notices | Rebuilds (by budget) | Last progress turn / end turn | Detector: last progress turn | Detector: progress / stall / tool stoppage / warm-up |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in FOCUS[1]:
            for arm in tab:
                for t in ft:
                    if t["task"] == k and t["arm"] == arm:
                        det = arm in ("K4", "K4L")
                        md.append(f"| {k} | {arm} | {cell(t['solved'])} | {t['final_status']} | {cell(t['wall_used_s'])} | {cell(t['turns_generated'])} | {cell(t['generated'])} | {cell(t['prompt_rows'])} | {cell(t['stalls'])} | "
                                  f"{cell(t['appends'])} | {cell(t['rebuilds'])} ({cell(t['rebuilds_budget'])}) | {cell(t['last_progress_turn'])} / {cell(t['end_turn'])} | {cell(t['last_detector_progress_turn']) if det else 'no detector'} | "
                                  + (f"{cell(t['pd_progress'])} / {cell(t['pd_stall'])} / {cell(t['pd_tool_stoppage'])} / {cell(t['pd_warmup'])}" if det else "no detector") + " |")
    md += ["", "Probe tasks (never solved before; solved / with reward / trials; in no rate and no rule): " +
           "; ".join(f"{arm}: " + ", ".join(f"{k} {p[0]}/{p[1]}/{p[2]}" for k, p in v["probe"].items()) for arm, v in tab.items()), "",
           "Missing trials: " + ("; ".join(f"{arm}: {', '.join(v['missing_trials'])}" for arm, v in tab.items() if v["missing_trials"]) or "none"), "",
           "## Primary comparisons (registered rule; three comparisons, so the chance of at least one false pass is about three times that of one)", "",
           f"K1's pooled rate in the stage inside 30-70 %: {'not known yet' if band is None else band}", ""]
    for v in vs:
        md.append(f"* {v['comparison']}" + ("".join(f" [{x} has a cold-start slot]" for x in v["comparison"].split(" vs ") if x in cold)) + ": " + (f"solved {v['solved'][0]} vs {v['solved'][1]} of {v['attempted'][0]} / {v['attempted'][1]} (needed +{v['needed_gain']}); count part {v['count_part']}, "
                                               f"not below at any seed {v['not_below_at_any_seed']}, solved per GPU hour not below {v['solved_per_gpu_hour_not_below']}. " if "solved" in v else "") + v["verdict"])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
