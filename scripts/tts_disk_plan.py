#!/usr/bin/env python3
"""Planned disk limit for slots of the sealed harness: how many sessions a slot may run at once is decided BEFORE the
slot starts, from a table of expected peaks per task, so that the free-space guard of housho_seal.py (a last resort)
is not what stops a session. Standard library only; nothing here touches Docker or deletes anything.

Per session of task i:  L_i = the agent container's writable layer at its end,  V_i = what the verifier container writes.
Planned peak of a slot with sessions S (commits are serialised, so at most one commit copy exists at a time, and every
verifier may be running at once):
        peak(S) = sum over S of (L_i + V_i)  +  max over S of L_i
A slot is admissible if  peak(S) <= free - guard - margin.  A task with  2 L_i + V_i > free - guard - margin  cannot run
even alone: it is EXCLUDED IN ADVANCE and listed, not left to fail.

Table (JSON): {"default": {"agent_layer_bytes": ..., "verifier_write_bytes": ..., "note": ...},
               "tasks": {name: {"agent_layer_bytes": .. | null, "verifier_write_bytes": .. | null, "source": ...}}}
A value that is null or a task that is absent takes the default (stated conservative values). `safety` multiplies
measured values (a measurement is one or a few sessions).

    scripts/tts_disk_plan.py --table results/tts/seal/disk_table.json --free-gb 28.8 --tasks a,b,c [--passes 2] [--max 6]"""
import argparse, json, sys


def expected(table, task, safety=1.5):
    d, t = table["default"], table.get("tasks", {}).get(task) or {}
    f = lambda k: (int(t[k] * safety), "measured x %.1f" % safety) if t.get(k) is not None else (int(d[k]), "default")
    (l, ls), (v, vs) = f("agent_layer_bytes"), f("verifier_write_bytes")
    return {"task": task, "L": l, "V": v, "L_source": ls, "V_source": vs, "alone": 2 * l + v}


def peak(sessions):
    return sum(s["L"] + s["V"] for s in sessions) + max((s["L"] for s in sessions), default=0)


def plan(table, tasks, free_bytes, guard_bytes=10e9, margin_bytes=1e9, max_at_once=6, safety=1.5):
    """Sessions in the given order, first fit into the open slots (order of slots kept). Returns slots and exclusions."""
    budget = free_bytes - guard_bytes - margin_bytes
    slots, excluded = [], []
    for t in tasks:
        e = expected(table, t, safety)
        if e["alone"] > budget:
            excluded.append(dict(e, reason="its own planned peak does not fit alone")); continue
        for s in slots:
            if len(s) < max_at_once and peak(s + [e]) <= budget:
                s.append(e); break
        else:
            slots.append([e])
    return {"free_bytes": int(free_bytes), "guard_bytes": int(guard_bytes), "margin_bytes": int(margin_bytes), "budget_bytes": int(budget), "safety": safety,
            "slots": [{"concurrency": len(s), "planned_peak_bytes": int(peak(s)), "sessions": s} for s in slots], "excluded": excluded}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--free-gb", type=float, required=True); ap.add_argument("--tasks", required=True)
    ap.add_argument("--passes", type=int, default=1); ap.add_argument("--max", type=int, default=6); ap.add_argument("--guard-gb", type=float, default=10); ap.add_argument("--safety", type=float, default=1.5)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    p = plan(json.load(open(a.table)), a.tasks.split(",") * a.passes, a.free_gb * 1e9, a.guard_gb * 1e9, max_at_once=a.max, safety=a.safety)
    if a.json:
        json.dump(p, sys.stdout, indent=1); return
    print(f"free {a.free_gb:.1f} GB, guard {a.guard_gb:.0f} GB, margin 1 GB: {p['budget_bytes'] / 1e9:.1f} GB to plan with; {len(p['slots'])} slots for {sum(s['concurrency'] for s in p['slots'])} sessions; excluded {len(p['excluded'])}")
    for i, s in enumerate(p["slots"]):
        print(f"  slot {i + 1}: {s['concurrency']} at once, planned peak {s['planned_peak_bytes'] / 1e9:.1f} GB: " + ", ".join(x["task"] for x in s["sessions"]))
    for e in p["excluded"]:
        print(f"  EXCLUDED {e['task']}: needs {e['alone'] / 1e9:.1f} GB alone ({e['L_source']} layer, {e['V_source']} verifier)")


if __name__ == "__main__":
    main()
