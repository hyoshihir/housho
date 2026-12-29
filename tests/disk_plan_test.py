#!/usr/bin/env python3
"""CPU test of the slot planner (scripts/tts_disk_plan.py). Exit status: number of failed checks."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from tts_disk_plan import plan, peak, expected

G = 1e9; fails = 0
def check(ok, what, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else "")); fails += not ok

T = {"default": {"agent_layer_bytes": 6 * G, "verifier_write_bytes": 1 * G},
     "tasks": {"small": {"agent_layer_bytes": 0.2 * G, "verifier_write_bytes": 0.1 * G}, "big": {"agent_layer_bytes": 2 * G, "verifier_write_bytes": 4 * G},
               "huge": {"agent_layer_bytes": 8 * G, "verifier_write_bytes": 4 * G}, "half": {"agent_layer_bytes": 1 * G, "verifier_write_bytes": None}}}
e = expected(T, "big"); check((e["L"], e["V"], e["alone"]) == (3 * G, 6 * G, 12 * G) and e["L_source"].startswith("measured"), "measured values carry the safety factor; alone = 2 L + V", e)
e = expected(T, "never-seen"); check((e["L"], e["V"]) == (6 * G, 1 * G) and e["L_source"] == "default", "an unknown task takes the stated default, without a factor", e)
e = expected(T, "half"); check((e["L"], e["V"], e["V_source"]) == (1.5 * G, 1 * G, "default"), "a task with one value measured takes the default for the other", e)
s = [expected(T, "small"), expected(T, "big")]; check(peak(s) == (0.3 + 0.15 + 3 + 6 + 3) * G, "slot peak = sum of (L + V) + the largest L (one commit copy at a time)", peak(s))
p = plan(T, ["small"] * 12, 29 * G); check([x["concurrency"] for x in p["slots"]] == [6, 6] and not p["excluded"], "small tasks: six at once, as before", [x["concurrency"] for x in p["slots"]])
p = plan(T, ["never-seen"] * 4, 29 * G); check([x["concurrency"] for x in p["slots"]] == [1, 1, 1, 1], "unknown tasks at 29 GB free: one at a time (6 + 1 + 6 = 13 GB each; two would need 20 GB of 18)", [x["concurrency"] for x in p["slots"]])
p = plan(T, ["never-seen"] * 4, 60 * G); check([x["concurrency"] for x in p["slots"]] == [4], "the same at 60 GB free: all four in one slot", [x["concurrency"] for x in p["slots"]])
p = plan(T, ["huge", "small"], 29 * G); check([x["task"] for x in p["excluded"]] == ["huge"] and [x["concurrency"] for x in p["slots"]] == [1], "a task whose own peak cannot fit alone is excluded in advance and listed; the rest is planned", p["excluded"])
p = plan(T, ["big", "small", "big", "small", "small"], 29 * G)
check(all(x["planned_peak_bytes"] <= p["budget_bytes"] for x in p["slots"]) and sum(x["concurrency"] for x in p["slots"]) == 5, "every planned slot leaves guard and margin untouched; no session is lost", [(x["concurrency"], x["planned_peak_bytes"] / G) for x in p["slots"]])
check(plan(T, ["big", "small"], 29 * G) == plan(T, ["big", "small"], 29 * G), "the plan is a function of table, order and free space only (deterministic)")
p = plan(T, ["small"] * 3, 10.5 * G); check(len(p["excluded"]) == 3 and not p["slots"], "with no room above the guard nothing is admitted - everything is listed, nothing runs", p)
print(f"{11 - fails} of 11 checks passed"); sys.exit(fails)
