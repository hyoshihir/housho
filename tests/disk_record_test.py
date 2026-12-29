#!/usr/bin/env python3
"""CPU test of the planned-against-measured record and of the update rule of the disk table
(scripts/tts_slot_disk_record.py). Made-up slot directories; a table of its own.   tests/disk_record_test.py <out dir>"""
import hashlib, json, os, shutil, subprocess, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, "scripts"))
import tts_disk_plan as P
import tts_slot_disk_record as D

out = os.path.join(os.path.abspath(sys.argv[1]), "run"); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
TAB = os.path.join(out, "disk_table.json"); LOG = os.path.join(out, "disk_table_log.jsonl")
json.dump({"default": {"agent_layer_bytes": 6e9, "verifier_write_bytes": 7e9},
           "tasks": {"a": {"agent_layer_bytes": 1_000_000_000, "verifier_write_bytes": 2_000_000_000}, "b": {"agent_layer_bytes": None, "verifier_write_bytes": 400_000_000}}}, open(TAB, "w"), indent=1)
ok = bad = 0
sha = lambda: hashlib.sha256(open(TAB, "rb").read()).hexdigest()


def check(name, cond, detail=""):
    global ok, bad
    ok += bool(cond); bad += not cond
    print(("PASS " if cond else "FAIL ") + name + (f"   [{detail}]" if detail else ""))


def slot(name, tasks, seals, free):
    """seals: {trial: (layer, verifier)}; free: the 5-second samples of free bytes."""
    table = json.load(open(TAB)); ss = [P.expected(table, t) for t in tasks]
    d = os.path.join(out, name); os.makedirs(os.path.join(d, "harbor"))
    json.dump({"slot": name, "purpose": "screen", "concurrency": len(ss), "tasks": tasks, "sessions": ss, "planned_peak_bytes": int(P.peak(ss)), "disk_table_sha256": sha(), "disk_table": TAB,
               "safety": 1.5, "guard_bytes": 10e9, "margin_bytes": 1e9}, open(os.path.join(d, "slot_plan.json"), "w"))
    for trial, (l, v) in seals.items():
        os.makedirs(os.path.join(d, "harbor", trial))
        rec = {"state": "sealed"}
        if l is not None: rec["writable_layer_bytes"] = l
        if v is not None: rec["verifier_write_bytes_at_end"] = v
        json.dump(rec, open(os.path.join(d, "harbor", trial, "housho_seal.json"), "w"))
    c = os.path.join(out, name + "_disk.csv"); open(c, "w").write("unix_s,docker_root_free_bytes\n" + "".join(f"{i * 5},{b}\n" for i, b in enumerate(free)))
    return d, c


def run(d, c, *extra):
    r = subprocess.run([sys.executable, "-I", os.path.join(W, "scripts/tts_slot_disk_record.py"), d, c, "--table", TAB, *extra], capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), json.load(open(os.path.join(d, "disk_record.json")))


G = 10**9
h0 = sha()
# 1. everything below its plan: the record is written, the table is not touched
d, c = slot("s1", ["a", "b"], {"a__T1": (1.2 * G, 2.5 * G), "b__T1": (0.5 * G, 0.5 * G)}, [50 * G, 49 * G, 44 * G, 46 * G, 50 * G])
rc, o, r = run(d, c)
check("record: planned peak, measured peak (first sample minus minimum) and their ratio", rc == 0 and r["measured_peak_bytes"] == 6 * G and r["measured_over_planned"] == round(6 * G / r["planned_peak_bytes"], 3) and r["samples"] == 5, o)
sa = {s["task"]: s for s in r["sessions"]}
check("record: per task the agent-layer and verifier-write bytes beside their planned values", sa["a"]["agent_layer_bytes"] == 1.2 * G and sa["a"]["planned_agent_layer_bytes"] == 1.5 * G and sa["a"]["verifier_write_over_planned"] == round(2.5 / 3.0, 3) and sa["b"]["planned_agent_layer_bytes"] == 6 * G)
check("no measurement above its plan: table unchanged, same hash, no log", sha() == h0 and not os.path.exists(LOG) and r["table_updates"] == [] and r["disk_table_sha256_after"] == h0)
check("a measured value above the TABLE's value but below the plan (x 1.5) does not change the table", json.load(open(TAB))["tasks"]["a"]["agent_layer_bytes"] == 1_000_000_000)
check("a first measurement that is not an underestimate is not entered without --fill-unmeasured", json.load(open(TAB))["tasks"]["b"]["agent_layer_bytes"] is None)
# 2. an underestimate of one quantity of one task: that entry is raised to the measurement, hash changes, update logged
d, c = slot("s2", ["a", "b"], {"a__T2": (1.6 * G, 2.0 * G), "a__T3": (1.9 * G, 1.0 * G), "b__T2": (0.5 * G, 0.5 * G)}, [50 * G, 45 * G, 50 * G])
rc, o, r = run(d, c)
t = json.load(open(TAB)); log = [json.loads(l) for l in open(LOG)]
check("underestimate: the entry is set to the largest measured value of the slot", t["tasks"]["a"]["agent_layer_bytes"] == int(1.9 * G) and t["tasks"]["a"]["verifier_write_bytes"] == 2_000_000_000 and t["tasks"]["b"] == {"agent_layer_bytes": None, "verifier_write_bytes": 400_000_000}, o)
check("underestimate: the table's hash changes and the record carries both hashes", sha() != h0 and r["disk_table_sha256_before"] == h0 and r["disk_table_sha256_after"] == sha())
check("underestimate: one log line with slot, task, field, old, new, planned, both hashes", len(log) == 1 and log[0]["slot"] == "s2" and (log[0]["task"], log[0]["field"], log[0]["old"], log[0]["new"], log[0]["planned"], log[0]["reason"]) == ("a", "agent_layer_bytes", 1_000_000_000, int(1.9 * G), int(1.5 * G), "underestimate") and log[0]["table_sha256_before"] == h0 and log[0]["table_sha256_after"] == sha())
h1 = sha()
e = P.expected(t, "a")
check("the next plan uses the raised value (x 1.5)", e["L"] == int(1.9 * G * 1.5))
# 3. an underestimate against a DEFAULT (unmeasured) value, verifier side, and a slot peak above its plan
d, c = slot("s3", ["c"], {"c__T1": (0.1 * G, 7.5 * G)}, [50 * G, 20 * G, 50 * G])
rc, o, r = run(d, c)
t = json.load(open(TAB)); log = [json.loads(l) for l in open(LOG)]
check("underestimate against the default: a task the table did not hold gets the measured verifier value; its layer stays unmeasured", t["tasks"]["c"] == {"agent_layer_bytes": None, "verifier_write_bytes": int(7.5 * G)} and sha() != h1, o)
check("a slot whose measured peak exceeds its planned peak is flagged and logged", r["peak_underestimated"] and r["measured_over_planned"] > 1 and any(l.get("reason") == "slot peak above planned peak" and l["slot"] == "s3" for l in log))
h2 = sha()
# 4. missing values: no seal record values, no samples
d, c = slot("s4", ["a"], {"a__T9": (None, None)}, [])
rc, o, r = run(d, c)
check("missing measurements stay missing (not zeros) and change nothing", rc == 0 and r["measured_peak_bytes"] is None and r["measured_over_planned"] is None and r["sessions"][0]["agent_layer_bytes"] is None and sha() == h2, o)
# 5. --fill-unmeasured, --no-update
d, c = slot("s5", ["b"], {"b__T5": (0.3 * G, 0.1 * G)}, [50 * G, 49 * G])
rc, o, r = run(d, c, "--no-update")
check("--no-update writes the record and leaves the table", sha() == h2 and "table_updates" not in r)
rc, o, r = run(d, c, "--fill-unmeasured")
t = json.load(open(TAB))
check("--fill-unmeasured enters a first measurement (logged as such); a measured entry is not lowered", t["tasks"]["b"] == {"agent_layer_bytes": int(0.3 * G), "verifier_write_bytes": 400_000_000} and r["table_updates"][0]["reason"] == "first measurement")
# 6. a slot planned with the old table does not start when the raised table puts it above its planned peak
plan = dict(json.load(open(os.path.join(out, "s1", "slot_plan.json"))), tasks=["a"], concurrency=1, planned_peak_bytes=6 * G)     # task a alone under the first table: 2 x 1.5 + 3.0 GB
json.dump(plan, open(os.path.join(out, "old_plan.json"), "w"))
r = subprocess.run([sys.executable, "-I", os.path.join(W, "scripts/tts_slot_plan_check.py"), os.path.join(out, "old_plan.json"), "a", str(60 * G)], capture_output=True, text=True)
check("a slot planned before the table was raised is not started (plan again)", r.returncode != 0 and "table changed" in r.stderr, r.stderr.strip())
print(f"\n{ok} of {ok + bad} checks passed")
sys.exit(1 if bad else 0)
