#!/usr/bin/env python3
"""After a slot of the sealed harness: planned against measured disk, and the update rule of the disk table.

Writes <slot dir>/disk_record.json: planned peak (slot plan), measured peak (free space of the Docker root, 5-second
samples: first sample minus the minimum), their ratio, and per session the agent-layer bytes and the verifier-write
bytes (seal record; the verifier's layer at its end) beside what the plan expected for them.

UPDATE RULE (fixed before use). For every task and each of the two quantities: if a MEASURED value exceeds the value
the plan EXPECTED for it (the table's value x safety, or the default) - an underestimate - the table's entry is set to
the measured value (the largest of the slot's sessions of that task). Nothing else changes the table: a measured value
below the expectation leaves it alone (one small session does not lower a plan), and a first measurement that is not an
underestimate is entered only with --fill-unmeasured. Every update is appended to the table's log (disk_table_log.jsonl
beside the table) with the slot, the old and new value and the table's SHA-256 before and after. A slot whose measured
PEAK exceeds its planned peak is logged as well (the model itself, not one task, was short).

    tts_slot_disk_record.py <slot dir> <disk csv> [--table FILE] [--fill-unmeasured] [--no-update]"""
import argparse, csv, glob, hashlib, json, os, sys, time


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def measured_peak(disk_csv):
    rows = [int(r["docker_root_free_bytes"]) for r in csv.DictReader(open(disk_csv)) if (r.get("docker_root_free_bytes") or "").strip().isdigit()]
    if not rows:
        return None, 0
    return rows[0] - min(rows), len(rows)


def sessions(slot_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(slot_dir, "harbor", "*__*"))):
        p = os.path.join(d, "housho_seal.json")
        s = json.load(open(p)) if os.path.exists(p) else {}
        out.append({"trial": os.path.basename(d), "task": os.path.basename(d).split("__")[0], "seal_state": s.get("state"),
                    "agent_layer_bytes": s.get("writable_layer_bytes"), "verifier_write_bytes": s.get("verifier_write_bytes_at_end")})
    return out


def record(slot_dir, disk_csv):
    plan = json.load(open(os.path.join(slot_dir, "slot_plan.json")))
    exp = {s["task"]: s for s in plan["sessions"]}
    peak, n = measured_peak(disk_csv)
    ss = sessions(slot_dir)
    for s in ss:
        e = exp.get(s["task"]) or {}
        s.update(planned_agent_layer_bytes=e.get("L"), planned_verifier_write_bytes=e.get("V"),
                 agent_layer_over_planned=None if s["agent_layer_bytes"] is None or not e.get("L") else round(s["agent_layer_bytes"] / e["L"], 3),
                 verifier_write_over_planned=None if s["verifier_write_bytes"] is None or not e.get("V") else round(s["verifier_write_bytes"] / e["V"], 3))
    return {"slot": plan["slot"], "purpose": plan["purpose"], "concurrency": plan["concurrency"], "disk_table_sha256_planned_with": plan["disk_table_sha256"],
            "planned_peak_bytes": plan["planned_peak_bytes"], "measured_peak_bytes": peak, "samples": n, "sample_period_s": 5,
            "measured_over_planned": None if peak is None else round(peak / plan["planned_peak_bytes"], 3),
            "peak_underestimated": peak is not None and peak > plan["planned_peak_bytes"], "sessions": ss}


def update(table_path, rec, fill_unmeasured=False, now=None):
    """Applies the update rule; returns the log entries (also appended to the table's log)."""
    table = json.load(open(table_path)); before = sha(table_path); ups = []
    for key, pk in (("agent_layer_bytes", "planned_agent_layer_bytes"), ("verifier_write_bytes", "planned_verifier_write_bytes")):
        for task in sorted({s["task"] for s in rec["sessions"]}):
            vals = [(s[key], s[pk]) for s in rec["sessions"] if s["task"] == task and s[key] is not None]
            if not vals:
                continue                                   # no measurement: a missing value, never a zero
            m = max(v for v, _ in vals); planned = max((p for _, p in vals if p is not None), default=None)
            old = (table.get("tasks", {}).get(task) or {}).get(key)
            under = planned is not None and m > planned
            if under or (fill_unmeasured and old is None):
                table.setdefault("tasks", {}).setdefault(task, {"agent_layer_bytes": None, "verifier_write_bytes": None})[key] = int(m)
                ups.append({"task": task, "field": key, "old": old, "new": int(m), "planned": planned, "reason": "underestimate" if under else "first measurement"})
    log = []
    if ups:
        json.dump(table, open(table_path, "w"), indent=1)
    after = sha(table_path)
    stamp = now or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for u in ups:
        log.append(dict(u, slot=rec["slot"], at=stamp, table_sha256_before=before, table_sha256_after=after))
    if rec.get("peak_underestimated"):
        log.append({"slot": rec["slot"], "at": stamp, "reason": "slot peak above planned peak", "planned_peak_bytes": rec["planned_peak_bytes"], "measured_peak_bytes": rec["measured_peak_bytes"],
                    "table_sha256_before": before, "table_sha256_after": after})
    if log:
        with open(os.path.join(os.path.dirname(os.path.abspath(table_path)), "disk_table_log.jsonl"), "a") as f:
            for l in log:
                f.write(json.dumps(l, sort_keys=True) + "\n")
    return log, before, after


def main():
    W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("slot_dir"); ap.add_argument("disk_csv")
    ap.add_argument("--table", default=os.path.join(W, "results", "tts", "seal", "disk_table.json"))
    ap.add_argument("--fill-unmeasured", action="store_true"); ap.add_argument("--no-update", action="store_true")
    a = ap.parse_args()
    rec = record(a.slot_dir, a.disk_csv)
    if not a.no_update:
        log, before, after = update(a.table, rec, a.fill_unmeasured)
        rec.update(table_updates=log, disk_table_sha256_before=before, disk_table_sha256_after=after)
    json.dump(rec, open(os.path.join(a.slot_dir, "disk_record.json"), "w"), indent=1)
    r = rec["measured_over_planned"]
    print(f"disk: planned peak {rec['planned_peak_bytes'] / 1e9:.2f} GB, measured " + ("MISSING" if r is None else f"{rec['measured_peak_bytes'] / 1e9:.2f} GB, ratio {r}") +
          f"; table updates {len(rec.get('table_updates', []))}" + (f", hash {rec['disk_table_sha256_before'][:12]} -> {rec['disk_table_sha256_after'][:12]}" if rec.get("table_updates") else ""))


if __name__ == "__main__":
    main()
