#!/usr/bin/env python3
"""At the start of a sealed slot: the slot runs exactly its planned sessions, and only if the planned peak still fits.
    tts_slot_plan_check.py <slot plan json> <tasks, comma separated> <free bytes on the Docker root now>"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tts_disk_plan
p, tasks, free = json.load(open(sys.argv[1])), sys.argv[2].split(","), int(sys.argv[3])
if tasks != p["tasks"]:
    sys.exit(f"the slot's tasks {tasks} are not the planned sessions {p['tasks']}: not started")
if free < p["planned_peak_bytes"] + p["guard_bytes"] + p["margin_bytes"]:
    sys.exit(f"free disk {free / 1e9:.1f} GB is below the planned peak {p['planned_peak_bytes'] / 1e9:.1f} GB + guard + margin: not started (plan again)")
tp = p["disk_table"] if os.path.isabs(p["disk_table"]) else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), p["disk_table"])
if os.path.exists(tp) and hashlib.sha256(open(tp, "rb").read()).hexdigest() != p["disk_table_sha256"]:     # the table was raised since the plan was made
    now = tts_disk_plan.peak([tts_disk_plan.expected(json.load(open(tp)), t, p["safety"]) for t in p["tasks"]])
    if now > p["planned_peak_bytes"]:
        sys.exit(f"the disk table changed since this slot was planned and its peak is now {now / 1e9:.1f} GB, above the planned {p['planned_peak_bytes'] / 1e9:.1f} GB: not started (plan again)")
print(f"slot plan: purpose {p['purpose']}, {p['concurrency']} sessions at once, planned peak {p['planned_peak_bytes'] / 1e9:.1f} GB, free now {free / 1e9:.1f} GB, disk table {p['disk_table_sha256'][:12]}")
