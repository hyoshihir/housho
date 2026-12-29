#!/usr/bin/env python3
"""At the start of a sealed slot: the slot runs exactly its planned sessions, and only if the planned peak still fits.
    tts_slot_plan_check.py <slot plan json> <tasks, comma separated> <free bytes on the Docker root now>"""
import json, sys
p, tasks, free = json.load(open(sys.argv[1])), sys.argv[2].split(","), int(sys.argv[3])
if tasks != p["tasks"]:
    sys.exit(f"the slot's tasks {tasks} are not the planned sessions {p['tasks']}: not started")
if free < p["planned_peak_bytes"] + p["guard_bytes"] + p["margin_bytes"]:
    sys.exit(f"free disk {free / 1e9:.1f} GB is below the planned peak {p['planned_peak_bytes'] / 1e9:.1f} GB + guard + margin: not started (plan again)")
print(f"slot plan: purpose {p['purpose']}, {p['concurrency']} sessions at once, planned peak {p['planned_peak_bytes'] / 1e9:.1f} GB, free now {free / 1e9:.1f} GB, disk table {p['disk_table_sha256'][:12]}")
