#!/usr/bin/env python3
"""What the lane's yield rule would have done at each recorded yield (housho-tq5). Reads logs only, no GPU.

From gpu_lane.log: every stop for a pending ComfyUI prompt, and how long after the last request the next one came
(idle at the stop, as logged or --yield 3 s in older logs, plus stop -> next lease). From llama-server.log (matched to the lane's starts by
their load time): the pauses between requests while llama-server was up, so whether the conversation at a stop was
"continuing" (its last request came within the active gap after the one before it, also across a stop).
It judges each stop on its own; it does not replay what would have followed a stop that did not happen.
Usage: python3 benchmarks/rtx4090/lane_yield_replay.py [SERVE_DATA_DIR] [HH:MM HH:MM]"""
import re, sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "serve-data")
WINDOW = sys.argv[2:4]
YIELD = 3


def sec(s):
    h, m, x = map(int, s.split(":"))
    return h * 3600 + m * 60 + x


# one entry per llama-server process: load time and its requests as (start, end), seconds since its start
procs, prev = [], 1e9
for line in (D / "llama-server.log").read_text(errors="replace").splitlines():
    m = re.match(r"(\d+)\.(\d\d)\.(\d{3})\.\d{3} ", line)
    if not m:
        continue
    t = int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000
    if t < prev - 5:
        procs.append({"ready": None, "req": [], "open": 0})
    prev, p = t, procs[-1]
    if "listening on" in line and p["ready"] is None:
        p["ready"] = t
    elif "launch_slot_" in line:
        if not p["open"]:
            p["req"].append([t, None])
        p["open"] += 1
    elif "stop processing" in line and p["open"]:
        p["open"] -= 1
        if not p["open"]:
            p["req"][-1][1] = t

# the lane's starts and stops, in order
leases, day, last = [], 0, 0
for line in (D / "gpu_lane.log").read_text().splitlines():
    m = re.match(r"(\d\d:\d\d:\d\d) gpu_lane: (.*)", line)
    if not m:
        continue
    t, x = sec(m[1]) + day, m[2]
    if t < last - 3600:
        day += 86400
        t += 86400
    last = t
    if " queued as " in x:
        if leases and leases[-1]["stop"] and leases[-1]["next"] is None:
            leases[-1]["next"] = t
        leases.append({"queued": t, "clock": m[1], "ready": [], "stop": None, "why": "", "next": None})
    elif leases and (r := re.search(r"llama-server ready in (?:vision |text )?(?:after )?([\d.]+) s", x)):
        leases[-1]["ready"].append((t, float(r[1])))
    elif leases and x.startswith("stopping"):
        leases[-1].update(stop=t, why=x, clock=m[1])

# match processes to starts in order; processes of runs without the lane are skipped
i = 0
for L in leases:
    L["req"] = []
    for t, load in L["ready"]:
        for j in range(i, len(procs)):
            r = procs[j]["ready"]
            if r is not None and -0.3 <= load - r <= 1.6:
                L["req"] += [(t - r + a, t - r + b) for a, b in procs[j]["req"] if b is not None]
                L["matched"], i = True, j + 1
                break
    if L["req"]:            # the first request arrived when the lease was asked for, before the queue and the load
        L["req"][0] = (L["queued"], L["req"][0][1])

stops = [L for L in leases if "pending" in L["why"] and L["next"]]
if WINDOW:
    stops = [L for L in stops if WINDOW[0] <= L["clock"][:5] <= WINDOW[1]]
print("stop      requests  last pause  next request after")
for L in stops:
    before = [r for M in leases[:leases.index(L) + 1] for r in M["req"]]
    n = len(L["req"])
    L["pause"] = before[-1][0] - before[-2][1] if n and len(before) > 1 else None
    idle = re.search(r"idle (\d+) s", L["why"])
    L["gap"] = L["next"] - L["stop"] + (int(idle[1]) if idle else YIELD)
    print(f"{L['clock']}  {n if L.get('matched') else '?':>8}  {'-' if L['pause'] is None else f'{L['pause']:.1f}':>10}  {L['gap']:>6} s")

print(f"\n{len(stops)} stops. If the lane waits this long for a continuing conversation:")
print("gap   conversation not cut   held in vain (ComfyUI waits longer for nothing)   yields after 3 s as before")
for g in (5, 10, 15, 20, 25, 30, 45, 60, 90):
    cont = [L for L in stops if L["pause"] is not None and L["pause"] <= g]
    kept = sum(L["gap"] <= g for L in cont)
    print(f"{g:3d}   {kept:20d}   {len(cont) - kept:4d}   {len(stops) - len(cont):30d}")

pauses = [b[0] - a[1] for L in leases for a, b in zip(L["req"], L["req"][1:])]
pauses = [p for p in pauses if p >= YIELD]
print(f"\n{len(pauses)} pauses of 3 s or more while llama-server stayed up (whole log), share that ended within:")
print("  ".join(f"{g} s {sum(p <= g for p in pauses) / max(1, len(pauses)):.0%}" for g in (5, 10, 15, 20, 25, 30, 45, 60, 90)))
