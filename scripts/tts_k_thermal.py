#!/usr/bin/env python3
"""Thermal state per K-Ia slot (aggregates only): start temperature, seconds from first load to 84 C, clock, and the work done.
    scripts/tts_k_thermal.py [results/tts/gpu] [--out results/tts/k/thermal.csv]
A slot is marked cold when it started more than 5 C below the registered cool-down threshold (68 C): the threshold is a
ceiling, so a slot that follows a long GPU-idle tail (verification of the slot before) starts colder. Recorded, not corrected."""
import argparse, csv, glob, json, os
ap = argparse.ArgumentParser(); ap.add_argument("root", nargs="?", default="results/tts/gpu"); ap.add_argument("--out", default="results/tts/k/thermal.csv"); a = ap.parse_args()
rows = []
for d in sorted(glob.glob(os.path.join(a.root, "tts_KIa_W_s*_arm*_[ab]"))):
    if not os.path.exists(d + "/slot.json"): continue
    s, after, before = json.load(open(d + "/slot.json")), json.load(open(d + "/stats_after.json")), json.load(open(d + "/stats_before.json"))
    g = [l.strip().split(",") for l in open(d + "_gpu.csv")][1:]
    t = [(int(x[0]), int(x[1]), float(x[2].replace("MHz", "")), int(x[4].replace("%", ""))) for x in g]
    load = [x for x in t if x[3] > 50]; t0 = load[0][0]
    first5 = [x[2] for x in load if x[0] - t0 <= 300]
    ds, dt = after["decode_steps"] - before.get("decode_steps", 0), after["decode_step_s"] - before.get("decode_step_s", 0)
    tr = list(csv.DictReader(open(d + "/trials.csv")))
    start = s["gpu"]["temperature_c_start"]
    rows.append({"slot": s["slot"], "arm": s["arm5"], "seed": s["seed"], "part": s["slot"][-1], "start_c": start, "cold_start": int(start < 63), "cooldown_s": s.get("cooldown_s"),
                 "s_to_84c": next((x[0] - t0 for x in load if x[1] >= 84), ""), "clock_mhz_mean_load": round(sum(x[2] for x in load) / len(load)), "clock_mhz_first_5_min": round(sum(first5) / len(first5)),
                 "temperature_c_max": s["gpu"]["temperature_c_max"], "generated_per_session": round(sum(float(r["generated_tokens"]) for r in tr) / len(tr)),
                 "turns_per_session": round(sum(float(r["turns"]) for r in tr) / len(tr), 1), "decode_steps": ds, "ms_per_decode_step": round(1000 * dt / ds, 2),
                 "decode_tokens": after["decode_tokens"] - before.get("decode_tokens", 0), "solved_of_6": sum(1 for r in tr if r["reward"] and float(r["reward"]) >= 1)})
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(*r.values())
