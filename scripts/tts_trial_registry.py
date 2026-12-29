#!/usr/bin/env python3
"""Registry of every trial planned or run under the SEALED harness, so that screening data can never be reused as stage
data - enforced by this log, not by intention. One JSON object per line (results/tts/seal/trial_registry.jsonl, or
HOUSHO_TRIAL_REGISTRY): task, arm, seed, harness, purpose (plumbing | screen | stage), slot, status (planned | run),
trial (the trial id, for status run).

Seeds: every purpose has its own range, disjoint from the others -
    plumbing 9000-9999,  screen 10000-19999,  stage 20000-29999.
Refusals:
  plan         a seed outside its purpose's range; a stage slot with a (task, seed) that is registered with purpose
               screen; a (task, arm, seed, purpose) that is registered already (nothing is run twice under one label).
  check-stage  a slot whose purpose is not "stage"; a trial id that the registry does not hold, or holds with another
               purpose; a (task, seed) of the stage that is registered with purpose screen; sealed and unsealed slots
               in one tabulation.

    tts_trial_registry.py plan --slot S --purpose P --arm A --seed N --tasks a,b,c
    tts_trial_registry.py record <slot dir>          (after the run: the trial ids)
    tts_trial_registry.py backfill <slot dir> --purpose P --arm A --seed N
    tts_trial_registry.py check-stage <slot dir> ...
    tts_trial_registry.py list"""
import argparse, glob, json, os, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGES = {"plumbing": (9000, 9999), "screen": (10000, 19999), "stage": (20000, 29999)}


class Refused(SystemExit):
    def __init__(self, msg):
        super().__init__("REFUSED: " + msg)


def path():
    return os.environ.get("HOUSHO_TRIAL_REGISTRY") or os.path.join(W, "results", "tts", "seal", "trial_registry.jsonl")


def load():
    p = path()
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def _append(rows):
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    with open(path(), "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def plan(slot, purpose, arm, seed, tasks, harness="sealed"):
    seed = int(seed)
    if purpose not in RANGES:
        raise Refused(f"unknown purpose {purpose!r}")
    lo, hi = RANGES[purpose]
    if not lo <= seed <= hi:
        raise Refused(f"seed {seed} is outside the range of purpose {purpose} ({lo}-{hi}); the ranges are disjoint so that a screening seed can never be a stage seed")
    reg = load()
    if purpose == "stage":
        clash = sorted({r["task"] for r in reg if r["purpose"] == "screen" and r["seed"] == seed and r["task"] in tasks})
        if clash:
            raise Refused(f"stage slot {slot}: (task, seed {seed}) is registered as SCREENING data for {', '.join(clash)}; screening runs are selection data only")
    dup = sorted({r["task"] for r in reg if (r["purpose"], r["arm"], r["seed"], r["harness"]) == (purpose, arm, seed, harness) and r["task"] in tasks})
    if dup:
        raise Refused(f"slot {slot}: {purpose} trial of arm {arm}, seed {seed} is registered already for {', '.join(dup)}")
    rows = [{"task": t, "arm": arm, "seed": seed, "harness": harness, "purpose": purpose, "slot": slot, "status": "planned"} for t in tasks]
    _append(rows)
    return rows


def slot_plan(d):
    p = os.path.join(d, "slot_plan.json")
    return json.load(open(p)) if os.path.exists(p) else None


def record(d, sp=None):
    sp = sp or slot_plan(d)
    if not sp:
        raise Refused(f"{d}: no slot_plan.json - not a slot of the sealed harness")
    have = {r.get("trial") for r in load()}
    rows = [{"task": os.path.basename(t).split("__")[0], "arm": sp["arm"], "seed": int(sp["seed"]), "harness": "sealed", "purpose": sp["purpose"], "slot": os.path.basename(d.rstrip("/")),
             "status": "run", "trial": os.path.basename(t)} for t in sorted(glob.glob(os.path.join(d, "harbor", "*__*"))) if os.path.basename(t) not in have]
    _append(rows)
    return rows


def check_stage(dirs):
    """Raises Refused unless every slot is a sealed STAGE slot whose trials the registry holds as stage trials."""
    reg = load()
    by_trial = {}
    for r in reg:
        if r.get("trial"):
            by_trial.setdefault(r["trial"], set()).add(r["purpose"])
    screen = {(r["task"], r["seed"]) for r in reg if r["purpose"] == "screen"}
    plans = [(d, slot_plan(d)) for d in dirs]
    if any(p for _, p in plans) and not all(p for _, p in plans):
        raise Refused("sealed and unsealed slots in one tabulation: " + ", ".join(os.path.basename(d.rstrip('/')) for d, p in plans if not p) + " have no slot_plan.json")
    n = 0
    for d, p in plans:
        if not p:
            continue
        name = os.path.basename(d.rstrip("/"))
        if p["purpose"] != "stage":
            raise Refused(f"slot {name} has purpose {p['purpose']!r}: only stage slots are tabulated as a stage")
        for t in sorted(glob.glob(os.path.join(d, "harbor", "*__*"))):
            tid, task = os.path.basename(t), os.path.basename(t).split("__")[0]
            pur = by_trial.get(tid)
            if not pur:
                raise Refused(f"trial {tid} of slot {name} is not in the registry")
            if pur != {"stage"}:
                raise Refused(f"trial {tid} of slot {name} is registered with purpose {sorted(pur)}: not stage data")
            if (task, int(p["seed"])) in screen:
                raise Refused(f"trial {tid}: (task {task}, seed {p['seed']}) is registered as screening data")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan"); a.add_argument("--slot", required=True); a.add_argument("--purpose", required=True); a.add_argument("--arm", required=True); a.add_argument("--seed", required=True, type=int); a.add_argument("--tasks", required=True)
    a = sub.add_parser("record"); a.add_argument("dir")
    a = sub.add_parser("backfill"); a.add_argument("dir"); a.add_argument("--purpose", required=True); a.add_argument("--arm", required=True); a.add_argument("--seed", required=True, type=int)
    a = sub.add_parser("check-stage"); a.add_argument("dirs", nargs="+")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "plan": print(f"registered {len(plan(a.slot, a.purpose, a.arm, a.seed, a.tasks.split(',')))} planned trials of slot {a.slot}")
    elif a.cmd == "record": print(f"recorded {len(record(a.dir))} trials of {a.dir}")
    elif a.cmd == "backfill": print(f"recorded {len(record(a.dir, {'purpose': a.purpose, 'arm': a.arm, 'seed': a.seed}))} trials of {a.dir}")
    elif a.cmd == "check-stage": print(f"stage tabulation allowed: {check_stage(a.dirs)} registered stage trials")
    else:
        for r in load(): print(json.dumps(r, sort_keys=True))


if __name__ == "__main__":
    main()
