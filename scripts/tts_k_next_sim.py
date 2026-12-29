#!/usr/bin/env python3
"""Simulated false-pass and power of the REGISTERED rule for candidate sizes of the next stage, WITH THE SCREEN SIMULATED.
SIMULATION, not a measurement. Standard library only.

Rule (protocol 4.7 as used in K-Ia; the per-GPU-hour part is not simulated): the treatment is supported if it solves at
least N/6 more than the reference over all N trials per arm AND is not below the reference at any seed. In plain terms:
with 48 trials per arm it needs +8 solved; from a base of 50 % that is 66.7 %.

Procedure simulated: candidate tasks have true solve rates (reference arm) drawn from a PRIOR; each is screened twice
with the reference arm; a task enters the set if it was solved in exactly 1 of 2. The stage then runs BOTH arms, the
reference arm included, on NEW draws (the screen's draws are selection data only). Variant "reused" (WRONG, shown to
size the bias): the reference arm's first two seeds are the screen's own draws.

Priors (the distribution of true rates among candidates is unknown; the result is shown for each):
  flat     Beta(1, 1)
  u        Beta(0.5, 0.5): most tasks nearly always or nearly never solved
  kia      the profile seen in K-Ia: 20 % at 0.02, 30 % at 0.97, 50 % Beta(2.6, 1.4)
  mid      Beta(3, 3): most tasks in the middle
The treatment adds `lift` to every task's rate, capped at 0.98; the table gives the mean base rate and the mean lifted
rate that this means for the selected tasks.

    scripts/tts_k_next_sim.py [--sims 20000] [--seed 20261229]"""
import argparse, random

PRIORS = {"flat": lambda r: r.betavariate(1, 1), "u": lambda r: r.betavariate(0.5, 0.5),
          "kia": lambda r: (lambda u: 0.02 if u < 0.2 else 0.97 if u < 0.5 else r.betavariate(2.6, 1.4))(r.random()), "mid": lambda r: r.betavariate(3, 3)}
LIFTS = (0.0, 0.10, 0.15, 0.20, 0.25)


def select(rng, prior, tasks, stats):
    out = []
    while len(out) < tasks:
        p = PRIORS[prior](rng); a, b = rng.random() < p, rng.random() < p
        stats["screened"] += 1
        if a != b:
            out.append((p, (a, b))); stats["entered"] += 1
    return out


def trial(rng, sel, seeds, lift, reuse):
    ref = []
    for s in range(seeds):
        ref.append(sum((x[1][s] if reuse and s < 2 else rng.random() < x[0]) for x in sel))
    trt = [sum(rng.random() < min(0.98, x[0] + lift) for x in sel) for _ in range(seeds)]
    n = len(sel) * seeds
    return sum(trt) >= sum(ref) + n / 6 and all(t >= r for r, t in zip(ref, trt))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=20000); ap.add_argument("--seed", type=int, default=20261229)
    a = ap.parse_args(); rng = random.Random(a.seed)
    print("| Prior of candidates | Share entering (1 of 2) | True rates of selected tasks: mean (10th-90th percentile) | Tasks x seeds | Trials per arm; gain needed | Screen draws | False pass | "
          + " | ".join(f"Power at +{l:.2f} (base -> lifted rate)" for l in LIFTS[1:]) + " |\n|" + "---|" * (7 + len(LIFTS) - 1))
    for prior in PRIORS:
        for tasks, seeds in ((10, 3), (12, 3), (24, 2), (24, 3), (36, 2)):
            for reuse in (False, True):
                if reuse and (tasks, seeds) not in ((12, 3), (24, 2)): continue
                stats = {"screened": 0, "entered": 0}; ps = []; res = []
                for l in LIFTS:
                    k = 0
                    for _ in range(a.sims):
                        sel = select(rng, prior, tasks, stats)
                        if l == 0 and len(ps) < 200000: ps.extend(x[0] for x in sel)
                        k += trial(rng, sel, seeds, l, reuse)
                    res.append(k / a.sims)
                ps.sort(); base = sum(ps) / len(ps); n = tasks * seeds
                lifted = lambda l: sum(min(0.98, p + l) for p in ps) / len(ps)
                print(f"| {prior} | {100 * stats['entered'] / stats['screened']:.0f} % | {base:.2f} ({ps[len(ps) // 10]:.2f}-{ps[9 * len(ps) // 10]:.2f}) | {tasks} x {seeds} | {n}; +{n / 6:.1f} (+{100 / 6:.1f} points) | "
                      f"{'REUSED as reference seeds 1-2 (wrong)' if reuse else 'selection only'} | {100 * res[0]:.1f} % | "
                      + " | ".join(f"{100 * r:.0f} % ({100 * base:.0f} % -> {100 * lifted(l):.0f} %)" for r, l in zip(res[1:], LIFTS[1:])) + " |")


main()
