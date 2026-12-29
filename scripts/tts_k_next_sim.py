#!/usr/bin/env python3
"""Simulated false-pass and power of the REGISTERED rule (protocol 4.7 as used in K-Ia: solved >= reference + N/6 over
all trials, and not below the reference at any seed; the per-GPU-hour part is not simulated) for candidate sizes of the
next stage. ARITHMETIC / SIMULATION, not a measurement. Standard library only.

Task model: every task has its own solve probability under the reference arm.
  "kia"   the composition seen in K-Ia (all four arms pooled, used only as a difficulty profile, not per arm):
          20 % of tasks near 0 (0.02), 30 % near 1 (0.97), 50 % in between (Beta(2.6, 1.4), mean 0.65)
  "band"  a set chosen by a two-pass screen of the reference arm, solved exactly 1 of 2: true rates Beta(2, 2)
          (the posterior under a flat prior; selection on two runs regresses to the mean)
  "mixed" half "band", half tasks solved 2 of 2 in the screen: Beta(3, 1)
The treatment adds `lift` to the rate of every task (capped at 0.98); identical arms: lift 0.

    scripts/tts_k_next_sim.py [--sims 20000] [--seed 20261229]"""
import argparse, random


def rates(rng, model, n):
    out = []
    for i in range(n):
        if model == "kia":
            u = (i + 0.5) / n
            out.append(0.02 if u < 0.2 else 0.97 if u < 0.5 else rng.betavariate(2.6, 1.4))
        elif model == "band":
            out.append(rng.betavariate(2, 2))
        else:
            out.append(rng.betavariate(2, 2) if i % 2 == 0 else rng.betavariate(3, 1))
    return out


def passes(rng, model, tasks, seeds, lift):
    p = rates(rng, model, tasks)
    a = [sum(rng.random() < x for x in p) for _ in range(seeds)]
    b = [sum(rng.random() < min(0.98, x + lift) for x in p) for _ in range(seeds)]
    return sum(b) >= sum(a) + tasks * seeds / 6 and all(y >= x for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=20000); ap.add_argument("--seed", type=int, default=20261229)
    a = ap.parse_args(); rng = random.Random(a.seed)
    print("| Task profile | Tasks | Seeds | Trials per arm | Needed gain | False pass (identical arms) | Power at +0.10 | at +0.15 | at +0.20 | at +0.25 |\n|---|---|---|---|---|---|---|---|---|---|")
    for model in ("kia", "band", "mixed"):
        for tasks, seeds in ((10, 3), (18, 2), (24, 1), (24, 2), (24, 3), (30, 2), (36, 1), (36, 2)):
            r = [sum(passes(rng, model, tasks, seeds, l) for _ in range(a.sims)) / a.sims for l in (0, 0.10, 0.15, 0.20, 0.25)]
            print(f"| {model} | {tasks} | {seeds} | {tasks * seeds} | +{tasks * seeds / 6:.1f} | {100 * r[0]:.1f} % | " + " | ".join(f"{100 * x:.0f} %" for x in r[1:]) + " |")


main()
