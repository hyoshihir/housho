#!/usr/bin/env python3
"""Figure of stage K-Ia from results/tts/k/summary.json (aggregates only): solved per arm and seed, and the share of
prompt rows evaluated again per arm. Usage: plot_tts_k.py [results/tts/k] [figures]"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/tts/k"
out = sys.argv[2] if len(sys.argv) > 2 else "figures"
s = json.load(open(os.path.join(src, "summary.json")))
arms = s["arms"]; names = list(arms)
SEED_COL = ["#257de0", "#f47230", "#00b894"]; INK, INK2 = "#191919", "#666666"
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [3, 2]})
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors=INK2, length=0); ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.set_axisbelow(True)
seeds = arms[names[0]]["seeds"]
for i, arm in enumerate(names):
    for j, sd in enumerate(seeds):
        v = arms[arm]["solved_by_seed"][str(sd)][0]
        a.bar(i + (j - 1) * 0.24, v, 0.21, color=SEED_COL[j], label=f"seed {sd}" if i == 0 else None)
        a.text(i + (j - 1) * 0.24, v + 0.15, str(v), ha="center", va="bottom", fontsize=9, color=INK)
    a.text(i, 10.6, f"{arms[arm]['solved']} / {arms[arm]['attempted']}", ha="center", fontsize=10, color=INK, fontweight="bold")
a.set_xticks(range(len(names))); a.set_xticklabels(names, color=INK); a.set_ylim(0, 11.5); a.set_yticks(range(0, 11, 2))
a.set_ylabel("solved of 10 development tasks", color=INK2)
a.set_title("K-Ia: solved per arm and seed (single runs; pooled count above)\nprimary reading; no arm supported by the registered rule; low power", fontsize=10, color=INK, loc="left")
a.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, labelcolor=INK)
vals = [100 * (arms[k]["rebuild_rows_share"] or 0) for k in names]
b.bar(range(len(names)), vals, 0.5, color="#257de0")
for i, v in enumerate(vals): b.text(i, v + 0.6, f"{v:.1f} %", ha="center", fontsize=9, color=INK)
b.set_xticks(range(len(names))); b.set_xticklabels(names, color=INK); b.set_ylim(0, max(vals) * 1.25)
b.set_ylabel("% of prompt rows", color=INK2)
b.set_title("Prompt rows evaluated again after a rebuild\n(sessions with final counters; three seeds pooled)", fontsize=10, color=INK, loc="left")
fig.tight_layout(); os.makedirs(out, exist_ok=True); fig.savefig(os.path.join(out, "tts_k_solved.png"), dpi=140)
print(os.path.join(out, "tts_k_solved.png"))
