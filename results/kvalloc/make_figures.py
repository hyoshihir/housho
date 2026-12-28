#!/usr/bin/env python3
"""Figures of results/kvalloc from the CSV files beside it. python3 results/kvalloc/make_figures.py"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.dirname(os.path.abspath(__file__))
ARMS = [("fixed_default", "fixed, default reference", "#257de0", "o"), ("fixed_ref16k", "fixed, 16K reference", "#f47230", "s"), ("auto", "start-up automatic (declared mix)", "#00b894", "^"),
        ("auto_stale", "start-up automatic (first wave only)", "#f2a600", "v"), ("dynamic", "run-time dynamic (shared arena)", "#ee7fac", "D")]
TXT, SUB = "#191919", "#666666"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=SUB, labelsize=8)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def cpu_sweep():
    rows = [r for r in csv.DictReader(open(os.path.join(D, "cpu_sweep.csv"))) if r["host_tier_gib"] == "0"]
    scen = [("many_short", "many short: 64 x 2K + 4 x 8K + 2 x 16K + 32K + 64K"), ("few_long", "few long: 4 x 2K, 2 x 8K, 2 x 16K, 2 x 32K, 2 x 64K"),
            ("shift", "shift: 48 x 2K -> 3 x 32K + 64K -> 40 x 2K + 2 x 8K"), ("shift_extreme", "extreme shift: 56 x 2K -> 6 x 32K -> 56 x 2K")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, (s, title) in zip(axes, scen):
        style(ax)
        for arm, label, color, mk in ARMS:
            pts = sorted((float(r["budget_gib"]), 100.0 * int(r["completed"]) / int(r["contexts"])) for r in rows if r["scenario"] == s and r["arm"] == arm)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker=mk, markersize=6, linewidth=2, label=label, markeredgecolor="white", markeredgewidth=1)
        ax.set_xscale("log", base=2)
        xs = sorted({float(r["budget_gib"]) for r in rows if r["scenario"] == s})
        ax.set_xticks(xs)
        ax.set_xticklabels(["%g" % x for x in xs])
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=8.5, color=TXT, loc="left")
        ax.set_xlabel("K/V budget, GiB", fontsize=8.5, color=SUB)
    axes[0].set_ylabel("contexts completed, %", fontsize=9, color=SUB)
    h, l = axes[3].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle("Contexts completed by how the K/V budget is divided - CPU page model (the engine's page manager, no model, no clock); not a GPU measurement", fontsize=10, color=TXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(os.path.join(D, "fig1_cpu_sweep.png"), dpi=110)


def gpu():
    p = os.path.join(D, "gpu_runs.csv")
    if not os.path.exists(p):
        return
    rows = [r for r in csv.DictReader(open(p)) if r["rep"] and not r["rep"].startswith("g")]
    cells = []
    for r in rows:
        k = (r["scenario"], r["budget_gib"])
        if k not in cells:
            cells.append(k)
    if not cells:
        return
    fig, axes = plt.subplots(2, len(cells), figsize=(4.2 * len(cells), 6.2), squeeze=False)
    for i, (s, b) in enumerate(cells):
        for row, (col, ylabel) in enumerate((("completed", "contexts completed"), ("generated_tok_s_wall", "generated tok/s over the wall time"))):
            ax = axes[row][i]
            style(ax)
            x = 0
            ticks = []
            for arm, label, color, mk in ARMS:
                v = [float(r[col]) for r in rows if r["scenario"] == s and r["budget_gib"] == b and r["arm"] == arm and r[col] != ""]
                if not v:
                    continue
                ax.bar(x, sum(v) / len(v), width=0.6, color=color, label=label)
                ax.scatter([x + (j - (len(v) - 1) / 2) * 0.12 for j in range(len(v))], v, s=22, color=TXT, zorder=3, edgecolor="white", linewidth=0.8)
                ax.text(x, max(v), ("%.0f" if col == "completed" else "%.1f") % (sum(v) / len(v)), ha="center", va="bottom", fontsize=8, color=TXT)
                ticks.append(label.split(",")[0].split(" (")[0] + ("\n" + label.split(", ")[1] if ", " in label else "\n" + label.split("(")[1].rstrip(")") if "(" in label else ""))
                x += 1
            ax.set_xticks(range(len(ticks)))
            ax.set_xticklabels(ticks, fontsize=7)
            ax.set_ylabel(ylabel, fontsize=8.5, color=SUB)
            if row == 0:
                n = [r["contexts"] for r in rows if r["scenario"] == s and r["budget_gib"] == b]
                ax.set_title("%s, %s GiB (%s contexts)" % (s, b, n[0]), fontsize=9, color=TXT, loc="left")
    fig.suptitle("GPU (A100), synthetic mixed-context workload, bars = mean, dots = the repetitions (each its own process)", fontsize=10, color=TXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(D, "fig2_gpu.png"), dpi=100)


if __name__ == "__main__":
    cpu_sweep()
    gpu()
