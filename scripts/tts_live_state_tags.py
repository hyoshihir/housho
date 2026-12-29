#!/usr/bin/env python3
"""A LIST ONLY (no comparison set is defined by it): development-pool tasks whose metadata tags suggest that their
verification may need live state of the agent's container (a running service, virtual machine, listening port), which a
filesystem snapshot does not carry. Rule written before use (2026-12-29) and not tuned to any result: a task is listed
when one of its tags or its category contains one of KEYWORDS as a word part, or its image declares a start command.
Reads task.toml metadata and the CMD / ENTRYPOINT lines of environment/Dockerfile of the 87 development-pool tasks
(benchmarks/experience/training_set.json) only; no task text, no tests, no solutions. Tags can miss a task.

    scripts/tts_live_state_tags.py [task dir] > results/tts/seal/live_state_by_tag.md"""
import json, os, re, sys, tomllib

KEYWORDS = ("server", "service", "daemon", "qemu", "vnc", "virtualization", "network", "networking", "port", "database", "db", "web", "http", "api",
            "email", "mail", "ssh", "nginx", "apache", "redis", "postgres", "mysql", "sqlite-server", "docker", "kubernetes", "cron", "systemd", "socket", "proxy")
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/git/housho-ext/tb2/terminal-bench")
pool = json.load(open(os.path.join(W, "benchmarks", "experience", "training_set.json")))
part = lambda i: next(k for k in ("train", "pilot", "ladder") if pool["split"][k][0] <= i < pool["split"][k][1])
rows = []
for i, name in enumerate(pool["tasks"]):
    m = tomllib.load(open(os.path.join(T, name, "task.toml"), "rb")).get("metadata", {})
    words = [str(m.get("category", ""))] + [str(x) for x in m.get("tags", [])]
    hit = sorted({w for w in words for k in KEYWORDS if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", w.lower())})
    cmd = []
    df = os.path.join(T, name, "environment", "Dockerfile")
    if os.path.exists(df):
        cmd = [l.split()[0] for l in open(df, errors="replace") if re.match(r"\s*(CMD|ENTRYPOINT)\b", l)]
    if hit or cmd:
        rows.append((name, part(i), ", ".join(hit) or "-", ", ".join(cmd) or "-"))
print("# Development-pool tasks listed as possibly live-state dependent (by tag; a list only)\n")
print(__doc__.split("\n\n")[0].replace("\n", " ") + "\n")
print(f"Keywords: {', '.join(KEYWORDS)}.\n\nListed: {len(rows)} of {len(pool['tasks'])} development-pool tasks.\n")
print("| Task | Part of the pool | Matching category / tags | Image start command |\n|---|---|---|---|")
for r in rows: print("| " + " | ".join(r) + " |")
