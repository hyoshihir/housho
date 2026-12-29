#!/usr/bin/env python3
"""Which development tasks' recorded sessions touched /dev/shm (a snapshot does not carry it; design note, T10)?
From our own recorded sessions only (what the agent ran and saw: the server's segment log and the relay's session
record); counts per task, no text printed. A MENTION is any occurrence of the path (often the output of `df` or `mount`);
a WRITE is a command form that writes there (redirect, cp / mv / tee / touch / mkdir / install / ln / rsync, dd of=,
open(..., "w" / "a" / "x"), TMPDIR / -o / --output pointing there). Not visible to this search: a program that uses
shared memory without naming the path (POSIX shm_open, Python multiprocessing). Tasks we never ran are UNKNOWN.

    scripts/tts_dev_shm_scan.py <slot dir> ... > results/tts/seal/dev_shm_by_task.md"""
import collections, glob, json, os, re, sys

MENTION = rb"/dev/shm\b"
WRITE = (rb">>?\s*[\"']?/dev/shm\b|\b(?:cp|mv|tee|touch|mkdir|install|ln|rsync)\b[^\n|;&]*[\s\"']/dev/shm\b|\bof=/dev/shm\b|open\([^)\n]*/dev/shm[^)\n]*,\s*[\"'][wax]"
         rb"|TMPDIR=[\"']?/dev/shm\b|(?:-o|--output(?:-dir)?|--tmp(?:dir)?)[ =][\"']?/dev/shm\b")
per = collections.defaultdict(lambda: {"sessions": 0, "mention": 0, "write": 0, "write_matches": 0})
nbytes = 0
for d in sys.argv[1:]:
    led = collections.defaultdict(list)
    for f in glob.glob(os.path.join(d, "serve", "ledger", "s*.json")):
        led[str(json.load(open(f)).get("task_id"))].append(os.path.basename(f)[:-5])
    for t in sorted(glob.glob(os.path.join(d, "harbor", "*__*"))):
        task = os.path.basename(t).split("__")[0]
        srcs = [os.path.join(d, "serve", s, "memory", "segments.log") for s in led.get(task, [])] + glob.glob(os.path.join(t, "agent", "housho_session.json"))
        b = b"".join(open(f, "rb").read() for f in srcs if os.path.exists(f)); nbytes += len(b)
        p = per[task]; p["sessions"] += 1
        p["mention"] += bool(re.search(MENTION, b)); w = len(re.findall(WRITE, b)); p["write"] += bool(w); p["write_matches"] += w
print("# /dev/shm in our recorded sessions, by task (counts only)\n")
print(__doc__.split("\n\n")[0].replace("\n", " ") + "\n")
tot = lambda k: sum(p[k] for p in per.values())
print(f"Slots {len(sys.argv) - 1}, sessions {tot('sessions')}, bytes searched {nbytes:,}; sessions with a mention {tot('mention')}, with a write form {tot('write')}.\n")
print("| Task | Sessions | with a mention of /dev/shm | with a write form under /dev/shm (matches) |\n|---|---|---|---|")
for k in sorted(per): print(f"| {k} | {per[k]['sessions']} | {per[k]['mention']} | {per[k]['write']} ({per[k]['write_matches']}) |")
print("\nTasks with any write form: " + (", ".join(k for k in sorted(per) if per[k]["write"]) or "none") + ".")
print(f"Tasks run by us: {len(per)} of the 87 of the development pool; the other {87 - len(per)} are UNKNOWN.")
