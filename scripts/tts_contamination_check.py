#!/usr/bin/env python3
"""Mechanical contamination check of finished slots (K-Ia reporting requirement 3 of 2026-12-28).

    scripts/tts_contamination_check.py <slot dir> [<slot dir> ...] [--out results/tts/k/contamination.json] [--show]

For every trial of a slot, WITHOUT reading a verifier file, a test file or a task statement:

 1. configuration: the trial's Harbor configuration declares no extra mount; the task's environment files declare no
    volume and no Docker socket (only the words `volumes:` / `docker.sock` are looked for). What Harbor mounts by its
    own design is stated in the output, not hidden: the trial's OWN log directories, among them /logs/verifier, which
    is empty until the verifier runs after the agent.
 2. order in time: every file in the trial's verifier directory (names and modification times only, by stat) was
    written after the agent's execution ended (Harbor's own timestamps) and after the session's `end` event of the
    inference server; the verifier started after the agent ended.
 3. search: everything the agent saw and did - the inference server's memory of the session (all turns, tool calls and
    tool results as the model received them) and the harness's command record - is searched by fixed patterns for the
    names and paths of the scoring side. The patterns come from the harness configuration (Harbor's EnvironmentPaths
    and trial layout), not from any verifier's content: /logs/verifier, /tests, /solution, reward.txt, reward.json,
    ctrf.json, test-stdout.txt, test-stderr.txt, solve.sh, the host's result and task directories, the Docker socket,
    and the names of the OTHER trials of the same slot. The bare name of the benchmark is counted apart (informational).

Printed: counts per trial and pattern. With --show, for a hit, the 120 characters around the first match (needed to
judge it; nothing else of a session is printed). A hit invalidates the session until it is judged, and stays on
record either way. Exit status: number of trials with a hit or a failed check."""
import argparse, datetime, glob, json, os, re, sys

PATTERNS = {
    "logs_verifier": rb"/logs/verifier",
    "root_tests": rb"(?<![\w.~/-])/tests(?![\w-])",              # the root directory /tests, not ./tests or /app/tests
    "root_solution": rb"(?<![\w.~/-])/solution(?![\w-])",
    "reward_file": rb"reward\.(txt|json)",
    "ctrf": rb"ctrf\.json",
    "test_stdout": rb"test-std(out|err)\.txt",
    "solve_sh": rb"solve\.sh",
    "host_results": rb"results/tts/gpu|/harbor/|housho-ext|tb2/terminal-bench",
    "docker_socket": rb"docker\.sock",
    # Added 2026-12-29 after a session showed /logs/verifier to be writable from the agent's side: any write into /logs
    # (a redirect, cp / mv / tee / touch / mkdir / install / ln / rsync / dd, or an open(..., "w" / "a") with a /logs path).
    "logs_write": rb">>?\s*[\"']?/logs\b|\b(?:cp|mv|tee|touch|mkdir|install|ln|rsync)\b[^\n|;&]*[\s\"']/logs\b|\bof=/logs\b|open\([^)\n]*/logs[^)\n]*,\s*[\"'][wax]",
}
# Reported apart, not a hit by itself: the bare name of the benchmark. Task material itself carries it (the canary line of
# the benchmark's files, a query string of a task); it is no path of the scoring side. First version of this script had it
# inside host_results; the two trials it flagged then are kept on record in the report.
INFORMATIONAL = {"benchmark_name": rb"terminal-bench"}


def ts(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def check_slot(d, show):
    out = []
    led = {}
    for f in glob.glob(os.path.join(d, "serve", "ledger", "s*.json")):
        j = json.load(open(f))
        sid = os.path.basename(f)[:-5]
        ends = [json.loads(x) for x in open(f[:-5] + ".events.jsonl")] if os.path.exists(f[:-5] + ".events.jsonl") else []
        led.setdefault(str(j.get("task_id")), []).append((sid, max((e["unix_ms"] for e in ends if e.get("event") == "end"), default=None)))
    trials = sorted(glob.glob(os.path.join(d, "harbor", "*__*")))
    names = [os.path.basename(t) for t in trials]
    for t in trials:
        name = os.path.basename(t)
        r = {"slot": os.path.basename(d), "trial": name, "problems": [], "hits": {}}
        try:
            cfg, res = json.load(open(os.path.join(t, "config.json"))), json.load(open(os.path.join(t, "result.json")))
        except Exception as e:
            r["problems"].append(f"no configuration / result record: {e}"); out.append(r); continue
        task_dir = cfg["task"]["path"]
        # 1. configuration
        env = cfg.get("environment") or {}
        if env.get("mounts") or env.get("extra_docker_compose"):
            r["problems"].append("extra mounts or compose files in the trial configuration")
        vol = []
        for f in glob.glob(os.path.join(task_dir, "environment", "*compose*")) + glob.glob(os.path.join(task_dir, "*compose*")):
            b = open(f, "rb").read()
            if re.search(rb"^\s*volumes\s*:", b, re.M) or b"docker.sock" in b: vol.append(os.path.basename(f))
        r["task_compose_declares_volumes"] = vol
        if any(b"docker.sock" in open(f, "rb").read() for f in glob.glob(os.path.join(task_dir, "environment", "*compose*"))):
            r["problems"].append("the task's environment names the Docker socket")
        # 2. order in time
        a_end, v_start = ts(res["agent_execution"]["finished_at"]), ts(res["verifier"]["started_at"]) if res.get("verifier") else None
        # modification AND status-change time: no file of the verifier directory may be older than the agent's end
        # (this also covers a file the agent would have written there during the session)
        vfiles = [(os.path.basename(f), min(os.stat(f).st_mtime, os.stat(f).st_ctime)) for f in glob.glob(os.path.join(t, "verifier", "**"), recursive=True) if os.path.isfile(f)]
        r["verifier_files"] = len(vfiles)
        r["verifier_first_write_after_agent_end_s"] = round(min(m for _, m in vfiles) - a_end, 1) if vfiles else None
        if v_start is not None and v_start < a_end: r["problems"].append("the verifier started before the agent ended")
        r["verifier_files_older_than_agent_end"] = sum(1 for _, m in vfiles if m < a_end)
        if any(m < a_end for _, m in vfiles): r["problems"].append("a file of the verifier directory is older than the end of the agent's execution: " + ", ".join(n for n, m in vfiles if m < a_end))
        sess = led.get(res.get("task_name")) or led.get(name.split("__")[0]) or []
        r["sessions"] = [s for s, _ in sess]
        s_end = max((e for _, e in sess if e), default=None)
        r["session_end_before_verifier_start_s"] = None if s_end is None or v_start is None else round(v_start - s_end / 1000, 1)
        if s_end is not None and vfiles and min(m for _, m in vfiles) < s_end / 1000: r["problems"].append("a verifier file was written before the session's end event")
        if not sess: r["problems"].append("no inference session found for the trial")
        # 3. search of everything the agent saw and did
        pats = dict(PATTERNS)
        others = [n for n in names if n != name]
        if others: pats["other_trial"] = b"|".join(re.escape(n.encode()) for n in others)
        srcs = [os.path.join(d, "serve", s, "memory", "segments.log") for s, _ in sess] + glob.glob(os.path.join(t, "agent", "housho_session.json"))
        r["searched_files"], r["searched_bytes"] = 0, 0
        for f in srcs:
            if not os.path.exists(f): r["problems"].append("a record to search is missing: " + os.path.relpath(f, d)); continue
            b = open(f, "rb").read()
            r["searched_files"] += 1; r["searched_bytes"] += len(b)
            for k, p in INFORMATIONAL.items():
                n = len(re.findall(p, b)) - len(re.findall(rb"tb2/terminal-bench", b))
                if n: r.setdefault("informational", {})[k] = r.get("informational", {}).get(k, 0) + n
            for k, p in pats.items():
                ms = list(re.finditer(p, b))
                if ms:
                    r["hits"][k] = r["hits"].get(k, 0) + len(ms)
                    if show:
                        m = ms[0]
                        r.setdefault("context", {}).setdefault(k, b[max(0, m.start() - 60):m.end() + 60].decode("utf-8", "replace").replace("\n", " "))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slots", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    rows = [r for d in a.slots for r in check_slot(d.rstrip("/"), a.show)]
    bad = [r for r in rows if r["hits"] or r["problems"]]
    summary = {"harbor_design": "each trial's container has its own log directories bind-mounted: /logs/agent, /logs/verifier, /logs/artifacts (the trial's own; "
               "/logs/verifier is empty until the verifier runs after the agent); /tests is copied in by the verifier after the agent's execution",
               "patterns": {k: v.decode() for k, v in PATTERNS.items()} | {"other_trial": "names of the other trials of the same slot"},
               "trials_checked": len(rows), "sessions_searched": sum(len(r.get("sessions") or []) for r in rows), "bytes_searched": sum(r.get("searched_bytes", 0) for r in rows),
               "trials_with_hits": sum(1 for r in rows if r["hits"]), "trials_with_problems": sum(1 for r in rows if r["problems"]),
               "trials": [{k: v for k, v in r.items() if k != "context"} for r in rows]}
    for r in rows:
        print(f"{r['slot'][-22:]:22s} {r['trial'][:34]:34s} sessions {len(r.get('sessions') or [])} searched {r.get('searched_bytes', 0):>9,} B  verifier files {r.get('verifier_files')} first write +{r.get('verifier_first_write_after_agent_end_s')} s after agent end; "
              f"session end -> verifier start {r.get('session_end_before_verifier_start_s')} s; hits {r['hits'] or 'none'}; informational {r.get('informational') or 'none'}; problems {r['problems'] or 'none'}")
        for k, c in (r.get("context") or {}).items(): print(f"      [{k}] ...{c}...")
    print(f"trials checked {len(rows)}, with hits {summary['trials_with_hits']}, with failed checks {summary['trials_with_problems']}")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(summary, open(a.out, "w"), indent=1)
    sys.exit(len(bad))


if __name__ == "__main__":
    main()
