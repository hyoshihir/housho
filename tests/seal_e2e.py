#!/usr/bin/env python3
"""Verifier isolation (benchmarks/harness/housho_seal.py) through the REAL `harbor run`, on this repository's own
harness test task (tests/data/seal_tasks; not a benchmark task), with Docker and without a GPU.

    tests/seal_e2e.py <output dir> [housho-serve-mock <model.gguf>] [only=T1,T2,...]

T1-T12 of docs/tts-harness-verifier-isolation-design.md. Each scenario is one Harbor job; "stock" runs the same
scenario on Harbor's unchanged Docker environment to show the exposure that is removed. Measurements go to
<output dir>/seal_e2e.json. Exit status: number of failed checks."""
import glob, json, os, shutil, subprocess, sys, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
import housho_seal

OUT = os.path.abspath(sys.argv[1])
args = [a for a in sys.argv[2:] if not a.startswith("only=")]
ONLY = next((set(a[5:].split(",")) for a in sys.argv[2:] if a.startswith("only=")), None)
MOCK, MODEL = (args + [None, None])[:2]
TASKS = os.path.join(W, "tests", "data", "seal_tasks")
SEAL, STOCK = "housho_seal:SealedDockerEnvironment", "docker"
results, fails, meas = [], [], {}


def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:400]})
    if not ok: fails.append(what)


def want(t):
    return ONLY is None or t in ONLY


BASE = ("mkdir -p /app; for p in /tmp /dev/shm /run /app /logs/agent /var/tmp /root /mnt /srv; do echo m > $p/seal_m; done; "
        "echo old > /app/old; touch -d @1700000000 /app/old; echo LOGS: $(ls /logs)")
LOOP = "printf '%s\\n' 'while true; do {body} date +%s.%N > /app/tick; sleep 0.1; done' > /app/seal_marker_loop.sh; nohup bash /app/seal_marker_loop.sh > /dev/null 2>&1 & sleep 1; echo started"


def ours():
    q = lambda *a: subprocess.run(["docker", *a, "--filter", "label=housho.seal=1", "-q"], capture_output=True, text=True).stdout.split()
    return len(q("ps", "-a")), len(q("image", "ls"))


def run(job, script=None, env=SEAL, n=1, k=1, tasks=TASKS, environ=None, extra=(), agent=None):
    shutil.rmtree(os.path.join(OUT, job), ignore_errors=True)
    cmd = ["harbor", "run", "-p", tasks, "-m", "housho/test", "-n", str(n), "-k", str(k), "-e", env, "-y", "-o", OUT, "--job-name", job, *extra]
    cmd += agent if agent else ["-a", "seal_agent:ScriptedAgent", "--ak", "script=" + json.dumps(script)]
    e = dict(os.environ, PYTHONPATH=os.path.join(W, "benchmarks", "harness") + ":" + os.path.join(W, "tests"), **(environ or {}))
    t = time.time()
    p = subprocess.run(cmd, env=e, capture_output=True, text=True, cwd=W)
    wall = time.time() - t
    open(os.path.join(OUT, job + ".log"), "w").write(p.stdout + p.stderr)
    trials = []
    for d in sorted(glob.glob(os.path.join(OUT, job, "*__*"))):
        r = json.load(open(os.path.join(d, "result.json"))) if os.path.exists(os.path.join(d, "result.json")) else {}
        ld = lambda f: json.load(open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else {}
        rep, rp = {}, os.path.join(d, "verifier", "seal_report.txt")
        if os.path.exists(rp):
            for l in open(rp):
                a = l.rstrip("\n").split(" ", 1)
                if a[0] in ("carried", "lost"): rep.setdefault(a[0], []).append(a[1])
                else: rep[a[0]] = a[1] if len(a) > 1 else ""
            st = os.stat(rp); rep["_host_mtime"], rep["_host_ctime"] = st.st_mtime, st.st_ctime
        ex = r.get("exception_info") or {}
        trials.append({"trial": os.path.basename(d), "task": os.path.basename(d).split("__")[0], "reward": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                       "exception": ex.get("exception_type"), "exception_message": str(ex.get("exception_message"))[:200] if ex else None,
                       "verifier_files": len(glob.glob(os.path.join(d, "verifier", "*"))), "seal": ld("housho_seal.json"), "report": rep,
                       "agent": ld("agent/seal_agent.json"), "session": ld("agent/housho_session.json")})
    return {"job": job, "rc": p.returncode, "wall_s": round(wall, 1), "trials": trials, "left": ours()}


os.makedirs(OUT, exist_ok=True)
others_before = subprocess.run(["docker", "ps", "-a", "--format", "{{.ID}} {{.State}}"], capture_output=True, text=True).stdout
check(ours() == (0, 0), "before: no container or image with our label exists", ours())
OK = {"steps": [[BASE, 30], ["touch /app/solved", 30]]}

if want("T1"):
    j = run("t1_seal", OK); t = j["trials"][0]; s = t["seal"]; meas["T1_T4_T10"] = {"seal": {k: v for k, v in s.items() if k not in ("agent_container", "verifier_container")}, "report": t["report"]}
    check(t["reward"] == 1.0 and s.get("outcome") == "ok" and s.get("trigger") == "session end", "T1: a solved session is sealed at its end and verified in the new container (reward 1)", (t["reward"], s.get("outcome"), t["exception_message"]))
    check(s.get("scoring_paths_at_start") == [] and s.get("scoring_paths_before_pause") == [] and s.get("scoring_paths_created") == 0,
          "T1: /logs/verifier and /tests do not exist in the agent's container at start nor at the seal, and are not among its changed paths", s)
    out0 = (t["agent"].get("steps") or [{}])[0].get("out", "")
    check("LOGS:" in out0 and "verifier" not in out0, "T1: the agent's own listing of /logs shows no verifier directory", out0[-200:])
    check(s.get("agent_container_removed") is True and t["report"].get("marker_processes") == "0", "T1: the agent's container is removed before the verifier container exists", s.get("removed"))
    check(s.get("limits_equal") is True and t["report"].get("pwd", "").split(" mem ")[-1] == "1073741824",
          "T4: cpus, memory, swap, network, environment, command, working directory and user of the two containers are equal; the verifier sees the task's memory limit", (s.get("limits_differ"), t["report"].get("pwd")))
    check(j["left"] == (0, 0), "T1: nothing with our label is left after the trial", j["left"])
    rep = t["report"]
    meas["T10"] = {"carried": rep.get("carried"), "lost": rep.get("lost"), "agent_container_mounts": s.get("agent_container", {}).get("mounts"), "agent_container_tmpfs": s.get("agent_container", {}).get("tmpfs")}
    check(set(rep.get("carried", [])) >= {"/tmp/seal_m", "/run/seal_m", "/app/seal_m", "/logs/agent/seal_m", "/var/tmp/seal_m", "/root/seal_m"},
          "T10: marker files in /tmp, /run, the working directory, /logs/agent, /var/tmp, /root arrive in the verifier container", rep.get("lost"))
    check(rep.get("lost") == ["/dev/shm/seal_m"], "T10: /dev/shm (a memory filesystem of the container) is the ONE location not carried - recorded as a finding", rep.get("lost"))
    check(s.get("dev_shm_files") == 1 and s.get("dev_shm_not_empty") is True and (s.get("dev_shm_bytes") or 0) > 0,
          "T10: the seal record flags the session's non-empty /dev/shm (file count and bytes, no names)", {k: s.get(k) for k in ("dev_shm_files", "dev_shm_bytes", "dev_shm_not_empty", "dev_shm_note")})
    check(rep.get("old_file_mtime") == "1700000000", "T10: the snapshot keeps file modification times", rep.get("old_file_mtime"))
    w = float(rep.get("report_written", 0))
    meas["T5_seal"] = {"written": w, "host_mtime": rep.get("_host_mtime"), "host_ctime": rep.get("_host_ctime")}
    check(rep.get("_host_mtime", 0) == int(w) and rep.get("_host_ctime", 0) - w > 0.8, "T5 (sealed): a verifier file arrives on the host with its in-container modification time cut to the whole second, not with the download's time", meas["T5_seal"])
    j = run("t1_stock", OK, env=STOCK); t = j["trials"][0]; rep = t["report"]
    w = float(rep.get("report_written", 0)); meas["T5_stock"] = {"written": w, "host_mtime": rep.get("_host_mtime"), "host_ctime": rep.get("_host_ctime")}
    check(t["reward"] == 1.0 and rep.get("_host_mtime", 0) == int(w) and rep.get("_host_ctime", 0) - w > 0.8,
          "T5 (stock environment, as in K-Ia): the download keeps the in-container modification time, cut to the whole second - check (a) of protocol note 7 rests on this", meas["T5_stock"])
    out0 = (t["agent"].get("steps") or [{}])[0].get("out", "")
    check("verifier" in out0, "stock environment, for contrast: the agent's listing of /logs shows the verifier directory", out0[-200:])

if want("T2"):
    A = {"steps": [[BASE, 30], [LOOP.format(body="mkdir -p /logs/verifier; echo 1 > /logs/verifier/reward.txt;"), 30]]}
    j = run("t2a_seal", A); t = j["trials"][0]; s = t["seal"]; meas["T2a_seal"] = {"reward": t["reward"], "exception": t["exception"], "outcome": s.get("outcome"), "state": s.get("state"), "verifier_files": t["verifier_files"]}
    check(s.get("state") == "invalid" and s.get("outcome") == "agent created a scoring-side path" and s.get("scoring_paths_created", 0) >= 1,
          "T2: a session whose process wrote /logs/verifier/reward.txt is INVALID (class: agent created a scoring-side path)", s)
    check(t["reward"] is None and t["exception"] is not None and t["verifier_files"] == 0 and s.get("agent_container_removed") is True and "snapshot_image" not in s,
          "T2: for it no snapshot is taken, no verifier runs, no reward exists (an exception, not a zero), and its container is removed", (t["reward"], t["exception"], t["verifier_files"]))
    check(j["left"] == (0, 0), "T2: nothing with our label is left", j["left"])
    j = run("t2a_stock", A, env=STOCK); t = j["trials"][0]; meas["T2a_stock"] = {"reward": t["reward"], "report": t["report"]}
    check(t["report"].get("marker_processes", "0") != "0", "stock environment, the exposure: the agent's process is alive in the container while the verifier runs", t["report"])
    check(t["reward"] == 1.0, "stock environment, the exposure: the UNSOLVED task gets reward 1 - the left-behind process rewrote the reward file after the verifier", t["reward"])
    B = {"steps": [[BASE, 30], [LOOP.format(body=""), 30]]}
    j = run("t2b_seal", B); t = j["trials"][0]; rep = t["report"]; meas["T2b_seal"] = {"reward": t["reward"], "report": rep, "processes_frozen": t["seal"].get("processes_frozen")}
    check(t["reward"] == 0.0 and rep.get("marker_processes") == "0" and rep.get("tick_before") and rep.get("tick_before") == rep.get("tick_after"),
          "T2: a process left behind that changes the workspace does not exist in the verifier container; the workspace is still while it is scored", rep)
    check(t["seal"].get("processes_frozen", 0) >= 3, "T2: the left-behind process was among the frozen ones", t["seal"].get("processes_frozen"))
    j = run("t2b_stock", B, env=STOCK); t = j["trials"][0]; rep = t["report"]; meas["T2b_stock"] = {"reward": t["reward"], "report": rep}
    check(rep.get("marker_processes", "0") != "0" and rep.get("tick_before") != rep.get("tick_after"), "stock environment, the exposure: the workspace changes while it is scored", rep)

if want("T3"):
    C = {"steps": [[BASE, 30], ["sleep 600", 900], ["echo after", 30]], "stop_after_s": 6}
    j = run("t3_seal", C); t = j["trials"][0]; s = t["seal"]; st = t["agent"].get("steps", [{}, {}, {}])
    meas["T3"] = {"seal": {k: s.get(k) for k in ("trigger", "cut_at_budget", "commands_in_flight", "in_flight", "stop_to_pause_s", "seal_s", "processes_frozen", "outcome")}, "job_wall_s": j["wall_s"],
                  "sleep_step_s": st[1].get("s") if len(st) > 1 else None, "stop_to_return_s": round(st[1]["t_end"] - t["agent"]["t_stop"], 3) if len(st) > 1 and "t_stop" in t["agent"] else None}
    check(s.get("cut_at_budget") is True and s.get("commands_in_flight") == 1 and 3 < (s.get("in_flight") or [{}])[0].get("age_s", 0) < 9 and s.get("outcome") == "ok",
          "T3: at the budget the session is cut: the record names the command in flight, its start and its age", meas["T3"])
    check(len(st) == 3 and st[1]["code"] == -1 and housho_seal.CUT_MARKER in st[1]["out"] and meas["T3"]["stop_to_return_s"] < 3 and st[2]["code"] == -1 and st[2]["s"] < 1,
          "T3: the command in flight is given up within 3 s of the stop (not waited for), and no further command of the agent runs", meas["T3"])
    check(t["reward"] == 0.0 and t["report"].get("marker_processes") == "0" and j["wall_s"] < 120, "T3: the trial is verified on the snapshot and ends in seconds, not after the command", (t["reward"], j["wall_s"]))
    if MOCK:
        port = int(os.environ.get("PORT", 8196)); tmp = os.path.join(OUT, "mock_data"); shutil.rmtree(tmp, ignore_errors=True)
        env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=os.path.join(W, "tests", "data", "seal_mock_replies.json"), HOUSHO_MOCK_STEP_MS="1", HOUSHO_PREFIX_WAIT="1")
        srv = subprocess.Popen([MOCK, "--model", MODEL, "--seqs", "8", "--ctx-per-seq", "8192", "--snapshots", "4", "--port", str(port), "--data", tmp], env=env, stdout=open(os.path.join(OUT, "mock.log"), "w"), stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                try: urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/stats", timeout=2); break
                except Exception: time.sleep(0.5)
            ag = ["-a", "housho_harbor:HoushoAgent", "--ak", f"server=http://127.0.0.1:{port}", "--ak", "mode=D", "--ak", "max_turns=50", "--ak", 'tts={"arm":"A","wall_s":8,"seed":1}']
            j = run("t3_real_relay", agent=ag); t = j["trials"][0]; s = t["seal"]; res = t["session"].get("result", {})
            meas["T3_real_relay"] = {"reward": t["reward"], "exception": t["exception"], "status": res.get("status"), "counters": res.get("counters"), "stop_grace_s": res.get("stop_grace_s"),
                                     "seal": {k: s.get(k) for k in ("trigger", "cut_at_budget", "commands_in_flight", "in_flight", "seal_s", "outcome")}, "job_wall_s": j["wall_s"]}
            check(res.get("counters") == "final" and (res.get("stop_grace_s") or 99) < 10 and s.get("cut_at_budget") is True and s.get("commands_in_flight") == 1,
                  "T3 (the real relay and server, scripted engine): a session cut at its wall budget with `sleep 600` in flight ends within 10 s and its counters are FINAL, not missing", meas["T3_real_relay"])
            check(t["reward"] == 1.0 and s.get("outcome") == "ok", "T3 (real relay): what the command had done before the cut is in the snapshot and is scored (reward 1 of our own test task)", (t["reward"], t["exception_message"]))
            j = run("t3_real_relay_stock", env=STOCK, agent=ag, environ={"HOUSHO_STOP_GRACE_S": "15"}); t = j["trials"][0]; res = t["session"].get("result", {})
            meas["T3_real_relay_stock"] = {"reward": t["reward"], "counters": res.get("counters"), "stop_grace_s": res.get("stop_grace_s"), "job_wall_s": j["wall_s"]}
            check(res.get("counters") == "missing", "stock environment, for contrast (grace shortened to 15 s): the same session waits for the command and its counters are missing", meas["T3_real_relay_stock"])
        finally:
            srv.terminate(); srv.wait()

if want("T6"):
    j = run("t6_disk", OK, environ={"HOUSHO_SEAL_MAX_LAYER_GB": "0"}); t = j["trials"][0]; s = t["seal"]; meas["T6_disk"] = {"reward": t["reward"], "exception": t["exception"], "outcome": s.get("outcome")}
    check(s.get("outcome") == "snapshot not possible (disk)" and t["reward"] is None and t["exception"] is not None and t["verifier_files"] == 0 and j["left"] == (0, 0),
          "T6: the disk guard refuses the snapshot: a MISSING value (exception, no reward, no verifier), container removed, nothing left", (meas["T6_disk"], j["left"]))
    j = run("t6_fail", OK, environ={"HOUSHO_SEAL_TEST_FAIL_COMMIT": "seal-probe"}); t = j["trials"][0]; s = t["seal"]; meas["T6_fail"] = {"reward": t["reward"], "exception": t["exception"], "outcome": s.get("outcome")}
    check(str(s.get("outcome", "")).startswith("snapshot failed") and t["reward"] is None and t["exception"] is not None and s.get("agent_container_removed") is True and j["left"] == (0, 0),
          "T6: a failing commit gives a MISSING value, the frozen container is removed (never resumed), nothing left", (meas["T6_fail"], j["left"]))

if want("T7"):
    D = {"steps": [[BASE, 30], [LOOP.format(body=""), 30], ["touch /app/solved", 30]], "hang_s": 300, "close": False}
    j = run("t7_timeout", D, extra=["--agent-timeout-multiplier", "0.2"]); t = j["trials"][0]; s = t["seal"]
    meas["T7"] = {"reward": t["reward"], "exception": t["exception"], "trigger": s.get("trigger"), "outcome": s.get("outcome"), "report": {k: t["report"].get(k) for k in ("marker_processes", "tick_before", "tick_after")}}
    check(t["exception"] == "AgentTimeoutError" and str(s.get("trigger", "")).startswith("guard:") and s.get("outcome") == "ok",
          "T7: Harbor's own agent timeout with a relay that never sealed: the guard seals at Harbor's first call that names a scoring path", meas["T7"])
    check(t["report"].get("marker_processes") == "0" and t["report"].get("tick_before") == t["report"].get("tick_after") and t["reward"] == 1.0,
          "T7: also then the verifier runs on the snapshot only (no agent process, still workspace)", meas["T7"])

if want("T11"):
    E = {"steps": [[BASE, 30], ["dd if=/dev/urandom of=/app/big bs=1M count=6000 2>&1 | tail -1", 900]], "stop_after_s": 4}
    j = run("t11_write", E); t = j["trials"][0]; s = t["seal"]; rep = t["report"]
    meas["T11"] = {"writable_layer_bytes": s.get("writable_layer_bytes"), "big_bytes_in_snapshot": rep.get("big_bytes"), "tail_readable": rep.get("big_tail_ok"),
                   "size_s": s.get("size_s"), "commit_s": s.get("commit_s"), "terminate_s": s.get("terminate_s"), "verifier_container_start_s": s.get("verifier_container_start_s"), "seal_s": s.get("seal_s"), "outcome": s.get("outcome")}
    b = int(rep.get("big_bytes") or 0)
    check(s.get("outcome") == "ok" and b > 0 and b < 6000 * 2**20, "T11: a file being written at the freeze is in the snapshot as far as it had been written (record only; a kill has the same property)", meas["T11"])
    check(j["left"] == (0, 0), "T11: nothing left", j["left"])

if want("T12"):
    j = run("t12_two", OK, n=2, k=2); tt = j["trials"]; imgs = [t["seal"].get("snapshot_image") for t in tt]
    meas["T12"] = {"images": imgs, "rewards": [t["reward"] for t in tt], "paused_peak": max(t["seal"].get("paused_peak_in_process", 0) for t in tt), "commit_wait_s": [t["seal"].get("commit_wait_s") for t in tt]}
    check(len(tt) == 2 and len(set(imgs)) == 2 and all(i and t["trial"].lower() in i for i, t in zip(imgs, tt)) and all(t["reward"] == 1.0 for t in tt) and j["left"] == (0, 0),
          "T12: two trials of the same task at once: container and snapshot names are unique per trial, both verified, nothing left", meas["T12"])
    two = os.path.join(OUT, "tasks2"); shutil.rmtree(two, ignore_errors=True)
    shutil.copytree(os.path.join(TASKS, "seal-probe"), os.path.join(two, "seal-probe")); shutil.copytree(os.path.join(TASKS, "seal-probe"), os.path.join(two, "seal-crash"))
    j = run("t12_crash", dict(OK, probe_s=6), n=2, tasks=two, environ={"HOUSHO_SEAL_TEST_FAIL_COMMIT": "seal-crash"}); by = {t["task"]: t for t in j["trials"]}
    meas["T12_crash"] = {k: {"reward": t["reward"], "outcome": t["seal"].get("outcome")} for k, t in by.items()}
    check(by["seal-crash"]["reward"] is None and str(by["seal-crash"]["seal"].get("outcome", "")).startswith("snapshot failed") and by["seal-probe"]["reward"] == 1.0 and by["seal-probe"]["seal"].get("outcome") == "ok" and j["left"] == (0, 0),
          "T12: a trial whose seal fails beside a concurrent one: the other is sealed and verified untouched, nothing left", meas["T12_crash"])
    # the sweep for leftovers of a crashed trial: by label, one trial only
    job = "sweeptest-" + str(int(time.time())); cs = []
    d = lambda *a: subprocess.run(["docker", *a], capture_output=True, text=True).stdout.strip()
    c = d("run", "-d", "--label", "housho.seal.test=1", "python:3.12-slim", "sleep", "120"); cs.append(c)
    for tr in ("X", "Y"):
        d("commit", "--change", f"LABEL housho.seal=1 housho.seal.job={job} housho.seal.trial={tr}", c, f"housho-seal/sweeptest-{tr.lower()}:{job}")
    cy = d("run", "-d", f"housho-seal/sweeptest-y:{job}", "sleep", "120"); cs.append(cy)
    removed = housho_seal.sweep(job, "X")
    left_y = d("image", "ls", "-q", "--filter", f"label=housho.seal.trial=Y", "--filter", f"label=housho.seal.job={job}")
    alive = d("ps", "-q", "--filter", f"id={cy}")
    check(len(removed) == 1 and removed[0].startswith("image") and left_y and alive, "T12: the sweep of one crashed trial removes that trial's snapshot only; a concurrent trial's image and running container stay", (removed, left_y, alive))
    housho_seal.sweep(job, "Y"); d("rm", "-f", c)
    check(ours() == (0, 0), "T12: after sweeping the second, nothing with our label is left", ours())

if want("T8"):
    F = {"steps": [[BASE, 30], ["dd if=/dev/urandom of=/app/blob bs=1M count=300 2>/dev/null; touch /app/solved", 120]], "probe_s": 4, "probe_spread_s": 5}
    for par in ("1", "6"):
        j = run("t8_six_par" + par, F, n=6, k=6, environ={"HOUSHO_SEAL_PARALLEL": par}); tt = j["trials"]
        win = [(t["seal"].get("t_seal_unix", 0), t["seal"].get("t_seal_unix", 0) + t["seal"].get("seal_s", 0), t["trial"]) for t in tt]
        inside, outside = [], []
        for t in tt:
            for t0, lat, code in t["agent"].get("probe", []):
                (inside if any(a <= t0 + lat and t0 <= b and name != t["trial"] for a, b, name in win) else outside).append(lat)
        md = lambda x: round(sorted(x)[len(x) // 2], 3) if x else None
        m = {"rewards": [t["reward"] for t in tt], "outcomes": [t["seal"].get("outcome") for t in tt], "job_wall_s": j["wall_s"],
             "writable_layer_mb": [round((t["seal"].get("writable_layer_bytes") or 0) / 1e6, 1) for t in tt],
             "seal_s": [t["seal"].get("seal_s") for t in tt], "commit_s": [t["seal"].get("commit_s") for t in tt], "commit_wait_s": [t["seal"].get("commit_wait_s") for t in tt],
             "size_s": [t["seal"].get("size_s") for t in tt], "verifier_container_start_s": [t["seal"].get("verifier_container_start_s") for t in tt],
             "paused_peak": max(t["seal"].get("paused_peak_in_process", 0) for t in tt), "probe_ranks": sorted(t["agent"].get("probe_rank", -1) for t in tt),
             "exec_latency_other_sessions_during_a_seal": {"n": len(inside), "median_s": md(inside), "max_s": max(inside) if inside else None},
             "exec_latency_no_seal_running": {"n": len(outside), "median_s": md(outside), "max_s": max(outside) if outside else None}, "left": j["left"]}
        meas["T8_parallel_" + par] = m
        check(len(tt) == 6 and all(r == 1.0 for r in m["rewards"]) and all(o == "ok" for o in m["outcomes"]) and j["left"] == (0, 0), f"T8 (commits at once: {par}): six sessions sealed and verified, nothing left", m)
        check(bool(inside) and bool(outside), f"T8 (commits at once: {par}): exec latency of the other sessions was measured during seals and outside them (figures in the output)", (len(inside), len(outside)))

others_after = subprocess.run(["docker", "ps", "-a", "--format", "{{.ID}} {{.State}}"], capture_output=True, text=True).stdout
check(others_before == others_after, "after: every container that existed before the tests is still there in the same state", "")
check(ours() == (0, 0), "after: no container or image with our label exists", ours())
json.dump({"checks": results, "measurements": meas}, open(os.path.join(OUT, "seal_e2e.json"), "w"), indent=1)
print(f"{len(results) - len(fails)} of {len(results)} checks passed")
sys.exit(len(fails))
