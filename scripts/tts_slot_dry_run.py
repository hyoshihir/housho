#!/usr/bin/env python3
"""Dry run of ONE planned slot of the sealed harness: no GPU, no model, no server. The scripted do-nothing agent
(tests/seal_agent.py) writes, per task, a file of the size of the agent layer in the disk table (nothing for a task
without a measured layer), the session is sealed and the task's own verifier runs on the snapshot. The free space of the
Docker root is sampled every 5 seconds; the planned peak of the slot plan is set against the measured peak.
Rewards of this run mean nothing (nothing was solved) and are not tabulated.

    tts_slot_dry_run.py <slot plan json> <out dir> [--tasks-dir DIR] [--result FILE]"""
import argparse, glob, json, os, subprocess, sys, threading, time

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free():
    s = os.statvfs("/var/lib/docker")
    return s.f_bavail * s.f_frsize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("out")
    ap.add_argument("--tasks-dir", default=os.path.expanduser("~/git/housho-ext/tb2/terminal-bench"))
    ap.add_argument("--result")
    a = ap.parse_args()
    p = json.load(open(a.plan))
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    job = "dry_" + p["slot"]
    r = subprocess.run([sys.executable, "-I", os.path.join(W, "scripts", "tts_slot_plan_check.py"), a.plan, ",".join(p["tasks"]), str(free())], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip())
    if r.returncode:
        sys.exit(8)
    table = json.load(open(p["disk_table"]))
    layer = {t: int((table["tasks"].get(t) or {}).get("agent_layer_bytes") or 0) for t in p["tasks"]}
    script = {"steps": [], "write_mb_by_task": {t: b // 2**20 for t, b in layer.items() if b}}
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            samples.append((time.time(), free())); stop.wait(5)
    th = threading.Thread(target=sample, daemon=True); th.start()
    time.sleep(10)                                       # two samples before anything starts
    cmd = ["harbor", "run", "-p", a.tasks_dir, "-m", "housho/dry", "-n", str(p["concurrency"]), "-k", "1", "-e", "housho_seal:SealedDockerEnvironment", "-y", "-o", out, "--job-name", job + "/harbor",
           "-a", "seal_agent:ScriptedAgent", "--ak", "script=" + json.dumps(script)]
    for t in p["tasks"]:
        cmd += ["-i", t]
    os.makedirs(os.path.join(out, job), exist_ok=True)
    json.dump(p, open(os.path.join(out, job, "slot_plan.json"), "w"), indent=1)
    t0 = time.time()
    h = subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=os.path.join(W, "benchmarks", "harness") + ":" + os.path.join(W, "tests")), capture_output=True, text=True, cwd=W)
    t1 = time.time()
    open(os.path.join(out, job + ".log"), "w").write(h.stdout + h.stderr)
    time.sleep(15); stop.set(); th.join()
    with open(os.path.join(out, job + "_disk.csv"), "w") as f:
        f.write("unix_s,docker_root_free_bytes\n" + "".join(f"{t:.1f},{b}\n" for t, b in samples))
    seals = []
    for d in sorted(glob.glob(os.path.join(out, job, "harbor", "*__*"))):
        sp = os.path.join(d, "housho_seal.json")
        s = json.load(open(sp)) if os.path.exists(sp) else {}
        seals.append({"trial": os.path.basename(d), "state": s.get("state"), "writable_layer_bytes": s.get("writable_layer_bytes"), "commit_s": s.get("commit_s"), "seal_s": s.get("seal_s"),
                      "free_disk_bytes_before_commit": s.get("free_disk_bytes_before_commit"), "snapshot_removed": bool(s.get("snapshot_removed") or s.get("snapshot_removed_by"))})
    before, low, after = samples[0][1], min(b for _, b in samples), samples[-1][1]
    left = subprocess.run(["docker", "ps", "-aq", "--filter", "label=housho.seal"], capture_output=True, text=True).stdout.split() + \
        subprocess.run(["docker", "images", "-q", "--filter", "label=housho.seal"], capture_output=True, text=True).stdout.split()
    res = {"slot": p["slot"], "purpose": p["purpose"], "tasks": p["tasks"], "concurrency": p["concurrency"], "disk_table_sha256": p["disk_table_sha256"], "agent": "scripted, does nothing; writes the table's agent layer",
           "synthetic_layer_bytes": layer, "harbor_exit": h.returncode, "wall_s": round(t1 - t0, 1), "samples": len(samples), "sample_period_s": 5,
           "free_before_bytes": before, "free_min_bytes": low, "free_after_bytes": after, "planned_peak_bytes": p["planned_peak_bytes"], "measured_peak_bytes": before - low,
           "measured_over_planned": round((before - low) / p["planned_peak_bytes"], 3), "guard_bytes": p["guard_bytes"], "margin_above_guard_at_minimum_bytes": low - p["guard_bytes"],
           "guard_fired": any(s["state"] == "failed" for s in seals), "seals": seals, "objects_with_our_label_left": len(left)}
    json.dump(res, open(a.result or os.path.join(out, job + "_result.json"), "w"), indent=1)
    subprocess.run([sys.executable, "-I", os.path.join(W, "scripts", "tts_trial_registry.py"), "record", os.path.join(out, job)])
    subprocess.run([sys.executable, "-I", os.path.join(W, "scripts", "tts_slot_disk_record.py"), os.path.join(out, job), os.path.join(out, job + "_disk.csv"), "--table", p["disk_table"]])
    print(json.dumps({k: v for k, v in res.items() if k != "seals"}, indent=1)); print(json.dumps(seals))


if __name__ == "__main__":
    main()
