#!/usr/bin/env python3
"""Start-up time of llama-server under the GPU lane: mmap (no prefetch) vs prefetch vs --load-mode dio, cold and warm.

Runs scripts/serve_llamacpp_rtx4090.sh on test ports (gate 20567, lane 20565, llama-server 20566) with its own data
directory, so every start takes a normal lease in ComfyUI's queue and the live service is not touched (it yields).
Each run waits until the CPU is under 30 % busy; the wait in the queue is reported apart (granted_s). Cold = the three model files dropped from the page cache (posix_fadvise DONTNEED, checked with mincore);
warm = read into the page cache first. One 1-token request per start.
Usage: python3 benchmarks/rtx4090/cold_start_bench.py OUT.jsonl [--reps 3]"""
import argparse, importlib.util, json, os, re, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
G = Path.home() / "models/muse/gguf"
FILES = [G / "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-UD-IQ4_XS.gguf", G / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
         G / "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"]
MODES = {"mmap": {"LANE_PREFETCH": "0"}, "prefetch": {"LANE_PREFETCH": "4"},
         "dio": {"LANE_PREFETCH": "0", "LLAMA_ARG_LOAD_MODE": "dio"}}
LANE = "http://127.0.0.1:20565"
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()

# reuse the lane's page cache reader (gpu_lane parses sys.argv on import)
argv, sys.argv = sys.argv, ["gpu_lane", "--", "x"]
spec = importlib.util.spec_from_file_location("gpu_lane", ROOT / "scripts/gpu_lane.py")
lane_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lane_mod)
sys.argv = argv
PF = lane_mod.Prefetch([str(f) for f in FILES], 4)


def missing_share():
    miss = total = 0
    for f in FILES:
        fd = os.open(f, os.O_RDONLY)
        n = os.fstat(fd).st_size
        miss += len(PF.missing(fd, n))
        total += -(-n // PF.CHUNK)
        os.close(fd)
    return miss / total


def prepare(cache):
    if cache == "warm":
        PF.start()
        PF.thread.join()
    else:
        for f in FILES:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
    return missing_share()


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def cpu_busy(dt=3):
    def snap():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        return sum(v), v[3] + v[4]
    a = snap()
    time.sleep(dt)
    b = snap()
    return 1 - (b[1] - a[1]) / max(1, b[0] - a[0])


def wait_quiet():
    """Until the CPU is mostly free. ComfyUI's queue may be busy: ready_s counts from the grant, not from the request."""
    while True:
        busy = cpu_busy()
        if busy < 0.3:
            return round(busy, 2)
        time.sleep(3)


def one(mode, cache):
    while get("http://127.0.0.1:20563/lane")["state"] != "down":   # the live service has the files mapped
        time.sleep(2)
    d = tempfile.mkdtemp(prefix="housho-cold-")
    env = dict(os.environ, DATA_DIR=d, UPSTREAM_PORT="20565", LANE_IDLE_S="1", LANE_YIELD_S="1", **MODES[mode])
    env.pop("WEB_PORT", None)
    p = subprocess.Popen(["bash", "scripts/serve_llamacpp_rtx4090.sh", "20567"], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        for _ in range(60):
            try:
                get(LANE + "/lane")
                break
            except OSError:
                time.sleep(0.5)
        busy = wait_quiet()
        miss = prepare(cache)
        body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}).encode()
        t0 = time.time()
        with urllib.request.urlopen(urllib.request.Request(LANE + "/v1/chat/completions", body,
                                    {"Content-Type": "application/json"}), timeout=2400) as r:
            r.read()
        first = time.time() - t0
        for _ in range(120):
            if get(LANE + "/lane")["state"] == "down":
                break
            time.sleep(0.5)
        lane = Path(d, "gpu_lane.log").read_text()
        srv = Path(d, "llama-server.log").read_text()
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(60)
        shutil.rmtree(d, ignore_errors=True)
    granted = float(re.search(r"granted after ([\d.]+)", lane)[1])
    row = {"mode": mode, "cache": cache, "missing": round(miss, 3), "granted_s": granted,
           "ready_s": float(re.search(r"ready in ([\d.]+)", lane)[1]), "first_token_s": round(first, 1),
           "after_grant_s": round(first - granted, 1), "prefetch": re.findall(r"prefetch (.*)", lane),
           "cpu_busy_before": busy, "cpu_busy_after": round(cpu_busy(), 2), "load1": round(os.getloadavg()[0], 1), "time": time.strftime("%F %T")}

    def stamp(pat):
        m = re.search(r"^(\d+)\.(\d+)\.(\d+)\.\d+ .*" + pat, srv, re.M)
        return m and int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000
    row["phases_s"] = {"main_done": stamp("loading draft model"), "mmproj_done": stamp("loaded multimodal"),
                       "loaded": stamp("model loaded")}
    return row


signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # run the finally blocks: no leftover lane or lease
with open(args.out, "a") as out:
    names = list(MODES)
    for rep in range(args.reps):
        for cache in ("cold", "warm"):
            for mode in names[rep % 3:] + names[:rep % 3]:
                try:
                    row = one(mode, cache)
                except Exception as e:  # noqa: BLE001 - keep the other runs
                    row = {"mode": mode, "cache": cache, "error": repr(e)}
                print(json.dumps(row), flush=True)
                out.write(json.dumps(row) + "\n")
                out.flush()
                time.sleep(3)
