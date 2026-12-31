#!/usr/bin/env python3
"""Reproduce housho-xek: after a restart llama-server aborts with "pos_min == -1, but n_past > 0" when a slot copies a
shared prefix from a slot whose context was restored from the cache (it only has the last window of the SWA cells).

Runs scripts/serve_llamacpp_rtx4090.sh on test ports (gate 20567, lane 20565, llama-server 20566) with its own data
directory, under a normal lease in ComfyUI's queue. LLAMA_BIN selects the llama-server build. Chats share a system
prompt. A trial is a trigger, then one of these, written trigger:kind:
  short   a saved ~26k-token chat goes on, and a new request that shares only its ~1.7k-token system prompt comes at
          the same time. (With a larger share, 3.7k of 10k, the new request restores the saved chat too and does not
          copy from the busy slot.) No crash if the new request gets its slot first. Each trial has its own system
          prompt and saves its chat before the trigger.
  late    the same, but the new request comes while the first one is already generating (the surest and shortest)
  full    four overlapping requests on saved ~33k-token chats, which do not fit the 64k pool together
Triggers:
  none    no restart (control)         idle    llama-server stopped when idle, the burst starts it again
  vision  a picture request switches to the 48k profile first
  back    a picture, then a text too long for the 48k profile switches back to 64k
Exit code: 0 no crash, 1 a crash, 2 other failures (HTTP errors, lost cache on a request that ran alone), 3 not run.
Usage: python3 benchmarks/rtx4090/kv_restore_crash.py [--trials idle:short,none:full,vision:late] [--tokens 33000] [--minutes 12]
         [--data-dir DIR]"""
import argparse, base64, json, os, random, re, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time
import urllib.error, urllib.request, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE, LANE = "http://127.0.0.1:20567", "http://127.0.0.1:20565"
ap = argparse.ArgumentParser()
ap.add_argument("--trials", default="idle:late,vision:late,vision:short,back:late,idle:full,none:full")
ap.add_argument("--tokens", type=int, default=33000, help="tokens per chat in the full scenario")
ap.add_argument("--short-tokens", type=int, default=26000, help="tokens per chat in short and late")
ap.add_argument("--short-prefix", type=int, default=1500, help="the same as --prefix, in short and late")
ap.add_argument("--prefix", type=int, default=3500, help="tokens of the shared system prompt")
ap.add_argument("--minutes", type=float, default=12, help="start no new trial after this time")
ap.add_argument("--data-dir", default="", help="kept afterwards; default: a temporary directory, deleted")
args = ap.parse_args()

WORDS = ("time year people way day man thing woman life child world school state family student group country problem hand "
         "part place case week company system program question work number night point home water room mother area money "
         "story fact month lot right study book eye job word business issue side kind head house service friend father").split()


def words(seed, n):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


SYSTEM = {"role": "system", "content": "You keep notes. " + words("system", args.prefix)}


def png():
    """A 448x448 single-colour PNG."""
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = (b"\0" + b"\x20\x80\xc0" * 448) * 448
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 448, 448, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


PICTURE = [{"role": "user", "content": [{"type": "image_url", "image_url": {
    "url": "data:image/png;base64," + base64.b64encode(png()).decode()}}, {"type": "text", "text": "Which colour?"}]}]


def lane():
    with urllib.request.urlopen(LANE + "/lane", timeout=10) as r:
        return json.load(r)


def ask(label, msgs, n, out):
    t = time.time()
    row = {"label": label}
    try:
        req = urllib.request.Request(GATE + "/v1/chat/completions", json.dumps({"messages": msgs, "max_tokens": n,
                                     "temperature": 0}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1200) as r:
            u = json.load(r)["usage"]
        row.update(prompt=u["prompt_tokens"], cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"))
    except urllib.error.HTTPError as e:
        row["error"] = f"HTTP {e.code} {e.read()[:200].decode('utf-8', 'replace')}"
    except (OSError, ValueError, KeyError) as e:
        row["error"] = repr(e)
    row["s"] = round(time.time() - t, 1)
    out.append(row)
    return row


def ports_free():
    for p in (20565, 20566, 20567):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) == 0:
                return False
    return True


def crashes(d):
    try:
        return (d / "gpu_lane.log").read_text().count("llama-server exited")
    except OSError:
        return 0


def size_of(d):
    try:
        return (d / "llama-server.log").stat().st_size
    except OSError:
        return 0


def threads_alive(ts):
    return any(t.is_alive() for t in ts)


def generating(d, mark):
    """llama-server has launched a slot since `mark` (bytes of its log)."""
    try:
        with open(d / "llama-server.log", "rb") as f:
            f.seek(mark)
            return b"launch_slot_" in f.read()
    except OSError:
        return False


def main():
    if not ports_free():
        print("ports 20565-20567 are in use; not starting")
        return 3
    d = Path(args.data_dir or tempfile.mkdtemp(prefix="housho-xek-")).resolve()
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DATA_DIR=str(d), UPSTREAM_PORT="20565", LANE_IDLE_S="4", LANE_YIELD_S="4")
    env.pop("WEB_PORT", None)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # run the finally block
    p = subprocess.Popen(["bash", "scripts/serve_llamacpp_rtx4090.sh", "20567"], cwd=ROOT, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    t0, bad, summary = time.time(), 0, []
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(GATE + "/health", timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        chats = {}
        trials = [(t.split(":") + ["short"])[:2] for t in args.trials.split(",")]
        for name in "ABC" if any(k == "full" for _, k in trials) else "":   # each start saves the previous context
            chats[name] = [SYSTEM, {"role": "user", "content": f"Notes {name}: " + words(name, args.tokens - args.prefix)}]
            print("fill", json.dumps(ask(name, chats[name], 4, [])), flush=True)
            chats[name] = chats[name] + [{"role": "assistant", "content": "Noted."}]
        for i, (trial, kind) in enumerate(trials):
            if time.time() - t0 > args.minutes * 60:
                print("time is up")
                break
            before = crashes(d)
            if kind != "full":
                own = {"role": "system", "content": f"Rules {i} {t0}: " + words(f"system{i}{t0}", args.short_prefix)}
                chats["a"] = [own, {"role": "user", "content": words(f"a{i}", args.short_tokens - args.short_prefix)}]
                chats["new"] = [own, {"role": "user", "content": "Something else. " + words(f"new{i}", 300)}]
                print("fill", json.dumps(ask("a", chats["a"], 4, [])), flush=True)
                chats["a"] = chats["a"] + [{"role": "assistant", "content": "Noted."}]
            if trial != "none":
                while lane()["state"] != "down":
                    time.sleep(0.5)
            if trial in ("vision", "back"):
                r = ask("picture", PICTURE, 1, [])
                print("  ", json.dumps(r), lane()["profile"], flush=True)
            if trial == "back":
                r = ask("long text", [{"role": "user", "content": words("long", 50000)}], 1, [])
                print("  ", json.dumps(r), lane()["profile"], flush=True)
            say = lambda k, q: chats[k] + [{"role": "user", "content": f"{q} {i}: write ten short sentences."}]
            if kind == "full":
                plan = [(0.0, "A", 200), (0.6, "B", 200), (0.9, "A", 60), (1.2, "C", 60)]
            else:
                plan = [(0.0, "a", 900 if kind == "late" else 60), (1.0 if kind == "late" else 0.03, "new", 30)]
            rows, ts = [], []
            start, mark = time.time(), size_of(d)
            for j, (at, k, n) in enumerate(plan):
                if j == 1 and kind == "late":    # the first request is generating, or has already ended
                    while threads_alive(ts) and not generating(d, mark):
                        time.sleep(0.1)
                    start = time.time() - at
                time.sleep(max(0, start + at - time.time()))
                ts.append(threading.Thread(target=ask, args=(f"{k}{j}", say(k, f"q{j}"), n, rows)))
                ts[-1].start()
            for t in ts:
                t.join()
            time.sleep(1.5)                      # the lane notices an exit within 0.5 s
            crash = crashes(d) - before
            errors = [r for r in rows if "error" in r]
            first = next(r for r in rows if r["label"] in ("A0", "a0"))
            lost = not errors and (first.get("cached") or 0) < (args.prefix if kind == "full" else args.short_tokens) * 0.9
            summary.append((f"{trial}:{kind}", crash, len(errors), lost))
            bad = max(bad, 2 if crash else 1 if errors or lost else 0)
            print(f"trial {i} {trial}:{kind}: profile={lane()['profile']} crash={crash} errors={len(errors)} lost_cache={lost}", flush=True)
            for r in sorted(rows, key=lambda r: r["label"][-1]):
                print("   ", json.dumps(r), flush=True)
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)     # the lane stops llama-server and releases its lease
            p.wait(90)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        for _ in range(60):
            if ports_free():
                break
            time.sleep(0.5)
        else:
            os.killpg(p.pid, signal.SIGKILL)
        for f, pat in (("gpu_lane.log", r"exited \(|failed|switching|granted"),
                       ("llama-server.log", r"failed to (find|restore)|pos_min|GGML_ASSERT|copying the first|purging|initializing")):
            if (d / f).exists():
                print(f"-- {f}")
                print("\n".join(x[:230] for x in (d / f).read_text(errors="replace").splitlines() if re.search(pat, x)))
        if not args.data_dir:
            shutil.rmtree(d, ignore_errors=True)
    print("summary (trial, crashes, errors, lost cache):", summary, f"{time.time() - t0:.0f} s")
    return {0: 0, 1: 2, 2: 1}[bad]


sys.exit(main())
