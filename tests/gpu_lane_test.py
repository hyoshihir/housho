#!/usr/bin/env python3
"""gpu_lane.py against a fake ComfyUI (prompt queue + HoushoGpuLease routes) and a fake llama-server: no GPU used.

Checks: a request waits for the lease before llama-server starts; streaming and cancel-by-close are relayed;
idle GETs do not wake the lane; the lane stops and releases when idle, when ComfyUI has a pending prompt, and
when the lease is revoked; the next request takes a new lease. Then, on lanes of their own: how long a conversation
is held against a pending prompt (housho-tq5), that no lease prompt is left behind (housho-q3c), and bad answers, SIGTERM and clients that leave. Usage: python3 tests/gpu_lane_test.py"""
import http.client, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Fake:
    """ComfyUI: one worker runs the queue in order. A HoushoGpuLease runs until released, a job "x" for a moment, and a
    job "hold..." until it is taken out of self.running."""

    def __init__(self):
        self.ev = []             # event log
        self.leases = {}         # id -> state
        self.pending, self.running = [], []     # [number, prompt_id, prompt, extra, outputs]
        self.jobs = []           # finished jobs that are not leases
        self.grant_delay = 0.5
        self.baseline = 1000.0   # MiB of VRAM other programs hold, told with a grant
        self.node_delay = 0.0    # a running lease prompt is unknown to /housho_lease for this long
        self.post = None         # POST /prompt: "slow" (queued, answer late), "late" (queued late), "refuse"
        self.post_delay = 2.5
        self.own_ids = False     # an older ComfyUI: the client's prompt_id is ignored
        self.lease_delay = self.queue_delay = 0.0    # GET /housho_lease, GET /queue
        self.queue_gets = 0
        self.no_delete = False
        self.fault = None        # path -> "drop" (no answer), "trunc" (500, cut in its body), JSON to answer, or None
        self.up = None           # llama-server's port
        self.early = []          # leases released while llama-server lived
        self.n = 0
        self.lock = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, o):
                b = json.dumps(o).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                except OSError:
                    pass         # the client gave up

            def bad(self):
                f = fake.fault and fake.fault(self.path)
                if f == "trunc":
                    self.send_response(500)
                    self.send_header("Content-Length", "50")
                    self.end_headers()
                    self.wfile.write(b"x")
                elif f and f != "drop":
                    self.send(200, f)
                return f

            def do_GET(self):
                if not self.bad():
                    self.send(*fake.get(self.path))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
                if not self.bad():
                    self.send(*fake.do(self.path, body))
        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, prompt, pid):
        with self.lock:
            self.n += 1
            self.pending.append([self.n, pid, prompt, {}, ["1"]])
            return pid

    def job(self, name="x"):
        return self.add({"1": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}}}, name)

    def lease(self, lid, pid):
        return self.add({"1": {"class_type": "HoushoGpuLease", "inputs": {"lease_id": lid}}}, pid)

    def llama_alive(self):
        for d in Path("/proc").glob("[0-9]*"):
            try:
                # empty for a zombie; gpu_lane.py's own command line ends with the same words
                if (d / "cmdline").read_bytes().startswith(f"{sys.executable}\0-I\0{llama}\0{self.up}\0".encode()):
                    return True
            except OSError:
                pass
        return False

    def has(self, pid):
        with self.lock:
            return any(i[1] == pid for i in self.pending + self.running)

    def queued_leases(self):
        with self.lock:
            return [i[2]["1"]["inputs"]["lease_id"] for i in self.pending + self.running
                    if i[2]["1"]["class_type"] == "HoushoGpuLease"]

    def work(self):
        while True:
            time.sleep(0.02)
            with self.lock:
                if not self.pending:
                    continue
                item = self.pending.pop(0)
                self.running = [item]
            lid = item[2]["1"]["inputs"].get("lease_id")
            if lid:
                time.sleep(self.node_delay)
                self.leases[lid] = "unloading"
                time.sleep(self.grant_delay)
                if self.leases[lid] == "unloading":
                    self.leases[lid] = "granted"
                    self.ev.append(("granted", lid))
                while self.leases[lid] != "done":
                    time.sleep(0.02)
            else:
                time.sleep(0.2)
                while item[1].startswith("hold") and item in self.running:
                    time.sleep(0.02)
                self.jobs.append(item[1])
            with self.lock:
                self.running = []

    def get(self, path):
        if path == "/queue":
            self.queue_gets += 1
            time.sleep(self.queue_delay)
            with self.lock:
                return 200, {"queue_running": list(self.running), "queue_pending": list(self.pending)}
        if path.startswith("/housho_lease/"):
            time.sleep(self.lease_delay)
            lid = path.split("/")[2]
            if lid not in self.leases:
                return 404, {"state": "unknown"}
            return 200, {"state": self.leases[lid], "baseline": self.baseline}
        return (200, {}) if path.startswith("/history/") else (404, {})

    def do(self, path, body):
        if path == "/prompt":
            mode = self.post
            if mode == "refuse":
                return 400, {"error": "no"}
            if mode == "late":
                time.sleep(self.post_delay)
            lid = body["prompt"]["1"]["inputs"]["lease_id"]
            self.ev.append(("queued", lid))
            pid = self.lease(lid, "server-" + lid if self.own_ids else body.get("prompt_id", "server-" + lid))
            if mode == "slow":
                time.sleep(self.post_delay)
            return 200, {"prompt_id": pid}
        if path == "/queue":
            self.ev.append(("deleted", body))
            if not self.no_delete:
                with self.lock:
                    self.pending[:] = [i for i in self.pending if i[1] not in body["delete"]]
            return 200, {}
        parts = path.split("/")
        if path.startswith("/housho_lease/") and len(parts) == 4:
            lid, op = parts[2], parts[3]
            if lid not in self.leases:
                return 404, {"state": "unknown"}
            if op == "release":
                if self.llama_alive():
                    self.early.append(lid)
                self.ev.append(("release", lid))
                self.leases[lid] = "done"
            return 200, {"state": self.leases[lid]}
        self.ev.append(("unexpected", path))         # /interrupt, for one
        return 404, {}


FAKE_LLAMA = r'''
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/slow": time.sleep(30)
        b = json.dumps({"status": "ok"} if self.path == "/health" else {"object": "list", "data": [{"id": "muse"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        o = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "OVERFLOW" in json.dumps(o) and "--no-mmproj-offload" not in sys.argv:
            b = b'{"error":{"code":400,"type":"exceed_context_size_error"}}'
            self.send_response(400); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for i in range(o.get("n", 3)):
            try:
                self.wfile.write(f"data: {json.dumps({'i': i, 'pad': 'x' * o.get('pad', 0)})}\n\n".encode()); self.wfile.flush()
            except OSError:
                print("CANCELLED", flush=True); return
            time.sleep(o.get("dt", 0.05))
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        self.close_connection = True
signal.signal(signal.SIGTERM, lambda *a: (time.sleep(0.4), os._exit(0)))     # not dead at once
print("START", "gpu" if "--no-mmproj-offload" not in sys.argv else "cpu", sys.argv[sys.argv.index("-c") + 1], flush=True)
time.sleep(1.0)  # "loading"
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''
(ROOT / "serve-data").mkdir(exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="gpu_lane_test-", dir=ROOT / "serve-data"))
llama = TMP / "fake_llama_server.py"
llama.write_text(FAKE_LLAMA)
model = TMP / "fake_model.bin"
model.write_bytes(b"x" * (20 << 20) + b"tail")     # 3 chunks, the last one partial
subprocess.run(["sync", str(model)], check=True)   # only clean pages can be dropped


def drop_model():
    with open(model) as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


fails, LANES = [], []


def check(name, cond, extra=""):
    print(("ok  " if cond else "FAIL"), name, extra, flush=True)
    if not cond:
        fails.append(name)


class LaneProc:
    """A gpu_lane.py with a fake ComfyUI of its own."""

    def __init__(self, *opts):
        self.comfy, self.port, up = Fake(), free_port(), free_port()
        self.comfy.up = up
        self.logf, self.lanelog = TMP / f"{len(LANES)}-llama.log", TMP / f"{len(LANES)}-lane.log"
        self.logf.touch()
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(ROOT / "scripts/gpu_lane.py"), "--port", str(self.port), "--upstream-port", str(up),
             "--comfy", f"http://127.0.0.1:{self.comfy.port}", *opts, "--vision-ctx", "49152", "--log", str(self.logf),
             "--", sys.executable, "-I", str(llama), str(up), "-c", "65536", "--mmproj", str(model),
             "--no-mmproj-offload", "-m", str(model), "-md", "/nonexistent/draft.gguf"], stderr=open(self.lanelog, "w"))
        LANES.append(self)
        wait_for(lambda: "listening" in self.log())

    def log(self):
        return self.lanelog.read_text()

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, json.loads(b)

    def state(self):
        return self.get("/lane")[1]

    def is_state(self, state, t=15):
        return wait_for(lambda: self.state()["state"] == state, t)

    def send(self, o, path="/v1/chat/completions"):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", path, json.dumps(o), {"Content-Type": "application/json"})
        r = c.getresponse()
        b = r.read().decode()
        c.close()
        return r.status, b

    def chat(self, n=3, dt=0.05):
        return self.send({"n": n, "dt": dt})

    def ok(self, n=3, dt=0.05):
        """One chat; True if it was answered completely."""
        st, b = self.chat(n, dt)
        return st == 200 and b.count("data:") == n + 1 and "[DONE]" in b

    def post(self, content, n=3, dt=0.05):
        st, b = self.send({"n": n, "dt": dt, "max_tokens": 100, "messages": [{"role": "user", "content": content}]})
        return st == 200 and "[DONE]" in b

    def open(self, content="hi", **o):
        """Send a request and return its socket, to be closed."""
        s = socket.create_connection(("127.0.0.1", self.port))
        b = json.dumps({"messages": [{"role": "user", "content": content}], **o}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        return s

    def starts(self):
        return [x for x in self.logf.read_text().splitlines() if x.startswith("START")]

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


class Bg(threading.Thread):
    """Run f in the background; .r is its result once it is done, else None."""

    def __init__(self, f):
        super().__init__(daemon=True)
        self.f, self.r = f, None
        self.start()

    def run(self):
        try:
            self.r = self.f()
        except OSError:          # the lane was stopped
            self.r = False

    def result(self):
        self.join(60)
        return self.r


def picture(text="what is this?"):
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400000}}, {"type": "text", "text": text}]


def wait_for(pred, t=15):
    t0 = time.time()
    while time.time() - t0 < t:
        if pred():
            return True
        time.sleep(0.1)
    return False


try:
    drop_model()
    lane = LaneProc("--idle", "4", "--yield", "1", "--yield-active", "0")
    comfy, get, chat, post, starts, lane_state = lane.comfy, lane.get, lane.chat, lane.post, lane.starts, lane.state
    # 1. idle GETs answer without a lease
    st, h = get("/health")
    check("health while down answers ok without a lease", st == 200 and h["lane"] == "down" and not comfy.ev)
    st, _ = get("/slots")
    check("slots while down is 503, no lease", st == 503 and not comfy.ev)
    st, m = get("/v1/models")
    check("models while down is synthesized", st == 200 and m["data"], json.dumps(m))

    # 2. first request takes a lease, then starts llama-server, and streams
    t0 = time.time()
    st, b = chat()
    check("first chat relayed after lease", st == 200 and b.count("data:") == 4 and "[DONE]" in b, f"{time.time()-t0:.1f}s")
    check("lease granted before llama-server answered", [e[0] for e in comfy.ev][:2] == ["queued", "granted"])
    reads = re.findall(r"prefetch done: read (\d+) MB", lane.log())
    check("cold model file prefetched, then skipped as cached", reads == ["20", "0"], str(reads))
    check("a missing file does not stop the start", "prefetch failed" in lane.log())
    check("lane up", lane_state()["state"] == "up")
    st, m = get("/v1/models")
    check("models relayed while up", m["data"][0]["id"] == "muse")

    # 3. concurrent requests share one lease
    rs = []
    ts = [threading.Thread(target=lambda: rs.append(chat())) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("3 concurrent requests, one lease", all(r[0] == 200 for r in rs) and sum(e[0] == "queued" for e in comfy.ev) == 1)

    # 4. cancel by closing the connection reaches llama-server
    s = socket.create_connection(("127.0.0.1", lane.port))
    body = json.dumps({"n": 100, "dt": 0.1})
    s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
    time.sleep(0.5)
    s.close()
    check("cancel by close reaches llama-server", wait_for(lambda: "CANCELLED" in lane.logf.read_text(), 5))

    # 5. idle timeout stops llama-server and releases the lease
    check("idle stop releases the lease", wait_for(lambda: lane_state()["state"] == "down", 10) and comfy.ev[-1][0] == "release")

    # 6. next request takes a new lease; a pending ComfyUI prompt makes it yield after the gap
    st, b = chat()
    check("second lease after idle stop", st == 200 and sum(e[0] == "queued" for e in comfy.ev) == 2)
    comfy.job()
    t0 = time.time()
    check("yields to a pending ComfyUI prompt", wait_for(lambda: lane_state()["state"] == "down", 6) and comfy.ev[-1][0] == "release",
          f"{time.time()-t0:.1f}s")

    # 7. does not yield while a request is in flight
    th = threading.Thread(target=lambda: rs.append(chat(n=40, dt=0.1)))
    th.start()
    wait_for(lambda: lane_state()["state"] == "up")
    comfy.job()
    time.sleep(2.5)
    check("no yield while a request is in flight", lane_state()["state"] == "up")
    th.join()
    check("long request finished", rs[-1][0] == 200 and "[DONE]" in rs[-1][1])
    check("then yields", wait_for(lambda: lane_state()["state"] == "down", 6))

    # 7b. profiles: pictures on the GPU when the context fits, on the CPU when it does not
    big = "word " * 40000                                    # about 66k tokens by the estimate
    queued = lambda: sum(e[0] == "queued" for e in comfy.ev)
    q0, n0 = queued(), len(starts())
    check("long context with a picture stays in text (CPU)", post(picture(big)) and lane_state()["profile"] == "text")
    check("picture switches to vision under the same lease", post(picture()) and lane_state()["profile"] == "vision"
          and queued() == q0 + 1)
    check("vision: projector on the GPU, smaller context", starts()[n0:] == ["START cpu 65536", "START gpu 49152"], str(starts()[n0:]))
    check("short text stays in vision", post("hello") and len(starts()) == n0 + 2)
    th = threading.Thread(target=lambda: rs.append(post("slow", n=20, dt=0.1)))
    th.start()
    time.sleep(0.3)
    t0 = time.time()
    check("text that does not fit switches back after the running request", post(big) and not th.is_alive()
          and rs[-1] is True and time.time() - t0 > 1.5 and lane_state()["profile"] == "text", f"{time.time()-t0:.1f}s")
    check("a context underestimated for vision is run again in text", post(picture("OVERFLOW"))
          and lane_state()["profile"] == "text" and lane_state()["in_flight"] == 0)
    out = []
    ts = [threading.Thread(target=lambda c=c: out.append(post(c))) for c in (picture(), big, picture(), big, "hi")]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    check("mixed concurrent requests all finish", out == [True] * 5 and queued() == q0 + 1, str(starts()[n0 + 3:]))
    check("idle after profiles", wait_for(lambda: lane_state()["state"] == "down", 10))

    # 8. revoked lease stops llama-server even mid-request
    th = threading.Thread(target=lambda: rs.append(chat(n=100, dt=0.1)))
    th.start()
    wait_for(lambda: lane_state()["state"] == "up")
    lid = lane_state()["lease"]
    comfy.leases[lid] = "releasing"
    check("revoked lease stops the lane", wait_for(lambda: lane_state()["state"] == "down", 10))
    th.join()

    # ---- housho-tq5: a conversation is not cut at every gap, and ComfyUI does not wait forever ----
    a = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "6", "--hold-max", "25")
    comfy = a.comfy
    # 9. a one-off request yields after --yield, whatever a monitor polls
    polling = [True]

    def poll():
        while polling[0]:
            a.get("/slots")
            time.sleep(0.05)
    bg = Bg(poll)
    a.ok()
    comfy.job("after-one-off")
    t0 = time.time()
    check("one-off request yields after --yield under steady GET /slots", a.is_state("down", 5.5), f"{time.time()-t0:.1f}s")
    check("the job then runs, and polling does not wake the lane", wait_for(lambda: "after-one-off" in comfy.jobs)
          and len(a.starts()) == 1 and a.state()["state"] == "down")
    polling[0] = False
    bg.result()

    # 10. a request that comes back soon after the yield continues the conversation
    check("a request soon after a yield", a.ok() and a.state()["continuing"])
    lid = a.state()["lease"]
    comfy.job("after-talk")
    gaps = []
    for _ in range(2):
        time.sleep(3)            # > --yield, < --yield-active
        gaps.append((a.state()["state"], a.ok(), a.state()["lease"] == lid))
    check("gaps in a conversation do not cut it", gaps == [("up", True, True)] * 2 and a.state()["comfy_wait_s"] > 2, str(gaps))
    w0 = a.state()["comfy_wait_s"]
    check("a profile switch meanwhile", a.post(picture()) and a.state()["profile"] == "vision" and a.state()["lease"] == lid)
    check("does not reset ComfyUI's wait", a.state()["comfy_wait_s"] >= w0 + 0.9, f"{w0} {a.state()['comfy_wait_s']}")
    t0 = time.time()
    a.is_state("down")
    check("yields --yield-active after the conversation", 5 < time.time() - t0 < 10, f"{time.time()-t0:.1f}s")
    check("holding logged once, stop reason", a.log().count("holding for the conversation") == 1
          and len(re.findall(r"stopping llama-server: ComfyUI has a pending prompt \(idle 6 s, ComfyUI waited \d+ s\)", a.log())) == 1)
    check("no draining so far", "draining" not in a.log())
    wait_for(lambda: "after-talk" in comfy.jobs)
    a.stop()

    # 11. --hold-max: a running request finishes, new ones wait for the next lease
    b = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "6", "--hold-max", "4")
    comfy = b.comfy
    long = Bg(lambda: b.ok(100, 0.1))
    b.is_state("up")
    lid = b.state()["lease"]
    comfy.job("j1")
    check("draining after --hold-max", wait_for(lambda: b.state()["draining"], 9) and long.r is None)
    waiter = Bg(b.ok)
    pic = Bg(lambda: b.post(picture()))
    time.sleep(1)
    check("new requests wait while draining", waiter.r is None and pic.r is None and b.state()["profile"] == "text"
          and long.r is None and b.state()["in_flight"] == 3)
    check("the running request is completed", long.result() is True)
    check("the waiting ones run under a new lease, after ComfyUI's job", waiter.result() is True and pic.result() is True
          and b.state()["lease"] != lid and comfy.jobs == ["j1"] and [e[0] for e in comfy.ev].count("queued") == 2)
    check("the new lease starts afresh", b.state()["draining"] is False and b.state()["comfy_wait_s"] is None
          and b.state()["in_flight"] == 0 and b.log().count(" draining:") == 1)

    # 12. nobody can starve ComfyUI: neither one client that never pauses, nor overlapping ones
    for name, clients in (("one client without a pause", 1), ("overlapping requests", 3), ("profile switches", 2)):
        done, going = [], [True]

        def talk(what=None):
            while going[0]:
                done.append(b.post(what) if what else b.ok(6, 0.1))
        ts = [Bg(lambda w=w: talk(w)) for w in ((picture(), big) if name == "profile switches" else [None] * clients)]
        b.is_state("up")
        time.sleep(0.5)
        t0 = time.time()
        n = len(comfy.jobs)
        comfy.job("starved?")
        check(name + ": ComfyUI's job runs after about --hold-max", wait_for(lambda: len(comfy.jobs) > n, 12)
              and time.time() - t0 > 3.5, f"{time.time()-t0:.1f}s")
        going[0] = False
        [t.result() for t in ts]
        check(name + ": every request answered", len(done) > 3 and all(done), str(len(done)))
    waits = [int(x) for x in re.findall(r"draining: ComfyUI has waited (\d+) s", b.log())]
    check("draining never started late", len(waits) >= 4 and max(waits) <= 7, str(waits))    # 4 s, and one switch

    # 13. the pending prompt goes away: draining ends, the lease stays
    long = Bg(lambda: b.ok(140, 0.1))
    wait_for(lambda: b.state()["in_flight"] == 1 and b.state()["state"] == "up")
    lid = b.state()["lease"]
    comfy.job("cancelled")
    check("draining again", wait_for(lambda: b.state()["draining"], 9))
    waiter = Bg(b.ok)
    time.sleep(0.3)
    comfy.pending.clear()
    check("a vanished prompt ends the draining", waiter.result() is True and long.r is None and b.state()["lease"] == lid
          and b.state()["comfy_wait_s"] is None)
    check("and the long request is not cut", long.result() is True)
    b.stop()

    # ---- housho-q3c: no lease prompt is left in ComfyUI's queue ----
    c = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "0", "--comfy-timeout", "1", "--orphan-grace", "6",
                 "--comfy-gone", "3")
    comfy = c.comfy
    # 14. (tq5) a request that enters while the queue is being polled is not cut by the stop decided on that poll
    c.ok()
    comfy.queue_delay = 1.5
    n = comfy.queue_gets
    wait_for(lambda: comfy.queue_gets > n)
    n = comfy.queue_gets
    wait_for(lambda: comfy.queue_gets > n)       # the whole poll lies after --yield
    comfy.job("race")
    check("a request during the poll is not cut", c.ok(30, 0.1) and len(c.starts()) == 1)
    comfy.queue_delay = 0.0
    check("then yields", c.is_state("down") and wait_for(lambda: "race" in comfy.jobs))

    mine = lambda: [x for x in comfy.queued_leases() if x != "housho-foreign"]
    orphans = lambda: len(re.findall(r"orphan \S+ may be", c.log()))
    ended = lambda: len(re.findall(r"orphan \S+ (?:is gone|gave up)", c.log()))

    # 15. refused: nothing to clean up
    comfy.post = "refuse"
    check("a refused prompt is an error without an orphan", c.chat()[0] == 503 and orphans() == 0)

    # 16. POST /prompt times out behind a running job
    others = [comfy.job("hold-1")]
    wait_for(lambda: comfy.running)
    others += [comfy.job("x1"), comfy.lease("housho-foreign", "foreign")]
    for name, comfy.post, comfy.own_ids in (("queued before the timeout", "slow", False), ("queued late", "late", False),
                                            ("queued late by an older ComfyUI", "late", True)):
        n, t0 = sum(e[0] == "queued" for e in comfy.ev), time.time()
        st = c.chat()[0]
        check(name + ": the client gets its error at once", st == 503 and time.time() - t0 < 2.2, f"{time.time()-t0:.1f}s")
        check(name + ": then deleted", wait_for(lambda: sum(e[0] == "queued" for e in comfy.ev) == n + 1 and not mine(), 8))
        check(name + ": other prompts untouched", all(comfy.has(p) for p in others) and "housho-foreign" not in comfy.leases)
    comfy.post, comfy.own_ids = None, False

    # 17. GET /housho_lease times out for --comfy-gone while waiting
    comfy.lease_delay = 2.5
    check("lease poll timeout: error", c.chat()[0] == 503)
    comfy.lease_delay = 0.0
    check("lease poll timeout: deleted", wait_for(lambda: not mine(), 5) and all(comfy.has(p) for p in others))
    check("every orphan is done with", wait_for(lambda: ended() == orphans() == 4, 8), f"{ended()} of {orphans()}")
    ids = {i for e in comfy.ev if e[0] == "deleted" for i in e[1]["delete"]}
    check("only our prompts were deleted", len(ids) == 4 and not ids & set(others), str(len(ids)))

    # 18. it already runs when the POST times out
    with comfy.lock:
        comfy.pending.clear()
        comfy.running = []
    comfy.post, comfy.node_delay = "slow", 2.0
    check("already running: error", c.chat()[0] == 503)
    lid = mine()[0]
    check("already running: released once the node takes it", wait_for(lambda: comfy.leases.get(lid) == "done" and not mine(), 8)
          and ("release", lid) in comfy.ev)
    comfy.node_delay = 0.0

    # 19. the next request works, and an orphan turning up behind it is not a reason to stop
    comfy.post, comfy.no_delete = "late", True
    check("one more orphan", c.chat()[0] == 503)
    comfy.post = None
    check("the next request works", c.ok())
    check("the orphan is queued behind it", wait_for(lambda: len(mine()) == 2, 5))
    time.sleep(4)
    check("our own orphan does not make the lane yield", c.state()["state"] == "up" and c.state()["comfy_wait_s"] is None)
    comfy.no_delete = False
    check("orphan deleted, lane still up", wait_for(lambda: len(mine()) == 1, 4) and c.state()["state"] == "up")

    # 20. SIGTERM while waiting in the queue
    comfy.job("hold-2")
    c.is_state("down")
    Bg(lambda: c.chat()[0])
    check("waiting in the queue", wait_for(lambda: c.state()["state"] == "acquiring" and comfy.has("hold-2") and len(mine()) == 1
                                           and mine() == [c.state()["lease"]]))
    c.stop()
    check("SIGTERM while acquiring leaves no lease", c.proc.returncode == 0 and not mine() and comfy.has("hold-2"))
    check("never /interrupt", not [e for e in comfy.ev if e[0] == "unexpected"])

    d = LaneProc("--acquire-timeout", "2")
    comfy = d.comfy
    comfy.job("hold-3")
    check("--acquire-timeout: error, deleted", d.chat()[0] == 503 and wait_for(lambda: not mine(), 5) and comfy.has("hold-3"))
    comfy.no_delete = True
    check("an orphan is being reaped", d.chat()[0] == 503 and len(mine()) == 1)
    comfy.no_delete = False
    d.stop()
    check("SIGTERM then leaves no lease", d.proc.returncode == 0 and not mine() and comfy.has("hold-3"))

    d = LaneProc()
    comfy = d.comfy
    comfy.job("hold-3")
    comfy.post, comfy.post_delay = "slow", 5
    Bg(lambda: d.chat()[0])
    wait_for(lambda: len(mine()) == 1)
    d.stop()
    check("SIGTERM before POST /prompt is answered leaves no lease", d.proc.returncode == 0 and not mine() and comfy.has("hold-3"))

    d = LaneProc()
    comfy = d.comfy
    comfy.job("hold-3")
    comfy.post, comfy.post_delay = "late", 0.4
    Bg(lambda: d.chat()[0])
    d.is_state("acquiring")
    d.stop()
    time.sleep(0.5)
    check("SIGTERM just before the prompt is queued leaves no lease", len(comfy.ev) > 1 and not mine() and comfy.has("hold-3"))

    # ---- bad answers, SIGTERM, clients that leave ----
    e = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "6", "--hold-max", "4", "--comfy-timeout", "1")
    comfy = e.comfy
    queued = lambda: sum(x[0] == "queued" for x in comfy.ev)

    def once(end, answer):
        """A fault for the first request to a path with this end; [path] once it happened."""
        hit = []

        def f(path):
            if path.endswith(end) and not hit:
                hit.append(path)
                return answer
        comfy.fault = f
        return hit

    def yields(name, cond=True):
        n, t0 = len(comfy.jobs), time.time()
        comfy.job("y")
        check(name, wait_for(lambda: len(comfy.jobs) > n, 5.5) and cond, f"{time.time()-t0:.1f}s")

    # 21. what is a continuing conversation
    comfy.post = "refuse"
    st = e.chat()[0]
    comfy.post = None
    bg = Bg(lambda: e.send({"n": 15, "dt": 0.1}, "/apply-template")[0])
    e.is_state("up")
    check("a retry after a failed start, during an /apply-template, is a one-off", st == 503 and e.ok()
          and bg.r is None and e.state()["continuing"] is False)
    check("/apply-template answered", bg.result() == 200)
    yields("and yields after --yield")
    time.sleep(6)
    [e.send({"n": 1}, "/apply-template") for _ in range(2)]
    check("a lone warm (2 /apply-template, 1 completion) is a one-off", e.ok() and e.state()["continuing"] is False)
    time.sleep(6.5)             # --yield-active is over
    long = Bg(lambda: e.ok(15, 0.1))
    time.sleep(0.3)
    first = e.state()["continuing"]
    check("overlapping requests are a conversation", e.ok() and long.result() and (first, e.state()["continuing"]) == (False, True))

    # 22. bad answers do not kill the watcher
    hit = once("/beat", "trunc")
    check("a heartbeat answered by half a 500", wait_for(lambda: hit, 8))
    hit = once("/beat", [1])
    check("a heartbeat answered by nonsense", wait_for(lambda: hit and "watch failed" in e.log(), 8))
    time.sleep(6)
    yields("the lane still yields")

    # 23. a lost release is made up for
    e.ok()
    time.sleep(6)
    hit = once("/release", "drop")
    yields("a release without an answer does not hold ComfyUI")
    check("it was tried again in the background", len(hit) == 1 and "trying again in the background" in e.log())

    # 24. waiting and loading survive a ComfyUI that does not answer for a while, in the same place of the queue
    comfy.job("hold-4")
    wait_for(lambda: comfy.running)
    n, bad = queued(), []
    comfy.fault = lambda p: p.startswith("/housho_lease/") and not bad.append(p) and "drop"
    bg = Bg(e.ok)
    wait_for(lambda: len(bad) >= 4)
    comfy.fault = lambda p: p.endswith("/beat") and e.state()["state"] == "acquiring" and not bad.append(p) and "drop"
    comfy.running = []
    check("lost lease polls and heartbeats do not fail a start", bg.result() is True and queued() == n + 1
          and any(p.endswith("/beat") for p in bad))
    comfy.fault = None

    # 25. a client that leaves while it waits
    long = Bg(lambda: e.ok(170, 0.1))
    wait_for(lambda: e.state()["in_flight"] == 1)
    s = e.open(picture())
    check("a picture waits for a switch", wait_for(lambda: e.state()["in_flight"] == 2))
    s.close()
    check("its client leaves: others may enter again", e.ok() and long.r is None and e.state()["profile"] == "text")
    comfy.job("j2")
    check("draining", wait_for(lambda: e.state()["draining"], 9))
    s = e.open()
    check("a request waits", wait_for(lambda: e.state()["in_flight"] == 2))
    s.close()
    check("its client leaves: no longer counted", wait_for(lambda: e.state()["in_flight"] == 1, 4) and long.r is None)
    n = queued()
    check("no lease is taken for it", long.result() is True and wait_for(lambda: "j2" in comfy.jobs) and not time.sleep(1)
          and queued() == n and e.state()["state"] == "down" and e.state()["in_flight"] == 0)

    # 25b. ComfyUI restarts, or its queue is cleared, while a request waits
    comfy.job("hold-5")
    wait_for(lambda: comfy.running)
    bg = Bg(lambda: e.chat()[0])
    wait_for(lambda: len(mine()) == 1)
    comfy.fault = lambda p: "drop"
    time.sleep(1.5)
    with comfy.lock:
        comfy.pending.clear()
        comfy.leases.clear()
    comfy.fault = None
    bg.join(8)
    check("a queue lost in a ComfyUI restart is an error soon", bg.r == 503 and "gone from ComfyUI's queue" in e.log())
    comfy.running = []
    check("and the next request works", e.ok())

    f = LaneProc()
    f.comfy.job("hold-6")
    f.comfy.post, f.comfy.post_delay = "late", 2.5
    Bg(lambda: f.chat()[0])
    f.is_state("acquiring")
    f.stop()
    comfy = f.comfy
    check("SIGTERM well before the prompt is queued leaves no lease", wait_for(lambda: any(x[0] == "queued" for x in comfy.ev), 4)
          and not mine() and comfy.has("hold-6"))

    # 26. GETs are no activity: they neither keep the GPU past --idle nor delay the stop
    g = LaneProc("--idle", "3")
    g.ok()
    t0, polls, polling = time.time(), [], [True]

    def monitor():
        while polling[0]:
            polls.append([g.get(p)[0] for p in ("/slots", "/metrics")])
            time.sleep(0.3)
    bg = Bg(monitor)
    down = g.is_state("down", 8)
    dt = time.time() - t0
    polling[0] = False
    bg.join()
    check("steady GET /slots and /metrics do not reset the idle time", down and dt > 2.5 and [200, 200] in polls
          and "stopping llama-server: idle 3 s" in g.log(), f"{dt:.1f}s, {len(polls)} polls")
    check("and the lease is released", wait_for(lambda: not g.comfy.queued_leases(), 3) and g.comfy.ev[-1][0] == "release")
    g.ok()
    t0 = time.time()

    def slow():
        try:
            return g.get("/slow")[0]
        except (OSError, http.client.HTTPException, ValueError) as e:
            return type(e).__name__
    bg = Bg(slow)
    check("a slow GET is running", wait_for(lambda: g.state()["in_flight"] == 1, 2))
    down = g.is_state("down", 8)
    dt = time.time() - t0
    bg.join(3)
    check("a running GET does not delay the stop, and ends with it", down and 2.5 < dt < 6 and bg.r not in (None, 200, "TimeoutError")
          and wait_for(lambda: not g.comfy.queued_leases(), 3), f"{dt:.1f}s, {bg.r}")
    check("it is no longer counted, and the next chat works", g.state()["in_flight"] == 0 and g.ok() and g.state()["in_flight"] == 0)

    # ---- housho-j1d: the profile of a start is chosen with the VRAM baseline of its own lease ----
    h = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "0")
    comfy = h.comfy

    def next_start(baseline, f):
        """The STARTs of llama-server while f runs in a new lease with this baseline, and f's result."""
        comfy.job("next")
        h.is_state("down")
        comfy.baseline = baseline
        n = len(h.starts())
        r = f()
        return r, [x.split()[1] for x in h.starts()[n:]]
    pic = lambda: h.post(picture())
    check("picture, VRAM free: starts in vision", next_start(1000.0, pic) == (True, ["gpu"]))
    r = next_start(5000.0, pic)
    check("other programs took the VRAM since the last lease: starts in text, once", r == (True, ["cpu"])
          and h.state()["profile"] == "text", str(r))
    r = next_start(1000.0, pic)
    check("they gave it back: starts in vision, once", r == (True, ["gpu"]) and h.state()["profile"] == "vision", str(r))

    def left_first():
        comfy.job("hold-7")
        s = h.open(picture())
        wait_for(lambda: comfy.queued_leases())
        bg = Bg(h.ok)
        wait_for(lambda: h.state()["in_flight"] == 2)
        s.close()
        gone = wait_for(lambda: h.state()["in_flight"] == 1, 4)
        comfy.running = []
        return gone and bg.result()
    r = next_start(1000.0, left_first)
    check("a picture request that left does not choose the profile", r == (True, ["cpu"]), str(r))

    # ---- housho-jgb: a client that stops reading does not hold the GPU forever ----
    k = LaneProc("--idle", "60", "--yield", "1", "--yield-active", "0", "--hold-max", "2", "--send-timeout", "3")
    comfy = k.comfy

    def rest_of(s, pause=0.0):
        """Everything still to be read, with a pause after each 4 MB."""
        b, last = bytearray(), 0
        s.settimeout(30)
        while d := s.recv(1 << 20):
            b += d
            if len(b) - last >= 4 << 20:
                last = len(b)
                time.sleep(pause)
        return bytes(b)
    big_reply = {"n": 60, "dt": 0, "pad": 1 << 20}      # far more than the socket buffers hold
    s = k.open(**big_reply)
    b = rest_of(s, 0.5)
    s.close()
    check("a slow client gets its whole reply", b.count(b"data:") == 61 and b.endswith(b"[DONE]\n\n")
          and "stopped reading" not in k.log(), f"{len(b) >> 20} MB")
    for what in ("hi", picture()):                      # the vision profile relays the first bytes itself
        name = "vision: " if what != "hi" else "text: "
        k.ok() if what == "hi" else k.post(what)
        c0, n0, j0 = k.logf.read_text().count("CANCELLED"), k.log().count("stopped reading"), len(comfy.jobs)
        s = k.open(what, **big_reply)
        wait_for(lambda: k.state()["in_flight"] == 1)
        comfy.job("behind")
        t0 = time.time()
        check(name + "a client that stops reading is cut, and ComfyUI gets its turn", wait_for(lambda: len(comfy.jobs) > j0, 12),
              f"{time.time()-t0:.1f}s")
        check(name + "cut after --send-timeout, not later", 2.5 < time.time() - t0 < 9.5)      # and a stop, and the job
        check(name + "logged once, cancelled in llama-server, counted out", k.log().count("stopped reading") == n0 + 1
              and k.logf.read_text().count("CANCELLED") == c0 + 1 and k.state()["in_flight"] == 0)
        b = rest_of(s)
        s.close()
        check(name + "its reply ends short, without a 503 in the middle", b.startswith(b"HTTP/1.1 200") and b"[DONE]" not in b
              and b" 503 " not in b, f"{len(b) >> 20} MB")
        check(name + "the next request works", k.ok())
    k.ok()
    s, j0 = k.open(n=300, dt=0.1), len(comfy.jobs)
    wait_for(lambda: k.state()["in_flight"] == 1)

    def flood():
        try:
            s.sendall(b"x" * (40 << 20))
        except OSError:
            pass
        return True
    bg = Bg(flood)
    comfy.job("behind")
    t0 = time.time()
    check("nor does one that sends without end", wait_for(lambda: len(comfy.jobs) > j0, 12)
          and "does not read what a client sends" in k.log() and k.state()["in_flight"] == 0, f"{time.time()-t0:.1f}s")
    s.close()
    bg.result()
    s = k.open(n=50, dt=0.1)                            # unread, but it fits the buffers
    wait_for(lambda: k.state()["in_flight"] == 1)
    check("a short reply is completed for a client that reads late", wait_for(lambda: k.state()["in_flight"] == 0, 10)
          and b"[DONE]" in rest_of(s))
    s.close()

    # 27. SIGTERM: llama-server first, then the lease, in every state
    def term(name, cond=True):
        t0 = time.time()
        d.stop()
        time.sleep(0.3)         # the fake's worker
        check(name, cond and d.proc.returncode == 0 and not d.comfy.queued_leases() and not d.comfy.llama_alive(),
              f"{time.time()-t0:.1f}s")
        return time.time() - t0
    e.ok()
    d = e
    check("quickly", term("SIGTERM while up") < 2)
    d = LaneProc()
    Bg(lambda: d.ok(200, 0.1))
    d.is_state("up")
    Bg(lambda: d.post(picture()))
    term("SIGTERM with a profile switch waiting", wait_for(lambda: d.state()["in_flight"] == 2))
    d = LaneProc()
    Bg(d.ok)
    term("SIGTERM while llama-server loads", wait_for(d.comfy.llama_alive) and d.state()["state"] == "acquiring")
    d = LaneProc("--idle", "1")
    d.ok()
    term("SIGTERM while stopping", d.is_state("stopping"))
    d = LaneProc()
    d.comfy.job("hold-5")
    Bg(d.ok)
    wait_for(lambda: d.comfy.queued_leases())
    time.sleep(0.5)
    d.comfy.queue_delay = 2.5
    hit = []
    d.comfy.fault = lambda p: p == "/queue" and not hit and not hit.append(p) and "drop"
    term("SIGTERM with a slow and failing ComfyUI", len(d.comfy.queued_leases()) == 1)
    check("no lease was ever released before llama-server was dead", not [x.comfy.early for x in LANES if x.comfy.early])
except Exception:  # noqa: BLE001 - reported as a failure, after the cleanup
    traceback.print_exc()
    fails.append("exception")
finally:
    for x in LANES:
        x.stop()
        if fails:
            print(f"---- {x.lanelog.name}\n{x.log()}")
    shutil.rmtree(TMP, ignore_errors=True)

print("events:", [e[0] for e in LANES[0].comfy.ev] if LANES else [])
print("FAILED:" if fails else "all passed", fails)
sys.exit(1 if fails else 0)
