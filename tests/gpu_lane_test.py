#!/usr/bin/env python3
"""gpu_lane.py against a fake ComfyUI (prompt queue + HoushoGpuLease routes) and a fake llama-server: no GPU used.

Checks: a request waits for the lease before llama-server starts; streaming and cancel-by-close are relayed;
idle GETs do not wake the lane; the lane stops and releases when idle, when ComfyUI has a pending prompt, and
when the lease is revoked; the next request takes a new lease. Usage: python3 tests/gpu_lane_test.py"""
import http.client, json, os, re, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


COMFY, LANE, UP = free_port(), free_port(), free_port()
EV = []            # event log
LEASES = {}        # id -> state
PENDING = []       # fake "other" prompts in ComfyUI's queue
GRANT_DELAY = [0.5]


class Comfy(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, o):
        b = json.dumps(o).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/queue":
            return self.send(200, {"queue_running": [], "queue_pending": list(PENDING)})
        if self.path.startswith("/housho_lease/"):
            lid = self.path.split("/")[2]
            if lid not in LEASES:
                return self.send(404, {"state": "unknown"})
            return self.send(200, {"state": LEASES[lid], "baseline": 1000.0})
        if self.path.startswith("/history/"):
            return self.send(200, {})
        self.send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"null")
        if self.path == "/prompt":
            lid = body["prompt"]["1"]["inputs"]["lease_id"]
            EV.append(("queued", lid))

            def grant():
                time.sleep(GRANT_DELAY[0])
                LEASES[lid] = "granted"
                EV.append(("granted", lid))
            threading.Thread(target=grant, daemon=True).start()
            return self.send(200, {"prompt_id": "p-" + lid})
        if self.path == "/queue":
            EV.append(("deleted", body))
            return self.send(200, {})
        parts = self.path.split("/")
        if self.path.startswith("/housho_lease/") and len(parts) == 4:
            lid, op = parts[2], parts[3]
            if lid not in LEASES:
                return self.send(404, {"state": "unknown"})
            if op == "release":
                EV.append(("release", lid))
                LEASES[lid] = "done"
            return self.send(200, {"state": LEASES[lid]})
        self.send(404, {})


threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", COMFY), Comfy).serve_forever, daemon=True).start()

FAKE_LLAMA = r'''
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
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
                self.wfile.write(f"data: {json.dumps({'i': i})}\n\n".encode()); self.wfile.flush()
            except OSError:
                print("CANCELLED", flush=True); return
            time.sleep(o.get("dt", 0.05))
        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        self.close_connection = True
print("START", "gpu" if "--no-mmproj-offload" not in sys.argv else "cpu", sys.argv[sys.argv.index("-c") + 1], flush=True)
time.sleep(1.0)  # "loading"
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''
fake = ROOT / "serve-data" / "fake_llama_server.py"
fake.parent.mkdir(exist_ok=True)
fake.write_text(FAKE_LLAMA)
logf = ROOT / "serve-data" / "gpu_lane_test.log"
logf.unlink(missing_ok=True)

model = ROOT / "serve-data" / "fake_model.bin"
model.write_bytes(b"x" * (20 << 20) + b"tail")     # 3 chunks, the last one partial
subprocess.run(["sync", str(model)], check=True)   # only clean pages can be dropped


def drop_model():
    with open(model) as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


drop_model()
lanelog = ROOT / "serve-data" / "gpu_lane_test_lane.log"
lane = subprocess.Popen([sys.executable, "-I", str(ROOT / "scripts/gpu_lane.py"), "--port", str(LANE),
                         "--upstream-port", str(UP), "--comfy", f"http://127.0.0.1:{COMFY}", "--idle", "4",
                         "--yield", "1", "--vision-ctx", "49152", "--log", str(logf), "--", sys.executable, "-I", str(fake), str(UP),
                         "-c", "65536", "--mmproj", str(model), "--no-mmproj-offload", "-m", str(model), "-md", "/nonexistent/draft.gguf"], stderr=open(lanelog, "w"))
fails = []


def check(name, cond, extra=""):
    print(("ok  " if cond else "FAIL"), name, extra)
    if not cond:
        fails.append(name)


def get(path):
    c = http.client.HTTPConnection("127.0.0.1", LANE, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, json.loads(b)


def chat(n=3, dt=0.05):
    c = http.client.HTTPConnection("127.0.0.1", LANE, timeout=30)
    c.request("POST", "/v1/chat/completions", json.dumps({"n": n, "dt": dt}), {"Content-Type": "application/json"})
    r = c.getresponse()
    b = r.read().decode()
    c.close()
    return r.status, b


def post(content, n=3, dt=0.05):
    c = http.client.HTTPConnection("127.0.0.1", LANE, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"n": n, "dt": dt, "max_tokens": 100,
              "messages": [{"role": "user", "content": content}]}), {"Content-Type": "application/json"})
    r = c.getresponse()
    b = r.read().decode()
    c.close()
    return r.status == 200 and "[DONE]" in b


def picture(text="what is this?"):
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 400000}}, {"type": "text", "text": text}]


def starts():
    return [x for x in logf.read_text().splitlines() if x.startswith("START")]


def lane_state():
    return get("/lane")[1]


def wait_for(pred, t=15):
    t0 = time.time()
    while time.time() - t0 < t:
        if pred():
            return True
        time.sleep(0.1)
    return False


try:
    time.sleep(0.5)
    # 1. idle GETs answer without a lease
    st, h = get("/health")
    check("health while down answers ok without a lease", st == 200 and h["lane"] == "down" and not EV)
    st, _ = get("/slots")
    check("slots while down is 503, no lease", st == 503 and not EV)
    st, m = get("/v1/models")
    check("models while down is synthesized", st == 200 and m["data"], json.dumps(m))

    # 2. first request takes a lease, then starts llama-server, and streams
    t0 = time.time()
    st, b = chat()
    check("first chat relayed after lease", st == 200 and b.count("data:") == 4 and "[DONE]" in b, f"{time.time()-t0:.1f}s")
    check("lease granted before llama-server answered", [e[0] for e in EV][:2] == ["queued", "granted"])
    reads = re.findall(r"prefetch done: read (\d+) MB", lanelog.read_text())
    check("cold model file prefetched, then skipped as cached", reads == ["20", "0"], str(reads))
    check("a missing file does not stop the start", "prefetch failed" in lanelog.read_text())
    check("lane up", lane_state()["state"] == "up")
    st, m = get("/v1/models")
    check("models relayed while up", m["data"][0]["id"] == "muse")

    # 3. concurrent requests share one lease
    rs = []
    ts = [threading.Thread(target=lambda: rs.append(chat())) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("3 concurrent requests, one lease", all(r[0] == 200 for r in rs) and sum(e[0] == "queued" for e in EV) == 1)

    # 4. cancel by closing the connection reaches llama-server
    s = socket.create_connection(("127.0.0.1", LANE))
    body = json.dumps({"n": 100, "dt": 0.1})
    s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
    time.sleep(0.5)
    s.close()
    check("cancel by close reaches llama-server", wait_for(lambda: "CANCELLED" in logf.read_text(), 5))

    # 5. idle timeout stops llama-server and releases the lease
    check("idle stop releases the lease", wait_for(lambda: lane_state()["state"] == "down", 10) and EV[-1][0] == "release")

    # 6. next request takes a new lease; a pending ComfyUI prompt makes it yield after the gap
    st, b = chat()
    check("second lease after idle stop", st == 200 and sum(e[0] == "queued" for e in EV) == 2)
    PENDING.append(["x", "other-image-job"])
    t0 = time.time()
    check("yields to a pending ComfyUI prompt", wait_for(lambda: lane_state()["state"] == "down", 6) and EV[-1][0] == "release",
          f"{time.time()-t0:.1f}s")
    PENDING.clear()

    # 7. does not yield while a request is in flight
    th = threading.Thread(target=lambda: rs.append(chat(n=40, dt=0.1)))
    th.start()
    wait_for(lambda: lane_state()["state"] == "up")
    PENDING.append(["x", "other"])
    time.sleep(2.5)
    check("no yield while a request is in flight", lane_state()["state"] == "up")
    th.join()
    check("long request finished", rs[-1][0] == 200 and "[DONE]" in rs[-1][1])
    check("then yields", wait_for(lambda: lane_state()["state"] == "down", 6))
    PENDING.clear()

    # 7b. profiles: pictures on the GPU when the context fits, on the CPU when it does not
    big = "word " * 40000                                    # about 66k tokens by the estimate
    queued = lambda: sum(e[0] == "queued" for e in EV)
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
    LEASES[lid] = "releasing"
    check("revoked lease stops the lane", wait_for(lambda: lane_state()["state"] == "down", 10))
    th.join()
finally:
    lane.terminate()
    lane.wait(10)
    fake.unlink(missing_ok=True)
    model.unlink(missing_ok=True)

print("events:", [e[0] for e in EV])
print("FAILED:" if fails else "all passed", fails)
sys.exit(1 if fails else 0)
