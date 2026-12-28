#!/usr/bin/env python3
"""housho-gate on a scripted upstream (CPU only): sessions, fork rules, streaming relay, cancel, close, stats.
Usage: python3 tests/housho_gate_test.py"""
import json, subprocess, sys, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UP, GW = 20568, 20569
SEEN = []


class Up(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}' if self.path == "/health" else b'[{"id":0,"is_processing":false,"n_ctx":65536}]'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        o = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(o)
        n = sum(len(m["content"]) for m in o["messages"])
        t = {"prompt_n": 5, "cache_n": max(0, n - 5), "predicted_n": 3, "prompt_ms": 10, "draft_n": 4, "draft_n_accepted": 2}
        if "slow" in o["messages"][-1]["content"]:
            time.sleep(3)
        if o.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for piece in ("a", "b"):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"%s"}}]}\n\n' % piece.encode())
            self.wfile.write(b'data: {"choices":[],"timings":' + json.dumps(t).encode() + b'}\n\ndata: [DONE]\n\n')
            self.wfile.flush(); self.close_connection = True
            return
        b = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "timings": t}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


srv = ThreadingHTTPServer(("127.0.0.1", UP), Up)
threading.Thread(target=srv.serve_forever, daemon=True).start()
gw = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve().parents[1] / "scripts/housho_gate.py"),
                       "--port", str(GW), "--upstream", f"http://127.0.0.1:{UP}"])
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    fails += not cond
    return cond


def call(body, path="/v1/chat/completions", method="POST"):
    req = urllib.request.Request(f"http://127.0.0.1:{GW}{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
            return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read()


try:
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{GW}/health", timeout=1); break
        except Exception:
            time.sleep(0.1)
    m1 = [{"role": "user", "content": "hello there"}]
    s, b = call({"messages": m1, "session_id": "a", "reasoning_effort": "low"})
    j = json.loads(b)
    check("new session", s == 200 and j["housho"]["context"] == "new" and j["housho"]["session_id"] == "a")
    check("session fields not sent upstream", "session_id" not in SEEN[-1] and SEEN[-1]["cache_prompt"] is True)
    check("reasoning_effort -> chat_template_kwargs", SEEN[-1]["chat_template_kwargs"]["reasoning_effort"] == "low")
    s, b = call({"messages": m1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}], "session_id": "a"})
    check("continued", json.loads(b)["housho"]["context"] == "continued")
    s, b = call({"messages": m1, "session_id": "a", "fork_from": "a"})
    check("fork onto an existing session: 409", s == 409)
    s, b = call({"messages": m1, "session_id": "b", "fork_from": "nope"})
    check("fork from a missing session: 404", s == 404)
    s, b = call({"messages": m1, "fork_from": "a"})
    check("fork without session_id: 400", s == 400)
    s, b = call({"messages": m1 + [{"role": "user", "content": "x"}], "session_id": "b", "fork_from": "a"})
    check("fork", s == 200 and json.loads(b)["housho"]["context"] == "fork" and json.loads(b)["housho"]["forked_from"] == "a")
    s, b = call({"messages": m1, "session_id": "c", "stream": True})
    text = b.decode()
    check("stream relayed with housho chunk", '"content":"a"' in text and '"housho"' in text and text.rstrip().endswith("[DONE]"))
    # cancel a slow request
    res = {}
    th = threading.Thread(target=lambda: res.update(r=call({"messages": [{"role": "user", "content": "slow"}], "session_id": "d"})))
    th.start(); time.sleep(0.5)
    s, b = call({"session_id": "d"}, "/v1/chat/cancel")
    th.join()
    check("cancel", s == 200 and json.loads(b)["cancelled"] and res["r"][0] == 499) or print(s, b, res)
    s, b = call(None, "/v1/chat/sessions/c", "DELETE")
    check("close", s == 200)
    s, b = call(None, "/v1/chat/sessions", "GET")
    ids = sorted(x["id"] for x in json.loads(b)["sessions"])
    check("session list", ids == ["a", "b", "d"])
    s, b = call(None, "/v1/stats", "GET")
    st = json.loads(b)
    check("stats", st["forks"] == 1 and st["continued"] == 1 and st["cancelled"] == 1 and st["draft_acceptance"] == 0.5) or print(st)
finally:
    gw.terminate(); srv.shutdown()
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
