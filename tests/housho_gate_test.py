#!/usr/bin/env python3
"""housho-gate on a scripted upstream (CPU only): sessions, fork rules, streaming relay, cancel, close, stats, warm,
the live view (/ui, /v1/live), clients that stop reading.
Usage: python3 tests/housho_gate_test.py"""
import json, socket, subprocess, sys, threading, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UP, GW = 20568, 20569
SEEN = []
SLOW = threading.Event()
DECODED = [2]
COMPLETIONS = []
SEND_TIMEOUT = 2
BIG = 24 << 20              # more than the socket buffers take
FLOOD_CUT = threading.Event()


class Up(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            b = b'{"status":"ok"}'
        elif self.path == "/metrics":
            b = b"llamacpp:prompt_tokens_total 100\nllamacpp:tokens_predicted_total 40\nllamacpp:n_decode_total 7\n"
        elif SLOW.is_set():
            b = json.dumps([{"id": 0, "is_processing": True, "id_task": 3, "n_ctx": 65536, "n_prompt_tokens": 50,
                             "next_token": [{"n_decoded": DECODED[0], "n_remain": 10}]}, {"id": 1, "is_processing": False, "n_ctx": 65536}]).encode()
        else:
            b = b'[{"id":0,"is_processing":false,"n_ctx":65536,"n_prompt_tokens":52},{"id":1,"is_processing":false,"n_ctx":65536}]'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        o = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            b = json.dumps({"prompt": "".join(f"<{m['role']}>{m['content']}" for m in o["messages"]) + "<assistant>"}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        if self.path == "/completion":
            COMPLETIONS.append(o)
            n = len(o["prompt"])
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(b'data: {"prompt_progress":{"total":%d,"cache":0,"processed":%d}}\n\n' % (n, n))
            self.wfile.write(b'data: {"stop":true,"tokens_evaluated":%d,"timings":{"prompt_n":1,"cache_n":0,"prompt_ms":3,"predicted_n":1}}\n\n' % n)
            self.wfile.flush(); self.close_connection = True
            return
        SEEN.append(o)
        n = sum(len(m["content"]) for m in o["messages"])
        pic = isinstance(o["messages"][-1]["content"], list)
        t = {"prompt_n": 5, "cache_n": max(0, n - 5), "predicted_n": 3, "prompt_ms": 10, "draft_n": 4, "draft_n_accepted": 2}
        if pic:              # prompt progress, then none while the picture is encoded on the CPU
            SLOW.set()
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(b'data: {"choices":[],"prompt_progress":{"total":5000,"cache":0,"processed":3000}}\n\n'); self.wfile.flush()
            time.sleep(5); SLOW.clear()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True
            return
        if "slow" in o["messages"][-1]["content"]:
            SLOW.set(); time.sleep(3); SLOW.clear()
        last = o["messages"][-1]["content"]
        if last == "big":
            b = json.dumps({"choices": [{"message": {"role": "assistant", "content": "x" * BIG}}], "timings": t}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        if o.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            if last == "flood":
                line = b'data: {"choices":[{"delta":{"content":"%s"}}]}\n\n' % (b"x" * 65000)
                try:
                    for _ in range(BIG // len(line)):
                        self.wfile.write(line)
                except OSError:
                    FLOOD_CUT.set(); self.close_connection = True
                    return
            if o.get("return_progress"):
                self.wfile.write(b'data: {"choices":[{"delta":{"role":"assistant"}}],"prompt_progress":{"total":9,"cache":0,"processed":9}}\n\n')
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
                       "--port", str(GW), "--upstream", f"http://127.0.0.1:{UP}", "--send-timeout", str(SEND_TIMEOUT)])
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


def stalled(body):
    """A client that reads the start of the reply and then nothing more, with the connection open."""
    k = socket.create_connection(("127.0.0.1", GW), timeout=10)
    b = json.dumps(body).encode()
    k.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(b), b))
    k.recv(1000)
    return k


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
    check("progress asked for the live view, not relayed", SEEN[-1]["return_progress"] is True and "prompt_progress" not in text)
    # warm
    conv = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "R"}]
    s, b = call({"messages": conv[:2], "session_id": "w", "warm": True})
    check("warm needs an assistant message last: 400", s == 400)
    s, b = call({"messages": conv, "session_id": "w", "warm": True, "reasoning_effort": "low"})
    j = json.loads(b)
    check("warm evaluates the prefix the next turn shares", s == 200 and j.get("warm") == "done"
          and COMPLETIONS[-1]["prompt"] == "<system>S<user>U<assistant>R<user>" and COMPLETIONS[-1]["n_predict"] == 0) or print(s, j, COMPLETIONS)
    s, b = call({"messages": conv, "session_id": "w", "warm": True, "reasoning_effort": "low"})
    check("warm again: already", json.loads(b).get("warm") == "already") or print(b)
    s, b = call({"messages": conv + [{"role": "user", "content": "next"}], "session_id": "w", "reasoning_effort": "low"})
    check("the turn after warm continues", json.loads(b)["housho"]["context"] == "continued")
    s, b = call({"messages": conv + [{"role": "user", "content": "next"}, {"role": "assistant", "content": "ok"}], "session_id": "w",
                 "warm": True, "reasoning_effort": "low"})
    check("warm of what a reply left in the context: already", json.loads(b).get("warm") == "already") or print(b)
    # cancel a slow request
    res = {}
    th = threading.Thread(target=lambda: res.update(r=call({"messages": [{"role": "user", "content": "slow"}], "session_id": "d"})))
    th.start(); time.sleep(0.5)
    s, b = call(None, "/v1/live", "GET")
    lv = json.loads(b)
    busy = [c for c in lv["contexts"] if c["job"]]
    check("live: the busy slot has its owner", lv["n_seq"] == 2 and len(busy) == 1 and busy[0]["seq"] == 0
          and busy[0]["owner"] == {"kind": "chat", "name": "d"} and busy[0]["decoding"] and busy[0]["generated"] == 2) or print(lv)
    s, b = call({"session_id": "d"}, "/v1/chat/cancel")
    th.join()
    check("cancel", s == 200 and json.loads(b)["cancelled"] and res["r"][0] == 499) or print(s, b, res)
    s, b = call(None, "/v1/chat/sessions/c", "DELETE")
    check("close", s == 200)
    s, b = call(None, "/v1/chat/sessions", "GET")
    ids = sorted(x["id"] for x in json.loads(b)["sessions"])
    check("session list", ids == ["a", "b", "d", "w"])
    while SLOW.is_set():   # the scripted upstream sleeps on after the cancel
        time.sleep(0.1)
    time.sleep(0.5)        # past the gateway's /slots cache
    s, b = call(None, "/v1/stats", "GET")
    st = json.loads(b)
    check("stats", st["forks"] == 1 and st["continued"] == 2 and st["cancelled"] == 1 and st["draft_acceptance"] == 0.5
          and st["warmed"] == 1) or print(st)
    check("stats for the live page", st["decode_tokens"] == 40 and st["prefill_tokens"] == 100 and st["steps"] == 7
          and st["kv_total_positions"] == 65536 and st["kv_free_positions"] == 65536 - 52 and len(st["ttft_hist"]) == 16
          and sum(st["ttft_hist"]) >= 1) or print(st)
    s, b = call(None, "/v1/live", "GET")
    idle = json.loads(b)["contexts"]
    check("live: an idle slot keeps its context and last owner", idle and idle[0]["tier"] == 1 and idle[0]["evaluated"] == 52
          and idle[0]["owner"]["name"] == "d") or print(idle)
    req = urllib.request.Request(f"http://127.0.0.1:{GW}/ui")
    with urllib.request.urlopen(req, timeout=10) as r:
        page = r.read().decode()
    with urllib.request.urlopen(f"http://127.0.0.1:{GW}/", timeout=10) as r:
        page = r.read().decode()
    check("/ serves the chat page", "fetch('v1/chat/completions'" in page and "session_id:cur.id" in page)
    with urllib.request.urlopen(req, timeout=10) as r:
        page = r.read().decode()
    check("/ui serves the live page", r.headers["Content-Type"].startswith("text/html") and "fetch('v1/live'" in page and "llama.cpp" in page)
    # a picture on the CPU: marked once the prompt makes no progress
    pic = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 300000}}]}]
    DECODED[0] = 0
    th = threading.Thread(target=lambda: call({"messages": pic, "session_id": "pic", "stream": True})); th.start()
    seen = []
    for wait in (1, 3):
        time.sleep(wait)
        seen += [c for c in json.loads(call(None, "/v1/live", "GET")[1])["contexts"] if (c.get("owner") or {}).get("name") == "pic"]
    check("live: a picture on the CPU is marked, after a while", len(seen) == 2 and [c.get("pictures_on_cpu") for c in seen] == [None, True]
          and (seen[1]["evaluated"], seen[1]["pending"]) == (3000, 2000)) or print(seen)
    th.join(); time.sleep(0.5); DECODED[0] = 2
    # clients that stop reading: the session is free again after --send-timeout
    say = lambda x: [{"role": "user", "content": x}]
    for name, body in (("stream", {"messages": say("flood"), "stream": True}), ("plain reply", {"messages": say("big")})):
        k = stalled(dict(body, session_id="st"))
        t0, res = time.time(), {}
        ths = [threading.Thread(target=lambda n=n, b=b: res.update({n: call(b)[0]}), daemon=True) for n, b in (
            ("next", {"messages": say("x"), "session_id": "st"}),
            ("fork", {"messages": say("x"), "session_id": "fork of " + name, "fork_from": "st"}))]
        for th in ths: th.start()
        for th in ths: th.join(SEND_TIMEOUT * 4)
        dt = time.time() - t0
        check(f"stalled client, {name}: its session takes the next request and a fork", res == {"next": 200, "fork": 200}
              and SEND_TIMEOUT * 0.8 < dt < SEND_TIMEOUT * 2) or print(res, dt)
        if name == "stream":
            check("stalled client: llama-server's connection is closed", FLOOD_CUT.wait(2))
        k.close()
    s, b = call(None, "/v1/live", "GET")
    check("stalled clients leave no job in the live view", not any(c["job"] for c in json.loads(b)["contexts"]))
    k = stalled({"messages": say("flood"), "stream": True, "session_id": "sl"})     # slow, but it reads
    t0, got, end = time.time(), b"", False
    while not end and (d := k.recv(1 << 20)):
        got = (got + d)[-100:]; end = got.endswith(b"0\r\n\r\n"); time.sleep(0.15)
    check("a slow reader gets the whole stream", end and b"[DONE]" in got and time.time() - t0 > SEND_TIMEOUT * 1.5) or print(got, time.time() - t0)
    k.close()
    s, b = call({"messages": say("slow"), "stream": True, "session_id": "sl"})       # nothing to send for 3 s
    check("a silent llama-server is not a stalled client", s == 200 and b"[DONE]" in b)
    srv.shutdown(); srv.server_close()     # the lane is gone, the gate is still up
    s, b = call({"messages": [{"role": "user", "content": "x"}]})
    check("upstream down: 502 names the restart command", s == 502 and "housho_model.sh restart" in json.loads(b)["error"]) or print(s, b)
    s, b = call(None, "/v1/models", "GET")
    check("upstream down: GET answers 502 too", s == 502 and "restart" in json.loads(b)["error"]) or print(s, b)
finally:
    gw.terminate(); srv.shutdown()
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
