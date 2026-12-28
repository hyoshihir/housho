#!/usr/bin/env python3
"""housho-gate: HOUSHO's chat API (sessions, fork, cancel, stats) in front of llama-server + DFlash.

HOUSHO clients send the same requests as to housho-serve; the model runs in llama-server (llama.cpp CUDA kernels and
DFlash speculative decoding, see docs/rtx4090-llamacpp-gate.md). What HOUSHO does with its own scheduler, llama-server
does with its context memory when started as scripts/serve_llamacpp_rtx4090.sh:

  housho-serve                                  here
  session_id: the context stays after a reply   the slot keeps it; an idle slot is saved to the RAM cache (and the
                                                disk cache) when its place is needed, and loaded back by prefix
  fork_from: the new session copies the parent  the request starts with the parent's prompt: the slot holding it is
                                                copied (prompt sharing between slots), or the RAM cache entry loaded
  a session that lost its place starts again    it is loaded from RAM or disk (no re-evaluation)

The gateway keeps the session bookkeeping of housho-serve (one request at a time per session, 409 on a fork whose
session exists, cancel, close), and adds the "housho" block to every reply, from llama-server's timings.

Endpoints: POST /v1/chat/completions (+ session_id, fork_from), POST /v1/chat/cancel {"session_id"},
DELETE /v1/chat/sessions/<id> and /v1/sessions/<id>, GET /v1/chat/sessions, GET /v1/stats, GET /v1/models, GET /health,
and housho-serve's agent sessions: POST /v1/sessions, GET /v1/sessions/<id>[/next], POST /v1/sessions/<id>/result,
POST /v1/sessions/<id>/stop (scripts/housho_gate_agent.py).

Usage: housho_gate.py [--port 20561] [--upstream http://127.0.0.1:20563] [--state serve-data/gate_sessions.json]
"""
import argparse, http.client, json, os, re, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I leaves the script's directory out
from housho_gate_agent import Sessions                             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=20561)
ap.add_argument("--upstream", default="http://127.0.0.1:20563")
ap.add_argument("--state", default="", help="file the session table is kept in across restarts (with --cache-disk, "
                                             "llama-server keeps the contexts too)")
args = ap.parse_args()
UP = urllib.parse.urlsplit(args.upstream)
AGENTS = Sessions(UP)


class Sess:
    def __init__(self, sid):
        self.id, self.busy, self.requests, self.cancel = sid, False, 0, None
        self.prompt_tokens = 0          # prompt tokens of the last request: what a continuation should reuse
        self.forked_from, self.last_ms = None, 0


LOCK = threading.Condition()
SESS = {}
STATS = {k: 0 for k in ("requests", "streamed", "continued", "started_again", "forks", "cancelled", "errors",
                        "evaluated_prompt_tokens", "reused_context_tokens", "generated_tokens", "draft_tokens",
                        "draft_accepted")}


def save_state():
    if not args.state:
        return
    with LOCK:
        d = {s.id: {"requests": s.requests, "prompt_tokens": s.prompt_tokens, "forked_from": s.forked_from,
                    "last_ms": s.last_ms} for s in SESS.values()}
    with open(args.state, "w") as f:
        json.dump(d, f)


def load_state():
    if not args.state:
        return
    try:
        d = json.load(open(args.state))
    except (OSError, ValueError):
        return
    for sid, v in d.items():
        s = Sess(sid)
        s.requests, s.prompt_tokens, s.forked_from, s.last_ms = v["requests"], v["prompt_tokens"], v["forked_from"], v["last_ms"]
        SESS[sid] = s


def upstream(method, path, body=None, timeout=1800):
    c = http.client.HTTPConnection(UP.hostname, UP.port, timeout=timeout)
    c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
              headers={"Content-Type": "application/json"} if body is not None else {})
    return c, c.getresponse()


def info_block(t, sess, kind, t0, t_first):
    n_eval, n_cache = t.get("prompt_n", 0), t.get("cache_n", 0)
    return {"backend": "llama.cpp", "context": kind, "evaluated_prompt_tokens": n_eval, "reused_context_tokens": n_cache,
            "first_token_s": round(t_first - t0, 3) if t_first else None, "total_s": round(time.time() - t0, 3),
            "draft_tokens": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
            **({"session_id": sess.id} if sess and sess.id else {}),
            **({"forked_from": sess.forked_from} if kind == "fork" and sess else {})}


def account(t, sess, kind):
    with LOCK:
        STATS["evaluated_prompt_tokens"] += t.get("prompt_n", 0)
        STATS["reused_context_tokens"] += t.get("cache_n", 0)
        STATS["generated_tokens"] += t.get("predicted_n", 0)
        STATS["draft_tokens"] += t.get("draft_n", 0) or 0
        STATS["draft_accepted"] += t.get("draft_n_accepted", 0) or 0
        if kind == "continued": STATS["continued"] += 1
        elif kind == "started again": STATS["started_again"] += 1
        if sess:
            sess.prompt_tokens = t.get("prompt_n", 0) + t.get("cache_n", 0)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return None

    def passthrough(self, path):
        c, r = upstream("GET", path, timeout=30)
        b = r.read()
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
        c.close()

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        m = re.fullmatch(r"/v1/sessions/([A-Za-z0-9]+)(/next)?", u.path)
        if m:
            s = AGENTS.get(m.group(1))
            if not s:
                return self.reply(404, {"error": "no such session"})
            if m.group(2):
                wait = int(urllib.parse.parse_qs(u.query).get("wait", ["30"])[0])
                return self.reply(200, s.next_event(wait))
            return self.reply(200, s.info())
        if self.path in ("/health", "/v1/models", "/slots", "/metrics"):
            return self.passthrough(self.path)
        if self.path == "/v1/chat/sessions":
            with LOCK:
                return self.reply(200, {"sessions": [{"id": s.id, "busy": s.busy, "requests": s.requests,
                                                      "context_tokens": s.prompt_tokens, "forked_from": s.forked_from}
                                                     for s in SESS.values()]})
        if self.path == "/v1/stats":
            with LOCK:
                st = dict(STATS, sessions=len(SESS), busy_sessions=sum(s.busy for s in SESS.values()), **AGENTS.stats())
            st["draft_acceptance"] = round(st["draft_accepted"] / st["draft_tokens"], 3) if st["draft_tokens"] else None
            try:
                c, r = upstream("GET", "/slots", timeout=10)
                slots = json.loads(r.read())
                c.close()
                st["slots"] = [{"id": s.get("id"), "processing": s.get("is_processing"), "n_ctx": s.get("n_ctx")} for s in slots]
            except Exception as e:  # /slots can be disabled
                st["slots"] = str(e)
            return self.reply(200, st)
        self.reply(404, {"error": "not found"})

    def do_DELETE(self):
        m = re.fullmatch(r"/v1/(?:chat/)?sessions/([^/]+)", self.path)
        if not m:
            return self.reply(404, {"error": "not found"})
        if self.path.startswith("/v1/sessions/") and AGENTS.forget(m.group(1)):
            return self.reply(200, {})
        with LOCK:
            s = SESS.pop(urllib.parse.unquote(m.group(1)), None)
            if s and s.cancel: s.cancel()
            LOCK.notify_all()
        save_state()
        self.reply(200 if s else 404, {} if s else {"error": "no such session"})

    def do_POST(self):
        if self.path == "/v1/sessions":
            return self.reply(*AGENTS.open(self.body()))
        m = re.fullmatch(r"/v1/sessions/([A-Za-z0-9]+)/(result|stop)", self.path)
        if m:
            s = AGENTS.get(m.group(1))
            if not s:
                return self.reply(404, {"error": "no such session"})
            if m.group(2) == "stop":
                s.cancel()
                return self.reply(200, {})
            o = self.body()
            if not isinstance(o, dict) or "call_id" not in o:
                return self.reply(400, {"error": "body must be JSON with call_id"})
            s.post_result(o)
            return self.reply(200, {})
        if self.path == "/v1/chat/cancel":
            o = self.body() or {}
            with LOCK:
                s = SESS.get(o.get("session_id", ""))
                ok = bool(s and s.busy and s.cancel)
                if ok: s.cancel()
            return self.reply(200 if s else 404, {"cancelled": ok} if s else {"error": "no such session"})
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": "not found"})
        o = self.body()
        if not isinstance(o, dict) or not isinstance(o.get("messages"), list):
            return self.reply(400, {"error": "body must be JSON with messages"})
        sid, fork_from = o.pop("session_id", None), o.pop("fork_from", None)
        if fork_from and not sid:
            return self.reply(400, {"error": "fork_from needs a session_id for the new session"})
        # Muse Glimmer's template reads the reasoning strength from chat_template_kwargs
        if "reasoning_effort" in o:
            o.setdefault("chat_template_kwargs", {}).setdefault("reasoning_effort", o["reasoning_effort"])
        o["cache_prompt"] = True
        o.setdefault("timings_per_token", False)

        sess, kind = None, "new"
        with LOCK:
            if sid and sid in SESS:
                if fork_from:
                    return self.reply(409, {"error": f"session {sid} exists already; a fork needs a new session_id"})
                sess = SESS[sid]
                LOCK.wait_for(lambda: not sess.busy)
                if SESS.get(sid) is not sess:
                    return self.reply(409, {"error": f"session {sid} was closed"})
                kind = "continued" if sess.requests else "new"
            elif sid:
                sess = Sess(sid)
                if fork_from:
                    par = SESS.get(fork_from)
                    if par is None:
                        return self.reply(404, {"error": f"no chat session {fork_from} to fork from"})
                    LOCK.wait_for(lambda: not par.busy)  # the parent's reply must be in its context first
                    sess.forked_from, kind = fork_from, "fork"
                    STATS["forks"] += 1
                SESS[sid] = sess
            if sess:
                sess.busy, sess.requests, sess.last_ms = True, sess.requests + 1, int(time.time() * 1000)
            STATS["requests"] += 1
        try:
            self.run(o, sess, kind)
        finally:
            with LOCK:
                if sess:
                    sess.busy, sess.cancel, sess.last_ms = False, None, int(time.time() * 1000)
                LOCK.notify_all()
            if sess:
                save_state()

    def run(self, o, sess, kind):
        t0, t_first = time.time(), None
        stream = bool(o.get("stream"))
        c = http.client.HTTPConnection(UP.hostname, UP.port, timeout=1800)
        cancelled = threading.Event()

        def cancel():  # closing the connection makes llama-server stop the task
            cancelled.set()
            try:
                c.sock.shutdown(2)
            except (OSError, AttributeError):
                pass
        if sess:
            sess.cancel = cancel
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(o).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse()
        except (OSError, http.client.HTTPException):
            c.close()
            STATS["cancelled" if cancelled.is_set() else "errors"] += 1
            return self.reply(499 if cancelled.is_set() else 502, {"error": "cancelled" if cancelled.is_set() else "upstream failed"})
        if r.status != 200 and not stream:
            b = r.read()
            STATS["errors"] += 1
            self.send_response(r.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        if not stream:
            try:
                j = json.loads(r.read())
            except (OSError, ValueError):
                j = None
            c.close()
            if j is None:
                STATS["cancelled" if cancelled.is_set() else "errors"] += 1
                return self.reply(499 if cancelled.is_set() else 502, {"error": "cancelled" if cancelled.is_set() else "upstream failed"})
            t = j.get("timings", {})
            t_first = t0 + t.get("prompt_ms", 0) / 1000
            kind = self.kind(kind, sess, t)
            account(t, sess, kind)
            j["housho"] = info_block(t, sess, kind, t0, t_first)
            return self.reply(200, j)
        # streaming: relay the SSE lines, read the timings from the last chunk
        STATS["streamed"] += 1
        self.send_response(r.status)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        t = {}
        try:
            for line in r:
                if t_first is None and line.startswith(b"data: {"):
                    t_first = time.time()
                if line.startswith(b"data: {") and b'"timings"' in line:
                    try:
                        t = json.loads(line[6:]).get("timings", {}) or t
                    except ValueError:
                        pass
                if line.startswith(b"data: [DONE]") and t:
                    kind = self.kind(kind, sess, t)
                    extra = {"object": "chat.completion.chunk", "choices": [], "housho": info_block(t, sess, kind, t0, t_first)}
                    self.chunk(b"data: " + json.dumps(extra).encode() + b"\n\n")
                self.chunk(line)
        except (OSError, http.client.HTTPException):
            pass
        finally:
            c.close()
            if cancelled.is_set():
                STATS["cancelled"] += 1
            if t:
                account(t, sess, kind)
            try:
                self.chunk(b"")
            except OSError:
                pass

    def chunk(self, b):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        if not b:
            self.wfile.flush()

    @staticmethod
    def kind(kind, sess, t):
        # a continuation that reused less than its session held started again (the context was dropped)
        if kind == "continued" and sess and t.get("cache_n", 0) < 0.9 * sess.prompt_tokens:
            return "started again"
        return kind


load_state()
srv = ThreadingHTTPServer((args.host, args.port), H)
srv.daemon_threads = True
print(f"housho-gate: {args.host}:{args.port} -> {args.upstream}, {len(SESS)} session(s) restored", flush=True)
srv.serve_forever()
