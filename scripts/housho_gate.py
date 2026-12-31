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
A client that keeps its connection open but reads so little that nothing can be sent for --send-timeout seconds is
disconnected, so that its session is free for the next request.

Endpoints: POST /v1/chat/completions (+ session_id, fork_from), POST /v1/chat/cancel {"session_id"},
DELETE /v1/chat/sessions/<id> and /v1/sessions/<id>, GET /v1/chat/sessions, GET /v1/stats, GET /v1/models, GET /health,
and housho-serve's agent sessions: POST /v1/sessions, GET /v1/sessions/<id>[/next], POST /v1/sessions/<id>/result,
POST /v1/sessions/<id>/stop (scripts/housho_gate_agent.py).

The /chat and /ui pages are read from disk on every request: editing them needs no restart. Do not kill only the gate of
a running service: serve_llamacpp_rtx4090.sh then stops the GPU lane too, and a gate started by hand answers 502.
To load changed Python code, restart the whole service: scripts/housho_model.sh restart

Usage: housho_gate.py [--port 20561] [--upstream http://127.0.0.1:20563] [--state serve-data/gate_sessions.json]
"""
import argparse, http.client, io, json, os, re, select, socket, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I leaves the script's directory out
from housho_gate_agent import Sessions                             # noqa: E402
from housho_gate_live import Live, ui_page, chat_page                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=20561)
ap.add_argument("--extra-port", type=int, action="append", default=[],
                help="also listen here (same sessions), e.g. the workspace's web port for the live page")
ap.add_argument("--upstream", default="http://127.0.0.1:20563")
ap.add_argument("--state", default="", help="file the session table is kept in across restarts (with --cache-disk, "
                                             "llama-server keeps the contexts too)")
ap.add_argument("--send-timeout", type=float, default=60,
                help="disconnect a client when nothing can be sent to it for this many seconds; 0: never")
args = ap.parse_args()
UP = urllib.parse.urlsplit(args.upstream)
LIVE = Live(UP)
AGENTS = Sessions(UP, LIVE)


def conv_key(msgs, o):
    """What a context holds, for warm's "already": the messages and what else the prompt is rendered from."""
    return hash(json.dumps([msgs, o.get("tools"), o.get("chat_template_kwargs")], sort_keys=True, ensure_ascii=False))


class Sess:
    def __init__(self, sid):
        self.id, self.busy, self.requests, self.cancel = sid, False, 0, None
        self.held = None                # conv_key of what the context holds after the last request
        self.prompt_tokens = 0          # prompt tokens of the last request: what a continuation should reuse
        self.forked_from, self.last_ms = None, 0


LOCK = threading.Condition()
SESS = {}
STATS = {k: 0 for k in ("requests", "streamed", "warmed", "continued", "started_again", "forks", "cancelled", "errors",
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


def upstream_error(e=None):
    """Why llama-server did not answer; when nothing listens there, how to bring the service back."""
    if isinstance(e, ConnectionRefusedError):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "housho_model.sh")
        env = f"HOUSHO_PORT={args.port} UPSTREAM_PORT={UP.port} " if (args.port, UP.port) != (20561, 20563) else ""
        return (f"upstream failed: nothing listens on {args.upstream} (the GPU lane / llama-server is down). "
                f"Restart the whole service, not only the gate: {env}{script} restart")
    return "upstream failed" + (f": {type(e).__name__}: {e}" if e else "")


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


class ClientWriter(io.BufferedIOBase):
    """Unbuffered writes to a client (as socketserver's own wfile) that give up after --send-timeout seconds without
    progress. The connection is then shut down, so that later writes fail at once instead of waiting again."""

    def __init__(self, sock):
        self.sock, self.poll = sock, select.poll()
        self.poll.register(sock, select.POLLOUT)

    def writable(self):
        return True

    def write(self, b):
        with memoryview(b) as m:
            n = 0
            while n < m.nbytes:
                if not self.poll.poll(args.send_timeout * 1000 if args.send_timeout > 0 else None):
                    print(f"housho-gate: a client has stopped reading its reply: nothing sent for {args.send_timeout:g} s, "
                          "disconnected", file=sys.stderr, flush=True)
                    try:
                        self.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    raise TimeoutError("the client has stopped reading")
                try:
                    n += self.sock.send(m[n:], socket.MSG_DONTWAIT)
                except BlockingIOError:
                    pass
            return n


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.wfile = ClientWriter(self.connection)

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
        try:
            c, r = upstream("GET", path, timeout=30)
            b = r.read()
        except (OSError, http.client.HTTPException) as e:
            return self.reply(502, {"error": upstream_error(e)})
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
        if u.path in ("/", "/chat", "/ui"):
            b = (ui_page() if u.path == "/ui" else chat_page()).encode()   # read per request: page edits need no restart
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return self.wfile.write(b)
        if u.path == "/v1/live":
            return self.reply(200, LIVE.live())
        if self.path in ("/health", "/v1/models", "/slots", "/metrics", "/props"):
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
            # the fields of housho-serve's /v1/stats that the live page (/ui) reads, from llama-server's /slots and /metrics
            st.update(LIVE.stats(st["reused_context_tokens"]))
            st["slots"] = [{"id": s.get("id"), "processing": s.get("is_processing"), "n_ctx": s.get("n_ctx"),
                            "tokens": s.get("n_prompt_tokens")} for s in LIVE.slots()]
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
        warm = bool(o.pop("warm", False))
        if fork_from and not sid:
            return self.reply(400, {"error": "fork_from needs a session_id for the new session"})
        msgs = o["messages"]
        if warm and (not sid or len(msgs) < 2 or not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "assistant"):
            return self.reply(400, {"error": "warm needs a session_id and messages that end with an assistant message"})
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
                if warm and sess.requests and sess.held == conv_key(msgs[:-1], o):
                    return self.reply(200, {"warm": "already", "context_tokens": sess.prompt_tokens})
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
            if warm:
                self.warm(o, sess, kind)
            else:
                self.ok = False
                self.run(o, sess, kind)
                if sess:   # what the context holds: these messages and the reply
                    sess.held = conv_key(msgs, o) if self.ok else None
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
        job = LIVE.begin({"kind": "chat", "name": sess.id} if sess else None, o)
        try:
            self._run(o, sess, kind, t0, t_first, stream, job)
        finally:
            LIVE.end(job)

    def _run(self, o, sess, kind, t0, t_first, stream, job):
        want_progress = bool(o.get("return_progress"))
        if stream:
            o["return_progress"] = True      # for the live view; dropped from the relay unless the client asked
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
        except (OSError, http.client.HTTPException) as e:
            c.close()
            STATS["cancelled" if cancelled.is_set() else "errors"] += 1
            return self.reply(499 if cancelled.is_set() else 502, {"error": "cancelled" if cancelled.is_set() else upstream_error(e)})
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
            LIVE.end(job, t)
            kind = self.kind(kind, sess, t)
            account(t, sess, kind)
            self.ok = True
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
                d = LIVE.sse(job, line)
                if d is not None and "prompt_progress" in d and not want_progress:
                    d.pop("prompt_progress")
                    line = b"data: " + json.dumps(d, ensure_ascii=False).encode() + b"\n"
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
                self.ok = not cancelled.is_set()
            try:
                self.chunk(b"")
            except OSError:
                pass

    def warm(self, o, sess, kind):
        """housho-serve's "warm": true: evaluate the conversation (it ends with an assistant message) so that the next
        request, which adds a user turn, starts from the cache. The template renders the conversation followed by two
        different user turns; what both start with is exactly what the next request starts with. That text is evaluated
        with n_predict 0 (llama-server's /completion), and the slot keeps it."""
        t0 = time.time()
        tpl = {k: o[k] for k in ("tools", "chat_template_kwargs", "tool_choice", "parallel_tool_calls") if k in o}
        try:
            a, b = (json.loads(upstream("POST", "/apply-template", dict(tpl, messages=o["messages"] + [{"role": "user", "content": x}]),
                                        timeout=60)[1].read())["prompt"] for x in ("A", "B"))
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
            STATS["errors"] += 1
            if isinstance(e, ConnectionRefusedError):
                return self.reply(502, {"error": upstream_error(e)})
            return self.reply(400, {"error": f"the chat template rejects these messages: {e}"})
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        job = LIVE.begin({"kind": "chat", "name": sess.id}, o)
        c = http.client.HTTPConnection(UP.hostname, UP.port, timeout=3600)
        cancelled = threading.Event()

        def cancel():
            cancelled.set()
            try:
                c.sock.shutdown(2)
            except (OSError, AttributeError):
                pass
        sess.cancel = cancel
        t, n_prompt = {}, 0
        try:
            c.request("POST", "/completion", body=json.dumps({"prompt": a[:n], "n_predict": 0, "cache_prompt": True, "stream": True,
                                                               "return_progress": True}).encode(),
                      headers={"Content-Type": "application/json"})
            r = c.getresponse()
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                d = json.loads(line[6:])
                if "prompt_progress" in d:
                    job.progress(d["prompt_progress"])
                n_prompt = d.get("tokens_evaluated", n_prompt)
                t = d.get("timings") or t
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            c.close()
            LIVE.end(job)
        if not t:
            STATS["cancelled" if cancelled.is_set() else "errors"] += 1
            return self.reply(499 if cancelled.is_set() else 502, {"error": "cancelled" if cancelled.is_set() else "upstream failed"})
        t = dict(t, predicted_n=0)            # n_predict 0: the token llama-server reports is not kept as a reply
        kind = self.kind(kind, sess, t)
        account(t, sess, kind)
        sess.held = conv_key(o["messages"][:-1], o)
        STATS["warmed"] += 1
        self.reply(200, {"warm": "done", "context_tokens": t.get("prompt_n", 0) + t.get("cache_n", 0),
                         "usage": {"prompt_tokens": n_prompt, "completion_tokens": 0, "total_tokens": n_prompt,
                                   "prompt_tokens_details": {"cached_tokens": t.get("cache_n", 0)}},
                         "housho": dict(info_block(t, sess, kind, t0, None), warm=True)})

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
for xp in args.extra_port:
    x = ThreadingHTTPServer((args.host, xp), H)
    x.daemon_threads = True
    threading.Thread(target=x.serve_forever, daemon=True).start()
print(f"housho-gate: {args.host}:{args.port}{''.join(f'+{p}' for p in args.extra_port)} -> {args.upstream}, {len(SESS)} session(s) restored", flush=True)
srv.serve_forever()
