"""housho-gate's live view: GET /ui (housho-serve's page, src/server/live_ui.inc) and GET /v1/live, on llama-server.

housho-serve's scheduler knows every context; here the picture is put together from three sources:
  llama-server GET /slots    per slot: busy or not, tokens in the slot, tokens generated so far, task id
  llama-server GET /metrics  prompt tokens evaluated (counted per batch) and generated (counted when a task ends),
                             llama_decode() calls (= steps); needs --metrics
  the gateway's own requests owner (chat session / agent session, agent, task), start time, prompt progress and the
                             generated text of streamed requests (the gateway streams its agents' requests itself)
A request is matched to a slot by order: llama-server numbers tasks in arrival order, so the n-th oldest request in
flight is on the busy slot with the n-th smallest task id (requests sent to llama-server directly can shift this).
Requests beyond the busy slots wait for one (shown as waiting cells after the slots).
A streamed request with pictures whose prompt makes no progress is marked "pictures_on_cpu".
"""
import http.client, json, os, re, shutil, subprocess, threading, time

N_BUCKETS = 16
EDGES = [0.01 * 30000 ** (i / (N_BUCKETS - 2)) for i in range(N_BUCKETS - 1)]   # as housho-serve's WaitHist
TAIL_CHARS = 400
PICTURE_S = 3               # no prompt progress for this long: a picture on the CPU (~60 s; a prompt batch or one on the GPU ~0.6 s)
IMAGE_TOKENS = 1000         # about what one picture takes


def ui_page():
    """housho-serve's live page, read from its source so that both stay the same."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "server", "live_ui.inc")
    try:
        s = open(src, encoding="utf-8").read()
        html = s[s.index('R"HTML(') + 7:s.rindex(')HTML"')]
    except (OSError, ValueError):
        return "<!doctype html><meta charset=utf-8><title>housho live</title><p>src/server/live_ui.inc not found</p>"
    return (html.replace("<title>housho live</title>", "<title>housho live (llama.cpp)</title>")
                .replace("<h1>housho live</h1>", "<h1>housho live <small style=\"color:var(--mut)\">llama.cpp + DFlash</small></h1>"
                         "<a href=\"chat\" style=\"color:var(--mut);text-decoration:none\">チャット</a>")
                .replace("本並列(--seqs)", "本並列(スロット)")
                # relative, so that the page also works behind a proxy that serves it under a path prefix
                .replace("fetch('/v1/", "fetch('v1/"))


def chat_page():
    """The chat page (scripts/housho_gate_chat.html): streams from v1/chat/completions with a session id per conversation."""
    try:
        return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "housho_gate_chat.html"), encoding="utf-8").read()
    except OSError:
        return "<!doctype html><meta charset=utf-8><title>housho chat</title><p>scripts/housho_gate_chat.html not found</p>"


def prompt_size(messages):
    """-> (estimated tokens, pictures) of a request's messages; the pictures' base64 data is not counted as text."""
    pics = 0

    def strip(x):
        nonlocal pics
        if isinstance(x, dict):
            if x.get("type") in ("image_url", "input_image", "image"):
                pics += 1
                return None
            return {k: strip(v) for k, v in x.items()}
        return [strip(v) for v in x] if isinstance(x, list) else x
    text = json.dumps(strip(messages), ensure_ascii=False)
    return len(text) // 3 + pics * IMAGE_TOKENS, pics


class Job:
    """One request to llama-server that the gateway sent (a chat request, a warm-up, an agent's model call)."""

    def __init__(self, owner, est_prompt, pictures=0):
        self.owner, self.est, self.pictures = owner, est_prompt, pictures
        self.t_moved = None                     # when its slot was first seen busy, then its last prompt progress
        self.t0, self.t_first = time.time(), None
        self.total = self.processed = None      # prompt progress (streamed requests)
        self.generated, self.tail = 0, ""

    def progress(self, p):
        self.total, self.processed, self.t_moved = p.get("total"), p.get("processed"), time.time()

    def on_cpu(self, now):
        """Its slot is busy: is llama-server encoding one of its pictures on the CPU?"""
        self.t_moved = self.t_moved or now
        return bool(self.pictures and not self.t_first and now - self.t_moved > PICTURE_S)

    def text(self, s):
        if s:
            self.tail = (self.tail + s)[-TAIL_CHARS:]


class Live:
    def __init__(self, up):
        self.up, self.mu = up, threading.Lock()
        self.jobs = []
        self.ttft = [0] * N_BUCKETS
        self.ttft_count, self.ttft_sum = 0, 0.0
        self.t0 = time.time()
        self.slot_owner = {}                    # slot id -> owner of its last request (the slot keeps that context)
        self.cache = {}
        self.smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else None)

    # ---- requests ----
    def begin(self, owner, body=None):
        """owner: {"kind": "chat", "name": <session id>} or {"kind": "agent", "name", "agent", "task"}."""
        est, pics = prompt_size(body.get("messages", [])) if isinstance(body, dict) else (0, 0)
        j = Job(owner, est, pics if pics and body.get("stream") else 0)     # without a stream there is no progress to see
        with self.mu:
            self.jobs.append(j)
        return j

    def first_token(self, j, t=None):
        if j.t_first is not None:
            return
        j.t_first = t or time.time()
        s = j.t_first - j.t0
        b = 0
        while b < N_BUCKETS - 1 and s >= EDGES[b]:
            b += 1
        with self.mu:
            self.ttft[b] += 1
            self.ttft_count += 1
            self.ttft_sum += s

    def end(self, j, timings=None):
        if timings and j.t_first is None and timings.get("predicted_n"):
            self.first_token(j, j.t0 + timings.get("prompt_ms", 0) / 1000)
        with self.mu:
            if j in self.jobs:
                self.jobs.remove(j)

    def sse(self, j, line):
        """Read one streamed line of llama-server's chat completion into the job. Returns the parsed chunk or None."""
        if not line.startswith(b"data: {"):
            return None
        try:
            o = json.loads(line[6:])
        except ValueError:
            return None
        if "prompt_progress" in o:
            j.progress(o["prompt_progress"])
        for ch in o.get("choices") or []:
            d = ch.get("delta") or {}
            piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
            for tc in d.get("tool_calls") or []:
                f = tc.get("function") or {}
                piece += (f"\n{f['name']}(" if f.get("name") else "") + (f.get("arguments") or "")
            if piece:
                self.first_token(j)
                j.generated += 1
                j.text(piece)
        return o

    # ---- llama-server state ----
    def _get(self, path, ttl):
        now = time.time()
        hit = self.cache.get(path)
        if hit and now - hit[0] < ttl:
            return hit[1]
        try:
            c = http.client.HTTPConnection(self.up.hostname, self.up.port, timeout=3)
            c.request("GET", path)
            r = c.getresponse()
            b = r.read()
            c.close()
            v = b.decode() if r.status == 200 else None
        except (OSError, http.client.HTTPException):
            v = None
        self.cache[path] = (now, v)
        return v

    def slots(self):
        s = self._get("/slots", 0.3)
        try:
            return json.loads(s) if s else []
        except ValueError:
            return []

    def metrics(self):
        m = {}
        for line in (self._get("/metrics", 0.3) or "").splitlines():
            g = re.match(r"llamacpp:(\w+) ([0-9.eE+-]+)$", line)
            if g:
                m[g.group(1)] = float(g.group(2))
        return m

    def gpu(self):
        hit = self.cache.get("gpu")
        if hit and time.time() - hit[0] < 1.0:
            return hit[1]
        v = {}
        if self.smi:
            try:
                dev = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
                out = subprocess.run([self.smi, "-i", dev, "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                u, p, t, mem = [x.strip() for x in out.strip().split(",")]
                v = {"gpu_util": float(u), "gpu_power_w": float(p), "gpu_temp_c": float(t), "gpu_mem_used": float(mem) * 2 ** 20}
            except (OSError, ValueError, subprocess.SubprocessError):
                v = {}
        self.cache["gpu"] = (time.time(), v)
        return v

    # ---- what /v1/live and /v1/stats report ----
    def live(self):
        now = time.time()
        slots = self.slots()
        with self.mu:
            jobs = sorted(self.jobs, key=lambda j: j.t0)
        busy = sorted((s for s in slots if s.get("is_processing")), key=lambda s: s.get("id_task", 0))
        on_slot = dict(zip((s["id"] for s in busy), jobs))
        ctxs = []
        for s in slots:
            nt = s.get("next_token") or [{}]
            n_dec = nt[0].get("n_decoded", 0) or 0
            held = s.get("n_prompt_tokens", 0) or 0
            if s.get("is_processing"):
                j = on_slot.get(s["id"])
                if j:
                    self.slot_owner[s["id"]] = j.owner
                prefill = n_dec == 0 and not (j and j.t_first)
                if prefill and j and j.total:
                    evaluated, pending = j.processed or 0, max(1, j.total - (j.processed or 0))
                elif prefill:
                    evaluated, pending = held, max(1, (j.est if j else 0) - held)
                else:
                    evaluated, pending = held, 0
                ctxs.append({"seq": s["id"], "evaluated": evaluated, "pending": pending,
                             "generated": max(n_dec, j.generated if j else 0),
                             "max_tokens": n_dec + max(0, nt[0].get("n_remain", 0) or 0), "job": True, "admitted": True,
                             "decoding": not prefill, "paused": False, "mem_wait": False, "mem_deferred": False,
                             "prefix_wait": False, "parked": False, "tier": 0,
                             "job_age_s": round(now - j.t0, 2) if j else 0.0, "idle_s": 0.0,
                             **({"pictures_on_cpu": True} if prefill and j and j.on_cpu(now) else {}),
                             **({"owner": j.owner} if j and j.owner else {}),
                             **({"tail": j.tail[-TAIL_CHARS:]} if j and j.tail else {})})
            elif held:
                ctxs.append({"seq": s["id"], "evaluated": held, "pending": 0, "generated": 0, "max_tokens": 0, "job": False,
                             "admitted": False, "decoding": False, "paused": False, "mem_wait": False, "mem_deferred": False,
                             "prefix_wait": False, "parked": False, "tier": 1, "job_age_s": 0.0, "idle_s": 0.0,
                             **({"owner": self.slot_owner[s["id"]]} if self.slot_owner.get(s["id"]) else {})})
        for k, j in enumerate(jobs[len(busy):]):   # sent, no slot yet
            ctxs.append({"seq": len(slots) + k, "evaluated": 0, "pending": max(1, j.est), "generated": 0, "max_tokens": 0,
                         "job": True, "admitted": False, "decoding": False, "paused": False, "mem_wait": False,
                         "mem_deferred": False, "prefix_wait": False, "parked": False, "tier": 0,
                         "job_age_s": round(now - j.t0, 2), "idle_s": 0.0, **({"owner": j.owner} if j.owner else {})})
        used = sum(1 for c in ctxs if c["seq"] < len(slots))
        return {"t": now, "n_seq": len(slots), "places": len(slots), "places_used": used, "contexts": ctxs}

    def stats(self, cached_tokens):
        """The fields of housho-serve's /v1/stats that the live page reads."""
        slots, m = self.slots(), self.metrics()
        live_gen = sum((s.get("next_token") or [{}])[0].get("n_decoded", 0) or 0 for s in slots if s.get("is_processing"))
        in_slots = sum(s.get("n_prompt_tokens", 0) or 0 for s in slots)
        total = slots[0].get("n_ctx", 0) if slots else 0   # --kv-unified: every slot reports the whole pool
        with self.mu:
            hist, cnt, ssum = list(self.ttft), self.ttft_count, self.ttft_sum
        return {"uptime_s": round(time.time() - self.t0, 1), "architecture": "muse (llama.cpp + DFlash)",
                "decode_tokens": int(m.get("tokens_predicted_total", 0) + live_gen),
                "prefill_tokens": int(m.get("prompt_tokens_total", 0)), "steps": int(m.get("n_decode_total", 0)),
                "cached_tokens": cached_tokens, "kv_total_positions": total, "kv_free_positions": max(0, total - in_slots),
                "places": len(slots), "metrics_enabled": bool(m),
                "ttft_hist": hist, "ttft_count": cnt, "ttft_sum_s": round(ssum, 3), "wait_hist_edges_s": EDGES,
                "gpu_util": 0, "gpu_power_w": 0, "gpu_temp_c": 0, "gpu_mem_used": 0, **self.gpu()}


def stream_chat(up, body, live, job, conns=None, lock=None):
    """POST a chat completion to llama-server streamed (so that the live view sees its progress and text) and put the
    reply together as the non-streamed response would be: (message, finish_reason, timings, usage)."""
    body = dict(body, stream=True, return_progress=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection(up.hostname, up.port, timeout=3600)
    if conns is not None:
        with lock:
            conns.add(c)
    try:
        c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"llama-server {r.status}: {r.read()[:300]!r}")
        content, reasoning, calls, finish, timings, usage = [], [], {}, None, {}, {}
        for line in r:
            o = live.sse(job, line) if live else (json.loads(line[6:]) if line.startswith(b"data: {") else None)
            if not o:
                continue
            if "error" in o:
                raise RuntimeError(f"llama-server: {json.dumps(o['error'])[:300]}")
            timings = o.get("timings") or timings
            usage = o.get("usage") or usage
            for ch in o.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"): content.append(d["content"])
                if d.get("reasoning_content"): reasoning.append(d["reasoning_content"])
                for tc in d.get("tool_calls") or []:
                    t = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"): t["id"] = tc["id"]
                    f = tc.get("function") or {}
                    t["function"]["name"] += f.get("name") or ""
                    t["function"]["arguments"] += f.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    finally:
        if conns is not None:
            with lock:
                conns.discard(c)
        c.close()
        if live:
            live.end(job, timings)
    msg = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [calls[k] for k in sorted(calls)]
    return msg, finish, timings, usage
