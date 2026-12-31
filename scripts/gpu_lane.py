#!/usr/bin/env python3
"""gpu_lane: run llama-server only while ComfyUI's queue has given housho the GPU.

Sits where llama-server used to listen (housho_gate's --upstream) and starts the real llama-server on demand:

  request arrives, lane down -> submit a HoushoGpuLease prompt to ComfyUI (comfy/housho_gpu_lease), wait until the
                                node reports "granted" (ComfyUI's models unloaded, every earlier job finished),
                                start llama-server, wait for /health, relay the request
  no request in flight and     -> stop llama-server, tell the node to release; the node waits for VRAM to return
    idle for --idle seconds,      to its baseline before the queue moves on
    or ComfyUI has a pending
    prompt (see below)
  lease revoked / ComfyUI gone -> stop llama-server at once (requests in flight fail)

When ComfyUI has a pending prompt, llama-server stops after a gap of --yield seconds without a request, or of
--yield-active seconds in a continuing conversation (its last request came within that time of the one before, even
if the lane yielded in between, or while another ran): a restart costs more than such a gap. Once ComfyUI has waited --hold-max seconds the
lane drains: running requests finish, new ones wait, llama-server stops, and the waiting ones take the next lease.
GETs (monitors polling /slots) never count as activity. A waiting request whose client has gone is dropped, and a
running one whose client reads so little that nothing can be sent for --send-timeout seconds is cancelled.

A lease prompt that start() gave up on (POST /prompt timed out, no GPU within --acquire-timeout, ...) may still be in
ComfyUI's queue, or get there later: a background thread finds it by its lease_id, and deletes or releases it. The
same goes for a lease whose release got no answer. On SIGTERM llama-server is stopped first, then every lease.

Requests are relayed byte for byte (one request per connection, "Connection: close"), so streaming, and cancelling
by closing the connection, behave as with llama-server itself. While the lane is down, GET /health answers ok and
GET /v1/models, /props answer from the last time it was up; other GETs (/slots, /metrics) answer 503 instead of
waking the GPU. With --cache-disk, llama-server reloads the saved contexts after a restart.

While it waits for the lease and while llama-server loads, the model files named in the command (-m, -md, --mmproj)
are read into the page cache with parallel reads (--prefetch threads): on WSL2 that is about 4x as fast as the page
faults of llama.cpp's mmap. Chunks already in the page cache are skipped, so a warm start pays nothing.

Two profiles of the same llama-server (--vision-ctx, when the command has --mmproj):
  text    the command as given: full context, projector where the command puts it (CPU: ~60 s per picture)
  vision  projector on the GPU (~0.6 s per picture), which only fits with the smaller context --vision-ctx
A request with a picture switches to vision if its estimated context fits there; if not, it runs in text, on the
CPU. The switch waits for the requests in flight, keeps the lease (no new turn in ComfyUI's queue), and takes one
warm start. Vision then also serves text requests, until one does not fit; a start after a stop picks the profile
of its first request, by the VRAM other programs hold once the lease is granted. Both profiles load the same files,
so they share the contexts in --cache-disk.

Usage: gpu_lane.py --port 20563 --upstream-port 20564 [--comfy URL] [--idle 600] [--yield 3] [--yield-active 25] \
         [--hold-max 120] [--log FILE] [--prefetch 4] [--vision-ctx 49152] \
         -- llama-server ... --port 20564
"""
import argparse, ctypes, http.client, json, os, select, signal, socket, socketserver, subprocess, sys, threading, time, urllib.request
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=20563)
ap.add_argument("--upstream-port", type=int, default=20564)
ap.add_argument("--comfy", default=os.getenv("HOUSHO_COMFY", "http://172.29.176.1:8188"))
ap.add_argument("--idle", type=float, default=600, help="stop llama-server after this many idle seconds")
ap.add_argument("--yield", dest="yield_s", type=float, default=3,
                help="when ComfyUI has a pending prompt, stop llama-server after this many idle seconds")
ap.add_argument("--yield-active", type=float, default=25, help="the same, in a continuing conversation")
ap.add_argument("--hold-max", type=float, default=120,
                help="let no new request in once a ComfyUI prompt has been pending for this many seconds")
ap.add_argument("--acquire-timeout", type=float, default=1800)
ap.add_argument("--startup-timeout", type=float, default=300)
ap.add_argument("--comfy-timeout", type=float, default=10, help="for one HTTP request to ComfyUI")
ap.add_argument("--comfy-gone", type=float, default=30, help="ComfyUI is gone after this many seconds without an answer")
ap.add_argument("--orphan-grace", type=float, default=60,
                help="how long a lease prompt whose POST got no answer is looked for in ComfyUI's queue")
ap.add_argument("--send-timeout", type=float, default=60,
                help="cancel a request when nothing can be sent to its client for this many seconds; 0: never")
ap.add_argument("--log", default="", help="llama-server output (appended)")
ap.add_argument("--cache-file", default="", help="keep /props and /v1/models across restarts (answered while down)")
ap.add_argument("--prefetch", type=int, default=4, help="threads reading the model files ahead of llama-server; 0: off")
ap.add_argument("--vision-ctx", type=int, default=0, help="context of the vision profile; 0: one profile only")
ap.add_argument("--vision-max-baseline", type=float, default=2300,
                help="stay in the text profile when other programs hold more VRAM than this (MiB)")
ap.add_argument("command", nargs=argparse.REMAINDER)
args = ap.parse_args()
CMD = args.command[1:] if args.command[:1] == ["--"] else args.command
if not CMD:
    sys.exit("gpu_lane: give the llama-server command after --")
COMFY = args.comfy.rstrip("/")
MODEL_ID = CMD[CMD.index("-m") + 1] if "-m" in CMD else "model"


def log(*a):
    print(time.strftime("%H:%M:%S"), "gpu_lane:", *a, file=sys.stderr, flush=True)


def comfy(method, path, body=None, timeout=args.comfy_timeout):
    """One request to ComfyUI: (status, JSON). OSError if there is no usable answer."""
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(COMFY + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, None
        except http.client.HTTPException as e2:     # the except below does not cover this handler
            raise OSError(f"bad answer from ComfyUI: {e2!r}") from e2
    except (http.client.HTTPException, ValueError) as e:
        raise OSError(f"bad answer from ComfyUI: {e!r}") from e


def refused(e):
    """Is nothing listening there? Then nothing of ours is in its queue either."""
    return isinstance(getattr(e, "reason", e), ConnectionRefusedError)


def comfy_queue(timeout=5):
    """ComfyUI's (running, pending) items, each [number, prompt_id, prompt, ...]."""
    st, q = comfy("GET", "/queue", timeout=timeout)
    if st != 200 or not isinstance(q, dict):
        raise OSError(f"GET /queue: {st}")
    return q.get("queue_running") or [], q.get("queue_pending") or []


def lease_of(item):
    """The lease_id of a queue item, None if it is not a housho lease."""
    try:
        return next((str(n["inputs"]["lease_id"]) for n in item[2].values() if n.get("class_type") == "HoushoGpuLease"), None)
    except (IndexError, KeyError, TypeError, AttributeError):
        return None


def clear_lease(lease, timeout=5):
    """One try at getting a lease prompt out of ComfyUI's queue. Returns what happened, None if it is not there.
    Never /interrupt: it would hit whatever runs by the time it arrives."""
    running, pending = comfy_queue(timeout)
    if ids := [i[1] for i in pending if lease_of(i) == lease]:
        comfy("POST", "/queue", {"delete": ids}, timeout)
        return "deleted"            # unless it started running in between: look again
    if any(lease_of(i) == lease for i in running):
        # 404 until the node itself starts
        return "released" if comfy("POST", f"/housho_lease/{lease}/release", timeout=timeout)[0] == 200 else "running"
    return None


class Prefetch:
    """Read files into the page cache with parallel buffered reads. Best effort: errors are logged, never raised."""
    CHUNK = 8 << 20

    def __init__(self, paths, threads):
        self.paths, self.n = paths, threads
        self.halt = threading.Event()
        self.thread = None

    def start(self):
        """Start a pass over the files unless one is running (cheap when everything is already cached)."""
        if self.n > 0 and self.paths and not (self.thread and self.thread.is_alive()):
            self.halt.clear()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def stop(self):
        self.halt.set()

    def run(self):
        t0, done = time.time(), []
        try:
            for path in self.paths:
                self.read(path, done)
        except Exception as e:  # noqa: BLE001 - llama-server reads the files itself if this fails
            log("prefetch failed:", e)
        dt = time.time() - t0
        log(f"prefetch {'stopped' if self.halt.is_set() else 'done'}: read {sum(done) >> 20} MB in {dt:.1f} s")

    def read(self, path, done):
        fd = os.open(path, os.O_RDONLY)
        try:
            todo = iter(self.missing(fd, os.fstat(fd).st_size))
            lock = threading.Lock()

            def worker():
                buf = bytearray(self.CHUNK)
                while not self.halt.is_set():
                    with lock:
                        off = next(todo, None)
                    if off is None:
                        return
                    try:
                        done.append(os.preadv(fd, [buf], off))
                    except OSError as e:
                        log("prefetch read failed:", e)
                        return
            ts = [threading.Thread(target=worker, daemon=True) for _ in range(self.n)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        finally:
            os.close(fd)

    def missing(self, fd, size):
        """Offsets of the chunks that are not fully in the page cache (every chunk if mincore cannot tell)."""
        offs = range(0, size, self.CHUNK)
        if not size:
            return []
        libc, page = ctypes.CDLL("libc.so.6", use_errno=True), os.sysconf("SC_PAGE_SIZE")
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        addr = libc.mmap(None, size, 1, 1, fd, 0)       # PROT_READ, MAP_SHARED; never touched
        if addr == ctypes.c_void_p(-1).value:
            return offs
        try:
            vec = ctypes.create_string_buffer((size + page - 1) // page)
            if libc.mincore(addr, size, vec):
                return offs
            res = vec.raw[:(size + page - 1) // page].translate(bytes(i & 1 for i in range(256)))
        finally:
            libc.munmap(addr, size)
        k = self.CHUNK // page
        return [o for i, o in enumerate(offs) if b"\0" in res[i * k:(i + 1) * k]]


def model_files(cmd):
    return [cmd[i + 1] for f in ("-m", "-md", "--mmproj") for i, a in enumerate(cmd[:-1]) if a == f]


class LaneError(Exception):
    pass


def vision_command(cmd):
    """The command with the projector on the GPU and the context cut to --vision-ctx."""
    out = [a for a in cmd if a != "--no-mmproj-offload"]
    out[out.index("-c") + 1] = str(args.vision_ctx)
    return out


CMDS = {"text": CMD}
if args.vision_ctx and "--mmproj" in CMD and "--no-mmproj-offload" in CMD and "-c" in CMD:
    CMDS["vision"] = vision_command(CMD)

IMAGE_TOKENS = 1200       # one picture: at most 1024 tokens (llama-server's cap) plus its separators
HELPERS = ("/apply-template", "/tokenize", "/detokenize")     # POSTs that are not a turn of a conversation
REPLY_TOKENS = 4096       # room for the reply when the request sets no max_tokens
REPLY_TOKENS_MAX = 8192   # clients set huge max_tokens values that are never used


class Need:
    """What a request needs: has it a picture, and how many tokens of context (a cautious estimate)."""

    def __init__(self, image=False, tokens=0, peek=False):
        self.image, self.tokens, self.peek = image, tokens, peek
        self.turn = True            # not one of HELPERS
        self.done = False           # already left the lane

    @classmethod
    def of(cls, body):
        try:
            o = json.loads(body)
        except ValueError:
            return cls(tokens=len(body) // 3)
        need, chars = cls(), [0, 0]             # ASCII, other

        def walk(x):
            if isinstance(x, str):
                n = len(x) if x.isascii() else sum(c < "\x80" for c in x)
                chars[0] += n
                chars[1] += len(x) - n
            elif isinstance(x, dict):
                if x.get("type") in ("image_url", "input_image", "image"):
                    need.image = True
                    need.tokens += IMAGE_TOKENS
                    return
                for k, v in x.items():
                    walk(k)
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            else:
                need.tokens += 1                # a number, for example a token id
        walk(o)
        reply = next((o[k] for k in ("max_tokens", "max_completion_tokens", "n_predict")
                      if isinstance(o, dict) and isinstance(o.get(k), int) and o[k] > 0), REPLY_TOKENS)
        need.tokens += int(chars[0] / 3.5) + chars[1] + min(reply, REPLY_TOKENS_MAX)
        return need


def gone(sock):
    """Has the client closed its connection? (Also if only its sending half, as in splice.)"""
    try:
        return not sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
    except BlockingIOError:
        return False
    except OSError:
        return True


class Lane:
    def __init__(self):
        self.cv = threading.Condition()
        self.state = "down"          # down | acquiring | up | switching | stopping
        self.exiting = False         # SIGTERM: no request may enter, nothing may be started
        self.error = None
        self.proc = None
        self.lease = None
        self.orphans = set()         # leases we are done with that may still be in ComfyUI's queue
        self.unanswered = set()      # leases whose POST /prompt has no answer: they may still reach the queue
        self.waiting = []            # the Needs in enter(), oldest first
        self.in_flight = 0           # requests waiting or running, without GETs
        self.turns = 0               # those that are turns of a conversation (not HELPERS)
        self.peeks = 0               # GETs running
        self.active = 0              # requests running on llama-server
        self.active_tokens = 0       # their estimated context
        self.profile = "text"        # of the running (or starting) llama-server
        self.switch_for = None       # the request a profile switch is made for; no other request may enter before it
        self.baseline = 0.0
        self.last_active = time.time()
        self.last_end = None         # when the last turn finished; survives a stop, as does continuing
        self.continuing = False      # the last turn to arrive came during, or soon after, another one
        self.pending_since = None    # when a pending ComfyUI prompt was first seen in this lease
        self.holding = False         # logged that a conversation is held
        self.draining = False        # ComfyUI waited too long: no request may enter
        self.served = False          # a request has entered in this lease
        self.cached = {}             # GET path -> (status, content-type, body) from when llama-server was up
        try:
            with open(args.cache_file) as f:
                self.cached = {k: (200, ct, b.encode()) for k, (ct, b) in json.load(f).items()}
        except (OSError, ValueError, TypeError):
            pass
        self.ups = 0
        self.prefetch = Prefetch(model_files(CMD), args.prefetch)
        self.wake = threading.Event()
        threading.Thread(target=self.watch, daemon=True).start()
        # llama-server is spawned from this one long-lived thread: PR_SET_PDEATHSIG fires when the spawning
        # *thread* exits, so a per-start thread would kill llama-server as soon as it was ready
        threading.Thread(target=self.starter, daemon=True).start()

    # ---- request side ----
    def target(self, need):
        """The profile a request must run in, or None if either will do."""
        if "vision" not in CMDS or need.tokens > args.vision_ctx or self.baseline > args.vision_max_baseline:
            return "text"
        return "vision" if need.image else None

    def enter(self, need, sock, leaving=None):
        """Count a request in and return once llama-server is up in a profile for it (LaneError if it cannot be, or if
        the client at sock has gone). leaving: its first try, which is counted out of llama-server but stays in flight."""
        with self.cv:
            if need.peek:
                if self.state != "up":
                    raise LaneError("idle")
                self.peeks += 1
                return
            if leaving:
                leaving.done = True
                self.active -= 1
                self.active_tokens -= leaving.tokens
                self.cv.notify_all()
            else:
                if need.turn:
                    self.continuing = self.turns > 0 or (self.last_end is not None
                                                         and time.time() - self.last_end <= args.yield_active)
                    self.turns += 1
                self.in_flight += 1
            error = None
            self.waiting.append(need)
            while True:
                if self.exiting:
                    error = "exiting"
                elif gone(sock):
                    error = "the client has gone"
                if error:
                    self.out(need)
                    raise LaneError(error)
                want = self.target(need)
                if self.state == "up" and not self.overdue():
                    mine = self.switch_for in (None, need)
                    if mine and want in (None, self.profile):
                        if self.profile == "text" or not self.active or self.active_tokens + need.tokens <= args.vision_ctx:
                            if self.switch_for is need:
                                self.switch_for = None
                                self.cv.notify_all()
                            break
                    elif mine:
                        self.switch_for = need
                        if not self.active:
                            self.state, self.profile = "switching", want
                            self.wake.set()
                elif self.state == "down":
                    self.state, self.error, self.profile = "acquiring", None, want or "text"
                    self.wake.set()
                self.cv.wait(2)             # now and then: gone()
                if self.state == "down":
                    error = self.error
            self.waiting.remove(need)
            self.served = True
            self.active += 1
            self.active_tokens += need.tokens

    def out(self, need):
        """Count a request out. Call with self.cv held."""
        self.in_flight -= 1
        self.turns -= need.turn
        if need in self.waiting:
            self.waiting.remove(need)
        if self.switch_for is need:
            self.switch_for = None
        self.cv.notify_all()

    def leave(self, need):
        with self.cv:
            if need.peek:
                self.peeks -= 1
                return
            self.active -= 1
            self.active_tokens -= need.tokens
            self.last_active = time.time()
            if need.turn:
                self.last_end = self.last_active
            self.out(need)

    # ---- lifecycle ----
    def starter(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            self.switch() if self.state == "switching" else self.start()

    def start(self):
        lease, pid = "housho-" + uuid.uuid4().hex[:12], str(uuid.uuid4())
        sent = answered = False      # the prompt may be in ComfyUI's queue; it certainly got there
        with self.cv:
            if self.exiting:
                return
            self.lease = lease       # before the POST, for bye()
            self.unanswered.add(lease)
        try:
            t0 = time.time()
            self.prefetch.start()
            sent = True
            try:
                st, r = comfy("POST", "/prompt", {"prompt": {"1": {"class_type": "HoushoGpuLease",
                                                                   "inputs": {"lease_id": lease}}},
                                                  "prompt_id": pid, "client_id": "housho-gpu-lane"})
            except OSError as e:
                sent = not refused(e)
                if not sent:
                    self.unanswered.discard(lease)
                raise
            self.unanswered.discard(lease)
            if st != 200 or not r or "prompt_id" not in r:
                sent = st == 200
                raise LaneError(f"ComfyUI refused the lease prompt ({st}): {json.dumps(r)[:300]}")
            pid, answered = r["prompt_id"], True    # an older ComfyUI ignores our id
            log("lease", lease, "queued as", pid)
            heard, missing = time.time(), 0
            while True:
                try:
                    st, r = comfy("GET", f"/housho_lease/{lease}")
                    h = comfy("GET", f"/history/{pid}")[1] or {} if st == 404 else {}
                    if st == 404 and not h:     # not started: still in the queue? (it may start between the two calls)
                        missing = 0 if any(lease_of(i) == lease for q in comfy_queue() for i in q) else missing + 1
                    heard = time.time()
                except OSError:             # keep the place in the queue
                    if time.time() - heard > args.comfy_gone:
                        raise
                    st, r, h = 0, None, {}
                if st == 200 and r["state"] == "granted":
                    break
                if st == 200 and r["state"] in ("failed", "releasing", "done"):
                    raise LaneError(f"lease {r['state']}: {r.get('reason')}")
                s = (h.get(pid) or {}).get("status") or {}
                if s.get("status_str") == "error":
                    raise LaneError(f"lease prompt failed: {json.dumps(s.get('messages'))[:300]}")
                if st == 404 and missing >= 2:
                    raise LaneError("the lease prompt is gone from ComfyUI's queue (ComfyUI restarted, or the queue was cleared)")
                if time.time() - t0 > args.acquire_timeout:
                    raise LaneError(f"no GPU from ComfyUI's queue within {args.acquire_timeout:.0f} s")
                time.sleep(0.5)
            with self.cv:           # choose again: other programs may hold more or less VRAM than in the last lease
                self.baseline = r.get("baseline") or 0.0
                self.profile = self.waiting and self.target(self.waiting[0]) or "text"
            log(f"granted after {time.time() - t0:.1f} s, baseline {self.baseline:.0f} MiB; starting llama-server ({self.profile})")
            self.prefetch.start()   # again: after a long wait in the queue some of it may have been evicted
            t1 = time.time()
            self.launch(lease)
            self.ups += 1
            log(f"llama-server ready in {time.time() - t1:.1f} s (total {time.time() - t0:.1f} s)")
            with self.cv:
                self.state, self.last_active = "up", time.time()
                self.cv.notify_all()
        except Exception as e:  # noqa: BLE001 - every failure leaves the lane down and the GPU released
            log("start failed:", e)
            self.prefetch.stop()
            self.kill()
            if sent:
                self.orphan(lease, answered)
            self.down(str(e))

    def down(self, error=None):
        with self.cv:
            self.state, self.error, self.lease, self.switch_for = "down", error, None, None
            self.pending_since, self.holding, self.draining, self.served = None, False, False, False
            self.cv.notify_all()

    def orphan(self, lease, answered):
        with self.cv:
            self.orphans.add(lease)
        threading.Thread(target=self.reap, args=(lease, answered), daemon=True).start()

    def reap(self, lease, answered):
        """Get a lease prompt we are done with out of ComfyUI's queue. Without an answer to its POST it may turn
        up late. No heartbeats: if all this fails, the node gives up by itself."""
        t0, first, did, end = time.time(), None, None, "gave up after 1 h"
        log("orphan", lease, "may be in ComfyUI's queue")
        while time.time() - t0 < 3600:
            try:
                now = clear_lease(lease)
                first = first or time.time()
                if now and now != did:
                    log("orphan", lease, {"deleted": "found pending, deleted", "released": "found running, released",
                                          "running": "found running, not ready for a release yet"}[now])
                did = now or did
                if not now and (did or answered):
                    end = "is gone from the queue"
                    break
                if not now and time.time() - first >= args.orphan_grace:
                    end = f"gave up: not in the queue for {args.orphan_grace:.0f} s"
                    break
            except OSError:
                pass
            except Exception as e:  # noqa: BLE001 - this thread must go on
                log("orphan", lease, "check failed:", repr(e))
            time.sleep(1)
        log("orphan", lease, end)
        with self.cv:
            self.orphans.discard(lease)
            self.unanswered.discard(lease)

    def launch(self, lease):
        """Start llama-server in self.profile and wait until it is ready."""
        out = open(args.log, "ab") if args.log else subprocess.DEVNULL
        with self.cv:           # so that bye() either prevents this process or knows it
            if self.exiting:
                raise LaneError("exiting")
            p = self.proc = subprocess.Popen(CMDS[self.profile], stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                             preexec_fn=lambda: __import__("ctypes").CDLL("libc.so.6").prctl(1, signal.SIGKILL))
        t1 = time.time()
        while True:
            if p.poll() is not None:
                raise LaneError(f"llama-server exited ({p.returncode}) while loading; see {args.log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.upstream_port}/health", timeout=2) as h:
                    if h.status == 200:
                        break
            except (OSError, ValueError):
                pass
            if time.time() - t1 > args.startup_timeout:
                raise LaneError("llama-server did not become ready")
            self.beat(lease)
            time.sleep(0.5)

    def beat(self, lease):
        try:
            comfy("POST", f"/housho_lease/{lease}/beat", timeout=5)
        except OSError:
            pass            # not worth a failed load; watch() sees whether the lease is lost

    def switch(self):
        """Replace llama-server by one in the other profile, under the same lease."""
        lease, t0 = self.lease, time.time()
        log(f"switching to {self.profile}")
        try:
            self.kill()
            self.prefetch.start()
            self.beat(lease)
            self.launch(lease)
            self.ups += 1
            log(f"llama-server ready in {self.profile} after {time.time() - t0:.1f} s")
            with self.cv:
                self.state, self.last_active = "up", time.time()
                self.cv.notify_all()
        except Exception as e:  # noqa: BLE001 - as in start()
            log("switch failed:", e)
            self.prefetch.stop()
            self.kill()
            self.release(lease)
            self.down(str(e))

    def kill(self):
        """Returns once llama-server is dead. Two threads may do this at once (bye)."""
        p = self.proc
        if not p:
            return
        try:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
            p.wait(30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        except ProcessLookupError:
            p.wait()
        self.proc = None

    def release(self, lease):
        if lease:
            try:
                st, r = comfy("POST", f"/housho_lease/{lease}/release")
                log("lease", lease, "released:", st, r and r.get("state"))
            except OSError as e:
                log("release failed, trying again in the background:", e)
                self.orphan(lease, True)

    def overdue(self):
        """Is the lane draining, or must it start to? Call with self.cv held. Asked at every entry too: requests that
        switch the profile back and forth leave watch() few chances to see the lane up."""
        waited = time.time() - (self.pending_since or time.time())
        if waited >= args.hold_max and self.pending_since and self.served and not self.draining:   # served: every lease gets something done
            self.draining = True
            log(f"draining: ComfyUI has waited {waited:.0f} s, {self.active} requests still running")
        return self.draining

    def due(self):
        """The reason to stop llama-server now, or None. Call with self.cv held."""
        now = time.time()
        idle = now - self.last_active
        if not self.in_flight and idle >= args.idle:
            return f"idle {idle:.0f} s"
        if self.pending_since is None:
            return None
        waited = now - self.pending_since
        if self.overdue():
            if self.active:
                return None
        elif self.in_flight or idle < args.yield_s:
            return None
        elif self.continuing and idle < args.yield_active:
            if not self.holding:
                self.holding = True
                log(f"ComfyUI has a pending prompt; holding for the conversation (gap {args.yield_active:.0f} s, "
                    f"at most {args.hold_max:.0f} s)")
            return None
        return f"ComfyUI has a pending prompt (idle {idle:.0f} s, ComfyUI waited {waited:.0f} s)"

    def stop(self, why=None):
        """Stop llama-server: at once for the reason given, else only if due() says so in the same critical section, so
        that no request can enter between the decision and the stop."""
        with self.cv:
            if self.state != "up":
                return
            why = why or self.due()
            if not why:
                return
            self.state, self.switch_for = "stopping", None
            lease = self.lease
        log("stopping llama-server:", why)
        try:
            self.kill()
            self.release(lease)
        finally:
            self.down()

    def exit(self):
        """Stop llama-server, then get every lease out of ComfyUI's queue, whatever the state. Takes about 10 s more at
        most; what is left then, the node gives up by itself."""
        with self.cv:
            self.exiting = True
            lease = self.lease
            self.cv.notify_all()
        self.kill()
        end = time.time() + 10
        with self.cv:
            todo = {x: [0, False] for x in self.orphans | ({lease} if lease else set())}    # tries without a find, found
        while todo and time.time() < end:
            for x, t in list(todo.items()):
                wait = max(0.5, min(4, end - time.time()))
                try:
                    if comfy("POST", f"/housho_lease/{x}/release", timeout=wait)[0] == 200:
                        del todo[x]
                    elif clear_lease(x, wait):      # it may start while it is deleted, so look again
                        t[1] = True
                    else:
                        t[0] += 1                   # its POST may be on the way
                        if t[1] or t[0] >= 3 and x not in self.unanswered:
                            del todo[x]
                except Exception as e:  # noqa: BLE001 - the others still need their turn
                    log("exit: lease", x, repr(e))
                    if refused(e):
                        del todo[x]
                if time.time() >= end:
                    break
            if todo:
                time.sleep(0.3)
        log("exit", f"with leases left: {list(todo)}" if todo else "clean")

    def look(self, lease):
        """Note whether ComfyUI has a pending prompt. A failed poll changes nothing."""
        try:
            pending = comfy_queue()[1]
        except OSError:
            return
        with self.cv:
            if self.lease != lease:
                return
            if any(lease_of(i) not in self.orphans for i in pending):
                self.pending_since = self.pending_since or time.time()
            else:
                if self.draining:
                    log("the pending prompt is gone: no longer draining")
                self.pending_since, self.holding, self.draining = None, False, False
                self.cv.notify_all()

    def watch(self):
        self.last_beat = self.last_q = 0.0
        self.silent_since = None
        while True:
            time.sleep(0.5)
            try:
                self.check()
            except Exception as e:  # noqa: BLE001 - without this thread the GPU would be held forever
                log("watch failed:", repr(e))

    def check(self):
        with self.cv:
            state, lease, proc = self.state, self.lease, self.proc
        now = time.time()
        if state != "up":
            self.silent_since = None
        elif proc and proc.poll() is not None:
            return self.stop(f"llama-server exited ({proc.returncode})")
        elif now - self.last_beat >= 5:
            self.last_beat = now
            try:
                st, r = comfy("POST", f"/housho_lease/{lease}/beat", timeout=5)
                self.silent_since = None
                if st == 404 or (st == 200 and r and r.get("state") != "granted"):
                    return self.stop(f"lease no longer granted ({st} {r and r.get('state')})")
            except OSError:
                self.silent_since = self.silent_since or now
                if now - self.silent_since > args.comfy_gone:
                    return self.stop(f"ComfyUI unreachable for {args.comfy_gone:.0f} s")
        # also while requests run or the profile is switched: --hold-max counts from the first sight
        if state in ("up", "switching") and now - self.last_q >= 2:
            self.last_q = now
            self.look(lease)
        self.stop()


LANE = Lane()


def read_head(sock):
    buf = b""
    while b"\r\n\r\n" not in buf:
        d = sock.recv(65536)
        if not d:
            return None, b""
        buf += d
        if len(buf) > 1 << 20:
            return None, b""
    head, rest = buf.split(b"\r\n\r\n", 1)
    return head.decode("latin-1"), rest


def respond(sock, status, body, ctype="application/json"):
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
    reason = {200: "OK", 503: "Service Unavailable", 400: "Bad Request"}.get(status, "")
    sock.sendall(f"HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                 f"Connection: close\r\n\r\n".encode() + body)


def give(s, d, who="a client has stopped reading its reply"):
    """Send d to s; False if s has gone, or takes nothing for --send-timeout seconds (from its last progress)."""
    d = memoryview(d)
    try:
        while d:
            if not select.select([], [s], [], args.send_timeout or None)[1]:
                log(f"{who}: nothing sent for {args.send_timeout:.0f} s, cancelled")
                return False
            try:
                d = d[s.send(d, socket.MSG_DONTWAIT):]
            except BlockingIOError:
                pass
        return True
    except OSError:
        return False


def splice(c, u):
    """Relay between client and llama-server until either closes or stops reading."""
    socks = [c, u]
    while True:
        r, _, x = select.select(socks, [], socks)   # no timeout: a long prefill sends nothing for minutes
        if x:
            return
        for s in r:
            try:
                d = s.recv(65536)
            except OSError:
                return
            if not d:
                return
            if not (give(c, d) if s is u else give(u, d, "llama-server does not read what a client sends")):
                return


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        c = self.request
        head, rest = read_head(c)
        if head is None:
            return
        lines = head.split("\r\n")
        try:
            method, path, _ = lines[0].split(" ", 2)
        except ValueError:
            return respond(c, 400, {"error": "bad request"})
        hdrs = [h for h in lines[1:] if h and not h.lower().startswith(("connection:", "keep-alive:"))]
        n = next((int(h.split(":", 1)[1]) for h in hdrs if h.lower().startswith("content-length:")), 0)
        while len(rest) < n:
            d = c.recv(65536)
            if not d:
                return
            rest += d
        p = path.split("?", 1)[0]
        if p == "/lane":
            with LANE.cv:
                return respond(c, 200, {"state": LANE.state, "profile": LANE.profile, "in_flight": LANE.in_flight + LANE.peeks,
                                        "lease": LANE.lease, "continuing": LANE.continuing, "draining": LANE.draining,
                                        "comfy_wait_s": LANE.pending_since and round(time.time() - LANE.pending_since, 1),
                                        "idle_s": round(time.time() - LANE.last_active, 1), "starts": LANE.ups,
                                        "error": LANE.error})
        if method == "GET" and LANE.state != "up":
            if p == "/health":
                return respond(c, 200, {"status": "ok", "lane": LANE.state})
            if p in LANE.cached:
                st, ct, b = LANE.cached[p]
                return respond(c, st, b, ct)
            if p == "/v1/models":
                return respond(c, 200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
            return respond(c, 503, {"error": {"message": "GPU lane is idle", "lane": LANE.state}})
        # the vision profile's smaller context must not reach clients, which plan with the full one
        if method == "GET" and p in LANE.cached and LANE.profile == "vision":
            st, ct, b = LANE.cached[p]
            return respond(c, st, b, ct)
        need = Need(peek=True) if method == "GET" else Need.of(rest)
        need.turn = p not in HELPERS
        if need.image:
            log(f"picture request, about {need.tokens} tokens: {LANE.target(need)}")
        self.relay(c, method, path, hdrs, rest, need)

    def relay(self, c, method, path, hdrs, rest, need, leaving=None):
        """Run one request on llama-server. leaving: the first try, which still counts as running."""
        p = path.split("?", 1)[0]
        try:
            LANE.enter(need, c, leaving)
        except LaneError as e:
            try:
                return respond(c, 503, {"error": {"message": f"GPU lane: {e}", "type": "server_error"}})
            except OSError:
                return
        try:
            u = socket.create_connection(("127.0.0.1", args.upstream_port), timeout=10)
            u.settimeout(None)
            u.sendall((f"{method} {path} HTTP/1.1\r\n" + "\r\n".join(hdrs) + "\r\nConnection: close\r\n\r\n")
                      .encode("latin-1") + rest)
            if method == "GET" and p in ("/v1/models", "/props"):
                b = b""
                while d := u.recv(65536):
                    b += d
                give(c, b)
                h, _, body = b.partition(b"\r\n\r\n")
                if b" 200 " in h.split(b"\r\n", 1)[0]:
                    ct = next((x.split(b":", 1)[1].strip().decode() for x in h.split(b"\r\n")
                               if x.lower().startswith(b"content-type:")), "application/json")
                    if b"transfer-encoding: chunked" not in h.lower() and LANE.profile == "text":
                        LANE.cached[p] = (200, ct, body)
                        if args.cache_file:
                            try:
                                with open(args.cache_file + ".tmp", "w") as f:
                                    json.dump({k: (v[1], v[2].decode()) for k, v in LANE.cached.items()}, f)
                                os.replace(args.cache_file + ".tmp", args.cache_file)
                            except (OSError, UnicodeDecodeError):
                                pass
            else:
                first = b""
                # wait on both ends: a client that closes while the prompt is processed is handled by splice
                if LANE.profile == "vision" and c not in select.select([c, u], [], [])[0]:
                    first = u.recv(65536)
                    if first.startswith(b"HTTP/1.1 400"):
                        while d := u.recv(65536):
                            first += d
                        if b"exceed_context_size" in first:   # the estimate was too low: again, with the full context
                            u.close()
                            retry = Need(need.image, args.vision_ctx + 1)
                            retry.turn = need.turn
                            log(f"estimated {need.tokens} tokens, but over the vision context: again in text")
                            return self.relay(c, method, path, hdrs, rest, retry, need)
                if give(c, first):
                    splice(c, u)
            u.close()
        except OSError as e:
            try:
                respond(c, 503, {"error": {"message": f"GPU lane: upstream: {e}", "type": "server_error"}})
            except OSError:
                pass
        finally:
            if not need.done:
                LANE.leave(need)


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    srv = Server((args.host, args.port), Handler)

    def bye(*_):
        LANE.exit()
        os._exit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGHUP, bye)
    log(f"listening on {args.host}:{args.port}, llama-server on {args.upstream_port} on demand, ComfyUI {COMFY}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
