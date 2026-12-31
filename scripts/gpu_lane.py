#!/usr/bin/env python3
"""gpu_lane: run llama-server only while ComfyUI's queue has given housho the GPU.

Sits where llama-server used to listen (housho_gate's --upstream) and starts the real llama-server on demand:

  request arrives, lane down -> submit a HoushoGpuLease prompt to ComfyUI (comfy/housho_gpu_lease), wait until the
                                node reports "granted" (ComfyUI's models unloaded, every earlier job finished),
                                start llama-server, wait for /health, relay the request
  no request in flight and     -> stop llama-server, tell the node to release; the node waits for VRAM to return
    idle for --idle seconds,      to its baseline before the queue moves on
    or ComfyUI has a pending
    prompt after a --yield gap
  lease revoked / ComfyUI gone -> stop llama-server at once (requests in flight fail)

Requests are relayed byte for byte (one request per connection, "Connection: close"), so streaming, and cancelling
by closing the connection, behave as with llama-server itself. While the lane is down, GET /health answers ok and
GET /v1/models, /props answer from the last time it was up; other GETs (/slots, /metrics) answer 503 instead of
waking the GPU. With --cache-disk, llama-server reloads the saved contexts after a restart.

While it waits for the lease and while llama-server loads, the model files named in the command (-m, -md, --mmproj)
are read into the page cache with parallel reads (--prefetch threads): on WSL2 that is about 4x as fast as the page
faults of llama.cpp's mmap. Chunks already in the page cache are skipped, so a warm start pays nothing.

Usage: gpu_lane.py --port 20563 --upstream-port 20564 [--comfy URL] [--idle 600] [--yield 3] [--log FILE] \
         [--prefetch 4] \
         -- llama-server ... --port 20564
"""
import argparse, ctypes, json, os, select, signal, socket, socketserver, subprocess, sys, threading, time, urllib.request
import uuid

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=20563)
ap.add_argument("--upstream-port", type=int, default=20564)
ap.add_argument("--comfy", default=os.getenv("HOUSHO_COMFY", "http://172.29.176.1:8188"))
ap.add_argument("--idle", type=float, default=600, help="stop llama-server after this many idle seconds")
ap.add_argument("--yield", dest="yield_s", type=float, default=3,
                help="when ComfyUI has a pending prompt, stop llama-server after this many idle seconds")
ap.add_argument("--acquire-timeout", type=float, default=1800)
ap.add_argument("--startup-timeout", type=float, default=300)
ap.add_argument("--log", default="", help="llama-server output (appended)")
ap.add_argument("--cache-file", default="", help="keep /props and /v1/models across restarts (answered while down)")
ap.add_argument("--prefetch", type=int, default=4, help="threads reading the model files ahead of llama-server; 0: off")
ap.add_argument("command", nargs=argparse.REMAINDER)
args = ap.parse_args()
CMD = args.command[1:] if args.command[:1] == ["--"] else args.command
if not CMD:
    sys.exit("gpu_lane: give the llama-server command after --")
COMFY = args.comfy.rstrip("/")
MODEL_ID = CMD[CMD.index("-m") + 1] if "-m" in CMD else "model"


def log(*a):
    print(time.strftime("%H:%M:%S"), "gpu_lane:", *a, file=sys.stderr, flush=True)


def comfy(method, path, body=None, timeout=10):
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


class Lane:
    def __init__(self):
        self.cv = threading.Condition()
        self.state = "down"          # down | acquiring | up | stopping
        self.error = None
        self.proc = None
        self.lease = None
        self.prompt_id = None
        self.in_flight = 0
        self.last_active = time.time()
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
    def enter(self):
        """Count a request in and return once llama-server is up (raises LaneError if it cannot be)."""
        with self.cv:
            self.in_flight += 1
            while self.state != "up":
                if self.state == "down":
                    self.state, self.error = "acquiring", None
                    self.wake.set()
                self.cv.wait()
                if self.state == "down" and self.error:
                    self.in_flight -= 1
                    self.last_active = time.time()
                    raise LaneError(self.error)

    def leave(self):
        with self.cv:
            self.in_flight -= 1
            self.last_active = time.time()

    # ---- lifecycle ----
    def starter(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            self.start()

    def start(self):
        lease, pid = "housho-" + uuid.uuid4().hex[:12], None
        try:
            t0 = time.time()
            self.prefetch.start()
            st, r = comfy("POST", "/prompt", {"prompt": {"1": {"class_type": "HoushoGpuLease",
                                                               "inputs": {"lease_id": lease}}},
                                               "client_id": "housho-gpu-lane"})
            if st != 200 or not r or "prompt_id" not in r:
                raise LaneError(f"ComfyUI refused the lease prompt ({st}): {json.dumps(r)[:300]}")
            pid = r["prompt_id"]
            with self.cv:
                self.lease, self.prompt_id = lease, pid
            log("lease", lease, "queued as", pid)
            while True:
                st, r = comfy("GET", f"/housho_lease/{lease}")
                if st == 200 and r["state"] == "granted":
                    break
                if st == 200 and r["state"] in ("failed", "releasing", "done"):
                    raise LaneError(f"lease {r['state']}: {r.get('reason')}")
                if st == 404:
                    h = comfy("GET", f"/history/{pid}")[1] or {}
                    s = (h.get(pid) or {}).get("status") or {}
                    if s.get("status_str") == "error":
                        raise LaneError(f"lease prompt failed: {json.dumps(s.get('messages'))[:300]}")
                if time.time() - t0 > args.acquire_timeout:
                    comfy("POST", "/queue", {"delete": [pid]})
                    raise LaneError(f"no GPU from ComfyUI's queue within {args.acquire_timeout:.0f} s")
                time.sleep(0.5)
            log(f"granted after {time.time() - t0:.1f} s, baseline {r.get('baseline'):.0f} MiB; starting llama-server")
            self.prefetch.start()   # again: after a long wait in the queue some of it may have been evicted
            out = open(args.log, "ab") if args.log else subprocess.DEVNULL
            self.proc = subprocess.Popen(CMD, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                         preexec_fn=lambda: __import__("ctypes").CDLL("libc.so.6").prctl(1, signal.SIGKILL))
            t1 = time.time()
            while True:
                if self.proc.poll() is not None:
                    raise LaneError(f"llama-server exited ({self.proc.returncode}) while loading; see {args.log}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.upstream_port}/health", timeout=2) as h:
                        if h.status == 200:
                            break
                except (OSError, ValueError):
                    pass
                if time.time() - t1 > args.startup_timeout:
                    raise LaneError("llama-server did not become ready")
                comfy("POST", f"/housho_lease/{lease}/beat")
                time.sleep(0.5)
            self.ups += 1
            log(f"llama-server ready in {time.time() - t1:.1f} s (total {time.time() - t0:.1f} s)")
            with self.cv:
                self.state, self.last_active = "up", time.time()
                self.cv.notify_all()
        except Exception as e:  # noqa: BLE001 - every failure leaves the lane down and the GPU released
            log("start failed:", e)
            self.prefetch.stop()
            self.kill()
            if pid:
                self.release(lease)
            with self.cv:
                self.state, self.error, self.lease = "down", str(e), None
                self.cv.notify_all()

    def kill(self):
        p, self.proc = self.proc, None
        if not p:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        except ProcessLookupError:
            p.wait()

    def release(self, lease):
        if lease:
            try:
                st, r = comfy("POST", f"/housho_lease/{lease}/release")
                log("lease", lease, "released:", st, r and r.get("state"))
            except OSError as e:
                log("release failed (the node falls back to its heartbeat timeout):", e)

    def stop(self, why):
        with self.cv:
            if self.state != "up":
                return
            self.state = "stopping"
            lease = self.lease
        log("stopping llama-server:", why)
        self.kill()
        self.release(lease)
        with self.cv:
            self.state, self.lease = "down", None
            self.cv.notify_all()

    def watch(self):
        last_beat = last_q = 0.0
        pending, unreachable_since = False, None
        while True:
            time.sleep(0.5)
            with self.cv:
                state, lease, busy, idle = self.state, self.lease, self.in_flight, time.time() - self.last_active
            if state != "up":
                pending, unreachable_since = False, None
                continue
            now = time.time()
            if self.proc and self.proc.poll() is not None:
                self.stop(f"llama-server exited ({self.proc.returncode})")
                continue
            if now - last_beat >= 5:
                last_beat = now
                try:
                    st, r = comfy("POST", f"/housho_lease/{lease}/beat", timeout=5)
                    unreachable_since = None
                    if st == 404 or (r and r.get("state") != "granted"):
                        self.stop(f"lease no longer granted ({st} {r and r.get('state')})")
                        continue
                except OSError:
                    unreachable_since = unreachable_since or now
                    if now - unreachable_since > 30:
                        self.stop("ComfyUI unreachable for 30 s")
                        continue
            if busy:
                continue
            if idle >= args.idle:
                self.stop(f"idle {idle:.0f} s")
                continue
            if idle >= args.yield_s:
                if now - last_q >= 2:
                    last_q = now
                    try:
                        pending = bool(comfy("GET", "/queue", timeout=5)[1].get("queue_pending"))
                    except (OSError, AttributeError):
                        pending = False
                if pending:
                    self.stop("ComfyUI has a pending prompt")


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


def splice(a, b):
    socks = [a, b]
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
            (b if s is a else a).sendall(d)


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
                return respond(c, 200, {"state": LANE.state, "in_flight": LANE.in_flight, "lease": LANE.lease,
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
        try:
            LANE.enter()
        except LaneError as e:
            return respond(c, 503, {"error": {"message": f"GPU lane: {e}", "type": "server_error"}})
        try:
            u = socket.create_connection(("127.0.0.1", args.upstream_port), timeout=10)
            u.settimeout(None)
            u.sendall((f"{method} {path} HTTP/1.1\r\n" + "\r\n".join(hdrs) + "\r\nConnection: close\r\n\r\n")
                      .encode("latin-1") + rest)
            if method == "GET" and p in ("/v1/models", "/props"):
                b = b""
                while d := u.recv(65536):
                    b += d
                c.sendall(b)
                h, _, body = b.partition(b"\r\n\r\n")
                if b" 200 " in h.split(b"\r\n", 1)[0]:
                    ct = next((x.split(b":", 1)[1].strip().decode() for x in h.split(b"\r\n")
                               if x.lower().startswith(b"content-type:")), "application/json")
                    if b"transfer-encoding: chunked" not in h.lower():
                        LANE.cached[p] = (200, ct, body)
                        if args.cache_file:
                            try:
                                with open(args.cache_file + ".tmp", "w") as f:
                                    json.dump({k: (v[1], v[2].decode()) for k, v in LANE.cached.items()}, f)
                                os.replace(args.cache_file + ".tmp", args.cache_file)
                            except (OSError, UnicodeDecodeError):
                                pass
            else:
                splice(c, u)
            u.close()
        except OSError as e:
            try:
                respond(c, 503, {"error": {"message": f"GPU lane: upstream: {e}", "type": "server_error"}})
            except OSError:
                pass
        finally:
            LANE.leave()


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    srv = Server((args.host, args.port), Handler)

    def bye(*_):
        if LANE.state == "acquiring" and LANE.prompt_id:   # don't leave a lease for a lane that is gone
            try:
                comfy("POST", "/queue", {"delete": [LANE.prompt_id]}, timeout=3)
                comfy("POST", f"/housho_lease/{LANE.lease}/release", timeout=3)
            except OSError:
                pass
        LANE.kill()
        LANE.stop("lane exiting")
        os._exit(0)

    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGHUP, bye)
    log(f"listening on {args.host}:{args.port}, llama-server on {args.upstream_port} on demand, ComfyUI {COMFY}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
