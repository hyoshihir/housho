#!/usr/bin/env python3
"""housho-gate's agent sessions on a scripted upstream (CPU only), driven by benchmarks/harness/housho_client.py as
a harness would: file tools and commands relayed to the harness, fork + join, the fork worker's prompt starting with
the lead's messages and the same tools, stop, and the result record. Usage: python3 tests/housho_gate_agent_test.py"""
import json, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/harness"))
from housho_client import run_session, _call  # noqa: E402

UP, GW = 20566, 20567
SEEN = []


def call(name, **args):
    return {"id": f"c{len(SEEN)}{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def script(msgs):
    """The scripted model: what to answer to this conversation."""
    last = msgs[-1]
    first_user = next(m["content"] for m in msgs if m["role"] == "user")
    if "[You are now worker" in (last.get("content") or ""):
        return {"content": "", "tool_calls": [call("write_file", path="b.txt", content="from worker")]}
    if last["role"] == "tool" and last["name"] == "write_file" and any("[You are now worker" in (m.get("content") or "") for m in msgs):
        return {"content": "worker: wrote b.txt"}
    if "sleep" in first_user:
        return {"content": "", "tool_calls": [call("run", command="sleep 30")]}
    n_tool = sum(m["role"] == "tool" for m in msgs)
    if n_tool == 0:
        return {"content": "", "tool_calls": [call("write_file", path="a.txt", content="hello\nworld"), call("run", command="wc -l a.txt")]}
    if n_tool == 2:
        return {"content": "", "tool_calls": [call("edit_file", path="a.txt", old_text="world", new_text="there"),
                                              call("read_file", path="a.txt")]}
    if n_tool == 4:
        return {"content": "", "tool_calls": [call("fork", do="write b.txt")]}
    if n_tool == 5:
        return {"content": "", "tool_calls": [call("join")]}
    return {"content": "all done"}


class Up(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}' if self.path == "/health" else b'[]'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        o = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(o)
        msg = dict(script(o["messages"]), role="assistant")
        t = {"prompt_n": 10, "cache_n": 90, "predicted_n": 7, "prompt_ms": 5, "draft_n": 6, "draft_n_accepted": 3}
        if o.get("stream"):   # as llama-server streams: progress, text, tool call pieces, then usage + timings
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            ev = [{"choices": [{"delta": {"role": "assistant"}}], "prompt_progress": {"total": 100, "cache": 90, "processed": 100}}]
            if msg.get("content"):
                ev += [{"choices": [{"delta": {"content": msg["content"][:3]}}]}, {"choices": [{"delta": {"content": msg["content"][3:]}}]}]
            for i, c in enumerate(msg.get("tool_calls") or []):
                a = c["function"]["arguments"]
                ev += [{"choices": [{"delta": {"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                                               "function": {"name": c["function"]["name"], "arguments": a[:5]}}]}}]},
                       {"choices": [{"delta": {"tool_calls": [{"index": i, "function": {"arguments": a[5:]}}]}}]}]
            ev += [{"choices": [{"delta": {}, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}]},
                   {"choices": [], "usage": {"completion_tokens": 7}, "timings": t}]
            for e in ev:
                self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush(); self.close_connection = True
            return
        b = json.dumps({"choices": [{"message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                        "timings": t, "usage": {"completion_tokens": 7}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


srv = ThreadingHTTPServer(("127.0.0.1", UP), Up)
threading.Thread(target=srv.serve_forever, daemon=True).start()
gw = subprocess.Popen([sys.executable, "-I", str(ROOT / "scripts/housho_gate.py"), "--port", str(GW), "--upstream", f"http://127.0.0.1:{UP}"])
BASE = f"http://127.0.0.1:{GW}"
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    fails += not cond
    return cond


work = tempfile.mkdtemp(prefix="gate-agent-")


def execute(command, timeout_s):
    r = subprocess.run(["bash", "-c", command], capture_output=True, timeout=timeout_s + 5, cwd=work)
    return r.returncode, (r.stdout + r.stderr).decode()


try:
    for _ in range(50):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1); break
        except Exception:
            time.sleep(0.1)
    res, trace = run_session(BASE, "make a.txt and b.txt", execute, deadline_s=60, workspace=work, agents=2, thought_branches=2)
    check("session done", res["status"] == "done" and res["final_text"] == "all done") or print(res)
    check("files written through the harness", Path(work, "a.txt").read_text() == "hello\nthere\n" and Path(work, "b.txt").read_text() == "from worker\n")
    check("trace has the relayed commands", len(trace) >= 6 and all("command" in t and "exit_code" in t for t in trace))
    check("accounting", res["turns"] == 5 and res["forks"] == 1 and res["tasks_done"] == 1 and res["draft_acceptance"] == 0.5
          and res["lead_generated"] == 35 and res["worker_generated"] == 14) or print(res)
    check("unsupported options reported", res["unsupported_options"] == ["thought_branches"])
    lead_first = SEEN[0]
    worker = next(o for o in SEEN if any("[You are now worker" in (m.get("content") or "") for m in o["messages"]))
    lead_at_fork = next(o for o in SEEN if sum(m["role"] == "tool" for m in o["messages"]) == 4 and o is not worker)
    check("fork worker starts with the lead's messages", worker["messages"][:len(lead_at_fork["messages"])] == lead_at_fork["messages"])
    check("fork worker has the lead's tools", worker["tools"] == lead_first["tools"] and any(t["function"]["name"] == "fork" for t in worker["tools"]))
    check("reasoning default xhigh", lead_first["chat_template_kwargs"]["reasoning_effort"] == "xhigh")
    check("model calls are streamed (for the live view)", all(o.get("stream") and o.get("return_progress") for o in SEEN))
    # stop a session whose command never returns
    sid = _call(BASE, "POST", "/v1/sessions", {"instruction": "sleep please", "workspace": work})["id"]
    ev = _call(BASE, "GET", f"/v1/sessions/{sid}/next?wait=10")
    check("exec event", ev["type"] == "exec" and "sleep 30" in ev["command"])
    _call(BASE, "POST", f"/v1/sessions/{sid}/stop", {})
    ev = _call(BASE, "GET", f"/v1/sessions/{sid}/next?wait=10")
    check("stop ends the session", ev["type"] == "done" and ev["result"]["status"] == "cancelled") or print(ev)
    _call(BASE, "DELETE", f"/v1/sessions/{sid}")
    try:
        _call(BASE, "GET", f"/v1/sessions/{sid}")
        check("delete forgets", False)
    except urllib.error.HTTPError as e:
        check("delete forgets", e.code == 404)
    check("stats count agent sessions", _call(BASE, "GET", "/v1/stats")["agent_sessions"] == 0)
finally:
    gw.terminate(); srv.shutdown()
print("ALL PASSED" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
