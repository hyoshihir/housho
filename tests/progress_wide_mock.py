#!/usr/bin/env python3
"""CPU check of the agent option progress_wide (stall rule with a wider progress signal), on housho-serve-mock.

usage: progress_wide_mock.py <muse model.gguf> [build dir] [port]

The scripted model issues the same `run` command every turn: nothing is written, the output is never new. Expected:
  progress_wide off   first stall after stall_turns (12) turns
  progress_wide on    no verdict in the first 2 x stall_turns turns: first stall after 24 turns
No GPU, no task; the command runs in a scratch directory.
"""
import json, glob, os, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import run_session

model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "build"), int(sys.argv[3]) if len(sys.argv) > 3 else 8187
tmp = tempfile.mkdtemp(prefix="pw_mock_", dir=os.environ.get("SERVE_TEST_TMP") or None)
call = ' to=run<|message|><atem:function_calls>\n<atem:invoke name="run">\n<atem:parameter name="command">ls</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
json.dump([{"match": "LOOPTASK", "text": call, "end": "<|eot|>"}], open(os.path.join(tmp, "replies.json"), "w"))
env = dict(os.environ, HOUSHO_MOCK_REPLIES=os.path.join(tmp, "replies.json"), HOUSHO_CHAT_DATE="2026-12-24")
srv = subprocess.Popen([os.path.join(W, build, "housho-serve-mock"), "--model", model, "--seqs", "8", "--ctx-per-seq", "65536", "--snapshots", "2", "--port", str(port),
                        "--data", os.path.join(tmp, "data")], env=env, stdout=open(os.path.join(tmp, "server.log"), "w"), stderr=subprocess.STDOUT)
url = "http://127.0.0.1:%d" % port
fail = 0
try:
    for _ in range(200):
        try:
            urllib.request.urlopen(url + "/v1/stats", timeout=1).read()
            break
        except Exception:
            time.sleep(0.2)
    for wide, expect in ((False, 12), (True, 24)):
        work = tempfile.mkdtemp(prefix="w_", dir=tmp)
        before = set(glob.glob(os.path.join(tmp, "data", "**", "*.events.jsonl"), recursive=True))

        def execute(command, timeout_s):
            p = subprocess.run(["bash", "-c", command], cwd=work, capture_output=True, text=True, timeout=30)
            return p.returncode, p.stdout + p.stderr
        res, trace = run_session(url, "LOOPTASK: keep listing the directory.", execute, deadline_s=120, workspace=work, agents=1, memory_tools=False, max_tokens=200,
                                 max_turns=30, context_budget=48000, stall_turns=12, stall_append=True, progress_wide=wide, run_timeout_s=30)
        new = sorted(set(glob.glob(os.path.join(tmp, "data", "**", "*.events.jsonl"), recursive=True)) - before)
        stalls = [json.loads(l) for f in new for l in open(f) if '"event":"stall"' in l]
        first = stalls[0]["turn"] if stalls else None
        ok = first == expect
        fail += not ok
        print("  [%s] progress_wide %s: first stall after turn %s (expected %d); turns %s, stalls %d" % ("PASS" if ok else "FAIL", wide, first, expect, res.get("turns"), len(stalls)))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print("PROGRESS_WIDE_MOCK", "ALL PASS" if not fail else "FAILED (%d)" % fail, "output in", tmp)
sys.exit(1 if fail else 0)
