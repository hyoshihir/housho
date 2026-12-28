#!/usr/bin/env python3
"""CPU check of the agent option progress_info (stall verdict from the information-gain detector), on housho-serve-mock.

usage: progress_info_mock.py <muse model.gguf> [build dir] [port]

Two scripted sessions, each with the option off and on (stall_turns 12, stall answered by an appended notice):
  LOOP     the same `run` command every turn, the same output: a stall after 12 turns under both rules - the new
           rule does not exempt the start of a session
  EXPLORE  a different command with new output every turn and no file written: a stall after 12 turns under the
           present rule (no file change, no test outcome), none under the information-gain rule
No GPU, no task; the commands run in a scratch directory.
"""
import json, glob, os, subprocess, sys, tempfile, time, urllib.request

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import run_session

model, build, port = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "build"), int(sys.argv[3]) if len(sys.argv) > 3 else 8187
tmp = tempfile.mkdtemp(prefix="pw_mock_", dir=os.environ.get("SERVE_TEST_TMP") or None)
def call(cmd):
    return (' to=run<|message|><atem:function_calls>\n<atem:invoke name="run">\n<atem:parameter name="command">' + cmd +
            '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')


rules = [{"match": "LOOPTASK", "text": call("ls"), "end": "<|eot|>"}, {"match": "EXPLORETASK", "text": call("echo step_1_"), "end": "<|eot|>"}]
# HANGTASK: every call runs into the runtime's time limit. ENVTASK: the same command with the same output every turn,
# but it changes the working directory behind the detector's back (no word in the command says so).
rules += [{"match": "HANGTASK", "text": call("sleep 30").replace('</atem:parameter>', '</atem:parameter>\n<atem:parameter name="timeout">1</atem:parameter>'), "end": "<|eot|>"},
          {"match": "ENVTASK", "text": call("bash tick.sh"), "end": "<|eot|>"}]
for i in range(1, 40):                                   # the output of step i asks for step i + 1
    rules.append({"match": "step_%d_" % i, "text": call(("echo step_%d_" if i % 2 else "printf 'step_%d_\\n'") % (i + 1)), "end": "<|eot|>"})
json.dump(rules, open(os.path.join(tmp, "replies.json"), "w"))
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
    for task, wide, expect in (("LOOPTASK: keep listing the directory.", False, 12), ("LOOPTASK: keep listing the directory.", True, 12),
                               ("EXPLORETASK: look around.", False, 12), ("EXPLORETASK: look around.", True, None),
                               ("HANGTASK: wait for it.", True, None), ("ENVTASK: tick.", True, 12)):
        work = tempfile.mkdtemp(prefix="w_", dir=tmp)
        before = set(glob.glob(os.path.join(tmp, "data", "**", "*.events.jsonl"), recursive=True))

        open(os.path.join(work, "tick.sh"), "w").write('date +%s%N > "f_$(date +%s%N)"; echo same\n')

        def execute(command, timeout_s):
            try:
                p = subprocess.run(["bash", "-c", command], cwd=work, capture_output=True, text=True, timeout=min(30, timeout_s))
            except subprocess.TimeoutExpired:
                return 124, ""                           # what `timeout` reports for a command it had to end
            return p.returncode, p.stdout + p.stderr
        res, trace = run_session(url, task, execute, deadline_s=120, workspace=work, agents=1, memory_tools=False, max_tokens=200,
                                 max_turns=30, context_budget=48000, stall_turns=12, stall_append=True, progress_info=wide, progress_log=True, run_timeout_s=30)
        new = sorted(set(glob.glob(os.path.join(tmp, "data", "**", "*.events.jsonl"), recursive=True)) - before)
        ev = [json.loads(l) for f in new for l in open(f) if l.strip()]
        stalls = [e for e in ev if e["event"] == "stall"]
        gains = [e for e in ev if e["event"] == "gain"]
        first = stalls[0]["turn"] if stalls else None
        stops = [e for e in ev if e["event"] == "tool_stoppage"]
        tot = lambda k: sum(g["gain"].get(k, 0) for g in gains)
        ok = first == expect and len(gains) >= (10 if task.startswith("HANG") else 20)
        if task.startswith("HANG"):                      # tool stoppage is reported as such, never as a stall
            ok = ok and len(stops) >= 1 and stops[0]["turn"] == 12 and tot("tool_timeouts") == len(gains) and not stalls
        if task.startswith("ENV"):                       # every repetition found another directory state: legitimate re-runs
            ok = ok and tot("legit_reruns") == len(gains) - 1 and tot("repeats_same_state") == 0
        if task.startswith("LOOP"):                      # nothing changed between the repetitions
            ok = ok and tot("legit_reruns") == 0 and tot("repeats_same_state") == len(gains) - 1
        print("      stoppage events %d, time-outs %d, legitimate re-runs %d, repeats on the same state %d" % (len(stops), tot("tool_timeouts"), tot("legit_reruns"), tot("repeats_same_state")))
        fail += not ok
        print("  [%s] %s progress_info %s: first stall after turn %s (expected %s); turns %s, stalls %d, gain events %d, window points at turn 12: %s" % (
            "PASS" if ok else "FAIL", task.split(":")[0], wide, first, expect, res.get("turns"), len(stalls), len(gains),
            next((g["window"]["points"] for g in gains if g["turn"] == 12), None)))
finally:
    srv.terminate()
    srv.wait(timeout=10)
print("PROGRESS_INFO_MOCK", "ALL PASS" if not fail else "FAILED (%d)" % fail, "output in", tmp)
sys.exit(1 if fail else 0)
