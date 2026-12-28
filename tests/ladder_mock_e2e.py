#!/usr/bin/env python3
"""The intervention ladder and the progress-detector interface on the REAL server and REAL branch sandboxes, no GPU.

    tests/ladder_mock_e2e.py <housho-serve-mock> <muse model.gguf> [output.json]

The detector is the information-gain module of the integration branch (include/housho/progress.h, option
progress_info), with window = stall_turns = 3 here and the module's default threshold (session options progress_window,
progress_points, progress_diminish set them; no setting is registered for the K arms yet). Nothing here says anything
about a model's ability or about the detector's quality (that is the integration branch's rated evaluation). What is shown (arms K1..K6 of the protocol, addendum 5):

  K2          the detector's stall verdict, answered as before (rebuild); the threshold is a session parameter
  K4          detector + stall_append
  level 1     the first unresolved stall verdict: the notice is appended; progress returns the ladder to level 0
  level 2     the next one: what was tried and what came back, from the detector's record; no generation is made for it
  level 3     only with ladder_fork: a fork of the state, different hypotheses, isolated; adoption returns to level 0
  refusal     a fork that cannot be made goes on to level 4 at the same verdict (counted)
  level 4     return to the parked state after the last progress; without one a rebuild; then a rebuild; then the end
  K5          the ladder without level 3 never forks and never asks for a sandbox
  tool        calls that do not answer give a tool-stoppage verdict: no notice, no strategy request, no fork, no level
  accounting  every intervention is counted by level in the session's result

Exit status: number of failed checks."""
import json, os, subprocess, sys, tempfile, time, urllib.error, urllib.request, uuid

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import _call, run_session
from branch_sandbox import Sandboxes

BIN, MODEL = sys.argv[1], sys.argv[2]
PORT = int(os.environ.get("PORT", 8196)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
results, fails = [], []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})
    if not ok: fails.append(what)

tmp = tempfile.mkdtemp(prefix="ladder_e2e_", dir=os.environ.get("SERVE_TEST_TMP") or None)
containers = []
CHECK_SH = "if [ \"$(cat /app/out.txt 2>/dev/null)\" = beta ]; then echo CHECK-OK; else echo \"CHECK-BAD: out.txt is not what is wanted\"; exit 1; fi"

def server(replies, tag):
    env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=os.path.join(W, "tests", "data", replies), HOUSHO_MOCK_STEP_MS="1", HOUSHO_PREFIX_WAIT="1")
    srv = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "24", "--ctx-per-seq", "8192", "--snapshots", "12", "--port", str(PORT), "--data", os.path.join(tmp, "data_" + tag)],
                           stdout=open(os.path.join(tmp, f"server_{tag}.log"), "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(200):
        try: urllib.request.urlopen(BASE + "/v1/models", timeout=2); return srv
        except Exception:
            if srv.poll() is not None: raise SystemExit("housho-serve-mock did not start: " + open(os.path.join(tmp, f"server_{tag}.log")).read()[-800:])
            time.sleep(0.3)
    raise SystemExit("server not ready")

class Env:
    def __init__(self):
        self.name = "housho-ladder-" + uuid.uuid4().hex[:10]
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--memory", "1g", "--cpus", "1", "--pids-limit", "256", IMAGE, "sh", "-c",
                        "mkdir -p /app && sleep 1800"], check=True, stdout=subprocess.DEVNULL)
        containers.append(self.name)
        subprocess.run(["docker", "exec", "-i", self.name, "sh", "-c", "cat > /app/check.sh"], input=CHECK_SH.encode(), check=True)
        self.sb = Sandboxes(self.name)
        self.ops = []
    def execute(self, command, timeout_s):
        if "HANG" in command: time.sleep(timeout_s); return 137, "HANG-KILLED"        # a tool that does not answer: killed at its time limit
        r = subprocess.run(["docker", "exec", "-w", "/app", self.name, "bash", "-c", command], capture_output=True, timeout=timeout_s + 30)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    def cat(self, path="/app/out.txt"):
        r = subprocess.run(["docker", "exec", self.name, "cat", path], capture_output=True)
        return r.stdout.decode().strip() if r.returncode == 0 else None
    def op(self, o, box, command, timeout_s):
        self.ops.append((o, box))
        sb = self.sb
        if o == "probe": l = sb.live_state(); return len(l), json.dumps(l)
        if o == "create": sb.create(box); return 0, ""
        if o == "exec": return sb.exec(box, command, "/app", int(timeout_s))
        if o == "diff": return 0, json.dumps(sb.diff(box))
        if o == "adopt": return 0, json.dumps(sb.adopt(box))
        if o == "drop": return 0, json.dumps(sb.drop(box))
        return -1, "unknown"
    def n(self, o): return sum(1 for x in self.ops if x[0] == o)
    def close(self): self.sb.close()

OPT = dict(workspace="/app", agents=1, memory_tools=False, max_tokens=700, max_turns=16, context_budget=6000, run_timeout_s=30, stall_turns=3)
DET = dict(OPT, progress_info=True)
LADDER = dict(DET, stall_action="ladder", max_turns=40)
FORK = dict(btf=True, branch_isolation=True, branch_adopt_state=True, btf_task_tokens=20000, btf_share=0.667, btf_rung_tokens=500, btf_eval="evidence", stall_branches=2, ladder_fork=True)
def run(e, task, relay=True, **o): return run_session(BASE, task, e.execute, deadline_s=180, sandbox_op=e.op if relay else None, **o)
def sc(res): return res.get("stall_cost") or {}
def ld(res): return res.get("ladder") or {}
T_STALL = "SA-MOCK-STALL: make sh /app/check.sh pass by writing the right value into out.txt."

srv = None
try:
    # ================= server 1: a scripted agent that acts on the first notice =================
    srv = server("stall_mock_replies.json", "a")
    feats = _call(BASE, "GET", "/v1/stats").get("session_features", [])
    check("ladder" in feats and "progress_info" in feats, "the server announces the ladder and the detector option", feats)
    e = Env(); r1, _ = run(e, T_STALL, **OPT); e.close()
    e = Env(); r2, _ = run(e, T_STALL, **DET); e.close()
    check(sc(r2).get("stalls", 0) >= 1 and sc(r2).get("rebuilds_stall") == sc(r2).get("stalls") and sc(r2).get("appends") == 0 and sc(r2).get("strategy") == 0,
          "K2: the detector's stall verdict is answered as before, by a rebuild", sc(r2))
    check(ld(r2).get("reasoning_stall") == sc(r2).get("stalls") and ld(r1).get("reasoning_stall") == 0 and ld(r1).get("progress") == 0 and ld(r2).get("l1") == 0,
          "K2: the stalls are the detector's verdicts (counted), no ladder level is used; without the option no verdict is counted", (ld(r1), ld(r2)))
    e = Env(); r3, _ = run(e, T_STALL, **dict(DET, progress_points=0.5)); e.close()
    check(ld(r2).get("progress") == 0 and ld(r3).get("progress", 0) >= 1,
          "parameters: the detector's threshold is a session option (the first window, one new output, is a stall at the default and progress at 0.5); the window is progress_window, else stall_turns", (ld(r2), ld(r3)))

    e = Env(); res, _ = run(e, T_STALL, **dict(DET, stall_append=True)); s = sc(res)
    check(res["status"] == "done" and s.get("appends") == 1 and s.get("rebuilds_stall") == 0 and res.get("compactions", 0) == 0 and ld(res).get("reasoning_stall") == 1 and s.get("recovered") == 1,
          "K4: detector + stall_append: the notice is appended, nothing is rebuilt; the gain the detector then sees counts as recovery", (s, ld(res)))
    e.close()

    e = Env(); res, _ = run(e, T_STALL, **LADDER); s, l = sc(res), ld(res)
    check(res["status"] == "done" and e.cat() == "beta" and l.get("l1") == 1 and s.get("appends") == 1 and l.get("l2") == 0 and l.get("level_max") == 1,
          "level 1: the first unresolved stall verdict is answered by the appended notice only", (res["status"], l, s))
    check(l.get("back_to_0") == 1 and s.get("recovered") == 1 and e.ops == [], "level 1: progress returns the ladder to level 0 (normal execution); no sandbox was asked for", (l, s, e.ops))
    e.close()

    e = Env(); res, _ = run(e, "LD-MOCK-HANG: run it.", **dict(LADDER, **FORK, max_turns=10, run_timeout_s=2)); s, l = sc(res), ld(res)
    check(l.get("tool_stoppage", 0) >= 2 and l.get("reasoning_stall") == 0, "tool: calls that do not answer give tool-stoppage verdicts, not reasoning stalls", l)
    check(s.get("stalls") == 0 and s.get("appends") == 0 and s.get("strategy") == 0 and s.get("forks") == 0 and l.get("l1") == 0 and l.get("level_max") == 0 and e.ops == [] and res.get("compactions", 0) == 0,
          "tool: a stoppage is never answered by a notice, a strategy request, a fork or a rebuild, and the ladder does not move", (s, l, e.ops))
    e.close()
    srv.terminate(); srv.wait()

    # ================= server 2: a scripted agent that keeps looking whatever it is told =================
    srv = server("ladder_mock_replies.json", "b")
    e = Env(); res, _ = run(e, "LD-MOCK-LOOP: look.", **LADDER); s, l = sc(res), ld(res)
    check(l.get("l1") == 1 and l.get("l2") == 1 and l.get("l3") == 0 and l.get("level_max") == 4, "K5: one level per unresolved verdict: 1, then 2, then 4 (level 3 does not exist without ladder_fork)", l)
    check(l.get("l2_chars", 0) > 480 and s.get("strategy") == 1 and res.get("btf_plan_tokens", 0) == 0 and res.get("btf_generated", 0) == 0,
          "level 2: the message holds the detector's record of what was tried and what came back; no generation was made to write it", (l.get("l2_chars"), s))
    check(l.get("l4_return") == 0 and l.get("l4_rebuild") == 2 and l.get("l4_end") == 1 and res["status"].startswith("stalled"),
          "level 4: no state to return to -> a rebuild; unresolved again -> a rebuild; unresolved again -> the session ends", (l, res["status"]))
    check(s.get("forks") == 0 and e.ops == [] and res.get("btf_forks", 0) == 0, "K5: never a fork, never a sandbox", (s, e.ops))
    check(l.get("reasoning_stall") == 5 and s.get("stalls") == 5 and l.get("l1") + l.get("l2") + l.get("l4_rebuild") + l.get("l4_end") == 5 and s.get("not_recovered") == 4,
          "accounting: every verdict has exactly one counted intervention; unresolved stalls are counted as not recovered", (l, s))
    e.close()

    e = Env(); res, _ = run(e, "LD-MOCK-LOOP: look.", **dict(LADDER, ladder_end=False, max_turns=24)); l = ld(res)
    check(l.get("l4_end") == 0 and l.get("l4_rebuild", 0) >= 3 and res["status"] == "max_turns", "level 4: with ladder_end off the session is never ended by the ladder (rebuilds go on)", (l, res["status"]))
    e.close()

    e = Env(); res, _ = run(e, "LD-MOCK-PARK: look.", **LADDER); s, l = sc(res), ld(res)
    check(res["status"] == "done" and e.cat() == "beta" and l.get("l1") == 1 and l.get("l2") == 1 and l.get("l4_return") == 1 and l.get("l4_rebuild") == 0 and s.get("rewinds") == 1,
          "level 4: with a parked state after earlier progress the agent returns to it (no rebuild) and finishes", (res["status"], l, s))
    check(l.get("back_to_0") == 1 and s.get("rewind_dropped", 0) > 0 and res.get("compactions", 0) == 0, "level 4: progress after the return puts the ladder back to level 0", (l, s))
    e.close()

    e = Env(); res, _ = run(e, "LD-MOCK-LOOP: make sh /app/check.sh pass by writing the right value into out.txt.", **dict(LADDER, **FORK)); s, l = sc(res), ld(res)
    log = res.get("btf_branch_log") or []
    check(l.get("l1") == 1 and l.get("l2") == 1 and l.get("l3") == 1 and s.get("forks") == 1 and res.get("btf_forks") == 1,
          "K6: level 3 comes only after levels 1 and 2 did not resolve the stall, and is ONE fork", (l, s))
    check(len(log) == 2 and len({b.get("hypothesis") for b in log}) == 2 and e.n("create") == 2 and sum(1 for b in log if str(b.get("outcome", "")).startswith("adopted")) == 1,
          "level 3: two branches, different hypotheses, a sandbox each; exactly one adopted (its state continues)", ([b.get("outcome") for b in log], e.ops))
    check(res["status"] == "done" and e.cat() == "beta" and l.get("back_to_0") == 1 and l.get("l4_return", 0) + l.get("l4_rebuild", 0) == 0,
          "level 3: the adopted branch counts as progress: the ladder is back at level 0 and level 4 is not reached", (res["status"], l))
    check(res.get("btf_generated", 0) > 0 and (res.get("btf_evals") or [{}])[0].get("method") == "evidence", "level 3: the fork's tokens are charged to the session; branches are judged by evidence", res.get("btf_generated"))
    e.close()

    e = Env(); res, _ = run(e, "LD-MOCK-LOOP: look.", relay=False, **dict(LADDER, **FORK)); s, l = sc(res), ld(res)
    check(l.get("l3") == 1 and l.get("l3_refused") == 1 and s.get("forks") == 0 and s.get("fork_refused") == 1 and s.get("refused_why") == "no_isolation",
          "refusal: a fork that cannot be made (no sandboxes) is counted with its reason", (l, s))
    check(l.get("l4_rebuild", 0) >= 1 and s.get("strategy") == 1 and l.get("l1") + l.get("l2") + l.get("l3") + l.get("l4_rebuild") + l.get("l4_end") == l.get("reasoning_stall") + l.get("l3_refused"),
          "refusal: the same verdict is answered at level 4 at once (the stall is not left unanswered, and no second strategy request is made)", (l, s))
    e.close()

    # ---- which turns get a verdict (and count for the present rule): only turns whose tool calls were executed ----
    import glob
    def counted(_):                                               # the present rule's turns, from the newest session's event log (numbers only)
        ev = [json.loads(x) for x in open(max(glob.glob(os.path.join(tmp, "data_b", "ledger", "*.events.jsonl")), key=os.path.getmtime))]
        return sum(e.get("turns_since_progress", 0) for e in ev if e["event"] in ("progress", "stall", "end")), sum(1 for e in ev if e["event"] == "gain")
    out = {}
    for tag, o in (("rule", dict(OPT, stall_turns=12, context_budget=6000)), ("detector", dict(DET, stall_turns=12))):
        e = Env(); res, sid = run(e, "LD-MOCK-CUT: go.", **dict(o, max_tokens=300)); e.close()
        l = ld(res); out[tag] = (res["status"], res.get("turns"), res.get("cutoffs"), counted(sid), l.get("progress", 0) + l.get("reasoning_stall", 0) + l.get("undecided", 0) + l.get("tool_stoppage", 0))
    check(out["rule"][:3] == ("done", 4, 1) and out["detector"][:3] == ("done", 4, 1),
          "verdict gap: the script gives 4 turns: a tool call, a generation cut at the output limit (no tool call, mid-session), a tool call, the final answer", out)
    check(out["rule"][3][0] == 2 and out["detector"][4] == 2 and out["detector"][3][1] == 2,
          "verdict gap: the cut mid-session turn and the final answer are counted by NEITHER the present rule (2 of 4 turns) NOR the detector (2 verdicts of 4 turns): turns - cutoffs - 1, the same in both", out)
finally:
    if srv: srv.terminate()
    for c in containers: subprocess.run(["docker", "rm", "-f", c], capture_output=True)
print(f"\n{len(results) - len(fails)} of {len(results)} checks passed (server logs and data: {tmp})")
if len(sys.argv) > 3: json.dump({"checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[3], "w"), indent=1)
sys.exit(len(fails))
