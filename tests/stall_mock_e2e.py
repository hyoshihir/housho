#!/usr/bin/env python3
"""Answers to a stall on the REAL server and the REAL branch sandboxes, without a GPU.

    tests/stall_mock_e2e.py <housho-serve-mock> <muse model.gguf> [output.json]

housho-serve-mock is housho-serve on the scripted engine (replies from tests/data/stall_mock_replies.json, chosen by
the last matching text of the prompt). A scripted agent repeats a command that changes nothing until the runtime's
stall rule fires (stall_turns turns without a file change or a new test outcome). Nothing here says anything about a
model's ability. What is shown, per arm of docs/test-time-scaling-protocol.md addendum 4:

  SA rebuild    the stall is counted with what the stretch cost; the context is rebuilt
  SB append     the notice is appended, nothing is rebuilt
  SC strategy   the same agent gets the strategy-change instruction; no fork, no sandbox, no rebuild
  SD fork 2     the state is forked AT the stall into two branches with different hypotheses, each in its own sandbox;
                the branch whose own check passes is adopted (its state and its files); nothing of the other reaches
                the environment; selection by evidence, nothing self-reported
  SE fork 4     four branches, four different hypotheses, one adopted
  cost          a fork that cannot be paid for is not made: counted with its reason, answered as SC
  SF rewind     the agent returns to its parked state right after its last progress; the turns since leave its context;
                without such a state the stall is answered as SC
  stopped       a session stopped from outside still delivers its counters (final, not missing)
  tts           the path the GPU slots use: the trial record holds stall costs and the counters' status

Exit status: number of failed checks."""
import asyncio, json, os, subprocess, sys, tempfile, time, urllib.request, uuid

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(W, "benchmarks", "harness"))
from housho_client import _call, run_session, run_session_async
from housho_tts import Tts
from branch_sandbox import Sandboxes

BIN, MODEL = sys.argv[1], sys.argv[2]
PORT = int(os.environ.get("PORT", 8197)); BASE = f"http://127.0.0.1:{PORT}"
IMAGE = os.environ.get("IMAGE", "python:3.12-slim")
results, fails = [], []
def check(ok, what, detail=""):
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    results.append({"check": what, "ok": bool(ok), "detail": str(detail)[:300]})
    if not ok: fails.append(what)

tmp = tempfile.mkdtemp(prefix="stall_e2e_", dir=os.environ.get("SERVE_TEST_TMP") or None)
env = dict(os.environ, HOUSHO_CHAT_DATE="2026-12-24", HOUSHO_MOCK_REPLIES=os.path.join(W, "tests", "data", "stall_mock_replies.json"), HOUSHO_MOCK_STEP_MS="1", HOUSHO_PREFIX_WAIT="1")
srv = subprocess.Popen([BIN, "--model", MODEL, "--seqs", "24", "--ctx-per-seq", "8192", "--snapshots", "12", "--port", str(PORT), "--data", os.path.join(tmp, "data")],
                       stdout=open(os.path.join(tmp, "server.log"), "w"), stderr=subprocess.STDOUT, env=env)
containers = []
CHECK_SH = "if [ \"$(cat /app/out.txt 2>/dev/null)\" = beta ]; then echo CHECK-OK; else echo \"CHECK-BAD: out.txt is not what is wanted\"; exit 1; fi"

class Env:
    def __init__(self):
        self.name = "housho-stall-" + uuid.uuid4().hex[:10]
        subprocess.run(["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none", "--memory", "1g", "--cpus", "1", "--pids-limit", "256", IMAGE, "sh", "-c",
                        "mkdir -p /app && sleep 1800"], check=True, stdout=subprocess.DEVNULL)
        containers.append(self.name)
        subprocess.run(["docker", "exec", "-i", self.name, "sh", "-c", "cat > /app/check.sh"], input=CHECK_SH.encode(), check=True)
        self.sb = Sandboxes(self.name)
        self.ops, self.seen = [], []
    def execute(self, command, timeout_s):
        r = subprocess.run(["docker", "exec", "-w", "/app", self.name, "bash", "-c", command], capture_output=True, timeout=timeout_s + 30)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")
    async def aexecute(self, command, timeout_s): return await asyncio.to_thread(self.execute, command, timeout_s)
    def cat(self, path="/app/out.txt"):
        r = subprocess.run(["docker", "exec", self.name, "cat", path], capture_output=True)
        return r.stdout.decode().strip() if r.returncode == 0 else None
    def op(self, o, box, command, timeout_s):
        self.ops.append((o, box))
        sb = self.sb
        if o == "probe": l = sb.live_state(); return len(l), json.dumps(l)
        if o == "create": sb.create(box); return 0, ""
        if o == "exec": return sb.exec(box, command, "/app", int(timeout_s))
        if o == "diff": self.seen.append(self.cat()); return 0, json.dumps(sb.diff(box))
        if o == "adopt": return 0, json.dumps(sb.adopt(box))
        if o == "drop": return 0, json.dumps(sb.drop(box))
        return -1, "unknown"
    async def aop(self, o, box, command, timeout_s): return await asyncio.to_thread(self.op, o, box, command, timeout_s)
    def n(self, o): return sum(1 for x in self.ops if x[0] == o)
    def close(self): self.sb.close()

OPT = dict(workspace="/app", agents=1, memory_tools=False, max_tokens=700, max_turns=16, context_budget=6000, run_timeout_s=30, stall_turns=3)
FORK = dict(OPT, btf=True, branch_isolation=True, branch_adopt_state=True, btf_task_tokens=20000, btf_share=0.667, btf_rung_tokens=500, btf_eval="evidence", stall_action="fork", progress_log=True)
T_STALL = "SA-MOCK-STALL: make sh /app/check.sh pass by writing the right value into out.txt."
T_REWIND = "SA-MOCK-REWIND: make sh /app/check.sh pass by writing the right value into out.txt."
T_LOOP = "SA-MOCK-LOOP: look."
def run(e, task, **o): return run_session(BASE, task, e.execute, deadline_s=120, sandbox_op=e.op, **o)
def sc(res): return res.get("stall_cost") or {}
def ctx_forks():
    st = _call(BASE, "GET", "/v1/stats"); return (st.get("scheduler") or st).get("forks", st.get("forks"))

try:
    for _ in range(200):
        try: urllib.request.urlopen(BASE + "/v1/models", timeout=2); break
        except Exception:
            if srv.poll() is not None: raise SystemExit("housho-serve-mock did not start: " + open(os.path.join(tmp, "server.log")).read()[-800:])
            time.sleep(0.3)
    stats = _call(BASE, "GET", "/v1/stats")
    check("stall_action" in stats.get("session_features", []), "the server announces the option", stats.get("session_features"))

    # ---- SA: rebuild ----
    e = Env(); res, _ = run(e, T_STALL, **OPT); s = sc(res)
    check(s.get("stalls", 0) >= 1 and s.get("rebuilds_stall", 0) >= 1 and s.get("appends") == 0 and s.get("strategy") == 0 and s.get("forks") == 0 and s.get("rewinds") == 0,
          "SA: a stall is answered by a rebuild of the context and by nothing else", s)
    check(s.get("turns", 0) >= 3 and s.get("generated", 0) > 0 and s.get("prompt", 0) > 0 and s.get("rebuild_stall_evaluated", 0) > 0 and "gpu_s" in s and "rebuild_stall_gpu_s" in s,
          "SA: the stalled stretch (turns, generated and prompt tokens, GPU seconds) and the rebuild (tokens evaluated again, GPU seconds) are charged", s)
    check(e.ops == [], "SA: no sandbox is asked for", e.ops)
    e.close()

    # ---- SB: append ----
    e = Env(); res, _ = run(e, T_STALL, **dict(OPT, stall_append=True)); s = sc(res)
    check(res["status"] == "done" and e.cat() == "beta" and s.get("stalls") == 1 and s.get("appends") == 1 and s.get("rebuilds_stall") == 0 and res.get("compactions", 0) == 0,
          "SB: the notice is appended, nothing is rebuilt, and the scripted agent acts on it", (res["status"], e.cat(), s))
    check(s.get("recovered") == 1 and s.get("not_recovered") == 0 and s.get("open") == 0, "SB: progress after the answered stall is counted as recovered", s)
    e.close()

    # ---- SC: strategy change, same agent ----
    f0 = ctx_forks()
    e = Env(); res, trace = run(e, T_STALL, **dict(OPT, stall_action="strategy")); s = sc(res)
    check(res["status"] == "done" and e.cat() == "beta" and s.get("strategy") == 1 and s.get("stalls") == 1, "SC: the stall is answered by the strategy-change instruction and the agent goes on itself", (res["status"], s))
    check(s.get("forks") == 0 and e.ops == [] and ctx_forks() == f0 and res.get("compactions", 0) == 0 and res.get("btf_forks", 0) == 0,
          "SC: no fork of the state, no sandbox, no rebuild", (s, e.ops, f0, ctx_forks()))
    check(s.get("recovered") == 1, "SC: recovery after the instruction is counted", s)
    e.close()

    # ---- SD: fork into two at the stall ----
    e = Env(); res, trace = run(e, T_STALL, **dict(FORK, stall_branches=2)); s = sc(res)
    log = res.get("btf_branch_log") or []
    hyps = [b.get("hypothesis") for b in log]
    check(res["status"] == "done" and e.cat() == "beta" and s.get("forks") == 1 and s.get("fork_branches") == 2 and res.get("btf_forks") == 1,
          "SD: the stall is answered by ONE fork of the inference state into two branches, and the task is finished after it", (res["status"], e.cat(), s))
    check(len(log) == 2 and len(set(hyps)) == 2 and all(hyps), "SD: the two branches have DIFFERENT hypotheses (never copies of one instruction)", hyps)
    check(sorted(b.get("sandbox") for b in log) == [1, 2] and e.n("create") == 2, "SD: every branch works in a sandbox of its own", e.ops)
    check(e.seen and all(x is None for x in e.seen), "SD: while the branches worked the environment was untouched (out.txt did not exist in it)", e.seen)
    adopted = [b for b in log if str(b.get("outcome", "")).startswith("adopted")]
    check(len(adopted) == 1 and "beta" in adopted[0]["hypothesis"] and s.get("fork_adopted") == 1 and res.get("branch_state_adopted") == 1 and e.n("adopt") == 1,
          "SD: exactly ONE branch is adopted, the one whose own check passed; the agent goes on in that branch's state (no K/V of two histories combined)", (adopted, s))
    check(res.get("compactions", 0) == 0 and s.get("rebuilds_stall") == 0, "SD: nothing is rebuilt: the fork takes the place of the compaction", (res.get("compactions"), s))
    evs = res.get("btf_evals") or []
    check(evs and all(v.get("method") == "evidence" for v in evs) and any(v.get("new_outputs", 0) > 0 for v in evs),
          "SD: branches are judged by evidence (own check, cleared error, tool output not seen before), not by what they say of themselves", evs[:2])
    check(s.get("fork_passed", 0) >= 1 and s.get("recovered") == 1, "SD: branches whose own check passed, and the recovery, are counted as the fork's yield", s)
    check(res.get("btf_generated", 0) > 0 and res.get("btf_plan_tokens", 0) > 0 and res.get("btf_generated") <= res.get("btf_cap", 0),
          "SD: plan and branches are charged to the fork and stay inside its bound", (res.get("btf_generated"), res.get("btf_cap")))
    e.close()

    # ---- SE: fork into four ----
    e = Env(); res, trace = run(e, T_STALL, **dict(FORK, stall_branches=4)); s = sc(res)
    log = res.get("btf_branch_log") or []
    check(res["status"] == "done" and e.cat() == "beta" and s.get("fork_branches") == 4 and len({b.get("hypothesis") for b in log}) == 4 and e.n("create") == 4,
          "SE: four branches, four different hypotheses, four sandboxes", (res["status"], e.cat(), s, e.ops))
    check(sum(1 for b in log if str(b.get("outcome", "")).startswith("adopted")) == 1 and s.get("fork_adopted") == 1, "SE: one branch adopted, three not", [b.get("outcome") for b in log])
    e.close()

    # ---- adaptive branch count: wide at the first stall ----
    e = Env(); res, trace = run(e, T_STALL, **dict(FORK, stall_branches=0)); s = sc(res)
    check(s.get("forks") == 1 and s.get("fork_branches") == 4, "adaptive count: with budget, contexts and K/V to spare the first fork is four branches wide", s)
    e.close()
    e = Env(); res, trace = run(e, T_STALL, **dict(FORK, stall_branches=0, btf_task_tokens=3000)); s = sc(res)
    check(s.get("forks") == 1 and 2 <= s.get("fork_branches", 0) < 4, "adaptive count: a smaller fork budget gives fewer branches", s)
    e.close()

    # ---- cost: a fork that cannot be paid for ----
    e = Env(); res, trace = run(e, T_STALL, **dict(FORK, stall_branches=2, btf_task_tokens=600)); s = sc(res)
    check(s.get("forks") == 0 and s.get("fork_refused") == 1 and s.get("refused_why") == "no_budget" and e.n("create") == 0,
          "cost: without budget for two branches no fork is made; the refusal and its reason are counted", (s, e.ops))
    check(s.get("strategy") == 1 and res["status"] == "done" and e.cat() == "beta", "cost: the stall is then answered by the strategy-change instruction", (s, res["status"]))
    e.close()
    e = Env(); res, trace = run_session(BASE, T_STALL, e.execute, deadline_s=120, sandbox_op=None, **dict(FORK, stall_branches=2)); s = sc(res)
    check(s.get("forks") == 0 and s.get("fork_refused") == 1 and s.get("refused_why") == "no_isolation", "cost: without branch sandboxes no fork is made (file changes never share a work area)", s)
    e.close()

    # ---- SF: return to the state after the last progress ----
    f0 = ctx_forks()
    e = Env(); res, trace = run(e, T_REWIND, **dict(OPT, stall_action="rewind")); s = sc(res)
    check(res["status"] == "done" and e.cat() == "beta" and s.get("rewinds") == 1 and s.get("stalls") == 1,
          "SF: the stall is answered by a return to the parked state after the last progress, and the agent takes another way from there", (res["status"], e.cat(), s))
    check(s.get("rewind_dropped", 0) > 0 and res.get("compactions", 0) == 0 and s.get("rebuilds_stall") == 0 and ctx_forks() > f0,
          "SF: the turns since leave the context (tokens left behind > 0); the state comes from a parked fork, nothing is rebuilt", (s, f0, ctx_forks()))
    check(e.cat("/app/r.txt") == "one" and e.ops == [], "SF: the files are untouched by the return (no file was written in the turns left behind); no sandbox is needed", (e.cat("/app/r.txt"), e.ops))
    e.close()
    e = Env(); res, trace = run(e, T_STALL, **dict(OPT, stall_action="rewind")); s = sc(res)
    check(s.get("rewinds") == 0 and s.get("rewind_no_snapshot") == 1 and s.get("strategy") == 1 and res["status"] == "done",
          "SF: a stall before any progress has no state to return to: counted, answered by the strategy-change instruction", s)
    e.close()

    # ---- a fork that gave nothing is not repeated ----
    e = Env()
    subprocess.run(["docker", "exec", "-i", e.name, "sh", "-c", "cat > /app/check.sh"], input=CHECK_SH.replace("= beta", "= omega").encode(), check=True)   # no branch can pass
    res, trace = run(e, T_STALL, **dict(FORK, stall_branches=2, max_turns=24)); s = sc(res)
    log = res.get("btf_branch_log") or []
    check(s.get("forks") == 1 and s.get("fork_adopted") == 0 and s.get("fork_passed") == 0 and len(log) == 2 and not any(str(b.get("outcome", "")).startswith("adopted") for b in log) and e.n("adopt") == 0,
          "fruitless fork: no branch's check passed, none is adopted, the environment is untouched", (s, [b.get("outcome") for b in log]))
    check(s.get("stalls", 0) >= 2 and s.get("fork_refused") == 1 and s.get("refused_why") == "last_fork_gave_nothing" and e.n("create") == 2 and res.get("btf_forks") == 1,
          "fruitless fork: at the next stall a second fork is NOT made (counted with its reason, no sandbox asked for)", (s, e.n("create")))
    check(s.get("strategy") == 1 and s.get("not_recovered", 0) >= 1, "fruitless fork: that stall is answered by the strategy-change instruction; the stall after the fork counts as not recovered", s)
    e.close()

    # ---- SF with a rebuild between the progress and the stall ----
    f0 = ctx_forks()
    e = Env(); res, trace = run(e, "SA-MOCK-REBUILD: look.", **dict(OPT, stall_action="rewind", stall_turns=6, context_budget=5000, max_turns=20)); s = sc(res)
    print("   rebuild case:", res["status"], res.get("compactions"), s, flush=True)
    check(res.get("compactions", 0) >= 1 and s.get("stalls", 0) >= 1 and s.get("rewinds") == 0 and s.get("rewind_no_snapshot", 0) >= 1,
          "SF after a rebuild: the parked state belonged to the context that was replaced; it is released and never returned to (counted: no state to return to)", (res.get("compactions"), s))
    check(s.get("strategy", 0) >= 1 and s.get("rewind_dropped") == 0, "SF after a rebuild: the stall is answered by the strategy-change instruction, nothing is taken out of the context", s)
    live = (_call(BASE, "GET", "/v1/stats").get("scheduler") or _call(BASE, "GET", "/v1/stats")).get("live_contexts")
    check(live in (0, None) or live == 0, "SF after a rebuild: no parked context is left behind when the session has ended", live)
    e.close()

    # ---- a session stopped from outside delivers its counters ----
    async def stopped():
        e = Env()
        res, _ = await run_session_async(BASE, T_LOOP, e.aexecute, deadline_s=4, **dict(OPT, max_turns=100000, stall_turns=0))
        return e, res
    e, res = asyncio.run(stopped()); s = sc(res)
    check(res.get("status") == "timeout" and res.get("counters") == "final" and res.get("status_at_end") == "cancelled",
          "stopped: a session stopped at its deadline is told to stop and its own final result is taken", {k: res.get(k) for k in ("status", "counters", "status_at_end", "stop_grace_s")})
    check(res.get("turns", 0) > 3 and res.get("generated_tokens", 0) > 0 and res.get("tool_calls", 0) > 3 and "stalls" in s,
          "stopped: its counters are the real ones (turns, generated tokens, tool calls), not zeros", (res.get("turns"), res.get("generated_tokens"), res.get("tool_calls"), s))
    e.close()

    # ---- the path the GPU slots use ----
    async def tts_run(task, cfg, opts):
        e = Env()
        t = Tts(BASE, task, e.aexecute, "/app", opts, cfg, sandbox_op=e.aop)
        result, trace, rec = await t.run()
        return e, result, rec
    e, result, rec = asyncio.run(tts_run(T_STALL, {"arm": "A", "wall_s": 120, "seed": 5}, dict(FORK, stall_branches=2, af_net_shared=True)))
    s0 = rec["sessions"][0]; fk = s0.get("fork") or {}
    check(result["status"] == "done" and len(rec["sessions"]) == 1 and s0.get("counters") == "final" and (s0.get("stall_cost") or {}).get("forks") == 1,
          "tts: arm A with the option is ONE session; its record holds the stall costs and says the counters are final", (result["status"], s0.get("counters"), s0.get("stall_cost")))
    rb = (fk.get("roles") or {}).get("branch") or {}
    check(rb.get("agents") == 2 and fk.get("wasted_generated") is not None and sum(1 for b in fk.get("branches") or [] if b["adopted"]) == 1 and rec["totals"]["generated_tokens"] == s0["generated_tokens"],
          "tts: branches are in the record by role with their tokens; the trial's total includes them", (rb, fk.get("wasted_generated")))
    e.close()
    e, result, rec = asyncio.run(tts_run(T_LOOP, {"arm": "A", "wall_s": 5, "seed": 5}, dict(OPT, max_turns=100000, stall_turns=0)))
    s0 = rec["sessions"][0]
    check(s0.get("stopped_by") == "wall" and s0.get("counters") == "final" and s0.get("stall_cost") is not None and s0.get("turns", 0) > 3 and (s0.get("stop_grace_s") is not None or s0.get("status") == "budget"),
          "tts: a trial stopped by the wall budget (by the server's own limit or by the harness) still records its counters (final)", {k: s0.get(k) for k in ("status", "stopped_by", "counters", "stop_grace_s", "stall_cost")})
    e.close()
finally:
    srv.terminate()
    for c in containers: subprocess.run(["docker", "rm", "-f", c], capture_output=True)
print(f"\n{len(results) - len(fails)} of {len(results)} checks passed (server log and data: {tmp})")
if len(sys.argv) > 3: json.dump({"checks": results, "passed": len(results) - len(fails), "failed": len(fails)}, open(sys.argv[3], "w"), indent=1)
sys.exit(len(fails))
