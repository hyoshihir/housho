#!/usr/bin/env python3
"""Agent-shaped load for a chat server: what its context cache saves.

W1 "many agents": 8 agents, each with its own long document (~5-6k tokens), 4 turns each, at most 4 requests in
flight (4 slots: the 8 sessions do not fit on the GPU together). W2 "fork": one parent reads a ~12k-token
document, then 4 branches start from it at once with different follow-ups, then 2 more turns each. W3: W1 with
turns granted in arrival order, so the 8 sessions interleave on the 4 slots. W4: W3 with 16 agents (more
context than the GPU holds).

Clients: "chat" sends plain OpenAI messages (the server sees only the text); "session" adds HOUSHO's
session_id / fork_from (housho-serve, housho-gate). Greedy, reasoning low, 160 generated tokens per reply.

Usage: agent_cache_bench.py <base url> <chat|session> <out.json> [w1,w2,w3]
"""
import json, sys, threading, time, urllib.request
from pathlib import Path

URL, MODE, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
WHICH = (sys.argv[4] if len(sys.argv) > 4 else "w1,w2").split(",")
DOCS = Path(__file__).resolve().parents[2] / "docs"
MAXTOK = 160
W1_DOCS = ["tool-output-virtualization.md", "seat-count-and-work-conserving.md", "compaction-without-rebuild.md",
           "engine-speed-plan.md", "vcm-memory-pressure-p0.md", "think-budget-protocol.md", "muse-scheduler.md",
           "tool-wait-analysis.md"]
W1_TURNS = ["Summarize the main claim of this document in three sentences.",
            "Which measurement in it is the weakest evidence, and why?",
            "Propose one experiment that would test that claim, in five steps.",
            "Write a two-line commit message for a change that implements the main proposal."]
W2_DOC = "engine-optimizations.md"
W2_BRANCHES = ["List the three optimizations with the largest measured effect.",
               "Which optimization was rejected, and for what reason?",
               "Explain the CUDA graph part to a new engineer in one paragraph.",
               "What would you try next to make decode faster? Give three ideas."]
W2_MORE = ["Give the single most important number from your previous answer.", "Now say it in Japanese, one sentence."]


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.loads(r.read())
    j["_wall"] = time.time() - t
    return j


def ask(msgs, sid=None, fork_from=None):
    body = {"model": "muse", "messages": msgs, "max_tokens": MAXTOK, "temperature": 0, "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    if MODE == "session" and sid:
        body["session_id"] = sid
        if fork_from:
            body["fork_from"] = fork_from
    j = post(body)
    m = j["choices"][0]["message"]
    t = j.get("timings", {})
    h = j.get("housho", {}) or j.get("gate", {})
    u = j.get("usage", {})
    rec = {"wall": round(j["_wall"], 3), "evaluated": t.get("prompt_n", h.get("evaluated_prompt_tokens")),
           "cached": t.get("cache_n", h.get("reused_context_tokens")), "prompt_ms": t.get("prompt_ms"),
           "gen": t.get("predicted_n", u.get("completion_tokens")), "gen_ms": t.get("predicted_ms"),
           "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
           "prompt_tokens": u.get("prompt_tokens"), "text": (m.get("content") or "")[:400]}
    if h:
        rec["gate"] = {k: v for k, v in h.items() if k != "text"}
    return m.get("content") or "", rec


def doc(name, limit):
    return (DOCS / name).read_text()[:limit]


def w1():
    gate = threading.Semaphore(4)
    recs, lock = [], threading.Lock()

    def agent(i, name):
        msgs = [{"role": "system", "content": "You are a careful reviewer. Answer briefly."},
                {"role": "user", "content": "Document:\n\n" + doc(name, 22000) + "\n\n" + W1_TURNS[0]}]
        for k in range(4):
            if k:
                msgs.append({"role": "user", "content": W1_TURNS[k]})
            with gate:
                text, r = ask(msgs, sid=f"w1-a{i}")
            msgs.append({"role": "assistant", "content": text})
            r.update(agent=i, turn=k, t_end=round(time.time() - t0, 3))
            with lock:
                recs.append(r)

    t0 = time.time()
    th = [threading.Thread(target=agent, args=(i, n)) for i, n in enumerate(W1_DOCS)]
    for t in th: t.start()
    for t in th: t.join()
    return {"total_s": round(time.time() - t0, 2), "requests": recs}


class Fifo:
    """At most n holders, granted in arrival order (threading.Semaphore is not fair)."""
    def __init__(self, n):
        self.n, self.q, self.cv = n, [], threading.Condition()
    def __enter__(self):
        me = object()
        with self.cv:
            self.q.append(me)
            self.cv.wait_for(lambda: self.n > 0 and self.q[0] is me)
            self.q.pop(0); self.n -= 1
            self.cv.notify_all()
    def __exit__(self, *a):
        with self.cv:
            self.n += 1; self.cv.notify_all()


W4_DOCS = W1_DOCS + ["native-memory-and-agents.md", "legacy-qwen-backend.md", "vcm-v2-design.md",
                     "token-ledger.md", "muse-glimmer-status.md", "scaling-next-steps.md",
                     "sweep-pilot-comparison.md", "docker-network-scaling.md"]


def w4():
    """W3 with 16 agents: their contexts (~100k tokens) are more than the GPU holds, so sessions leave the GPU."""
    return w3(W4_DOCS, "w4")


def w3(docs=W1_DOCS, tag="w3"):
    """W1's agents, but turns are granted in arrival order, so all 8 sessions are live at once and take turns on 4
    places: a session usually comes back to find its place given away (sessions > slots)."""
    gate = Fifo(4)
    recs, lock = [], threading.Lock()

    def agent(i, name):
        msgs = [{"role": "system", "content": "You are a careful reviewer. Answer briefly."},
                {"role": "user", "content": "Document:\n\n" + doc(name, 22000) + "\n\n" + W1_TURNS[0]}]
        time.sleep(0.05 * i)
        for k in range(4):
            if k:
                msgs.append({"role": "user", "content": W1_TURNS[k]})
            with gate:
                text, r = ask(msgs, sid=f"{tag}-a{i}")
            msgs.append({"role": "assistant", "content": text})
            r.update(agent=i, turn=k, t_end=round(time.time() - t0, 3))
            with lock:
                recs.append(r)

    t0 = time.time()
    th = [threading.Thread(target=agent, args=(i, n)) for i, n in enumerate(docs)]
    for t in th: t.start()
    for t in th: t.join()
    return {"total_s": round(time.time() - t0, 2), "requests": recs}


def w2():
    recs, lock = [], threading.Lock()
    t0 = time.time()
    base = [{"role": "system", "content": "You are a careful reviewer. Answer briefly."},
            {"role": "user", "content": "Document:\n\n" + doc(W2_DOC, 46000) + "\n\nWhat is this document about? One sentence."}]
    text, r = ask(base, sid="w2-parent")
    r.update(branch=-1, turn=0, t_end=round(time.time() - t0, 3))
    recs.append(r)
    base.append({"role": "assistant", "content": text})

    def branch(b):
        msgs = base + [{"role": "user", "content": W2_BRANCHES[b]}]
        for k in range(3):
            if k:
                msgs.append({"role": "user", "content": W2_MORE[k - 1]})
            t, r = ask(msgs, sid=f"w2-b{b}", fork_from="w2-parent" if k == 0 else None)
            msgs.append({"role": "assistant", "content": t})
            r.update(branch=b, turn=k, t_end=round(time.time() - t0, 3))
            with lock:
                recs.append(r)

    th = [threading.Thread(target=branch, args=(b,)) for b in range(4)]
    for t in th: t.start()
    for t in th: t.join()
    return {"total_s": round(time.time() - t0, 2), "requests": recs}


def summary(res):
    rq = res["requests"]
    ev = [r["evaluated"] for r in rq if r["evaluated"] is not None]
    walls = sorted(r["wall"] for r in rq)
    return {"total_s": res["total_s"], "requests": len(rq), "evaluated_prompt_tokens": sum(ev),
            "wall_mean_s": round(sum(walls) / len(walls), 2), "wall_p90_s": walls[int(0.9 * (len(walls) - 1))]}


out = {"url": URL, "mode": MODE}
for w in WHICH:
    res = {"w1": w1, "w2": w2, "w3": w3, "w4": w4}[w]()
    res["summary"] = summary(res)
    out[w] = res
    print(w, json.dumps(res["summary"]), flush=True)
Path(OUT).write_text(json.dumps(out, ensure_ascii=False, indent=1))
