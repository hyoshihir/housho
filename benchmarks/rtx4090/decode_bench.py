#!/usr/bin/env python3
"""Generation speed on four mixed tasks (code, Japanese, English prose, JSON): one at a time, then all four at once.
Draft acceptance depends on the text, so the tasks are varied. Greedy, reasoning low, up to 400 tokens.
Usage: decode_bench.py <base url> [label]"""
import json, sys, time, urllib.request, concurrent.futures as cf
URL = sys.argv[1].rstrip("/") + "/v1/chat/completions"
LABEL = sys.argv[2] if len(sys.argv) > 2 else ""
TASKS = ["Write a Python function that parses an ISO 8601 duration like 'P3DT4H12M' into seconds, with a docstring and three doctests.",
         "LLMの投機的デコードとは何か、仕組みと利点と注意点を日本語で丁寧に説明してください。",
         "Write a polite English email to a customer explaining that their order will be delayed by one week, and offer two options.",
         "Return a JSON array of 12 objects for fictional employees with fields id, name, department, start_date, skills (array)."]
def call(msg):
    body = json.dumps({"messages": [{"role": "user", "content": msg}], "max_tokens": 400, "temperature": 0,
                       "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}).encode()
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=900))
    tm = d.get("timings", {})
    return d["usage"]["completion_tokens"], time.time() - t, tm.get("draft_n_accepted", 0), tm.get("draft_n", 0)
call("hi")
seq = [call(m) for m in TASKS]
g = sum(r[0] for r in seq); w = sum(r[1] for r in seq)
acc = sum(r[2] for r in seq) / max(1, sum(r[3] for r in seq))
t = time.time()
with cf.ThreadPoolExecutor(4) as ex:
    par = list(ex.map(call, TASKS))
w4 = time.time() - t; g4 = sum(r[0] for r in par)
print(json.dumps({"label": LABEL, "one_at_a_time_tok_s": round(g / w, 1), "one_at_a_time_s": round(w, 1),
                  "four_at_once_tok_s": round(g4 / w4, 1), "four_at_once_s": round(w4, 1), "draft_acceptance": round(acc, 2)}), flush=True)
