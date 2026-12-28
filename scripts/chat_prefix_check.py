#!/usr/bin/env python3
"""Does a new chat conversation start from the shared system-turn snapshot?

    housho-serve --seqs 8 --snapshots 2 ... --port 8401          # any capacity with --snapshots >= 1
    python3 scripts/chat_prefix_check.py 8401

Sends the same long system turn (about 10k tokens) with four different new sessions, one after the other, and prints
per request: wall time, prompt tokens, cached tokens (usage.prompt_tokens_details.cached_tokens) and the time to the
first token (housho.first_token_s). Expected with the snapshot (serve_chat.inc, cache_prefix): the first session
evaluates everything and parks the snapshot (cached 0, seconds), the others start from it (cached ~ the system turn,
first token well under 0.1 s). Without it every session evaluates the whole prompt again.
"""
import json, sys, time, urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8400"
n_lines = int(sys.argv[2]) if len(sys.argv) > 2 else 330          # 330 lines ~ 10k tokens
system = "あなたは会社の案内係です。" + "".join(f"規則{i}: 丁寧に、短く、事実だけを答える。製品{i}は仕様{i}で、価格は{i * 100}円。\n" for i in range(n_lines))
stamp = str(int(time.time()))


def ask(sid, user):
    body = {"model": "housho", "session_id": sid, "reasoning_effort": "low", "max_tokens": 40,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    j = json.load(urllib.request.urlopen(req, timeout=300))
    u, h = j["usage"], j["housho"]
    print(f"{sid:>14} {time.time() - t:6.2f}s prompt={u['prompt_tokens']} cached={u['prompt_tokens_details']['cached_tokens']} first_token={h['first_token_s']:.2f}s")


for i, q in enumerate(["こんにちは", "会社の場所は?", "価格を教えて", "ありがとう"]):
    ask(f"prefix-{stamp}-{i}", q)
