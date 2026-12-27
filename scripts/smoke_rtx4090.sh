#!/usr/bin/env bash
# One short and one longer request against a running housho-serve; prints the reply and the token rates.
# Usage: scripts/smoke_rtx4090.sh [port]
set -euo pipefail
PORT="${1:-20561}"
URL="http://127.0.0.1:$PORT"
req() {
  local t0 t1
  t0=$(date +%s.%N)
  curl -s "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$1" > /tmp/housho_smoke.$$.json
  t1=$(date +%s.%N)
  python3 - "$t0" "$t1" /tmp/housho_smoke.$$.json <<'PY'
import json, sys
t0, t1, path = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
d = json.load(open(path))
if "choices" not in d:
    print("ERROR:", json.dumps(d)[:500]); sys.exit(1)
m = d["choices"][0]["message"]
u = d.get("usage", {})
print("--- reply:\n" + (m.get("content") or "")[:800])
print(f"--- usage: {u}  wall {t1 - t0:.2f}s")
PY
  rm -f /tmp/housho_smoke.$$.json
}
req '{"messages":[{"role":"user","content":"日本の首都はどこですか？一文で答えてください。"}],"max_tokens":200,"reasoning_effort":"low","temperature":0}'
req '{"messages":[{"role":"user","content":"Write a Python function that reverses a string, with a short docstring."}],"max_tokens":600,"reasoning_effort":"low","temperature":0}'
curl -s "$URL/v1/stats" | python3 -m json.tool | grep -iE 'architecture|default_|tok|vram|kv' | head -30
