#!/usr/bin/env bash
# One GPU session: the team use case and an agent task (agents 1 and 3) through housho-gate + llama.cpp + DFlash,
# then the agent task on housho-serve (native). Results in agent/ and gate/. ONLY=native skips the gateway part.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); A=$H/agent
export DOCKER_CONFIG=${DOCKER_CONFIG:-$A/.docker}; mkdir -p "$DOCKER_CONFIG"; [ -f "$DOCKER_CONFIG/config.json" ] || echo '{}' > "$DOCKER_CONFIG/config.json"
CHECK="echo $(base64 -w0 $A/check_inventory.py) | base64 -d > /tmp/check.py && python3 /tmp/check.py"
task() {  # <label> <agents>
  python3 $R/benchmarks/harness/run_local_task.py --server http://127.0.0.1:20561 --image python:3.12-slim \
    --instruction "$(cat $A/task_inventory.txt)" --agents $2 --deadline 1500 --check "$CHECK" --out "$A/$1.json" > "$A/$1.txt" 2>&1
  echo "$1: $(python3 -c "import json,sys; d=json.load(open('$A/$1.json')); r=d.get('result',d); print({k: r.get(k) for k in ('status','check_exit','wall_s','turns','tool_calls','generated_tokens','forks','spawns','tasks_done','draft_acceptance')})" 2>&1 | tail -1)"
}
cd "$R"
if [ "${ONLY:-}" != native ]; then
export DATA_DIR=$A/gate-data; rm -rf "$DATA_DIR"
scripts/serve_llamacpp_rtx4090.sh 20561 > "$A/gate.log" 2>&1 & P=$!
for i in $(seq 1 180); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && break; sleep 1; done
python3 -I $H/usecase_team.py 20561 $H/gate/usecase_team_gate.md 2>&1 | tail -4
task gate_agents1 1
task gate_agents3 3
kill $P; wait $P 2>/dev/null
fi
port_free() { for i in $(seq 1 60); do ss -ltn | grep -q ":20561 " || return 0; sleep 1; done; echo "port 20561 still in use"; return 1; }
port_free
( scripts/serve_rtx4090.sh 20561 > "$A/native.log" 2>&1; echo "EXIT $?" >> "$A/native.log" ) &
for i in $(seq 1 120); do curl -s -m2 http://127.0.0.1:20561/v1/models >/dev/null 2>&1 && break; sleep 2; done
task native_agents1 1
task native_agents3 3
pkill -x housho-serve; sleep 3
