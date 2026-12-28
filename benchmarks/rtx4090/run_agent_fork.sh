#!/usr/bin/env bash
# The inventory task with an explicit fork plan, through housho-gate (agents 3). Result: agent/gate_fork.json
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../.." && pwd); A=$H/agent
export DOCKER_CONFIG=${DOCKER_CONFIG:-$A/.docker}; mkdir -p "$DOCKER_CONFIG"; [ -f "$DOCKER_CONFIG/config.json" ] || echo '{}' > "$DOCKER_CONFIG/config.json"
CHECK="echo $(base64 -w0 $A/check_inventory.py) | base64 -d > /tmp/check.py && python3 /tmp/check.py"
cd "$R"; export DATA_DIR=$A/gate-data-fork; rm -rf "$DATA_DIR"
scripts/serve_llamacpp_rtx4090.sh 20561 > "$A/gate_fork.log" 2>&1 & P=$!
trap 'kill $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 1 180); do curl -s -m2 http://127.0.0.1:20561/health | grep -q ok && break; sleep 1; done
python3 $R/benchmarks/harness/run_local_task.py --server http://127.0.0.1:20561 --image python:3.12-slim \
  --instruction "$(cat $A/task_inventory_fork.txt)" --agents 3 --deadline 1500 --check "$CHECK" --out "$A/gate_fork.json" > "$A/gate_fork.txt" 2>&1
python3 -c "import json; r=json.load(open('$A/gate_fork.json'))['result']; print({k: r.get(k) for k in ('status','check_exit','wall_s','turns','tool_calls','generated_tokens','forks','spawns','tasks_done','workers_peak','worker_prefill_tokens','worker_cached_tokens','draft_acceptance')})"
grep -c "copying the first" "$DATA_DIR/llama-server.log"
