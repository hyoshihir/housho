#!/usr/bin/env bash
# The agent_cache_bench workloads on several llama-server configurations, in one GPU session.
set -uo pipefail
H=$(cd "$(dirname "$0")" && pwd)
U="--kv-unified --swa-full --spec-draft-n-max 6"
WORKLOADS=w1,w2,w3 $H/run_llama_cfg.sh tuned $U
WORKLOADS=w3 $H/run_llama_cfg.sh tuned_ram16g $U --cache-ram 16384
