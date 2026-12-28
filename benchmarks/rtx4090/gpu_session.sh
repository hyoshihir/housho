#!/usr/bin/env bash
# Run one command with the GPU to ourselves: pause movie-directer01's cron, release ComfyUI's cached models,
# run, and restore the cron on any exit (also on error or kill). Usage: gpu_session.sh <command> [args...]
set -uo pipefail
CRON=/home/hayas/workspace/movie-directer01/crontab
COMFY=http://172.29.176.1:8188
restore() { [ -f "$CRON.paused-housho" ] && mv "$CRON.paused-housho" "$CRON" && echo "cron restored $(date +%T)"; }
trap restore EXIT INT TERM HUP
if [ -n "$(curl -s -m5 $COMFY/queue | python3 -c 'import json,sys; q=json.load(sys.stdin); print(len(q["queue_running"])+len(q["queue_pending"]) or "")')" ]; then
  echo "ComfyUI is busy; not starting"; exit 3
fi
[ -f "$CRON" ] && mv "$CRON" "$CRON.paused-housho" && echo "cron paused $(date +%T)"
curl -s -m10 -X POST $COMFY/free -H 'Content-Type: application/json' -d '{"unload_models":true,"free_memory":true}' >/dev/null
sleep 5
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/VRAM before: /'
"$@"
