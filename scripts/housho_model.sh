#!/usr/bin/env bash
# Pick the model of the llama.cpp service (scripts/serve_llamacpp_rtx4090.sh) by name.
# Usage: scripts/housho_model.sh list            models in scripts/housho_models.conf (* = running)
#        scripts/housho_model.sh current         path of the model the service runs (empty if it is down)
#        scripts/housho_model.sh use NAME|PATH [--force]
#            restart the service with that model unless it already runs it; start it if it is down.
#            Refuses while a request is in flight unless --force (the restart cuts it off).
#        scripts/housho_model.sh restart [--force]
#            restart the whole service (gate + GPU lane) with the model it runs, or last ran if it is down. Use this to
#            load changed Python code, and when the gate answers "upstream failed" (a gate left without its lane).
# env: HOUSHO_PORT (20561), UPSTREAM_PORT (20563), WEB_PORT (20560), HOUSHO_MODELS (the conf file)
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
CONF=${HOUSHO_MODELS:-$ROOT/scripts/housho_models.conf}
PORT=${HOUSHO_PORT:-20561}; UPSTREAM_PORT=${UPSTREAM_PORT:-20563}; WEB_PORT=${WEB_PORT:-20560}
SERVE="$ROOT/scripts/serve_llamacpp_rtx4090.sh"
LOG="$ROOT/serve-data/serve-lane.log"
LAST="$ROOT/serve-data/service_model-$PORT"   # model of the last start, for restart when the service is down

expand() { local p=$1; p=${p/#\~/$HOME}; p=${p//\$HOME/$HOME}; printf '%s' "$p"; }
entries() { grep -vE '^\s*(#|$)' "$CONF"; }
lookup() {  # NAME -> path
  local name path _
  while read -r name path _; do [[ $name == "$1" ]] && { expand "$path"; return 0; }; done < <(entries)
  return 1
}
current() {  # the -m of the running llama-server command line, as the lane / gate report it
  curl -s -m3 "http://127.0.0.1:$UPSTREAM_PORT/v1/models" 2>/dev/null | python3 -c 'import json,sys
try: print(json.load(sys.stdin)["data"][0]["id"])
except Exception: pass' || true
}
service_pgids() {  # process groups of serve_llamacpp_rtx4090.sh on $PORT only (test instances use other ports; pgrep never matches itself)
  local pid; for pid in $(pgrep -f "^bash (.*/)?scripts/serve_llamacpp_rtx4090\\.sh $PORT\$" || true); do ps -o pgid= -p "$pid"; done | tr -d ' ' | sort -u
}
stray_pids() {  # a gate or lane on our ports, whoever started it (anchored: shells that only mention the command do not match)
  pgrep -f "^python3 (-I )?([^ ]*/)?scripts/(housho_gate\\.py --port $PORT|gpu_lane\\.py --port $UPSTREAM_PORT)( |\$)" || true
}
ports_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE ":($PORT|$WEB_PORT|$UPSTREAM_PORT|$((UPSTREAM_PORT + 1)))$"; }

case "${1:-list}" in
  list)
    cur=$(current)
    while read -r name path desc; do
      p=$(expand "$path"); mark=" "; [[ $p == "$cur" ]] && mark="*"
      [[ -f $p ]] || desc="$desc (not downloaded)"
      printf '%s %-12s %s\n' "$mark" "$name" "$desc"
    done < <(entries)
    [[ -z $cur ]] && echo "(service is not running)"
    exit 0;;
  current) current; exit 0;;
  use|restart) ;;
  *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2;;
esac

force=0; cur=$(current)
if [[ $1 == restart ]]; then
  [[ ${2:-} == --force ]] && force=1
  want=$cur
  [[ -n $want || ! -s $LAST ]] || want=$(<"$LAST")
  [[ -n $want ]] || want=$(entries | awk 'NR == 1 {print $1}')
else
  want=${2:?usage: housho_model.sh use NAME|PATH [--force]}; [[ ${3:-} == --force ]] && force=1
fi
if [[ $want == */* || $want == *.gguf ]]; then model=$(expand "$want")
else model=$(lookup "$want") || { echo "unknown model '$want'; known: $(entries | awk '{printf "%s ", $1}')" >&2; exit 1; }
fi
[[ -f $model ]] || { echo "model file not found: $model" >&2; exit 1; }

if [[ $1 == use && $cur == "$model" ]]; then echo "already running $(basename "$model")" >&2; exit 0; fi

pgids=$(service_pgids); strays=
[[ $1 == restart ]] && strays=$(stray_pids)
if [[ -n $pgids$strays ]]; then
  inflight=$( (curl -s -m3 "http://127.0.0.1:$UPSTREAM_PORT/lane" || true) | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("in_flight", 0))
except Exception: print(0)')
  if [[ $inflight != 0 && $force == 0 ]]; then
    echo "$inflight request(s) in flight on the service; wait or pass --force" >&2; exit 1
  fi
  echo "stopping the service ($(basename "${cur:-unknown model}"))" >&2
  for g in $pgids; do kill -TERM -- "-$g" 2>/dev/null || true; done
  for p in $strays; do kill -TERM "$p" 2>/dev/null || true; done   # by pid: its group may be the shell that started it
  for _ in $(seq 60); do ports_busy || break; sleep 1; done
  if ports_busy; then echo "ports still busy after 60 s; not starting" >&2; exit 1; fi
elif ports_busy; then
  echo "ports $PORT/$WEB_PORT/$UPSTREAM_PORT are taken by something else; not starting" >&2; exit 1
fi

echo "starting the service with $(basename "$model"); log: $LOG" >&2
mkdir -p "$(dirname "$LOG")"
printf '%s\n' "$model" > "$LAST"
(cd "$ROOT" && MODEL="$model" WEB_PORT="$WEB_PORT" UPSTREAM_PORT="$UPSTREAM_PORT" LANE=1 \
  setsid nohup bash scripts/serve_llamacpp_rtx4090.sh "$PORT" >> "$LOG" 2>&1 < /dev/null &)
for _ in $(seq 60); do
  [[ $(current) == "$model" ]] && { curl -s -m2 "http://127.0.0.1:$PORT/health" || true; } | grep -q ok && { echo "service is up with $(basename "$model") (llama-server starts on the first request)" >&2; exit 0; }
  sleep 1
done
echo "service did not come up within 60 s (see $LOG)" >&2; exit 1
