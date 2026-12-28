#!/usr/bin/env bash
# llama-server with Muse Glimmer UD-IQ4_XS + DFlash drafter on the RTX 4090, 4 slots x 16k. Extra args are passed on.
# Usage: llama_server_dflash.sh <port> [llama-server args...]
L=${LLAMA_BIN:-/home/hayas/workspace/llama.cpp/build/bin}
G=~/models/muse/gguf
PORT=$1; shift
exec $L/llama-server -m $G/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf -ngl 99 -fa on -c 65536 -np 4 --jinja \
  --spec-type draft-dflash -md $G/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ngld 99 \
  --host 127.0.0.1 --port "$PORT" "$@"
