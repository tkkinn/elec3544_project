#!/usr/bin/env bash
# One-shot orchestration: serve model -> proxies -> experiment -> analysis
set -euo pipefail
cd "$(dirname "$0")"

WORKERS=${WORKERS:-10}
BASE_PORT=${BASE_PORT:-9101}
LIMIT=${LIMIT:-0}
MODEL_ID=${MODEL_ID:-Qwen/Qwen3-1.7B}
SERVED=${SERVED_MODEL:-Qwen3-1.7B}
export SERVED_MODEL=$SERVED

mkdir -p logs results reports

start_server() {
  if curl -s --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[serve] already up"; return
  fi
  echo "[serve] launching vLLM $MODEL_ID"
  nohup .venv/bin/vllm serve "$MODEL_ID" \
      --served-model-name "$SERVED" \
      --max-model-len 16384 \
      --gpu-memory-utilization "${GPU_UTIL:-0.50}" \
      --max-num-seqs 32 \
      --disable-log-requests \
      --port 8000 > logs/vllm.log 2>&1 &
  echo $! > logs/vllm.pid
  for i in $(seq 1 240); do
    if curl -s --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[serve] ready after ${i}s"; return
    fi
    sleep 1
  done
  echo "[serve] TIMEOUT — see logs/vllm.log"; tail -40 logs/vllm.log; exit 1
}

start_proxies() {
  if curl -s --max-time 2 "http://127.0.0.1:${BASE_PORT}/health" >/dev/null 2>&1; then
    echo "[proxy] already up"; return
  fi
  nohup .venv/bin/python tools/start_proxies.py --workers "$WORKERS" \
      --base-port "$BASE_PORT" --upstream http://127.0.0.1:8000 \
      > logs/proxies.log 2>&1 &
  echo $! > logs/proxies.pid
  sleep 3
  echo "[proxy] up on ${BASE_PORT}..$((BASE_PORT + WORKERS - 1))"
}

cmd=${1:-all}
case "$cmd" in
  serve) start_server ;;
  proxies) start_proxies ;;
  run)
    .venv/bin/python tools/run_goose.py --workers "$WORKERS" \
        --prompts data/prompts.jsonl --out results/merged.jsonl \
        --proxy-base-port "$BASE_PORT" ${LIMIT:+--limit "$LIMIT"}
    ;;
  analyze) .venv/bin/python tools/analyze.py ;;
  all)
    start_server
    start_proxies
    .venv/bin/python tools/run_goose.py --workers "$WORKERS" \
        --prompts data/prompts.jsonl --out results/merged.jsonl \
        --proxy-base-port "$BASE_PORT" ${LIMIT:+--limit "$LIMIT"}
    .venv/bin/python tools/analyze.py
    ;;
  *) echo "usage: $0 {serve|proxies|run|analyze|all}"; exit 1 ;;
esac
