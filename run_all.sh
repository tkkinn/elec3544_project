#!/usr/bin/env bash
# One-shot orchestration: MiMo API -> logging proxies -> experiment -> analysis
set -euo pipefail
REPO_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$REPO_DIR"

# Optional local settings. Keep secrets in .env, which is git-ignored.
if [[ -f .env ]]; then
  set -a
  . ./.env
  set +a
fi

WORKERS=${WORKERS:-10}
BASE_PORT=${BASE_PORT:-19101}
LIMIT=${LIMIT:-0}
MAX_TURNS=${MAX_TURNS:-1}
MIMO_BASE_URL=${MIMO_BASE_URL:-https://api.xiaomimimo.com/v1}
MIMO_MODEL=${MIMO_MODEL:-mimo-v2.6-flash}
PROMPTS=${PROMPTS:-runs/thinking_on_20261106/data/prompts.jsonl}
RUN_DIR=${RUN_DIR:-runs/mimo_v2_6_flash}
export MIMO_API_KEY MIMO_BASE_URL MIMO_MODEL
export SERVED_MODEL=$MIMO_MODEL

cmd=${1:-all}
require_api_key() {
  if [[ -z "${MIMO_API_KEY:-}" || "$MIMO_API_KEY" == "PASTE_YOUR_MIMO_API_KEY_HERE" ]]; then
    echo "Set MIMO_API_KEY in .env or the environment before calling the MiMo API." >&2
    echo "Start with: cp .env.example .env" >&2
    exit 1
  fi
}

case "$cmd" in
  proxies|run|all) require_api_key ;;
  analyze) ;;
  *) echo "usage: $0 {proxies|run|analyze|all}"; exit 1 ;;
esac

if [[ ! -f "$PROMPTS" ]]; then
  echo "Prompt dataset not found: $PROMPTS" >&2
  exit 1
fi

PROMPTS=$(realpath "$PROMPTS")
mkdir -p "$RUN_DIR"/{data,logs,results,reports}
RUN_DIR=$(realpath "$RUN_DIR")
PROMPT_LINK="$RUN_DIR/data/prompts.jsonl"
if [[ -e "$PROMPT_LINK" ]]; then
  if [[ "$(realpath "$PROMPT_LINK")" != "$PROMPTS" ]]; then
    echo "Existing prompt file in RUN_DIR does not match PROMPTS: $PROMPT_LINK" >&2
    exit 1
  fi
else
  ln -sfn "$PROMPTS" "$PROMPT_LINK"
fi

PROXY_LOG_DIR="$RUN_DIR/logs"
RESULTS_FILE="$RUN_DIR/results/merged.jsonl"
PROXY_PID=""

start_proxies() {
  local all_ready=1
  for worker in $(seq 0 $((WORKERS - 1))); do
    local port=$((BASE_PORT + worker))
    if ! curl -fsS --max-time 2 "http://127.0.0.1:${port}/__config" 2>/dev/null |
        MIMO_BASE_URL="$MIMO_BASE_URL" MIMO_MODEL="$MIMO_MODEL" \
        .venv/bin/python -c 'import json, os, sys; c=json.load(sys.stdin); sys.exit(0 if c.get("upstream")==os.environ["MIMO_BASE_URL"] and c.get("model")==os.environ["MIMO_MODEL"] and c.get("api_key_configured") else 1)' 2>/dev/null; then
      all_ready=0
      break
    fi
  done
  if [[ "$all_ready" == 1 ]]; then
    echo "[proxy] already up with matching MiMo configuration"; return
  fi

  nohup .venv/bin/python tools/start_proxies.py --workers "$WORKERS" \
      --base-port "$BASE_PORT" --upstream "$MIMO_BASE_URL" \
      --log-dir "$PROXY_LOG_DIR" \
      > "$RUN_DIR/logs/proxies.log" 2>&1 &
  PROXY_PID=$!
  echo "$PROXY_PID" > "$RUN_DIR/logs/proxies.pid"
  sleep 3
  echo "[proxy] up on ${BASE_PORT}..$((BASE_PORT + WORKERS - 1))"
}

stop_started_proxies() {
  if [[ -n "$PROXY_PID" ]]; then
    kill -TERM "$PROXY_PID" 2>/dev/null || true
    wait "$PROXY_PID" 2>/dev/null || true
    rm -f "$RUN_DIR/logs/proxies.pid"
  fi
}

run_experiment() {
  .venv/bin/python tools/run_goose.py --workers "$WORKERS" \
      --prompts "$PROMPTS" --out "$RESULTS_FILE" \
      --proxy-base-port "$BASE_PORT" --proxy-log-dir "$PROXY_LOG_DIR" \
      --max-turns "$MAX_TURNS" --limit "$LIMIT" --require-ok
  .venv/bin/python - "$RESULTS_FILE" "$PROMPTS" "$LIMIT" <<'PY'
import json
import sys

results_path, prompts_path, limit = sys.argv[1:]
expected = [json.loads(line)["id"] for line in open(prompts_path, encoding="utf-8")]
if int(limit):
    expected = expected[:int(limit)]
latest = {}
for line in open(results_path, encoding="utf-8"):
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if "run_id" in row:
        latest[row["run_id"]] = row
failed = [run_id for run_id in expected
          if not latest.get(run_id, {}).get("ok", False)]
if failed:
    print(f"{len(failed)} of {len(expected)} prompts are incomplete; "
          "rerun the workflow to retry failed prompts.", file=sys.stderr)
    sys.exit(1)
print(f"Verified all {len(expected)} prompts completed successfully.")
PY
}

analyze_results() {
  (
    cd "$RUN_DIR"
    STUDY_MODEL_NAME="$MIMO_MODEL" \
      "$REPO_DIR/.venv/bin/python" "$REPO_DIR/tools/analyze.py"
  )
}

case "$cmd" in
  proxies) start_proxies ;;
  run) run_experiment ;;
  analyze) analyze_results ;;
  all)
    start_proxies
    trap stop_started_proxies EXIT
    run_experiment
    analyze_results
    ;;
  *) echo "usage: $0 {proxies|run|analyze|all}"; exit 1 ;;
esac
