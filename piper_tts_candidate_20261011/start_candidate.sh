#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PIPER_CANDIDATE_PYTHON:-/opt/signlanguage-orangepi/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi
CONFIG="$ROOT/config.json"
PID_FILE="$ROOT/evidence/piper_candidate.pid"
LOG_FILE="$ROOT/evidence/piper_candidate.log"

cfg() {
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -B - "$CONFIG" "$1" <<'PY'
import sys
from candidate_config import load_config

config = load_config(sys.argv[1])
field = sys.argv[2]
value = getattr(config, field)
if field == "production_ports":
    print(" ".join(str(item) for item in value))
else:
    print(value)
PY
}

PORT="$(cfg port)"
THREADS="$(cfg threads)"
SID="$(cfg sid)"
MODEL_DIR="$(cfg model_dir)"

is_candidate_pid() {
  local pid="$1"
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -F -- "$ROOT/api.py" >/dev/null
}

status() {
  if [[ ! -s "$PID_FILE" ]]; then
    echo '{"running":false,"reason":"pid file absent"}'
    return 1
  fi
  local pid
  pid="$(<"$PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null || ! is_candidate_pid "$pid"; then
    echo '{"running":false,"reason":"stale or foreign pid file"}'
    return 1
  fi
  curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health/ready"
}

stop() {
  if [[ ! -s "$PID_FILE" ]]; then
    echo "candidate not running"
    return 0
  fi
  local pid
  pid="$(<"$PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "removed stale candidate pid file"
    return 0
  fi
  if ! is_candidate_pid "$pid"; then
    echo "refusing to stop foreign pid $pid" >&2
    return 2
  fi
  kill "$pid"
  for _ in $(seq 1 30); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "candidate stopped"
      return 0
    fi
    sleep 0.2
  done
  echo "candidate did not stop within 6 seconds" >&2
  return 1
}

start() {
  if [[ -s "$PID_FILE" ]]; then
    local old_pid
    old_pid="$(<"$PID_FILE")"
    if kill -0 "$old_pid" 2>/dev/null && is_candidate_pid "$old_pid"; then
      echo "candidate already running as pid $old_pid"
      status
      return 0
    fi
    rm -f "$PID_FILE"
  fi
  mkdir -p "$ROOT/evidence"
  : > "$LOG_FILE"
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" nohup "$PY" -B "$ROOT/api.py" \
    --port "$PORT" --threads "$THREADS" --sid "$SID" --model-dir "$MODEL_DIR" \
    >>"$LOG_FILE" 2>&1 < /dev/null &
  local pid=$!
  printf '%s\n' "$pid" > "$PID_FILE"
  # Piper model loading on the four-core board is bounded but can exceed 6s
  # under the current production load. Keep the startup wait finite at 30s.
  for _ in $(seq 1 150); do
    if curl -fsS --max-time 1 "http://127.0.0.1:$PORT/health/ready" >/dev/null 2>&1; then
      echo "candidate started as pid $pid on 127.0.0.1:$PORT"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "candidate exited during startup; see $LOG_FILE" >&2
      return 1
    fi
    sleep 0.2
  done
  echo "candidate startup timed out after 30 seconds; see $LOG_FILE" >&2
  return 1
}

foreground() {
  exec env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -B "$ROOT/api.py" \
    --port "$PORT" --threads "$THREADS" --sid "$SID" --model-dir "$MODEL_DIR"
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  foreground) foreground ;;
  *) echo "usage: $0 {start|stop|status|foreground}" >&2; exit 2 ;;
esac
