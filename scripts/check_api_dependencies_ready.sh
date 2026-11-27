#!/usr/bin/env bash
set -euo pipefail

# This is a readiness gate for the API service. It polls health endpoints only;
# it never sends a model request. Pangu owns its one-time NPU warmup.
PANGU_URL="${SIGNVERSION2_PANGU_READY_URL:-http://127.0.0.1:8001/health/ready}"
TTS_URL="${SIGNVERSION2_TTS_READY_URL:-http://127.0.0.1:8002/health/ready}"
TIMEOUT_SECONDS="${SIGNVERSION2_PANGU_READY_TIMEOUT_SECONDS:-180}"
POLL_SECONDS="${SIGNVERSION2_READY_POLL_SECONDS:-0.5}"

wait_ready() {
  local name="$1"
  local url="$2"
  local deadline=$(( $(date +%s) + TIMEOUT_SECONDS ))
  local body=""
  while (( $(date +%s) < deadline )); do
    body="$(curl -sS --connect-timeout 1 --max-time 2 "$url" || true)"
    if printf '%s' "$body" | grep -Eq '"ready"[[:space:]]*:[[:space:]]*true'; then
      return 0
    fi
    sleep "$POLL_SECONDS"
  done
  echo "$name readiness timed out after ${TIMEOUT_SECONDS}s: $body" >&2
  return 1
}

wait_ready Pangu "$PANGU_URL"
wait_ready TTS "$TTS_URL"
