#!/usr/bin/env bash
set -euo pipefail

# /health/ready performs the one-time model load and returns only after the
# provider can accept real NPU work. A long timeout is intentional because
# openPangu cold load can take about a minute on the board.
check() {
  local name="$1"
  local url="$2"
  local body
  if ! body="$(curl -fsS --connect-timeout 2 --max-time 180 "$url")"; then
    echo "$name readiness request failed: $url" >&2
    return 1
  fi
  if [[ "$body" != *'"ready":true'* ]]; then
    echo "$name readiness response was not ready: $body" >&2
    return 1
  fi
}

check openPangu "http://127.0.0.1:8001/health/ready"
check TTS "http://127.0.0.1:8002/health/ready"
