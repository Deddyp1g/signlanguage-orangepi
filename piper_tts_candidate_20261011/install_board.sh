#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PIPER_CANDIDATE_PYTHON:-/opt/signlanguage-orangepi/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3)"
fi

MODEL_JSON="$(PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -B "$ROOT/candidate_config.py" "$ROOT/config.json")"
MODEL_PATH="$(printf '%s' "$MODEL_JSON" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["model_path"])')"
EXPECTED="$(printf '%s' "$MODEL_JSON" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["model_sha256"])')"
ACTUAL="$(sha256sum "$MODEL_PATH" | awk '{print $1}')"
if [[ "$ACTUAL" != "$EXPECTED" ]]; then
  echo "model SHA256 mismatch: $ACTUAL != $EXPECTED" >&2
  exit 1
fi

mkdir -p "$ROOT/deps"
"$PY" -m pip install --no-index --no-deps --target "$ROOT/deps" \
  "$ROOT/wheels/sherpa_onnx_core-1.13.8-py3-none-manylinux2014_aarch64.whl" \
  "$ROOT/wheels/sherpa_onnx-1.13.8-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.whl"
PYTHONPATH="$ROOT/deps:$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PY" -B "$ROOT/preflight.py"
echo "installed isolated ARM64 runtime in $ROOT/deps"
