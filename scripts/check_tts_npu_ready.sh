#!/usr/bin/env bash
set -euo pipefail

: "${SIGNVERSION2_TTS_BACKEND:?SIGNVERSION2_TTS_BACKEND must name an NPU backend module:factory}"
APP_DIR="${SIGNVERSION2_ROOT:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_TTS_PYTHON:-$APP_DIR/.venv_pangu_atb_20261007/bin/python}"
[[ -x "$PYTHON_BIN" ]] || { echo "TTS Python runtime is missing: $PYTHON_BIN" >&2; exit 1; }
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" - <<'PY'
import os
from tts_npu_server import NpuTtsRuntime, TtsRuntimeConfig

runtime = NpuTtsRuntime(TtsRuntimeConfig.from_env())
runtime._load_sync()
status = runtime.status()
if not status.get("ready") or status.get("npu_only") is not True:
    raise SystemExit("TTS backend is not ready as an NPU-only backend")
print(status)
PY
