#!/usr/bin/env bash
set -euo pipefail

: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

APP_DIR="${SIGNVERSION2_ROOT:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv_pangu_atb_20261007/bin/python}"
CANN_HOME="${SIGNVERSION2_CANN_HOME:-/opt/signlanguage-orangepi/cann-8.2.RC1/ascend-toolkit}"
NNAL_HOME="${PANGU_NNAL_INSTALL:-$APP_DIR/nnal_runtime_8.2.RC1/atb}"
ATB_HOME="${PANGU_ATB_HOME:-$APP_DIR/third_party/official/atb_models_2.2T10}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Pangu Python runtime is missing: $PYTHON_BIN" >&2
  exit 1
fi
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
if [[ ! -f "$CANN_HOME/set_env.sh" ]]; then
  echo "CANN environment script is missing: $CANN_HOME/set_env.sh" >&2
  exit 1
fi
if [[ ! -f "$NNAL_HOME/set_env.sh" ]]; then
  echo "NNAL environment script is missing: $NNAL_HOME/set_env.sh" >&2
  exit 1
fi
if [[ ! -f "$ATB_HOME/set_env.sh" ]]; then
  echo "ATB Models environment script is missing: $ATB_HOME/set_env.sh" >&2
  exit 1
fi

# The board wheel is compiled with the legacy C++ ABI.  Keep ABI selection
# explicit so the project-local NNAL library is the one loaded at runtime.
source "$CANN_HOME/set_env.sh"
# NNAL's vendor script reads optional shell variables and shifts positional
# arguments to exhaustion; temporarily relax nounset only while sourcing it.
set +u
source "$NNAL_HOME/set_env.sh" --cxx_abi=0
set -u
source "$ATB_HOME/set_env.sh"

export SIGNVERSION2_ROOT="$APP_DIR"
export PANGU_ATB_HOME="$ATB_HOME"
export PANGU_NNAL_HOME="${PANGU_NNAL_HOME:-$APP_DIR/nnal_runtime_8.2.RC1}"
export PANGU_MODEL_PATH="${PANGU_MODEL_PATH:-$APP_DIR/models/llm/pangu_runtime}"
export PANGU_MAX_POSITION_EMBEDDINGS="${PANGU_MAX_POSITION_EMBEDDINGS:-4096}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export PANGU_STARTUP_WARMUP_TIMEOUT_SECONDS="${PANGU_STARTUP_WARMUP_TIMEOUT_SECONDS:-180}"
export SIGNVERSION2_NPU_LOCK_TIMEOUT="${SIGNVERSION2_NPU_LOCK_TIMEOUT:-240}"
export PANGU_SHORT_ALLOW_REORDER="${PANGU_SHORT_ALLOW_REORDER:-1}"

cd "$APP_DIR"
exec "$PYTHON_BIN" -m uvicorn pangu_npu_server:app --host 127.0.0.1 --port "${PANGU_PORT:-8001}" --workers 1
