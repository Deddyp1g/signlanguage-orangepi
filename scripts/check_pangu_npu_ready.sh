#!/usr/bin/env bash
set -euo pipefail

: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

APP_DIR="${SIGNVERSION2_ROOT:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv_pangu_atb_20261007/bin/python}"
CANN_HOME="${SIGNVERSION2_CANN_HOME:-/opt/signlanguage-orangepi/cann-8.2.RC1/ascend-toolkit}"
NNAL_HOME="${PANGU_NNAL_INSTALL:-$APP_DIR/nnal_runtime_8.2.RC1/atb}"
ATB_HOME="${PANGU_ATB_HOME:-$APP_DIR/third_party/official/atb_models_2.2T10}"
MODEL_PATH="${PANGU_MODEL_PATH:-$APP_DIR/models/llm/pangu_runtime}"

[[ -x "$PYTHON_BIN" ]] || { echo "Pangu Python runtime is missing" >&2; exit 1; }
# NNAL/ATB setup scripts invoke `python` while loading.  Make the selected
# project runtime visible before sourcing them so systemd cannot silently use
# /usr/bin/python3 and report false missing-module errors.
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
[[ -f "$CANN_HOME/set_env.sh" ]] || { echo "CANN environment is missing" >&2; exit 1; }
[[ -f "$NNAL_HOME/set_env.sh" ]] || { echo "NNAL environment is missing" >&2; exit 1; }
[[ -f "$ATB_HOME/set_env.sh" ]] || { echo "ATB environment is missing" >&2; exit 1; }
[[ -f "$MODEL_PATH/model.safetensors" ]] || { echo "Pangu model weights are missing" >&2; exit 1; }

source "$CANN_HOME/set_env.sh"
set +u
source "$NNAL_HOME/set_env.sh" --cxx_abi=0
set -u
source "$ATB_HOME/set_env.sh"
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" - <<'PY'
import torch
import torch_npu

if not torch.npu.is_available() or torch.npu.device_count() < 1:
    raise SystemExit("Ascend NPU is not available")
print({"torch_npu": True, "npu_only": True, "device_count": torch.npu.device_count()})
PY
