#!/usr/bin/env bash
set -euo pipefail

# CANN set_env.sh assumes these variables already exist under nounset shells.
: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

APP_DIR="${SIGNVERSION2_APP_DIR:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv/bin/python}"
SIGNVERSION2_TFNET_BACKEND="${SIGNVERSION2_TFNET_BACKEND:-segmented}"
TFNET_OM_DIR="${SIGNVERSION2_TFNET_OM_DIR:-$APP_DIR/npu_models/segments/board_om}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

for env_file in \
  /usr/local/Ascend/ascend-toolkit/set_env.sh \
  /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
  /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash; do
  if [[ -f "$env_file" ]]; then
    # shellcheck disable=SC1090
    source "$env_file"
    break
  fi
done

required_models=(
  "$APP_DIR/npu_models/emotion_resnet18.om"
  "$APP_DIR/npu_models/yolov8n_face.om"
  "$APP_DIR/npu_models/tfnet_backbone_64.om"
)
if [[ "$SIGNVERSION2_TFNET_BACKEND" == "segmented" ]]; then
  required_models+=(
    "$TFNET_OM_DIR/tfnet_temporal_normal_64.om"
    "$TFNET_OM_DIR/tfnet_temporal_spectral_64.om"
    "$TFNET_OM_DIR/tfnet_temporal_fusion_64.om"
  )
elif [[ "$SIGNVERSION2_TFNET_BACKEND" == "monolithic" ]]; then
  required_models+=("$APP_DIR/npu_models/tfnet_temporal_64.om")
else
  echo "Unsupported SIGNVERSION2_TFNET_BACKEND: $SIGNVERSION2_TFNET_BACKEND" >&2
  exit 1
fi

for model in "${required_models[@]}"; do
  if [[ ! -s "$model" ]]; then
    echo "Missing NPU model: $model" >&2
    exit 1
  fi
done

"$PYTHON_BIN" - <<'PY'
import importlib
import sys

try:
    importlib.import_module("acl")
except Exception as exc:
    print(f"Ascend acl Python module is unavailable: {exc}", file=sys.stderr)
    sys.exit(1)
PY
