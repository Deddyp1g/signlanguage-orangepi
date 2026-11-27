#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <model.onnx> <output_without_suffix> <input_shape> [soc_version]"
  echo "Example: $0 npu_models/emotion_resnet18.onnx npu_models/emotion_resnet18 'images:1,3,224,224' Ascend310B1"
  exit 2
fi

MODEL_PATH="$1"
OUTPUT_PREFIX="$2"
INPUT_SHAPE="$3"
SOC_VERSION="${4:-Ascend310B1}"

if ! command -v atc >/dev/null 2>&1; then
  for env_file in \
    /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [[ -f "$env_file" ]]; then
      # shellcheck disable=SC1090
      source "$env_file"
      break
    fi
  done
fi

if ! command -v atc >/dev/null 2>&1; then
  echo "atc not found. Install Ascend CANN Toolkit, then source its set_env.sh." >&2
  exit 127
fi

atc \
  --model="$MODEL_PATH" \
  --framework=5 \
  --output="$OUTPUT_PREFIX" \
  --input_shape="$INPUT_SHAPE" \
  --soc_version="$SOC_VERSION"

echo "converted: ${OUTPUT_PREFIX}.om"
