#!/usr/bin/env bash
set -euo pipefail

# Convert the complete segmented TFNET graph on the Ascend board.
# The custom spectral graph must be installed together with the custom OPP
# package before this script is executed.

ROOT_DIR="${1:-/opt/signversion2}"
SOC_VERSION="${SOC_VERSION:-Ascend310B1}"
ATC_BIN="${ATC_BIN:-atc}"

if ! command -v "${ATC_BIN}" >/dev/null 2>&1; then
  for env_file in \
    /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh; do
    if [[ -f "${env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${env_file}"
      break
    fi
  done
fi

command -v "${ATC_BIN}" >/dev/null 2>&1 || {
  echo "atc not found" >&2
  exit 127
}

CUSTOM_OPP_ENV="${SIGNVERSION2_CUSTOM_OPP_ENV:-${ROOT_DIR}/ascend_ops/tfnet_spectral_conv_gen/build_out/makepkg/set_env.bash}"
for env_file in \
  "${CUSTOM_OPP_ENV}" \
  /usr/local/Ascend/opp/vendors/customize/bin/set_env.bash; do
  if [[ -f "${env_file}" ]]; then
    # shellcheck disable=SC1090
    source "${env_file}"
    break
  fi
done

if [[ -z "${ASCEND_CUSTOM_OPP_PATH:-}" && ! -d /usr/local/Ascend/opp/vendors/customize ]]; then
  echo "custom OPP environment is unavailable; source build_out/makepkg/set_env.bash or set ASCEND_CUSTOM_OPP_PATH" >&2
  exit 126
fi

MODEL_DIR="${ROOT_DIR}/npu_models"
SEGMENT_DIR="${SIGNVERSION2_SEGMENT_DIR:-${MODEL_DIR}/segments}"
OUT_DIR="${SIGNVERSION2_TFNET_OM_DIR:-${SEGMENT_DIR}/board_om}"
NORMAL_ONNX="${SIGNVERSION2_NORMAL_TEMPORAL_ONNX:-${SEGMENT_DIR}/tfnet_temporal_normal_64.onnx}"
STANDARD_ONNX="${SIGNVERSION2_STANDARD_SPECTRAL_ONNX:-${SEGMENT_DIR}/tfnet_temporal_spectral_64.onnx}"
CUSTOM_ONNX="${SIGNVERSION2_CUSTOM_SPECTRAL_ONNX:-${MODEL_DIR}/tfnet_temporal_spectral_v2_custom.onnx}"
FUSION_ONNX="${SIGNVERSION2_FUSION_ONNX:-${SEGMENT_DIR}/tfnet_temporal_fusion_64.onnx}"

for model in "${NORMAL_ONNX}" "${STANDARD_ONNX}" "${CUSTOM_ONNX}" "${FUSION_ONNX}"; do
  if [[ ! -s "${model}" ]]; then
    echo "missing segmented ONNX: ${model}" >&2
    exit 2
  fi
done

mkdir -p "${OUT_DIR}"

"${ATC_BIN}" --model="${NORMAL_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_normal_64" \
  --input_shape="frame_features:1,512,64" --soc_version="${SOC_VERSION}"

"${ATC_BIN}" --model="${STANDARD_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_spectral_64" \
  --input_shape="frame_features:1,512,64" --soc_version="${SOC_VERSION}"

"${ATC_BIN}" --model="${CUSTOM_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_spectral_v2_custom" \
  --input_shape="frame_features:1,512,64" --soc_version="${SOC_VERSION}"

"${ATC_BIN}" --model="${FUSION_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_fusion_64" \
  --input_shape="normal_encoded:1,13,1024;spectral_encoded:1,13,1024" \
  --soc_version="${SOC_VERSION}"

export SIGNVERSION2_TFNET_BACKEND=segmented
echo "export SIGNVERSION2_TFNET_BACKEND=segmented"
echo "converted normal=${OUT_DIR}/tfnet_temporal_normal_64.om"
echo "converted standard_spectral=${OUT_DIR}/tfnet_temporal_spectral_64.om"
echo "converted custom_spectral=${OUT_DIR}/tfnet_temporal_spectral_v2_custom.om"
echo "converted fusion=${OUT_DIR}/tfnet_temporal_fusion_64.om"
