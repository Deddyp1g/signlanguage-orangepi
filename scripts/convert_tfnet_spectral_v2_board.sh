#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper for the two spectral branches.  The complete
# four-stage deployment is handled by convert_tfnet_segments_board.sh.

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

command -v "${ATC_BIN}" >/dev/null 2>&1 || { echo "atc not found" >&2; exit 127; }

CUSTOM_OPP_ENV="${SIGNVERSION2_CUSTOM_OPP_ENV:-${ROOT_DIR}/ascend_ops/tfnet_spectral_conv_gen/build_out/makepkg/set_env.bash}"
for env_file in "${CUSTOM_OPP_ENV}" /usr/local/Ascend/opp/vendors/customize/bin/set_env.bash; do
  if [[ -f "${env_file}" ]]; then
    # shellcheck disable=SC1090
    source "${env_file}"
    break
  fi
done

MODEL_DIR="${ROOT_DIR}/npu_models"
OUT_DIR="${MODEL_DIR}/board_om"
SEGMENT_DIR="${SIGNVERSION2_SEGMENT_DIR:-${MODEL_DIR}/segments}"
STANDARD_ONNX="${SIGNVERSION2_STANDARD_SPECTRAL_ONNX:-${SEGMENT_DIR}/tfnet_temporal_spectral_64.onnx}"
CUSTOM_ONNX="${MODEL_DIR}/tfnet_temporal_spectral_v2_custom.onnx"
CUSTOM_ONNX="${SIGNVERSION2_CUSTOM_SPECTRAL_ONNX:-${CUSTOM_ONNX}}"

if [[ ! -s "${STANDARD_ONNX}" ]]; then
  echo "missing standard spectral branch: ${STANDARD_ONNX}" >&2
  exit 2
fi
if [[ ! -s "${CUSTOM_ONNX}" ]]; then
  echo "missing custom spectral branch: ${CUSTOM_ONNX}" >&2
  exit 2
fi

mkdir -p "${OUT_DIR}"

"${ATC_BIN}" --model="${STANDARD_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_spectral_64" \
  --input_shape="frame_features:1,512,64" --soc_version="${SOC_VERSION}"

"${ATC_BIN}" --model="${CUSTOM_ONNX}" \
  --framework=5 --output="${OUT_DIR}/tfnet_temporal_spectral_v2_custom" \
  --input_shape="frame_features:1,512,64" --soc_version="${SOC_VERSION}"

echo "converted standard=${OUT_DIR}/tfnet_temporal_spectral_64.om"
echo "converted custom=${OUT_DIR}/tfnet_temporal_spectral_v2_custom.om"
echo "set SIGNVERSION2_TFNET_BACKEND=segmented before launching the service"
