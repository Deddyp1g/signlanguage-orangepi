#!/usr/bin/env bash
set -euo pipefail

# Run the complete Orange Pi acceptance sequence.  Every neural stage is
# executed by Ascend OM/ACL; this script never installs or invokes a CPU model.

APP_DIR="${1:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv/bin/python}"
OM_DIR="${SIGNVERSION2_TFNET_OM_DIR:-$APP_DIR/npu_models/segments/board_om}"
CUSTOM_OP_DIR="$APP_DIR/ascend_ops/tfnet_spectral_conv_gen"
CUSTOM_OPP_ENV="${SIGNVERSION2_CUSTOM_OPP_ENV:-$CUSTOM_OP_DIR/build_out/makepkg/set_env.bash}"
REPORT="${SIGNVERSION2_BENCHMARK_REPORT:-$APP_DIR/reports/tfnet_segmented_custom_vs_standard.json}"

export SIGNVERSION2_REQUIRE_NPU=1
export SIGNVERSION2_USE_NPU=1
export SIGNVERSION2_USE_TFNET_BACKBONE_NPU=1
export SIGNVERSION2_TFNET_BACKEND=segmented
export SIGNVERSION2_TFNET_OM_DIR="$OM_DIR"
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"

cd "$APP_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ ! -f "$CUSTOM_OPP_ENV" ]]; then
  if [[ "${SIGNVERSION2_BUILD_CUSTOM_OP:-1}" != "1" ]]; then
    echo "custom OPP package is missing: $CUSTOM_OPP_ENV" >&2
    exit 2
  fi
  if [[ ! -x "$CUSTOM_OP_DIR/build.sh" ]]; then
    echo "custom operator build script is missing: $CUSTOM_OP_DIR/build.sh" >&2
    exit 2
  fi
  (cd "$CUSTOM_OP_DIR" && bash ./build.sh package)
fi

if [[ ! -f "$CUSTOM_OPP_ENV" ]]; then
  echo "custom OPP build completed without $CUSTOM_OPP_ENV" >&2
  exit 3
fi
# shellcheck disable=SC1090
source "$CUSTOM_OPP_ENV"

bash "$APP_DIR/scripts/convert_tfnet_segments_board.sh" "$APP_DIR"
SIGNVERSION2_APP_DIR="$APP_DIR" SIGNVERSION2_PYTHON="$PYTHON_BIN" \
  bash "$APP_DIR/scripts/check_npu_ready.sh"

"$PYTHON_BIN" "$APP_DIR/tools/board_validate_npu.py"
"$PYTHON_BIN" "$APP_DIR/tools/benchmark_tfnet_segmented_pipeline.py" \
  --repeat 100 --json "$REPORT"
"$PYTHON_BIN" "$APP_DIR/tools/board_validate_pipeline.py"

if [[ "${SIGNVERSION2_HTTP_SMOKE:-0}" == "1" ]]; then
  "$PYTHON_BIN" "$APP_DIR/tools/board_http_smoke.py"
fi

echo "board acceptance passed"
echo "benchmark report: $REPORT"
