#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY=/opt/signlanguage-orangepi/.venv/bin/python
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$PY" -m pip install --no-index --no-deps --target "$ROOT/deps" "$ROOT"/wheels/sherpa_onnx-1.13.8-cp310-cp310-manylinux2014_aarch64.manylinux_2_17_aarch64.whl "$ROOT"/wheels/sherpa_onnx_core-1.13.8-py3-none-manylinux2014_aarch64.whl
"$PY" -B "$ROOT/preflight.py"
