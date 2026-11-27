#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

if [[ "$(id -u)" -eq 0 ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

PORT="$($PYTHON_BIN -c 'from candidate_config import load_config; print(load_config().port)')"
MODEL_DIR="$($PYTHON_BIN -c 'from candidate_config import load_config; print(load_config().model_dir)')"
THREADS="$($PYTHON_BIN -c 'from candidate_config import load_config; print(load_config().threads)')"
SID="$($PYTHON_BIN -c 'from candidate_config import load_config; print(load_config().sid)')"

mkdir -p "$ROOT/evidence"
exec "$PYTHON_BIN" -B "$ROOT/api.py" --port "$PORT" --threads "$THREADS" --sid "$SID" --model-dir "$MODEL_DIR"
