#!/usr/bin/env bash
set -euo pipefail
: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

project_dir=/opt/signlanguage-orangepi
candidate_dir="$project_dir/pangu_select_protocol_20261014/isolated_runtime"
python_bin="$project_dir/.venv_pangu_atb_20261007/bin/python"
cann_dir=/opt/signlanguage-orangepi/cann-8.2.RC1/ascend-toolkit
nnal_dir="$project_dir/nnal_runtime_8.2.RC1/atb"
atb_dir="$project_dir/third_party/official/atb_models_2.2T10"
export PATH="$(dirname "$python_bin"):$PATH"

source "$cann_dir/set_env.sh"
set +u
source "$nnal_dir/set_env.sh" --cxx_abi=0
set -u
source "$atb_dir/set_env.sh"
export SIGNVERSION2_ROOT="$project_dir"
export PANGU_MODEL_PATH="$project_dir/models/llm/pangu_runtime"
export PANGU_ATB_HOME="$atb_dir"
export PANGU_NNAL_HOME="$project_dir/nnal_runtime_8.2.RC1"
export PANGU_MAX_POSITION_EMBEDDINGS=4096
export PANGU_GENERATION_REPORT_PATH="$candidate_dir/pangu_generation_last.json"
export PANGU_STARTUP_WARMUP_TIMEOUT_SECONDS=180
export SIGNVERSION2_NPU_LOCK_TIMEOUT=240
export PANGU_SHORT_ALLOW_REORDER=1
export PANGU_SELECT_SAFE_ELIGIBILITY=1
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$candidate_dir:$project_dir:$PYTHONPATH"
cd "$candidate_dir"
exec "$python_bin" -m uvicorn pangu_npu_server:app --host 127.0.0.1 --port 8003 --workers 1
