#!/usr/bin/env bash
set -euo pipefail
: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"
project_dir=/opt/signlanguage-orangepi
api_dir="$project_dir/pangu_select_protocol_20261014/isolated_api_app"
if [[ -r /etc/signversion2/credentials.env ]]; then
  set -a
  source /etc/signversion2/credentials.env
  set +a
fi
export SIGNVERSION2_APP_DIR="$project_dir"
export SIGNVERSION2_PORT=5003
export SIGNVERSION2_HOST=127.0.0.1
export SIGNVERSION2_DATA_DIR="$project_dir/pangu_select_protocol_20261014/isolated_runtime/api_runtime"
export SIGNVERSION2_ASSET_DIR="$project_dir"
export SIGNVERSION2_USE_NPU=1
export SIGNVERSION2_REQUIRE_NPU=1
export SIGNVERSION2_USE_TFNET_BACKBONE_NPU=1
export SIGNVERSION2_TFNET_BACKBONE_TEMP=64
export SIGNVERSION2_TFNET_BACKEND=segmented
export SIGNVERSION2_TFNET_OM_DIR="$project_dir/npu_models/segments/board_om"
export SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM="$SIGNVERSION2_TFNET_OM_DIR/tfnet_temporal_spectral_64.om"
export SIGNVERSION2_EMOTION_OM="$project_dir/npu_models/emotion_resnet18.om"
export SIGNVERSION2_YOLO_OM="$project_dir/npu_models/yolov8n_face.om"
export SIGNVERSION2_REWRITE_PROVIDER=local
export SIGNVERSION2_LOCAL_REWRITE_PROTOCOL=select_v1
export SIGNVERSION2_REWRITE_TIMEOUT=5
export SIGNVERSION2_LOCAL_LLM_URL=http://127.0.0.1:8003/v1
export SIGNVERSION2_LOCAL_LLM_MODEL=openPangu-Embedded-1B-V1.1
export SIGNVERSION2_PANGU_READY_URL=http://127.0.0.1:8003/health/ready
export SIGNVERSION2_PANGU_READY_TIMEOUT_SECONDS=180
export SIGNVERSION2_TTS_PROVIDER=local
export SIGNVERSION2_LOCAL_TTS_URL=http://127.0.0.1:18013/v1
export SIGNVERSION2_TTS_READY_URL=http://127.0.0.1:18013/health/ready
export SIGNVERSION2_LOCAL_TTS_MODEL=vits-piper-zh_CN-xiao_ya-medium-int8
export SIGNVERSION2_LOCAL_TTS_RESPONSE_FORMAT=wav
export SIGNVERSION2_TTS_TIMEOUT=15
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$api_dir:$project_dir/pangu_select_protocol_20261014/isolated_runtime:$project_dir:$PYTHONPATH"
cd "$project_dir"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
"$project_dir/scripts/check_npu_ready.sh"
"$project_dir/scripts/check_api_dependencies_ready.sh"
cd "$api_dir"
exec "$project_dir/.venv/bin/python" -B -m signserver.main
