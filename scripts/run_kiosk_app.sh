#!/usr/bin/env bash
set -euo pipefail

: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

APP_DIR="${SIGNVERSION2_APP_DIR:-/opt/signlanguage-orangepi}"
PYTHON_BIN="${SIGNVERSION2_PYTHON:-$APP_DIR/.venv/bin/python}"
HOST="127.0.0.1"
PORT="${SIGNVERSION2_PORT:-5002}"
URL="http://${HOST}:${PORT}/"
LOG_FILE="${APP_DIR}/temp/kiosk_app.log"
MANAGE_API="${SIGNVERSION2_MANAGE_API:-1}"

cd "$APP_DIR"
mkdir -p "$APP_DIR/temp"

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ -r /etc/signversion2/credentials.env ]]; then
  set -a
  # shellcheck disable=SC1091
  source /etc/signversion2/credentials.env
  set +a
fi

export SIGNVERSION2_TFNET_BACKEND="${SIGNVERSION2_TFNET_BACKEND:-segmented}"
export SIGNVERSION2_TFNET_OM_DIR="${SIGNVERSION2_TFNET_OM_DIR:-$APP_DIR/npu_models/segments/board_om}"
export SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM="${SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM:-$SIGNVERSION2_TFNET_OM_DIR/tfnet_temporal_spectral_64.om}"

if [[ "${SIGNVERSION2_USE_NPU:-1}" != "1" || "${SIGNVERSION2_REQUIRE_NPU:-1}" != "1" || "${SIGNVERSION2_USE_TFNET_BACKBONE_NPU:-1}" != "1" ]]; then
  echo "NPU fail-closed gate rejected non-NPU or non-strict configuration" >&2
  exit 1
fi

CHECK_SCRIPT="$APP_DIR/scripts/check_npu_ready.sh"
if [[ ! -x "$CHECK_SCRIPT" ]]; then
  echo "NPU readiness check is missing or not executable: $CHECK_SCRIPT" >&2
  exit 1
fi
SIGNVERSION2_APP_DIR="$APP_DIR" SIGNVERSION2_PYTHON="$PYTHON_BIN" "$CHECK_SCRIPT"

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

if [[ -f "$APP_DIR/npu_models/emotion_resnet18.om" || -f "$APP_DIR/npu_models/yolov8n_face.om" ]]; then
  export SIGNVERSION2_USE_NPU="${SIGNVERSION2_USE_NPU:-1}"
fi
if [[ -f "$APP_DIR/npu_models/emotion_resnet18.om" ]]; then
  export SIGNVERSION2_EMOTION_OM="${SIGNVERSION2_EMOTION_OM:-$APP_DIR/npu_models/emotion_resnet18.om}"
fi
if [[ -f "$APP_DIR/npu_models/yolov8n_face.om" ]]; then
  export SIGNVERSION2_YOLO_OM="${SIGNVERSION2_YOLO_OM:-$APP_DIR/npu_models/yolov8n_face.om}"
fi
if [[ -f "$APP_DIR/npu_models/tfnet_backbone_64.om" ]]; then
  export SIGNVERSION2_USE_TFNET_BACKBONE_NPU="${SIGNVERSION2_USE_TFNET_BACKBONE_NPU:-1}"
  export SIGNVERSION2_TFNET_BACKBONE_TEMP="${SIGNVERSION2_TFNET_BACKBONE_TEMP:-64}"
  export SIGNVERSION2_TFNET_BACKBONE_OM="${SIGNVERSION2_TFNET_BACKBONE_OM:-$APP_DIR/npu_models/tfnet_backbone_64.om}"
fi

if [[ "$MANAGE_API" == "1" ]] && ! pgrep -f "$PYTHON_BIN -m signserver.main" >/dev/null 2>&1; then
  echo "Starting signversion2 app, log: $LOG_FILE"
  "$PYTHON_BIN" -m signserver.main >"$LOG_FILE" 2>&1 &
fi

echo "Waiting for $URL"
for _ in $(seq 1 90); do
  if "$PYTHON_BIN" - "$URL" <<'PY' >/dev/null 2>&1
import sys
from urllib.request import urlopen
urlopen(sys.argv[1], timeout=1).read(1)
PY
  then
    break
  fi
  sleep 1
done

BROWSER=""
for candidate in chromium-browser chromium google-chrome; do
  if command -v "$candidate" >/dev/null 2>&1; then
    BROWSER="$candidate"
    break
  fi
done

if [[ -n "$BROWSER" ]]; then
  if command -v openbox >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]] && ! pgrep -x openbox >/dev/null 2>&1; then
    openbox >/tmp/signversion2-openbox.log 2>&1 &
  fi
  if command -v unclutter >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]] && ! pgrep -x unclutter >/dev/null 2>&1; then
    unclutter -idle 1 -root >/tmp/signversion2-unclutter.log 2>&1 &
  fi

  BROWSER_ARGS=(
    --kiosk "$URL"
    --start-fullscreen
    --no-first-run
    --disable-infobars
    --disable-session-crashed-bubble
    --disable-features=TranslateUI
    --use-fake-ui-for-media-stream
    --autoplay-policy=no-user-gesture-required
    --unsafely-treat-insecure-origin-as-secure="$URL"
  )
  if [[ "$(id -u)" == "0" ]]; then
    BROWSER_ARGS=(--no-sandbox "${BROWSER_ARGS[@]}")
  fi

  exec "$BROWSER" "${BROWSER_ARGS[@]}"
fi

if command -v firefox >/dev/null 2>&1; then
  exec firefox --kiosk "$URL"
fi

if command -v xdg-open >/dev/null 2>&1; then
  exec xdg-open "$URL"
fi

cat >&2 <<EOF
No browser command was found.
Install Chromium or Firefox, then run again:
  scripts/run_kiosk_app.sh

App is running at:
  $URL
EOF
exit 127
