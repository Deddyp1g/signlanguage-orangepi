#!/usr/bin/env bash
set -euo pipefail

: "${LD_LIBRARY_PATH:=}"
: "${PYTHONPATH:=}"

APP_DIR="${SIGNVERSION2_APP_DIR:-/opt/signlanguage-orangepi}"
cd "$APP_DIR"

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

python3 /opt/signlanguage-orangepi/device_realtime.py "$@"
