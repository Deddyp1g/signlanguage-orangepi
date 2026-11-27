#!/usr/bin/env bash
set -euo pipefail

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/signversion2-runtime}"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

if pgrep -x Xorg >/dev/null 2>&1; then
  exec /opt/signlanguage-orangepi/scripts/run_kiosk_app.sh
fi

exec xinit /opt/signlanguage-orangepi/scripts/run_kiosk_app.sh -- "$DISPLAY" -nolisten tcp vt7
