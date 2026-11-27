#!/usr/bin/env bash
set -Eeuo pipefail

: "${PYTHONPATH:=}"
: "${LD_LIBRARY_PATH:=}"

SERVICE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SERVICE_DIR}/.." && pwd)"
PYTHON="${PROJECT_DIR}/.venv/bin/python"
CANN_ENV="/opt/signlanguage-orangepi/cann-8.2.RC1/ascend-toolkit/set_env.sh"
PYACL_SITE_PACKAGES="/opt/signlanguage-orangepi/cann-8.2.RC1/ascend-toolkit/latest/python/site-packages"

if [[ ! -r "${CANN_ENV}" ]]; then
    printf 'CANN environment script not found: %s\n' "${CANN_ENV}" >&2
    exit 1
fi
if [[ ! -x "${PYTHON}" ]]; then
    printf 'Project virtualenv Python not found: %s\n' "${PYTHON}" >&2
    exit 1
fi
if [[ ! -d "${PYACL_SITE_PACKAGES}" ]]; then
    printf 'pyACL site-packages not found: %s\n' "${PYACL_SITE_PACKAGES}" >&2
    exit 1
fi

# CANN variables are scoped to this process; do not modify machine-wide PATH.
source "${CANN_ENV}"
BACKEND_ROOT="${PROJECT_DIR}/tts_backend_step1"
export PYTHONPATH="${PYACL_SITE_PACKAGES}:${BACKEND_ROOT}/text_deps:${BACKEND_ROOT}:${SERVICE_DIR}:${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${SERVICE_DIR}"
"${PYTHON}" -c 'import acl'
exec "${PYTHON}" -m uvicorn tts_npu_server:app \
    --host "${SIGNVERSION2_TTS_HOST:-127.0.0.1}" \
    --port "${SIGNVERSION2_TTS_PORT:-8002}" \
    --workers 1
