#!/usr/bin/env bash
set -Eeuo pipefail

# Readiness GETs do not load the lazy backend; this script has one model POST.
umask 077

PANGU_READY_URL="${SIGNVERSION2_PANGU_READY_URL:-http://127.0.0.1:8001/health/ready}"
TTS_LIVE_URL="${SIGNVERSION2_TTS_LIVE_URL:-http://127.0.0.1:8002/health}"
TTS_WARMUP_URL="${SIGNVERSION2_TTS_WARMUP_URL:-http://127.0.0.1:8002/v1/audio/speech}"
TIMEOUT_SECONDS="${SIGNVERSION2_TTS_WARMUP_TIMEOUT_SECONDS:-420}"
POLL_SECONDS="${SIGNVERSION2_TTS_WARMUP_POLL_SECONDS:-1}"
REQUEST_TIMEOUT_SECONDS="${SIGNVERSION2_TTS_WARMUP_REQUEST_TIMEOUT_SECONDS:-180}"
STATE_DIR="${SIGNVERSION2_TTS_WARMUP_STATE_DIR:-/var/lib/signversion2/tts-warmup}"
PYTHON_BIN="${SIGNVERSION2_TTS_WARMUP_PYTHON:-$(command -v python3 || true)}"
CURL_BIN="${SIGNVERSION2_TTS_WARMUP_CURL:-$(command -v curl || true)}"

fail() {
    printf 'TTS NPU startup warmup failed: %s\n' "$*" >&2
    exit 1
}

[[ "$TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || fail "invalid timeout: $TIMEOUT_SECONDS"
[[ "$REQUEST_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || fail "invalid request timeout: $REQUEST_TIMEOUT_SECONDS"
[[ -n "$PYTHON_BIN" && -x "$PYTHON_BIN" ]] || fail "python3 is unavailable"
[[ -n "$CURL_BIN" && -x "$CURL_BIN" ]] || fail "curl is unavailable"

mkdir -p "$STATE_DIR"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/signversion2-tts-warmup.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

DEADLINE=$(( $(date +%s) + TIMEOUT_SECONDS ))
PROBE_BODY="$TMP_DIR/probe.body"

remaining_seconds() {
    local remaining
    remaining=$(( DEADLINE - $(date +%s) ))
    if (( remaining < 1 )); then
        remaining=1
    fi
    printf '%s' "$remaining"
}

probe_http() {
    local url="$1"
    local output="$2"
    local status
    status="$("$CURL_BIN" --silent --show-error --connect-timeout 1 \
        --max-time "$(remaining_seconds)" --output "$output" \
        --write-out '%{http_code}' "$url" 2>/dev/null || true)"
    printf '%s' "$status"
}

printf 'Waiting for Pangu readiness before touching the TTS backend...\n'
while (( $(date +%s) < DEADLINE )); do
    status="$(probe_http "$PANGU_READY_URL" "$PROBE_BODY")"
    if "$PYTHON_BIN" - "$status" "$PROBE_BODY" <<'PY'
import json
import sys

try:
    status = int(sys.argv[1])
    with open(sys.argv[2], encoding="utf-8") as stream:
        body = json.load(stream)
except (OSError, ValueError, TypeError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if status == 200 and isinstance(body, dict) and body.get("ready") is True else 1)
PY
    then
        break
    fi
    sleep "$POLL_SECONDS"
done
(( $(date +%s) < DEADLINE )) || fail "Pangu readiness timed out: $PANGU_READY_URL"

printf 'Waiting for the TTS HTTP process to become live...\n'
while (( $(date +%s) < DEADLINE )); do
    status="$(probe_http "$TTS_LIVE_URL" "$PROBE_BODY")"
    if [[ "$status" == "200" ]]; then
        break
    fi
    sleep "$POLL_SECONDS"
done
(( $(date +%s) < DEADLINE )) || fail "TTS live probe timed out: $TTS_LIVE_URL"

# Keep the startup probe short so stochastic speech-token decoding has ample
# room to emit EOS before the board-side 128-token limit. Callers may provide
# a longer phrase explicitly when they are testing that exact text.
WARMUP_NONCE="$(date +%s)-$$-${RANDOM}"
WARMUP_TEXT="${SIGNVERSION2_TTS_WARMUP_TEXT:-你好。}"
[[ -n "$WARMUP_TEXT" ]] || fail "TTS warmup text is empty"
PAYLOAD="$TMP_DIR/request.json"
HEADERS="$TMP_DIR/response.headers"
AUDIO="$TMP_DIR/response.audio"
POST_ERROR="$TMP_DIR/post.error"

"$PYTHON_BIN" - "$WARMUP_TEXT" "$PAYLOAD" <<'PY'
import json
import sys

text, path = sys.argv[1:]
with open(path, "w", encoding="utf-8") as stream:
    json.dump({
        "input": text,
        "emotion": "中性",
        "voice": "default",
        "response_format": "wav",
    }, stream, ensure_ascii=False, separators=(",", ":"))
PY

printf 'Issuing the single bounded TTS NPU warmup POST...\n'
POST_TIMEOUT="$(remaining_seconds)"
if (( POST_TIMEOUT > REQUEST_TIMEOUT_SECONDS )); then
    POST_TIMEOUT="$REQUEST_TIMEOUT_SECONDS"
fi
POST_STATUS="$("$CURL_BIN" --silent --show-error --connect-timeout 1 \
    --max-time "$POST_TIMEOUT" --request POST \
    --header 'Content-Type: application/json' \
    --header 'Cache-Control: no-cache, no-store' \
    --header "X-Signversion2-Warmup: startup-npu-${WARMUP_NONCE}" \
    --data-binary "@$PAYLOAD" --dump-header "$HEADERS" \
    --output "$AUDIO" --write-out '%{http_code}' "$TTS_WARMUP_URL" \
    2>"$POST_ERROR" || true)"
[[ "$POST_STATUS" == "200" ]] || fail "TTS warmup POST returned HTTP ${POST_STATUS:-000}: $(tr '\n' ' ' < "$POST_ERROR" | cut -c1-240)"

# Bind the response to the exact short text submitted in this request. The
# nonce remains in the no-cache probe header and the receipt digest check
# rejects reuse of an earlier successful response.
"$PYTHON_BIN" - "$HEADERS" "$AUDIO" "$PAYLOAD" "$STATE_DIR" <<'PY'
import base64
import hashlib
import io
import json
import os
import sys
import tempfile
from http.client import parse_headers
from pathlib import Path

headers_path, audio_path, payload_path, state_dir = map(Path, sys.argv[1:])
raw_headers = headers_path.read_bytes()
if raw_headers.startswith(b"HTTP/"):
    _, header_block = raw_headers.split(b"\r\n", 1)
else:
    header_block = raw_headers
headers = parse_headers(io.BytesIO(header_block))
receipt_header = headers.get("X-TTS-Receipt")
encoding = headers.get("X-TTS-Receipt-Encoding", "")
if not receipt_header or "base64" not in encoding.lower():
    raise SystemExit("TTS response has no base64 receipt header")
try:
    receipt_bytes = base64.b64decode(receipt_header, validate=True)
    receipt = json.loads(receipt_bytes.decode("utf-8"))
except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
    raise SystemExit(f"invalid TTS receipt: {exc}") from exc
if not isinstance(receipt, dict):
    raise SystemExit("TTS receipt must be a JSON object")

for key, expected in {
    "full_tts": True,
    "npu_only": True,
    "model_forward_on_cpu": False,
    "eos": True,
}.items():
    if receipt.get(key) is not expected:
        raise SystemExit(f"TTS receipt {key} is not {expected!r}")

audio = audio_path.read_bytes()
if not audio:
    raise SystemExit("TTS warmup returned empty audio")
audio_sha = hashlib.sha256(audio).hexdigest()
receipt_audio_sha = receipt.get("audio_sha256")
if receipt_audio_sha is None and isinstance(receipt.get("audio"), dict):
    receipt_audio_sha = receipt["audio"].get("sha256")
if receipt_audio_sha != audio_sha:
    raise SystemExit("TTS receipt audio SHA does not match HTTP body")

request = json.loads(payload_path.read_text(encoding="utf-8"))
request_text_sha = hashlib.sha256(request["input"].encode("utf-8")).hexdigest()
if receipt.get("text_sha256") != request_text_sha:
    raise SystemExit("TTS receipt is stale or was not produced for this request")

canonical_receipt = json.dumps(
    receipt, ensure_ascii=False, separators=(",", ":"), sort_keys=True
).encode("utf-8")
receipt_digest = hashlib.sha256(canonical_receipt).hexdigest()
last_success = state_dir / "last-success.json"
if last_success.exists():
    try:
        previous = json.loads(last_success.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot verify previous warmup receipt: {exc}") from exc
    if previous.get("receipt_digest") == receipt_digest:
        raise SystemExit("TTS receipt repeated; refusing to treat cache as a new forward")

report = {
    "audio_sha256": audio_sha,
    "audio_bytes": len(audio),
    "receipt_digest": receipt_digest,
    "receipt": receipt,
    "request_text_sha256": request_text_sha,
}
state_dir.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(
    "w", encoding="utf-8", dir=state_dir, prefix="last-success.", suffix=".tmp", delete=False
) as stream:
    json.dump(report, stream, ensure_ascii=False, separators=(",", ":"))
    stream.flush()
    os.fsync(stream.fileno())
    temporary = Path(stream.name)
os.replace(temporary, last_success)
PY

printf 'TTS NPU startup warmup passed; receipt and audio hashes are fresh.\n'
