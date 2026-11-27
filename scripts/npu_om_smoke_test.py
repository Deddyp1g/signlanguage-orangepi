#!/usr/bin/env python3
"""Run one real Ascend OM warmup, even when npu-smi reports Alarm.

This is a diagnostic script only. It bypasses the project's fail-closed
deployment policy deliberately, but it never falls back to CPU inference and
never starts the application service.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from npu_runtime import AscendOmSession  # noqa: E402


def _run_npu_smi(*args: str) -> str:
    completed = subprocess.run(
        ["npu-smi", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=10,
        check=False,
    )
    return completed.stdout.strip()


def _first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else None


def npu_snapshot(device_id: int = 0) -> dict[str, Any]:
    health_raw = _run_npu_smi(
        "info", "-t", "health", "-i", str(device_id), "-c", "0"
    )
    power_raw = _run_npu_smi(
        "info", "-t", "power", "-i", str(device_id), "-c", "0"
    )
    return {
        "health": _first_match(r"Health Status\s*:\s*(.+)", health_raw),
        "error_code": _first_match(r"Error Code\s*:\s*(.+)", health_raw),
        "power": _first_match(r"NPU Real-time Power\(W\)\s*:\s*(.+)", power_raw),
        "health_raw": health_raw,
        "power_raw": power_raw,
    }


def run_smoke_test(model_path: str | Path, *, device_id: int = 0) -> dict[str, Any]:
    model = Path(model_path).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"OM model does not exist: {model}")

    before = npu_snapshot(device_id)
    session = None
    started = time.perf_counter()
    try:
        # Deliberately use AscendOmSession directly. This diagnostic bypasses
        # device_policy's Alarm gate to answer whether ACL/OM can execute.
        session = AscendOmSession(model, device_id=device_id)
        warmup_status = session.warmup()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        result = "pass"
        return {
            "result": result,
            "model": str(model),
            "device_id": device_id,
            "before": before,
            "after": npu_snapshot(device_id),
            "warmup_status": warmup_status,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "result": "fail",
            "model": str(model),
            "device_id": device_id,
            "before": before,
            "after": npu_snapshot(device_id),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_ms": elapsed_ms,
        }
    finally:
        if session is not None:
            session.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "npu_models" / "emotion_resnet18.om",
        help="one OM model to load and warm up",
    )
    parser.add_argument("--device-id", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = run_smoke_test(args.model, device_id=args.device_id)
    except Exception as exc:
        print(json.dumps({"result": "refused", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
