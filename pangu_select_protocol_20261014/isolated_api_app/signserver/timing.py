"""Low-overhead stage timing contract for the on-device pipeline."""

from __future__ import annotations

import time
from typing import Any


TIMING_SCHEMA = "signversion2.stage_timing.v1"


def ensure_timing(value: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a mutable timing map with a versioned schema marker."""
    timings = value if isinstance(value, dict) else {}
    timings.setdefault("schema", TIMING_SCHEMA)
    return timings


def mark_timing(timings: dict[str, Any], name: str, started: float) -> float:
    """Record elapsed wall time in milliseconds and return it."""
    elapsed = round(max(0.0, (time.perf_counter() - started) * 1000.0), 3)
    timings[name] = elapsed
    return elapsed
