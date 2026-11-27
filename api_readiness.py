"""API-side readiness gate for local NPU providers.

This module only probes the Pangu health endpoint. It never sends a model
request and it has no CPU fallback.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Awaitable, Callable

import httpx


PANGU_READY_URL = os.environ.get(
    "SIGNVERSION2_PANGU_READY_URL",
    "http://127.0.0.1:8001/health/ready",
)
TTS_READY_URL = os.environ.get(
    "SIGNVERSION2_TTS_READY_URL",
    "http://127.0.0.1:8002/health/ready",
)
PANGU_READY_TIMEOUT_SECONDS = float(
    os.environ.get("SIGNVERSION2_PANGU_READY_TIMEOUT_SECONDS", "180")
)
PANGU_READY_POLL_SECONDS = 0.5


async def probe_pangu_ready(
    *,
    url: str = PANGU_READY_URL,
    client_factory: Callable[..., Any] = httpx.AsyncClient,
) -> dict[str, Any]:
    """Return the dependency state without triggering model loading."""
    return await _probe_ready(url=url, client_factory=client_factory)


async def probe_tts_ready(
    *,
    url: str = TTS_READY_URL,
    client_factory: Callable[..., Any] = httpx.AsyncClient,
) -> dict[str, Any]:
    """Return TTS backend readiness without sending a synthesis request."""
    return await _probe_ready(url=url, client_factory=client_factory)


async def _probe_ready(
    *,
    url: str,
    client_factory: Callable[..., Any],
) -> dict[str, Any]:
    timeout = httpx.Timeout(connect=0.5, read=1.0, write=0.5, pool=0.5)
    try:
        async with client_factory(timeout=timeout) as client:
            response = await client.get(url)
        try:
            body = response.json()
        except ValueError:
            body = {"raw": response.text[:240]}
        if not isinstance(body, dict):
            body = {"raw": response.text[:240]}
        return {
            "ready": response.status_code == 200 and body.get("ready") is True,
            "status_code": response.status_code,
            "url": url,
            "state": body.get("state"),
            "backend": body.get("backend"),
            "error": body.get("error") or body.get("load_error"),
        }
    except Exception as exc:
        return {"ready": False, "url": url, "error": str(exc)[:240]}


async def probe_api_dependencies_ready(
    pangu_probe: Callable[[], Awaitable[dict[str, Any]]] = probe_pangu_ready,
    tts_probe: Callable[[], Awaitable[dict[str, Any]]] = probe_tts_ready,
) -> dict[str, Any]:
    """Return API dependency state; readiness requires Pangu and TTS."""
    pangu, tts = await asyncio.gather(pangu_probe(), tts_probe())
    return {
        "ready": pangu.get("ready") is True and tts.get("ready") is True,
        "dependencies": {"pangu": pangu, "tts": tts},
    }


async def wait_for_pangu_ready(
    probe: Callable[[], Awaitable[dict[str, Any]]] = probe_pangu_ready,
    *,
    timeout_seconds: float = PANGU_READY_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Poll Pangu readiness for a bounded startup window."""
    if timeout_seconds < 150.0:
        raise ValueError("Pangu readiness timeout must be at least 150 seconds")
    deadline = time.monotonic() + float(timeout_seconds)
    last: dict[str, Any] = {"ready": False, "state": "unreachable"}
    while True:
        last = await probe()
        if last.get("ready") is True:
            return last
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Pangu readiness timeout: {last}")
        await asyncio.sleep(min(PANGU_READY_POLL_SECONDS, remaining))


async def wait_for_api_dependencies_ready(
    pangu_probe: Callable[[], Awaitable[dict[str, Any]]] = probe_pangu_ready,
    tts_probe: Callable[[], Awaitable[dict[str, Any]]] = probe_tts_ready,
    *,
    timeout_seconds: float = PANGU_READY_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Poll both health endpoints for a bounded API startup window."""
    if timeout_seconds < 150.0:
        raise ValueError("API readiness timeout must be at least 150 seconds")
    deadline = time.monotonic() + float(timeout_seconds)
    last: dict[str, Any] = {
        "ready": False,
        "dependencies": {
            "pangu": {"ready": False, "state": "unreachable"},
            "tts": {"ready": False, "state": "unreachable"},
        },
    }
    while True:
        last = await probe_api_dependencies_ready(pangu_probe, tts_probe)
        if last.get("ready") is True:
            return last
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"API dependency readiness timeout: {last}")
        await asyncio.sleep(min(PANGU_READY_POLL_SECONDS, remaining))
