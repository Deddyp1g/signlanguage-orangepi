"""Fail-closed local TTS endpoint for an Ascend-NPU backend.

This module is an adapter boundary, not a CPU synthesizer.  A backend must
provide ``synthesize`` and explicitly report ``npu_only=True``.  Until a
board-tested acoustic/vocoder implementation is configured, the endpoint
returns 503 instead of generating placeholder or CPU audio.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response


MAX_TEXT_CHARS = 256
SUPPORTED_FORMATS = {"mp3", "wav"}


class TtsBackend(Protocol):
    def status(self) -> dict[str, Any]: ...

    def synthesize(self, text: str, *, emotion: str, voice: str, response_format: str) -> bytes: ...


@dataclass(frozen=True)
class TtsRuntimeConfig:
    model_name: str = "local-tts-npu"
    backend_spec: str = ""
    device_id: int = 0

    @classmethod
    def from_env(cls) -> "TtsRuntimeConfig":
        return cls(
            model_name=os.environ.get("SIGNVERSION2_TTS_MODEL", "local-tts-npu"),
            backend_spec=os.environ.get("SIGNVERSION2_TTS_BACKEND", ""),
            device_id=int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0]),
        )


class NpuTtsRuntime:
    """Load a configured backend once and expose an auditable status."""

    def __init__(self, config: TtsRuntimeConfig, backend: TtsBackend | None = None):
        self.config = config
        self.backend = backend
        self.load_error: str | None = None
        self._load_lock: asyncio.Lock | None = None

    def status(self) -> dict[str, Any]:
        backend_status = self.backend.status() if self.backend is not None else {}
        ready = bool(self.backend is not None and backend_status.get("ready"))
        return {
            "ready": ready,
            "backend": backend_status.get("backend", "unconfigured"),
            "device": backend_status.get("device", "Ascend310B1"),
            "device_id": self.config.device_id,
            "npu_only": True,
            "load_error": self.load_error,
            "missing": [] if self.backend is not None else ["NPU TTS backend"],
            **{key: value for key, value in backend_status.items() if key not in {"ready"}},
        }

    def _load_sync(self) -> None:
        if self.backend is not None:
            return
        if not self.config.backend_spec:
            raise RuntimeError("未配置 SIGNVERSION2_TTS_BACKEND；拒绝 CPU 或占位音频回退")
        module_name, separator, attribute = self.config.backend_spec.partition(":")
        if not separator or not module_name or not attribute:
            raise RuntimeError("TTS backend spec 必须为 module:factory")
        factory = getattr(importlib.import_module(module_name), attribute)
        backend = factory(self.config)
        status = backend.status()
        if status.get("npu_only") is not True:
            raise RuntimeError("TTS 后端未声明 npu_only=true")
        if not status.get("ready"):
            raise RuntimeError("TTS NPU 后端未就绪")
        self.backend = backend

    async def load(self) -> None:
        if self.backend is not None:
            return
        if self._load_lock is None:
            self._load_lock = asyncio.Lock()
        async with self._load_lock:
            if self.backend is not None:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.load_error = None
            except Exception as exc:
                self.load_error = str(exc)
                raise

    async def synthesize(self, text: str, *, emotion: str, voice: str, response_format: str) -> bytes:
        await self.load()
        assert self.backend is not None
        started = time.perf_counter()
        audio = await asyncio.to_thread(
            self.backend.synthesize,
            text,
            emotion=emotion,
            voice=voice,
            response_format=response_format,
        )
        if not isinstance(audio, bytes) or not audio:
            raise RuntimeError("TTS NPU 后端返回空音频")
        return audio


def _request_text(payload: Any) -> tuple[str, str, str, str]:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="请求必须是 JSON 对象")
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400, detail="input 必须是 1-256 字符")
    response_format = payload.get("response_format", "mp3")
    if response_format not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail="仅支持 mp3 或 wav")
    emotion = payload.get("emotion", "中性")
    voice = payload.get("voice", "default")
    if not isinstance(emotion, str) or not isinstance(voice, str):
        raise HTTPException(status_code=400, detail="emotion 和 voice 必须是字符串")
    return text.strip(), emotion[:32], voice[:64], response_format


def create_app(runtime: NpuTtsRuntime | None = None) -> FastAPI:
    runtime = runtime or NpuTtsRuntime(TtsRuntimeConfig.from_env())
    app = FastAPI(title="signversion2 local TTS NPU service")

    @app.get("/health")
    async def health():
        return runtime.status()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": runtime.config.model_name, "object": "model", "owned_by": "local-npu"}]}

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="请求必须是 JSON") from exc
        text, emotion, voice, response_format = _request_text(payload)
        try:
            audio = await runtime.synthesize(text, emotion=emotion, voice=voice, response_format=response_format)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"detail": {"message": "TTS NPU 推理不可用", "error": str(exc)[:240], "npu_only": True}},
            )
        media_type = "audio/mpeg" if response_format == "mp3" else "audio/wav"
        return Response(content=audio, media_type=media_type)

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("tts_npu_server:app", host="127.0.0.1", port=8002, workers=1)
