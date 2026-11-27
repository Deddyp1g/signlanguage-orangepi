"""Fail-closed local TTS endpoint for an Ascend-NPU backend.

This module is an adapter boundary, not a CPU synthesizer.  Backend status
controls the existing readiness gate; each successful synthesis also needs a
fresh, complete NPU receipt.  Until a board-tested acoustic/vocoder
implementation is configured, the endpoint returns 503 instead of generating
placeholder or CPU audio.
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import importlib
import json
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response


MAX_TEXT_CHARS = 256
MAX_EMOTION_CHARS = 32
MAX_VOICE_CHARS = 64
SUPPORTED_FORMATS = {"mp3", "wav"}
RECEIPT_SCHEMA = "cosyvoice.npu_receipt.v1"
_STAGE_ROLES = frozenset(
    {
        "text_encoder",
        "lm_prefill",
        "lm_decode",
        "lm_head",
        "flow_front",
        "length_regulator",
        "speaker_projection",
        "flow_estimator",
        "hift",
    }
)
_BACKEND_RECEIPT_FIELDS = {
    "model_emotion",
    "instruction",
    "full_tts",
    "quality_validated",
    "npu_only",
    "model_forward_on_cpu",
    "stages",
    "speech_token_count",
    "eos",
    "flow_mel_frames",
    "audio",
}
_STAGE_FIELDS = {
    "role",
    "om_path",
    "om_sha256",
    "device",
    "device_id",
    "call_count",
    "latency_ms",
    "per_call_latency_ms",
    "inputs",
    "outputs",
}
_TENSOR_FIELDS = {"index", "shape", "dtype", "finite", "sha256"}
_AUDIO_FIELDS = {
    "format",
    "sample_rate",
    "channels",
    "sample_width_bytes",
    "sample_count",
    "duration_seconds",
    "rms",
    "peak",
}
_MISSING = object()
_SERVICE_STATUS_FIELDS = frozenset(
    {
        "ready",
        "asset_ready",
        "runtime_ready",
        "backend",
        "device",
        "device_id",
        "npu_only",
        "load_error",
        "runtime_error",
        "missing",
    }
)


def _is_sha256_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_finite_nonnegative_number(value: Any) -> bool:
    if type(value) is int:
        return value >= 0
    return type(value) is float and math.isfinite(value) and value >= 0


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
        self.runtime_error: str | None = None
        self._runtime_ready = False
        self._runtime_failed = False
        self._load_lock: asyncio.Lock | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-npu")
        self._executor_lock = threading.Lock()
        self._shutdown = False

    def _submit(self, function, *args, **kwargs):
        with self._executor_lock:
            if self._shutdown:
                raise RuntimeError("TTS runtime is shut down")
            return self._executor.submit(function, *args, **kwargs)

    async def _run_serialized(self, function, *args, **kwargs):
        return await asyncio.wrap_future(self._submit(function, *args, **kwargs))

    async def shutdown(self) -> None:
        with self._executor_lock:
            if self._shutdown:
                return
            self._shutdown = True
            self._runtime_ready = False
            self._runtime_failed = True
            self.runtime_error = "TTS runtime is shut down"
            close_future = self._executor.submit(self._close_backend_sync)
        try:
            await asyncio.shield(asyncio.wrap_future(close_future))
        finally:
            await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=False)

    def _close_backend_sync(self) -> None:
        backend = self.backend
        close = getattr(backend, "close", None) if backend is not None else None
        if callable(close):
            close()

    def status(self) -> dict[str, Any]:
        backend_status: dict[str, Any] = {}
        status_error: str | None = None
        if self.backend is not None:
            try:
                backend_status = self.backend.status()
            except Exception as exc:
                status_error = str(exc)

        asset_ready = bool(self.backend is not None and backend_status.get("ready") is True)
        backend_runtime_ready = False
        if self.backend is not None and status_error is None:
            marker = backend_status.get("runtime_ready", _MISSING)
            if type(marker) is bool:
                backend_runtime_ready = marker
            else:
                marker = getattr(self.backend, "runtime_ready", _MISSING)
                if type(marker) is bool:
                    backend_runtime_ready = marker
                else:
                    marker = getattr(self.backend, "_runtime", _MISSING)
                    backend_runtime_ready = marker is not _MISSING and marker is not None

        runtime_ready = bool(
            asset_ready
            and not self._shutdown
            and not self._runtime_failed
            and (self._runtime_ready or backend_runtime_ready)
        )
        service_error = self.runtime_error or status_error
        backend_name = backend_status.get("backend", "unconfigured")
        device = backend_status.get("device", "Ascend310B1")
        return {
            **{
                key: value
                for key, value in backend_status.items()
                if key not in _SERVICE_STATUS_FIELDS
            },
            "ready": runtime_ready,
            "asset_ready": asset_ready,
            "runtime_ready": runtime_ready,
            "backend": backend_name,
            "device": device,
            "device_id": self.config.device_id,
            "npu_only": True,
            "load_error": self.load_error,
            "runtime_error": service_error,
            "missing": [] if self.backend is not None else ["NPU TTS backend"],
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
                await self._run_serialized(self._load_sync)
                self.load_error = None
                self.runtime_error = None
                self._runtime_failed = False
            except Exception as exc:
                self.load_error = str(exc)
                self.runtime_error = str(exc)
                self._runtime_ready = False
                self._runtime_failed = True
                raise

    @staticmethod
    def _clear_backend_receipt(backend: TtsBackend) -> None:
        clear_receipt = getattr(backend, "clear_last_receipt", None)
        if callable(clear_receipt):
            clear_receipt()
            return
        previous = getattr(backend, "last_receipt", _MISSING)
        if previous is not _MISSING:
            try:
                setattr(backend, "last_receipt", None)
            except (AttributeError, TypeError) as exc:
                raise RuntimeError("TTS backend last_receipt must be clearable") from exc
            return
        if callable(getattr(backend, "get_last_receipt", None)):
            raise RuntimeError(
                "TTS backend get_last_receipt requires clear_last_receipt to prevent stale reuse"
            )
        raise RuntimeError("TTS backend must expose a clearable synthesis receipt")

    @staticmethod
    def _read_backend_receipt(backend: TtsBackend) -> dict[str, Any]:
        receipt = getattr(backend, "last_receipt", _MISSING)
        if receipt is _MISSING:
            getter = getattr(backend, "get_last_receipt", None)
            receipt = getter() if callable(getter) else None
        if not isinstance(receipt, dict) or not receipt:
            raise RuntimeError("TTS backend 未提供本次合成回执")
        return receipt

    @staticmethod
    def _validate_backend_receipt(receipt: dict[str, Any]) -> None:
        if receipt.get("schema") != RECEIPT_SCHEMA:
            raise RuntimeError("TTS backend receipt schema 不匹配")
        missing = _BACKEND_RECEIPT_FIELDS.difference(receipt)
        if missing:
            raise RuntimeError("TTS backend receipt 缺少 canonical 字段")
        if not isinstance(receipt["model_emotion"], str) or not receipt["model_emotion"].strip():
            raise RuntimeError("TTS backend receipt model_emotion 无效")
        if not isinstance(receipt["instruction"], str):
            raise RuntimeError("TTS backend receipt instruction 无效")
        if not isinstance(receipt["full_tts"], bool) or receipt["full_tts"] is not True:
            raise RuntimeError("TTS backend 未报告完整 TTS 输出")
        if not isinstance(receipt["quality_validated"], bool):
            raise RuntimeError("TTS backend receipt quality_validated 无效")
        if receipt["npu_only"] is not True or receipt["model_forward_on_cpu"] is not False:
            raise RuntimeError("TTS backend receipt 未证明纯 NPU 前向")
        if receipt["eos"] is not True:
            raise RuntimeError("TTS backend 未报告 EOS")
        token_count = receipt["speech_token_count"]
        if type(token_count) is not int or token_count < 1:
            raise RuntimeError("TTS backend receipt speech_token_count 无效")
        stages = receipt["stages"]
        if not isinstance(stages, dict) or not stages:
            raise RuntimeError("TTS backend receipt stages 无效")
        # Validate StageRecorder structure without deriving or replacing evidence.
        if any(
            not isinstance(name, str) or not name or not isinstance(stage, dict)
            for name, stage in stages.items()
        ):
            raise RuntimeError("TTS backend receipt stage 必须为命名对象")
        if set(stages) != _STAGE_ROLES:
            raise RuntimeError("TTS backend receipt stages role 不完整")
        for role, stage in stages.items():
            if set(stage) != _STAGE_FIELDS or stage["role"] != role:
                raise RuntimeError("TTS backend receipt stage 字段不匹配")
            if stage["device"] != "AscendCL":
                raise RuntimeError("TTS backend receipt stage device 无效")
            if type(stage["device_id"]) is not int or stage["device_id"] < 0:
                raise RuntimeError("TTS backend receipt stage device_id 无效")
            call_count = stage["call_count"]
            if type(call_count) is not int or call_count < 1:
                raise RuntimeError("TTS backend receipt stage call_count 无效")
            if not isinstance(stage["om_path"], str) or not stage["om_path"]:
                raise RuntimeError("TTS backend receipt stage om_path 无效")
            if not _is_sha256_digest(stage["om_sha256"]):
                raise RuntimeError("TTS backend receipt stage om_sha256 无效")
            per_call_latency = stage["per_call_latency_ms"]
            if not isinstance(per_call_latency, list) or len(per_call_latency) != call_count:
                raise RuntimeError("TTS backend receipt stage per_call_latency_ms 无效")
            if not all(_is_finite_nonnegative_number(value) for value in per_call_latency):
                raise RuntimeError("TTS backend receipt stage latency 无效")
            if not _is_finite_nonnegative_number(stage["latency_ms"]):
                raise RuntimeError("TTS backend receipt stage latency 无效")
            for tensors in (stage["inputs"], stage["outputs"]):
                if not isinstance(tensors, list):
                    raise RuntimeError("TTS backend receipt tensor summaries 无效")
                for tensor in tensors:
                    if not isinstance(tensor, dict) or set(tensor) != _TENSOR_FIELDS:
                        raise RuntimeError("TTS backend receipt tensor 字段不匹配")
                    if type(tensor["index"]) is not int or tensor["index"] < 0:
                        raise RuntimeError("TTS backend receipt tensor index 无效")
                    if (
                        not isinstance(tensor["shape"], list)
                        or not all(type(dim) is int and dim >= 0 for dim in tensor["shape"])
                    ):
                        raise RuntimeError("TTS backend receipt tensor shape 无效")
                    if not isinstance(tensor["dtype"], str) or not tensor["dtype"]:
                        raise RuntimeError("TTS backend receipt tensor dtype 无效")
                    if not isinstance(tensor["finite"], bool):
                        raise RuntimeError("TTS backend receipt tensor finite 无效")
                    if not _is_sha256_digest(tensor["sha256"]):
                        raise RuntimeError("TTS backend receipt tensor sha256 无效")
        flow_mel_frames = receipt["flow_mel_frames"]
        if type(flow_mel_frames) is not int or flow_mel_frames < 1:
            raise RuntimeError("TTS backend receipt flow_mel_frames 无效")
        audio = receipt["audio"]
        if not isinstance(audio, dict) or set(audio) != _AUDIO_FIELDS:
            raise RuntimeError("TTS backend receipt audio 摘要字段不匹配")
        if (
            audio["format"] != "wav"
            or type(audio["sample_rate"]) is not int
            or audio["sample_rate"] != 22050
            or type(audio["channels"]) is not int
            or audio["channels"] != 1
            or type(audio["sample_width_bytes"]) is not int
            or audio["sample_width_bytes"] != 2
            or type(audio["sample_count"]) is not int
            or audio["sample_count"] != flow_mel_frames * 256
        ):
            raise RuntimeError("TTS backend receipt WAV 摘要不匹配")
        if not _is_finite_nonnegative_number(audio["duration_seconds"]) or audio["duration_seconds"] == 0:
            raise RuntimeError("TTS backend receipt audio duration 无效")
        if not all(
            _is_finite_nonnegative_number(audio[key])
            for key in ("rms", "peak")
        ):
            raise RuntimeError("TTS backend receipt audio level 无效")

    @staticmethod
    def _bind_receipt_fields(
        receipt: dict[str, Any], *, text: str, emotion: str, audio: bytes
    ) -> None:
        expected = {
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "audio_sha256": hashlib.sha256(audio).hexdigest(),
            "emotion": emotion,
        }
        for key, value in expected.items():
            if key in receipt:
                if receipt[key] != value:
                    raise RuntimeError(f"TTS backend receipt {key} 与本次请求不匹配")
            else:
                receipt[key] = value

    def _synthesize_sync(
        self, text: str, *, emotion: str, voice: str, response_format: str
    ) -> tuple[bytes, str]:
        assert self.backend is not None
        backend = self.backend
        self._clear_backend_receipt(backend)
        audio = backend.synthesize(
            text,
            emotion=emotion,
            voice=voice,
            response_format=response_format,
        )
        if not isinstance(audio, bytes) or not audio:
            raise RuntimeError("TTS NPU 后端返回空音频")

        receipt = dict(self._read_backend_receipt(backend))
        self._validate_backend_receipt(receipt)
        self._bind_receipt_fields(receipt, text=text, emotion=emotion, audio=audio)
        try:
            receipt_json = json.dumps(
                receipt, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise RuntimeError("TTS backend 回执不是有效 JSON") from exc
        return audio, base64.b64encode(receipt_json).decode("ascii")

    async def synthesize(
        self, text: str, *, emotion: str, voice: str, response_format: str
    ) -> tuple[bytes, str]:
        await self.load()
        assert self.backend is not None
        try:
            result = await self._run_serialized(
                self._synthesize_sync,
                text,
                emotion=emotion,
                voice=voice,
                response_format=response_format,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._runtime_ready = False
            self._runtime_failed = True
            self.runtime_error = str(exc)
            raise
        self._runtime_ready = True
        self._runtime_failed = False
        self.runtime_error = None
        return result


def _request_text(payload: Any) -> tuple[str, str, str, str]:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="请求必须是 JSON 对象")
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=400, detail="input 必须是 1-256 字符")
    response_format = payload.get("response_format", "mp3")
    if not isinstance(response_format, str) or response_format not in SUPPORTED_FORMATS:
        raise HTTPException(status_code=400, detail="仅支持 mp3 或 wav")
    emotion = payload.get("emotion", "中性")
    voice = payload.get("voice", "default")
    if (
        not isinstance(emotion, str)
        or not emotion.strip()
        or len(emotion) > MAX_EMOTION_CHARS
    ):
        raise HTTPException(status_code=400, detail="emotion 必须是 1-32 字符的非空字符串")
    if not isinstance(voice, str) or not voice.strip() or len(voice) > MAX_VOICE_CHARS:
        raise HTTPException(status_code=400, detail="voice 必须是 1-64 字符的非空字符串")
    return text.strip(), emotion, voice, response_format


def create_app(runtime: NpuTtsRuntime | None = None) -> FastAPI:
    runtime = runtime or NpuTtsRuntime(TtsRuntimeConfig.from_env())

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(title="signversion2 local TTS NPU service", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return runtime.status()

    @app.get("/health/ready")
    async def ready():
        status = runtime.status()
        return JSONResponse(
            status_code=200 if status["runtime_ready"] else 503,
            content=status,
        )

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
            audio, receipt_header = await runtime.synthesize(
                text, emotion=emotion, voice=voice, response_format=response_format
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"detail": {"message": "TTS NPU 推理不可用", "error": str(exc)[:240], "npu_only": True}},
            )
        media_type = "audio/mpeg" if response_format == "mp3" else "audio/wav"
        return Response(
            content=audio,
            media_type=media_type,
            headers={
                "X-TTS-Receipt": receipt_header,
                "X-TTS-Receipt-Encoding": "base64; charset=utf-8",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("tts_npu_server:app", host="127.0.0.1", port=8002, workers=1)
