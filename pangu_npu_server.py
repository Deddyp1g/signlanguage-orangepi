"""NPU-only OpenAI-compatible endpoint for openPangu Embedded.

The vendor ATB runtime is imported lazily.  This keeps diagnostics and unit
tests usable on the development host while making the production endpoint
fail closed when the Ascend runtime is incomplete.  No CPU model fallback is
implemented by design.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from functools import lru_cache
import inspect
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from npu_lock import npu_device_lock


MODEL_NAME = "openPangu-Embedded-1B-V1.1"
REWRITE_FIELDS = {"a", "h", "u", "t"}
MAX_PROMPT_CHARS = 32_768
MAX_NEW_TOKENS = 256
DEFAULT_REPETITION_PENALTY = 1.0
MAX_REPETITION_PENALTY = 2.0
MAX_NO_REPEAT_NGRAM_SIZE = 8
DEFAULT_TEMPERATURE = 0.7
MAX_TEMPERATURE = 2.0
MAX_TOP_K = 256
JSON_CONSTRAINT_MAX_TEXT_TOKENS = 64
SUPPORTED_PROTOCOLS = {"json_v1", "short_v1", "select_v1"}
DEFAULT_STARTUP_WARMUP_TIMEOUT_SECONDS = 180.0
STARTUP_WARMUP_MAX_NEW_TOKENS = 16
STARTUP_WARMUP_MESSAGES = [
    {"role": "system", "content": "严格只输出一行短协议"},
    {
        "role": "user",
        "content": (
            '{"recognized_text":"我 去 学校",'
            '"candidates":[{"id":0,"gloss":["我","去","学校"]}]}'
        ),
    },
]


def _select_candidate_ids_from_messages(messages: list[dict[str, str]]) -> set[int]:
    """Read request-local candidate IDs for the finite selection grammar."""
    from select_protocol import select_inputs_from_messages

    candidates, _ = select_inputs_from_messages(messages)
    if os.environ.get("PANGU_SELECT_SAFE_ELIGIBILITY", "").lower() in {"1", "true", "yes"}:
        from select_eligibility import safe_candidate_ids

        return safe_candidate_ids(messages, candidates)
    return {row["id"] for row in candidates}


def build_select_protocol_logits_processor(
    tokenizer: Any, prompt_length: int, candidate_ids: Any,
) -> Any:
    from transformers.generation.logits_process import LogitsProcessorList

    from select_protocol_constraint import SelectProtocolLogitsProcessor

    return LogitsProcessorList([
        SelectProtocolLogitsProcessor(
            tokenizer,
            prompt_length=prompt_length,
            candidate_ids=candidate_ids,
        )
    ])


@lru_cache(maxsize=8)
def _compiled_pangu_template(model_path: str, mtime_ns: int, size: int):
    """Load and compile the model-owned template once per checkpoint version."""
    from jinja2 import StrictUndefined
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    tokenizer_config = json.loads(
        (Path(model_path) / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    template = tokenizer_config.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ValueError("盘古 tokenizer_config 缺少聊天模板")
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, undefined=StrictUndefined,
    )
    return tokenizer_config, environment.from_string(template)


def _path_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def _candidate_ids_from_messages(messages: list[dict[str, str]]) -> set[int]:
    """Extract bounded candidate IDs from the compact request payload."""
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        candidates = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(candidates, list):
            continue
        result = {
            int(row["id"])
            for row in candidates
            if isinstance(row, dict)
            and isinstance(row.get("id"), int)
            and not isinstance(row.get("id"), bool)
            and 0 <= row["id"] <= 15
        }
        if result:
            return result
    return set(range(16))


def _flatten_token_ids(value: Any) -> list[int]:
    """Flatten tokenizer output without introducing a CPU model dependency."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        result: list[int] = []
        for item in value:
            result.extend(_flatten_token_ids(item))
        return result
    try:
        return [int(value)]
    except (TypeError, ValueError):
        return []


def _short_allowed_text_ids_from_messages(
    messages: list[dict[str, str]], tokenizer: Any,
) -> set[int]:
    """Token IDs allowed after ``K/R`` come only from candidate language text."""
    texts: list[str] = []
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        candidates = payload.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                gloss = candidate.get("gloss") if isinstance(candidate, dict) else None
                if isinstance(gloss, list):
                    texts.extend(item for item in gloss if isinstance(item, str) and item)
            if not texts:
                recognized = payload.get("recognized_text")
                if isinstance(recognized, str) and recognized:
                    texts.append(recognized)
        else:
            recognized = payload.get("recognized_text")
            if isinstance(recognized, str) and recognized:
                texts.append(recognized)
        break
    token_ids: set[int] = set()
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        token_ids.update(_flatten_token_ids(encoded))
    return token_ids


def _short_candidate_text_sequences_from_messages(
    messages: list[dict[str, str]], tokenizer: Any,
) -> dict[int, list[list[int]]]:
    """Build token sequences for each candidate gloss unit."""
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        candidates = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(candidates, list):
            return {}
        result: dict[int, list[list[int]]] = {}
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_id = candidate.get("id")
            gloss = candidate.get("gloss")
            if not isinstance(candidate_id, int) or isinstance(candidate_id, bool):
                continue
            if not isinstance(gloss, list) or not all(isinstance(item, str) and item for item in gloss):
                continue
            segments: list[list[int]] = []
            for item in gloss:
                token_ids = _flatten_token_ids(
                    tokenizer(item, add_special_tokens=False)["input_ids"]
                )
                if token_ids:
                    segments.append(token_ids)
            if segments:
                result[int(candidate_id)] = segments
        return result
    return {}


def _short_allowed_insertion_sequences_from_messages(
    messages: list[dict[str, str]], tokenizer: Any,
) -> list[list[int]]:
    """Encode the small, fixed function-word vocabulary for rewrite insertion."""
    from short_protocol_constraint import (
        DECLARATIVE_FUNCTION_SUFFIXES,
        QUESTION_FUNCTION_SUFFIXES,
    )

    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
            return []
        recognized_text = payload.get("recognized_text", "")
        terminal_mark = (
            recognized_text.strip()[-1]
            if isinstance(recognized_text, str) and recognized_text.strip()
            else ""
        )
        suffixes = (
            QUESTION_FUNCTION_SUFFIXES
            if terminal_mark in "。！？!?" and terminal_mark in "！？!?"
            else DECLARATIVE_FUNCTION_SUFFIXES
        )
        sequences: list[list[int]] = []
        for word in suffixes:
            token_ids = _flatten_token_ids(
                tokenizer(word, add_special_tokens=False)["input_ids"]
            )
            if token_ids:
                sequences.append(token_ids)
        return sequences
    return []


def _short_min_text_tokens_from_messages(
    messages: list[dict[str, str]], tokenizer: Any, max_text_tokens: int,
) -> int:
    """Require enough output tokens for the shortest supplied candidate."""
    lengths: list[int] = []
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        candidates = payload.get("candidates") if isinstance(payload, dict) else None
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            gloss = candidate.get("gloss") if isinstance(candidate, dict) else None
            if not isinstance(gloss, list):
                continue
            token_count = 0
            for item in gloss:
                if isinstance(item, str) and item:
                    token_count += len(_flatten_token_ids(
                        tokenizer(item, add_special_tokens=False)["input_ids"]
                    ))
            if token_count:
                lengths.append(token_count)
        break
    if not lengths:
        return 1
    return max(1, min(max_text_tokens, min(lengths)))


def _short_protocol_inputs(
    messages: list[dict[str, str]], tokenizer: Any,
    max_text_tokens: int = JSON_CONSTRAINT_MAX_TEXT_TOKENS,
) -> tuple[
    set[int], set[int], dict[int, list[list[int]]], list[list[int]], int, str | None
]:
    """Prepare all short-protocol token data with one candidate traversal."""
    payload = None
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            value = json.loads(message.get("content", ""))
        except (TypeError, ValueError, json.JSONDecodeError):
            value = None
        if isinstance(value, dict):
            payload = value
        break

    candidate_ids: set[int] = set()
    candidate_sequences: dict[int, list[list[int]]] = {}
    candidate_lengths: list[int] = []
    allowed_text_ids: set[int] = set()
    allowed_insertion_sequences = _short_allowed_insertion_sequences_from_messages(
        messages, tokenizer
    )
    candidates = payload.get("candidates") if isinstance(payload, dict) else None
    recognized_text = payload.get("recognized_text") if isinstance(payload, dict) else ""
    recognized_terminal_mark = (
        recognized_text.strip()[-1]
        if isinstance(recognized_text, str)
        and recognized_text.strip()
        and recognized_text.strip()[-1] in "。！？!?"
        else None
    )
    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_id = candidate.get("id")
            if (
                isinstance(candidate_id, int)
                and not isinstance(candidate_id, bool)
                and 0 <= candidate_id <= 15
            ):
                candidate_ids.add(candidate_id)
            gloss = candidate.get("gloss")
            if not isinstance(gloss, list):
                continue
            segments: list[list[int]] = []
            for item in gloss:
                if not isinstance(item, str) or not item:
                    continue
                encoded = _flatten_token_ids(
                    tokenizer(item, add_special_tokens=False)["input_ids"]
                )
                if encoded:
                    segments.append(encoded)
                allowed_text_ids.update(encoded)
            token_count = sum(len(segment) for segment in segments)
            if token_count:
                candidate_lengths.append(token_count)
                if isinstance(candidate_id, int) and not isinstance(candidate_id, bool):
                    candidate_sequences[int(candidate_id)] = segments
        matching_content_ids = {
            int(candidate.get("id"))
            for candidate in candidates
            if isinstance(candidate, dict)
            and isinstance(candidate.get("id"), int)
            and not isinstance(candidate.get("id"), bool)
            and 0 <= candidate["id"] <= 15
            and isinstance(candidate.get("gloss"), list)
            and Counter(re.findall(
                r"[A-Za-z0-9\u3400-\u9fff]",
                "".join(item for item in candidate["gloss"] if isinstance(item, str)),
            )) == Counter(re.findall(
                r"[A-Za-z0-9\u3400-\u9fff]",
                recognized_text if isinstance(recognized_text, str) else "",
            ))
        }
        if matching_content_ids:
            candidate_ids &= matching_content_ids
        if not allowed_text_ids:
            recognized = payload.get("recognized_text")
            if isinstance(recognized, str) and recognized:
                allowed_text_ids.update(
                    _flatten_token_ids(
                        tokenizer(recognized, add_special_tokens=False)["input_ids"]
                    )
                )
    elif isinstance(payload, dict):
        recognized = payload.get("recognized_text")
        if isinstance(recognized, str) and recognized:
            allowed_text_ids.update(
                _flatten_token_ids(
                    tokenizer(recognized, add_special_tokens=False)["input_ids"]
                )
            )

    if not candidate_ids:
        candidate_ids = set(range(16))
    for sequence in allowed_insertion_sequences:
        allowed_text_ids.update(sequence)
    minimum = max(1, min(max_text_tokens, min(candidate_lengths))) if candidate_lengths else 1
    return (
        candidate_ids,
        allowed_text_ids,
        candidate_sequences,
        allowed_insertion_sequences,
        minimum,
        recognized_terminal_mark,
    )


def _runtime_accepts_protocol(runtime: Any) -> bool:
    """Check whether a runtime generation method supports protocol routing."""
    try:
        parameters = inspect.signature(runtime.generate).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "protocol"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def build_rewrite_logits_processor(
    tokenizer: Any, prompt_length: int, max_text_tokens: int,
    allowed_text_ids: Any | None = None,
) -> Any | None:
    """Build the opt-in rewrite grammar without changing the default path.

    The grammar only masks next-token scores; model forward execution remains
    in the vendor NPU runtime.  It is opt-in until one real-board regression
    proves that the installed Transformers/ATB stack accepts the processor.
    """
    if os.environ.get("PANGU_JSON_CONSTRAINT", "").lower() not in {"1", "true", "yes"}:
        return None
    from transformers.generation.logits_process import LogitsProcessorList

    from pangu_json_constraint import JsonPrefixConstraint

    return LogitsProcessorList([
        JsonPrefixConstraint(
            tokenizer,
            prompt_length=prompt_length,
            max_text_tokens=max_text_tokens,
            allowed_text_ids=allowed_text_ids,
        )
    ])


def build_short_protocol_logits_processor(
    tokenizer: Any,
    prompt_length: int,
    max_text_tokens: int,
    allowed_text_ids: Any | None = None,
    candidate_ids: Any | None = None,
    candidate_text_sequences: dict[int, list[list[int]]] | None = None,
    allowed_insertion_sequences: list[list[int]] | None = None,
    min_text_tokens: int = 1,
    required_terminal_mark: str | None = None,
) -> Any:
    """Build the mandatory compact K/R/H grammar for ``short_v1``.

    Unlike the legacy JSON grammar this is enabled by the request protocol,
    not by an environment switch.  The grammar only masks scores; model
    forward and token generation remain in the configured Ascend runtime.
    """
    from transformers.generation.logits_process import LogitsProcessorList

    from short_protocol_constraint import ShortProtocolLogitsProcessor

    return LogitsProcessorList([
        ShortProtocolLogitsProcessor(
            tokenizer,
            prompt_length=prompt_length,
            max_text_tokens=max_text_tokens,
            allowed_text_ids=allowed_text_ids,
            candidate_ids=candidate_ids,
            candidate_text_sequences=candidate_text_sequences,
            allowed_insertion_sequences=allowed_insertion_sequences,
            min_text_tokens=min_text_tokens,
            required_terminal_mark=required_terminal_mark,
            allow_reorder=os.environ.get("PANGU_SHORT_ALLOW_REORDER", "").lower() in {"1", "true", "yes"},
        )
    ])


@dataclass(frozen=True)
class PanguRuntimeConfig:
    model_path: Path
    atb_home: Path
    nnal_home: Path
    max_position_embeddings: int = 4096
    device_id: int = 0
    report_path: Path | None = None

    @classmethod
    def from_env(cls) -> "PanguRuntimeConfig":
        root = os.environ.get("SIGNVERSION2_ROOT", "/opt/signlanguage-orangepi")
        return cls(
            model_path=_path_env(
                "PANGU_MODEL_PATH",
                f"{root}/models/llm/openPangu-Embedded-1B-V1.1",
            ),
            atb_home=_path_env(
                "PANGU_ATB_HOME",
                f"{root}/third_party/official/atb_models_2.2T10",
            ),
            nnal_home=_path_env(
                "PANGU_NNAL_HOME",
                f"{root}/nnal_runtime_8.2.RC1",
            ),
            max_position_embeddings=int(
                os.environ.get("PANGU_MAX_POSITION_EMBEDDINGS", "4096")
            ),
            device_id=int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0]),
            report_path=_path_env(
                "PANGU_GENERATION_REPORT_PATH",
                f"{root}/reports/pangu_generation_last.json",
            ),
        )


def _missing_library(atb_home: Path, nnal_home: Path) -> list[str]:
    candidates = [
        nnal_home / "atb" / "lib" / "libatb.so",
        nnal_home / "atb" / "lib64" / "libatb.so",
        nnal_home / "lib" / "libatb.so",
        atb_home / "lib" / "libatb.so",
    ]
    candidates.extend(
        nnal_home.glob("atb/*/atb/cxx_abi_*/lib/libatb.so")
    )
    if any(path.exists() for path in candidates):
        return []
    return ["libatb.so"]


def _validate_deploy_config(config_path: Path, expected_max_position: int) -> list[str]:
    if not config_path.is_file():
        return [f"missing model config: {config_path}"]
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"invalid model config: {exc}"]
    missing: list[str] = []
    if payload.get("model_type") != "PanguEmbedded":
        missing.append("config.model_type=PanguEmbedded")
    if payload.get("torch_dtype") != "float16":
        missing.append("config.torch_dtype=float16")
    if payload.get("max_position_embeddings") != expected_max_position:
        missing.append(f"config.max_position_embeddings={expected_max_position}")
    if "rope_scaling" in payload:
        missing.append("config.rope_scaling must be absent")
    return missing


class PanguRuntime:
    """Load ATB once and run every generation on the selected Ascend NPU."""

    def __init__(self, config: PanguRuntimeConfig):
        self.config = config
        self.report_path = config.report_path or (
            Path(os.environ.get("SIGNVERSION2_ROOT", Path(__file__).resolve().parent.parent))
            / "reports"
            / "pangu_generation_last.json"
        )
        self.runner: Any = None
        self.tokenizer: Any = None
        self.tokenizer_compatibility: dict[str, Any] | None = None
        self._load_error: str | None = None
        self._successful_generations = 0
        self._successful_protocol_responses = 0
        self._last_generation: dict[str, Any] | None = None
        self._stats_lock = Lock()
        self._inference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="pangu-npu",
        )
        self._pending_load_ms = 0.0
        # Construct the lock inside the active event loop.  Runtime objects are
        # also created by synchronous diagnostics and imported at module load.
        self._load_lock: asyncio.Lock | None = None
        self._warmup_lock: asyncio.Lock | None = None
        self._warmup_state = "starting"
        self._warmup_result: dict[str, Any] | None = None

    def diagnose(self) -> dict[str, Any]:
        missing: list[str] = []
        if not self.config.model_path.is_dir():
            missing.append(f"model directory: {self.config.model_path}")
        if not (self.config.model_path / "model.safetensors").is_file():
            missing.append("model.safetensors")
        missing.extend(
            _validate_deploy_config(
                self.config.model_path / "config.json",
                self.config.max_position_embeddings,
            )
        )
        if not (self.config.atb_home / "lib" / "_libatb_torch.so").is_file():
            missing.append("ATB _libatb_torch.so")
        missing.extend(_missing_library(self.config.atb_home, self.config.nnal_home))
        if not self.config.nnal_home.is_dir():
            missing.append(f"NNAL directory: {self.config.nnal_home}")
        with self._stats_lock:
            successful_generations = self._successful_generations
            successful_protocol_responses = self._successful_protocol_responses
            last_generation = (
                dict(self._last_generation) if self._last_generation is not None else None
            )
            warmup_state = self._warmup_state
            warmup_result = dict(self._warmup_result) if self._warmup_result else None
        return {
            "live": True,
            "ready": not missing and self.runner is not None and warmup_state == "ready",
            "state": warmup_state if not missing else "blocked",
            "backend": "ascend-atb",
            "device": "Ascend310B1",
            "device_id": self.config.device_id,
            "npu_only": True,
            "missing": list(dict.fromkeys(missing)),
            "load_error": self._load_error,
            "successful_generations": successful_generations,
            "successful_protocol_responses": successful_protocol_responses,
            "last_generation": last_generation,
            "tokenizer_compatibility": self.tokenizer_compatibility,
            "startup_warmup": warmup_result,
        }

    def status(self) -> dict[str, Any]:
        return self.diagnose()

    def _prepare_environment(self) -> None:
        toolkit = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
        atb_set_env = self.config.atb_home / "set_env.sh"
        lib_dirs = [
            self.config.nnal_home / "atb" / "lib",
            self.config.nnal_home / "atb" / "lib64",
            self.config.atb_home / "lib",
            Path(toolkit) / "lib64",
        ]
        atb_home_path = os.environ.get("ATB_HOME_PATH")
        if atb_home_path:
            lib_dirs.insert(0, Path(atb_home_path) / "lib")
        else:
            lib_dirs.extend(
                path.parent
                for path in self.config.nnal_home.glob(
                    "atb/*/atb/cxx_abi_*/lib/libatb.so"
                )
            )
        torch_path = os.environ.get("PYTORCH_INSTALL_PATH")
        if torch_path:
            lib_dirs.insert(0, Path(torch_path) / "lib")
        old = os.environ.get("LD_LIBRARY_PATH", "").split(":")
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            str(path) for path in lib_dirs if path.is_dir()
        ) + (":" + ":".join(item for item in old if item) if old else "")
        os.environ["ATB_SPEED_HOME_PATH"] = str(self.config.atb_home)
        os.environ["PYTHONPATH"] = str(self.config.atb_home) + ":" + os.environ.get("PYTHONPATH", "")
        if not atb_set_env.is_file():
            raise RuntimeError(f"missing ATB environment script: {atb_set_env}")

    def _load_sync(self) -> None:
        # Model initialization allocates device resources and must not race
        # the TTS process during a cold boot.
        with npu_device_lock():
            self._load_sync_unlocked()

    def _load_sync_unlocked(self) -> None:
        if self.runner is not None:
            return
        report = self.diagnose()
        if report["missing"]:
            raise RuntimeError("; ".join(report["missing"]))
        self._prepare_environment()
        try:
            import torch
            import torch_npu  # noqa: F401  # registers the Ascend backend
            from atb_llm.runner.model_runner import ModelRunner
        except Exception as exc:  # pragma: no cover - vendor-only path
            raise RuntimeError(f"Ascend ATB import failed: {exc}") from exc
        if not torch.npu.is_available() or torch.npu.device_count() <= self.config.device_id:
            raise RuntimeError("selected Ascend NPU is not available")
        torch.npu.set_device(self.config.device_id)
        runner = ModelRunner(
            str(self.config.model_path),
            rank=0,
            world_size=1,
            local_rank=self.config.device_id,
            is_flash_causal_lm=False,
            max_position_embeddings=self.config.max_position_embeddings,
            enable_edge=True,
        )
        tokenizer_compatibility = prepare_pangu_tokenizer(runner.tokenizer, self.config.model_path)
        runner.load_weights()
        self.runner = runner
        self.tokenizer = runner.tokenizer
        self.tokenizer_compatibility = tokenizer_compatibility

    async def load(self) -> float:
        if self.runner is not None:
            return 0.0
        if self._load_lock is None:
            self._load_lock = asyncio.Lock()
        async with self._load_lock:
            if self.runner is not None:
                return 0.0
            started = time.perf_counter()
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(self._inference_executor, self._load_sync)
                load_ms = (time.perf_counter() - started) * 1000
                self._pending_load_ms = load_ms
                self._load_error = None
                return load_ms
            except Exception as exc:
                self._load_error = str(exc)
                raise

    async def warmup(
        self,
        *,
        timeout_seconds: float = DEFAULT_STARTUP_WARMUP_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Load ATB and execute one bounded NPU short-protocol request.

        The request exists to trigger ATB graph/cache compilation before
        readiness is advertised. The executor is single-threaded and both
        load and generation use the shared NPU lock, so warmup cannot race
        another local NPU service.
        """
        if self._warmup_lock is None:
            self._warmup_lock = asyncio.Lock()
        async with self._warmup_lock:
            if self._warmup_state == "ready" and self._warmup_result is not None:
                return dict(self._warmup_result)
            self._warmup_state = "warming"
            started = time.perf_counter()
            try:
                load_ms = await self.load()
                result = await self.generate(
                    STARTUP_WARMUP_MESSAGES,
                    max_new_tokens=STARTUP_WARMUP_MAX_NEW_TOKENS,
                    temperature=0.0,
                    protocol="short_v1",
                )
                normalized = normalize_rewrite_content(result.raw, "short_v1")
                elapsed_ms = (time.perf_counter() - started) * 1000
                if elapsed_ms > float(timeout_seconds) * 1000:
                    raise TimeoutError("Pangu startup warmup exceeded its time budget")
                _record_generation(self, result, json_valid=True, protocol="short_v1")
                summary = {
                    "load_ms": round(load_ms, 3),
                    "encode_ms": round(result.encode_ms, 3),
                    "generate_ms": round(result.generate_ms, 3),
                    "elapsed_ms": round(elapsed_ms, 3),
                    "protocol": "short_v1",
                    "output": normalized,
                }
                self._warmup_result = summary
                self._warmup_state = "ready"
                self._load_error = None
                return dict(summary)
            except asyncio.CancelledError:
                self._warmup_state = "failed"
                raise
            except Exception as exc:
                self._warmup_state = "failed"
                self._load_error = str(exc)
                raise

    def _generate_sync(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        load_ms: float = 0.0,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        no_repeat_ngram_size: int = 0,
        do_sample: bool = False,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = 0,
        top_p: float = 1.0,
        protocol: str = "json_v1",
    ) -> "GenerationResult":
        import torch

        torch.npu.set_device(self.config.device_id)
        encode_started = time.perf_counter()
        # The vendor PyTorch 2.1 bundle pins transformers 4.30, whose tokenizer
        # predates apply_chat_template. Render the checkpoint's exact template
        # instead of routing Pangu through the newer Qwen chat builder.
        rendered = render_pangu_prompt(self.config.model_path, messages)
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        input_length = int(input_ids.shape[-1])
        if input_length + max_new_tokens > self.config.max_position_embeddings:
            raise ValueError("输入和生成长度超过盘古上下文容量")
        encode_ms = (time.perf_counter() - encode_started) * 1000
        if protocol == "select_v1":
            logits_processor = build_select_protocol_logits_processor(
                self.tokenizer,
                input_length,
                _select_candidate_ids_from_messages(messages),
            )
        elif protocol == "short_v1":
            (
                candidate_ids,
                allowed_text_ids,
                candidate_text_sequences,
                allowed_insertion_sequences,
                min_text_tokens,
                required_terminal_mark,
            ) = (
                _short_protocol_inputs(
                    messages,
                    self.tokenizer,
                    min(JSON_CONSTRAINT_MAX_TEXT_TOKENS, max_new_tokens),
                )
            )
            logits_processor = build_short_protocol_logits_processor(
                self.tokenizer,
                input_length,
                min(JSON_CONSTRAINT_MAX_TEXT_TOKENS, max_new_tokens),
                allowed_text_ids=allowed_text_ids,
                candidate_ids=candidate_ids,
                candidate_text_sequences=candidate_text_sequences,
                allowed_insertion_sequences=allowed_insertion_sequences,
                min_text_tokens=min_text_tokens,
                required_terminal_mark=required_terminal_mark,
            )
        else:
            allowed_text_ids = None
            if os.environ.get("PANGU_JSON_CONSTRAINT", "").lower() in {"1", "true", "yes"}:
                allowed_text_ids = {
                    int(token_id)
                    for message in messages
                    for token_id in _flatten_token_ids(self.tokenizer(
                        message["content"], add_special_tokens=False,
                    )["input_ids"])
                }
            logits_processor = build_rewrite_logits_processor(
                self.tokenizer, input_length,
                min(JSON_CONSTRAINT_MAX_TEXT_TOKENS, max_new_tokens),
                allowed_text_ids=allowed_text_ids,
            )
        with torch.no_grad():
            with npu_device_lock():
                generate_started = time.perf_counter()
                generated = self.runner.generate(
                    inputs=input_ids.npu(),
                    attention_mask=attention_mask.npu(),
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    **({"logits_processor": logits_processor} if logits_processor is not None else {}),
                )
                torch.npu.synchronize(self.config.device_id)
                generate_ms = (time.perf_counter() - generate_started) * 1000
        continuation = _continuation_from_generate_output(
            generated,
            torch,
            input_length,
        )
        new_token_ids = continuation[0].detach().cpu().tolist()
        raw = self.tokenizer.batch_decode(
            continuation,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return GenerationResult(
            raw=raw,
            new_token_ids=[int(token_id) for token_id in new_token_ids],
            input_length=input_length,
            generated_length=len(new_token_ids),
            load_ms=load_ms,
            encode_ms=encode_ms,
            generate_ms=generate_ms,
        )

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 64,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        no_repeat_ngram_size: int = 0,
        do_sample: bool = False,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = 0,
        top_p: float = 1.0,
        protocol: str = "json_v1",
    ) -> "GenerationResult":
        await self.load()
        load_ms = self._pending_load_ms
        self._pending_load_ms = 0.0
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._inference_executor,
            self._generate_sync,
            messages,
            max_new_tokens,
            load_ms,
            repetition_penalty,
            no_repeat_ngram_size,
            do_sample,
            temperature,
            top_k,
            top_p,
            protocol,
        )

    def record_generation(
        self,
        result: "GenerationResult",
        *,
        json_valid: bool,
        protocol: str = "json_v1",
        error: str | None = None,
    ) -> None:
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "input_length": result.input_length,
            "generated_length": result.generated_length,
            "load_ms": round(result.load_ms, 3),
            "encode_ms": round(result.encode_ms, 3),
            "generate_ms": round(result.generate_ms, 3),
            "generation_success": True,
            "raw_captured": isinstance(result.raw, str),
            "protocol_success": json_valid,
            "json_valid": json_valid,
            "protocol": protocol,
            "error": error,
        }
        report = {
            **summary,
            "new_token_ids": result.new_token_ids,
            "raw": result.raw,
        }
        report_json = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
        temp_path = self.report_path.with_name(self.report_path.name + ".tmp")
        with self._stats_lock:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(report_json, encoding="utf-8")
            os.replace(temp_path, self.report_path)
            self._last_generation = summary
            self._successful_generations += 1
            if json_valid:
                self._successful_protocol_responses += 1


@dataclass(frozen=True)
class GenerationResult:
    raw: str
    new_token_ids: list[int]
    input_length: int
    generated_length: int
    load_ms: float
    encode_ms: float
    generate_ms: float


def normalize_rewrite_content(
    raw: str, protocol: str = "json_v1", *, messages=None,
) -> dict[str, Any]:
    """Normalize a model response without changing the NPU generation path."""
    if protocol == "select_v1":
        from select_protocol import normalize_select_messages, parse_select_decision

        if messages is not None:
            return normalize_select_messages(raw, messages)

        decision = parse_select_decision(raw)
        return {
            "a": "keep" if decision["action"] == "keep" else "hold",
            "h": int(decision["candidate_id"]),
            "u": [],
            "t": "",
        }
    if protocol == "short_v1":
        from pangu_short_protocol import parse_short_rewrite

        return parse_short_rewrite(raw)
    if protocol != "json_v1":
        raise ValueError(f"不支持的盘古协议: {protocol}")
    return validate_rewrite_content(raw)


def _record_generation(runtime: Any, generation: "GenerationResult", *, json_valid: bool,
                       protocol: str, error: str | None = None) -> None:
    """Keep lightweight diagnostic runtimes source-compatible with the protocol field."""
    try:
        runtime.record_generation(
            generation, json_valid=json_valid, protocol=protocol, error=error,
        )
    except TypeError as exc:
        if "protocol" not in str(exc):
            raise
        runtime.record_generation(generation, json_valid=json_valid, error=error)


def _continuation_from_generate_output(generated: Any, torch: Any, input_length: int) -> Any:
    if not isinstance(generated, torch.Tensor):
        raise TypeError("ModelRunner.generate must return a torch.Tensor")
    shape = getattr(generated, "shape", None)
    if shape is None or len(shape) != 2 or int(shape[0]) != 1:
        raise TypeError("ModelRunner.generate must return a [1, sequence_length] tensor")
    if int(shape[1]) < input_length:
        raise ValueError("ModelRunner.generate returned fewer tokens than the input sequence")
    return generated[:, input_length:]


def render_pangu_prompt(model_path: Path, messages: list[dict[str, str]]) -> str:
    """Apply the model-owned chat format without requiring a HF upgrade."""
    config_path = model_path / "tokenizer_config.json"
    stat = config_path.stat()
    tokenizer_config, template = _compiled_pangu_template(
        str(model_path.resolve()), stat.st_mtime_ns, stat.st_size,
    )
    return template.render(
        messages=messages, add_generation_prompt=True,
        bos_token=tokenizer_config.get("bos_token", ""),
        eos_token=tokenizer_config.get("eos_token", ""),
    )


def prepare_pangu_tokenizer(tokenizer: Any, model_path: Path) -> dict[str, Any]:
    """Register existing checkpoint markers on pre-4.33 Transformers.

    Transformers 4.30 does not restore added_tokens_decoder from this checkpoint.
    Without registration, [unused9] is split into ordinary text tokens despite
    already being in the SentencePiece vocabulary. Never extend embeddings.
    """
    config = json.loads((model_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    decoder = config.get("added_tokens_decoder")
    if not isinstance(decoder, dict):
        raise ValueError("盘古 tokenizer 缺少特殊标记映射")
    expected: dict[str, int] = {}
    size_before = len(tokenizer)
    for index, entry in decoder.items():
        if not isinstance(entry, dict) or entry.get("special") is not True:
            continue
        content = entry.get("content")
        token_id = int(index)
        if (not isinstance(content, str) or not content or content in expected
                or not 0 <= token_id < tokenizer.vocab_size
                or tokenizer.convert_tokens_to_ids(content) != token_id):
            raise ValueError("盘古特殊标记与现有词表不匹配")
        expected[content] = token_id
    if (expected.get("[unused9]") != 45887 or expected.get("[unused10]") != 45892
            or tokenizer.eos_token_id != 45892):
        raise ValueError("盘古角色或结束标记不匹配")
    added = tokenizer.add_special_tokens({"additional_special_tokens": list(expected)})
    if added != 0 or len(tokenizer) != size_before:
        raise ValueError("盘古特殊标记注册意外扩展了词表")
    for text, token_id in expected.items():
        if tokenizer.encode(text, add_special_tokens=False) != [token_id]:
            raise ValueError("盘古特殊标记未编码为原有单一 token")
    return {"validated": True, "added_vocabulary_entries": 0,
            "special_tokens_registered": len(expected), "vocab_size": size_before,
            "role_token_id": 45887, "eos_token_id": 45892}


def validate_rewrite_content(content: str) -> dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("盘古输出为空")
    if "```" in content or any(ord(char) < 32 and char not in "\t\n" for char in content):
        raise ValueError("盘古输出不能包含 Markdown 或控制字符")
    try:
        payload = json.loads(content)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("盘古输出必须是严格 JSON") from exc
    if not isinstance(payload, dict) or set(payload) != REWRITE_FIELDS:
        raise ValueError("盘古输出字段必须严格为 a,h,u,t")
    if payload["a"] not in {"keep", "rewrite", "hold"}:
        raise ValueError("盘古输出的 a 无效")
    if payload["h"] is not None and (
        isinstance(payload["h"], bool) or not isinstance(payload["h"], int) or payload["h"] < 0
    ):
        raise ValueError("盘古输出的 h 无效")
    if not isinstance(payload["u"], list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in payload["u"]
    ):
        raise ValueError("盘古输出的 u 无效")
    if not isinstance(payload["t"], str) or len(payload["t"]) > 256:
        raise ValueError("盘古输出的 t 无效")
    if payload["a"] == "hold" and payload["t"] != "":
        raise ValueError("hold 时 t 必须为空")
    if payload["a"] != "hold" and not payload["t"].strip():
        raise ValueError("非 hold 时 t 不能为空")
    return payload


def _extract_prompt(payload: dict[str, Any]) -> list[dict[str, str]]:
    payload_messages = payload.get("messages")
    if not isinstance(payload_messages, list) or not payload_messages:
        raise HTTPException(status_code=400, detail="messages 必须是非空数组")
    messages: list[dict[str, str]] = []
    prompt_length = 0
    for message in payload_messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user"}:
            raise HTTPException(status_code=400, detail="仅支持 system/user 消息")
        role = message["role"]
        content = message.get("content")
        if not isinstance(content, str):
            raise HTTPException(status_code=400, detail="消息 content 必须是字符串")
        if messages:
            prompt_length += 2
        prompt_length += len(role) + 3 + len(content)
        messages.append({"role": role, "content": content})
    if prompt_length > MAX_PROMPT_CHARS:
        raise HTTPException(status_code=413, detail="prompt 超过大小限制")
    return messages


def create_app(
    runtime: Any | None = None,
    *,
    startup_warmup_timeout_seconds: float | None = None,
) -> FastAPI:
    runtime = runtime or PanguRuntime(PanguRuntimeConfig.from_env())
    timeout_seconds = (
        float(startup_warmup_timeout_seconds)
        if startup_warmup_timeout_seconds is not None
        else float(os.environ.get(
            "PANGU_STARTUP_WARMUP_TIMEOUT_SECONDS",
            str(DEFAULT_STARTUP_WARMUP_TIMEOUT_SECONDS),
        ))
    )
    if timeout_seconds < 150.0:
        raise ValueError("PANGU startup warmup timeout must be at least 150 seconds")
    async def startup_warmup():
        warmup = getattr(runtime, "warmup", None)
        if not callable(warmup):
            raise RuntimeError("Pangu runtime does not implement startup warmup")
        try:
            await asyncio.wait_for(
                warmup(timeout_seconds=timeout_seconds),
                timeout=timeout_seconds,
            )
        except asyncio.CancelledError:
            marker = getattr(runtime, "mark_warmup_failed", None)
            if callable(marker):
                marker("Pangu startup warmup cancelled")
            raise
        except Exception as exc:
            marker = getattr(runtime, "mark_warmup_failed", None)
            if callable(marker):
                marker(str(exc))
            raise

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await startup_warmup()
        yield

    app = FastAPI(title="signversion2 openPangu NPU service", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return runtime.status()

    @app.get("/health/live")
    async def live():
        status = runtime.status()
        return {"live": True, "ready": bool(status.get("ready")), "state": status.get("state")}

    @app.get("/health/ready")
    async def ready():
        status = runtime.status()
        return JSONResponse(status_code=200 if status.get("ready") else 503, content=status)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local-npu"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="请求必须是 JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="请求必须是 JSON 对象")
        if payload.get("stream") is True:
            raise HTTPException(status_code=400, detail="暂不支持 stream=true")
        protocol = payload.get("protocol", "json_v1")
        if protocol not in SUPPORTED_PROTOCOLS:
            raise HTTPException(status_code=400, detail="不支持的盘古协议")
        messages = _extract_prompt(payload)
        if protocol == "select_v1":
            try:
                _select_candidate_ids_from_messages(messages)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            max_tokens = int(payload.get("max_tokens", 4 if protocol == "select_v1" else (16 if protocol == "short_v1" else 64)))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="max_tokens 无效") from exc
        if not 1 <= max_tokens <= MAX_NEW_TOKENS:
            raise HTTPException(status_code=400, detail="max_tokens 超出范围")
        try:
            repetition_penalty = float(payload.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="repetition_penalty 无效") from exc
        if (
            not math.isfinite(repetition_penalty)
            or not 1.0 <= repetition_penalty <= MAX_REPETITION_PENALTY
        ):
            raise HTTPException(status_code=400, detail="repetition_penalty 超出范围")
        try:
            no_repeat_ngram_size = int(payload.get("no_repeat_ngram_size", 0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="no_repeat_ngram_size 无效") from exc
        if not 0 <= no_repeat_ngram_size <= MAX_NO_REPEAT_NGRAM_SIZE:
            raise HTTPException(status_code=400, detail="no_repeat_ngram_size 超出范围")
        do_sample = payload.get("do_sample", False)
        if not isinstance(do_sample, bool):
            raise HTTPException(status_code=400, detail="do_sample 无效")
        try:
            temperature = float(payload.get("temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="temperature 无效") from exc
        if (
            not math.isfinite(temperature)
            or temperature < 0.0
            or temperature > MAX_TEMPERATURE
            or (do_sample and temperature == 0.0)
        ):
            raise HTTPException(status_code=400, detail="temperature 超出范围")
        if temperature == 0.0:
            temperature = DEFAULT_TEMPERATURE
        try:
            top_k = int(payload.get("top_k", 0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="top_k 无效") from exc
        if not 0 <= top_k <= MAX_TOP_K:
            raise HTTPException(status_code=400, detail="top_k 超出范围")
        try:
            top_p = float(payload.get("top_p", 1.0))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="top_p 无效") from exc
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise HTTPException(status_code=400, detail="top_p 超出范围")
        status = runtime.status()
        if not status.get("ready"):
            return JSONResponse(
                status_code=503,
                content={
                    "detail": {
                        **status,
                        "message": "Pangu NPU service is not ready",
                        "npu_only": True,
                    }
                },
            )
        started = time.perf_counter()
        generation = None
        try:
            generation_kwargs = {
                "max_new_tokens": max_tokens,
                "repetition_penalty": repetition_penalty,
                "no_repeat_ngram_size": no_repeat_ngram_size,
                "do_sample": do_sample,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }
            if protocol in {"short_v1", "select_v1"}:
                if not _runtime_accepts_protocol(runtime):
                    raise RuntimeError(f"{protocol} requires a protocol-aware NPU runtime")
                generation_kwargs["protocol"] = protocol
            elif _runtime_accepts_protocol(runtime):
                generation_kwargs["protocol"] = protocol
            generation = await runtime.generate(messages, **generation_kwargs)
            validated = normalize_rewrite_content(generation.raw, protocol, messages=messages)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if generation is not None:
                try:
                    _record_generation(
                        runtime,
                        generation,
                        json_valid=False,
                        protocol=protocol,
                        error=str(exc)[:240],
                    )
                except Exception as report_exc:
                    exc = RuntimeError(
                        f"{exc}; generation report write failed: {report_exc}"
                    )
            return JSONResponse(
                status_code=503,
                content={
                    "detail": {
                        "message": "NPU 推理不可用",
                        "error": str(exc)[:240],
                        "npu_only": True,
                    }
                },
            )
        try:
            _record_generation(runtime, generation, json_valid=True, protocol=protocol)
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": {
                        "message": "生成审计记录写入失败",
                        "error": str(exc)[:240],
                        "npu_only": True,
                    }
                },
            )
        content = json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
        return {
            "id": f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "model": payload.get("model", MODEL_NAME),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": generation.input_length,
                "completion_tokens": generation.generated_length,
                "total_tokens": generation.input_length + generation.generated_length,
            },
            "x_npu": {
                "backend": status.get("backend"), "device": status.get("device"),
                "device_id": status.get("device_id", 0), "npu_only": True,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "generate_ms": round(generation.generate_ms, 3),
                "input_length": generation.input_length,
                "generated_length": generation.generated_length,
            },
            "x_protocol": protocol,
        }

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover - operational entry point
    import uvicorn

    uvicorn.run("pangu_npu_server:app", host="127.0.0.1", port=8001, workers=1)
