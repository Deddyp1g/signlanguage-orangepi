"""Bounded asynchronous adapters for rewrite and speech providers."""
import asyncio
import base64
import binascii
import copy
import hashlib
import io
import importlib.util
import json
import math
import os
import re
import tempfile
import time
import unicodedata
import uuid
import wave
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus, urlsplit

import httpx

from .controlled_insertions import deterministic_reorder_text
from .rewrite_contract import RewriteContractError, validate_rewrite_response
from .rewrite_fallback import ensure_fallback_candidate, fallback_original, safety_hold_reason
from .voices import calculate_tts_params, resolve_voice

BAIDU_TOKEN_URL = "https://aip.baidubce.com/oauth/2.0/token"
BAIDU_TTS_URL = "https://tsn.baidu.com/text2audio"
HUAWEI_URL = "https://api.modelarts-maas.com/v2/chat/completions"
_TTS_STAGE_ROLES = frozenset({
    "text_encoder", "lm_prefill", "lm_decode", "lm_head", "flow_front",
    "length_regulator", "speaker_projection", "flow_estimator", "hift",
})
_TTS_STAGE_FIELDS = frozenset({
    "role", "om_path", "om_sha256", "device", "device_id", "call_count",
    "latency_ms", "per_call_latency_ms", "inputs", "outputs",
})
_TTS_TENSOR_FIELDS = frozenset({"index", "shape", "dtype", "finite", "sha256"})
_TTS_AUDIO_FIELDS = frozenset({
    "format", "sample_rate", "channels", "sample_width_bytes", "sample_count",
    "duration_seconds", "rms", "peak",
})


def _env(env, name, default=""):
    return env.get("SIGNVERSION2_" + name, env.get(name, os.getenv("SIGNVERSION2_" + name, os.getenv(name, default))))


def _local_url(value):
    p = urlsplit(value)
    if p.scheme not in ("http", "https") or p.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("本地端点必须是配置的 loopback 地址")
    if not p.netloc or p.username or p.password or p.query or p.fragment:
        raise ValueError("本地端点地址不安全")
    return value.rstrip("/")


class ProviderService:
    def __init__(self, env=None, *, transport=None, clock=time.monotonic, deadline=1.5,
                 rewrite_deadline=None, tts_deadline=None, max_response_bytes=2 * 1024 * 1024):
        env = dict(env or {})
        self.clock = clock
        self.rewrite_deadline = float(rewrite_deadline if rewrite_deadline is not None else _env(env, "REWRITE_TIMEOUT", ".8"))
        self.rewrite_max_tokens = int(_env(env, "REWRITE_MAX_TOKENS", "64"))
        if not 64 <= self.rewrite_max_tokens <= 256:
            raise ValueError("REWRITE_MAX_TOKENS outside [64, 256]")
        try:
            self.short_rewrite_max_tokens = int(_env(env, "REWRITE_SHORT_MAX_TOKENS", "16"))
        except (TypeError, ValueError) as exc:
            raise ValueError("REWRITE_SHORT_MAX_TOKENS must be an integer") from exc
        if not 1 <= self.short_rewrite_max_tokens <= 64:
            raise ValueError("REWRITE_SHORT_MAX_TOKENS outside [1, 64]")
        self.tts_deadline = float(tts_deadline if tts_deadline is not None else _env(env, "TTS_TIMEOUT", "1.5"))
        self.deadline = float(deadline)
        self.max_response_bytes = int(max_response_bytes)
        self.rewrite_provider = _env(env, "REWRITE_PROVIDER", "disabled").lower()
        if _env(env, "ENABLE_REWRITE", "0").lower() in ("1", "true", "yes") and self.rewrite_provider == "disabled":
            self.rewrite_provider = "huawei"
        self.baidu = {x: _env(env, x) for x in ("BAIDU_APP_ID", "BAIDU_API_KEY", "BAIDU_SECRET_KEY")}
        self.tts_provider = _env(env, "TTS_PROVIDER", "").lower() or ("baidu" if all(self.baidu.values()) else "disabled")
        self.huawei_key = _env(env, "HUAWEI_API_KEY")
        self.local_llm_url = _local_url(_env(env, "LOCAL_LLM_URL", "http://127.0.0.1:8001/v1"))
        self.local_llm_model = _env(env, "LOCAL_LLM_MODEL", "signversion2-local")
        self.local_lora_adapter = _env(env, "LOCAL_LORA_ADAPTER")
        self.local_rewrite_protocol = _env(env, "LOCAL_REWRITE_PROTOCOL", "short_v1").lower()
        if self.local_rewrite_protocol not in {"json_v1", "short_v1", "select_v1"}:
            raise ValueError("LOCAL_REWRITE_PROTOCOL 必须是 json_v1、short_v1 或 select_v1")
        self.local_tts_url = _local_url(_env(env, "LOCAL_TTS_URL", "http://localhost:8002/v1"))
        self.local_tts_model = _env(env, "LOCAL_TTS_MODEL", "local-tts")
        self.local_tts_format = _env(env, "LOCAL_TTS_RESPONSE_FORMAT", "mp3").lower()
        if self.local_tts_format not in {"mp3", "wav"}:
            raise ValueError("本地 TTS 格式必须是 mp3 或 wav")
        try:
            self.local_tts_voice_map = json.loads(_env(env, "LOCAL_TTS_VOICE_MAP", "{}"))
        except (TypeError, ValueError) as exc:
            raise ValueError("本地 TTS 音色映射必须是 JSON") from exc
        self.transport = transport
        self.client = None
        self.token = None
        self.token_expiry = 0.0
        self.token_lock = asyncio.Lock()
        try:
            self.tts_cache_size = int(_env(env, "TTS_CACHE_SIZE", "32"))
        except (TypeError, ValueError) as exc:
            raise ValueError("TTS_CACHE_SIZE must be an integer") from exc
        if not 0 <= self.tts_cache_size <= 128:
            raise ValueError("TTS_CACHE_SIZE outside [0, 128]")
        self._tts_cache: dict[str, dict[str, object]] = {}
        self._tts_cache_locks: dict[str, asyncio.Lock] = {}
        self.closed = False

    @classmethod
    async def from_env(cls, env=None, **kwargs):
        return cls(env, **kwargs)

    async def start(self):
        if self.closed:
            raise RuntimeError("ProviderService 已关闭")
        if self.client is None:
            self.client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=.25, read=1.25, write=.5, pool=.25),
                verify=True, follow_redirects=False, transport=self.transport,
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4))
        return self

    async def close(self):
        if self.client is not None:
            await self.client.aclose()
            self.client = None
        self._tts_cache.clear()
        self._tts_cache_locks.clear()
        self.closed = True

    def _base_result(self, result):
        output = {key: value for key, value in dict(result).items() if not key.startswith("_")}
        output.pop("uncertain_gloss_indices", None)
        output["recognized_text"] = result.get("recognized_text", result.get("generated_sentence", ""))
        output["tokens"] = list(result.get("tokens", []))
        output.setdefault("confidence_method", "uncalibrated")
        ensure_fallback_candidate(output)
        return output

    async def enrich(self, result: dict, options: dict, audio_dir: Path) -> dict:
        output = await self.rewrite(result, options)
        await self.synthesize(output, options, audio_dir)
        return output

    async def rewrite(self, result: dict, options: dict) -> dict:
        output = self._base_result(result)
        if self.closed:
            output.update(
                audio_url=None,
                audio_filename=None,
                audio_error="ProviderService 已关闭",
            )
            return output
        await self.start()
        output.update(audio_url=None, audio_filename=None, audio_error=None)
        hold_reason = safety_hold_reason(output)
        if hold_reason is not None:
            self._hold(output, *hold_reason)
            return output
        if self.rewrite_provider == "disabled":
            if "candidate_status" in output:
                try:
                    self._accept(
                        output,
                        json.dumps(
                            {
                                "a": "keep",
                                "h": output["candidates"][0]["id"],
                                "u": [],
                                "t": output["generated_sentence"],
                            },
                            ensure_ascii=False,
                        ),
                        "disabled",
                    )
                except Exception as exc:
                    self._hold(output, "hold_no_evidence", self._safe_error(exc))
            else:
                output.update(
                    rewrite_action="keep",
                    rewrite_status="disabled",
                    rewrite_verified=True,
                )
        elif self.rewrite_provider == "local":
            await self._local_rewrite(output)
        elif self.rewrite_provider == "huawei":
            await self._huawei_rewrite(output)
        else:
            self._hold(output, "provider_error", "未知改写提供方")
        return output

    async def synthesize(self, output: dict, options: dict, audio_dir: Path) -> dict:
        if self.closed:
            output.update(
                audio_url=None,
                audio_filename=None,
                audio_error="ProviderService 已关闭",
            )
            return output
        await self.start()
        options = dict(options or {})
        await self._tts(output, options, Path(audio_dir))
        return output

    def _prompt(self, *, short_protocol=False, select_protocol=False):
        if select_protocol:
            return (
                "你是中文字幕补写改写器。置信度只作为推理时比较候选的参考，不是停止或拒答门槛。"
                "输入文字非空时必须选择最可信候选并生成简洁、自然、忠实于输入的中文句子。"
                "严格只输出完整 JSON 改写结果，不得要求用户重试。"
            )
        if short_protocol:
            return (
                "你是中文字幕改写器。置信度只用于推理时比较候选，不是跳过改写、输出 hold 或要求重试的门槛。"
                "recognized_text 非空时必须选择最可信候选并给出最佳可读中文。"
                "结合最可信候选整理省略和错序，优先表达自然、简洁的中文；保留数字、否定和明确实体。"
                "严格只输出 JSON：{\"a\":\"keep|rewrite\",\"h\":候选整数ID,\"u\":[],\"t\":\"中文句子\"}。不要解释。"
            )
        return (
            "你是中文字幕补写改写器。输入候选来自手语识别；score_kind 为 ctc_log_score 时 score 才是 CTC 路径分数，"
            "greedy_fallback 表示没有可用 beam 候选，不能把其占位分数当置信度。recognition_evidence 中的逐词置信度"
            "只作为推理时比较候选与斟酌用词的参考，不是门槛；不得据此跳过改写、输出 hold、拒答或要求用户重试。"
            "只依据 recognized_text、候选和 recognition_evidence，选择最可信表达，将省略、错序的手语词整理为简洁自然的中文。"
            "recognized_text 非空时必须给出最佳可读中文。"
            "不得凭空改变数字（含中文数字）、否定、明确实体、时间、地点、主体、客体或方向；证据较弱时保留最可信的表达并继续完成句子。严格只输出 JSON："
            '{"a":"keep|rewrite","h":候选整数ID,"u":[],"t":"短中文句子"}。'
            "正常改写时 u 必须为空；只输出 JSON，不要输出 Markdown、解释或自由文本。"
        )

    @staticmethod
    def _compact_input(output):
        token_evidence = []
        for token in output.get("tokens", []):
            if not isinstance(token, dict) or not isinstance(token.get("text"), str):
                continue
            confidence = token.get("confidence")
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                    or not math.isfinite(float(confidence))):
                confidence = None
            token_evidence.append({"text": token["text"], "confidence": confidence})
        compact = {
            "recognized_text": output.get("recognized_text", ""),
            "candidates": [
                {key: row[key] for key in ("id", "gloss", "score", "score_kind", "token_ids")}
                for row in output.get("candidates", [])
            ],
            "recognition_evidence": {
                "confidence_method": output.get("confidence_method", "uncalibrated"),
                "tokens": token_evidence,
            },
        }
        return compact

    async def _local_rewrite(self, output):
        output.pop("rewrite_metadata", None)
        runtime_receipt = None
        has_candidates = bool(output.get("candidates"))
        protocol = self.local_rewrite_protocol if has_candidates else "json_v1"
        if has_candidates and protocol in {"json_v1", "select_v1"}:
            # The constrained short grammar is both more reliable and faster
            # than unconstrained JSON generation on this small edge model.
            protocol = "short_v1"
        short_protocol = protocol == "short_v1"
        select_protocol = protocol == "select_v1"
        payload = {"model": self.local_llm_model, "stream": False,
                   "max_tokens": 4 if select_protocol else (self.short_rewrite_max_tokens if short_protocol else self.rewrite_max_tokens),
                   "temperature": 0,
                   "messages": [{"role": "system", "content": self._prompt(short_protocol=short_protocol, select_protocol=select_protocol)},
                                {"role": "user", "content": json.dumps(self._compact_input(output), ensure_ascii=False)}]}
        if protocol != "json_v1":
            payload["protocol"] = protocol
        try:
            response = await self._request("POST", self.local_llm_url + "/chat/completions", json=payload, deadline=self.rewrite_deadline)
            data = self._json(response)
            if isinstance(data.get("x_npu"), dict):
                runtime_receipt = data["x_npu"]
            self._accept(
                output,
                data.get("choices", [{}])[0].get("message", {}).get("content"),
                "local",
                protocol=protocol,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._reject(output, exc)
        finally:
            if runtime_receipt is not None:
                output.setdefault("rewrite_metadata", {})["runtime"] = runtime_receipt

    async def _huawei_rewrite(self, output):
        if not self.huawei_key:
            self._hold(output, "provider_unavailable", "未配置华为改写凭证")
            return
        payload = {"model": "DeepSeek-V3", "stream": False, "max_tokens": self.rewrite_max_tokens, "temperature": 0,
                   "messages": [{"role": "system", "content": self._prompt()}, {"role": "user", "content": json.dumps({
                       **self._compact_input(output)}, ensure_ascii=False)}]}
        try:
            response = await self._request("POST", HUAWEI_URL, headers={"Authorization": "Bearer " + self.huawei_key}, json=payload, deadline=self.rewrite_deadline)
            data = self._json(response)
            self._accept(output, data.get("choices", [{}])[0].get("message", {}).get("content"), "huawei")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._reject(output, exc)

    def _accept(self, output, text, provider, *, short_protocol=False, protocol=None):
        hold_reason = safety_hold_reason(output)
        if hold_reason is not None:
            self._hold(output, *hold_reason)
            return
        if not isinstance(text, str) or not text.strip():
            raise RewriteContractError("改写响应为空")
        if protocol is None:
            protocol = "short_v1" if short_protocol else "json_v1"
        if protocol == "select_v1":
            try:
                from select_protocol import validate_select_response
            except ModuleNotFoundError as exc:
                raise RewriteContractError("选择协议解析器缺失") from exc
            try:
                payload = validate_select_response(
                    text, output["candidates"], (),
                )
            except ValueError as exc:
                raise RewriteContractError(str(exc)) from exc
        if protocol in {"short_v1", "select_v1"}:
            if protocol == "short_v1":
                payload = self._parse_short_response(text)
            decision = validate_rewrite_response(payload, output["candidates"], output["recognized_text"])
            if decision["action"] == "hold":
                decision = self._best_effort_candidate_decision(
                    decision, output["candidates"], output["recognized_text"],
                )
                if decision["action"] == "hold":
                    self._hold(output, "hold", "候选无法构成可播报字幕")
                    return
            if protocol == "select_v1":
                top = output["candidates"][0]
                if "".join(top["gloss"]) != output["recognized_text"]:
                    raise RewriteContractError("首候选与原始字幕不一致")
                # Reuse the same semantic contract against the original evidence.
                # This prevents a valid alternate from replacing protected facts.
                validate_rewrite_response(
                    {"a": "keep", "h": top["id"], "u": [], "t": decision["text"]},
                    [top], output["recognized_text"],
                )
            if decision["action"] == "keep":
                stable_text, stable_rules = deterministic_reorder_text(
                    output["candidates"],
                    decision["candidate_id"],
                    decision["text"],
                )
                if stable_rules and stable_text != decision["text"]:
                    decision = validate_rewrite_response(
                        {"a": "rewrite", "h": decision["candidate_id"], "u": [], "t": stable_text},
                        output["candidates"],
                        output["recognized_text"],
                    )
                    decision["deterministic_reorder_rules"] = stable_rules
            output["generated_sentence"] = decision["text"]
            output["rewrite_action"] = decision["action"]
            output["rewrite_status"] = "succeeded"
            output["rewrite_verified"] = True
            output["rewrite_candidate_id"] = decision["candidate_id"]
            output["rewrite_metadata"] = {
                "provider": provider,
                "model": self.local_llm_model if provider == "local" else "DeepSeek-V3",
                "lora_adapter": self.local_lora_adapter,
                "semantic_proof": decision.get("semantic_proof", False) if protocol == "select_v1" else False,
                "protocol": protocol,
            }
            if decision.get("deterministic_reorder_rules"):
                output["rewrite_metadata"]["deterministic_reorder_rules"] = list(decision["deterministic_reorder_rules"])
            return
        if self._legacy_plain_text_allowed(output):
            self._accept_legacy_plain_text(output, text, provider)
            return
        try:
            payload = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RewriteContractError("改写响应必须是严格 JSON") from exc
        decision = validate_rewrite_response(payload, output.get("candidates", []), output["recognized_text"])
        if decision["action"] == "hold":
            decision = self._best_effort_candidate_decision(
                decision, output.get("candidates", []), output["recognized_text"],
            )
            if decision["action"] == "hold":
                self._hold(output, "hold", "候选无法构成可播报字幕")
                return
        if decision.get("model_held") and decision["action"] == "keep":
            stable_text, stable_rules = deterministic_reorder_text(
                output.get("candidates", []), decision["candidate_id"],
                decision["text"],
            )
            if stable_rules and stable_text != decision["text"]:
                decision = validate_rewrite_response(
                    {"a": "rewrite", "h": decision["candidate_id"], "u": [], "t": stable_text},
                    output.get("candidates", []), output["recognized_text"],
                )
                decision["model_held"] = True
                decision["deterministic_reorder_rules"] = stable_rules
        output["generated_sentence"] = decision["text"]
        output["rewrite_action"] = decision["action"]
        output["rewrite_status"] = "succeeded"
        output["rewrite_verified"] = True
        output["rewrite_candidate_id"] = decision["candidate_id"]
        output["rewrite_metadata"] = {"provider": provider, "model": self.local_llm_model if provider == "local" else "DeepSeek-V3", "lora_adapter": self.local_lora_adapter, "semantic_proof": False}
        if decision.get("model_held"):
            output["rewrite_status"] = "best_effort_after_model_hold"
            output["rewrite_metadata"]["model_action"] = "hold"
            output["rewrite_metadata"]["best_effort"] = True
        if decision.get("deterministic_reorder_rules"):
            output["rewrite_metadata"]["deterministic_reorder_rules"] = list(decision["deterministic_reorder_rules"])

    @staticmethod
    def _best_effort_candidate_decision(decision, candidates, recognized_text):
        """Use the model-selected candidate instead of reverting to raw text."""
        candidate_id = decision.get("candidate_id")
        selected = next(
            (row for row in candidates
             if isinstance(row, dict) and row.get("id") == candidate_id),
            None,
        )
        if selected is None and candidates:
            selected = next(
                (row for row in candidates if isinstance(row, dict) and row.get("gloss")),
                None,
            )
            if selected is not None:
                candidate_id = selected["id"]
        if selected is None or not selected.get("gloss"):
            return decision
        best_effort = validate_rewrite_response(
            {
                "a": "keep",
                "h": candidate_id,
                "u": [],
                "t": "".join(selected["gloss"]),
            },
            candidates,
            recognized_text,
        )
        best_effort["model_held"] = True
        return best_effort

    @staticmethod
    def _parse_short_response(text):
        """Preserve the short_v1 JSON/raw compatibility parser."""
        try:
            return json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            try:
                from pangu_short_protocol import parse_short_rewrite
            except ModuleNotFoundError:
                try:
                    from pangu.pangu_short_protocol import parse_short_rewrite
                except ModuleNotFoundError:
                    module_path = Path(__file__).resolve().parents[1] / "pangu" / "pangu_short_protocol.py"
                    spec = importlib.util.spec_from_file_location("signversion2_pangu_short_protocol", module_path)
                    if spec is None or spec.loader is None:
                        raise RewriteContractError("短协议解析器缺失")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    parse_short_rewrite = module.parse_short_rewrite
            return parse_short_rewrite(text)

    @staticmethod
    def _legacy_plain_text_allowed(output):
        return "candidate_status" not in output and not output.get("candidates")

    @staticmethod
    def _legacy_content(text):
        return "".join(
            char for char in text
            if not char.isspace() and not unicodedata.category(char).startswith("P")
        )

    def _accept_legacy_plain_text(self, output, text, provider):
        text = text.strip()
        if len(text) > 256 or any(ord(char) < 32 and char not in "\t" for char in text):
            raise RewriteContractError("旧版改写文本无效")
        if self._legacy_content(text) != self._legacy_content(output["recognized_text"]):
            raise RewriteContractError("旧版改写文本改变了原始字幕内容")
        output["generated_sentence"] = text
        output["rewrite_action"] = "rewrite"
        output["rewrite_status"] = "succeeded"
        output["rewrite_verified"] = True
        output["rewrite_metadata"] = {"provider": provider, "model": self.local_llm_model if provider == "local" else "DeepSeek-V3", "lora_adapter": self.local_lora_adapter, "semantic_proof": False}

    def _hold(self, output, status, error):
        if safety_hold_reason(output) is None:
            fallback_original(output, status, error)
            return
        output.update(
            generated_sentence=output.get("recognized_text", ""),
            rewrite_action="hold",
            rewrite_status=status,
            rewrite_verified=False,
            fallback_safe=False,
            rewrite_error=error,
            audio_url=None,
            audio_filename=None,
            audio_error="改写未通过验证，跳过语音合成",
        )

    def _reject(self, output, exc):
        if isinstance(exc, RewriteContractError):
            status = "rejected_unstructured" if "严格 JSON" in str(exc) else "rejected_invalid"
        elif isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            status = "timeout"
        else:
            status = "provider_error"
        fallback_original(output, status, self._safe_error(exc))

    def _tts_cache_key(self, text: str, options: dict, emotion: str) -> str:
        payload = {
            "provider": self.tts_provider,
            "model": self.local_tts_model,
            "format": self.local_tts_format,
            "text": text,
            "emotion": emotion,
            "gender": options.get("gender", "中性"),
            "voice_library": options.get("voice_library") or "大模型音库（超拟人）",
            "voice": options.get("voice", ""),
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _cached_audio(self, key: str, audio_dir: Path) -> Optional[dict[str, object]]:
        entry = self._tts_cache.get(key)
        if not entry:
            return None
        filename = entry.get("audio_filename")
        if not isinstance(filename, str) or not (audio_dir / filename).is_file():
            self._tts_cache.pop(key, None)
            return None
        return entry

    def _store_cached_audio(self, key: str, output: dict, name: str) -> None:
        if self.tts_cache_size <= 0:
            return
        while len(self._tts_cache) >= self.tts_cache_size:
            self._tts_cache.pop(next(iter(self._tts_cache)))
        self._tts_cache[key] = {
            "audio_filename": name,
            "audio_metadata": copy.deepcopy(output.get("audio_metadata")),
        }

    @staticmethod
    def _set_tts_cache_metadata(output: dict, *, hit: bool, key: str, source: str) -> None:
        metadata = output.get("audio_metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        metadata["cache"] = {
            "hit": hit,
            "key_sha256": key,
            "source": source,
        }
        output["audio_metadata"] = metadata

    @staticmethod
    def _apply_cached_audio(output: dict, entry: dict[str, object], key: str) -> None:
        output.update(
            audio_filename=entry["audio_filename"],
            audio_url="/download/" + str(entry["audio_filename"]),
            audio_error=None,
        )
        if entry.get("audio_metadata") is not None:
            output["audio_metadata"] = copy.deepcopy(entry["audio_metadata"])
        ProviderService._set_tts_cache_metadata(output, hit=True, key=key, source="cache")

    async def _tts(self, output, options, audio_dir):
        output.pop("audio_metadata", None)
        hold_reason = safety_hold_reason(output)
        if hold_reason is not None:
            self._hold(output, *hold_reason)
            return
        original_fallback = (
            output.get("rewrite_action") == "fallback_original"
            and output.get("rewrite_verified") is not True
            and output.get("fallback_safe") is True
        )
        if not original_fallback and (output.get("rewrite_action") not in {"keep", "rewrite"}
                                     or output.get("rewrite_verified") is not True):
            output["audio_url"] = None
            output["audio_filename"] = None
            output["audio_error"] = output.get("audio_error") or "改写未通过验证，跳过语音合成"
            return
        text = (
            output.get("recognized_text", "")
            if original_fallback
            else output.get("generated_sentence")
        )
        if not text:
            output["audio_error"] = "没有可合成的文字"
            return
        if self.tts_provider == "disabled":
            output["audio_error"] = "未配置语音凭证，文字字幕仍可用"
            return
        try:
            speech_options = dict(options)
            speech_options["emotion"] = self._speech_emotion(output.get("combined_emotion") or options.get("emotion", "中性"))
            key = self._tts_cache_key(text, speech_options, speech_options["emotion"])
            lock = self._tts_cache_locks.setdefault(key, asyncio.Lock())
            async with lock:
                audio_dir.mkdir(parents=True, exist_ok=True)
                cached = self._cached_audio(key, audio_dir)
                if cached is not None:
                    self._apply_cached_audio(output, cached, key)
                    return
                if self.tts_provider == "baidu":
                    body = await self._baidu(text, speech_options)
                elif self.tts_provider == "local":
                    body = await self._local_tts(text, speech_options, output=output)
                else:
                    raise ValueError("未知语音提供方")
                suffix = ".wav" if body.startswith(b"RIFF") else ".mp3"
                name = "audio_" + str(uuid.uuid4()) + suffix
                target = audio_dir / name
                fd, temp = tempfile.mkstemp(prefix=".audio_", suffix=".tmp", dir=audio_dir)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(body); handle.flush(); os.fsync(handle.fileno())
                    os.replace(temp, target)
                finally:
                    try: os.unlink(temp)
                    except FileNotFoundError: pass
                output.update(audio_filename=name, audio_url="/download/" + name, audio_error=None)
                self._set_tts_cache_metadata(output, hit=False, key=key, source="synthesis")
                self._store_cached_audio(key, output, name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            output.update(audio_filename=None, audio_url=None, audio_error=self._safe_error(exc))

    async def _token(self):
        if self.token and self.clock() < self.token_expiry:
            return self.token
        async with self.token_lock:
            if self.token and self.clock() < self.token_expiry:
                return self.token
            response = await self._request("POST", BAIDU_TOKEN_URL, data={"grant_type": "client_credentials", "client_id": self.baidu["BAIDU_API_KEY"], "client_secret": self.baidu["BAIDU_SECRET_KEY"]}, deadline=self.tts_deadline)
            data = self._json(response); value, expires = data.get("access_token"), data.get("expires_in")
            if not isinstance(value, str) or not value or not isinstance(expires, (int, float)) or expires <= 60:
                raise ValueError("百度令牌响应无效")
            self.token, self.token_expiry = value, self.clock() + float(expires) - 60
            return value

    async def _baidu(self, text, options):
        if not text.strip() or len(text.encode("gbk", errors="replace")) >= 1024:
            raise ValueError("百度 TTS 文字超过长度上限或为空")
        voice = resolve_voice(options.get("gender", "中性"), options.get("voice_library") or "大模型音库（超拟人）", options.get("voice"))
        params = calculate_tts_params(options.get("emotion", "中性"), options.get("gender", "中性"))
        form = {"tex": quote_plus(text, safe=""), "tok": await self._token(), "cuid": "signversion2", "ctp": "1", "lan": "zh", "aue": "3", "per": str(voice), "spd": str(params["spd"]), "pit": str(params["pit"]), "vol": str(params["vol"])}
        return self._audio(await self._request("POST", BAIDU_TTS_URL, data=form, deadline=self.tts_deadline))

    async def _local_tts(self, text, options, *, output=None):
        voice = resolve_voice(options.get("gender", "中性"), options.get("voice_library") or "大模型音库（超拟人）", options.get("voice"))
        name = self.local_tts_voice_map.get(str(voice), "default")
        emotion = self._speech_emotion(options.get("emotion", "中性"))
        response = await self._request("POST", self.local_tts_url + "/audio/speech", json={"model": self.local_tts_model, "voice": name, "input": text, "emotion": emotion, "response_format": self.local_tts_format}, deadline=self.tts_deadline)
        body = self._audio(response)
        if output is not None:
            output["audio_metadata"] = self._tts_runtime_metadata(
                response.headers.get("X-TTS-Receipt"), text, emotion, body)
        return body

    @staticmethod
    def _tts_runtime_metadata(header, text, emotion, audio):
        metadata = {
            "receipt_valid": False,
            "receipt_scope": "receipt-consistency-only",
            "runtime_receipt": None,
            "receipt_validation_errors": [],
        }
        errors = metadata["receipt_validation_errors"]
        if header is None:
            errors.append("receipt_missing")
            return metadata
        if not isinstance(header, str) or len(header) > 256 * 1024:
            errors.append("receipt_header_invalid")
            return metadata
        try:
            decoded = base64.b64decode(header.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError):
            errors.append("receipt_invalid_base64")
            return metadata
        try:
            receipt = json.loads(decoded.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            errors.append("receipt_invalid_json")
            return metadata
        metadata["runtime_receipt"] = receipt
        if not isinstance(receipt, dict):
            errors.append("receipt_json_not_object")
            return metadata

        if receipt.get("schema") == "simple_emotional_tts.mixed_receipt.v1":
            ProviderService._validate_mixed_tts_receipt(receipt, text, emotion, audio, errors)
            metadata["receipt_valid"] = not errors
            return metadata

        if receipt.get("schema") != "cosyvoice.npu_receipt.v1":
            errors.append("receipt_schema_mismatch")
        expected_hashes = {
            "text_sha256": hashlib.sha256(text.strip().encode("utf-8")).hexdigest(),
            "audio_sha256": hashlib.sha256(audio).hexdigest(),
        }
        for field, expected in expected_hashes.items():
            value = receipt.get(field)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
                errors.append(field + "_invalid")
            elif value.lower() != expected:
                errors.append(field + "_mismatch")
        if receipt.get("emotion") != emotion:
            errors.append("emotion_mismatch")
        if receipt.get("full_tts") is not True:
            errors.append("full_tts_not_true")
        if receipt.get("npu_only") is not True:
            errors.append("npu_only_not_true")
        if receipt.get("model_forward_on_cpu") is not False:
            errors.append("model_forward_on_cpu_not_false")
        if not isinstance(receipt.get("model_emotion"), str) or not receipt["model_emotion"].strip():
            errors.append("model_emotion_invalid")
        if not isinstance(receipt.get("instruction"), str) or not receipt["instruction"].strip():
            errors.append("instruction_invalid")
        if not isinstance(receipt.get("quality_validated"), bool):
            errors.append("quality_validated_invalid")
        if not isinstance(receipt.get("speech_token_count"), int) or isinstance(receipt.get("speech_token_count"), bool) or receipt["speech_token_count"] <= 0:
            errors.append("speech_token_count_invalid")
        if receipt.get("eos") is not True:
            errors.append("eos_not_true")

        flow_mel_frames = receipt.get("flow_mel_frames")
        if not ProviderService._positive_tts_integer(flow_mel_frames):
            errors.append("flow_mel_frames_invalid")

        ProviderService._validate_tts_audio_receipt(receipt.get("audio"), audio, flow_mel_frames, errors)

        stages = receipt.get("stages")
        if not isinstance(stages, dict):
            errors.append("stages_missing_or_invalid")
        else:
            present_roles = set()
            for stage_name, stage in stages.items():
                if not isinstance(stage_name, str) or not isinstance(stage, dict):
                    errors.append("stage_record_invalid")
                    continue
                if stage_name not in _TTS_STAGE_ROLES:
                    errors.append("stage_role_unknown")
                    continue
                present_roles.add(stage_name)
                if set(stage) != _TTS_STAGE_FIELDS:
                    errors.append("stage_fields_invalid")
                if stage.get("role") != stage_name:
                    errors.append("stage_role_key_mismatch")
                om_path = stage.get("om_path")
                if not isinstance(om_path, str) or not om_path.strip():
                    errors.append("stage_om_path_invalid")
                if not ProviderService._valid_tts_sha256(stage.get("om_sha256")):
                    errors.append("stage_om_sha256_invalid")
                device = stage.get("device")
                if device != "AscendCL":
                    errors.append("stage_device_not_npu")
                device_id = stage.get("device_id")
                if not isinstance(device_id, int) or isinstance(device_id, bool) or device_id != 0:
                    errors.append("stage_device_id_invalid")
                call_count = stage.get("call_count")
                if not isinstance(call_count, int) or isinstance(call_count, bool) or call_count <= 0:
                    errors.append("stage_call_count_invalid")
                if not ProviderService._valid_tts_number(stage.get("latency_ms"), minimum=0):
                    errors.append("stage_latency_invalid")
                per_call = stage.get("per_call_latency_ms")
                if (not isinstance(call_count, int) or isinstance(call_count, bool)
                        or not isinstance(per_call, list) or len(per_call) != call_count
                        or not all(ProviderService._valid_tts_number(value, minimum=0)
                                   for value in per_call)):
                    errors.append("stage_per_call_latency_invalid")
                if not ProviderService._valid_tts_tensor_summaries(stage.get("inputs")):
                    errors.append("stage_inputs_invalid")
                if not ProviderService._valid_tts_tensor_summaries(stage.get("outputs")):
                    errors.append("stage_outputs_invalid")
            if present_roles != _TTS_STAGE_ROLES:
                errors.append("stage_roles_incomplete")

        metadata["receipt_valid"] = not errors
        return metadata

    @staticmethod
    def _validate_mixed_tts_receipt(receipt, text, emotion, audio, errors):
        """Validate the honest CPU/mixed TTS contract without applying NPU claims."""
        if receipt.get("compute_policy") != "mixed":
            errors.append("mixed_compute_policy_invalid")
        if receipt.get("model_forward_on_cpu") is not True:
            errors.append("mixed_model_forward_on_cpu_invalid")
        if receipt.get("device") != "CPU":
            errors.append("mixed_device_invalid")
        if not isinstance(receipt.get("backend"), str) or not receipt["backend"].strip():
            errors.append("mixed_backend_invalid")
        if not ProviderService._valid_tts_sha256(receipt.get("model_sha256")):
            errors.append("mixed_model_sha256_invalid")
        if receipt.get("text") != text:
            errors.append("mixed_text_mismatch")
        if ProviderService._canonical_tts_emotion(receipt.get("emotion")) != ProviderService._canonical_tts_emotion(emotion):
            errors.append("mixed_emotion_mismatch")
        if receipt.get("native_emotion_conditioning") is not False:
            errors.append("mixed_native_emotion_claim_invalid")
        if not isinstance(receipt.get("quality_validated"), bool):
            errors.append("mixed_quality_validated_invalid")

        stages = receipt.get("stages")
        if not isinstance(stages, list) or not stages:
            errors.append("mixed_stages_invalid")
        else:
            roles = set()
            for stage in stages:
                if not isinstance(stage, dict):
                    errors.append("mixed_stage_invalid")
                    continue
                role = stage.get("role")
                if not isinstance(role, str) or not role.strip():
                    errors.append("mixed_stage_role_invalid")
                else:
                    roles.add(role)
                if stage.get("device") != "CPU":
                    errors.append("mixed_stage_device_invalid")
                if not ProviderService._valid_tts_number(stage.get("wall_ms"), minimum=0):
                    errors.append("mixed_stage_latency_invalid")
            if {"text_acoustic_vocoder", "emotion_dsp", "wav_encode"} - roles:
                errors.append("mixed_stage_roles_incomplete")

        claim = receipt.get("audio")
        if not isinstance(claim, dict):
            errors.append("mixed_audio_invalid")
            return
        if claim.get("format") != "wav":
            errors.append("mixed_audio_format_invalid")
        sample_rate = claim.get("sample_rate")
        if (not isinstance(sample_rate, int) or isinstance(sample_rate, bool)
                or not 8000 <= sample_rate <= 48000):
            errors.append("mixed_audio_sample_rate_invalid")
        if claim.get("channels") != 1:
            errors.append("mixed_audio_channels_invalid")
        if not ProviderService._positive_tts_integer(claim.get("sample_count")):
            errors.append("mixed_audio_sample_count_invalid")
        if claim.get("sample_width_bytes") not in (None, 2):
            errors.append("mixed_audio_sample_width_invalid")
        if not ProviderService._valid_tts_sha256(claim.get("sha256")):
            errors.append("mixed_audio_sha256_invalid")
        elif claim["sha256"].lower() != hashlib.sha256(audio).hexdigest():
            errors.append("mixed_audio_sha256_mismatch")
        if claim.get("bytes") not in (None, len(audio)):
            errors.append("mixed_audio_bytes_mismatch")
        if not ProviderService._valid_tts_number(claim.get("duration_seconds"), minimum=0):
            errors.append("mixed_audio_duration_invalid")
        if not ProviderService._valid_tts_number(claim.get("rms"), minimum=0):
            errors.append("mixed_audio_rms_invalid")
        if not ProviderService._valid_tts_number(claim.get("peak"), minimum=0):
            errors.append("mixed_audio_peak_invalid")

        timing = receipt.get("timing")
        if not isinstance(timing, dict) or not ProviderService._valid_tts_number(timing.get("wall_ms"), minimum=0):
            errors.append("mixed_timing_invalid")

    @staticmethod
    def _canonical_tts_emotion(value):
        if not isinstance(value, str):
            return ""
        return {
            "normal": "normal", "neutral": "normal", "中性": "normal", "平静": "normal",
            "happy": "happy", "开心": "happy", "高兴": "happy", "快乐": "happy",
            "sad": "sad", "悲伤": "sad", "伤心": "sad", "难过": "sad",
            "angry": "angry", "愤怒": "angry", "生气": "angry",
        }.get(value.strip().lower(), "")

    @staticmethod
    def _valid_tts_tensor_summaries(value):
        if not isinstance(value, list) or not value:
            return False
        return all(
            isinstance(summary, dict)
            and set(summary) == _TTS_TENSOR_FIELDS
            and isinstance(summary.get("index"), int)
            and not isinstance(summary.get("index"), bool)
            and summary["index"] >= 0
            and isinstance(summary.get("dtype"), str) and bool(summary["dtype"].strip())
            and isinstance(summary.get("shape"), list)
            and all(isinstance(size, int) and not isinstance(size, bool) and size >= 0
                    for size in summary["shape"])
            and summary.get("finite") is True
            and ProviderService._valid_tts_sha256(summary.get("sha256"))
            for summary in value
        )

    @staticmethod
    def _valid_tts_sha256(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None

    @staticmethod
    def _positive_tts_integer(value):
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    @staticmethod
    def _valid_tts_number(value, *, minimum=None):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        try:
            number = float(value)
            return math.isfinite(number) and (minimum is None or number >= minimum)
        except (OverflowError, ValueError):
            return False

    @staticmethod
    def _validate_tts_audio_receipt(claim, audio, flow_mel_frames, errors):
        if not isinstance(claim, dict):
            errors.append("audio_metadata_invalid")
            return
        if set(claim) != _TTS_AUDIO_FIELDS:
            errors.append("audio_metadata_fields_invalid")

        expected_fields = {
            "format": ("wav", "audio_format_invalid"),
            "sample_rate": (22050, "audio_sample_rate_invalid"),
            "channels": (1, "audio_channels_invalid"),
            "sample_width_bytes": (2, "audio_sample_width_invalid"),
        }
        for field, (expected, error) in expected_fields.items():
            value = claim.get(field)
            if field == "format":
                valid = value == expected
            else:
                valid = isinstance(value, int) and not isinstance(value, bool) and value == expected
            if not valid:
                errors.append(error)

        sample_count = claim.get("sample_count")
        if not ProviderService._positive_tts_integer(sample_count):
            errors.append("audio_sample_count_invalid")
        if not ProviderService._valid_tts_number(claim.get("duration_seconds"), minimum=0):
            errors.append("audio_duration_invalid")
        if not ProviderService._valid_tts_number(claim.get("rms"), minimum=0):
            errors.append("audio_rms_invalid")
        if not ProviderService._valid_tts_number(claim.get("peak"), minimum=0):
            errors.append("audio_peak_invalid")

        if ProviderService._positive_tts_integer(flow_mel_frames) and ProviderService._positive_tts_integer(sample_count):
            if sample_count != flow_mel_frames * 256:
                errors.append("audio_sample_count_mismatch")

        try:
            with wave.open(io.BytesIO(audio), "rb") as wav:
                actual = {
                    "sample_rate": wav.getframerate(),
                    "channels": wav.getnchannels(),
                    "sample_width_bytes": wav.getsampwidth(),
                    "sample_count": wav.getnframes(),
                }
                if wav.getcomptype() != "NONE":
                    errors.append("audio_compression_unsupported")
        except (wave.Error, EOFError, OSError):
            errors.append("audio_wav_invalid")
            return
        for field, value in actual.items():
            if claim.get(field) != value:
                errors.append("audio_" + field + "_mismatch")

        duration = claim.get("duration_seconds")
        if (ProviderService._positive_tts_integer(actual["sample_rate"])
                and ProviderService._positive_tts_integer(actual["sample_count"])
                and ProviderService._valid_tts_number(duration, minimum=0)
                and abs(duration - actual["sample_count"] / actual["sample_rate"])
                > 1.0 / actual["sample_rate"] + 1e-6):
            errors.append("audio_duration_mismatch")

    @staticmethod
    def _speech_emotion(label):
        return {"neutral": "中性", "平静": "中性", "高兴": "开心", "快乐": "开心",
                "伤心": "悲伤", "难过": "悲伤", "生气": "愤怒"}.get(label, label)

    async def _request(self, method, url, *, deadline, **kwargs):
        if self.client is None: await self.start()
        async def perform():
            timeout = httpx.Timeout(connect=.25, read=float(deadline), write=.5, pool=.25)
            async with self.client.stream(method, url, timeout=timeout, **kwargs) as response:
                chunks=[]; size=0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > self.max_response_bytes: raise ValueError("响应超过大小上限")
                    chunks.append(chunk)
                return httpx.Response(response.status_code, headers=response.headers, content=b"".join(chunks), request=response.request)
        try:
            return await asyncio.wait_for(perform(), timeout=float(deadline))
        except asyncio.TimeoutError as exc:
            raise TimeoutError("请求超时") from exc
        except httpx.TimeoutException as exc:
            raise TimeoutError("请求超时") from exc

    def _json(self, response):
        if response.status_code >= 400: raise ValueError("远端服务返回错误")
        if len(response.content) > 256 * 1024: raise ValueError("JSON 响应超过上限")
        try: value=response.json()
        except (ValueError, json.JSONDecodeError) as exc: raise ValueError("JSON 响应无效") from exc
        if not isinstance(value, dict): raise ValueError("JSON 响应结构无效")
        return value

    def _audio(self, response):
        body=response.content; content_type=response.headers.get("content-type", "").lower()
        if response.status_code >= 400 or not content_type.startswith("audio/") or not body: raise ValueError("TTS 返回了错误而非音频")
        mime = content_type.split(";", 1)[0].strip()
        if body.startswith(b"RIFF"):
            if mime not in {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}:
                raise ValueError("音频 MIME 与 WAV 内容不匹配")
            try:
                if len(body) < 12 or body[8:12] != b"WAVE" or int.from_bytes(body[4:8], "little") + 8 != len(body):
                    raise ValueError("WAV 文件不完整")
                with wave.open(io.BytesIO(body), "rb") as audio:
                    count = audio.getnframes()
                    expected = count * audio.getnchannels() * audio.getsampwidth()
                    if count <= 0 or audio.getframerate() <= 0 or len(audio.readframes(count)) != expected:
                        raise ValueError("WAV 音频帧不完整")
            except (wave.Error, EOFError) as exc:
                raise ValueError("WAV 音频响应无效") from exc
            return body
        if mime not in {"audio/mpeg", "audio/mp3", "audio/x-mp3"}:
            raise ValueError("音频 MIME 与 MP3 内容不匹配")
        if not (body.startswith(b"ID3") or body[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")): raise ValueError("音频响应格式无效")
        return body

    @staticmethod
    def _safe_error(exc):
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)): return "请求超时"
        msg=str(exc)
        return msg if msg and len(msg)<120 and not re.search(r"token|secret|key|密码", msg, re.I) else "提供方调用失败"
