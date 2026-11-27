"""盘古 1B LoRA 训练准备与审核闸门。

此模块只使用 Python 标准库，供 validate、dry-run 和数据转换使用。
它不读取模型权重，也不导入 torch、transformers 或 torch_npu。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PANGU_SCHEMA_VERSION = 2
PANGU_VOCAB_SIZE = 153376
PANGU_EOS_TOKEN_ID = 45892
PANGU_PAD_TOKEN_ID = 0
PANGU_MAX_POSITION_EMBEDDINGS = 32768
PANGU_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '[unused9]系统：[unused10]' }}"
    "{% endif %}"
    "{% if message['role'] == 'system' %}"
    "{{ '[unused9]系统：' + message['content'] + '[unused10]' }}"
    "{% endif %}"
    "{% if message['role'] == 'assistant' %}"
    "{{'[unused9]助手：' + message['content'] + '[unused10]'}}"
    "{% endif %}"
    "{% if message['role'] == 'tool' %}"
    "{{'[unused9]工具：' + message['content'] + '[unused10]'}}"
    "{% endif %}"
    "{% if message['role'] == 'function' %}"
    "{{'[unused9]方法：' + message['content'] + '[unused10]'}}"
    "{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{'[unused9]用户：' + message['content'] + '[unused10]'}}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '[unused9]助手：' }}{% endif %}"
)

# 该指纹只适用于本批检查过的官方源码形态。任何版本漂移均拒绝适配。
KNOWN_MODELING_SHA256 = "f15eaf322af8a0b0f16b26795eb68af836179413d3dbfa4dc44505db6c8b0d6f"
KNOWN_CONFIGURATION_SHA256 = "7694a0e7b59d7ec2eeebc2fd058f02fe4dc4464b27f82839fc9f425a88555a3a"

# 这些是本批只读核对过的 tokenizer/config 文件，不由运行时 size 推导。
PANGU_TOKENIZER_FILE_SHA256 = {
    "config.json": "5d0c201df44b8bf3e7f7db5485177ea89327f1b591dedccc79858bde12ebef16",
    "tokenizer_config.json": "acb88eac57f8765fedf34e9c10bc16d55c46f0902b0fea74fbf041daca2667ae",
    "tokenizer.model": "6b16f1558c0cd4ae6ef1a2c605713be0a514f50e1ce2d2c878979ce988c148ec",
    "special_tokens_map.json": "b34cf5e7c7660889303b6e2d0a346c440356385c9db551d06f6615cf9fc600d1",
}
PANGU_TRANSFORMERS_VERSION = "4.53.2"

ALLOWED_SOURCE_TYPES = frozenset(
    {"human_reviewed", "teacher_reviewed", "synthetic_reviewed"}
)
PILOT_SOURCE_TYPE = "synthetic_text_only"
PILOT_REVIEW_TYPE = "independent_model_review"
APPROVED_REVIEW_STATUS = "approved"
SUPPORTED_ACTIONS = frozenset({"keep", "rewrite", "hold"})
STUDENT_INPUT_FIELDS = frozenset(
    {
        "text",
        "tokens",
        "hypotheses",
        "candidate_context",
        "selected_hypothesis",
        "candidate_evidence",
        "evidence",
    }
)
HYPOTHESIS_FIELDS = frozenset({"id", "text", "tokens"})
CANDIDATE_CONTEXT_FIELDS = frozenset(
    {
        "score_source",
        "ranked_hypotheses",
        "margin_tier",
        "ambiguity_tags",
        "uncertain_spans",
    }
)
ALLOWED_SCORE_SOURCES = frozenset(
    {
        "synthetic_nonprobabilistic",
        "ctc_log_score_uncalibrated",
        "calibrated_correctness",
    }
)
ALLOWED_MARGIN_TIERS = frozenset({"clear", "close", "tie", "unknown"})
ALLOWED_AMBIGUITY_TAGS = frozenset(
    {"entity", "number_time", "negation", "role_direction", "lexical", "missing_context"}
)
EVIDENCE_FIELDS = frozenset({"selected_hypothesis", "facts"})
EVIDENCE_FACT_FIELDS = frozenset({"hypothesis_id", "text"})
REVIEW_DECISION_FIELDS = frozenset(
    {
        "id",
        "decision",
        "review_type",
        "reviewer_model",
        "source_row_sha256",
        "reason",
        "reviewer_note",
        "reviewer_notes",
    }
)
REQUIRED_REVIEW_DECISION_FIELDS = frozenset(
    {"id", "decision", "review_type", "reviewer_model", "source_row_sha256"}
)
CUDA_COPY_FILES = (
    "configuration_openpangu_dense.py",
    "modeling_openpangu_dense.py",
)
EXPECTED_PILOT_ISOLATION_REASONS = frozenset({"review_decision_not_approve"})


class TrainingDataRefusal(ValueError):
    """数据或源码不满足安全闸门时抛出。"""


class _ReviewProblem(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Rejection:
    index: int
    record_id: str | None
    reason: str
    detail: str


@dataclass(frozen=True)
class PreparedRecord:
    id: str
    source_type: str
    source_id: str
    group_id: str
    teacher_model: str
    review_status: str
    action: str
    unresolved_indices: tuple[int, ...]
    hypothesis_id: int | None
    prompt: str
    target: str
    pilot_review: Mapping[str, str] | None = None

    def as_json_record(self, split: str | None = None) -> dict[str, Any]:
        value: dict[str, Any] = {
            "id": self.id,
            "source_type": self.source_type,
            "source_id": self.source_id,
            "group_id": self.group_id,
            "teacher_model": self.teacher_model,
            "review_status": self.review_status,
            "action": self.action,
            "unresolved_indices": list(self.unresolved_indices),
            "prompt": self.prompt,
            "target": self.target,
        }
        if split is not None:
            value["split"] = split
        if self.pilot_review is not None:
            value["pilot_review"] = dict(self.pilot_review)
        return value

    def as_json(self, split: str | None = None) -> str:
        return _compact_json(self.as_json_record(split=split))


@dataclass(frozen=True)
class GateResult:
    accepted: tuple[PreparedRecord, ...]
    rejected: tuple[Rejection, ...]
    review_rejections: tuple[Rejection, ...] = ()

    @property
    def gate_approved(self) -> bool:
        if not self.accepted or self.review_rejections:
            return False
        if any(record.pilot_review is not None for record in self.accepted):
            # 只有审核文件明确 decision=reject/needs_human 的 pilot 行可隔离；
            # 缺审核、错 hash、重复审核或 schema/source 错误都使总闸门失败。
            return all(
                item.reason in EXPECTED_PILOT_ISOLATION_REASONS
                for item in self.rejected
            ) and all(record.pilot_review is not None for record in self.accepted)
        return not self.rejected


@dataclass(frozen=True)
class PreparationResult:
    gate: GateResult
    splits: Mapping[str, tuple[PreparedRecord, ...]]
    manifest: Mapping[str, Any]


class _RecordProblem(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(_compact_json(value).encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise TrainingDataRefusal(f"无法读取用于指纹的文件：{path}") from error
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def verify_file_sha256s(directory: str | Path, expected: Mapping[str, str]) -> dict[str, str]:
    """按文件内容核对固定材料指纹；不使用文件大小冒充内容指纹。"""
    root = Path(directory)
    if not root.is_dir():
        raise TrainingDataRefusal(f"模型/源码目录不存在：{root}")
    actual: dict[str, str] = {}
    for relative, expected_hash in expected.items():
        path = root / relative
        if not path.is_file():
            raise TrainingDataRefusal(f"缺少已核对材料文件：{path}")
        if not _is_sha256(expected_hash):
            raise TrainingDataRefusal(f"材料指纹配置无效：{relative}")
        actual_hash = _sha256_file(path)
        actual[relative] = actual_hash
        if actual_hash.lower() != expected_hash.lower():
            raise TrainingDataRefusal(
                f"材料文件指纹不匹配：{relative}，期望 {expected_hash.lower()}，实际 {actual_hash}"
            )
    return actual


def source_row_sha256(line: str | bytes) -> str:
    """计算原始 UTF8 单行去掉行尾换行后的 SHA256。"""
    if isinstance(line, bytes):
        payload = line.rstrip(b"\r\n")
    elif isinstance(line, str):
        payload = line.rstrip("\r\n").encode("utf-8")
    else:
        raise TypeError("line 必须是 str 或 bytes")
    return _sha256_bytes(payload)


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _RecordProblem(f"{field}_missing", f"{field} 必须是非空字符串")
    return value


def load_jsonl_with_fingerprints(
    path: str | Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """读取 JSONL，并按原始字节行记录去换行指纹，不重新序列化。"""
    source = Path(path)
    rows: list[dict[str, Any]] = []
    fingerprints: list[str] = []
    with source.open("rb") as handle:
        for index, raw_line in enumerate(handle):
            line = raw_line.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                detail = getattr(error, "msg", str(error))
                raise TrainingDataRefusal(
                    f"第 {index + 1} 行不是有效 UTF8 JSON：{detail}"
                ) from error
            rows.append(value)
            fingerprints.append(source_row_sha256(line))
    return rows, fingerprints


def load_review_decisions(path: str | Path) -> list[dict[str, Any]]:
    """读取独立审核 JSONL；审核行自身无权改变原始记录状态。"""
    source = Path(path)
    rows: list[dict[str, Any]] = []
    with source.open("rb") as handle:
        for index, raw_line in enumerate(handle):
            line = raw_line.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                detail = getattr(error, "msg", str(error))
                raise TrainingDataRefusal(
                    f"审核文件第 {index + 1} 行不是有效 UTF8 JSON：{detail}"
                ) from error
            rows.append(value)
    return rows


def _validate_tokens(value: Any, field: str) -> list[int | str]:
    if not isinstance(value, list) or not value:
        raise _RecordProblem(f"{field}_invalid", f"{field} 必须是非空 token 列表")
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, str))
        or (isinstance(item, int) and item < 0)
        or (isinstance(item, str) and not item.strip())
        for item in value
    ):
        raise _RecordProblem(f"{field}_invalid", f"{field} 只能包含非空字符串 token 或非负整数 token id")
    return list(value)


def _normalize_hypotheses(
    value: Any,
    *,
    require_tokens: bool = False,
) -> tuple[list[dict[str, Any]], set[int]]:
    if not isinstance(value, list) or not value:
        raise _RecordProblem("hypotheses_invalid", "hypotheses 必须是非空列表")

    normalized: list[dict[str, Any]] = []
    ids: set[int] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise _RecordProblem("hypothesis_invalid", "每个 hypothesis 必须是对象")
        if set(item) - HYPOTHESIS_FIELDS:
            raise _RecordProblem(
                "input_field_not_allowed",
                "hypothesis 只允许 id、text、tokens 字段",
            )
        hypothesis_id = item.get("id")
        if isinstance(hypothesis_id, bool) or not isinstance(hypothesis_id, int) or hypothesis_id < 0:
            raise _RecordProblem("hypothesis_id_invalid", "hypothesis.id 必须是非负整数")
        if hypothesis_id in ids:
            raise _RecordProblem("hypothesis_id_duplicate", "hypothesis.id 不能重复")
        ids.add(hypothesis_id)

        normalized_item: dict[str, Any] = {"id": hypothesis_id}
        has_text = "text" in item
        has_tokens = "tokens" in item
        if require_tokens and not has_tokens:
            raise _RecordProblem(
                "hypothesis_tokens_required",
                "v2 hypothesis 必须只使用 tokens 字段",
            )
        if has_text and has_tokens:
            raise _RecordProblem(
                "hypothesis_content_ambiguous",
                "hypothesis 只能提供 text 或 tokens 其中一个字段",
            )
        if has_text:
            if not isinstance(item["text"], str) or not item["text"].strip():
                raise _RecordProblem("hypothesis_text_invalid", "hypothesis.text 必须是非空字符串")
            normalized_item["text"] = item["text"]
        if has_tokens:
            normalized_item["tokens"] = _validate_tokens(item["tokens"], "hypothesis.tokens")
        if not has_text and not has_tokens:
            raise _RecordProblem("hypothesis_content_missing", "hypothesis 必须包含 text 或 tokens")
        normalized.append(normalized_item)

    return normalized, ids


def _normalize_candidate_context(
    value: Any,
    *,
    hypotheses: Sequence[Mapping[str, Any]],
    hypothesis_ids: set[int],
) -> dict[str, Any]:
    """验证 v2 候选上下文，并只返回白名单字段。"""
    if not isinstance(value, Mapping):
        raise _RecordProblem("candidate_context_invalid", "candidate_context 必须是对象")
    unknown = set(value) - CANDIDATE_CONTEXT_FIELDS
    if unknown or set(value) != CANDIDATE_CONTEXT_FIELDS:
        if unknown:
            raise _RecordProblem(
                "input_field_not_allowed",
                f"candidate_context 含未许可字段：{', '.join(sorted(unknown))}",
            )
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context 必须严格包含 score_source、ranked_hypotheses、margin_tier、ambiguity_tags、uncertain_spans",
        )

    score_source = value["score_source"]
    if not isinstance(score_source, str) or score_source not in ALLOWED_SCORE_SOURCES:
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context.score_source 不在允许集合中",
        )

    ranked_hypotheses = value["ranked_hypotheses"]
    if (
        not isinstance(ranked_hypotheses, list)
        or any(
            isinstance(item, bool) or not isinstance(item, int)
            for item in ranked_hypotheses
        )
        or len(ranked_hypotheses) != len(hypothesis_ids)
        or len(set(ranked_hypotheses)) != len(ranked_hypotheses)
        or set(ranked_hypotheses) != hypothesis_ids
    ):
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context.ranked_hypotheses 必须是全部 hypothesis.id 的无重复排列",
        )

    margin_tier = value["margin_tier"]
    if not isinstance(margin_tier, str) or margin_tier not in ALLOWED_MARGIN_TIERS:
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context.margin_tier 不在允许集合中",
        )

    ambiguity_tags = value["ambiguity_tags"]
    if (
        not isinstance(ambiguity_tags, list)
        or any(
            not isinstance(item, str) or item not in ALLOWED_AMBIGUITY_TAGS
            for item in ambiguity_tags
        )
        or len(set(ambiguity_tags)) != len(ambiguity_tags)
    ):
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context.ambiguity_tags 必须是无重复受控集合",
        )

    by_id = {item["id"]: item for item in hypotheses}
    uncertain_spans = value["uncertain_spans"]
    if not isinstance(uncertain_spans, list):
        raise _RecordProblem(
            "candidate_context_invalid",
            "candidate_context.uncertain_spans 必须是数组",
        )
    normalized_spans: list[dict[str, Any]] = []
    for span in uncertain_spans:
        if not isinstance(span, Mapping) or set(span) != {"hypothesis_id", "indices"}:
            raise _RecordProblem(
                "input_field_not_allowed",
                "uncertain_span 只允许 hypothesis_id 和 indices 字段",
            )
        span_hypothesis_id = span["hypothesis_id"]
        if (
            isinstance(span_hypothesis_id, bool)
            or not isinstance(span_hypothesis_id, int)
            or span_hypothesis_id not in hypothesis_ids
        ):
            raise _RecordProblem(
                "candidate_context_invalid",
                "uncertain_span.hypothesis_id 必须是存在的候选整数 ID",
            )
        indices = span["indices"]
        if (
            not isinstance(indices, list)
            or not indices
            or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in indices)
            or len(set(indices)) != len(indices)
        ):
            raise _RecordProblem(
                "candidate_context_invalid",
                "uncertain_span.indices 必须是非空、无重复的非负整数数组",
            )
        candidate = by_id[span_hypothesis_id]
        candidate_range = len(candidate.get("tokens", candidate.get("text", "")))
        if any(index >= candidate_range for index in indices):
            raise _RecordProblem(
                "candidate_context_invalid",
                "uncertain_span.indices 超出候选范围",
            )
        normalized_spans.append(
            {"hypothesis_id": span_hypothesis_id, "indices": list(indices)}
        )

    return {
        "score_source": score_source,
        "ranked_hypotheses": list(ranked_hypotheses),
        "margin_tier": margin_tier,
        "ambiguity_tags": list(ambiguity_tags),
        "uncertain_spans": normalized_spans,
    }


def _normalize_candidate_evidence(
    value: Any,
    *,
    selected_hypothesis: int,
    hypothesis_ids: set[int],
) -> dict[str, Any]:
    """验证候选证据的窄合同；不把未知 JSON 递归透传给学生。"""
    if not isinstance(value, Mapping) or set(value) != EVIDENCE_FIELDS:
        raise _RecordProblem(
            "candidate_evidence_invalid",
            "candidate_evidence 必须严格包含 selected_hypothesis 和 facts",
        )
    evidence_selected = value.get("selected_hypothesis")
    if (
        isinstance(evidence_selected, bool)
        or not isinstance(evidence_selected, int)
        or evidence_selected != selected_hypothesis
    ):
        raise _RecordProblem(
            "evidence_selected_mismatch",
            "candidate_evidence.selected_hypothesis 必须与目标候选一致",
        )
    facts = value.get("facts")
    if not isinstance(facts, list):
        raise _RecordProblem("candidate_evidence_invalid", "candidate_evidence.facts 必须是列表")
    normalized_facts: list[dict[str, Any]] = []
    for fact in facts:
        if not isinstance(fact, Mapping) or set(fact) != EVIDENCE_FACT_FIELDS:
            raise _RecordProblem(
                "candidate_evidence_invalid",
                "candidate_evidence.fact 只允许 hypothesis_id 和 text 字段",
            )
        hypothesis_id = fact.get("hypothesis_id")
        if (
            isinstance(hypothesis_id, bool)
            or not isinstance(hypothesis_id, int)
            or hypothesis_id not in hypothesis_ids
        ):
            raise _RecordProblem(
                "evidence_hypothesis_unknown",
                "candidate_evidence.fact 的 hypothesis_id 不存在",
            )
        if hypothesis_id != selected_hypothesis:
            raise _RecordProblem(
                "evidence_unselected_hypothesis",
                "candidate_evidence.fact 不能保护未选择候选的事实",
            )
        if not isinstance(fact.get("text"), str) or not fact["text"].strip():
            raise _RecordProblem("candidate_evidence_invalid", "candidate_evidence.fact.text 必须是非空字符串")
        normalized_facts.append({"hypothesis_id": hypothesis_id, "text": fact["text"]})
    return {"selected_hypothesis": selected_hypothesis, "facts": normalized_facts}


def _normalize_legacy_evidence(value: Any) -> dict[str, Any]:
    """将 tokens+evidence 的窄协议包装为单候选证据，不接受任意 JSON。"""
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise _RecordProblem(
            "candidate_evidence_invalid",
            "evidence 只能是非空字符串数组",
        )
    return {
        "selected_hypothesis": 0,
        "facts": [{"hypothesis_id": 0, "text": item} for item in value],
    }


def _normalize_input(value: Any) -> tuple[dict[str, Any], int | None]:
    """标准化输入并返回安全 prompt payload 与目标 hypothesis id。"""
    if isinstance(value, str):
        if not value.strip():
            raise _RecordProblem("input_missing", "input 文本不能为空")
        return (
            {
                "hypotheses": [{"id": 0, "text": value}],
                "selected_hypothesis": 0,
            },
            0,
        )
    if isinstance(value, list):
        tokens = _validate_tokens(value, "input")
        return (
            {
                "hypotheses": [{"id": 0, "tokens": tokens}],
                "selected_hypothesis": 0,
            },
            0,
        )
    if not isinstance(value, Mapping):
        raise _RecordProblem("input_invalid", "input 必须是文本、token 列表或对象")

    if not all(isinstance(key, str) for key in value):
        raise _RecordProblem("input_field_not_allowed", "input 字段名必须是字符串")
    unknown = set(value) - STUDENT_INPUT_FIELDS
    if unknown:
        raise _RecordProblem(
            "input_field_not_allowed",
            f"input 含未许可字段：{', '.join(sorted(unknown))}",
        )
    if "hypotheses" in value:
        if "text" in value or "tokens" in value:
            raise _RecordProblem(
                "input_structure_ambiguous",
                "input 不能同时提供 hypotheses 与顶层 text/tokens",
            )
        is_v2 = "candidate_context" in value
        hypotheses, ids = _normalize_hypotheses(
            value["hypotheses"],
            require_tokens=is_v2,
        )
        if is_v2:
            if "selected_hypothesis" in value:
                raise _RecordProblem(
                    "input_structure_ambiguous",
                    "v2 input 不能同时提供 candidate_context 与 selected_hypothesis",
                )
            if "candidate_evidence" in value or "evidence" in value:
                raise _RecordProblem(
                    "input_structure_ambiguous",
                    "v2 input 不能同时提供 candidate_context 与 legacy evidence",
                )
            payload = {
                "hypotheses": hypotheses,
                "candidate_context": _normalize_candidate_context(
                    value["candidate_context"],
                    hypotheses=hypotheses,
                    hypothesis_ids=ids,
                ),
            }
            return payload, None
        selected = value.get("selected_hypothesis")
        if len(hypotheses) > 1 and selected is None:
            raise _RecordProblem(
                "selected_hypothesis_required",
                "多个 hypotheses 必须提供可验证的 selected_hypothesis",
            )
        if selected is None:
            selected = hypotheses[0]["id"]
        if isinstance(selected, bool) or not isinstance(selected, int) or selected not in ids:
            raise _RecordProblem(
                "selected_hypothesis_invalid",
                "selected_hypothesis 必须匹配某个 hypothesis.id",
            )
        payload: dict[str, Any] = {"hypotheses": hypotheses, "selected_hypothesis": selected}
        if "candidate_evidence" in value:
            payload["candidate_evidence"] = _normalize_candidate_evidence(
                value["candidate_evidence"],
                selected_hypothesis=selected,
                hypothesis_ids=ids,
            )
        if "evidence" in value:
            if "candidate_evidence" in value:
                raise _RecordProblem(
                    "candidate_evidence_ambiguous",
                    "不能同时提供 evidence 和 candidate_evidence",
                )
            if selected != 0:
                raise _RecordProblem(
                    "candidate_evidence_invalid",
                    "legacy evidence 只适用于单候选 id=0",
                )
            payload["candidate_evidence"] = _normalize_legacy_evidence(value["evidence"])
        return payload, selected

    if "candidate_context" in value:
        raise _RecordProblem(
            "input_structure_invalid",
            "没有 hypotheses 时不能提供 candidate_context",
        )
    if "selected_hypothesis" in value:
        raise _RecordProblem(
            "input_structure_invalid",
            "没有 hypotheses 时不能单独提供 selected_hypothesis",
        )
    if "text" in value and "tokens" in value:
        raise _RecordProblem("input_structure_ambiguous", "input 只能提供 text 或 tokens 其中一个字段")
    payload: dict[str, Any] = {}
    if "text" in value:
        if not isinstance(value["text"], str) or not value["text"].strip():
            raise _RecordProblem("input_text_invalid", "input.text 必须是非空字符串")
        payload["text"] = value["text"]
    if "tokens" in value:
        payload["tokens"] = _validate_tokens(value["tokens"], "input.tokens")
    if "candidate_evidence" in value and "evidence" in value:
        raise _RecordProblem(
            "candidate_evidence_ambiguous",
            "不能同时提供 evidence 和 candidate_evidence",
        )
    if "candidate_evidence" in value:
        payload["candidate_evidence"] = value["candidate_evidence"]
    elif "evidence" in value:
        payload["candidate_evidence"] = _normalize_legacy_evidence(value["evidence"])
    if "text" not in payload and "tokens" not in payload:
        raise _RecordProblem("input_missing", "input 没有可用于 prompt 的安全内容")

    if "tokens" in payload and "text" not in payload:
        # 只有 tokens 时明确包装为单一候选 id=0，绝不从其他候选猜测。
        payload["hypotheses"] = [{"id": 0, "tokens": payload.pop("tokens")}]
        payload["selected_hypothesis"] = 0
        if "candidate_evidence" in payload:
            payload["candidate_evidence"] = _normalize_candidate_evidence(
                payload["candidate_evidence"],
                selected_hypothesis=0,
                hypothesis_ids={0},
            )
        return payload, 0
    payload["hypotheses"] = [{"id": 0, "text": payload.pop("text")}]
    payload["selected_hypothesis"] = 0
    if "candidate_evidence" in payload:
        payload["candidate_evidence"] = _normalize_candidate_evidence(
            payload["candidate_evidence"],
            selected_hypothesis=0,
            hypothesis_ids={0},
        )
    return payload, 0


def build_prompt(input_value: Any) -> str:
    """用 tokenizer_config.json 中的既有盘古模板构建学生 prompt。"""
    try:
        payload, _ = _normalize_input(input_value)
    except _RecordProblem as error:
        raise TrainingDataRefusal(f"学生 prompt 输入不符合允许字段/结构合同：{error.detail}") from error
    content = _compact_json(payload)
    # 这是对已检查 chat_template 的单 user + generation prompt 展开，
    # 不是重新定义词表或模板。
    return f"[unused9]系统：[unused10][unused9]用户：{content}[unused10][unused9]助手："


def _validate_unresolved_indices(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise _RecordProblem("unresolved_indices_invalid", "unresolved_indices 必须是列表")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
        raise _RecordProblem(
            "unresolved_indices_invalid",
            "unresolved_indices 只能包含非负整数",
        )
    return tuple(value)


def compact_target(
    output: Any,
    hypothesis_id: int | None = 0,
    *,
    v2: bool = False,
    hypothesis_ids: set[int] | None = None,
    hypothesis_ranges: Mapping[int, int] | None = None,
    hypothesis_tokens: Sequence[Sequence[int | str]] | None = None,
) -> str:
    """将教师原始 output 映射成跨组件统一的紧凑 assistant JSON。"""
    if not isinstance(output, Mapping):
        raise TrainingDataRefusal("output 必须是对象")
    action = output.get("action")
    if not isinstance(action, str) or action not in SUPPORTED_ACTIONS:
        raise TrainingDataRefusal("output.action 必须是 keep、rewrite 或 hold")
    text = output.get("text")
    if not isinstance(text, str) or (action != "hold" and not text.strip()):
        raise TrainingDataRefusal("keep/rewrite 的 output.text 必须是非空字符串")
    unresolved_indices = _validate_unresolved_indices(output.get("unresolved_indices"))
    if v2:
        if hypothesis_ids is None:
            raise TrainingDataRefusal("v2 target 缺少候选 ID 集")
        if "selected_hypothesis" not in output:
            raise TrainingDataRefusal("v2 output 必须提供 selected_hypothesis")
        selected_hypothesis = output["selected_hypothesis"]
        if selected_hypothesis is not None and (
            isinstance(selected_hypothesis, bool)
            or not isinstance(selected_hypothesis, int)
            or selected_hypothesis not in hypothesis_ids
        ):
            raise TrainingDataRefusal(
                "v2 output.selected_hypothesis 必须是存在的候选整数 ID 或 hold 时的 null"
            )
        if action == "hold":
            if text != "":
                raise TrainingDataRefusal("v2 hold 的 output.text 必须为空字符串")
            if selected_hypothesis is None and unresolved_indices:
                raise TrainingDataRefusal("v2 hold 且 selected_hypothesis=null 时 unresolved_indices 必须为空")
            if selected_hypothesis is not None:
                if len(set(unresolved_indices)) != len(unresolved_indices):
                    raise TrainingDataRefusal("v2 unresolved_indices 不能重复")
                if hypothesis_ranges is None or any(
                    index >= hypothesis_ranges[selected_hypothesis]
                    for index in unresolved_indices
                ):
                    raise TrainingDataRefusal("v2 unresolved_indices 超出候选范围")
        elif selected_hypothesis is None:
            raise TrainingDataRefusal("非 hold 的 v2 output.selected_hypothesis 不能为 null")
        elif unresolved_indices:
            raise TrainingDataRefusal("v2 keep/rewrite 的 unresolved_indices 必须为空")
        if action != "hold":
            if hypothesis_tokens is None:
                raise TrainingDataRefusal("v2 非 hold 缺少候选 token 集")
            if hypothesis_tokens:
                baseline = Counter(hypothesis_tokens[0])
                if any(Counter(tokens) != baseline for tokens in hypothesis_tokens[1:]):
                    raise TrainingDataRefusal(
                        "v2 非 hold 要求所有候选 token 多重集合完全相同"
                    )
        hypothesis_id = selected_hypothesis
    else:
        if isinstance(hypothesis_id, bool) or not isinstance(hypothesis_id, int) or hypothesis_id < 0:
            raise TrainingDataRefusal("hypothesis_id 必须是非负整数")
    return _compact_json(
        {
            "a": action,
            "h": hypothesis_id,
            "u": list(unresolved_indices),
            "t": text,
        }
    )


def _record_id_for_error(record: Any) -> str | None:
    if isinstance(record, Mapping) and isinstance(record.get("id"), str):
        return record["id"]
    return None


def _prepare_one(
    record: Mapping[str, Any],
    *,
    pilot_review: Mapping[str, str] | None = None,
) -> PreparedRecord:
    required = (
        "id",
        "input",
        "output",
        "source_type",
        "source_id",
        "group_id",
        "teacher_model",
        "review_status",
    )
    for field in required:
        if field not in record:
            raise _RecordProblem(f"{field}_missing", f"缺少必填字段 {field}")

    record_id = _nonempty_string(record["id"], "id")
    source_type = _nonempty_string(record["source_type"], "source_type")
    if source_type not in ALLOWED_SOURCE_TYPES and not (
        source_type == PILOT_SOURCE_TYPE and pilot_review is not None
    ):
        raise _RecordProblem("source_type_not_allowed", "source_type 不在明确许可列表中")
    source_id = _nonempty_string(record["source_id"], "source_id")
    group_id = _nonempty_string(record["group_id"], "group_id")
    teacher_model = _nonempty_string(record["teacher_model"], "teacher_model")
    review_status = _nonempty_string(record["review_status"], "review_status")
    if pilot_review is None and review_status != APPROVED_REVIEW_STATUS:
        raise _RecordProblem(
            "review_status_not_approved",
            "只有 review_status=approved 的记录可进入准备集",
        )
    if pilot_review is not None and review_status != "unreviewed":
        raise _RecordProblem(
            "pilot_source_status_invalid",
            "model-reviewed pilot 必须保留原始 review_status=unreviewed",
        )

    safe_input, fallback_hypothesis_id = _normalize_input(record["input"])
    prompt = build_prompt(safe_input)
    is_v2 = "candidate_context" in safe_input
    hypothesis_ids = {
        hypothesis["id"] for hypothesis in safe_input.get("hypotheses", [])
    }
    hypothesis_ranges = {
        hypothesis["id"]: len(hypothesis.get("tokens", hypothesis.get("text", "")))
        for hypothesis in safe_input.get("hypotheses", [])
    }
    target = compact_target(
        record["output"],
        hypothesis_id=fallback_hypothesis_id if fallback_hypothesis_id is not None else 0,
        v2=is_v2,
        hypothesis_ids=hypothesis_ids if is_v2 else None,
        hypothesis_ranges=hypothesis_ranges if is_v2 else None,
        hypothesis_tokens=(
            [hypothesis["tokens"] for hypothesis in safe_input["hypotheses"]]
            if is_v2
            else None
        ),
    )
    parsed_target = json.loads(target)
    return PreparedRecord(
        id=record_id,
        source_type=source_type,
        source_id=source_id,
        group_id=group_id,
        teacher_model=teacher_model,
        review_status=review_status,
        action=parsed_target["a"],
        unresolved_indices=tuple(parsed_target["u"]),
        hypothesis_id=parsed_target["h"],
        prompt=prompt,
        target=target,
        pilot_review=dict(pilot_review) if pilot_review is not None else None,
    )


def _index_review_decisions(
    review_decisions: Iterable[Mapping[str, Any]] | None,
) -> tuple[
    dict[str, tuple[int, Mapping[str, Any]]],
    set[str],
    list[Rejection],
]:
    if review_decisions is None:
        return {}, set(), []
    entries = list(review_decisions)
    counts = Counter(
        item.get("id")
        for item in entries
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    )
    indexed: dict[str, tuple[int, Mapping[str, Any]]] = {}
    duplicate_ids = {record_id for record_id, count in counts.items() if count > 1}
    review_rejections: list[Rejection] = []
    for index, item in enumerate(entries):
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str) or not item.get("id"):
            review_rejections.append(
                Rejection(index, None, "review_decision_invalid", "审核行缺少非空 id")
            )
            continue
        record_id = item["id"]
        if record_id in duplicate_ids:
            review_rejections.append(
                Rejection(
                    index,
                    record_id,
                    "review_decision_duplicate",
                    "审核文件中的 id 重复",
                )
            )
            continue
        if (
            not REQUIRED_REVIEW_DECISION_FIELDS.issubset(item)
            or not set(item).issubset(REVIEW_DECISION_FIELDS)
        ):
            review_rejections.append(
                Rejection(
                    index,
                    record_id,
                    "review_decision_schema_invalid",
                    "审核行只能包含已定义的审核字段；必须有 id、decision、review_type、reviewer_model、source_row_sha256",
                )
            )
            continue
        indexed[record_id] = (index, item)
    return indexed, duplicate_ids, review_rejections


def _review_for_record(
    record_id: str,
    expected_hash: str | None,
    indexed: Mapping[str, tuple[int, Mapping[str, Any]]],
    duplicate_ids: set[str],
) -> Mapping[str, str]:
    if record_id in duplicate_ids:
        raise _ReviewProblem("review_decision_duplicate", "审核文件中的 id 重复")
    if record_id not in indexed:
        raise _ReviewProblem("review_decision_missing", "缺少对应的独立审核行")
    if not isinstance(expected_hash, str) or not expected_hash:
        raise _ReviewProblem(
            "source_row_hash_missing",
            "缺少原始 UTF8 单行 source_row_sha256",
        )
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
        raise _ReviewProblem("source_row_hash_invalid", "原始行指纹不是 64 位十六进制")

    _, decision = indexed[record_id]
    decision_value = decision.get("decision")
    if not isinstance(decision_value, str) or decision_value not in {
        "approve",
        "reject",
        "needs_human",
    }:
        raise _ReviewProblem("review_decision_invalid", "decision 必须是 approve、reject 或 needs_human")
    if decision.get("review_type") != PILOT_REVIEW_TYPE:
        raise _ReviewProblem(
            "review_type_invalid",
            "review_type 必须是 independent_model_review",
        )
    reviewer_model = decision.get("reviewer_model")
    if not isinstance(reviewer_model, str) or not reviewer_model.strip():
        raise _ReviewProblem("reviewer_model_missing", "reviewer_model 必须是非空字符串")
    provided_hash = decision.get("source_row_sha256")
    if not isinstance(provided_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", provided_hash):
        raise _ReviewProblem("review_hash_invalid", "审核 source_row_sha256 不是 64 位十六进制")
    if provided_hash.lower() != expected_hash.lower():
        raise _ReviewProblem("review_hash_mismatch", "审核行指纹与原始 UTF8 单行不一致")
    if decision_value != "approve":
        raise _ReviewProblem(
            "review_decision_not_approve",
            "只有 decision=approve 的 pilot 记录可导出",
        )
    return {
        "decision": "approve",
        "review_type": PILOT_REVIEW_TYPE,
        "reviewer_model": reviewer_model,
        "source_row_sha256": expected_hash.lower(),
    }


def validate_records(
    records: Iterable[Mapping[str, Any]],
    *,
    allow_synthetic: bool = False,
    allow_model_reviewed: bool = False,
    source_row_hashes: Sequence[str] | None = None,
    review_decisions: Iterable[Mapping[str, Any]] | None = None,
) -> GateResult:
    """逐行审核记录；任何闸门错误均拒绝，不修改输入、不自动审核。"""
    rows = list(records)
    counts = Counter(
        record.get("id")
        for record in rows
        if isinstance(record, Mapping) and isinstance(record.get("id"), str)
    )
    indexed_reviews, duplicate_review_ids, review_rejections = _index_review_decisions(
        review_decisions
    )
    source_ids = {
        record["id"]
        for record in rows
        if isinstance(record, Mapping) and isinstance(record.get("id"), str)
    }
    for record_id, (review_index, _) in indexed_reviews.items():
        if record_id not in source_ids:
            review_rejections.append(
                Rejection(
                    review_index,
                    record_id,
                    "review_decision_orphan",
                    "审核 id 不存在于原始数据",
                )
            )
    for record_id in duplicate_review_ids:
        if record_id not in source_ids:
            review_rejections.append(
                Rejection(
                    -1,
                    record_id,
                    "review_decision_orphan",
                    "重复审核 id 不存在于原始数据",
                )
            )
    accepted: list[PreparedRecord] = []
    rejected: list[Rejection] = []
    for index, record in enumerate(rows):
        record_id = _record_id_for_error(record)
        if not isinstance(record, Mapping):
            rejected.append(Rejection(index, record_id, "record_invalid", "每行必须是 JSON 对象"))
            continue
        if record_id is not None and counts[record_id] > 1:
            rejected.append(Rejection(index, record_id, "duplicate_id", "id 在输入中重复"))
            continue
        try:
            source_type = record.get("source_type")
            pilot_review = None
            if source_type == PILOT_SOURCE_TYPE:
                if not allow_synthetic:
                    raise _RecordProblem(
                        "synthetic_not_explicitly_allowed",
                        "合成数据必须通过显式 allow_synthetic 闸门",
                    )
                if not allow_model_reviewed:
                    raise _RecordProblem(
                        "model_review_required_for_synthetic_text_only",
                        "synthetic_text_only 必须同时显式启用独立模型审核 pilot 路径",
                    )
                expected_hash = (
                    source_row_hashes[index]
                    if source_row_hashes is not None and index < len(source_row_hashes)
                    else None
                )
                try:
                    pilot_review = _review_for_record(
                        record_id or "",
                        expected_hash,
                        indexed_reviews,
                        duplicate_review_ids,
                    )
                except _ReviewProblem as error:
                    raise _RecordProblem(error.reason, error.detail) from error
                prepared = _prepare_one(record, pilot_review=pilot_review)
            else:
                prepared = _prepare_one(record)
            if prepared.source_type == "synthetic_reviewed" and not allow_synthetic:
                raise _RecordProblem(
                    "synthetic_not_explicitly_allowed",
                    "合成数据必须通过显式 allow_synthetic 闸门",
                )
            accepted.append(prepared)
        except _RecordProblem as error:
            rejected.append(Rejection(index, record_id, error.reason, error.detail))
        except TrainingDataRefusal as error:
            rejected.append(Rejection(index, record_id, "output_invalid", str(error)))
    return GateResult(tuple(accepted), tuple(rejected), tuple(review_rejections))


def _split_targets(total: int, ratios: Sequence[float]) -> list[int]:
    if len(ratios) != 3 or any(value < 0 for value in ratios):
        raise TrainingDataRefusal("split ratios 必须是 3 个非负数")
    total_ratio = sum(ratios)
    if not math.isclose(total_ratio, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise TrainingDataRefusal("split ratios 之和必须为 1")
    raw = [total * value for value in ratios]
    targets = [math.floor(value) for value in raw]
    remaining = total - sum(targets)
    order = sorted(range(3), key=lambda index: (-(raw[index] - targets[index]), index))
    for index in order[:remaining]:
        targets[index] += 1
    return targets


def deterministic_group_split(
    records: Sequence[PreparedRecord],
    *,
    seed: str = "pangu-lora-v1",
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
) -> dict[str, tuple[PreparedRecord, ...]]:
    """按 group_id 做确定性分组切分，保证一个 group 只属于一个 split。"""
    names = ("train", "valid", "test")
    groups: dict[str, list[PreparedRecord]] = defaultdict(list)
    for record in records:
        groups[record.group_id].append(record)
    targets = _split_targets(len(records), ratios)
    ordered_groups = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode("utf-8")).hexdigest(),
    )
    assigned_counts = [0, 0, 0]
    assignments: dict[str, int] = {}
    for group in ordered_groups:
        weight = len(groups[group])
        candidates = sorted(
            range(3),
            key=lambda index: (
                assigned_counts[index] / max(targets[index], 1)
                if targets[index]
                else float("inf"),
                assigned_counts[index],
                index,
            ),
        )
        selected = candidates[0]
        assignments[group] = selected
        assigned_counts[selected] += weight

    result: dict[str, tuple[PreparedRecord, ...]] = {}
    for index, name in enumerate(names):
        result[name] = tuple(
            record for record in records if assignments[record.group_id] == index
        )
    return result


def near_duplicate_report(
    records: Sequence[PreparedRecord],
    *,
    threshold: float = 0.95,
    max_pairs: int = 1000,
) -> dict[str, Any]:
    """提供可解释的近重复提示；不宣称穷尽检测，也不拒绝记录。"""
    pairs: list[dict[str, Any]] = []
    for left_index, left in enumerate(records):
        for right in records[left_index + 1 :]:
            score = SequenceMatcher(None, left.prompt, right.prompt).ratio()
            if score >= threshold:
                pairs.append(
                    {
                        "id_left": left.id,
                        "id_right": right.id,
                        "score": round(score, 6),
                    }
                )
                if len(pairs) >= max_pairs:
                    return {
                        "method": "difflib.SequenceMatcher",
                        "threshold": threshold,
                        "complete": False,
                        "pairs": pairs,
                    }
    return {
        "method": "difflib.SequenceMatcher",
        "threshold": threshold,
        "complete": False,
        "pairs": pairs,
    }


def _safe_manifest_record(record: PreparedRecord) -> dict[str, Any]:
    value = {
        "id": record.id,
        "source_type": record.source_type,
        "source_id": record.source_id,
        "group_id": record.group_id,
        "teacher_model": record.teacher_model,
        "review_status": record.review_status,
        "action": record.action,
        "unresolved_indices": list(record.unresolved_indices),
        "hypothesis_id": record.hypothesis_id,
        "prompt": record.prompt,
        "target": record.target,
    }
    if record.pilot_review is not None:
        value["pilot_review"] = dict(record.pilot_review)
    return value


def _build_provenance(
    rows: Sequence[Any],
    *,
    source_path: str | Path | None,
    source_row_hashes: Sequence[str] | None,
    review_decisions: Sequence[Any] | None,
    review_decisions_path: str | Path | None,
    review_row_hashes: Sequence[str] | None,
) -> dict[str, Any] | None:
    """把实际原始文件和独立审核文件绑定进 manifest。"""
    if source_path is None:
        if review_decisions_path is not None:
            raise TrainingDataRefusal("提供审核文件路径时必须同时绑定原始 source 文件")
        return None
    source = Path(source_path).resolve()
    if not source.is_file():
        raise TrainingDataRefusal(f"原始 source 文件不存在：{source}")
    if source_row_hashes is None or len(source_row_hashes) != len(rows):
        raise TrainingDataRefusal("原始 source 行指纹数量与行数不一致")
    if not all(_is_sha256(value) for value in source_row_hashes):
        raise TrainingDataRefusal("原始 source 行指纹必须是 64 位十六进制")
    provenance: dict[str, Any] = {
        "source_path": str(source),
        "source_file_sha256": _sha256_file(source),
        "source_row_sha256s": list(source_row_hashes),
        "source_row_ids": [
            record.get("id") if isinstance(record, Mapping) else None for record in rows
        ],
        "review_path": None,
        "review_file_sha256": None,
        "review_row_sha256s": None,
        "review_ids": None,
    }
    if review_decisions_path is not None:
        review_path = Path(review_decisions_path).resolve()
        if not review_path.is_file():
            raise TrainingDataRefusal(f"独立审核文件不存在：{review_path}")
        if review_row_hashes is None or review_decisions is None:
            raise TrainingDataRefusal("绑定独立审核文件时必须提供审核行指纹")
        if len(review_row_hashes) != len(review_decisions):
            raise TrainingDataRefusal("审核文件行指纹数量与行数不一致")
        if not all(_is_sha256(value) for value in review_row_hashes):
            raise TrainingDataRefusal("审核文件行指纹必须是 64 位十六进制")
        provenance.update(
            {
                "review_path": str(review_path),
                "review_file_sha256": _sha256_file(review_path),
                "review_row_sha256s": list(review_row_hashes),
                "review_ids": [
                    item.get("id") if isinstance(item, Mapping) else None
                    for item in review_decisions
                ],
            }
        )
    return provenance


def prepare_records(
    records: Iterable[Mapping[str, Any]],
    *,
    seed: str = "pangu-lora-v1",
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    allow_synthetic: bool = False,
    allow_model_reviewed: bool = False,
    source_row_hashes: Sequence[str] | None = None,
    review_decisions: Iterable[Mapping[str, Any]] | None = None,
    source_path: str | Path | None = None,
    review_decisions_path: str | Path | None = None,
    review_row_hashes: Sequence[str] | None = None,
) -> PreparationResult:
    rows = list(records)
    review_rows = list(review_decisions) if review_decisions is not None else None
    pilot_source_count = sum(
        isinstance(record, Mapping) and record.get("source_type") == PILOT_SOURCE_TYPE
        for record in rows
    )
    gate = validate_records(
        rows,
        allow_synthetic=allow_synthetic,
        allow_model_reviewed=allow_model_reviewed,
        source_row_hashes=source_row_hashes,
        review_decisions=review_rows,
    )
    splits = deterministic_group_split(gate.accepted, seed=seed, ratios=ratios)
    provenance = _build_provenance(
        rows,
        source_path=source_path,
        source_row_hashes=source_row_hashes,
        review_decisions=review_rows,
        review_decisions_path=review_decisions_path,
        review_row_hashes=review_row_hashes,
    )
    safe_rows = [_safe_manifest_record(record) for record in gate.accepted]
    source_fingerprint = _sha256_json(safe_rows)
    split_ids = {name: [record.id for record in rows] for name, rows in splits.items()}
    dataset_fingerprint = _sha256_json(
        {
            "schema_version": PANGU_SCHEMA_VERSION,
            "source_fingerprint": source_fingerprint,
            "seed": seed,
            "ratios": list(ratios),
            "splits": split_ids,
            "provenance": provenance,
        }
    )
    duplicates = near_duplicate_report(gate.accepted)
    manifest = {
        "schema_version": PANGU_SCHEMA_VERSION,
        "gate_approved": gate.gate_approved,
        "accepted_count": len(gate.accepted),
        "rejected_count": len(gate.rejected),
        "total_rejection_count": len(gate.rejected) + len(gate.review_rejections),
        "rejections": [
            {
                "index": item.index,
                "id": item.record_id,
                "reason": item.reason,
                "detail": item.detail,
            }
            for item in gate.rejected
        ],
        "review_file_rejections": [
            {
                "index": item.index,
                "id": item.record_id,
                "reason": item.reason,
                "detail": item.detail,
            }
            for item in gate.review_rejections
        ],
        "synthetic_allowed": allow_synthetic,
        "model_reviewed_allowed": allow_model_reviewed,
        "synthetic_count": sum(
            record.source_type in {"synthetic_reviewed", PILOT_SOURCE_TYPE}
            for record in gate.accepted
        ),
        "pilot_path": pilot_source_count > 0,
        "pilot_source_count": pilot_source_count,
        "pilot_approved_count": sum(
            record.pilot_review is not None for record in gate.accepted
        ),
        "pilot_rejected_count": pilot_source_count
        - sum(record.pilot_review is not None for record in gate.accepted),
        "review_rejection_denominator": pilot_source_count,
        "pilot_partial_isolation": pilot_source_count > len(gate.accepted),
        "review_basis": (
            PILOT_REVIEW_TYPE if pilot_source_count else "record_review_status"
        ),
        "human_acceptance": False if pilot_source_count else any(
            record.source_type == "human_reviewed" for record in gate.accepted
        ),
        "production_acceptance": False,
        "source_fingerprint": source_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "seed": seed,
        "split_ratios": list(ratios),
        "split_ids": split_ids,
        "near_duplicate_detection": {
            "method": duplicates["method"],
            "threshold": duplicates["threshold"],
            "complete": duplicates["complete"],
            "reported_pair_count": len(duplicates["pairs"]),
        },
        "near_duplicate_pairs": duplicates["pairs"],
        "pangu": {
            "vocab_size": PANGU_VOCAB_SIZE,
            "eos_token_id": PANGU_EOS_TOKEN_ID,
            "pad_token_id": PANGU_PAD_TOKEN_ID,
            "chat_template_sha256": _sha256_bytes(PANGU_CHAT_TEMPLATE.encode("utf-8")),
            "tokenizer_file_sha256": dict(PANGU_TOKENIZER_FILE_SHA256),
            "transformers_required_version": PANGU_TRANSFORMERS_VERSION,
        },
        "provenance": provenance,
    }
    return PreparationResult(gate=gate, splits=splits, manifest=manifest)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows, _ = load_jsonl_with_fingerprints(path)
    return rows


def write_preparation(result: PreparationResult, output_dir: str | Path) -> Path:
    """仅在完整闸门通过时写出，且拒绝覆盖已存在的输出目录。"""
    if not result.gate.gate_approved:
        raise TrainingDataRefusal("数据闸门未通过，拒绝写出准备集")
    provenance = result.manifest.get("provenance")
    if not isinstance(provenance, Mapping) or not provenance.get("source_path"):
        raise TrainingDataRefusal("准备集必须绑定实际原始 source 文件后才能写出")
    destination = Path(output_dir)
    if destination.exists():
        raise TrainingDataRefusal(f"输出目录已存在，拒绝覆盖：{destination}")
    destination.mkdir(parents=True)
    for split, rows in result.splits.items():
        path = destination / f"{split}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(row.as_json(split=split))
                handle.write("\n")
    with (destination / "manifest.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result.manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return destination


def _load_prepared_split_file(path: Path, *, allow_empty: bool = True) -> list[dict[str, Any]]:
    if not path.is_file():
        raise TrainingDataRefusal(f"缺少准备集 split 文件：{path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise TrainingDataRefusal(f"{path} 第 {line_number} 行 JSON 无效") from error
            if not isinstance(value, dict):
                raise TrainingDataRefusal(f"{path} 第 {line_number} 行不是对象")
            rows.append(value)
    if not rows and not allow_empty:
        raise TrainingDataRefusal(f"准备集 split 为空：{path}")
    return rows


def _read_prepared_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingDataRefusal(f"无法读取准备集 manifest：{path}") from error
    if not isinstance(value, dict):
        raise TrainingDataRefusal(f"准备集 manifest 顶层必须是对象：{path}")
    return value


def verify_prepared_directory(prepared_dir: str | Path) -> dict[str, Any]:
    """在任何训练依赖导入前，重建并核对准备集的完整来源链。"""
    directory = Path(prepared_dir)
    manifest = _read_prepared_manifest(directory / "manifest.json")
    if manifest.get("schema_version") != PANGU_SCHEMA_VERSION:
        raise TrainingDataRefusal("准备集 manifest schema 版本不受支持")
    if manifest.get("gate_approved") is not True:
        raise TrainingDataRefusal("准备集未通过完整数据闸门")
    if not _is_sha256(manifest.get("dataset_fingerprint")):
        raise TrainingDataRefusal("准备集缺少有效 dataset_fingerprint")
    if not _is_sha256(manifest.get("source_fingerprint")):
        raise TrainingDataRefusal("准备集缺少有效 source_fingerprint")
    if not isinstance(manifest.get("synthetic_allowed"), bool) or not isinstance(
        manifest.get("model_reviewed_allowed"), bool
    ):
        raise TrainingDataRefusal("准备集 synthetic/model-reviewed 闸门字段类型错误")
    seed = manifest.get("seed")
    ratios = manifest.get("split_ratios")
    if not isinstance(seed, str) or not isinstance(ratios, list):
        raise TrainingDataRefusal("准备集缺少可重建的 seed/split_ratios")

    provenance = manifest.get("provenance")
    required_provenance = {
        "source_path",
        "source_file_sha256",
        "source_row_sha256s",
        "source_row_ids",
        "review_path",
        "review_file_sha256",
        "review_row_sha256s",
        "review_ids",
    }
    if not isinstance(provenance, Mapping) or set(provenance) != required_provenance:
        raise TrainingDataRefusal("准备集未绑定完整的原始 source/review provenance")
    source_path = Path(provenance["source_path"])
    if not source_path.is_absolute():
        raise TrainingDataRefusal("provenance.source_path 必须是绝对路径，避免来源歧义")
    source_rows, source_hashes = load_jsonl_with_fingerprints(source_path)
    if not _is_sha256(provenance["source_file_sha256"]):
        raise TrainingDataRefusal("provenance.source_file_sha256 无效")
    if _sha256_file(source_path).lower() != provenance["source_file_sha256"].lower():
        raise TrainingDataRefusal("原始 source 文件指纹已变化")
    if provenance["source_row_sha256s"] != source_hashes:
        raise TrainingDataRefusal("原始 source 行指纹链已变化")
    source_ids = [
        row.get("id") if isinstance(row, Mapping) else None for row in source_rows
    ]
    if provenance["source_row_ids"] != source_ids:
        raise TrainingDataRefusal("原始 source 行 id 链已变化")

    review_path_value = provenance["review_path"]
    review_rows: list[Any] | None = None
    review_hashes: list[str] | None = None
    if review_path_value is not None:
        if not isinstance(review_path_value, str) or not review_path_value:
            raise TrainingDataRefusal("provenance.review_path 无效")
        review_path = Path(review_path_value)
        if not review_path.is_absolute():
            raise TrainingDataRefusal("provenance.review_path 必须是绝对路径")
        review_rows, review_hashes = load_jsonl_with_fingerprints(review_path)
        if not _is_sha256(provenance["review_file_sha256"]):
            raise TrainingDataRefusal("provenance.review_file_sha256 无效")
        if _sha256_file(review_path).lower() != provenance["review_file_sha256"].lower():
            raise TrainingDataRefusal("独立审核文件指纹已变化")
        if provenance["review_row_sha256s"] != review_hashes:
            raise TrainingDataRefusal("独立审核行指纹链已变化")
        review_ids = [
            row.get("id") if isinstance(row, Mapping) else None for row in review_rows
        ]
        if provenance["review_ids"] != review_ids:
            raise TrainingDataRefusal("独立审核行 id 链已变化")
    elif any(
        provenance[key] is not None
        for key in ("review_file_sha256", "review_row_sha256s", "review_ids")
    ):
        raise TrainingDataRefusal("审核 provenance 缺少对应 review 文件")

    recomputed = prepare_records(
        source_rows,
        seed=seed,
        ratios=ratios,
        allow_synthetic=manifest["synthetic_allowed"],
        allow_model_reviewed=manifest["model_reviewed_allowed"],
        source_row_hashes=source_hashes,
        review_decisions=review_rows,
        source_path=source_path,
        review_decisions_path=review_path_value,
        review_row_hashes=review_hashes,
    )
    if recomputed.manifest != dict(manifest):
        raise TrainingDataRefusal(
            "准备集 manifest 与按实际 source/review 重建结果不一致；拒绝训练"
        )

    actual_splits = {
        name: _load_prepared_split_file(directory / f"{name}.jsonl")
        for name in ("train", "valid", "test")
    }
    for name in ("train", "valid", "test"):
        expected_rows = [
            record.as_json_record(split=name) for record in recomputed.splits[name]
        ]
        if actual_splits[name] != expected_rows:
            raise TrainingDataRefusal(
                f"准备集 {name}.jsonl 与 source 重建结果不一致，含有未核验的 prompt/target 或来源字段"
            )
    group_owner: dict[str, str] = {}
    all_ids: set[str] = set()
    for split, rows in actual_splits.items():
        for row in rows:
            record_id = row.get("id")
            group_id = row.get("group_id")
            if not isinstance(record_id, str) or record_id in all_ids:
                raise TrainingDataRefusal("准备集 split 存在重复或无效 id")
            if not isinstance(group_id, str):
                raise TrainingDataRefusal("准备集 split 缺少有效 group_id")
            if group_id in group_owner and group_owner[group_id] != split:
                raise TrainingDataRefusal("准备集 group 跨 train/valid/test 泄漏")
            group_owner[group_id] = split
            all_ids.add(record_id)
    return {"manifest": manifest, "splits": actual_splits}


_TORCH_NPU_IMPORT_BLOCK = """import torch_npu
from torch_npu.contrib import transfer_to_npu
if "910" in torch.npu.get_device_name():
    NPU_ATTN_INFR = True
    print("[INFO] torch_npu detected. Using NPU fused infer attention.")
else:
    NPU_ATTN_INFR = False
"""
_NPU_FUSED_ATTENTION_BLOCK = """        if not self.training and NPU_ATTN_INFR:
            q_len = input_shape[1]
            if attention_mask is not None:
                attention_mask = ~attention_mask.bool()
            elif q_len > 1:
                attention_mask = torch.triu(torch.ones([q_len, q_len]), diagonal=1).bool().unsqueeze(0).unsqueeze(0).to(query_states.device)

            attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                query_states, key_states, value_states,
                num_heads=self.num_heads, num_key_value_heads=self.num_key_value_heads,
                input_layout="BNSD", atten_mask=attention_mask, scale=self.scaling)
            attn_output = attn_output.transpose(1, 2)
            attn_weights = None
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                **kwargs,
            )
"""
_STANDARD_ATTENTION_BLOCK = """        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
"""


def adapt_modeling_source(
    source_text: str,
    *,
    expected_sha256: str = KNOWN_MODELING_SHA256,
) -> str:
    """对已固定版本源码做两个精确替换，启用标准训练 attention。"""
    actual = _sha256_bytes(source_text.encode("utf-8"))
    expected = expected_sha256.lower()
    if actual != expected:
        raise TrainingDataRefusal(
            f"modeling_openpangu_dense.py 指纹不匹配：期望 {expected}，实际 {actual}"
        )
    if source_text.count(_TORCH_NPU_IMPORT_BLOCK) != 1:
        raise TrainingDataRefusal("未找到唯一的 torch_npu 兼容块，拒绝适配")
    if source_text.count(_NPU_FUSED_ATTENTION_BLOCK) != 1:
        raise TrainingDataRefusal("未找到唯一的 NPU fused attention 块，拒绝适配")
    adapted = source_text.replace(_TORCH_NPU_IMPORT_BLOCK, "NPU_ATTN_INFR = False\n", 1)
    adapted = adapted.replace(_NPU_FUSED_ATTENTION_BLOCK, _STANDARD_ATTENTION_BLOCK, 1)
    if any(
        marker in adapted
        for marker in ("torch_npu", "transfer_to_npu", "torch.npu.get_device_name")
    ):
        raise TrainingDataRefusal("适配副本仍含 NPU 导入或设备查询副作用")
    return adapted


def copy_cuda_source(
    source_dir: str | Path,
    destination_dir: str | Path,
    *,
    expected_sha256: str = KNOWN_MODELING_SHA256,
) -> dict[str, Any]:
    """复制少量源码/配置到新目录，不复制权重、不覆盖既有目录。"""
    source = Path(source_dir)
    destination = Path(destination_dir)
    if destination.exists():
        raise TrainingDataRefusal(f"CUDA 源码副本目录已存在，拒绝覆盖：{destination}")
    modeling_path = source / "modeling_openpangu_dense.py"
    if not modeling_path.is_file():
        raise TrainingDataRefusal(f"缺少源码文件：{modeling_path}")
    modeling_text = modeling_path.read_text(encoding="utf-8")
    adapted = adapt_modeling_source(modeling_text, expected_sha256=expected_sha256)
    for relative in CUDA_COPY_FILES:
        if not (source / relative).is_file():
            raise TrainingDataRefusal(f"缺少适配所需文件：{source / relative}")
    source_file_hashes = {
        relative: _sha256_file(source / relative) for relative in CUDA_COPY_FILES
    }
    if source_file_hashes["configuration_openpangu_dense.py"] != KNOWN_CONFIGURATION_SHA256:
        raise TrainingDataRefusal("configuration_openpangu_dense.py 不是已核对版本")
    destination.mkdir(parents=True)
    for relative in CUDA_COPY_FILES:
        target = destination / relative
        if relative == "modeling_openpangu_dense.py":
            with target.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(adapted)
        else:
            shutil.copy2(source / relative, target)
    manifest = {
        "source_dir": str(source.resolve()),
        "source_modeling_sha256": expected_sha256,
        "source_file_sha256": source_file_hashes,
        "adapted_modeling_sha256": _sha256_bytes(adapted.encode("utf-8")),
        "copied_files": list(CUDA_COPY_FILES),
        "checked_files": list(CUDA_COPY_FILES),
        "weights_copied": False,
        "torch_npu_disabled": True,
        "attention_path": "standard_eager",
    }
    with (destination / "cuda_source_manifest.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="盘古 1B LoRA 数据审核、分组切分与 CUDA 源码副本准备（默认 dry-run）"
    )
    parser.add_argument("--input", type=Path, help="教师 JSONL 路径")
    parser.add_argument("--output-dir", type=Path, help="准备集输出目录，仅 --write 时使用")
    parser.add_argument("--seed", default="pangu-lora-v1")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument(
        "--allow-model-reviewed",
        action="store_true",
        help="显式启用 independent_model_review pilot 路径",
    )
    parser.add_argument("--review-decisions", type=Path, help="独立审核 JSONL 路径")
    parser.add_argument("--write", action="store_true", help="闸门通过后写出 JSONL 与 manifest")
    parser.add_argument("--dry-run", action="store_true", help="只报告，不写文件（默认行为）")
    parser.add_argument("--validate", action="store_true", help="只执行验证并报告闸门结果")
    parser.add_argument("--copy-cuda-source-from", type=Path, help="官方源码目录（只读）")
    parser.add_argument("--copy-cuda-source-to", type=Path, help="新建 CUDA 隔离源码副本目录")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.write and args.dry_run:
        parser.error("--write 与 --dry-run 互斥")
    if (args.validate or args.dry_run) and args.write:
        parser.error("--validate/--dry-run 是只读模式，不能与 --write 组合")
    if (args.copy_cuda_source_from is None) != (args.copy_cuda_source_to is None):
        parser.error("--copy-cuda-source-from 与 --copy-cuda-source-to 必须同时提供")
    if (args.validate or args.dry_run) and args.copy_cuda_source_from is not None:
        parser.error("--validate/--dry-run 是只读模式，不能创建 CUDA 副本")
    if args.copy_cuda_source_from is not None:
        try:
            manifest = copy_cuda_source(
                args.copy_cuda_source_from,
                args.copy_cuda_source_to,
            )
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            return 0
        except (OSError, TrainingDataRefusal) as error:
            print(f"拒绝：{error}", flush=True)
            return 2
    if args.input is None:
        if args.validate or args.dry_run or args.write:
            parser.error("该模式必须提供 --input")
        parser.print_help()
        return 0
    try:
        rows, source_hashes = load_jsonl_with_fingerprints(args.input)
        review_decisions = None
        review_hashes = None
        if args.review_decisions is not None:
            review_decisions, review_hashes = load_jsonl_with_fingerprints(
                args.review_decisions
            )
        result = prepare_records(
            rows,
            seed=args.seed,
            allow_synthetic=args.allow_synthetic,
            allow_model_reviewed=args.allow_model_reviewed,
            source_row_hashes=source_hashes,
            review_decisions=review_decisions,
            source_path=args.input,
            review_decisions_path=args.review_decisions,
            review_row_hashes=review_hashes,
        )
        print(json.dumps(result.manifest, ensure_ascii=False, indent=2))
        if not result.gate.gate_approved:
            print("拒绝：数据闸门未通过", flush=True)
            return 2
        if args.write:
            if args.output_dir is None:
                raise TrainingDataRefusal("--write 必须同时提供 --output-dir")
            destination = write_preparation(result, args.output_dir)
            print(f"已写出：{destination}")
        return 0
    except (OSError, TrainingDataRefusal) as error:
        print(f"拒绝：{error}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
