"""Deterministic, standard-library-only v2 synthetic data core.

This module deliberately stops at the raw teacher-record boundary.  It does
not load a tokenizer or a model.  Writing is opt-in and restricted to a
newly-created directory under the OS temporary directory or an explicit
directory on the F: drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


_SCORE_SOURCE = "synthetic_nonprobabilistic"
_MARGIN_TIERS = ("clear", "close", "tie", "unknown")
_AMBIGUITY_TAGS = (
    "entity",
    "number_time",
    "negation",
    "role_direction",
    "lexical",
    "missing_context",
)
_ACTIONS = ("keep", "rewrite", "hold")
_CANDIDATE_COUNTS = (2, 3, 4)
_TEACHER_MODEL = "gpt-5.6-luna-template-authoring"
_TEACHER_REASONING = "xhigh"
_GENERATOR_VERSION = "v2-synthetic-standard-library-1"
_GROUP_MINIMUM = 80
_RANK_POSITIONS = (0, 1, 2, 3)
_V2_ID_PATTERN = re.compile(r"^v2-(?P<seed>[0-9a-f]{12})-(?P<attempt>[0-9]{6})$")
_SOURCE_ID_PATTERN = re.compile(
    r"^v2-synthetic-(?P<seed>[0-9a-f]{12})-(?P<attempt>[0-9]{6})$"
)
_GROUP_ID_PATTERN = re.compile(
    r"^v2-(?P<tag>[a-z_]+)-batch-(?P<batch>[0-9]{4})$"
)
_OUTPUT_FIELDS = frozenset(
    {"action", "selected_hypothesis", "text", "unresolved_indices"}
)
_RECORD_FIELDS = frozenset(
    {
        "id",
        "input",
        "output",
        "source_type",
        "source_id",
        "group_id",
        "teacher_model",
        "teacher_reasoning_effort",
        "review_status",
    }
)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_V1_TEST_PATH = (
    _PROJECT_ROOT / "data" / "prepared" / "luna_rewrite_v1_pilot_20260907" / "test.jsonl"
)
_DEFAULT_V1_SOURCE_PATH = (
    _PROJECT_ROOT / "data" / "derived" / "luna_rewrite_v1" / "teacher_outputs.jsonl"
)
_FULL_COVERAGE_TARGET = 2000


@dataclass(frozen=True)
class V1ExclusionSignatures:
    """IDs and canonical candidate signatures which v2 generation must avoid."""

    test_ids: frozenset[str]
    candidate_token_signatures: frozenset[str]
    source_ids: frozenset[str] = frozenset()

    @property
    def all_ids(self) -> frozenset[str]:
        return self.test_ids | self.source_ids


@dataclass(frozen=True)
class _Scenario:
    tag: str
    conflicting: bool


_SCENARIOS = (
    _Scenario("lexical", False),
    _Scenario("entity", True),
    _Scenario("number_time", True),
    _Scenario("negation", True),
    _Scenario("role_direction", True),
    _Scenario("missing_context", True),
)
_GROUP_ATTEMPT_STRIDE = len(_SCENARIOS) * 4


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _compact_text(value: str) -> str:
    """Normalize only presentation whitespace and terminal punctuation."""

    value = re.sub(r"\s+", "", value)
    return value.rstrip("。！？!?，,、;；:")


def _json_token_key(token: int | str) -> str:
    return json.dumps(token, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _token_multiset_key(tokens: Sequence[int | str]) -> tuple[str, ...]:
    return tuple(sorted(_json_token_key(token) for token in tokens))


def _candidate_signature(tokens: Sequence[int | str]) -> str:
    # A multiset is intentional: v1 exclusion must also catch a v2 word-order
    # permutation of an already-used candidate.
    payload = {"kind": "tokens", "multiset": list(_token_multiset_key(tokens))}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _text_signature(text: str) -> str:
    payload = {"kind": "text", "text": _compact_text(text)}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _canonical_record_signature(row: Mapping[str, Any]) -> str | None:
    """Return a stable record-content key, excluding identity fields."""

    try:
        content = {
            key: value
            for key, value in row.items()
            if key not in {"id", "source_id"}
        }
        return json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _provenance_rejections(
    index: int,
    row: Mapping[str, Any],
    *,
    expected_seed_digest: str | None = None,
) -> list[dict[str, Any]]:
    """Reject metadata that does not identify a generated v2 template row."""

    rejections: list[dict[str, Any]] = []
    record_id = row.get("id")
    id_match = (
        _V2_ID_PATTERN.fullmatch(record_id)
        if isinstance(record_id, str)
        else None
    )
    if id_match is None:
        rejections.append(
            _rejection(index, row, "id_invalid", "id must be the generated v2 identifier format")
        )

    source_id = row.get("source_id")
    source_match = (
        _SOURCE_ID_PATTERN.fullmatch(source_id)
        if isinstance(source_id, str)
        else None
    )
    if source_match is None or (
        id_match is not None
        and source_match is not None
        and source_match.groupdict() != id_match.groupdict()
    ):
        rejections.append(
            _rejection(
                index,
                row,
                "source_id_invalid",
                "source_id must bind to the generated v2 id seed and attempt",
            )
        )

    if expected_seed_digest is not None and (
        id_match is None
        or source_match is None
        or id_match.group("seed") != expected_seed_digest
        or source_match.group("seed") != expected_seed_digest
    ):
        rejections.append(
            _rejection(
                index,
                row,
                "seed_invalid",
                "id and source_id seed prefix does not match expected_seed",
            )
        )

    group_id = row.get("group_id")
    group_match = (
        _GROUP_ID_PATTERN.fullmatch(group_id) if isinstance(group_id, str) else None
    )
    if group_match is None:
        rejections.append(
            _rejection(index, row, "group_id_invalid", "group_id must identify a v2 template family")
        )
    elif id_match is not None:
        attempt = int(id_match.group("attempt"))
        expected_batch = attempt // _GROUP_ATTEMPT_STRIDE
        expected_tag = _SCENARIOS[attempt % len(_SCENARIOS)].tag
        if (
            int(group_match.group("batch")) != expected_batch
            or group_match.group("tag") != expected_tag
        ):
            rejections.append(
                _rejection(
                    index,
                    row,
                    "group_id_invalid",
                    "group_id tag and batch must be derived from the v2 attempt",
                )
            )

    if row.get("source_type") != "synthetic_text_only":
        rejections.append(
            _rejection(index, row, "source_type_invalid", "source_type must be synthetic_text_only")
        )
    if row.get("review_status") != "unreviewed":
        rejections.append(
            _rejection(index, row, "review_status_invalid", "review_status must be unreviewed")
        )
    if row.get("teacher_model") != _TEACHER_MODEL:
        rejections.append(
            _rejection(
                index,
                row,
                "teacher_model_invalid",
                "teacher_model must be gpt-5.6-luna-template-authoring",
            )
        )
    if row.get("teacher_reasoning_effort") != _TEACHER_REASONING:
        rejections.append(
            _rejection(index, row, "teacher_reasoning_effort_invalid", "teacher reasoning effort must be xhigh")
        )
    return rejections


def _candidate_values(input_value: Any) -> list[tuple[str, Any]]:
    """Extract candidate content without raising for malformed caller input."""

    try:
        if isinstance(input_value, Mapping):
            hypotheses = input_value.get("hypotheses")
            if isinstance(hypotheses, list):
                values: list[tuple[str, Any]] = []
                for hypothesis in hypotheses:
                    if not isinstance(hypothesis, Mapping):
                        continue
                    if isinstance(hypothesis.get("tokens"), list):
                        values.append(("tokens", hypothesis["tokens"]))
                    elif isinstance(hypothesis.get("text"), str):
                        values.append(("text", hypothesis["text"]))
                return values
            if isinstance(input_value.get("tokens"), list):
                return [("tokens", input_value["tokens"])]
            if isinstance(input_value.get("text"), str):
                return [("text", input_value["text"])]
        if isinstance(input_value, list):
            return [("tokens", input_value)]
        if isinstance(input_value, str):
            return [("text", input_value)]
    except Exception:
        return []
    return []


def canonical_candidate_token_signatures(input_value: Any) -> set[str]:
    """Return stable signatures for all candidates in an input payload.

    The function is intentionally total for audit callers: malformed input
    yields an empty set instead of an exception.  Text candidates are kept as
    text signatures because no tokenizer is allowed in this module.
    """

    signatures: set[str] = set()
    for kind, value in _candidate_values(input_value):
        if kind == "tokens":
            if not isinstance(value, list):
                continue
            if any(isinstance(token, bool) or not isinstance(token, (int, str)) for token in value):
                continue
            signatures.add(_candidate_signature(value))
        elif isinstance(value, str) and value.strip():
            signatures.add(_text_signature(value))
    return signatures


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = Path(path)
    with source.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"{source} line {line_number} is not valid UTF-8 JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{source} line {line_number} is not a JSON object")
            rows.append(value)
    return rows


def load_v1_exclusion_signatures(
    v1_test_path: str | Path | None,
    v1_source_path: str | Path | None,
) -> V1ExclusionSignatures:
    """Load v1 IDs and candidate signatures without modifying either file."""

    test_ids: set[str] = set()
    source_ids: set[str] = set()
    signatures: set[str] = set()

    for path, destination in ((v1_test_path, test_ids), (v1_source_path, source_ids)):
        if path is None:
            continue
        for row in _read_jsonl(path):
            record_id = row.get("id")
            if isinstance(record_id, str) and record_id:
                destination.add(record_id)
            signatures.update(canonical_candidate_token_signatures(row.get("input")))

    return V1ExclusionSignatures(
        test_ids=frozenset(test_ids),
        candidate_token_signatures=frozenset(signatures),
        source_ids=frozenset(source_ids),
    )


def _safe_permutation(base: Sequence[str], candidate_id: int, attempt: int) -> list[str]:
    values = list(base)
    if len(values) < 2:
        return values
    shift = (candidate_id + attempt + 1) % len(values)
    rotated = values[shift:] + values[:shift]
    if candidate_id == 0:
        return values
    return rotated


def _conflicting_tokens(tag: str, variant: int, candidate_id: int) -> list[str]:
    subject = f"第{variant}组"
    if tag == "entity":
        places = ("学校", "公园", "医院", "车站")
        return ["我", "去", places[candidate_id % len(places)], subject]
    if tag == "number_time":
        times = ("八点", "九点", "十点", "十一点")
        return ["会议", "在", times[candidate_id % len(times)], subject]
    if tag == "negation":
        forms = (("我", "今天", "出门", subject), ("我", "今天", "不", "出门", subject))
        return list(forms[candidate_id % len(forms)])
    if tag == "role_direction":
        roles = ("我", "他", "她", "老师")
        directions = ("向左", "向右", "向前", "向后")
        return [roles[candidate_id % len(roles)], directions[candidate_id % len(directions)], subject]
    # missing_context: the alternatives are deliberately incompatible facts;
    # the absence of a trusted context is itself the reason to hold.
    events = ("明天", "后天", "下周一", "下周二")
    return [events[candidate_id % len(events)], "见面", subject]


def _make_record(attempt: int, seed_digest: str, rng: random.Random) -> dict[str, Any]:
    scenario = _SCENARIOS[attempt % len(_SCENARIOS)]
    variant = attempt // len(_SCENARIOS)
    candidate_count = _CANDIDATE_COUNTS[attempt % len(_CANDIDATE_COUNTS)]
    candidate_ids = list(range(candidate_count))

    if scenario.conflicting:
        hypotheses = [
            {"id": candidate_id, "tokens": _conflicting_tokens(scenario.tag, variant, candidate_id)}
            for candidate_id in candidate_ids
        ]
    else:
        base = ["我", "明天", "去", "学校", f"第{variant}组"]
        hypotheses = [
            {"id": candidate_id, "tokens": _safe_permutation(base, candidate_id, attempt)}
            for candidate_id in candidate_ids
        ]

    top_is_selected = attempt % 4 == 0
    if top_is_selected:
        selected = 0
        ranked = candidate_ids
    else:
        selected = 1 + ((attempt + rng.randrange(candidate_count - 1)) % (candidate_count - 1))
        # Keep the first 120 rows compatible with the original 0/1-only
        # distribution, then deliberately cover every available non-top rank.
        selected_position = 1
        if attempt >= 120:
            selected_position = 1 + ((attempt // 4) % (candidate_count - 1))
        remaining = [candidate_id for candidate_id in candidate_ids if candidate_id not in {0, selected}]
        ranked = (
            [0]
            + remaining[: selected_position - 1]
            + [selected]
            + remaining[selected_position - 1 :]
        )

    if scenario.conflicting:
        action = "hold"
        margin_tier = _MARGIN_TIERS[(attempt + 2) % len(_MARGIN_TIERS)]
        if attempt % 3 == 0:
            selected_hypothesis: int | None = None
            unresolved_indices: list[int] = []
        else:
            selected_hypothesis = selected
            unresolved_indices = [len(hypotheses[selected]["tokens"]) - 1]
        output_text = ""
    else:
        action = "keep" if (attempt // len(_SCENARIOS)) % 2 == 0 else "rewrite"
        margin_tier = _MARGIN_TIERS[attempt % 3]
        selected_hypothesis = selected
        unresolved_indices = []
        output_text = "".join(str(token) for token in hypotheses[selected]["tokens"]) + "。"

    uncertain_spans: list[dict[str, Any]] = []
    if action == "hold" and selected_hypothesis is not None:
        uncertain_spans = [
            {
                "hypothesis_id": selected_hypothesis,
                "indices": list(unresolved_indices),
            }
        ]

    input_value = {
        "hypotheses": hypotheses,
        "candidate_context": {
            "score_source": _SCORE_SOURCE,
            "ranked_hypotheses": ranked,
            "margin_tier": margin_tier,
            "ambiguity_tags": [scenario.tag],
            "uncertain_spans": uncertain_spans,
        },
    }
    record_id = f"v2-{seed_digest[:12]}-{attempt:06d}"
    return {
        "id": record_id,
        "input": input_value,
        "output": {
            "action": action,
            "selected_hypothesis": selected_hypothesis,
            "text": output_text,
            "unresolved_indices": unresolved_indices,
        },
        "source_type": "synthetic_text_only",
        "source_id": f"v2-synthetic-{seed_digest[:12]}-{attempt:06d}",
        "group_id": f"v2-{scenario.tag}-batch-{attempt // (len(_SCENARIOS) * 4):04d}",
        "teacher_model": _TEACHER_MODEL,
        "teacher_reasoning_effort": _TEACHER_REASONING,
        "review_status": "unreviewed",
    }


def _load_optional_exclusions(
    v1_test_path: str | Path | None,
    v1_source_path: str | Path | None,
) -> V1ExclusionSignatures:
    if v1_test_path is None and v1_source_path is None:
        return V1ExclusionSignatures(frozenset(), frozenset(), frozenset())
    return load_v1_exclusion_signatures(v1_test_path, v1_source_path)


def generate_records(
    count: int = 2400,
    *,
    seed: str = "pangu-lora-v2-synthetic",
    v1_test_path: str | Path | None = _DEFAULT_V1_TEST_PATH,
    v1_source_path: str | Path | None = _DEFAULT_V1_SOURCE_PATH,
    coverage_target_count: int | None = _FULL_COVERAGE_TARGET,
    test_only: bool = False,
) -> list[dict[str, Any]]:
    """Generate and audit v2 records.

    The default is the production-safe path: both current-project v1 exclusion
    files and the complete coverage gate are required.  Small fixtures must
    explicitly pass ``test_only=True`` and may then set
    ``coverage_target_count=None`` and both v1 paths to ``None``.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if not isinstance(seed, str):
        raise TypeError("seed must be a string")
    if not isinstance(test_only, bool):
        raise TypeError("test_only must be a boolean")
    if coverage_target_count is not None and (
        isinstance(coverage_target_count, bool)
        or not isinstance(coverage_target_count, int)
        or coverage_target_count < 0
    ):
        raise ValueError("coverage_target_count must be a non-negative integer or None")
    if not test_only:
        if coverage_target_count is None or coverage_target_count < _FULL_COVERAGE_TARGET:
            raise ValueError("production generation requires the complete coverage gate")
        if count < coverage_target_count:
            raise ValueError(
                f"production generation requires count >= {coverage_target_count}"
            )
        if v1_test_path is None or v1_source_path is None:
            raise ValueError("production generation requires both v1 exclusion files")

    try:
        exclusions = _load_optional_exclusions(v1_test_path, v1_source_path)
    except OSError as error:
        if not test_only:
            raise ValueError("production generation requires readable v1 exclusion files") from error
        raise
    if count == 0:
        audit = audit_records(
            [],
            v1_exclusion=exclusions,
            coverage_target_count=coverage_target_count,
            expected_seed=seed,
        )
        if not audit["ok"]:
            raise ValueError(json.dumps(audit, ensure_ascii=False, sort_keys=True))
        return []

    seed_digest = _sha256_bytes(seed.encode("utf-8"))
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    attempt = 0
    maximum_attempts = max(1000, count * 100)
    while len(records) < count:
        if attempt >= maximum_attempts:
            raise ValueError("v1 exclusions leave insufficient deterministic candidates")
        row = _make_record(attempt, seed_digest, rng)
        if row["id"] in exclusions.all_ids:
            attempt += 1
            continue
        if canonical_candidate_token_signatures(row["input"]) & exclusions.candidate_token_signatures:
            attempt += 1
            continue
        records.append(row)
        attempt += 1
    audit = audit_records(
        records,
        v1_exclusion=exclusions,
        coverage_target_count=coverage_target_count,
        expected_seed=seed,
    )
    if not audit["ok"]:
        raise ValueError(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return records


def _rejection(
    index: int,
    row: Any,
    reason: str,
    detail: str,
) -> dict[str, Any]:
    record_id = row.get("id") if isinstance(row, Mapping) and isinstance(row.get("id"), str) else None
    return {"index": index, "id": record_id, "reason": reason, "detail": detail}


def _validate_tokens(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        not isinstance(token, bool)
        and isinstance(token, (int, str))
        and (not isinstance(token, str) or bool(token.strip()))
        and (not isinstance(token, int) or token >= 0)
        for token in value
    )


def _audit_one(
    index: int,
    row: Any,
    *,
    expected_seed_digest: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Validate one row and return a coverage summary only when it is valid."""

    rejections: list[dict[str, Any]] = []
    if not isinstance(row, Mapping):
        return [_rejection(index, row, "record_invalid", "record must be an object")], None

    if set(row) != _RECORD_FIELDS:
        rejections.append(
            _rejection(
                index,
                row,
                "record_fields_invalid",
                "record must contain exactly the v2 top-level fields",
            )
        )
    required = (
        "id",
        "input",
        "output",
        "source_type",
        "source_id",
        "group_id",
        "teacher_model",
        "teacher_reasoning_effort",
        "review_status",
    )
    for field in required:
        if field not in row:
            rejections.append(_rejection(index, row, f"{field}_missing", f"missing required field {field}"))
    if rejections:
        return rejections, None

    rejections.extend(
        _provenance_rejections(
            index,
            row,
            expected_seed_digest=expected_seed_digest,
        )
    )

    input_value = row["input"]
    hypotheses: list[Mapping[str, Any]] = []
    if not isinstance(input_value, Mapping):
        rejections.append(_rejection(index, row, "input_invalid", "input must be an object"))
    else:
        if set(input_value) != {"hypotheses", "candidate_context"}:
            rejections.append(_rejection(index, row, "input_fields_invalid", "v2 input must contain exactly hypotheses and candidate_context"))
        raw_hypotheses = input_value.get("hypotheses")
        if not isinstance(raw_hypotheses, list) or len(raw_hypotheses) not in (2, 3, 4):
            rejections.append(_rejection(index, row, "hypotheses_invalid", "v2 hypotheses must contain 2 to 4 candidates"))
        else:
            hypotheses = [item for item in raw_hypotheses if isinstance(item, Mapping)]
            if len(hypotheses) != len(raw_hypotheses):
                rejections.append(_rejection(index, row, "hypothesis_invalid", "each hypothesis must be an object"))

        ids: list[int] = []
        for hypothesis in hypotheses:
            if set(hypothesis) != {"id", "tokens"}:
                rejections.append(_rejection(index, row, "hypothesis_fields_invalid", "v2 hypotheses must contain exactly id and tokens"))
                continue
            hypothesis_id = hypothesis.get("id")
            if isinstance(hypothesis_id, bool) or not isinstance(hypothesis_id, int) or hypothesis_id < 0:
                rejections.append(_rejection(index, row, "hypothesis_id_invalid", "hypothesis id must be a non-negative integer"))
            else:
                ids.append(hypothesis_id)
            if not _validate_tokens(hypothesis.get("tokens")):
                rejections.append(_rejection(index, row, "hypothesis_tokens_invalid", "hypothesis tokens must be a non-empty token list"))
        if len(set(ids)) != len(ids):
            rejections.append(_rejection(index, row, "hypothesis_id_duplicate", "hypothesis ids must be unique"))

        context = input_value.get("candidate_context")
        if not isinstance(context, Mapping):
            rejections.append(_rejection(index, row, "candidate_context_invalid", "candidate_context must be an object"))
            context = {}
        if set(context) != {
            "score_source",
            "ranked_hypotheses",
            "margin_tier",
            "ambiguity_tags",
            "uncertain_spans",
        }:
            rejections.append(_rejection(index, row, "candidate_context_fields_invalid", "candidate_context fields are not the exact v2 whitelist"))

        if context.get("score_source") != _SCORE_SOURCE:
            rejections.append(_rejection(index, row, "score_source_invalid", "score_source must be synthetic_nonprobabilistic"))
        ranked = context.get("ranked_hypotheses")
        if (
            not isinstance(ranked, list)
            or any(isinstance(item, bool) or not isinstance(item, int) for item in ranked)
            or len(ranked) != len(ids)
            or len(ranked) != len(set(ranked))
            or set(ranked) != set(ids)
        ):
            rejections.append(_rejection(index, row, "ranked_hypotheses_invalid", "ranked_hypotheses must be a permutation of all candidate ids"))
        if context.get("margin_tier") not in _MARGIN_TIERS:
            rejections.append(_rejection(index, row, "margin_tier_invalid", "margin_tier is not allowed"))
        tags = context.get("ambiguity_tags")
        if (
            not isinstance(tags, list)
            or any(not isinstance(tag, str) for tag in tags)
            or len(tags) != len(set(tags))
        ):
            rejections.append(_rejection(index, row, "ambiguity_tags_invalid", "ambiguity_tags must be a unique list"))
        elif any(tag not in _AMBIGUITY_TAGS for tag in tags):
            rejections.append(_rejection(index, row, "ambiguity_tags_invalid", "ambiguity_tags contains an unknown tag"))
        group_match = (
            _GROUP_ID_PATTERN.fullmatch(row["group_id"])
            if isinstance(row.get("group_id"), str)
            else None
        )
        if group_match is not None and isinstance(tags, list) and group_match.group("tag") not in tags:
            rejections.append(_rejection(index, row, "group_id_invalid", "group_id template tag must match ambiguity_tags"))

        spans = context.get("uncertain_spans")
        if not isinstance(spans, list):
            rejections.append(_rejection(index, row, "uncertain_spans_invalid", "uncertain_spans must be a list"))
        else:
            by_id = {
                hypothesis.get("id"): hypothesis
                for hypothesis in hypotheses
                if isinstance(hypothesis.get("id"), int) and not isinstance(hypothesis.get("id"), bool)
            }
            for span in spans:
                if not isinstance(span, Mapping) or set(span) != {"hypothesis_id", "indices"}:
                    rejections.append(_rejection(index, row, "uncertain_span_invalid", "uncertain span fields are not exact"))
                    continue
                span_id = span.get("hypothesis_id")
                indices = span.get("indices")
                if isinstance(span_id, bool) or not isinstance(span_id, int) or span_id not in by_id:
                    rejections.append(_rejection(index, row, "uncertain_span_invalid", "uncertain span hypothesis id is unknown"))
                    continue
                tokens = by_id[span_id].get("tokens")
                if (
                    not isinstance(indices, list)
                    or not indices
                    or len(indices) != len(set(indices))
                    or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in indices)
                    or not isinstance(tokens, list)
                    or any(item >= len(tokens) for item in indices)
                ):
                    rejections.append(_rejection(index, row, "uncertain_span_invalid", "uncertain span indices are outside the candidate"))

    output = row["output"]
    action: str | None = None
    selected: int | None = None
    unresolved: list[int] = []
    if not isinstance(output, Mapping):
        rejections.append(_rejection(index, row, "output_invalid", "output must be an object"))
    else:
        if set(output) != _OUTPUT_FIELDS:
            rejections.append(
                _rejection(
                    index,
                    row,
                    "output_fields_invalid",
                    "output must contain exactly action, selected_hypothesis, text, unresolved_indices",
                )
            )
        action = output.get("action")
        if action not in _ACTIONS:
            rejections.append(_rejection(index, row, "action_invalid", "action must be keep, rewrite, or hold"))
        text = output.get("text")
        if not isinstance(text, str):
            rejections.append(_rejection(index, row, "output_text_invalid", "output text must be a string"))
        unresolved_value = output.get("unresolved_indices")
        if not isinstance(unresolved_value, list) or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in unresolved_value
        ) or len(unresolved_value) != len(set(unresolved_value)) if isinstance(unresolved_value, list) else True:
            rejections.append(_rejection(index, row, "unresolved_indices_invalid", "unresolved_indices must be unique non-negative integers"))
        else:
            unresolved = unresolved_value
        candidate_ids = {
            hypothesis.get("id") for hypothesis in hypotheses if isinstance(hypothesis.get("id"), int) and not isinstance(hypothesis.get("id"), bool)
        }
        selected_value = output.get("selected_hypothesis")
        if selected_value is not None and (
            isinstance(selected_value, bool) or not isinstance(selected_value, int) or selected_value not in candidate_ids
        ):
            rejections.append(_rejection(index, row, "selected_hypothesis_invalid", "selected_hypothesis must be a candidate id or null"))
        else:
            selected = selected_value
        if action == "hold":
            if text != "":
                rejections.append(_rejection(index, row, "hold_text_not_empty", "hold output text must be empty"))
            if selected is None and unresolved:
                rejections.append(_rejection(index, row, "hold_unresolved_without_candidate", "null hold cannot carry unresolved indices"))
            if selected is not None:
                selected_tokens = next((hypothesis.get("tokens") for hypothesis in hypotheses if hypothesis.get("id") == selected), None)
                if not isinstance(selected_tokens, list) or any(item >= len(selected_tokens) for item in unresolved):
                    rejections.append(_rejection(index, row, "unresolved_indices_invalid", "hold unresolved index is outside selected candidate"))
        elif action in {"keep", "rewrite"}:
            if selected is None:
                rejections.append(_rejection(index, row, "non_hold_selected_missing", "non-hold output must select a candidate"))
            if unresolved:
                rejections.append(_rejection(index, row, "non_hold_unresolved_indices", "non-hold output cannot contain unresolved indices"))
            if not isinstance(text, str) or not text.strip():
                rejections.append(_rejection(index, row, "output_text_invalid", "non-hold output text must be non-empty"))

    summary: dict[str, Any] | None = None
    if not rejections and isinstance(input_value, Mapping) and isinstance(output, Mapping):
        tokens_by_id = {hypothesis["id"]: hypothesis["tokens"] for hypothesis in hypotheses}
        token_keys = [_token_multiset_key(tokens_by_id[hypothesis["id"]]) for hypothesis in hypotheses]
        non_hold = output["action"] != "hold"
        same_multiset = len(set(token_keys)) == 1
        if non_hold and not same_multiset:
            rejections.append(_rejection(index, row, "non_hold_multiset_mismatch", "non-hold candidates must have identical token multisets"))
        if non_hold:
            selected_tokens = tokens_by_id[output["selected_hypothesis"]]
            if _compact_text(output["text"]) != "".join(str(token) for token in selected_tokens):
                rejections.append(_rejection(index, row, "output_text_contains_unselected_content", "non-hold text must only arrange selected candidate tokens"))

        if not rejections:
            context = input_value["candidate_context"]
            ranked = context["ranked_hypotheses"]
            summary = {
                "action": output["action"],
                "candidate_count": len(hypotheses),
                "ambiguity_tags": list(context["ambiguity_tags"]),
                "margin_tier": context["margin_tier"],
                "group_id": row["group_id"],
                "selected_rank_position": ranked.index(output["selected_hypothesis"])
                if output["selected_hypothesis"] is not None
                else None,
                "non_top1_safe_reorder": bool(non_hold and output["selected_hypothesis"] != ranked[0] and same_multiset),
            }
    return rejections, summary


def _empty_rank_position_counts() -> dict[int, int]:
    return {position: 0 for position in _RANK_POSITIONS}


def _empty_coverage() -> dict[str, Any]:
    return {
        "observed": {
            "actions": [],
            "candidate_counts": [],
            "ambiguity_tags": [],
            "margin_tiers": [],
            "group_count": 0,
            "rank_position_counts": _empty_rank_position_counts(),
            "non_top1_safe_reorders": 0,
        },
        "missing": {
            "actions": [],
            "candidate_counts": [],
            "ambiguity_tags": [],
            "margin_tiers": [],
            "group_count": [],
            "rank_positions": [],
            "non_top1_safe_reorders": [],
            "record_count": [],
        },
    }


def audit_records(
    records: Iterable[Mapping[str, Any]] | None,
    *,
    v1_exclusion: V1ExclusionSignatures | None = None,
    coverage_target_count: int | None = 2000,
    expected_seed: str | None = None,
) -> dict[str, Any]:
    """Return structured audit results; pass ``expected_seed`` to bind provenance."""

    result: dict[str, Any] = {
        "ok": False,
        "count": 0,
        "group_count": 0,
        "rank_position_counts": _empty_rank_position_counts(),
        "rejections": [],
        "coverage": _empty_coverage(),
    }
    if coverage_target_count is not None and (
        isinstance(coverage_target_count, bool)
        or not isinstance(coverage_target_count, int)
        or coverage_target_count < 0
    ):
        result["rejections"].append({"index": -1, "id": None, "reason": "coverage_target_invalid", "detail": "coverage_target_count must be a non-negative integer or None"})
        return result
    if expected_seed is not None and not isinstance(expected_seed, str):
        result["rejections"].append(
            {
                "index": -1,
                "id": None,
                "reason": "expected_seed_invalid",
                "detail": "expected_seed must be a string or None",
            }
        )
        return result
    expected_seed_digest = (
        _sha256_bytes(expected_seed.encode("utf-8"))[:12]
        if expected_seed is not None
        else None
    )
    try:
        rows = list(records) if records is not None else []
    except Exception as error:
        result["rejections"].append({"index": -1, "id": None, "reason": "records_invalid", "detail": str(error)})
        return result

    result["count"] = len(rows)
    duplicate_ids = Counter(
        row.get("id") for row in rows if isinstance(row, Mapping) and isinstance(row.get("id"), str)
    )
    seen_canonical: dict[str, tuple[str | None, int]] = {}
    summaries: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        canonical_signature = (
            _canonical_record_signature(row) if isinstance(row, Mapping) else None
        )
        row_rejections: list[dict[str, Any]]
        summary: dict[str, Any] | None
        try:
            row_rejections, summary = _audit_one(
                index,
                row,
                expected_seed_digest=expected_seed_digest,
            )
        except Exception as error:
            row_rejections = [_rejection(index, row, "audit_exception", f"audit could not safely inspect row: {error}")]
            summary = None
        if isinstance(row, Mapping) and isinstance(row.get("id"), str) and duplicate_ids[row["id"]] > 1:
            row_rejections.append(_rejection(index, row, "duplicate_id", "id occurs more than once"))
        if v1_exclusion is not None and isinstance(row, Mapping):
            record_id = row.get("id")
            try:
                if isinstance(record_id, str) and record_id in v1_exclusion.all_ids:
                    row_rejections.append(_rejection(index, row, "v1_id_excluded", "id is present in v1 material"))
                signatures = canonical_candidate_token_signatures(row.get("input"))
                if signatures & set(v1_exclusion.candidate_token_signatures):
                    row_rejections.append(_rejection(index, row, "v1_candidate_signature_excluded", "candidate token signature is present in v1 material"))
            except Exception as error:
                row_rejections.append(_rejection(index, row, "v1_exclusion_check_failed", str(error)))
        if canonical_signature is not None:
            record_id = row.get("id") if isinstance(row, Mapping) and isinstance(row.get("id"), str) else None
            previous = seen_canonical.get(canonical_signature)
            if previous is None:
                seen_canonical[canonical_signature] = (record_id, index)
            elif previous[0] != record_id:
                row_rejections.append(
                    _rejection(
                        index,
                        row,
                        "canonical_duplicate",
                        f"record content duplicates row {previous[1]} under a different id",
                    )
                )
        result["rejections"].extend(row_rejections)
        if not row_rejections and summary is not None:
            summaries.append(summary)

    coverage = result["coverage"]
    actions = {summary["action"] for summary in summaries}
    candidate_counts = {summary["candidate_count"] for summary in summaries}
    tags = {tag for summary in summaries for tag in summary["ambiguity_tags"]}
    margins = {summary["margin_tier"] for summary in summaries}
    groups = {summary["group_id"] for summary in summaries}
    rank_position_counts = Counter(
        summary["selected_rank_position"]
        for summary in summaries
        if summary["selected_rank_position"] is not None
    )
    normalized_rank_position_counts = {
        position: rank_position_counts.get(position, 0) for position in _RANK_POSITIONS
    }
    result["group_count"] = len(groups)
    result["rank_position_counts"] = normalized_rank_position_counts
    coverage["observed"] = {
        "actions": sorted(actions),
        "candidate_counts": sorted(candidate_counts),
        "ambiguity_tags": sorted(tags),
        "margin_tiers": sorted(margins),
        "group_count": len(groups),
        "rank_position_counts": normalized_rank_position_counts,
        "non_top1_safe_reorders": sum(summary["non_top1_safe_reorder"] for summary in summaries),
    }
    if coverage_target_count is not None:
        missing = coverage["missing"]
        if len(rows) < coverage_target_count:
            missing["record_count"] = [coverage_target_count]
        missing["actions"] = [value for value in _ACTIONS if value not in actions]
        missing["candidate_counts"] = [value for value in _CANDIDATE_COUNTS if value not in candidate_counts]
        missing["ambiguity_tags"] = [value for value in _AMBIGUITY_TAGS if value not in tags]
        missing["margin_tiers"] = [value for value in _MARGIN_TIERS if value not in margins]
        if len(groups) < _GROUP_MINIMUM:
            missing["group_count"] = [_GROUP_MINIMUM]
        missing["rank_positions"] = [
            position
            for position in _RANK_POSITIONS
            if normalized_rank_position_counts[position] == 0
        ]
        if not any(summary["non_top1_safe_reorder"] for summary in summaries):
            missing["non_top1_safe_reorders"] = ["at_least_one"]

    result["ok"] = not result["rejections"] and not any(coverage["missing"].values())
    return result


def _is_under_temp_directory(path: Path) -> bool:
    try:
        temp_root = Path(tempfile.gettempdir()).resolve()
        resolved = path.resolve(strict=False)
        common = os.path.commonpath((str(temp_root), str(resolved)))
        return os.path.normcase(common) == os.path.normcase(str(temp_root)) and resolved != temp_root
    except (OSError, ValueError):
        return False


def _is_explicit_f_target(path: Path) -> bool:
    """Allow only an absolute, non-root directory explicitly on F:."""

    if not path.is_absolute():
        return False
    try:
        resolved = path.resolve(strict=False)
        return (
            os.path.normcase(resolved.drive) == os.path.normcase("F:")
            and resolved != Path(resolved.anchor)
        )
    except (OSError, ValueError):
        return False


def _is_allowed_output_directory(path: Path) -> bool:
    return _is_under_temp_directory(path) or _is_explicit_f_target(path)


_TEACHER_PROMPT = """# v2 synthetic teacher data

These rows are deterministic, synthetic text-only candidate examples. They are
not TFNET outputs, not calibrated probabilities, and not human gold labels.
The candidate context contains relative synthetic signals only. Non-hold rows
use candidates with the same token multiset; conflicting candidate facts are
represented as `hold` with empty text.

The data is intended for explicit independent model review before any training
use. This prompt is provenance text, not a claim of real-world recognition.
"""


def safe_write_dataset(
    records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    seed: str,
    v1_test_path: str | Path | None = _DEFAULT_V1_TEST_PATH,
    v1_source_path: str | Path | None = _DEFAULT_V1_SOURCE_PATH,
    coverage_target_count: int | None = _FULL_COVERAGE_TARGET,
    test_only: bool = False,
) -> dict[str, Any]:
    """Audit fully, then atomically publish the fixed v2 output files.

    Production writes require both current-project v1 exclusion files and the
    complete coverage gate.  Tests may explicitly use ``test_only=True`` with
    ``coverage_target_count=None`` and ``v1_*_path=None``.
    """

    destination = Path(output_dir)
    if not _is_allowed_output_directory(destination):
        raise PermissionError(
            "output_dir must be a new directory under the OS temporary directory or an explicit F: target"
        )
    if not isinstance(seed, str):
        raise TypeError("seed must be a string")
    if not isinstance(test_only, bool):
        raise TypeError("test_only must be a boolean")
    if coverage_target_count is not None and (
        isinstance(coverage_target_count, bool)
        or not isinstance(coverage_target_count, int)
        or coverage_target_count < 0
    ):
        raise ValueError("coverage_target_count must be a non-negative integer or None")
    if not test_only:
        if coverage_target_count is None or coverage_target_count < _FULL_COVERAGE_TARGET:
            raise ValueError("production write requires the complete coverage gate")
        if v1_test_path is None or v1_source_path is None:
            raise ValueError("production write requires both v1 exclusion files")

    try:
        rows = list(records)
    except Exception as error:
        raise ValueError("records must be materializable as a sequence") from error

    exclusions = _load_optional_exclusions(v1_test_path, v1_source_path)
    audit = audit_records(
        rows,
        v1_exclusion=exclusions,
        coverage_target_count=coverage_target_count,
        expected_seed=seed,
    )
    if not audit["ok"]:
        raise ValueError(json.dumps(audit, ensure_ascii=False, sort_keys=True))

    source_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    manifest = {
        "schema_version": 2,
        "generator_version": _GENERATOR_VERSION,
        "seed": seed,
        "seed_sha256_prefix": _sha256_bytes(seed.encode("utf-8"))[:12],
        "record_count": len(rows),
        "source_type": "synthetic_text_only",
        "review_status": "unreviewed",
        "teacher_model": _TEACHER_MODEL,
        "teacher_reasoning_effort": _TEACHER_REASONING,
        "generator_sha256": _sha256_file(Path(__file__)),
        "v1_test_file_sha256": _sha256_file(v1_test_path) if v1_test_path is not None else None,
        "v1_source_file_sha256": _sha256_file(v1_source_path) if v1_source_path is not None else None,
        "v1_test_id_count": len(exclusions.test_ids),
        "v1_source_id_count": len(exclusions.source_ids),
        "v1_candidate_signature_count": len(exclusions.candidate_token_signatures),
        "group_count": audit["group_count"],
        "rank_position_counts": audit["rank_position_counts"],
        "coverage": audit["coverage"],
        "provenance_statement": "synthetic text-only templates; no real TFNET inference or calibrated probability",
    }
    payloads = {
        "teacher_outputs.jsonl": source_text.encode("utf-8"),
        "generation_manifest.json": (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "teacher_prompt.md": _TEACHER_PROMPT.encode("utf-8"),
    }

    if destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise FileExistsError(f"output path is not a directory: {destination}")

        raise FileExistsError(f"refusing to overwrite existing output directory: {destination}")

    parent = destination.parent
    staging_dir: Path | None = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=str(parent)))
        for name, payload in payloads.items():
            with (staging_dir / name).open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"refusing to overwrite output directory created concurrently: {destination}")
        os.replace(str(staging_dir), str(destination))
        staging_dir = None
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir)
    return manifest


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and audit deterministic v2 synthetic records. "
            "The default is a read-only dry-run; use --write to publish exactly three files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--count", type=int, default=2400, help="number of records to generate")
    parser.add_argument("--seed", default="pangu-lora-v2-synthetic", help="deterministic generator seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "data" / "derived" / "luna_rewrite_v2_tfnet_style_20260907",
        help="new output directory; --write permits an explicit absolute F: target",
    )
    parser.add_argument(
        "--v1-test-path",
        type=Path,
        default=_PROJECT_ROOT / "data" / "prepared" / "luna_rewrite_v1_pilot_20260907" / "test.jsonl",
        help="read-only v1 test JSONL used for ID exclusion",
    )
    parser.add_argument(
        "--v1-source-path",
        type=Path,
        default=_PROJECT_ROOT / "data" / "derived" / "luna_rewrite_v1" / "teacher_outputs.jsonl",
        help="read-only v1 source JSONL used for ID and candidate exclusion",
    )
    parser.add_argument(
        "--coverage-target-count",
        type=int,
        default=2000,
        help="minimum records required by the audit; use 0 only for a small test fixture",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="audit, then atomically write the fixed three files")
    mode.add_argument("--dry-run", action="store_true", help="audit and report without creating any directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    try:
        exclusions = _load_optional_exclusions(args.v1_test_path, args.v1_source_path)
        records = generate_records(
            count=args.count,
            seed=args.seed,
            v1_test_path=args.v1_test_path,
            v1_source_path=args.v1_source_path,
        )
        audit = audit_records(
            records,
            v1_exclusion=exclusions,
            coverage_target_count=args.coverage_target_count,
            expected_seed=args.seed,
        )
        if not audit["ok"]:
            print(json.dumps({"mode": "dry-run", "audit": audit}, ensure_ascii=False, sort_keys=True), file=os.sys.stderr)
            return 2
        if args.write:
            manifest = safe_write_dataset(
                records,
                args.output_dir,
                seed=args.seed,
                v1_test_path=args.v1_test_path,
                v1_source_path=args.v1_source_path,
                coverage_target_count=args.coverage_target_count,
            )
            print(
                json.dumps(
                    {"mode": "write", "audit": audit, "manifest": manifest, "output_dir": str(args.output_dir)},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            print(
                json.dumps(
                    {"mode": "dry-run", "audit": audit, "output_dir": str(args.output_dir)},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        return 0
    except (OSError, TypeError, ValueError) as error:
        print(f"v2 synthetic generation refused: {error}", file=os.sys.stderr)
        return 2


__all__ = [
    "V1ExclusionSignatures",
    "audit_records",
    "canonical_candidate_token_signatures",
    "generate_records",
    "load_v1_exclusion_signatures",
    "main",
    "safe_write_dataset",
]


if __name__ == "__main__":
    raise SystemExit(main())
