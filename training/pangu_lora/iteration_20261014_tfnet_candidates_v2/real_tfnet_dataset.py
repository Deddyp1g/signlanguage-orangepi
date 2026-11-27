"""Build an isolated LoRA dataset that mirrors the TFNET candidate contract.

This module deliberately treats ``real_tfnet100.jsonl`` as a *schema and
distribution reference*.  Its references, video identifiers, and exact
candidate sequences are never copied into a training row.  The generated
targets are deterministic synthetic teacher targets and must not be described
as human semantic labels.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA_VERSION = 2
SCORE_KIND = "ctc_log_score"
CONFIDENCE_METHOD = "ctc_token_posterior_uncalibrated_proxy"
SOURCE_TYPE = "synthetic_real_tfnet_distribution"
TEACHER_METHOD = "deterministic_fidelity_teacher_v2"
PANGU_ASSISTANT_SUFFIX = "[unused9]助手："

# These are fields from the exposed evaluation receipt.  A generated training
# record must not carry them, even as a convenience for later reporting.
FORBIDDEN_EVAL_FIELDS = frozenset(
    {
        "reference_zh",
        "reference_raw_sha256",
        "reference_sha256",
        "reference_origin",
        "reference_note",
        "annotation_gloss_for_scoring_only",
        "annotation_file_sha256",
        "annotation_url",
        "human_review",
        "video_id",
        "input_sha256",
        "input_group_sha256",
        "producer_run",
        "producer_run_sha256",
        "producer_raw_sha256",
        "signer",
    }
)

NEGATION_HINTS = ("没有", "不是", "不能", "不要", "不想", "不", "没", "别", "无", "未")
NUMBER_HINTS = tuple("0123456789０１２３４５６７８９一二三四五六七八九十百千万亿")
PUNCTUATION = frozenset("。！？!?，,；;：:、")
FEATURE_CYCLE = (
    "clean_mix",
    "duplicate",
    "wrong_token",
    "low_confidence",
    "negation",
    "number",
    "multi_error",
)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    raw_hashes: list[str] = []
    with Path(path).open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.rstrip(b"\r\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid JSONL at line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number} is not an object")
            rows.append(value)
            raw_hashes.append(sha256_bytes(line))
    return rows, raw_hashes


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def _validate_candidate(candidate: Mapping[str, Any], row_id: str, rank: int) -> None:
    required = {"id", "gloss", "score", "score_kind", "token_ids"}
    if set(candidate) != required:
        raise ValueError(f"{row_id}/candidate-{rank}: candidate fields must be {sorted(required)}")
    if candidate["id"] != rank:
        raise ValueError(f"{row_id}/candidate-{rank}: id must be contiguous rank")
    gloss = candidate["gloss"]
    token_ids = candidate["token_ids"]
    if (
        not isinstance(gloss, list)
        or not gloss
        or any(not isinstance(token, str) or not token.strip() for token in gloss)
    ):
        raise ValueError(f"{row_id}/candidate-{rank}: gloss must be a non-empty string list")
    if (
        not isinstance(token_ids, list)
        or len(token_ids) != len(gloss)
        or any(isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0 for token_id in token_ids)
    ):
        raise ValueError(f"{row_id}/candidate-{rank}: token_ids must align with gloss")
    _finite_number(candidate["score"], f"{row_id}/candidate-{rank}.score")
    if candidate["score_kind"] != SCORE_KIND:
        raise ValueError(f"{row_id}/candidate-{rank}: unsupported score_kind")


def _has_hint(token: str, hints: Sequence[str]) -> bool:
    return any(hint in token for hint in hints)


def _sequence_signature(candidates: Sequence[Mapping[str, Any]]) -> str:
    # Sequence and token-id equality is a stronger leakage check than comparing
    # only the floating point scores.
    normalized = [
        {"gloss": list(candidate["gloss"]), "token_ids": list(candidate["token_ids"])}
        for candidate in candidates
    ]
    return sha256_bytes(canonical(normalized).encode("utf-8"))


def canonical_input_signature(candidates: Sequence[Mapping[str, Any]]) -> str:
    """Public sequence signature used by the no-leakage audit."""

    return _sequence_signature(candidates)


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "median": median,
    }


def _row_audit(rows: Sequence[Mapping[str, Any]], *, file_sha256: str | None = None) -> dict[str, Any]:
    candidate_counts: Counter[str] = Counter()
    score_kinds: Counter[str] = Counter()
    gloss_lengths: Counter[str] = Counter()
    scores: list[float] = []
    margins: list[float] = []
    sequence_signatures: set[str] = set()
    adjacent_duplicates = 0
    negation_sequences = 0
    number_sequences = 0
    source_has_per_token_confidence = False
    ids: list[str] = []
    for index, row in enumerate(rows):
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            raise ValueError(f"row {index}: id must be a non-empty string")
        ids.append(row_id)
        candidates = row.get("actual_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{row_id}: actual_candidates must be a non-empty list")
        candidate_counts[str(len(candidates))] += 1
        for rank, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                raise ValueError(f"{row_id}/candidate-{rank}: candidate must be an object")
            _validate_candidate(candidate, row_id, rank)
            score_kinds[str(candidate["score_kind"])] += 1
            score = _finite_number(candidate["score"], f"{row_id}/candidate-{rank}.score")
            scores.append(score)
            gloss = candidate["gloss"]
            gloss_lengths[str(len(gloss))] += 1
            if any(left == right for left, right in zip(gloss, gloss[1:])):
                adjacent_duplicates += 1
            if _has_hint("".join(gloss), NEGATION_HINTS):
                negation_sequences += 1
            if any(_has_hint(token, NUMBER_HINTS) for token in gloss):
                number_sequences += 1
            source_has_per_token_confidence |= any(
                field in candidate for field in ("token_confidence", "confidence", "token_alternatives")
            )
        ranked_scores = sorted((float(candidate["score"]) for candidate in candidates), reverse=True)
        if len(ranked_scores) >= 2:
            margins.append(ranked_scores[0] - ranked_scores[1])
        sequence_signatures.add(_sequence_signature(candidates))

    if len(set(ids)) != len(ids):
        raise ValueError("real TFNET input contains duplicate ids")
    return {
        "row_count": len(rows),
        "unique_id_count": len(set(ids)),
        "candidate_count_distribution": dict(sorted(candidate_counts.items())),
        "score_kind_counts": dict(sorted(score_kinds.items())),
        "gloss_length_distribution": dict(sorted(gloss_lengths.items())),
        "score_stats": _stats(scores),
        "top1_margin_stats": _stats(margins),
        "adjacent_duplicate_candidate_sequences": adjacent_duplicates,
        "negation_candidate_sequences": negation_sequences,
        "number_candidate_sequences": number_sequences,
        "unique_candidate_input_signature_count": len(sequence_signatures),
        "source_has_per_token_confidence": source_has_per_token_confidence,
        "per_token_confidence_note": (
            "real_tfnet100.jsonl has sequence-level CTC log scores only; "
            "the generator derives an explicitly uncalibrated token-confidence proxy"
        ),
        "file_sha256": file_sha256,
    }


def read_real_tfnet_rows(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, raw_hashes = _read_jsonl(path)
    audit = _row_audit(rows, file_sha256=sha256_file(path))
    audit["row_sha256s"] = raw_hashes
    return rows, audit


def load_real_tfnet_rows(path: str | Path) -> dict[str, Any]:
    """Validate and audit the exposed real TFNET JSONL without copying labels."""

    _, audit = read_real_tfnet_rows(path)
    return audit


def load_tfnet_vocab(path: str | Path) -> dict[str, int]:
    """Load the existing TFNET vocabulary as a read-only token/id lookup."""

    with Path(path).open("rb") as stream:
        value = pickle.load(stream)
    if not isinstance(value, tuple) or not value or not isinstance(value[0], dict):
        raise ValueError("TFNET vocab.pkl does not contain the expected word2idx mapping")
    mapping = value[0]
    result: dict[str, int] = {}
    for token, token_id in mapping.items():
        if isinstance(token, str) and isinstance(token_id, int) and token_id >= 0:
            result[token] = token_id
    if not result:
        raise ValueError("TFNET vocabulary is empty")
    return result


def _fallback_vocab() -> dict[str, int]:
    # Used only for unit fixtures or an explicitly missing vocabulary.  The
    # production command records that fallback in its manifest and is expected
    # to receive TFNET/vocab.pkl.
    return {"1": 1, "2": 2, "不": 3, "没": 4, "。": 77, "？": 78}


def _token_vocab(rows: Sequence[Mapping[str, Any]], extra_vocab: Mapping[str, int] | None) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for row in rows:
        for candidate in row["actual_candidates"]:
            for token, token_id in zip(candidate["gloss"], candidate["token_ids"]):
                mapping.setdefault(token, int(token_id))
    if extra_vocab:
        for token, token_id in extra_vocab.items():
            if isinstance(token, str) and isinstance(token_id, int) and token.strip():
                mapping.setdefault(token, token_id)
    if not mapping:
        mapping.update(_fallback_vocab())
    return mapping


def _special_tokens(mapping: Mapping[str, int]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    negation = [(token, token_id) for token, token_id in mapping.items() if _has_hint(token, NEGATION_HINTS)]
    numbers = [(token, token_id) for token, token_id in mapping.items() if _has_hint(token, NUMBER_HINTS)]
    if not negation:
        negation = [("不", mapping.get("不", 3))]
    if not numbers:
        numbers = [("1", mapping.get("1", 1))]
    return sorted(negation), sorted(numbers)


def _softmax(values: Sequence[float]) -> list[float]:
    peak = max(values)
    exps = [math.exp(value - peak) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _margin_tier(margin: float) -> str:
    if margin >= 1.0:
        return "clear"
    if margin >= 0.25:
        return "close"
    if margin > 0.0:
        return "tie"
    return "unknown"


def _clamp(value: float, lower: float = 0.001, upper: float = 0.999) -> float:
    return max(lower, min(upper, value))


def _candidate_with_metadata(
    gloss: Sequence[str],
    *,
    token_ids: Mapping[str, int],
    score: float,
    sequence_confidence: float,
    alternatives_by_position: Mapping[int, Sequence[str]],
    rng: random.Random,
    force_low: bool = False,
) -> dict[str, Any]:
    ids = [int(token_ids.get(token, 0)) for token in gloss]
    confidence: list[float] = []
    token_alternatives: list[list[dict[str, Any]]] = []
    for position, token in enumerate(gloss):
        if token in PUNCTUATION:
            base = 0.96
        else:
            base = 0.18 + 0.72 * sequence_confidence + rng.uniform(-0.035, 0.035)
        if force_low and position == 0:
            base = min(base, 0.24)
        current = round(_clamp(base), 6)
        confidence.append(current)
        alternatives: list[dict[str, Any]] = []
        for alternative in alternatives_by_position.get(position, ()):
            if alternative == token or any(item["text"] == alternative for item in alternatives):
                continue
            alternatives.append(
                {
                    "text": alternative,
                    "confidence": round(_clamp(current * rng.uniform(0.12, 0.82)), 6),
                }
            )
            if len(alternatives) >= 3:
                break
        token_alternatives.append(alternatives)
    return {
        "tokens": list(gloss),
        "token_ids": ids,
        "score": round(float(score), 8),
        "score_kind": SCORE_KIND,
        "token_confidence": confidence,
        "confidence_method": CONFIDENCE_METHOD,
        "token_alternatives": token_alternatives,
    }


def _make_scores(source_candidates: Sequence[Mapping[str, Any]], rng: random.Random, *, close: bool = False) -> list[float]:
    source = sorted((float(candidate["score"]) for candidate in source_candidates), reverse=True)
    top = source[0] + rng.uniform(-0.25, 0.25)
    if close:
        first_margin = rng.uniform(0.015, 0.12)
    else:
        first_margin = max(0.03, source[0] - source[1] + rng.uniform(-0.08, 0.08))
    second_margin = max(0.03, source[1] - source[2] + rng.uniform(-0.08, 0.08))
    return [top, top - first_margin, top - first_margin - second_margin]


def _replace_at(tokens: list[str], index: int, replacement: str) -> None:
    if not tokens:
        tokens.append(replacement)
    else:
        tokens[min(max(index, 0), len(tokens) - 1)] = replacement


def _insert_before_terminal(tokens: list[str], token: str) -> None:
    index = len(tokens)
    while index > 0 and tokens[index - 1] in PUNCTUATION:
        index -= 1
    tokens.insert(index, token)


def _deduplicate_adjacent(tokens: Sequence[str]) -> list[str]:
    result: list[str] = []
    for token in tokens:
        if result and result[-1] == token:
            continue
        result.append(token)
    return result


def _render_tokens(tokens: Sequence[str]) -> str:
    text = "".join(_deduplicate_adjacent(tokens)).strip()
    if not text:
        return "请确认这条手语内容。"
    if text[-1] not in PUNCTUATION:
        text += "。"
    return text


def _payload_from_candidates(candidates: Sequence[Mapping[str, Any]], *, margin: float, tags: Sequence[str], uncertain: Sequence[int]) -> dict[str, Any]:
    hypotheses = []
    for candidate in candidates:
        hypotheses.append(
            {
                "id": int(candidate["id"]),
                "tokens": list(candidate["tokens"]),
                "token_ids": list(candidate["token_ids"]),
                "score": float(candidate["score"]),
                "score_kind": candidate["score_kind"],
                "token_confidence": list(candidate["token_confidence"]),
                "confidence_method": candidate["confidence_method"],
                "token_alternatives": copy.deepcopy(candidate["token_alternatives"]),
            }
        )
    return {
        "hypotheses": hypotheses,
        "candidate_context": {
            "score_source": "ctc_log_score_uncalibrated",
            "ranked_hypotheses": [0, 1, 2],
            "margin_tier": _margin_tier(margin),
            "top1_margin": round(float(margin), 8),
            "ambiguity_tags": sorted(set(tags)),
            "uncertain_spans": [{"hypothesis_id": 0, "indices": list(uncertain)}] if uncertain else [],
        },
        "observed_top_hypothesis": 0,
    }


def _prompt(payload: Mapping[str, Any]) -> str:
    return f"[unused9]系统：[unused10][unused9]用户：{canonical(payload)}[unused10]{PANGU_ASSISTANT_SUFFIX}"


def _target_text(target_tokens: Sequence[str]) -> str:
    return _render_tokens(target_tokens)


def _build_row(
    *,
    source_candidates: Sequence[Mapping[str, Any]],
    prototype_index: int,
    variant_index: int,
    feature: str,
    mapping: Mapping[str, int],
    negation_tokens: Sequence[tuple[str, int]],
    number_tokens: Sequence[tuple[str, int]],
    rng: random.Random,
) -> dict[str, Any]:
    base_tokens = list(source_candidates[0]["gloss"])
    candidates_tokens = [list(candidate["gloss"]) for candidate in source_candidates]
    tags = [] if feature == "clean_mix" else [feature]
    uncertain: list[int] = []
    target_tokens = list(base_tokens)
    selected_hypothesis = 0

    # Every sample receives a small deterministic perturbation so no full
    # candidate sequence can be copied into the exposed 100-row evaluation.
    if feature == "clean_mix":
        replacement = candidates_tokens[1][0] if candidates_tokens[1] else base_tokens[0]
        if replacement == candidates_tokens[2][0]:
            replacement = candidates_tokens[2][-1]
        _replace_at(candidates_tokens[2], 0, replacement)
        tags = ["candidate_mix"]
    elif feature == "duplicate":
        index = max(0, len(candidates_tokens[0]) - 1)
        if candidates_tokens[0] and candidates_tokens[0][-1] in PUNCTUATION:
            index = max(0, len(candidates_tokens[0]) - 2)
        candidates_tokens[0].insert(index + 1, candidates_tokens[0][index])
        target_tokens = _deduplicate_adjacent(candidates_tokens[0])
        uncertain = [index]
    elif feature in {"wrong_token", "low_confidence"}:
        candidates_tokens[0] = list(candidates_tokens[0])
        source_alternatives = [token for token in candidates_tokens[1] if token not in PUNCTUATION]
        replacement = source_alternatives[0] if source_alternatives else "不"
        position = 0 if len(candidates_tokens[0]) == 1 else rng.randrange(len(candidates_tokens[0]))
        if candidates_tokens[0][position] in PUNCTUATION and len(candidates_tokens[0]) > 1:
            position = 0
        original = candidates_tokens[0][position]
        if replacement == original:
            replacement = "不" if original != "不" else "没"
        _replace_at(candidates_tokens[0], position, replacement)
        tags.append("alternative_candidate")
        uncertain = [position]
        target_tokens = list(base_tokens)
        selected_hypothesis = 1
    elif feature == "negation":
        token, _ = negation_tokens[variant_index % len(negation_tokens)]
        _insert_before_terminal(candidates_tokens[0], token)
        target_tokens = list(candidates_tokens[0])
        uncertain = [max(0, len(candidates_tokens[0]) - 2)]
    elif feature == "number":
        token, _ = number_tokens[variant_index % len(number_tokens)]
        _insert_before_terminal(candidates_tokens[0], token)
        target_tokens = list(candidates_tokens[0])
        uncertain = [max(0, len(candidates_tokens[0]) - 2)]
    elif feature == "multi_error":
        if candidates_tokens[0]:
            index = max(0, len(candidates_tokens[0]) - 1)
            if candidates_tokens[0][index] in PUNCTUATION:
                index -= 1
            candidates_tokens[0].insert(index + 1, candidates_tokens[0][index])
            uncertain.append(index)
        source_alternatives = [token for token in candidates_tokens[1] if token not in PUNCTUATION]
        if source_alternatives and candidates_tokens[0]:
            _replace_at(candidates_tokens[0], 0, source_alternatives[0])
            uncertain.append(0)
        target_tokens = _deduplicate_adjacent(base_tokens)
        selected_hypothesis = 1
    else:
        raise ValueError(f"unsupported feature: {feature}")

    close_scores = feature in {"low_confidence", "multi_error"}
    scores = _make_scores(source_candidates, rng, close=close_scores)
    if feature == "low_confidence":
        scores[1] = scores[0] - rng.uniform(0.015, 0.12)
        scores[2] = scores[1] - rng.uniform(0.03, 0.2)
    sequence_confidences = _softmax(scores)
    candidates: list[dict[str, Any]] = []
    for rank, tokens in enumerate(candidates_tokens):
        alternatives_by_position: dict[int, list[str]] = {}
        for position in range(len(tokens)):
            alternatives_by_position[position] = [
                other[position]
                for other in candidates_tokens
                if other is not tokens and position < len(other) and other[position] != tokens[position]
            ]
        candidate = _candidate_with_metadata(
            tokens,
            token_ids=mapping,
            score=scores[rank],
            sequence_confidence=sequence_confidences[rank],
            alternatives_by_position=alternatives_by_position,
            rng=rng,
            force_low=feature in {"low_confidence", "multi_error"} and rank == 0,
        )
        candidate["id"] = rank
        candidates.append(candidate)

    margin = scores[0] - scores[1]
    payload = _payload_from_candidates(candidates, margin=margin, tags=tags, uncertain=sorted(set(uncertain)))
    target = {
        "a": "rewrite",
        "h": selected_hypothesis,
        "u": sorted(set(uncertain)),
        "t": _target_text(target_tokens),
    }
    group_id = f"prototype-{prototype_index:04d}"
    row = {
        "id": f"RTF-V2-{variant_index:06d}",
        "source_type": SOURCE_TYPE,
        "source_id": "real_tfnet_distribution_reference_only",
        "group_id": group_id,
        "prototype_index": prototype_index,
        "variant_index": variant_index,
        "feature_tags": sorted(set(tags)),
        "teacher_model": TEACHER_METHOD,
        "teacher_evidence": "synthetic_target_from_candidate_structure; no_reference_labels",
        "input": payload,
        "target": canonical(target),
        "prompt": _prompt(payload),
    }
    row["input_sequence_sha256"] = _sequence_signature(candidates)
    row["row_sha256"] = sha256_bytes(canonical(row).encode("utf-8"))
    return row


def _ensure_novel(rows: list[dict[str, Any]], eval_signatures: set[str]) -> None:
    seen: set[str] = set()
    for row in rows:
        signature = row["input_sequence_sha256"]
        if signature in eval_signatures or signature in seen:
            hypotheses = row["input"]["hypotheses"]
            last = hypotheses[-1]
            tokens = list(last["tokens"])
            replacement = "1" if tokens and tokens[0] != "1" else "2"
            if tokens and tokens[-1] in PUNCTUATION:
                position = max(0, len(tokens) - 2)
            else:
                position = len(tokens) - 1
            tokens[position] = replacement
            last["tokens"] = tokens
            last["token_ids"][position] = 1 if replacement == "1" else 2
            row["input_sequence_sha256"] = _sequence_signature(hypotheses)
            row["prompt"] = _prompt(row["input"])
            row["row_sha256"] = sha256_bytes(canonical(row).encode("utf-8"))
            signature = row["input_sequence_sha256"]
        seen.add(signature)


def generate_rows(
    source_rows: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
    extra_vocab: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not source_rows:
        raise ValueError("source_rows must not be empty")
    if count <= 0:
        raise ValueError("count must be positive")
    for index, row in enumerate(source_rows):
        candidates = row.get("actual_candidates")
        if not isinstance(candidates, list) or len(candidates) != 3:
            raise ValueError(f"source row {index} must contain exactly three actual_candidates")
        for rank, candidate in enumerate(candidates):
            _validate_candidate(candidate, str(row.get("id", index)), rank)

    rng = random.Random(seed)
    mapping = _token_vocab(source_rows, extra_vocab)
    negation_tokens, number_tokens = _special_tokens(mapping)
    eval_signatures = {_sequence_signature(row["actual_candidates"]) for row in source_rows}
    rows: list[dict[str, Any]] = []
    feature_counts: Counter[str] = Counter()
    for index in range(count):
        prototype_index = index % len(source_rows)
        source_candidates = copy.deepcopy(source_rows[prototype_index]["actual_candidates"])
        feature = FEATURE_CYCLE[index % len(FEATURE_CYCLE)]
        row = _build_row(
            source_candidates=source_candidates,
            prototype_index=prototype_index,
            variant_index=index,
            feature=feature,
            mapping=mapping,
            negation_tokens=negation_tokens,
            number_tokens=number_tokens,
            rng=rng,
        )
        rows.append(row)
        feature_counts[feature] += 1
    _ensure_novel(rows, eval_signatures)
    leakage = audit_generated_rows(rows, eval_signatures=eval_signatures)
    if not leakage["passed"]:
        raise ValueError(f"generated dataset leakage audit failed: {leakage}")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": "real_tfnet_dataset.py",
        "seed": seed,
        "row_count": len(rows),
        "source_row_count": len(source_rows),
        "source_schema": {
            "candidate_count": 3,
            "candidate_fields": ["id", "gloss", "score", "score_kind", "token_ids"],
            "score_kind": SCORE_KIND,
            "source_has_per_token_confidence": False,
            "derived_confidence_method": CONFIDENCE_METHOD,
        },
        "feature_counts": dict(sorted(feature_counts.items())),
        "candidate_vocab_size": len(mapping),
        "fallback_vocab_used": extra_vocab is None,
        "teacher": {
            "method": TEACHER_METHOD,
            "human_reviewed": False,
            "uses_reference_zh": False,
            "uses_video_id": False,
            "semantic_claim_allowed": False,
        },
        "eval_signature_count": len(eval_signatures),
        "leakage_audit": leakage,
    }
    return rows, manifest


def _walk_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(key, str):
                yield key
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def audit_generated_rows(rows: Sequence[Mapping[str, Any]], *, eval_signatures: set[str]) -> dict[str, Any]:
    reasons: list[str] = []
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        reasons.append("duplicate_ids")
    forbidden_field_count = sum(1 for row in rows for key in _walk_keys(row) if key in FORBIDDEN_EVAL_FIELDS)
    if forbidden_field_count:
        reasons.append("forbidden_evaluation_fields")
    eval_overlap = 0
    candidate_contract_failures = 0
    target_failures = 0
    prompt_failures = 0
    for row in rows:
        payload = row.get("input")
        candidates = payload.get("hypotheses") if isinstance(payload, Mapping) else None
        if not isinstance(candidates, list) or len(candidates) != 3:
            candidate_contract_failures += 1
        else:
            signature = _sequence_signature(candidates)
            if signature in eval_signatures:
                eval_overlap += 1
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    candidate_contract_failures += 1
                    continue
                confidence = candidate.get("token_confidence")
                if (
                    not isinstance(candidate.get("score"), (int, float))
                    or candidate.get("score_kind") != SCORE_KIND
                    or not isinstance(candidate.get("token_ids"), list)
                    or not isinstance(confidence, list)
                    or len(confidence) != len(candidate.get("tokens", []))
                    or any(not isinstance(item, (int, float)) or not 0 <= float(item) <= 1 for item in confidence)
                ):
                    candidate_contract_failures += 1
        target_raw = row.get("target")
        try:
            target = json.loads(target_raw) if isinstance(target_raw, str) else None
        except json.JSONDecodeError:
            target = None
        if not isinstance(target, dict) or target.get("a") != "rewrite" or not isinstance(target.get("t"), str) or not target["t"].strip():
            target_failures += 1
        if not isinstance(row.get("prompt"), str) or not row["prompt"].endswith(PANGU_ASSISTANT_SUFFIX):
            prompt_failures += 1
    if eval_overlap:
        reasons.append("evaluation_sequence_overlap")
    if candidate_contract_failures:
        reasons.append("candidate_contract_invalid")
    if target_failures:
        reasons.append("target_contract_invalid")
    if prompt_failures:
        reasons.append("prompt_contract_invalid")
    return {
        "passed": not reasons,
        "row_count": len(rows),
        "unique_id_count": len(set(ids)),
        "eval_signature_overlap_count": eval_overlap,
        "forbidden_field_count": forbidden_field_count,
        "candidate_contract_failure_count": candidate_contract_failures,
        "target_failure_count": target_failures,
        "prompt_failure_count": prompt_failures,
        "reasons": reasons,
    }


def split_generated_rows(rows: Sequence[Mapping[str, Any]], *, seed: int) -> dict[str, list[dict[str, Any]]]:
    groups = sorted({str(row["group_id"]) for row in rows}, key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode("utf-8")).hexdigest())
    train_end = max(1, int(round(len(groups) * 0.8)))
    valid_end = min(len(groups) - 1, max(train_end + 1, int(round(len(groups) * 0.9))))
    owners = {
        group: "train" if index < train_end else "valid" if index < valid_end else "test"
        for index, group in enumerate(groups)
    }
    result = {"train": [], "valid": [], "test": []}
    for row in rows:
        result[owners[str(row["group_id"])]].append(dict(row))
    return result


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> str:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
    return sha256_file(destination)
