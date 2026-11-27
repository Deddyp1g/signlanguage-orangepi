"""Strict, model-independent validation for the short rewrite protocol."""

from __future__ import annotations

import math
import numbers
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping

try:
    from .controlled_insertions import resolve_controlled_insertions
except ImportError:  # Support direct loading by the isolated pytest harness.
    from controlled_insertions import resolve_controlled_insertions


MAX_CANDIDATES = 16
MAX_GLOSSES_PER_CANDIDATE = 256
MAX_TEXT_LENGTH = 256
SEMANTIC_PROOF_SCOPE = "protected-token-and-allowlist-only"


class RewriteContractError(ValueError):
    """The provider did not return a safe, structured rewrite decision."""


class RewriteSemanticError(RewriteContractError):
    """The response is structured but changes protected meaning."""


def _is_integer(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _candidate_rows(candidates):
    if isinstance(candidates, (str, bytes)) or candidates is None:
        raise RewriteContractError("candidates must be a list")
    try:
        rows = list(candidates)
    except TypeError as exc:
        raise RewriteContractError("candidates must be a list") from exc
    if len(rows) > MAX_CANDIDATES:
        raise RewriteContractError("too many candidates")
    seen = set()
    checked = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise RewriteContractError("candidate must be an object")
        required = {"id", "gloss", "score", "score_kind", "token_ids"}
        if set(row) != required:
            raise RewriteContractError("candidate fields are not exact")
        rank_id = row["id"]
        if not _is_integer(rank_id) or rank_id < 0 or rank_id in seen:
            raise RewriteContractError("candidate.id must be a unique non-negative integer")
        gloss = row["gloss"]
        token_ids = row["token_ids"]
        if not isinstance(gloss, list) or len(gloss) > MAX_GLOSSES_PER_CANDIDATE:
            raise RewriteContractError("candidate.gloss must be a bounded list")
        if any(not isinstance(item, str) or not item or len(item) > MAX_TEXT_LENGTH for item in gloss):
            raise RewriteContractError("candidate.gloss contains an invalid item")
        if not isinstance(token_ids, list) or len(token_ids) != len(gloss):
            raise RewriteContractError("candidate.token_ids must match candidate.gloss")
        if any(not _is_integer(item) or item < 0 for item in token_ids):
            raise RewriteContractError("candidate.token_ids must contain integer IDs")
        score = row["score"]
        if isinstance(score, bool) or not isinstance(score, numbers.Real) or not math.isfinite(float(score)):
            raise RewriteContractError("candidate.score must be finite")
        if row["score_kind"] != "ctc_log_score":
            raise RewriteContractError("candidate.score_kind is unsupported")
        seen.add(int(rank_id))
        checked.append({
            "id": int(rank_id),
            "gloss": list(gloss),
            "score": float(score),
            "score_kind": row["score_kind"],
            "token_ids": [int(item) for item in token_ids],
        })
    return checked


def _text(value):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT_LENGTH:
        raise RewriteContractError("t must be a short non-empty string")
    if any(ord(char) < 32 and char not in "\t" for char in value):
        raise RewriteContractError("t contains control characters")
    return value.strip()


_SAFE_ALIASES = {"帮助": ("帮",)}
_SAFE_INSERTIONS = (
    "能否", "是否", "一下", "可以", "请", "能", "帮", "我",
    "吗", "呢", "吧", "了", "的", "在", "要", "想",
)
_NEGATION_MARKERS = ("不能", "不要", "没有", "不会", "别", "不", "没", "无", "未")
_PUNCTUATION_RE = re.compile(r"[^\w\u3400-\u9fff]+", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?|[〇零一二三四五六七八九十百千万亿两]+")


def _remove_once(value, fragment):
    index = value.find(fragment)
    if index < 0:
        return value, False
    return value[:index] + value[index + len(fragment):], True


def _atoms(value, pattern):
    return Counter(pattern.findall(re.sub(r"\s+", "", value)))


def _negation_counts(value):
    remaining = re.sub(r"\s+", "", value)
    counts = Counter()
    for marker in sorted(_NEGATION_MARKERS, key=len, reverse=True):
        while marker in remaining:
            remaining, found = _remove_once(remaining, marker)
            if not found:
                break
            counts[marker] += 1
    return counts


def _strip_controlled_insertions(text, allowed_insertions):
    remaining = text
    budgets = Counter(allowed_insertions)
    for insertion in sorted(budgets, key=len, reverse=True):
        while budgets[insertion] and insertion in remaining:
            remaining, found = _remove_once(remaining, insertion)
            if not found:
                break
            budgets[insertion] -= 1
    return remaining


def _validate_protected_content(gloss, text, allowed_insertions=()):
    """Audit protected facts and a bounded grammar insertion set."""
    compact = re.sub(r"\s+", "", text)
    audited_compact = _strip_controlled_insertions(compact, allowed_insertions)
    gloss_text = "".join(gloss)
    if _atoms(gloss_text, _NUMBER_RE) != _atoms(audited_compact, _NUMBER_RE):
        raise RewriteSemanticError("改写改变了数字")
    if _negation_counts(gloss_text) != _negation_counts(audited_compact):
        raise RewriteSemanticError("改写改变了否定含义")
    remainder = audited_compact
    for token in sorted(gloss, key=len, reverse=True):
        remainder, found = _remove_once(remainder, token)
        if found:
            continue
        for alias in _SAFE_ALIASES.get(token, ()):
            remainder, found = _remove_once(remainder, alias)
            if found:
                break
        if not found:
            raise RewriteSemanticError("改写改变了受保护候选词")
    inserted_count = 0
    for insertion in sorted(_SAFE_INSERTIONS, key=len, reverse=True):
        while insertion in remainder:
            remainder, found = _remove_once(remainder, insertion)
            if not found:
                break
            inserted_count += 1
    if inserted_count > 4:
        raise RewriteSemanticError("改写插入了过多功能词")
    remainder = _PUNCTUATION_RE.sub("", remainder)
    if re.search(r"[A-Za-z0-9\u3400-\u9fff]", remainder):
        raise RewriteSemanticError("改写新增或替换了未审计内容")


def _validate_controlled_gap(gap, allowed_insertions):
    """Allow only punctuation, whitespace and request-local additions."""
    remaining = gap
    budgets = Counter(allowed_insertions)
    for insertion in sorted(budgets, key=len, reverse=True):
        while budgets[insertion] and insertion in remaining:
            remaining, found = _remove_once(remaining, insertion)
            if not found:
                break
            budgets[insertion] -= 1
    if any(
        not char.isspace() and not unicodedata.category(char).startswith("P")
        for char in remaining
    ):
        raise RewriteSemanticError("改写改变了选中候选顺序")


def _validate_candidate_order(gloss, text, allowed_insertions, allowed_reorders=()):
    """Require selected candidate tokens to appear in their original order."""
    if _matches_controlled_reorder(gloss, text, allowed_reorders):
        return
    compact = re.sub(r"\s+", "", text)
    cursor = 0
    for token in gloss:
        options = (token,) + tuple(_SAFE_ALIASES.get(token, ()))
        matches = [
            (compact.find(option, cursor), -len(option), option)
            for option in options
            if compact.find(option, cursor) >= 0
        ]
        if not matches:
            raise RewriteSemanticError("改写改变了选中候选顺序")
        index, _negative_length, matched = min(matches)
        _validate_controlled_gap(compact[cursor:index], allowed_insertions)
        cursor = index + len(matched)
    _validate_controlled_gap(compact[cursor:], allowed_insertions)


def _matches_controlled_reorder(gloss, text, allowed_reorders):
    """Accept only a registered phrase transformation for this candidate."""
    compact = re.sub(r"\s+", "", text)
    source_gloss = "".join(gloss)
    for rule in allowed_reorders:
        width = len(rule.source)
        for start in range(len(gloss) - width + 1):
            if tuple(gloss[start:start + width]) != rule.source:
                continue
            char_start = sum(len(item) for item in gloss[:start])
            char_end = char_start + sum(len(item) for item in rule.source)
            expected = (
                source_gloss[:char_start]
                + "".join(rule.target)
                + source_gloss[char_end:]
            )
            if compact == expected:
                return rule.name
    return None


def validate_rewrite_response(payload, candidates, recognized_text):
    """Validate ``{a,h,u,t}`` and return a normalized decision.

    ``h`` may be ``null`` only for a no-evidence ``hold``.  A non-hold decision
    must select an existing candidate and must have no unresolved indices.
    """
    if not isinstance(payload, Mapping) or set(payload) != {"a", "h", "u", "t"}:
        raise RewriteContractError("rewrite response fields must be exactly a, h, u, t")
    action = payload["a"]
    if action not in {"keep", "rewrite", "hold"}:
        raise RewriteContractError("a must be keep, rewrite, or hold")
    rows = _candidate_rows(candidates)
    by_id = {row["id"]: row for row in rows}
    selected_id = payload["h"]
    if selected_id is not None and (not _is_integer(selected_id) or int(selected_id) not in by_id):
        raise RewriteContractError("h must select an existing candidate integer ID")
    if not isinstance(payload["u"], list) or len(payload["u"]) > MAX_GLOSSES_PER_CANDIDATE:
        raise RewriteContractError("u must be a bounded list")
    unresolved = []
    for item in payload["u"]:
        if not _is_integer(item) or item < 0 or int(item) in unresolved:
            raise RewriteContractError("u must contain unique non-negative integer indices")
        unresolved.append(int(item))

    if action == "hold":
        if payload["t"] != "":
            raise RewriteContractError("hold requires an empty t")
        if selected_id is None and unresolved:
            raise RewriteContractError("u requires a selected candidate")
        if selected_id is not None and any(index >= len(by_id[int(selected_id)]["gloss"]) for index in unresolved):
            raise RewriteContractError("u contains an out-of-range gloss index")
        return {
            "action": "hold",
            "candidate_id": None if selected_id is None else int(selected_id),
            "unresolved_indices": unresolved,
            "text": "",
            "semantic_proof": False,
            "semantic_proof_scope": SEMANTIC_PROOF_SCOPE,
        }

    if selected_id is None:
        raise RewriteContractError("non-hold decisions require h")
    if unresolved:
        raise RewriteContractError("non-hold decisions cannot contain unresolved indices")
    text = _text(payload["t"])
    selected = by_id[int(selected_id)]
    if not selected["gloss"]:
        raise RewriteContractError("non-hold decisions require a non-empty candidate")
    insertion_plan = resolve_controlled_insertions(rows, recognized_text)
    _validate_protected_content(
        selected["gloss"], text, insertion_plan.allowed_insertions,
    )
    _validate_candidate_order(
        selected["gloss"], text, insertion_plan.allowed_insertions,
        insertion_plan.allowed_reorders,
    )
    return {
        "action": action,
        "candidate_id": int(selected_id),
        "unresolved_indices": [],
        "text": text,
        "semantic_proof": True,
        "semantic_proof_scope": SEMANTIC_PROOF_SCOPE,
        "candidate_order_verified": True,
        "controlled_insertion_rules": insertion_plan.rule_names,
        "controlled_insertions": insertion_plan.allowed_insertions,
        "controlled_reorder_rules": tuple(
            rule.name for rule in insertion_plan.allowed_reorders
            if _matches_controlled_reorder(selected["gloss"], text, (rule,))
        ),
    }


__all__ = [
    "RewriteContractError",
    "RewriteSemanticError",
    "SEMANTIC_PROOF_SCOPE",
    "validate_rewrite_response",
]
