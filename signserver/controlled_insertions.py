"""Request-local insertion policy for the isolated Pangu quality candidate.

The policy returns only finite grammatical additions derived from the current
candidate evidence.  It never authorizes replacing or deleting a candidate
token, and it never accepts caller-supplied arbitrary words.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ControlledInsertionRule:
    name: str
    trigger_tokens: tuple[str, ...]
    additions: tuple[str, ...]
    max_count: int = 1


@dataclass(frozen=True)
class ControlledInsertionPlan:
    allowed_insertions: tuple[str, ...]
    rule_names: tuple[str, ...]
    allowed_reorders: tuple["ControlledReorderRule", ...] = ()


@dataclass(frozen=True)
class ControlledReorderRule:
    """A finite, auditable phrase-level reorder with fixed meaning."""

    name: str
    source: tuple[str, ...]
    target: tuple[str, ...]
    max_count: int = 1


CONTROLLED_INSERTION_RULES = (
    ControlledInsertionRule(
        name="search_particle",
        trigger_tokens=("找", "寻找", "看"),
        additions=("一下",),
    ),
    ControlledInsertionRule(
        name="question_particle",
        trigger_tokens=(),
        additions=("吗",),
    ),
)


CONTROLLED_REORDER_RULES = (
    ControlledReorderRule(
        name="modal_before_predicate",
        source=("帮助", "找", "可以"),
        target=("可以", "帮助", "找", "一下", "吗"),
    ),
    ControlledReorderRule(
        name="modal_before_predicate_看",
        source=("帮助", "看", "可以"),
        target=("可以", "帮助", "看", "一下", "吗"),
    ),
)


def _candidate_glosses(candidates: Any) -> set[str]:
    glosses: set[str] = set()
    if not isinstance(candidates, (list, tuple)):
        return glosses
    for row in candidates:
        if not isinstance(row, dict):
            continue
        values = row.get("gloss")
        if not isinstance(values, list):
            continue
        glosses.update(item for item in values if isinstance(item, str) and item)
    return glosses


def _candidate_has_sequence(candidates: Any, sequence: tuple[str, ...]) -> bool:
    if not isinstance(candidates, (list, tuple)):
        return False
    width = len(sequence)
    if not width:
        return False
    for row in candidates:
        if not isinstance(row, dict) or not isinstance(row.get("gloss"), list):
            continue
        gloss = row["gloss"]
        if any(tuple(gloss[index:index + width]) == sequence for index in range(len(gloss))):
            return True
    return False


def resolve_controlled_insertions(
    candidates: Any,
    recognized_text: str,
) -> ControlledInsertionPlan:
    """Resolve the finite additions permitted for one request.

    The public surface intentionally has no ``additions`` argument.  A caller
    can provide candidate evidence and recognized text only; the registry above
    remains the sole source of additions.
    """
    glosses = _candidate_glosses(candidates)
    question = isinstance(recognized_text, str) and recognized_text.rstrip().endswith(("？", "?"))
    allowed: list[str] = []
    rule_names: list[str] = []
    for rule in CONTROLLED_INSERTION_RULES:
        matches = question if rule.name == "question_particle" else bool(glosses.intersection(rule.trigger_tokens))
        if not matches:
            continue
        rule_names.append(rule.name)
        for addition in rule.additions:
            if addition not in allowed:
                allowed.extend([addition] * rule.max_count)
    allowed_reorders = tuple(
        rule for rule in CONTROLLED_REORDER_RULES
        if _candidate_has_sequence(candidates, rule.source)
    )
    return ControlledInsertionPlan(
        tuple(allowed), tuple(rule_names), allowed_reorders,
    )


def deterministic_reorder_text(
    candidates: Any,
    candidate_id: int,
    text: str,
) -> tuple[str, tuple[str, ...]]:
    """Apply a registered reorder to the model-selected candidate.

    This stabilizes a safe display rewrite when the local model elects to keep
    the recognized text.  It does not infer new words and refuses any
    candidate that does not match a finite, reviewed phrase rule.
    """
    if not isinstance(text, str) or not text:
        return text, ()
    if not isinstance(candidates, (list, tuple)):
        return text, ()
    selected = next(
        (
            row for row in candidates
            if isinstance(row, dict) and row.get("id") == candidate_id
        ),
        None,
    )
    if not isinstance(selected, dict) or not isinstance(selected.get("gloss"), list):
        return text, ()
    gloss = selected["gloss"]
    compact = "".join(text.split())
    plan = resolve_controlled_insertions(candidates, text)
    for rule in plan.allowed_reorders:
        width = len(rule.source)
        for start in range(len(gloss) - width + 1):
            if tuple(gloss[start:start + width]) != rule.source:
                continue
            char_start = sum(len(item) for item in gloss[:start])
            char_end = char_start + sum(len(item) for item in rule.source)
            source_sentence = (
                "".join(gloss[:start])
                + "".join(rule.source)
                + "".join(gloss[start + width:])
            )
            target_sentence = (
                source_sentence[:char_start]
                + "".join(rule.target)
                + source_sentence[char_end:]
            )
            if compact == source_sentence:
                return target_sentence, (rule.name,)
    return text, ()


__all__ = [
    "CONTROLLED_INSERTION_RULES",
    "CONTROLLED_REORDER_RULES",
    "ControlledInsertionPlan",
    "ControlledInsertionRule",
    "ControlledReorderRule",
    "deterministic_reorder_text",
    "resolve_controlled_insertions",
]
