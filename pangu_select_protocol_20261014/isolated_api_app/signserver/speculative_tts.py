"""Safe, request-local preview text for overlapping TTS with rewrite."""

from __future__ import annotations

from typing import Any

try:
    from .controlled_insertions import deterministic_reorder_text
    from .rewrite_fallback import safety_hold_reason
except ImportError:  # pragma: no cover - isolated source tree fallback
    from controlled_insertions import deterministic_reorder_text
    from rewrite_fallback import safety_hold_reason


def preview_rewrite(output: dict[str, Any]) -> dict[str, Any] | None:
    """Return a TTS preview only for a registered, certain reorder.

    The preview is an optimization hint.  The caller must compare its text
    with the verified OpenPangu result before publishing its audio.  It never
    inserts arbitrary text, selects a non-top candidate, or runs when the CTC
    evidence contains unresolved token indices.
    """
    if not isinstance(output, dict):
        return None
    if safety_hold_reason(output) is not None:
        return None
    if output.get("candidate_status") not in (None, "ok"):
        return None
    candidates = output.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    candidate = candidates[0]
    if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), int):
        return None
    source = output.get("generated_sentence", output.get("recognized_text", ""))
    if not isinstance(source, str) or not source:
        return None
    text, rules = deterministic_reorder_text(
        candidates,
        candidate["id"],
        source,
        (),
    )
    if not rules or text == source:
        return None
    return {
        "text": text,
        "rules": tuple(rules),
        "candidate_id": candidate["id"],
    }


__all__ = ["preview_rewrite"]
