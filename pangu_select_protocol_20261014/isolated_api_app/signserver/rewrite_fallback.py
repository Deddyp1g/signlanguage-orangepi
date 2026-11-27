"""Fail-closed rewrite fallback policy."""

from __future__ import annotations

from typing import Any


def uncertainty_indices(output: dict[str, Any]) -> list[int]:
    """Preserve explicit uncertainty and add the existing token < .5 rule."""
    indices = list(output.get("uncertain_gloss_indices") or [])
    for index, token in enumerate(output.get("tokens", [])):
        confidence = token.get("confidence") if isinstance(token, dict) else None
        if (isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                and confidence < .5 and index not in indices):
            indices.append(index)
    return indices


def safety_hold_reason(output: dict[str, Any]) -> tuple[str, str] | None:
    """Gate unsafe recognition before LLM, preview or speech calls."""
    original = output.get("recognized_text", output.get("generated_sentence", ""))
    if not isinstance(original, str) or not original.strip():
        return "hold_no_evidence", "原始字幕为空，跳过改写和语音合成"
    if uncertainty_indices(output):
        return "uncertain", "存在不确定识别证据，保留原字幕并跳过语音合成"
    if "candidate_status" in output:
        candidates = output.get("candidates")
        if (output["candidate_status"] != "ok" or not isinstance(candidates, list)
                or not candidates or not isinstance(candidates[0], dict)
                or not candidates[0].get("gloss")):
            return "hold_no_evidence", "没有有效首候选，跳过改写和语音合成"
    return None


def fallback_original(output: dict[str, Any], status: str, error: str) -> dict[str, Any]:
    """Keep a usable original subtitle after a rejected rewrite.

    Only certain, non-empty original text may be spoken. Unsafe recognition
    stays visible as a hold, even when a provider failure triggers fallback.
    """
    original = output.get("recognized_text", "")
    reason = safety_hold_reason(output)
    if reason is not None:
        hold_status, hold_error = reason
        output.update(
            generated_sentence=original if isinstance(original, str) else "",
            rewrite_action="hold",
            rewrite_status=hold_status,
            rewrite_verified=False,
            fallback_safe=False,
            rewrite_error=error,
            audio_url=None,
            audio_filename=None,
            audio_error=hold_error,
        )
        return output
    output.update(
        generated_sentence=original,
        rewrite_action="fallback_original",
        rewrite_status=status,
        rewrite_verified=False,
        fallback_safe=True,
        rewrite_error=error,
        audio_url=None,
        audio_filename=None,
        audio_error=None,
    )
    return output


__all__ = ["fallback_original", "safety_hold_reason", "uncertainty_indices"]
