"""Fail-closed rewrite fallback policy."""

from __future__ import annotations

from typing import Any


def ensure_fallback_candidate(output: dict[str, Any]) -> dict[str, Any]:
    """Build a rewrite candidate from non-empty greedy text when CTC beams fail."""
    candidates = output.get("candidates")
    if (output.get("candidate_status") == "ok" and isinstance(candidates, list)
            and candidates and isinstance(candidates[0], dict)
            and isinstance(candidates[0].get("gloss"), list)
            and candidates[0]["gloss"]):
        return output

    recognized = output.get("recognized_text", output.get("generated_sentence", ""))
    if not isinstance(recognized, str) or not recognized.strip() or len(recognized.strip()) > 256:
        return output

    token_gloss = [
        token["text"].strip()
        for token in output.get("tokens", [])
        if isinstance(token, dict) and isinstance(token.get("text"), str) and token["text"].strip()
    ]
    normalize = lambda value: "".join(value.split())
    if token_gloss and normalize("".join(token_gloss)) == normalize(recognized):
        gloss = token_gloss
    else:
        spaced_gloss = recognized.split()
        gloss = spaced_gloss if spaced_gloss else [recognized.strip()]
    output.setdefault("candidate_status", "candidate_unavailable")
    output["candidate_config"] = {"source": "greedy_recognition"}
    output["candidate_fallback"] = True
    output["candidates"] = [{
        "id": 0,
        "gloss": gloss,
        "score": 0.0,
        "score_kind": "greedy_fallback",
        "token_ids": list(range(len(gloss))),
    }]
    return output


def safety_hold_reason(output: dict[str, Any]) -> tuple[str, str] | None:
    """Only an empty source blocks rewriting; confidence never blocks a usable input."""
    original = output.get("recognized_text", output.get("generated_sentence", ""))
    if not isinstance(original, str) or not original.strip():
        return "hold_no_evidence", "原始字幕为空，跳过改写和语音合成"
    return None


def fallback_original(output: dict[str, Any], status: str, error: str) -> dict[str, Any]:
    """Keep a usable original subtitle after a rejected rewrite.

    Confidence and candidate status never suppress a non-empty source. A
    provider failure may preserve the source visibly, but is not a rewrite
    success and must not ask the user to repeat the input.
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


__all__ = ["ensure_fallback_candidate", "fallback_original", "safety_hold_reason"]
