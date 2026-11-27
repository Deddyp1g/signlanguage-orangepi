"""Fail-closed rewrite fallback policy."""

from __future__ import annotations

from typing import Any


def fallback_original(output: dict[str, Any], status: str, error: str) -> dict[str, Any]:
    """Keep a usable original subtitle after a rejected rewrite.

    This path is distinct from ``hold``: a non-empty recognized sentence is
    safe to speak verbatim, while an empty sentence must remain silent.
    """
    original = output.get("recognized_text", "")
    if not isinstance(original, str) or not original.strip():
        output.update(
            generated_sentence="",
            rewrite_action="hold",
            rewrite_status=status,
            rewrite_verified=False,
            fallback_safe=False,
            rewrite_error=error,
            audio_url=None,
            audio_filename=None,
            audio_error="没有可合成的文字",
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


__all__ = ["fallback_original"]
