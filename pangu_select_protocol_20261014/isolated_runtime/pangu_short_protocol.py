"""Strict compact protocol for low-latency Pangu rewrite decisions."""

from __future__ import annotations

import re


MAX_SHORT_TEXT_LENGTH = 256
_SHORT_RE = re.compile(r"^(?P<action>[KRH])(?P<id>0|[1-9][0-9]?)(?::(?P<text>.*))?$", re.DOTALL)


class ShortProtocolError(ValueError):
    """The model response is not a valid short_v1 decision."""


def parse_short_rewrite(raw: str, *, max_text_length: int = MAX_SHORT_TEXT_LENGTH) -> dict[str, object]:
    """Parse ``K0:text``, ``R0:text`` or ``H0`` into the canonical contract."""
    if not isinstance(raw, str):
        raise ShortProtocolError("短协议输出必须是字符串")
    if not isinstance(max_text_length, int) or isinstance(max_text_length, bool) or max_text_length < 1:
        raise ValueError("max_text_length 必须是正整数")
    value = raw.strip()
    match = _SHORT_RE.fullmatch(value)
    if match is None:
        raise ShortProtocolError("短协议必须匹配 K<id>:<text>、R<id>:<text> 或 H<id>")
    action_code = match.group("action")
    candidate_id = int(match.group("id"))
    if candidate_id > 15:
        raise ShortProtocolError("短协议候选编号必须在 0 到 15 之间")
    text = match.group("text")
    if action_code == "H":
        if text is not None:
            raise ShortProtocolError("H 决策不能带文本")
        return {"a": "hold", "h": candidate_id, "u": [], "t": ""}
    if text is None or not text.strip():
        raise ShortProtocolError("K/R 决策必须带非空文本")
    text = text.strip()
    if len(text) > max_text_length:
        raise ShortProtocolError("短协议文本过长")
    if any(ord(char) < 32 and char not in "\t\n" for char in text):
        raise ShortProtocolError("短协议文本包含控制字符")
    return {
        "a": "keep" if action_code == "K" else "rewrite",
        "h": candidate_id,
        "u": [],
        "t": text,
    }


__all__ = ["MAX_SHORT_TEXT_LENGTH", "ShortProtocolError", "parse_short_rewrite"]
