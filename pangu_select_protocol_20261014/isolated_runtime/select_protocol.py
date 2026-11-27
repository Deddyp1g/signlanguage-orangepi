"""Finite-state candidate selection protocol for local Pangu."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
import json


MAX_CANDIDATE_ID = 15
MAX_GLOSSES_PER_CANDIDATE = 256
MAX_TEXT_LENGTH = 256
_SELECT_RE = re.compile(r"^(?P<action>[KH])(?P<id>0|[1-9][0-9]?)$")


class SelectProtocolError(ValueError):
    """The model response is not a legal candidate selection."""


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise SelectProtocolError("选择协议 JSON 不允许重复字段")
        value[key] = item
    return value


def _reject_constant(value):
    raise SelectProtocolError("选择协议 JSON 不允许非有限数值")


def _strict_json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (TypeError, ValueError) as exc:
        raise SelectProtocolError("选择协议必须是严格 JSON") from exc


def _validated_inputs(candidates, uncertain_indices):
    if isinstance(candidates, (str, bytes, Mapping)):
        raise SelectProtocolError("候选必须是非空列表")
    try:
        rows = list(candidates)
        unresolved = list(uncertain_indices)
    except TypeError as exc:
        raise SelectProtocolError("候选和不确定索引必须可迭代") from exc
    if not rows or len(rows) > MAX_CANDIDATE_ID + 1:
        raise SelectProtocolError("候选数量必须在 1 到 16 之间")
    seen = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise SelectProtocolError("候选必须是对象")
        index = row.get("id")
        if (isinstance(index, bool) or not isinstance(index, int)
                or not 0 <= index <= MAX_CANDIDATE_ID or index in seen):
            raise SelectProtocolError("候选编号必须唯一且为 0 到 15 的整数")
        seen.add(index)
        gloss = row.get("gloss")
        if not isinstance(gloss, list) or not 1 <= len(gloss) <= MAX_GLOSSES_PER_CANDIDATE:
            raise SelectProtocolError("候选 gloss 必须是有界非空列表")
        if any(not isinstance(item, str) or not item.strip()
               or any(ord(char) < 32 for char in item) for item in gloss):
            raise SelectProtocolError("候选 gloss 含非法文本")
        if sum(len(item) for item in gloss) > MAX_TEXT_LENGTH:
            raise SelectProtocolError("候选拼接文本超出长度限制")
    if isinstance(uncertain_indices, (str, bytes, Mapping)):
        raise SelectProtocolError("不确定索引必须是列表")
    if (len(unresolved) > MAX_GLOSSES_PER_CANDIDATE
            or any(isinstance(index, bool) or not isinstance(index, int)
                   or index < 0 or index >= len(rows[0]["gloss"])
                   for index in unresolved)
            or len(set(unresolved)) != len(unresolved)):
        raise SelectProtocolError("不确定索引必须唯一且在候选 gloss 范围内")
    return rows, unresolved


def select_inputs_from_messages(messages: Iterable[Mapping[str, object]]):
    """Validate the last user payload, never borrow from earlier turns."""
    for message in reversed(list(messages)):
        if not isinstance(message, Mapping):
            raise SelectProtocolError("消息必须是对象")
        if message.get("role") != "user":
            continue
        payload = _strict_json(message.get("content"))
        if not isinstance(payload, Mapping) or not isinstance(payload.get("candidates"), list):
            raise SelectProtocolError("选择协议缺少候选列表")
        if "recognized_text" in payload and (
            not isinstance(payload["recognized_text"], str) or not payload["recognized_text"].strip()
        ):
            raise SelectProtocolError("原始字幕为空，不允许从候选补充文本")
        uncertain = payload.get("uncertain_gloss_indices", [])
        if not isinstance(uncertain, list):
            raise SelectProtocolError("不确定索引必须是列表")
        return _validated_inputs(payload["candidates"], uncertain)
    raise SelectProtocolError("选择协议缺少 user 候选 JSON")


def parse_select_decision(raw: str) -> dict[str, int | str]:
    if not isinstance(raw, str):
        raise SelectProtocolError("选择协议输出必须是字符串")
    match = _SELECT_RE.fullmatch(raw.strip())
    if match is None:
        raise SelectProtocolError("选择协议必须匹配 K<id> 或 H<id>")
    candidate_id = int(match.group("id"))
    if candidate_id > MAX_CANDIDATE_ID:
        raise SelectProtocolError("候选编号必须在 0 到 15 之间")
    return {
        "action": "keep" if match.group("action") == "K" else "hold",
        "candidate_id": candidate_id,
    }


def normalize_select_decision(
    raw: str,
    candidates: Iterable[Mapping[str, object]],
    uncertain_indices: Iterable[int],
) -> dict[str, object]:
    decision = parse_select_decision(raw)
    checked, unresolved = _validated_inputs(candidates, uncertain_indices)
    rows = {row["id"]: row for row in checked}
    candidate_id = int(decision["candidate_id"])
    if candidate_id not in rows:
        raise SelectProtocolError("选择了不存在的候选")
    if any(index >= len(rows[candidate_id]["gloss"]) for index in unresolved):
        raise SelectProtocolError("不确定索引超出选中候选 gloss 范围")
    if decision["action"] == "hold" or unresolved:
        return {"a": "hold", "h": candidate_id, "u": unresolved, "t": ""}
    gloss = rows[candidate_id].get("gloss")
    return {"a": "keep", "h": candidate_id, "u": [], "t": "".join(gloss)}


def normalize_select_messages(raw: str, messages: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Normalize a selection using only the request-local user payload."""
    candidates, uncertain = select_inputs_from_messages(messages)
    return normalize_select_decision(raw, candidates, uncertain)


def validate_select_response(text, candidates, uncertain_indices):
    """Accept only the canonical JSON rebuilt from these local candidates."""
    payload = _strict_json(text)
    if not isinstance(payload, Mapping) or set(payload) != {"a", "h", "u", "t"}:
        raise SelectProtocolError("选择协议字段必须严格为 a,h,u,t")
    action, index = payload["a"], payload["h"]
    if not isinstance(action, str) or action not in {"keep", "hold"}:
        raise SelectProtocolError("选择协议仅支持 keep/hold")
    if isinstance(index, bool) or not isinstance(index, int):
        raise SelectProtocolError("选择协议 h 必须是候选整数编号")
    if (not isinstance(payload["u"], list)
            or any(isinstance(item, bool) or not isinstance(item, int) for item in payload["u"])
            or not isinstance(payload["t"], str)):
        raise SelectProtocolError("选择协议 u/t 类型无效")
    canonical = normalize_select_decision(
        ("K" if action == "keep" else "H") + str(index), candidates, uncertain_indices,
    )
    if payload != canonical:
        raise SelectProtocolError("选择协议 JSON 与请求候选或不确定索引不一致")
    return canonical


__all__ = [
    "MAX_CANDIDATE_ID",
    "SelectProtocolError",
    "normalize_select_decision",
    "normalize_select_messages",
    "parse_select_decision",
    "select_inputs_from_messages",
    "validate_select_response",
]
