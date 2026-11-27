"""Filter decode IDs through the provider's unchanged evidence contract.

This is a conservative selection optimization, not learned semantic rewriting.
It never expands the provider's insertion or reordering rules.
"""
import json

from signserver.rewrite_contract import RewriteContractError, validate_rewrite_response


def safe_candidate_ids(messages, candidates):
    payload = next(json.loads(m["content"]) for m in reversed(messages) if m.get("role") == "user")
    original = payload.get("recognized_text")
    top = candidates[0]
    if not isinstance(original, str) or original != "".join(top["gloss"]):
        raise ValueError("首候选与原始字幕不一致")
    # Validate the complete CTC schema before handling semantic rejections.
    validate_rewrite_response({"a": "keep", "h": top["id"], "u": [], "t": original}, candidates, original)
    allowed = set()
    for row in candidates:
        text = "".join(row["gloss"])
        try:
            validate_rewrite_response({"a": "keep", "h": row["id"], "u": [], "t": text}, candidates, original)
            validate_rewrite_response({"a": "keep", "h": top["id"], "u": [], "t": text}, [top], original)
        except RewriteContractError:
            continue
        allowed.add(row["id"])
    if not allowed:
        raise ValueError("没有保留原始证据的候选")
    return allowed
