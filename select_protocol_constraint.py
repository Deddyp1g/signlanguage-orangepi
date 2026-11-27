"""NPU logits constraint for the finite K/H candidate protocol."""

from __future__ import annotations

from typing import Any, Iterable


class SelectProtocolLogitsProcessor:
    """Allow only ``K<id>``/``H<id>`` and then EOS."""

    def __init__(self, tokenizer: Any, *, prompt_length: int, candidate_ids: Iterable[int]):
        if prompt_length < 0:
            raise ValueError("prompt_length must be non-negative")
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.eos_token_id = int(tokenizer.eos_token_id)
        values = list(candidate_ids)
        if (not values or len(values) > 16
                or any(isinstance(item, bool) or not isinstance(item, int)
                       or item < 0 or item > 15 for item in values)
                or len(set(values)) != len(values)):
            raise ValueError("candidate ids must be unique integers in the range 0..15")
        self._paths: dict[tuple[int, ...], tuple[str, int]] = {}
        for action in ("K", "H"):
            for candidate_id in values:
                encoded = tuple(int(item) for item in tokenizer.encode(
                    f"{action}{candidate_id}", add_special_tokens=False
                ))
                if not encoded or self.eos_token_id in encoded or encoded in self._paths:
                    raise ValueError("tokenizer cannot encode a unique selection path")
                self._paths[encoded] = (action, candidate_id)
        if not self._paths:
            raise ValueError("tokenizer cannot encode any selection path")

    def allowed_token_ids(self, full_ids: Iterable[int]) -> set[int]:
        generated = tuple(int(item) for item in list(full_ids)[self.prompt_length:])
        allowed: set[int] = set()
        for path in self._paths:
            if generated == path:
                allowed.add(self.eos_token_id)
            elif len(generated) < len(path) and path[:len(generated)] == generated:
                allowed.add(path[len(generated)])
        if not allowed:
            raise ValueError("selection generation left all legal token paths")
        return allowed

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if input_ids.shape[0] != 1:
            raise ValueError("SelectProtocolLogitsProcessor supports batch size 1")
        allowed = self.allowed_token_ids(input_ids[0].tolist())
        import torch

        token_ids = torch.tensor(sorted(allowed), device=scores.device, dtype=torch.long)
        values = scores[..., token_ids].clone()
        scores.fill_(torch.finfo(scores.dtype).min)
        scores[..., token_ids] = values
        return scores


__all__ = ["SelectProtocolLogitsProcessor"]
