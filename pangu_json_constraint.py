"""Small token-level JSON grammar for the Pangu rewrite contract.

The grammar is deliberately narrow: it constrains only the fixed JSON
structure and leaves the Chinese ``t`` value open.  It is a logits processor,
so model forward execution remains on the NPU; CPU work here is token-table
lookup and score masking only.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
from transformers.generation.logits_process import LogitsProcessor


class JsonPrefixConstraint(LogitsProcessor):
    """Mask next-token logits until the rewrite JSON is structurally valid."""

    _vocab_cache: dict[int, tuple[set[int], set[int]]] = {}

    def __init__(
        self, tokenizer: Any, *, prompt_length: int, max_text_tokens: int = 64,
        allowed_text_ids: Iterable[int] | None = None,
    ) -> None:
        if prompt_length < 0 or max_text_tokens < 1:
            raise ValueError("prompt_length and max_text_tokens must be positive")
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.max_text_tokens = max_text_tokens
        self.eos_token_id = int(tokenizer.eos_token_id)
        self._token_text: dict[int, str] = {}
        self._special_ids = {int(item) for item in getattr(tokenizer, "all_special_ids", [])}
        self._prefix = self._encode('{"a":')
        self._actions = tuple(self._encode(f'"{action}",') for action in ("keep", "rewrite", "hold"))
        self._h_key = self._encode('"h":')
        self._h_digits = tuple(self._encode(f"{value},") for value in range(10))
        self._text_prefix = self._encode('"u":[],"t":"')
        self._suffix = self._encode('"}')
        self._path_actions = tuple(
            (
                self._prefix + action_tokens + self._h_key + digit + self._text_prefix,
                action_name,
            )
            for action_name, action_tokens in zip(("keep", "rewrite", "hold"), self._actions)
            for digit in self._h_digits
        )
        self._structural_paths = tuple(path for path, _ in self._path_actions)
        self._path_action_by_path = dict(self._path_actions)
        self._structural_ids = {
            token_id for path in self._structural_paths for token_id in path
        } | set(self._suffix)
        vocab_size = int(getattr(tokenizer, "vocab_size", 0))
        if vocab_size <= 0:
            raise ValueError("tokenizer vocab_size must be positive")
        # Structural tokens are excluded from the free-text region.  This
        # keeps the hot path a tensor mask over a precomputed integer set;
        # decoding all 153k pieces on every generated token would erase the
        # latency benefit of bounded decoding.
        cache_key = id(tokenizer)
        cached = self._vocab_cache.get(cache_key)
        if cached is None:
            free_text_ids = set()
            for token_id in range(vocab_size):
                if (
                    token_id in self._special_ids
                    or token_id == self.eos_token_id
                    or token_id in self._structural_ids
                ):
                    continue
                text = self._decode_token(token_id)
                if (
                    text
                    and '"' not in text
                    and "\\" not in text
                    and all(ord(char) >= 32 for char in text)
                ):
                    free_text_ids.add(token_id)
            cached = (free_text_ids, dict(self._token_text))
            self._vocab_cache[cache_key] = cached
        self._free_text_ids = set(cached[0])
        self._token_text.update(cached[1])
        if allowed_text_ids is not None:
            self._free_text_ids.intersection_update(int(item) for item in allowed_text_ids)
        self._validate_fixture()

    def _encode(self, text: str) -> tuple[int, ...]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"tokenizer produced no tokens for {text!r}")
        return tuple(int(item) for item in ids)

    def _decode_token(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id not in self._token_text:
            self._token_text[token_id] = self.tokenizer.decode(
                [token_id], skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        return self._token_text[token_id]

    def _validate_fixture(self) -> None:
        # If a tokenizer uses a multi-token literal, this still works; an empty
        # or unencodable structural literal is a deployment error, not a model
        # generation error.
        if not self._suffix:
            raise ValueError("tokenizer cannot encode JSON suffix")

    @staticmethod
    def _starts_with(sequence: list[int], prefix: tuple[int, ...]) -> bool:
        return len(sequence) <= len(prefix) and sequence == list(prefix[: len(sequence)])

    def allowed_token_ids(self, full_ids: Iterable[int]) -> set[int]:
        """Return legal next ids for one complete input sequence."""
        generated = [int(item) for item in list(full_ids)[self.prompt_length :]]

        # Complete paths are in the text string.  Identify the path before
        # parsing arbitrary text so a malformed structural prefix fails closed.
        for path in self._structural_paths:
            if len(generated) >= len(path) and generated[: len(path)] == list(path):
                text_ids = generated[len(path) :]
                action = self._path_action_by_path[path]
                # A suffix can begin after arbitrary text.  Check the tail
                # before applying the text budget; otherwise a completed
                # one-token suffix is mistaken for another text token.
                for suffix_length in range(min(len(self._suffix), len(text_ids)), 0, -1):
                    if text_ids[-suffix_length:] == list(self._suffix[:suffix_length]):
                        if len(text_ids) - suffix_length < 1:
                            break
                        if suffix_length < len(self._suffix):
                            return {self._suffix[suffix_length]}
                        return {self.eos_token_id}
                if len(text_ids) >= self.max_text_tokens:
                    return {self._suffix[0]} if self._suffix else {self.eos_token_id}
                if text_ids and self._suffix_matches(text_ids):
                    if len(text_ids) < len(self._suffix):
                        return {self._suffix[len(text_ids)]}
                    return {self.eos_token_id}
                allowed = set(self._free_text_ids)
                if action == "hold" or text_ids:
                    allowed.update(self._suffix[:1])
                return allowed

        # Still constructing the fixed prefix: return all trie continuations.
        candidates: set[int] = set()
        for path in self._structural_paths:
            if self._starts_with(generated, path) and len(generated) < len(path):
                candidates.add(path[len(generated)])
        return candidates

    def _suffix_matches(self, text_ids: list[int]) -> bool:
        return len(text_ids) <= len(self._suffix) and text_ids == list(self._suffix[: len(text_ids)])

    def _next_suffix_ids(self, text_ids: list[int]) -> set[int]:
        if not self._suffix_matches(text_ids):
            return {self.eos_token_id}
        if len(text_ids) < len(self._suffix):
            return {self._suffix[len(text_ids)]}
        return {self.eos_token_id}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[0] != 1:
            raise ValueError("JsonPrefixConstraint currently supports batch size 1")
        allowed = self.allowed_token_ids(input_ids[0].tolist())
        if not allowed:
            return torch.full_like(scores, torch.finfo(scores.dtype).min)
        mask = torch.full_like(scores, torch.finfo(scores.dtype).min)
        ids = torch.tensor(sorted(allowed), device=scores.device, dtype=torch.long)
        mask[..., ids] = scores[..., ids]
        return mask
