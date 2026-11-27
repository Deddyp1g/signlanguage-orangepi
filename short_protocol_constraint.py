"""Token-level NPU generation constraint for the compact K/R/H protocol.

The processor only prepares small token-id sets and masks logits before each
generation step.  The model forward remains in the configured Ascend runtime;
there is no CPU model fallback or text-generation implementation here.
"""

from __future__ import annotations

import re
from typing import Any, Iterable


CONTROLLED_FUNCTION_WORDS = (
    "一下", "一下子", "吗", "呢", "吧", "啊", "呀", "哦",
    "了", "着", "过",
)
QUESTION_FUNCTION_SUFFIXES = ("一下吗", "吗", "呢", "吧")
DECLARATIVE_FUNCTION_SUFFIXES = ("一下", "了", "着", "过")


class ShortProtocolLogitsProcessor:
    """Allow only a legal ``K/R/H`` prefix and bounded candidate text."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        prompt_length: int,
        max_text_tokens: int = 12,
        min_text_tokens: int = 1,
        allowed_text_ids: Iterable[int] | None = None,
        candidate_ids: Iterable[int] | None = None,
        candidate_text_sequences: dict[int, Iterable[int] | Iterable[Iterable[int]]] | None = None,
        required_terminal_mark: str | None = None,
        allow_reorder: bool = False,
        allowed_insertion_sequences: Iterable[Iterable[int]] | None = None,
        max_function_insertions: int = 1,
        max_reorder_inversions: int = 2,
    ) -> None:
        if prompt_length < 0 or max_text_tokens < 1 or not 1 <= min_text_tokens <= max_text_tokens:
            raise ValueError("prompt_length, min_text_tokens and max_text_tokens are invalid")
        if max_function_insertions < 0 or max_reorder_inversions < 0:
            raise ValueError("short protocol bounds must be non-negative")
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.max_text_tokens = int(max_text_tokens)
        self.min_text_tokens = int(min_text_tokens)
        self.required_terminal_mark = (
            required_terminal_mark
            if isinstance(required_terminal_mark, str) and required_terminal_mark in "。！？!?"
            else None
        )
        self.allow_reorder = bool(allow_reorder)
        self.max_function_insertions = int(max_function_insertions)
        self.max_reorder_inversions = int(max_reorder_inversions)
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.special_ids = {int(item) for item in getattr(tokenizer, "all_special_ids", [])}
        self.special_ids.add(self.eos_token_id)
        if candidate_ids is None:
            candidate_ids = range(16)
        self.candidate_ids = tuple(sorted({int(item) for item in candidate_ids}))
        if not self.candidate_ids or any(item < 0 or item > 15 for item in self.candidate_ids):
            raise ValueError("short protocol candidate ids must be in the range 0..15")
        self.candidate_text_sequences = {}
        self.candidate_terminal_segments = {}
        self.candidate_terminal_marks = {}
        for candidate_id, sequence in (candidate_text_sequences or {}).items():
            candidate_id = int(candidate_id)
            if candidate_id not in self.candidate_ids:
                continue
            values = tuple(sequence)
            if not values:
                continue
            if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
                segments = (tuple(int(item) for item in values),)
            else:
                segments = tuple(
                    tuple(int(token_id) for token_id in segment)
                    for segment in values
                    if segment
                )
            if segments and all(segments):
                self.candidate_text_sequences[candidate_id] = segments
                self.candidate_terminal_segments[candidate_id] = {
                    index for index, segment in enumerate(segments)
                    if self._is_terminal_segment(segment)
                }
                self.candidate_terminal_marks[candidate_id] = self._candidate_terminal_mark(segments)

        insertion_sequences = []
        for sequence in allowed_insertion_sequences or ():
            values = tuple(int(token_id) for token_id in sequence)
            if (
                values
                and all(0 <= token_id < int(tokenizer.vocab_size) for token_id in values)
                and not any(token_id in self.special_ids for token_id in values)
            ):
                insertion_sequences.append(values)
        self.allowed_insertion_sequences = tuple(dict.fromkeys(insertion_sequences))

        self._paths: dict[tuple[int, ...], tuple[str, int]] = {}
        for action in ("K", "R"):
            for candidate_id in self.candidate_ids:
                if (
                    self.required_terminal_mark is not None
                    and self.candidate_terminal_marks.get(candidate_id) != self.required_terminal_mark
                ):
                    continue
                path = self._try_encode(f"{action}{candidate_id}:")
                if path:
                    self._paths[path] = ("keep" if action == "K" else "rewrite", candidate_id)
        for candidate_id in self.candidate_ids:
            path = self._try_encode(f"H{candidate_id}")
            if path:
                self._paths[path] = ("hold", candidate_id)
        if not self._paths:
            raise ValueError("tokenizer cannot encode any short protocol path")

        structural_ids = {token_id for path in self._paths for token_id in path}
        if allowed_text_ids is None:
            all_text_ids = set()
            for token_id in range(int(tokenizer.vocab_size)):
                if token_id in self.special_ids or token_id in structural_ids:
                    continue
                decode = getattr(tokenizer, "decode", None)
                if callable(decode) and not decode(
                    [token_id], skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ):
                    continue
                all_text_ids.add(token_id)
            self.text_ids = all_text_ids
        else:
            requested_text_ids = {int(token_id) for token_id in allowed_text_ids}
            vocab_size = int(tokenizer.vocab_size)
            decode = getattr(tokenizer, "decode", None)
            self.text_ids = set()
            for token_id in requested_text_ids:
                if not 0 <= token_id < vocab_size:
                    continue
                if token_id in self.special_ids or token_id in structural_ids:
                    continue
                if callable(decode) and not decode(
                    [token_id], skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ):
                    continue
                self.text_ids.add(token_id)
        if not self.text_ids:
            raise ValueError("short protocol has no allowed text token")

        self._prefix_children: dict[tuple[int, ...], set[int]] = {}
        for path in self._paths:
            for index in range(len(path)):
                prefix = path[:index]
                self._prefix_children.setdefault(prefix, set()).add(path[index])

    def _try_encode(self, text: str) -> tuple[int, ...] | None:
        """Encode a protocol literal, tolerating bounded fixture vocabularies.

        Production tokenizers encode every literal in the 0..15 protocol range.
        Small test or pruned tokenizers may expose only the candidates that are
        actually present in the request; unsupported literals are simply not
        legal paths for that tokenizer.
        """
        try:
            encoded = tuple(int(item) for item in self.tokenizer.encode(
                text, add_special_tokens=False
            ))
        except (AssertionError, IndexError, KeyError, LookupError, ValueError):
            return None
        return encoded or None

    def _decode_segment(self, segment: tuple[int, ...]) -> str:
        decode = getattr(self.tokenizer, "decode", None)
        if not callable(decode):
            return ""
        try:
            return decode(
                list(segment), skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ).strip()
        except (TypeError, ValueError, IndexError, KeyError):
            return ""

    def _is_terminal_segment(self, segment: tuple[int, ...]) -> bool:
        text = self._decode_segment(segment)
        return bool(text) and re.fullmatch(r"[\s，。！？!?；：:,.、;]+", text) is not None

    def _candidate_terminal_mark(self, segments: tuple[tuple[int, ...], ...]) -> str:
        text = "".join(self._decode_segment(segment) for segment in segments).strip()
        return text[-1] if text and text[-1] in "。！？!?" else ""

    def _matching_path(self, generated: list[int]) -> tuple[tuple[int, ...], tuple[str, int]] | None:
        for path, metadata in self._paths.items():
            if len(generated) >= len(path) and tuple(generated[:len(path)]) == path:
                return path, metadata
        return None

    @staticmethod
    def _inversion_count(order: tuple[int, ...]) -> int:
        return sum(
            1
            for left, left_index in enumerate(order)
            for right_index in order[left + 1:]
            if left_index > right_index
        )

    @classmethod
    def _reorder_states(
        cls,
        remainder: list[int],
        segments: tuple[tuple[int, ...], ...],
        terminal_segments: set[int],
        optional_segments: tuple[tuple[int, ...], ...] = (),
        max_function_insertions: int = 1,
        max_reorder_inversions: int = 2,
    ) -> set[tuple[int, int, int, tuple[int, ...]]]:
        """Return all segment-consumption states matching the generated tokens."""
        all_segments = segments + optional_segments
        required_count = len(segments)
        optional_offset = required_count
        required_mask = (1 << required_count) - 1
        nonterminal_mask = required_mask
        for index in terminal_segments:
            nonterminal_mask &= ~(1 << index)
        states: set[tuple[int, int, int, tuple[int, ...]]] = {(0, -1, 0, ())}
        for token_id in remainder:
            next_states: set[tuple[int, int, int, tuple[int, ...]]] = set()
            for used_mask, active, offset, order in states:
                if active >= 0:
                    segment = all_segments[active]
                    if offset < len(segment) and token_id == segment[offset]:
                        if offset + 1 == len(segment):
                            next_states.add((used_mask | (1 << active), -1, 0, order))
                        else:
                            next_states.add((used_mask, active, offset + 1, order))
                    continue
                for index, segment in enumerate(all_segments):
                    if used_mask & (1 << index) or token_id != segment[0]:
                        continue
                    is_optional = index >= optional_offset
                    if is_optional and bin(used_mask & ~required_mask).count("1") >= max_function_insertions:
                        continue
                    if is_optional and used_mask & nonterminal_mask != nonterminal_mask:
                        continue
                    if index in terminal_segments and used_mask & nonterminal_mask != nonterminal_mask:
                        continue
                    if index in terminal_segments and used_mask & (1 << index):
                        continue
                    if is_optional and used_mask & sum(1 << item for item in terminal_segments):
                        continue
                    next_order = order
                    if not is_optional:
                        next_order = order + (index,)
                        if cls._inversion_count(next_order) > max_reorder_inversions:
                            continue
                    if len(segment) == 1:
                        next_states.add((used_mask | (1 << index), -1, 0, next_order))
                    else:
                        next_states.add((used_mask, index, 1, next_order))
            states = next_states
            if not states:
                break
        return states

    def _allowed_reordered_tokens(
        self, remainder: list[int], segments: tuple[tuple[int, ...], ...],
        terminal_segments: set[int],
    ) -> set[int]:
        states = self._reorder_states(
            remainder,
            segments,
            terminal_segments,
            self.allowed_insertion_sequences,
            self.max_function_insertions,
            self.max_reorder_inversions if self.allow_reorder else 0,
        )
        if not states:
            return set()
        required_mask = (1 << len(segments)) - 1
        nonterminal_mask = required_mask
        for index in terminal_segments:
            nonterminal_mask &= ~(1 << index)
        allowed: set[int] = set()
        all_segments = segments + self.allowed_insertion_sequences
        for used_mask, active, offset, _order in states:
            if active >= 0:
                allowed.add(all_segments[active][offset])
            elif used_mask & required_mask == required_mask:
                allowed.add(self.eos_token_id)
                if not terminal_segments:
                    if bin(used_mask & ~required_mask).count("1") >= self.max_function_insertions:
                        continue
                    for index, segment in enumerate(all_segments[len(segments):], start=len(segments)):
                        if not used_mask & (1 << index):
                            allowed.add(segment[0])
            else:
                for index, segment in enumerate(all_segments):
                    if used_mask & (1 << index):
                        continue
                    if index >= len(segments) and bin(used_mask & ~required_mask).count("1") >= self.max_function_insertions:
                        continue
                    if index >= len(segments) and used_mask & nonterminal_mask != nonterminal_mask:
                        continue
                    if index in terminal_segments and used_mask & nonterminal_mask != nonterminal_mask:
                        continue
                    if index >= len(segments) and used_mask & sum(1 << item for item in terminal_segments):
                        continue
                    allowed.add(segment[0])
        return allowed

    def allowed_token_ids(self, full_ids: Iterable[int]) -> set[int]:
        generated = [int(item) for item in list(full_ids)[self.prompt_length:]]
        matching = self._matching_path(generated)
        if matching is not None:
            path, (kind, candidate_id) = matching
            remainder = generated[len(path):]
            if kind == "hold":
                return {self.eos_token_id} if not remainder else set()
            segments = self.candidate_text_sequences.get(candidate_id)
            if (
                segments is not None
                and kind == "rewrite"
                and (self.allow_reorder or self.allowed_insertion_sequences)
            ):
                return self._allowed_reordered_tokens(
                    remainder, segments,
                    self.candidate_terminal_segments.get(candidate_id, set()),
                )
            if segments is not None:
                sequence = tuple(token_id for segment in segments for token_id in segment)
                if len(remainder) > len(sequence) or tuple(remainder) != sequence[:len(remainder)]:
                    return set()
                if len(remainder) == len(sequence):
                    return {self.eos_token_id}
                return {sequence[len(remainder)]}
            if any(token_id not in self.text_ids for token_id in remainder):
                return set()
            if len(remainder) == 0:
                return set(self.text_ids)
            if len(remainder) < self.min_text_tokens:
                return set(self.text_ids)
            if len(remainder) >= self.max_text_tokens:
                return {self.eos_token_id}
            return set(self.text_ids) | {self.eos_token_id}

        children = self._prefix_children.get(tuple(generated))
        return set(children or ())

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if input_ids.shape[0] != 1:
            raise ValueError("ShortProtocolLogitsProcessor supports batch size 1")
        allowed = self.allowed_token_ids(input_ids[0].tolist())
        if not allowed:
            return scores.fill_(scores.new_full((), -float("inf")))
        import torch

        token_ids = torch.tensor(sorted(allowed), device=scores.device, dtype=torch.long)
        values = scores[..., token_ids].clone()
        scores.fill_(torch.finfo(scores.dtype).min)
        scores[..., token_ids] = values
        return scores


__all__ = [
    "CONTROLLED_FUNCTION_WORDS",
    "DECLARATIVE_FUNCTION_SUFFIXES",
    "QUESTION_FUNCTION_SUFFIXES",
    "ShortProtocolLogitsProcessor",
]
