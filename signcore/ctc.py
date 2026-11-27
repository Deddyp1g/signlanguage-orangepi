"""Pure-Python CTC prefix beam search."""

from collections.abc import Mapping
import math
import numbers


_NEGATIVE_INFINITY = -math.inf
_SCORE_KIND = "ctc_log_score"
_MAX_POSITIVE_LOG_PROBABILITY = 1e-6

MAX_TIME_STEPS = 4096
MAX_VOCABULARY_SIZE = 16384
MAX_MATRIX_ELEMENTS = 4_000_000
MAX_BEAM_WIDTH = 1024
MAX_TOP_N = 1024
MAX_WORK_ITEMS = 5_000_000


def _is_integer(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_positive_integer(value, name):
    if not _is_integer(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _bounded_list(values, limit, name):
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError(f"{name} must be a sequence")
    try:
        known_length = len(values)
    except TypeError:
        known_length = None
    if known_length is not None and known_length > limit:
        raise ValueError(f"{name} exceeds the limit of {limit}")
    result = []
    for index, value in enumerate(values):
        if index >= limit:
            raise ValueError(f"{name} exceeds the limit of {limit}")
        result.append(value)
    return result


def _coerce_log_probs(log_probs):
    if isinstance(log_probs, (str, bytes)) or log_probs is None:
        raise ValueError("log_probs must be a two-dimensional numeric sequence")
    rows = _bounded_list(log_probs, MAX_TIME_STEPS, "log_probs time dimension")

    if not rows:
        return [], None

    structural_rows = []
    vocabulary_size = None
    for row_index, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or row is None:
            raise ValueError(f"log_probs row {row_index} is not a numeric sequence")
        values = _bounded_list(row, MAX_VOCABULARY_SIZE, f"log_probs row {row_index}")
        if vocabulary_size is None:
            vocabulary_size = len(values)
            if vocabulary_size == 0:
                raise ValueError("log_probs must contain at least one vocabulary class")
        elif len(values) != vocabulary_size:
            raise ValueError("log_probs must be rectangular")
        if (row_index + 1) * vocabulary_size > MAX_MATRIX_ELEMENTS:
            raise ValueError(
                f"log_probs matrix exceeds the limit of {MAX_MATRIX_ELEMENTS} elements"
            )
        structural_rows.append(values)
    return structural_rows, vocabulary_size


def _validate_effective_rows(rows, effective_length):
    converted_rows = []
    for row_index, row in enumerate(rows[:effective_length]):
        converted = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError("log_probs values must be real numbers")
            number = float(value)
            if math.isnan(number) or number == math.inf:
                raise ValueError("log_probs cannot contain NaN or positive infinity")
            if number > _MAX_POSITIVE_LOG_PROBABILITY:
                raise ValueError(
                    "log_probs values must not be significantly positive; pass log_softmax output"
                )
            converted.append(number)
        converted_rows.append(converted)
    return converted_rows


def _normalise_vocabulary(vocabulary, vocabulary_size):
    if vocabulary is None:
        if vocabulary_size is None:
            vocabulary_size = 1
        return {token_id: str(token_id) for token_id in range(vocabulary_size)}, vocabulary_size

    if isinstance(vocabulary, Mapping):
        if not vocabulary:
            raise ValueError("vocabulary mapping must not be empty")
        keys = list(vocabulary)
        if any(not _is_integer(key) or key < 0 for key in keys):
            raise ValueError("vocabulary mapping keys must be non-negative integer token IDs")
        inferred_size = max(int(key) for key in keys) + 1
        if vocabulary_size is None:
            vocabulary_size = inferred_size
        if len(keys) != vocabulary_size or set(keys) != set(range(vocabulary_size)):
            raise ValueError("vocabulary mapping must contain every token ID from 0 to V-1")
        normalised = {}
        for token_id in range(vocabulary_size):
            gloss = vocabulary[token_id]
            if not isinstance(gloss, str):
                raise ValueError("vocabulary glosses must be strings")
            normalised[token_id] = gloss
        return normalised, vocabulary_size

    if isinstance(vocabulary, (str, bytes)):
        raise ValueError("vocabulary must be a sequence or mapping, not a string")
    try:
        glosses = list(vocabulary)
    except TypeError as exc:
        raise ValueError("vocabulary must be a sequence or mapping") from exc
    if vocabulary_size is None:
        vocabulary_size = len(glosses)
    if len(glosses) != vocabulary_size or vocabulary_size == 0:
        raise ValueError("vocabulary length must equal the log_probs class count")
    if any(not isinstance(gloss, str) for gloss in glosses):
        raise ValueError("vocabulary glosses must be strings")
    return dict(enumerate(glosses)), vocabulary_size


def _logaddexp(left, right):
    if left == _NEGATIVE_INFINITY:
        return right
    if right == _NEGATIVE_INFINITY:
        return left
    if left < right:
        left, right = right, left
    result = left + math.log1p(math.exp(right - left))
    if math.isnan(result) or result == math.inf:
        raise ValueError("CTC score overflowed to a non-finite value")
    return result


def _add_blank(states, prefix, score):
    if score == _NEGATIVE_INFINITY:
        return
    old_blank, old_nonblank = states.get(prefix, (_NEGATIVE_INFINITY, _NEGATIVE_INFINITY))
    states[prefix] = (_logaddexp(old_blank, score), old_nonblank)


def _add_nonblank(states, prefix, score):
    if score == _NEGATIVE_INFINITY:
        return
    old_blank, old_nonblank = states.get(prefix, (_NEGATIVE_INFINITY, _NEGATIVE_INFINITY))
    states[prefix] = (old_blank, _logaddexp(old_nonblank, score))


def _prefix_score(state):
    return _logaddexp(state[0], state[1])


def _rank_prefixes(states):
    return sorted(states.items(), key=lambda item: (-_prefix_score(item[1]), item[0]))


def _ranked_ids_for_timestep(row, token_prune_top_k):
    """Rank a timestep once; the rank is independent of the active prefix."""
    if token_prune_top_k is None or token_prune_top_k >= len(row):
        return None
    return sorted(range(len(row)), key=lambda token_id: (-row[token_id], token_id))


def _token_ids_for_timestep(row, prefixes, blank_id, token_prune_top_k, ranked_ids=None):
    if token_prune_top_k is None or token_prune_top_k >= len(row):
        return range(len(row))
    if ranked_ids is None:
        ranked_ids = _ranked_ids_for_timestep(row, token_prune_top_k)
    selected = set(ranked_ids[:token_prune_top_k])
    selected.add(blank_id)
    selected.update(prefix[-1] for prefix in prefixes if prefix)
    return sorted(selected)


class CtcDecodeResult(list):
    """List-compatible candidates with explicit status and decode config."""

    def __init__(self, candidates, *, status, config):
        super().__init__(candidates)
        self.status = status
        self.config = dict(config)

    @property
    def candidates(self):
        return list(self)


def ctc_prefix_beam_search(
    log_probs,
    input_length=None,
    *,
    blank_id=0,
    beam_width=10,
    top_n=3,
    vocabulary=None,
    token_prune_top_k=None,
):
    """Decode a ``[time, vocabulary]`` log-probability matrix.

    The returned candidates are sorted by merged CTC log score and then by
    token IDs.  ``beam_width`` is a pruning width, so the default result is
    beam search rather than a strict global N-best search.
    """
    rows, vocabulary_size = _coerce_log_probs(log_probs)
    if not _is_integer(blank_id) or blank_id < 0:
        raise ValueError("blank_id must be a non-negative integer")

    if input_length is None:
        effective_length = len(rows)
    elif not _is_integer(input_length) or input_length < 0 or input_length > len(rows):
        raise ValueError("input_length must be an integer between 0 and T")
    else:
        effective_length = int(input_length)

    beam_width = _validate_positive_integer(beam_width, "beam_width")
    top_n = _validate_positive_integer(top_n, "top_n")
    if beam_width > MAX_BEAM_WIDTH:
        raise ValueError(f"beam_width exceeds the limit of {MAX_BEAM_WIDTH}")
    if top_n > MAX_TOP_N:
        raise ValueError(f"top_n exceeds the limit of {MAX_TOP_N}")
    if top_n > beam_width:
        raise ValueError("top_n must not exceed beam_width")
    if token_prune_top_k is not None:
        token_prune_top_k = _validate_positive_integer(token_prune_top_k, "token_prune_top_k")
        if token_prune_top_k > MAX_VOCABULARY_SIZE:
            raise ValueError(f"token_prune_top_k exceeds the limit of {MAX_VOCABULARY_SIZE}")

    glosses, vocabulary_size = _normalise_vocabulary(vocabulary, vocabulary_size)
    if blank_id >= vocabulary_size:
        raise ValueError("blank_id must be within the vocabulary range")

    effective_class_count = vocabulary_size
    if token_prune_top_k is not None:
        effective_class_count = min(vocabulary_size, token_prune_top_k + beam_width + 1)
    estimated_work = effective_length * beam_width * effective_class_count
    if estimated_work > MAX_WORK_ITEMS:
        raise ValueError(
            f"estimated decode work exceeds the limit of {MAX_WORK_ITEMS} beam-token steps"
        )

    config = {
        "blank_id": int(blank_id),
        "beam_width": beam_width,
        "top_n": top_n,
        "input_length": effective_length,
        "vocabulary_size": vocabulary_size,
        "token_prune_top_k": token_prune_top_k,
        "pruning_applied": token_prune_top_k is not None and token_prune_top_k < vocabulary_size,
    }

    if effective_length == 0:
        return CtcDecodeResult([{
            "id": 0,
            "gloss": [],
            "score": 0.0,
            "score_kind": _SCORE_KIND,
            "token_ids": [],
        }], status="ok", config=config)

    effective_rows = _validate_effective_rows(rows, effective_length)
    if any(not any(score != _NEGATIVE_INFINITY for score in row) for row in effective_rows):
        return CtcDecodeResult([], status="no_valid_path", config=config)

    beams = {(): (0.0, _NEGATIVE_INFINITY)}
    for row in effective_rows:
        next_beams = {}
        blank_score = row[blank_id]
        ranked_ids = _ranked_ids_for_timestep(row, token_prune_top_k)
        for prefix, (probability_blank, probability_nonblank) in beams.items():
            total_score = _logaddexp(probability_blank, probability_nonblank)
            if total_score != _NEGATIVE_INFINITY and blank_score != _NEGATIVE_INFINITY:
                _add_blank(next_beams, prefix, total_score + blank_score)

            token_ids = _token_ids_for_timestep(
                row, beams, blank_id, token_prune_top_k, ranked_ids
            )
            for token_id in token_ids:
                token_score = row[token_id]
                if token_id == blank_id or token_score == _NEGATIVE_INFINITY:
                    continue
                if prefix and token_id == prefix[-1]:
                    if probability_nonblank != _NEGATIVE_INFINITY:
                        _add_nonblank(next_beams, prefix, probability_nonblank + token_score)
                    if probability_blank != _NEGATIVE_INFINITY:
                        _add_nonblank(next_beams, prefix + (token_id,), probability_blank + token_score)
                elif total_score != _NEGATIVE_INFINITY:
                    _add_nonblank(next_beams, prefix + (token_id,), total_score + token_score)

        if not next_beams:
            return CtcDecodeResult([], status="no_valid_path", config=config)
        ranked = _rank_prefixes(next_beams)
        beams = dict(ranked[:beam_width])

    candidates = []
    for rank, (prefix, state) in enumerate(_rank_prefixes(beams)[:top_n]):
        token_ids = list(prefix)
        score = _prefix_score(state)
        if not math.isfinite(score):
            raise ValueError("CTC decoder produced a non-finite candidate score")
        candidates.append({
            "id": rank,
            "gloss": [glosses[token_id] for token_id in prefix],
            "score": score,
            "score_kind": _SCORE_KIND,
            "token_ids": token_ids[:],
        })
    return CtcDecodeResult(candidates, status="ok", config=config)


__all__ = [
    "CtcDecodeResult",
    "MAX_BEAM_WIDTH",
    "MAX_MATRIX_ELEMENTS",
    "MAX_TIME_STEPS",
    "MAX_TOP_N",
    "MAX_VOCABULARY_SIZE",
    "MAX_WORK_ITEMS",
    "ctc_prefix_beam_search",
]
