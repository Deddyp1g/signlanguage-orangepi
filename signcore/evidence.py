"""Evidence schema validation and model-independent evaluation statistics."""

from collections.abc import Mapping
import math
import numbers


_SCHEMA_VERSION = "signcore.evidence.v1"
_SCORE_KIND = "ctc_log_score"

MAX_N_BINS = 1000
MAX_METRIC_SAMPLES = 100_000
MAX_METRIC_TOKENS = 5_000_000
MAX_CANDIDATES_PER_SAMPLE = 1024
MAX_ORACLE_N = 1024


def _is_integer(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _score(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if math.isnan(value) or value == math.inf:
        raise ValueError(f"{name} cannot be NaN or positive infinity")
    return value


def _probability(value, name):
    value = _score(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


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


def _candidate(candidate):
    if not isinstance(candidate, Mapping):
        raise ValueError("prediction must be an object")
    required = {"id", "gloss", "score", "score_kind", "token_ids"}
    if not required.issubset(candidate):
        raise ValueError("prediction requires id, gloss, score, score_kind, and token_ids")
    rank_id = candidate["id"]
    if not _is_integer(rank_id) or rank_id < 0:
        raise ValueError("prediction.id must be a non-negative integer candidate rank")
    token_ids = candidate["token_ids"]
    gloss = candidate["gloss"]
    if not isinstance(token_ids, list) or any(
        not _is_integer(token_id) or token_id < 0 for token_id in token_ids
    ):
        raise ValueError("prediction.token_ids must be a list of integer vocabulary IDs")
    if not isinstance(gloss, list) or any(not isinstance(item, str) for item in gloss):
        raise ValueError("prediction.gloss must be a list of strings")
    if len(token_ids) != len(gloss):
        raise ValueError("prediction.token_ids and prediction.gloss must have equal lengths")
    _score(candidate["score"], "prediction.score")
    if candidate["score_kind"] != _SCORE_KIND:
        raise ValueError(f"prediction.score_kind must be {_SCORE_KIND}")


def validate_candidate_list(candidates):
    """Validate candidates and require contiguous rank IDs from 0 to N-1."""
    if isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be an iterable of candidate objects")
    try:
        candidate_rows = _bounded_list(candidates, MAX_METRIC_SAMPLES, "candidates")
    except TypeError as exc:
        raise ValueError("candidates must be an iterable of candidate objects") from exc
    for rank, candidate in enumerate(candidate_rows):
        _candidate(candidate)
        if candidate["id"] != rank:
            raise ValueError("candidate IDs must be contiguous ranks from 0 to N-1")
    return candidate_rows


def validate_evidence_record(record):
    """Validate and return an evidence record without adding calibration data.

    A missing ``calibrated_correctness`` field remains missing.  The function
    never converts a raw CTC score into a correctness probability.
    """
    if not isinstance(record, Mapping):
        raise ValueError("evidence record must be an object")
    if record.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {_SCHEMA_VERSION}")
    required = {"schema_version", "prediction", "raw_score"}
    if not required.issubset(record):
        raise ValueError("evidence record requires schema_version, prediction, and raw_score")

    _candidate(record["prediction"])
    raw_score = _score(record["raw_score"], "raw_score")
    prediction_score = _score(record["prediction"]["score"], "prediction.score")
    if raw_score != prediction_score:
        raise ValueError("raw_score must equal prediction.score")

    if "calibrated_correctness" in record:
        calibrated = record["calibrated_correctness"]
        if calibrated is not None:
            if not isinstance(calibrated, Mapping):
                raise ValueError("calibrated_correctness must be an object or null")
            if "probability" not in calibrated or "calibrator_version" not in calibrated:
                raise ValueError("calibration requires probability and calibrator_version")
            _probability(calibrated["probability"], "calibrated_correctness.probability")
            version = calibrated["calibrator_version"]
            if not isinstance(version, str) or not version.strip():
                raise ValueError("calibrator_version must be a non-empty string")
    return record


def _probability_and_label_lists(confidences, correctness):
    try:
        confidence_values = _bounded_list(confidences, MAX_METRIC_SAMPLES, "confidences")
        correctness_values = _bounded_list(correctness, MAX_METRIC_SAMPLES, "correctness")
    except TypeError as exc:
        raise ValueError("confidences and correctness must be iterables") from exc
    if len(confidence_values) != len(correctness_values):
        raise ValueError("confidences and correctness must have equal lengths")
    probabilities = [_probability(value, "confidence") for value in confidence_values]
    labels = []
    for value in correctness_values:
        if isinstance(value, bool):
            labels.append(1.0 if value else 0.0)
        elif isinstance(value, numbers.Real) and not isinstance(value, bool) and float(value) in (0.0, 1.0):
            labels.append(float(value))
        else:
            raise ValueError("correctness values must be booleans or 0/1")
    return probabilities, labels


def _validate_bin_count(n_bins):
    if not _is_integer(n_bins) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    if n_bins > MAX_N_BINS:
        raise ValueError(f"n_bins exceeds the limit of {MAX_N_BINS}")
    return int(n_bins)


def expected_calibration_error(confidences, correctness, n_bins=10):
    """Return ECE with per-bin counts and an explicit sample denominator."""
    n_bins = _validate_bin_count(n_bins)
    probabilities, labels = _probability_and_label_lists(confidences, correctness)
    buckets = [[] for _ in range(n_bins)]
    for probability, label in zip(probabilities, labels):
        index = min(int(probability * n_bins), n_bins - 1)
        buckets[index].append((probability, label))

    bins = []
    weighted_gap = 0.0
    for index, bucket in enumerate(buckets):
        count = len(bucket)
        if count:
            confidence_mean = sum(item[0] for item in bucket) / count
            accuracy = sum(item[1] for item in bucket) / count
            gap = abs(confidence_mean - accuracy)
            weighted_gap += (count / len(probabilities)) * gap
        else:
            confidence_mean = None
            accuracy = None
            gap = None
        bins.append({
            "bin_index": index,
            "lower": index / n_bins,
            "upper": 1.0 if index == n_bins - 1 else (index + 1) / n_bins,
            "count": count,
            "confidence_mean": confidence_mean,
            "accuracy": accuracy,
            "gap": gap,
        })
    return {
        "ece": weighted_gap if probabilities else None,
        "n": len(probabilities),
        "denominator": len(probabilities),
        "n_bins": n_bins,
        "bins": bins,
    }


def brier_score(confidences, correctness):
    """Return mean squared probability error and its sample denominator."""
    probabilities, labels = _probability_and_label_lists(confidences, correctness)
    total = sum((probability - label) ** 2 for probability, label in zip(probabilities, labels))
    count = len(probabilities)
    return {
        "brier": total / count if count else None,
        "n": count,
        "denominator": count,
    }


def _gloss_sequence(sequence, name):
    try:
        values = _bounded_list(sequence, MAX_METRIC_TOKENS, name)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of gloss strings") from exc
    if any(not isinstance(value, str) for value in values):
        raise ValueError(f"{name} must contain only strings")
    return values


def gloss_edit_distance(reference, hypothesis):
    """Return token-level Levenshtein distance; empty sequences are valid."""
    reference = _gloss_sequence(reference, "reference")
    hypothesis = _gloss_sequence(hypothesis, "hypothesis")
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
            substitution = previous[hypothesis_index - 1] + (reference_item != hypothesis_item)
            insertion = current[hypothesis_index - 1] + 1
            deletion = previous[hypothesis_index] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def word_error_rate(reference, hypothesis):
    """Return WER, distance, and denominator with explicit empty-reference rules."""
    reference_values = _gloss_sequence(reference, "reference")
    hypothesis_values = _gloss_sequence(hypothesis, "hypothesis")
    distance = gloss_edit_distance(reference_values, hypothesis_values)
    denominator = len(reference_values)
    if denominator:
        wer = distance / denominator
        undefined_reason = None
    elif not hypothesis_values:
        wer = 0.0
        undefined_reason = None
    else:
        wer = None
        undefined_reason = "empty_reference_with_nonempty_hypothesis"
    return {
        "wer": wer,
        "distance": distance,
        "reference_length": len(reference_values),
        "denominator": denominator,
        "undefined_reason": undefined_reason,
    }


def corpus_word_error_rate(references, hypotheses):
    """Return corpus WER as total edit distance over total reference tokens.

    Alignment gaps and undefined empty-reference pairs make the aggregate
    unavailable instead of silently excluding those samples.  Partial sums
    remain available for diagnosis.
    """
    if isinstance(references, (str, bytes)) or references is None:
        raise ValueError("references must be an iterable of gloss sequences")
    if isinstance(hypotheses, (str, bytes)) or hypotheses is None:
        raise ValueError("hypotheses must be an iterable of gloss sequences")
    try:
        reference_rows = _bounded_list(references, MAX_METRIC_SAMPLES, "references")
        hypothesis_rows = _bounded_list(hypotheses, MAX_METRIC_SAMPLES, "hypotheses")
    except TypeError as exc:
        raise ValueError("references and hypotheses must be iterables") from exc

    reference_values = [_gloss_sequence(reference, "reference") for reference in reference_rows]
    denominator = sum(len(reference) for reference in reference_values)
    if denominator > MAX_METRIC_TOKENS:
        raise ValueError(f"reference tokens exceed the limit of {MAX_METRIC_TOKENS}")
    missing_hypothesis_indices = []
    extra_hypothesis_indices = list(range(len(reference_values), len(hypothesis_rows)))
    undefined_indices = []
    scored_distance_sum = 0
    scored_denominator = 0
    scored_samples = 0

    for index, reference in enumerate(reference_values):
        if index >= len(hypothesis_rows) or hypothesis_rows[index] is None:
            missing_hypothesis_indices.append(index)
            continue
        hypothesis = _gloss_sequence(hypothesis_rows[index], "hypothesis")
        distance = gloss_edit_distance(reference, hypothesis)
        if reference:
            scored_distance_sum += distance
            scored_denominator += len(reference)
            scored_samples += 1
        elif not hypothesis:
            scored_samples += 1
        else:
            undefined_indices.append(index)

    complete = not missing_hypothesis_indices and not extra_hypothesis_indices and not undefined_indices
    if missing_hypothesis_indices or extra_hypothesis_indices or undefined_indices:
        status = "incomplete"
    elif not reference_values:
        status = "empty_dataset"
    else:
        status = "complete"
    if complete:
        distance_sum = scored_distance_sum
        if reference_values:
            wer = scored_distance_sum / denominator if denominator else 0.0
        else:
            wer = None
    else:
        distance_sum = None
        wer = None

    missing_reference_indices = extra_hypothesis_indices[:]
    return {
        "corpus_word_error_rate": wer,
        "distance_sum": distance_sum,
        "denominator": denominator,
        "reference_token_total": denominator,
        "scored_distance_sum": scored_distance_sum,
        "scored_denominator": scored_denominator,
        "sample_count": len(reference_values),
        "scored_samples": scored_samples,
        "missing_hypothesis_indices": missing_hypothesis_indices,
        "missing_reference_indices": missing_reference_indices,
        "missing_alignment_count": len(missing_hypothesis_indices) + len(extra_hypothesis_indices),
        "extra_hypothesis_indices": extra_hypothesis_indices,
        "undefined_indices": undefined_indices,
        "undefined_count": len(undefined_indices),
        "complete": complete,
        "status": status,
    }


def _candidate_glosses(candidate):
    if isinstance(candidate, Mapping):
        if "gloss" not in candidate:
            raise ValueError("each oracle candidate object requires gloss")
        candidate = candidate["gloss"]
    return _gloss_sequence(candidate, "candidate gloss")


def exact_match_coverage_at_n(candidate_lists, references, n=1):
    """Return exact-match coverage@N for aligned candidate lists and references."""
    if not _is_integer(n) or n <= 0 or n > MAX_ORACLE_N:
        raise ValueError(f"n must be a positive integer no greater than {MAX_ORACLE_N}")
    try:
        candidate_rows = _bounded_list(candidate_lists, MAX_METRIC_SAMPLES, "candidate_lists")
        reference_rows = _bounded_list(references, MAX_METRIC_SAMPLES, "references")
    except TypeError as exc:
        raise ValueError("candidate_lists and references must be iterables") from exc
    if len(candidate_rows) != len(reference_rows):
        raise ValueError("candidate_lists and references must have equal lengths")

    hits = 0
    missing_indices = []
    for index, (candidate_row, reference) in enumerate(zip(candidate_rows, reference_rows)):
        reference_value = _gloss_sequence(reference, "reference")
        candidates = _bounded_list(candidate_row, MAX_CANDIDATES_PER_SAMPLE, "candidate row")
        candidates = candidates[: int(n)]
        if not candidates:
            missing_indices.append(index)
            continue
        if any(_candidate_glosses(candidate) == reference_value for candidate in candidates):
            hits += 1
    denominator = len(reference_rows)
    if missing_indices:
        status = "incomplete_missing_candidates"
    elif not reference_rows:
        status = "empty_dataset"
    else:
        status = "complete"
    return {
        "exact_match_coverage_at_n": hits / denominator if denominator else None,
        "hits": hits,
        "denominator": denominator,
        "missing_candidates_count": len(missing_indices),
        "missing_candidate_indices": missing_indices,
        "complete": not missing_indices,
        "status": status,
        "n": int(n),
    }


def oracle_wer_at_n(candidate_lists, references, n=1):
    """Return reference-token-weighted best-candidate WER@N.

    Missing candidate rows or undefined empty-reference cases make the
    aggregate WER unavailable rather than silently dropping those samples.
    Partial sums and their denominators are returned for diagnosis.
    """
    if not _is_integer(n) or n <= 0 or n > MAX_ORACLE_N:
        raise ValueError(f"n must be a positive integer no greater than {MAX_ORACLE_N}")
    try:
        candidate_rows = _bounded_list(candidate_lists, MAX_METRIC_SAMPLES, "candidate_lists")
        reference_rows = _bounded_list(references, MAX_METRIC_SAMPLES, "references")
    except TypeError as exc:
        raise ValueError("candidate_lists and references must be iterables") from exc
    if len(candidate_rows) != len(reference_rows):
        raise ValueError("candidate_lists and references must have equal lengths")

    reference_values = [_gloss_sequence(reference, "reference") for reference in reference_rows]
    denominator = sum(len(reference) for reference in reference_values)
    if denominator > MAX_METRIC_TOKENS:
        raise ValueError(f"reference tokens exceed the limit of {MAX_METRIC_TOKENS}")
    missing_indices = []
    undefined_indices = []
    best_distances = []
    scored_distance_sum = 0
    scored_denominator = 0
    scored_samples = 0

    for index, (candidate_row, reference) in enumerate(zip(candidate_rows, reference_values)):
        try:
            candidates = _bounded_list(candidate_row, MAX_CANDIDATES_PER_SAMPLE, "candidate row")
        except TypeError as exc:
            raise ValueError("each candidate row must be iterable") from exc
        candidates = candidates[: int(n)]
        if not candidates:
            missing_indices.append(index)
            best_distances.append(None)
            continue

        best_distance = min(
            gloss_edit_distance(reference, _candidate_glosses(candidate))
            for candidate in candidates
        )
        best_distances.append(best_distance)
        if reference:
            scored_distance_sum += best_distance
            scored_denominator += len(reference)
            scored_samples += 1
        elif best_distance != 0:
            undefined_indices.append(index)
        else:
            scored_samples += 1

    complete = not missing_indices and not undefined_indices
    if missing_indices and undefined_indices:
        status = "incomplete_missing_and_undefined"
    elif missing_indices:
        status = "incomplete_missing_candidates"
    elif undefined_indices:
        status = "incomplete_undefined_reference"
    elif not reference_rows:
        status = "empty_dataset"
    else:
        status = "complete"
    if complete:
        distance_sum = scored_distance_sum
        if reference_rows:
            oracle_wer = scored_distance_sum / denominator if denominator else 0.0
        else:
            oracle_wer = None
    else:
        distance_sum = None
        oracle_wer = None

    return {
        "oracle_wer_at_n": oracle_wer,
        "distance_sum": distance_sum,
        "denominator": denominator,
        "scored_distance_sum": scored_distance_sum,
        "scored_denominator": scored_denominator,
        "sample_count": len(reference_rows),
        "scored_samples": scored_samples,
        "best_distances": best_distances,
        "missing_candidate_count": len(missing_indices),
        "missing_candidates_count": len(missing_indices),
        "missing_candidate_indices": missing_indices,
        "undefined_count": len(undefined_indices),
        "undefined_indices": undefined_indices,
        "complete": complete,
        "status": status,
        "n": int(n),
    }


__all__ = [
    "brier_score",
    "corpus_word_error_rate",
    "exact_match_coverage_at_n",
    "expected_calibration_error",
    "gloss_edit_distance",
    "oracle_wer_at_n",
    "MAX_CANDIDATES_PER_SAMPLE",
    "MAX_METRIC_SAMPLES",
    "MAX_METRIC_TOKENS",
    "MAX_N_BINS",
    "MAX_ORACLE_N",
    "validate_candidate_list",
    "validate_evidence_record",
    "word_error_rate",
]
