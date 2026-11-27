import itertools
import math
import time
import unittest

from signcore import (
    MAX_BEAM_WIDTH,
    MAX_N_BINS,
    MAX_TIME_STEPS,
    MAX_VOCABULARY_SIZE,
    brier_score,
    corpus_word_error_rate,
    ctc_prefix_beam_search,
    exact_match_coverage_at_n,
    expected_calibration_error,
    gloss_edit_distance,
    oracle_wer_at_n,
    validate_candidate_list,
    validate_evidence_record,
    word_error_rate,
)


def _log_rows(probability_rows):
    return [
        [math.log(value) if value > 0.0 else -math.inf for value in row]
        for row in probability_rows
    ]


def _ctc_collapse(path, blank_id):
    output = []
    previous = None
    for token_id in path:
        if token_id != blank_id and token_id != previous:
            output.append(token_id)
        previous = token_id
    return tuple(output)


def _exhaustive_ctc_scores(probability_rows, blank_id):
    vocabulary_size = len(probability_rows[0])
    scores = {}
    for path in itertools.product(range(vocabulary_size), repeat=len(probability_rows)):
        probability = math.prod(
            probability_rows[time_index][token_id]
            for time_index, token_id in enumerate(path)
        )
        sequence = _ctc_collapse(path, blank_id)
        scores[sequence] = scores.get(sequence, 0.0) + probability
    return scores


class CtcPrefixBeamTests(unittest.TestCase):
    def test_wide_beam_matches_independent_exhaustive_ctc_oracle(self):
        probabilities = [
            [0.5, 0.3, 0.2],
            [0.2, 0.5, 0.3],
            [0.4, 0.1, 0.5],
        ]
        oracle = _exhaustive_ctc_scores(probabilities, blank_id=0)

        candidates = ctc_prefix_beam_search(
            _log_rows(probabilities),
            input_length=3,
            blank_id=0,
            beam_width=100,
            top_n=100,
            vocabulary=["<blank>", "甲", "乙"],
        )

        actual = {tuple(candidate["token_ids"]): math.exp(candidate["score"]) for candidate in candidates}
        self.assertEqual(set(actual), set(oracle))
        self.assertEqual([candidate["id"] for candidate in candidates], list(range(len(candidates))))
        for sequence, probability in oracle.items():
            self.assertTrue(math.isclose(actual[sequence], probability, rel_tol=1e-12, abs_tol=1e-12))

    def test_adjacent_repeat_requires_blank_and_all_paths_are_merged(self):
        candidates = ctc_prefix_beam_search(
            _log_rows([[0.1, 0.9], [0.2, 0.8]]),
            blank_id=0,
            beam_width=10,
            top_n=3,
            vocabulary=["<blank>", "A"],
        )

        by_token_ids = {tuple(candidate["token_ids"]): candidate for candidate in candidates}
        self.assertTrue(math.isclose(math.exp(by_token_ids[(1,)]["score"]), 0.98, rel_tol=1e-12))
        self.assertNotIn((1, 1), by_token_ids)
        self.assertEqual(by_token_ids[(1,)]["id"], 0)
        self.assertEqual(by_token_ids[(1,)]["gloss"], ["A"])
        self.assertEqual(by_token_ids[(1,)]["score_kind"], "ctc_log_score")
        self.assertEqual(by_token_ids[(1,)]["token_ids"], [1])

    def test_effective_length_ignores_padded_timesteps(self):
        candidates = ctc_prefix_beam_search(
            _log_rows([[0.2, 0.8], [0.01, 0.99]]),
            input_length=1,
            blank_id=0,
            beam_width=10,
            top_n=2,
            vocabulary=["<blank>", "A"],
        )

        self.assertEqual(candidates[0]["id"], 0)
        self.assertEqual(candidates[0]["token_ids"], [1])
        self.assertTrue(math.isclose(math.exp(candidates[0]["score"]), 0.8, rel_tol=1e-12))

    def test_empty_input_returns_empty_sequence_with_zero_log_score(self):
        candidates = ctc_prefix_beam_search(
            _log_rows([[0.2, 0.8]]),
            input_length=0,
            blank_id=0,
            vocabulary=["<blank>", "A"],
        )

        self.assertEqual(candidates, [{
            "id": 0,
            "gloss": [],
            "score": 0.0,
            "score_kind": "ctc_log_score",
            "token_ids": [],
        }])

    def test_equal_scores_are_sorted_deterministically_by_token_ids(self):
        candidates = ctc_prefix_beam_search(
            _log_rows([[1 / 3, 1 / 3, 1 / 3]]),
            blank_id=0,
            beam_width=10,
            top_n=3,
            vocabulary=["<blank>", "A", "B"],
        )

        self.assertEqual([candidate["id"] for candidate in candidates], [0, 1, 2])
        self.assertEqual([candidate["token_ids"] for candidate in candidates], [[], [1], [2]])

    def test_negative_infinity_is_legal_but_nan_and_positive_infinity_are_rejected(self):
        candidates = ctc_prefix_beam_search(
            [[0.0, -math.inf]],
            blank_id=0,
            top_n=1,
            vocabulary=["<blank>", "A"],
        )
        self.assertEqual(candidates[0]["id"], 0)
        self.assertEqual(candidates[0]["token_ids"], [])
        self.assertEqual(candidates[0]["score"], 0.0)

        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[math.nan, 0.0]], vocabulary=["<blank>", "A"])
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[math.inf, 0.0]], vocabulary=["<blank>", "A"])

    def test_significant_positive_log_values_and_overflow_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[1e-3, -1e-3]], vocabulary=["<blank>", "A"])
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[1e308, 1e308], [1e308, 1e308]], vocabulary=["<blank>", "A"])

        result = ctc_prefix_beam_search(
            [[-1e308, -1e308]], vocabulary=["<blank>", "A"], top_n=2
        )
        self.assertEqual(result.status, "ok")
        self.assertTrue(all(math.isfinite(candidate["score"]) for candidate in result))

    def test_padding_is_structurally_checked_but_not_decoded_or_value_checked(self):
        result = ctc_prefix_beam_search(
            [[-0.2, -1.0], [math.nan, "padding"]],
            input_length=1,
            vocabulary=["<blank>", "A"],
        )

        self.assertEqual(result.status, "ok")
        self.assertEqual(result[0]["token_ids"], [])

    def test_all_negative_infinity_returns_empty_no_valid_path_and_is_a_missing_candidate(self):
        result = ctc_prefix_beam_search(
            [[-math.inf, -math.inf]], vocabulary=["<blank>", "A"]
        )

        self.assertEqual(result.status, "no_valid_path")
        self.assertEqual(result.candidates, [])
        self.assertEqual(list(result), [])
        coverage = exact_match_coverage_at_n([result], [["A"]], n=1)
        self.assertEqual(coverage["missing_candidates_count"], 1)
        self.assertEqual(coverage["denominator"], 1)
        self.assertEqual(coverage["status"], "incomplete_missing_candidates")

    def test_token_pruning_none_and_k_at_least_v_match_and_record_configuration(self):
        rows = _log_rows([
            [0.4, 0.3, 0.2, 0.1],
            [0.1, 0.5, 0.2, 0.2],
            [0.3, 0.2, 0.4, 0.1],
        ])
        full = ctc_prefix_beam_search(
            rows, vocabulary=["<blank>", "A", "B", "C"], beam_width=20, top_n=8
        )
        explicit_full = ctc_prefix_beam_search(
            rows,
            vocabulary=["<blank>", "A", "B", "C"],
            beam_width=20,
            top_n=8,
            token_prune_top_k=4,
        )

        self.assertEqual(list(full), list(explicit_full))
        self.assertFalse(full.config["pruning_applied"])
        self.assertTrue(explicit_full.config["pruning_applied"] is False)
        self.assertEqual(explicit_full.config["token_prune_top_k"], 4)

    def test_token_pruning_preserves_blank_and_active_tail_for_repeated_gloss(self):
        result = ctc_prefix_beam_search(
            _log_rows([
                [0.01, 0.90, 0.05, 0.04],
                [0.90, 0.02, 0.04, 0.04],
                [0.01, 0.90, 0.05, 0.04],
            ]),
            vocabulary=["<blank>", "A", "B", "C"],
            beam_width=20,
            top_n=20,
            token_prune_top_k=1,
        )

        self.assertTrue(result.config["pruning_applied"])
        self.assertIn([1, 1], [candidate["token_ids"] for candidate in result])

    def test_extreme_decode_and_metric_limits_are_rejected_before_work(self):
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], beam_width=MAX_BEAM_WIDTH + 1)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], token_prune_top_k=MAX_VOCABULARY_SIZE + 1)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]] * (MAX_TIME_STEPS + 1))
        with self.assertRaises(ValueError):
            expected_calibration_error([0.5], [1], n_bins=MAX_N_BINS + 1)

    def test_synthetic_timing_smoke_compares_unpruned_and_pruned_modes_only(self):
        rows = _log_rows([[1 / 64] * 64 for _ in range(4)])
        timings = {}
        for prune_k in (None, 32, 64):
            start = time.perf_counter()
            result = ctc_prefix_beam_search(
                rows,
                vocabulary=["<blank>"] + [f"g{i}" for i in range(1, 64)],
                beam_width=10,
                top_n=3,
                token_prune_top_k=prune_k,
            )
            timings[prune_k] = time.perf_counter() - start
            self.assertEqual(result.status, "ok")
        self.assertEqual(set(timings), {None, 32, 64})
        self.assertTrue(all(duration >= 0.0 for duration in timings.values()))

    def test_invalid_shape_length_blank_beam_and_vocabulary_are_rejected(self):
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0], [0.0, 0.0]])
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], input_length=-1)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], input_length=2)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], blank_id=2)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], beam_width=0)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], beam_width=2, top_n=3)
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], vocabulary=["<blank>"])
        with self.assertRaises(ValueError):
            ctc_prefix_beam_search([[0.0, 0.0]], vocabulary={0: "<blank>"})


class EvidenceSchemaTests(unittest.TestCase):
    def _record(self, **updates):
        record = {
            "schema_version": "signcore.evidence.v1",
            "prediction": {
                "id": 0,
                "gloss": ["甲", "乙"],
                "score": -1.25,
                "score_kind": "ctc_log_score",
                "token_ids": [1, 2],
            },
            "raw_score": -1.25,
        }
        record.update(updates)
        return record

    def test_valid_record_keeps_raw_score_separate_and_does_not_invent_calibration(self):
        record = self._record()
        validated = validate_evidence_record(record)

        self.assertEqual(validated, record)
        self.assertEqual(validated["raw_score"], -1.25)
        self.assertNotIn("calibrated_correctness", validated)

    def test_calibrated_correctness_requires_a_nonempty_calibrator_version(self):
        valid = self._record(
            calibrated_correctness={"probability": 0.75, "calibrator_version": "temperature-v1"}
        )
        self.assertEqual(validate_evidence_record(valid), valid)

        with self.assertRaises(ValueError):
            validate_evidence_record(self._record(calibrated_correctness={"probability": 0.75}))
        with self.assertRaises(ValueError):
            validate_evidence_record(
                self._record(calibrated_correctness={"probability": 1.2, "calibrator_version": "v1"})
            )

    def test_schema_rejects_wrong_prediction_shape_or_score_kind(self):
        with self.assertRaises(ValueError):
            validate_evidence_record(self._record(prediction={"id": [1], "gloss": ["甲"]}))
        with self.assertRaises(ValueError):
            validate_evidence_record(
                self._record(
                    prediction={
                        "id": [1],
                        "gloss": ["甲"],
                        "score": -1.0,
                        "score_kind": "probability",
                    }
                )
            )

    def test_candidate_schema_requires_rank_id_and_separate_token_ids(self):
        with self.assertRaises(ValueError):
            validate_evidence_record(self._record(prediction={
                "id": 0,
                "gloss": ["甲"],
                "score": -1.0,
                "score_kind": "ctc_log_score",
            }))
        with self.assertRaises(ValueError):
            validate_evidence_record(self._record(prediction={
                "id": [0],
                "gloss": ["甲"],
                "score": -1.0,
                "score_kind": "ctc_log_score",
                "token_ids": [1],
            }))

        candidates = [
            {"id": 0, "gloss": ["甲"], "score": -0.1, "score_kind": "ctc_log_score", "token_ids": [7]},
            {"id": 1, "gloss": ["乙"], "score": -0.2, "score_kind": "ctc_log_score", "token_ids": [8]},
        ]
        self.assertEqual(validate_candidate_list(candidates), candidates)
        with self.assertRaises(ValueError):
            validate_candidate_list([candidates[1], candidates[1]])

    def test_schema_rejects_negative_bool_and_non_integer_token_ids(self):
        for token_id in (-1, True, 1.5):
            with self.subTest(token_id=token_id):
                with self.assertRaises(ValueError):
                    validate_evidence_record(self._record(prediction={
                        "id": 0,
                        "gloss": ["甲"],
                        "score": -1.0,
                        "score_kind": "ctc_log_score",
                        "token_ids": [token_id],
                    }))


class EvidenceMetricTests(unittest.TestCase):
    def test_ece_uses_bin_counts_as_denominator_and_known_value(self):
        result = expected_calibration_error([0.1, 0.4, 0.8, 1.0], [0, 1, 1, 0], n_bins=2)

        self.assertEqual(result["n"], 4)
        self.assertEqual(result["denominator"], 4)
        self.assertTrue(math.isclose(result["ece"], 0.325, rel_tol=1e-12))
        self.assertEqual([item["count"] for item in result["bins"]], [2, 2])

    def test_brier_score_and_empty_rules_are_explicit(self):
        result = brier_score([0.1, 0.4, 0.8, 1.0], [0, 1, 1, 0])
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["denominator"], 4)
        self.assertTrue(math.isclose(result["brier"], 0.3525, rel_tol=1e-12))

        empty_ece = expected_calibration_error([], [], n_bins=2)
        empty_brier = brier_score([], [])
        self.assertIsNone(empty_ece["ece"])
        self.assertEqual(empty_ece["denominator"], 0)
        self.assertIsNone(empty_brier["brier"])
        self.assertEqual(empty_brier["denominator"], 0)

    def test_gloss_edit_distance_and_wer_have_clear_empty_reference_rules(self):
        self.assertEqual(gloss_edit_distance(["我", "爱", "你"], ["我", "你"]), 1)
        self.assertEqual(gloss_edit_distance([], ["你", "好"]), 2)

        result = word_error_rate(["a", "b"], ["a", "c", "d"])
        self.assertEqual(result["distance"], 2)
        self.assertEqual(result["denominator"], 2)
        self.assertEqual(result["wer"], 1.0)

        both_empty = word_error_rate([], [])
        self.assertEqual(both_empty["wer"], 0.0)
        self.assertEqual(both_empty["denominator"], 0)
        empty_reference = word_error_rate([], ["x"])
        self.assertIsNone(empty_reference["wer"])
        self.assertEqual(empty_reference["denominator"], 0)

    def test_exact_match_coverage_at_n_reports_hits_and_denominator(self):
        candidate_lists = [
            [{"gloss": ["a"]}, {"gloss": ["b"]}],
            [{"gloss": ["x"]}],
        ]
        result = exact_match_coverage_at_n(candidate_lists, [["b"], ["y"]], n=2)

        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["denominator"], 2)
        self.assertEqual(result["exact_match_coverage_at_n"], 0.5)

        missing = exact_match_coverage_at_n([[]], [["a"]], n=1)
        self.assertEqual(missing["missing_candidates_count"], 1)
        self.assertEqual(missing["status"], "incomplete_missing_candidates")
        self.assertEqual(missing["denominator"], 1)

        empty = exact_match_coverage_at_n([], [], n=2)
        self.assertIsNone(empty["exact_match_coverage_at_n"])
        self.assertEqual(empty["denominator"], 0)

    def test_oracle_wer_at_n_is_candidate_best_and_reference_token_weighted(self):
        candidate_lists = [
            [{"gloss": ["a", "b", "z"]}, {"gloss": ["a", "q"]}],
            [{"gloss": ["x", "y"]}, {"gloss": ["w"]}],
        ]
        references = [["a", "b", "c"], ["x"]]

        result = oracle_wer_at_n(candidate_lists, references, n=2)

        self.assertEqual(result["best_distances"], [1, 1])
        self.assertEqual(result["distance_sum"], 2)
        self.assertEqual(result["denominator"], 4)
        self.assertEqual(result["oracle_wer_at_n"], 0.5)
        self.assertEqual(result["missing_candidate_count"], 0)
        self.assertEqual(result["missing_candidates_count"], 0)
        self.assertEqual(result["undefined_count"], 0)
        self.assertEqual(result["status"], "complete")
        exact = exact_match_coverage_at_n(candidate_lists, references, n=2)
        self.assertEqual(exact["hits"], 0)

    def test_oracle_wer_at_n_reports_missing_candidates_without_silent_drop(self):
        result = oracle_wer_at_n(
            [[{"gloss": ["a"]}], []],
            [["a"], ["b", "c"]],
            n=1,
        )

        self.assertIsNone(result["oracle_wer_at_n"])
        self.assertIsNone(result["distance_sum"])
        self.assertEqual(result["denominator"], 3)
        self.assertEqual(result["scored_denominator"], 1)
        self.assertEqual(result["scored_distance_sum"], 0)
        self.assertEqual(result["missing_candidate_count"], 1)
        self.assertEqual(result["missing_candidates_count"], 1)
        self.assertEqual(result["missing_candidate_indices"], [1])
        self.assertEqual(result["status"], "incomplete_missing_candidates")

    def test_oracle_wer_at_n_follows_empty_reference_wer_rules(self):
        result = oracle_wer_at_n(
            [[{"gloss": []}], [{"gloss": ["x"]}]],
            [[], []],
            n=1,
        )

        self.assertIsNone(result["oracle_wer_at_n"])
        self.assertEqual(result["denominator"], 0)
        self.assertEqual(result["undefined_indices"], [1])
        self.assertEqual(result["undefined_count"], 1)
        self.assertEqual(result["status"], "incomplete_undefined_reference")

    def test_corpus_word_error_rate_is_reference_token_weighted(self):
        result = corpus_word_error_rate(
            [["a", "b", "c"], ["x"]],
            [["a", "b", "z"], ["y"]],
        )

        self.assertEqual(result["distance_sum"], 2)
        self.assertEqual(result["denominator"], 4)
        self.assertEqual(result["reference_token_total"], 4)
        self.assertEqual(result["corpus_word_error_rate"], 0.5)
        self.assertEqual(result["missing_hypothesis_indices"], [])
        self.assertEqual(result["undefined_indices"], [])
        self.assertEqual(result["status"], "complete")

    def test_corpus_word_error_rate_reports_missing_alignment_without_silent_drop(self):
        result = corpus_word_error_rate(
            [["a"], ["b", "c"]],
            [["a"]],
        )

        self.assertIsNone(result["corpus_word_error_rate"])
        self.assertIsNone(result["distance_sum"])
        self.assertEqual(result["denominator"], 3)
        self.assertEqual(result["scored_denominator"], 1)
        self.assertEqual(result["scored_distance_sum"], 0)
        self.assertEqual(result["missing_hypothesis_indices"], [1])
        self.assertEqual(result["missing_alignment_count"], 1)
        self.assertFalse(result["complete"])

    def test_corpus_word_error_rate_follows_empty_reference_rules(self):
        result = corpus_word_error_rate([[], []], [[], ["x"]])

        self.assertIsNone(result["corpus_word_error_rate"])
        self.assertIsNone(result["distance_sum"])
        self.assertEqual(result["denominator"], 0)
        self.assertEqual(result["undefined_indices"], [1])
        self.assertFalse(result["complete"])

        empty = corpus_word_error_rate([], [])
        self.assertIsNone(empty["corpus_word_error_rate"])
        self.assertEqual(empty["denominator"], 0)

    def test_metric_inputs_are_validated(self):
        with self.assertRaises(ValueError):
            expected_calibration_error([0.5], [1, 0])
        with self.assertRaises(ValueError):
            brier_score([1.1], [1])
        with self.assertRaises(ValueError):
            word_error_rate(["a"], ["b", 1])
        with self.assertRaises(ValueError):
            oracle_wer_at_n([[{"gloss": ["a"]}]], [["a"]], n=0)


if __name__ == "__main__":
    unittest.main()
