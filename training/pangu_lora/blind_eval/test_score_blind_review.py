from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).with_name("score_blind_review.py")
spec = importlib.util.spec_from_file_location("score_blind_review", SCRIPT)
score_blind_review = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(score_blind_review)


def fixture():
    key = []
    ratings = []
    adjudications = []
    for index in range(100):
        blind_id = f"blind-{index:03d}"
        left_arm = "adapter_bf16" if index % 2 == 0 else "base_bf16"
        right_arm = "base_bf16" if left_arm == "adapter_bf16" else "adapter_bf16"
        group_id = f"group-{index // 10:02d}"
        key.append(
            {
                "blind_id": blind_id,
                "case_id": f"case-{index:03d}",
                "group_id": group_id,
                "left_arm": left_arm,
                "right_arm": right_arm,
                "left_protocol_valid": True,
                "right_protocol_valid": False,
            }
        )
        for rater in ("rater-a", "rater-b"):
            ratings.append(
                {
                    "blind_id": blind_id,
                    "rater_id": rater,
                    "left_semantic_fidelity": "2" if left_arm == "adapter_bf16" else "1",
                    "right_semantic_fidelity": "1" if right_arm == "base_bf16" else "2",
                    "pair_preference": "left" if left_arm == "adapter_bf16" else "right",
                    "left_reason": "consistent",
                    "right_reason": "consistent",
                }
            )
        adjudications.append(
            {
                "blind_id": blind_id,
                "adjudicator_id": "rater-c",
                "left_semantic_fidelity": "2" if left_arm == "adapter_bf16" else "1",
                "right_semantic_fidelity": "1" if right_arm == "base_bf16" else "2",
                "left_critical_error_types": "",
                "right_critical_error_types": "",
                "left_input_supported": "yes",
                "right_input_supported": "yes",
                "left_hallucination": "no",
                "right_hallucination": "no",
                "pair_preference": "left" if left_arm == "adapter_bf16" else "right",
            }
        )
    return {"n": 100, "human_review_required": True}, key, ratings, adjudications


class BlindScoreReportTests(unittest.TestCase):
    def test_adjudicated_group_paired_delta_is_reported_with_protocol_separately(self):
        receipt, key, ratings, adjudications = fixture()

        report = score_blind_review.build_score_report(
            receipt, key, ratings, adjudications, seed=19, bootstrap_samples=300
        )

        self.assertEqual(report["evidence_level"], "human_blind_holdout")
        self.assertEqual(report["semantic_fidelity"]["adapter_minus_base"]["mean"], 1.0)
        self.assertEqual(report["semantic_fidelity"]["adapter_minus_base"]["ci95_low"], 1.0)
        self.assertEqual(report["semantic_fidelity"]["adapter_minus_base"]["group_count"], 10)
        self.assertEqual(report["protocol_validity"]["base_bf16"], {"valid": 50, "n": 100, "rate": 0.5})
        self.assertTrue(report["decision"]["human_semantic_improvement_supported_on_this_holdout"])

    def test_two_independent_raters_and_distinct_adjudicator_are_required(self):
        receipt, key, ratings, adjudications = fixture()
        ratings = [row for row in ratings if row["blind_id"] != "blind-000" or row["rater_id"] != "rater-b"]

        with self.assertRaisesRegex(ValueError, "two distinct raters"):
            score_blind_review.build_score_report(
                receipt, key, ratings, adjudications, seed=19, bootstrap_samples=20
            )

        receipt, key, ratings, adjudications = fixture()
        adjudications[0]["adjudicator_id"] = "rater-a"
        with self.assertRaisesRegex(ValueError, "independent"):
            score_blind_review.build_score_report(
                receipt, key, ratings, adjudications, seed=19, bootstrap_samples=20
            )

    def test_rejects_protocol_conflation_and_unregistered_nonhuman_packet(self):
        receipt, key, ratings, adjudications = fixture()
        receipt["human_review_required"] = False

        with self.assertRaisesRegex(ValueError, "human blind review"):
            score_blind_review.build_score_report(
                receipt, key, ratings, adjudications, seed=19, bootstrap_samples=20
            )

    def test_semantic_gain_is_withheld_when_a_critical_error_type_increases(self):
        receipt, key, ratings, adjudications = fixture()
        adjudications[0]["left_critical_error_types"] = "number"

        report = score_blind_review.build_score_report(
            receipt, key, ratings, adjudications, seed=19, bootstrap_samples=20
        )

        self.assertFalse(report["decision"]["critical_errors_not_increased"])
        self.assertFalse(report["decision"]["human_semantic_improvement_supported_on_this_holdout"])


if __name__ == "__main__":
    unittest.main()
