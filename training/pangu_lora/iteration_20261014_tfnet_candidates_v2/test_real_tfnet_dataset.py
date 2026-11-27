from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from real_tfnet_dataset import (
    FORBIDDEN_EVAL_FIELDS,
    audit_generated_rows,
    canonical_input_signature,
    generate_rows,
    load_real_tfnet_rows,
    split_generated_rows,
)


def _source_row(index: int, *, token: str = "你好") -> dict:
    candidates = [
        {
            "id": 0,
            "gloss": [token, "不", "错", "。"],
            "score": -1.0 - index * 0.01,
            "score_kind": "ctc_log_score",
            "token_ids": [10, 11, 12, 77],
        },
        {
            "id": 1,
            "gloss": [token, "不错", "。"],
            "score": -1.5 - index * 0.01,
            "score_kind": "ctc_log_score",
            "token_ids": [10, 13, 77],
        },
        {
            "id": 2,
            "gloss": [token, "好", "。"],
            "score": -2.0 - index * 0.01,
            "score_kind": "ctc_log_score",
            "token_ids": [10, 14, 77],
        },
    ]
    return {
        "id": f"CE-CSL/test/test-{index:05d}",
        "actual_candidates": candidates,
        "gloss": candidates[0]["gloss"],
        "token_ids": candidates[0]["token_ids"],
        "greedy_original_text": "".join(candidates[0]["gloss"]),
        "reference_zh": "这是不能进入评测训练的参考句。",
        "human_review": "PENDING",
        "real_tfnet_prediction": True,
        "source_type": "actual_board_tfnet_prediction",
        "video_id": f"video-{index}",
    }


class RealTfnetDatasetTests(unittest.TestCase):
    def test_source_contract_and_no_per_token_confidence_are_audited(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "real.jsonl"
            path.write_text(
                "\n".join(json.dumps(_source_row(i), ensure_ascii=False) for i in range(3)) + "\n",
                encoding="utf-8",
            )
            audit = load_real_tfnet_rows(path)
        self.assertEqual(audit["row_count"], 3)
        self.assertEqual(audit["candidate_count_distribution"], {"3": 3})
        self.assertFalse(audit["source_has_per_token_confidence"])
        self.assertEqual(audit["score_kind_counts"], {"ctc_log_score": 9})

    def test_generated_rows_contain_rich_candidates_and_rewrite_low_confidence(self) -> None:
        source = [_source_row(i) for i in range(8)]
        rows, manifest = generate_rows(source, count=64, seed=20261014)
        self.assertEqual(len(rows), 64)
        self.assertEqual(manifest["schema_version"], 2)
        self.assertGreater(manifest["feature_counts"]["low_confidence"], 0)
        self.assertGreater(manifest["feature_counts"]["duplicate"], 0)
        self.assertGreater(manifest["feature_counts"]["wrong_token"], 0)
        self.assertGreater(manifest["feature_counts"]["negation"], 0)
        self.assertGreater(manifest["feature_counts"]["number"], 0)
        for row in rows:
            candidates = row["input"]["hypotheses"]
            self.assertEqual(len(candidates), 3)
            self.assertTrue(all("score" in item for item in candidates))
            self.assertTrue(all("token_confidence" in item for item in candidates))
            self.assertTrue(all(len(item["tokens"]) == len(item["token_confidence"]) for item in candidates))
            target = json.loads(row["target"])
            self.assertEqual(target["a"], "rewrite")
            self.assertTrue(target["t"])

    def test_generated_data_has_no_eval_or_reference_leakage(self) -> None:
        source = [_source_row(i) for i in range(8)]
        rows, manifest = generate_rows(source, count=64, seed=20261014)
        eval_signatures = {canonical_input_signature(row["actual_candidates"]) for row in source}
        report = audit_generated_rows(rows, eval_signatures=eval_signatures)
        self.assertTrue(report["passed"])
        self.assertEqual(report["eval_signature_overlap_count"], 0)
        self.assertEqual(report["forbidden_field_count"], 0)
        for row in rows:
            flattened = json.dumps(row, ensure_ascii=False)
            self.assertFalse(any(field in flattened for field in FORBIDDEN_EVAL_FIELDS))
        self.assertEqual(manifest["leakage_audit"]["eval_signature_overlap_count"], 0)

    def test_split_is_group_disjoint_and_deterministic(self) -> None:
        rows, _ = generate_rows([_source_row(i) for i in range(12)], count=120, seed=7)
        first = split_generated_rows(rows, seed=7)
        second = split_generated_rows(rows, seed=7)
        self.assertEqual(first, second)
        groups = {name: {row["group_id"] for row in values} for name, values in first.items()}
        self.assertFalse(groups["train"] & groups["valid"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["valid"] & groups["test"])


if __name__ == "__main__":
    unittest.main()
