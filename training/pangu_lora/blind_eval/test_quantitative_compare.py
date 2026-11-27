from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("quantitative_compare.py")
spec = importlib.util.spec_from_file_location("quantitative_compare", SCRIPT)
quantitative_compare = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(quantitative_compare)


def _row(
    case_id: str,
    group_id: str,
    base_text: str,
    adapter_text: str,
    *,
    evidence: str = "synthetic_teacher_reference",
) -> dict:
    return {
        "id": case_id,
        "group_id": group_id,
        "source_type": "synthetic_text_only" if evidence.startswith("synthetic") else "human_holdout",
        "evidence_level": evidence,
        "reference_zh": "我明天去学校。",
        "input_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "decode_policy_sha256": "c" * 64,
        "base": {
            "raw_output": json.dumps({"a": "rewrite", "h": 0, "u": [], "t": base_text}, ensure_ascii=False),
            "protocol_valid": True,
            "weights_binding_sha256": "1" * 64,
        },
        "adapter": {
            "raw_output": json.dumps({"a": "rewrite", "h": 0, "u": [], "t": adapter_text}, ensure_ascii=False),
            "protocol_valid": True,
            "weights_binding_sha256": "2" * 64,
        },
        "protected_tokens": {"number": [], "negation": []},
    }


class QuantitativeCompareTests(unittest.TestCase):
    def test_report_computes_paired_delta_and_group_bootstrap(self):
        rows = [
            _row("a", "g1", "我去学校。", "我明天去学校。"),
            _row("b", "g1", "我去学校。", "我明天去学校。"),
            _row("c", "g2", "我不去学校。", "我明天去学校。"),
        ]

        report = quantitative_compare.build_report(rows, seed=7, bootstrap_samples=200)

        self.assertEqual(report["evidence"]["level"], "synthetic_teacher_reference")
        self.assertFalse(report["evidence"]["semantic_improvement_claim_allowed"])
        self.assertEqual(report["paired"]["n"], 3)
        self.assertGreater(report["paired"]["similarity_delta"]["mean"], 0)
        self.assertEqual(report["paired"]["group_count"], 2)

    def test_human_holdout_is_labelled_but_automatic_text_metrics_never_claim_semantic_gain(self):
        row = _row("a", "g1", "我去学校。", "我明天去学校。", evidence="human_holdout")
        row.update(
            {
                "reference_source": "independent_human_video_review",
                "reference_annotator_ids": ["human-a", "human-b"],
                "reference_adjudicator_id": "human-c",
                "reference_adjudicated": True,
                "holdout_lock_sha256": "d" * 64,
                "overlap_audit_sha256": "e" * 64,
                "train_dev_overlap_count": 0,
                "previously_exposed": False,
            }
        )

        report = quantitative_compare.build_report([row], seed=7, bootstrap_samples=20)

        self.assertEqual(report["evidence"]["level"], "human_holdout")
        self.assertFalse(report["evidence"]["semantic_improvement_claim_allowed"])

        row["previously_exposed"] = True
        with self.assertRaisesRegex(ValueError, "human_holdout"):
            quantitative_compare.build_report([row], seed=7, bootstrap_samples=20)

    def test_mismatched_frozen_input_contract_is_rejected(self):
        rows = [_row("a", "g1", "我去学校。", "我明天去学校。")]
        rows[0]["adapter"]["weights_binding_sha256"] = rows[0]["base"]["weights_binding_sha256"]

        with self.assertRaisesRegex(ValueError, "weights_binding_sha256"):
            quantitative_compare.build_report(rows, seed=7, bootstrap_samples=20)

    def test_writer_creates_machine_report_and_human_readable_report(self):
        rows = [_row("a", "g1", "我去学校。", "我明天去学校。")]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report"
            quantitative_compare.write_report(output, quantitative_compare.build_report(rows, seed=7, bootstrap_samples=20))

            self.assertTrue((output / "report.json").is_file())
            markdown = (output / "report.md").read_text(encoding="utf-8")
            self.assertIn("synthetic_teacher_reference", markdown)
            self.assertIn("不能据此证明人工语义提升", markdown)


if __name__ == "__main__":
    unittest.main()
