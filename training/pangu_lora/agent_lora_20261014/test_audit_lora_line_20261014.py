import json
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

try:
    from audit_lora_line_20261014 import build_audit_result, _default_paths
except ModuleNotFoundError as exc:  # Keep the first TDD failure actionable.
    build_audit_result = None
    _default_paths = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class AuditLoraLineTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            dir=str(MODULE_DIR), prefix="test_audit_tmp_"
        )
        self.root = Path(self.temp_dir.name)

        _write_json(
            self.root / "run_manifest.json",
            {
                "source_type_counts": {"synthetic_text_only": 3},
                "evidence_level": "synthetic_teacher_data_only",
                "human_acceptance": False,
                "production_acceptance": False,
                "semantic_improvement_established_by_training": False,
            },
        )
        _write_json(
            self.root / "cuda_complete.json",
            {
                "status": "complete",
                "n": 100,
                "arms": {
                    "base_bf16": {
                        "peak_allocated_mib": 10.0,
                        "peak_reserved_mib": 20.0,
                        "metrics": {
                            "strict_protocol_valid": 0,
                            "generate_ms_median": 30.0,
                        },
                    },
                    "adapter_bf16": {
                        "peak_allocated_mib": 11.0,
                        "peak_reserved_mib": 21.0,
                        "metrics": {
                            "strict_protocol_valid": 100,
                            "generate_ms_median": 12.0,
                        },
                    },
                },
            },
        )
        _write_json(
            self.root / "paired_report.json",
            {
                "evidence": {
                    "level": "synthetic_teacher_reference",
                    "semantic_improvement_claim_allowed": False,
                },
                "n": 3,
                "arms": {},
            },
        )
        _write_json(
            self.root / "environment.json",
            {
                "name": "RTX 4060 Laptop GPU",
                "cuda": "12.8",
                "peft": "0.20.0",
            },
        )
        _write_json(
            self.root / "holdout_gate.json",
            {
                "readiness": "missing_fresh_human_holdout",
                "semantic_improvement_claim_allowed": False,
                "blocking_reasons": [
                    "fresh_human_holdout_missing",
                    "human_blind_scores_missing",
                    "paired_predictions_missing",
                ],
            },
        )
        _write_jsonl(
            self.root / "real_tfnet100.jsonl",
            [
                {
                    "real_tfnet_prediction": True,
                    "human_review": "PENDING",
                    "source_type": "actual_board_tfnet_prediction",
                    "input_sha256": f"input-{index}",
                    "video_id": f"video-{index}",
                }
                for index in range(100)
            ],
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _build(self):
        if build_audit_result is None:
            self.fail(f"audit module is not available yet: {_IMPORT_ERROR}")
        return build_audit_result(
            run_manifest_path=self.root / "run_manifest.json",
            cuda_audit_path=self.root / "cuda_complete.json",
            paired_report_path=self.root / "paired_report.json",
            holdout_gate_path=self.root / "holdout_gate.json",
            real_tfnet_path=self.root / "real_tfnet100.jsonl",
            environment_path=self.root / "environment.json",
        )

    def test_missing_fresh_holdout_blocks_semantic_claim(self):
        result = self._build()
        self.assertFalse(result["claims"]["semantic_improvement_claim_allowed"])
        self.assertEqual(
            result["fresh_holdout_gate"]["readiness"],
            "missing_fresh_human_holdout",
        )
        self.assertTrue(
            {
                "fresh_human_holdout_missing",
                "human_blind_scores_missing",
                "paired_predictions_missing",
            }.issubset(set(result["claims"]["blocking_reasons"]))
        )

    def test_real_tfnet_rows_are_reusable_but_exposed_and_not_human_holdout(self):
        result = self._build()
        self.assertTrue(result["real_tfnet"]["reusable_exposed_tfnet_output"])
        self.assertFalse(result["real_tfnet"]["fresh_human_holdout_eligible"])
        self.assertEqual(result["real_tfnet"]["rows"], 100)
        self.assertEqual(result["real_tfnet"]["unique_input_sha256"], 100)
        self.assertEqual(result["real_tfnet"]["human_review_counts"], {"PENDING": 100})

    def test_synthetic_training_evidence_never_unlocks_semantic_claim(self):
        result = self._build()
        self.assertFalse(result["synthetic_data"]["semantic_training_evidence"])
        self.assertFalse(result["claims"]["semantic_improvement_claim_allowed"])
        self.assertEqual(
            result["synthetic_data"]["evidence_level"],
            "synthetic_teacher_data_only",
        )

    def test_default_inputs_resolve_under_the_project_root(self):
        if _default_paths is None:
            self.fail(f"audit module is not available yet: {_IMPORT_ERROR}")
        defaults = _default_paths()
        self.assertEqual(
            defaults["output_dir"],
            Path(r".\reports\lora_agent_20261014"),
        )
        self.assertEqual(
            defaults["run_manifest"],
            Path(
                r".\training\pangu_lora\run_cuda_20261014_140614\pangu_lora_training_manifest.json"
            ),
        )

    def test_cuda_environment_is_preserved_in_the_audit(self):
        result = self._build()
        self.assertEqual(result["environment"]["name"], "RTX 4060 Laptop GPU")
        self.assertEqual(result["environment"]["cuda"], "12.8")
        self.assertEqual(result["cuda_evaluation"]["device"], "RTX 4060 Laptop GPU")


if __name__ == "__main__":
    unittest.main()
