import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from holdout_gate import audit_holdout


def _sha(fill: str) -> str:
    return hashlib.sha256(fill.encode("utf-8")).hexdigest()


def _case(case_id: str, *, human: bool, fresh: bool = True, overlap: int = 0) -> dict:
    return {
        "case_id": case_id,
        "review_media_ref": f"media/{case_id}.mp4",
        "video_sha256": _sha(case_id.replace("-", "") or "a"),
        "group_id": "g1",
        "tfnet_gloss": ["测试"],
        "tfnet_candidates": [{"rank": 0, "gloss": ["测试"], "score": 1.0, "score_kind": "fixture"}],
        "reference_zh": "测试。",
        "reference_source": "independent_human_video_review" if human else "synthetic_teacher",
        "reference_annotator_ids": ["r1", "r2"] if human else [],
        "reference_adjudicator_id": "r3" if human else "",
        "reference_adjudicated": human,
        "holdout_lock_sha256": _sha("h"),
        "overlap_audit_sha256": _sha("o"),
        "train_dev_overlap_count": overlap,
        "previously_exposed": not fresh,
    }


def _prediction(case_id: str, arm: str) -> dict:
    return {
        "case_id": case_id,
        "arm": arm,
        "raw_output": "{}",
        "protocol_valid": True,
        "input_sha256": _sha("i"),
        "prompt_sha256": _sha("p"),
        "decode_policy_sha256": _sha("d"),
        "weights_binding_sha256": _sha("b" if arm == "base_bf16" else "a"),
        "run_id": "fixture-run",
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class HoldoutGateTests(unittest.TestCase):
    def test_missing_fresh_holdout_blocks_semantic_claim(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            result = audit_holdout(Path(temp) / "missing-cases.jsonl", Path(temp) / "missing-predictions.jsonl")
        self.assertFalse(result["semantic_improvement_claim_allowed"])
        self.assertIn("fresh_human_holdout_missing", result["blocking_reasons"])

    def test_synthetic_reference_is_never_treated_as_human_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = root / "cases.jsonl"
            predictions = root / "predictions.jsonl"
            rows = [_case(f"case-{index:03d}", human=False) for index in range(100)]
            _write_jsonl(cases, rows)
            _write_jsonl(predictions, [item for row in rows for item in (_prediction(row["case_id"], "base_bf16"), _prediction(row["case_id"], "adapter_bf16"))])
            result = audit_holdout(cases, predictions)
        self.assertFalse(result["semantic_improvement_claim_allowed"])
        self.assertIn("human_reference_not_adjudicated", result["blocking_reasons"])

    def test_adjudicated_holdout_is_only_ready_for_blind_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = root / "cases.jsonl"
            predictions = root / "predictions.jsonl"
            rows = [_case(f"case-{index:03d}", human=True) for index in range(100)]
            _write_jsonl(cases, rows)
            _write_jsonl(predictions, [item for row in rows for item in (_prediction(row["case_id"], "base_bf16"), _prediction(row["case_id"], "adapter_bf16"))])
            result = audit_holdout(cases, predictions)
        self.assertFalse(result["semantic_improvement_claim_allowed"])
        self.assertEqual(result["readiness"], "ready_for_blind_review")
        self.assertIn("human_blind_scores_missing", result["blocking_reasons"])


if __name__ == "__main__":
    unittest.main()
