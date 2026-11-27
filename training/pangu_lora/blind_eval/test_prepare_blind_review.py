from __future__ import annotations

import importlib.util
from contextlib import redirect_stderr, redirect_stdout
import json
from io import StringIO
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("prepare_blind_review.py")
if SCRIPT.is_file():
    spec = importlib.util.spec_from_file_location("prepare_blind_review", SCRIPT)
    prepare_blind_review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare_blind_review)
else:
    prepare_blind_review = None


def sha(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def fixture():
    case = {
        "case_id": "fresh-001",
        "review_media_ref": "private://clip-001",
        "video_sha256": sha("clip-001"),
        "group_id": "signer-session-01",
        "tfnet_gloss": ["我", "明天", "去", "学校"],
        "tfnet_candidates": [
            {"rank": 0, "gloss": ["我", "明天", "去", "学校"], "score": -1.2, "score_kind": "ctc_log_score"}
        ],
        "reference_zh": "我明天去学校。",
        "reference_source": "independent_human_video_review",
        "reference_annotator_ids": ["expert-a", "expert-b"],
        "reference_adjudicator_id": "expert-c",
        "reference_adjudicated": True,
        "holdout_lock_sha256": sha("holdout-lock"),
        "overlap_audit_sha256": sha("overlap-audit"),
        "train_dev_overlap_count": 0,
        "previously_exposed": False,
    }
    rows = []
    for arm, raw, weight in (
        ("base_bf16", "base says: 我明天去学校。", "base-weights"),
        ("adapter_bf16", '{"a":"rewrite","h":0,"u":[],"t":"我明天去学校。"}', "adapter-weights"),
    ):
        rows.append(
            {
                "case_id": case["case_id"],
                "arm": arm,
                "raw_output": raw,
                "protocol_valid": arm == "adapter_bf16",
                "input_sha256": sha("same-prompt-input"),
                "prompt_sha256": sha("same-prompt"),
                "decode_policy_sha256": sha("same-decode"),
                "weights_binding_sha256": sha(weight),
                "run_id": f"{arm}-fresh-run",
            }
        )
    return [case], rows


class BlindReviewPreparationTests(unittest.TestCase):
    def require_implementation(self):
        self.assertIsNotNone(
            prepare_blind_review,
            "prepare_blind_review.py is required to create review packets",
        )

    def test_seeded_packet_hides_system_identity_and_key_restores_pair(self):
        self.require_implementation()
        cases, predictions = fixture()

        packet, key, receipt = prepare_blind_review.build_review_bundle(cases, predictions, seed=2, min_cases=1)

        self.assertEqual(len(packet), 1)
        self.assertEqual(packet[0]["left_output"], '{"a":"rewrite","h":0,"u":[],"t":"我明天去学校。"}')
        self.assertEqual(packet[0]["right_output"], "base says: 我明天去学校。")
        self.assertNotIn("case_id", packet[0])
        self.assertNotIn("arm", packet[0])
        self.assertNotIn("protocol_valid", packet[0])
        self.assertEqual(key[0]["left_arm"], "adapter_bf16")
        self.assertEqual(key[0]["right_arm"], "base_bf16")
        self.assertEqual(receipt["n"], 1)
        self.assertEqual(receipt["randomization_seed"], 2)

    def test_default_gate_rejects_a_holdout_smaller_than_one_hundred(self):
        self.require_implementation()
        cases, predictions = fixture()

        with self.assertRaisesRegex(ValueError, "at least 100 cases"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1)

    def test_cli_does_not_allow_lowering_the_one_hundred_case_gate(self):
        self.require_implementation()
        cases, predictions = fixture()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cases_file = root / "cases.jsonl"
            predictions_file = root / "predictions.jsonl"
            output = root / "review"
            cases_file.write_text(json.dumps(cases[0], ensure_ascii=False) + "\n", encoding="utf-8")
            predictions_file.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
                encoding="utf-8",
            )
            stderr = StringIO()
            with redirect_stderr(stderr), redirect_stdout(StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    prepare_blind_review.main([
                        "--cases", str(cases_file),
                        "--predictions", str(predictions_file),
                        "--output", str(output),
                        "--seed", "1",
                    ])

            self.assertEqual(raised.exception.code, 2)
            self.assertIn("at least 100 cases", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_same_seed_repeats_packet_and_different_seed_changes_side_assignment(self):
        self.require_implementation()
        cases, predictions = fixture()

        first = prepare_blind_review.build_review_bundle(cases, predictions, seed=2, min_cases=1)
        repeated = prepare_blind_review.build_review_bundle(cases, predictions, seed=2, min_cases=1)
        other = prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

        self.assertEqual(first, repeated)
        self.assertNotEqual(first[1][0]["left_arm"], other[1][0]["left_arm"])

    def test_rejects_exposed_or_unadjudicated_cases(self):
        self.require_implementation()
        cases, predictions = fixture()
        cases[0]["previously_exposed"] = True
        with self.assertRaisesRegex(ValueError, "previously_exposed"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

        cases, predictions = fixture()
        cases[0]["reference_annotator_ids"] = ["expert-a", "expert-a"]
        with self.assertRaisesRegex(ValueError, "distinct human annotators"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

    def test_rejects_mismatched_inputs_or_decode_contract(self):
        self.require_implementation()
        cases, predictions = fixture()
        predictions[1]["input_sha256"] = sha("different-input")
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

        cases, predictions = fixture()
        predictions[1]["decode_policy_sha256"] = sha("different-decode")
        with self.assertRaisesRegex(ValueError, "decode_policy_sha256"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

    def test_rejects_cases_bound_to_different_holdout_locks(self):
        self.require_implementation()
        cases, predictions = fixture()
        second_case = dict(cases[0])
        second_case.update(
            case_id="fresh-002",
            review_media_ref="private://clip-002",
            video_sha256=sha("clip-002"),
            holdout_lock_sha256=sha("different-lock"),
        )
        cases.append(second_case)
        for row in predictions[:2]:
            second_prediction = dict(row)
            second_prediction["case_id"] = "fresh-002"
            second_prediction["input_sha256"] = sha("second-prompt-input")
            predictions.append(second_prediction)

        with self.assertRaisesRegex(ValueError, "holdout_lock_sha256"):
            prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

    def test_refuses_to_overwrite_existing_review_artifacts(self):
        self.require_implementation()
        cases, predictions = fixture()
        packet, key, receipt = prepare_blind_review.build_review_bundle(cases, predictions, seed=1, min_cases=1)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "review"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                prepare_blind_review.write_review_bundle(output, packet, key, receipt)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["keep.txt"])

    def test_writes_separate_packet_key_and_hashed_receipt(self):
        self.require_implementation()
        cases, predictions = fixture()
        packet, key, receipt = prepare_blind_review.build_review_bundle(cases, predictions, seed=2, min_cases=1)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "review"
            prepare_blind_review.write_review_bundle(output, packet, key, receipt)
            public_row = json.loads((output / "review_packet.jsonl").read_text(encoding="utf-8"))
            private_row = json.loads((output / "private_review_key.jsonl").read_text(encoding="utf-8"))
            stored_receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
            annotation_lines = (output / "annotations.template.csv").read_text(encoding="utf-8-sig").splitlines()

            self.assertEqual(public_row["blind_id"], private_row["blind_id"])
            self.assertNotIn("left_arm", public_row)
            self.assertEqual(private_row["left_arm"], "adapter_bf16")
            self.assertEqual(stored_receipt["n"], 1)
            self.assertEqual(len(annotation_lines), 2)
            self.assertTrue(stored_receipt["review_packet_sha256"])


if __name__ == "__main__":
    unittest.main()
