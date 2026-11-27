"""Integrity tests for inference allowlisting and paired regression comparisons."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("precision_audit", Path(__file__).with_name("precision_audit_20261014.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditIntegrityTests(unittest.TestCase):
    def test_reference_and_alternative_candidates_cannot_enter_payload(self):
        row = {"gloss": ["我", "去", "学校"], "reference_zh": "Secret answer", "actual_candidates": ["Secret alternative"]}
        self.assertEqual(audit.input_payload(row), {"hypotheses": [{"id": 0, "tokens": row["gloss"]}]})
        self.assertEqual(audit.input_payload({"gloss": [], "reference_zh": "must not fill"}), {"hypotheses": []})

    def test_mismatched_pair_ids_are_fatal(self):
        with self.assertRaises(ValueError):
            audit.pair_comparison([{"id": "a"}], [{"id": "b"}])

    def test_changed_output_is_not_given_exact_match_credit(self):
        left = [{"id": "a", "content": "我去学校。", "new_token_ids": [1, 2]}]
        right = [{"id": "a", "content": "我不去学校。", "new_token_ids": [1, 3]}]
        result = audit.pair_comparison(left, right)
        self.assertEqual(result["token_ids_exact"], 0)
        self.assertEqual(result["content_exact"], 0)
        self.assertEqual(result["changed_ids"], ["a"])

    def test_group_hash_catches_reordering_but_retains_repetition(self):
        self.assertEqual(audit.token_group(["我", "去"]), audit.token_group(["去", "我"]))
        self.assertNotEqual(audit.token_group(["我", "去"]), audit.token_group(["我", "我", "去"]))

    def test_valid_json_with_wrong_hypothesis_or_fact_changing_keep_is_invalid(self):
        codec = audit.load_module("_test_native_codec", audit.SINGLE / "native_codec.py")
        row = {"gloss": ["我", "不", "去"]}
        wrong_id = '{"a":"rewrite","h":1,"u":[],"t":"我不去。"}'
        changed_keep = '{"a":"keep","h":0,"u":[],"t":"我去"}'
        valid = '{"a":"rewrite","h":0,"u":[],"t":"我不去。"}'
        self.assertIsNone(audit.parsed_output(codec, wrong_id, row))
        self.assertIsNone(audit.parsed_output(codec, changed_keep, row))
        self.assertEqual(audit.parsed_output(codec, valid, row)["t"], "我不去。")


if __name__ == "__main__":
    unittest.main()
