from __future__ import annotations

import json
import unittest

from training.pangu_lora import repackage_historical


class HistoricalRepackageTests(unittest.TestCase):
    def test_repackage_joins_prepared_rows_and_uses_receipt_hashes(self):
        prepared = [
            {
                "id": "LRW-0001",
                "split": "test",
                "group_id": "g1",
                "source_type": "synthetic_text_only",
                "prompt": '[unused9]系统：[unused10][unused9]用户：{"hypotheses":[{"id":0,"tokens":["明天"]}]}[unused10][unused9]助手：',
                "target": '{"a":"rewrite","h":0,"u":[],"t":"明天去学校。"}',
            }
        ]
        predictions = [
            {
                "id": "LRW-0001",
                "split": "test",
                "base": {"raw_output": "not json", "protocol_valid": False},
                "lora": {"raw_output": '{"a":"rewrite","h":0,"u":[],"t":"明天去学校。"}', "protocol_valid": True},
            }
        ]
        receipt = {
            "decode": {"do_sample": False, "num_beams": 1, "max_new_tokens": 64},
            "paths": {
                "official_model_weight": {"sha256": "1" * 64},
                "adapter": {"sha256": "2" * 64},
            },
            "output_dir": "historical-run",
        }

        rows = repackage_historical.build_paired_rows(prepared, predictions, receipt, split="test")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evidence_level"], "synthetic_teacher_reference")
        self.assertEqual(rows[0]["base"]["weights_binding_sha256"], "1" * 64)
        self.assertEqual(rows[0]["adapter"]["weights_binding_sha256"], "2" * 64)
        self.assertFalse(rows[0]["base"]["protocol_valid"])
        self.assertTrue(rows[0]["adapter"]["protocol_valid"])

    def test_repackage_rejects_prediction_split_or_id_mismatch(self):
        prepared = [{"id": "LRW-0001", "split": "test", "group_id": "g1", "source_type": "synthetic_text_only", "prompt": "x", "target": '{"a":"hold","h":null,"u":[],"t":""}'}]
        predictions = [{"id": "LRW-0001", "split": "train", "base": {"raw_output": "", "protocol_valid": False}, "lora": {"raw_output": "", "protocol_valid": False}}]
        receipt = {"decode": {}, "paths": {"official_model_weight": {"sha256": "1" * 64}, "adapter": {"sha256": "2" * 64}}, "output_dir": "run"}

        with self.assertRaisesRegex(ValueError, "split"):
            repackage_historical.build_paired_rows(prepared, predictions, receipt, split="test")


if __name__ == "__main__":
    unittest.main()
