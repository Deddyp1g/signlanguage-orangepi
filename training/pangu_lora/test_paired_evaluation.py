from __future__ import annotations

import unittest

from training.pangu_lora import paired_evaluation


class PairedEvaluationTests(unittest.TestCase):
    def test_pair_record_hashes_identical_prompt_contract_and_derives_protected_tokens(self):
        row = {
            "id": "LRW-1",
            "group_id": "daily_life_01",
            "source_type": "synthetic_text_only",
            "prompt": '[unused9]系统：[unused10][unused9]用户：{"hypotheses":[{"id":0,"tokens":["明天","8点","不去","学校"]}]}[unused10][unused9]助手：',
            "target": '{"a":"rewrite","h":0,"u":[],"t":"明天8点不去学校。"}',
        }

        paired = paired_evaluation.build_pair_record(
            row,
            base_output='{"a":"rewrite","h":0,"u":[],"t":"明天去学校。"}',
            adapter_output='{"a":"rewrite","h":0,"u":[],"t":"明天8点不去学校。"}',
            base_binding="1" * 64,
            adapter_binding="2" * 64,
            prompt_template_sha256="3" * 64,
            decode_policy_sha256="4" * 64,
            evidence_level="synthetic_teacher_reference",
            run_id="unit-test-run",
        )

        self.assertEqual(paired["hypothesis_count"], 1)
        self.assertEqual(paired["reference_zh"], "明天8点不去学校。")
        self.assertEqual(paired["protected_tokens"], {"number": ["8点"], "negation": ["不去"]})
        self.assertTrue(paired["base"]["protocol_valid"])
        self.assertTrue(paired["adapter"]["protocol_valid"])
        self.assertNotEqual(paired["base"]["weights_binding_sha256"], paired["adapter"]["weights_binding_sha256"])
        self.assertEqual(len(paired["input_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
