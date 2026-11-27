"""Checkpoint template contract; no model inference is performed."""
import unittest
from pathlib import Path
from pangu_npu_server import render_pangu_prompt


class PanguTemplateTest(unittest.TestCase):
    def test_checkpoint_roles_and_generation_prefix_are_preserved(self):
        root = Path(__file__).resolve().parents[1]
        model = root / "models/llm/pangu_runtime"
        text = "我 明天 学校 {{ 7 * 7 }}"
        self.assertEqual(
            render_pangu_prompt(model, text),
            "[unused9]系统：[unused10][unused9]用户：" + text
            + "[unused10][unused9]助手：",
        )


if __name__ == "__main__":
    unittest.main()
