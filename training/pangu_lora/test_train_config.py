from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from training.pangu_lora import train


class TrainingConfigTests(unittest.TestCase):
    def test_training_output_directory_is_idempotent_after_trainer_precreates_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "run"
            output_dir.mkdir()

            train._ensure_training_output_dir(output_dir)

            self.assertTrue(output_dir.is_dir())

    def test_default_config_has_a_stable_fingerprint_and_audit_fields(self):
        config = train.load_training_config(None)

        self.assertEqual(config["max_steps"], 100)
        self.assertEqual(config["lora_rank"], 8)
        self.assertTrue(config["bf16"])
        self.assertEqual(len(config["config_sha256"]), 64)

    def test_config_file_overrides_training_values_and_rejects_unknown_keys(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "training.json"
            path.write_text('{"max_steps": 3, "learning_rate": 0.0001}', encoding="utf-8")
            config = train.load_training_config(path)
            self.assertEqual(config["max_steps"], 3)
            self.assertEqual(config["learning_rate"], 0.0001)
            self.assertNotEqual(config["config_sha256"], train.load_training_config(None)["config_sha256"])

            path.write_text('{"not_a_training_option": true}', encoding="utf-8")
            with self.assertRaisesRegex(train.TrainingRefusal, "unknown"):
                train.load_training_config(path)

    def test_bf16_cannot_be_disabled_by_training_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "training.json"
            path.write_text('{"bf16": false}', encoding="utf-8")
            with self.assertRaisesRegex(train.TrainingRefusal, "bf16"):
                train.load_training_config(path)


if __name__ == "__main__":
    unittest.main()
