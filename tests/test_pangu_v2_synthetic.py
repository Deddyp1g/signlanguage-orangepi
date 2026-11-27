import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.pangu_lora.v2_synthetic import (  # noqa: E402
    audit_records,
    canonical_candidate_token_signatures,
    generate_records,
    load_v1_exclusion_signatures,
    safe_write_dataset,
)


class PanguV2SyntheticTests(unittest.TestCase):
    def _v1_files(self, root: Path) -> tuple[Path, Path]:
        test_path = root / "v1_test.jsonl"
        source_path = root / "v1_source.jsonl"
        test_path.write_text("", encoding="utf-8")
        source_path.write_text("", encoding="utf-8")
        return test_path, source_path

    def test_generation_is_deterministic_for_same_seed_and_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            left = generate_records(
                count=2400,
                seed="unit-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
            )
            right = generate_records(
                count=2400,
                seed="unit-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
            )
            self.assertEqual(left, right)
            self.assertEqual(
                hashlib.sha256(
                    "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in left).encode("utf-8")
                ).hexdigest(),
                hashlib.sha256(
                    "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in right).encode("utf-8")
                ).hexdigest(),
            )

    def test_records_have_v2_metadata_and_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=12,
                seed="contract-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            self.assertTrue(all(row["source_type"] == "synthetic_text_only" for row in records))
            self.assertTrue(all(row["review_status"] == "unreviewed" for row in records))
            self.assertTrue(all("v2" in row["source_id"].lower() for row in records))
            self.assertTrue(all(row["teacher_model"] == "gpt-5.6-luna-template-authoring" for row in records))
            self.assertTrue(all(row["teacher_reasoning_effort"] == "xhigh" for row in records))
            self.assertTrue(all(2 <= len(row["input"]["hypotheses"]) <= 4 for row in records))
            self.assertTrue(all(set(row["input"]["candidate_context"]) == {
                "score_source", "ranked_hypotheses", "margin_tier", "ambiguity_tags", "uncertain_spans"
            } for row in records))
            self.assertTrue(audit_records(records, coverage_target_count=None)["ok"])

    def test_generated_rows_pass_current_prep_gate_with_explicit_pilot_reviews(self):
        from training.pangu_lora.prep import source_row_sha256, validate_records

        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=4,
                seed="prep-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            row_hashes = [
                source_row_sha256(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                for row in records
            ]
            reviews = [
                {
                    "id": row["id"],
                    "decision": "approve",
                    "review_type": "independent_model_review",
                    "reviewer_model": "unit-reviewer",
                    "source_row_sha256": row_hash,
                }
                for row, row_hash in zip(records, row_hashes)
            ]
            result = validate_records(
                records,
                allow_synthetic=True,
                allow_model_reviewed=True,
                source_row_hashes=row_hashes,
                review_decisions=reviews,
            )
            self.assertEqual(result.rejected, ())
            self.assertEqual(len(result.accepted), len(records))

    def test_coverage_audit_passes_at_2400_and_rejects_missing_category(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=2400,
                seed="coverage-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
            )
            passing = audit_records(records)
            self.assertTrue(passing["ok"], passing)
            missing_entity = [
                row for row in records
                if "entity" not in row["input"]["candidate_context"]["ambiguity_tags"]
            ]
            rejected = audit_records(missing_entity)
            self.assertFalse(rejected["ok"])
            self.assertIn("entity", rejected["coverage"]["missing"]["ambiguity_tags"])

    def test_non_hold_multiset_rule_and_hold_conflict_rule_are_audited(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=24,
                seed="rule-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            non_hold = next(row for row in records if row["output"]["action"] != "hold")
            tampered_non_hold = copy.deepcopy(records)
            tampered_non_hold[records.index(non_hold)]["input"]["hypotheses"][1]["tokens"][-1] = "篡改事实"
            audit = audit_records(tampered_non_hold, coverage_target_count=None)
            self.assertFalse(audit["ok"])
            self.assertTrue(any(item["reason"] == "non_hold_multiset_mismatch" for item in audit["rejections"]))

            hold = next(row for row in records if row["output"]["action"] == "hold")
            tampered_hold = copy.deepcopy(records)
            hold_index = records.index(hold)
            tampered_hold[hold_index]["output"]["text"] = "不能猜测"
            audit = audit_records(tampered_hold, coverage_target_count=None)
            self.assertFalse(audit["ok"])
            self.assertTrue(any(item["reason"] == "hold_text_not_empty" for item in audit["rejections"]))

    def test_v1_ids_and_candidate_token_signatures_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_path, source_path = self._v1_files(root)
            initial = generate_records(
                count=8,
                seed="exclude-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            test_path.write_text(json.dumps({"id": initial[0]["id"]}) + "\n", encoding="utf-8")
            source_path.write_text(
                json.dumps({"id": "v1-source", "input": initial[1]["input"]}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            exclusions = load_v1_exclusion_signatures(test_path, source_path)
            self.assertIn(initial[0]["id"], exclusions.test_ids)
            self.assertTrue(exclusions.candidate_token_signatures)
            records = generate_records(
                count=8,
                seed="exclude-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            self.assertNotIn(initial[0]["id"], {row["id"] for row in records})
            self.assertTrue(all(
                not canonical_candidate_token_signatures(row["input"]) & exclusions.candidate_token_signatures
                for row in records
            ))
            audit = audit_records(records, v1_exclusion=exclusions, coverage_target_count=None)
            self.assertTrue(audit["ok"], audit)

    def test_duplicate_and_tampered_records_fail_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=8,
                seed="integrity-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            duplicate = records + [copy.deepcopy(records[0])]
            duplicate_audit = audit_records(duplicate, coverage_target_count=None)
            self.assertFalse(duplicate_audit["ok"])
            self.assertTrue(any(item["reason"] == "duplicate_id" for item in duplicate_audit["rejections"]))

            tampered = copy.deepcopy(records)
            tampered[0]["source_type"] = "human_reviewed"
            tampered_audit = audit_records(tampered, coverage_target_count=None)
            self.assertFalse(tampered_audit["ok"])
            self.assertTrue(any(item["reason"] == "source_type_invalid" for item in tampered_audit["rejections"]))

    def test_coverage_reports_groups_and_all_selected_rank_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=2400,
                seed="coverage-position-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
            )
            audit = audit_records(records)
            self.assertTrue(audit["ok"], audit)
            self.assertGreaterEqual(audit["group_count"], 80)
            self.assertTrue(all(audit["rank_position_counts"].get(position, 0) > 0 for position in range(4)))

    def test_audit_rejects_exact_output_schema_and_missing_selected_hypothesis(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=8,
                seed="output-schema-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            missing = copy.deepcopy(records)
            missing[0]["output"].pop("selected_hypothesis")
            missing_audit = audit_records(missing, coverage_target_count=None)
            self.assertFalse(missing_audit["ok"])
            self.assertTrue(any(item["reason"] == "output_fields_invalid" for item in missing_audit["rejections"]))

            extra = copy.deepcopy(records)
            extra[0]["output"]["unexpected"] = "reject"
            extra_audit = audit_records(extra, coverage_target_count=None)
            self.assertFalse(extra_audit["ok"])
            self.assertTrue(any(item["reason"] == "output_fields_invalid" for item in extra_audit["rejections"]))

    def test_audit_rejects_same_input_output_with_different_id(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=8,
                seed="canonical-duplicate-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            duplicate = copy.deepcopy(records[0])
            duplicate["id"] = "v2-different-id"
            audit = audit_records(records + [duplicate], coverage_target_count=None)
            self.assertFalse(audit["ok"])
            self.assertTrue(any(item["reason"] == "canonical_duplicate" for item in audit["rejections"]))

    def test_audit_strictly_checks_provenance_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=8,
                seed="provenance-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            tampered = copy.deepcopy(records)
            tampered[0]["source_id"] = "v1-source"
            audit = audit_records(tampered, coverage_target_count=None)
            self.assertFalse(audit["ok"])
            self.assertTrue(any(item["reason"] == "source_id_invalid" for item in audit["rejections"]))

    def test_audit_binds_record_seed_to_expected_seed_and_safe_write_rejects_mismatch(self):
        records = generate_records(
            count=8,
            seed="seed-a",
            v1_test_path=None,
            v1_source_path=None,
            test_only=True,
            coverage_target_count=None,
        )
        audit = audit_records(records, expected_seed="seed-b", coverage_target_count=None)
        self.assertFalse(audit["ok"])
        self.assertTrue(any(item["reason"] == "seed_invalid" for item in audit["rejections"]))

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                safe_write_dataset(
                    records,
                    Path(directory) / "seed-mismatch",
                    seed="seed-b",
                    test_only=True,
                    coverage_target_count=None,
                )

    def test_audit_rejects_missing_or_extra_top_level_record_fields(self):
        records = generate_records(
            count=8,
            seed="record-fields-seed",
            v1_test_path=None,
            v1_source_path=None,
            test_only=True,
            coverage_target_count=None,
        )
        missing = copy.deepcopy(records)
        missing[0].pop("review_status")
        missing_audit = audit_records(missing, coverage_target_count=None)
        self.assertFalse(missing_audit["ok"])
        self.assertTrue(any(item["reason"] == "record_fields_invalid" for item in missing_audit["rejections"]))

        extra = copy.deepcopy(records)
        extra[0]["unexpected"] = "reject"
        extra_audit = audit_records(extra, coverage_target_count=None)
        self.assertFalse(extra_audit["ok"])
        self.assertTrue(any(item["reason"] == "record_fields_invalid" for item in extra_audit["rejections"]))

    def test_audit_binds_group_batch_and_tag_to_attempt(self):
        records = generate_records(
            count=8,
            seed="group-binding-seed",
            v1_test_path=None,
            v1_source_path=None,
            test_only=True,
            coverage_target_count=None,
        )
        wrong_batch = copy.deepcopy(records)
        wrong_batch[1]["group_id"] = "v2-entity-batch-9999"
        wrong_batch_audit = audit_records(wrong_batch, coverage_target_count=None)
        self.assertFalse(wrong_batch_audit["ok"])
        self.assertTrue(any(item["reason"] == "group_id_invalid" for item in wrong_batch_audit["rejections"]))

        wrong_tag = copy.deepcopy(records)
        wrong_tag[0]["group_id"] = "v2-entity-batch-0000"
        wrong_tag_audit = audit_records(wrong_tag, coverage_target_count=None)
        self.assertFalse(wrong_tag_audit["ok"])
        self.assertTrue(any(item["reason"] == "group_id_invalid" for item in wrong_tag_audit["rejections"]))

    def test_public_generation_defaults_fail_closed_and_test_only_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "coverage|count"):
            generate_records(count=8, seed="implicit-small-fixture")

        with self.assertRaisesRegex(ValueError, "v1"):
            generate_records(
                count=2400,
                seed="missing-v1-fixture",
                v1_test_path=None,
                v1_source_path=None,
            )

        records = generate_records(
            count=8,
            seed="explicit-small-fixture",
            v1_test_path=None,
            v1_source_path=None,
            test_only=True,
            coverage_target_count=None,
        )
        self.assertTrue(audit_records(records, coverage_target_count=None)["ok"])

    def test_coverage_rejects_insufficient_group_and_rank_position_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            test_path, source_path = self._v1_files(Path(directory))
            records = generate_records(
                count=2400,
                seed="coverage-threshold-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
            )
            audit = audit_records(records[:100])
            self.assertFalse(audit["ok"])
            self.assertTrue(audit["coverage"]["missing"]["group_count"])
            self.assertTrue(audit["coverage"]["missing"]["rank_positions"])

    def test_cli_help_and_default_dry_run_do_not_write(self):
        help_result = subprocess.run(
            [sys.executable, "-m", "training.pangu_lora.v2_synthetic", "--help"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--write", help_result.stdout)
        self.assertIn("dry-run", help_result.stdout.lower())

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "dry-run-output"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "training.pangu_lora.v2_synthetic",
                    "--count",
                    "2400",
                    "--seed",
                    "cli-dry-run",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output_dir.exists())

    def test_write_audits_before_creating_directory_and_accepts_explicit_f_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_path, source_path = self._v1_files(root)
            output_dir = root / "audit-failure-output"
            with self.assertRaises(ValueError):
                safe_write_dataset(
                    [{"id": "invalid"}],
                    output_dir,
                    seed="audit-first",
                    v1_test_path=test_path,
                    v1_source_path=source_path,
                    test_only=True,
                    coverage_target_count=None,
                )
            self.assertFalse(output_dir.exists())

            existing_empty = root / "existing-empty"
            existing_empty.mkdir()
            with self.assertRaises(FileExistsError):
                safe_write_dataset(
                    generate_records(
                        count=8,
                        seed="existing-empty",
                        v1_test_path=test_path,
                        v1_source_path=source_path,
                        test_only=True,
                        coverage_target_count=None,
                    ),
                    existing_empty,
                    seed="existing-empty",
                    v1_test_path=test_path,
                    v1_source_path=source_path,
                    test_only=True,
                    coverage_target_count=None,
                )

        explicit_f_target = ROOT / ".v2-explicit-f-target-audit-only"
        if explicit_f_target.exists():
            self.fail(f"unexpected leftover target: {explicit_f_target}")
        with self.assertRaises(ValueError):
            safe_write_dataset(
                [{"id": "invalid"}],
                explicit_f_target,
                seed="explicit-f-target",
                test_only=True,
                coverage_target_count=None,
            )
        self.assertFalse(explicit_f_target.exists())

    def test_safe_write_is_allowlisted_and_refuses_nonempty_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test_path, source_path = self._v1_files(root)
            records = generate_records(
                count=8,
                seed="write-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            output_dir = root / "output"
            manifest = safe_write_dataset(
                records,
                output_dir,
                seed="write-seed",
                v1_test_path=test_path,
                v1_source_path=source_path,
                test_only=True,
                coverage_target_count=None,
            )
            self.assertEqual(set(path.name for path in output_dir.iterdir()), {
                "teacher_outputs.jsonl", "generation_manifest.json", "teacher_prompt.md"
            })
            self.assertEqual(manifest["v1_test_file_sha256"], hashlib.sha256(test_path.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                safe_write_dataset(
                    records,
                    output_dir,
                    seed="write-seed",
                    v1_test_path=test_path,
                    v1_source_path=source_path,
                    test_only=True,
                    coverage_target_count=None,
                )

    def test_cli_write_accepts_explicit_f_target_and_only_writes_fixed_files(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            output_dir = Path(directory) / "v2-output"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "training.pangu_lora.v2_synthetic",
                    "--count",
                    "2400",
                    "--seed",
                    "cli-write",
                    "--output-dir",
                    str(output_dir),
                    "--write",
                ],
                cwd=str(ROOT), capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {"teacher_outputs.jsonl", "generation_manifest.json", "teacher_prompt.md"},
            )

    def test_write_failure_removes_staging_and_never_publishes_partial_directory(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            root = Path(directory)
            output_dir = root / "atomic-output"
            records = generate_records(
                count=8,
                seed="atomic-seed",
                test_only=True,
                coverage_target_count=None,
            )
            original_open = Path.open

            def fail_manifest_open(path, *args, **kwargs):
                if path.name == "generation_manifest.json":
                    raise OSError("simulated manifest write failure")
                return original_open(path, *args, **kwargs)

            with patch.object(Path, "open", new=fail_manifest_open):
                with self.assertRaisesRegex(OSError, "simulated manifest write failure"):
                    safe_write_dataset(
                        records,
                        output_dir,
                        seed="atomic-seed",
                        test_only=True,
                        coverage_target_count=None,
                    )
            self.assertFalse(output_dir.exists())
            self.assertEqual(list(root.glob(".atomic-output.staging-*")), [])

    def test_import_does_not_load_forbidden_model_or_network_modules(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys; import training.pangu_lora.v2_synthetic; "
            "assert not ({'torch','transformers','requests','httpx'} & set(sys.modules))"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
