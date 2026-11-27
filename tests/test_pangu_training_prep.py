import json
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.pangu_lora.prep import (  # noqa: E402
    KNOWN_MODELING_SHA256,
    TrainingDataRefusal,
    adapt_modeling_source,
    build_prompt,
    compact_target,
    copy_cuda_source,
    deterministic_group_split,
    load_jsonl_with_fingerprints,
    near_duplicate_report,
    prepare_records,
    source_row_sha256,
    validate_records,
    verify_prepared_directory,
    write_preparation,
)
from training.pangu_lora.train import (  # noqa: E402
    TrainingRefusal,
    _check_tokenizer,
    _check_tokenizer_files,
    _require_module,
    _tokenize_examples,
    enforce_execute_preconditions,
    _verify_source_copy_integrity,
)


def teacher_record(
    record_id="r-1",
    *,
    group_id="g-1",
    source_type="teacher_reviewed",
    review_status="approved",
    input_value=None,
    output=None,
):
    return {
        "id": record_id,
        "input": input_value if input_value is not None else {"text": "用户问题"},
        "output": output
        if output is not None
        else {"action": "keep", "text": "可保留答案", "unresolved_indices": []},
        "source_type": source_type,
        "source_id": "source-1",
        "group_id": group_id,
        "teacher_model": "gpt-5.6-luna",
        "review_status": review_status,
    }


def synthetic_text_only_record(record_id="synthetic-1"):
    row = teacher_record(record_id, source_type="synthetic_text_only", review_status="unreviewed")
    row["input"] = {"tokens": ["我", "今天", "出门"]}
    return row


def v2_record(record_id="v2-1", *, output=None):
    return teacher_record(
        record_id,
        input_value={
            "hypotheses": [
                {"id": 0, "tokens": ["我", "明天", "去", "学校"]},
                {"id": 1, "tokens": ["明天", "我", "去", "学校"]},
            ],
            "candidate_context": {
                "score_source": "synthetic_nonprobabilistic",
                "ranked_hypotheses": [0, 1],
                "margin_tier": "close",
                "ambiguity_tags": [],
                "uncertain_spans": [],
            },
        },
        output=output
        if output is not None
        else {
            "action": "rewrite",
            "selected_hypothesis": 1,
            "text": "明天我去学校。",
            "unresolved_indices": [],
        },
    )


class PanguTrainingPrepTests(unittest.TestCase):
    def test_copy_cuda_source_writes_text_without_path_write_text_newline_argument(self):
        official = ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1"
        original_write_text = Path.write_text

        def reject_newline_argument(path, data, *args, **kwargs):
            if "newline" in kwargs:
                raise AssertionError("Path.write_text 不应接收 newline 参数")
            return original_write_text(path, data, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "copy"
            Path.write_text = reject_newline_argument
            try:
                manifest = copy_cuda_source(official, destination)
            finally:
                Path.write_text = original_write_text
            self.assertEqual(manifest["copied_files"], [
                "configuration_openpangu_dense.py",
                "modeling_openpangu_dense.py",
            ])

    def test_unreviewed_unknown_source_and_missing_group_are_rejected(self):
        result = validate_records(
            [
                teacher_record("unreviewed", review_status="unreviewed"),
                teacher_record("unknown", source_type="mystery"),
                {**teacher_record("missing-group"), "group_id": ""},
            ]
        )

        self.assertEqual(result.accepted, ())
        reasons = {item.reason for item in result.rejected}
        self.assertIn("review_status_not_approved", reasons)
        self.assertIn("source_type_not_allowed", reasons)
        self.assertIn("group_id_missing", reasons)
        self.assertFalse(result.gate_approved)

    def test_duplicate_ids_reject_all_colliding_rows(self):
        result = validate_records([teacher_record("same"), teacher_record("same")])

        self.assertEqual(result.accepted, ())
        self.assertEqual({item.reason for item in result.rejected}, {"duplicate_id"})

    def test_two_hypotheses_require_verifiable_selection(self):
        input_value = {
            "hypotheses": [
                {"id": 0, "text": "候选 A"},
                {"id": 1, "text": "候选 B"},
            ]
        }
        missing = validate_records([teacher_record("missing", input_value=input_value)])
        self.assertEqual(missing.accepted, ())
        self.assertEqual(missing.rejected[0].reason, "selected_hypothesis_required")

        selected = validate_records(
            [
                teacher_record(
                    "selected",
                    input_value={**input_value, "selected_hypothesis": 1},
                    output={
                        "action": "rewrite",
                        "text": "只保留教师明确给出的文本",
                        "unresolved_indices": [3],
                    },
                )
            ]
        )
        self.assertEqual(len(selected.accepted), 1)
        self.assertEqual(json.loads(selected.accepted[0].target), {
            "a": "rewrite",
            "h": 1,
            "u": [3],
            "t": "只保留教师明确给出的文本",
        })
        self.assertNotIn("候选 A", selected.accepted[0].target)

    def test_v2_target_uses_output_selected_hypothesis_for_non_top1_choice(self):
        result = validate_records([v2_record("v2-non-top1")])

        self.assertEqual(len(result.accepted), 1)
        prepared = result.accepted[0]
        self.assertEqual(json.loads(prepared.target), {
            "a": "rewrite",
            "h": 1,
            "u": [],
            "t": "明天我去学校。",
        })
        self.assertNotIn("selected_hypothesis", prepared.prompt)

    def test_v2_hypotheses_require_tokens_instead_of_text(self):
        row = v2_record("v2-text-hypothesis")
        row["input"]["hypotheses"][1] = {"id": 1, "text": "明天我去学校"}

        result = validate_records([row])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "hypothesis_tokens_required")

    def test_v2_non_hold_requires_identical_candidate_token_multisets(self):
        row = v2_record("v2-different-multiset")
        row["input"]["hypotheses"][1]["tokens"] = ["明天", "我", "去", "公园"]

        result = validate_records([row])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "output_invalid")

    def test_v2_hold_with_candidate_and_valid_unresolved_indices_allows_multiset_difference(self):
        row = v2_record(
            "v2-hold-candidate",
            output={
                "action": "hold",
                "selected_hypothesis": 1,
                "text": "",
                "unresolved_indices": [3],
            },
        )
        row["input"]["hypotheses"][1]["tokens"] = ["明天", "我", "去", "公园"]

        result = validate_records([row])

        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(json.loads(result.accepted[0].target), {
            "a": "hold",
            "h": 1,
            "u": [3],
            "t": "",
        })

    def test_v2_hold_null_is_valid_and_maps_to_json_null(self):
        result = validate_records([
            v2_record(
                "v2-hold-null",
                output={
                    "action": "hold",
                    "selected_hypothesis": None,
                    "text": "",
                    "unresolved_indices": [],
                },
            )
        ])

        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(json.loads(result.accepted[0].target), {
            "a": "hold",
            "h": None,
            "u": [],
            "t": "",
        })

    def test_v2_input_selected_hypothesis_cannot_coexist_with_candidate_context(self):
        row = v2_record("v2-input-label")
        row["input"]["selected_hypothesis"] = 0

        result = validate_records([row])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "input_structure_ambiguous")

    def test_v2_candidate_context_rejects_unknown_fields_non_permutation_and_bad_uncertainty(self):
        malformed_rows = []

        unknown_field = v2_record("v2-unknown-context")
        unknown_field["input"]["candidate_context"]["unexpected"] = "must reject"
        malformed_rows.append(unknown_field)

        non_permutation = v2_record("v2-ranked-not-permutation")
        non_permutation["input"]["candidate_context"]["ranked_hypotheses"] = [0, 0]
        malformed_rows.append(non_permutation)

        out_of_range = v2_record("v2-uncertainty-out-of-range")
        out_of_range["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 1, "indices": [4]},
        ]
        malformed_rows.append(out_of_range)

        result = validate_records(malformed_rows)

        self.assertEqual(result.accepted, ())
        self.assertEqual(len(result.rejected), 3)

    def test_v2_candidate_context_rejects_missing_and_invalid_exact_fields(self):
        malformed_rows = []

        missing_key = v2_record("v2-context-missing-key")
        missing_key["input"]["candidate_context"].pop("margin_tier")
        malformed_rows.append(missing_key)

        for index, score_source in enumerate(("probability", "ctc_log_score", 0)):
            row = v2_record(f"v2-invalid-score-{index}")
            row["input"]["candidate_context"]["score_source"] = score_source
            malformed_rows.append(row)

        invalid_margin = v2_record("v2-invalid-margin")
        invalid_margin["input"]["candidate_context"]["margin_tier"] = "medium"
        malformed_rows.append(invalid_margin)

        duplicate_tag = v2_record("v2-duplicate-tag")
        duplicate_tag["input"]["candidate_context"]["ambiguity_tags"] = ["entity", "entity"]
        malformed_rows.append(duplicate_tag)

        unknown_tag = v2_record("v2-unknown-tag")
        unknown_tag["input"]["candidate_context"]["ambiguity_tags"] = ["unsupported"]
        malformed_rows.append(unknown_tag)

        illegal_span_fields = v2_record("v2-illegal-span-fields")
        illegal_span_fields["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 0, "indices": [0], "secret": "reject"},
        ]
        malformed_rows.append(illegal_span_fields)

        unknown_span_id = v2_record("v2-unknown-span-id")
        unknown_span_id["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 9, "indices": [0]},
        ]
        malformed_rows.append(unknown_span_id)

        duplicate_span_index = v2_record("v2-duplicate-span-index")
        duplicate_span_index["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 0, "indices": [1, 1]},
        ]
        malformed_rows.append(duplicate_span_index)

        out_of_range_span_index = v2_record("v2-out-of-range-span-index")
        out_of_range_span_index["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 0, "indices": [4]},
        ]
        malformed_rows.append(out_of_range_span_index)

        result = validate_records(malformed_rows)

        self.assertEqual(result.accepted, ())
        self.assertEqual(len(result.rejected), len(malformed_rows))

    def test_v2_non_hold_null_target_is_rejected(self):
        result = validate_records([
            v2_record(
                "v2-rewrite-null",
                output={
                    "action": "rewrite",
                    "selected_hypothesis": None,
                    "text": "明天我去学校。",
                    "unresolved_indices": [],
                },
            )
        ])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "output_invalid")

    def test_tokens_only_input_is_wrapped_as_candidate_zero(self):
        result = validate_records([teacher_record("tokens", input_value={"tokens": [11, 12]})])

        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(json.loads(result.accepted[0].target)["h"], 0)
        self.assertIn('"id":0', result.accepted[0].prompt)

    def test_v1_and_v2_reject_whitespace_only_string_tokens(self):
        v1 = validate_records([
            teacher_record("v1-whitespace-token", input_value={"tokens": ["   "]})
        ])
        v2 = v2_record("v2-whitespace-token")
        v2["input"]["hypotheses"][0]["tokens"] = ["\t"]
        v2_result = validate_records([v2])

        self.assertEqual(v1.accepted, ())
        self.assertEqual(v1.rejected[0].reason, "input.tokens_invalid")
        self.assertEqual(v2_result.accepted, ())
        self.assertEqual(v2_result.rejected[0].reason, "hypothesis.tokens_invalid")

    def test_malformed_action_is_rejected_without_aborting_valid_batch_rows(self):
        malformed_list = teacher_record("malformed-action-list")
        malformed_list["output"]["action"] = []
        malformed_dict = teacher_record("malformed-action-dict")
        malformed_dict["output"]["action"] = {"action": "keep"}
        valid = teacher_record("valid-action")

        result = validate_records([malformed_list, valid, malformed_dict])

        self.assertEqual([row.id for row in result.accepted], ["valid-action"])
        self.assertEqual(
            [(item.record_id, item.reason) for item in result.rejected],
            [
                ("malformed-action-list", "output_invalid"),
                ("malformed-action-dict", "output_invalid"),
            ],
        )

    def test_compact_target_optional_annotation_does_not_relax_v1_none_rejection(self):
        annotation = inspect.signature(compact_target).parameters["hypothesis_id"].annotation

        self.assertEqual(annotation, "int | None")
        with self.assertRaises(TrainingDataRefusal):
            compact_target(
                {"action": "keep", "text": "答案", "unresolved_indices": []},
                hypothesis_id=None,
            )

    def test_v2_rejects_bool_candidate_and_ranked_ids(self):
        bool_candidate = v2_record("v2-bool-candidate")
        bool_candidate["input"]["hypotheses"][1]["id"] = True
        bool_rank = v2_record("v2-bool-ranked")
        bool_rank["input"]["candidate_context"]["ranked_hypotheses"] = [True, 1]

        result = validate_records([bool_candidate, bool_rank])

        self.assertEqual(result.accepted, ())
        self.assertEqual(len(result.rejected), 2)

    def test_v2_rejects_negative_uncertainty_indices(self):
        row = v2_record("v2-negative-uncertainty")
        row["input"]["candidate_context"]["uncertain_spans"] = [
            {"hypothesis_id": 0, "indices": [-1]},
        ]

        result = validate_records([row])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "candidate_context_invalid")

    def test_v2_non_hold_rejects_different_token_counts_with_same_token_set(self):
        row = v2_record("v2-count-different-multiset")
        row["input"]["hypotheses"][0]["tokens"] = ["我", "去", "去", "学校"]
        row["input"]["hypotheses"][1]["tokens"] = ["我", "去", "学校", "学校"]

        result = validate_records([row])

        self.assertEqual(result.accepted, ())
        self.assertEqual(result.rejected[0].reason, "output_invalid")

    def test_v2_hold_rejects_duplicate_or_out_of_range_unresolved_indices(self):
        duplicate = v2_record(
            "v2-hold-duplicate-unresolved",
            output={
                "action": "hold",
                "selected_hypothesis": 1,
                "text": "",
                "unresolved_indices": [1, 1],
            },
        )
        out_of_range = v2_record(
            "v2-hold-out-of-range-unresolved",
            output={
                "action": "hold",
                "selected_hypothesis": 1,
                "text": "",
                "unresolved_indices": [4],
            },
        )

        result = validate_records([duplicate, out_of_range])

        self.assertEqual(result.accepted, ())
        self.assertEqual({item.reason for item in result.rejected}, {"output_invalid"})

    def test_compact_target_maps_hold_without_dropping_it(self):
        target = compact_target(
            {"action": "hold", "text": "需要人工复核", "unresolved_indices": [2, 5]},
            hypothesis_id=0,
        )

        self.assertEqual(target, '{"a":"hold","h":0,"u":[2,5],"t":"需要人工复核"}')
        self.assertEqual(json.loads(target)["a"], "hold")

    def test_hold_with_empty_text_is_retained_for_unresolved_case(self):
        result = validate_records(
            [
                teacher_record(
                    "empty-hold",
                    output={"action": "hold", "text": "", "unresolved_indices": [0]},
                )
            ]
        )

        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(json.loads(result.accepted[0].target)["t"], "")

    def test_pangu_prompt_uses_existing_template_and_excludes_gold_fields(self):
        input_value = {
            "hypotheses": [{"id": 0, "text": "请判断这个回答"}],
            "selected_hypothesis": 0,
            "candidate_evidence": {
                "selected_hypothesis": 0,
                "facts": [{"hypothesis_id": 0, "text": "可供教师参考"}],
            },
        }

        prompt = build_prompt(input_value)

        self.assertTrue(prompt.startswith("[unused9]系统：[unused10]"))
        self.assertTrue(prompt.endswith("[unused9]助手："))
        self.assertIn("请判断这个回答", prompt)
        self.assertIn("可供教师参考", prompt)

    def test_review_only_fields_are_rejected_instead_of_filtered_into_prompt(self):
        for field in ("gold", "human_reference", "reviewer_notes"):
            result = validate_records(
                [teacher_record("review-only", input_value={"text": "x", field: "secret"})]
            )
            self.assertEqual(result.accepted, ())
            self.assertEqual(result.rejected[0].reason, "input_field_not_allowed")

    def test_nested_teacher_metadata_is_rejected_by_prompt_contract(self):
        with self.assertRaisesRegex(TrainingDataRefusal, "允许字段"):
            build_prompt(
                {
                    "hypotheses": [{"id": 0, "text": "候选"}],
                    "selected_hypothesis": 0,
                    "candidate_evidence": {
                        "selected_hypothesis": 0,
                        "facts": [{"hypothesis_id": 0, "text": "证据", "teacher": "秘密"}],
                    },
                }
            )

    def test_candidate_evidence_must_match_selected_and_cannot_protect_unselected(self):
        candidates = {
            "hypotheses": [
                {"id": 0, "text": "候选 A"},
                {"id": 1, "text": "候选 B"},
                ],
            "selected_hypothesis": 1,
        }
        contradictory = {
            **candidates,
            "candidate_evidence": {
                "selected_hypothesis": 0,
                "facts": [{"hypothesis_id": 0, "text": "只支持 A"}],
            },
        }
        unselected_fact = {
            **candidates,
            "candidate_evidence": {
                "selected_hypothesis": 1,
                "facts": [{"hypothesis_id": 0, "text": "保护事实来自 A"}],
            },
        }

        for input_value in (contradictory, unselected_fact):
            result = validate_records([teacher_record("evidence", input_value=input_value)])
            self.assertEqual(result.accepted, ())
            self.assertIn(result.rejected[0].reason, {
                "evidence_selected_mismatch",
                "evidence_unselected_hypothesis",
            })

    def test_200_unreviewed_teacher_outputs_are_not_auto_approved(self):
        result = validate_records(
            [teacher_record(str(index), review_status="unreviewed") for index in range(200)]
        )

        self.assertEqual(len(result.rejected), 200)
        self.assertEqual(len(result.accepted), 0)
        self.assertTrue(all(item.reason == "review_status_not_approved" for item in result.rejected))

    def test_group_split_is_deterministic_and_has_no_leakage(self):
        rows = [
            teacher_record(f"{group}-{index}", group_id=group)
            for group in ("g-a", "g-b", "g-c", "g-d", "g-e", "g-f")
            for index in range(2)
        ]
        accepted = validate_records(rows).accepted
        first = deterministic_group_split(accepted, seed="fixed-seed")
        second = deterministic_group_split(accepted, seed="fixed-seed")

        self.assertEqual(
            {name: [row.id for row in rows] for name, rows in first.items()},
            {name: [row.id for row in rows] for name, rows in second.items()},
        )
        group_sets = [
            {row.group_id for row in split_rows}
            for split_rows in first.values()
        ]
        for left_index, left in enumerate(group_sets):
            for right in group_sets[left_index + 1 :]:
                self.assertTrue(left.isdisjoint(right))

    def test_near_duplicate_report_is_explicitly_heuristic(self):
        rows = [
            teacher_record("a", input_value={"text": "相同问题答案"}),
            teacher_record("b", input_value={"text": "相同问题答案。"}),
        ]
        accepted = validate_records(rows).accepted
        report = near_duplicate_report(accepted)

        self.assertFalse(report["complete"])
        self.assertEqual(report["method"], "difflib.SequenceMatcher")
        self.assertTrue(report["pairs"])

    def test_prepare_manifest_records_fingerprint_and_keeps_hold(self):
        rows = [
            teacher_record("keep", group_id="keep-group"),
            teacher_record(
                "hold",
                group_id="hold-group",
                output={"action": "hold", "text": "保留待审", "unresolved_indices": [1]},
            ),
        ]

        first = prepare_records(rows, seed="manifest-seed")
        second = prepare_records(rows, seed="manifest-seed")

        self.assertTrue(first.manifest["gate_approved"])
        self.assertEqual(first.manifest["dataset_fingerprint"], second.manifest["dataset_fingerprint"])
        all_rows = [row for split_rows in first.splits.values() for row in split_rows]
        self.assertEqual({json.loads(row.target)["a"] for row in all_rows}, {"keep", "hold"})
        self.assertIn("source_fingerprint", first.manifest)

    def test_synthetic_data_requires_explicit_opt_in_and_remains_labeled(self):
        row = teacher_record("synthetic", source_type="synthetic_reviewed")
        refused = validate_records([row])
        self.assertEqual(refused.rejected[0].reason, "synthetic_not_explicitly_allowed")

        allowed = validate_records([row], allow_synthetic=True)
        self.assertEqual(len(allowed.accepted), 1)
        self.assertEqual(allowed.accepted[0].source_type, "synthetic_reviewed")

    def test_synthetic_text_only_requires_both_explicit_pilot_flags_and_review(self):
        row = synthetic_text_only_record()
        without_model_review = validate_records([row], allow_synthetic=True)
        self.assertEqual(
            without_model_review.rejected[0].reason,
            "model_review_required_for_synthetic_text_only",
        )

        without_decision = validate_records(
            [row],
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=["a" * 64],
            review_decisions=[],
        )
        self.assertEqual(without_decision.accepted, ())
        self.assertEqual(without_decision.rejected[0].reason, "review_decision_missing")

    def test_approved_model_reviewed_pilot_matches_original_line_hash_and_preserves_status(self):
        row = synthetic_text_only_record()
        raw_line = '{"id":"synthetic-1","input":{"tokens":["我","今天","出门"]}}'
        decision = {
            "id": row["id"],
            "decision": "approve",
            "review_type": "independent_model_review",
            "reviewer_model": "gpt-5.6-luna",
            "source_row_sha256": source_row_sha256(raw_line + "\r\n"),
        }

        result = validate_records(
            [row],
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=[decision["source_row_sha256"]],
            review_decisions=[decision],
        )

        self.assertEqual(len(result.accepted), 1)
        accepted = result.accepted[0]
        self.assertEqual(accepted.source_type, "synthetic_text_only")
        self.assertEqual(accepted.review_status, "unreviewed")
        self.assertEqual(accepted.pilot_review["decision"], "approve")
        self.assertEqual(accepted.pilot_review["review_type"], "independent_model_review")

    def test_malformed_pilot_review_decisions_are_structured_and_do_not_abort_valid_rows(self):
        rows = [
            synthetic_text_only_record("malformed-review-list"),
            synthetic_text_only_record("valid-review"),
            synthetic_text_only_record("malformed-review-dict"),
        ]
        hashes = ["1" * 64, "2" * 64, "3" * 64]
        decisions = [
            {
                "id": "malformed-review-list",
                "decision": [],
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[0],
            },
            {
                "id": "valid-review",
                "decision": "approve",
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[1],
            },
            {
                "id": "malformed-review-dict",
                "decision": {"approve": True},
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[2],
            },
        ]

        result = validate_records(
            rows,
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=hashes,
            review_decisions=decisions,
        )

        self.assertEqual([row.id for row in result.accepted], ["valid-review"])
        self.assertFalse(result.gate_approved)
        self.assertEqual(
            [(item.record_id, item.reason) for item in result.rejected],
            [
                ("malformed-review-list", "review_decision_invalid"),
                ("malformed-review-dict", "review_decision_invalid"),
            ],
        )

    def test_nonapprove_duplicate_and_hash_mismatch_pilot_reviews_are_isolated(self):
        rows = [synthetic_text_only_record("reject"), synthetic_text_only_record("duplicate")]
        hashes = ["1" * 64, "2" * 64]
        decisions = [
            {
                "id": "reject",
                "decision": "reject",
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[0],
            },
            {
                "id": "duplicate",
                "decision": "approve",
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": "3" * 64,
            },
            {
                "id": "duplicate",
                "decision": "approve",
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[1],
            },
        ]

        result = validate_records(
            rows,
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=hashes,
            review_decisions=decisions,
        )

        self.assertEqual(result.accepted, ())
        self.assertEqual(
            {item.reason for item in result.rejected},
            {"review_decision_not_approve", "review_decision_duplicate"},
        )

    def test_pilot_manifest_is_not_human_or_production_acceptance(self):
        row = synthetic_text_only_record()
        line_hash = "a" * 64
        decision = {
            "id": row["id"],
            "decision": "approve",
            "review_type": "independent_model_review",
            "reviewer_model": "reviewer",
            "source_row_sha256": line_hash,
        }
        result = prepare_records(
            [row],
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=[line_hash],
            review_decisions=[decision],
        )

        self.assertTrue(result.manifest["gate_approved"])
        self.assertTrue(result.manifest["pilot_path"])
        self.assertFalse(result.manifest["human_acceptance"])
        self.assertFalse(result.manifest["production_acceptance"])
        self.assertEqual(result.manifest["review_rejection_denominator"], 1)
        self.assertEqual(result.manifest["pilot_rejected_count"], 0)
        self.assertEqual(result.splits["train"][0].review_status, "unreviewed")

    def test_pilot_exports_only_approved_subset_and_records_isolated_rows(self):
        rows = [
            synthetic_text_only_record("approved"),
            synthetic_text_only_record("missing"),
        ]
        hashes = ["a" * 64, "b" * 64]
        decisions = [
            {
                "id": "approved",
                "decision": "approve",
                "review_type": "independent_model_review",
                "reviewer_model": "reviewer",
                "source_row_sha256": hashes[0],
            }
        ]

        result = prepare_records(
            rows,
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=hashes,
            review_decisions=decisions,
        )

        self.assertFalse(result.manifest["gate_approved"])
        self.assertEqual(result.manifest["pilot_approved_count"], 1)
        self.assertEqual(result.manifest["pilot_rejected_count"], 1)
        self.assertEqual(result.manifest["review_rejection_denominator"], 2)
        self.assertEqual(result.manifest["rejected_count"], 1)
        self.assertEqual(sum(len(value) for value in result.splits.values()), 1)
        self.assertEqual(result.gate.rejected[0].reason, "review_decision_missing")

    def test_pilot_approve_does_not_swallow_unknown_source_or_bad_schema(self):
        approved = synthetic_text_only_record("approved")
        mystery = synthetic_text_only_record("mystery")
        mystery["source_type"] = "mystery"
        malformed = synthetic_text_only_record("malformed")
        malformed.pop("output")
        rows = [approved, mystery, malformed]
        hashes = ["a" * 64, "b" * 64, "c" * 64]
        decisions = [{
            "id": "approved",
            "decision": "approve",
            "review_type": "independent_model_review",
            "reviewer_model": "reviewer",
            "source_row_sha256": hashes[0],
        }]
        result = prepare_records(
            rows,
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=hashes,
            review_decisions=decisions,
        )
        self.assertFalse(result.manifest["gate_approved"])
        self.assertEqual(len(result.splits["train"]) + len(result.splits["valid"]) + len(result.splits["test"]), 1)

    def test_unknown_review_field_fails_pilot_gate(self):
        row = synthetic_text_only_record("schema")
        decision = {
            "id": row["id"],
            "decision": "approve",
            "review_type": "independent_model_review",
            "reviewer_model": "reviewer",
            "source_row_sha256": "a" * 64,
            "unknown": "must not be trusted",
        }
        result = validate_records(
            [row],
            allow_synthetic=True,
            allow_model_reviewed=True,
            source_row_hashes=["a" * 64],
            review_decisions=[decision],
        )
        self.assertFalse(result.gate_approved)
        self.assertEqual(result.accepted, ())
        self.assertEqual(result.review_rejections[0].reason, "review_decision_schema_invalid")

    def test_prepared_directory_rechecks_bound_source_and_prepared_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text(
                json.dumps(teacher_record("bound"), ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
                newline="",
            )
            rows, hashes = load_jsonl_with_fingerprints(source)
            result = prepare_records(
                rows,
                source_path=source,
                source_row_hashes=hashes,
            )
            prepared = root / "prepared"
            write_preparation(result, prepared)
            verified = verify_prepared_directory(prepared)
            self.assertEqual(verified["manifest"]["dataset_fingerprint"], result.manifest["dataset_fingerprint"])

            split_path = next(prepared.glob("*.jsonl"))
            split_rows = [json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines() if line]
            if split_rows:
                split_rows[0]["prompt"] = "tampered"
                split_path.write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in split_rows) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(TrainingDataRefusal, "不一致"):
                    verify_prepared_directory(prepared)

    def test_existing_v1_prepared_directory_rebuilds_without_changes(self):
        verified = verify_prepared_directory(
            ROOT / "data" / "prepared" / "luna_rewrite_v1_pilot_20260907"
        )

        self.assertEqual(verified["manifest"]["schema_version"], 2)
        self.assertTrue(verified["splits"]["test"])

    def test_cuda_copy_manifest_does_not_include_modular_side_effect_file(self):
        from training.pangu_lora.prep import copy_cuda_source

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "copy"
            manifest = copy_cuda_source(
                ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1",
                destination,
            )
            self.assertEqual(
                manifest["copied_files"],
                ["configuration_openpangu_dense.py", "modeling_openpangu_dense.py"],
            )
            self.assertFalse((destination / "modular_openpangu_dense.py").exists())

    def test_source_adaptation_requires_fixed_version_and_leaves_original_text_unchanged(self):
        source_path = ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1" / "modeling_openpangu_dense.py"
        original = source_path.read_text(encoding="utf-8")
        adapted = adapt_modeling_source(original, expected_sha256=KNOWN_MODELING_SHA256)

        self.assertNotIn("import torch_npu", adapted)
        self.assertNotIn("transfer_to_npu", adapted)
        self.assertNotIn("torch.npu.get_device_name", adapted)
        self.assertNotIn("npu_fused_infer_attention_score", adapted)
        self.assertIn("NPU_ATTN_INFR = False", adapted)
        self.assertIn("attention_interface(", adapted)
        self.assertEqual(source_path.read_text(encoding="utf-8"), original)

        with self.assertRaises(TrainingDataRefusal):
            adapt_modeling_source(original, expected_sha256="0" * 64)

    def test_cuda_copy_old_source_and_forged_adapted_hash_are_rejected_but_correct_copy_verifies(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "copy"
            copy_cuda_source(
                ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1",
                destination,
            )
            verified = _verify_source_copy_integrity(destination)
            self.assertEqual(verified["expected_adapted_modeling_sha256"], verified["actual_adapted_modeling_sha256"])

            manifest_path = destination / "cuda_source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_modeling_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(TrainingRefusal, "源指纹"):
                _verify_source_copy_integrity(destination)

            manifest["source_modeling_sha256"] = KNOWN_MODELING_SHA256
            modeling_path = destination / "modeling_openpangu_dense.py"
            modeling_path.write_text(
                modeling_path.read_text(encoding="utf-8") + "\n# altered\n",
                encoding="utf-8",
            )
            manifest["adapted_modeling_sha256"] = __import__("hashlib").sha256(
                modeling_path.read_bytes()
            ).hexdigest()
            manifest["source_file_sha256"]["modeling_openpangu_dense.py"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(TrainingRefusal, "适配源码|源文件指纹"):
                _verify_source_copy_integrity(destination)

    def test_cuda_copy_rejects_old_bound_source_even_with_synced_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "copy"
            official = ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1"
            copy_cuda_source(official, destination)

            old_source = root / "old-source"
            old_source.mkdir()
            (old_source / "configuration_openpangu_dense.py").write_bytes(
                (official / "configuration_openpangu_dense.py").read_bytes()
            )
            old_modeling_bytes = (official / "modeling_openpangu_dense.py").read_bytes() + b"\n# old source\n"
            (old_source / "modeling_openpangu_dense.py").write_bytes(old_modeling_bytes)

            manifest_path = destination / "cuda_source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_dir"] = str(old_source.resolve())
            manifest["source_modeling_sha256"] = KNOWN_MODELING_SHA256
            manifest["source_file_sha256"]["modeling_openpangu_dense.py"] = __import__("hashlib").sha256(
                old_modeling_bytes
            ).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(TrainingRefusal, "固定已核对版本|源指纹"):
                _verify_source_copy_integrity(destination)

    def test_execute_requires_cuda_and_never_falls_back_to_cpu(self):
        class FakeCuda:
            @staticmethod
            def is_available():
                return False

        class FakeTorch:
            cuda = FakeCuda()

        manifest = {"gate_approved": True, "dataset_fingerprint": "fingerprint"}
        with self.assertRaisesRegex(TrainingRefusal, "CUDA"):
            enforce_execute_preconditions(manifest, FakeTorch)

    def test_tokenization_masks_prompt_and_keeps_explicit_eos(self):
        class FakeTokenizer:
            eos_token = "[unused10]"

            def __call__(self, text, *, add_special_tokens, truncation):
                del add_special_tokens, truncation
                tokens = []
                cursor = 0
                while cursor < len(text):
                    if text.startswith("[unused10]", cursor):
                        tokens.append(45892)
                        cursor += len("[unused10]")
                    else:
                        tokens.append(ord(text[cursor]) % 997)
                        cursor += 1
                return {"input_ids": tokens}

        row = validate_records([teacher_record("tokenize")]).accepted[0]
        examples = _tokenize_examples([row.as_json_record()], FakeTokenizer(), max_seq_length=512)
        labels = examples[0]["labels"]
        first_target = next(index for index, label in enumerate(labels) if label != -100)

        self.assertGreater(first_target, 0)
        self.assertTrue(all(label == -100 for label in labels[:first_target]))
        self.assertEqual(labels[-1], 45892)

    def test_tokenization_accepts_v2_hold_null_target(self):
        class FakeTokenizer:
            eos_token = "[unused10]"

            def __call__(self, text, *, add_special_tokens, truncation):
                del add_special_tokens, truncation
                tokens = []
                cursor = 0
                while cursor < len(text):
                    if text.startswith("[unused10]", cursor):
                        tokens.append(45892)
                        cursor += len("[unused10]")
                    else:
                        tokens.append(ord(text[cursor]) % 997)
                        cursor += 1
                return {"input_ids": tokens}

        row = validate_records([
            v2_record(
                "v2-tokenize-hold-null",
                output={
                    "action": "hold",
                    "selected_hypothesis": None,
                    "text": "",
                    "unresolved_indices": [],
                },
            )
        ]).accepted[0]

        examples = _tokenize_examples([row.as_json_record()], FakeTokenizer(), max_seq_length=512)

        self.assertEqual(examples[0]["labels"][-1], 45892)

    def test_long_answer_is_rejected_instead_of_silently_truncated(self):
        class CharacterTokenizer:
            eos_token = "[unused10]"

            def __call__(self, text, *, add_special_tokens, truncation):
                del add_special_tokens, truncation
                tokens = []
                cursor = 0
                while cursor < len(text):
                    if text.startswith("[unused10]", cursor):
                        tokens.append(45892)
                        cursor += len("[unused10]")
                    else:
                        tokens.append(ord(text[cursor]) % 997)
                        cursor += 1
                return {"input_ids": tokens}

        row = validate_records([teacher_record("long")]).accepted[0]
        with self.assertRaisesRegex(TrainingRefusal, "静默截断"):
            _tokenize_examples([row.as_json_record()], CharacterTokenizer(), max_seq_length=3)

    def test_tokenizer_contract_checks_real_vocab_and_eos(self):
        class ContractTokenizer:
            eos_token_id = 45892
            pad_token_id = 0
            vocab_size = 153376
            eos_token = "[unused10]"
            chat_template = (
                "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
                "{{ '[unused9]系统：[unused10]' }}{% endif %}"
                "{% if message['role'] == 'system' %}{{ '[unused9]系统：' + message['content'] + '[unused10]' }}{% endif %}"
                "{% if message['role'] == 'assistant' %}{{'[unused9]助手：' + message['content'] + '[unused10]'}}{% endif %}"
                "{% if message['role'] == 'tool' %}{{'[unused9]工具：' + message['content'] + '[unused10]'}}{% endif %}"
                "{% if message['role'] == 'function' %}{{'[unused9]方法：' + message['content'] + '[unused10]'}}{% endif %}"
                "{% if message['role'] == 'user' %}{{'[unused9]用户：' + message['content'] + '[unused10]'}}{% endif %}"
                "{% endfor %}{% if add_generation_prompt %}{{ '[unused9]助手：' }}{% endif %}"
            )

            @staticmethod
            def convert_tokens_to_ids(token):
                return 45892 if token == "[unused10]" else 0

        _check_tokenizer(ContractTokenizer())

        ContractTokenizer.vocab_size = 123
        with self.assertRaisesRegex(TrainingRefusal, "真实词表"):
            _check_tokenizer(ContractTokenizer())

    def test_tokenizer_file_fingerprints_bind_mapping_even_when_size_is_same(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            for name, content in {
                "config.json": "{}\n",
                "tokenizer_config.json": "{}\n",
                "tokenizer.model": "mapping-A",
                "special_tokens_map.json": "{}\n",
            }.items():
                (model_dir / name).write_text(content, encoding="utf-8")
            expected = {
                name: __import__("hashlib").sha256((model_dir / name).read_bytes()).hexdigest()
                for name in (
                    "config.json",
                    "tokenizer_config.json",
                    "tokenizer.model",
                    "special_tokens_map.json",
                )
            }
            _check_tokenizer_files(model_dir, expected)
            (model_dir / "tokenizer.model").write_text("mapping-B", encoding="utf-8")
            with self.assertRaisesRegex(TrainingRefusal, "指纹"):
                _check_tokenizer_files(model_dir, expected)

    def test_missing_optional_or_required_training_dependency_is_explicit(self):
        with self.assertRaisesRegex(TrainingRefusal, "缺少 LoRA 依赖"):
            _require_module("module_that_does_not_exist_for_this_test", "LoRA")

    def test_help_imports_no_torch_or_transformers(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import sys; import training.pangu_lora.prep; import training.pangu_lora.train; "
            "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
            "assert 'torch_npu' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_validate_gate_failure_has_nonzero_exit_and_dry_run_cannot_copy(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        validate = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "training.pangu_lora.prep",
                "--input",
                str(ROOT / "data" / "derived" / "luna_rewrite_v1" / "teacher_outputs.jsonl"),
                "--validate",
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(validate.returncode, 0)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "copy"
            dry_copy = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "training.pangu_lora.prep",
                    "--dry-run",
                    "--copy-cuda-source-from",
                    str(ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1"),
                    "--copy-cuda-source-to",
                    str(target),
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(dry_copy.returncode, 0)
            self.assertFalse(target.exists())

    def test_forged_gate_manifest_is_rejected_before_training_dependency_import(self):
        from training.pangu_lora import train as train_module

        with tempfile.TemporaryDirectory() as directory:
            prepared = Path(directory) / "prepared"
            prepared.mkdir()
            (prepared / "manifest.json").write_text(
                json.dumps({"gate_approved": True, "dataset_fingerprint": "forged"}),
                encoding="utf-8",
            )
            (prepared / "train.jsonl").write_text(
                json.dumps({
                    "id": "forged",
                    "source_type": "mystery",
                    "source_id": "mystery",
                    "group_id": "g",
                    "review_status": "approved",
                    "prompt": "prompt",
                    "target": '{"a":"keep","h":0,"u":[],"t":"answer"}',
                }) + "\n",
                encoding="utf-8",
            )
            output = Path(directory) / "output"
            original_require = train_module._require_module

            def dependency_must_not_be_reached(name, purpose):
                raise AssertionError(f"依赖导入过早: {name}/{purpose}")

            train_module._require_module = dependency_must_not_be_reached
            try:
                with self.assertRaises(TrainingRefusal):
                    train_module.execute_training(
                        execute=True,
                        prepared_dir=prepared,
                        model_dir=Path(directory) / "model",
                        source_copy=Path(directory) / "source",
                        output_dir=output,
                    )
            finally:
                train_module._require_module = original_require


if __name__ == "__main__":
    unittest.main()
