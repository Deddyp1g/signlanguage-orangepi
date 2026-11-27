"""Create a blinded paired review packet from a new, adjudicated holdout.

This tool only validates and rearranges frozen records. It never runs a model,
changes source files, infers missing labels, or scores semantic quality.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Iterable


ARMS = ("base_bf16", "adapter_bf16")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ANNOTATION_COLUMNS = (
    "blind_id",
    "rater_id",
    "left_semantic_fidelity",
    "right_semantic_fidelity",
    "left_input_supported",
    "right_input_supported",
    "left_hallucination",
    "right_hallucination",
    "left_critical_error_types",
    "right_critical_error_types",
    "left_readability_1_to_5",
    "right_readability_1_to_5",
    "pair_preference",
    "left_reason",
    "right_reason",
    "confidence_0_to_1",
)
RATING_ADJUDICATION_COLUMNS = (
    "blind_id",
    "adjudicator_id",
    "left_semantic_fidelity",
    "right_semantic_fidelity",
    "left_input_supported",
    "right_input_supported",
    "left_hallucination",
    "right_hallucination",
    "left_critical_error_types",
    "right_critical_error_types",
    "pair_preference",
    "adjudication_reason",
    "adjudicated_at",
)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            rows.append(value)
    return rows


def require_text(row: dict[str, Any], field: str, row_name: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{row_name}: {field} must be a non-empty string")
    return value


def require_sha256(row: dict[str, Any], field: str, row_name: str) -> str:
    value = require_text(row, field, row_name)
    if not SHA256_RE.fullmatch(value):
        raise ValueError(f"{row_name}: {field} must be a lowercase SHA-256 hex digest")
    return value


def _validate_case(case: dict[str, Any]) -> None:
    case_id = require_text(case, "case_id", "case")
    require_text(case, "review_media_ref", case_id)
    require_sha256(case, "video_sha256", case_id)
    require_text(case, "group_id", case_id)

    gloss = case.get("tfnet_gloss")
    if not isinstance(gloss, list) or any(not isinstance(token, str) for token in gloss):
        raise ValueError(f"{case_id}: tfnet_gloss must be a list of strings (an empty prediction is retained as [])")
    candidates = case.get("tfnet_candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"{case_id}: tfnet_candidates must retain at least the selected TFNET candidate")
    selected = candidates[0]
    if not isinstance(selected, dict) or selected.get("rank") != 0 or selected.get("gloss") != gloss:
        raise ValueError(f"{case_id}: tfnet_candidates[0] must be rank 0 and match tfnet_gloss")
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict) or candidate.get("rank") != index:
            raise ValueError(f"{case_id}: TFNET candidate ranks must be consecutive from zero")
        candidate_gloss = candidate.get("gloss")
        if not isinstance(candidate_gloss, list) or any(not isinstance(token, str) for token in candidate_gloss):
            raise ValueError(f"{case_id}: candidate {index} gloss must be a list of strings")
        score = candidate.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"{case_id}: candidate {index} score must be finite numeric data")
        require_text(candidate, "score_kind", f"{case_id}:candidate-{index}")

    require_text(case, "reference_zh", case_id)
    if case.get("reference_source") != "independent_human_video_review":
        raise ValueError(f"{case_id}: reference_source must be independent_human_video_review")
    annotators = case.get("reference_annotator_ids")
    if (not isinstance(annotators, list) or len(annotators) < 2
            or any(not isinstance(item, str) or not item.strip() for item in annotators)
            or len(set(annotators)) != len(annotators)):
        raise ValueError(f"{case_id}: reference requires at least two distinct human annotators")
    adjudicator = require_text(case, "reference_adjudicator_id", case_id)
    if adjudicator in annotators:
        raise ValueError(f"{case_id}: reference adjudicator must be independent of the two annotators")
    if case.get("reference_adjudicated") is not True:
        raise ValueError(f"{case_id}: reference_adjudicated must be true")
    require_sha256(case, "holdout_lock_sha256", case_id)
    require_sha256(case, "overlap_audit_sha256", case_id)
    overlap_count = case.get("train_dev_overlap_count")
    if type(overlap_count) is not int or overlap_count != 0:
        raise ValueError(f"{case_id}: train_dev_overlap_count must be the audited integer 0")
    if case.get("previously_exposed") is not False:
        raise ValueError(f"{case_id}: previously_exposed must be false for a fresh holdout")


def _index_unique(rows: Iterable[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = require_text(row, key, label)
        if value in result:
            raise ValueError(f"duplicate {key}: {value}")
        result[value] = row
    return result


def _validate_predictions(
    cases_by_id: dict[str, dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, dict[str, dict[str, Any]]]:
    indexed: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for row in predictions:
        case_id = require_text(row, "case_id", "prediction")
        arm = require_text(row, "arm", case_id)
        if arm not in indexed:
            raise ValueError(f"{case_id}: arm must be exactly one of {', '.join(ARMS)}")
        if case_id not in cases_by_id:
            raise ValueError(f"prediction has unknown case_id: {case_id}")
        if case_id in indexed[arm]:
            raise ValueError(f"duplicate prediction for {case_id}/{arm}")
        raw_output = row.get("raw_output")
        if not isinstance(raw_output, str):
            raise ValueError(f"{case_id}/{arm}: raw_output must be a string; empty outputs remain valid records")
        if type(row.get("protocol_valid")) is not bool:
            raise ValueError(f"{case_id}/{arm}: protocol_valid must be a machine-computed boolean")
        for field in ("input_sha256", "prompt_sha256", "decode_policy_sha256", "weights_binding_sha256"):
            require_sha256(row, field, f"{case_id}/{arm}")
        require_text(row, "run_id", f"{case_id}/{arm}")
        indexed[arm][case_id] = row

    expected_ids = set(cases_by_id)
    for arm, arm_rows in indexed.items():
        if set(arm_rows) != expected_ids:
            missing = sorted(expected_ids - set(arm_rows))
            extra = sorted(set(arm_rows) - expected_ids)
            raise ValueError(f"{arm}: predictions must cover every case exactly once; missing={missing}, extra={extra}")

    for arm in ARMS:
        rows = list(indexed[arm].values())
        for field in ("prompt_sha256", "decode_policy_sha256", "weights_binding_sha256", "run_id"):
            if len({row[field] for row in rows}) != 1:
                raise ValueError(f"{arm}: {field} must be frozen across the complete arm")
    if indexed[ARMS[0]][next(iter(expected_ids))]["weights_binding_sha256"] == indexed[ARMS[1]][next(iter(expected_ids))]["weights_binding_sha256"]:
        raise ValueError("base and adapter weights_binding_sha256 must identify different model bindings")

    prompt_hashes = {indexed[arm][case_id]["prompt_sha256"] for arm in ARMS for case_id in expected_ids}
    policy_hashes = {indexed[arm][case_id]["decode_policy_sha256"] for arm in ARMS for case_id in expected_ids}
    if len(prompt_hashes) != 1:
        raise ValueError("prompt_sha256 must match across both arms and every case")
    if len(policy_hashes) != 1:
        raise ValueError("decode_policy_sha256 must match across both arms and every case")
    for case_id in expected_ids:
        if indexed[ARMS[0]][case_id]["input_sha256"] != indexed[ARMS[1]][case_id]["input_sha256"]:
            raise ValueError(f"{case_id}: input_sha256 must match across both arms")
    return indexed


def build_review_bundle(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    seed: int,
    min_cases: int = 100,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(min_cases) is not int or min_cases < 1:
        raise ValueError("min_cases must be a positive integer")
    if len(cases) < min_cases:
        raise ValueError(f"fresh holdout must contain at least {min_cases} cases; got {len(cases)}")
    cases_by_id = _index_unique(cases, "case_id", "case")
    media_hashes: set[str] = set()
    for case in cases:
        _validate_case(case)
        media_hash = case["video_sha256"]
        if media_hash in media_hashes:
            raise ValueError(f"duplicate video_sha256 in holdout: {media_hash}")
        media_hashes.add(media_hash)
    if len({case["holdout_lock_sha256"] for case in cases}) != 1:
        raise ValueError("all cases must be bound to one holdout_lock_sha256")
    if len({case["overlap_audit_sha256"] for case in cases}) != 1:
        raise ValueError("all cases must be bound to one overlap_audit_sha256")
    prediction_by_arm = _validate_predictions(cases_by_id, predictions)

    rng = random.Random(seed)
    packet: list[dict[str, Any]] = []
    private_key: list[dict[str, Any]] = []
    blind_ids: set[str] = set()
    for case_id in sorted(cases_by_id):
        case = cases_by_id[case_id]
        blind_id = sha256_text(f"lora-human-blind-v1\0{seed}\0{case_id}")[:16]
        if blind_id in blind_ids:
            raise ValueError("blind ID collision")
        blind_ids.add(blind_id)
        left_arm, right_arm = ARMS
        if rng.getrandbits(1):
            left_arm, right_arm = right_arm, left_arm
        left = prediction_by_arm[left_arm][case_id]
        right = prediction_by_arm[right_arm][case_id]

        packet.append({
            "blind_id": blind_id,
            "review_media_ref": case["review_media_ref"],
            "video_sha256": case["video_sha256"],
            "tfnet_gloss": case["tfnet_gloss"],
            "tfnet_candidates": case["tfnet_candidates"],
            "independent_reference_zh": case["reference_zh"],
            "left_output": left["raw_output"],
            "right_output": right["raw_output"],
        })
        private_key.append({
            "blind_id": blind_id,
            "case_id": case_id,
            "group_id": case["group_id"],
            "left_arm": left_arm,
            "right_arm": right_arm,
            "left_protocol_valid": left["protocol_valid"],
            "right_protocol_valid": right["protocol_valid"],
            "left_output_sha256": sha256_text(left["raw_output"]),
            "right_output_sha256": sha256_text(right["raw_output"]),
            "left_weights_binding_sha256": left["weights_binding_sha256"],
            "right_weights_binding_sha256": right["weights_binding_sha256"],
            "input_sha256": left["input_sha256"],
        })

    receipt = {
        "schema": "pangu_lora.human_blind_review.v1",
        "n": len(packet),
        "arms": list(ARMS),
        "randomization_seed": seed,
        "case_ids_sha256": sha256_text("\n".join(sorted(cases_by_id))),
        "holdout_lock_sha256": cases[0]["holdout_lock_sha256"],
        "overlap_audit_sha256": cases[0]["overlap_audit_sha256"],
        "prompt_sha256": next(iter({row["prompt_sha256"] for arm in ARMS for row in prediction_by_arm[arm].values()})),
        "decode_policy_sha256": next(iter({row["decode_policy_sha256"] for arm in ARMS for row in prediction_by_arm[arm].values()})),
        "weights_binding_sha256": {
            arm: next(iter({row["weights_binding_sha256"] for row in prediction_by_arm[arm].values()}))
            for arm in ARMS
        },
        "human_review_required": True,
        "semantic_improvement_claim": False,
        "note": "This receipt proves packet construction only; it does not verify holdout provenance or semantic quality.",
    }
    return packet, private_key, receipt


def _write_jsonl_exclusive(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def write_review_bundle(
    output_dir: Path,
    packet: list[dict[str, Any]],
    private_key: list[dict[str, Any]],
    receipt: dict[str, Any],
) -> None:
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing review artifacts: {output_dir}")
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(f"output parent does not exist: {output_dir.parent}")
    output_dir.mkdir()
    _write_jsonl_exclusive(output_dir / "review_packet.jsonl", packet)
    _write_jsonl_exclusive(output_dir / "private_review_key.jsonl", private_key)
    with (output_dir / "annotations.template.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ANNOTATION_COLUMNS)
        writer.writeheader()
        for row in packet:
            writer.writerow({"blind_id": row["blind_id"]})
    with (output_dir / "rating_adjudication.template.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RATING_ADJUDICATION_COLUMNS)
        writer.writeheader()
        for row in packet:
            writer.writerow({"blind_id": row["blind_id"]})
    stored_receipt = dict(receipt)
    stored_receipt["review_packet_sha256"] = sha256_file(output_dir / "review_packet.jsonl")
    stored_receipt["private_review_key_sha256"] = sha256_file(output_dir / "private_review_key.jsonl")
    stored_receipt["annotations_template_sha256"] = sha256_file(output_dir / "annotations.template.csv")
    stored_receipt["rating_adjudication_template_sha256"] = sha256_file(
        output_dir / "rating_adjudication.template.csv"
    )
    with (output_dir / "receipt.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(stored_receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="fresh holdout cases JSONL")
    parser.add_argument("--predictions", type=Path, required=True, help="paired base/adapter outputs JSONL")
    parser.add_argument("--output", type=Path, required=True, help="new, previously unused output directory")
    parser.add_argument("--seed", type=int, required=True, help="pre-registered side-randomization seed")
    args = parser.parse_args(argv)
    try:
        cases = read_jsonl(args.cases)
        predictions = read_jsonl(args.predictions)
        packet, key, receipt = build_review_bundle(cases, predictions, seed=args.seed)
        receipt["cases_jsonl_sha256"] = sha256_file(args.cases)
        receipt["predictions_jsonl_sha256"] = sha256_file(args.predictions)
        write_review_bundle(args.output, packet, key, receipt)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps({"status": "blind_packet_ready", "n": len(packet), "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
