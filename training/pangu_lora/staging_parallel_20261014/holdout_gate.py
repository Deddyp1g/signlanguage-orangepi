"""Audit a frozen LoRA holdout without fabricating semantic labels.

The gate is deliberately standard-library-only. It records hashes and counts,
checks the independent human-reference and paired-prediction contract, and
never turns protocol or text-similarity results into a semantic score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


ARMS = ("base_bf16", "adapter_bf16")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_receipt(path: Path) -> dict[str, Any]:
    receipt: dict[str, Any] = {"path": str(path.resolve()), "exists": path.is_file()}
    if not path.is_file():
        return receipt
    receipt["bytes"] = path.stat().st_size
    receipt["sha256"] = sha256_file(path)
    return receipt


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    errors.append(f"line_{line_number}_invalid_json:{error.msg}")
                    continue
                if not isinstance(value, dict):
                    errors.append(f"line_{line_number}_not_object")
                    continue
                rows.append(value)
    except OSError as error:
        errors.append(f"read_error:{error}")
    return rows, errors


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _case_checks(cases: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    reasons: list[str] = []
    ids = [row.get("case_id") for row in cases]
    if any(not isinstance(value, str) or not value for value in ids):
        reasons.append("case_id_invalid")
    if len(set(ids)) != len(ids):
        reasons.append("case_id_duplicate")

    human_reference_count = 0
    fresh_count = 0
    overlap_zero_count = 0
    media_hashes: list[str] = []
    lock_hashes: set[str] = set()
    overlap_audit_hashes: set[str] = set()
    for row in cases:
        case_id = str(row.get("case_id", "<missing>"))
        if not _is_sha(row.get("video_sha256")):
            reasons.append(f"{case_id}:video_sha256_invalid")
        else:
            media_hashes.append(row["video_sha256"])
        for field, values in (("holdout_lock_sha256", lock_hashes), ("overlap_audit_sha256", overlap_audit_hashes)):
            value = row.get(field)
            if not _is_sha(value):
                reasons.append(f"{case_id}:{field}_invalid")
            else:
                values.add(value)
        if row.get("reference_source") == "independent_human_video_review":
            annotators = row.get("reference_annotator_ids")
            adjudicator = row.get("reference_adjudicator_id")
            if (
                isinstance(annotators, list)
                and len(annotators) >= 2
                and len(set(annotators)) == len(annotators)
                and all(isinstance(item, str) and item.strip() for item in annotators)
                and isinstance(adjudicator, str)
                and adjudicator.strip()
                and adjudicator not in annotators
                and row.get("reference_adjudicated") is True
            ):
                human_reference_count += 1
        if row.get("previously_exposed") is False:
            fresh_count += 1
        if row.get("train_dev_overlap_count") == 0:
            overlap_zero_count += 1

    if len(media_hashes) != len(set(media_hashes)):
        reasons.append("video_sha256_duplicate")
    if len(lock_hashes) > 1:
        reasons.append("holdout_lock_mismatch")
    if len(overlap_audit_hashes) > 1:
        reasons.append("overlap_audit_mismatch")
    if len(cases) < 100:
        reasons.append("holdout_below_minimum_100")
    if human_reference_count != len(cases):
        reasons.append("human_reference_not_adjudicated")
    if fresh_count != len(cases):
        reasons.append("holdout_exposed_or_not_fresh")
    if overlap_zero_count != len(cases):
        reasons.append("train_dev_overlap_nonzero")
    return {
        "n": len(cases),
        "human_reference_case_count": human_reference_count,
        "fresh_case_count": fresh_count,
        "overlap_zero_case_count": overlap_zero_count,
        "holdout_lock_sha256": next(iter(lock_hashes), None),
        "overlap_audit_sha256": next(iter(overlap_audit_hashes), None),
    }, reasons


def _prediction_checks(cases: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    expected_ids = {row.get("case_id") for row in cases}
    by_arm: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ARMS}
    for row in predictions:
        case_id = row.get("case_id")
        arm = row.get("arm")
        if arm not in by_arm:
            reasons.append(f"prediction_arm_invalid:{arm}")
            continue
        if case_id not in expected_ids:
            reasons.append(f"prediction_case_unknown:{case_id}")
            continue
        if case_id in by_arm[arm]:
            reasons.append(f"prediction_duplicate:{case_id}/{arm}")
            continue
        if not isinstance(row.get("raw_output"), str) or type(row.get("protocol_valid")) is not bool:
            reasons.append(f"prediction_payload_invalid:{case_id}/{arm}")
        for field in ("input_sha256", "prompt_sha256", "decode_policy_sha256", "weights_binding_sha256"):
            if not _is_sha(row.get(field)):
                reasons.append(f"prediction_{field}_invalid:{case_id}/{arm}")
        if not isinstance(row.get("run_id"), str) or not row["run_id"].strip():
            reasons.append(f"prediction_run_id_invalid:{case_id}/{arm}")
        by_arm[arm][case_id] = row

    for arm in ARMS:
        missing = expected_ids - set(by_arm[arm])
        if missing:
            reasons.append(f"prediction_missing:{arm}:{len(missing)}")
    for case_id in expected_ids:
        if case_id not in by_arm[ARMS[0]] or case_id not in by_arm[ARMS[1]]:
            continue
        left = by_arm[ARMS[0]][case_id]
        right = by_arm[ARMS[1]][case_id]
        for field in ("input_sha256", "prompt_sha256", "decode_policy_sha256"):
            if left.get(field) != right.get(field):
                reasons.append(f"prediction_frozen_contract_mismatch:{case_id}:{field}")
        if left.get("weights_binding_sha256") == right.get("weights_binding_sha256"):
            reasons.append(f"prediction_model_binding_same:{case_id}")
    return reasons


def _score_check(path: Path | None, expected_n: int) -> tuple[bool, list[str], dict[str, Any]]:
    if path is None:
        return False, ["human_blind_scores_missing"], {"provided": False}
    receipt = _file_receipt(path)
    if not path.is_file():
        return False, ["human_blind_scores_missing"], {"provided": True, "receipt": receipt}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        return False, [f"human_blind_scores_invalid:{error}"], {"provided": True, "receipt": receipt}
    decision = value.get("decision") if isinstance(value, dict) else None
    supported = isinstance(value, dict) and value.get("evidence_level") == "human_blind_holdout" and isinstance(decision, dict) and decision.get("human_semantic_improvement_supported_on_this_holdout") is True and value.get("n") == expected_n
    if not supported:
        return False, ["human_semantic_improvement_not_supported"], {"provided": True, "receipt": receipt, "decision": decision}
    return True, [], {"provided": True, "receipt": receipt, "decision": decision}


def audit_holdout(
    cases_path: Path,
    predictions_path: Path,
    *,
    train_path: Path | None = None,
    dev_path: Path | None = None,
    exposed_path: Path | None = None,
    scores_path: Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "pangu_lora.staging_holdout_gate.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_improvement_claim_allowed": False,
        "readiness": "missing_fresh_human_holdout",
        "blocking_reasons": [],
        "inputs": {
            "cases": _file_receipt(cases_path),
            "predictions": _file_receipt(predictions_path),
            "train": _file_receipt(train_path) if train_path else None,
            "dev": _file_receipt(dev_path) if dev_path else None,
            "previously_exposed": _file_receipt(exposed_path) if exposed_path else None,
        },
        "cases": {"n": 0},
        "predictions": {"n": 0},
        "scores": {"provided": False},
        "limitations": [
            "No semantic label is inferred from protocol validity, exact text, CER, or text similarity.",
            "A fresh holdout must be independently human annotated and adjudicated before blind scoring.",
            "This gate records provenance claims supplied in the input files; it cannot verify annotator identity or media provenance by itself.",
        ],
    }
    reasons: list[str] = []
    cases: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    if not cases_path.is_file():
        reasons.append("fresh_human_holdout_missing")
    else:
        cases, errors = _read_jsonl(cases_path)
        reasons.extend(f"cases_{error}" for error in errors)
        case_summary, case_reasons = _case_checks(cases)
        report["cases"].update(case_summary)
        reasons.extend(case_reasons)
    if not predictions_path.is_file():
        reasons.append("paired_predictions_missing")
    else:
        predictions, errors = _read_jsonl(predictions_path)
        reasons.extend(f"predictions_{error}" for error in errors)
        report["predictions"]["n"] = len(predictions)
        if cases:
            reasons.extend(_prediction_checks(cases, predictions))

    if cases and predictions and not any(reason.startswith(("prediction_", "predictions_")) for reason in reasons):
        report["readiness"] = "ready_for_blind_review"
    elif cases and not any(reason in {"fresh_human_holdout_missing", "holdout_below_minimum_100", "human_reference_not_adjudicated", "holdout_exposed_or_not_fresh", "train_dev_overlap_nonzero"} for reason in reasons):
        report["readiness"] = "paired_predictions_missing"

    score_supported, score_reasons, score_summary = _score_check(scores_path, report["cases"].get("n", 0))
    report["scores"] = score_summary
    reasons.extend(score_reasons)
    if score_supported:
        report["readiness"] = "semantic_improvement_supported_on_holdout"
        report["semantic_improvement_claim_allowed"] = True
    report["blocking_reasons"] = sorted(set(reasons))
    return report


def _write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--exposed", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit_holdout(
        args.cases,
        args.predictions,
        train_path=args.train,
        dev_path=args.dev,
        exposed_path=args.exposed,
        scores_path=args.scores,
    )
    _write_json(args.output, report)
    print(json.dumps({"status": report["readiness"], "semantic_improvement_claim_allowed": report["semantic_improvement_claim_allowed"], "output": str(args.output.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
