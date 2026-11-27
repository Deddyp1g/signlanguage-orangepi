"""Repackage an old LoRA evaluation into the new evidence-labelled schema.

This is a read-only bridge for historical outputs. It does not rerun inference,
select checkpoints, or upgrade a previously exposed synthetic test into a human
holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .blind_eval import quantitative_compare
from .paired_evaluation import build_pair_record
from .prep import PANGU_CHAT_TEMPLATE, verify_prepared_directory


def _sha(value: Any) -> str:
    return hashlib.sha256(quantitative_compare.canonical(value).encode("utf-8")).hexdigest()


def _index(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        row_id = row.get("id")
        split = row.get("split")
        if not isinstance(row_id, str) or not isinstance(split, str):
            raise ValueError(f"{label}: id and split are required")
        key = (split, row_id)
        if key in result:
            raise ValueError(f"{label}: duplicate id/split {key}")
        result[key] = row
    return result


def build_paired_rows(
    prepared_rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    receipt: dict[str, Any],
    *,
    split: str,
) -> list[dict[str, Any]]:
    if not split:
        raise ValueError("split must be non-empty")
    prepared = _index(prepared_rows, "prepared")
    predicted = _index(predictions, "predictions")
    base_binding = receipt.get("paths", {}).get("official_model_weight", {}).get("sha256")
    adapter_binding = receipt.get("paths", {}).get("adapter", {}).get("sha256")
    if (
        not isinstance(base_binding, str)
        or len(base_binding) != 64
        or not isinstance(adapter_binding, str)
        or len(adapter_binding) != 64
    ):
        raise ValueError("historical receipt must contain official model and adapter SHA-256 bindings")
    decode_policy = receipt.get("decode")
    if not isinstance(decode_policy, dict):
        raise ValueError("historical receipt must contain a decode object")
    keys = sorted(key for key in prepared if key[0] == split)
    if not keys:
        raise ValueError(f"prepared split has no rows: {split}")
    pairs = []
    prompt_template_sha256 = hashlib.sha256(PANGU_CHAT_TEMPLATE.encode("utf-8")).hexdigest()
    decode_policy_sha256 = _sha(decode_policy)
    evidence_level = (
        "synthetic_teacher_reference"
        if all(prepared[key].get("source_type") == "synthetic_text_only" for key in keys)
        else "prepared_reference_nonholdout"
    )
    for key in keys:
        if key not in predicted:
            raise ValueError(f"predictions missing id/split {key}")
        prepared_row = prepared[key]
        prediction = predicted[key]
        if prediction.get("split") != split:
            raise ValueError(f"prediction split mismatch for {key}")
        for arm in ("base", "lora"):
            if not isinstance(prediction.get(arm), dict) or not isinstance(prediction[arm].get("raw_output"), str):
                raise ValueError(f"{key[1]}/{arm}: historical raw_output is required")
        pair = build_pair_record(
            prepared_row,
            base_output=prediction["base"]["raw_output"],
            adapter_output=prediction["lora"]["raw_output"],
            base_binding=base_binding,
            adapter_binding=adapter_binding,
            prompt_template_sha256=prompt_template_sha256,
            decode_policy_sha256=decode_policy_sha256,
            evidence_level=evidence_level,
            run_id=str(receipt.get("output_dir", "historical-run")),
            base_latency_ms=float(prediction["base"].get("latency_ms", 0.0)),
            adapter_latency_ms=float(prediction["lora"].get("latency_ms", 0.0)),
        )
        pair["historical_source"] = {
            "evaluation_output_dir": receipt.get("output_dir"),
            "historical_prediction_id": prediction["id"],
            "historical_base_protocol_valid": prediction["base"].get("protocol_valid"),
            "historical_adapter_protocol_valid": prediction["lora"].get("protocol_valid"),
        }
        pairs.append(pair)
    return pairs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: JSONL row must be an object")
        rows.append(value)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    verified = verify_prepared_directory(args.prepared_dir)
    prepared_rows = [row for rows in verified["splits"].values() for row in rows]
    prediction_rows = read_jsonl(args.predictions)
    receipt = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    pairs = build_paired_rows(prepared_rows, prediction_rows, receipt, split=args.split)
    report = quantitative_compare.build_report(pairs, seed=args.seed, bootstrap_samples=args.bootstrap_samples)
    report["historical_bridge"] = True
    report["historical_predictions_sha256"] = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
    report["historical_run_manifest_sha256"] = hashlib.sha256(args.run_manifest.read_bytes()).hexdigest()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite historical quantitative output: {output}")
    output.mkdir(parents=True)
    with (output / "paired_predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for pair in pairs:
            stream.write(quantitative_compare.canonical(pair) + "\n")
    quantitative_compare.write_report(output / "report", report)
    with (output / "bridge_manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {
                "schema": "pangu_lora.historical_bridge.v1",
                "source_predictions": str(args.predictions.resolve()),
                "source_run_manifest": str(args.run_manifest.resolve()),
                "prepared_dir": str(args.prepared_dir.resolve()),
                "split": args.split,
                "n": len(pairs),
                "evidence_level": report["evidence"]["level"],
                "semantic_improvement_claim_allowed": False,
                "note": "历史回放；未重新推理，不能替代新人工 holdout。",
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
        stream.write("\n")
    print(json.dumps({"status": "historical_report_ready", "n": len(pairs), "evidence_level": report["evidence"]["level"], "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
