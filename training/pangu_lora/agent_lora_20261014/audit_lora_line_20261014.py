"""Read-only audit and evidence summary for the 2026-10-14 LoRA line.

The script never loads model weights, runs inference, contacts a service, or
creates human labels. It only reads existing receipts and writes a report
under an explicitly authorized output root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[2]
AUTHORIZED_ROOTS = (
    MODULE_DIR,
    PROJECT_ROOT / "reports" / "lora_agent_20261014",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False}
    path = Path(path)
    record: Dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if path.is_file():
        record["bytes"] = path.stat().st_size
        record["sha256"] = sha256_file(path)
    return record


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} is not an object: {path}")
            rows.append(value)
    return rows


def _counter(values: Iterable[Any]) -> Dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def summarize_real_tfnet(path: Path) -> Dict[str, Any]:
    rows = load_jsonl(path)
    input_hashes = [row.get("input_sha256") for row in rows if row.get("input_sha256")]
    video_ids = [row.get("video_id") for row in rows if row.get("video_id")]
    real_flags = [row.get("real_tfnet_prediction") is True for row in rows]
    source_types = _counter(row.get("source_type", "<missing>") for row in rows)
    reviews = _counter(row.get("human_review", "<missing>") for row in rows)
    producer_receipts = sorted(
        {str(row["producer_run_sha256"]) for row in rows if row.get("producer_run_sha256")}
    )
    raw_receipts = sorted(
        {str(row["producer_raw_sha256"]) for row in rows if row.get("producer_raw_sha256")}
    )
    reusable = bool(
        len(rows) >= 100
        and rows
        and all(real_flags)
        and len(set(input_hashes)) == len(rows)
        and len(set(video_ids)) == len(rows)
    )
    human_reviewed = bool(rows) and all(
        row.get("human_review") in {"HUMAN_REVIEWED", "ADJUDICATED"}
        for row in rows
    )
    return {
        "file": file_record(path),
        "rows": len(rows),
        "real_tfnet_prediction_true": sum(real_flags),
        "source_type_counts": source_types,
        "human_review_counts": reviews,
        "unique_input_sha256": len(set(input_hashes)),
        "unique_video_id": len(set(video_ids)),
        "producer_run_sha256": producer_receipts,
        "producer_raw_sha256": raw_receipts,
        "reusable_exposed_tfnet_output": reusable,
        "fresh_human_holdout_eligible": bool(reusable and human_reviewed),
        "exposure_status": "previously_exposed_real100",
        "semantic_label_status": "human_review_pending" if not human_reviewed else "human_reviewed",
        "use_policy": {
            "can_reuse_for_reproducible_tfnet_input_audit": reusable,
            "can_use_as_fresh_human_holdout": False,
            "can_unlock_semantic_improvement_claim": False,
        },
    }


def summarize_synthetic_training(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    source_counts = dict(manifest.get("source_type_counts") or {})
    evidence_level = str(manifest.get("evidence_level", "<missing>"))
    synthetic_only = bool(source_counts) and all(
        "synthetic" in str(source).lower() or str(source) == "synthetic_text_only"
        for source in source_counts
    )
    human_acceptance = bool(manifest.get("human_acceptance", False))
    production_acceptance = bool(manifest.get("production_acceptance", False))
    return {
        "evidence_level": evidence_level,
        "source_type_counts": source_counts,
        "human_acceptance": human_acceptance,
        "production_acceptance": production_acceptance,
        "semantic_training_evidence": bool(
            human_acceptance and production_acceptance and not synthetic_only
        ),
        "interpretation": (
            "Synthetic teacher/text-only training evidence can support protocol or "
            "literal matching checks, but cannot establish human semantic improvement."
        ),
    }


def _arm_metrics(arm: Mapping[str, Any]) -> Dict[str, Any]:
    metrics = dict(arm.get("metrics") or {})
    return {
        "n": metrics.get("n"),
        "strict_protocol_valid": metrics.get("strict_protocol_valid"),
        "strict_protocol_valid_rate": (
            metrics.get("strict_protocol_valid") / metrics.get("n")
            if metrics.get("n")
            else None
        ),
        "eos": metrics.get("eos"),
        "token_budget_saturated": metrics.get("token_budget_saturated"),
        "nonempty_nonhold": metrics.get("nonempty_nonhold"),
        "reference_text_exact": metrics.get("reference_text_exact"),
        "generated_length_median": metrics.get("generated_length_median"),
        "generate_ms_median": metrics.get("generate_ms_median"),
        "latency_scope": metrics.get("latency_scope"),
        "peak_allocated_mib": arm.get("peak_allocated_mib"),
        "peak_reserved_mib": arm.get("peak_reserved_mib"),
    }


def summarize_cuda_audit(receipt: Mapping[str, Any], receipt_path: Path) -> Dict[str, Any]:
    arms = receipt.get("arms") or {}
    return {
        "receipt": file_record(receipt_path),
        "status": receipt.get("status"),
        "n": receipt.get("n"),
        "device": receipt.get("device"),
        "finished_utc": receipt.get("finished_utc"),
        "policy": receipt.get("policy"),
        "cpu_model_forward": receipt.get("cpu_model_forward"),
        "board_access": receipt.get("board_access"),
        "production_ready": receipt.get("production_ready"),
        "arms": {
            "base_bf16": _arm_metrics(arms.get("base_bf16", {})),
            "adapter_bf16": _arm_metrics(arms.get("adapter_bf16", {})),
        },
        "comparison": (receipt.get("comparisons") or {}).get("base_bf16_vs_adapter_bf16"),
    }


def summarize_holdout_gate(gate: Mapping[str, Any], gate_path: Path) -> Dict[str, Any]:
    reasons = [str(reason) for reason in gate.get("blocking_reasons", [])]
    return {
        "receipt": file_record(gate_path),
        "readiness": gate.get("readiness", "missing_gate_receipt"),
        "semantic_improvement_claim_allowed": bool(
            gate.get("semantic_improvement_claim_allowed", False)
        ),
        "blocking_reasons": reasons,
        "inputs": gate.get("inputs", {}),
        "cases": gate.get("cases", {}),
        "predictions": gate.get("predictions", {}),
        "scores": gate.get("scores", {}),
        "limitations": gate.get("limitations", []),
    }


def summarize_paired_report(report: Mapping[str, Any], report_path: Path) -> Dict[str, Any]:
    return {
        "receipt": file_record(report_path),
        "evidence": report.get("evidence", {}),
        "n": report.get("n"),
        "arms": report.get("arms", {}),
        "paired": report.get("paired", {}),
        "interpretation": report.get("interpretation"),
    }


def summarize_environment(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not Path(path).is_file():
        return {"receipt": file_record(path), "name": None, "cuda": None, "peft": None}
    environment = load_json(Path(path))
    return {
        "receipt": file_record(Path(path)),
        "name": environment.get("name"),
        "cuda": environment.get("cuda"),
        "peft": environment.get("peft"),
        "free_total_bytes": environment.get("free_total_bytes"),
    }


def _is_under(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([str(path.resolve()), str(root.resolve())]) == str(root.resolve())
    except ValueError:
        return False


def ensure_authorized_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    if not any(_is_under(resolved, root) for root in AUTHORIZED_ROOTS):
        raise ValueError(
            "output path must be under the authorized training or report directory: "
            + str(resolved)
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def build_audit_result(
    *,
    run_manifest_path: Path,
    cuda_audit_path: Path,
    paired_report_path: Path,
    holdout_gate_path: Path,
    real_tfnet_path: Path,
    environment_path: Optional[Path] = None,
    artifact_paths: Optional[Mapping[str, Path]] = None,
) -> Dict[str, Any]:
    run_manifest = load_json(run_manifest_path)
    cuda_receipt = load_json(cuda_audit_path)
    paired_report = load_json(paired_report_path)
    gate = load_json(holdout_gate_path)
    real_tfnet = summarize_real_tfnet(real_tfnet_path)
    synthetic = summarize_synthetic_training(run_manifest)
    cuda = summarize_cuda_audit(cuda_receipt, cuda_audit_path)
    environment = summarize_environment(environment_path)
    cuda["device"] = environment.get("name") or cuda.get("device")
    paired = summarize_paired_report(paired_report, paired_report_path)
    holdout = summarize_holdout_gate(gate, holdout_gate_path)

    blocking_reasons = list(holdout["blocking_reasons"])
    if not holdout["semantic_improvement_claim_allowed"]:
        blocking_reasons.append("fresh_human_holdout_gate_not_passed")
    if not bool((paired.get("evidence") or {}).get("human_reference_available", False)):
        blocking_reasons.append("paired_report_has_no_human_reference")
    blocking_reasons = sorted(set(blocking_reasons))
    semantic_allowed = bool(
        holdout["semantic_improvement_claim_allowed"]
        and (paired.get("evidence") or {}).get("human_reference_available", False)
        and (paired.get("evidence") or {}).get("semantic_improvement_claim_allowed", False)
    )

    artifacts = {
        "run_manifest": file_record(run_manifest_path),
        "cuda_audit_receipt": file_record(cuda_audit_path),
        "paired_report": file_record(paired_report_path),
        "holdout_gate": file_record(holdout_gate_path),
        "real_tfnet_jsonl": real_tfnet["file"],
        "environment": environment["receipt"],
    }
    for name, path in (artifact_paths or {}).items():
        artifacts[name] = file_record(path)

    return {
        "schema": "pangu_lora.agent_audit.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "read_only_model_evidence": True,
            "model_weights_loaded": False,
            "new_model_forward": False,
            "network_or_service_access": False,
            "write_roots": [str(root.resolve()) for root in AUTHORIZED_ROOTS],
        },
        "training_run": {
            "manifest": artifacts["run_manifest"],
            "config": run_manifest.get("training_config", {}),
            "dataset_fingerprint": run_manifest.get("dataset_fingerprint"),
            "source_fingerprint": run_manifest.get("source_fingerprint"),
            "evidence_level": run_manifest.get("evidence_level"),
            "human_acceptance": run_manifest.get("human_acceptance"),
            "production_acceptance": run_manifest.get("production_acceptance"),
            "semantic_improvement_established_by_training": run_manifest.get(
                "semantic_improvement_established_by_training"
            ),
        },
        "synthetic_data": synthetic,
        "real_tfnet": real_tfnet,
        "environment": environment,
        "cuda_evaluation": cuda,
        "synthetic_paired_evaluation": paired,
        "fresh_holdout_gate": holdout,
        "claims": {
            "semantic_improvement_claim_allowed": semantic_allowed,
            "blocking_reasons": blocking_reasons,
            "protocol_and_literal_metrics_are_semantic": False,
            "real_tfnet_rows_are_fresh_human_holdout": False,
        },
        "artifacts": artifacts,
        "limitations": [
            "real_tfnet100 is previously exposed and human_review is PENDING; it is reusable TFNET output evidence, not fresh human truth.",
            "The 24-row paired report uses synthetic teacher/text-only references and one group; it is not a semantic score.",
            "Protocol validity, literal exact match, CER, character similarity, numbers, and negation checks do not establish translation semantics.",
            "CUDA latency and memory receipts do not establish OrangePi NPU or production latency.",
            "Fresh human cases, paired predictions, independent blind scores, and adjudication are missing according to the holdout gate.",
        ],
    }


def _metric(result: Mapping[str, Any], arm: str, key: str) -> Any:
    return (result.get("cuda_evaluation", {}).get("arms", {}).get(arm) or {}).get(key)


def render_markdown(result: Mapping[str, Any]) -> str:
    base = result["cuda_evaluation"]["arms"]["base_bf16"]
    adapter = result["cuda_evaluation"]["arms"]["adapter_bf16"]
    real = result["real_tfnet"]
    gate = result["fresh_holdout_gate"]
    paired = result["synthetic_paired_evaluation"]
    lines = [
        "# LoRA Agent Audit 2026-10-14",
        "",
        "## Decision",
        "",
        f"- Semantic improvement claim allowed: `{result['claims']['semantic_improvement_claim_allowed']}`",
        f"- Fresh holdout readiness: `{gate.get('readiness')}`",
        f"- CUDA environment: `{result['environment'].get('name')}`; CUDA `{result['environment'].get('cuda')}`; PEFT `{result['environment'].get('peft')}`",
        "- No new training or model generation was run in this audit.",
        "- Existing synthetic and exposed TFNET evidence is retained with its original evidence boundary.",
        "",
        "## Reusable real TFNET evidence",
        "",
        f"- File: `{real['file']['path']}`",
        f"- SHA-256: `{real['file'].get('sha256')}`",
        f"- Rows / unique inputs / unique video IDs: `{real['rows']} / {real['unique_input_sha256']} / {real['unique_video_id']}`",
        f"- `real_tfnet_prediction=true`: `{real['real_tfnet_prediction_true']}`",
        f"- Human review status: `{real['human_review_counts']}`",
        f"- Reusable as exposed TFNET input evidence: `{real['reusable_exposed_tfnet_output']}`",
        "- Fresh human holdout eligibility: `false`; these rows are previously exposed and human review is pending.",
        "",
        "## Existing Base BF16 versus Adapter BF16 CUDA audit",
        "",
        "| Metric | Base BF16 | Adapter BF16 |",
        "|---|---:|---:|",
        f"| Strict protocol valid | {base.get('strict_protocol_valid')} / {result['cuda_evaluation'].get('n')} | {adapter.get('strict_protocol_valid')} / {result['cuda_evaluation'].get('n')} |",
        f"| EOS | {base.get('eos')} / {result['cuda_evaluation'].get('n')} | {adapter.get('eos')} / {result['cuda_evaluation'].get('n')} |",
        f"| Token budget saturated | {base.get('token_budget_saturated')} / {result['cuda_evaluation'].get('n')} | {adapter.get('token_budget_saturated')} / {result['cuda_evaluation'].get('n')} |",
        f"| Literal reference exact | {base.get('reference_text_exact')} | {adapter.get('reference_text_exact')} |",
        f"| Median generate latency (ms) | {base.get('generate_ms_median')} | {adapter.get('generate_ms_median')} |",
        f"| Peak allocated (MiB) | {base.get('peak_allocated_mib')} | {adapter.get('peak_allocated_mib')} |",
        f"| Peak reserved (MiB) | {base.get('peak_reserved_mib')} | {adapter.get('peak_reserved_mib')} |",
        "",
        "Latency is the existing single-pass CUDA measurement including first-call effects; it is not an NPU acceptance or controlled hot benchmark.",
        "",
        "## Synthetic paired evaluation",
        "",
        f"- Evidence level: `{(paired.get('evidence') or {}).get('level')}`",
        f"- Rows / groups: `{paired.get('n')} / {(paired.get('paired') or {}).get('group_count')}`",
        f"- Base protocol valid: `{((paired.get('arms') or {}).get('base') or {}).get('protocol_valid_rate')}`",
        f"- Adapter protocol valid: `{((paired.get('arms') or {}).get('adapter') or {}).get('protocol_valid_rate')}`",
        f"- Adapter literal exact rate: `{((paired.get('arms') or {}).get('adapter') or {}).get('reference_text_exact_rate')}`",
        f"- Adapter normalized character similarity mean: `{((paired.get('arms') or {}).get('adapter') or {}).get('normalized_character_similarity_mean')}`",
        f"- Adapter number retention / negation retention: `{((paired.get('arms') or {}).get('adapter') or {}).get('number_retention_rate')} / {((paired.get('arms') or {}).get('adapter') or {}).get('negation_retention_rate')}`",
        "- These are synthetic target matching and protocol metrics, not human semantic or translation accuracy.",
        "",
        "## Blockers and next evidence",
        "",
    ]
    for reason in result["claims"]["blocking_reasons"]:
        lines.append(f"- `{reason}`")
    lines.extend(
        [
            "",
            "The next valid evaluation requires at least 100 unseen media items, frozen media and overlap hashes, independent human references from two annotators plus an adjudicator, paired Base BF16 and Adapter BF16 predictions, and independent blind scores. No semantic claim is made before that gate passes.",
            "",
            "## Artifact records",
            "",
        ]
    )
    for name, record in result["artifacts"].items():
        lines.append(f"- `{name}`: `{record.get('path')}`; exists=`{record.get('exists')}`; sha256=`{record.get('sha256')}`")
    return "\n".join(lines) + "\n"


def write_outputs(result: Mapping[str, Any], output_dir: Path, command_argv: List[str]) -> None:
    output_dir = ensure_authorized_output(output_dir)
    targets = {
        "audit_result.json": json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        "audit_report.md": render_markdown(result),
        "audit_commands.txt": "# Exact argv\n" + json.dumps(command_argv, ensure_ascii=False) + "\n",
    }
    for name, content in targets.items():
        path = output_dir / name
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing audit output: {path}")
        path.write_text(content, encoding="utf-8")


def _default_paths() -> Dict[str, Path]:
    report_root = PROJECT_ROOT / "reports" / "lora_parallel_20261014"
    run_root = PROJECT_ROOT / "training" / "pangu_lora" / "run_cuda_20261014_140614"
    staging_root = PROJECT_ROOT / "training" / "pangu_lora" / "staging_parallel_20261014"
    real_root = Path(r"external/deployment\pangu_training_next_20261012")
    return {
        "run_manifest": run_root / "pangu_lora_training_manifest.json",
        "cuda_audit": report_root / "cuda100_v2_20261014_1042" / "run_complete.json",
        "paired_report": report_root / "paired_cuda_20261014_142512" / "report" / "report.json",
        "holdout_gate": report_root / "holdout_gate_20261014.json",
        "real_tfnet": real_root / "evaluation" / "real100" / "real_tfnet100.jsonl",
        "output_dir": PROJECT_ROOT / "reports" / "lora_agent_20261014",
        "staging_root": staging_root,
        "training_stdout": report_root / "run_cuda_20261014_140614.stdout.log",
        "training_stderr": report_root / "run_cuda_20261014_140614.stderr.log",
        "acceptance_report": report_root / "training_acceptance_20261014.md",
        "followup_report": report_root / "lora_followup_20261014.md",
        "audit_scope": report_root / "AUDIT_SCOPE.md",
        "holdout_commands": report_root / "holdout_gate_commands_20261014.txt",
        "source_checkpoint_audit": report_root / "source_checkpoint_audit.json",
        "synthetic_diagnostics": report_root / "tfnet_raw_label_diagnostics100.json",
        "paired_run_manifest": report_root / "paired_cuda_20261014_142512" / "run_manifest.json",
        "run_adapter": run_root / "adapter_model.safetensors",
        "run_adapter_config": run_root / "adapter_config.json",
        "run_training_args": run_root / "training_args.bin",
        "run_checkpoint_adapter": run_root / "checkpoint-100" / "adapter_model.safetensors",
        "environment": report_root / "cuda100_v2_20261014_1042" / "environment.json",
        "staging_readme": staging_root / "README.md",
        "staging_gate": staging_root / "holdout_gate.py",
        "staging_gate_test": staging_root / "test_holdout_gate.py",
        "next_round_config": staging_root / "next_round_training_config.json",
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    defaults = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "run_manifest",
        "cuda_audit",
        "paired_report",
        "holdout_gate",
        "real_tfnet",
        "environment",
        "output_dir",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=defaults[name])
    parser.add_argument("--fail-on-semantic-block", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    defaults = _default_paths()
    artifact_paths = {
        name: path
        for name, path in defaults.items()
        if name not in {
            "run_manifest",
            "cuda_audit",
            "paired_report",
            "holdout_gate",
            "real_tfnet",
            "environment",
            "output_dir",
            "staging_root",
        }
    }
    result = build_audit_result(
        run_manifest_path=args.run_manifest,
        cuda_audit_path=args.cuda_audit,
        paired_report_path=args.paired_report,
        holdout_gate_path=args.holdout_gate,
        real_tfnet_path=args.real_tfnet,
        environment_path=args.environment,
        artifact_paths=artifact_paths,
    )
    write_outputs(result, args.output_dir, [sys.executable] + sys.argv)
    if args.fail_on_semantic_block and not result["claims"]["semantic_improvement_claim_allowed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
