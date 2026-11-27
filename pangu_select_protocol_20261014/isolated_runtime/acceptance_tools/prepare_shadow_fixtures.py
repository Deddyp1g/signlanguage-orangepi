"""Extract real TFNET evidence from saved reports; entirely offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from shadow_common import DEPLOYMENT, SAMPLES, ProviderAdapter, digest, manifest_rows, read_json, write_new_json

SOURCES = {
    "test00057": "piper_full_chain_00057_20261012.json",
    "00116": "piper_full_chain_00116_20261012.json",
    "00155": "piper_safe_rejection_00155_20261012.json",
    "00157": "piper_full_chain_00157_20261012.json",
}
FIELDS = ("recognized_text", "tokens", "confidence_method", "uncalibrated", "candidate_status", "candidate_config", "candidates", "uncertain_gloss_indices")


def prepare(root, provider_root):
    root = Path(root)
    adapter = ProviderAdapter(provider_root)
    samples = []
    for sample_id in SAMPLES:
        source = root / "reports" / SOURCES[sample_id]
        saved = read_json(source)
        result = saved["result_full"]
        if result.get("candidate_status") != "ok" or not result.get("candidates"):
            raise ValueError(f"missing real candidate evidence: {source}")
        evidence = {key: result[key] for key in FIELDS if key in result}
        # Contract validates the untouched candidates without asking for generation.
        adapter.contract.validate_rewrite_response({"a": "hold", "h": None, "u": [], "t": ""}, evidence["candidates"], evidence["recognized_text"])
        expected_uncertain = adapter.base(evidence)["uncertain_gloss_indices"]
        if expected_uncertain != evidence.get("uncertain_gloss_indices", []):
            raise ValueError(f"saved uncertainty differs from provider token logic: {sample_id}")
        frame_dir = root / ("acceptance_material_test00057_current" if sample_id == "test00057" else "acceptance_material_" + sample_id)
        frames = sorted(frame_dir.glob("*.jpg"))[:52]
        if len(frames) != 52:
            raise ValueError(f"expected 52 existing JPEGs: {frame_dir}")
        samples.append({
            "sample_id": sample_id, "source_report": str(source), "source_sha256": digest(source),
            "source_pointer": "/result_full", "source_job_id": saved.get("job_id"),
            "evidence_kind": "historical real TFNET CTC candidates; not new recognition or ground truth",
            "input": evidence, "expected_hold": bool(expected_uncertain) or not evidence["recognized_text"].strip(),
            "frame_dir": str(frame_dir), "frames": [{"name": frame.name, "sha256": digest(frame)} for frame in frames],
            "payloads_preview": {arm: adapter.payload(evidence, arm) for arm in ("short_v1", "select_v1")},
        })
    manifest = {"schema": "pangu.shadow.fixtures.v1", "status": "prepared_not_executed", "samples": samples,
                "provider_preview_sources": adapter.provenance,
                "coverage": {"uncertainty": ["00116", "00157"], "empty_top_candidate": ["00155"],
                             "negation_alternative": ["00157"], "entity_or_unknown_letter": ["00116"],
                             "number_containing_real_sample": [],
                             "limitation": "These four real records do not cover numeric recognition; numeric protection uses the real contract, without inventing a fifth TFNET recognition."}}
    manifest_rows(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment-root", type=Path, default=DEPLOYMENT)
    parser.add_argument("--provider-root", type=Path, default=Path(__file__).resolve().parents[1] / "board_current")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = prepare(args.deployment_root, args.provider_root)
    write_new_json(args.output, manifest)
    print(json.dumps({"status": manifest["status"], "output": str(args.output), "samples": [
        {"id": row["sample_id"], "recognized_text": row["input"]["recognized_text"], "expected_hold": row["expected_hold"]} for row in manifest["samples"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
