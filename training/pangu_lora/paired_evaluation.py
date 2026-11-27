"""Run frozen greedy base/adapter inference on the prepared test split."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

from .blind_eval import quantitative_compare
from .prep import PANGU_CHAT_TEMPLATE, PANGU_EOS_TOKEN_ID, PANGU_PAD_TOKEN_ID, verify_prepared_directory


DECODE_POLICY = {
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 128,
    "max_input_tokens": 1024,
    "eos_token_id": PANGU_EOS_TOKEN_ID,
    "pad_token_id": PANGU_PAD_TOKEN_ID,
    "repetition_penalty": 1.0,
    "truncation": False,
}
NEGATION_WORDS = ("没有", "不能", "不要", "不是", "不想", "不必", "不", "没", "未", "无", "别")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(quantitative_compare.canonical(value).encode("utf-8")).hexdigest()


def _prompt_payload(prompt: str, case_id: str) -> dict[str, Any]:
    marker = "[unused9]用户："
    start = prompt.find(marker)
    if start < 0:
        raise ValueError(f"{case_id}: prompt lacks the user boundary")
    payload = prompt[start + len(marker):]
    end = payload.find("[unused10]")
    if end < 0:
        raise ValueError(f"{case_id}: prompt lacks the user end token")
    try:
        value = json.loads(payload[:end])
    except json.JSONDecodeError as error:
        raise ValueError(f"{case_id}: prompt user payload is not JSON") from error
    if not isinstance(value, dict) or not isinstance(value.get("hypotheses"), list):
        raise ValueError(f"{case_id}: prompt payload must contain hypotheses")
    return value


def _protected_tokens(payload: dict[str, Any]) -> dict[str, list[str]]:
    tokens: list[str] = []
    for hypothesis in payload["hypotheses"]:
        if not isinstance(hypothesis, dict) or not isinstance(hypothesis.get("tokens"), list):
            raise ValueError("hypothesis tokens must be a list")
        if any(not isinstance(token, str) for token in hypothesis["tokens"]):
            raise ValueError("hypothesis tokens must contain only strings")
        tokens.extend(hypothesis["tokens"])
    numbers = sorted({token for token in tokens if re.search(r"[0-9０-９]", token)})
    negations = sorted({token for token in tokens if any(word in token for word in NEGATION_WORDS)})
    return {"number": numbers, "negation": negations}


def build_pair_record(
    row: dict[str, Any],
    *,
    base_output: str,
    adapter_output: str,
    base_binding: str,
    adapter_binding: str,
    prompt_template_sha256: str,
    decode_policy_sha256: str,
    evidence_level: str,
    run_id: str,
    base_latency_ms: float = 0.0,
    adapter_latency_ms: float = 0.0,
) -> dict[str, Any]:
    case_id = row.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("prepared evaluation row requires an id")
    prompt = row.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError(f"{case_id}: prompt must be text")
    try:
        target = json.loads(row["target"])
    except (KeyError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"{case_id}: target must be valid JSON") from error
    if not isinstance(target, dict) or set(target) != {"a", "h", "u", "t"} or not isinstance(target.get("t"), str):
        raise ValueError(f"{case_id}: target does not match the prepared Pangu output schema")
    payload = _prompt_payload(prompt, case_id)
    hypothesis_count = len(payload["hypotheses"])
    pair = {
        "id": case_id,
        "group_id": row.get("group_id"),
        "source_type": row.get("source_type", "unknown"),
        "evidence_level": evidence_level,
        "reference_zh": target["t"],
        "reference_action": target["a"],
        "hypothesis_count": hypothesis_count,
        "input_sha256": _canonical_sha(payload),
        "prompt_sha256": prompt_template_sha256,
        "decode_policy_sha256": decode_policy_sha256,
        "run_id": run_id,
        "protected_tokens": _protected_tokens(payload),
    }
    for arm, raw_output, binding, latency in (
        ("base", base_output, base_binding, base_latency_ms),
        ("adapter", adapter_output, adapter_binding, adapter_latency_ms),
    ):
        if not isinstance(raw_output, str):
            raise ValueError(f"{case_id}/{arm}: generated output must be text")
        protocol_valid, _ = quantitative_compare._parse_protocol(raw_output, hypothesis_count)
        pair[arm] = {
            "raw_output": raw_output,
            "protocol_valid": protocol_valid,
            "weights_binding_sha256": binding,
            "latency_ms": latency,
        }
    return pair


def _binding_fingerprint(directory: Path) -> tuple[str, dict[str, str]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"model binding directory does not exist: {directory}")
    candidates = [
        path for path in directory.iterdir()
        if path.is_file() and (
            path.name == "config.json"
            or path.name == "adapter_config.json"
            or path.suffix == ".safetensors"
            or (path.name.startswith("pytorch_model") and path.suffix == ".bin")
        )
    ]
    weight_files = [path for path in candidates if path.suffix in {".safetensors", ".bin"}]
    if not weight_files:
        raise ValueError(f"no model weight files found in binding directory: {directory}")
    file_hashes = {path.name: _sha256_file(path) for path in sorted(candidates)}
    binding = _canonical_sha(file_hashes)
    return binding, file_hashes


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: row must be an object")
            rows.append(value)
    return rows


def _assert_cuda_model(model: Any, torch: Any, name: str) -> None:
    for parameter in model.parameters():
        if parameter.device.type != "cuda":
            raise RuntimeError(f"{name}: CPU/offloaded model parameter detected; evaluation requires CUDA")


def _generate(model: Any, tokenizer: Any, rows: list[dict[str, Any]], torch: Any) -> list[dict[str, Any]]:
    model.eval()
    model.config.use_cache = True
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.use_cache = True
        generation_config.do_sample = False
        generation_config.num_beams = 1
        generation_config.eos_token_id = PANGU_EOS_TOKEN_ID
        generation_config.pad_token_id = PANGU_PAD_TOKEN_ID
    results: list[dict[str, Any]] = []
    for row in rows:
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False, truncation=False)
        input_length = int(encoded["input_ids"].shape[1])
        if input_length > DECODE_POLICY["max_input_tokens"]:
            raise ValueError(f"{row['id']}: input length exceeds {DECODE_POLICY['max_input_tokens']}; truncation is prohibited")
        encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=DECODE_POLICY["max_new_tokens"],
                repetition_penalty=DECODE_POLICY["repetition_penalty"],
                eos_token_id=PANGU_EOS_TOKEN_ID,
                pad_token_id=PANGU_PAD_TOKEN_ID,
            )
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000
        output_ids = generated[0, input_length:].detach().cpu().tolist()
        text = tokenizer.decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        results.append({"raw_output": text, "latency_ms": elapsed_ms, "new_tokens": len(output_ids)})
    return results


def run_evaluation(
    *,
    prepared_dir: Path,
    model_dir: Path,
    source_copy: Path,
    adapter_dir: Path,
    output_dir: Path,
    seed: int = 20261015,
    bootstrap_samples: int = 5000,
) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite paired evaluation output: {output_dir}")
    verified = verify_prepared_directory(prepared_dir)
    rows = verified["splits"]["test"]
    if not rows:
        raise ValueError("prepared test split is empty")
    manifest = verified["manifest"]
    source_types = {str(row.get("source_type", "unknown")) for row in rows}
    if source_types == {"synthetic_text_only"}:
        evidence_level = "synthetic_teacher_reference"
    else:
        evidence_level = "prepared_reference_nonholdout"
    base_binding, base_files = _binding_fingerprint(model_dir)
    adapter_binding, adapter_files = _binding_fingerprint(adapter_dir)
    if base_binding == adapter_binding:
        raise ValueError("base and adapter weight bindings are identical")
    prompt_template_sha256 = hashlib.sha256(PANGU_CHAT_TEMPLATE.encode("utf-8")).hexdigest()
    policy_sha256 = _canonical_sha(DECODE_POLICY)
    run_id = f"paired-{manifest['dataset_fingerprint'][:12]}-{seed}"
    if not output_dir.parent.is_dir():
        raise FileNotFoundError(f"evaluation output parent does not exist: {output_dir.parent}")

    print(json.dumps({
        "mode": "preflight",
        "test_count": len(rows),
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "evidence_level": evidence_level,
        "semantic_improvement_claim_allowed": False,
        "base_binding_sha256": base_binding,
        "adapter_binding_sha256": adapter_binding,
        "execute_required": True,
    }, ensure_ascii=False, indent=2))
    return {
        "rows": rows,
        "manifest": manifest,
        "evidence_level": evidence_level,
        "base_binding": base_binding,
        "adapter_binding": adapter_binding,
        "base_files": base_files,
        "adapter_files": adapter_files,
        "prompt_template_sha256": prompt_template_sha256,
        "policy_sha256": policy_sha256,
        "run_id": run_id,
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "output_dir": output_dir,
    }


def execute_evaluation(plan: dict[str, Any], *, model_dir: Path, source_copy: Path, adapter_dir: Path) -> dict[str, Any]:
    import torch
    import transformers
    from peft import PeftModel

    from . import train

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required; CPU fallback is prohibited")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    train._check_transformers_dependency(transformers)
    train._verify_source_copy_integrity(source_copy)
    tokenizer = train._load_tokenizer(transformers, model_dir)
    base_model = train._load_model(transformers, torch, model_dir, source_copy, qlora=False)
    base_model.to("cuda:0")
    _assert_cuda_model(base_model, torch, "base")
    base_outputs = _generate(base_model, tokenizer, plan["rows"], torch)
    adapter_model = PeftModel.from_pretrained(
        base_model, str(adapter_dir), is_trainable=False, local_files_only=True
    )
    adapter_model.to("cuda:0")
    _assert_cuda_model(adapter_model, torch, "adapter")
    adapter_outputs = _generate(adapter_model, tokenizer, plan["rows"], torch)
    pair_rows = [
        build_pair_record(
            row,
            base_output=base["raw_output"],
            adapter_output=adapter["raw_output"],
            base_binding=plan["base_binding"],
            adapter_binding=plan["adapter_binding"],
            prompt_template_sha256=plan["prompt_template_sha256"],
            decode_policy_sha256=plan["policy_sha256"],
            evidence_level=plan["evidence_level"],
            run_id=plan["run_id"],
            base_latency_ms=base["latency_ms"],
            adapter_latency_ms=adapter["latency_ms"],
        )
        for row, base, adapter in zip(plan["rows"], base_outputs, adapter_outputs)
    ]
    report = quantitative_compare.build_report(
        pair_rows,
        seed=plan["seed"],
        bootstrap_samples=plan["bootstrap_samples"],
    )
    output_dir: Path = plan["output_dir"]
    output_dir.mkdir()
    predictions_path = output_dir / "paired_predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in pair_rows:
            stream.write(quantitative_compare.canonical(row) + "\n")
    report_dir = output_dir / "report"
    quantitative_compare.write_report(report_dir, report)
    run_manifest = {
        "schema": "pangu_lora.paired_inference_run.v1",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": plan["manifest"]["dataset_fingerprint"],
        "source_fingerprint": plan["manifest"]["source_fingerprint"],
        "split": "test",
        "test_count": len(pair_rows),
        "evidence_level": plan["evidence_level"],
        "semantic_improvement_claim_allowed": False,
        "base_binding_sha256": plan["base_binding"],
        "base_binding_files_sha256": plan["base_files"],
        "adapter_binding_sha256": plan["adapter_binding"],
        "adapter_binding_files_sha256": plan["adapter_files"],
        "prompt_template_sha256": plan["prompt_template_sha256"],
        "decode_policy": DECODE_POLICY,
        "decode_policy_sha256": plan["policy_sha256"],
        "paired_predictions_sha256": _sha256_file(predictions_path),
        "report_sha256": _sha256_file(report_dir / "report.json"),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "peft_version": __import__("peft").__version__,
        "cpu_model_forward": False,
        "board_access": False,
    }
    with (output_dir / "run_manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(run_manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return run_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source-copy", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--execute", action="store_true", help="explicitly load CUDA models and run inference")
    args = parser.parse_args(argv)
    plan = run_evaluation(
        prepared_dir=args.prepared_dir,
        model_dir=args.model_dir,
        source_copy=args.source_copy,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    if not args.execute:
        print("preflight complete; no model was loaded and no inference was run")
        return 0
    result = execute_evaluation(plan, model_dir=args.model_dir, source_copy=args.source_copy, adapter_dir=args.adapter_dir)
    print(json.dumps({"status": "paired_evaluation_complete", "test_count": result["test_count"], "output_dir": str(args.output_dir.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
