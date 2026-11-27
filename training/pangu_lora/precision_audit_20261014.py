"""Frozen real100 regression: base, adapter, merged BF16 and merged FP16 on CUDA.

No training/checkpoint/prompt selection, model forward on CPU, or board access.
Reuses the verified project loader and historical frozen codec without editing them.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

sys.dont_write_bytecode = True
PROJECT = Path(".")
PREVIOUS = Path("external/deployment/pangu_training_next_20261012")
REPORT = PROJECT / "reports/lora_parallel_20261014"
BASE = Path("models/llm/openPangu-Embedded-1B-V1.1")
SINGLE = PREVIOUS / "runtime/export_next/next_minimal_repair/single_hs0_v1"
ADAPTER = SINGLE / "runs/singlehs0-v1-20261012/checkpoint-150"
MERGED_BF16 = PREVIOUS / "deployment_candidate/peft_single_hs0_v1_checkpoint150_bf16_20261014_run4"
MERGED_FP16 = PREVIOUS / "deployment_candidate/merged_checkpoint150_fp16"
MANIFEST = PREVIOUS / "evaluation/real100/real_tfnet100.jsonl"
LOCK = PREVIOUS / "evaluation/real100/evaluation_lock.json"
DATA = PREVIOUS / "data_repair_next/v4_final_r2_20261012"
PINS = {
    BASE / "model.safetensors": "65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c",
    ADAPTER / "adapter_model.safetensors": "a6a0e954a132afa589e286e9fd29c4394e2d086925c785d4c881d0371edcbb5d",
    MERGED_BF16 / "model.safetensors": "cd35e9756e9477b6897b369a368956779cb7d988cf7d8828ead71d6d84f904b2",
    MERGED_FP16 / "model.safetensors": "112418d4acf3ba24054a808490b6b0a843545cb149c69bdf6dff38bc0c5f6ef5",
    MANIFEST: "0310c4c1b669065a5fb6f490e5cca6e3418cb9964086f4edcc76912b6e51b363",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path).resolve()
    if REPORT.resolve() not in path.parents:
        raise ValueError(f"Write outside report scope: {path}")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def token_group(tokens):
    return sha_text(canonical(sorted(tokens)))


def input_payload(row):
    # Deliberately allowlists inference fields; never pass references/candidates/metadata.
    tokens = row["gloss"]
    if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
        raise ValueError("Invalid frozen tokens")
    return {"hypotheses": [{"id": 0, "tokens": tokens}] if tokens else []}


def separation_audit(rows, codec):
    split_rows = {name: read_jsonl(DATA / f"{name}.jsonl") for name in ("train", "dev")}
    groups = {}
    audit = {"dataset_dir": str(DATA), "source": "synthetic; not human or real TFNET labels", "splits": {}}
    for name, items in split_rows.items():
        groups[name] = {token_group(h["tokens"]) for row in items for h in row["input"]["hypotheses"]}
        outside = set()
        # Existing primitive-only unpickler; no executable pickle globals allowed.
        helper = load_module("_audit_eval_common", PREVIOUS / "evaluation/eval_common.py")
        vocab, _ = helper.read_vocab()
        for row in items:
            for h in row["input"]["hypotheses"]:
                outside.update(set(h["tokens"]) - set(vocab))
            if row.get("real_tfnet_prediction") or row.get("human_reviewed"):
                raise ValueError("Synthetic lineage unexpectedly claims real/human labels")
            if row["prompt"] != codec.encode_input(row["input"]):
                raise ValueError("Training native template mismatch")
        audit["splits"][name] = {
            "n": len(items), "file_sha256": digest(DATA / f"{name}.jsonl"),
            "combination_groups": len(groups[name]),
            "families": len({r.get("template_family") for r in items}),
            "source_types": dict(Counter(r.get("source_type") for r in items)),
            "teacher_api_called": dict(Counter(str(r.get("teacher_api_called")) for r in items)),
            "out_of_vocab_tokens": sorted(outside),
        }
        if outside:
            raise ValueError("Training tokens outside actual TFNET vocabulary")
    groups["real100"] = {token_group(r["gloss"]) for r in rows}
    audit["group_overlap"] = {f"{a}/{b}": len(groups[a] & groups[b])
                              for a, b in (("train", "dev"), ("train", "real100"), ("dev", "real100"))}
    for a, b in (("train", "dev"), ("train", "real100")):
        if groups[a] & groups[b]:
            raise ValueError(f"Combination leakage {a}/{b}")
    ids = {name: {r["id"] for r in items} for name, items in split_rows.items()}
    audit["train_dev_id_overlap"] = len(ids["train"] & ids["dev"])
    audit["semantic_family_overlap"] = len({r.get("template_family") for r in split_rows["train"]}
                                            & {r.get("template_family") for r in split_rows["dev"]})
    audit["real100"] = {
        "n": len(rows), "sources": dict(Counter(r["source_type"] for r in rows)),
        "real_prediction_count": sum(r.get("real_tfnet_prediction") is True for r in rows),
        "human_semantic_review": "not established; historical review is model-only",
        "authors_released_official_100_outputs": False,
        "official_100_requirement": "UNMET in the strict author-released-output sense; these are project-generated TFNET predictions on official CE-CSL test videos",
        "exposure": "Previously evaluated public regression; NOT a new independent holdout",
    }
    return audit


def parsed_output(codec, content, row):
    try:
        return codec.parse_output(content, input_payload(row))
    except (ValueError, TypeError, KeyError):
        return None


def arm_metrics(records, rows, codec):
    parsed = [parsed_output(codec, r["content"], row) for row, r in zip(rows, records)]
    return {
        "n": len(records), "strict_protocol_valid": sum(p is not None for p in parsed),
        "eos": sum(r["eos_observed"] for r in records),
        "token_budget_saturated": sum(r["generated_length"] == 128 and not r["eos_observed"] for r in records),
        "nonempty_nonhold": sum(p is not None and p["a"] != "hold" and bool(p["t"].strip()) for p in parsed),
        "reference_text_exact": sum(p is not None and p["t"] == row["reference_zh"] for p, row in zip(parsed, rows)),
        "reference_exact_note": "Literal equality only; not semantic translation accuracy. Invalid protocols do not imply zero semantic content.",
        "generated_length_median": statistics.median(r["generated_length"] for r in records),
        "generate_ms_median": statistics.median(r["generate_ms"] for r in records),
        "latency_scope": "single pass including first-call effects; not NPU acceptance or controlled hot benchmark",
    }


def pair_comparison(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Paired IDs/order mismatch")
    return {
        "n": len(left),
        "token_ids_exact": sum(a["new_token_ids"] == b["new_token_ids"] for a, b in zip(left, right)),
        "content_exact": sum(a["content"] == b["content"] for a, b in zip(left, right)),
        "changed_ids": [a["id"] for a, b in zip(left, right) if a["content"] != b["content"]],
        "interpretation": "Output drift is not automatically a semantic regression or improvement.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if REPORT.resolve() not in output.parents:
        raise ValueError("Output must be a new subdirectory of the authorized report directory")
    output.mkdir(parents=True, exist_ok=False)
    for key in ("HF_HOME", "HF_MODULES_CACHE", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "CUDA_CACHE_PATH",
                "TRITON_CACHE_DIR", "TEMP", "TMP", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR"):
        cache = output / "cache" / key.lower()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(cache)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")

    def event(phase, **fields):
        record = {"phase": phase, "utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), **fields}
        with (output / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical(record) + "\n")
        print(canonical(record), flush=True)

    lock_fd = None
    lock_path = REPORT / "precision_gpu.lock"
    try:
        if args.execute:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(lock_fd, canonical({"pid": os.getpid(), "output": str(output)}).encode("utf-8"))
        event("audit_started", execute=args.execute)
        hashes = {}
        for path, expected in PINS.items():
            actual = digest(path)
            if actual != expected:
                raise ValueError(f"Pinned artifact changed: {path}")
            hashes[str(path)] = {"sha256": actual, "bytes": path.stat().st_size}
        rows = read_jsonl(MANIFEST)
        frozen_lock = json.loads(LOCK.read_text(encoding="utf-8"))
        if digest(MANIFEST) != frozen_lock["sha256"] or len(rows) != 100 or len({r["id"] for r in rows}) != 100:
            raise ValueError("Frozen 100 manifest/lock mismatch")
        codec = load_module("_precision_frozen_codec", SINGLE / "native_codec.py")
        for row in rows:
            if codec.encode_input(input_payload(row)) != row["prompt"]:
                raise ValueError("Frozen input differs from native input-only template")
        audit = separation_audit(rows, codec)
        write_json(output / "data_audit.json", audit)
        arms = [
            ("base_bf16", BASE, None, "bfloat16"),
            ("adapter_bf16", BASE, ADAPTER, "bfloat16"),
            ("merged_bf16", MERGED_BF16, None, "bfloat16"),
            ("merged_fp16", MERGED_FP16, None, "float16"),
        ]
        plan = {
            "status": "prepared", "pid": os.getpid(), "argv": sys.argv, "runner_sha256": digest(__file__),
            "inputs": hashes, "frozen_lock_sha256": digest(LOCK), "n": 100,
            "arms": [{"name": n, "model": str(m), "adapter": str(a) if a else None, "dtype": d} for n, m, a, d in arms],
            "codec_sha256": digest(SINGLE / "native_codec.py"),
            "source_copy": str(PROJECT / "training/pangu_lora/cuda_source_copy_20260907"),
            "policy": {"seed": 20261012, "do_sample": False, "num_beams": 1, "max_new_tokens": 128,
                       "max_input_tokens": 1024, "eos_token_id": 45892, "pad_token_id": 0,
                       "input": "frozen hypotheses-only empty system", "attention": "eager", "tf32": False,
                       "json_constraints": False, "output_repair": False, "truncation": False},
            "role": "exposed regression audit; no training, test optimization, checkpoint selection or new semantic improvement claim",
            "cpu_model_forward": False, "board_access": False, "production_ready": False,
        }
        write_json(output / "plan.json", plan)
        if not args.execute:
            event("preflight_complete", rows=100, artifacts=len(hashes), data_audit=audit["group_overlap"])
            return 0
        event("torch_import_start")
        import torch
        import transformers
        from peft import PeftModel
        event("torch_import_complete", torch=torch.__version__, transformers=transformers.__version__)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 required; CPU fallback prohibited")
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(20261012)
        torch.cuda.manual_seed_all(20261012)
        sys.path.insert(0, str(PROJECT))
        from training.pangu_lora.train import _load_source_copy, _load_tokenizer, _check_transformers_dependency
        _check_transformers_dependency(transformers)
        config_class, model_class = _load_source_copy(PROJECT / "training/pangu_lora/cuda_source_copy_20260907")
        tokenizer = _load_tokenizer(transformers, BASE)
        gpu = {"name": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
               "free_total_bytes": list(torch.cuda.mem_get_info()), "peft": __import__("peft").__version__}
        write_json(output / "environment.json", gpu)
        kwargs = {"do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None,
                  "repetition_penalty": 1.0, "max_new_tokens": 128, "eos_token_id": 45892, "pad_token_id": 0}
        all_records = {}
        arm_receipts = {}
        for arm, model_dir, adapter, dtype_name in arms:
            event("arm_load_start", arm=arm, dtype=dtype_name)
            config = config_class.from_pretrained(str(model_dir), local_files_only=True)
            config.use_cache = True
            config._attn_implementation = "eager"
            model = model_class.from_pretrained(str(model_dir), config=config, torch_dtype=getattr(torch, dtype_name),
                                               attn_implementation="eager", device_map={"": 0},
                                               low_cpu_mem_usage=True, local_files_only=True)
            if adapter:
                model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
            model.eval()
            if any(p.device.type != "cuda" or p.device.index != 0 for p in model.parameters()):
                raise RuntimeError("Non-CUDA parameter detected; offload prohibited")
            torch.cuda.reset_peak_memory_stats()
            event("arm_loaded", arm=arm, parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
                  max_position_embeddings=config.max_position_embeddings)
            records = []
            raw_path = output / f"{arm}_raw.jsonl"
            with raw_path.open("x", encoding="utf-8", newline="\n") as stream:
                for i, row in enumerate(rows):
                    encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False, truncation=False)
                    input_length = encoded["input_ids"].shape[1]
                    if input_length > 1024:
                        raise ValueError("Input token limit exceeded; cannot truncate")
                    encoded = {k: v.to("cuda:0") for k, v in encoded.items()}
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**encoded, **kwargs)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - started) * 1000
                    ids = generated[0, input_length:].detach().cpu().tolist()
                    record = {"id": row["id"], "arm": arm, "new_token_ids": ids,
                              "generated_length": len(ids), "input_token_count": input_length,
                              "raw": tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                              "content": tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                              "generate_ms": elapsed, "prompt_sha256": sha_text(row["prompt"]),
                              "manifest_sha256": PINS[MANIFEST], "eos_observed": bool(ids and ids[-1] == 45892),
                              "source_type": row["source_type"], "real_tfnet_prediction": row["real_tfnet_prediction"],
                              "device": "cuda:0", "cpu_model_forward": False}
                    records.append(record)
                    stream.write(canonical(record) + "\n")
                    stream.flush()
                    if (i + 1) % 10 == 0:
                        event("generation_progress", arm=arm, completed=i + 1)
            if [r["id"] for r in records] != [r["id"] for r in rows]:
                raise ValueError("Incomplete arm")
            receipt = {"arm": arm, "raw_path": str(raw_path), "sha256": digest(raw_path),
                       "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                       "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
                       "metrics": arm_metrics(records, rows, codec)}
            write_json(output / f"{arm}_complete.json", receipt)
            arm_receipts[arm] = receipt
            all_records[arm] = records
            event("arm_complete", **receipt)
            del model, generated, encoded
            gc.collect()
            torch.cuda.empty_cache()
        comparisons = {f"{a}_vs_{b}": pair_comparison(all_records[a], all_records[b]) for a, b in
                       (("base_bf16", "adapter_bf16"), ("adapter_bf16", "merged_bf16"),
                        ("adapter_bf16", "merged_fp16"), ("merged_bf16", "merged_fp16"))}
        historical = read_jsonl(PREVIOUS / "evaluation/runs/real100_raw_singlehs0_v1_checkpoint150_20261013_direct/after_raw.jsonl")
        comparisons["historical_adapter_vs_current_adapter"] = pair_comparison(historical, all_records["adapter_bf16"])
        failures = []
        for i, row in enumerate(rows):
            if (all_records["adapter_bf16"][i]["content"] != all_records["merged_fp16"][i]["content"]
                    or parsed_output(codec, all_records["adapter_bf16"][i]["content"], row) is None):
                failures.append({"id": row["id"], "gloss": row["gloss"], "official_reference": row["reference_zh"],
                                 "outputs": {arm: records[i]["content"] for arm, records in all_records.items()},
                                 "note": "Exposed regression; output drift/failure listing, no automatic semantic verdict"})
        write_json(output / "drift_and_protocol_failures.json", failures)
        for path, expected in PINS.items():
            if digest(path) != expected:
                raise ValueError(f"Source mutated during evaluation: {path}")
        result = {**plan, "status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "arms": arm_receipts, "comparisons": comparisons, "source_hashes_rechecked": True,
                  "data_audit_sha256": digest(output / "data_audit.json"), "semantic_review": "not rerated; inspect raw paired outputs",
                  "deployment_decision": "No automatic deployment; precision parity is separate from semantic and NPU gates"}
        write_json(output / "run_complete.json", result)
        event("complete", arms=len(arms), generations=400, output=str(output))
        return 0
    except Exception:
        event("failed", traceback=traceback.format_exc())
        raise
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            lock_path.unlink()  # only this process's scoped coordination file


if __name__ == "__main__":
    raise SystemExit(main())
