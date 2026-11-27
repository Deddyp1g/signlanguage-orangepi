#!/usr/bin/env python3
"""Emit a static, fail-closed prerequisite manifest for local Pangu NPU assets.

This probe reads JSON configuration and safetensors headers, hashes files in
chunks, and optionally checks CUDA availability. It never deserializes weights,
imports torch_npu, compiles an OM, or performs model inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "llm" / "openPangu-Embedded-1B-V1.1"
DEFAULT_ADAPTER_DIR = ROOT / "training" / "outputs" / "pangu_lora_v1_cuda_20260907_run2"
MAX_HEADER_BYTES = 100 * 1024 * 1024
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


class SafetensorsMetadataError(ValueError):
    """Raised when a safetensors header is malformed or unsafe to interpret."""


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    if not path.is_file():
        return None, "missing"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"invalid:{type(exc).__name__}:{exc}"
    if not isinstance(value, dict):
        return None, "invalid:top_level_not_object"
    return value, "readable"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and validate only the safetensors JSON header, never tensor data."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise SafetensorsMetadataError("file is shorter than the 8-byte header length")
    with path.open("rb") as stream:
        raw_length = stream.read(8)
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length == 0 or header_length > MAX_HEADER_BYTES:
            raise SafetensorsMetadataError(f"invalid header length: {header_length}")
        if header_length > file_size - 8:
            raise SafetensorsMetadataError("header length extends beyond end of file")
        header_bytes = stream.read(header_length)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SafetensorsMetadataError(f"invalid JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SafetensorsMetadataError("header is not a JSON object")

    payload_size = file_size - 8 - header_length
    ranges: list[tuple[int, int]] = []
    dtype_counts: dict[str, int] = {}
    parameter_count = 0
    names: list[str] = []
    for name, metadata in header.items():
        if name == "__metadata__":
            if not isinstance(metadata, dict):
                raise SafetensorsMetadataError("__metadata__ must be an object")
            continue
        if not isinstance(metadata, dict):
            raise SafetensorsMetadataError(f"tensor metadata for {name!r} is not an object")
        dtype = metadata.get("dtype")
        shape = metadata.get("shape")
        offsets = metadata.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise SafetensorsMetadataError(f"unsupported or missing dtype for {name!r}: {dtype!r}")
        if (not isinstance(shape, list)
                or any(type(size) is not int or size < 0 for size in shape)):
            raise SafetensorsMetadataError(f"invalid shape for {name!r}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)):
            raise SafetensorsMetadataError(f"invalid data_offsets for {name!r}")
        start, end = offsets
        if start < 0 or end < start or end > payload_size:
            raise SafetensorsMetadataError(f"data_offsets out of payload bounds for {name!r}")
        elements = math.prod(shape)
        if end - start != elements * DTYPE_BYTES[dtype]:
            raise SafetensorsMetadataError(f"data size does not match dtype/shape for {name!r}")
        ranges.append((start, end))
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        parameter_count += elements
        if len(names) < 8:
            names.append(name)

    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if previous[1] > current[0]:
            raise SafetensorsMetadataError("tensor data ranges overlap")
    return {
        "tensor_count": sum(dtype_counts.values()),
        "parameter_count": parameter_count,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "tensor_name_samples": names,
        "payload_bytes": payload_size,
    }


def _inspect_tensor_directory(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("*.safetensors")) if directory.is_dir() else []
    if not files:
        return {
            "status": "missing",
            "path": str(directory.resolve()),
            "files": [],
            "safetensors": None,
        }

    file_entries: list[dict[str, Any]] = []
    aggregate = {
        "tensor_count": 0,
        "parameter_count": 0,
        "dtype_counts": {},
        "tensor_name_samples": [],
        "payload_bytes": 0,
    }
    metadata_errors: list[str] = []
    for path in files:
        entry: dict[str, Any] = {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        try:
            metadata = read_safetensors_header(path)
        except (OSError, SafetensorsMetadataError) as exc:
            entry["metadata_status"] = "invalid"
            entry["metadata_error"] = str(exc)
            metadata_errors.append(f"{path.name}:{exc}")
        else:
            entry["metadata_status"] = "readable"
            entry["metadata"] = metadata
            aggregate["tensor_count"] += metadata["tensor_count"]
            aggregate["parameter_count"] += metadata["parameter_count"]
            aggregate["payload_bytes"] += metadata["payload_bytes"]
            for dtype, count in metadata["dtype_counts"].items():
                aggregate["dtype_counts"][dtype] = aggregate["dtype_counts"].get(dtype, 0) + count
            for name in metadata["tensor_name_samples"]:
                if len(aggregate["tensor_name_samples"]) < 8:
                    aggregate["tensor_name_samples"].append(name)
        file_entries.append(entry)

    return {
        "status": "present_metadata_error" if metadata_errors else "present_metadata_readable",
        "path": str(directory.resolve()),
        "files": file_entries,
        "safetensors": aggregate,
        "metadata_errors": metadata_errors,
    }


def check_cuda_availability(timeout_seconds: float = 12.0) -> dict[str, Any]:
    """Check torch.cuda.is_available in a bounded subprocess; no model is loaded."""
    code = (
        "import json, torch; "
        "print(json.dumps({'available': bool(torch.cuda.is_available()), "
        "'torch_version': str(torch.__version__), "
        "'cuda_version': torch.version.cuda}))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "available": None, "timeout_seconds": timeout_seconds}
    if result.returncode != 0:
        return {
            "status": "error",
            "available": None,
            "returncode": result.returncode,
            "stderr": result.stderr[-1000:],
        }
    try:
        value = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"status": "error", "available": None, "stderr": "CUDA probe returned invalid JSON"}
    return {"status": "available" if value["available"] else "unavailable", **value}


def _canonical_path(value: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(Path(value).expanduser().resolve())))


def probe_prerequisites(
    model_dir: str | Path,
    adapter_dir: str | Path,
    *,
    target_soc: str,
    cann_version: str,
    cuda_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_dir = Path(model_dir).expanduser()
    adapter_dir = Path(adapter_dir).expanduser()
    model_config, model_config_status = _read_json(model_dir / "config.json")
    adapter_config, adapter_config_status = _read_json(adapter_dir / "adapter_config.json")
    base_weights = _inspect_tensor_directory(model_dir)
    adapter = _inspect_tensor_directory(adapter_dir)
    if adapter["status"] != "missing":
        adapter["path"] = str(adapter_dir.resolve())

    model_dtype = None
    if model_config:
        raw_dtype = model_config.get("torch_dtype", model_config.get("dtype"))
        if isinstance(raw_dtype, str):
            model_dtype = raw_dtype.lower().replace("torch.", "")
    observed_dtypes = set((base_weights.get("safetensors") or {}).get("dtype_counts", {}))
    needs_fp16 = target_soc.lower().startswith("ascend310b") and (
        model_dtype in {"bf16", "bfloat16"} or "BF16" in observed_dtypes
    )
    base_weights["config_status"] = model_config_status
    base_weights["model_config"] = {
        key: model_config.get(key)
        for key in (
            "architectures",
            "model_type",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "max_position_embeddings",
            "torch_dtype",
        )
    } if model_config else None
    base_weights["conversion"] = {
        "required": needs_fp16,
        "source_dtype": "bfloat16" if needs_fp16 else model_dtype,
        "target_dtype": "float16" if needs_fp16 else None,
        "reason": "310B OrangePi reference deployment specifies float16 weights/config" if needs_fp16 else None,
    }

    adapter_reference = adapter_config.get("base_model_name_or_path") if adapter_config else None
    selected_path = _canonical_path(model_dir)
    reference_path = _canonical_path(adapter_reference) if adapter_reference else None
    reference_matches = reference_path == selected_path if reference_path else False
    adapter["config_status"] = adapter_config_status
    adapter["peft"] = {
        "type": adapter_config.get("peft_type") if adapter_config else None,
        "rank": adapter_config.get("r") if adapter_config else None,
        "alpha": adapter_config.get("lora_alpha") if adapter_config else None,
        "target_modules": adapter_config.get("target_modules") if adapter_config else None,
        "quantized_adapter": bool(
            adapter_config.get("use_qalora") or adapter_config.get("loftq_config")
        ) if adapter_config else None,
    }
    adapter["base_model_reference"] = adapter_reference
    adapter["base_identity_status"] = "selected_path_matches" if reference_matches else "unverified"

    if cuda_status is None:
        cuda_status = check_cuda_availability()
    cuda_available = cuda_status.get("available")
    if cuda_available is True:
        cuda_export = {"status": "available", "available": True}
        for key in ("torch_version", "cuda_version"):
            if key in cuda_status:
                cuda_export[key] = cuda_status[key]
    elif cuda_available is False:
        cuda_export = {"status": "unavailable", "available": False}
    else:
        cuda_export = {"status": cuda_status.get("status", "unknown"), "available": None}
        if "timeout_seconds" in cuda_status:
            cuda_export["timeout_seconds"] = cuda_status["timeout_seconds"]
        if "stderr" in cuda_status:
            cuda_export["stderr"] = cuda_status["stderr"]

    blockers: list[str] = []
    if base_weights["status"] != "present_metadata_readable":
        blockers.append("base weights are missing or their safetensors metadata is invalid")
    if model_config_status != "readable":
        blockers.append("base config.json is missing or invalid")
    if needs_fp16:
        blockers.append("BF16: convert/export the base weights to FP16 before the 310B path")
    if adapter["status"] != "present_metadata_readable":
        blockers.append("LoRA adapter weights are missing or their safetensors metadata is invalid")
    if adapter_config_status != "readable":
        blockers.append("adapter_config.json is missing or invalid")
    if adapter_config and not reference_matches:
        blockers.append("adapter base identity is unverified; recorded base path differs from selected model path")
    blockers.append("Pangu-specific 310B runtime/OM execution has not been proven by this static probe")

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": {"soc_version": target_soc, "cann_version": cann_version},
        "base_weights": base_weights,
        "adapter": adapter,
        "cuda_export": cuda_export,
        "runtime_support": {
            "status": "unverified",
            "evidence_status": "not_probed_by_static_tool",
            "npu_inference_performed": False,
            "reason": "No ATC compilation, pyACL OM execution, torch_npu import, or model forward is run by this probe.",
        },
        "policy": {
            "inspection_mode": "JSON + safetensors header + SHA-256 only",
            "weights_deserialized": False,
            "model_forward_executed": False,
            "npu_inference_only": True,
            "cpu_fallback_allowed": False,
        },
        "decision": {"deployable": False, "blockers": blockers},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--soc-version", default="Ascend310B1")
    parser.add_argument("--cann-version", default="8.0")
    parser.add_argument("--cuda-timeout-seconds", type=float, default=12.0)
    parser.add_argument("--skip-cuda-check", action="store_true")
    args = parser.parse_args(argv)
    cuda_status = (
        {"status": "not_checked", "available": None}
        if args.skip_cuda_check
        else check_cuda_availability(args.cuda_timeout_seconds)
    )
    manifest = probe_prerequisites(
        args.model_dir,
        args.adapter_dir,
        target_soc=args.soc_version,
        cann_version=args.cann_version,
        cuda_status=cuda_status,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
